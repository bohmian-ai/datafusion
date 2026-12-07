// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`FoldSumConstant`] rewrites `SUM(col + const)` and `SUM(col - const)`
//! into `SUM(col) + const * COUNT(col)` and `SUM(col) - const * COUNT(col)`,
//! deduplicating `SUM(col)` and `COUNT(col)` across aggregate expressions.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, DFSchema, Result, ScalarValue};
use datafusion_expr::expr::{AggregateFunction, AggregateFunctionParams};
use datafusion_expr::{
    Aggregate, AggregateUDF, BinaryExpr, Cast, Expr, ExprSchemable, LogicalPlan,
    Operator, Projection, lit,
};

use crate::optimizer::ApplyOrder;
use crate::{OptimizerConfig, OptimizerRule};

/// Optimizer rule that folds constant additive offsets out of `SUM`:
/// - `SUM(col + c)` -> `SUM(col) + c * COUNT(col)`
/// - `SUM(c + col)` -> `SUM(col) + c * COUNT(col)`
/// - `SUM(col - c)` -> `SUM(col) - c * COUNT(col)`
///
/// Only applies when the rewrite is overflow-safe and preserves exact NULL and
/// type semantics: exact 64-bit integer arithmetic (`Int64` with
/// `|c| <= i32::MAX`, `UInt64` for `+` only with `c <= u32::MAX`), non-volatile
/// `FILTER` predicates, and aggregates without `GROUPING SETS`.
#[derive(Default, Debug)]
pub struct FoldSumConstant {}

impl FoldSumConstant {
    pub fn new() -> Self {
        Self {}
    }
}

#[derive(Debug, Clone, Copy)]
enum SafeOffset {
    Signed(i64),
    Unsigned(u64),
}

impl SafeOffset {
    fn is_zero(self) -> bool {
        match self {
            Self::Signed(v) => v == 0,
            Self::Unsigned(v) => v == 0,
        }
    }
}

struct FoldableSum {
    sum_udaf: Arc<AggregateUDF>,
    count_udaf: Arc<AggregateUDF>,
    col: Column,
    op: Operator,
    offset: SafeOffset,
    filter: Option<Box<Expr>>,
    /// True when matched from an explicit `col +/- lit` binary expression
    /// (as opposed to a bare widened `SUM(CAST(col AS Int64/UInt64))` that is
    /// only canonicalized to share accumulators when another sum is folded).
    is_binary_offset: bool,
}

/// Verifies that `agg_fn.func` is the built-in additive `SUM` aggregate by
/// delegating a probe to [`AggregateUDF::simplify_expr_op_literal`] and
/// extracting the built-in `COUNT` UDAF returned by `SUM` itself.
///
/// This avoids trusting `FunctionRegistry::udaf("sum" | "count")`, which
/// callers can override or alias to unrelated aggregates (e.g. aliasing `MAX`
/// as `count`).
fn resolve_verified_count_udaf(
    agg_fn: &AggregateFunction,
    col: &Column,
) -> Option<Arc<AggregateUDF>> {
    if agg_fn.func.name() != "sum" {
        return None;
    }
    let probe = agg_fn
        .func
        .simplify_expr_op_literal(
            agg_fn,
            &Expr::Column(col.clone()),
            Operator::Plus,
            &lit(1i64),
            true,
        )
        .ok()??;
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Plus,
        right,
    }) = probe
    else {
        return None;
    };
    let Expr::AggregateFunction(sum_out) = left.as_ref() else {
        return None;
    };
    if sum_out.func != agg_fn.func {
        return None;
    }
    let Expr::BinaryExpr(BinaryExpr {
        left: mul_left,
        op: Operator::Multiply,
        right: mul_right,
    }) = right.as_ref()
    else {
        return None;
    };
    if !matches!(
        mul_left.as_ref(),
        Expr::Literal(ScalarValue::Int64(Some(1)), _)
    ) {
        return None;
    }
    let count_expr = match mul_right.as_ref() {
        Expr::Cast(Cast { expr, .. }) => expr.as_ref(),
        other => other,
    };
    let Expr::AggregateFunction(count_out) = count_expr else {
        return None;
    };
    (count_out.func.name() == "count").then(|| Arc::clone(&count_out.func))
}

/// Unwraps a native 64-bit integer column or a lossless widening cast to
/// `Int64`/`UInt64` of a narrower integer column.
///
/// Narrow bare columns (e.g. `Int32` in `col + 1i32`) are intentionally
/// rejected because their binary arithmetic wraps/overflows in the narrow
/// width rather than the 64-bit `SUM` accumulator domain.
fn unwrap_widened_column(
    expr: &Expr,
    input_schema: &DFSchema,
) -> Option<(Column, DataType)> {
    match expr {
        Expr::Column(col) => {
            let dt = expr.get_type(input_schema).ok()?;
            matches!(dt, DataType::Int64 | DataType::UInt64).then_some((col.clone(), dt))
        }
        Expr::Cast(Cast { expr: inner, field }) => {
            let Expr::Column(col) = inner.as_ref() else {
                return None;
            };
            let src_dt = inner.get_type(input_schema).ok()?;
            let data_type = field.data_type();
            let lossless = matches!(
                (&src_dt, data_type),
                (
                    DataType::Int8 | DataType::Int16 | DataType::Int32,
                    DataType::Int64,
                ) | (
                    DataType::UInt8 | DataType::UInt16 | DataType::UInt32,
                    DataType::UInt64,
                )
            );
            lossless.then_some((col.clone(), src_dt))
        }
        _ => None,
    }
}

/// Extracts a safe constant offset from a literal scalar matching the sum's
/// accumulator domain, returning `None` if the literal is null, unsupported,
/// or could overflow `const * COUNT(col)`.
fn extract_safe_offset(
    scalar: &ScalarValue,
    sum_return_type: &DataType,
    op: Operator,
) -> Option<SafeOffset> {
    if scalar.is_null() {
        return None;
    }
    match sum_return_type {
        DataType::Int64 => {
            let v: i64 = match scalar {
                ScalarValue::Int8(Some(x)) => i64::from(*x),
                ScalarValue::Int16(Some(x)) => i64::from(*x),
                ScalarValue::Int32(Some(x)) => i64::from(*x),
                ScalarValue::Int64(Some(x)) => *x,
                _ => return None,
            };
            if v == i64::MIN || v.unsigned_abs() > i32::MAX as u64 {
                return None;
            }
            Some(SafeOffset::Signed(v))
        }
        DataType::UInt64 => {
            // Do not fold `col - c` for unsigned types since `col - c` could
            // underflow per row while `SUM(col) - c * COUNT(col)` would not.
            if op != Operator::Plus {
                return None;
            }
            let v: u64 = match scalar {
                ScalarValue::UInt8(Some(x)) => u64::from(*x),
                ScalarValue::UInt16(Some(x)) => u64::from(*x),
                ScalarValue::UInt32(Some(x)) => u64::from(*x),
                ScalarValue::UInt64(Some(x)) => *x,
                _ => return None,
            };
            if v > u32::MAX as u64 {
                return None;
            }
            Some(SafeOffset::Unsigned(v))
        }
        _ => None,
    }
}

/// Checks whether `expr` is a foldable `SUM(col +/- const)` aggregate or a
/// lossless widened `SUM(CAST(col AS Int64/UInt64))` that can share a
/// deduplicated `SUM(col)` accumulator.
fn match_foldable_sum(
    expr: &Expr,
    input_schema: &DFSchema,
    output_type: &DataType,
) -> Option<FoldableSum> {
    let Expr::AggregateFunction(agg_fn) = expr else {
        return None;
    };
    let AggregateFunction {
        func,
        params:
            AggregateFunctionParams {
                args,
                distinct,
                filter,
                order_by,
                null_treatment,
            },
    } = agg_fn;

    if *distinct
        || !order_by.is_empty()
        || null_treatment.is_some()
        || args.len() != 1
        || filter.as_ref().is_some_and(|f| f.is_volatile())
    {
        return None;
    }

    // Bare lossless widening `SUM(CAST(col AS Int64/UInt64))` can share the
    // canonical `SUM(col)` accumulator when another constant-offset SUM is
    // folded in the same aggregate, avoiding duplicate schema names.
    if let Expr::Cast(_) = &args[0] {
        let (col, src_dt) = unwrap_widened_column(&args[0], input_schema)?;
        let expected_sum_dt = match src_dt {
            DataType::Int8 | DataType::Int16 | DataType::Int32 => DataType::Int64,
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 => DataType::UInt64,
            _ => return None,
        };
        if &expected_sum_dt != output_type {
            return None;
        }
        let count_udaf = resolve_verified_count_udaf(agg_fn, &col)?;
        let offset = match expected_sum_dt {
            DataType::Int64 => SafeOffset::Signed(0),
            DataType::UInt64 => SafeOffset::Unsigned(0),
            _ => return None,
        };
        return Some(FoldableSum {
            sum_udaf: Arc::clone(func),
            count_udaf,
            col,
            op: Operator::Plus,
            offset,
            filter: filter.clone(),
            is_binary_offset: false,
        });
    }

    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &args[0] else {
        return None;
    };
    if !matches!(op, Operator::Plus | Operator::Minus) {
        return None;
    }

    // The binary arithmetic expression itself must evaluate in the exact 64-bit
    // integer accumulator domain (`Int64` or `UInt64`). Narrower integer
    // arithmetic (e.g. `Int32 + Int32`) can overflow/wrap differently from
    // `Int64`, and floating-point arithmetic is not distributive.
    let binary_dt = args[0].get_type(input_schema).ok()?;
    if !matches!(binary_dt, DataType::Int64 | DataType::UInt64)
        || &binary_dt != output_type
    {
        return None;
    }

    let (col, src_dt, scalar) = match (left.as_ref(), right.as_ref()) {
        (expr_side, Expr::Literal(scalar, _)) => {
            let (col, dt) = unwrap_widened_column(expr_side, input_schema)?;
            (col, dt, scalar)
        }
        (Expr::Literal(scalar, _), expr_side) if *op == Operator::Plus => {
            let (col, dt) = unwrap_widened_column(expr_side, input_schema)?;
            (col, dt, scalar)
        }
        _ => return None,
    };

    // Ensure `SUM(col)` produces the exact same return type as the original `SUM`.
    let expected_sum_dt = match src_dt {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            DataType::Int64
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            DataType::UInt64
        }
        _ => return None,
    };
    if &expected_sum_dt != output_type {
        return None;
    }

    let offset = extract_safe_offset(scalar, output_type, *op)?;
    let count_udaf = resolve_verified_count_udaf(agg_fn, &col)?;
    Some(FoldableSum {
        sum_udaf: Arc::clone(func),
        count_udaf,
        col,
        op: *op,
        offset,
        filter: filter.clone(),
        is_binary_offset: true,
    })
}

/// Quick syntactic check to bail out on aggregates with no candidate `sum(a +/- b)`
/// before touching the function registry or allocating.
fn has_candidate_sum_binary(aggr_expr: &[Expr]) -> bool {
    aggr_expr.iter().any(|expr| {
        matches!(
            expr,
            Expr::AggregateFunction(AggregateFunction {
                params: AggregateFunctionParams {
                    args,
                    distinct: false,
                    order_by,
                    null_treatment: None,
                    ..
                },
                ..
            }) if order_by.is_empty()
                && args.len() == 1
                && matches!(
                    &args[0],
                    Expr::BinaryExpr(BinaryExpr {
                        op: Operator::Plus | Operator::Minus,
                        ..
                    })
                )
        )
    })
}

enum OutputRecipe {
    Direct(usize),
    Folded {
        sum_idx: usize,
        count_idx: Option<usize>,
        op: Operator,
        offset: SafeOffset,
    },
}

impl OptimizerRule for FoldSumConstant {
    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Aggregate(aggregate) = plan else {
            return Ok(Transformed::no(plan));
        };

        if aggregate
            .group_expr
            .iter()
            .any(|e| matches!(e, Expr::GroupingSet(_)))
            || !has_candidate_sum_binary(&aggregate.aggr_expr)
        {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        }

        let group_len = aggregate.group_expr.len();
        let input_schema = aggregate.input.schema();
        let original_schema = Arc::clone(&aggregate.schema);

        let mut any_folded = false;
        let mut new_aggr_expr: Vec<Expr> = Vec::with_capacity(aggregate.aggr_expr.len());
        let mut aggr_index_map: HashMap<Expr, usize> =
            HashMap::with_capacity(aggregate.aggr_expr.len());
        let mut used_schema_names: HashSet<String> = (0..group_len)
            .map(|i| original_schema.field(i).name().clone())
            .collect();
        let mut recipes: Vec<OutputRecipe> =
            Vec::with_capacity(aggregate.aggr_expr.len());

        let mut intern_aggr = |expr: Expr| -> usize {
            if let Some(&idx) = aggr_index_map.get(&expr) {
                idx
            } else {
                let idx = new_aggr_expr.len();
                let schema_name = expr.schema_name().to_string();
                let stored = if used_schema_names.insert(schema_name) {
                    expr.clone()
                } else {
                    let alias = loop {
                        let candidate = config.alias_generator().next("__fold_sum_agg");
                        if used_schema_names.insert(candidate.clone()) {
                            break candidate;
                        }
                    };
                    expr.clone().alias(alias)
                };
                aggr_index_map.insert(expr, idx);
                new_aggr_expr.push(stored);
                idx
            }
        };

        for (i, expr) in aggregate.aggr_expr.iter().enumerate() {
            let output_type = original_schema.field(group_len + i).data_type();
            if let Some(folded) = match_foldable_sum(expr, input_schema, output_type) {
                if folded.is_binary_offset {
                    any_folded = true;
                }
                let sum_expr = Expr::AggregateFunction(AggregateFunction::new_udf(
                    folded.sum_udaf,
                    vec![Expr::Column(folded.col.clone())],
                    false,
                    folded.filter.clone(),
                    vec![],
                    None,
                ));
                let sum_idx = intern_aggr(sum_expr);

                let count_idx = if folded.offset.is_zero() {
                    None
                } else {
                    let count_expr = Expr::AggregateFunction(AggregateFunction::new_udf(
                        folded.count_udaf,
                        vec![Expr::Column(folded.col)],
                        false,
                        folded.filter,
                        vec![],
                        None,
                    ));
                    Some(intern_aggr(count_expr))
                };

                recipes.push(OutputRecipe::Folded {
                    sum_idx,
                    count_idx,
                    op: folded.op,
                    offset: folded.offset,
                });
            } else {
                let idx = intern_aggr(expr.clone());
                recipes.push(OutputRecipe::Direct(idx));
            }
        }

        if !any_folded {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        }

        let new_aggregate =
            Aggregate::try_new(aggregate.input, aggregate.group_expr, new_aggr_expr)?;
        let new_schema = Arc::clone(&new_aggregate.schema);

        let mut projection_expr = Vec::with_capacity(original_schema.fields().len());
        for i in 0..group_len {
            projection_expr.push(Expr::from(new_schema.qualified_field(i)));
        }

        for (i, recipe) in recipes.into_iter().enumerate() {
            let (qualifier, orig_field) = original_schema.qualified_field(group_len + i);
            let expr = match recipe {
                OutputRecipe::Direct(idx) => {
                    Expr::from(new_schema.qualified_field(group_len + idx))
                }
                OutputRecipe::Folded {
                    sum_idx,
                    count_idx,
                    op,
                    offset,
                } => {
                    let sum_col =
                        Expr::from(new_schema.qualified_field(group_len + sum_idx));
                    if let Some(c_idx) = count_idx {
                        let count_col =
                            Expr::from(new_schema.qualified_field(group_len + c_idx));
                        let scaled_count = match offset {
                            SafeOffset::Signed(c) => lit(c) * count_col,
                            SafeOffset::Unsigned(c) => {
                                lit(c)
                                    * Expr::Cast(Cast::new(
                                        Box::new(count_col),
                                        DataType::UInt64,
                                    ))
                            }
                        };
                        Expr::BinaryExpr(BinaryExpr::new(
                            Box::new(sum_col),
                            op,
                            Box::new(scaled_count),
                        ))
                    } else {
                        sum_col
                    }
                }
            };

            let expr = if expr.qualified_name()
                == (qualifier.cloned(), orig_field.name().clone())
            {
                expr
            } else {
                expr.alias_qualified(qualifier.cloned(), orig_field.name())
            };
            projection_expr.push(expr);
        }

        let projection = LogicalPlan::Projection(Projection::try_new(
            projection_expr,
            Arc::new(LogicalPlan::Aggregate(new_aggregate)),
        )?);

        Ok(Transformed::yes(projection))
    }

    fn name(&self) -> &str {
        "fold_sum_constant"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptimizerContext;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::logical_plan::table_scan;
    use datafusion_expr::registry::FunctionRegistry;
    use datafusion_expr::{HigherOrderUDF, ScalarUDF, WindowUDF, col, lit};
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::expr_fn::sum;
    use datafusion_functions_aggregate::sum::sum_udaf;
    use std::collections::HashSet;

    #[derive(Debug)]
    struct TestRegistry {
        sum: Arc<AggregateUDF>,
        count: Arc<AggregateUDF>,
    }

    impl TestRegistry {
        fn new() -> Self {
            Self {
                sum: sum_udaf(),
                count: count_udaf(),
            }
        }
    }

    impl FunctionRegistry for TestRegistry {
        fn udfs(&self) -> HashSet<String> {
            HashSet::new()
        }
        fn udf(&self, name: &str) -> Result<Arc<ScalarUDF>> {
            datafusion_common::plan_err!("no udf {name}")
        }
        fn udaf(&self, name: &str) -> Result<Arc<AggregateUDF>> {
            match name {
                "sum" => Ok(Arc::clone(&self.sum)),
                "count" => Ok(Arc::clone(&self.count)),
                _ => datafusion_common::plan_err!("no udaf {name}"),
            }
        }
        fn udwf(&self, name: &str) -> Result<Arc<WindowUDF>> {
            datafusion_common::plan_err!("no udwf {name}")
        }
        fn udafs(&self) -> HashSet<String> {
            ["sum".to_string(), "count".to_string()]
                .into_iter()
                .collect()
        }
        fn udwfs(&self) -> HashSet<String> {
            HashSet::new()
        }
        fn higher_order_function_names(&self) -> HashSet<String> {
            HashSet::new()
        }
        fn higher_order_function(&self, name: &str) -> Result<Arc<HigherOrderUDF>> {
            datafusion_common::plan_err!("no higher order fn {name}")
        }
        fn expr_planners(&self) -> Vec<Arc<dyn datafusion_expr::planner::ExprPlanner>> {
            vec![]
        }
    }

    struct TestOptimizerConfig {
        inner: OptimizerContext,
        registry: TestRegistry,
    }

    impl TestOptimizerConfig {
        fn new() -> Self {
            Self {
                inner: OptimizerContext::new().with_max_passes(1),
                registry: TestRegistry::new(),
            }
        }
    }

    impl OptimizerConfig for TestOptimizerConfig {
        fn query_execution_start_time(&self) -> Option<chrono::DateTime<chrono::Utc>> {
            self.inner.query_execution_start_time()
        }
        fn alias_generator(&self) -> &Arc<datafusion_common::alias::AliasGenerator> {
            self.inner.alias_generator()
        }
        fn options(&self) -> Arc<ConfigOptions> {
            self.inner.options()
        }
        fn function_registry(&self) -> Option<&dyn FunctionRegistry> {
            Some(&self.registry)
        }
    }

    fn apply_rule(plan: LogicalPlan) -> Result<LogicalPlan> {
        let rule = FoldSumConstant::new();
        let config = TestOptimizerConfig::new();
        Ok(rule.rewrite(plan, &config)?.data)
    }

    #[test]
    fn test_fold_multiple_sum_offsets_deduplicates_aggregates() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("g", DataType::Int32, false),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                vec![col("g")],
                vec![
                    sum(col("x")),
                    sum(col("x") + lit(1i64)),
                    sum(lit(2i64) + col("x")),
                    sum(col("x") - lit(3i64)),
                ],
            )?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());

        // Aggregate must only have 2 expressions: sum(t.x) and count(t.x)
        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection");
        };
        assert_eq!(agg.aggr_expr.len(), 2);
        assert!(format!("{optimized}").contains("Int64(1) * count(t.x)"));
        assert!(format!("{optimized}").contains("Int64(2) * count(t.x)"));
        assert!(format!("{optimized}").contains("Int64(3) * count(t.x)"));

        Ok(())
    }

    #[test]
    fn test_fold_sum_widened_cast_column() -> Result<()> {
        let schema = Schema::new(vec![Field::new("w", DataType::Int16, true)]);
        let scan = table_scan(Some("hits"), &schema, None)?;
        let plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![sum(Expr::Cast(Cast::new(
                    Box::new(col("w")),
                    DataType::Int64,
                )) + lit(1i64))],
            )?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());
        assert!(
            matches!(optimized, LogicalPlan::Projection(_)),
            "expected widened CAST(w AS Int64) + 1 to fold, got:\n{optimized}"
        );
        Ok(())
    }

    #[test]
    fn test_skip_overflow_risk_i64_constant() -> Result<()> {
        let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![sum(col("x") + lit(i64::MAX)), sum(col("x") - lit(i64::MIN))],
            )?
            .build()?;

        let optimized = apply_rule(plan.clone())?;
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_skip_unsigned_subtraction_and_non_finite_float() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("u", DataType::UInt32, true),
            Field::new("f", DataType::Float64, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    sum(col("u") - lit(1u32)),
                    sum(col("f") + lit(f64::NAN)),
                    sum(col("f") + lit(f64::INFINITY)),
                ],
            )?
            .build()?;

        let optimized = apply_rule(plan.clone())?;
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_skip_narrow_int32_overflow_boundary_and_rewrite_64bit() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("i32_col", DataType::Int32, true),
            Field::new("i16_col", DataType::Int16, true),
            Field::new("i64_col", DataType::Int64, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;

        // Narrow Int32 + Int32 (including i32::MIN / i32::MAX boundaries) must
        // NOT be rewritten because narrow intermediate overflow differs from Int64.
        let narrow_plan = scan
            .clone()
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    sum(col("i32_col") + lit(1i32)),
                    sum(col("i32_col") - lit(1i32)),
                    sum(col("i32_col") + lit(i32::MAX)),
                    sum(col("i32_col") - lit(i32::MIN)),
                ],
            )?
            .build()?;
        let optimized_narrow = apply_rule(narrow_plan.clone())?;
        assert_eq!(format!("{optimized_narrow}"), format!("{narrow_plan}"));

        // Native Int64 + c and widened CAST(Int16 AS Int64) + c ARE rewritten.
        let wide_plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    sum(col("i64_col") + lit(1i64)),
                    sum(
                        Expr::Cast(Cast::new(Box::new(col("i16_col")), DataType::Int64))
                            + lit(1i64),
                    ),
                ],
            )?
            .build()?;
        let orig_schema = Arc::clone(wide_plan.schema());
        let optimized_wide = apply_rule(wide_plan)?;
        assert_eq!(optimized_wide.schema().as_ref(), orig_schema.as_ref());
        assert!(matches!(optimized_wide, LogicalPlan::Projection(_)));
        Ok(())
    }

    #[test]
    fn test_skip_float64_due_to_non_distributivity() -> Result<()> {
        let schema = Schema::new(vec![Field::new("f", DataType::Float64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![sum(col("f") - lit(1.0f64)), sum(col("f") + lit(2.5f64))],
            )?
            .build()?;

        let optimized = apply_rule(plan.clone())?;
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_skip_volatile_filter() -> Result<()> {
        use datafusion_expr::{
            ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
        };

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct VolatileBoolUdf {
            signature: Signature,
        }

        impl ScalarUDFImpl for VolatileBoolUdf {
            fn name(&self) -> &str {
                "volatile_bool"
            }
            fn signature(&self) -> &Signature {
                &self.signature
            }
            fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
                Ok(DataType::Boolean)
            }
            fn invoke_with_args(
                &self,
                _args: ScalarFunctionArgs,
            ) -> Result<ColumnarValue> {
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
            }
        }

        let volatile_udf = ScalarUDF::from(VolatileBoolUdf {
            signature: Signature::exact(vec![], Volatility::Volatile),
        });
        let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;

        let volatile_sum = Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![col("x") + lit(1i64)],
            false,
            Some(Box::new(volatile_udf.call(vec![]))),
            vec![],
            None,
        ));
        let plan = scan
            .aggregate(Vec::<Expr>::new(), vec![volatile_sum])?
            .build()?;

        let optimized = apply_rule(plan.clone())?;
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_skip_grouping_sets() -> Result<()> {
        use datafusion_expr::GroupingSet;

        let schema = Schema::new(vec![
            Field::new("g1", DataType::Int32, true),
            Field::new("g2", DataType::Int32, true),
            Field::new("x", DataType::Int64, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let grouping_set = Expr::GroupingSet(GroupingSet::GroupingSets(vec![
            vec![col("g1")],
            vec![col("g2")],
        ]));
        let plan = scan
            .aggregate(vec![grouping_set], vec![sum(col("x") + lit(1i64))])?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan.clone())?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_fold_q29_ninety_sums_collapse_to_sum_and_count() -> Result<()> {
        let schema =
            Schema::new(vec![Field::new("ResolutionWidth", DataType::Int16, true)]);
        let scan = table_scan(Some("hits"), &schema, None)?;
        let width_col = col("\"ResolutionWidth\"");
        let mut aggrs = Vec::with_capacity(90);
        aggrs.push(sum(width_col.clone()));
        for c in 1i64..=89 {
            aggrs.push(sum(Expr::Cast(Cast::new(
                Box::new(width_col.clone()),
                DataType::Int64,
            )) + lit(c)));
        }
        let plan = scan.aggregate(Vec::<Expr>::new(), aggrs)?.build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());

        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection");
        };
        assert_eq!(
            agg.aggr_expr.len(),
            2,
            "90 Q29 SUM expressions must collapse to 1 SUM + 1 COUNT, got {}",
            agg.aggr_expr.len()
        );
        assert_eq!(proj.expr.len(), 90);
        Ok(())
    }

    #[test]
    fn test_fold_sum_with_filter_preserves_and_deduplicates_filter() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("flag", DataType::Boolean, true),
            Field::new("other", DataType::Boolean, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let f1 = Some(Box::new(col("flag")));
        let f2 = Some(Box::new(col("other")));
        let aggrs = vec![
            Expr::AggregateFunction(AggregateFunction::new_udf(
                sum_udaf(),
                vec![col("x") + lit(1i64)],
                false,
                f1.clone(),
                vec![],
                None,
            )),
            Expr::AggregateFunction(AggregateFunction::new_udf(
                sum_udaf(),
                vec![col("x") - lit(2i64)],
                false,
                f1,
                vec![],
                None,
            )),
            Expr::AggregateFunction(AggregateFunction::new_udf(
                sum_udaf(),
                vec![col("x") + lit(3i64)],
                false,
                f2,
                vec![],
                None,
            )),
        ];
        let plan = scan.aggregate(Vec::<Expr>::new(), aggrs)?.build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());

        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection");
        };
        // Two distinct filters -> 2 * (SUM + COUNT) = 4 aggregate expressions.
        assert_eq!(agg.aggr_expr.len(), 4);
        assert!(format!("{optimized}").contains("FILTER (WHERE t.flag)"));
        assert!(format!("{optimized}").contains("FILTER (WHERE t.other)"));
        Ok(())
    }

    #[test]
    fn test_skip_distinct_and_order_by() -> Result<()> {
        let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let distinct_sum = Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![col("x") + lit(1i64)],
            true,
            None,
            vec![],
            None,
        ));
        let ordered_sum = Expr::AggregateFunction(AggregateFunction::new_udf(
            sum_udaf(),
            vec![col("x") + lit(2i64)],
            false,
            None,
            vec![col("x").sort(true, true)],
            None,
        ));
        let plan = scan
            .aggregate(Vec::<Expr>::new(), vec![distinct_sum, ordered_sum])?
            .build()?;

        let optimized = apply_rule(plan.clone())?;
        assert_eq!(format!("{optimized}"), format!("{plan}"));
        Ok(())
    }

    #[test]
    fn test_fold_unsigned_addition_and_zero_offset() -> Result<()> {
        let schema = Schema::new(vec![
            Field::new("u", DataType::UInt32, true),
            Field::new("x", DataType::Int64, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![
                    sum(Expr::Cast(Cast::new(Box::new(col("u")), DataType::UInt64))
                        + lit(5u64)),
                    sum(col("x") + lit(0i64)),
                ],
            )?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());

        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection");
        };
        // sum(u), count(u), sum(x) — zero-offset sum(x + 0) must NOT add count(x)
        assert_eq!(agg.aggr_expr.len(), 3);
        assert!(format!("{optimized}").contains("CAST(count(t.u) AS UInt64)"));
        Ok(())
    }

    #[test]
    fn test_skip_custom_sum_and_ignore_poisoned_registry_count() -> Result<()> {
        use datafusion_expr::function::AccumulatorArgs;
        use datafusion_expr::{Accumulator, AggregateUDFImpl, Signature, Volatility};
        use datafusion_functions_aggregate::min_max::max_udaf;

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct CustomSumUdf {
            signature: Signature,
        }

        impl AggregateUDFImpl for CustomSumUdf {
            fn name(&self) -> &str {
                "sum"
            }
            fn signature(&self) -> &Signature {
                &self.signature
            }
            fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
                Ok(DataType::Int64)
            }
            fn accumulator(
                &self,
                _args: AccumulatorArgs,
            ) -> Result<Box<dyn Accumulator>> {
                datafusion_common::not_impl_err!("test stub")
            }
        }

        let schema = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;

        // 1. Custom UDAF named "sum" must NOT be folded.
        let custom_sum = Arc::new(AggregateUDF::from(CustomSumUdf {
            signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
        }));
        let custom_plan = scan
            .clone()
            .aggregate(
                Vec::<Expr>::new(),
                vec![Expr::AggregateFunction(AggregateFunction::new_udf(
                    custom_sum,
                    vec![col("x") - lit(1i64)],
                    false,
                    None,
                    vec![],
                    None,
                ))],
            )?
            .build()?;
        let optimized_custom = apply_rule(custom_plan.clone())?;
        assert_eq!(format!("{optimized_custom}"), format!("{custom_plan}"));

        // 2. Poisoned registry mapping "count" -> MAX must NOT affect built-in SUM.
        let poisoned_cfg = TestOptimizerConfig {
            inner: OptimizerContext::new().with_max_passes(1),
            registry: TestRegistry {
                sum: sum_udaf(),
                count: max_udaf(),
            },
        };
        let builtin_plan = scan
            .aggregate(Vec::<Expr>::new(), vec![sum(col("x") - lit(1i64))])?
            .build()?;
        let optimized_builtin = FoldSumConstant::new()
            .rewrite(builtin_plan, &poisoned_cfg)?
            .data;
        let rendered = format!("{optimized_builtin}");
        assert!(
            rendered.contains("count(t.x)") && !rendered.contains("max("),
            "expected built-in count, never poisoned registry max, got:\n{rendered}"
        );
        Ok(())
    }

    #[test]
    fn test_widened_cast_sum_and_count_no_duplicate_schema_names() -> Result<()> {
        let schema = Schema::new(vec![Field::new("w", DataType::Int16, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let cast_w = Expr::Cast(Cast::new(Box::new(col("w")), DataType::Int64));

        // SUM(CAST(w AS Int64)) alongside SUM(CAST(w AS Int64) - 1) must not
        // collide on "sum(t.w)" and should share a single SUM(w) + COUNT(w).
        let plan_sum = scan
            .clone()
            .aggregate(
                Vec::<Expr>::new(),
                vec![sum(cast_w.clone()), sum(cast_w.clone() - lit(1i64))],
            )?
            .build()?;
        let orig_sum_schema = Arc::clone(plan_sum.schema());
        let opt_sum = apply_rule(plan_sum)?;
        assert_eq!(opt_sum.schema().as_ref(), orig_sum_schema.as_ref());
        let LogicalPlan::Projection(proj) = &opt_sum else {
            panic!("expected Projection above Aggregate, got:\n{opt_sum}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection");
        };
        assert_eq!(agg.aggr_expr.len(), 2);

        // COUNT(CAST(w AS Int64)) alongside SUM(CAST(w AS Int64) - 1) must not
        // collide on "count(t.w)" when synthesizing COUNT(w).
        let count_cast_w = Expr::AggregateFunction(AggregateFunction::new_udf(
            count_udaf(),
            vec![cast_w.clone()],
            false,
            None,
            vec![],
            None,
        ));
        let plan_count = scan
            .aggregate(
                Vec::<Expr>::new(),
                vec![count_cast_w, sum(cast_w - lit(1i64))],
            )?
            .build()?;
        let orig_count_schema = Arc::clone(plan_count.schema());
        let opt_count = apply_rule(plan_count)?;
        assert_eq!(opt_count.schema().as_ref(), orig_count_schema.as_ref());
        Ok(())
    }

    #[test]
    fn test_group_field_name_and_alias_generator_collision_safety() -> Result<()> {
        // Table `t` has group columns literally named `"sum(t.w)"` and
        // `"__fold_sum_agg_1"`. Folding `SUM(w - 1)` must detect the unqualified
        // field-name collision with qualified group column `t."sum(t.w)"` AND
        // skip the already-occupied `"__fold_sum_agg_1"` alias.
        let schema = Schema::new(vec![
            Field::new("w", DataType::Int64, true),
            Field::new("sum(t.w)", DataType::Int64, true),
            Field::new("__fold_sum_agg_1", DataType::Int64, true),
        ]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(
                vec![
                    Expr::Column(Column::new(Some("t"), "sum(t.w)")),
                    Expr::Column(Column::new(Some("t"), "__fold_sum_agg_1")),
                ],
                vec![sum(col("w") - lit(1i64))],
            )?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());
        assert!(matches!(optimized, LogicalPlan::Projection(_)));
        Ok(())
    }
}
