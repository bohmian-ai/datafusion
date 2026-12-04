// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`FoldSumConstant`] rewrites `SUM(col + const)` and `SUM(col - const)`
//! into `SUM(col) + const * COUNT(col)` and `SUM(col) - const * COUNT(col)`,
//! deduplicating `SUM(col)` and `COUNT(col)` across aggregate expressions.

use std::collections::HashMap;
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
/// type semantics (signed integers with `|c| <= i32::MAX`, unsigned integers
/// for `+` only with `c <= u32::MAX`, and finite `Float64` constants).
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
    Float64(f64),
}

impl SafeOffset {
    fn is_zero(self) -> bool {
        match self {
            Self::Signed(v) => v == 0,
            Self::Unsigned(v) => v == 0,
            Self::Float64(v) => v == 0.0,
        }
    }
}

struct FoldableSum {
    col: Column,
    op: Operator,
    offset: SafeOffset,
    filter: Option<Box<Expr>>,
}

/// Unwraps a bare column or a lossless widening cast of a bare column whose
/// `SUM` return type matches the target type.
fn unwrap_widened_column(expr: &Expr, input_schema: &DFSchema) -> Option<(Column, DataType)> {
    match expr {
        Expr::Column(col) => {
            let dt = expr.get_type(input_schema).ok()?;
            Some((col.clone(), dt))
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
                ) | (DataType::Float32, DataType::Float64)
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
        DataType::Float64 => {
            let v: f64 = match scalar {
                ScalarValue::Float64(Some(x)) => *x,
                ScalarValue::Float32(Some(x)) => f64::from(*x),
                _ => return None,
            };
            if !v.is_finite() {
                return None;
            }
            Some(SafeOffset::Float64(v))
        }
        _ => None,
    }
}

/// Checks whether `expr` is a foldable `SUM(col +/- const)` aggregate.
fn match_foldable_sum(
    expr: &Expr,
    sum_udaf: &AggregateUDF,
    input_schema: &DFSchema,
    output_type: &DataType,
) -> Option<FoldableSum> {
    let Expr::AggregateFunction(AggregateFunction {
        func,
        params:
            AggregateFunctionParams {
                args,
                distinct,
                filter,
                order_by,
                null_treatment,
            },
    }) = expr
    else {
        return None;
    };

    if func.as_ref() != sum_udaf
        || *distinct
        || !order_by.is_empty()
        || null_treatment.is_some()
        || args.len() != 1
    {
        return None;
    }

    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = &args[0] else {
        return None;
    };
    if !matches!(op, Operator::Plus | Operator::Minus) {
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
        DataType::Float32 | DataType::Float64 => DataType::Float64,
        _ => return None,
    };
    if &expected_sum_dt != output_type {
        return None;
    }

    let offset = extract_safe_offset(scalar, output_type, *op)?;
    Some(FoldableSum {
        col,
        op: *op,
        offset,
        filter: filter.clone(),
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

        if !has_candidate_sum_binary(&aggregate.aggr_expr) {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        }

        let Some(registry) = config.function_registry() else {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        };
        let (Ok(sum_udaf), Ok(count_udaf)) =
            (registry.udaf("sum"), registry.udaf("count"))
        else {
            return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
        };

        let group_len = aggregate.group_expr.len();
        let input_schema = aggregate.input.schema();
        let original_schema = Arc::clone(&aggregate.schema);

        let mut any_folded = false;
        let mut new_aggr_expr: Vec<Expr> = Vec::with_capacity(aggregate.aggr_expr.len());
        let mut aggr_index_map: HashMap<Expr, usize> =
            HashMap::with_capacity(aggregate.aggr_expr.len());
        let mut recipes: Vec<OutputRecipe> =
            Vec::with_capacity(aggregate.aggr_expr.len());

        let mut intern_aggr = |expr: Expr| -> usize {
            if let Some(&idx) = aggr_index_map.get(&expr) {
                idx
            } else {
                let idx = new_aggr_expr.len();
                aggr_index_map.insert(expr.clone(), idx);
                new_aggr_expr.push(expr);
                idx
            }
        };

        for (i, expr) in aggregate.aggr_expr.iter().enumerate() {
            let output_type = original_schema.field(group_len + i).data_type();
            if let Some(folded) =
                match_foldable_sum(expr, &sum_udaf, input_schema, output_type)
            {
                any_folded = true;
                let sum_expr = Expr::AggregateFunction(AggregateFunction::new_udf(
                    Arc::clone(&sum_udaf),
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
                        Arc::clone(&count_udaf),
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
                            SafeOffset::Float64(c) => {
                                lit(c)
                                    * Expr::Cast(Cast::new(
                                        Box::new(count_col),
                                        DataType::Float64,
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
            ["sum".to_string(), "count".to_string()].into_iter().collect()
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
        fn expr_planners(
            &self,
        ) -> Vec<Arc<dyn datafusion_expr::planner::ExprPlanner>> {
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
        fn query_execution_start_time(
            &self,
        ) -> Option<chrono::DateTime<chrono::Utc>> {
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
                vec![sum(
                    Expr::Cast(Cast::new(Box::new(col("w")), DataType::Int64))
                        + lit(1i64),
                )],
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
    fn test_fold_float64_finite_constant() -> Result<()> {
        let schema = Schema::new(vec![Field::new("f", DataType::Float64, true)]);
        let scan = table_scan(Some("t"), &schema, None)?;
        let plan = scan
            .aggregate(Vec::<Expr>::new(), vec![sum(col("f") + lit(2.5f64))])?
            .build()?;

        let orig_schema = Arc::clone(plan.schema());
        let optimized = apply_rule(plan)?;
        assert_eq!(optimized.schema().as_ref(), orig_schema.as_ref());
        assert!(matches!(optimized, LogicalPlan::Projection(_)));
        Ok(())
    }
}
