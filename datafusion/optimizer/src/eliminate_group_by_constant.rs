// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`EliminateGroupByConstant`] removes constant and functionally redundant
//! expressions from `GROUP BY` clause
use crate::optimizer::ApplyOrder;
use crate::{OptimizerConfig, OptimizerRule};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{Column, DFSchema, Result};
use datafusion_expr::{
    Aggregate, Expr, ExprSchemable, LogicalPlan, Projection, Volatility,
};

/// Optimizer rule that removes constant expressions from `GROUP BY` clause
/// and places additional projection on top of aggregation, to preserve
/// original schema
#[derive(Default, Debug)]
pub struct EliminateGroupByConstant {}

impl EliminateGroupByConstant {
    pub fn new() -> Self {
        Self {}
    }
}

impl OptimizerRule for EliminateGroupByConstant {
    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        match plan {
            LogicalPlan::Aggregate(aggregate) => {
                // Only rewrite single grouping sets; never strip expressions
                // when GROUPING SETS / ROLLUP / CUBE is present.
                if aggregate
                    .group_expr
                    .iter()
                    .any(|e| matches!(e, Expr::GroupingSet(_)))
                {
                    return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
                }

                // Collect constant expressions projected directly below the
                // aggregate so `GROUP BY const_col, real_col` can also be
                // reduced to `GROUP BY real_col`.
                let empty_columns: HashSet<&Column> = HashSet::new();
                let input_schema = aggregate.input.schema();
                let projected_constants: HashMap<Column, Expr> =
                    if let LogicalPlan::Projection(proj) = aggregate.input.as_ref() {
                        proj.expr
                            .iter()
                            .enumerate()
                            .filter_map(|(i, expr)| {
                                let unwrapped = unwrap_aliases(expr);
                                let (qualifier, field) = proj.schema.qualified_field(i);
                                if is_exact_grouping_type(field.data_type())
                                    && is_deterministic_of(
                                        unwrapped,
                                        &empty_columns,
                                        proj.input.schema(),
                                    )
                                {
                                    Some((
                                        Column::from((qualifier, field)),
                                        unwrapped.clone(),
                                    ))
                                } else {
                                    None
                                }
                            })
                            .collect()
                    } else {
                        HashMap::new()
                    };

                // Collect non-constant bare column references in GROUP BY.
                let mut group_by_columns: HashSet<&Column> = aggregate
                    .group_expr
                    .iter()
                    .filter_map(|expr| match expr {
                        Expr::Column(c) if !projected_constants.contains_key(c) => {
                            Some(c)
                        }
                        _ => None,
                    })
                    .collect();

                // Also detect functional dependencies projected directly below
                // the aggregate (e.g. `Projection(a, a - 1 AS a1)` followed by
                // `GROUP BY a, a1`), rewriting them in terms of the preserved
                // bare GROUP BY columns.
                let projected_functional_deps: HashMap<Column, Expr> =
                    if let LogicalPlan::Projection(proj) = aggregate.input.as_ref() {
                        let proj_input_schema = proj.input.schema();
                        // Map each bare source column that is passed through into
                        // `group_by_columns` to its projected output column name.
                        let mut src_to_group_col: HashMap<&Column, Column> =
                            HashMap::new();
                        for (i, expr) in proj.expr.iter().enumerate() {
                            if let Expr::Column(src_col) = unwrap_aliases(expr) {
                                let (qualifier, field) = proj.schema.qualified_field(i);
                                let out_col = Column::from((qualifier, field));
                                if group_by_columns.contains(&out_col) {
                                    src_to_group_col.entry(src_col).or_insert(out_col);
                                }
                            }
                        }
                        if src_to_group_col.is_empty() {
                            HashMap::new()
                        } else {
                            let src_keys: HashSet<&Column> =
                                src_to_group_col.keys().copied().collect();
                            proj.expr
                                .iter()
                                .enumerate()
                                .filter_map(|(i, expr)| {
                                    let unwrapped = unwrap_aliases(expr);
                                    if matches!(unwrapped, Expr::Column(_)) {
                                        return None;
                                    }
                                    let (qualifier, field) =
                                        proj.schema.qualified_field(i);
                                    let out_col = Column::from((qualifier, field));
                                    if !group_by_columns.contains(&out_col)
                                        || !is_exact_grouping_type(field.data_type())
                                        || !is_deterministic_of(
                                            unwrapped,
                                            &src_keys,
                                            proj_input_schema,
                                        )
                                    {
                                        return None;
                                    }
                                    let rewritten = unwrapped
                                        .clone()
                                        .transform_up(|node| match node {
                                            Expr::Column(c) => {
                                                if let Some(mapped) =
                                                    src_to_group_col.get(&c)
                                                {
                                                    Ok(Transformed::yes(Expr::Column(
                                                        mapped.clone(),
                                                    )))
                                                } else {
                                                    Ok(Transformed::no(Expr::Column(c)))
                                                }
                                            }
                                            other => Ok(Transformed::no(other)),
                                        })
                                        .ok()?
                                        .data;
                                    Some((out_col, rewritten))
                                })
                                .collect()
                        }
                    } else {
                        HashMap::new()
                    };

                // Columns eliminated via `projected_functional_deps` will not be
                // present in the simplified aggregate's output, so do not allow
                // other GROUP BY expressions to depend on them.
                if !projected_functional_deps.is_empty() {
                    group_by_columns
                        .retain(|c| !projected_functional_deps.contains_key(*c));
                }

                let replacement_exprs: Vec<Option<Expr>> = aggregate
                    .group_expr
                    .iter()
                    .map(|expr| match expr {
                        Expr::Column(c) => projected_constants
                            .get(c)
                            .or_else(|| projected_functional_deps.get(c))
                            .cloned(),
                        _ if is_redundant_group_expr(
                            expr,
                            &group_by_columns,
                            input_schema,
                        ) =>
                        {
                            Some(expr.clone())
                        }
                        _ => None,
                    })
                    .collect();
                let redundant_count =
                    replacement_exprs.iter().filter(|r| r.is_some()).count();
                // Return now if no simplification can be done. We also bail out
                // if applying the optimization would eliminate all of the
                // grouping expressions (e.g., GROUP BY on only constant
                // expressions): this would turn a grouped aggregate into an
                // ungrouped aggregate, which changes query semantics (grouped
                // aggregates produce an empty result set on an empty input,
                // whereas ungrouped aggregates return a single row).
                if redundant_count == 0 || redundant_count == aggregate.group_expr.len() {
                    return Ok(Transformed::no(LogicalPlan::Aggregate(aggregate)));
                }

                let original_schema = Arc::clone(&aggregate.schema);
                let required = aggregate
                    .group_expr
                    .iter()
                    .zip(&replacement_exprs)
                    .filter(|(_, repl)| repl.is_none())
                    .map(|(expr, _)| expr.clone())
                    .collect();
                let simplified_aggregate =
                    Aggregate::try_new(aggregate.input, required, aggregate.aggr_expr)?;
                let simplified_schema = Arc::clone(&simplified_aggregate.schema);

                // Refer to the output columns of the simplified aggregate by
                // position. Do not re-plan the original group expressions on top
                // of it: an expression can refer to an input column through a
                // name that the aggregate output does not carry, so a rebuilt
                // projection does not always resolve. A redundant expression
                // refers only to constants or bare GROUP BY columns, which the
                // simplified aggregate outputs unchanged.
                let mut projection_expr =
                    Vec::with_capacity(original_schema.fields().len());
                let mut next_output = 0;
                for (i, repl) in replacement_exprs.into_iter().enumerate() {
                    let (qualifier, field) = original_schema.qualified_field(i);
                    let expr = if let Some(const_or_redundant) = repl {
                        const_or_redundant
                    } else {
                        let column =
                            Expr::from(simplified_schema.qualified_field(next_output));
                        next_output += 1;
                        column
                    };
                    let expr = if expr.qualified_name()
                        == (qualifier.cloned(), field.name().clone())
                    {
                        expr
                    } else {
                        expr.alias_qualified(qualifier.cloned(), field.name())
                    };
                    projection_expr.push(expr);
                }
                for i in next_output..simplified_schema.fields().len() {
                    projection_expr
                        .push(Expr::from(simplified_schema.qualified_field(i)));
                }

                let projection = LogicalPlan::Projection(Projection::try_new(
                    projection_expr,
                    Arc::new(LogicalPlan::Aggregate(simplified_aggregate)),
                )?);

                Ok(Transformed::yes(projection))
            }
            _ => Ok(Transformed::no(plan)),
        }
    }

    fn name(&self) -> &str {
        "eliminate_group_by_constant"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }
}

/// Strips any outer [`Expr::Alias`] wrappers from `expr`.
fn unwrap_aliases(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = alias.expr.as_ref();
    }
    expr
}

/// Returns `true` if `dt` has exact value equality where equal `GROUP BY` keys
/// cannot produce distinct results under a deterministic function.
///
/// Floating-point types are excluded because `-0.0` and `+0.0` compare equal
/// in SQL `GROUP BY` yet can diverge under deterministic operations such as
/// `1.0 / x` (`-inf` vs `+inf`).
fn is_exact_grouping_type(dt: &DataType) -> bool {
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => false,
        DataType::Dictionary(_, value_type) => is_exact_grouping_type(value_type),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::Map(f, _)
        | DataType::RunEndEncoded(_, f) => is_exact_grouping_type(f.data_type()),
        DataType::Struct(fields) => {
            fields.iter().all(|f| is_exact_grouping_type(f.data_type()))
        }
        DataType::Union(fields, _) => fields
            .iter()
            .all(|(_, f)| is_exact_grouping_type(f.data_type())),
        _ => true,
    }
}

/// Checks if a GROUP BY expression is redundant (can be removed without
/// changing grouping semantics). An expression is redundant if it is a
/// deterministic function of constants and exact-equality columns already
/// present as bare column references in the GROUP BY, and its own result type
/// also has exact grouping equality (so float normalization such as `-0.0` ->
/// `+0.0` is never bypassed).
fn is_redundant_group_expr(
    expr: &Expr,
    group_by_columns: &HashSet<&Column>,
    input_schema: &DFSchema,
) -> bool {
    // Bare column references are never redundant - they define the grouping
    if matches!(expr, Expr::Column(_)) {
        return false;
    }
    expr.get_type(input_schema)
        .is_ok_and(|dt| is_exact_grouping_type(&dt))
        && is_deterministic_of(expr, group_by_columns, input_schema)
}

/// Returns true if `expr` is a deterministic expression whose only column
/// references are contained in `known_columns` and have exact grouping types.
fn is_deterministic_of(
    expr: &Expr,
    known_columns: &HashSet<&Column>,
    input_schema: &DFSchema,
) -> bool {
    match expr {
        Expr::Alias(e) => is_deterministic_of(&e.expr, known_columns, input_schema),
        Expr::Column(c) => {
            known_columns.contains(c)
                && input_schema
                    .field_with_name(c.relation.as_ref(), &c.name)
                    .is_ok_and(|f| is_exact_grouping_type(f.data_type()))
        }
        Expr::Literal(_, _) => true,
        Expr::BinaryExpr(e) => {
            is_deterministic_of(&e.left, known_columns, input_schema)
                && is_deterministic_of(&e.right, known_columns, input_schema)
        }
        Expr::ScalarFunction(e) => {
            matches!(
                e.func.signature().volatility,
                Volatility::Immutable | Volatility::Stable
            ) && e
                .args
                .iter()
                .all(|arg| is_deterministic_of(arg, known_columns, input_schema))
        }
        Expr::Cast(e) => is_deterministic_of(&e.expr, known_columns, input_schema),
        Expr::TryCast(e) => is_deterministic_of(&e.expr, known_columns, input_schema),
        Expr::Negative(e)
        | Expr::Not(e)
        | Expr::IsNull(e)
        | Expr::IsNotNull(e)
        | Expr::IsTrue(e)
        | Expr::IsFalse(e)
        | Expr::IsUnknown(e)
        | Expr::IsNotTrue(e)
        | Expr::IsNotFalse(e)
        | Expr::IsNotUnknown(e) => is_deterministic_of(e, known_columns, input_schema),
        Expr::Case(case) => {
            case.expr
                .as_ref()
                .is_none_or(|e| is_deterministic_of(e, known_columns, input_schema))
                && case.when_then_expr.iter().all(|(w, t)| {
                    is_deterministic_of(w, known_columns, input_schema)
                        && is_deterministic_of(t, known_columns, input_schema)
                })
                && case
                    .else_expr
                    .as_ref()
                    .is_none_or(|e| is_deterministic_of(e, known_columns, input_schema))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptimizerContext;
    use crate::assert_optimized_plan_eq_snapshot;
    use crate::test::*;

    use arrow::datatypes::DataType;
    use datafusion_expr::expr::ScalarFunction;
    use datafusion_expr::{
        ColumnarValue, LogicalPlanBuilder, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, TypeSignature, col, lit,
    };

    use datafusion_functions_aggregate::expr_fn::count;

    use std::sync::Arc;

    macro_rules! assert_optimized_plan_equal {
        (
            $plan:expr,
            @ $expected:literal $(,)?
        ) => {{
            let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
            let rules: Vec<Arc<dyn crate::OptimizerRule + Send + Sync>> = vec![Arc::new(EliminateGroupByConstant::new())];
            assert_optimized_plan_eq_snapshot!(
                optimizer_ctx,
                rules,
                $plan,
                @ $expected,
            )
        }};
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct ScalarUDFMock {
        signature: Signature,
    }

    impl ScalarUDFMock {
        fn new_with_volatility(volatility: Volatility) -> Self {
            Self {
                signature: Signature::new(TypeSignature::Any(1), volatility),
            }
        }
    }

    impl ScalarUDFImpl for ScalarUDFMock {
        fn name(&self) -> &str {
            "scalar_fn_mock"
        }
        fn signature(&self) -> &Signature {
            &self.signature
        }
        fn return_type(&self, _args: &[DataType]) -> Result<DataType> {
            Ok(DataType::Int32)
        }
        fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
            unimplemented!()
        }
    }

    #[test]
    fn test_eliminate_gby_literal() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![col("a"), lit(1u32)], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Projection: test.a, UInt32(1), count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            TableScan: test
        ")
    }

    /// A required GROUP BY expression refers to an input column without the
    /// qualifier that the input schema gives it. `ExtractLeafExpressions`
    /// creates such references when it moves an extraction projection below a
    /// `SubqueryAlias`. The rule must keep the plan valid.
    #[test]
    fn test_eliminate_with_unqualified_reference_to_qualified_input() -> Result<()> {
        let input = LogicalPlanBuilder::from(test_table_scan()?)
            .alias("m")?
            .build()?;
        let plan = LogicalPlan::Aggregate(Aggregate::try_new(
            Arc::new(input),
            vec![
                Expr::Column(Column::new_unqualified("b")).alias("k"),
                col("m.a"),
                col("m.a") + lit(1u32),
            ],
            vec![count(col("m.c"))],
        )?);

        assert_optimized_plan_equal!(plan, @r"
        Projection: k, m.a, m.a + UInt32(1), count(m.c)
          Aggregate: groupBy=[[b AS k, m.a]], aggr=[[count(m.c)]]
            SubqueryAlias: m
              TableScan: test
        ")
    }

    #[test]
    fn test_no_op_only_constant_with_aggregate() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![lit("test"), lit(123u32)], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r#"
        Aggregate: groupBy=[[Utf8("test"), UInt32(123)]], aggr=[[count(test.c)]]
          TableScan: test
        "#)
    }

    #[test]
    fn test_no_op_no_constants() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![col("a"), col("b")], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Aggregate: groupBy=[[test.a, test.b]], aggr=[[count(test.c)]]
          TableScan: test
        ")
    }

    #[test]
    fn test_no_op_only_constant() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![lit(123u32)], Vec::<Expr>::new())?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Aggregate: groupBy=[[UInt32(123)]], aggr=[[]]
          TableScan: test
        ")
    }

    #[test]
    fn test_eliminate_constant_with_alias() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(
                vec![lit(123u32).alias("const"), col("a")],
                vec![count(col("c"))],
            )?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Projection: UInt32(123) AS const, test.a, count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            TableScan: test
        ")
    }

    #[test]
    fn test_eliminate_scalar_fn_with_constant_arg() -> Result<()> {
        let udf = ScalarUDF::new_from_impl(ScalarUDFMock::new_with_volatility(
            Volatility::Immutable,
        ));
        let udf_expr =
            Expr::ScalarFunction(ScalarFunction::new_udf(udf.into(), vec![lit(123u32)]));
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![udf_expr, col("a")], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Projection: scalar_fn_mock(UInt32(123)), test.a, count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            TableScan: test
        ")
    }

    #[test]
    fn test_eliminate_deterministic_expr_of_group_by_column() -> Result<()> {
        let scan = test_table_scan()?;
        // GROUP BY a, a - 1, a - 2, a - 3  ->  GROUP BY a
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(
                vec![
                    col("a"),
                    col("a") - lit(1u32),
                    col("a") - lit(2u32),
                    col("a") - lit(3u32),
                ],
                vec![count(col("c"))],
            )?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Projection: test.a, test.a - UInt32(1), test.a - UInt32(2), test.a - UInt32(3), count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            TableScan: test
        ")
    }

    #[test]
    fn test_no_eliminate_independent_columns() -> Result<()> {
        // GROUP BY a, b - 1 should NOT eliminate b - 1 (b is not a group by column)
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![col("a"), col("b") - lit(1u32)], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Aggregate: groupBy=[[test.a, test.b - UInt32(1)]], aggr=[[count(test.c)]]
          TableScan: test
        ")
    }

    #[test]
    fn test_no_op_volatile_scalar_fn_with_constant_arg() -> Result<()> {
        let udf = ScalarUDF::new_from_impl(ScalarUDFMock::new_with_volatility(
            Volatility::Volatile,
        ));
        let udf_expr =
            Expr::ScalarFunction(ScalarFunction::new_udf(udf.into(), vec![lit(123u32)]));
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(vec![udf_expr, col("a")], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Aggregate: groupBy=[[scalar_fn_mock(UInt32(123)), test.a]], aggr=[[count(test.c)]]
          TableScan: test
        ")
    }

    #[test]
    fn test_eliminate_projected_constant_group_key() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .project(vec![lit(1i64).alias("k"), col("a"), col("c")])?
            .aggregate(vec![col("k"), col("a")], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Projection: Int64(1) AS k, test.a, count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            Projection: Int64(1) AS k, test.a, test.c
              TableScan: test
        ")
    }

    #[test]
    fn test_no_op_only_projected_constant_group_key() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .project(vec![lit(1i64).alias("k"), col("c")])?
            .aggregate(vec![col("k")], vec![count(col("c"))])?
            .build()?;

        assert_optimized_plan_equal!(plan, @r"
        Aggregate: groupBy=[[k]], aggr=[[count(test.c)]]
          Projection: Int64(1) AS k, test.c
            TableScan: test
        ")
    }

    #[test]
    fn test_eliminate_string_and_null_literals_preserves_schema() -> Result<()> {
        use datafusion_common::ScalarValue;

        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(
                vec![
                    lit(1i64),
                    lit("foo"),
                    Expr::Literal(ScalarValue::Null, None),
                    col("a"),
                ],
                vec![count(col("c"))],
            )?
            .build()?;
        let expected_schema = Arc::clone(plan.schema());

        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan.clone(),
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized.schema().as_arrow(), expected_schema.as_arrow());
        assert_eq!(
            optimized.schema().iter().collect::<Vec<_>>(),
            expected_schema.iter().collect::<Vec<_>>()
        );

        assert_optimized_plan_equal!(plan, @r#"
        Projection: Int64(1), Utf8("foo"), NULL, test.a, count(test.c)
          Aggregate: groupBy=[[test.a]], aggr=[[count(test.c)]]
            TableScan: test
        "#)
    }

    #[test]
    fn test_no_op_grouping_sets_rollup_cube() -> Result<()> {
        use datafusion_expr::GroupingSet;

        for grouping_set in [
            GroupingSet::GroupingSets(vec![vec![lit(1i64), col("a")], vec![col("a")]]),
            GroupingSet::Rollup(vec![lit(1i64), col("a")]),
            GroupingSet::Cube(vec![lit(1i64), col("a")]),
        ] {
            let scan = test_table_scan()?;
            let plan = LogicalPlanBuilder::from(scan)
                .aggregate(vec![Expr::GroupingSet(grouping_set)], vec![count(col("c"))])?
                .build()?;
            let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
            let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
                vec![Arc::new(EliminateGroupByConstant::new())];
            let optimized = crate::Optimizer::with_rules(rules).optimize(
                plan.clone(),
                &optimizer_ctx,
                |_, _| {},
            )?;
            assert_eq!(optimized, plan);
        }
        Ok(())
    }

    #[test]
    fn test_eliminate_q35_cast_arithmetic_group_by() -> Result<()> {
        use arrow::datatypes::{Field, Schema};
        use datafusion_expr::{Cast, logical_plan::table_scan};

        // ClickBench Q35 shape: ClientIP (Int32), ClientIP - 1, ClientIP - 2, ClientIP - 3
        let schema = Schema::new(vec![Field::new("ClientIP", DataType::Int32, false)]);
        let client_ip = col("\"ClientIP\"");
        let ip_i64 = Expr::Cast(Cast::new(Box::new(client_ip.clone()), DataType::Int64));
        let plan = table_scan(Some("hits"), &schema, None)?
            .aggregate(
                vec![
                    client_ip,
                    ip_i64.clone() - lit(1i64),
                    ip_i64.clone() - lit(2i64),
                    ip_i64 - lit(3i64),
                ],
                vec![count(lit(1i64))],
            )?
            .build()?;

        let expected_schema = Arc::clone(plan.schema());
        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan,
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized.schema().as_arrow(), expected_schema.as_arrow());
        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection, got:\n{optimized}");
        };
        assert_eq!(
            agg.group_expr.len(),
            1,
            "Q35 should collapse 4 GROUP BY keys to 1 (ClientIP), got:\n{optimized}"
        );
        Ok(())
    }

    #[test]
    fn test_eliminate_projected_functional_dependency_group_key() -> Result<()> {
        let scan = test_table_scan()?;
        let plan = LogicalPlanBuilder::from(scan)
            .project(vec![
                col("a").alias("ip"),
                (col("a") - lit(1u32)).alias("ip1"),
                (col("a") - lit(2u32)).alias("ip2"),
                col("c"),
            ])?
            .aggregate(vec![col("ip"), col("ip1"), col("ip2")], vec![count(col("c"))])?
            .build()?;

        let expected_schema = Arc::clone(plan.schema());
        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan,
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized.schema().as_arrow(), expected_schema.as_arrow());
        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection, got:\n{optimized}");
        };
        assert_eq!(agg.group_expr.len(), 1);
        assert_eq!(agg.group_expr[0], col("ip"));
        Ok(())
    }

    #[test]
    fn test_no_eliminate_float_functional_dependency() -> Result<()> {
        use arrow::datatypes::{Field, Schema};
        use datafusion_expr::logical_plan::table_scan;

        // Floating-point `-0.0` and `+0.0` compare equal in GROUP BY but can
        // diverge under `1.0 / f` (`-inf` vs `+inf`), so `1.0 / f` must NOT be
        // eliminated from GROUP BY.
        let schema = Schema::new(vec![
            Field::new("f", DataType::Float64, true),
            Field::new("c", DataType::Int64, true),
        ]);
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(
                vec![col("f"), lit(1.0f64) / col("f")],
                vec![count(col("c"))],
            )?
            .build()?;

        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan.clone(),
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized, plan);
        Ok(())
    }

    #[test]
    fn test_eliminate_case_and_is_null_functional_dependency() -> Result<()> {
        use datafusion_expr::when;

        let scan = test_table_scan()?;
        let case_expr = when(col("a").is_null(), lit(0u32))
            .otherwise(col("a"))?;
        let plan = LogicalPlanBuilder::from(scan)
            .aggregate(
                vec![col("a"), col("a").is_null(), case_expr],
                vec![count(col("c"))],
            )?
            .build()?;

        let expected_schema = Arc::clone(plan.schema());
        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan,
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized.schema().as_arrow(), expected_schema.as_arrow());
        let LogicalPlan::Projection(proj) = &optimized else {
            panic!("expected Projection above Aggregate, got:\n{optimized}");
        };
        let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
            panic!("expected Aggregate under Projection, got:\n{optimized}");
        };
        assert_eq!(agg.group_expr.len(), 1);
        Ok(())
    }

    #[test]
    fn test_no_eliminate_union_or_run_end_encoded_with_float_leaf() -> Result<()> {
        use arrow::datatypes::{Field, Schema, UnionFields, UnionMode};
        use datafusion_expr::logical_plan::table_scan;

        let union_dt = DataType::Union(
            UnionFields::try_new(
                vec![0, 1],
                vec![
                    Field::new("i", DataType::Int32, true),
                    Field::new("f", DataType::Float64, true),
                ],
            )?,
            UnionMode::Dense,
        );
        let ree_dt = DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new("values", DataType::Float32, true)),
        );
        assert!(!is_exact_grouping_type(&union_dt));
        assert!(!is_exact_grouping_type(&ree_dt));

        let schema = Schema::new(vec![
            Field::new("u", union_dt, true),
            Field::new("r", ree_dt, true),
            Field::new("c", DataType::Int64, true),
        ]);
        let plan = table_scan(Some("t"), &schema, None)?
            .aggregate(
                vec![col("u"), col("u").is_null(), col("r"), col("r").is_null()],
                vec![count(col("c"))],
            )?
            .build()?;

        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized = crate::Optimizer::with_rules(rules).optimize(
            plan.clone(),
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized, plan);
        Ok(())
    }

    #[test]
    fn test_no_eliminate_float_result_from_integer_group_key() -> Result<()> {
        use arrow::datatypes::{Field, Schema};
        use datafusion_expr::{Cast, logical_plan::table_scan};

        // `-CAST(i AS DOUBLE)` on integer `i = 0` normalizes `-0.0` -> `+0.0`
        // inside `GROUP BY`, so it must NOT be lifted above `Aggregate` (either
        // directly in `GROUP BY` or via a `Projection` below `Aggregate`).
        let schema = Schema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("c", DataType::Int64, true),
        ]);
        let neg_float_expr =
            -Expr::Cast(Cast::new(Box::new(col("i")), DataType::Float64));

        // Direct expression in GROUP BY
        let direct_plan = table_scan(Some("t"), &schema, None)?
            .aggregate(vec![col("i"), neg_float_expr.clone()], vec![count(col("c"))])?
            .build()?;
        let optimizer_ctx = OptimizerContext::new().with_max_passes(1);
        let rules: Vec<Arc<dyn OptimizerRule + Send + Sync>> =
            vec![Arc::new(EliminateGroupByConstant::new())];
        let optimized_direct = crate::Optimizer::with_rules(rules.clone()).optimize(
            direct_plan.clone(),
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized_direct, direct_plan);

        // Projected functional dependency below Aggregate
        let projected_plan = table_scan(Some("t"), &schema, None)?
            .project(vec![col("i"), neg_float_expr.alias("z"), col("c")])?
            .aggregate(vec![col("i"), col("z")], vec![count(col("c"))])?
            .build()?;
        let optimized_projected = crate::Optimizer::with_rules(rules).optimize(
            projected_plan.clone(),
            &optimizer_ctx,
            |_, _| {},
        )?;
        assert_eq!(optimized_projected, projected_plan);
        Ok(())
    }
}
