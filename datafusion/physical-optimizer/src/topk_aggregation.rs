// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! An optimizer rule that detects aggregate operations that could use a limited bucket count

use std::sync::Arc;

use crate::PhysicalOptimizerRule;
use arrow::compute::SortOptions;
use arrow::datatypes::DataType;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::{AggregateExec, AggregateMode, AggregateTopK};
use datafusion_physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion_physical_plan::execution_plan::{
    CardinalityEffect, ChildrenPropertiesMode, ReplaceChildrenOptions,
};
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use itertools::Itertools;

/// An optimizer rule that passes a `limit` hint to aggregations if the whole result is not needed
#[derive(Debug)]
pub struct TopKAggregation {}

impl TopKAggregation {
    /// Create a new `LimitAggregation`
    pub fn new() -> Self {
        Self {}
    }

    /// Push the bound into eligible aggregates to retain fewer groups; keep the
    /// sort to enforce the final ordering and row count.
    ///
    /// ```txt
    /// Before:
    /// Sort(fetch=K)
    ///   Aggregate
    ///     input
    ///
    /// After:
    /// Sort(fetch=K)
    ///   Aggregate(TopK(k))
    ///     input
    /// ```
    fn transform_sort(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
        let sort = plan.downcast_ref::<SortExec>()?;

        let children = sort.children();
        let child = children.into_iter().exactly_one().ok()?;
        let order = sort.properties().output_ordering()?;
        let order = order.iter().exactly_one().ok()?;
        let sort_options = order.options;
        let order = order.expr.downcast_ref::<Column>()?;
        let mut sort_col_name = order.name().to_string();
        let limit = sort.fetch()?;

        let mut cardinality_preserved = true;
        let closure = |plan: Arc<dyn ExecutionPlan>| {
            if !cardinality_preserved {
                return Ok(Transformed::no(plan));
            }
            if let Some(aggr) = plan.downcast_ref::<AggregateExec>() {
                match aggr
                    .clone()
                    .try_optimize_topk(limit, &sort_col_name, sort_options)
                {
                    None => cardinality_preserved = false,
                    Some(aggr) => return Ok(Transformed::yes(Arc::new(aggr.data))),
                }
            } else if let Some(proj) = plan.downcast_ref::<ProjectionExec>() {
                // track renames due to successive projections
                for proj_expr in proj.expr() {
                    let Some(src_col) = proj_expr.expr.downcast_ref::<Column>() else {
                        continue;
                    };
                    if proj_expr.alias == sort_col_name {
                        sort_col_name = src_col.name().to_string();
                    }
                }
            } else {
                // or we continue down through types that don't reduce cardinality
                match plan.cardinality_effect() {
                    CardinalityEffect::Equal | CardinalityEffect::GreaterEqual => {}
                    CardinalityEffect::Unknown | CardinalityEffect::LowerEqual => {
                        cardinality_preserved = false;
                    }
                }
            }
            Ok(Transformed::no(plan))
        };
        let child = Arc::clone(child).transform_down(closure).data().ok()?;
        let sort = SortExec::new(sort.expr().clone(), child)
            .with_fetch(sort.fetch())
            .with_preserve_partitioning(sort.preserve_partitioning());
        Some(Arc::new(sort))
    }
}

impl Default for TopKAggregation {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalOptimizerRule for TopKAggregation {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config.optimizer.enable_topk_aggregation {
            plan.transform_down(|plan| {
                Ok(if let Some(plan) = TopKAggregation::transform_sort(&plan) {
                    Transformed::yes(plan)
                } else {
                    Transformed::no(plan)
                })
            })
            .data()
        } else {
            Ok(plan)
        }
    }

    fn name(&self) -> &str {
        "LimitAggregation"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

// see `aggregate.slt` for tests

/// Returns `true` if `dt` is a primitive numeric type supported by fused Top-K
/// aggregate emission.
fn is_supported_topk_emission_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal128(_, _)
    )
}

/// Physical optimizer rule that pushes a single-column `SortExec(fetch: Some(k))`
/// Top-K bound into an underlying `Final` or `Single` [`AggregateExec`] for
/// fused Top-K group emission.
///
/// Unlike [`TopKAggregation`] (which rewrites `MIN`/`MAX` into a streaming
/// `PriorityMap`), this rule applies to *any* aggregate function (including
/// `COUNT`, `SUM`, `AVG`, `COUNT(DISTINCT)`) whose output is a primitive
/// numeric type. The [`SortExec`] remains in place above the aggregate to
/// enforce the global top-K and final ordering across partitions.
#[derive(Debug, Default)]
pub struct PushTopKIntoAggregate {}

impl PushTopKIntoAggregate {
    /// Creates a new [`PushTopKIntoAggregate`] rule.
    pub fn new() -> Self {
        Self {}
    }

    fn push_into_child(
        plan: Arc<dyn ExecutionPlan>,
        col_idx: usize,
        limit: usize,
        sort_options: SortOptions,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        if let Some(proj) = plan.downcast_ref::<ProjectionExec>() {
            let Some(proj_expr) = proj.expr().get(col_idx) else {
                return Ok(Transformed::no(plan));
            };
            let Some(src_col) = proj_expr.expr.downcast_ref::<Column>() else {
                return Ok(Transformed::no(plan));
            };
            let transformed = Self::push_into_child(
                Arc::clone(proj.input()),
                src_col.index(),
                limit,
                sort_options,
            )?;
            if transformed.transformed {
                return Ok(Transformed::yes(plan.replace_children(
                    vec![transformed.data],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
                )?));
            }
            return Ok(Transformed::no(plan));
        }

        if plan.downcast_ref::<CoalescePartitionsExec>().is_some()
            || plan.downcast_ref::<RepartitionExec>().is_some()
        {
            let children = plan.children();
            if children.len() != 1 {
                return Ok(Transformed::no(plan));
            }
            let transformed = Self::push_into_child(
                Arc::clone(children[0]),
                col_idx,
                limit,
                sort_options,
            )?;
            if transformed.transformed {
                return Ok(Transformed::yes(plan.replace_children(
                    vec![transformed.data],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
                )?));
            }
            return Ok(Transformed::no(plan));
        }

        if let Some(aggr) = plan.downcast_ref::<AggregateExec>() {
            if !matches!(
                aggr.mode(),
                AggregateMode::Final
                    | AggregateMode::FinalPartitioned
                    | AggregateMode::Single
                    | AggregateMode::SinglePartitioned
            ) {
                return Ok(Transformed::no(plan));
            }
            if !aggr.is_general_aggregation()
                || aggr.group_expr().is_empty()
                || aggr.group_expr().has_grouping_set()
            {
                return Ok(Transformed::no(plan));
            }
            let num_group_cols = aggr.group_expr().expr().len();
            if col_idx < num_group_cols {
                return Ok(Transformed::no(plan));
            }
            let aggr_idx = col_idx - num_group_cols;
            if aggr_idx >= aggr.aggr_expr().len() {
                return Ok(Transformed::no(plan));
            }
            let schema = aggr.schema();
            if col_idx >= schema.fields().len()
                || !is_supported_topk_emission_type(schema.field(col_idx).data_type())
            {
                return Ok(Transformed::no(plan));
            }

            let top_k = AggregateTopK {
                aggr_idx,
                descending: sort_options.descending,
                nulls_first: sort_options.nulls_first,
                limit,
            };
            if aggr.top_k_limit() == Some(top_k) {
                return Ok(Transformed::no(plan));
            }
            return Ok(Transformed::yes(Arc::new(
                aggr.clone().with_top_k_limit(Some(top_k)),
            )));
        }

        Ok(Transformed::no(plan))
    }

    fn transform_sort(
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        let Some(sort) = plan.downcast_ref::<SortExec>() else {
            return Ok(Transformed::no(plan));
        };
        let Some(limit) = sort.fetch() else {
            return Ok(Transformed::no(plan));
        };
        if limit == 0 || sort.expr().len() != 1 {
            return Ok(Transformed::no(plan));
        }
        let sort_expr = &sort.expr()[0];
        let Some(sort_col) = sort_expr.expr.downcast_ref::<Column>() else {
            return Ok(Transformed::no(plan));
        };
        let transformed = Self::push_into_child(
            Arc::clone(sort.input()),
            sort_col.index(),
            limit,
            sort_expr.options,
        )?;
        if transformed.transformed {
            Ok(Transformed::yes(plan.replace_children(
                vec![transformed.data],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep),
            )?))
        } else {
            Ok(Transformed::no(plan))
        }
    }
}

impl PhysicalOptimizerRule for PushTopKIntoAggregate {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config.optimizer.enable_topk_aggregation {
            plan.transform_down(Self::transform_sort).data()
        } else {
            Ok(plan)
        }
    }

    fn name(&self) -> &str {
        "PushTopKIntoAggregate"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{Field, Schema};
    use datafusion_physical_expr::PhysicalSortExpr;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::lit;
    use datafusion_physical_plan::aggregates::PhysicalGroupBy;
    use datafusion_physical_plan::empty::EmptyExec;
    use datafusion_physical_plan::filter::FilterExec;
    use datafusion_physical_plan::projection::ProjectionExpr;

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct TestCountUdf {
        signature: datafusion_expr::Signature,
    }

    impl TestCountUdf {
        fn into_udf() -> Arc<datafusion_expr::AggregateUDF> {
            Arc::new(datafusion_expr::AggregateUDF::new_from_impl(Self {
                signature: datafusion_expr::Signature::any(
                    1,
                    datafusion_expr::Volatility::Immutable,
                ),
            }))
        }
    }

    impl datafusion_expr::AggregateUDFImpl for TestCountUdf {
        fn name(&self) -> &str {
            "count"
        }

        fn signature(&self) -> &datafusion_expr::Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Int64)
        }

        fn accumulator(
            &self,
            _acc_args: datafusion_expr::function::AccumulatorArgs,
        ) -> Result<Box<dyn datafusion_expr::Accumulator>> {
            unreachable!("plan-only test")
        }
    }

    fn make_count_agg(
        mode: AggregateMode,
        input: Arc<dyn ExecutionPlan>,
    ) -> Arc<AggregateExec> {
        let schema = input.schema();
        let group_by = PhysicalGroupBy::new_single(vec![(
            Arc::new(Column::new("k", 0)),
            "k".into(),
        )]);
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(
                TestCountUdf::into_udf(),
                vec![Arc::new(Column::new("v", 1))],
            )
            .schema(Arc::clone(&schema))
            .alias("c")
            .build()
            .unwrap(),
        )];
        Arc::new(
            AggregateExec::try_new(mode, group_by, aggr_expr, vec![None], input, schema)
                .unwrap(),
        )
    }

    fn base_input() -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        Arc::new(EmptyExec::new(schema))
    }

    #[test]
    fn push_topk_direct_and_through_projection() -> Result<()> {
        let rule = PushTopKIntoAggregate::new();
        let config = ConfigOptions::default();

        // Direct SortExec(fetch=10, c DESC) -> AggregateExec(Single)
        let agg = make_count_agg(AggregateMode::Single, base_input());
        let sort_expr = PhysicalSortExpr::new(
            Arc::new(Column::new("c", 1)),
            SortOptions::new(true, false),
        );
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new([sort_expr].into(), agg).with_fetch(Some(10)));

        let optimized = rule.optimize(sort, &config)?;
        let child_agg = optimized.children()[0]
            .downcast_ref::<AggregateExec>()
            .expect("AggregateExec child");
        assert_eq!(
            child_agg.top_k_limit(),
            Some(AggregateTopK {
                aggr_idx: 0,
                descending: true,
                nulls_first: false,
                limit: 10,
            })
        );

        // Through column-reordering ProjectionExec: [c AS cnt, k AS key]
        // Also tests LIMIT 10 OFFSET 5 (SortExec.fetch = 15)
        let agg = make_count_agg(AggregateMode::FinalPartitioned, base_input());
        let proj: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            vec![
                ProjectionExpr::new(Arc::new(Column::new("c", 1)), "cnt"),
                ProjectionExpr::new(Arc::new(Column::new("k", 0)), "key"),
            ],
            agg,
        )?);
        let sort_expr = PhysicalSortExpr::new(
            Arc::new(Column::new("cnt", 0)),
            SortOptions::new(false, true),
        );
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new([sort_expr].into(), proj).with_fetch(Some(15)));

        let optimized = rule.optimize(sort, &config)?;
        let proj_child = optimized.children()[0];
        let child_agg = proj_child.children()[0]
            .downcast_ref::<AggregateExec>()
            .expect("AggregateExec grandchild");
        assert_eq!(
            child_agg.top_k_limit(),
            Some(AggregateTopK {
                aggr_idx: 0,
                descending: false,
                nulls_first: true,
                limit: 15,
            })
        );
        Ok(())
    }

    #[test]
    fn push_topk_blocked_by_filter_multicolumn_groupkey_and_partial() -> Result<()> {
        let rule = PushTopKIntoAggregate::new();
        let config = ConfigOptions::default();

        // 1. Blocked by FilterExec (HAVING)
        let agg = make_count_agg(AggregateMode::Single, base_input());
        let filter: Arc<dyn ExecutionPlan> =
            Arc::new(FilterExec::try_new(lit(true), agg)?);
        let sort_expr = PhysicalSortExpr::new(
            Arc::new(Column::new("c", 1)),
            SortOptions::new(true, false),
        );
        let sort: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new([sort_expr.clone()].into(), filter).with_fetch(Some(10)),
        );
        let opt = rule.optimize(sort, &config)?;
        let child_agg = opt.children()[0].children()[0]
            .downcast_ref::<AggregateExec>()
            .unwrap();
        assert_eq!(child_agg.top_k_limit(), None);

        // 2. Blocked by multi-column ORDER BY
        let agg = make_count_agg(AggregateMode::Single, base_input());
        let sort_expr2 = PhysicalSortExpr::new(
            Arc::new(Column::new("k", 0)),
            SortOptions::new(false, false),
        );
        let sort: Arc<dyn ExecutionPlan> = Arc::new(
            SortExec::new([sort_expr.clone(), sort_expr2.clone()].into(), agg)
                .with_fetch(Some(10)),
        );
        let opt = rule.optimize(sort, &config)?;
        assert_eq!(
            opt.children()[0]
                .downcast_ref::<AggregateExec>()
                .unwrap()
                .top_k_limit(),
            None
        );

        // 3. Blocked when ordering by group key column instead of aggregate column
        let agg = make_count_agg(AggregateMode::Single, base_input());
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new([sort_expr2].into(), agg).with_fetch(Some(10)));
        let opt = rule.optimize(sort, &config)?;
        assert_eq!(
            opt.children()[0]
                .downcast_ref::<AggregateExec>()
                .unwrap()
                .top_k_limit(),
            None
        );

        // 4. Blocked on Partial aggregate mode
        let agg = make_count_agg(AggregateMode::Partial, base_input());
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new([sort_expr].into(), agg).with_fetch(Some(10)));
        let opt = rule.optimize(sort, &config)?;
        assert_eq!(
            opt.children()[0]
                .downcast_ref::<AggregateExec>()
                .unwrap()
                .top_k_limit(),
            None
        );

        Ok(())
    }
}
