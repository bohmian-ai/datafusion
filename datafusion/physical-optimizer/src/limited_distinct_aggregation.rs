// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Stop unordered DISTINCT aggregation once enough groups have been found.

use std::sync::Arc;

use datafusion_physical_plan::aggregates::AggregateExec;
use datafusion_physical_plan::limit::{GlobalLimitExec, LocalLimitExec};
use datafusion_physical_plan::projection::ProjectionExec;
use datafusion_physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, ExecutionPlanProperties,
    ReplaceChildrenOptions,
};

use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};

use crate::PhysicalOptimizerRule;

/// Pushes a soft limit into unordered DISTINCT aggregations. For
/// `SELECT DISTINCT a FROM t LIMIT 10`, any ten distinct values are sufficient:
/// later rows cannot change the groups already found. The same reasoning applies
/// to `GROUP BY a` without aggregate expressions. Aggregates such as `SUM` need
/// every row in each group.
///
/// Each partial stage can also stop after finding ten distinct keys: those keys
/// remain distinct in the final stage, even if other partitions contribute
/// duplicates.
///
/// Before:
///
/// ```txt
/// Limit(10)
///   Aggregate(Final, a)
///     Aggregate(Partial, a)
///       Scan
/// ```
///
/// After:
///
/// ```txt
/// Limit(10)
///   Aggregate(Final, a, soft_limit=10)
///     Aggregate(Partial, a, soft_limit=10)
///       Scan
/// ```
///
/// # What this rule assumes
///
/// This rule assumes the logical aggregate only have one shape showed below, this
/// is what the current physical planning produces.
///
/// ```txt
/// Limit
///   AggregateExec(mode=Final)
///     AggregateExec(mode=Partial)
/// ```
///
/// If future changes or extensions produce a different shape, this rule skips the
/// rewrite rather than reporting an error, potentially missing an optimization
/// opportunity.
///
/// # What this rule promises
///
/// Immediately after an eligible rewrite, both stages have a soft-limit hint.
/// Otherwise, this rule leaves both stages unchanged.
///
/// If a later rule removes the limit, it won't affect correctness, but it may
/// miss an optimization opportunity.
#[derive(Debug)]
pub struct LimitedDistinctAggregation {}

impl LimitedDistinctAggregation {
    /// Create a new `LimitedDistinctAggregation`
    pub fn new() -> Self {
        Self {}
    }

    /// Rewrite a limit and its immediately adjacent final/partial aggregate pair.
    fn transform_limit(
        plan: Arc<dyn ExecutionPlan>,
    ) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
        // Step 1: Identify the plan shape,
        //
        // Limit
        //   Aggregate(final)
        //     Aggregate(partial)

        // Check the current plan is limit, and extract limit value, input plan.
        let (limit, input) = match (
            plan.downcast_ref::<LocalLimitExec>(),
            plan.downcast_ref::<GlobalLimitExec>(),
        ) {
            (Some(local), _) => (local.fetch(), local.input()),
            (_, Some(global)) => match global.fetch() {
                Some(fetch) => (global.skip() + fetch, global.input()),
                None => return Ok(Transformed::no(plan)),
            },
            _ => return Ok(Transformed::no(plan)),
        };

        if plan.output_ordering().is_some() || plan.required_input_ordering()[0].is_some()
        {
            return Ok(Transformed::no(plan));
        }

        // Allow an optional 1-to-1 ProjectionExec between Limit and AggregateExec.
        let (projection, agg_node) =
            if let Some(proj) = input.downcast_ref::<ProjectionExec>() {
                (Some(proj), proj.input())
            } else {
                (None, input)
            };

        let Some(final_agg) = agg_node.downcast_ref::<AggregateExec>() else {
            return Ok(Transformed::no(plan));
        };

        // Case A: Unordered DISTINCT / GROUP BY without aggregates (`DistinctLimit`),
        // which can stop both Final and Partial early once `limit` groups exist.
        if projection.is_none()
            && let Some(partial_agg) = final_agg.input().downcast_ref::<AggregateExec>()
            && final_agg.matches_partial(partial_agg)
            && let (Some(final_opt), Some(partial_opt)) = (
                final_agg.clone().try_optimize_distinct_soft_limit(limit),
                partial_agg.clone().try_optimize_distinct_soft_limit(limit),
            )
            && (final_opt.transformed || partial_opt.transformed)
        {
            let new_final = Arc::new(final_opt.data).replace_children(
                vec![Arc::new(partial_opt.data)],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?;
            return plan
                .replace_children(
                    vec![new_final],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .map(Transformed::yes);
        }

        // Case B: Unordered GROUP BY with aggregates (`LimitedGroups`), e.g.
        // `SELECT k, COUNT(*) FROM t GROUP BY k LIMIT N`. Only the Final/Single
        // stage freezes its group set at `limit` while continuing to accumulate
        // every matching row so aggregate values stay 100% exact.
        if let Some(final_opt) = final_agg.clone().try_optimize_limited_groups(limit)
            && final_opt.transformed
        {
            let new_child: Arc<dyn ExecutionPlan> = if projection.is_some() {
                Arc::clone(input).replace_children(
                    vec![Arc::new(final_opt.data)],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )?
            } else {
                Arc::new(final_opt.data)
            };
            return plan
                .replace_children(
                    vec![new_child],
                    ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
                )
                .map(Transformed::yes);
        }

        Ok(Transformed::no(plan))
    }
}

impl Default for LimitedDistinctAggregation {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicalOptimizerRule for LimitedDistinctAggregation {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if config.optimizer.enable_distinct_aggregation_soft_limit {
            plan.transform_down(Self::transform_limit).data()
        } else {
            Ok(plan)
        }
    }

    fn name(&self) -> &str {
        "LimitedDistinctAggregation"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

// See tests in datafusion/core/tests/physical_optimizer
