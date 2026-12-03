// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Pushes unordered `LIMIT` bounds into adjacent `AggregateExec` nodes:
//! - `DistinctLimit`: stops unordered `SELECT DISTINCT` / aggregate-free `GROUP BY`
//!   early once `limit` distinct keys have been found.
//! - `LimitedGroups`: freezes the group set of an unordered `GROUP BY ... LIMIT n`
//!   with aggregate expressions in the `Final`/`Single` stage while continuing to
//!   accumulate every matching row for the frozen groups.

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

/// Pushes unordered `LIMIT` bounds into adjacent [`AggregateExec`] nodes in two
/// modes:
///
/// 1. **`DistinctLimit` (aggregate-free `DISTINCT` / `GROUP BY`)**: For
///    `SELECT DISTINCT a FROM t LIMIT 10`, any ten distinct values are sufficient:
///    later rows cannot change the groups already found. Both `Partial` and
///    `Final` stages receive a soft limit and can stop reading input early once
///    enough distinct keys exist.
///
/// 2. **`LimitedGroups` (unordered `GROUP BY ... LIMIT n` with aggregates)**:
///    For `SELECT k, COUNT(*) FROM t GROUP BY k LIMIT 10` (with an optional
///    1-to-1 `ProjectionExec` between the limit and aggregate), only the
///    `Final`, `FinalPartitioned`, `Single`, or `SinglePartitioned` stage freezes
///    its group set at `limit` distinct keys (when the grouping schema supports
///    bounded interning). Unlike `DistinctLimit`, input consumption does **not**
///    stop early: every subsequent row matching one of the frozen groups
///    continues to update its accumulators (including across spills, where the
///    frozen key set is preserved) so every returned aggregate value is exact.
///
/// Before (`DistinctLimit`):
///
/// ```txt
/// Limit(10)
///   Aggregate(Final, a)
///     Aggregate(Partial, a)
///       Scan
/// ```
///
/// After (`DistinctLimit`):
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
/// This rule matches a `LocalLimitExec` or `GlobalLimitExec` (with no required
/// or output ordering) directly above an eligible `AggregateExec`, or above a
/// `ProjectionExec` directly wrapping an eligible `AggregateExec` for
/// `LimitedGroups`. Unrecognized plan shapes or unsupported grouping schemas are
/// left unchanged rather than reporting an error.
///
/// # What this rule promises
///
/// - For `DistinctLimit`, both `Final` and `Partial` stages receive the soft
///   limit atomically.
/// - For `LimitedGroups`, only the `Final`/`Single` stage is specialized (leaving
///   any upstream `Partial` stage unrestricted), and only when the grouping key
///   schema supports bounded interning.
/// - If a later rule removes the limit, correctness is preserved.
#[derive(Debug)]
pub struct LimitedDistinctAggregation {}

impl LimitedDistinctAggregation {
    /// Create a new `LimitedDistinctAggregation`
    pub fn new() -> Self {
        Self {}
    }

    /// Rewrites a limit and its immediately adjacent aggregate (or
    /// `ProjectionExec` -> `AggregateExec`) into `DistinctLimit` or
    /// `LimitedGroups` when eligible.
    ///
    /// # Errors
    ///
    /// Propagates any error from rebuilding child plans via `replace_children`.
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
