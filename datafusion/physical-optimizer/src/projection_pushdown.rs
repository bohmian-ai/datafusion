// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! This file implements the `ProjectionPushdown` physical optimization rule.
//! The function [`remove_unnecessary_projections`] tries to push down all
//! projections one by one if the operator below is amenable to this. If a
//! projection reaches a source, it can even disappear from the plan entirely.

use crate::PhysicalOptimizerRule;
use arrow::datatypes::{Fields, Schema, SchemaRef};
use datafusion_common::alias::AliasGenerator;
use std::collections::HashSet;
use std::sync::Arc;

use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{JoinSide, JoinType, Result, internal_datafusion_err};
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::aggregate::AggregateExprBuilder;
use datafusion_physical_expr::expressions::{Column, LambdaExpr, LambdaVariable};
use datafusion_physical_expr_common::physical_expr::{PhysicalExpr, is_volatile};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::aggregates::{
    AggregateExec, AggregateMode, PhysicalGroupBy,
};
use datafusion_physical_plan::joins::NestedLoopJoinExec;
use datafusion_physical_plan::joins::utils::{ColumnIndex, JoinFilter};
use datafusion_physical_plan::projection::{
    ProjectionExec, remove_unnecessary_projections,
};

/// This rule inspects `ProjectionExec`'s in the given physical plan and tries to
/// remove or swap with its child.
///
/// Furthermore, tries to push down projections from nested loop join filters that only depend on
/// one side of the join. By pushing these projections down, functions that only depend on one side
/// of the join must be evaluated for the cartesian product of the two sides.
#[derive(Default, Debug)]
pub struct ProjectionPushdown {}

impl ProjectionPushdown {
    #[expect(missing_docs)]
    pub fn new() -> Self {
        Self {}
    }
}

impl PhysicalOptimizerRule for ProjectionPushdown {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let alias_generator = AliasGenerator::new();
        let plan = plan
            .transform_up(|plan| {
                if let Some(hash_join) = plan.downcast_ref::<NestedLoopJoinExec>() {
                    try_push_down_join_filter(
                        Arc::clone(&plan),
                        hash_join,
                        &alias_generator,
                    )
                } else if let Some(agg) = plan.downcast_ref::<AggregateExec>() {
                    try_push_down_aggregate_scalar_args(
                        Arc::clone(&plan),
                        agg,
                        &alias_generator,
                    )
                } else {
                    Ok(Transformed::no(plan))
                }
            })
            .map(|t| t.data)?;

        plan.transform_down(remove_unnecessary_projections).data()
    }

    fn name(&self) -> &str {
        "ProjectionPushdown"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Returns `true` if `expr` is a pure single-column string-length scalar call
/// (`octet_length`, `character_length`, `char_length`, or `length`) that a
/// columnar data source (such as Vortex) can evaluate directly from compressed
/// length metadata without decompressing string bytes.
fn is_pushable_agg_scalar_arg(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>() else {
        return false;
    };
    if !matches!(
        func.fun().name(),
        "octet_length" | "character_length" | "char_length" | "length"
    ) {
        return false;
    }
    if func.args().len() != 1 || is_volatile(expr) {
        return false;
    }
    func.args()[0].downcast_ref::<Column>().is_some()
}

/// Counts [`ProjectionExec`] nodes in `plan`.
fn count_projections(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let mut count = 0usize;
    let _ = plan.apply(|node| {
        if node.downcast_ref::<ProjectionExec>().is_some() {
            count += 1;
        }
        Ok(TreeNodeRecursion::Continue)
    });
    count
}

/// Collects all referenced input column indices in `expr`, skipping any
/// subexpression matching [`is_pushable_agg_scalar_arg`] when `skip_extracted`
/// is `true`.
fn collect_referenced_columns(
    expr: &Arc<dyn PhysicalExpr>,
    skip_extracted: bool,
    cols: &mut HashSet<usize>,
) -> Result<()> {
    expr.apply(|node| {
        if skip_extracted && is_pushable_agg_scalar_arg(node) {
            return Ok(TreeNodeRecursion::Jump);
        }
        if let Some(col) = node.downcast_ref::<Column>() {
            cols.insert(col.index());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// Rewrites `expr` by replacing [`is_pushable_agg_scalar_arg`] subexpressions
/// with their projected columns (when `replace_extracted` is `true`) and
/// remapping all other [`Column`] indices through `old_to_new`.
fn rewrite_agg_expr(
    expr: Arc<dyn PhysicalExpr>,
    replace_extracted: bool,
    extracted_cols: &[(Arc<dyn PhysicalExpr>, Column)],
    old_to_new: &std::collections::HashMap<usize, Column>,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_down(|node| {
        if replace_extracted
            && is_pushable_agg_scalar_arg(&node)
            && let Some((_, new_col)) = extracted_cols.iter().find(|(e, _)| e == &node)
        {
            return Ok(Transformed::new(
                Arc::new(new_col.clone()) as Arc<dyn PhysicalExpr>,
                true,
                TreeNodeRecursion::Jump,
            ));
        }
        if let Some(col) = node.downcast_ref::<Column>() {
            let new_col = old_to_new.get(&col.index()).ok_or_else(|| {
                internal_datafusion_err!(
                    "Aggregate projection pushdown missing column mapping for index {}",
                    col.index()
                )
            })?;
            return Ok(Transformed::yes(
                Arc::new(new_col.clone()) as Arc<dyn PhysicalExpr>
            ));
        }
        Ok(Transformed::no(node))
    })
    .data()
}

/// Extracts pushable single-column length scalar expressions (`octet_length`,
/// `character_length`, `char_length`, `length`) from a raw-input
/// [`AggregateExec`] into a [`ProjectionExec`] below it, committing the rewrite
/// only when the underlying source absorbs the projection (avoiding extra
/// operators on sources that do not support expression pushdown).
///
/// # Errors
///
/// Returns an error if constructing the candidate projection or rewritten
/// [`AggregateExec`] fails.
fn try_push_down_aggregate_scalar_args(
    original_plan: Arc<dyn ExecutionPlan>,
    agg: &AggregateExec,
    alias_generator: &AliasGenerator,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    // Only raw-input aggregate modes evaluate scalar arguments directly.
    if !matches!(
        agg.mode(),
        AggregateMode::Partial
            | AggregateMode::Single
            | AggregateMode::SinglePartitioned
    ) || !agg.group_expr().is_single()
        || agg.limit_options().is_some()
        || agg.aggr_expr().iter().any(|a| !a.order_bys().is_empty())
    {
        return Ok(Transformed::no(original_plan));
    }

    // Step 1: Collect unique pushable length scalar subexpressions from
    // aggregate arguments.
    let mut extracted_exprs: Vec<(Arc<dyn PhysicalExpr>, usize, String)> = Vec::new();
    for aggr in agg.aggr_expr() {
        for arg in aggr.expressions() {
            arg.apply(|node| {
                if is_pushable_agg_scalar_arg(node) {
                    if !extracted_exprs.iter().any(|(e, _, _)| e == node) {
                        let func = node
                            .downcast_ref::<ScalarFunctionExpr>()
                            .expect("checked by is_pushable_agg_scalar_arg");
                        let src_col = func.args()[0]
                            .downcast_ref::<Column>()
                            .expect("checked by is_pushable_agg_scalar_arg")
                            .index();
                        let alias = alias_generator.next("__agg_pushdown");
                        extracted_exprs.push((Arc::clone(node), src_col, alias));
                    }
                    return Ok(TreeNodeRecursion::Jump);
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
    }

    if extracted_exprs.is_empty() {
        return Ok(Transformed::no(original_plan));
    }

    // Step 2: Determine which raw input columns are still referenced directly
    // outside the extracted length calls.
    let mut kept_col_set: HashSet<usize> = HashSet::new();
    for (group_expr, _) in agg.group_expr().expr() {
        collect_referenced_columns(group_expr, false, &mut kept_col_set)?;
    }
    for filter in agg.filter_expr().iter().flatten() {
        collect_referenced_columns(filter, false, &mut kept_col_set)?;
    }
    for aggr in agg.aggr_expr() {
        for arg in aggr.expressions() {
            collect_referenced_columns(&arg, true, &mut kept_col_set)?;
        }
    }

    // Only rewrite if at least one extracted expression allows dropping its
    // underlying raw string column from the scan projection.
    if extracted_exprs
        .iter()
        .all(|(_, src_col, _)| kept_col_set.contains(src_col))
    {
        return Ok(Transformed::no(original_plan));
    }

    let input_schema = agg.input().schema();
    let mut kept_cols: Vec<usize> = kept_col_set.into_iter().collect();
    kept_cols.sort_unstable();

    // Step 3: Build the candidate ProjectionExec below the aggregate.
    let mut proj_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> =
        Vec::with_capacity(kept_cols.len() + extracted_exprs.len());
    let mut old_to_new: std::collections::HashMap<usize, Column> =
        std::collections::HashMap::with_capacity(kept_cols.len());

    for old_idx in kept_cols {
        let field = input_schema.field(old_idx);
        let new_idx = proj_exprs.len();
        proj_exprs.push((
            Arc::new(Column::new(field.name(), old_idx)) as Arc<dyn PhysicalExpr>,
            field.name().clone(),
        ));
        old_to_new.insert(old_idx, Column::new(field.name(), new_idx));
    }

    let mut extracted_cols: Vec<(Arc<dyn PhysicalExpr>, Column)> =
        Vec::with_capacity(extracted_exprs.len());
    for (expr, _, alias) in extracted_exprs {
        let new_idx = proj_exprs.len();
        proj_exprs.push((Arc::clone(&expr), alias.clone()));
        extracted_cols.push((expr, Column::new(&alias, new_idx)));
    }

    let before_projs = count_projections(agg.input());
    let candidate_proj: Arc<dyn ExecutionPlan> =
        Arc::new(ProjectionExec::try_new(proj_exprs, Arc::clone(agg.input()))?);
    let pushed = candidate_proj
        .transform_down(remove_unnecessary_projections)?
        .data;
    let after_projs = count_projections(&pushed);

    // Commit only if the child source absorbed the projection so non-pushdown
    // sources keep their exact original physical plan.
    if after_projs > before_projs {
        return Ok(Transformed::no(original_plan));
    }

    // Step 4: Rewrite group_by, filter_expr, and aggr_expr against the pushed
    // input schema while preserving the exact output schema of `agg`.
    let new_input_schema = pushed.schema();
    let new_group_exprs: Vec<(Arc<dyn PhysicalExpr>, String)> = agg
        .group_expr()
        .expr()
        .iter()
        .map(|(expr, name)| {
            Ok((
                rewrite_agg_expr(
                    Arc::clone(expr),
                    false,
                    &extracted_cols,
                    &old_to_new,
                )?,
                name.clone(),
            ))
        })
        .collect::<Result<_>>()?;
    let new_group_by = PhysicalGroupBy::new_single(new_group_exprs);

    let new_filter_exprs: Vec<Option<Arc<dyn PhysicalExpr>>> = agg
        .filter_expr()
        .iter()
        .map(|opt| {
            opt.as_ref()
                .map(|expr| {
                    rewrite_agg_expr(
                        Arc::clone(expr),
                        false,
                        &extracted_cols,
                        &old_to_new,
                    )
                })
                .transpose()
        })
        .collect::<Result<_>>()?;

    let new_aggr_exprs: Vec<_> = agg
        .aggr_expr()
        .iter()
        .map(|aggr| {
            let new_args: Vec<Arc<dyn PhysicalExpr>> = aggr
                .expressions()
                .into_iter()
                .map(|arg| {
                    rewrite_agg_expr(arg, true, &extracted_cols, &old_to_new)
                })
                .collect::<Result<_>>()?;
            let mut builder =
                AggregateExprBuilder::new(Arc::new(aggr.fun().clone()), new_args)
                    .schema(Arc::clone(&new_input_schema))
                    .alias(aggr.name())
                    .with_ignore_nulls(aggr.ignore_nulls())
                    .with_distinct(aggr.is_distinct())
                    .with_reversed(aggr.is_reversed());
            if let Some(human_display) = aggr.human_display() {
                builder = builder.human_display(human_display.to_string());
            }
            Ok(Arc::new(builder.build()?))
        })
        .collect::<Result<_>>()?;

    let new_agg = AggregateExec::try_new(
        *agg.mode(),
        new_group_by,
        new_aggr_exprs,
        new_filter_exprs,
        pushed,
        new_input_schema,
    )?;

    // Defensive check: preserve the exact output schema expected by parent nodes.
    if new_agg.schema() != agg.schema() {
        return Ok(Transformed::no(original_plan));
    }

    Ok(Transformed::yes(Arc::new(new_agg)))
}

/// Tries to push down parts of the filter.
///
/// See [JoinFilterRewriter] for details.
fn try_push_down_join_filter(
    original_plan: Arc<dyn ExecutionPlan>,
    join: &NestedLoopJoinExec,
    alias_generator: &AliasGenerator,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>> {
    // Mark joins are currently not supported.
    if matches!(join.join_type(), JoinType::LeftMark | JoinType::RightMark) {
        return Ok(Transformed::no(original_plan));
    }

    let projections = join.projection();
    let Some(filter) = join.filter() else {
        return Ok(Transformed::no(original_plan));
    };

    let original_lhs_length = join.left().schema().fields().len();
    let original_rhs_length = join.right().schema().fields().len();

    let lhs_rewrite = try_push_down_projection(
        Arc::clone(&join.right().schema()),
        Arc::clone(join.left()),
        JoinSide::Left,
        filter.clone(),
        alias_generator,
    )?;
    let rhs_rewrite = try_push_down_projection(
        Arc::clone(&lhs_rewrite.data.0.schema()),
        Arc::clone(join.right()),
        JoinSide::Right,
        lhs_rewrite.data.1,
        alias_generator,
    )?;
    if !lhs_rewrite.transformed && !rhs_rewrite.transformed {
        return Ok(Transformed::no(original_plan));
    }

    let join_filter = minimize_join_filter(
        Arc::clone(rhs_rewrite.data.1.expression()),
        rhs_rewrite.data.1.column_indices(),
        lhs_rewrite.data.0.schema().as_ref(),
        rhs_rewrite.data.0.schema().as_ref(),
    )?;

    let new_lhs_length = lhs_rewrite.data.0.schema().fields.len();
    let projections = match projections.as_ref() {
        None => match join.join_type() {
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                // Build projections that ignore the newly projected columns.
                let mut projections =
                    Vec::with_capacity(original_lhs_length + original_rhs_length);
                projections.extend(0..original_lhs_length);
                projections.extend(new_lhs_length..new_lhs_length + original_rhs_length);
                projections
            }
            JoinType::LeftSemi | JoinType::LeftAnti => {
                // Only return original left columns
                let mut projections = Vec::new();
                projections.extend(0..original_lhs_length);
                projections
            }
            JoinType::RightSemi | JoinType::RightAnti => {
                // Only return original right columns
                let mut projections = Vec::new();
                projections.extend(0..original_rhs_length);
                projections
            }
            _ => unreachable!("Unsupported join type"),
        },
        Some(projections) => {
            let rhs_offset = new_lhs_length - original_lhs_length;
            projections
                .iter()
                .map(|idx| {
                    if *idx >= original_lhs_length {
                        idx + rhs_offset
                    } else {
                        *idx
                    }
                })
                .collect()
        }
    };

    Ok(Transformed::yes(Arc::new(NestedLoopJoinExec::try_new(
        lhs_rewrite.data.0,
        rhs_rewrite.data.0,
        Some(join_filter),
        join.join_type(),
        Some(projections),
    )?)))
}

/// Tries to push down parts of `expr` into the `join_side`.
fn try_push_down_projection(
    other_schema: SchemaRef,
    plan: Arc<dyn ExecutionPlan>,
    join_side: JoinSide,
    join_filter: JoinFilter,
    alias_generator: &AliasGenerator,
) -> Result<Transformed<(Arc<dyn ExecutionPlan>, JoinFilter)>> {
    let expr = Arc::clone(join_filter.expression());
    let original_plan_schema = plan.schema();
    let mut rewriter = JoinFilterRewriter::new(
        join_side,
        original_plan_schema.as_ref(),
        join_filter.column_indices().to_vec(),
        alias_generator,
    );
    let new_expr = rewriter.rewrite(expr)?;

    if new_expr.transformed {
        let new_join_side =
            ProjectionExec::try_new(rewriter.join_side_projections, plan)?;
        let new_schema = Arc::clone(&new_join_side.schema());

        let (lhs_schema, rhs_schema) = match join_side {
            JoinSide::Left => (new_schema, other_schema),
            JoinSide::Right => (other_schema, new_schema),
            JoinSide::None => unreachable!("Mark join not supported"),
        };
        let intermediate_schema = rewriter
            .intermediate_column_indices
            .iter()
            .map(|ci| match ci.side {
                JoinSide::Left => Arc::clone(&lhs_schema.fields[ci.index]),
                JoinSide::Right => Arc::clone(&rhs_schema.fields[ci.index]),
                JoinSide::None => unreachable!("Mark join not supported"),
            })
            .collect::<Fields>();

        let expression = remap_filter_expr(
            new_expr.data,
            join_filter.schema().fields().len(),
            rewriter.intermediate_column_indices.len(),
            |column| Ok(column.clone()),
        )?;
        let join_filter = JoinFilter::new(
            expression,
            rewriter.intermediate_column_indices,
            Arc::new(Schema::new(intermediate_schema)),
        );
        Ok(Transformed::yes((Arc::new(new_join_side), join_filter)))
    } else {
        Ok(Transformed::no((plan, join_filter)))
    }
}

/// Creates a new [JoinFilter] and tries to minimize the internal schema.
///
/// This could eliminate some columns that were only part of a computation that has been pushed
/// down. As this computation is now materialized on one side of the join, the original input
/// columns are not needed anymore.
fn minimize_join_filter(
    expr: Arc<dyn PhysicalExpr>,
    old_column_indices: &[ColumnIndex],
    lhs_schema: &Schema,
    rhs_schema: &Schema,
) -> Result<JoinFilter> {
    let mut used_columns = HashSet::with_capacity(old_column_indices.len());
    expr.apply(|expr| {
        if let Some(col) = expr.downcast_ref::<Column>() {
            used_columns.insert(col.index());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;

    let new_column_indices = old_column_indices
        .iter()
        .enumerate()
        .filter(|(idx, _)| used_columns.contains(idx))
        .map(|(_, ci)| ci.clone())
        .collect::<Vec<_>>();
    let fields = new_column_indices
        .iter()
        .map(|ci| match ci.side {
            JoinSide::Left => lhs_schema.field(ci.index).clone(),
            JoinSide::Right => rhs_schema.field(ci.index).clone(),
            JoinSide::None => unreachable!("Mark join not supported"),
        })
        .collect::<Fields>();

    let final_expr = remap_filter_expr(
        expr,
        old_column_indices.len(),
        new_column_indices.len(),
        |column| {
            let new_idx = used_columns
                .iter()
                .filter(|idx| **idx < column.index())
                .count();
            Ok(Column::new(column.name(), new_idx))
        },
    )?;

    Ok(JoinFilter::new(
        final_expr,
        new_column_indices,
        Arc::new(Schema::new(fields)),
    ))
}

/// Implements the push-down machinery.
///
/// The rewriter starts at the top of the filter expression and traverses the expression tree. For
/// each (sub-)expression, the rewriter checks whether it only refers to one side of the join. If
/// this is never the case, no subexpressions of the filter can be pushed down. If there is a
/// subexpression that can be computed using only one side of the join, the entire subexpression is
/// pushed down to the join side.
struct JoinFilterRewriter<'a> {
    join_side: JoinSide,
    join_side_schema: &'a Schema,
    join_side_projections: Vec<(Arc<dyn PhysicalExpr>, String)>,
    intermediate_column_indices: Vec<ColumnIndex>,
    original_filter_column_count: usize,
    alias_generator: &'a AliasGenerator,
}

impl<'a> JoinFilterRewriter<'a> {
    /// Creates a new [JoinFilterRewriter].
    fn new(
        join_side: JoinSide,
        join_side_schema: &'a Schema,
        column_indices: Vec<ColumnIndex>,
        alias_generator: &'a AliasGenerator,
    ) -> Self {
        let projections = join_side_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(idx, field)| {
                (
                    Arc::new(Column::new(field.name(), idx)) as Arc<dyn PhysicalExpr>,
                    field.name().to_string(),
                )
            })
            .collect();

        Self {
            join_side,
            join_side_schema,
            join_side_projections: projections,
            original_filter_column_count: column_indices.len(),
            intermediate_column_indices: column_indices,
            alias_generator,
        }
    }

    /// Executes the push-down machinery on `expr`.
    ///
    /// See the [JoinFilterRewriter] for further information.
    fn rewrite(
        &mut self,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<Transformed<Arc<dyn PhysicalExpr>>> {
        // A lambda is evaluated by its enclosing high-order function. Keep its
        // body in that scope; a complete high-order function may still be moved.
        if expr.is::<LambdaExpr>() {
            return Ok(Transformed::no(expr));
        }
        let depends_on_this_side = self.depends_on_join_side(&expr, self.join_side)?;
        // We don't push down things that do not depend on this side (other side or no side).
        if !depends_on_this_side {
            return Ok(Transformed::no(expr));
        }

        // Recurse if there is a dependency to both sides or if the entire expression is volatile.
        let depends_on_other_side =
            self.depends_on_join_side(&expr, self.join_side.negate())?;
        if depends_on_other_side || is_volatile(&expr) {
            return expr.map_children(|expr| self.rewrite(expr));
        }

        // There is only a dependency on this side.

        // If this expression has no children, we do not push down, as it should already be a column
        // reference.
        if expr.children().is_empty() {
            return Ok(Transformed::no(expr));
        }

        // Otherwise, we push down a projection.
        let alias = self.alias_generator.next("join_proj_push_down");
        let idx = self.create_new_column(alias.clone(), expr)?;

        Ok(Transformed::yes(
            Arc::new(Column::new(&alias, idx)) as Arc<dyn PhysicalExpr>
        ))
    }

    /// Creates a new column in the current join side.
    fn create_new_column(
        &mut self,
        name: String,
        expr: Arc<dyn PhysicalExpr>,
    ) -> Result<usize> {
        // First, add a new projection. The expression must be rewritten, as it is no longer
        // executed against the filter schema.
        let new_idx = self.join_side_projections.len();
        let rewritten_expr = remap_filter_expr(
            expr,
            self.original_filter_column_count,
            self.join_side_schema.fields().len(),
            |column| {
                let intermediate_column =
                    &self.intermediate_column_indices[column.index()];
                assert_eq!(intermediate_column.side, self.join_side);

                let join_side_index = intermediate_column.index;
                let field = self.join_side_schema.field(join_side_index);
                Ok(Column::new(field.name(), join_side_index))
            },
        )?;
        self.join_side_projections.push((rewritten_expr, name));

        // Then, update the column indices
        let new_intermediate_idx = self.intermediate_column_indices.len();
        let idx = ColumnIndex {
            index: new_idx,
            side: self.join_side,
        };
        self.intermediate_column_indices.push(idx);

        Ok(new_intermediate_idx)
    }

    /// Checks whether the expression references any columns from `join_side`.
    fn depends_on_join_side(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        join_side: JoinSide,
    ) -> Result<bool> {
        expr.exists(|expr| {
            Ok(expr.downcast_ref::<Column>().is_some_and(|c| {
                self.intermediate_column_indices[c.index()].side == join_side
            }))
        })
    }
}

/// Remaps captured columns and rebases lambda parameters when the input changes.
/// Parameters are appended after the input columns, including at nested lambda
/// scopes. Moving a complete high-order expression preserves their relative
/// offsets, so every parameter shifts by the change in the root input width.
fn remap_filter_expr(
    expr: Arc<dyn PhysicalExpr>,
    old_input_len: usize,
    new_input_len: usize,
    map_column: impl Fn(&Column) -> Result<Column>,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_up(|expr| {
        if let Some(column) = expr.downcast_ref::<Column>() {
            let new_column = map_column(column)?;
            if new_column != *column {
                return Ok(Transformed::yes(Arc::new(new_column) as _));
            }
        } else if let Some(variable) = expr.downcast_ref::<LambdaVariable>()
            && old_input_len != new_input_len
        {
            let offset = variable.index().checked_sub(old_input_len).ok_or_else(|| {
                internal_datafusion_err!(
                    "Lambda parameter {variable} precedes the {old_input_len} input columns"
                )
            })?;
            return Ok(Transformed::yes(Arc::new(LambdaVariable::new(
                new_input_len + offset,
                Arc::clone(variable.field()),
            )) as _));
        }
        Ok(Transformed::no(expr))
    })
    .data()
}

#[cfg(test)]
mod test {
    use super::*;
    use arrow::datatypes::{DataType, Field, FieldRef, Schema};
    use datafusion_expr_common::operator::Operator;
    use datafusion_functions::math::random;
    use datafusion_physical_expr::ScalarFunctionExpr;
    use datafusion_physical_expr::expressions::{binary, lit};
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use datafusion_physical_plan::displayable;
    use datafusion_physical_plan::empty::EmptyExec;
    use insta::assert_snapshot;
    use std::sync::Arc;

    #[tokio::test]
    async fn no_computation_does_not_project() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();
        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_x(),
            None,
            a_greater_than_x,
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=a@0 > x@1
          EmptyExec
          EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn simple_push_down() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();
        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_x(),
            None,
            a_plus_one_greater_than_x_plus_one,
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[a@0, x@2]
          ProjectionExec: expr=[a@0 as a, a@0 + 1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, x@0 + 1 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn does_not_push_down_short_circuiting_expressions() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();
        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_x(),
            None,
            |schema| {
                binary(
                    lit(false),
                    Operator::And,
                    a_plus_one_greater_than_x_plus_one(schema)?,
                    schema,
                )
            },
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=false AND join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[a@0, x@2]
          ProjectionExec: expr=[a@0 as a, a@0 + 1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, x@0 + 1 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn does_not_push_down_volatile_functions() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();
        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_x(),
            None,
            a_plus_rand_greater_than_x,
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=a@0 + rand() > x@1
          EmptyExec
          EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn complex_schema_push_down() -> Result<()> {
        let (left_schema, right_schema) = create_complex_schemas();

        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_b_x_z(),
            None,
            a_plus_b_greater_than_x_plus_z,
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[a@0, b@1, c@2, x@4, y@5, z@6]
          ProjectionExec: expr=[a@0 as a, b@1 as b, c@2 as c, a@0 + b@1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, y@1 as y, z@2 as z, x@0 + z@2 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn push_down_with_existing_projections() -> Result<()> {
        let (left_schema, right_schema) = create_complex_schemas();

        let optimized_plan = run_test(
            left_schema,
            right_schema,
            a_b_x_z(),
            Some(vec![1, 3, 5]), // ("b", "x", "z")
            a_plus_b_greater_than_x_plus_z,
            JoinType::Inner,
        )?;

        assert_snapshot!(optimized_plan, @r"
        NestedLoopJoinExec: join_type=Inner, filter=join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[b@1, x@4, z@6]
          ProjectionExec: expr=[a@0 as a, b@1 as b, c@2 as c, a@0 + b@1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, y@1 as y, z@2 as z, x@0 + z@2 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn left_semi_join_projection() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();

        let left_semi_join_plan = run_test(
            left_schema.clone(),
            right_schema.clone(),
            a_x(),
            None,
            a_plus_one_greater_than_x_plus_one,
            JoinType::LeftSemi,
        )?;

        assert_snapshot!(left_semi_join_plan, @r"
        NestedLoopJoinExec: join_type=LeftSemi, filter=join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[a@0]
          ProjectionExec: expr=[a@0 as a, a@0 + 1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, x@0 + 1 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    #[tokio::test]
    async fn right_semi_join_projection() -> Result<()> {
        let (left_schema, right_schema) = create_simple_schemas();
        let right_semi_join_plan = run_test(
            left_schema,
            right_schema,
            a_x(),
            None,
            a_plus_one_greater_than_x_plus_one,
            JoinType::RightSemi,
        )?;
        assert_snapshot!(right_semi_join_plan, @r"
        NestedLoopJoinExec: join_type=RightSemi, filter=join_proj_push_down_1@0 > join_proj_push_down_2@1, projection=[x@0]
          ProjectionExec: expr=[a@0 as a, a@0 + 1 as join_proj_push_down_1]
            EmptyExec
          ProjectionExec: expr=[x@0 as x, x@0 + 1 as join_proj_push_down_2]
            EmptyExec
        ");
        Ok(())
    }

    fn run_test(
        left_schema: Schema,
        right_schema: Schema,
        column_indices: Vec<ColumnIndex>,
        existing_projections: Option<Vec<usize>>,
        filter_expr_builder: impl FnOnce(&Schema) -> Result<Arc<dyn PhysicalExpr>>,
        join_type: JoinType,
    ) -> Result<String> {
        let left = Arc::new(EmptyExec::new(Arc::new(left_schema.clone())));
        let right = Arc::new(EmptyExec::new(Arc::new(right_schema.clone())));

        let join_fields: Vec<_> = column_indices
            .iter()
            .map(|ci| match ci.side {
                JoinSide::Left => left_schema.field(ci.index).clone(),
                JoinSide::Right => right_schema.field(ci.index).clone(),
                JoinSide::None => unreachable!(),
            })
            .collect();
        let join_schema = Arc::new(Schema::new(join_fields));

        let filter_expr = filter_expr_builder(join_schema.as_ref())?;

        let join_filter = JoinFilter::new(filter_expr, column_indices, join_schema);

        let join = NestedLoopJoinExec::try_new(
            left,
            right,
            Some(join_filter),
            &join_type,
            existing_projections,
        )?;

        let optimizer = ProjectionPushdown::new();
        let optimized_plan = optimizer.optimize(Arc::new(join), &Default::default())?;

        let displayable_plan = displayable(optimized_plan.as_ref()).indent(false);
        Ok(displayable_plan.to_string())
    }

    fn create_simple_schemas() -> (Schema, Schema) {
        let left_schema = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        let right_schema = Schema::new(vec![Field::new("x", DataType::Int32, false)]);

        (left_schema, right_schema)
    }

    fn create_complex_schemas() -> (Schema, Schema) {
        let left_schema = Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Int32, false),
        ]);

        let right_schema = Schema::new(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
            Field::new("z", DataType::Int32, false),
        ]);

        (left_schema, right_schema)
    }

    fn a_x() -> Vec<ColumnIndex> {
        vec![
            ColumnIndex {
                index: 0,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 0,
                side: JoinSide::Right,
            },
        ]
    }

    fn a_b_x_z() -> Vec<ColumnIndex> {
        vec![
            ColumnIndex {
                index: 0,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 1,
                side: JoinSide::Left,
            },
            ColumnIndex {
                index: 0,
                side: JoinSide::Right,
            },
            ColumnIndex {
                index: 2,
                side: JoinSide::Right,
            },
        ]
    }

    fn a_plus_one_greater_than_x_plus_one(
        join_schema: &Schema,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let left_expr = binary(
            Arc::new(Column::new("a", 0)),
            Operator::Plus,
            lit(1),
            join_schema,
        )?;
        let right_expr = binary(
            Arc::new(Column::new("x", 1)),
            Operator::Plus,
            lit(1),
            join_schema,
        )?;
        binary(left_expr, Operator::Gt, right_expr, join_schema)
    }

    fn a_plus_rand_greater_than_x(join_schema: &Schema) -> Result<Arc<dyn PhysicalExpr>> {
        let left_expr = binary(
            Arc::new(Column::new("a", 0)),
            Operator::Plus,
            Arc::new(ScalarFunctionExpr::new(
                "rand",
                random(),
                vec![],
                FieldRef::new(Field::new("out", DataType::Float64, false)),
                Arc::new(ConfigOptions::default()),
            )),
            join_schema,
        )?;
        let right_expr = Arc::new(Column::new("x", 1));
        binary(left_expr, Operator::Gt, right_expr, join_schema)
    }

    fn a_greater_than_x(join_schema: &Schema) -> Result<Arc<dyn PhysicalExpr>> {
        binary(
            Arc::new(Column::new("a", 0)),
            Operator::Gt,
            Arc::new(Column::new("x", 1)),
            join_schema,
        )
    }

    fn a_plus_b_greater_than_x_plus_z(
        join_schema: &Schema,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let lhs = binary(
            Arc::new(Column::new("a", 0)),
            Operator::Plus,
            Arc::new(Column::new("b", 1)),
            join_schema,
        )?;
        let rhs = binary(
            Arc::new(Column::new("x", 2)),
            Operator::Plus,
            Arc::new(Column::new("z", 3)),
            join_schema,
        )?;
        binary(lhs, Operator::Gt, rhs, join_schema)
    }

    /// Mock pushdown-capable source (modeling `VortexSource`) that absorbs
    /// `ProjectionExec` directly into its schema.
    #[derive(Debug)]
    struct PushdownAcceptingSource {
        properties: Arc<datafusion_physical_plan::PlanProperties>,
        pushed_exprs: Vec<String>,
    }

    impl PushdownAcceptingSource {
        fn new(schema: SchemaRef, pushed_exprs: Vec<String>) -> Self {
            use datafusion_physical_expr::EquivalenceProperties;
            use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType};
            use datafusion_physical_plan::{Partitioning, PlanProperties};

            let properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Self {
                properties,
                pushed_exprs,
            }
        }
    }

    impl datafusion_physical_plan::DisplayAs for PushdownAcceptingSource {
        fn fmt_as(
            &self,
            _t: datafusion_physical_plan::DisplayFormatType,
            f: &mut std::fmt::Formatter,
        ) -> std::fmt::Result {
            write!(f, "PushdownAcceptingSource(exprs={:?})", self.pushed_exprs)
        }
    }

    impl ExecutionPlan for PushdownAcceptingSource {
        fn name(&self) -> &str {
            "PushdownAcceptingSource"
        }

        fn properties(&self) -> &Arc<datafusion_physical_plan::PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<datafusion_execution::TaskContext>,
        ) -> Result<datafusion_execution::SendableRecordBatchStream> {
            unreachable!("plan-only test")
        }

        fn try_swapping_with_projection(
            &self,
            projection: &ProjectionExec,
        ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
            let pushed_exprs = projection
                .expr()
                .iter()
                .map(|pe| format!("{} AS {}", pe.expr, pe.alias))
                .collect();
            Ok(Some(Arc::new(Self::new(projection.schema(), pushed_exprs))))
        }
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct TestLengthUdf {
        name: &'static str,
        signature: datafusion_expr::Signature,
    }

    impl TestLengthUdf {
        fn into_udf(name: &'static str) -> Arc<datafusion_expr::ScalarUDF> {
            Arc::new(datafusion_expr::ScalarUDF::from(Self {
                name,
                signature: datafusion_expr::Signature::any(
                    1,
                    datafusion_expr::Volatility::Immutable,
                ),
            }))
        }
    }

    impl datafusion_expr::ScalarUDFImpl for TestLengthUdf {
        fn name(&self) -> &str {
            self.name
        }

        fn signature(&self) -> &datafusion_expr::Signature {
            &self.signature
        }

        fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
            Ok(DataType::Int32)
        }

        fn invoke_with_args(
            &self,
            _args: datafusion_expr::ScalarFunctionArgs,
        ) -> Result<datafusion_expr::ColumnarValue> {
            unreachable!("plan-only test")
        }
    }

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct TestAggUdf {
        name: &'static str,
        signature: datafusion_expr::Signature,
    }

    impl TestAggUdf {
        fn into_udf(name: &'static str) -> Arc<datafusion_expr::AggregateUDF> {
            Arc::new(datafusion_expr::AggregateUDF::from(Self {
                name,
                signature: datafusion_expr::Signature::any(
                    1,
                    datafusion_expr::Volatility::Immutable,
                ),
            }))
        }
    }

    impl datafusion_expr::AggregateUDFImpl for TestAggUdf {
        fn name(&self) -> &str {
            self.name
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

    #[test]
    fn pushes_octet_length_and_character_length_from_partial_aggregate_into_source()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("url", DataType::Utf8View, true),
            Field::new("payload", DataType::Utf8View, true),
            Field::new("grp", DataType::Int64, false),
        ]));
        let source: Arc<dyn ExecutionPlan> =
            Arc::new(PushdownAcceptingSource::new(Arc::clone(&schema), vec![]));

        let cfg = Arc::new(ConfigOptions::default());
        let octet_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            TestLengthUdf::into_udf("octet_length"),
            vec![Arc::new(Column::new("url", 0))],
            &schema,
            Arc::clone(&cfg),
        )?);
        let char_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            TestLengthUdf::into_udf("character_length"),
            vec![Arc::new(Column::new("payload", 1))],
            &schema,
            cfg,
        )?);

        let avg_octet = Arc::new(
            AggregateExprBuilder::new(TestAggUdf::into_udf("avg"), vec![octet_expr])
                .schema(Arc::clone(&schema))
                .alias("avg_url_bytes")
                .build()?,
        );
        let sum_char = Arc::new(
            AggregateExprBuilder::new(TestAggUdf::into_udf("sum"), vec![char_expr])
                .schema(Arc::clone(&schema))
                .alias("sum_payload_chars")
                .build()?,
        );

        let group_by = PhysicalGroupBy::new_single(vec![(
            Arc::new(Column::new("grp", 2)) as Arc<dyn PhysicalExpr>,
            "grp".to_string(),
        )]);
        let agg = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            vec![avg_octet, sum_char],
            vec![None, None],
            source,
            Arc::clone(&schema),
        )?);
        let orig_schema = agg.schema();

        let optimized = ProjectionPushdown::new()
            .optimize(Arc::clone(&agg) as Arc<dyn ExecutionPlan>, &ConfigOptions::default())?;

        // Output schema of the Partial aggregate must be unchanged.
        assert_eq!(optimized.schema(), orig_schema);
        // The ProjectionExec must be absorbed into `PushdownAcceptingSource`.
        assert_eq!(count_projections(&optimized), 0);
        let new_agg = optimized.downcast_ref::<AggregateExec>().unwrap();
        let pushed_source = new_agg
            .input()
            .downcast_ref::<PushdownAcceptingSource>()
            .expect("source absorbed aggregate scalar projection");
        // Raw `url` and `payload` columns were dropped; only `grp` + pushed length
        // expressions remain.
        assert_eq!(pushed_source.schema().fields().len(), 3);
        assert_eq!(pushed_source.schema().field(0).name(), "grp");
        assert!(
            pushed_source
                .pushed_exprs
                .iter()
                .any(|s| s.contains("octet_length(url@0)"))
        );
        assert!(
            pushed_source
                .pushed_exprs
                .iter()
                .any(|s| s.contains("character_length(payload@1)"))
        );
        // Aggregate arguments are now plain Column references.
        for aggr in new_agg.aggr_expr() {
            assert!(aggr.expressions()[0].downcast_ref::<Column>().is_some());
        }
        Ok(())
    }

    #[test]
    fn skips_aggregate_pushdown_when_source_does_not_absorb_projection() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "url",
            DataType::Utf8View,
            true,
        )]));
        let empty: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&schema)));
        let octet_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::try_new(
            TestLengthUdf::into_udf("octet_length"),
            vec![Arc::new(Column::new("url", 0))],
            &schema,
            Arc::new(ConfigOptions::default()),
        )?);
        let avg_octet = Arc::new(
            AggregateExprBuilder::new(TestAggUdf::into_udf("avg"), vec![octet_expr])
                .schema(Arc::clone(&schema))
                .alias("avg_url_bytes")
                .build()?,
        );
        let agg: Arc<dyn ExecutionPlan> = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![]),
            vec![avg_octet],
            vec![None],
            empty,
            schema,
        )?);

        let optimized =
            ProjectionPushdown::new().optimize(Arc::clone(&agg), &ConfigOptions::default())?;
        // EmptyExec does not absorb scalar projections, so the plan stays untouched.
        assert_eq!(count_projections(&optimized), 0);
        let new_agg = optimized.downcast_ref::<AggregateExec>().unwrap();
        assert!(
            new_agg.aggr_expr()[0].expressions()[0]
                .downcast_ref::<ScalarFunctionExpr>()
                .is_some()
        );
        Ok(())
    }
}
