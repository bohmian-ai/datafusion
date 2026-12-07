// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! End-to-end SQL plan and execution parity tests for `FoldSumConstant` and
//! functional-dependency `EliminateGroupByConstant`.

use std::sync::Arc;

use arrow::array::{BooleanArray, Int16Array, Int32Array, Int64Array, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::common::test_util::{batches_to_sort_string, batches_to_string};
use datafusion::execution::config::SessionConfig;
use datafusion::execution::context::SessionContext;
use datafusion_catalog::MemTable;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_expr::LogicalPlan;

fn test_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, true),
        Field::new("w", DataType::Int16, true),
        Field::new("ip", DataType::Int32, true),
        Field::new("x", DataType::Int64, true),
        Field::new("u", DataType::UInt32, true),
        Field::new("flag", DataType::Boolean, true),
    ]))
}

fn register_tables(ctx: &SessionContext) -> Result<()> {
    let schema = test_schema();

    // Mixed NULLs, all-NULL group (g = 2), NULL group key (g = NULL), negatives.
    let mixed = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                None,
                None,
                Some(-5),
            ])),
            Arc::new(Int16Array::from(vec![
                Some(10),
                None,
                Some(-3),
                None,
                None,
                Some(100),
                Some(200),
                Some(-1),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(1000),
                Some(1000),
                Some(2000),
                None,
                None,
                Some(-42),
                Some(-42),
                Some(0),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(5),
                None,
                Some(-12),
                None,
                None,
                Some(100),
                Some(50),
                Some(-7),
            ])),
            Arc::new(UInt32Array::from(vec![
                Some(1),
                None,
                Some(9),
                None,
                None,
                Some(20),
                Some(30),
                Some(0),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(true),
                Some(false),
                Some(true),
                None,
                Some(true),
                Some(false),
                Some(true),
            ])),
        ],
    )?;

    let all_null = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![None, None, None])),
            Arc::new(Int16Array::from(vec![None, None, None])),
            Arc::new(Int32Array::from(vec![None, None, None])),
            Arc::new(Int64Array::from(vec![None, None, None])),
            Arc::new(UInt32Array::from(vec![None, None, None])),
            Arc::new(BooleanArray::from(vec![None, Some(true), Some(false)])),
        ],
    )?;

    let empty = RecordBatch::new_empty(Arc::clone(&schema));

    ctx.register_table(
        "t_mixed",
        Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![mixed]])?),
    )?;
    ctx.register_table(
        "t_all_null",
        Arc::new(MemTable::try_new(
            Arc::clone(&schema),
            vec![vec![all_null]],
        )?),
    )?;
    ctx.register_table(
        "t_empty",
        Arc::new(MemTable::try_new(schema, vec![vec![empty]])?),
    )?;
    Ok(())
}

fn make_contexts() -> Result<(SessionContext, SessionContext)> {
    let ctx_opt = SessionContext::new();
    register_tables(&ctx_opt)?;

    let unopt_cfg = SessionConfig::new().set_usize("datafusion.optimizer.max_passes", 0);
    let ctx_unopt = SessionContext::new_with_config(unopt_cfg);
    register_tables(&ctx_unopt)?;

    Ok((ctx_opt, ctx_unopt))
}

async fn assert_sql_parity_inner(
    ctx_opt: &SessionContext,
    ctx_unopt: &SessionContext,
    sql: &str,
    ordered: bool,
) -> Result<()> {
    let opt_plan = ctx_opt.sql(sql).await?.into_optimized_plan()?;
    let unopt_plan = ctx_unopt.sql(sql).await?.into_optimized_plan()?;
    assert_eq!(
        opt_plan.schema().as_arrow(),
        unopt_plan.schema().as_arrow(),
        "optimized vs unoptimized logical schema mismatch for SQL: {sql}"
    );

    let opt_batches = ctx_opt
        .execute_logical_plan(opt_plan)
        .await?
        .collect()
        .await?;
    let unopt_batches = ctx_unopt
        .execute_logical_plan(unopt_plan)
        .await?
        .collect()
        .await?;

    if let (Some(opt_first), Some(unopt_first)) =
        (opt_batches.first(), unopt_batches.first())
    {
        assert_eq!(
            opt_first.schema(),
            unopt_first.schema(),
            "collected RecordBatch schema mismatch for SQL: {sql}"
        );
    }

    let (actual, expected) = if ordered {
        (
            batches_to_string(&opt_batches),
            batches_to_string(&unopt_batches),
        )
    } else {
        (
            batches_to_sort_string(&opt_batches),
            batches_to_sort_string(&unopt_batches),
        )
    };
    assert_eq!(actual, expected, "result mismatch for SQL: {sql}");
    Ok(())
}

async fn assert_sql_parity(
    ctx_opt: &SessionContext,
    ctx_unopt: &SessionContext,
    sql: &str,
) -> Result<()> {
    assert_sql_parity_inner(ctx_opt, ctx_unopt, sql, false).await
}

async fn assert_sql_parity_ordered(
    ctx_opt: &SessionContext,
    ctx_unopt: &SessionContext,
    sql: &str,
) -> Result<()> {
    assert_sql_parity_inner(ctx_opt, ctx_unopt, sql, true).await
}

fn find_first_aggregate(plan: &LogicalPlan) -> Option<(usize, usize)> {
    let mut found = None;
    let _ = plan.apply(|node| {
        if let LogicalPlan::Aggregate(agg) = node {
            found = Some((agg.group_expr.len(), agg.aggr_expr.len()));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

#[tokio::test]
async fn fold_sum_constant_sql_plan_and_parity_ninety_sums() -> Result<()> {
    let (ctx_opt, ctx_unopt) = make_contexts()?;

    let mut select_items = Vec::with_capacity(90);
    select_items.push("SUM(w)".to_string());
    for c in 1..=89 {
        select_items.push(format!("SUM(w + {c})"));
    }
    let select_list = select_items.join(", ");

    for table in ["t_mixed", "t_all_null", "t_empty"] {
        let sql = format!("SELECT {select_list} FROM {table}");
        let plan = ctx_opt.sql(&sql).await?.into_optimized_plan()?;
        let (group_len, aggr_len) =
            find_first_aggregate(&plan).expect("expected Aggregate in plan");
        assert_eq!(group_len, 0);
        assert_eq!(
            aggr_len, 2,
            "90 SUM(w + c) expressions must collapse to 1 SUM + 1 COUNT, got plan:\n{plan}"
        );
        assert_sql_parity(&ctx_opt, &ctx_unopt, &sql).await?;
    }
    Ok(())
}

#[tokio::test]
async fn fold_sum_constant_sql_parity_nulls_negatives_unsigned_zero_and_filter()
-> Result<()> {
    let (ctx_opt, ctx_unopt) = make_contexts()?;

    let queries = [
        "SELECT SUM(x), SUM(x + 10), SUM(10 + x), SUM(x - 7), SUM(x + 0), SUM(u + 5) FROM {t}",
        "SELECT g, SUM(x), SUM(x + 10), SUM(10 + x), SUM(x - 7), SUM(x + 0), SUM(u + 5) FROM {t} GROUP BY g",
        "SELECT SUM(x + 3) FILTER (WHERE flag), SUM(x - 4) FILTER (WHERE flag), SUM(x + 5) FILTER (WHERE x > 999999) FROM {t}",
        "SELECT g, SUM(x + 3) FILTER (WHERE flag), SUM(x - 4) FILTER (WHERE flag), SUM(x + 5) FILTER (WHERE x > 999999) FROM {t} GROUP BY g",
        "SELECT SUM(CAST(w AS BIGINT)), SUM(CAST(w AS BIGINT) - 1) FROM {t}",
        "SELECT COUNT(CAST(w AS BIGINT)), SUM(CAST(w AS BIGINT) - 1) FROM {t}",
    ];

    for table in ["t_mixed", "t_all_null", "t_empty"] {
        for tmpl in queries {
            let sql = tmpl.replace("{t}", table);
            assert_sql_parity(&ctx_opt, &ctx_unopt, &sql).await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn fold_sum_constant_sql_guards_distinct_grouping_sets_and_volatile() -> Result<()>
{
    let (ctx_opt, ctx_unopt) = make_contexts()?;

    for table in ["t_mixed", "t_all_null", "t_empty"] {
        let distinct_sql = format!("SELECT SUM(DISTINCT x + 1) FROM {table}");
        let plan = ctx_opt.sql(&distinct_sql).await?.into_optimized_plan()?;
        assert!(
            !format!("{plan}").contains("count("),
            "SUM(DISTINCT x + 1) must not fold into COUNT, got:\n{plan}"
        );
        assert_sql_parity(&ctx_opt, &ctx_unopt, &distinct_sql).await?;

        // Use subtraction (`-`) to specifically exercise `FoldSumConstant`'s
        // GROUPING SETS guard (upstream `Sum::simplify_expr_op_literal` only
        // rewrites `+`), and also verify exact SQL parity on both `+` and `-`.
        let gs_minus_sql = format!(
            "SELECT g, SUM(x - 1), SUM(x - 2) FROM {table} GROUP BY GROUPING SETS ((g), ())"
        );
        let gs_minus_plan = ctx_opt.sql(&gs_minus_sql).await?.into_optimized_plan()?;
        assert!(
            !format!("{gs_minus_plan}").contains("count("),
            "FoldSumConstant must not fold SUM(x - c) under GROUPING SETS, got:\n{gs_minus_plan}"
        );
        assert_sql_parity(&ctx_opt, &ctx_unopt, &gs_minus_sql).await?;

        let gs_plus_sql = format!(
            "SELECT g, SUM(x + 1), SUM(x + 2) FROM {table} GROUP BY GROUPING SETS ((g), ())"
        );
        assert_sql_parity(&ctx_opt, &ctx_unopt, &gs_plus_sql).await?;
    }

    let volatile_sql = "SELECT SUM(x - 1) FILTER (WHERE random() >= 0.0) FROM t_mixed";
    let volatile_plan = ctx_opt.sql(volatile_sql).await?.into_optimized_plan()?;
    assert!(
        !format!("{volatile_plan}").contains("count("),
        "volatile FILTER must not fold SUM into COUNT, got:\n{volatile_plan}"
    );
    Ok(())
}

#[tokio::test]
async fn eliminate_group_by_functional_dep_sql_plan_and_parity() -> Result<()> {
    let (ctx_opt, ctx_unopt) = make_contexts()?;

    for table in ["t_mixed", "t_all_null", "t_empty"] {
        let q_ip = format!(
            "SELECT ip, ip - 1, ip - 2, ip - 3, COUNT(*) AS c \
             FROM {table} \
             GROUP BY ip, ip - 1, ip - 2, ip - 3 \
             ORDER BY c DESC, ip ASC LIMIT 10"
        );
        let plan_ip = ctx_opt.sql(&q_ip).await?.into_optimized_plan()?;
        let (group_len, _) =
            find_first_aggregate(&plan_ip).expect("expected Aggregate in plan");
        assert_eq!(
            group_len, 1,
            "GROUP BY ip, ip - 1, ip - 2, ip - 3 must collapse to 1 group key, got:\n{plan_ip}"
        );
        assert_sql_parity_ordered(&ctx_opt, &ctx_unopt, &q_ip).await?;

        let q_multi = format!(
            "SELECT g, ip, g + ip AS s, COUNT(*) AS c \
             FROM {table} \
             GROUP BY g, ip, g + ip \
             HAVING g + ip > -1000 OR g + ip IS NULL \
             ORDER BY s, g, ip"
        );
        let plan_multi = ctx_opt.sql(&q_multi).await?.into_optimized_plan()?;
        let (group_len, _) =
            find_first_aggregate(&plan_multi).expect("expected Aggregate in plan");
        assert_eq!(
            group_len, 2,
            "GROUP BY g, ip, g + ip must collapse to 2 group keys, got:\n{plan_multi}"
        );
        assert_sql_parity_ordered(&ctx_opt, &ctx_unopt, &q_multi).await?;
    }
    Ok(())
}

#[tokio::test]
async fn eliminate_group_by_functional_dep_sql_guards_grouping_sets_and_volatile()
-> Result<()> {
    let (ctx_opt, ctx_unopt) = make_contexts()?;

    for table in ["t_mixed", "t_all_null", "t_empty"] {
        for sql in [
            format!(
                "SELECT ip, ip - 1, COUNT(*) FROM {table} GROUP BY GROUPING SETS ((ip, ip - 1), (ip))"
            ),
            format!(
                "SELECT ip, ip - 1, COUNT(*) FROM {table} GROUP BY ROLLUP (ip, ip - 1)"
            ),
            format!(
                "SELECT ip, ip - 1, COUNT(*) FROM {table} GROUP BY CUBE (ip, ip - 1)"
            ),
        ] {
            let plan = ctx_opt.sql(&sql).await?.into_optimized_plan()?;
            let plan_str = format!("{plan}");
            assert!(
                plan_str.contains("GROUPING SETS")
                    || plan_str.contains("ROLLUP")
                    || plan_str.contains("CUBE"),
                "GROUPING SETS / ROLLUP / CUBE must remain intact, got:\n{plan}"
            );
            assert_sql_parity(&ctx_opt, &ctx_unopt, &sql).await?;
        }
    }

    let volatile_sql = "SELECT ip, ip + CAST(floor(random() * 10) AS BIGINT), COUNT(*) \
                        FROM t_mixed \
                        GROUP BY ip, ip + CAST(floor(random() * 10) AS BIGINT)";
    let volatile_plan = ctx_opt.sql(volatile_sql).await?.into_optimized_plan()?;
    let (group_len, _) =
        find_first_aggregate(&volatile_plan).expect("expected Aggregate in plan");
    assert_eq!(
        group_len, 2,
        "volatile GROUP BY expression must NOT be eliminated, got:\n{volatile_plan}"
    );
    Ok(())
}
