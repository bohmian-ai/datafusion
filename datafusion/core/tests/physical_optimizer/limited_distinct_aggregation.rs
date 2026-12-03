// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Integration tests for [`LimitedDistinctAggregation`] physical optimizer rule

use insta::assert_snapshot;
use std::sync::Arc;

use crate::physical_optimizer::test_utils::{
    TestAggregate, build_group_by, get_optimized_plan, mock_data, parquet_exec_with_sort,
    schema,
};

use arrow::datatypes::DataType;
use arrow::{compute::SortOptions, util::pretty::pretty_format_batches};
use datafusion::prelude::SessionContext;
use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_execution::config::SessionConfig;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{self, cast, col};
use datafusion_physical_expr_common::sort_expr::PhysicalSortExpr;
use datafusion_physical_optimizer::PhysicalOptimizerRule;
use datafusion_physical_optimizer::limited_distinct_aggregation::LimitedDistinctAggregation;
use datafusion_physical_plan::{
    ExecutionPlan,
    aggregates::{AggregateExec, AggregateMode},
    collect, displayable,
    limit::{GlobalLimitExec, LocalLimitExec},
};

async fn run_plan_and_format(plan: Arc<dyn ExecutionPlan>) -> Result<String> {
    let cfg = SessionConfig::new().with_target_partitions(1);
    let ctx = SessionContext::new_with_config(cfg);
    let batches = collect(plan, ctx.task_ctx()).await?;
    let actual = format!("{}", pretty_format_batches(&batches)?);
    Ok(actual)
}

/// Construct test plan:
///
/// AggregateExec(mode=Final)
/// -- AggregateExec(mode=Partial)
fn distinct_aggregate_pair(
    input: Arc<dyn ExecutionPlan>,
    columns: &[&str],
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = input.schema();
    let group_by = build_group_by(
        &schema,
        columns.iter().map(|column| (*column).to_string()).collect(),
    );
    let partial = AggregateExec::try_new(
        AggregateMode::Partial,
        group_by.clone(),
        vec![],
        vec![],
        input,
        Arc::clone(&schema),
    )?;
    Ok(Arc::new(AggregateExec::try_new(
        AggregateMode::Final,
        group_by.as_final(),
        vec![],
        vec![],
        Arc::new(partial),
        schema,
    )?))
}

#[tokio::test]
async fn test_partial_final() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();

    // `SELECT a FROM DataSourceExec GROUP BY a LIMIT 4;`, Partial/Final AggregateExec
    let partial_agg = AggregateExec::try_new(
        AggregateMode::Partial,
        build_group_by(&schema.clone(), vec!["a".to_string()]),
        vec![],         /* aggr_expr */
        vec![],         /* filter_expr */
        source,         /* input */
        schema.clone(), /* input_schema */
    )?;
    let final_agg = AggregateExec::try_new(
        AggregateMode::Final,
        build_group_by(&schema.clone(), vec!["a".to_string()]),
        vec![],                /* aggr_expr */
        vec![],                /* filter_expr */
        Arc::new(partial_agg), /* input */
        schema.clone(),        /* input_schema */
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(final_agg),
        4, // fetch
    );
    let plan: Arc<dyn ExecutionPlan> = Arc::new(limit_exec);
    let formatted = get_optimized_plan(&plan)?;
    let actual = formatted.trim();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=4
      AggregateExec: mode=Final, gby=[a@0 as a], aggr=[], lim=[4]
        AggregateExec: mode=Partial, gby=[a@0 as a], aggr=[], lim=[4]
          DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    let expected = run_plan_and_format(plan).await?;
    assert_snapshot!(
        expected,
        @r"
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    |   |
    | 4 |
    +---+
    "
    );

    Ok(())
}

// Ensure operator respects the soft limit and stops early: `AggregateExec`'s
// `output_rows` metric should be smaller than the total distinct group count.
#[tokio::test]
async fn limited_distinct_aggregate_stream_respects_soft_limit() -> Result<()> {
    // Snapshot for an aggregate operator node from `EXPLAIN ANALYZE`.
    //
    // Example: In an `EXPLAIN ANALYZE` output
    // ```txt
    // AggregateExec: mode=partial, limit=10, metrics=[output_rows=100, ...]
    // ```
    // we get:
    // ```txt
    // AggregateRuntimeMetric {
    //     mode: Partial,
    //     limit: Some(10),
    //     output_rows: 100,
    // }
    // ```
    #[derive(Debug)]
    struct AggregateRuntimeMetric {
        mode: AggregateMode,
        limit: Option<usize>,
        output_rows: usize,
    }

    fn collect_aggregate_runtime_metrics(
        plan: &Arc<dyn ExecutionPlan>,
        metrics: &mut Vec<AggregateRuntimeMetric>,
    ) {
        if let Some(agg) = plan.downcast_ref::<AggregateExec>() {
            let output_rows = agg
                .metrics()
                .and_then(|metrics| metrics.aggregate_by_name().output_rows())
                .expect("AggregateExec should record output_rows after execution");

            metrics.push(AggregateRuntimeMetric {
                mode: *agg.mode(),
                limit: agg.limit_options().map(|config| config.limit()),
                output_rows,
            });
        }

        for child in plan.children() {
            collect_aggregate_runtime_metrics(child, metrics);
        }
    }

    fn aggregate_runtime_metrics(
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Vec<AggregateRuntimeMetric> {
        let mut metrics = vec![];
        collect_aggregate_runtime_metrics(plan, &mut metrics);
        metrics
    }

    let cfg = SessionConfig::new()
        .with_target_partitions(2)
        .with_batch_size(10)
        .set_bool("datafusion.execution.enable_migration_aggregate", true);
    let ctx = SessionContext::new_with_config(cfg);

    let dataframe = ctx
        .sql(
            "SELECT DISTINCT value % 100000 AS v \
             FROM generate_series(1000000) \
             LIMIT 10",
        )
        .await?;
    let plan = dataframe.create_physical_plan().await?;
    let formatted_plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        formatted_plan.contains("AggregateExec: mode=Partial"),
        "expected a partial aggregate in plan:\n{formatted_plan}"
    );
    assert!(
        formatted_plan.contains("AggregateExec: mode=FinalPartitioned"),
        "expected a final partitioned aggregate in plan:\n{formatted_plan}"
    );

    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        10
    );

    let metrics = aggregate_runtime_metrics(&plan);
    let partial = metrics
        .iter()
        .find(|metric| metric.mode == AggregateMode::Partial)
        .expect("expected partial aggregate metrics");
    let final_aggregate = metrics
        .iter()
        .find(|metric| {
            matches!(
                metric.mode,
                AggregateMode::Final | AggregateMode::FinalPartitioned
            )
        })
        .expect("expected final aggregate metrics");

    assert_eq!(partial.limit, Some(10));
    assert_eq!(final_aggregate.limit, Some(10));

    assert!(
        partial.output_rows <= 100,
        "partial aggregate should stop before emitting all distinct groups: {metrics:?}"
    );
    assert!(
        final_aggregate.output_rows <= 100,
        "final aggregate should stop before emitting all distinct groups: {metrics:?}"
    );

    Ok(())
}

// Ensure operator respects the soft limit and stops early: `AggregateExec`'s
// `output_rows` metric should be smaller than the total distinct group count.
#[tokio::test]
async fn single_distinct_aggregate_stream_respects_soft_limit() -> Result<()> {
    // Snapshot for an aggregate operator node from `EXPLAIN ANALYZE`.
    //
    // Example: In an `EXPLAIN ANALYZE` output
    // ```txt
    // AggregateExec: mode=single, aggr=[], lim=[10], metrics=[output_rows=10, ...]
    //   ProjectionExec: metrics=[output_rows=10, ...]
    // ```
    //
    // `output_rows` comes from the `AggregateExec` itself, while `input_rows`
    // is the `output_rows` metric of its direct input operator (such as a `ProjectionExec`).
    // Tracking both distinguishes early input termination from the downstream `LimitExec`
    // merely stopping after it receives enough output rows.
    //
    // we get:
    // ```txt
    // AggregateRuntimeMetric {
    //     mode: Single,
    //     limit: Some(10),
    //     input_rows: 10,
    //     output_rows: 10,
    // }
    // ```
    #[derive(Debug)]
    struct AggregateRuntimeMetric {
        mode: AggregateMode,
        limit: Option<usize>,
        input_rows: usize,
        output_rows: usize,
    }

    fn collect_aggregate_runtime_metrics(
        plan: &Arc<dyn ExecutionPlan>,
        metrics: &mut Vec<AggregateRuntimeMetric>,
    ) {
        if let Some(agg) = plan.downcast_ref::<AggregateExec>() {
            let input_rows = agg
                .input()
                .metrics()
                .and_then(|metrics| metrics.aggregate_by_name().output_rows())
                .expect("The input Exec should record output_rows after execution");

            let output_rows = agg
                .metrics()
                .and_then(|metrics| metrics.aggregate_by_name().output_rows())
                .expect("AggregateExec should record output_rows after execution");

            metrics.push(AggregateRuntimeMetric {
                mode: *agg.mode(),
                limit: agg.limit_options().map(|config| config.limit()),
                input_rows,
                output_rows,
            });
        }

        for child in plan.children() {
            collect_aggregate_runtime_metrics(child, metrics);
        }
    }

    fn aggregate_runtime_metrics(
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Vec<AggregateRuntimeMetric> {
        let mut metrics = vec![];
        collect_aggregate_runtime_metrics(plan, &mut metrics);
        metrics
    }

    let cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(10)
        .set_bool("datafusion.execution.enable_migration_aggregate", true);

    let ctx = SessionContext::new_with_config(cfg);

    let dataframe = ctx
        .sql(
            "SELECT DISTINCT value % 100000 AS v \
             FROM generate_series(1000000) \
             LIMIT 10",
        )
        .await?;
    let plan = dataframe.create_physical_plan().await?;
    let formatted_plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        formatted_plan.contains("AggregateExec: mode=Single"),
        "expected a single aggregate in plan:\n{formatted_plan}"
    );

    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        10
    );

    let metrics = aggregate_runtime_metrics(&plan);
    let single = metrics
        .iter()
        .find(|metric| metric.mode == AggregateMode::Single)
        .expect("expected single aggregate metrics");

    assert_eq!(single.limit, Some(10));

    assert!(
        single.input_rows <= 10,
        "single aggregate should stop reading input after reaching the soft limit: {metrics:?}"
    );

    assert!(
        single.output_rows <= 10,
        "single aggregate should stop before emitting all distinct groups: {metrics:?}"
    );

    Ok(())
}

/// This optimizer rule is guaranteed to have input shape
///
/// AggregateExec(mode=Final)
///   AggregateExec(mode=Partial)
///
/// Combining compatible final/partial aggregate pair into one single aggregate
/// happen in later optimizer phase, so no-op here.
#[tokio::test]
async fn test_single_local_is_unchanged() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();

    // A prebuilt Single aggregate is outside this rule's final/partial contract.
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema.clone(), vec!["a".to_string()]),
        vec![],         /* aggr_expr */
        vec![],         /* filter_expr */
        source,         /* input */
        schema.clone(), /* input_schema */
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(single_agg),
        4, // fetch
    );
    let plan = LimitedDistinctAggregation::new()
        .optimize(Arc::new(limit_exec), &ConfigOptions::new())?;
    let actual = displayable(plan.as_ref()).indent(true).to_string();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=4
      AggregateExec: mode=Single, gby=[a@0 as a], aggr=[]
        DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    let expected = run_plan_and_format(plan).await?;
    assert_snapshot!(
        expected,
        @r"
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    |   |
    | 4 |
    +---+
    "
    );
    Ok(())
}

/// See comments for `test_single_local_is_unchanged`
#[tokio::test]
async fn test_single_global_is_unchanged() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();

    // A global limit also leaves a prebuilt Single aggregate unchanged.
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema.clone(), vec!["a".to_string()]),
        vec![],         /* aggr_expr */
        vec![],         /* filter_expr */
        source,         /* input */
        schema.clone(), /* input_schema */
    )?;
    let limit_exec = GlobalLimitExec::new(
        Arc::new(single_agg),
        1,       // skip
        Some(3), // fetch
    );
    let plan = LimitedDistinctAggregation::new()
        .optimize(Arc::new(limit_exec), &ConfigOptions::new())?;
    let actual = displayable(plan.as_ref()).indent(true).to_string();
    assert_snapshot!(
        actual,
        @r"
    GlobalLimitExec: skip=1, fetch=3
      AggregateExec: mode=Single, gby=[a@0 as a], aggr=[]
        DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    let expected = run_plan_and_format(plan).await?;
    assert_snapshot!(
        expected,
        @r"
    +---+
    | a |
    +---+
    | 2 |
    |   |
    | 4 |
    +---+
    "
    );
    Ok(())
}

/// For nested aggregation with limit, the limit only get pushed into parent aggregation
#[tokio::test]
async fn test_distinct_cols_different_than_group_by_cols() -> Result<()> {
    let source = mock_data()?;

    // Each DISTINCT operation has its own final/partial pair.
    let group_by_agg = distinct_aggregate_pair(source, &["a", "b"])?;
    let distinct_agg = distinct_aggregate_pair(group_by_agg, &["a"])?;
    let limit_exec = LocalLimitExec::new(
        distinct_agg,
        4, // fetch
    );
    // Only the outer pair receives the hint: four distinct (a, b) pairs might
    // contain fewer than four distinct a values.
    let plan = LimitedDistinctAggregation::new()
        .optimize(Arc::new(limit_exec), &ConfigOptions::new())?;
    let actual = displayable(plan.as_ref()).indent(true).to_string();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=4
      AggregateExec: mode=Final, gby=[a@0 as a], aggr=[], lim=[4]
        AggregateExec: mode=Partial, gby=[a@0 as a], aggr=[], lim=[4]
          AggregateExec: mode=Final, gby=[a@0 as a, b@1 as b], aggr=[]
            AggregateExec: mode=Partial, gby=[a@0 as a, b@1 as b], aggr=[]
              DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    let expected = run_plan_and_format(plan).await?;
    assert_snapshot!(
        expected,
        @r"
    +---+
    | a |
    +---+
    | 1 |
    | 2 |
    |   |
    | 4 |
    +---+
    "
    );
    Ok(())
}

#[test]
fn test_has_order_by() -> Result<()> {
    let schema = schema();
    let sort_key = [PhysicalSortExpr {
        expr: col("a", &schema)?,
        options: SortOptions::default(),
    }]
    .into();
    let source = parquet_exec_with_sort(schema.clone(), vec![sort_key]);

    // `SELECT a FROM DataSourceExec WHERE a > 1 GROUP BY a LIMIT 10;`, Single AggregateExec
    // the `a > 1` filter is applied in the AggregateExec
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema, vec!["a".to_string()]),
        vec![], /* aggr_expr */
        vec![], /* filter_expr */
        source, /* input */
        schema, /* input_schema */
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(single_agg),
        10, // fetch
    );
    // expected not to push the limit to the AggregateExec
    let plan: Arc<dyn ExecutionPlan> = Arc::new(limit_exec);
    let formatted = get_optimized_plan(&plan)?;
    let actual = formatted.trim();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=10
      AggregateExec: mode=Single, gby=[a@0 as a], aggr=[], group_clustering_mode=Full
        DataSourceExec: file_groups={1 group: [[x]]}, projection=[a, b, c, d, e], output_ordering=[a@0 ASC], file_type=parquet
    "
    );
    Ok(())
}

#[test]
fn test_no_group_by() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();

    // `SELECT COUNT(*) FROM DataSourceExec LIMIT 10;`, Single AggregateExec
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema, vec![]),
        vec![Arc::new(TestAggregate::CountStar.count_expr(&schema))],
        vec![None],
        source,
        schema,
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(single_agg),
        10, // fetch
    );
    // expected not to push the limit to the AggregateExec
    let plan: Arc<dyn ExecutionPlan> = Arc::new(limit_exec);
    let formatted = get_optimized_plan(&plan)?;
    let actual = formatted.trim();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=10
      AggregateExec: mode=Single, gby=[], aggr=[COUNT(*)]
        DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    Ok(())
}

#[test]
fn test_has_aggregate_expression() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();
    let agg = TestAggregate::new_count_star();

    // `SELECT <aggregate with no expressions> FROM DataSourceExec LIMIT 10;`, Single AggregateExec
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema, vec!["a".to_string()]),
        vec![Arc::new(agg.count_expr(&schema))], /* aggr_expr */
        vec![None],                              /* filter_expr */
        source,                                  /* input */
        schema.clone(),                          /* input_schema */
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(single_agg),
        10, // fetch
    );
    // expected not to push the limit to the AggregateExec
    let plan: Arc<dyn ExecutionPlan> = Arc::new(limit_exec);
    let formatted = get_optimized_plan(&plan)?;
    let actual = formatted.trim();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=10
      AggregateExec: mode=Single, gby=[a@0 as a], aggr=[COUNT(*)]
        DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    Ok(())
}

#[test]
fn test_has_filter() -> Result<()> {
    let source = mock_data()?;
    let schema = source.schema();

    // `SELECT a FROM DataSourceExec WHERE a > 1 GROUP BY a LIMIT 10;`, Single AggregateExec
    // the `a > 1` filter is applied in the AggregateExec
    let filter_expr = Some(expressions::binary(
        col("a", &schema)?,
        Operator::Gt,
        cast(expressions::lit(1u32), &schema, DataType::Int32)?,
        &schema,
    )?);
    let agg = TestAggregate::new_count_star();
    let single_agg = AggregateExec::try_new(
        AggregateMode::Single,
        build_group_by(&schema.clone(), vec!["a".to_string()]),
        vec![Arc::new(agg.count_expr(&schema))], /* aggr_expr */
        vec![filter_expr],                       /* filter_expr */
        source,                                  /* input */
        schema.clone(),                          /* input_schema */
    )?;
    let limit_exec = LocalLimitExec::new(
        Arc::new(single_agg),
        10, // fetch
    );
    // expected not to push the limit to the AggregateExec
    // TODO(msirek): open an issue for `filter_expr` of `AggregateExec` not printing out
    let plan: Arc<dyn ExecutionPlan> = Arc::new(limit_exec);
    let formatted = get_optimized_plan(&plan)?;
    let actual = formatted.trim();
    assert_snapshot!(
        actual,
        @r"
    LocalLimitExec: fetch=10
      AggregateExec: mode=Single, gby=[a@0 as a], aggr=[COUNT(*)]
        DataSourceExec: partitions=1, partition_sizes=[1]
    "
    );
    Ok(())
}

#[tokio::test]
async fn test_limited_groups_with_count_preserves_exact_aggregates() -> Result<()> {
    // ClickBench Q17 shape: `GROUP BY k1, k2 LIMIT 10` with `COUNT(*)` and `SUM(...)`.
    // Every returned group MUST have its exact full-table aggregate values even when
    // additional rows for those groups arrive late in the stream after the group set freezes.
    let cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(64);
    let ctx = SessionContext::new_with_config(cfg);

    // 100 distinct keys repeated 5 times each across 500 rows (each key's true COUNT(*) = 5,
    // SUM(v) = 5 * key).
    let df = ctx
        .sql(
            "SELECT k1, k2, COUNT(*) AS cnt, SUM(k1) AS total \
             FROM (SELECT (value % 100) AS k1, CAST(value % 100 AS VARCHAR) AS k2 \
                   FROM generate_series(1, 500)) t \
             GROUP BY k1, k2 \
             LIMIT 10",
        )
        .await?;
    let batches = df.collect().await?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 10);

    for batch in &batches {
        let k1s = batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        let cnts = batch
            .column(2)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        let totals = batch
            .column(3)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let k = k1s.value(row);
            assert_eq!(cnts.value(row), 5, "exact COUNT(*) required for key {k}");
            assert_eq!(
                totals.value(row),
                5 * k,
                "exact SUM required for key {k}"
            );
        }
    }

    Ok(())
}

/// Regression test for REV-001: spilling under `LimitedGroups` in `Single` mode
/// must never clear the frozen group selection and admit previously discarded
/// keys with incomplete aggregates.
#[tokio::test]
async fn test_limited_groups_spill_exactness_single_mode() -> Result<()> {
    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_plan::metrics::MetricValue;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, false),
        Field::new("k2", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // 10 separate batches of 6 rows: 5 retained keys `(1,1)..(5,5)` each with a
    // 2 KiB payload, plus `(0,0)` with "a". With `LIMIT 5`, `(1,1)..(5,5)` are
    // frozen (~20 KiB each, ~100+ KiB combined > 85 KiB pool) while `(0,0)` is
    // discarded, forcing a spill mid-stream while replay of one group at a time
    // (~20 KiB per group) fits easily inside the 85 KiB pool.
    // In the second half of batches, `(0,0)` precedes the retained keys so any
    // bug that cleared `group_values` on spill would admit `(0,0)` with an
    // incomplete count and emit it first from sorted spill replay.
    let payload = "x".repeat(2048);
    let num_batches = 10usize;
    let mut input_batches = Vec::with_capacity(num_batches);
    for i in 0..num_batches {
        let (k1, k2, p) = if i < num_batches / 2 {
            (
                vec![1, 2, 3, 4, 5, 0],
                vec![1, 2, 3, 4, 5, 0],
                vec![
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                    "a",
                ],
            )
        } else {
            (
                vec![0, 1, 2, 3, 4, 5],
                vec![0, 1, 2, 3, 4, 5],
                vec![
                    "a",
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                    payload.as_str(),
                ],
            )
        };
        input_batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(k1)),
                Arc::new(Int64Array::from(k2)),
                Arc::new(StringArray::from(p)),
            ],
        )?);
    }

    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(85 * 1024)))
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::OsTmpDirectory),
        )
        .build_arc()?;
    let cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(1)
        .set_bool("datafusion.execution.enable_migration_aggregate", true);
    let ctx = SessionContext::new_with_config_rt(cfg, runtime);
    ctx.register_table(
        "t",
        Arc::new(datafusion::datasource::MemTable::try_new(
            Arc::clone(&schema),
            vec![input_batches],
        )?),
    )?;

    let sql = "SELECT k1, k2, COUNT(*) AS cnt, STRING_AGG(payload, ',') AS joined \
               FROM t GROUP BY k1, k2 LIMIT 5";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;

    fn total_spills(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let mut spills = 0;
        if let Some(agg) = plan.downcast_ref::<AggregateExec>()
            && let Some(metrics) = agg.metrics()
        {
            for m in metrics.iter() {
                if let MetricValue::SpillCount(c) = m.value() {
                    spills += c.value();
                }
            }
        }
        for child in plan.children() {
            spills += total_spills(child);
        }
        spills
    }
    assert!(
        total_spills(&plan) > 0,
        "expected constrained memory pool to trigger spilling in Single mode"
    );

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 5);
    for batch in &batches {
        let k1s = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let k2s = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let cnts = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let (k1, k2, cnt) = (k1s.value(row), k2s.value(row), cnts.value(row));
            assert_eq!(
                cnt, num_batches as i64,
                "returned group ({k1}, {k2}) must have exact full-input COUNT(*)={num_batches} after spilling"
            );
        }
    }

    Ok(())
}

/// Regression test for REV-001: spilling under `LimitedGroups` in `Partial -> Final`
/// mode must never clear the frozen group selection and admit previously discarded
/// keys with incomplete aggregates.
#[tokio::test]
async fn test_limited_groups_spill_exactness_partial_final_mode() -> Result<()> {
    use arrow::array::{Int64Array, RecordBatch, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_plan::metrics::MetricValue;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int64, false),
        Field::new("k2", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));

    // Split across 2 partitions with `repartition_aggregations = false` so the
    // physical plan is Partial (2 partitions) -> CoalescePartitions -> Final (1 partition).
    // With `LIMIT 2`, Final freezes 2 groups (~50 KiB each, ~100 KiB combined > 80 KiB pool),
    // forcing Final to spill while each individual group fits in sorted spill replay.
    let payload = "y".repeat(2560);
    let batches_per_partition = 10usize;
    let mut part0 = Vec::with_capacity(batches_per_partition);
    let mut part1 = Vec::with_capacity(batches_per_partition);
    for _ in 0..batches_per_partition {
        part0.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 0])),
                Arc::new(Int64Array::from(vec![1, 2, 0])),
                Arc::new(StringArray::from(vec![
                    payload.as_str(),
                    payload.as_str(),
                    "a",
                ])),
            ],
        )?);
        part1.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![0, 1, 2])),
                Arc::new(Int64Array::from(vec![0, 1, 2])),
                Arc::new(StringArray::from(vec![
                    "a",
                    payload.as_str(),
                    payload.as_str(),
                ])),
            ],
        )?);
    }

    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(80 * 1024)))
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::OsTmpDirectory),
        )
        .build_arc()?;
    let cfg = SessionConfig::new()
        .with_target_partitions(2)
        .with_batch_size(3)
        .with_repartition_aggregations(false)
        .set_bool("datafusion.execution.enable_migration_aggregate", true);
    let ctx = SessionContext::new_with_config_rt(cfg, runtime);
    ctx.register_table(
        "t",
        Arc::new(datafusion::datasource::MemTable::try_new(
            Arc::clone(&schema),
            vec![part0, part1],
        )?),
    )?;

    let sql = "SELECT k1, k2, COUNT(*) AS cnt, STRING_AGG(payload, ',') AS joined \
               FROM t GROUP BY k1, k2 LIMIT 2";
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;

    fn total_final_spills(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let mut spills = 0;
        if let Some(agg) = plan.downcast_ref::<AggregateExec>()
            && matches!(
                agg.mode(),
                AggregateMode::Final | AggregateMode::FinalPartitioned
            )
            && let Some(metrics) = agg.metrics()
        {
            for m in metrics.iter() {
                if let MetricValue::SpillCount(c) = m.value() {
                    spills += c.value();
                }
            }
        }
        for child in plan.children() {
            spills += total_final_spills(child);
        }
        spills
    }
    assert!(
        total_final_spills(&plan) > 0,
        "expected constrained memory pool to trigger spilling in Final mode"
    );

    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(total_rows, 2);
    let expected_cnt = (batches_per_partition * 2) as i64;
    for batch in &batches {
        let k1s = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let k2s = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let cnts = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let (k1, k2, cnt) = (k1s.value(row), k2s.value(row), cnts.value(row));
            assert_eq!(
                cnt, expected_cnt,
                "returned group ({k1}, {k2}) must have exact full-input COUNT(*)={expected_cnt} after Final spill"
            );
        }
    }

    Ok(())
}

/// Regression test for REV-003: verifies `LimitedGroups` enforces the `<= N`
/// retained-group bound and exact aggregate values on single-column integer,
/// single-column `Utf8View`, and multi-column schemas with `> N` distinct keys
/// and late duplicates.
#[tokio::test]
async fn test_limited_groups_single_column_int_utf8view_and_multi_column_bound_and_exactness()
-> Result<()> {
    use arrow::array::{Int64Array, RecordBatch, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};

    let schema = Arc::new(Schema::new(vec![
        Field::new("k_int", DataType::Int64, false),
        Field::new("k_view", DataType::Utf8View, false),
        Field::new("v", DataType::Int64, false),
    ]));

    // 50 distinct keys repeated 4 times across 4 separate batches so late
    // duplicates arrive after the group set freezes at LIMIT 5.
    let distinct = 50i64;
    let repeats = 4i64;
    let mut input_batches = Vec::new();
    for _ in 0..repeats {
        input_batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..distinct)),
                Arc::new(StringViewArray::from_iter_values(
                    (0..distinct).map(|k| format!("view-key-{k:04}-non-inline")),
                )),
                Arc::new(Int64Array::from_iter_values((0..distinct).map(|k| k + 1))),
            ],
        )?);
    }

    let cfg = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(50)
        .set_bool("datafusion.execution.enable_migration_aggregate", true);
    let ctx = SessionContext::new_with_config(cfg);
    ctx.register_table(
        "t",
        Arc::new(datafusion::datasource::MemTable::try_new(
            Arc::clone(&schema),
            vec![input_batches],
        )?),
    )?;

    fn max_agg_output_rows(plan: &Arc<dyn ExecutionPlan>) -> usize {
        let mut max_rows = 0;
        if let Some(agg) = plan.downcast_ref::<AggregateExec>()
            && let Some(rows) = agg
                .metrics()
                .and_then(|m| m.aggregate_by_name().output_rows())
        {
            max_rows = max_rows.max(rows);
        }
        for child in plan.children() {
            max_rows = max_rows.max(max_agg_output_rows(child));
        }
        max_rows
    }

    let queries = [
        (
            "single_int",
            "SELECT k_int, COUNT(*) AS cnt, SUM(v) AS total FROM t GROUP BY k_int LIMIT 5",
        ),
        (
            "single_utf8view",
            "SELECT k_view, COUNT(*) AS cnt, SUM(v) AS total FROM t GROUP BY k_view LIMIT 5",
        ),
        (
            "multi_col",
            "SELECT k_int, k_view, COUNT(*) AS cnt, SUM(v) AS total FROM t GROUP BY k_int, k_view LIMIT 5",
        ),
    ];

    for (label, sql) in queries {
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows, 5, "{label}: expected 5 output rows");
        assert!(
            max_agg_output_rows(&plan) <= 5,
            "{label}: AggregateExec must bound retained/emitted groups to <= 5, got {}",
            max_agg_output_rows(&plan)
        );

        for batch in &batches {
            let cnt_col = batch
                .column(batch.num_columns() - 2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let sum_col = batch
                .column(batch.num_columns() - 1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for row in 0..batch.num_rows() {
                assert_eq!(
                    cnt_col.value(row),
                    repeats,
                    "{label}: exact COUNT(*)={repeats} required for every retained group"
                );
                assert_eq!(
                    sum_col.value(row) % repeats,
                    0,
                    "{label}: exact SUM(v) must be divisible by {repeats}"
                );
            }
        }
    }

    Ok(())
}
