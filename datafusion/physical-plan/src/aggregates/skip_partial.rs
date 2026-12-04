// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::record_batch::RecordBatch;

use crate::metrics;

/// Minimum cumulative rows required before 2 consecutive high-ratio batches
/// can trigger the fast high-cardinality bypass ahead of `probe_rows_threshold`.
const ADAPTIVE_FAST_BYPASS_MIN_ROWS: usize = 8_192;

/// Minimum cumulative rows required for a single high-cardinality probe
/// sample to trigger the fast bypass without waiting for a second batch.
const ADAPTIVE_FAST_BYPASS_SUSTAINED_ROWS: usize = 16_384;

/// Number of consecutive high-cardinality batches required for the early
/// fast bypass when cumulative rows are between [`ADAPTIVE_FAST_BYPASS_MIN_ROWS`]
/// and [`ADAPTIVE_FAST_BYPASS_SUSTAINED_ROWS`].
const ADAPTIVE_FAST_BYPASS_CONSECUTIVE_BATCHES: u8 = 2;

/// Group count above which partial-aggregation hash tables spill out of L2
/// cache and adaptive cost-based skip thresholds engage.
const ADAPTIVE_L2_GROUPS_THRESHOLD: usize = 65_536;

/// Group count above which partial-aggregation hash tables spill out of L3
/// cache and require stronger reduction to justify partial hashing.
const ADAPTIVE_L3_GROUPS_THRESHOLD: usize = 262_144;

/// Group count above which per-partition partial-aggregation hash tables are
/// deeply DRAM-bound (for example multi-million-entry string maps across many
/// partitions) and only very strong reduction justifies partial hashing.
const ADAPTIVE_DRAM_GROUPS_THRESHOLD: usize = 524_288;

/// Minimum rows in a batch before marginal new-group rate is sampled for
/// regime-shift detection.
const ADAPTIVE_MIN_MARGINAL_BATCH_ROWS: usize = 4_096;

/// Number of consecutive high-cardinality batches required before marginal
/// regime-shift detection triggers skipping.
const ADAPTIVE_CONSECUTIVE_MARGINAL_BATCHES: u8 = 2;

/// Tracks if the aggregate should skip partial aggregations
///
/// Used by [`crate::aggregates::hash_stream::PartialHashAggregateStream`].
pub(super) struct SkipAggregationProbe {
    // ========================================================================
    // PROPERTIES:
    // These fields are initialized at the start and remain constant throughout
    // the execution.
    // ========================================================================
    /// Aggregation ratio check performed when the number of input rows exceeds
    /// this threshold (from `SessionConfig`)
    probe_rows_threshold: usize,
    /// Maximum ratio of `num_groups` to `input_rows` for continuing aggregation
    /// (from `SessionConfig`). If the ratio exceeds this value, aggregation
    /// is skipped and input rows are directly converted to output
    probe_ratio_threshold: f64,

    // ========================================================================
    // STATES:
    // Fields changes during execution. Can be buffer, or state flags that
    // influence the execution in the parent aggregate stream
    // ========================================================================
    /// Number of processed input rows (updated during probing)
    input_rows: usize,
    /// Number of total group values for `input_rows` (updated during probing)
    num_groups: usize,

    /// Flag indicating further data aggregation may be skipped (decision made
    /// when probing complete)
    should_skip: bool,
    /// Flag indicating further updates of `SkipAggregationProbe` state won't
    /// make any effect (set either while probing or on probing completion)
    is_locked: bool,
    /// Consecutive batches above [`ADAPTIVE_L2_GROUPS_THRESHOLD`] whose
    /// marginal new-group ratio exceeded `probe_ratio_threshold`.
    consecutive_high_marginal_batches: u8,
    /// Consecutive early-probe batches whose marginal new-group ratio exceeded
    /// `probe_ratio_threshold` before reaching `probe_rows_threshold`.
    consecutive_fast_high_cardinality_batches: u8,

    // ========================================================================
    // METRICS:
    // ========================================================================
    /// Number of rows where state was output without aggregation.
    ///
    /// * If 0, all input rows were aggregated (should_skip was always false)
    ///
    /// * if greater than zero, the number of rows which were output directly
    ///   without aggregation
    skipped_aggregation_rows: metrics::Count,
}

impl SkipAggregationProbe {
    pub(super) fn new(
        probe_rows_threshold: usize,
        probe_ratio_threshold: f64,
        skipped_aggregation_rows: metrics::Count,
    ) -> Self {
        Self {
            input_rows: 0,
            num_groups: 0,
            probe_rows_threshold,
            probe_ratio_threshold,
            should_skip: false,
            is_locked: false,
            consecutive_high_marginal_batches: 0,
            consecutive_fast_high_cardinality_batches: 0,
            skipped_aggregation_rows,
        }
    }

    /// Computes the cost-based effective skip ratio threshold for the current
    /// number of distinct groups.
    ///
    /// Below [`ADAPTIVE_L2_GROUPS_THRESHOLD`], the configured threshold is used
    /// verbatim. Above L2, L3, and DRAM-bound group counts, partial hashing
    /// pays severe cache-miss, rehash, and string-copy penalties, so a
    /// progressively tighter reduction ratio is required to keep partial
    /// aggregation enabled.
    fn effective_ratio_threshold(&self, num_groups: usize) -> f64 {
        if num_groups >= ADAPTIVE_DRAM_GROUPS_THRESHOLD {
            self.probe_ratio_threshold * 0.3
        } else if num_groups >= ADAPTIVE_L3_GROUPS_THRESHOLD {
            self.probe_ratio_threshold * 0.5
        } else if num_groups >= ADAPTIVE_L2_GROUPS_THRESHOLD {
            self.probe_ratio_threshold * 0.8
        } else {
            self.probe_ratio_threshold
        }
    }

    /// Updates `SkipAggregationProbe` state:
    /// - increments the number of input rows
    /// - replaces the number of groups with the new value
    /// - on `probe_rows_threshold` exceeded calculates
    ///   aggregation ratio (with cost-based cardinality scaling and marginal
    ///   regime-shift detection) and sets `should_skip` flag
    /// - if `should_skip` is set, locks further state updates
    pub(super) fn update_state(&mut self, input_rows: usize, num_groups: usize) {
        if self.is_locked {
            return;
        }
        let prev_groups = self.num_groups;
        self.input_rows += input_rows;
        self.num_groups = num_groups;

        // Fast sustained high-cardinality bypass: before reaching
        // `probe_rows_threshold`, require sustained evidence (>= 16,384 rows,
        // or 2 consecutive high-ratio batches reaching >= 8,192 rows) strictly
        // above the configured `probe_ratio_threshold` so a short unique
        // prefix followed by heavy repetition does not disable partial
        // aggregation.
        if self.input_rows < self.probe_rows_threshold
            && self.probe_rows_threshold < usize::MAX
            && self.probe_ratio_threshold < 1.0
            && input_rows > 0
        {
            let cumulative_ratio = self.num_groups as f64 / self.input_rows as f64;
            let delta_groups = num_groups.saturating_sub(prev_groups);
            let marginal_ratio = delta_groups as f64 / input_rows as f64;
            if marginal_ratio > self.probe_ratio_threshold {
                self.consecutive_fast_high_cardinality_batches = self
                    .consecutive_fast_high_cardinality_batches
                    .saturating_add(1);
            } else {
                self.consecutive_fast_high_cardinality_batches = 0;
            }

            let sustained_rows = self.input_rows >= ADAPTIVE_FAST_BYPASS_SUSTAINED_ROWS;
            let sustained_batches = self.input_rows >= ADAPTIVE_FAST_BYPASS_MIN_ROWS
                && self.consecutive_fast_high_cardinality_batches
                    >= ADAPTIVE_FAST_BYPASS_CONSECUTIVE_BATCHES;
            if cumulative_ratio > self.probe_ratio_threshold
                && (sustained_rows || sustained_batches)
            {
                self.should_skip = true;
                self.is_locked = true;
                return;
            }
        }

        if self.input_rows >= self.probe_rows_threshold {
            let cumulative_ratio = self.num_groups as f64 / self.input_rows as f64;
            let effective_threshold = self.effective_ratio_threshold(self.num_groups);
            let cumulative_exceeded = cumulative_ratio > effective_threshold;

            // Track consecutive high-cardinality batches once the table is
            // already large, catching sorted/clustered regime shifts early.
            if self.num_groups >= ADAPTIVE_L2_GROUPS_THRESHOLD
                && input_rows >= ADAPTIVE_MIN_MARGINAL_BATCH_ROWS
            {
                let delta_groups = num_groups.saturating_sub(prev_groups);
                let marginal_ratio = delta_groups as f64 / input_rows as f64;
                if marginal_ratio > effective_threshold {
                    self.consecutive_high_marginal_batches =
                        self.consecutive_high_marginal_batches.saturating_add(1);
                } else {
                    self.consecutive_high_marginal_batches = 0;
                }
            } else {
                self.consecutive_high_marginal_batches = 0;
            }

            self.should_skip = cumulative_exceeded
                || self.consecutive_high_marginal_batches
                    >= ADAPTIVE_CONSECUTIVE_MARGINAL_BATCHES;
            // Set is_locked to true only if we have decided to skip, otherwise we can try to skip
            // during processing the next record_batch.
            self.is_locked = self.should_skip;
        }
    }

    pub(super) fn should_skip(&self) -> bool {
        self.should_skip
    }

    /// Record the number of rows that were output directly without aggregation
    pub(super) fn record_skipped(&mut self, batch: &RecordBatch) {
        self.skipped_aggregation_rows.add(batch.num_rows());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregates::grouped_hash_stream::GroupedHashAggregateStream;
    use crate::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
    use crate::execution_plan::ExecutionPlan;
    use crate::test::TestMemoryExec;

    use std::sync::Arc;

    use arrow::array::Int32Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::Result;
    use datafusion_execution::TaskContext;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use futures::StreamExt;

    // Migrated to PartialHashAggregateStream coverage in hash_stream.rs;
    // kept here for the legacy GroupedHashAggregateStream implementation.
    #[tokio::test]
    async fn test_skip_aggregation_probe_not_locked_until_skip() -> Result<()> {
        // Test that the probe is not locked until we actually decide to skip.
        // This allows us to continue evaluating the skip condition across multiple batches.
        //
        // Scenario:
        // - Batch 1: Hits rows threshold but NOT ratio threshold (low cardinality) -> don't skip
        // - Batch 2: Now hits ratio threshold (high cardinality) -> skip
        //
        // Without the fix, the probe would be locked after batch 1, preventing the skip
        // decision from being made on batch 2.

        let schema = Arc::new(Schema::new(vec![
            Field::new("group_col", DataType::Int32, false),
            Field::new("value_col", DataType::Int32, false),
        ]));

        // Configure thresholds:
        // - probe_rows_threshold: 100 rows
        // - probe_ratio_threshold: 0.8 (80%)
        let probe_rows_threshold = 100;
        let probe_ratio_threshold = 0.8;

        // Batch 1: 100 rows with only 10 unique groups
        // Ratio: 10/100 = 0.1 (10%) < 0.8 -> should NOT skip
        // This will hit the rows threshold but not the ratio threshold
        let batch1_rows = 100;
        let batch1_groups = 10;
        let mut group_ids_batch1 = Vec::new();
        for i in 0..batch1_rows {
            group_ids_batch1.push((i % batch1_groups) as i32);
        }
        let values_batch1: Vec<i32> = vec![1; batch1_rows];

        let batch1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch1)),
                Arc::new(Int32Array::from(values_batch1)),
            ],
        )?;

        // Batch 2: 360 rows with 360 unique NEW groups (starting from group 10)
        // After batch 2, total: 460 rows, 370 groups
        // Ratio: 370/460 is about 0.804 (80.4%) > 0.8 -> SHOULD decide to skip
        let batch2_rows = 360;
        let batch2_groups = 360;
        let group_ids_batch2: Vec<i32> = (batch1_groups..(batch1_groups + batch2_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch2: Vec<i32> = vec![1; batch2_rows];

        let batch2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch2)),
                Arc::new(Int32Array::from(values_batch2)),
            ],
        )?;

        // Batch 3: This batch should be skipped since we decided to skip after batch 2
        // 100 rows with 100 unique groups (continuing from where batch 2 left off)
        let batch3_rows = 100;
        let batch3_groups = 100;
        let batch3_start_group = batch1_groups + batch2_groups;
        let group_ids_batch3: Vec<i32> = (batch3_start_group
            ..(batch3_start_group + batch3_groups))
            .map(|x| x as i32)
            .collect();
        let values_batch3: Vec<i32> = vec![1; batch3_rows];

        let batch3 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(group_ids_batch3)),
                Arc::new(Int32Array::from(values_batch3)),
            ],
        )?;

        let input_partitions = vec![vec![batch1, batch2, batch3]];

        let runtime = RuntimeEnvBuilder::default().build_arc()?;
        let mut task_ctx = TaskContext::default().with_runtime(runtime);

        // Configure skip aggregation settings
        let mut session_config = task_ctx.session_config().clone();
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_rows_threshold",
            &datafusion_common::ScalarValue::UInt64(Some(probe_rows_threshold)),
        );
        session_config = session_config.set(
            "datafusion.execution.skip_partial_aggregation_probe_ratio_threshold",
            &datafusion_common::ScalarValue::Float64(Some(probe_ratio_threshold)),
        );
        task_ctx = task_ctx.with_session_config(session_config);
        let task_ctx = Arc::new(task_ctx);

        // Create aggregate: COUNT(*) GROUP BY group_col
        let group_expr = vec![(col("group_col", &schema)?, "group_col".to_string())];
        let aggr_expr = vec![Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("value_col", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("count_value")
                .build()?,
        )];

        let exec = TestMemoryExec::try_new(&input_partitions, Arc::clone(&schema), None)?;
        let exec = Arc::new(TestMemoryExec::update_cache(&Arc::new(exec)));

        // Use Partial mode
        let aggregate_exec = AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(group_expr),
            aggr_expr,
            vec![None],
            exec,
            Arc::clone(&schema),
        )?;

        // Execute and collect results
        let mut stream =
            GroupedHashAggregateStream::new(&aggregate_exec, &Arc::clone(&task_ctx), 0)?;
        let mut results = Vec::new();

        while let Some(result) = stream.next().await {
            let batch = result?;
            results.push(batch);
        }

        // Check that skip aggregation actually happened.
        // The key metric is skipped_aggregation_rows.
        let metrics = aggregate_exec.metrics().unwrap();
        let skipped_rows = metrics
            .sum_by_name("skipped_aggregation_rows")
            .map(|m| m.as_usize())
            .unwrap_or(0);

        // We expect batch 3's rows to be skipped (100 rows)
        assert_eq!(
            skipped_rows, batch3_rows,
            "Expected batch 3's rows ({batch3_rows}) to be skipped",
        );

        Ok(())
    }

    #[test]
    fn test_skip_aggregation_probe_equality_does_not_skip() {
        // When num_groups / input_rows == probe_ratio_threshold, the `>` boundary
        // means we must NOT skip: equality is not sufficient to trigger skip.
        let threshold_ratio = 0.5_f64;
        let threshold_rows = 10_usize;
        let mut probe = SkipAggregationProbe::new(
            threshold_rows,
            threshold_ratio,
            metrics::Count::new(),
        );

        // 10 rows, 5 groups: ratio = 5/10 = 0.5 exactly equals threshold
        probe.update_state(10, 5);

        assert!(
            !probe.should_skip(),
            "ratio == threshold should not trigger skip (boundary is exclusive)"
        );
    }

    #[test]
    fn test_adaptive_cost_based_skip_at_high_cardinality() {
        let mut probe = SkipAggregationProbe::new(100_000, 0.5, metrics::Count::new());

        // 160,000 rows, 70,000 groups: cumulative ratio = 0.4375 <= 0.5,
        // but above L2 threshold (65,536) the effective threshold is 0.5 * 0.8 = 0.40.
        probe.update_state(160_000, 70_000);
        assert!(
            probe.should_skip(),
            "high-cardinality table exceeding L2 cost-based threshold should skip"
        );
    }

    #[test]
    fn test_adaptive_marginal_regime_shift_triggers_after_two_batches() {
        let mut probe = SkipAggregationProbe::new(100_000, 0.5, metrics::Count::new());

        // Large low-cardinality prefix: 1,000,000 rows, 65,000 groups (ratio 0.065).
        probe.update_state(1_000_000, 65_000);
        assert!(!probe.should_skip());

        // Batch 1 of high-cardinality regime: +8,192 rows, +7,000 new groups (marginal 0.85 > 0.5).
        // Hysteresis requires 2 consecutive batches.
        probe.update_state(8_192, 72_000);
        assert!(!probe.should_skip());

        // Batch 2 of high-cardinality regime: +8,192 rows, +7,000 new groups.
        probe.update_state(8_192, 79_000);
        assert!(
            probe.should_skip(),
            "two consecutive high-cardinality batches should trigger adaptive skip"
        );
    }

    #[test]
    fn test_adaptive_dram_tier_skips_moderate_ratio_but_keeps_strong_reduction() {
        // With threshold 0.5, above 524,288 groups the effective threshold is 0.15.
        let mut probe = SkipAggregationProbe::new(100_000, 0.5, metrics::Count::new());
        // 550,000 groups / 3,000,000 rows = 0.183 > 0.15 -> should skip.
        probe.update_state(3_000_000, 550_000);
        assert!(
            probe.should_skip(),
            "DRAM-bound table with 18.3% ratio should skip partial aggregation"
        );

        // Strong reduction (5.5% ratio < 15%) should NOT skip even above 524,288 groups.
        let mut strong_probe =
            SkipAggregationProbe::new(100_000, 0.5, metrics::Count::new());
        strong_probe.update_state(10_000_000, 550_000);
        assert!(
            !strong_probe.should_skip(),
            "strong reduction (5.5% ratio) should remain in partial aggregation"
        );
    }

    #[test]
    fn test_fast_adaptive_bypass_requires_sustained_high_cardinality() {
        // Default thresholds: 100,000 rows, 0.8 ratio.
        let mut probe = SkipAggregationProbe::new(100_000, 0.8, metrics::Count::new());

        // A single 4,096-row 100%-unique prefix must NOT trip early.
        probe.update_state(4_096, 4_096);
        assert!(!probe.should_skip());

        // Followed by heavy repetition (0 new groups) keeps partial aggregation enabled.
        probe.update_state(4_096, 4_096);
        assert!(!probe.should_skip());

        // Two consecutive high-ratio batches reaching >= 8,192 rows (> 0.8) DO trip.
        let mut sustained_batches =
            SkipAggregationProbe::new(100_000, 0.8, metrics::Count::new());
        sustained_batches.update_state(4_096, 4_000);
        assert!(!sustained_batches.should_skip());
        sustained_batches.update_state(4_096, 7_600); // 7600/8192 = 0.928 > 0.8
        assert!(
            sustained_batches.should_skip(),
            "two consecutive high-ratio batches >= 8,192 rows should trip fast bypass"
        );

        // Single batch >= 16,384 rows with ratio > 0.8 trips immediately.
        let mut sustained_rows =
            SkipAggregationProbe::new(100_000, 0.8, metrics::Count::new());
        sustained_rows.update_state(16_384, 14_000); // 0.854 > 0.8
        assert!(
            sustained_rows.should_skip(),
            "sustained >= 16,384 rows above probe_ratio_threshold should trip fast bypass"
        );
    }

    #[test]
    fn test_fast_adaptive_bypass_preserves_configured_ratio_floor() {
        // Configured 0.8 ratio floor must NOT be silently lowered to 0.75.
        let mut probe = SkipAggregationProbe::new(100_000, 0.8, metrics::Count::new());
        probe.update_state(8_192, 6_400); // 0.781 <= 0.8
        assert!(!probe.should_skip());
        probe.update_state(8_192, 12_800); // 12800/16384 = 0.781 <= 0.8
        assert!(
            !probe.should_skip(),
            "ratio 0.781 <= configured 0.8 threshold must not skip"
        );

        // Disabled via ratio >= 1.0 or rows == usize::MAX must never skip.
        let mut disabled_ratio =
            SkipAggregationProbe::new(100_000, 1.0, metrics::Count::new());
        disabled_ratio.update_state(16_384, 16_384);
        assert!(!disabled_ratio.should_skip());

        let mut disabled_rows =
            SkipAggregationProbe::new(usize::MAX, 0.8, metrics::Count::new());
        disabled_rows.update_state(16_384, 16_384);
        assert!(!disabled_rows.should_skip());
    }
}
