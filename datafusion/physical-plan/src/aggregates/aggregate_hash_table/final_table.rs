// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion_common::Result;

use crate::aggregates::AggregateExec;
use crate::aggregates::group_values::AccumulatorPhase;

use super::common::{AggregateHashTable, FinalMarker, HashAggregateAccumulator};

/// Implementation specific to final aggregation, where the table stores partial
/// aggregate states and the input rows are also partial states.
///
/// Example: `AVG(x) GROUP BY k`
///
/// - Aggregate table stores: `k, sum(x), count(x)`
/// - Input rows: `k, sum(x), count(x)`
impl AggregateHashTable<FinalMarker> {
    pub(in crate::aggregates) fn new(
        agg: &AggregateExec,
        partition: usize,
        output_schema: SchemaRef,
        batch_size: usize,
    ) -> Result<Self> {
        let mut table = Self::new_with_filters(
            agg,
            partition,
            output_schema,
            Arc::clone(&agg.input().schema()),
            batch_size,
            vec![None; agg.aggr_expr().len()],
        )?;
        table.top_k_limit = agg.top_k_limit();
        Ok(table)
    }

    /// Emits the next batch of aggregated group keys and final aggregate values.
    ///
    /// The output batch size is determined by `self.batch_size`.
    ///
    /// Returns `Some(batch)` for each emitted batch, `None` when output is
    /// exhausted, and an internal error if polled in the `Building` state.
    pub(in crate::aggregates) fn next_output_batch(
        &mut self,
    ) -> Result<Option<RecordBatch>> {
        self.next_output_batch_inner(
            HashAggregateAccumulator::evaluate_to_columns,
            AccumulatorPhase::Evaluate,
        )
    }

    /// Final aggregation consumes partial aggregate states and merges them into
    /// the table's partial-state accumulators.
    pub(in crate::aggregates) fn aggregate_batch(
        &mut self,
        batch: &RecordBatch,
    ) -> Result<()> {
        self.aggregate_batch_inner(
            batch,
            HashAggregateAccumulator::merge_batch,
            AccumulatorPhase::Merge,
        )
    }

    /// Final aggregation using optional precomputed 64-bit group key hashes.
    pub(in crate::aggregates) fn aggregate_batch_with_hashes(
        &mut self,
        batch: &RecordBatch,
        hashes: Option<&[u64]>,
    ) -> Result<()> {
        self.aggregate_batch_inner_with_hashes(
            batch,
            hashes,
            HashAggregateAccumulator::merge_batch,
            AccumulatorPhase::Merge,
        )
    }

    /// Evaluates and emits all accumulated groups while keeping the table in
    /// the `Building` state with warm capacities for reuse.
    pub(in crate::aggregates) fn emit_all_and_reset(
        &mut self,
    ) -> Result<Option<RecordBatch>> {
        self.emit_all_and_reset_inner(
            HashAggregateAccumulator::evaluate_to_columns,
            AccumulatorPhase::Evaluate,
        )
    }

    pub(in crate::aggregates) fn start_output(&mut self) -> Result<()> {
        self.start_outputting();
        Ok(())
    }
}
