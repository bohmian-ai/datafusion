// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Local two-level parallel bucket-merge hash aggregation.
//!
//! When a multi-partition `AggregateExec(FinalPartitioned)` sits directly above
//! a local `RepartitionExec(Hash(group_keys))` over an `AggregateExec(Partial)`
//! (never crossing a distributed/network shuffle or foreign `ExecutionPlan`),
//! [`TwoLevelFinalHashAggregateStream`] bypasses `RepartitionExec`'s
//! string-copying scatter and merges one radix bucket (`1/256` of the key
//! space) at a time on each Final worker so the active Final hash table stays
//! L2/L3-cache resident.

use std::fmt;
use std::mem::size_of;
use std::sync::Arc;

use arrow::array::UInt32Array;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow_select::take::take_record_batch;
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::{TaskContext, TryEmitter, async_try_stream};
use datafusion_physical_expr::expressions::Column;
use futures::stream::{Stream, StreamExt};
use parking_lot::Mutex;
use tokio::sync::mpsc;

use super::aggregate_hash_table::{
    AggregateHashTable, ClusteredAggregateTableMetrics, FinalMarker,
};
use super::hash_stream::PartialHashAggregateStream;
use super::order::GroupClusteringMode;
use super::spill::AggregateSpill;
use super::{AggregateExec, AggregateKind, AggregateMode};
use datafusion_common_runtime::SpawnedTask;
use crate::metrics::{BaselineMetrics, RecordOutput, SpillMetrics};
use crate::repartition::RepartitionExec;
use crate::stream::RecordBatchStreamAdapter;
use crate::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream,
};

/// Number of radix buckets (top 8 bits of the 64-bit group key hash).
const NUM_BUCKETS: usize = 256;

/// Shift to extract the top 8 bits of a 64-bit hash as a radix bucket ID.
const BUCKET_SHIFT: u32 = 56;

/// Per-Final-partition buffered row count above which Final switches from a
/// single direct merge to one-radix-bucket-at-a-time L2/L3-cache-resident
/// merging.
const TWO_LEVEL_FINAL_BUCKET_THRESHOLD: usize = 32_768;

/// Shared deterministic hash seed so all Partial workers assign identical keys
/// to the same radix bucket `0..256` and Final partition `b % num_partitions`.
const TWO_LEVEL_RANDOM_STATE: RandomState =
    RandomState::with_seed(0x517C_C1B7_2722_0A95);

/// A partition-routed partial-state batch accompanied by per-row radix bucket
/// IDs (`0..256`) computed once on the Partial worker.
struct PartitionChunk {
    batch: RecordBatch,
    bucket_ids: Vec<u8>,
}

impl PartitionChunk {
    /// Approximate heap memory held by this chunk for memory-pool accounting.
    fn memory_size(&self) -> usize {
        self.batch.get_array_memory_size() + self.bucket_ids.capacity()
    }
}

/// Returns `Some((repart, partial_agg))` if `final_agg` is eligible for local
/// two-level parallel bucket-merge execution.
///
/// Strictly requires `AggregateExec(FinalPartitioned) -> RepartitionExec(Hash) -> AggregateExec(Partial)`
/// with matching group-by key expressions and standard (`General`) aggregation
/// mode. Any intermediate operator (such as a distributed network shuffle,
/// filter, or foreign `ExecutionPlan`) returns `None` so execution falls back
/// cleanly to standard `FinalHashAggregateStream`.
pub(super) fn can_use_two_level_bucket_merge(
    final_agg: &AggregateExec,
) -> Option<(&RepartitionExec, &AggregateExec)> {
    if final_agg.mode != AggregateMode::FinalPartitioned
        || final_agg.group_clustering_mode != GroupClusteringMode::None
        || !matches!(final_agg.kind, AggregateKind::General { .. })
        || final_agg.limit_options().is_some()
        || !final_agg.group_by().is_single()
        || final_agg.group_by().expr().is_empty()
    {
        return None;
    }

    // Strictly require a local `RepartitionExec` directly below Final.
    // Distributed plans with a network shuffle / foreign ExecutionPlan fail
    // this downcast and fall back to standard FinalHashAggregateStream.
    let repart = final_agg.input.downcast_ref::<RepartitionExec>()?;
    if repart.preserve_order() {
        return None;
    }

    let Partitioning::Hash(hash_exprs, num_output_partitions) = repart.partitioning()
    else {
        return None;
    };
    if *num_output_partitions <= 1 {
        return None;
    }

    // Verify RepartitionExec hashes the exact same group-by column expressions
    // as FinalPartitioned, and that each is a plain `Column` reference.
    let final_group_exprs = final_agg.group_by().expr();
    if hash_exprs.len() != final_group_exprs.len() {
        return None;
    }
    for (hash_expr, (group_expr, _)) in hash_exprs.iter().zip(final_group_exprs.iter()) {
        if hash_expr != group_expr || group_expr.downcast_ref::<Column>().is_none() {
            return None;
        }
    }

    // Strictly require `AggregateExec(Partial)` directly below RepartitionExec.
    let partial_agg = repart.input().downcast_ref::<AggregateExec>()?;
    if partial_agg.mode != AggregateMode::Partial
        || partial_agg.group_clustering_mode != GroupClusteringMode::None
        || !matches!(partial_agg.kind, AggregateKind::General { .. })
        || partial_agg.limit_options().is_some()
        || !partial_agg.group_by().is_single()
        || partial_agg.group_by().expr().len() != final_group_exprs.len()
        || partial_agg.aggr_expr().len() != final_agg.aggr_expr().len()
        || partial_agg.input.output_partitioning().partition_count() == 0
    {
        return None;
    }

    Some((repart, partial_agg))
}

/// Shared per-execution coordinator connecting `M` Partial worker tasks to `N`
/// Final partition streams via direct per-partition channels.
pub(super) struct TwoLevelMergeHub {
    receivers: Mutex<Vec<Option<mpsc::UnboundedReceiver<Result<PartitionChunk>>>>>,
    claimed_count: Mutex<usize>,
    num_output_partitions: usize,
    /// Background handles for spawned Partial worker tasks; kept alive until
    /// all Final partitions finish or are dropped.
    _workers: Mutex<Vec<SpawnedTask<()>>>,
}

impl fmt::Debug for TwoLevelMergeHub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TwoLevelMergeHub")
            .field("num_output_partitions", &self.num_output_partitions)
            .finish()
    }
}

impl TwoLevelMergeHub {
    /// Creates a new coordinator and spawns one Partial worker task per input
    /// partition of `partial_agg`.
    ///
    /// # Errors
    ///
    /// Returns an error if creating any underlying [`PartialHashAggregateStream`]
    /// fails.
    fn try_new(
        partial_agg: &AggregateExec,
        group_col_indices: Vec<usize>,
        num_output_partitions: usize,
        context: &Arc<TaskContext>,
    ) -> Result<Arc<Self>> {
        let num_input_partitions =
            partial_agg.input.output_partitioning().partition_count();

        let mut senders = Vec::with_capacity(num_output_partitions);
        let mut receivers = Vec::with_capacity(num_output_partitions);
        for _ in 0..num_output_partitions {
            let (tx, rx) = mpsc::unbounded_channel();
            senders.push(tx);
            receivers.push(Some(rx));
        }

        // Construct all Partial streams synchronously so setup errors propagate
        // immediately from `AggregateExec::execute`.
        let mut partial_streams = Vec::with_capacity(num_input_partitions);
        for input_partition in 0..num_input_partitions {
            let stream =
                PartialHashAggregateStream::new(partial_agg, context, input_partition)?
                    .into_stream();
            partial_streams.push(stream);
        }

        let senders = Arc::new(senders);
        let group_col_indices = Arc::new(group_col_indices);
        let mut workers = Vec::with_capacity(num_input_partitions);

        for stream in partial_streams {
            let worker_senders = Arc::clone(&senders);
            let worker_group_cols = Arc::clone(&group_col_indices);
            workers.push(SpawnedTask::spawn(async move {
                run_partial_worker(
                    stream,
                    worker_group_cols,
                    num_output_partitions,
                    worker_senders,
                )
                .await;
            }));
        }

        Ok(Arc::new(Self {
            receivers: Mutex::new(receivers),
            claimed_count: Mutex::new(0),
            num_output_partitions,
            _workers: Mutex::new(workers),
        }))
    }

    /// Claims the receiver for Final `partition`.
    ///
    /// Returns `(receiver, all_claimed)` where `all_claimed` is `true` when
    /// every Final partition has claimed its receiver.
    ///
    /// # Errors
    ///
    /// Returns an internal error if `partition` is out of range or was already
    /// claimed.
    fn take_receiver(
        &self,
        partition: usize,
    ) -> Result<(mpsc::UnboundedReceiver<Result<PartitionChunk>>, bool)> {
        let mut rxs = self.receivers.lock();
        let rx = rxs
            .get_mut(partition)
            .and_then(Option::take)
            .ok_or_else(|| {
                internal_datafusion_err!(
                    "TwoLevelMergeHub receiver for partition {partition} already taken or out of bounds"
                )
            })?;
        let mut claimed = self.claimed_count.lock();
        *claimed += 1;
        let all_claimed = *claimed == self.num_output_partitions;
        Ok((rx, all_claimed))
    }
}

/// Drives one Partial partition stream, hashing group keys once with
/// [`TWO_LEVEL_RANDOM_STATE`] to assign each row to radix bucket `0..256` and
/// forwarding zero-copy partition slices directly to Final workers.
async fn run_partial_worker(
    mut stream: SendableRecordBatchStream,
    group_col_indices: Arc<Vec<usize>>,
    num_output_partitions: usize,
    senders: Arc<Vec<mpsc::UnboundedSender<Result<PartitionChunk>>>>,
) {
    let mut hashes_buffer: Vec<u64> = Vec::new();
    let mut part_indices: Vec<Vec<u32>> = vec![Vec::new(); num_output_partitions];
    let mut part_bucket_ids: Vec<Vec<u8>> = vec![Vec::new(); num_output_partitions];

    while let Some(item) = stream.next().await {
        let batch = match item {
            Ok(batch) => batch,
            Err(err) => {
                broadcast_error(&senders, &err);
                return;
            }
        };

        let num_rows = batch.num_rows();
        if num_rows == 0 {
            continue;
        }

        let group_arrays: Vec<_> = group_col_indices
            .iter()
            .map(|&idx| Arc::clone(batch.column(idx)))
            .collect();

        hashes_buffer.clear();
        hashes_buffer.resize(num_rows, 0);
        if let Err(err) =
            create_hashes(&group_arrays, &TWO_LEVEL_RANDOM_STATE, &mut hashes_buffer)
        {
            broadcast_error(&senders, &err);
            return;
        }

        for p in 0..num_output_partitions {
            part_indices[p].clear();
            part_bucket_ids[p].clear();
        }

        for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
            let bucket_id = (hash >> BUCKET_SHIFT) as u8;
            let part = (bucket_id as usize) % num_output_partitions;
            part_indices[part].push(row_idx as u32);
            part_bucket_ids[part].push(bucket_id);
        }

        let mut any_open = false;
        for p in 0..num_output_partitions {
            if part_indices[p].is_empty() {
                if !senders[p].is_closed() {
                    any_open = true;
                }
                continue;
            }

            let sub_batch = if part_indices[p].len() == num_rows {
                batch.clone()
            } else {
                let idx_array = UInt32Array::from(std::mem::take(&mut part_indices[p]));
                match take_record_batch(&batch, &idx_array) {
                    Ok(taken) => taken,
                    Err(err) => {
                        broadcast_error(&senders, &DataFusionError::from(err));
                        return;
                    }
                }
            };

            let bucket_ids = std::mem::take(&mut part_bucket_ids[p]);
            if senders[p]
                .send(Ok(PartitionChunk {
                    batch: sub_batch,
                    bucket_ids,
                }))
                .is_ok()
            {
                any_open = true;
            }
        }

        if !any_open {
            return;
        }
    }
}

/// Broadcasts a fatal Partial worker error to every Final partition channel.
fn broadcast_error(
    senders: &[mpsc::UnboundedSender<Result<PartitionChunk>>],
    err: &DataFusionError,
) {
    let msg = err.to_string();
    for tx in senders {
        let _ = tx.send(Err(DataFusionError::Execution(msg.clone())));
    }
}

/// Final hash aggregate stream for local two-level parallel bucket-merge.
///
/// Receives pre-bucketed partial-state chunks directly from Partial workers
/// and, for high-cardinality partitions (`> 32,768` rows), merges one radix
/// bucket (`1/256` of total groups) at a time so each Final hash table stays
/// L2/L3-cache resident. Under memory pressure, seamlessly falls back to
/// streaming [`AggregateHashTable<FinalMarker>`] with [`AggregateSpill`].
pub(crate) struct TwoLevelFinalHashAggregateStream {
    schema: SchemaRef,
    input_schema: SchemaRef,
    final_agg: AggregateExec,
    context: Arc<TaskContext>,
    partition: usize,
    num_output_partitions: usize,
    batch_size: usize,
    baseline_metrics: BaselineMetrics,
    spill_metrics: SpillMetrics,
    reservation: MemoryReservation,
    can_spill: bool,
    rx: mpsc::UnboundedReceiver<Result<PartitionChunk>>,
    /// Keeps the hub (and its Partial worker tasks) alive for the duration of
    /// this stream.
    _hub: Arc<TwoLevelMergeHub>,
}

impl TwoLevelFinalHashAggregateStream {
    /// Creates a new two-level Final stream for `partition`, lazily starting
    /// the shared [`TwoLevelMergeHub`] on the first partition call.
    ///
    /// # Errors
    ///
    /// Returns an error if creating the hub, claiming the partition receiver,
    /// or initializing memory accounting fails.
    pub(super) fn new(
        final_agg: &AggregateExec,
        repart: &RepartitionExec,
        partial_agg: &AggregateExec,
        context: &Arc<TaskContext>,
        partition: usize,
    ) -> Result<Self> {
        let num_output_partitions = repart.partitioning().partition_count();
        let group_col_indices: Vec<usize> = final_agg
            .group_by()
            .expr()
            .iter()
            .map(|(expr, _)| {
                expr.downcast_ref::<Column>()
                    .map(Column::index)
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "TwoLevelFinalHashAggregateStream requires Column group expressions"
                        )
                    })
            })
            .collect::<Result<_>>()?;

        let hub = {
            let mut slot = final_agg.two_level_hub.lock();
            if let Some(existing) = slot.as_ref() {
                Arc::clone(existing)
            } else {
                let created = TwoLevelMergeHub::try_new(
                    partial_agg,
                    group_col_indices,
                    num_output_partitions,
                    context,
                )?;
                *slot = Some(Arc::clone(&created));
                created
            }
        };

        let (rx, all_claimed) = hub.take_receiver(partition)?;
        if all_claimed {
            let mut slot = final_agg.two_level_hub.lock();
            if slot.as_ref().is_some_and(|h| Arc::ptr_eq(h, &hub)) {
                *slot = None;
            }
        }

        let schema = Arc::clone(&final_agg.schema);
        let input_schema = partial_agg.schema();
        let batch_size = context.session_config().batch_size();
        let baseline_metrics = BaselineMetrics::new(&final_agg.metrics, partition);
        let spill_metrics = SpillMetrics::new(&final_agg.metrics, partition);
        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let reservation = MemoryConsumer::new(format!(
            "TwoLevelFinalHashAggregateStream[{partition}]"
        ))
        .with_can_spill(can_spill)
        .register(context.memory_pool());

        Ok(Self {
            schema,
            input_schema,
            final_agg: final_agg.clone(),
            context: Arc::clone(context),
            partition,
            num_output_partitions,
            batch_size,
            baseline_metrics,
            spill_metrics,
            reservation,
            can_spill,
            rx,
            _hub: hub,
        })
    }

    /// Converts this stream into a [`SendableRecordBatchStream`].
    pub(crate) fn into_stream(self) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        Box::pin(RecordBatchStreamAdapter::new(schema, self.create_stream()))
    }

    /// Creates a fresh [`AggregateHashTable<FinalMarker>`] for merging either
    /// a single radix bucket or the full partition.
    fn new_final_table(&self) -> Result<AggregateHashTable<FinalMarker>> {
        AggregateHashTable::<FinalMarker>::new(
            &self.final_agg,
            self.partition,
            Arc::clone(&self.schema),
            self.batch_size,
        )
    }

    /// Creates an [`AggregateSpill`] context when spilling is enabled.
    fn new_spill_context(&self) -> Result<Option<Box<AggregateSpill>>> {
        if !self.can_spill {
            return Ok(None);
        }
        Ok(Some(Box::new(AggregateSpill::try_new(
            "TwoLevelFinalHashAggregateSpill",
            &self.final_agg,
            &self.context,
            self.partition,
            self.batch_size,
            &GroupClusteringMode::None,
            &self.input_schema,
            self.spill_metrics.clone(),
        )?)))
    }

    /// Computes reservation bytes for `hash_table` including spill-sort index
    /// overhead when spilling is enabled.
    fn reservation_size_for_table(
        hash_table: &AggregateHashTable<FinalMarker>,
        spill_context: Option<&AggregateSpill>,
    ) -> usize {
        let table_size = hash_table.memory_size();
        if spill_context.is_some() {
            table_size.saturating_add(
                hash_table
                    .building_group_count()
                    .saturating_mul(size_of::<u32>()),
            )
        } else {
            table_size
        }
    }

    /// Core state machine: collects partition chunks (falling back to streaming
    /// spill mode if memory is tight) and then merges either directly (low
    /// cardinality) or one L2/L3-cache-resident radix bucket at a time (high
    /// cardinality).
    fn create_stream(mut self) -> impl Stream<Item = Result<RecordBatch>> {
        async_try_stream(|mut emitter| async move {
            let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
            let mut pending_chunks: Vec<PartitionChunk> = Vec::new();
            let mut buffered_rows: usize = 0;
            let mut buffered_bytes: usize = 0;

            while let Some(chunk_res) = self.rx.recv().await {
                let chunk = chunk_res?;
                let chunk_bytes = chunk.memory_size();
                match self.reservation.try_grow(chunk_bytes) {
                    Ok(()) => {
                        buffered_rows += chunk.batch.num_rows();
                        buffered_bytes += chunk_bytes;
                        pending_chunks.push(chunk);
                    }
                    Err(DataFusionError::ResourcesExhausted(_)) => {
                        // Memory is tight: switch to streaming Final aggregation
                        // with full `AggregateSpill` support.
                        self.run_streaming_spill(
                            pending_chunks,
                            chunk,
                            buffered_bytes,
                            &mut emitter,
                        )
                        .await?;
                        return Ok(());
                    }
                    Err(err) => return Err(err),
                }
            }

            if buffered_rows == 0 {
                self.reservation.free();
                return Ok(());
            }

            if buffered_rows <= TWO_LEVEL_FINAL_BUCKET_THRESHOLD {
                // Low-cardinality fast path: merge all chunks into one table
                // without per-bucket slicing overhead.
                let mut hash_table = self.new_final_table()?;
                let mut spill_context = self.new_spill_context()?;
                for chunk in pending_chunks {
                    let chunk_bytes = chunk.memory_size();
                    let timer = elapsed_compute.timer();
                    self.aggregate_or_spill(
                        &chunk.batch,
                        &mut hash_table,
                        &mut spill_context,
                        buffered_bytes,
                    )?;
                    timer.done();
                    drop(chunk);
                    buffered_bytes = buffered_bytes.saturating_sub(chunk_bytes);
                }
                self.emit_table_or_spills(
                    hash_table,
                    spill_context,
                    0,
                    &mut emitter,
                )
                .await?;
                self.reservation.free();
                return Ok(());
            }

            // High-cardinality two-level path: merge one radix bucket (1/256th
            // of the key space) at a time so the active Final hash table stays
            // L2/L3-cache resident, emitting and dropping each bucket before
            // starting the next.
            let num_local_buckets = (NUM_BUCKETS - self.partition)
                .div_ceil(self.num_output_partitions);
            let mut row_indices: Vec<u32> = Vec::new();

            for local_b in 0..num_local_buckets {
                let target_bucket =
                    (self.partition + local_b * self.num_output_partitions) as u8;
                let mut hash_table: Option<AggregateHashTable<FinalMarker>> = None;
                let mut spill_context: Option<Box<AggregateSpill>> = None;

                for chunk in &pending_chunks {
                    let timer = elapsed_compute.timer();
                    row_indices.clear();
                    for (idx, &b) in chunk.bucket_ids.iter().enumerate() {
                        if b == target_bucket {
                            row_indices.push(idx as u32);
                        }
                    }
                    if row_indices.is_empty() {
                        timer.done();
                        continue;
                    }

                    let table = match hash_table.as_mut() {
                        Some(t) => t,
                        None => {
                            let t = self.new_final_table()?;
                            spill_context = self.new_spill_context()?;
                            hash_table.insert(t)
                        }
                    };

                    if row_indices.len() == chunk.batch.num_rows() {
                        self.aggregate_or_spill(
                            &chunk.batch,
                            table,
                            &mut spill_context,
                            buffered_bytes,
                        )?;
                    } else {
                        let idx_array = UInt32Array::from(row_indices.clone());
                        let bucket_batch = take_record_batch(&chunk.batch, &idx_array)?;
                        self.aggregate_or_spill(
                            &bucket_batch,
                            table,
                            &mut spill_context,
                            buffered_bytes,
                        )?;
                    }
                    timer.done();
                }

                if let Some(table) = hash_table {
                    self.emit_table_or_spills(
                        table,
                        spill_context,
                        buffered_bytes,
                        &mut emitter,
                    )
                    .await?;
                }
            }

            drop(pending_chunks);
            self.reservation.free();
            Ok(())
        })
    }

    /// Aggregates `batch` into `hash_table`, spilling `hash_table` to disk if
    /// the combined `base_bytes + table_bytes` exceeds the memory pool budget.
    fn aggregate_or_spill(
        &mut self,
        batch: &RecordBatch,
        hash_table: &mut AggregateHashTable<FinalMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
        base_bytes: usize,
    ) -> Result<()> {
        hash_table.aggregate_batch(batch)?;
        let needed = base_bytes.saturating_add(Self::reservation_size_for_table(
            hash_table,
            spill_context.as_deref(),
        ));
        match self.reservation.try_resize(needed) {
            Ok(()) => Ok(()),
            Err(DataFusionError::ResourcesExhausted(err)) => {
                if let Some(spill_ctx) = spill_context.as_mut()
                    && hash_table.building_group_count() > 0
                {
                    let state_batch = hash_table.take_state_batch()?;
                    if state_batch.is_none() {
                        return Err(DataFusionError::ResourcesExhausted(err));
                    }
                    spill_ctx.sort_and_spill(state_batch)?;
                    let post_spill = base_bytes.saturating_add(
                        Self::reservation_size_for_table(hash_table, Some(spill_ctx)),
                    );
                    let _ = self.reservation.try_resize(post_spill);
                    Ok(())
                } else {
                    Err(DataFusionError::ResourcesExhausted(err))
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Streaming fallback used when buffering incoming chunks hits memory
    /// pressure before all Partial workers finish.
    async fn run_streaming_spill(
        &mut self,
        pending_chunks: Vec<PartitionChunk>,
        current_chunk: PartitionChunk,
        mut buffered_bytes: usize,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let mut hash_table = self.new_final_table()?;
        let mut spill_context = self.new_spill_context()?;

        for chunk in pending_chunks {
            let chunk_bytes = chunk.memory_size();
            let timer = elapsed_compute.timer();
            self.aggregate_or_spill(
                &chunk.batch,
                &mut hash_table,
                &mut spill_context,
                buffered_bytes,
            )?;
            timer.done();
            drop(chunk);
            buffered_bytes = buffered_bytes.saturating_sub(chunk_bytes);
        }

        {
            let timer = elapsed_compute.timer();
            self.aggregate_or_spill(
                &current_chunk.batch,
                &mut hash_table,
                &mut spill_context,
                0,
            )?;
            timer.done();
            drop(current_chunk);
        }

        while let Some(chunk_res) = self.rx.recv().await {
            let chunk = chunk_res?;
            let timer = elapsed_compute.timer();
            self.aggregate_or_spill(&chunk.batch, &mut hash_table, &mut spill_context, 0)?;
            timer.done();
        }

        self.emit_table_or_spills(hash_table, spill_context, 0, emitter)
            .await?;
        self.reservation.free();
        Ok(())
    }

    /// Emits final output batches from either `spill_context` (if any spill
    /// occurred) or directly from `hash_table`, resetting reservation to
    /// `base_bytes` afterwards.
    async fn emit_table_or_spills(
        &mut self,
        mut hash_table: AggregateHashTable<FinalMarker>,
        spill_context: Option<Box<AggregateSpill>>,
        base_bytes: usize,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

        if let Some(mut spill_ctx) = spill_context
            && spill_ctx.has_spills()
        {
            let timer = elapsed_compute.timer();
            let state_batch = hash_table.take_state_batch()?;
            spill_ctx.sort_and_spill(state_batch)?;
            let metrics = ClusteredAggregateTableMetrics::from_hash_table(&hash_table);
            drop(hash_table);
            let _ = self.reservation.try_resize(base_bytes);
            let mut merged = spill_ctx.into_replay_stream(
                &self.baseline_metrics,
                metrics,
                self.reservation.new_empty(),
            )?;
            timer.done();

            while let Some(batch) = merged.next().await.transpose()? {
                emitter.emit(batch).await;
            }
            return Ok(());
        }

        let timer = elapsed_compute.timer();
        hash_table.start_output()?;
        timer.done();

        while let Some(batch) = {
            let timer = elapsed_compute.timer();
            let next = hash_table.next_output_batch()?;
            timer.done();
            next
        } {
            emitter
                .emit(batch.record_output(&self.baseline_metrics))
                .await;
        }
        drop(hash_table);
        let _ = self.reservation.try_resize(base_bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aggregates::PhysicalGroupBy;
    use crate::coalesce_partitions::CoalescePartitionsExec;
    use crate::execution_plan::{Boundedness, EmissionType, PlanProperties};
    use crate::test::TestMemoryExec;
    use crate::{DisplayAs, DisplayFormatType, collect};
    use arrow::array::{Array, Int64Array, StringViewArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion_common::tree_node::TreeNodeRecursion;
    use datafusion_execution::memory_pool::FairSpillPool;
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_functions_aggregate::count::count_udaf;
    use datafusion_functions_aggregate::sum::sum_udaf;
    use datafusion_physical_expr::EquivalenceProperties;
    use datafusion_physical_expr::aggregate::AggregateExprBuilder;
    use datafusion_physical_expr::expressions::col;
    use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
    use std::collections::HashMap;

    /// Wrapper `ExecutionPlan` simulating a distributed network shuffle
    /// boundary between `Partial` and `FinalPartitioned`.
    #[derive(Debug)]
    struct ForeignShuffleExec {
        input: Arc<dyn ExecutionPlan>,
        properties: Arc<PlanProperties>,
    }

    impl ForeignShuffleExec {
        fn new(input: Arc<dyn ExecutionPlan>) -> Self {
            let schema = input.schema();
            let partitions = input.output_partitioning().partition_count();
            let properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(partitions),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Self { input, properties }
        }
    }

    impl DisplayAs for ForeignShuffleExec {
        fn fmt_as(
            &self,
            _t: DisplayFormatType,
            f: &mut fmt::Formatter,
        ) -> fmt::Result {
            write!(f, "ForeignShuffleExec")
        }
    }

    impl ExecutionPlan for ForeignShuffleExec {
        fn name(&self) -> &str {
            "ForeignShuffleExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(Arc::new(Self::new(Arc::clone(&children[0]))))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            self.input.execute(partition, context)
        }
    }

    fn build_two_stage_plan(
        partitions: Vec<Vec<RecordBatch>>,
        schema: SchemaRef,
        num_final_partitions: usize,
    ) -> Result<Arc<AggregateExec>> {
        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;

        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let count_expr = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("cnt")
                .build()?,
        );
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("total")
                .build()?,
        );

        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![Arc::clone(&count_expr), Arc::clone(&sum_expr)],
            vec![None, None],
            scan,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();

        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(
                vec![col("k", &partial_schema)?],
                num_final_partitions,
            ),
        )?);

        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("k", &partial_schema)?,
            "k".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr, sum_expr],
            vec![None, None],
            repart,
            schema,
        )?);
        Ok(final_agg)
    }

    fn collect_key_counts(
        batches: &[RecordBatch],
    ) -> HashMap<Option<String>, (i64, Option<i64>)> {
        let mut out = HashMap::new();
        for batch in batches {
            let keys = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let cnts = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let sums = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let k = if keys.is_null(i) {
                    None
                } else {
                    Some(keys.value(i).to_string())
                };
                let s = if sums.is_null(i) {
                    None
                } else {
                    Some(sums.value(i))
                };
                let prev = out.insert(k, (cnts.value(i), s));
                assert!(prev.is_none(), "duplicate group key in final output");
            }
        }
        out
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_high_cardinality_nulls_and_multi_partition()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));

        // Build 4 input partitions with > TWO_LEVEL_FINAL_BUCKET_THRESHOLD rows
        // per final partition (40,000 distinct groups across 4 partitions, with
        // inline + outlined Utf8View strings and NULL keys/values).
        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..4usize {
            let mut keys: Vec<Option<String>> = Vec::with_capacity(40_000);
            let mut vals: Vec<Option<i64>> = Vec::with_capacity(40_000);
            for i in 0..40_000usize {
                let key = if i % 500 == 0 {
                    None
                } else if i % 2 == 0 {
                    Some(format!("k{i}"))
                } else {
                    Some(format!("https://example.org/long/url/path/item-{i:06}"))
                };
                let val = if i % 11 == 0 { None } else { Some((p + 1) as i64) };
                let entry = expected.entry(key.clone()).or_insert((0, None));
                if let Some(v) = val {
                    entry.0 += 1;
                    entry.1 = Some(entry.1.unwrap_or(0) + v);
                }
                keys.push(key);
                vals.push(val);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from_iter(keys)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let final_agg = build_two_stage_plan(partitions, schema, 4)?;
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(final_agg));
        let ctx = Arc::new(TaskContext::default());
        let batches = collect(coalesced, ctx).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual, expected);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_empty_input() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let final_agg = build_two_stage_plan(vec![vec![], vec![]], schema, 4)?;
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(final_agg));
        let ctx = Arc::new(TaskContext::default());
        let batches = collect(coalesced, ctx).await?;
        assert!(batches.iter().all(|b| b.num_rows() == 0));
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_falls_back_on_foreign_shuffle_plan() -> Result<()>
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(vec![Some("a"), Some("b"), Some("a")])),
                Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(5)])),
            ],
        )?;
        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;

        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let count_expr = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("cnt")
                .build()?,
        );
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("total")
                .build()?,
        );

        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![Arc::clone(&count_expr), Arc::clone(&sum_expr)],
            vec![None, None],
            scan,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();

        // Insert a foreign shuffle boundary between Partial and FinalPartitioned.
        let foreign_shuffle: Arc<dyn ExecutionPlan> =
            Arc::new(ForeignShuffleExec::new(partial));

        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("k", &partial_schema)?,
            "k".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr, sum_expr],
            vec![None, None],
            foreign_shuffle,
            schema,
        )?);

        // Distributed / foreign shuffle plans MUST NOT use two-level bucket merge.
        assert!(can_use_two_level_bucket_merge(&final_agg).is_none());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(final_agg));
        let ctx = Arc::new(TaskContext::default());
        let batches = collect(coalesced, ctx).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual.get(&Some("a".to_string())), Some(&(2, Some(15))));
        assert_eq!(actual.get(&Some("b".to_string())), Some(&(1, Some(20))));
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_spills_under_tight_memory() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));

        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut batches = Vec::new();
            for b in 0..5usize {
                let mut keys = Vec::with_capacity(1_000);
                let mut vals = Vec::with_capacity(1_000);
                for j in 0..1_000usize {
                    let i = b * 1_000 + j;
                    let key = Some(format!(
                        "https://spill.example.com/bucket/test/key-{i:06}"
                    ));
                    let val = (p + 1) as i64;
                    let entry = expected.entry(key.clone()).or_insert((0, None));
                    entry.0 += 1;
                    entry.1 = Some(entry.1.unwrap_or(0) + val);
                    keys.push(key);
                    vals.push(Some(val));
                }
                batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringViewArray::from_iter(keys)),
                        Arc::new(Int64Array::from(vals)),
                    ],
                )?);
            }
            partitions.push(batches);
        }

        let final_agg = build_two_stage_plan(partitions, schema, 2)?;
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(FairSpillPool::new(512 * 1024)))
            .build_arc()?;
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion_execution::config::SessionConfig::new()
                        .with_batch_size(256),
                )
                .with_runtime(runtime),
        );
        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(Arc::clone(&final_agg) as _));
        let batches = collect(coalesced, ctx).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual, expected);
        assert!(
            final_agg.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            "tight memory pool should trigger spilling in two-level Final merge"
        );
        Ok(())
    }
}
