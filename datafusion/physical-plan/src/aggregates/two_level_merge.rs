// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Local direct-pipelined hash aggregation merge.
//!
//! When a multi-partition `AggregateExec(FinalPartitioned)` sits directly above
//! a local `RepartitionExec(Hash(group_keys))` over an `AggregateExec(Partial)`
//! (never crossing a distributed/network shuffle or foreign `ExecutionPlan`),
//! [`TwoLevelFinalHashAggregateStream`] connects Partial workers directly to
//! Final partition streams via accounted per-partition channels (matching
//! `RepartitionExec`'s exact `REPARTITION_RANDOM_STATE` `hash % N` routing) and
//! streams every incoming batch in a single `O(N)` pass directly into
//! [`AggregateHashTable<FinalMarker>`] (whose internal two-level radix tables
//! already partition high-cardinality groups into 256 cache-friendly buckets
//! with DRAM prefetching), with `O(1)` streaming buffer overhead and full
//! spill support.

use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use arrow::array::UInt32Array;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow_select::take::take_record_batch;
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::spill_file::SpillFile;
use datafusion_execution::{TaskContext, TryEmitter, async_try_stream};
use datafusion_physical_expr::expressions::Column;
use futures::stream::{Stream, StreamExt};
use parking_lot::Mutex;

use super::aggregate_hash_table::{
    AggregateHashTable, ClusteredAggregateTableMetrics, FinalMarker,
};
use super::hash_stream::PartialHashAggregateStream;
use super::order::GroupClusteringMode;
use super::spill::AggregateSpill;
use super::{AggregateExec, AggregateKind, AggregateMode};
use crate::metrics::{BaselineMetrics, RecordOutput, SpillMetrics};
use crate::repartition::distributor_channels::{
    DistributionReceiver, DistributionSender, channels as distributor_channels,
};
use crate::repartition::{REPARTITION_RANDOM_STATE, RepartitionExec};
use crate::spill::SpillManager;
use crate::stream::RecordBatchStreamAdapter;
use crate::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream,
};
use datafusion_common_runtime::SpawnedTask;

/// RAII wrapper holding a routed [`RecordBatch`] whose memory is accounted in
/// the hub's per-partition queue [`MemoryReservation`].
///
/// Dropping this wrapper (whether on normal dequeue, channel close, error, or
/// cancellation) always releases its reserved bytes back to the pool.
struct AccountedChunk {
    batch: Option<RecordBatch>,
    reserved_bytes: usize,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl AccountedChunk {
    fn new(
        batch: RecordBatch,
        reserved_bytes: usize,
        reservation: Arc<Mutex<MemoryReservation>>,
    ) -> Self {
        Self {
            batch: Some(batch),
            reserved_bytes,
            reservation,
        }
    }

    fn take_batch(&mut self) -> RecordBatch {
        self.batch
            .take()
            .expect("AccountedChunk inner batch already taken")
    }

    fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if self.reserved_bytes > 0 {
            self.reservation.lock().shrink(self.reserved_bytes);
            self.reserved_bytes = 0;
        }
    }
}

impl Drop for AccountedChunk {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// Item transported from Partial workers to Final partition streams.
enum QueuedChunk {
    /// Batch held in memory and accounted in the hub's queue reservation.
    Memory(AccountedChunk),
    /// Batch spilled to disk because the hub's queue reservation could not grow.
    Spilled(Arc<dyn SpillFile>),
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
/// Final partition streams via backpressured distributor channels with a single
/// shared memory reservation, panic supervision, and explicit cancellation.
pub(super) struct TwoLevelMergeHub {
    receivers: Mutex<Vec<Option<DistributionReceiver<QueuedChunk>>>>,
    claimed_count: Mutex<usize>,
    num_output_partitions: usize,
    cancelled: Arc<AtomicBool>,
    /// First fatal error or worker panic recorded by any Partial worker.
    /// Checked by Final streams so errors and panics never appear as clean EOF.
    fatal_error: Arc<Mutex<Option<DataFusionError>>>,
    /// Background handles for spawned Partial worker tasks; aborted and dropped
    /// on cancellation or when the hub is dropped.
    workers: Mutex<Vec<SpawnedTask<()>>>,
    /// Per-partition spill managers used by Partial workers to spill overflow
    /// queued chunks and by Final streams to read them back.
    spill_managers: Vec<SpillManager>,
}

impl fmt::Debug for TwoLevelMergeHub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TwoLevelMergeHub")
            .field("num_output_partitions", &self.num_output_partitions)
            .field("cancelled", &self.cancelled.load(Ordering::Relaxed))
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
        final_agg: &AggregateExec,
        partial_agg: &AggregateExec,
        group_col_indices: Vec<usize>,
        num_output_partitions: usize,
        context: &Arc<TaskContext>,
    ) -> Result<Arc<Self>> {
        let num_input_partitions =
            partial_agg.input.output_partitioning().partition_count();
        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let partial_schema = partial_agg.schema();
        let spill_compression = context.session_config().spill_compression();

        // Use DataFusion's gated distributor channels so Partial workers
        // backpressure cleanly when all Final partitions have buffered work
        // while still allowing progress when one Final partition is delayed.
        let (senders, raw_receivers) =
            distributor_channels::<QueuedChunk>(num_output_partitions);
        let receivers: Vec<Option<DistributionReceiver<QueuedChunk>>> =
            raw_receivers.into_iter().map(Some).collect();

        // Register a single shared reservation for the hub queue instead of
        // one per output partition so `FairSpillPool` does not halve the fair
        // share of every Final hash table.
        let queue_reservation = Arc::new(Mutex::new(
            MemoryConsumer::new("TwoLevelMergeHubQueue")
                .with_can_spill(can_spill)
                .register(context.memory_pool()),
        ));

        let mut spill_managers = Vec::with_capacity(num_output_partitions);
        for p in 0..num_output_partitions {
            let spill_mgr = SpillManager::new(
                context.runtime_env(),
                SpillMetrics::new(&final_agg.metrics, p),
                Arc::clone(&partial_schema),
            )
            .with_compression_type(spill_compression);
            spill_managers.push(spill_mgr);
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

        let cancelled = Arc::new(AtomicBool::new(false));
        let fatal_error = Arc::new(Mutex::new(None));
        let hub = Arc::new(Self {
            receivers: Mutex::new(receivers),
            claimed_count: Mutex::new(0),
            num_output_partitions,
            cancelled: Arc::clone(&cancelled),
            fatal_error: Arc::clone(&fatal_error),
            workers: Mutex::new(Vec::with_capacity(num_input_partitions)),
            spill_managers: spill_managers.clone(),
        });

        let worker_spill_managers = Arc::new(spill_managers);
        let group_col_indices = Arc::new(group_col_indices);
        let mut workers = Vec::with_capacity(num_input_partitions);

        for stream in partial_streams {
            let worker_senders = senders.clone();
            let worker_queue_reservation = Arc::clone(&queue_reservation);
            let worker_spill_mgrs = Arc::clone(&worker_spill_managers);
            let worker_group_cols = Arc::clone(&group_col_indices);
            let worker_cancelled = Arc::clone(&cancelled);
            let worker_fatal_error = Arc::clone(&fatal_error);
            let weak_hub = Arc::downgrade(&hub);
            workers.push(SpawnedTask::spawn(async move {
                run_partial_worker(
                    stream,
                    worker_group_cols,
                    num_output_partitions,
                    worker_senders,
                    worker_queue_reservation,
                    worker_spill_mgrs,
                    can_spill,
                    worker_cancelled,
                    worker_fatal_error,
                    weak_hub,
                )
                .await;
            }));
        }
        // Drop the local prototype senders so channels close as soon as all
        // worker tasks finish or are aborted.
        drop(senders);
        *hub.workers.lock() = workers;

        Ok(hub)
    }

    /// Returns whether this hub has been cancelled.
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Cancels this hub: drops all unclaimed receivers (releasing queued chunks
    /// and their reservations) and aborts all remaining Partial worker tasks.
    fn cancel(&self) {
        if self.cancelled.swap(true, Ordering::AcqRel) {
            return;
        }
        // Drop unclaimed receivers outside the mutex so their queued
        // `AccountedChunk`s release memory immediately.
        let unclaimed: Vec<_> = {
            let mut rxs = self.receivers.lock();
            rxs.iter_mut().filter_map(Option::take).collect()
        };
        drop(unclaimed);

        // Abort and drop all worker tasks outside the mutex.
        let workers = std::mem::take(&mut *self.workers.lock());
        drop(workers);
    }

    /// Detaches this hub from `plan_hub_slot` (if it is still installed there)
    /// and cancels all workers and unclaimed receivers.
    fn cancel_and_detach(
        self: &Arc<Self>,
        plan_hub_slot: &Mutex<Option<Arc<Self>>>,
    ) {
        {
            let mut slot = plan_hub_slot.lock();
            if slot.as_ref().is_some_and(|h| Arc::ptr_eq(h, self)) {
                *slot = None;
            }
        }
        self.cancel();
    }

    /// Returns a clone of the per-partition [`SpillManager`] used for hub queue
    /// spills.
    fn spill_manager(&self, partition: usize) -> SpillManager {
        self.spill_managers[partition].clone()
    }

    /// Returns a clone of the shared fatal-error slot for Final streams to check.
    fn fatal_error(&self) -> Arc<Mutex<Option<DataFusionError>>> {
        Arc::clone(&self.fatal_error)
    }

    /// Claims the receiver for Final `partition`.
    ///
    /// Returns `(receiver, all_claimed)` where `all_claimed` is `true` when
    /// every Final partition has claimed its receiver.
    ///
    /// # Errors
    ///
    /// Returns an internal error if the hub was cancelled, or if `partition` is
    /// out of range or was already claimed.
    fn take_receiver(
        &self,
        partition: usize,
    ) -> Result<(DistributionReceiver<QueuedChunk>, bool)> {
        if self.is_cancelled() {
            return Err(internal_datafusion_err!(
                "TwoLevelMergeHub was cancelled before partition {partition} claimed its receiver"
            ));
        }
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

/// Drop guard supervising a spawned Partial worker task.
///
/// If the worker unwinds due to a panic before marking `completed_normally`,
/// this guard records a `DataFusionError::Internal` error in `fatal_error`
/// and cancels the hub (aborting remaining workers and closing all channels)
/// so panics can never appear as a clean EOF.
struct WorkerCompletionGuard {
    completed_normally: bool,
    cancelled: Arc<AtomicBool>,
    fatal_error: Arc<Mutex<Option<DataFusionError>>>,
    hub: Weak<TwoLevelMergeHub>,
}

impl Drop for WorkerCompletionGuard {
    fn drop(&mut self) {
        if !self.completed_normally && !self.cancelled.load(Ordering::Acquire) {
            record_fatal_error(
                &self.fatal_error,
                &internal_datafusion_err!(
                    "Partial hash aggregate worker panicked unexpectedly"
                ),
            );
            if let Some(hub) = self.hub.upgrade() {
                hub.cancel();
            }
        }
    }
}

/// Drives one Partial partition stream, hashing group keys once with
/// [`REPARTITION_RANDOM_STATE`] to route each row in a single `O(N)` pass to
/// `partition = hash % num_output_partitions` (matching `RepartitionExec`,
/// using a bitmask fast path when `num_output_partitions` is a power of two).
#[expect(clippy::too_many_arguments)]
async fn run_partial_worker(
    mut stream: SendableRecordBatchStream,
    group_col_indices: Arc<Vec<usize>>,
    num_output_partitions: usize,
    senders: Vec<DistributionSender<QueuedChunk>>,
    queue_reservation: Arc<Mutex<MemoryReservation>>,
    spill_managers: Arc<Vec<SpillManager>>,
    can_spill: bool,
    cancelled: Arc<AtomicBool>,
    fatal_error: Arc<Mutex<Option<DataFusionError>>>,
    weak_hub: Weak<TwoLevelMergeHub>,
) {
    let mut completion_guard = WorkerCompletionGuard {
        completed_normally: false,
        cancelled: Arc::clone(&cancelled),
        fatal_error,
        hub: weak_hub,
    };

    let fail_and_cancel = |guard: &mut WorkerCompletionGuard, err: &DataFusionError| {
        record_fatal_error(&guard.fatal_error, err);
        guard.completed_normally = true;
        if let Some(hub) = guard.hub.upgrade() {
            hub.cancel();
        }
    };

    let is_pow2 = num_output_partitions.is_power_of_two();
    let part_mask = (num_output_partitions - 1) as u64;
    let num_parts_u64 = num_output_partitions as u64;
    let mut hashes_buffer: Vec<u64> = Vec::new();
    let mut part_indices: Vec<Vec<u32>> = vec![Vec::new(); num_output_partitions];
    let mut open_partitions = vec![true; num_output_partitions];
    let mut open_count = num_output_partitions;

    while let Some(item) = stream.next().await {
        if cancelled.load(Ordering::Acquire) {
            completion_guard.completed_normally = true;
            return;
        }

        let batch = match item {
            Ok(batch) => batch,
            Err(err) => {
                fail_and_cancel(&mut completion_guard, &err);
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
        if let Err(err) = create_hashes(
            &group_arrays,
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes_buffer,
        ) {
            fail_and_cancel(&mut completion_guard, &err);
            return;
        }

        let est_per_part = (num_rows / num_output_partitions).saturating_add(16);
        for idx_vec in &mut part_indices {
            idx_vec.clear();
            if idx_vec.capacity() < est_per_part
                && let Err(err) = idx_vec.try_reserve(est_per_part)
            {
                fail_and_cancel(
                    &mut completion_guard,
                    &DataFusionError::ResourcesExhausted(format!(
                        "Failed to allocate partition index buffer: {err}"
                    )),
                );
                return;
            }
        }

        if is_pow2 {
            for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                let part = (hash & part_mask) as usize;
                part_indices[part].push(row_idx as u32);
            }
        } else {
            for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                let part = (hash % num_parts_u64) as usize;
                part_indices[part].push(row_idx as u32);
            }
        }

        for p in 0..num_output_partitions {
            if part_indices[p].is_empty() || !open_partitions[p] {
                continue;
            }

            let sub_batch = if part_indices[p].len() == num_rows {
                batch.clone()
            } else {
                let idx_array = UInt32Array::from(std::mem::take(&mut part_indices[p]));
                match take_record_batch(&batch, &idx_array) {
                    Ok(taken) => taken,
                    Err(err) => {
                        fail_and_cancel(
                            &mut completion_guard,
                            &DataFusionError::from(err),
                        );
                        return;
                    }
                }
            };

            let chunk_bytes = sub_batch.get_array_memory_size();

            // Acquire reservation outside any await point.
            let try_reserve = queue_reservation.lock().try_grow(chunk_bytes);
            let chunk = match try_reserve {
                Ok(()) => QueuedChunk::Memory(AccountedChunk::new(
                    sub_batch,
                    chunk_bytes,
                    Arc::clone(&queue_reservation),
                )),
                Err(DataFusionError::ResourcesExhausted(err)) => {
                    if !can_spill {
                        fail_and_cancel(
                            &mut completion_guard,
                            &DataFusionError::ResourcesExhausted(err),
                        );
                        return;
                    }
                    match spill_managers[p].spill_record_batch_and_finish(
                        &[sub_batch],
                        "TwoLevelMergeHubQueue",
                    ) {
                        Ok(Some(spill_file)) => QueuedChunk::Spilled(spill_file),
                        Ok(None) => continue,
                        Err(spill_err) => {
                            fail_and_cancel(&mut completion_guard, &spill_err);
                            return;
                        }
                    }
                }
                Err(err) => {
                    fail_and_cancel(&mut completion_guard, &err);
                    return;
                }
            };

            if senders[p].send(chunk).await.is_err() {
                open_partitions[p] = false;
                open_count -= 1;
            }
        }

        if open_count == 0 {
            completion_guard.completed_normally = true;
            return;
        }
    }

    completion_guard.completed_normally = true;
}

/// Clones a fatal error preserving key DataFusion error variants.
fn clone_fatal_error(err: &DataFusionError) -> DataFusionError {
    match err {
        DataFusionError::Internal(msg) => DataFusionError::Internal(msg.clone()),
        DataFusionError::ResourcesExhausted(msg) => {
            DataFusionError::ResourcesExhausted(msg.clone())
        }
        other => DataFusionError::Execution(other.to_string()),
    }
}

/// Records the first fatal Partial worker error so every Final stream surfaces
/// it instead of observing a clean EOF.
fn record_fatal_error(
    fatal_error: &Mutex<Option<DataFusionError>>,
    err: &DataFusionError,
) {
    let mut slot = fatal_error.lock();
    if slot.is_none() {
        *slot = Some(clone_fatal_error(err));
    }
}

/// Drop guard attached to each [`TwoLevelFinalHashAggregateStream`].
///
/// If a consumer stream is dropped before normal completion (even when other
/// partitions were never executed while the plan is still held), this guard
/// detaches and cancels the shared [`TwoLevelMergeHub`] so workers stop and
/// all unclaimed receivers, input streams, and reservations are released.
struct ConsumerCancelGuard {
    hub: Arc<TwoLevelMergeHub>,
    plan_hub_slot: Arc<Mutex<Option<Arc<TwoLevelMergeHub>>>>,
    completed: bool,
}

impl ConsumerCancelGuard {
    fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl Drop for ConsumerCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.hub.cancel_and_detach(&self.plan_hub_slot);
        }
    }
}

/// Final hash aggregate stream for local direct-pipelined parallel merge.
///
/// Streams partition-routed partial-state batches directly from Partial workers
/// into a single [`AggregateHashTable<FinalMarker>`] in `O(N)` time and `O(1)`
/// streaming buffer space, releasing each incoming batch and its hub queue
/// reservation immediately after merging. Under memory pressure, seamlessly
/// spills via [`AggregateSpill`] and accounts for materialized output expansion
/// via `spill_output`.
pub(crate) struct TwoLevelFinalHashAggregateStream {
    schema: SchemaRef,
    input_schema: SchemaRef,
    final_agg: AggregateExec,
    context: Arc<TaskContext>,
    partition: usize,
    batch_size: usize,
    baseline_metrics: BaselineMetrics,
    spill_metrics: SpillMetrics,
    hub_spill_manager: SpillManager,
    reservation: MemoryReservation,
    can_spill: bool,
    rx: DistributionReceiver<QueuedChunk>,
    fatal_error: Arc<Mutex<Option<DataFusionError>>>,
    /// Keeps the hub alive during execution and cancels/detaches it on early
    /// consumer drop.
    cancel_guard: ConsumerCancelGuard,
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
                    final_agg,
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
        let hub_spill_manager = hub.spill_manager(partition);
        let fatal_error = hub.fatal_error();
        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let reservation = MemoryConsumer::new(format!(
            "TwoLevelFinalHashAggregateStream[{partition}]"
        ))
        .with_can_spill(can_spill)
        .register(context.memory_pool());
        let cancel_guard = ConsumerCancelGuard {
            hub,
            plan_hub_slot: Arc::clone(&final_agg.two_level_hub),
            completed: false,
        };

        Ok(Self {
            schema,
            input_schema,
            final_agg: final_agg.clone(),
            context: Arc::clone(context),
            partition,
            batch_size,
            baseline_metrics,
            spill_metrics,
            hub_spill_manager,
            reservation,
            can_spill,
            rx,
            fatal_error,
            cancel_guard,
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

    /// Core streaming state machine: merges each incoming batch directly into
    /// [`AggregateHashTable<FinalMarker>`] in a single `O(N)` pass with `O(1)`
    /// buffer space, releasing each batch and its hub queue reservation
    /// immediately after merging, then emits final results (or replays spills).
    fn create_stream(mut self) -> impl Stream<Item = Result<RecordBatch>> {
        async_try_stream(|mut emitter| async move {
            let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
            let mut hash_table = self.new_final_table()?;
            let mut spill_context = self.new_spill_context()?;
            let mut received_any_rows = false;

            while let Some(chunk) = self.rx.recv().await {
                if let Some(err) = self.fatal_error.lock().as_ref() {
                    return Err(clone_fatal_error(err));
                }
                match chunk {
                    QueuedChunk::Memory(mut accounted) => {
                        let batch = accounted.take_batch();
                        accounted.release();
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        received_any_rows = true;
                        let timer = elapsed_compute.timer();
                        self.aggregate_or_spill(
                            &batch,
                            &mut hash_table,
                            &mut spill_context,
                        )?;
                        timer.done();
                    }
                    QueuedChunk::Spilled(spill_file) => {
                        if self
                            .aggregate_spilled_file(
                                spill_file,
                                &mut hash_table,
                                &mut spill_context,
                            )
                            .await?
                        {
                            received_any_rows = true;
                        }
                    }
                }
            }

            if let Some(err) = self.fatal_error.lock().as_ref() {
                return Err(clone_fatal_error(err));
            }

            if !received_any_rows {
                self.reservation.free();
                self.cancel_guard.mark_completed();
                return Ok(());
            }

            self.emit_table_or_spills(hash_table, spill_context, &mut emitter)
                .await?;
            self.reservation.free();
            self.cancel_guard.mark_completed();
            Ok(())
        })
    }

    /// Aggregates `batch` into `hash_table`, spilling `hash_table` to disk if
    /// its reservation exceeds the memory pool budget.
    fn aggregate_or_spill(
        &mut self,
        batch: &RecordBatch,
        hash_table: &mut AggregateHashTable<FinalMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
    ) -> Result<()> {
        hash_table.aggregate_batch(batch)?;
        let needed =
            Self::reservation_size_for_table(hash_table, spill_context.as_deref());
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
                    let post_spill =
                        Self::reservation_size_for_table(hash_table, Some(spill_ctx));
                    let _ = self.reservation.try_resize(post_spill);
                    Ok(())
                } else {
                    Err(DataFusionError::ResourcesExhausted(err))
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Reads a hub-spilled partial-state file and feeds every non-empty batch
    /// into `hash_table`. Returns `true` if at least one row was aggregated.
    async fn aggregate_spilled_file(
        &mut self,
        spill_file: Arc<dyn SpillFile>,
        hash_table: &mut AggregateHashTable<FinalMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
    ) -> Result<bool> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let mut spilled_stream = self
            .hub_spill_manager
            .read_spill_as_stream_unbuffered(spill_file, None)?;
        let mut received_any = false;
        while let Some(batch) = spilled_stream.next().await.transpose()? {
            if batch.num_rows() == 0 {
                continue;
            }
            received_any = true;
            let timer = elapsed_compute.timer();
            self.aggregate_or_spill(&batch, hash_table, spill_context)?;
            timer.done();
        }
        Ok(received_any)
    }

    /// Emits final output batches from either `spill_context` (if any spill
    /// occurred) or directly from `hash_table`, accounting for materialized
    /// output memory with `spill_output` fallback and resetting reservation to
    /// zero afterwards.
    async fn emit_table_or_spills(
        &mut self,
        mut hash_table: AggregateHashTable<FinalMarker>,
        spill_context: Option<Box<AggregateSpill>>,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();

        if spill_context.as_ref().is_some_and(|ctx| ctx.has_spills()) {
            let mut spill_ctx =
                spill_context.expect("spill_context presence verified above");
            let timer = elapsed_compute.timer();
            let state_batch = hash_table.take_state_batch()?;
            spill_ctx.sort_and_spill(state_batch)?;
            let metrics = ClusteredAggregateTableMetrics::from_hash_table(&hash_table);
            drop(hash_table);
            self.reservation.try_resize(0)?;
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

        let mut timer = elapsed_compute.timer();
        hash_table.start_output()?;

        loop {
            let Some(batch) = hash_table.next_output_batch()? else {
                // Only reachable when the table held no groups at all: a
                // non-empty table always reports its last batch together with
                // the `Done` state, which the `try_resize` below already
                // resets to zero.
                self.reservation.try_resize(0)?;
                return Ok(());
            };

            let needed = hash_table.memory_size();
            match self.reservation.try_resize(needed) {
                Ok(()) => {}
                // The materialized output is bigger than the table was. Write
                // it to disk and stream it back instead of failing the query.
                Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                    let spill_context = spill_context.ok_or_else(|| {
                        e.context(
                            "Final hash aggregate cannot spill its output because temporary files are not enabled in the DiskManager",
                        )
                    })?;
                    let remaining =
                        std::iter::from_fn(|| hash_table.next_output_batch().transpose());
                    let mut output = spill_context.spill_output(
                        Arc::clone(&self.schema),
                        std::iter::once(Ok(batch)).chain(remaining),
                    )?;
                    drop(hash_table);
                    self.reservation.try_resize(0)?;
                    timer.done();

                    while let Some(batch) = output.next().await.transpose()? {
                        emitter
                            .emit(batch.record_output(&self.baseline_metrics))
                            .await;
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            }

            timer.done();
            emitter
                .emit(batch.record_output(&self.baseline_metrics))
                .await;
            timer = elapsed_compute.timer();
        }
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
    use datafusion_execution::memory_pool::{FairSpillPool, MemoryPool};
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

    #[tokio::test]
    async fn test_two_level_bucket_merge_partition_routing_matches_repartition_and_partitioned_join()
    -> Result<()> {
        use crate::joins::{HashJoinExec, PartitionMode};
        use datafusion_common::{JoinType, NullEquality};

        let left_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let right_schema = Arc::new(Schema::new(vec![
            Field::new("rk", DataType::Utf8View, true),
            Field::new("rv", DataType::Int64, false),
        ]));

        // Build left partitions with inline strings, outlined strings, and NULLs.
        let mut left_expected: HashMap<Option<String>, (i64, Option<i64>)> =
            HashMap::new();
        let mut left_partitions = Vec::new();
        for p in 0..2usize {
            let mut keys = Vec::with_capacity(600);
            let mut vals = Vec::with_capacity(600);
            for i in 0..600usize {
                let key = if i == 0 {
                    None
                } else if i % 2 == 0 {
                    Some(format!("k{i}"))
                } else {
                    Some(format!("https://join.example.org/routing/key-{i:05}"))
                };
                let val = (p as i64 + 1) * 10 + (i as i64 % 7);
                let entry = left_expected.entry(key.clone()).or_insert((0, None));
                entry.0 += 1;
                entry.1 = Some(entry.1.unwrap_or(0) + val);
                keys.push(key);
                vals.push(Some(val));
            }
            left_partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&left_schema),
                vec![
                    Arc::new(StringViewArray::from_iter(keys)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?]);
        }

        // Right side has every non-null even/odd key with a right value plus extra unmatched keys.
        let mut right_keys: Vec<Option<String>> = Vec::new();
        let mut right_vals: Vec<i64> = Vec::new();
        let mut expected_join: HashMap<String, (i64, i64, i64)> = HashMap::new();
        for i in 1..650usize {
            let key = if i % 2 == 0 {
                format!("k{i}")
            } else {
                format!("https://join.example.org/routing/key-{i:05}")
            };
            let rv = (i as i64) * 100;
            if let Some(&(cnt, Some(total))) = left_expected.get(&Some(key.clone())) {
                expected_join.insert(key.clone(), (cnt, total, rv));
            }
            right_keys.push(Some(key));
            right_vals.push(rv);
        }
        let right_batch = RecordBatch::try_new(
            Arc::clone(&right_schema),
            vec![
                Arc::new(StringViewArray::from_iter(right_keys)),
                Arc::new(Int64Array::from(right_vals)),
            ],
        )?;

        // Test power-of-two and non-power-of-two partition counts.
        for num_partitions in [2usize, 3, 4, 6] {
            let ctx = Arc::new(TaskContext::default());

            // 1. Verify exact partition membership matches RepartitionExec.
            let final_agg = build_two_stage_plan(
                left_partitions.clone(),
                Arc::clone(&left_schema),
                num_partitions,
            )?;
            assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

            let mut agg_key_partition: HashMap<Option<String>, usize> = HashMap::new();
            let mut streams = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                streams.push(final_agg.execute(p, Arc::clone(&ctx))?);
            }
            for (p, mut s) in streams.into_iter().enumerate() {
                while let Some(batch) = s.next().await.transpose()? {
                    let keys = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<StringViewArray>()
                        .unwrap();
                    for i in 0..batch.num_rows() {
                        let k = if keys.is_null(i) {
                            None
                        } else {
                            Some(keys.value(i).to_string())
                        };
                        let prev = agg_key_partition.insert(k, p);
                        assert!(
                            prev.is_none(),
                            "duplicate key across partitions for num_partitions={num_partitions}"
                        );
                    }
                }
            }
            assert_eq!(agg_key_partition.len(), left_expected.len());

            // Compare against standard RepartitionExec over the same keys.
            let scan_ref: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
                &left_partitions,
                Arc::clone(&left_schema),
                None,
            )?;
            let std_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                scan_ref,
                Partitioning::Hash(vec![col("k", &left_schema)?], num_partitions),
            )?);
            let mut repart_streams = Vec::with_capacity(num_partitions);
            for p in 0..num_partitions {
                repart_streams.push(std_repart.execute(p, Arc::clone(&ctx))?);
            }
            for (p, mut s) in repart_streams.into_iter().enumerate() {
                while let Some(batch) = s.next().await.transpose()? {
                    let keys = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<StringViewArray>()
                        .unwrap();
                    for i in 0..batch.num_rows() {
                        let k = if keys.is_null(i) {
                            None
                        } else {
                            Some(keys.value(i).to_string())
                        };
                        assert_eq!(
                            agg_key_partition.get(&k),
                            Some(&p),
                            "partition mismatch for key {k:?} with num_partitions={num_partitions}"
                        );
                    }
                }
            }

            // 2. Join the two-level aggregate directly against a normally
            // hash-repartitioned input with PartitionMode::Partitioned (no extra exchange).
            let join_left = build_two_stage_plan(
                left_partitions.clone(),
                Arc::clone(&left_schema),
                num_partitions,
            )?;
            let left_out_schema = join_left.schema();
            let right_scan: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
                &[vec![right_batch.clone()]],
                Arc::clone(&right_schema),
                None,
            )?;
            let join_right: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                right_scan,
                Partitioning::Hash(vec![col("rk", &right_schema)?], num_partitions),
            )?);
            let join: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
                join_left,
                join_right,
                vec![(col("k", &left_out_schema)?, col("rk", &right_schema)?)],
                None,
                &JoinType::Inner,
                None,
                PartitionMode::Partitioned,
                NullEquality::NullEqualsNothing,
                false,
            )?);
            let coalesced: Arc<dyn ExecutionPlan> =
                Arc::new(CoalescePartitionsExec::new(join));
            let batches = collect(coalesced, ctx).await?;

            let mut actual_join: HashMap<String, (i64, i64, i64)> = HashMap::new();
            for batch in batches {
                let ks = batch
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
                let rvs = batch
                    .column(4)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    let prev = actual_join.insert(
                        ks.value(i).to_string(),
                        (cnts.value(i), sums.value(i), rvs.value(i)),
                    );
                    assert!(prev.is_none());
                }
            }
            assert_eq!(
                actual_join, expected_join,
                "partitioned join mismatch for num_partitions={num_partitions}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_accounted_buffering_delayed_consumer_tight_pool()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));

        // Feed many batches so queued chunks for the delayed partition exceed
        // the tight pool and must be accounted / spilled without deadlocking.
        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut batches = Vec::new();
            for b in 0..16usize {
                let mut keys = Vec::with_capacity(400);
                let mut vals = Vec::with_capacity(400);
                for j in 0..400usize {
                    let i = b * 400 + j;
                    let key = Some(format!(
                        "https://queue-accounting.example.com/very/long/key/payload-{i:06}-padding-xxxxxxxxxxxx"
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

        let pool = Arc::new(FairSpillPool::new(256 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion_execution::config::SessionConfig::new()
                        .with_batch_size(128),
                )
                .with_runtime(runtime),
        );

        let mut s0 = final_agg.execute(0, Arc::clone(&ctx))?;
        let mut s1 = final_agg.execute(1, Arc::clone(&ctx))?;

        // Drain partition 0 completely while delaying partition 1.
        let mut all_batches = Vec::new();
        while let Some(batch) = s0.next().await.transpose()? {
            all_batches.push(batch);
        }
        drop(s0);

        // Now drain the delayed partition 1.
        while let Some(batch) = s1.next().await.transpose()? {
            all_batches.push(batch);
        }
        drop(s1);

        let actual = collect_key_counts(&all_batches);
        assert_eq!(actual, expected);
        assert!(
            final_agg.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            "tight pool with delayed consumer should trigger accounted spilling"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "all reservations must be released after completion"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_worker_panic_fails_collection() -> Result<()> {
        /// Two-partition source where partition 0 finishes normally and
        /// partition 1 panics after yielding one batch.
        #[derive(Debug)]
        struct PanickingInputExec {
            schema: SchemaRef,
            batch: RecordBatch,
            properties: Arc<PlanProperties>,
        }

        impl PanickingInputExec {
            fn new(schema: SchemaRef, batch: RecordBatch) -> Self {
                let properties = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(Arc::clone(&schema)),
                    Partitioning::UnknownPartitioning(2),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                ));
                Self {
                    schema,
                    batch,
                    properties,
                }
            }
        }

        impl DisplayAs for PanickingInputExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut fmt::Formatter,
            ) -> fmt::Result {
                write!(f, "PanickingInputExec")
            }
        }

        impl ExecutionPlan for PanickingInputExec {
            fn name(&self) -> &str {
                "PanickingInputExec"
            }

            fn properties(&self) -> &Arc<PlanProperties> {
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
                partition: usize,
                _context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                let schema = Arc::clone(&self.schema);
                let batch = self.batch.clone();
                let stream = futures::stream::unfold(0u8, move |state| {
                    let batch = batch.clone();
                    async move {
                        match (partition, state) {
                            (0, 0) => Some((Ok(batch), 1)),
                            (0, _) => None,
                            (1, 0) => Some((Ok(batch), 1)),
                            (1, _) => {
                                panic!("simulated input partition 1 panic after batch")
                            }
                            _ => None,
                        }
                    }
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(vec![Some("a"), Some("b")])),
                Arc::new(Int64Array::from(vec![Some(1), Some(2)])),
            ],
        )?;
        let scan: Arc<dyn ExecutionPlan> =
            Arc::new(PanickingInputExec::new(Arc::clone(&schema), batch));

        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let count_expr = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("cnt")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![Arc::clone(&count_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &partial_schema)?], 2),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("k", &partial_schema)?,
            "k".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr],
            vec![None],
            repart,
            schema,
        )?);
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(final_agg));
        let pool = Arc::new(FairSpillPool::new(1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let res = collect(coalesced, ctx).await;
        match res {
            Err(DataFusionError::Internal(msg)) => {
                assert!(
                    msg.contains("panicked"),
                    "expected panic message in Internal error, got: {msg}"
                );
            }
            other => panic!("expected Internal error from worker panic, got: {other:?}"),
        }
        // Allow aborted worker tasks to unwind and drop reservations.
        tokio::task::yield_now().await;
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_early_consumer_drop_cancels_workers_and_releases_inputs()
    -> Result<()> {
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        struct DropTrackedStream {
            active: Arc<AtomicUsize>,
            batch: RecordBatch,
        }

        impl Drop for DropTrackedStream {
            fn drop(&mut self) {
                self.active.fetch_sub(1, Ordering::SeqCst);
            }
        }

        #[derive(Debug)]
        struct InfiniteTrackedExec {
            schema: SchemaRef,
            batch: RecordBatch,
            active_inputs: Arc<AtomicUsize>,
            properties: Arc<PlanProperties>,
        }

        impl InfiniteTrackedExec {
            fn new(
                schema: SchemaRef,
                batch: RecordBatch,
                active_inputs: Arc<AtomicUsize>,
            ) -> Self {
                let properties = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(Arc::clone(&schema)),
                    Partitioning::UnknownPartitioning(2),
                    EmissionType::Incremental,
                    Boundedness::Bounded,
                ));
                Self {
                    schema,
                    batch,
                    active_inputs,
                    properties,
                }
            }
        }

        impl DisplayAs for InfiniteTrackedExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut fmt::Formatter,
            ) -> fmt::Result {
                write!(f, "InfiniteTrackedExec")
            }
        }

        impl ExecutionPlan for InfiniteTrackedExec {
            fn name(&self) -> &str {
                "InfiniteTrackedExec"
            }

            fn properties(&self) -> &Arc<PlanProperties> {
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
                _context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                self.active_inputs.fetch_add(1, Ordering::SeqCst);
                let state = DropTrackedStream {
                    active: Arc::clone(&self.active_inputs),
                    batch: self.batch.clone(),
                };
                let schema = Arc::clone(&self.schema);
                let stream = futures::stream::unfold(state, |st| async move {
                    tokio::task::yield_now().await;
                    let b = st.batch.clone();
                    Some((Ok(b), st))
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(vec![
                    Some("alpha"),
                    Some("beta"),
                    Some("gamma"),
                    Some("delta"),
                ])),
                Arc::new(Int64Array::from(vec![Some(1), Some(2), Some(3), Some(4)])),
            ],
        )?;
        let active_inputs = Arc::new(AtomicUsize::new(0));
        let scan: Arc<dyn ExecutionPlan> = Arc::new(InfiniteTrackedExec::new(
            Arc::clone(&schema),
            batch,
            Arc::clone(&active_inputs),
        ));

        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let count_expr = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("cnt")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![Arc::clone(&count_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &partial_schema)?], 4),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("k", &partial_schema)?,
            "k".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr],
            vec![None],
            repart,
            schema,
        )?);
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        let pool = Arc::new(FairSpillPool::new(1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // Execute ONLY partition 0 while partitions 1..4 remain unclaimed.
        let s0 = final_agg.execute(0, Arc::clone(&ctx))?;
        assert_eq!(active_inputs.load(Ordering::SeqCst), 2);

        // Let workers spin briefly and enqueue some batches.
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }

        // Drop partition 0 while retaining `final_agg`.
        drop(s0);

        // Wait for aborted workers to drop their input streams and reservations.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while active_inputs.load(Ordering::SeqCst) > 0
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        assert_eq!(
            active_inputs.load(Ordering::SeqCst),
            0,
            "all input streams must be dropped after early consumer drop"
        );
        assert!(
            final_agg.two_level_hub.lock().is_none(),
            "plan must detach the cancelled hub"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "all hub and stream reservations must be released after early drop"
        );
        // Keep `final_agg` explicitly alive until after assertions.
        drop(final_agg);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_output_expansion_spills_output_and_releases_reservation()
    -> Result<()> {
        use arrow::array::{ArrayRef, StringArray};
        use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
        use datafusion_expr::{
            AggregateUDF, AggregateUDFImpl, EmitTo, GroupsAccumulator, Signature,
            Volatility,
        };

        /// GroupsAccumulator with tiny 8-byte Int64 state per group whose
        /// `evaluate` expands each group into a 4 KiB string.
        struct ExpandingGroupsAccumulator {
            sums: Vec<i64>,
        }

        impl GroupsAccumulator for ExpandingGroupsAccumulator {
            fn update_batch(
                &mut self,
                values: &[ArrayRef],
                group_indices: &[usize],
                _opt_filter: Option<&arrow::array::BooleanArray>,
                total_num_groups: usize,
            ) -> Result<()> {
                self.sums.resize(total_num_groups, 0);
                let arr = values[0].as_any().downcast_ref::<Int64Array>().unwrap();
                for (row, &g) in group_indices.iter().enumerate() {
                    if !arr.is_null(row) {
                        self.sums[g] += arr.value(row);
                    }
                }
                Ok(())
            }

            fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
                let vals: Vec<i64> = match emit_to {
                    EmitTo::All => std::mem::take(&mut self.sums),
                    EmitTo::First(n) => self.sums.drain(..n).collect(),
                };
                let expanded: Vec<String> =
                    vals.into_iter().map(|v| format!("{v:08192}")).collect();
                Ok(Arc::new(StringArray::from(expanded)))
            }

            fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
                let vals: Vec<i64> = match emit_to {
                    EmitTo::All => std::mem::take(&mut self.sums),
                    EmitTo::First(n) => self.sums.drain(..n).collect(),
                };
                Ok(vec![Arc::new(Int64Array::from(vals))])
            }

            fn merge_batch(
                &mut self,
                values: &[ArrayRef],
                group_indices: &[usize],
                total_num_groups: usize,
            ) -> Result<()> {
                self.update_batch(values, group_indices, None, total_num_groups)
            }

            fn convert_to_state(
                &self,
                values: &[ArrayRef],
                _opt_filter: Option<&arrow::array::BooleanArray>,
            ) -> Result<Vec<ArrayRef>> {
                Ok(vec![Arc::clone(&values[0])])
            }

            fn size(&self) -> usize {
                self.sums.capacity() * size_of::<i64>()
            }
        }

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct ExpandingUdaf {
            signature: Signature,
        }

        impl ExpandingUdaf {
            fn new() -> Self {
                Self {
                    signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
                }
            }
        }

        impl AggregateUDFImpl for ExpandingUdaf {
            fn name(&self) -> &str {
                "expanding_sum"
            }

            fn signature(&self) -> &Signature {
                &self.signature
            }

            fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
                Ok(DataType::Utf8)
            }

            fn state_fields(&self, _args: StateFieldsArgs) -> Result<Vec<Arc<Field>>> {
                Ok(vec![Arc::new(Field::new("s", DataType::Int64, false))])
            }

            fn accumulator(
                &self,
                _acc_args: AccumulatorArgs,
            ) -> Result<Box<dyn datafusion_expr::Accumulator>> {
                unreachable!("GroupsAccumulator is used")
            }

            fn groups_accumulator_supported(&self, _args: AccumulatorArgs) -> bool {
                true
            }

            fn create_groups_accumulator(
                &self,
                _args: AccumulatorArgs,
            ) -> Result<Box<dyn GroupsAccumulator>> {
                Ok(Box::new(ExpandingGroupsAccumulator { sums: Vec::new() }))
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<String, String> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut keys = Vec::with_capacity(200);
            let mut vals = Vec::with_capacity(200);
            for i in 0..200usize {
                let k = format!("g{i:04}");
                let v = (i as i64 + 1) * (p as i64 + 1);
                keys.push(k);
                vals.push(v);
            }
            partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(keys)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?]);
        }
        for i in 0..200usize {
            // sum across p=0 (1x) and p=1 (2x) = 3 * (i + 1)
            let sum = 3 * (i as i64 + 1);
            expected.insert(format!("g{i:04}"), format!("{sum:08192}"));
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let udaf = Arc::new(AggregateUDF::from(ExpandingUdaf::new()));
        let aggr_expr = Arc::new(
            AggregateExprBuilder::new(udaf, vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("expanded")
                .build()?,
        );
        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![Arc::clone(&aggr_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &partial_schema)?], 2),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("k", &partial_schema)?,
            "k".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![aggr_expr],
            vec![None],
            repart,
            schema,
        )?);
        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        // Pool is large enough for Partial/Final intermediate state (~50 KiB)
        // but smaller than the ~800 KiB expanded output per partition, forcing
        // `spill_output` in `emit_table_or_spills`.
        let pool = Arc::new(FairSpillPool::new(512 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion_execution::config::SessionConfig::new()
                        .with_batch_size(16),
                )
                .with_runtime(runtime),
        );

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(Arc::clone(&final_agg) as _));
        let batches = collect(coalesced, ctx).await?;

        let mut actual: HashMap<String, String> = HashMap::new();
        for batch in batches {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let exps = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let prev =
                    actual.insert(ks.value(i).to_string(), exps.value(i).to_string());
                assert!(prev.is_none());
            }
        }
        assert_eq!(actual, expected);
        assert!(
            final_agg.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            "output expansion under constrained pool should trigger spill_output"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "all reservations must be released after output emission"
        );
        Ok(())
    }
}
