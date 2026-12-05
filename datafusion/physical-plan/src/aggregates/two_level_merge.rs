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

use std::collections::HashSet;
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use arrow::array::{ArrayRef, UInt32Array};
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use arrow_select::take::take_record_batch;
use datafusion_common::hash_utils::{create_hashes, create_local_hashes};
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::spill_file::SpillFile;
use datafusion_execution::{TaskContext, TryEmitter, async_try_stream};
use datafusion_physical_expr::expressions::Column;
use futures::stream::{Stream, StreamExt};
use parking_lot::Mutex;
use tokio::sync::Notify;

use super::aggregate_hash_table::{
    AggregateHashTable, ClusteredAggregateTableMetrics, FinalMarker, SingleMarker,
};
use super::direct_radix_scatter::{
    DirectRadixScatterTable, SKIP_BUCKET, supports_direct_radix_schema,
};
use super::hash_stream::PartialHashAggregateStream;
use super::order::GroupClusteringMode;
use super::spill::AggregateSpill;
use super::{
    AggregateExec, AggregateKind, AggregateMode, PhysicalGroupBy, evaluate_group_by,
};
use crate::metrics::{BaselineMetrics, RecordOutput, SpillMetrics};
use crate::repartition::distributor_channels::{
    DistributionReceiver, DistributionSender, channels as distributor_channels,
};
use crate::repartition::{REPARTITION_RANDOM_STATE, RepartitionExec};
use crate::spill::in_progress_spill_file::InProgressSpillFile;
use crate::spill::{SpillManager, gc_view_arrays};
use crate::stream::RecordBatchStreamAdapter;
use crate::{
    ExecutionPlan, ExecutionPlanProperties, Partitioning, SendableRecordBatchStream,
};
use datafusion_common_runtime::SpawnedTask;

/// Number of radix sub-buckets per Final partition used in high-cardinality
/// radix-partitioned merge mode (top 5 bits of the 64-bit repartition hash).
///
/// With `P = 16` Final partitions and `32` sub-buckets per partition, each
/// sub-bucket holds `1 / 512` of the total distinct groups so the active
/// `AggregateHashTable<FinalMarker>` stays L2/L3-cache resident during merge.
const NUM_RADIX_SUB_BUCKETS: usize = 32;

/// Bit shift extracting the top 5 bits of a 64-bit hash as a radix sub-bucket
/// index (`0..NUM_RADIX_SUB_BUCKETS`), orthogonal to the low-bit partition
/// routing `hash % num_output_partitions`.
const SUB_BUCKET_SHIFT: u32 = 59;

/// Bijective 64-bit mixer applied to repartition hashes before passing them
/// into `Final` hash tables.
///
/// Because `TwoLevelMergeHub` routes `part = hash & (P - 1)` (fixing the low
/// `log2(P)` bits to `p`) and radix promotion routes `bucket = hash >> 59`
/// (fixing the top 5 bits), remixing restores full 64-bit uniform entropy
/// across both low bucket bits and top-7 H2 SIMD control bits in `hashbrown`.
#[inline]
pub(crate) fn mix_repartition_hash(h: u64) -> u64 {
    let x = h.rotate_right(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^ (x >> 31)
}

/// Per-partition group count at which [`TwoLevelFinalHashAggregateStream`]
/// promotes from direct streaming merge into radix sub-bucketed merge.
///
/// Low- and medium-cardinality partitions stay in direct streaming mode with
/// zero extra buffering; high-cardinality fixed-width partitions with low
/// reduction ratio (near-disjoint keys across workers) promote once their
/// single table outgrows L3 cache.
const DEFAULT_RADIX_PROMOTION_THRESHOLD: usize = 524_288;

/// Returns whether every field in `schema` is fixed-width (no variable-length
/// byte/string views, strings, binary, or nested containers) so radix scatter
/// never copies or compacts variable-length buffers across sub-buckets.
fn is_fixed_width_schema(schema: &arrow::datatypes::Schema) -> bool {
    schema.fields().iter().all(|field| {
        field.data_type().is_primitive()
            || matches!(
                field.data_type(),
                arrow::datatypes::DataType::Boolean
                    | arrow::datatypes::DataType::FixedSizeBinary(_)
            )
    })
}

/// Target staged row count before scattering into [`NUM_RADIX_SUB_BUCKETS`]
/// sub-buckets (`32 * 1024 = 32,768` rows -> ~1,024 rows per sub-bucket).
const RADIX_STAGING_TARGET_ROWS: usize = NUM_RADIX_SUB_BUCKETS * 1024;

/// Maximum staged byte size before forcing a radix scatter flush so wide
/// variable-length string batches do not retain large shared buffers.
const RADIX_STAGING_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Total raw input rows targeted by the cross-worker stratified cardinality
/// probe to classify a query as low-cardinality (`StreamingTwoLevel`) vs
/// high-cardinality (`DirectRadix`).
const CARDINALITY_SAMPLE_ROWS: usize = 4_096;

/// Maximum number of input workers sampled in the cross-worker stratified
/// cardinality probe (`8 * 512 = 4,096` rows across 8 distinct stripes/files).
const PROBE_MAX_WORKERS: usize = 8;

/// Sample rows contributed per worker when `num_input_partitions >= PROBE_MAX_WORKERS`.
const PROBE_ROWS_PER_WORKER: usize = 512;

/// Minimum number of contributing workers before an early `DirectRadix`
/// classification can trigger once the distinct ratio exceeds the threshold.
const PROBE_EARLY_DECIDE_MIN_WORKERS: usize = 4;

/// Distinct-key ratio threshold (`distinct / rows >= 15 / 100`) for fixed-width
/// schemas above which the hub routes execution through the Direct Radix Engine.
const DIRECT_RADIX_FIXED_WIDTH_MIN_DISTINCT_NUMERATOR: usize = 15;

/// Distinct-key ratio threshold (`distinct / rows >= 20 / 100`) for
/// variable-length schemas (`Utf8View`, `BinaryView`, `Utf8`, etc.) so
/// low-reduction string queries stay on `StreamingTwoLevel` while
/// high-cardinality string queries enter the Direct Radix Engine.
const DIRECT_RADIX_VARIABLE_WIDTH_MIN_DISTINCT_NUMERATOR: usize = 20;

/// Common denominator for [`DIRECT_RADIX_FIXED_WIDTH_MIN_DISTINCT_NUMERATOR`]
/// and [`DIRECT_RADIX_VARIABLE_WIDTH_MIN_DISTINCT_NUMERATOR`].
const DIRECT_RADIX_MIN_DISTINCT_DENOMINATOR: usize = 100;

/// Returns `true` when `distinct / total_rows >= min_distinct_numerator / 100`.
#[inline]
fn is_high_cardinality_ratio(
    distinct: usize,
    total_rows: usize,
    min_distinct_numerator: usize,
) -> bool {
    total_rows > 0
        && distinct.saturating_mul(DIRECT_RADIX_MIN_DISTINCT_DENOMINATOR)
            >= total_rows.saturating_mul(min_distinct_numerator)
}

/// Per-bucket row flush threshold in [`DirectRadixScatterTable`].
const DIRECT_BUCKET_FLUSH_ROWS: usize = 8_192;

/// Per-bucket byte flush threshold in [`DirectRadixScatterTable`].
const DIRECT_BUCKET_FLUSH_BYTES: usize = 512 * 1024;

/// Maximum staging bytes held by one worker across all radix buckets before
/// flushing the largest staged buckets to shared hub buckets.
const DIRECT_WORKER_MAX_STAGING_BYTES: usize = 32 * 1024 * 1024;

/// Maximum rows scattered in a single pass before checking worker staging
/// budgets and flushing completed buckets.
const DIRECT_SCATTER_SLICE_ROWS: usize = 8_192;

/// Target total radix buckets across all output partitions for the Direct Radix
/// Engine (`P * sub_buckets_per_partition`, e.g. `16 * 32 = 512`) so active
/// Phase-2 hash tables stay L3-cache resident.
const DIRECT_RADIX_TARGET_TOTAL_BUCKETS: usize = 512;

/// Computes the power-of-two number of radix sub-buckets per output partition
/// so total buckets `num_output_partitions * sub_buckets` targets
/// [`DIRECT_RADIX_TARGET_TOTAL_BUCKETS`] (clamped to `1..=64` sub-buckets per
/// partition, e.g. `16 * 32 = 512`, `8 * 64 = 512`, `32 * 16 = 512`).
#[inline]
fn compute_direct_sub_buckets(num_output_partitions: usize) -> usize {
    let target = DIRECT_RADIX_TARGET_TOTAL_BUCKETS.div_ceil(num_output_partitions.max(1));
    target.next_power_of_two().clamp(1, 64)
}

/// Returns `true` if the `FinalPartitioned -> Repartition(Hash) -> Partial`
/// pair is eligible for the adaptive Direct 256-Bucket Radix Engine, where
/// high-cardinality queries bypass `Partial` hash tables and scatter raw input
/// batches directly into partition-preserving radix buckets aggregated by
/// [`AggregateHashTable<SingleMarker>`].
pub(super) fn can_use_direct_radix_engine(
    final_agg: &AggregateExec,
    partial_agg: &AggregateExec,
    num_output_partitions: usize,
) -> bool {
    if num_output_partitions == 0 {
        return false;
    }
    let sub_buckets = compute_direct_sub_buckets(num_output_partitions);
    let Some(total_buckets) = num_output_partitions.checked_mul(sub_buckets) else {
        return false;
    };
    if total_buckets >= SKIP_BUCKET as usize {
        return false;
    }
    if partial_agg.group_clustering_mode != GroupClusteringMode::None
        || final_agg.group_clustering_mode != GroupClusteringMode::None
        || partial_agg.required_input_ordering.is_some()
        || final_agg.required_input_ordering.is_some()
    {
        return false;
    }
    let final_group_exprs = final_agg.group_by().expr();
    let identity_groups = final_group_exprs.iter().enumerate().all(|(i, (expr, _))| {
        expr.downcast_ref::<Column>()
            .is_some_and(|col| col.index() == i)
    });
    if !identity_groups {
        return false;
    }
    // Require every raw grouping expression in `partial_agg` to be a plain
    // `Column` so re-evaluating keys during probe, scatter, and Phase 2
    // aggregation can never diverge for volatile or non-deterministic UDFs.
    let partial_plain_columns = partial_agg
        .group_by()
        .expr()
        .iter()
        .all(|(expr, _)| expr.downcast_ref::<Column>().is_some());
    if !partial_plain_columns {
        return false;
    }
    if partial_agg.aggr_expr().len() != final_agg.aggr_expr().len() {
        return false;
    }
    // `AggregateFunctionExpr::PartialEq` omits `is_distinct`, `ignore_nulls`,
    // `is_reversed`, and `order_bys`. Verify full semantic equivalence
    // explicitly and exclude ordered aggregates whose accumulators rely on
    // pre-sorted input across workers.
    let aggrs_compatible = partial_agg
        .aggr_expr()
        .iter()
        .zip(final_agg.aggr_expr().iter())
        .all(|(p, f)| {
            p == f
                && p.is_distinct() == f.is_distinct()
                && p.ignore_nulls() == f.ignore_nulls()
                && p.is_reversed() == f.is_reversed()
                && p.order_bys().is_empty()
                && f.order_bys().is_empty()
        });
    if !aggrs_compatible {
        return false;
    }
    if final_agg.filter_expr().iter().any(Option::is_some) {
        return false;
    }
    let raw_schema = partial_agg.input.schema();
    // Restrict DirectRadix to fixed-width schemas (primitive, temporal,
    // boolean, FixedSizeBinary). Variable-length schemas (Utf8View/BinaryView/
    // Utf8/Binary) must stay on StreamingTwoLevel so Partial aggregation
    // deduplicates string payloads before copying/routing; scattering raw
    // multi-GB variable-length columns before deduplication blows out
    // FairSpillPool and forces expensive disk spills.
    is_fixed_width_schema(raw_schema.as_ref())
        && supports_direct_radix_schema(raw_schema.as_ref())
}

/// Builds a synthetic `SinglePartitioned` [`AggregateExec`] matching
/// `partial_agg`'s raw input expressions and filters with `final_agg`'s output
/// schema, metrics, and fused `top_k_limit`.
fn build_single_agg(
    final_agg: &AggregateExec,
    partial_agg: &AggregateExec,
) -> AggregateExec {
    let mut single_agg = partial_agg.clone();
    single_agg.mode = AggregateMode::SinglePartitioned;
    single_agg.schema = Arc::clone(&final_agg.schema);
    single_agg.metrics = final_agg.metrics.clone();
    single_agg.top_k_limit = final_agg.top_k_limit;
    single_agg.cache = Arc::clone(&final_agg.cache);
    single_agg
}

/// Evaluates `group_by` on raw `batch` and computes remixed 64-bit hashes using
/// [`REPARTITION_RANDOM_STATE`] + [`mix_repartition_hash`] so spilled raw
/// buckets share the exact same hash domain as in-memory scattered chunks.
fn compute_raw_mixed_hashes(
    batch: &RecordBatch,
    group_by: &PhysicalGroupBy,
    hashes_buffer: &mut Vec<u64>,
) -> Result<()> {
    let mut group_sets = evaluate_group_by(group_by, batch)?;
    let group_arrays = group_sets.pop().ok_or_else(|| {
        internal_datafusion_err!("DirectRadix expected single grouping set")
    })?;
    hashes_buffer.clear();
    hashes_buffer.resize(batch.num_rows(), 0);
    create_hashes(
        &group_arrays,
        REPARTITION_RANDOM_STATE.random_state(),
        hashes_buffer,
    )?;
    for h in hashes_buffer.iter_mut() {
        *h = mix_repartition_hash(*h);
    }
    Ok(())
}

/// Execution mode chosen adaptively by [`TwoLevelMergeHub`] after probing the
/// first [`CARDINALITY_SAMPLE_ROWS`] raw input rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HubExecutionMode {
    /// Low-cardinality path: existing `Partial -> TwoLevelMergeHub -> Final`
    /// streaming merge.
    StreamingTwoLevel,
    /// High-cardinality path: 1-pass typed scatter into `P * S` (256)
    /// partition-preserving L2/L3-resident radix buckets aggregated directly
    /// with [`AggregateHashTable<SingleMarker>`].
    DirectRadix,
}

/// RAII wrapper holding a scattered raw [`RecordBatch`] and its precomputed
/// remixed 64-bit hashes whose memory is accounted in
/// [`DirectRadixHubState::reservation`].
///
/// Dropping this wrapper (on normal consumption, early consumer drop, error,
/// or panic) always releases its reserved bytes back to the shared pool.
struct DirectAccountedChunk {
    batch: Option<RecordBatch>,
    hashes: Vec<u64>,
    reserved_bytes: usize,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl DirectAccountedChunk {
    fn new(
        batch: RecordBatch,
        hashes: Vec<u64>,
        reserved_bytes: usize,
        reservation: Arc<Mutex<MemoryReservation>>,
    ) -> Self {
        Self {
            batch: Some(batch),
            hashes,
            reserved_bytes,
            reservation,
        }
    }

    fn take_batch_and_hashes(&mut self) -> (RecordBatch, Vec<u64>) {
        let batch = self
            .batch
            .take()
            .expect("DirectAccountedChunk inner batch already taken");
        let hashes = std::mem::take(&mut self.hashes);
        (batch, hashes)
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

impl Drop for DirectAccountedChunk {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// RAII wrapper holding one raw input [`RecordBatch`] buffered during the
/// initial cardinality probe phase, releasing its memory reservation on drop
/// or once taken by the chosen execution path.
struct AccountedProbeBatch {
    batch: Option<RecordBatch>,
    reserved_bytes: usize,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl AccountedProbeBatch {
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

    fn batch(&self) -> &RecordBatch {
        self.batch
            .as_ref()
            .expect("AccountedProbeBatch inner batch already taken")
    }

    fn take_batch(mut self) -> RecordBatch {
        let batch = self
            .batch
            .take()
            .expect("AccountedProbeBatch inner batch already taken");
        self.release_inner();
        batch
    }

    fn release_inner(&mut self) {
        if self.reserved_bytes > 0 {
            self.reservation.lock().shrink(self.reserved_bytes);
            self.reserved_bytes = 0;
        }
    }
}

impl Drop for AccountedProbeBatch {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// RAII tracker accounting worker-local scatter table and scratch buffer
/// allocations against [`DirectRadixHubState::reservation`].
struct WorkerReservationGuard {
    reserved: usize,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl WorkerReservationGuard {
    fn new(reservation: Arc<Mutex<MemoryReservation>>) -> Self {
        Self {
            reserved: 0,
            reservation,
        }
    }

    fn try_resize(&mut self, target: usize) -> Result<()> {
        if target > self.reserved {
            let delta = target - self.reserved;
            let res = self.reservation.lock().try_grow(delta);
            res?;
            self.reserved = target;
        } else if target < self.reserved {
            let delta = self.reserved - target;
            self.reservation.lock().shrink(delta);
            self.reserved = target;
        }
        Ok(())
    }

    fn shrink_to(&mut self, target: usize) {
        if target < self.reserved {
            let delta = self.reserved - target;
            self.reservation.lock().shrink(delta);
            self.reserved = target;
        }
    }

    fn free(&mut self) {
        self.shrink_to(0);
    }
}

impl Drop for WorkerReservationGuard {
    fn drop(&mut self) {
        self.free();
    }
}

/// One shared radix bucket in [`DirectRadixHubState`], indexed by
/// `(partition, sub_bucket)`.
#[derive(Default)]
struct DirectRadixBucket {
    /// In-memory RAII-accounted `(batch, remixed_hashes)` chunks.
    mem_chunks: Vec<DirectAccountedChunk>,
    /// Exact sum of `reserved_bytes` across `mem_chunks`.
    mem_bytes: usize,
    /// Single reusable in-progress spill file created lazily on first eviction.
    spill_writer: Option<InProgressSpillFile>,
}

impl DirectRadixBucket {
    fn is_empty(&self) -> bool {
        self.mem_chunks.is_empty() && self.spill_writer.is_none()
    }

    fn append_spill_batch(
        &mut self,
        spill_manager: &SpillManager,
        batch: &RecordBatch,
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        if self.spill_writer.is_none() {
            self.spill_writer =
                Some(spill_manager.create_in_progress_file("DirectRadixBucket")?);
        }
        let writer = self
            .spill_writer
            .as_mut()
            .expect("spill_writer initialized above");
        if num_rows <= DIRECT_BUCKET_FLUSH_ROWS {
            writer.append_batch(batch)?;
        } else {
            let mut offset = 0;
            while offset < num_rows {
                let len = DIRECT_BUCKET_FLUSH_ROWS.min(num_rows - offset);
                writer.append_batch(&batch.slice(offset, len))?;
                offset += len;
            }
        }
        Ok(())
    }
}

/// Shared cross-worker stratified cardinality probe state.
///
/// Collects up to `probe_rows_per_worker` key hashes from up to
/// `probe_target_workers` distinct input partitions before classifying a query
/// as `StreamingTwoLevel` vs `DirectRadix`, preventing sorted-prefix blindness
/// on a single partition.
#[derive(Default)]
struct CardinalityProbeState {
    seen: HashSet<u64>,
    total_rows: usize,
    contributed_workers: usize,
    finished_workers: usize,
    saw_overflow: bool,
}

/// Shared coordinator state for the adaptive Direct Radix Engine.
struct DirectRadixHubState {
    /// Chosen execution mode, set once the cross-worker stratified cardinality
    /// probe collects enough samples (or all input workers finish probing).
    mode_decision: OnceLock<HubExecutionMode>,
    mode_notify: Notify,
    /// Shared stratified cardinality probe accumulator guarded by a mutex.
    probe_state: Mutex<CardinalityProbeState>,
    num_input_partitions: usize,
    probe_target_workers: usize,
    probe_rows_per_worker: usize,
    probe_early_min_workers: usize,
    probe_min_sample_rows: usize,
    min_distinct_numerator: usize,
    /// Number of input workers that have not yet finished Phase 1.
    remaining_workers: AtomicUsize,
    /// Set to `true` once `remaining_workers` reaches zero.
    workers_done: AtomicBool,
    workers_done_notify: Notify,
    /// Per-output-partition liveness flag; cleared on early consumer drop so
    /// workers skip closed partitions and their buffered buckets are freed.
    open_partitions: Vec<AtomicBool>,
    /// `num_output_partitions * sub_buckets_per_partition` buckets indexed as
    /// `part * sub_buckets_per_partition + sub`.
    buckets: Vec<Mutex<DirectRadixBucket>>,
    num_output_partitions: usize,
    sub_buckets_per_partition: usize,
    /// Single shared memory reservation covering all in-memory chunks in
    /// `buckets`.
    reservation: Arc<Mutex<MemoryReservation>>,
    /// Per-output-partition spill managers configured with `raw_schema`.
    raw_spill_managers: Vec<SpillManager>,
    can_spill: bool,
    /// Synthetic `SinglePartitioned` aggregate config for Phase 2.
    single_agg: AggregateExec,
    /// Partial state schema (`partial_agg.schema()`) used by
    /// `AggregateHashTable<SingleMarker>` and `AggregateSpill`.
    state_schema: SchemaRef,
}

impl DirectRadixHubState {
    fn new(
        final_agg: &AggregateExec,
        partial_agg: &AggregateExec,
        num_input_partitions: usize,
        num_output_partitions: usize,
        reservation: Arc<Mutex<MemoryReservation>>,
        context: &Arc<TaskContext>,
    ) -> Self {
        let sub_buckets_per_partition = compute_direct_sub_buckets(num_output_partitions);
        let total_buckets = num_output_partitions * sub_buckets_per_partition;
        let can_spill = context.runtime_env().disk_manager.tmp_files_enabled();
        let spill_compression = context.session_config().spill_compression();
        let raw_schema = partial_agg.input.schema();

        let probe_target_workers = num_input_partitions.min(PROBE_MAX_WORKERS);
        let probe_rows_per_worker = if num_input_partitions >= PROBE_MAX_WORKERS {
            PROBE_ROWS_PER_WORKER
        } else {
            CARDINALITY_SAMPLE_ROWS.div_ceil(num_input_partitions.max(1))
        };
        let probe_early_min_workers =
            num_input_partitions.min(PROBE_EARLY_DECIDE_MIN_WORKERS);
        let probe_min_sample_rows = probe_early_min_workers
            .saturating_mul(probe_rows_per_worker)
            .min(CARDINALITY_SAMPLE_ROWS);
        let min_distinct_numerator = if is_fixed_width_schema(raw_schema.as_ref()) {
            DIRECT_RADIX_FIXED_WIDTH_MIN_DISTINCT_NUMERATOR
        } else {
            DIRECT_RADIX_VARIABLE_WIDTH_MIN_DISTINCT_NUMERATOR
        };

        let mut raw_spill_managers = Vec::with_capacity(num_output_partitions);
        for p in 0..num_output_partitions {
            let mgr = SpillManager::new(
                context.runtime_env(),
                SpillMetrics::new(&final_agg.metrics, p),
                Arc::clone(&raw_schema),
            )
            .with_compression_type(spill_compression);
            raw_spill_managers.push(mgr);
        }

        let open_partitions = (0..num_output_partitions)
            .map(|_| AtomicBool::new(true))
            .collect();
        let buckets = (0..total_buckets)
            .map(|_| Mutex::new(DirectRadixBucket::default()))
            .collect();

        Self {
            mode_decision: OnceLock::new(),
            mode_notify: Notify::new(),
            probe_state: Mutex::new(CardinalityProbeState::default()),
            num_input_partitions,
            probe_target_workers,
            probe_rows_per_worker,
            probe_early_min_workers,
            probe_min_sample_rows,
            min_distinct_numerator,
            remaining_workers: AtomicUsize::new(num_input_partitions),
            workers_done: AtomicBool::new(false),
            workers_done_notify: Notify::new(),
            open_partitions,
            buckets,
            num_output_partitions,
            sub_buckets_per_partition,
            reservation,
            raw_spill_managers,
            can_spill,
            single_agg: build_single_agg(final_agg, partial_agg),
            state_schema: partial_agg.schema(),
        }
    }

    fn set_mode(&self, mode: HubExecutionMode) {
        if self.mode_decision.set(mode).is_ok() {
            self.mode_notify.notify_waiters();
        }
    }

    async fn wait_for_mode(&self, cancelled: &AtomicBool) -> Option<HubExecutionMode> {
        loop {
            let notified = self.mode_notify.notified();
            if let Some(&mode) = self.mode_decision.get() {
                return Some(mode);
            }
            if cancelled.load(Ordering::Acquire) {
                return None;
            }
            notified.await;
        }
    }

    async fn wait_workers_done(&self, cancelled: &AtomicBool) {
        loop {
            let notified = self.workers_done_notify.notified();
            if self.workers_done.load(Ordering::Acquire)
                || cancelled.load(Ordering::Acquire)
            {
                return;
            }
            notified.await;
        }
    }

    /// Registers one worker's stratified sample hashes and decides the hub
    /// execution mode once either `probe_target_workers` workers have
    /// contributed, all input workers have finished probing, or at least
    /// `probe_early_min_workers` workers already exceed the distinct-key
    /// threshold.
    ///
    /// Publishes `mode_decision` while still holding `probe_state` (before
    /// clearing `seen` and releasing the lock) so no concurrent worker can
    /// observe a cleared `seen` set with an undecided mode, and wakes waiters
    /// only after releasing the lock.
    fn record_probe_sample(
        &self,
        sample_hashes: &[u64],
        sample_rows: usize,
        saw_overflow: bool,
    ) {
        let should_notify = {
            let mut state = self.probe_state.lock();
            state.finished_workers = state.finished_workers.saturating_add(1);
            if self.mode_decision.get().is_some() {
                if !state.seen.is_empty() {
                    state.seen = HashSet::new();
                }
                return;
            }
            if saw_overflow {
                state.saw_overflow = true;
            }
            if sample_rows > 0 {
                state.contributed_workers = state.contributed_workers.saturating_add(1);
                state.total_rows = state.total_rows.saturating_add(sample_rows);
                state.seen.extend(sample_hashes.iter().copied());
            }

            let all_finished = state.finished_workers >= self.num_input_partitions;
            let target_reached = state.contributed_workers >= self.probe_target_workers;
            let has_min_rows =
                state.total_rows >= self.probe_min_sample_rows || state.saw_overflow;
            let high_card = has_min_rows
                && is_high_cardinality_ratio(
                    state.seen.len(),
                    state.total_rows,
                    self.min_distinct_numerator,
                );
            let early_high_card =
                state.contributed_workers >= self.probe_early_min_workers && high_card;

            if all_finished || target_reached || early_high_card {
                let chosen = if high_card {
                    HubExecutionMode::DirectRadix
                } else {
                    HubExecutionMode::StreamingTwoLevel
                };
                let published = self.mode_decision.set(chosen).is_ok();
                state.seen = HashSet::new();
                published
            } else {
                false
            }
        };
        if should_notify {
            self.mode_notify.notify_waiters();
        }
    }

    /// Marks one worker as having exited the probe phase without contributing
    /// a sample (e.g., mode already decided, error, panic, or cancellation),
    /// finalizing the mode decision if it was the last pending probe worker.
    ///
    /// Publishes `mode_decision` while holding `probe_state` and notifies
    /// waiters after releasing the lock.
    fn mark_probe_finished(&self) {
        let should_notify = {
            let mut state = self.probe_state.lock();
            state.finished_workers = state.finished_workers.saturating_add(1);
            if self.mode_decision.get().is_some() {
                if !state.seen.is_empty() {
                    state.seen = HashSet::new();
                }
                return;
            }
            if state.finished_workers >= self.num_input_partitions {
                let has_min_rows =
                    state.total_rows >= self.probe_min_sample_rows || state.saw_overflow;
                let chosen = if has_min_rows
                    && is_high_cardinality_ratio(
                        state.seen.len(),
                        state.total_rows,
                        self.min_distinct_numerator,
                    ) {
                    HubExecutionMode::DirectRadix
                } else {
                    HubExecutionMode::StreamingTwoLevel
                };
                let published = self.mode_decision.set(chosen).is_ok();
                state.seen = HashSet::new();
                published
            } else {
                false
            }
        };
        if should_notify {
            self.mode_notify.notify_waiters();
        }
    }

    fn mark_worker_finished(&self) {
        if self.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            // If every worker hit EOF with zero rows, default to
            // StreamingTwoLevel so waiting consumers wake and emit empty.
            if self.mode_decision.get().is_none() {
                self.set_mode(HubExecutionMode::StreamingTwoLevel);
            }
            self.workers_done.store(true, Ordering::Release);
            self.workers_done_notify.notify_waiters();
        }
    }

    /// Pushes one flushed `(batch, mixed_hashes)` chunk into bucket `bucket_idx`,
    /// spilling directly to the bucket's reusable spill file if `reservation`
    /// cannot grow.
    ///
    /// Returns `Ok(true)` if the chunk was spilled (signaling memory pressure),
    /// `Ok(false)` if buffered in memory.
    fn push_bucket_chunk(
        &self,
        bucket_idx: usize,
        batch: RecordBatch,
        hashes: Vec<u64>,
    ) -> Result<bool> {
        let part = bucket_idx / self.sub_buckets_per_partition;
        if !self.open_partitions[part].load(Ordering::Acquire) {
            return Ok(false);
        }

        let chunk_bytes = batch
            .get_array_memory_size()
            .saturating_add(hashes.capacity().saturating_mul(size_of::<u64>()));

        let try_reserve = self.reservation.lock().try_grow(chunk_bytes);
        match try_reserve {
            Ok(()) => {
                let chunk = DirectAccountedChunk::new(
                    batch,
                    hashes,
                    chunk_bytes,
                    Arc::clone(&self.reservation),
                );
                let mut bucket = self.buckets[bucket_idx].lock();
                if !self.open_partitions[part].load(Ordering::Acquire) {
                    drop(bucket);
                    drop(chunk);
                    return Ok(false);
                }
                bucket.mem_chunks.push(chunk);
                bucket.mem_bytes = bucket.mem_bytes.saturating_add(chunk_bytes);
                Ok(false)
            }
            Err(DataFusionError::ResourcesExhausted(err)) => {
                if !self.can_spill {
                    return Err(DataFusionError::ResourcesExhausted(err));
                }
                drop(hashes);
                let mut bucket = self.buckets[bucket_idx].lock();
                if !self.open_partitions[part].load(Ordering::Acquire) {
                    return Ok(false);
                }
                bucket.append_spill_batch(&self.raw_spill_managers[part], &batch)?;
                Ok(true)
            }
            Err(err) => Err(err),
        }
    }

    /// Spills the largest in-memory bucket across all partitions, returning
    /// `Ok(true)` if memory was freed back to `self.reservation`.
    fn spill_largest_buffered_bucket(&self) -> Result<bool> {
        if !self.can_spill {
            return Ok(false);
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, bucket_mtx) in self.buckets.iter().enumerate() {
            let mem = bucket_mtx.lock().mem_bytes;
            if mem > 0 && best.is_none_or(|(_, best_mem)| mem > best_mem) {
                best = Some((idx, mem));
            }
        }
        let Some((victim_idx, _)) = best else {
            return Ok(false);
        };
        let partition = victim_idx / self.sub_buckets_per_partition;
        let sub = victim_idx % self.sub_buckets_per_partition;
        self.spill_single_bucket(partition, sub)?;
        Ok(true)
    }

    /// Spills the largest in-memory future sub-bucket of `partition` in
    /// `start_sub..self.sub_buckets_per_partition`, returning `Ok(true)` if
    /// memory was freed back to `self.reservation`.
    fn spill_largest_future_bucket(
        &self,
        partition: usize,
        start_sub: usize,
    ) -> Result<bool> {
        if !self.can_spill {
            return Ok(false);
        }
        let base = partition * self.sub_buckets_per_partition;
        let mut best_sub: Option<(usize, usize)> = None;
        for sub in start_sub..self.sub_buckets_per_partition {
            let mem = self.buckets[base + sub].lock().mem_bytes;
            if mem > 0 && best_sub.is_none_or(|(_, best)| mem > best) {
                best_sub = Some((sub, mem));
            }
        }
        let Some((victim_sub, _)) = best_sub else {
            return Ok(false);
        };
        self.spill_single_bucket(partition, victim_sub)?;
        Ok(true)
    }

    /// Spills all remaining in-memory future sub-buckets of `partition` in
    /// `start_sub..self.sub_buckets_per_partition`.
    fn spill_all_future_buckets(&self, partition: usize, start_sub: usize) -> Result<()> {
        if !self.can_spill {
            return Ok(());
        }
        for sub in start_sub..self.sub_buckets_per_partition {
            self.spill_single_bucket(partition, sub)?;
        }
        Ok(())
    }

    fn spill_single_bucket(&self, partition: usize, sub: usize) -> Result<()> {
        let idx = partition * self.sub_buckets_per_partition + sub;
        let chunks = {
            let mut bucket = self.buckets[idx].lock();
            if bucket.mem_chunks.is_empty() {
                return Ok(());
            }
            bucket.mem_bytes = 0;
            std::mem::take(&mut bucket.mem_chunks)
        };
        for mut chunk in chunks {
            let (batch, hashes) = chunk.take_batch_and_hashes();
            drop(hashes);
            let append_res = {
                let mut bucket = self.buckets[idx].lock();
                bucket.append_spill_batch(&self.raw_spill_managers[partition], &batch)
            };
            drop(batch);
            chunk.release();
            append_res?;
        }
        Ok(())
    }

    /// Marks `partition` closed and frees all buffered chunks for `partition`.
    fn drain_partition_buckets(&self, partition: usize) {
        if partition >= self.num_output_partitions {
            return;
        }
        self.open_partitions[partition].store(false, Ordering::Release);
        let base = partition * self.sub_buckets_per_partition;
        for sub in 0..self.sub_buckets_per_partition {
            let (chunks, writer) = {
                let mut bucket = self.buckets[base + sub].lock();
                let chunks = std::mem::take(&mut bucket.mem_chunks);
                let writer = bucket.spill_writer.take();
                bucket.mem_bytes = 0;
                (chunks, writer)
            };
            drop(chunks);
            drop(writer);
        }
    }

    /// Closes and drains all partitions and wakes any waiting consumers.
    fn drain_all_buckets(&self) {
        for p in 0..self.num_output_partitions {
            self.drain_partition_buckets(p);
        }
        self.mode_notify.notify_waiters();
        self.workers_done_notify.notify_waiters();
    }
}

impl Drop for DirectRadixHubState {
    fn drop(&mut self) {
        self.drain_all_buckets();
    }
}

/// Computes remixed 64-bit hashes for `batch` using [`REPARTITION_RANDOM_STATE`]
/// and [`mix_repartition_hash`] so spilled batches use the exact same hash
/// domain as in-memory chunks passed through from Partial workers.
fn compute_mixed_hashes(
    batch: &RecordBatch,
    group_col_indices: &[usize],
    hashes_buffer: &mut Vec<u64>,
) -> Result<()> {
    let num_rows = batch.num_rows();
    let group_arrays: Vec<_> = group_col_indices
        .iter()
        .map(|&idx| Arc::clone(batch.column(idx)))
        .collect();
    hashes_buffer.clear();
    hashes_buffer.resize(num_rows, 0);
    create_hashes(
        &group_arrays,
        REPARTITION_RANDOM_STATE.random_state(),
        hashes_buffer,
    )?;
    for h in hashes_buffer.iter_mut() {
        *h = mix_repartition_hash(*h);
    }
    Ok(())
}

/// Computes radix sub-bucket indices (`0..NUM_RADIX_SUB_BUCKETS`) for every
/// row of `batch` using [`REPARTITION_RANDOM_STATE`] so bucket assignment
/// matches the precomputed sub-bucket tags attached by Partial workers.
fn compute_sub_buckets(
    batch: &RecordBatch,
    group_col_indices: &[usize],
    hashes_buffer: &mut Vec<u64>,
) -> Result<Vec<u8>> {
    let num_rows = batch.num_rows();
    let group_arrays: Vec<_> = group_col_indices
        .iter()
        .map(|&idx| Arc::clone(batch.column(idx)))
        .collect();
    hashes_buffer.clear();
    hashes_buffer.resize(num_rows, 0);
    create_hashes(
        &group_arrays,
        REPARTITION_RANDOM_STATE.random_state(),
        hashes_buffer,
    )?;
    let mut sub_buckets = Vec::with_capacity(num_rows);
    for &h in hashes_buffer.iter() {
        sub_buckets.push((h >> SUB_BUCKET_SHIFT) as u8);
    }
    Ok(sub_buckets)
}

/// One radix sub-bucket buffered by [`TwoLevelFinalHashAggregateStream`] in
/// high-cardinality radix mode.
#[derive(Default)]
struct RadixSubBucket {
    /// In-memory batches paired with their accounted byte size.
    mem_batches: Vec<(RecordBatch, usize)>,
    /// Exact sum of accounted byte sizes across `mem_batches`.
    mem_bytes: usize,
    /// Single reusable in-progress spill file created lazily on first eviction
    /// and finalized once before reading at EOF, bounding open spill files to
    /// at most one per sub-bucket regardless of eviction count.
    spill_writer: Option<InProgressSpillFile>,
}

impl RadixSubBucket {
    fn is_empty(&self) -> bool {
        self.mem_batches.is_empty() && self.spill_writer.is_none()
    }

    /// Appends `batch` to this sub-bucket's single reusable spill file,
    /// creating it lazily on first spill.
    fn append_spill_batch(
        &mut self,
        spill_manager: &SpillManager,
        batch: &RecordBatch,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.spill_writer.is_none() {
            self.spill_writer =
                Some(spill_manager.create_in_progress_file("TwoLevelRadixSubBucket")?);
        }
        self.spill_writer
            .as_mut()
            .expect("spill_writer initialized above")
            .append_batch(batch)?;
        Ok(())
    }
}

/// Per-partition radix buffering state active after a Final partition promotes
/// past `radix_promotion_threshold`.
struct RadixPartitionState {
    staging_batches: Vec<RecordBatch>,
    staging_sub_buckets: Vec<Vec<u8>>,
    staging_rows: usize,
    staging_bytes: usize,
    buckets: Vec<RadixSubBucket>,
    total_bucket_bytes: usize,
    hashes_buffer: Vec<u64>,
}

impl RadixPartitionState {
    fn new() -> Self {
        let mut buckets = Vec::with_capacity(NUM_RADIX_SUB_BUCKETS);
        for _ in 0..NUM_RADIX_SUB_BUCKETS {
            buckets.push(RadixSubBucket::default());
        }
        Self {
            staging_batches: Vec::new(),
            staging_sub_buckets: Vec::new(),
            staging_rows: 0,
            staging_bytes: 0,
            buckets,
            total_bucket_bytes: 0,
            hashes_buffer: Vec::new(),
        }
    }

    /// Returns the total accounted memory held by staging buffers, buffered
    /// sub-buckets, hash scratch, and persistent container capacities.
    #[inline]
    fn reserved_bytes(&self) -> usize {
        let bucket_vec_bytes: usize = self
            .buckets
            .iter()
            .map(|b| {
                b.mem_batches
                    .capacity()
                    .saturating_mul(size_of::<(RecordBatch, usize)>())
            })
            .sum();
        self.staging_bytes
            .saturating_add(self.total_bucket_bytes)
            .saturating_add(
                self.hashes_buffer
                    .capacity()
                    .saturating_mul(size_of::<u64>()),
            )
            .saturating_add(
                self.staging_batches
                    .capacity()
                    .saturating_mul(size_of::<RecordBatch>()),
            )
            .saturating_add(
                self.staging_sub_buckets
                    .capacity()
                    .saturating_mul(size_of::<Vec<u8>>()),
            )
            .saturating_add(
                self.buckets
                    .capacity()
                    .saturating_mul(size_of::<RadixSubBucket>()),
            )
            .saturating_add(bucket_vec_bytes)
    }

    /// Releases ingestion-only scratch buffers (`hashes_buffer` and staging
    /// containers) once input ingestion reaches EOF.
    fn release_ingestion_scratch(&mut self) {
        self.hashes_buffer = Vec::new();
        self.staging_batches = Vec::new();
        self.staging_sub_buckets = Vec::new();
        self.staging_rows = 0;
        self.staging_bytes = 0;
    }

    /// Spills all in-memory batches of `bucket_idx` into its reusable spill
    /// file and releases both batch memory and container capacity.
    fn spill_bucket_mem_batches(
        &mut self,
        spill_manager: &SpillManager,
        bucket_idx: usize,
    ) -> Result<()> {
        let bucket = &mut self.buckets[bucket_idx];
        let mem_batches = std::mem::take(&mut bucket.mem_batches);
        let freed = bucket.mem_bytes;
        bucket.mem_bytes = 0;
        self.total_bucket_bytes = self.total_bucket_bytes.saturating_sub(freed);

        for (batch, _) in mem_batches {
            bucket.append_spill_batch(spill_manager, &batch)?;
        }
        Ok(())
    }
}

/// RAII wrapper holding a routed [`RecordBatch`] and its precomputed radix
/// sub-bucket tags whose memory is accounted in the hub's per-partition queue
/// [`MemoryReservation`].
///
/// Dropping this wrapper (whether on normal dequeue, channel close, error, or
/// cancellation) always releases its reserved bytes back to the pool.
struct AccountedChunk {
    batch: Option<RecordBatch>,
    hashes: Vec<u64>,
    sub_buckets: Vec<u8>,
    reserved_bytes: usize,
    reservation: Arc<Mutex<MemoryReservation>>,
}

impl AccountedChunk {
    fn new(
        batch: RecordBatch,
        hashes: Vec<u64>,
        sub_buckets: Vec<u8>,
        reserved_bytes: usize,
        reservation: Arc<Mutex<MemoryReservation>>,
    ) -> Self {
        Self {
            batch: Some(batch),
            hashes,
            sub_buckets,
            reserved_bytes,
            reservation,
        }
    }

    fn take_batch_and_hashes(&mut self) -> (RecordBatch, Vec<u64>) {
        let batch = self
            .batch
            .take()
            .expect("AccountedChunk inner batch already taken");
        let hashes = std::mem::take(&mut self.hashes);
        (batch, hashes)
    }

    fn take_batch_and_sub_buckets(&mut self) -> (RecordBatch, Vec<u8>) {
        let batch = self
            .batch
            .take()
            .expect("AccountedChunk inner batch already taken");
        let sub_buckets = std::mem::take(&mut self.sub_buckets);
        self.hashes = Vec::new();
        (batch, sub_buckets)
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
    /// Number of currently live [`TwoLevelFinalHashAggregateStream`] consumers
    /// holding a receiver from this hub.
    active_consumers: AtomicUsize,
    /// Records whether any consumer dropped before normal completion so the
    /// last active consumer cleans up the hub even if other partitions were
    /// never claimed.
    early_drop_seen: AtomicBool,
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
    /// Present when the plan is eligible for the adaptive Direct 256-Bucket
    /// Radix Engine (`StreamingTwoLevel` for low-cardinality, `DirectRadix`
    /// for high-cardinality).
    direct_state: Option<Arc<DirectRadixHubState>>,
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

        let use_direct_radix =
            can_use_direct_radix_engine(final_agg, partial_agg, num_output_partitions);
        let direct_state = use_direct_radix.then(|| {
            Arc::new(DirectRadixHubState::new(
                final_agg,
                partial_agg,
                num_input_partitions,
                num_output_partitions,
                Arc::clone(&queue_reservation),
                context,
            ))
        });

        let cancelled = Arc::new(AtomicBool::new(false));
        let fatal_error = Arc::new(Mutex::new(None));
        let hub = Arc::new(Self {
            receivers: Mutex::new(receivers),
            claimed_count: Mutex::new(0),
            active_consumers: AtomicUsize::new(0),
            early_drop_seen: AtomicBool::new(false),
            num_output_partitions,
            cancelled: Arc::clone(&cancelled),
            fatal_error: Arc::clone(&fatal_error),
            workers: Mutex::new(Vec::with_capacity(num_input_partitions)),
            spill_managers: spill_managers.clone(),
            direct_state: direct_state.clone(),
        });

        let worker_spill_managers = Arc::new(spill_managers);
        let group_col_indices = Arc::new(group_col_indices);
        let mut workers = Vec::with_capacity(num_input_partitions);

        if let Some(ds) = direct_state {
            // Open all raw input streams synchronously so setup errors
            // propagate immediately from `AggregateExec::execute`.
            let mut raw_streams = Vec::with_capacity(num_input_partitions);
            for input_partition in 0..num_input_partitions {
                let stream = partial_agg
                    .input
                    .execute(input_partition, Arc::clone(context))?;
                raw_streams.push((input_partition, stream));
            }

            let partial_agg_shared = Arc::new(partial_agg.clone());
            for (input_partition, raw_stream) in raw_streams {
                let worker_senders = senders.clone();
                let worker_queue_reservation = Arc::clone(&queue_reservation);
                let worker_spill_mgrs = Arc::clone(&worker_spill_managers);
                let worker_group_cols = Arc::clone(&group_col_indices);
                let worker_cancelled = Arc::clone(&cancelled);
                let worker_fatal_error = Arc::clone(&fatal_error);
                let worker_ds = Arc::clone(&ds);
                let worker_partial_agg = Arc::clone(&partial_agg_shared);
                let worker_ctx = Arc::clone(context);
                let weak_hub = Arc::downgrade(&hub);
                workers.push(SpawnedTask::spawn(async move {
                    run_adaptive_worker(
                        input_partition,
                        raw_stream,
                        worker_partial_agg,
                        worker_ctx,
                        worker_ds,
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
        } else {
            // Construct all Partial streams synchronously so setup errors
            // propagate immediately from `AggregateExec::execute`.
            let mut partial_streams = Vec::with_capacity(num_input_partitions);
            for input_partition in 0..num_input_partitions {
                let stream = PartialHashAggregateStream::new(
                    partial_agg,
                    context,
                    input_partition,
                )?
                .into_stream();
                partial_streams.push(stream);
            }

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

        if let Some(ds) = &self.direct_state {
            ds.drain_all_buckets();
        }
    }

    /// Detaches this hub from `plan_hub_slot` (if it is still installed there)
    /// and cancels all workers and unclaimed receivers.
    fn cancel_and_detach(self: &Arc<Self>, plan_hub_slot: &Mutex<Option<Arc<Self>>>) {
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
        self.active_consumers.fetch_add(1, Ordering::AcqRel);
        Ok((rx, all_claimed))
    }
}

/// Drop guard supervising an adaptive worker task.
///
/// Always decrements `direct_state.remaining_workers` on exit (waking Phase 2
/// consumers once all workers finish), and on unexpected panic records a fatal
/// error and cancels the hub so panics can never appear as a clean EOF.
struct AdaptiveWorkerGuard {
    completed_normally: bool,
    probe_finished: bool,
    cancelled: Arc<AtomicBool>,
    fatal_error: Arc<Mutex<Option<DataFusionError>>>,
    hub: Weak<TwoLevelMergeHub>,
    direct_state: Arc<DirectRadixHubState>,
}

impl Drop for AdaptiveWorkerGuard {
    fn drop(&mut self) {
        if !self.completed_normally && !self.cancelled.load(Ordering::Acquire) {
            record_fatal_error(
                &self.fatal_error,
                &internal_datafusion_err!(
                    "Adaptive direct radix aggregate worker panicked unexpectedly"
                ),
            );
            if let Some(hub) = self.hub.upgrade() {
                hub.cancel();
            }
        }
        if !self.probe_finished {
            self.direct_state.mark_probe_finished();
        }
        self.direct_state.mark_worker_finished();
    }
}

/// Probes the first [`CARDINALITY_SAMPLE_ROWS`] rows of `raw_stream` to decide
/// between low-cardinality `StreamingTwoLevel` (existing Partial -> Final
/// streaming path) and high-cardinality `DirectRadix` (1-pass typed 256-bucket
/// scatter + `SingleMarker` L2/L3-resident aggregation).
#[expect(clippy::too_many_arguments)]
async fn run_adaptive_worker(
    input_partition: usize,
    mut raw_stream: SendableRecordBatchStream,
    partial_agg: Arc<AggregateExec>,
    context: Arc<TaskContext>,
    direct_state: Arc<DirectRadixHubState>,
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
    let mut guard = AdaptiveWorkerGuard {
        completed_normally: false,
        probe_finished: false,
        cancelled: Arc::clone(&cancelled),
        fatal_error: Arc::clone(&fatal_error),
        hub: Weak::clone(&weak_hub),
        direct_state: Arc::clone(&direct_state),
    };

    let fail_and_cancel = |g: &mut AdaptiveWorkerGuard, err: &DataFusionError| {
        record_fatal_error(&g.fatal_error, err);
        g.completed_normally = true;
        if let Some(hub) = g.hub.upgrade() {
            hub.cancel();
        }
    };

    let raw_schema = raw_stream.schema();
    let per_worker_target = direct_state.probe_rows_per_worker;
    let mut initial_batches: Vec<AccountedProbeBatch> = Vec::new();
    let mut overflow_batch: Option<RecordBatch> = None;
    let mut sampled_rows: usize = 0;

    // Pull initial batches until either sibling workers have already decided
    // the mode, this worker has collected >= `per_worker_target` rows, or EOF.
    while direct_state.mode_decision.get().is_none() && sampled_rows < per_worker_target
    {
        if cancelled.load(Ordering::Acquire) {
            guard.completed_normally = true;
            return;
        }
        match raw_stream.next().await {
            Some(Ok(batch)) => {
                if batch.num_rows() == 0 {
                    continue;
                }
                let batch_bytes = batch.get_array_memory_size();
                let try_reserve = direct_state.reservation.lock().try_grow(batch_bytes);
                match try_reserve {
                    Ok(()) => {
                        sampled_rows = sampled_rows.saturating_add(batch.num_rows());
                        initial_batches.push(AccountedProbeBatch::new(
                            batch,
                            batch_bytes,
                            Arc::clone(&direct_state.reservation),
                        ));
                    }
                    Err(DataFusionError::ResourcesExhausted(err)) => {
                        if !can_spill {
                            fail_and_cancel(
                                &mut guard,
                                &DataFusionError::ResourcesExhausted(err),
                            );
                            return;
                        }
                        overflow_batch = Some(batch);
                        // Stop buffering probe batches under a tight spillable
                        // pool; contribute what we have so far (including this
                        // in-flight batch) without retaining more memory.
                        break;
                    }
                    Err(err) => {
                        fail_and_cancel(&mut guard, &err);
                        return;
                    }
                }
            }
            Some(Err(err)) => {
                fail_and_cancel(&mut guard, &err);
                return;
            }
            None => break,
        }
    }

    if direct_state.mode_decision.get().is_none() {
        let total_probed_rows = sampled_rows
            .saturating_add(overflow_batch.as_ref().map_or(0, RecordBatch::num_rows));
        let target_rows = total_probed_rows.min(per_worker_target);
        let mut sample_hashes: Vec<u64> = Vec::with_capacity(target_rows);
        let mut hashes_buf: Vec<u64> = Vec::new();
        let mut counted: usize = 0;
        for batch in initial_batches
            .iter()
            .map(AccountedProbeBatch::batch)
            .chain(overflow_batch.iter())
        {
            if counted >= target_rows {
                break;
            }
            let take_rows = batch.num_rows().min(target_rows - counted);
            let slice = if take_rows < batch.num_rows() {
                batch.slice(0, take_rows)
            } else {
                batch.clone()
            };
            let group_arrays = match evaluate_group_by(partial_agg.group_by(), &slice) {
                Ok(mut sets) => match sets.pop() {
                    Some(arrs) => arrs,
                    None => {
                        fail_and_cancel(
                            &mut guard,
                            &internal_datafusion_err!(
                                "DirectRadix cardinality probe expected single grouping set"
                            ),
                        );
                        return;
                    }
                },
                Err(err) => {
                    fail_and_cancel(&mut guard, &err);
                    return;
                }
            };
            hashes_buf.clear();
            hashes_buf.resize(take_rows, 0);
            // Cardinality probing only counts distinct keys in a process-local
            // `HashSet<u64>` and never routes rows to output partitions, so it
            // can safely use hardware-accelerated local hashing.
            if let Err(err) = create_local_hashes(
                &group_arrays,
                REPARTITION_RANDOM_STATE.random_state(),
                &mut hashes_buf,
            ) {
                fail_and_cancel(&mut guard, &err);
                return;
            }
            sample_hashes.extend_from_slice(&hashes_buf);
            counted += take_rows;
        }
        guard.probe_finished = true;
        direct_state.record_probe_sample(
            &sample_hashes,
            counted,
            overflow_batch.is_some(),
        );
    } else {
        guard.probe_finished = true;
        direct_state.mark_probe_finished();
    }

    let Some(mode) = direct_state.wait_for_mode(&cancelled).await else {
        guard.completed_normally = true;
        return;
    };

    match mode {
        HubExecutionMode::StreamingTwoLevel => {
            // Re-prepend any probed batches to `raw_stream` and run the exact
            // existing Partial -> TwoLevelMergeHub streaming worker path. Each
            // `AccountedProbeBatch` releases its reservation as it is pulled.
            let chained = futures::stream::iter(
                initial_batches
                    .into_iter()
                    .map(|pb| Ok(pb.take_batch()))
                    .chain(overflow_batch.into_iter().map(Ok)),
            )
            .chain(raw_stream);
            let chained_stream: SendableRecordBatchStream =
                Box::pin(RecordBatchStreamAdapter::new(raw_schema, chained));
            let partial_stream = match PartialHashAggregateStream::new_with_input(
                &partial_agg,
                chained_stream,
                &context,
                input_partition,
            ) {
                Ok(s) => s.into_stream(),
                Err(err) => {
                    fail_and_cancel(&mut guard, &err);
                    return;
                }
            };
            // Delegate completion/panic tracking cleanly to `run_partial_worker`.
            guard.completed_normally = true;
            run_partial_worker(
                partial_stream,
                group_col_indices,
                num_output_partitions,
                senders,
                queue_reservation,
                spill_managers,
                can_spill,
                cancelled,
                fatal_error,
                weak_hub,
            )
            .await;
        }
        HubExecutionMode::DirectRadix => {
            // Drop unused streaming channels immediately.
            drop(senders);
            let num_total_buckets =
                num_output_partitions * direct_state.sub_buckets_per_partition;
            let mut scatter =
                match DirectRadixScatterTable::try_new(raw_schema, num_total_buckets) {
                    Ok(s) => s,
                    Err(err) => {
                        fail_and_cancel(&mut guard, &err);
                        return;
                    }
                };
            let mut worker_res =
                WorkerReservationGuard::new(Arc::clone(&direct_state.reservation));
            let mut hashes_buf: Vec<u64> = Vec::new();
            let mut mixed_hashes_buf: Vec<u64> = Vec::new();
            let mut bucket_ids_buf: Vec<u32> = Vec::new();
            let mut max_staging_bytes = DIRECT_WORKER_MAX_STAGING_BYTES;
            let mut max_slice_rows = DIRECT_SCATTER_SLICE_ROWS;

            for pb in initial_batches {
                if cancelled.load(Ordering::Acquire) {
                    guard.completed_normally = true;
                    return;
                }
                let batch = pb.take_batch();
                if let Err(err) = scatter_raw_batch_and_flush(
                    &batch,
                    partial_agg.group_by(),
                    &direct_state,
                    &mut scatter,
                    &mut worker_res,
                    &mut hashes_buf,
                    &mut mixed_hashes_buf,
                    &mut bucket_ids_buf,
                    &mut max_staging_bytes,
                    &mut max_slice_rows,
                ) {
                    fail_and_cancel(&mut guard, &err);
                    return;
                }
            }

            if let Some(batch) = overflow_batch {
                if cancelled.load(Ordering::Acquire) {
                    guard.completed_normally = true;
                    return;
                }
                if let Err(err) = scatter_raw_batch_and_flush(
                    &batch,
                    partial_agg.group_by(),
                    &direct_state,
                    &mut scatter,
                    &mut worker_res,
                    &mut hashes_buf,
                    &mut mixed_hashes_buf,
                    &mut bucket_ids_buf,
                    &mut max_staging_bytes,
                    &mut max_slice_rows,
                ) {
                    fail_and_cancel(&mut guard, &err);
                    return;
                }
            }

            while let Some(item) = raw_stream.next().await {
                if cancelled.load(Ordering::Acquire) {
                    guard.completed_normally = true;
                    return;
                }
                let batch = match item {
                    Ok(b) => b,
                    Err(err) => {
                        fail_and_cancel(&mut guard, &err);
                        return;
                    }
                };
                if batch.num_rows() == 0 {
                    continue;
                }
                if let Err(err) = scatter_raw_batch_and_flush(
                    &batch,
                    partial_agg.group_by(),
                    &direct_state,
                    &mut scatter,
                    &mut worker_res,
                    &mut hashes_buf,
                    &mut mixed_hashes_buf,
                    &mut bucket_ids_buf,
                    &mut max_staging_bytes,
                    &mut max_slice_rows,
                ) {
                    fail_and_cancel(&mut guard, &err);
                    return;
                }
            }

            // Flush all remaining staged buckets to shared hub buckets.
            for b in 0..scatter.num_buckets() {
                if cancelled.load(Ordering::Acquire) {
                    guard.completed_normally = true;
                    return;
                }
                match scatter.take_bucket(b) {
                    Ok(Some((batch, hashes))) => {
                        let remaining = scatter.estimated_bytes().saturating_add(
                            scratch_buffer_bytes(
                                &hashes_buf,
                                &mixed_hashes_buf,
                                &bucket_ids_buf,
                            ),
                        );
                        worker_res.shrink_to(remaining);
                        if let Err(err) = direct_state.push_bucket_chunk(b, batch, hashes)
                        {
                            fail_and_cancel(&mut guard, &err);
                            return;
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        fail_and_cancel(&mut guard, &err);
                        return;
                    }
                }
            }
            worker_res.free();

            guard.completed_normally = true;
        }
    }
}

/// Computes total allocated capacity in bytes across the worker's reusable
/// per-slice hash and bucket-index scratch vectors.
#[inline]
fn scratch_buffer_bytes(
    hashes_buf: &Vec<u64>,
    mixed_hashes_buf: &Vec<u64>,
    bucket_ids_buf: &Vec<u32>,
) -> usize {
    hashes_buf
        .capacity()
        .saturating_mul(size_of::<u64>())
        .saturating_add(mixed_hashes_buf.capacity().saturating_mul(size_of::<u64>()))
        .saturating_add(bucket_ids_buf.capacity().saturating_mul(size_of::<u32>()))
}

/// Evaluates group keys on one raw `batch`, computes 64-bit hashes once,
/// scatters into per-worker typed staging buckets, and flushes any bucket that
/// reaches [`DIRECT_BUCKET_FLUSH_ROWS`] or [`DIRECT_BUCKET_FLUSH_BYTES`] (or
/// largest buckets if total staging exceeds `max_staging_bytes`).
#[expect(clippy::too_many_arguments)]
fn scatter_raw_batch_and_flush(
    batch: &RecordBatch,
    group_by: &PhysicalGroupBy,
    direct_state: &DirectRadixHubState,
    scatter: &mut DirectRadixScatterTable,
    worker_res: &mut WorkerReservationGuard,
    hashes_buf: &mut Vec<u64>,
    mixed_hashes_buf: &mut Vec<u64>,
    bucket_ids_buf: &mut Vec<u32>,
    max_staging_bytes: &mut usize,
    max_slice_rows: &mut usize,
) -> Result<()> {
    let total_rows = batch.num_rows();
    if total_rows == 0 {
        return Ok(());
    }

    let num_parts = direct_state.num_output_partitions;
    let sub_per_part = direct_state.sub_buckets_per_partition;
    let sub_shift = if sub_per_part > 1 {
        64 - sub_per_part.trailing_zeros()
    } else {
        0
    };
    let sub_mask = (sub_per_part - 1) as u64;
    let is_pow2 = num_parts.is_power_of_two();
    let part_mask = (num_parts - 1) as u64;
    let num_parts_u64 = num_parts as u64;

    // Estimate average bytes per row so wide variable-length batches (e.g.,
    // 64 KiB strings) are scattered in byte-bounded slices and flushed/spilled
    // incrementally without spiking above `max_staging_bytes` or the memory pool.
    let avg_row_bytes = batch.get_array_memory_size().div_ceil(total_rows).max(1);

    let mut offset = 0;
    while offset < total_rows {
        let slice_byte_budget = (*max_staging_bytes / 4).clamp(64 * 1024, 4 * 1024 * 1024);
        let byte_capped_rows = (slice_byte_budget / avg_row_bytes).max(1);
        let slice_len = (*max_slice_rows)
            .max(1)
            .min(byte_capped_rows)
            .min(total_rows - offset);
        let slice = if offset == 0 && slice_len == total_rows {
            batch.clone()
        } else {
            batch.slice(offset, slice_len)
        };
        offset += slice_len;

        // Snapshot open partition flags once per slice to avoid atomic loads in
        // the inner row loop.
        let open_flags: Vec<bool> = direct_state
            .open_partitions
            .iter()
            .map(|f| f.load(Ordering::Relaxed))
            .collect();
        if open_flags.iter().all(|&open| !open) {
            return Ok(());
        }

        let mut group_sets = evaluate_group_by(group_by, &slice)?;
        let group_arrays = group_sets.pop().ok_or_else(|| {
            internal_datafusion_err!("DirectRadix expected single grouping set")
        })?;

        hashes_buf.clear();
        hashes_buf.resize(slice_len, 0);
        create_hashes(
            &group_arrays,
            REPARTITION_RANDOM_STATE.random_state(),
            hashes_buf,
        )?;

        bucket_ids_buf.clear();
        bucket_ids_buf.try_reserve(slice_len).map_err(|err| {
            DataFusionError::ResourcesExhausted(format!(
                "Failed to allocate direct radix bucket index buffer: {err}"
            ))
        })?;
        mixed_hashes_buf.clear();
        mixed_hashes_buf.try_reserve(slice_len).map_err(|err| {
            DataFusionError::ResourcesExhausted(format!(
                "Failed to allocate direct radix mixed hash buffer: {err}"
            ))
        })?;

        if is_pow2 {
            for &h in hashes_buf.iter() {
                let part = (h & part_mask) as usize;
                if open_flags[part] {
                    let sub = ((h >> sub_shift) & sub_mask) as usize;
                    bucket_ids_buf.push((part * sub_per_part + sub) as u32);
                    mixed_hashes_buf.push(mix_repartition_hash(h));
                } else {
                    bucket_ids_buf.push(SKIP_BUCKET);
                    mixed_hashes_buf.push(0);
                }
            }
        } else {
            for &h in hashes_buf.iter() {
                let part = (h % num_parts_u64) as usize;
                if open_flags[part] {
                    let sub = ((h >> sub_shift) & sub_mask) as usize;
                    bucket_ids_buf.push((part * sub_per_part + sub) as u32);
                    mixed_hashes_buf.push(mix_repartition_hash(h));
                } else {
                    bucket_ids_buf.push(SKIP_BUCKET);
                    mixed_hashes_buf.push(0);
                }
            }
        }

        scatter.scatter_batch(&slice, bucket_ids_buf, mixed_hashes_buf)?;

        // Flush any bucket that crossed row or byte thresholds.
        let mut saw_spill = false;
        for b in 0..scatter.num_buckets() {
            if (scatter.bucket_len(b) >= DIRECT_BUCKET_FLUSH_ROWS
                || scatter.bucket_bytes(b) >= DIRECT_BUCKET_FLUSH_BYTES)
                && let Some((flushed_batch, flushed_hashes)) = scatter.take_bucket(b)?
            {
                let remaining =
                    scatter
                        .estimated_bytes()
                        .saturating_add(scratch_buffer_bytes(
                            hashes_buf,
                            mixed_hashes_buf,
                            bucket_ids_buf,
                        ));
                worker_res.shrink_to(remaining);
                if direct_state.push_bucket_chunk(b, flushed_batch, flushed_hashes)? {
                    saw_spill = true;
                }
            }
        }

        if saw_spill {
            // Under tight memory pools, shrink worker staging target and slice
            // width so buckets flush promptly instead of accumulating large
            // thread-local scratch.
            *max_staging_bytes = (*max_staging_bytes / 2).max(64 * 1024);
            *max_slice_rows = (*max_slice_rows / 2).max(1_024);
        }

        // Account worker scatter table + scratch capacity under the shared
        // memory reservation, flushing staged buckets or spilling buffered hub
        // buckets if the pool is tight.
        let mut needed = scatter
            .estimated_bytes()
            .saturating_add(scratch_buffer_bytes(
                hashes_buf,
                mixed_hashes_buf,
                bucket_ids_buf,
            ));
        while let Err(DataFusionError::ResourcesExhausted(err)) =
            worker_res.try_resize(needed)
        {
            if !direct_state.can_spill {
                return Err(DataFusionError::ResourcesExhausted(err));
            }
            *max_staging_bytes = (*max_staging_bytes / 2).max(64 * 1024);
            *max_slice_rows = (*max_slice_rows / 2).max(1_024);
            if let Some(b) = (0..scatter.num_buckets())
                .filter(|&b| scatter.bucket_len(b) > 0)
                .max_by_key(|&b| scatter.bucket_bytes(b))
                && let Some((flushed_batch, flushed_hashes)) = scatter.take_bucket(b)?
            {
                needed = scatter
                    .estimated_bytes()
                    .saturating_add(scratch_buffer_bytes(
                        hashes_buf,
                        mixed_hashes_buf,
                        bucket_ids_buf,
                    ));
                worker_res.shrink_to(needed);
                direct_state.push_bucket_chunk(b, flushed_batch, flushed_hashes)?;
                continue;
            }
            if direct_state.spill_largest_buffered_bucket()? {
                continue;
            }
            hashes_buf.clear();
            hashes_buf.shrink_to_fit();
            mixed_hashes_buf.clear();
            mixed_hashes_buf.shrink_to_fit();
            bucket_ids_buf.clear();
            bucket_ids_buf.shrink_to_fit();
            needed = scatter.estimated_bytes();
            worker_res.try_resize(needed)?;
            break;
        }

        // If total worker staging exceeds the cap, flush largest non-empty buckets.
        if scatter.estimated_bytes() >= *max_staging_bytes {
            let target = *max_staging_bytes / 2;
            while scatter.estimated_bytes() > target {
                let largest = (0..scatter.num_buckets())
                    .filter(|&b| scatter.bucket_len(b) > 0)
                    .max_by_key(|&b| scatter.bucket_bytes(b));
                let Some(b) = largest else {
                    break;
                };
                if let Some((flushed_batch, flushed_hashes)) = scatter.take_bucket(b)? {
                    let remaining =
                        scatter
                            .estimated_bytes()
                            .saturating_add(scratch_buffer_bytes(
                                hashes_buf,
                                mixed_hashes_buf,
                                bucket_ids_buf,
                            ));
                    worker_res.shrink_to(remaining);
                    direct_state.push_bucket_chunk(b, flushed_batch, flushed_hashes)?;
                }
            }
        }
    }

    Ok(())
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

    let track_sub_buckets = is_fixed_width_schema(&stream.schema());
    let is_pow2 = num_output_partitions.is_power_of_two();
    let part_mask = (num_output_partitions - 1) as u64;
    let num_parts_u64 = num_output_partitions as u64;
    let mut hashes_buffer: Vec<u64> = Vec::new();
    let mut part_indices: Vec<Vec<u32>> = vec![Vec::new(); num_output_partitions];
    let mut part_hashes: Vec<Vec<u64>> = vec![Vec::new(); num_output_partitions];
    let mut part_sub_buckets: Vec<Vec<u8>> = if track_sub_buckets {
        vec![Vec::new(); num_output_partitions]
    } else {
        Vec::new()
    };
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
        for hash_vec in &mut part_hashes {
            hash_vec.clear();
            if hash_vec.capacity() < est_per_part
                && let Err(err) = hash_vec.try_reserve(est_per_part)
            {
                fail_and_cancel(
                    &mut completion_guard,
                    &DataFusionError::ResourcesExhausted(format!(
                        "Failed to allocate partition hash buffer: {err}"
                    )),
                );
                return;
            }
        }
        if track_sub_buckets {
            for sub_vec in &mut part_sub_buckets {
                sub_vec.clear();
                if sub_vec.capacity() < est_per_part
                    && let Err(err) = sub_vec.try_reserve(est_per_part)
                {
                    fail_and_cancel(
                        &mut completion_guard,
                        &DataFusionError::ResourcesExhausted(format!(
                            "Failed to allocate partition sub-bucket buffer: {err}"
                        )),
                    );
                    return;
                }
            }
        }

        if track_sub_buckets {
            if is_pow2 {
                for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                    let part = (hash & part_mask) as usize;
                    part_indices[part].push(row_idx as u32);
                    part_hashes[part].push(mix_repartition_hash(hash));
                    part_sub_buckets[part].push((hash >> SUB_BUCKET_SHIFT) as u8);
                }
            } else {
                for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                    let part = (hash % num_parts_u64) as usize;
                    part_indices[part].push(row_idx as u32);
                    part_hashes[part].push(mix_repartition_hash(hash));
                    part_sub_buckets[part].push((hash >> SUB_BUCKET_SHIFT) as u8);
                }
            }
        } else if is_pow2 {
            for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                let part = (hash & part_mask) as usize;
                part_indices[part].push(row_idx as u32);
                part_hashes[part].push(mix_repartition_hash(hash));
            }
        } else {
            for (row_idx, &hash) in hashes_buffer.iter().enumerate() {
                let part = (hash % num_parts_u64) as usize;
                part_indices[part].push(row_idx as u32);
                part_hashes[part].push(mix_repartition_hash(hash));
            }
        }

        for p in 0..num_output_partitions {
            if part_indices[p].is_empty() || !open_partitions[p] {
                continue;
            }

            let hashes = std::mem::take(&mut part_hashes[p]);
            let sub_buckets = if track_sub_buckets {
                std::mem::take(&mut part_sub_buckets[p])
            } else {
                Vec::new()
            };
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

            let chunk_bytes = sub_batch
                .get_array_memory_size()
                .saturating_add(hashes.capacity().saturating_mul(size_of::<u64>()))
                .saturating_add(sub_buckets.capacity());

            // Acquire reservation outside any await point.
            let try_reserve = queue_reservation.lock().try_grow(chunk_bytes);
            let chunk = match try_reserve {
                Ok(()) => QueuedChunk::Memory(AccountedChunk::new(
                    sub_batch,
                    hashes,
                    sub_buckets,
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
/// Dropping one consumer early (for example when a partitioned `HashJoinExec`
/// short-circuits an empty build partition) closes only that partition's
/// receiver so sibling partitions continue receiving every row from Partial
/// workers. Once the last active consumer drops after any early drop, this
/// guard detaches and cancels the shared [`TwoLevelMergeHub`] so workers stop
/// and all unclaimed receivers, input streams, and reservations are released.
struct ConsumerCancelGuard {
    hub: Arc<TwoLevelMergeHub>,
    plan_hub_slot: Arc<Mutex<Option<Arc<TwoLevelMergeHub>>>>,
    partition: usize,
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
            self.hub.early_drop_seen.store(true, Ordering::Release);
            if let Some(ds) = &self.hub.direct_state {
                ds.drain_partition_buckets(self.partition);
            }
        }
        if self.hub.active_consumers.fetch_sub(1, Ordering::AcqRel) == 1
            && self.hub.early_drop_seen.load(Ordering::Acquire)
        {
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
    group_col_indices: Vec<usize>,
    radix_promotion_threshold: usize,
    allow_variable_width_radix: bool,
    final_agg: AggregateExec,
    context: Arc<TaskContext>,
    partition: usize,
    batch_size: usize,
    baseline_metrics: BaselineMetrics,
    spill_metrics: SpillMetrics,
    hub_spill_manager: SpillManager,
    /// Lazily registered on first use (when streaming merge starts or after
    /// Direct Radix Phase 1 finishes) so sleeping Phase 2 consumers never
    /// dilute `FairSpillPool`'s per-consumer share during Phase 1 scatter.
    reservation: Option<MemoryReservation>,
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
                    group_col_indices.clone(),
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
        let cancel_guard = ConsumerCancelGuard {
            hub,
            plan_hub_slot: Arc::clone(&final_agg.two_level_hub),
            partition,
            completed: false,
        };

        Ok(Self {
            schema,
            input_schema,
            group_col_indices,
            radix_promotion_threshold: DEFAULT_RADIX_PROMOTION_THRESHOLD,
            allow_variable_width_radix: false,
            final_agg: final_agg.clone(),
            context: Arc::clone(context),
            partition,
            batch_size,
            baseline_metrics,
            spill_metrics,
            hub_spill_manager,
            reservation: None,
            can_spill,
            rx,
            fatal_error,
            cancel_guard,
        })
    }

    /// Lazily registers this stream's [`MemoryReservation`] on first use.
    fn reservation_mut(&mut self) -> &mut MemoryReservation {
        self.reservation.get_or_insert_with(|| {
            MemoryConsumer::new(format!(
                "TwoLevelFinalHashAggregateStream[{}]",
                self.partition
            ))
            .with_can_spill(self.can_spill)
            .register(self.context.memory_pool())
        })
    }

    /// Frees and unregisters this stream's [`MemoryReservation`] if registered.
    fn free_reservation(&mut self) {
        if let Some(res) = self.reservation.take() {
            res.free();
        }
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

    /// Overrides the per-partition group threshold for radix sub-bucket
    /// promotion (unit tests only), also enabling variable-width radix testing.
    #[cfg(test)]
    fn with_radix_promotion_threshold(mut self, threshold: usize) -> Self {
        self.radix_promotion_threshold = threshold;
        self.allow_variable_width_radix = true;
        self
    }

    /// Returns whether this partition is eligible for radix sub-bucket
    /// promotion: all columns must be fixed-width (unless explicitly enabled
    /// in unit tests) and `group_col_indices` must form a permutation of
    /// `0..num_groups` so extracted `take_state_batch()` columns normalize
    /// back into `self.input_schema` layout.
    fn can_promote_to_radix(&self) -> bool {
        if !self.allow_variable_width_radix && !is_fixed_width_schema(&self.input_schema)
        {
            return false;
        }
        let num_groups = self.group_col_indices.len();
        if self.input_schema.fields().len() < num_groups {
            return false;
        }
        let mut seen = vec![false; num_groups];
        for &idx in &self.group_col_indices {
            if idx >= num_groups || seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        true
    }

    /// Remaps an extracted `take_state_batch()` (whose leading `0..num_groups`
    /// columns are in Final group-by order) back to `self.input_schema` column
    /// order so radix hashing, batch concatenation, and subsequent
    /// `AggregateHashTable::aggregate_batch` evaluation see the exact same
    /// column layout as incoming Partial batches.
    fn normalize_state_batch_to_input(
        &self,
        state_batch: RecordBatch,
    ) -> Result<RecordBatch> {
        let num_groups = self.group_col_indices.len();
        let total_cols = self.input_schema.fields().len();
        if state_batch.num_columns() != total_cols {
            return Err(internal_datafusion_err!(
                "Promoted state batch has {} columns, expected {}",
                state_batch.num_columns(),
                total_cols
            ));
        }

        let is_identity = self
            .group_col_indices
            .iter()
            .enumerate()
            .all(|(out_pos, &in_idx)| out_pos == in_idx);
        if is_identity && state_batch.schema().as_ref() == self.input_schema.as_ref() {
            return Ok(state_batch);
        }

        let mut cols: Vec<Option<ArrayRef>> = vec![None; total_cols];
        for (out_pos, &in_idx) in self.group_col_indices.iter().enumerate() {
            cols[in_idx] = Some(Arc::clone(state_batch.column(out_pos)));
        }
        for (j, slot) in cols.iter_mut().enumerate().skip(num_groups) {
            *slot = Some(Arc::clone(state_batch.column(j)));
        }
        let remapped: Vec<ArrayRef> = cols
            .into_iter()
            .map(|c| c.expect("all columns populated by permutation"))
            .collect();
        Ok(RecordBatch::try_new(
            Arc::clone(&self.input_schema),
            remapped,
        )?)
    }

    /// Core streaming state machine: if the hub's adaptive cardinality probe
    /// selects [`HubExecutionMode::DirectRadix`], runs Phase 2 L2/L3-resident
    /// `SingleMarker` aggregation over this partition's radix sub-buckets.
    /// Otherwise runs direct `O(N)` streaming merge into a single
    /// [`AggregateHashTable<FinalMarker>`] (optimal for low cardinality), with
    /// automatic promotion to 32-way radix sub-bucketed merge if a partition
    /// crosses `radix_promotion_threshold` distinct groups.
    fn create_stream(mut self) -> impl Stream<Item = Result<RecordBatch>> {
        async_try_stream(|mut emitter| async move {
            if let Some(direct_state) = self.cancel_guard.hub.direct_state.clone() {
                let mode = direct_state
                    .wait_for_mode(&self.cancel_guard.hub.cancelled)
                    .await;
                if let Some(err) = self.fatal_error.lock().as_ref() {
                    return Err(clone_fatal_error(err));
                }
                if mode == Some(HubExecutionMode::DirectRadix) {
                    self.run_direct_radix_phase2(direct_state, &mut emitter)
                        .await?;
                    self.free_reservation();
                    self.cancel_guard.mark_completed();
                    return Ok(());
                }
            }

            enum FinalMergeMode {
                Direct {
                    hash_table: Box<AggregateHashTable<FinalMarker>>,
                    spill_context: Option<Box<AggregateSpill>>,
                },
                Radix(RadixPartitionState),
            }

            let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
            let can_promote = self.can_promote_to_radix();
            let mut mode = FinalMergeMode::Direct {
                hash_table: Box::new(self.new_final_table()?),
                spill_context: self.new_spill_context()?,
            };
            let mut received_any_rows = false;
            let mut direct_input_rows: usize = 0;
            let mut spilled_hashes_buf: Vec<u64> = Vec::new();

            while let Some(chunk) = self.rx.recv().await {
                spilled_hashes_buf.clear();
                spilled_hashes_buf.shrink_to_fit();

                if let Some(err) = self.fatal_error.lock().as_ref() {
                    return Err(clone_fatal_error(err));
                }
                match chunk {
                    QueuedChunk::Memory(mut accounted) => match &mut mode {
                        FinalMergeMode::Direct {
                            hash_table,
                            spill_context,
                        } => {
                            let (batch, hashes) = accounted.take_batch_and_hashes();
                            if batch.num_rows() == 0 {
                                drop(batch);
                                drop(hashes);
                                accounted.release();
                                continue;
                            }
                            received_any_rows = true;
                            direct_input_rows =
                                direct_input_rows.saturating_add(batch.num_rows());
                            let timer = elapsed_compute.timer();
                            let scratch_bytes = spilled_hashes_buf
                                .capacity()
                                .saturating_mul(size_of::<u64>());
                            // Keep `accounted` alive until `aggregate_or_spill` finishes
                            // borrowing `batch` and `hashes`, so their memory remains
                            // charged to the pool for their entire lifetime.
                            let agg_result = self.aggregate_or_spill(
                                &batch,
                                Some(&hashes),
                                scratch_bytes,
                                hash_table,
                                spill_context,
                            );
                            drop(batch);
                            drop(hashes);
                            accounted.release();
                            agg_result?;
                            let distinct = hash_table.building_group_count();
                            let should_promote = can_promote
                                && spill_context
                                    .as_ref()
                                    .is_none_or(|ctx| !ctx.has_spills())
                                && distinct >= self.radix_promotion_threshold
                                && (self.allow_variable_width_radix
                                    || distinct.saturating_mul(2) >= direct_input_rows);
                            if should_promote {
                                spilled_hashes_buf.clear();
                                spilled_hashes_buf.shrink_to_fit();
                                let state_batch = hash_table.take_state_batch()?;
                                mode = FinalMergeMode::Radix(RadixPartitionState::new());
                                self.reservation_mut().try_resize(0)?;
                                if let (FinalMergeMode::Radix(rs), Some(state_batch)) =
                                    (&mut mode, state_batch)
                                {
                                    let normalized =
                                        self.normalize_state_batch_to_input(state_batch)?;
                                    self.push_radix_batch(rs, normalized, None)?;
                                }
                            }
                            timer.done();
                        }
                        FinalMergeMode::Radix(radix_state) => {
                            let (batch, sub_buckets) =
                                accounted.take_batch_and_sub_buckets();
                            accounted.release();
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            received_any_rows = true;
                            let timer = elapsed_compute.timer();
                            let precomputed = if sub_buckets.is_empty() {
                                None
                            } else {
                                Some(sub_buckets)
                            };
                            self.push_radix_batch(radix_state, batch, precomputed)?;
                            timer.done();
                        }
                    },
                    QueuedChunk::Spilled(spill_file) => {
                        let mut spilled_stream = self
                            .hub_spill_manager
                            .read_spill_as_stream_unbuffered(spill_file, None)?;
                        while let Some(batch) = spilled_stream.next().await.transpose()? {
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            received_any_rows = true;
                            let timer = elapsed_compute.timer();
                            match &mut mode {
                                FinalMergeMode::Direct {
                                    hash_table,
                                    spill_context,
                                } => {
                                    direct_input_rows = direct_input_rows
                                        .saturating_add(batch.num_rows());
                                    compute_mixed_hashes(
                                        &batch,
                                        &self.group_col_indices,
                                        &mut spilled_hashes_buf,
                                    )?;
                                    let scratch_bytes = spilled_hashes_buf
                                        .capacity()
                                        .saturating_mul(size_of::<u64>());
                                    self.aggregate_or_spill(
                                        &batch,
                                        Some(&spilled_hashes_buf),
                                        scratch_bytes,
                                        hash_table,
                                        spill_context,
                                    )?;
                                    let distinct = hash_table.building_group_count();
                                    let should_promote = can_promote
                                        && spill_context
                                            .as_ref()
                                            .is_none_or(|ctx| !ctx.has_spills())
                                        && distinct >= self.radix_promotion_threshold
                                        && (self.allow_variable_width_radix
                                            || distinct.saturating_mul(2)
                                                >= direct_input_rows);
                                    if should_promote {
                                        spilled_hashes_buf.clear();
                                        spilled_hashes_buf.shrink_to_fit();
                                        let state_batch =
                                            hash_table.take_state_batch()?;
                                        mode = FinalMergeMode::Radix(
                                            RadixPartitionState::new(),
                                        );
                                        self.reservation_mut().try_resize(0)?;
                                        if let (
                                            FinalMergeMode::Radix(rs),
                                            Some(state_batch),
                                        ) = (&mut mode, state_batch)
                                        {
                                            let normalized = self
                                                .normalize_state_batch_to_input(
                                                    state_batch,
                                                )?;
                                            self.push_radix_batch(rs, normalized, None)?;
                                        }
                                    }
                                }
                                FinalMergeMode::Radix(radix_state) => {
                                    self.push_radix_batch(radix_state, batch, None)?;
                                }
                            }
                            timer.done();
                        }
                    }
                }
            }

            spilled_hashes_buf.clear();
            spilled_hashes_buf.shrink_to_fit();

            if let Some(err) = self.fatal_error.lock().as_ref() {
                return Err(clone_fatal_error(err));
            }

            if !received_any_rows {
                self.free_reservation();
                self.cancel_guard.mark_completed();
                return Ok(());
            }

            match mode {
                FinalMergeMode::Direct {
                    hash_table,
                    spill_context,
                } => {
                    self.emit_table_or_spills(
                        *hash_table,
                        spill_context,
                        0,
                        &mut emitter,
                    )
                    .await?;
                }
                FinalMergeMode::Radix(mut radix_state) => {
                    let timer = elapsed_compute.timer();
                    self.flush_radix_staging(&mut radix_state)?;
                    radix_state.release_ingestion_scratch();
                    let _ = self
                        .reservation_mut()
                        .try_resize(radix_state.reserved_bytes());
                    timer.done();

                    self.process_and_emit_radix_buckets(radix_state, &mut emitter)
                        .await?;
                }
            }

            self.free_reservation();
            self.cancel_guard.mark_completed();
            Ok(())
        })
    }

    /// Stages `batch` into `radix_state`, splitting oversized batches into
    /// bounded slices so scatter working sets and hash scratch stay bounded
    /// under tight memory pools.
    fn push_radix_batch(
        &mut self,
        radix_state: &mut RadixPartitionState,
        batch: RecordBatch,
        precomputed_sub_buckets: Option<Vec<u8>>,
    ) -> Result<()> {
        let total_rows = batch.num_rows();
        if total_rows == 0 {
            return Ok(());
        }

        let batch_bytes = batch.get_array_memory_size();
        if total_rows > RADIX_STAGING_TARGET_ROWS || batch_bytes > RADIX_STAGING_MAX_BYTES
        {
            let bytes_per_row = (batch_bytes / total_rows).max(1);
            let max_rows_by_bytes = (RADIX_STAGING_MAX_BYTES / bytes_per_row).max(1);
            let chunk_rows = RADIX_STAGING_TARGET_ROWS.min(max_rows_by_bytes).max(1);

            let mut offset = 0;
            while offset < total_rows {
                let len = chunk_rows.min(total_rows - offset);
                let slice = batch.slice(offset, len);
                let slice_sb = precomputed_sub_buckets
                    .as_ref()
                    .map(|sb| sb[offset..offset + len].to_vec());
                self.push_bounded_radix_slice(radix_state, slice, slice_sb)?;
                offset += len;
            }
            return Ok(());
        }

        self.push_bounded_radix_slice(radix_state, batch, precomputed_sub_buckets)
    }

    /// Stages one bounded slice into `radix_state`, flushing before staging if
    /// adding it would exceed the staging target and scattering immediately if
    /// the staging target or memory budget is reached.
    fn push_bounded_radix_slice(
        &mut self,
        radix_state: &mut RadixPartitionState,
        batch: RecordBatch,
        precomputed_sub_buckets: Option<Vec<u8>>,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let batch_bytes = batch.get_array_memory_size();
        if !radix_state.staging_batches.is_empty()
            && (radix_state.staging_rows.saturating_add(batch.num_rows())
                > RADIX_STAGING_TARGET_ROWS
                || radix_state.staging_bytes.saturating_add(batch_bytes)
                    > RADIX_STAGING_MAX_BYTES)
        {
            self.flush_radix_staging(radix_state)?;
        }

        let sub_buckets = match precomputed_sub_buckets {
            Some(sb) => sb,
            None => compute_sub_buckets(
                &batch,
                &self.group_col_indices,
                &mut radix_state.hashes_buffer,
            )?,
        };
        debug_assert_eq!(sub_buckets.len(), batch.num_rows());

        let added_bytes = batch_bytes.saturating_add(sub_buckets.capacity());
        radix_state.staging_rows += batch.num_rows();
        radix_state.staging_bytes = radix_state.staging_bytes.saturating_add(added_bytes);
        radix_state.staging_batches.push(batch);
        radix_state.staging_sub_buckets.push(sub_buckets);

        if radix_state.staging_rows >= RADIX_STAGING_TARGET_ROWS
            || radix_state.staging_bytes >= RADIX_STAGING_MAX_BYTES
            || self
                .reservation_mut()
                .try_resize(radix_state.reserved_bytes())
                .is_err()
        {
            self.flush_radix_staging(radix_state)?;
        }
        Ok(())
    }

    /// Scatters staged batches into the 32 radix sub-buckets with bounded
    /// workspace accounting, size-aware `gc_view_arrays` compaction, and
    /// incremental memory-budget enforcement per sub-bucket.
    fn flush_radix_staging(
        &mut self,
        radix_state: &mut RadixPartitionState,
    ) -> Result<()> {
        if radix_state.staging_batches.is_empty() {
            return Ok(());
        }
        let staging_batches = std::mem::take(&mut radix_state.staging_batches);
        let staging_sub_buckets = std::mem::take(&mut radix_state.staging_sub_buckets);
        let total_rows = radix_state.staging_rows;
        let staging_bytes = radix_state.staging_bytes;
        radix_state.staging_rows = 0;
        radix_state.staging_bytes = 0;

        if staging_batches.len() == 1 {
            let batch = staging_batches
                .into_iter()
                .next()
                .expect("staging_batches len checked");
            let sub_buckets = staging_sub_buckets
                .into_iter()
                .next()
                .expect("staging_sub_buckets len checked");
            return self.scatter_batch_into_radix(radix_state, batch, sub_buckets);
        }

        // Reserve temporary concat + index workspace up front; if even after
        // spilling all in-memory buckets `concat_batches` does not fit in the
        // memory budget, scatter each staged batch directly without copying.
        let concat_workspace = staging_bytes
            .saturating_mul(2)
            .saturating_add(total_rows.saturating_mul(size_of::<u32>()));
        match self.enforce_radix_memory_budget(radix_state, 0, concat_workspace) {
            Ok(()) => {
                let combined = concat_batches(&self.input_schema, &staging_batches)?;
                drop(staging_batches);
                let mut flat_sub_buckets = Vec::with_capacity(total_rows);
                for sb_vec in staging_sub_buckets {
                    flat_sub_buckets.extend_from_slice(&sb_vec);
                }
                self.scatter_batch_into_radix(radix_state, combined, flat_sub_buckets)
            }
            Err(DataFusionError::ResourcesExhausted(_)) => {
                for (batch, sb_vec) in
                    staging_batches.into_iter().zip(staging_sub_buckets)
                {
                    self.scatter_batch_into_radix(radix_state, batch, sb_vec)?;
                }
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    /// Scatters one bounded `batch` into the 32 radix sub-buckets, reserving
    /// scatter workspace up front and enforcing `self.reservation`
    /// incrementally as each sub-bucket is appended.
    fn scatter_batch_into_radix(
        &mut self,
        radix_state: &mut RadixPartitionState,
        batch: RecordBatch,
        sub_buckets: Vec<u8>,
    ) -> Result<()> {
        let total_rows = batch.num_rows();
        if total_rows == 0 {
            return Ok(());
        }
        debug_assert_eq!(sub_buckets.len(), total_rows);

        let batch_bytes = batch.get_array_memory_size();
        let mut counts = [0usize; NUM_RADIX_SUB_BUCKETS];
        for &sb in &sub_buckets {
            counts[sb as usize] += 1;
        }
        let mut bucket_indices: Vec<Vec<u32>> =
            counts.iter().map(|&cnt| Vec::with_capacity(cnt)).collect();
        for (row_idx, &sb) in sub_buckets.iter().enumerate() {
            bucket_indices[sb as usize].push(row_idx as u32);
        }
        drop(sub_buckets);

        let mut remaining_indices_bytes: usize = bucket_indices
            .iter()
            .map(|v| v.capacity().saturating_mul(size_of::<u32>()))
            .sum();

        // Reserve bounded scatter workspace up front, spilling existing
        // in-memory sub-buckets as needed before allocating sub-batches.
        let initial_workspace = batch_bytes.saturating_add(remaining_indices_bytes);
        if let Err(err) =
            self.enforce_radix_memory_budget(radix_state, 0, initial_workspace)
        {
            match err {
                DataFusionError::ResourcesExhausted(_) if self.can_spill => {}
                other => return Err(other),
            }
        }

        for (b, indices) in bucket_indices.into_iter().enumerate() {
            let idx_bytes = indices.capacity().saturating_mul(size_of::<u32>());
            remaining_indices_bytes = remaining_indices_bytes.saturating_sub(idx_bytes);
            if indices.is_empty() {
                continue;
            }
            let sub_batch = if indices.len() == total_rows {
                batch.clone()
            } else {
                let idx_array = UInt32Array::from(indices);
                take_record_batch(&batch, &idx_array)?
            };
            let sub_batch = gc_view_arrays(&sub_batch)?;
            let sub_bytes = sub_batch.get_array_memory_size();

            let live_extra = batch_bytes
                .saturating_add(remaining_indices_bytes)
                .saturating_add(sub_bytes);
            match self.enforce_radix_memory_budget(radix_state, 0, live_extra) {
                Ok(()) => {
                    radix_state.buckets[b]
                        .mem_batches
                        .push((sub_batch, sub_bytes));
                    radix_state.buckets[b].mem_bytes =
                        radix_state.buckets[b].mem_bytes.saturating_add(sub_bytes);
                    radix_state.total_bucket_bytes =
                        radix_state.total_bucket_bytes.saturating_add(sub_bytes);
                }
                Err(DataFusionError::ResourcesExhausted(err)) => {
                    if !self.can_spill {
                        return Err(DataFusionError::ResourcesExhausted(err));
                    }
                    // All other in-memory buckets are already spilled and this
                    // sub-batch still exceeds the live budget: spill it directly
                    // to this bucket's reusable spill file instead of buffering.
                    radix_state.buckets[b]
                        .append_spill_batch(&self.hub_spill_manager, &sub_batch)?;
                }
                Err(err) => return Err(err),
            }
        }
        drop(batch);

        self.enforce_radix_memory_budget(radix_state, 0, 0)
    }

    /// Resizes `self.reservation` to `radix_state.reserved_bytes() + extra_bytes`,
    /// spilling the largest in-memory radix sub-bucket(s) in
    /// `min_spillable_bucket..NUM_RADIX_SUB_BUCKETS` if needed.
    fn enforce_radix_memory_budget(
        &mut self,
        radix_state: &mut RadixPartitionState,
        min_spillable_bucket: usize,
        extra_bytes: usize,
    ) -> Result<()> {
        loop {
            let needed = radix_state.reserved_bytes().saturating_add(extra_bytes);
            match self.reservation_mut().try_resize(needed) {
                Ok(()) => return Ok(()),
                Err(DataFusionError::ResourcesExhausted(err)) => {
                    if !self.can_spill {
                        return Err(DataFusionError::ResourcesExhausted(err));
                    }
                    let victim = (min_spillable_bucket..NUM_RADIX_SUB_BUCKETS)
                        .filter(|&i| radix_state.buckets[i].mem_bytes > 0)
                        .max_by_key(|&i| radix_state.buckets[i].mem_bytes);
                    if let Some(victim_idx) = victim {
                        radix_state.spill_bucket_mem_batches(
                            &self.hub_spill_manager,
                            victim_idx,
                        )?;
                    } else if radix_state.hashes_buffer.capacity() > 0 {
                        // Reclaim ingestion hash scratch if all buckets are
                        // already spilled and scratch capacity still pushes us
                        // over budget.
                        radix_state.hashes_buffer = Vec::new();
                    } else {
                        return Err(DataFusionError::ResourcesExhausted(err));
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Spills all remaining buffered future sub-buckets
    /// (`start_bucket..NUM_RADIX_SUB_BUCKETS`) to disk and releases their
    /// memory back to `self.reservation` before entering `AggregateSpill`
    /// replay.
    fn spill_all_remaining_buckets(
        &mut self,
        radix_state: &mut RadixPartitionState,
        start_bucket: usize,
    ) -> Result<()> {
        for i in start_bucket..NUM_RADIX_SUB_BUCKETS {
            if radix_state.buckets[i].mem_bytes > 0 {
                radix_state.spill_bucket_mem_batches(&self.hub_spill_manager, i)?;
            }
        }
        let _ = self
            .reservation_mut()
            .try_resize(radix_state.reserved_bytes());
        Ok(())
    }

    /// Processes each of the 32 radix sub-buckets sequentially in a single
    /// reusable L2/L3-cache-resident [`AggregateHashTable<FinalMarker>`],
    /// emitting each sub-bucket's completed output immediately before advancing
    /// to the next.
    async fn process_and_emit_radix_buckets(
        &mut self,
        mut radix_state: RadixPartitionState,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let mut reusable_table: Option<AggregateHashTable<FinalMarker>> = None;

        for b in 0..NUM_RADIX_SUB_BUCKETS {
            let mut bucket = std::mem::take(&mut radix_state.buckets[b]);
            if bucket.is_empty() {
                continue;
            }

            let next_bucket = b + 1;
            let mut hash_table = match reusable_table.take() {
                Some(table) => table,
                None => self.new_final_table()?,
            };
            let mut spill_context = self.new_spill_context()?;

            for (batch, batch_bytes) in bucket.mem_batches {
                let timer = elapsed_compute.timer();
                hash_table.aggregate_batch(&batch)?;
                drop(batch);
                radix_state.total_bucket_bytes =
                    radix_state.total_bucket_bytes.saturating_sub(batch_bytes);
                self.reserve_radix_and_table(
                    &mut radix_state,
                    next_bucket,
                    &mut hash_table,
                    &mut spill_context,
                )?;
                timer.done();
            }

            if let Some(mut spill_writer) = bucket.spill_writer.take()
                && let Some(spill_file) = spill_writer.finish()?
            {
                let mut spilled_stream = self
                    .hub_spill_manager
                    .read_spill_as_stream_unbuffered(spill_file, None)?;
                while let Some(batch) = spilled_stream.next().await.transpose()? {
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    let timer = elapsed_compute.timer();
                    hash_table.aggregate_batch(&batch)?;
                    self.reserve_radix_and_table(
                        &mut radix_state,
                        next_bucket,
                        &mut hash_table,
                        &mut spill_context,
                    )?;
                    timer.done();
                }
            }

            // Before entering AggregateSpill replay, spill any remaining
            // buffered future sub-buckets so their memory is freed back to
            // `self.reservation` and replay operates within the single
            // FairSpillPool budget.
            if spill_context.as_ref().is_some_and(|ctx| ctx.has_spills()) {
                self.spill_all_remaining_buckets(&mut radix_state, next_bucket)?;
                self.emit_table_or_spills(
                    hash_table,
                    spill_context,
                    radix_state.reserved_bytes(),
                    emitter,
                )
                .await?;
                let _ = self
                    .reservation_mut()
                    .try_resize(radix_state.reserved_bytes());
                // `hash_table` was consumed by spill replay; next bucket will
                // create a fresh table.
            } else {
                reusable_table = self
                    .emit_reusable_table(
                        hash_table,
                        spill_context,
                        &mut radix_state,
                        next_bucket,
                        emitter,
                    )
                    .await?;
            }
        }

        drop(reusable_table);
        radix_state.buckets = Vec::new();
        debug_assert_eq!(radix_state.reserved_bytes(), 0);
        Ok(())
    }

    /// Emits all accumulated groups from `hash_table` in `self.batch_size`
    /// slices while keeping `hash_table` warm in `Building` state for reuse on
    /// the next radix sub-bucket.
    ///
    /// Returns `Ok(Some(hash_table))` when the table can be reused, or
    /// `Ok(None)` if memory pressure required dropping `hash_table` to emit or
    /// spill its materialized output.
    async fn emit_reusable_table(
        &mut self,
        mut hash_table: AggregateHashTable<FinalMarker>,
        spill_context: Option<Box<AggregateSpill>>,
        radix_state: &mut RadixPartitionState,
        next_bucket: usize,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<Option<AggregateHashTable<FinalMarker>>> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();

        let Some(full_batch) = hash_table.emit_all_and_reset()? else {
            let table_mem = hash_table.memory_size();
            let _ = self
                .reservation_mut()
                .try_resize(radix_state.reserved_bytes().saturating_add(table_mem));
            timer.done();
            return Ok(Some(hash_table));
        };

        let output_bytes = full_batch.get_array_memory_size();
        let table_mem = hash_table.memory_size();
        let keep_table = match self.enforce_radix_memory_budget(
            radix_state,
            next_bucket,
            table_mem.saturating_add(output_bytes),
        ) {
            Ok(()) => true,
            Err(DataFusionError::ResourcesExhausted(_)) => {
                // Drop warm table capacity first to see if output fits alone.
                drop(hash_table);
                match self.enforce_radix_memory_budget(
                    radix_state,
                    next_bucket,
                    output_bytes,
                ) {
                    Ok(()) => {
                        timer.done();
                        let num_rows = full_batch.num_rows();
                        let mut offset = 0;
                        while offset < num_rows {
                            let len = self.batch_size.min(num_rows - offset);
                            let slice = full_batch.slice(offset, len);
                            emitter
                                .emit(slice.record_output(&self.baseline_metrics))
                                .await;
                            offset += len;
                        }
                        drop(full_batch);
                        let _ = self
                            .reservation_mut()
                            .try_resize(radix_state.reserved_bytes());
                        return Ok(None);
                    }
                    Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                        let spill_ctx = spill_context.ok_or_else(|| {
                            e.context(
                                "Final hash aggregate cannot spill its output because temporary files are not enabled in the DiskManager",
                            )
                        })?;
                        let batch_size = self.batch_size;
                        let num_rows = full_batch.num_rows();
                        let slices = (0..num_rows).step_by(batch_size).map(|offset| {
                            let len = batch_size.min(num_rows - offset);
                            Ok(full_batch.slice(offset, len))
                        });
                        let mut output =
                            spill_ctx.spill_output(Arc::clone(&self.schema), slices)?;
                        drop(full_batch);
                        self.reservation_mut()
                            .try_resize(radix_state.reserved_bytes())?;
                        timer.done();

                        while let Some(batch) = output.next().await.transpose()? {
                            emitter
                                .emit(batch.record_output(&self.baseline_metrics))
                                .await;
                        }
                        return Ok(None);
                    }
                    Err(e) => return Err(e),
                }
            }
            Err(e) => return Err(e),
        };

        debug_assert!(keep_table);
        timer.done();
        let num_rows = full_batch.num_rows();
        let mut offset = 0;
        while offset < num_rows {
            let len = self.batch_size.min(num_rows - offset);
            let slice = full_batch.slice(offset, len);
            emitter
                .emit(slice.record_output(&self.baseline_metrics))
                .await;
            offset += len;
        }
        drop(full_batch);

        let _ = self
            .reservation_mut()
            .try_resize(radix_state.reserved_bytes().saturating_add(table_mem));
        Ok(Some(hash_table))
    }

    /// Reserves memory for remaining buffered radix sub-buckets plus the active
    /// `hash_table`, spilling remaining sub-buckets first and falling back to
    /// [`AggregateSpill`] on `hash_table` if needed.
    fn reserve_radix_and_table(
        &mut self,
        radix_state: &mut RadixPartitionState,
        next_bucket: usize,
        hash_table: &mut AggregateHashTable<FinalMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
    ) -> Result<()> {
        let table_needed =
            Self::reservation_size_for_table(hash_table, spill_context.as_deref());
        match self.enforce_radix_memory_budget(radix_state, next_bucket, table_needed) {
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
                    let _ = self.reservation_mut().try_resize(
                        radix_state.reserved_bytes().saturating_add(post_spill),
                    );
                    Ok(())
                } else {
                    Err(DataFusionError::ResourcesExhausted(err))
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Aggregates `batch` into `hash_table` (optionally using precomputed
    /// remixed hashes), spilling `hash_table` to disk if its reservation
    /// (including live `scratch_bytes`) exceeds the memory pool budget.
    fn aggregate_or_spill(
        &mut self,
        batch: &RecordBatch,
        hashes: Option<&[u64]>,
        scratch_bytes: usize,
        hash_table: &mut AggregateHashTable<FinalMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
    ) -> Result<()> {
        hash_table.aggregate_batch_with_hashes(batch, hashes)?;
        let needed =
            Self::reservation_size_for_table(hash_table, spill_context.as_deref())
                .saturating_add(scratch_bytes);
        match self.reservation_mut().try_resize(needed) {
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
                        Self::reservation_size_for_table(hash_table, Some(spill_ctx))
                            .saturating_add(scratch_bytes);
                    let _ = self.reservation_mut().try_resize(post_spill);
                    Ok(())
                } else {
                    Err(DataFusionError::ResourcesExhausted(err))
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Emits final output batches from either `spill_context` (if any spill
    /// occurred) or directly from `hash_table`, accounting for materialized
    /// output memory with `spill_output` fallback and restoring reservation to
    /// `base_reserved_bytes` afterwards.
    async fn emit_table_or_spills(
        &mut self,
        mut hash_table: AggregateHashTable<FinalMarker>,
        spill_context: Option<Box<AggregateSpill>>,
        base_reserved_bytes: usize,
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
            self.reservation_mut().try_resize(base_reserved_bytes)?;
            let replay_res = self.reservation_mut().new_empty();
            let mut merged = spill_ctx.into_replay_stream(
                &self.baseline_metrics,
                metrics,
                replay_res,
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
                // resets to `base_reserved_bytes`.
                self.reservation_mut().try_resize(base_reserved_bytes)?;
                return Ok(());
            };

            let needed = base_reserved_bytes.saturating_add(hash_table.memory_size());
            match self.reservation_mut().try_resize(needed) {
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
                    self.reservation_mut().try_resize(base_reserved_bytes)?;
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

    /// Creates a fresh [`AggregateHashTable<SingleMarker>`] for Direct Radix
    /// Phase 2 aggregation of this partition's sub-buckets.
    fn new_direct_single_table(
        &self,
        direct_state: &DirectRadixHubState,
    ) -> Result<AggregateHashTable<SingleMarker>> {
        AggregateHashTable::<SingleMarker>::new(
            &direct_state.single_agg,
            self.partition,
            Arc::clone(&self.schema),
            Arc::clone(&direct_state.state_schema),
            self.batch_size,
        )
    }

    /// Creates an [`AggregateSpill`] context for Direct Radix Phase 2 when
    /// spilling is enabled.
    fn new_direct_spill_context(
        &self,
        direct_state: &DirectRadixHubState,
    ) -> Result<Option<Box<AggregateSpill>>> {
        if !self.can_spill {
            return Ok(None);
        }
        Ok(Some(Box::new(AggregateSpill::try_new(
            "DirectRadixSingleSpill",
            &direct_state.single_agg,
            &self.context,
            self.partition,
            self.batch_size,
            &GroupClusteringMode::None,
            &direct_state.state_schema,
            self.spill_metrics.clone(),
        )?)))
    }

    /// Computes reservation bytes for a `SingleMarker` hash table including
    /// spill-sort index overhead when spilling is enabled.
    fn reservation_size_for_single_table(
        hash_table: &AggregateHashTable<SingleMarker>,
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

    /// Phase 2 of the Direct 256-Bucket Radix Engine: waits for all Phase 1
    /// scatter workers to finish, then processes each of this partition's
    /// L2/L3-resident sub-buckets sequentially using ONE warm reusable
    /// [`AggregateHashTable<SingleMarker>`] with precomputed remixed hashes
    /// (zero re-hashing) and fused Top-K emission.
    async fn run_direct_radix_phase2(
        &mut self,
        direct_state: Arc<DirectRadixHubState>,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<()> {
        direct_state
            .wait_workers_done(&self.cancel_guard.hub.cancelled)
            .await;

        if let Some(err) = self.fatal_error.lock().as_ref() {
            return Err(clone_fatal_error(err));
        }
        if self.cancel_guard.hub.is_cancelled() {
            return Ok(());
        }

        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let sub_per_part = direct_state.sub_buckets_per_partition;
        let base = self.partition * sub_per_part;
        let mut reusable_table: Option<AggregateHashTable<SingleMarker>> = None;
        let mut spilled_hashes_buf: Vec<u64> = Vec::new();

        for sub in 0..sub_per_part {
            if let Some(err) = self.fatal_error.lock().as_ref() {
                return Err(clone_fatal_error(err));
            }
            let mut bucket =
                std::mem::take(&mut *direct_state.buckets[base + sub].lock());
            if bucket.is_empty() {
                continue;
            }

            let next_sub = sub + 1;
            let mut hash_table = match reusable_table.take() {
                Some(table) => table,
                None => self.new_direct_single_table(&direct_state)?,
            };
            let mut spill_context = self.new_direct_spill_context(&direct_state)?;

            for mut chunk in bucket.mem_chunks {
                let timer = elapsed_compute.timer();
                let (batch, hashes) = chunk.take_batch_and_hashes();
                let agg_res =
                    hash_table.aggregate_batch_with_hashes(&batch, Some(&hashes));
                drop(batch);
                drop(hashes);
                chunk.release();
                agg_res?;
                self.reserve_direct_single_table(
                    &direct_state,
                    next_sub,
                    &mut hash_table,
                    &mut spill_context,
                    0,
                )?;
                timer.done();
            }

            if let Some(mut spill_writer) = bucket.spill_writer.take()
                && let Some(spill_file) = spill_writer.finish()?
            {
                let mut spilled_stream = direct_state.raw_spill_managers[self.partition]
                    .read_spill_as_stream_unbuffered(spill_file, None)?;
                while let Some(batch) = spilled_stream.next().await.transpose()? {
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    let timer = elapsed_compute.timer();
                    compute_raw_mixed_hashes(
                        &batch,
                        direct_state.single_agg.group_by(),
                        &mut spilled_hashes_buf,
                    )?;
                    let hash_scratch_bytes = spilled_hashes_buf
                        .capacity()
                        .saturating_mul(size_of::<u64>());
                    let replay_extra_bytes = batch
                        .get_array_memory_size()
                        .saturating_add(hash_scratch_bytes);
                    hash_table
                        .aggregate_batch_with_hashes(&batch, Some(&spilled_hashes_buf))?;
                    self.reserve_direct_single_table(
                        &direct_state,
                        next_sub,
                        &mut hash_table,
                        &mut spill_context,
                        replay_extra_bytes,
                    )?;
                    drop(batch);
                    let post_drop = Self::reservation_size_for_single_table(
                        &hash_table,
                        spill_context.as_deref(),
                    )
                    .saturating_add(hash_scratch_bytes);
                    let _ = self.reservation_mut().try_resize(post_drop);
                    timer.done();
                }
                spilled_hashes_buf.clear();
                spilled_hashes_buf.shrink_to_fit();
                let post_replay = Self::reservation_size_for_single_table(
                    &hash_table,
                    spill_context.as_deref(),
                );
                let _ = self.reservation_mut().try_resize(post_replay);
            }

            if spill_context.as_ref().is_some_and(|ctx| ctx.has_spills()) {
                direct_state.spill_all_future_buckets(self.partition, next_sub)?;
                let mut spill_ctx =
                    spill_context.expect("spill_context presence verified above");
                let timer = elapsed_compute.timer();
                let state_batch = hash_table.take_state_batch()?;
                spill_ctx.sort_and_spill(state_batch)?;
                let metrics =
                    ClusteredAggregateTableMetrics::from_hash_table(&hash_table);
                drop(hash_table);
                self.reservation_mut().try_resize(0)?;
                let replay_res = self.reservation_mut().new_empty();
                let mut merged = spill_ctx.into_replay_stream(
                    &self.baseline_metrics,
                    metrics,
                    replay_res,
                )?;
                timer.done();

                while let Some(batch) = merged.next().await.transpose()? {
                    emitter.emit(batch).await;
                }
            } else {
                reusable_table = self
                    .emit_direct_reusable_table(
                        hash_table,
                        spill_context,
                        &direct_state,
                        next_sub,
                        emitter,
                    )
                    .await?;
            }
        }

        drop(reusable_table);
        self.free_reservation();
        Ok(())
    }

    /// Reserves memory for the active `SingleMarker` hash table, spilling
    /// remaining buffered future sub-buckets of this partition first and
    /// falling back to [`AggregateSpill`] on `hash_table` if needed.
    fn reserve_direct_single_table(
        &mut self,
        direct_state: &DirectRadixHubState,
        next_sub: usize,
        hash_table: &mut AggregateHashTable<SingleMarker>,
        spill_context: &mut Option<Box<AggregateSpill>>,
        extra_bytes: usize,
    ) -> Result<()> {
        let table_needed =
            Self::reservation_size_for_single_table(hash_table, spill_context.as_deref())
                .saturating_add(extra_bytes);
        loop {
            match self.reservation_mut().try_resize(table_needed) {
                Ok(()) => return Ok(()),
                Err(DataFusionError::ResourcesExhausted(err)) => {
                    if direct_state
                        .spill_largest_future_bucket(self.partition, next_sub)?
                    {
                        continue;
                    }
                    if let Some(spill_ctx) = spill_context.as_mut()
                        && hash_table.building_group_count() > 0
                    {
                        let state_batch = hash_table.take_state_batch()?;
                        if state_batch.is_none() {
                            return Err(DataFusionError::ResourcesExhausted(err));
                        }
                        spill_ctx.sort_and_spill(state_batch)?;
                        let post_spill = Self::reservation_size_for_single_table(
                            hash_table,
                            Some(spill_ctx),
                        )
                        .saturating_add(extra_bytes);
                        let _ = self.reservation_mut().try_resize(post_spill);
                        return Ok(());
                    }
                    return Err(DataFusionError::ResourcesExhausted(err));
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Emits all accumulated groups (or only Top-K groups when `top_k_limit` is
    /// set) from `hash_table` while keeping it warm in `Building` state for
    /// reuse on the next sub-bucket.
    async fn emit_direct_reusable_table(
        &mut self,
        mut hash_table: AggregateHashTable<SingleMarker>,
        spill_context: Option<Box<AggregateSpill>>,
        direct_state: &DirectRadixHubState,
        next_sub: usize,
        emitter: &mut TryEmitter<RecordBatch, DataFusionError>,
    ) -> Result<Option<AggregateHashTable<SingleMarker>>> {
        let elapsed_compute = self.baseline_metrics.elapsed_compute().clone();
        let timer = elapsed_compute.timer();

        let Some(full_batch) = hash_table.emit_all_and_reset()? else {
            let table_mem = hash_table.memory_size();
            let _ = self.reservation_mut().try_resize(table_mem);
            timer.done();
            return Ok(Some(hash_table));
        };

        let output_bytes = full_batch.get_array_memory_size();
        let table_mem = hash_table.memory_size();
        let needed_with_table = table_mem.saturating_add(output_bytes);

        let mut fit_with_table = false;
        loop {
            match self.reservation_mut().try_resize(needed_with_table) {
                Ok(()) => {
                    fit_with_table = true;
                    break;
                }
                Err(DataFusionError::ResourcesExhausted(_)) => {
                    if direct_state
                        .spill_largest_future_bucket(self.partition, next_sub)?
                    {
                        continue;
                    }
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        if fit_with_table {
            timer.done();
            let num_rows = full_batch.num_rows();
            let mut offset = 0;
            while offset < num_rows {
                let len = self.batch_size.min(num_rows - offset);
                let slice = full_batch.slice(offset, len);
                emitter
                    .emit(slice.record_output(&self.baseline_metrics))
                    .await;
                offset += len;
            }
            drop(full_batch);
            let _ = self.reservation_mut().try_resize(table_mem);
            return Ok(Some(hash_table));
        }

        // Drop warm table capacity first to see if materialized output fits alone.
        drop(hash_table);
        match self.reservation_mut().try_resize(output_bytes) {
            Ok(()) => {
                timer.done();
                let num_rows = full_batch.num_rows();
                let mut offset = 0;
                while offset < num_rows {
                    let len = self.batch_size.min(num_rows - offset);
                    let slice = full_batch.slice(offset, len);
                    emitter
                        .emit(slice.record_output(&self.baseline_metrics))
                        .await;
                    offset += len;
                }
                drop(full_batch);
                let _ = self.reservation_mut().try_resize(0);
                Ok(None)
            }
            Err(e @ DataFusionError::ResourcesExhausted(_)) => {
                let spill_ctx = spill_context.ok_or_else(|| {
                    e.context(
                        "Direct radix hash aggregate cannot spill its output because temporary files are not enabled in the DiskManager",
                    )
                })?;
                let batch_size = self.batch_size;
                let num_rows = full_batch.num_rows();
                let slices = (0..num_rows).step_by(batch_size).map(|offset| {
                    let len = batch_size.min(num_rows - offset);
                    Ok(full_batch.slice(offset, len))
                });
                let mut output =
                    spill_ctx.spill_output(Arc::clone(&self.schema), slices)?;
                drop(full_batch);
                self.reservation_mut().try_resize(0)?;
                timer.done();

                while let Some(batch) = output.next().await.transpose()? {
                    emitter
                        .emit(batch.record_output(&self.baseline_metrics))
                        .await;
                }
                Ok(None)
            }
            Err(e) => Err(e),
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
    use arrow::array::{Array, AsArray, Int64Array, StringViewArray};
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
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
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
            Partitioning::Hash(vec![col("k", &partial_schema)?], num_final_partitions),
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
                let val = if i % 11 == 0 {
                    None
                } else {
                    Some((p + 1) as i64)
                };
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
                    let key =
                        Some(format!("https://spill.example.com/bucket/test/key-{i:06}"));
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
                    signature: Signature::exact(
                        vec![DataType::Int64],
                        Volatility::Immutable,
                    ),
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

    async fn collect_all_radix_partitions(
        final_agg: &AggregateExec,
        ctx: &Arc<TaskContext>,
        radix_threshold: usize,
    ) -> Result<Vec<RecordBatch>> {
        let (repart, partial_agg) = can_use_two_level_bucket_merge(final_agg)
            .expect("plan must be eligible for two-level merge");
        let num_partitions = repart.partitioning().partition_count();
        let mut streams = Vec::with_capacity(num_partitions);
        for p in 0..num_partitions {
            let stream = TwoLevelFinalHashAggregateStream::new(
                final_agg,
                repart,
                partial_agg,
                ctx,
                p,
            )?
            .with_radix_promotion_threshold(radix_threshold)
            .into_stream();
            streams.push(stream);
        }

        let mut handles = Vec::with_capacity(num_partitions);
        for mut stream in streams {
            handles.push(SpawnedTask::spawn(async move {
                let mut out = Vec::new();
                while let Some(batch) = stream.next().await {
                    out.push(batch?);
                }
                Ok::<Vec<RecordBatch>, DataFusionError>(out)
            }));
        }

        let mut all_batches = Vec::new();
        for handle in handles {
            let part_batches = handle.join().await.unwrap()?;
            all_batches.extend(part_batches);
        }
        Ok(all_batches)
    }

    #[tokio::test]
    async fn test_two_level_radix_sub_bucket_merge_string_view_and_nulls() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));

        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..4usize {
            let mut part_batches = Vec::new();
            for b in 0..8usize {
                let mut ks: Vec<Option<String>> = Vec::with_capacity(512);
                let mut vs: Vec<Option<i64>> = Vec::with_capacity(512);
                for r in 0..512usize {
                    let key_id = (part * 137 + b * 251 + r) % 2_000;
                    let k = if r % 47 == 0 {
                        None
                    } else if key_id % 3 == 0 {
                        // Inline ByteView (<= 12 bytes)
                        Some(format!("in_{key_id}"))
                    } else {
                        // Outlined ByteView (> 12 bytes)
                        Some(format!("https://example.org/radix/bucket/key_{key_id:06}"))
                    };
                    let v = if r % 19 == 0 {
                        None
                    } else {
                        Some(((key_id % 100) + 1) as i64)
                    };
                    let entry = expected.entry(k.clone()).or_insert((0, None));
                    if let Some(val) = v {
                        entry.0 += 1;
                        entry.1 = Some(entry.1.unwrap_or(0) + val);
                    }
                    ks.push(k);
                    vs.push(v);
                }
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringViewArray::from(ks)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?;
                part_batches.push(batch);
            }
            partitions.push(part_batches);
        }

        let final_agg = build_two_stage_plan(partitions, schema, 4)?;
        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // Force promotion to 32-way radix sub-bucket mode well before all 2,000 keys arrive.
        let batches = collect_all_radix_partitions(&final_agg, &ctx, 64).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_radix_sub_bucket_merge_multi_column_primitive() -> Result<()>
    {
        use arrow::array::Int32Array;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Int32, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<(i64, i32), (i64, i64)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..4usize {
            let mut part_batches = Vec::new();
            for b in 0..4usize {
                let mut k1s = Vec::with_capacity(512);
                let mut k2s = Vec::with_capacity(512);
                let mut vs = Vec::with_capacity(512);
                for r in 0..512usize {
                    let g = ((part * 311 + b * 173 + r) % 3_000) as i64;
                    let k1 = g * 1_000_003;
                    let k2 = (g % 97) as i32;
                    let v = (r % 17) as i64 + 1;
                    let entry = expected.entry((k1, k2)).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 += v;
                    k1s.push(k1);
                    k2s.push(k2);
                    vs.push(v);
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(k1s)),
                        Arc::new(Int32Array::from(k2s)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?);
            }
            partitions.push(part_batches);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_group_by = PhysicalGroupBy::new_single(vec![
            (col("k1", &schema)?, "k1".to_string()),
            (col("k2", &schema)?, "k2".to_string()),
        ]);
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
                vec![col("k1", &partial_schema)?, col("k2", &partial_schema)?],
                4,
            ),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![
            (col("k1", &partial_schema)?, "k1".to_string()),
            (col("k2", &partial_schema)?, "k2".to_string()),
        ]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr, sum_expr],
            vec![None, None],
            repart,
            schema,
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let batches = collect_all_radix_partitions(&final_agg, &ctx, 64).await?;
        let mut actual: HashMap<(i64, i32), (i64, i64)> = HashMap::new();
        for batch in batches {
            let k1s = batch
                .column(0)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let k2s = batch
                .column(1)
                .as_primitive::<arrow::datatypes::Int32Type>();
            let cnts = batch
                .column(2)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let sums = batch
                .column(3)
                .as_primitive::<arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                let prev = actual
                    .insert((k1s.value(i), k2s.value(i)), (cnts.value(i), sums.value(i)));
                assert!(prev.is_none());
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_radix_sub_bucket_merge_spills_under_tight_pool() -> Result<()>
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..2usize {
            let mut part_batches = Vec::new();
            for b in 0..10usize {
                let mut ks = Vec::with_capacity(512);
                let mut vs = Vec::with_capacity(512);
                for r in 0..512usize {
                    let id = (part * 1009 + b * 503 + r) % 4_000;
                    let k = format!(
                        "https://radix-spill.example.com/path/segment/{id:08}/payload_padding"
                    );
                    let v = (id % 50 + 1) as i64;
                    let entry = expected.entry(Some(k.clone())).or_insert((0, None));
                    entry.0 += 1;
                    entry.1 = Some(entry.1.unwrap_or(0) + v);
                    ks.push(k);
                    vs.push(v);
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringViewArray::from(ks)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?);
            }
            partitions.push(part_batches);
        }

        let final_agg = build_two_stage_plan(partitions, schema, 2)?;
        // Tight FairSpillPool forcing radix sub-bucket spills to disk.
        let pool = Arc::new(FairSpillPool::new(512 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion_execution::config::SessionConfig::new()
                        .with_batch_size(64),
                )
                .with_runtime(runtime),
        );

        let batches = collect_all_radix_partitions(&final_agg, &ctx, 32).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual, expected);
        assert!(
            final_agg.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            "tight FairSpillPool in radix mode should trigger spills"
        );
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_radix_sub_bucket_merge_default_threshold_high_cardinality()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 150,000 distinct keys across 2 Final partitions -> ~75,000 per partition,
        // crossing `DEFAULT_RADIX_PROMOTION_THRESHOLD` (65,536) in production mode.
        let total_keys = 150_000i64;
        let batch_len = 15_000usize;
        let mut partitions = vec![Vec::new(); 2];
        for chunk_idx in 0..(total_keys as usize / batch_len) {
            let start = (chunk_idx * batch_len) as i64;
            let ks: Vec<i64> = (start..start + batch_len as i64).collect();
            let vs: Vec<i64> = vec![1; batch_len];
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?;
            partitions[chunk_idx % 2].push(batch);
        }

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

        let pool = Arc::new(FairSpillPool::new(128 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(final_agg));
        let batches = collect(coalesced, ctx).await?;

        let mut total_rows = 0i64;
        let mut total_count = 0i64;
        for batch in batches {
            let cnts = batch
                .column(1)
                .as_primitive::<arrow::datatypes::Int64Type>();
            total_rows += batch.num_rows() as i64;
            for i in 0..batch.num_rows() {
                assert_eq!(cnts.value(i), 1);
                total_count += cnts.value(i);
            }
        }
        assert_eq!(total_rows, total_keys);
        assert_eq!(total_count, total_keys);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_radix_promotion_reordered_same_typed_keys() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // Build asymmetric (a, b) pairs with repeated keys across many batches
        // so groups accumulate before radix promotion AND repeat after promotion.
        let mut expected: HashMap<(i64, i64), (i64, i64)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..2usize {
            let mut part_batches = Vec::new();
            for batch_idx in 0..8usize {
                let mut a_vals = Vec::with_capacity(256);
                let mut b_vals = Vec::with_capacity(256);
                let mut v_vals = Vec::with_capacity(256);
                for r in 0..256usize {
                    let g = ((part * 137 + batch_idx * 97 + r) % 400) as i64;
                    let a = g + 1;
                    let b = g * 1_000 + 7; // distinct from `a`, same Int64 type
                    let v = ((r % 13) + 1) as i64;
                    // Final output is keyed by (b, a)
                    let entry = expected.entry((b, a)).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 += v;
                    a_vals.push(a);
                    b_vals.push(b);
                    v_vals.push(v);
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(a_vals)),
                        Arc::new(Int64Array::from(b_vals)),
                        Arc::new(Int64Array::from(v_vals)),
                    ],
                )?);
            }
            partitions.push(part_batches);
        }

        // Build two-level plan with Partial grouped by [a@0, b@1] and
        // Repartition + FinalPartitioned grouped by reordered [b@1, a@0].
        let build_plan = |wrap_foreign: bool| -> Result<Arc<AggregateExec>> {
            let scan: Arc<dyn ExecutionPlan> =
                TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
            let partial_group_by = PhysicalGroupBy::new_single(vec![
                (col("a", &schema)?, "a".to_string()),
                (col("b", &schema)?, "b".to_string()),
            ]);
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
                    vec![col("b", &partial_schema)?, col("a", &partial_schema)?],
                    2,
                ),
            )?);
            let final_input: Arc<dyn ExecutionPlan> = if wrap_foreign {
                Arc::new(ForeignShuffleExec::new(repart))
            } else {
                repart
            };
            let final_group_by = PhysicalGroupBy::new_single(vec![
                (col("b", &partial_schema)?, "b".to_string()),
                (col("a", &partial_schema)?, "a".to_string()),
            ]);
            Ok(Arc::new(AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                final_group_by,
                vec![count_expr, sum_expr],
                vec![None, None],
                final_input,
                Arc::clone(&schema),
            )?))
        };

        let parse_results = |batches: &[RecordBatch]| -> HashMap<(i64, i64), (i64, i64)> {
            let mut out = HashMap::new();
            for batch in batches {
                let bs = batch
                    .column(0)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let a_col = batch
                    .column(1)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let cnts = batch
                    .column(2)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                let sums = batch
                    .column(3)
                    .as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..batch.num_rows() {
                    let prev = out.insert(
                        (bs.value(i), a_col.value(i)),
                        (cnts.value(i), sums.value(i)),
                    );
                    assert!(
                        prev.is_none(),
                        "duplicate final group ({}, {})",
                        bs.value(i),
                        a_col.value(i)
                    );
                }
            }
            out
        };

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // 1. Two-level radix-promoted execution (low threshold = 32 guarantees promotion)
        let two_level_plan = build_plan(false)?;
        assert!(can_use_two_level_bucket_merge(&two_level_plan).is_some());
        let radix_batches =
            collect_all_radix_partitions(&two_level_plan, &ctx, 32).await?;
        let radix_actual = parse_results(&radix_batches);

        // 2. Standard AggregateExec execution via ForeignShuffleExec
        let std_plan = build_plan(true)?;
        assert!(can_use_two_level_bucket_merge(&std_plan).is_none());
        let std_batches =
            collect(Arc::new(CoalescePartitionsExec::new(std_plan)), ctx).await?;
        let std_actual = parse_results(&std_batches);

        assert_eq!(radix_actual, expected);
        assert_eq!(radix_actual, std_actual);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn test_radix_gc_view_arrays_does_not_expand_shared_long_string() -> Result<()> {
        use arrow::array::{GenericByteViewArray, make_view};
        use arrow::buffer::{Buffer, ScalarBuffer};
        use arrow::datatypes::StringViewType;

        // Build a 16 KiB string stored once in a single backing buffer and
        // referenced by 1,000 rows (simulating dictionary-decoded / repeated views).
        let long_str = "x".repeat(16 * 1024);
        let data_buf = Buffer::from(long_str.as_bytes());
        let single_view = make_view(long_str.as_bytes(), 0, 0);
        let views = ScalarBuffer::from(vec![single_view; 1_000]);
        let shared_array =
            GenericByteViewArray::<StringViewType>::try_new(views, vec![data_buf], None)?;

        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(shared_array) as ArrayRef])?;
        let before_bytes = batch.get_array_memory_size();

        let compacted = gc_view_arrays(&batch)?;
        let after_bytes = compacted.get_array_memory_size();
        assert!(
            after_bytes <= before_bytes,
            "gc_view_arrays must not expand repeated views of a shared string: before={before_bytes}, after={after_bytes}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_radix_sub_bucket_multiple_evictions_bounded_single_spill_file()
    -> Result<()> {
        use crate::metrics::ExecutionPlanMetricsSet;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let runtime = RuntimeEnvBuilder::new().build_arc()?;
        let metrics_set = ExecutionPlanMetricsSet::new();
        let spill_metrics = SpillMetrics::new(&metrics_set, 0);
        let spill_manager = SpillManager::new(
            Arc::clone(&runtime),
            spill_metrics.clone(),
            Arc::clone(&schema),
        );

        let mut radix_state = RadixPartitionState::new();
        let target_bucket = 7usize;

        // Perform 5 separate evictions on the exact same sub-bucket.
        for round in 0..5i64 {
            let ks: Vec<i64> = (round * 10..(round + 1) * 10).collect();
            let vs: Vec<i64> = vec![round + 1; 10];
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?;
            let batch_bytes = batch.get_array_memory_size();
            radix_state.buckets[target_bucket]
                .mem_batches
                .push((batch, batch_bytes));
            radix_state.buckets[target_bucket].mem_bytes += batch_bytes;
            radix_state.total_bucket_bytes += batch_bytes;

            radix_state.spill_bucket_mem_batches(&spill_manager, target_bucket)?;
            assert_eq!(radix_state.buckets[target_bucket].mem_bytes, 0);
            assert_eq!(radix_state.buckets[target_bucket].mem_batches.capacity(), 0);
        }

        // Regardless of 5 evictions, at most ONE spill file was created for this bucket.
        assert_eq!(
            spill_metrics.spill_file_count.value(),
            1,
            "multiple evictions on one sub-bucket must reuse a single InProgressSpillFile"
        );

        // Finalize once and verify all 50 rows across all 5 evictions are readable.
        let spill_file = radix_state.buckets[target_bucket]
            .spill_writer
            .take()
            .expect("spill_writer should be present")
            .finish()?
            .expect("spill_file should be finalized");
        let mut reader =
            spill_manager.read_spill_as_stream_unbuffered(spill_file, None)?;
        let mut total_rows = 0usize;
        while let Some(batch) = reader.next().await.transpose()? {
            total_rows += batch.num_rows();
        }
        assert_eq!(total_rows, 50);
        Ok(())
    }

    #[tokio::test]
    async fn test_radix_spill_replay_and_scratch_accounting_under_tight_pool()
    -> Result<()> {
        // 1. Verify RadixPartitionState accounts for hashes_buffer and container capacities
        //    and releases ingestion scratch cleanly.
        let mut state = RadixPartitionState::new();
        let base_bytes = state.reserved_bytes();
        assert!(
            base_bytes >= NUM_RADIX_SUB_BUCKETS * size_of::<RadixSubBucket>(),
            "buckets Vec capacity must be accounted in reserved_bytes()"
        );
        state.hashes_buffer.resize(4096, 0);
        let with_hashes = state.reserved_bytes();
        assert!(
            with_hashes >= base_bytes + 4096 * size_of::<u64>(),
            "hashes_buffer capacity must be accounted in reserved_bytes()"
        );
        state.release_ingestion_scratch();
        assert_eq!(state.hashes_buffer.capacity(), 0);
        assert_eq!(state.reserved_bytes(), base_bytes);

        // 2. Drive a full radix-promoted aggregation under a tight FairSpillPool
        //    that forces both radix sub-bucket spills AND AggregateSpill replay
        //    within radix sub-buckets, verifying peak reservations stay within budget.
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8View, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<Option<String>, (i64, Option<i64>)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..2usize {
            let mut part_batches = Vec::new();
            for b in 0..12usize {
                let mut ks = Vec::with_capacity(256);
                let mut vs = Vec::with_capacity(256);
                for r in 0..256usize {
                    let id = (part * 701 + b * 257 + r) % 3_500;
                    let k = format!(
                        "https://tight-replay.example.com/bucket/item/{id:08}/{}",
                        "p".repeat(64)
                    );
                    let v = (id % 31 + 1) as i64;
                    let entry = expected.entry(Some(k.clone())).or_insert((0, None));
                    entry.0 += 1;
                    entry.1 = Some(entry.1.unwrap_or(0) + v);
                    ks.push(k);
                    vs.push(v);
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringViewArray::from(ks)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?);
            }
            partitions.push(part_batches);
        }

        let final_agg = build_two_stage_plan(partitions, schema, 2)?;
        let pool_limit = 384 * 1024;
        let pool = Arc::new(FairSpillPool::new(pool_limit));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(
            TaskContext::default()
                .with_session_config(
                    datafusion_execution::config::SessionConfig::new()
                        .with_batch_size(64),
                )
                .with_runtime(runtime),
        );

        let batches = collect_all_radix_partitions(&final_agg, &ctx, 32).await?;
        let actual = collect_key_counts(&batches);
        assert_eq!(actual, expected);
        assert!(
            final_agg.metrics().unwrap().spill_count().unwrap_or(0) > 0,
            "tight FairSpillPool should trigger spills"
        );
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_radix_sub_bucket_merge_three_int64_group_values_column()
    -> Result<()> {
        // Three Int64 key columns (24 bytes) exceed GroupValuesPackedU128's 16-byte
        // limit and select GroupValuesColumn, exercising reusable table reset across
        // all 32 radix sub-buckets.
        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Int64, false),
            Field::new("k3", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<(i64, i64, i64), (i64, i64)> = HashMap::new();
        let mut partitions = Vec::new();
        for part in 0..4usize {
            let mut part_batches = Vec::new();
            for b in 0..4usize {
                let mut k1s = Vec::with_capacity(512);
                let mut k2s = Vec::with_capacity(512);
                let mut k3s = Vec::with_capacity(512);
                let mut vs = Vec::with_capacity(512);
                for r in 0..512usize {
                    let g = ((part * 389 + b * 197 + r) % 3_500) as i64;
                    let k1 = g * 1_000_003;
                    let k2 = (g % 113) * 7_919;
                    let k3 = g ^ 0x55AA_1234;
                    let v = (r % 23) as i64 + 1;
                    let entry = expected.entry((k1, k2, k3)).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 += v;
                    k1s.push(k1);
                    k2s.push(k2);
                    k3s.push(k3);
                    vs.push(v);
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(k1s)),
                        Arc::new(Int64Array::from(k2s)),
                        Arc::new(Int64Array::from(k3s)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?);
            }
            partitions.push(part_batches);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_group_by = PhysicalGroupBy::new_single(vec![
            (col("k1", &schema)?, "k1".to_string()),
            (col("k2", &schema)?, "k2".to_string()),
            (col("k3", &schema)?, "k3".to_string()),
        ]);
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
                vec![
                    col("k1", &partial_schema)?,
                    col("k2", &partial_schema)?,
                    col("k3", &partial_schema)?,
                ],
                4,
            ),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![
            (col("k1", &partial_schema)?, "k1".to_string()),
            (col("k2", &partial_schema)?, "k2".to_string()),
            (col("k3", &partial_schema)?, "k3".to_string()),
        ]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![count_expr, sum_expr],
            vec![None, None],
            repart,
            schema,
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let batches = collect_all_radix_partitions(&final_agg, &ctx, 64).await?;
        let mut actual: HashMap<(i64, i64, i64), (i64, i64)> = HashMap::new();
        for batch in batches {
            let k1s = batch
                .column(0)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let k2s = batch
                .column(1)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let k3s = batch
                .column(2)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let cnts = batch
                .column(3)
                .as_primitive::<arrow::datatypes::Int64Type>();
            let sums = batch
                .column(4)
                .as_primitive::<arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                let prev = actual.insert(
                    (k1s.value(i), k2s.value(i), k3s.value(i)),
                    (cnts.value(i), sums.value(i)),
                );
                assert!(prev.is_none());
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_two_level_bucket_merge_partial_early_drop_does_not_truncate_siblings()
    -> Result<()> {
        // Regression test: when a parent operator (such as a partitioned
        // HashJoinExec with empty build partitions) drops some Final partition
        // streams early without polling them, sibling Final partitions must
        // still receive 100% of their rows rather than having the shared
        // TwoLevelMergeHub cancelled out from under them.
        let schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let partitions: Vec<Vec<RecordBatch>> = (0..4)
            .map(|p| {
                let ids: Vec<i64> = (0..50).map(|i| p * 50 + i).collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int64Array::from(ids))],
                )
                .unwrap();
                vec![batch]
            })
            .collect();

        let num_out = 4_usize;
        let input = TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_group_by =
            PhysicalGroupBy::new_single(vec![(col("id", &schema)?, "id".to_string())]);
        let partial_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_group_by,
            vec![],
            vec![],
            input,
            Arc::clone(&schema),
        )?);
        let partial_schema = partial_agg.schema();
        let repart = Arc::new(RepartitionExec::try_new(
            partial_agg,
            Partitioning::Hash(vec![col("id", &partial_schema)?], num_out),
        )?);
        let final_group_by = PhysicalGroupBy::new_single(vec![(
            col("id", &partial_schema)?,
            "id".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_group_by,
            vec![],
            vec![],
            repart,
            Arc::clone(&schema),
        )?);

        assert!(can_use_two_level_bucket_merge(&final_agg).is_some());

        // Compute the exact expected keys routed to partitions 1 and 2 using
        // REPARTITION_RANDOM_STATE.
        let all_ids = Int64Array::from_iter_values(0..200_i64);
        let mut hashes = vec![0_u64; 200];
        create_hashes(
            &[Arc::new(all_ids) as ArrayRef],
            REPARTITION_RANDOM_STATE.random_state(),
            &mut hashes,
        )?;
        let mut expected_p1_p2: HashSet<i64> = HashSet::new();
        for (id, &h) in hashes.iter().enumerate() {
            let part = (h as usize) % num_out;
            if part == 1 || part == 2 {
                expected_p1_p2.insert(id as i64);
            }
        }
        assert!(!expected_p1_p2.is_empty());

        let pool = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // Claim all 4 partitions, then immediately drop partitions 0 and 3
        // without polling them (mirroring HashJoinExec on empty build sides).
        let s0 = final_agg.execute(0, Arc::clone(&ctx))?;
        let s1 = final_agg.execute(1, Arc::clone(&ctx))?;
        let s2 = final_agg.execute(2, Arc::clone(&ctx))?;
        let s3 = final_agg.execute(3, Arc::clone(&ctx))?;
        drop(s0);
        drop(s3);

        // Partitions 1 and 2 must receive every single key routed to them.
        let (b1, b2) =
            tokio::try_join!(crate::common::collect(s1), crate::common::collect(s2),)?;
        let mut actual_p1_p2: HashSet<i64> = HashSet::new();
        for batch in b1.into_iter().chain(b2) {
            let ids = batch
                .column(0)
                .as_primitive::<arrow::datatypes::Int64Type>();
            for i in 0..batch.num_rows() {
                assert!(actual_p1_p2.insert(ids.value(i)));
            }
        }
        assert_eq!(actual_p1_p2, expected_p1_p2);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn two_level_fused_topk_emission_exact_and_spill_fallback() -> Result<()> {
        use crate::aggregates::AggregateTopK;
        use arrow::array::Int32Array;
        use datafusion_functions_aggregate::sum::sum_udaf;
        use datafusion_physical_expr::aggregate::AggregateExprBuilder;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Int32, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 4 input partitions x 2 batches x 1000 rows covering 500 distinct
        // (k1, k2) groups (~12.2% distinct ratio across 4,096 stratified
        // sample rows => stays on `StreamingTwoLevel`) so every group receives
        // repeated contributions across batches and partitions. Each partition
        // contributes `2 * ((i + 1) + (2 * i)) = 2 * (3 * i + 1)` per group,
        // giving a unique global sum of `8 * (3 * i + 1)`.
        let mut partitions = Vec::new();
        for _p in 0..4_i64 {
            let k1_a: ArrayRef =
                Arc::new(Int64Array::from_iter_values((0..1000_i64).map(|r| r % 500)));
            let k2_a: ArrayRef =
                Arc::new(Int32Array::from_iter_values((0..1000_i32).map(|r| r % 500)));
            let v_a: ArrayRef = Arc::new(Int64Array::from_iter_values(
                (0..1000_i64).map(|r| (r % 500) + 1),
            ));

            let k1_b: ArrayRef =
                Arc::new(Int64Array::from_iter_values((0..1000_i64).map(|r| r % 500)));
            let k2_b: ArrayRef =
                Arc::new(Int32Array::from_iter_values((0..1000_i32).map(|r| r % 500)));
            let v_b: ArrayRef = Arc::new(Int64Array::from_iter_values(
                (0..1000_i64).map(|r| (r % 500) * 2),
            ));

            partitions.push(vec![
                RecordBatch::try_new(Arc::clone(&schema), vec![k1_a, k2_a, v_a])?,
                RecordBatch::try_new(Arc::clone(&schema), vec![k1_b, k2_b, v_b])?,
            ]);
        }

        let build_plan = |pool_bytes: usize| -> Result<(
            Arc<AggregateExec>,
            Arc<FairSpillPool>,
            Arc<TaskContext>,
        )> {
            let input =
                TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
            let partial_group_by = PhysicalGroupBy::new_single(vec![
                (col("k1", &schema)?, "k1".to_string()),
                (col("k2", &schema)?, "k2".to_string()),
            ]);
            let aggr_expr = vec![Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("s")
                    .build()?,
            )];
            let partial_agg = Arc::new(AggregateExec::try_new(
                AggregateMode::Partial,
                partial_group_by,
                aggr_expr.clone(),
                vec![None],
                input,
                Arc::clone(&schema),
            )?);
            let partial_schema = partial_agg.schema();
            let repart = Arc::new(RepartitionExec::try_new(
                partial_agg,
                Partitioning::Hash(
                    vec![col("k1", &partial_schema)?, col("k2", &partial_schema)?],
                    4,
                ),
            )?);
            let final_group_by = PhysicalGroupBy::new_single(vec![
                (col("k1", &partial_schema)?, "k1".to_string()),
                (col("k2", &partial_schema)?, "k2".to_string()),
            ]);
            let final_agg = Arc::new(
                AggregateExec::try_new(
                    AggregateMode::FinalPartitioned,
                    final_group_by,
                    aggr_expr,
                    vec![None],
                    repart,
                    Arc::clone(&schema),
                )?
                .with_top_k_limit(Some(AggregateTopK {
                    aggr_idx: 0,
                    descending: true,
                    nulls_first: false,
                    limit: 5,
                })),
            );
            let pool = Arc::new(FairSpillPool::new(pool_bytes));
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&pool) as _)
                .build_arc()?;
            let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
            Ok((final_agg, pool, ctx))
        };

        // 1. In-memory path: each partition prunes to <= 5 rows; global top-5 is exact.
        let (final_agg, pool, ctx) = build_plan(32 * 1024 * 1024)?;
        let streams: Vec<_> = (0..4)
            .map(|p| final_agg.execute(p, Arc::clone(&ctx)))
            .collect::<Result<_>>()?;
        let results = futures::future::try_join_all(
            streams.into_iter().map(crate::common::collect),
        )
        .await?;
        let mut all_pairs: Vec<(i64, i64)> = Vec::new();
        for part_batches in results {
            let part_rows: usize = part_batches.iter().map(RecordBatch::num_rows).sum();
            assert!(
                part_rows <= 5,
                "expected fused Top-K to emit <= 5 rows per partition, got {part_rows}"
            );
            for b in part_batches {
                let k1 = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let s = b.column(2).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    all_pairs.push((s.value(i), k1.value(i)));
                }
            }
        }
        all_pairs.sort_by(|a, b| b.cmp(a));
        all_pairs.truncate(5);
        let expected: Vec<(i64, i64)> = (495..500_i64)
            .rev()
            .map(|i| (8 * (i * 3 + 1), i))
            .collect();
        assert_eq!(all_pairs, expected);
        assert_eq!(pool.reserved(), 0);

        // 2. Tight memory pool forcing spill fallback: global top-5 must still be exact
        //    and the final aggregate must actually spill and replay before Top-K.
        let (final_agg_spill, pool_spill, ctx_spill) = build_plan(64 * 1024)?;
        let streams: Vec<_> = (0..4)
            .map(|p| final_agg_spill.execute(p, Arc::clone(&ctx_spill)))
            .collect::<Result<_>>()?;
        let results = futures::future::try_join_all(
            streams.into_iter().map(crate::common::collect),
        )
        .await?;
        let spill_count = final_agg_spill
            .metrics()
            .and_then(|m| m.spill_count())
            .unwrap_or(0);
        assert!(
            spill_count > 0,
            "expected final aggregate to spill under tight memory pool, got spill_count={spill_count}"
        );
        let mut spill_pairs: Vec<(i64, i64)> = Vec::new();
        for part_batches in results {
            for b in part_batches {
                let k1 = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let s = b.column(2).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    spill_pairs.push((s.value(i), k1.value(i)));
                }
            }
        }
        spill_pairs.sort_by(|a, b| b.cmp(a));
        spill_pairs.truncate(5);
        assert_eq!(spill_pairs, expected);
        assert_eq!(pool_spill.reserved(), 0);
        Ok(())
    }

    /// Helper that executes all `num_partitions` of `final_agg` concurrently
    /// and returns `(all_batches, chosen_mode)`.
    async fn execute_and_observe_mode(
        final_agg: &Arc<AggregateExec>,
        ctx: &Arc<TaskContext>,
        num_partitions: usize,
    ) -> Result<(Vec<Vec<RecordBatch>>, Option<HubExecutionMode>)> {
        let mut streams = Vec::with_capacity(num_partitions);
        let mut direct_state_ref: Option<Arc<DirectRadixHubState>> = None;
        for p in 0..num_partitions {
            let stream = final_agg.execute(p, Arc::clone(ctx))?;
            if p == 0 {
                direct_state_ref = final_agg
                    .two_level_hub
                    .lock()
                    .as_ref()
                    .and_then(|h| h.direct_state.clone());
            }
            streams.push(stream);
        }
        let results = futures::future::try_join_all(
            streams.into_iter().map(crate::common::collect),
        )
        .await?;
        let mode = direct_state_ref
            .as_ref()
            .and_then(|ds| ds.mode_decision.get().copied());
        Ok((results, mode))
    }

    #[tokio::test]
    async fn test_direct_radix_high_card_primitive_multi_col_aggrs_and_fused_topk()
    -> Result<()> {
        use crate::aggregates::AggregateTopK;
        use arrow::array::{Float64Array, Int32Array};
        use datafusion_functions_aggregate::average::avg_udaf;
        use datafusion_functions_aggregate::min_max::{max_udaf, min_udaf};

        let schema = Arc::new(Schema::new(vec![
            Field::new("k1", DataType::Int64, false),
            Field::new("k2", DataType::Int32, false),
            Field::new("v", DataType::Int64, true),
            Field::new("vf", DataType::Float64, true),
        ]));

        // 4 workers × 8,192 rows = 32,768 rows across 10,000 distinct (k1, k2) pairs
        // (distinct ratio > 0.35 => DirectRadix mode).
        let mut expected: HashMap<(i64, i32), (i64, i64, i64, i64)> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..4usize {
            let mut k1s = Vec::with_capacity(8_192);
            let mut k2s = Vec::with_capacity(8_192);
            let mut vs = Vec::with_capacity(8_192);
            let mut vfs = Vec::with_capacity(8_192);
            for r in 0..8_192usize {
                let g = ((p * 2_500 + r) % 10_000) as i64;
                let k1 = g;
                let k2 = (g % 97) as i32;
                let v = if r % 17 == 0 {
                    None
                } else {
                    Some((g * 3 + p as i64) + 1)
                };
                if let Some(val) = v {
                    let e =
                        expected
                            .entry((k1, k2))
                            .or_insert((0, 0, i64::MAX, i64::MIN));
                    e.0 += 1;
                    e.1 += val;
                    e.2 = e.2.min(val);
                    e.3 = e.3.max(val);
                } else {
                    expected
                        .entry((k1, k2))
                        .or_insert((0, 0, i64::MAX, i64::MIN));
                }
                k1s.push(k1);
                k2s.push(k2);
                vs.push(v);
                vfs.push(v.map(|x| x as f64));
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(k1s)),
                    Arc::new(Int32Array::from(k2s)),
                    Arc::new(Int64Array::from(vs)),
                    Arc::new(Float64Array::from(vfs)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let build = |top_k: Option<AggregateTopK>| -> Result<Arc<AggregateExec>> {
            let scan: Arc<dyn ExecutionPlan> =
                TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
            let partial_gb = PhysicalGroupBy::new_single(vec![
                (col("k1", &schema)?, "k1".to_string()),
                (col("k2", &schema)?, "k2".to_string()),
            ]);
            let cnt = Arc::new(
                AggregateExprBuilder::new(count_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("cnt")
                    .build()?,
            );
            let sum = Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("sum_v")
                    .build()?,
            );
            let avg = Arc::new(
                AggregateExprBuilder::new(avg_udaf(), vec![col("vf", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("avg_v")
                    .build()?,
            );
            let min = Arc::new(
                AggregateExprBuilder::new(min_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("min_v")
                    .build()?,
            );
            let max = Arc::new(
                AggregateExprBuilder::new(max_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("max_v")
                    .build()?,
            );
            let aggrs = vec![cnt, sum, avg, min, max];
            let partial = Arc::new(AggregateExec::try_new(
                AggregateMode::Partial,
                partial_gb,
                aggrs.clone(),
                vec![None; aggrs.len()],
                scan,
                Arc::clone(&schema),
            )?);
            let ps = partial.schema();
            let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                partial,
                Partitioning::Hash(vec![col("k1", &ps)?, col("k2", &ps)?], 4),
            )?);
            let final_gb = PhysicalGroupBy::new_single(vec![
                (col("k1", &ps)?, "k1".to_string()),
                (col("k2", &ps)?, "k2".to_string()),
            ]);
            let final_agg = AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                final_gb,
                aggrs,
                vec![None; 5],
                repart,
                Arc::clone(&schema),
            )?
            .with_top_k_limit(top_k);
            Ok(Arc::new(final_agg))
        };

        // 1. Full aggregation without TopK: exact parity on all 10,000 groups.
        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));
        let final_agg = build(None)?;
        let (part_results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));

        let mut actual_count = 0usize;
        for batches in part_results {
            for b in batches {
                let k1 = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let k2 = b.column(1).as_primitive::<arrow::datatypes::Int32Type>();
                let cnt = b.column(2).as_primitive::<arrow::datatypes::Int64Type>();
                let sum = b.column(3).as_primitive::<arrow::datatypes::Int64Type>();
                let avg = b.column(4).as_any().downcast_ref::<Float64Array>().unwrap();
                let min = b.column(5).as_primitive::<arrow::datatypes::Int64Type>();
                let max = b.column(6).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let key = (k1.value(i), k2.value(i));
                    let (ec, es, emin, emax) = expected[&key];
                    assert_eq!(cnt.value(i), ec);
                    if ec == 0 {
                        assert!(sum.is_null(i));
                        assert!(avg.is_null(i));
                        assert!(min.is_null(i));
                        assert!(max.is_null(i));
                    } else {
                        assert_eq!(sum.value(i), es);
                        assert!((avg.value(i) - (es as f64 / ec as f64)).abs() < 1e-9);
                        assert_eq!(min.value(i), emin);
                        assert_eq!(max.value(i), emax);
                    }
                    actual_count += 1;
                }
            }
        }
        assert_eq!(actual_count, expected.len());
        assert_eq!(pool.reserved(), 0);

        // 2. With fused Top-K on SUM(v) DESC LIMIT 10.
        let top_k = AggregateTopK {
            aggr_idx: 1,
            limit: 10,
            descending: true,
            nulls_first: false,
        };
        let final_topk = build(Some(top_k))?;
        let (topk_results, topk_mode) =
            execute_and_observe_mode(&final_topk, &ctx, 4).await?;
        assert_eq!(topk_mode, Some(HubExecutionMode::DirectRadix));

        let mut got_pairs: Vec<(i64, i64, i32)> = Vec::new();
        for batches in topk_results {
            for b in batches {
                let k1 = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let k2 = b.column(1).as_primitive::<arrow::datatypes::Int32Type>();
                let sum = b.column(3).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    if !sum.is_null(i) {
                        got_pairs.push((sum.value(i), k1.value(i), k2.value(i)));
                    }
                }
            }
        }
        got_pairs.sort_by(|a, b| b.cmp(a));
        got_pairs.truncate(10);

        let mut exp_pairs: Vec<(i64, i64, i32)> = expected
            .iter()
            .filter(|(_, (c, _, _, _))| *c > 0)
            .map(|(&(k1, k2), &(_, s, _, _))| (s, k1, k2))
            .collect();
        exp_pairs.sort_by(|a, b| b.cmp(a));
        exp_pairs.truncate(10);
        assert_eq!(got_pairs, exp_pairs);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_high_card_utf8view_with_nulls_and_fused_topk() -> Result<()>
    {
        use crate::aggregates::AggregateTopK;

        let schema = Arc::new(Schema::new(vec![
            Field::new("url", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, true),
        ]));

        let mut expected: HashMap<Option<String>, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..4usize {
            let mut urls = Vec::with_capacity(6_000);
            let mut vals = Vec::with_capacity(6_000);
            for r in 0..6_000usize {
                let id = (p * 1_500 + r) % 8_000;
                let url = if r % 101 == 0 {
                    None
                } else if id % 2 == 0 {
                    Some(format!("u{id}")) // inline <= 12 bytes
                } else {
                    Some(format!("https://clickbench.example.org/page/item/{id:08}"))
                };
                let val = (id as i64) + 1;
                *expected.entry(url.clone()).or_insert(0) += val;
                urls.push(url);
                vals.push(Some(val));
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from_iter(urls)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("url", &schema)?, "url".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("url", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("url", &ps)?, "url".to_string())]);
        let final_agg = Arc::new(
            AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                final_gb,
                vec![sum_expr],
                vec![None],
                repart,
                Arc::clone(&schema),
            )?
            .with_top_k_limit(Some(AggregateTopK {
                aggr_idx: 0,
                limit: 10,
                descending: true,
                nulls_first: false,
            })),
        );

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        // Variable-width Utf8View schemas bypass DirectRadix and stay on
        // StreamingTwoLevel (deduplicating before routing) while producing
        // exact fused Top-K results.
        assert_eq!(mode, None);

        let mut got: Vec<(i64, Option<String>)> = Vec::new();
        for batches in results {
            for b in batches {
                let u = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                let s = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let key = if u.is_null(i) {
                        None
                    } else {
                        Some(u.value(i).to_string())
                    };
                    got.push((s.value(i), key));
                }
            }
        }
        got.sort_by(|a, b| b.cmp(a));
        got.truncate(10);

        let mut exp: Vec<(i64, Option<String>)> =
            expected.into_iter().map(|(k, v)| (v, k)).collect();
        exp.sort_by(|a, b| b.cmp(a));
        exp.truncate(10);
        assert_eq!(got, exp);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_high_card_mixed_key_and_count_distinct() -> Result<()> {
        use arrow::array::FixedSizeBinaryArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new("uid", DataType::Int64, false),
            Field::new("tag", DataType::FixedSizeBinary(16), true),
            Field::new("item", DataType::Int64, true),
        ]));

        let mut expected: HashMap<(i64, Option<[u8; 16]>), HashSet<i64>> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut uids = Vec::with_capacity(6_000);
            let mut tags: Vec<Option<[u8; 16]>> = Vec::with_capacity(6_000);
            let mut items = Vec::with_capacity(6_000);
            for r in 0..6_000usize {
                let g = (p * 1_000 + r) % 4_500;
                let uid = g as i64;
                let tag = if g % 23 == 0 {
                    None
                } else {
                    let mut buf = [0u8; 16];
                    buf[..8].copy_from_slice(&(g as u64).to_le_bytes());
                    buf[8..].copy_from_slice(&((g as u64) ^ 0x55AA_55AA).to_le_bytes());
                    Some(buf)
                };
                let item = if r % 13 == 0 {
                    None
                } else {
                    Some(((r + p * 7) % 11) as i64)
                };
                let set = expected.entry((uid, tag)).or_default();
                if let Some(it) = item {
                    set.insert(it);
                }
                uids.push(uid);
                tags.push(tag);
                items.push(item);
            }
            let tag_arr = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                tags.into_iter(),
                16,
            )?;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(uids)),
                    Arc::new(tag_arr),
                    Arc::new(Int64Array::from(items)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb = PhysicalGroupBy::new_single(vec![
            (col("uid", &schema)?, "uid".to_string()),
            (col("tag", &schema)?, "tag".to_string()),
        ]);
        let count_distinct = Arc::new(
            AggregateExprBuilder::new(count_udaf(), vec![col("item", &schema)?])
                .schema(Arc::clone(&schema))
                .distinct()
                .alias("cd")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&count_distinct)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("uid", &ps)?, col("tag", &ps)?], 4),
        )?);
        let final_gb = PhysicalGroupBy::new_single(vec![
            (col("uid", &ps)?, "uid".to_string()),
            (col("tag", &ps)?, "tag".to_string()),
        ]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![count_distinct],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));

        let mut actual: HashMap<(i64, Option<[u8; 16]>), i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let uids = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let tags = b
                    .column(1)
                    .as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .unwrap();
                let cds = b.column(2).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let tag = if tags.is_null(i) {
                        None
                    } else {
                        let mut buf = [0u8; 16];
                        buf.copy_from_slice(tags.value(i));
                        Some(buf)
                    };
                    let prev = actual.insert((uids.value(i), tag), cds.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual.len(), expected.len());
        for (k, set) in expected {
            assert_eq!(actual[&k], set.len() as i64);
        }
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_filtered_aggr_having_and_partitioned_hash_join()
    -> Result<()> {
        use crate::filter::FilterExec;
        use crate::joins::{HashJoinExec, PartitionMode};
        use datafusion_common::{JoinType, ScalarValue};
        use datafusion_expr::Operator;
        use datafusion_physical_expr::expressions::{BinaryExpr, Literal};

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("flag", DataType::Boolean, false),
        ]));

        let mut expected_filtered_sum: HashMap<i64, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut ks = Vec::with_capacity(6_000);
            let mut vs = Vec::with_capacity(6_000);
            let mut flags = Vec::with_capacity(6_000);
            for r in 0..6_000usize {
                let k = ((p * 2_000 + r) % 5_000) as i64;
                let v = (r % 50 + 1) as i64;
                let flag = r % 2 == 0;
                if flag {
                    *expected_filtered_sum.entry(k).or_insert(0) += v;
                }
                ks.push(k);
                vs.push(v);
                flags.push(flag);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                    Arc::new(arrow::array::BooleanArray::from(flags)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("filtered_sum")
                .build()?,
        );
        // FILTER (WHERE flag)
        let filter_expr: Arc<dyn PhysicalExpr> = col("flag", &schema)?;
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![Some(filter_expr)],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let num_out = 4usize;
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], num_out),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        // HAVING filtered_sum > 25
        let having_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("filtered_sum", &final_agg.schema())?,
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(25)))),
        ));
        let having: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(
            having_pred,
            Arc::clone(&final_agg) as _,
        )?);

        // Partitioned HashJoinExec on `k` directly above HAVING(Final) to prove
        // exact `Hash(k, 4)` output partitioning parity under DirectRadix!
        let probe_schema =
            Arc::new(Schema::new(vec![Field::new("rk", DataType::Int64, false)]));
        let probe_batch = RecordBatch::try_new(
            Arc::clone(&probe_schema),
            vec![Arc::new(Int64Array::from_iter_values(0..5_000_i64))],
        )?;
        let probe_scan: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[vec![probe_batch]],
            Arc::clone(&probe_schema),
            None,
        )?;
        let probe_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            probe_scan,
            Partitioning::Hash(vec![col("rk", &probe_schema)?], num_out),
        )?);
        let join: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            having,
            probe_repart,
            vec![(col("k", &final_agg.schema())?, col("rk", &probe_schema)?)],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            datafusion_common::NullEquality::NullEqualsNothing,
            false,
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(join));
        let batches = collect(coalesced, ctx).await?;

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for b in batches {
            let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
            let sums = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
            for i in 0..b.num_rows() {
                actual.insert(ks.value(i), sums.value(i));
            }
        }
        let expected: HashMap<i64, i64> = expected_filtered_sum
            .into_iter()
            .filter(|(_, s)| *s > 25)
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_low_cardinality_stays_on_streaming_path() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 2 workers × 8,192 rows with 200 distinct keys (ratio = 200/4096 = 4.9% < 15%)
        // => MUST stay on `StreamingTwoLevel`.
        let mut expected: HashMap<i64, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut ks = Vec::with_capacity(8_192);
            let mut vs = Vec::with_capacity(8_192);
            for r in 0..8_192usize {
                let k = (r % 200) as i64;
                let v = (p as i64) + 1;
                *expected.entry(k).or_insert(0) += v;
                ks.push(k);
                vs.push(v);
            }
            partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::StreamingTwoLevel));

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    actual.insert(ks.value(i), ss.value(i));
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_tight_fair_spill_pool_spills_and_releases_all()
    -> Result<()> {
        use arrow::array::FixedSizeBinaryArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::FixedSizeBinary(64), false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<[u8; 64], i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut part_batches = Vec::new();
            for b in 0..4usize {
                let mut ks: Vec<[u8; 64]> = Vec::with_capacity(2_048);
                let mut vs = Vec::with_capacity(2_048);
                for r in 0..2_048usize {
                    let id = (p * 4_000 + b * 2_048 + r) % 12_000;
                    let mut k = [0u8; 64];
                    k[..8].copy_from_slice(&(id as u64).to_le_bytes());
                    let v = (id as i64) + 1;
                    *expected.entry(k).or_insert(0) += v;
                    ks.push(k);
                    vs.push(v);
                }
                let k_arr = FixedSizeBinaryArray::try_from_iter(ks.iter())?;
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(k_arr), Arc::new(Int64Array::from(vs))],
                )?);
            }
            partitions.push(part_batches);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        // Tight 512 KiB FairSpillPool forces DirectRadix Phase 1/2 spilling.
        let pool = Arc::new(FairSpillPool::new(512 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));
        let spill_count = final_agg
            .metrics()
            .and_then(|m| m.spill_count())
            .unwrap_or(0);
        assert!(
            spill_count > 0,
            "expected DirectRadix to spill under tight FairSpillPool, got spill_count={spill_count}"
        );

        let mut actual: HashMap<[u8; 64], i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let ks = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .unwrap();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let mut buf = [0u8; 64];
                    buf.copy_from_slice(ks.value(i));
                    let prev = actual.insert(buf, ss.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_early_consumer_drop_releases_reservations() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut partitions = Vec::new();
        for p in 0..2usize {
            let ks: Vec<i64> = (0..8_192).map(|r| (p * 8_192 + r) as i64).collect();
            let vs: Vec<i64> = vec![1; 8_192];
            partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // Claim only 2 of 4 partitions, let workers scatter, then drop both
        // consumers without draining. Hub must cancel workers and release all
        // reservations.
        let s0 = final_agg.execute(0, Arc::clone(&ctx))?;
        let s1 = final_agg.execute(1, Arc::clone(&ctx))?;
        tokio::task::yield_now().await;
        drop(s0);
        drop(s1);
        tokio::task::yield_now().await;

        assert_eq!(pool.reserved(), 0);
        assert!(final_agg.two_level_hub.lock().is_none());
        Ok(())
    }

    #[test]
    fn test_direct_radix_rejects_ordered_and_mismatched_semantic_options() -> Result<()> {
        use arrow::compute::SortOptions;
        use datafusion_physical_expr::PhysicalSortExpr;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![Some(10), None])),
            ],
        )?;
        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;

        let build_pair = |partial_expr: Arc<
            datafusion_physical_expr::aggregate::AggregateFunctionExpr,
        >,
                          final_expr: Arc<
            datafusion_physical_expr::aggregate::AggregateFunctionExpr,
        >|
         -> Result<(Arc<AggregateExec>, Arc<AggregateExec>)> {
            let partial_gb =
                PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
            let partial = Arc::new(AggregateExec::try_new(
                AggregateMode::Partial,
                partial_gb,
                vec![partial_expr],
                vec![None],
                Arc::clone(&scan),
                Arc::clone(&schema),
            )?);
            let ps = partial.schema();
            let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                Arc::clone(&partial) as _,
                Partitioning::Hash(vec![col("k", &ps)?], 4),
            )?);
            let final_gb =
                PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
            let final_agg = Arc::new(AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                final_gb,
                vec![final_expr],
                vec![None],
                repart,
                Arc::clone(&schema),
            )?);
            Ok((partial, final_agg))
        };

        let plain = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let (p_ok, f_ok) = build_pair(Arc::clone(&plain), Arc::clone(&plain))?;
        assert!(can_use_direct_radix_engine(&f_ok, &p_ok, 4));

        // Ordered aggregate (`ORDER BY`) on an order-sensitive UDAF (`array_agg`)
        // must be rejected.
        use datafusion_functions_aggregate::array_agg::array_agg_udaf;
        let ordered = Arc::new(
            AggregateExprBuilder::new(array_agg_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .order_by(vec![PhysicalSortExpr::new(
                    col("v", &schema)?,
                    SortOptions::default(),
                )])
                .alias("arr")
                .build()?,
        );
        assert!(!ordered.order_bys().is_empty());
        let (p_ord, f_ord) = build_pair(Arc::clone(&ordered), Arc::clone(&ordered))?;
        assert!(!can_use_direct_radix_engine(&f_ord, &p_ord, 4));

        // Mismatched `is_distinct` must be rejected even though `PartialEq` ignores it.
        let distinct = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .distinct()
                .alias("s")
                .build()?,
        );
        assert_eq!(plain, distinct);
        let (p_dist, f_dist) = build_pair(distinct, Arc::clone(&plain))?;
        assert!(!can_use_direct_radix_engine(&f_dist, &p_dist, 4));

        // Mismatched `ignore_nulls` must be rejected.
        let ignore_nulls = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .ignore_nulls()
                .alias("s")
                .build()?,
        );
        assert_eq!(plain, ignore_nulls);
        let (p_ign, f_ign) = build_pair(ignore_nulls, Arc::clone(&plain))?;
        assert!(!can_use_direct_radix_engine(&f_ign, &p_ign, 4));

        // Mismatched `is_reversed` must be rejected.
        let reversed = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .reversed()
                .alias("s")
                .build()?,
        );
        assert_eq!(plain, reversed);
        let (p_rev, f_rev) = build_pair(reversed, plain)?;
        assert!(!can_use_direct_radix_engine(&f_rev, &p_rev, 4));

        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_rejects_non_column_grouping_expr_and_falls_back()
    -> Result<()> {
        use datafusion_common::ScalarValue;
        use datafusion_expr::Operator;
        use datafusion_physical_expr::expressions::{BinaryExpr, Literal};

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<i64, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut ks = Vec::with_capacity(6_000);
            let mut vs = Vec::with_capacity(6_000);
            for r in 0..6_000usize {
                let raw_k = (p * 3_000 + r) as i64;
                let v = (r % 17 + 1) as i64;
                *expected.entry(raw_k + 1).or_insert(0) += v;
                ks.push(raw_k);
                vs.push(v);
            }
            partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        // Non-Column grouping expression (`k + 1`) on partial aggregate.
        let computed_group: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("k", &schema)?,
            Operator::Plus,
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
        ));
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(computed_group, "k_plus_1".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            Arc::clone(&partial) as _,
            Partitioning::Hash(vec![col("k_plus_1", &ps)?], 4),
        )?);
        let final_gb = PhysicalGroupBy::new_single(vec![(
            col("k_plus_1", &ps)?,
            "k_plus_1".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        assert!(!can_use_direct_radix_engine(&final_agg, &partial, 4));

        let pool = Arc::new(FairSpillPool::new(32 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // High-cardinality input must fall back cleanly to streaming mode (no direct_state).
        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, None);

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let prev = actual.insert(ks.value(i), ss.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[test]
    fn test_direct_radix_rejects_bucket_count_overflow() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Int64Array::from(vec![2])),
            ],
        )?;
        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            Arc::clone(&partial) as _,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        assert_eq!(compute_direct_sub_buckets(16), 32);
        assert_eq!(compute_direct_sub_buckets(8), 64);
        assert_eq!(compute_direct_sub_buckets(512), 1);
        assert!(can_use_direct_radix_engine(&final_agg, &partial, 4));
        assert!(!can_use_direct_radix_engine(&final_agg, &partial, 0));
        assert!(!can_use_direct_radix_engine(
            &final_agg,
            &partial,
            usize::MAX
        ));
        assert!(!can_use_direct_radix_engine(
            &final_agg,
            &partial,
            SKIP_BUCKET as usize
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_synchronized_early_drop_no_deadlock_and_exact_siblings()
    -> Result<()> {
        use std::time::Duration;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 2 workers × 8 batches × 4,096 distinct rows => triggers DirectRadix
        // and performs many concurrent `push_bucket_chunk` calls while
        // partition 0 is dropped early.
        let mut expected_by_part: Vec<HashMap<i64, i64>> = vec![HashMap::new(); 4];
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut part_batches = Vec::new();
            for b in 0..8usize {
                let mut ks = Vec::with_capacity(4_096);
                let mut vs = Vec::with_capacity(4_096);
                for r in 0..4_096usize {
                    let k = ((p * 8 + b) * 4_096 + r) as i64;
                    let v = (k % 100) + 1;
                    ks.push(k);
                    vs.push(v);
                }
                let k_arr: ArrayRef = Arc::new(Int64Array::from(ks.clone()));
                let mut hashes = vec![0_u64; ks.len()];
                create_hashes(
                    &[Arc::clone(&k_arr)],
                    REPARTITION_RANDOM_STATE.random_state(),
                    &mut hashes,
                )?;
                for i in 0..ks.len() {
                    let out_part = (hashes[i] % 4) as usize;
                    *expected_by_part[out_part].entry(ks[i]).or_insert(0) += vs[i];
                }
                part_batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![k_arr, Arc::new(Int64Array::from(vs))],
                )?);
            }
            partitions.push(part_batches);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // Claim all 4 partitions, capturing `ds` before the last partition
        // detaches the hub from `final_agg`, then drop partition 0 immediately
        // while workers are actively pushing into DirectRadix buckets; wrap in
        // a timeout so any reservation mutex deadlock fails immediately.
        let s0 = final_agg.execute(0, Arc::clone(&ctx))?;
        let ds = final_agg
            .two_level_hub
            .lock()
            .as_ref()
            .and_then(|h| h.direct_state.clone())
            .expect("DirectRadixHubState should be installed");
        let s1 = final_agg.execute(1, Arc::clone(&ctx))?;
        let s2 = final_agg.execute(2, Arc::clone(&ctx))?;
        let s3 = final_agg.execute(3, Arc::clone(&ctx))?;

        // Drop partition 0 concurrently with worker bucket insertion.
        drop(s0);

        let surviving = tokio::time::timeout(Duration::from_secs(10), async move {
            let (r1, r2, r3) = tokio::join!(
                crate::common::collect(s1),
                crate::common::collect(s2),
                crate::common::collect(s3),
            );
            Ok::<_, DataFusionError>((r1?, r2?, r3?))
        })
        .await
        .expect("timed out — deadlock on early consumer drop in DirectRadix")?;

        assert_eq!(
            ds.mode_decision.get().copied(),
            Some(HubExecutionMode::DirectRadix)
        );

        for (part_idx, batches) in
            [(1usize, surviving.0), (2, surviving.1), (3, surviving.2)]
        {
            let mut actual: HashMap<i64, i64> = HashMap::new();
            for b in batches {
                let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let prev = actual.insert(ks.value(i), ss.value(i));
                    assert!(prev.is_none());
                }
            }
            assert_eq!(actual, expected_by_part[part_idx]);
        }

        // Also directly exercise the exact race window in `push_bucket_chunk`
        // where `open_partitions[0]` is closed after reserving: calling
        // `push_bucket_chunk` on a closed partition must not deadlock or leak.
        let probe_batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![3, 4])),
            ],
        )?;
        assert!(!ds.push_bucket_chunk(0, probe_batch, vec![10, 20])?);

        drop(ds);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_phase2_error_releases_remaining_bucket_reservations()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..1_024_i64)),
                Arc::new(Int64Array::from_iter_values(0..1_024_i64)),
            ],
        )?;
        let pool = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
        let reservation = Arc::new(Mutex::new(
            MemoryConsumer::new("DirectRadixBucketTest")
                .register(&(Arc::clone(&pool) as _)),
        ));

        // Populate a bucket with 3 accounted chunks, take the bucket out of the
        // hub, and abort mid-iteration (simulating a Phase 2 error after chunk 0).
        let mut bucket = DirectRadixBucket::default();
        for _ in 0..3 {
            let hashes = vec![42_u64; 1_024];
            let bytes = batch
                .get_array_memory_size()
                .saturating_add(hashes.capacity().saturating_mul(size_of::<u64>()));
            reservation.lock().try_grow(bytes)?;
            bucket.mem_chunks.push(DirectAccountedChunk::new(
                batch.clone(),
                hashes,
                bytes,
                Arc::clone(&reservation),
            ));
            bucket.mem_bytes = bucket.mem_bytes.saturating_add(bytes);
        }
        assert!(pool.reserved() > 0);

        let taken = std::mem::take(&mut bucket);
        let res: Result<()> = (|| {
            for (idx, mut chunk) in taken.mem_chunks.into_iter().enumerate() {
                let (_b, _h) = chunk.take_batch_and_hashes();
                chunk.release();
                if idx == 0 {
                    return Err(internal_datafusion_err!("simulated Phase 2 error"));
                }
            }
            Ok(())
        })();

        assert!(res.is_err());
        // Remaining 2 chunks in `taken.mem_chunks` must have been automatically
        // released by `DirectAccountedChunk::drop`.
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_lazy_final_reservation_avoids_phase1_fair_spill_starvation()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 2 workers × 16,384 distinct rows = 32,768 rows (~768 KiB scattered
        // with hashes across 16 output partitions). With 16 sleeping Final
        // streams, eager registration under a 4 MiB FairSpillPool would cap
        // Phase 1 to 4 MiB / 17 = 240 KiB and force a spill storm. Lazy
        // registration gives Phase 1 the full 4 MiB pool so spill_count == 0.
        let mut expected: HashMap<i64, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut ks = Vec::with_capacity(16_384);
            let mut vs = Vec::with_capacity(16_384);
            for r in 0..16_384usize {
                let k = (p * 16_384 + r) as i64;
                let v = (k % 97) + 1;
                expected.insert(k, v);
                ks.push(k);
                vs.push(v);
            }
            partitions.push(vec![RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 16),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(4 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 16).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));
        let spill_count = final_agg
            .metrics()
            .and_then(|m| m.spill_count())
            .unwrap_or(0);
        assert_eq!(
            spill_count, 0,
            "Phase 1 should receive the full FairSpillPool share without spilling"
        );

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let prev = actual.insert(ks.value(i), ss.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_utf8view_non_null_inline_outlined_and_partitioned_join_parity()
    -> Result<()> {
        use crate::coalesce_partitions::CoalescePartitionsExec;
        use crate::joins::{HashJoinExec, PartitionMode};
        use datafusion_expr::JoinType;

        // Pure non-null Utf8View (exercises lazy `ByteViewBucket::nulls == None`
        // fast path) with both inline (<= 12 B) and outlined (> 12 B) strings.
        let schema = Arc::new(Schema::new(vec![
            Field::new("url", DataType::Utf8View, false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<String, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..4usize {
            let mut urls = Vec::with_capacity(4_000);
            let mut vals = Vec::with_capacity(4_000);
            for r in 0..4_000usize {
                let id = (p * 1_500 + r) % 6_000;
                let url = if id % 2 == 0 {
                    format!("k{id}") // inline <= 12 bytes
                } else {
                    format!("https://example.org/clickbench/resource/{id:08}")
                };
                let val = (id as i64) + 1;
                *expected.entry(url.clone()).or_insert(0) += val;
                urls.push(url);
                vals.push(val);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(urls)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let num_out = 4usize;
        let build_agg = || -> Result<Arc<AggregateExec>> {
            let scan: Arc<dyn ExecutionPlan> =
                TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
            let partial_gb = PhysicalGroupBy::new_single(vec![(
                col("url", &schema)?,
                "url".to_string(),
            )]);
            let sum_expr = Arc::new(
                AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                    .schema(Arc::clone(&schema))
                    .alias("s")
                    .build()?,
            );
            let partial = Arc::new(AggregateExec::try_new(
                AggregateMode::Partial,
                partial_gb,
                vec![Arc::clone(&sum_expr)],
                vec![None],
                scan,
                Arc::clone(&schema),
            )?);
            let ps = partial.schema();
            let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
                partial,
                Partitioning::Hash(vec![col("url", &ps)?], num_out),
            )?);
            let final_gb = PhysicalGroupBy::new_single(vec![(
                col("url", &ps)?,
                "url".to_string(),
            )]);
            Ok(Arc::new(AggregateExec::try_new(
                AggregateMode::FinalPartitioned,
                final_gb,
                vec![sum_expr],
                vec![None],
                repart,
                Arc::clone(&schema),
            )?))
        };

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        // 1. Verify variable-length Utf8View stays on StreamingTwoLevel (mode
        // == None) and produces exact results.
        let agg = build_agg()?;
        let (results, mode) = execute_and_observe_mode(&agg, &ctx, num_out).await?;
        assert_eq!(mode, None);
        let mut actual: HashMap<String, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let u = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                let s = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                assert_eq!(u.null_count(), 0);
                for i in 0..b.num_rows() {
                    let prev = actual.insert(u.value(i).to_string(), s.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);

        // 2. Verify exact `Partitioning::Hash([url], 4)` parity with
        // `RepartitionExec` when feeding a `PartitionMode::Partitioned`
        // `HashJoinExec` directly on the Utf8View key!
        let agg_for_join = build_agg()?;
        let probe_schema =
            Arc::new(Schema::new(vec![Field::new("rurl", DataType::Utf8View, false)]));
        let probe_urls: Vec<String> = expected.keys().cloned().collect();
        let probe_batch = RecordBatch::try_new(
            Arc::clone(&probe_schema),
            vec![Arc::new(StringViewArray::from(probe_urls))],
        )?;
        let probe_scan: Arc<dyn ExecutionPlan> = TestMemoryExec::try_new_exec(
            &[vec![probe_batch]],
            Arc::clone(&probe_schema),
            None,
        )?;
        let probe_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            probe_scan,
            Partitioning::Hash(vec![col("rurl", &probe_schema)?], num_out),
        )?);
        let join: Arc<dyn ExecutionPlan> = Arc::new(HashJoinExec::try_new(
            Arc::clone(&agg_for_join) as _,
            probe_repart,
            vec![(
                col("url", &agg_for_join.schema())?,
                col("rurl", &probe_schema)?,
            )],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            datafusion_common::NullEquality::NullEqualsNothing,
            false,
        )?);
        let coalesced: Arc<dyn ExecutionPlan> =
            Arc::new(CoalescePartitionsExec::new(join));
        let join_batches = collect(coalesced, ctx).await?;
        let mut joined: HashMap<String, i64> = HashMap::new();
        for b in join_batches {
            let u = b
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            let s = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
            for i in 0..b.num_rows() {
                joined.insert(u.value(i).to_string(), s.value(i));
            }
        }
        assert_eq!(joined, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_multi_col_int64_utf8view_spill_hash_parity() -> Result<()>
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("uid", DataType::Int64, false),
            Field::new("phrase", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<(i64, Option<String>), i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..4usize {
            let mut uids = Vec::with_capacity(4_000);
            let mut phrases = Vec::with_capacity(4_000);
            let mut vals = Vec::with_capacity(4_000);
            for r in 0..4_000usize {
                let id = (p * 2_000 + r) % 7_500;
                let uid = (id / 3) as i64;
                let phrase = if r % 97 == 0 {
                    None
                } else if id % 2 == 0 {
                    Some(format!("p{id}"))
                } else {
                    Some(format!("search-query-phrase-number-{id:08}"))
                };
                let val = (id % 17) as i64 + 1;
                *expected.entry((uid, phrase.clone())).or_insert(0) += val;
                uids.push(uid);
                phrases.push(phrase);
                vals.push(val);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(uids)),
                    Arc::new(StringViewArray::from_iter(phrases)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb = PhysicalGroupBy::new_single(vec![
            (col("uid", &schema)?, "uid".to_string()),
            (col("phrase", &schema)?, "phrase".to_string()),
        ]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("uid", &ps)?, col("phrase", &ps)?], 4),
        )?);
        let final_gb = PhysicalGroupBy::new_single(vec![
            (col("uid", &ps)?, "uid".to_string()),
            (col("phrase", &ps)?, "phrase".to_string()),
        ]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, None);

        let mut actual: HashMap<(i64, Option<String>), i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let uids = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let phrases = b
                    .column(1)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                let sums = b.column(2).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let phrase = if phrases.is_null(i) {
                        None
                    } else {
                        Some(phrases.value(i).to_string())
                    };
                    let prev = actual.insert((uids.value(i), phrase), sums.value(i));
                    assert!(
                        prev.is_none(),
                        "duplicate group key across in-memory and spilled chunks"
                    );
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_stratified_probe_sorted_prefix_activates_direct_radix()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("user_id", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // Simulate a sorted table (like ClickBench Q16): each of 8 partitions
        // has a sorted prefix of 4,096 rows containing only 100 distinct keys
        // (2.4% distinct on any single partition — single-worker prefix probing
        // would stay on StreamingTwoLevel!), but each partition covers a
        // disjoint stripe of user_ids so cross-worker stratified sampling
        // across 8 workers x 512 rows sees 800 / 4,096 = 19.5% >= 15% and
        // activates DirectRadix!
        let mut expected: HashMap<i64, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..8usize {
            let mut uids = Vec::with_capacity(4_096);
            let mut vals = Vec::with_capacity(4_096);
            let base = (p as i64) * 10_000;
            for r in 0..4_096usize {
                // First 512 rows hit all 100 keys in this stripe (~5x each);
                // remaining rows repeat those same 100 keys so a single
                // 4,096-row prefix has only 100 / 4,096 = 2.4% distinct keys.
                let uid = base + (r % 100) as i64;
                *expected.entry(uid).or_insert(0) += 1;
                uids.push(uid);
                vals.push(1);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(uids)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb = PhysicalGroupBy::new_single(vec![(
            col("user_id", &schema)?,
            "user_id".to_string(),
        )]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("c")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("user_id", &ps)?], 4),
        )?);
        let final_gb = PhysicalGroupBy::new_single(vec![(
            col("user_id", &ps)?,
            "user_id".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let uids = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let cs = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let prev = actual.insert(uids.value(i), cs.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_stratified_probe_empty_partitions_and_error_no_deadlock()
    -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));

        // 1. 8 input partitions where 6 are completely empty and 2 have data:
        //    must finish promptly without deadlocking waiting for 8 contributors.
        let mut expected: HashMap<i64, i64> = HashMap::new();
        let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 8];
        for p in [2usize, 6usize] {
            let mut ks = Vec::with_capacity(2_000);
            let mut vs = Vec::with_capacity(2_000);
            for r in 0..2_000usize {
                let k = (p * 2_000 + r) as i64;
                *expected.entry(k).or_insert(0) += 1;
                ks.push(k);
                vs.push(1);
            }
            partitions[p].push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("k", &ps)?], 4),
        )?);
        let final_gb =
            PhysicalGroupBy::new_single(vec![(col("k", &ps)?, "k".to_string())]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        let pool = Arc::new(FairSpillPool::new(64 * 1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, _mode) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            execute_and_observe_mode(&final_agg, &ctx, 4),
        )
        .await
        .expect("timed out — deadlock with empty partitions during stratified probe")?;

        let mut actual: HashMap<i64, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let ks = b.column(0).as_primitive::<arrow::datatypes::Int64Type>();
                let ss = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    actual.insert(ks.value(i), ss.value(i));
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);

        // 2. 8 input partitions where partition 0 errors mid-probe while
        //    siblings contribute samples: must propagate error cleanly without
        //    deadlocking or leaking reservations.
        #[derive(Debug)]
        struct FailingProbeExec {
            schema: SchemaRef,
            properties: Arc<PlanProperties>,
        }
        impl DisplayAs for FailingProbeExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut fmt::Formatter,
            ) -> fmt::Result {
                write!(f, "FailingProbeExec")
            }
        }
        impl ExecutionPlan for FailingProbeExec {
            fn name(&self) -> &str {
                "FailingProbeExec"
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
                if partition == 0 {
                    let s = futures::stream::once(async {
                        Err(DataFusionError::Execution(
                            "injected probe stream error".to_string(),
                        ))
                    });
                    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, s)))
                } else {
                    let ks = Int64Array::from_iter_values(
                        ((partition * 512) as i64)..(((partition + 1) * 512) as i64),
                    );
                    let vs = Int64Array::from(vec![1i64; 512]);
                    let batch = RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(ks), Arc::new(vs)],
                    )?;
                    let s = futures::stream::once(async move { Ok(batch) });
                    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, s)))
                }
            }
        }
        let err_props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(8),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        let err_input: Arc<dyn ExecutionPlan> = Arc::new(FailingProbeExec {
            schema: Arc::clone(&schema),
            properties: err_props,
        });
        let err_partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            PhysicalGroupBy::new_single(vec![(col("k", &schema)?, "k".to_string())]),
            vec![Arc::clone(&sum_expr)],
            vec![None],
            err_input,
            Arc::clone(&schema),
        )?);
        let eps = err_partial.schema();
        let err_repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            err_partial,
            Partitioning::Hash(vec![col("k", &eps)?], 4),
        )?);
        let err_final = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            PhysicalGroupBy::new_single(vec![(col("k", &eps)?, "k".to_string())]),
            vec![sum_expr],
            vec![None],
            err_repart,
            Arc::clone(&schema),
        )?);

        let err_res = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            execute_and_observe_mode(&err_final, &ctx, 4),
        )
        .await
        .expect("timed out — deadlock on worker error during stratified probe");
        assert!(err_res.is_err(), "expected worker error to propagate");
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn test_direct_radix_wide_fixed_width_bounded_slice_spill_under_tight_pool()
    -> Result<()> {
        use arrow::array::FixedSizeBinaryArray;

        // Wide 4 KiB FixedSizeBinary payloads across 2 partitions (512 rows
        // each = 4 MiB total payload) under a tight 1 MiB FairSpillPool:
        // enters DirectRadix and exercises byte-capped scatter slicing +
        // incremental spilling without OOMing or leaking reservations.
        const WIDTH: i32 = 4096;
        let schema = Arc::new(Schema::new(vec![
            Field::new("wide_key", DataType::FixedSizeBinary(WIDTH), false),
            Field::new("v", DataType::Int64, false),
        ]));

        let mut expected: HashMap<Vec<u8>, i64> = HashMap::new();
        let mut partitions = Vec::new();
        for p in 0..2usize {
            let mut keys: Vec<Vec<u8>> = Vec::with_capacity(512);
            let mut vals = Vec::with_capacity(512);
            for r in 0..512usize {
                let id = (p * 256 + r) % 600;
                let mut buf = vec![0u8; WIDTH as usize];
                buf[..8].copy_from_slice(&(id as u64).to_le_bytes());
                let val = (id as i64) + 1;
                *expected.entry(buf.clone()).or_insert(0) += val;
                keys.push(buf);
                vals.push(val);
            }
            let key_arr = FixedSizeBinaryArray::try_from_iter(keys.iter())?;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(key_arr), Arc::new(Int64Array::from(vals))],
            )?;
            partitions.push(vec![batch]);
        }

        let scan: Arc<dyn ExecutionPlan> =
            TestMemoryExec::try_new_exec(&partitions, Arc::clone(&schema), None)?;
        let partial_gb = PhysicalGroupBy::new_single(vec![(
            col("wide_key", &schema)?,
            "wide_key".to_string(),
        )]);
        let sum_expr = Arc::new(
            AggregateExprBuilder::new(sum_udaf(), vec![col("v", &schema)?])
                .schema(Arc::clone(&schema))
                .alias("s")
                .build()?,
        );
        let partial = Arc::new(AggregateExec::try_new(
            AggregateMode::Partial,
            partial_gb,
            vec![Arc::clone(&sum_expr)],
            vec![None],
            scan,
            Arc::clone(&schema),
        )?);
        let ps = partial.schema();
        let repart: Arc<dyn ExecutionPlan> = Arc::new(RepartitionExec::try_new(
            partial,
            Partitioning::Hash(vec![col("wide_key", &ps)?], 4),
        )?);
        let final_gb = PhysicalGroupBy::new_single(vec![(
            col("wide_key", &ps)?,
            "wide_key".to_string(),
        )]);
        let final_agg = Arc::new(AggregateExec::try_new(
            AggregateMode::FinalPartitioned,
            final_gb,
            vec![sum_expr],
            vec![None],
            repart,
            Arc::clone(&schema),
        )?);

        // Tight 1 MiB pool forces probe overflow + incremental byte-capped
        // scatter + spilling on wide 4 KiB fixed-width keys.
        let pool = Arc::new(FairSpillPool::new(1024 * 1024));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let ctx = Arc::new(TaskContext::default().with_runtime(runtime));

        let (results, mode) = execute_and_observe_mode(&final_agg, &ctx, 4).await?;
        assert_eq!(mode, Some(HubExecutionMode::DirectRadix));
        let spill_count = final_agg
            .metrics()
            .and_then(|m| m.spill_count())
            .unwrap_or(0);
        assert!(
            spill_count > 0,
            "expected wide fixed-width DirectRadix to spill under 1 MiB pool"
        );

        let mut actual: HashMap<Vec<u8>, i64> = HashMap::new();
        for batches in results {
            for b in batches {
                let keys = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .unwrap();
                let sums = b.column(1).as_primitive::<arrow::datatypes::Int64Type>();
                for i in 0..b.num_rows() {
                    let prev = actual.insert(keys.value(i).to_vec(), sums.value(i));
                    assert!(prev.is_none());
                }
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
