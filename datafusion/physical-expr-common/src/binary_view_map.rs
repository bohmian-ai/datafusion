// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`ArrowBytesViewMap`] and [`ArrowBytesViewSet`] for storing maps/sets of values from
//! `StringViewArray`/`BinaryViewArray`.
use crate::binary_map::{OutputType, single_null_buffer};
use arrow::array::cast::AsArray;
use arrow::array::{
    Array, ArrayRef, BinaryViewArray, BinaryViewBuilder, ByteView, StringViewBuilder,
    make_view,
};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::{BinaryViewType, ByteViewType, DataType, StringViewType};
use datafusion_common::hash_utils::RandomState;
use datafusion_common::hash_utils::create_hashes;
use datafusion_common::utils::proxy::VecAllocExt;
use datafusion_common::{Result, exec_err};
use std::fmt::Debug;
use std::sync::Arc;

/// HashSet optimized for storing string or binary values that can produce that
/// the final set as a `GenericBinaryViewArray` with minimal copies.
#[derive(Debug)]
pub struct ArrowBytesViewSet(ArrowBytesViewMap<()>);

impl ArrowBytesViewSet {
    /// Creates a set that does not pre-allocate its hash table.
    ///
    /// See [`ArrowBytesViewMap::new`] for when to prefer this over
    /// [`Self::with_capacity`].
    pub fn new(output_type: OutputType) -> Self {
        Self(ArrowBytesViewMap::new(output_type))
    }

    /// Creates a set with room for `map_capacity` entries.
    ///
    /// See [`ArrowBytesViewMap::with_capacity`].
    pub fn with_capacity(output_type: OutputType, map_capacity: usize) -> Self {
        Self(ArrowBytesViewMap::with_capacity(output_type, map_capacity))
    }

    /// Inserts each value from `values` into the set
    pub fn insert(&mut self, values: &ArrayRef) {
        fn make_payload_fn(_value: Option<&[u8]>) {}
        fn observe_payload_fn(_payload: ()) {}
        self.0
            .insert_if_new(values, make_payload_fn, observe_payload_fn);
    }

    /// Return the contents of this map and replace it with a new empty map with
    /// the same output type
    pub fn take(&mut self) -> Self {
        Self(self.0.take())
    }

    /// Converts this set into a `StringViewArray` or `BinaryViewArray`
    /// containing each distinct value that was interned.
    /// This is done without copying the values.
    pub fn into_state(self) -> ArrayRef {
        self.0.into_state()
    }

    /// Returns the total number of distinct values (including nulls) seen so far
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// returns the total number of distinct values (not including nulls) seen so far
    pub fn non_null_len(&self) -> usize {
        self.0.non_null_len()
    }

    /// Return the total size, in bytes, of memory used to store the data in
    /// this set, not including `self`
    pub fn size(&self) -> usize {
        self.0.size()
    }
}

/// Optimized map for storing Arrow "byte view" types (`StringView`, `BinaryView`)
/// values that can produce the set of keys on
/// output as `GenericBinaryViewArray` without copies.
///
/// Equivalent to `HashSet<String, V>` but with better performance if you need
/// to emit the keys as an Arrow `StringViewArray` / `BinaryViewArray`. For other
/// purposes it is the same as a `HashMap<String, V>`
///
/// # Generic Arguments
///
/// * `V`: payload type
///
/// # Description
///
/// This is a specialized HashMap with the following properties:
///
/// 1. Optimized for storing and emitting Arrow byte types  (e.g.
///    `StringViewArray` / `BinaryViewArray`) very efficiently by minimizing copying of
///    the string values themselves, both when inserting and when emitting the
///    final array.
///
/// 2. Retains the insertion order of entries in the final array. The values are
///    in the same order as they were inserted.
///
/// Note this structure can be used as a `HashSet` by specifying the value type
/// as `()`, as is done by [`ArrowBytesViewSet`].
///
/// This map is used by the special `COUNT DISTINCT` aggregate function to
/// store the distinct values, and by the `GROUP BY` operator to store
/// group values when they are a single string array.
/// Max size of the in-progress buffer before flushing to completed buffers
const BYTE_VIEW_MAX_BLOCK_SIZE: usize = 2 * 1024 * 1024;

/// Number of distinct non-null entries at which [`ArrowBytesViewMap`] promotes
/// from a single flat hash table to 256 radix-partitioned sub-tables.
const TWO_LEVEL_THRESHOLD: usize = 65_536;

/// Number of radix buckets used in two-level mode (top 8 hash bits).
const NUM_BUCKETS: usize = 256;

/// Bit shift to extract the top 8 bits of a 64-bit hash as a bucket index.
const BUCKET_SHIFT: u32 = 56;

/// Odd Fibonacci hashing multiplier used to remix a 64-bit hash for two-level
/// sub-tables so that hashbrown's top-7-bit H2 SIMD tag retains full entropy
/// after the top 8 bits select the radix bucket.
const TWO_LEVEL_HASH_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Extracts the radix bucket index (`0..256`) from the top 8 bits of `hash`.
#[inline]
fn two_level_bucket(hash: u64) -> usize {
    (hash >> BUCKET_SHIFT) as usize
}

/// Remixes `hash` with [`TWO_LEVEL_HASH_MIX`] so hashbrown's top-7-bit H2 SIMD
/// tag retains full entropy inside a two-level radix sub-table.
#[inline]
fn two_level_sub_hash(hash: u64) -> u64 {
    hash.wrapping_mul(TWO_LEVEL_HASH_MIX)
}

/// Issues a non-blocking read prefetch hint for `ptr` into L1 cache.
#[inline]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting architectural cache hint.
    unsafe {
        std::arch::x86_64::_mm_prefetch(
            ptr.cast::<i8>(),
            std::arch::x86_64::_MM_HINT_T0,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Lookahead distance (in rows) for prefetching two-level radix bucket
/// descriptors during batch probing.
const PREFETCH_DISTANCE: usize = 16;

/// Appends an out-of-line (`value.len() > 12`) byte slice into `in_progress`
/// (flushing to `completed` if it would exceed [`BYTE_VIEW_MAX_BLOCK_SIZE`]),
/// pushes its constructed `ByteView` onto `views`, and returns the `u128` view.
#[inline]
fn append_outlined_value(
    views: &mut Vec<u128>,
    in_progress: &mut Vec<u8>,
    completed: &mut Vec<Buffer>,
    value: &[u8],
) -> u128 {
    let len = value.len();
    debug_assert!(len > 12);
    if in_progress.len() + len > BYTE_VIEW_MAX_BLOCK_SIZE {
        let flushed = std::mem::replace(
            in_progress,
            Vec::with_capacity(BYTE_VIEW_MAX_BLOCK_SIZE.max(len)),
        );
        completed.push(Buffer::from_vec(flushed));
    }

    let buffer_index = completed.len() as u32;
    let offset = in_progress.len() as u32;
    in_progress.extend_from_slice(value);

    let view = make_view(value, buffer_index, offset);
    views.push(view);
    view
}

/// Non-zero 32-bit hash tag derived from `sub_hash` (`0` marks an empty slot in
/// [`RadixBucket`]).
#[inline]
fn bucket_tag(sub_hash: u64) -> u32 {
    let h = sub_hash as u32;
    if h == 0 { 1 } else { h }
}

/// Compact open-addressed slot stored in a [`RadixBucket`].
///
/// For `V = usize` (grouped aggregation), each slot is 16 bytes (4 slots per
/// 64-byte cache line), half the size of `hashbrown::HashTable<Entry<usize>>`.
/// For `V = ()` (`ArrowBytesViewSet`), each slot is 8 bytes.
#[derive(Clone, Copy)]
struct BucketSlot<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Non-zero 32-bit mixed hash tag (`0` denotes an empty slot).
    tag: u32,
    /// Index into `ArrowBytesViewMap::views` for this entry's `u128` view.
    view_idx: u32,
    /// Caller payload.
    payload: V,
}

/// Power-of-two linear-probing hash table used for each of the 256 radix
/// buckets in [`BytesViewTable::TwoLevel`].
///
/// Unlike `hashbrown::HashTable`, the backing slot slice and bitmask are owned
/// directly so [`Self::prefetch`] issues a real DRAM cache-line prefetch for
/// the exact target slot address rather than the L1-resident bucket descriptor.
struct RadixBucket<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    slots: Vec<BucketSlot<V>>,
    mask: usize,
    len: usize,
    grow_at: usize,
}

impl<V> RadixBucket<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Minimum power-of-two slot count for an allocated bucket.
    const MIN_SLOTS: usize = 16;

    /// Creates a bucket pre-sized for at least `min_entries` entries at <= 62.5%
    /// load factor.
    fn with_capacity(min_entries: usize) -> Self {
        let needed_slots = min_entries
            .saturating_mul(8)
            .div_ceil(5)
            .max(Self::MIN_SLOTS)
            .next_power_of_two();
        let empty = BucketSlot {
            tag: 0,
            view_idx: 0,
            payload: V::default(),
        };
        Self {
            slots: vec![empty; needed_slots],
            mask: needed_slots - 1,
            len: 0,
            grow_at: (needed_slots * 5) / 8,
        }
    }

    /// Returns the number of slot entries currently allocated.
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the heap allocation size in bytes.
    #[inline]
    fn allocation_size(&self) -> usize {
        self.slots.capacity() * size_of::<BucketSlot<V>>()
    }

    /// Prefetches the exact DRAM cache line containing the initial probe slot
    /// for `sub_hash`.
    #[inline]
    fn prefetch(&self, sub_hash: u64) {
        let tag = bucket_tag(sub_hash);
        let idx = (tag as usize) & self.mask;
        // SAFETY: `self.slots` is always non-empty (`>= MIN_SLOTS`) and
        // `idx <= self.mask == self.slots.len() - 1`.
        prefetch_read(unsafe { self.slots.as_ptr().add(idx) });
    }

    /// Probes for `tag` and `eq(view_idx)`, returning `Ok(payload)` on hit or
    /// `Err(empty_slot_idx)` on miss.
    #[inline]
    fn probe(&self, tag: u32, mut eq: impl FnMut(u32) -> bool) -> Result<V, usize> {
        let mut idx = (tag as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`, and the invariant
            // `self.len < self.grow_at < self.slots.len()` guarantees an empty
            // slot (`tag == 0`) is always reachable.
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.tag == 0 {
                return Err(idx);
            }
            if slot.tag == tag && eq(slot.view_idx) {
                return Ok(slot.payload);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Inserts a new entry directly at `empty_idx` (returned by [`Self::probe`])
    /// and doubles the slot array if the load factor reaches 62.5%.
    #[inline]
    fn insert_at(&mut self, empty_idx: usize, tag: u32, view_idx: u32, payload: V) {
        debug_assert_ne!(tag, 0);
        debug_assert_eq!(self.slots[empty_idx].tag, 0);
        // SAFETY: `empty_idx` was returned by `probe` and is `< self.slots.len()`.
        unsafe {
            *self.slots.get_unchecked_mut(empty_idx) = BucketSlot {
                tag,
                view_idx,
                payload,
            };
        }
        self.len += 1;
        if self.len >= self.grow_at {
            self.grow();
        }
    }

    /// Inserts a known-unique entry (used during promotion from single-level
    /// mode) without running key equality checks.
    #[inline]
    fn insert_unique(&mut self, tag: u32, view_idx: u32, payload: V) {
        debug_assert_ne!(tag, 0);
        let mut idx = (tag as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.tag == 0 {
                *slot = BucketSlot {
                    tag,
                    view_idx,
                    payload,
                };
                break;
            }
            idx = (idx + 1) & self.mask;
        }
        self.len += 1;
        if self.len >= self.grow_at {
            self.grow();
        }
    }

    /// Doubles the slot array and re-distributes occupied slots using their
    /// stored 32-bit `tag` without rehashing any string bytes.
    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(Self::MIN_SLOTS);
        let new_mask = new_cap - 1;
        let empty = BucketSlot {
            tag: 0,
            view_idx: 0,
            payload: V::default(),
        };
        let mut new_slots = vec![empty; new_cap];
        for slot in &self.slots {
            if slot.tag != 0 {
                let mut idx = (slot.tag as usize) & new_mask;
                while new_slots[idx].tag != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = *slot;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.grow_at = (new_cap * 5) / 8;
    }
}

/// Result of a single-probe lookup into [`BytesViewTable`].
enum BytesViewEntry<'a, V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// An equal entry was already present; holds its payload.
    Occupied(V),
    /// No matching entry was found in single-level mode with spare capacity;
    /// holds the vacant slot for direct insertion without re-probing.
    VacantSingle {
        vacant: hashbrown::hash_table::VacantEntry<'a, Entry<V>>,
    },
    /// No matching entry was found in two-level mode; holds the exact empty
    /// slot index inside `bucket` for direct insertion without re-probing.
    VacantTwoLevel {
        bucket: &'a mut RadixBucket<V>,
        slot_idx: usize,
        tag: u32,
        len: &'a mut usize,
    },
    /// No matching entry was found, and the single-level table was at its exact
    /// capacity boundary (so `find` was used to avoid growing on a hit).
    MissNeedsGrow,
}

impl<V> BytesViewEntry<'_, V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Inserts `entry` into this vacant slot without re-probing the hash table.
    ///
    /// Returns `true` if the table is in single-level mode and the caller should
    /// check [`BytesViewTable::maybe_promote`].
    ///
    /// # Panics
    ///
    /// Panics if called on [`Self::Occupied`] or [`Self::MissNeedsGrow`].
    #[inline]
    fn insert_vacant(self, entry: Entry<V>) -> bool {
        match self {
            Self::VacantSingle { vacant } => {
                vacant.insert(entry);
                true
            }
            Self::VacantTwoLevel {
                bucket,
                slot_idx,
                tag,
                len,
            } => {
                bucket.insert_at(slot_idx, tag, entry.view_idx, entry.payload);
                *len += 1;
                false
            }
            Self::Occupied(_) | Self::MissNeedsGrow => {
                unreachable!("insert_vacant called on non-vacant entry")
            }
        }
    }
}

/// Adaptive single-level / two-level radix-partitioned hash table backing
/// [`ArrowBytesViewMap`].
///
/// Low-cardinality workloads stay on a single [`hashbrown::hash_table::HashTable`]
/// with zero extra indirection. Once the entry count reaches
/// [`TWO_LEVEL_THRESHOLD`], entries are partitioned into [`NUM_BUCKETS`]
/// compact linear-probing [`RadixBucket`] sub-tables by the top 8 bits of their
/// hash, cutting hash-table footprint in half and enabling real DRAM slot
/// prefetching during batch probing.
enum BytesViewTable<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Single flat hash table used below [`TWO_LEVEL_THRESHOLD`].
    Single(hashbrown::hash_table::HashTable<Entry<V>>),
    /// 256 compact radix-partitioned sub-tables indexed by the top 8 bits of `hash`.
    TwoLevel {
        buckets: Box<[RadixBucket<V>; NUM_BUCKETS]>,
        len: usize,
    },
}

impl<V> BytesViewTable<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Creates a single-level table pre-allocated for `capacity` entries.
    fn with_capacity(capacity: usize) -> Self {
        Self::Single(hashbrown::hash_table::HashTable::with_capacity(capacity))
    }

    /// Returns the total number of entries across all tables.
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Single(table) => table.len(),
            Self::TwoLevel { len, .. } => *len,
        }
    }

    /// Returns `true` if no entries are stored.
    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the total slot capacity across all underlying tables.
    #[cfg(test)]
    fn capacity(&self) -> usize {
        match self {
            Self::Single(table) => table.capacity(),
            Self::TwoLevel { buckets, .. } => {
                buckets.iter().map(RadixBucket::capacity).sum()
            }
        }
    }

    /// Returns `true` if the table has promoted to two-level radix mode.
    #[cfg(test)]
    fn is_two_level(&self) -> bool {
        matches!(self, Self::TwoLevel { .. })
    }

    /// Returns the total heap allocation size in bytes.
    fn allocation_size(&self) -> usize {
        match self {
            Self::Single(table) => table.allocation_size(),
            Self::TwoLevel { buckets, .. } => {
                size_of::<[RadixBucket<V>; NUM_BUCKETS]>()
                    + buckets.iter().map(RadixBucket::allocation_size).sum::<usize>()
            }
        }
    }

    /// Prefetches the exact DRAM slot cache line for `hash` when in two-level mode.
    #[inline]
    fn prefetch(&self, hash: u64) {
        if let Self::TwoLevel { buckets, .. } = self {
            buckets[two_level_bucket(hash)].prefetch(two_level_sub_hash(hash));
        }
    }

    /// Probes the table once for `hash`, returning either the existing payload
    /// or a vacant handle that inserts directly without re-probing.
    ///
    /// `eq_single` checks equality against an [`Entry`] in single-level mode;
    /// `eq_two_level` checks equality against a `view_idx` into
    /// `ArrowBytesViewMap::views` in two-level mode.
    #[inline]
    fn entry(
        &mut self,
        hash: u64,
        eq_single: impl FnMut(&Entry<V>) -> bool,
        eq_two_level: impl FnMut(u32) -> bool,
    ) -> BytesViewEntry<'_, V> {
        match self {
            Self::Single(table) => {
                if table.len() < table.capacity() {
                    match table.entry(hash, eq_single, |h| h.hash) {
                        hashbrown::hash_table::Entry::Occupied(occ) => {
                            BytesViewEntry::Occupied(occ.get().payload)
                        }
                        hashbrown::hash_table::Entry::Vacant(vacant) => {
                            BytesViewEntry::VacantSingle { vacant }
                        }
                    }
                } else if let Some(found) = table.find(hash, eq_single) {
                    BytesViewEntry::Occupied(found.payload)
                } else {
                    BytesViewEntry::MissNeedsGrow
                }
            }
            Self::TwoLevel { buckets, len } => {
                let sub_hash = two_level_sub_hash(hash);
                let tag = bucket_tag(sub_hash);
                let bucket = &mut buckets[two_level_bucket(hash)];
                match bucket.probe(tag, eq_two_level) {
                    Ok(payload) => BytesViewEntry::Occupied(payload),
                    Err(slot_idx) => BytesViewEntry::VacantTwoLevel {
                        bucket,
                        slot_idx,
                        tag,
                        len,
                    },
                }
            }
        }
    }

    /// Inserts a unique entry after a [`BytesViewEntry::MissNeedsGrow`] probe,
    /// growing the target table and promoting to two-level mode at
    /// [`TWO_LEVEL_THRESHOLD`].
    #[inline]
    fn insert_unique(&mut self, hash: u64, entry: Entry<V>) {
        match self {
            Self::Single(table) => {
                table.insert_unique(hash, entry, |h| h.hash);
                if table.len() >= TWO_LEVEL_THRESHOLD {
                    self.promote_to_two_level();
                }
            }
            Self::TwoLevel { buckets, len } => {
                let tag = bucket_tag(two_level_sub_hash(hash));
                let bucket = &mut buckets[two_level_bucket(hash)];
                bucket.insert_unique(tag, entry.view_idx, entry.payload);
                *len += 1;
            }
        }
    }

    /// Promotes from single-level to two-level mode if the entry count has
    /// reached [`TWO_LEVEL_THRESHOLD`].
    #[inline]
    fn maybe_promote(&mut self) {
        if let Self::Single(table) = self
            && table.len() >= TWO_LEVEL_THRESHOLD
        {
            self.promote_to_two_level();
        }
    }

    /// Migrates all entries from the single flat table into 256 compact
    /// [`RadixBucket`]s.
    #[cold]
    fn promote_to_two_level(&mut self) {
        let old = std::mem::replace(
            self,
            Self::Single(hashbrown::hash_table::HashTable::new()),
        );
        let Self::Single(mut table) = old else {
            *self = old;
            return;
        };

        let len = table.len();
        let per_bucket_cap = (len / NUM_BUCKETS).max(RadixBucket::<V>::MIN_SLOTS);
        let mut buckets_vec = Vec::with_capacity(NUM_BUCKETS);
        for _ in 0..NUM_BUCKETS {
            buckets_vec.push(RadixBucket::with_capacity(per_bucket_cap));
        }
        let mut buckets: Box<[RadixBucket<V>; NUM_BUCKETS]> = buckets_vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("NUM_BUCKETS buckets constructed");

        for entry in table.drain() {
            let bucket = &mut buckets[two_level_bucket(entry.hash)];
            let tag = bucket_tag(two_level_sub_hash(entry.hash));
            bucket.insert_unique(tag, entry.view_idx, entry.payload);
        }

        *self = Self::TwoLevel { buckets, len };
    }
}

pub struct ArrowBytesViewMap<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Should the output be StringView or BinaryView?
    output_type: OutputType,
    /// Underlying hash set for each distinct value
    map: BytesViewTable<V>,
    /// Hash table capacity to re-create the map with in [`Self::take`], so a
    /// map built with [`Self::with_capacity`] keeps its pre-allocation when it
    /// is emptied and reused
    initial_map_capacity: usize,

    /// Views for all stored values (in insertion order)
    views: Vec<u128>,
    /// In-progress buffer for out-of-line string data
    in_progress: Vec<u8>,
    /// Completed buffers containing string data
    completed: Vec<Buffer>,

    /// random state used to generate hashes
    random_state: RandomState,
    /// buffer that stores hash values (reused across batches to save allocations)
    hashes_buffer: Vec<u64>,
    /// `(payload, null_index)` for the 'null' value, if any
    /// NOTE null_index is the logical index in the final array, not the index
    /// in the buffer
    null: Option<(V, usize)>,
}

/// The size, in number of entries, of the hash table pre-allocated by
/// [`ArrowBytesViewMap::with_capacity`]. It is a warm up size for maps that go
/// on to hold many values, not a bound on what the map can hold.
pub const INITIAL_MAP_CAPACITY: usize = 512;

impl<V> ArrowBytesViewMap<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// Creates a map that does not pre-allocate its hash table.
    ///
    /// Use this when maps are created in large numbers and most of them stay
    /// small, such as the per group `COUNT(DISTINCT)` accumulators that
    /// `GroupsAccumulatorAdapter` creates one of per group. There the
    /// pre-allocation dwarfs the values the map actually holds.
    pub fn new(output_type: OutputType) -> Self {
        Self::with_capacity(output_type, 0)
    }

    /// Creates a map whose hash table is pre-allocated for `map_capacity`
    /// entries.
    ///
    /// Use this for the few long lived maps that are each expected to hold many
    /// values, such as the single map backing a `GROUP BY` on one string
    /// column. The capacity is preserved across [`Self::take`].
    pub fn with_capacity(output_type: OutputType, map_capacity: usize) -> Self {
        Self {
            output_type,
            map: BytesViewTable::with_capacity(map_capacity),
            initial_map_capacity: map_capacity,
            views: Vec::new(),
            in_progress: Vec::new(),
            completed: Vec::new(),
            random_state: RandomState::default(),
            hashes_buffer: vec![],
            null: None,
        }
    }

    /// Return the contents of this map and replace it with a new empty map with
    /// the same output type
    pub fn take(&mut self) -> Self {
        let mut new_self =
            Self::with_capacity(self.output_type, self.initial_map_capacity);
        std::mem::swap(self, &mut new_self);
        new_self
    }

    /// Empties this map and releases every allocation it holds, so
    /// [`Self::size`] drops to approximately zero.
    ///
    /// This is the difference from [`Self::take`]: `take` restores the capacity
    /// the map was configured with so the emptied map stays warm for continued
    /// use, which is what emitting wants, whereas here the point is to hand the
    /// memory back, as before spilling or before a downstream sort. The
    /// configured capacity is remembered, so the next [`Self::take`] warms the
    /// map up again.
    pub fn clear_and_release(&mut self) {
        let mut released = Self::with_capacity(self.output_type, 0);
        released.initial_map_capacity = self.initial_map_capacity;
        *self = released;
    }

    /// Inserts each value from `values` into the map, invoking `payload_fn` for
    /// each value if *not* already present, deferring the allocation of the
    /// payload until it is needed.
    ///
    /// Note that this is different than a normal map that would replace the
    /// existing entry
    ///
    /// # Arguments:
    ///
    /// `values`: array whose values are inserted
    ///
    /// `make_payload_fn`:  invoked for each value that is not already present
    /// to create the payload, in order of the values in `values`
    ///
    /// `observe_payload_fn`: invoked once, for each value in `values`, that was
    /// already present in the map, with corresponding payload value.
    ///
    /// # Returns
    ///
    /// The payload value for the entry, either the existing value or
    /// the newly inserted value
    ///
    /// # Safety:
    ///
    /// Note that `make_payload_fn` and `observe_payload_fn` are only invoked
    /// with valid values from `values`, not for the `NULL` value.
    pub fn insert_if_new<MP, OP>(
        &mut self,
        values: &ArrayRef,
        make_payload_fn: MP,
        mut observe_payload_fn: OP,
    ) where
        MP: FnMut(Option<&[u8]>) -> V,
        OP: FnMut(V),
    {
        self.insert_if_new_with_limit(values, None, make_payload_fn, |maybe_payload| {
            observe_payload_fn(
                maybe_payload.expect("unbounded insert_if_new always produces a payload"),
            );
        });
    }

    /// Inserts values from `values` into the map while capping the total number
    /// of distinct stored entries (including `NULL`) at `max_entries`.
    ///
    /// Once `self.len() >= max_entries`, rows matching an existing key invoke
    /// `observe_payload_fn(Some(payload))` while unseen keys invoke
    /// `observe_payload_fn(None)` without inserting into the map.
    ///
    /// # Panics
    ///
    /// Panics if `values.data_type()` does not match `self.output_type`.
    pub fn insert_if_new_limited<MP, OP>(
        &mut self,
        values: &ArrayRef,
        max_entries: usize,
        make_payload_fn: MP,
        observe_payload_fn: OP,
    ) where
        MP: FnMut(Option<&[u8]>) -> V,
        OP: FnMut(Option<V>),
    {
        self.insert_if_new_with_limit(
            values,
            Some(max_entries),
            make_payload_fn,
            observe_payload_fn,
        );
    }

    /// Dispatches [`Self::insert_if_new`] and [`Self::insert_if_new_limited`] to
    /// the typed `ByteViewType` implementation.
    fn insert_if_new_with_limit<MP, OP>(
        &mut self,
        values: &ArrayRef,
        max_entries: Option<usize>,
        make_payload_fn: MP,
        observe_payload_fn: OP,
    ) where
        MP: FnMut(Option<&[u8]>) -> V,
        OP: FnMut(Option<V>),
    {
        // Sanity check array type
        match self.output_type {
            OutputType::BinaryView => {
                assert!(matches!(values.data_type(), DataType::BinaryView));
                self.insert_if_new_inner::<MP, OP, BinaryViewType>(
                    values,
                    max_entries,
                    make_payload_fn,
                    observe_payload_fn,
                )
            }
            OutputType::Utf8View => {
                assert!(matches!(values.data_type(), DataType::Utf8View));
                self.insert_if_new_inner::<MP, OP, StringViewType>(
                    values,
                    max_entries,
                    make_payload_fn,
                    observe_payload_fn,
                )
            }
            _ => unreachable!("Utf8/Binary should use `ArrowBytesSet`"),
        }
    }

    /// Generic version of [`Self::insert_if_new`] that handles `ByteViewType`
    /// (both StringView and BinaryView)
    ///
    /// Note this is the only function that is generic on [`ByteViewType`], which
    /// avoids having to template the entire structure,  making the code
    /// simpler and understand and reducing code bloat due to duplication.
    ///
    /// See comments on `insert_if_new` for more details
    fn insert_if_new_inner<MP, OP, B>(
        &mut self,
        values: &ArrayRef,
        max_entries: Option<usize>,
        mut make_payload_fn: MP,
        mut observe_payload_fn: OP,
    ) where
        MP: FnMut(Option<&[u8]>) -> V,
        OP: FnMut(Option<V>),
        B: ByteViewType,
    {
        // step 1: compute hashes
        let batch_hashes = &mut self.hashes_buffer;
        batch_hashes.clear();
        batch_hashes.resize(values.len(), 0);
        create_hashes([values], &self.random_state, batch_hashes)
            // hash is supported for all types and create_hashes only
            // returns errors for unsupported types
            .unwrap();

        // step 2: insert each value into the set, if not already present
        let values = values.as_byte_view::<B>();

        // Get raw views buffer for direct comparison
        let input_views = values.views();

        // Ensure lengths are equivalent
        assert_eq!(values.len(), self.hashes_buffer.len());

        for i in 0..values.len() {
            if let Some(&next_hash) = self.hashes_buffer.get(i + PREFETCH_DISTANCE) {
                self.map.prefetch(next_hash);
            }

            let view_u128 = input_views[i];
            let hash = self.hashes_buffer[i];

            // handle null value via validity bitmap check
            if values.is_null(i) {
                let maybe_payload = if let Some(&(payload, _offset)) = self.null.as_ref() {
                    Some(payload)
                } else if max_entries.is_some_and(|limit| self.views.len() >= limit) {
                    None
                } else {
                    let payload = make_payload_fn(None);
                    let null_index = self.views.len();
                    self.views.push(0);
                    self.null = Some((payload, null_index));
                    Some(payload)
                };
                observe_payload_fn(maybe_payload);
                continue;
            }

            // Extract length from the view (first 4 bytes of u128 in little-endian)
            let len = view_u128 as u32;

            // Single-probe lookup: probe once and reuse the vacant slot on miss.
            let entry = {
                let completed = &self.completed;
                let in_progress = &self.in_progress;
                let stored_views = &self.views;

                let views_match = |stored_view: u128| -> bool {
                    // Fast path: inline strings can be compared directly.
                    if len <= 12 {
                        return stored_view == view_u128;
                    }

                    // For outlined strings: compare both length (bits 0..32) and
                    // 4-byte prefix (bits 32..64) in one 64-bit comparison before
                    // touching out-of-line memory.
                    if (stored_view as u64) != (view_u128 as u64) {
                        return false;
                    }

                    // Length and prefix matched - compare full bytes.
                    let byte_view = ByteView::from(stored_view);
                    let stored_len = byte_view.length as usize;
                    let buffer_index = byte_view.buffer_index as usize;
                    let offset = byte_view.offset as usize;

                    let stored_value = if buffer_index < completed.len() {
                        &completed[buffer_index].as_slice()[offset..offset + stored_len]
                    } else {
                        &in_progress[offset..offset + stored_len]
                    };
                    let input_value: &[u8] = values.value(i).as_ref();
                    stored_value == input_value
                };

                self.map.entry(
                    hash,
                    |header| header.hash == hash && views_match(header.view),
                    |view_idx| {
                        // SAFETY: `view_idx` was recorded when pushing onto `self.views`.
                        let stored_view =
                            unsafe { *stored_views.get_unchecked(view_idx as usize) };
                        views_match(stored_view)
                    },
                )
            };

            let maybe_payload = match entry {
                BytesViewEntry::Occupied(payload) => Some(payload),
                vacant => {
                    if max_entries.is_some_and(|limit| self.views.len() >= limit) {
                        None
                    } else {
                        let view_idx = u32::try_from(self.views.len())
                            .expect("ArrowBytesViewMap distinct views fit in u32");
                        // No existing value; append view and insert directly into the vacant slot.
                        let (new_view, payload) = if len <= 12 {
                            // Inline path: bytes are already packed in view_u128.
                            // The inline ByteView format is [len:u32 LE][data:12 bytes zero-padded],
                            // so extracting bytes from the u128 avoids a round-trip through
                            // values.value(i) (which reads the views buffer and returns the same slice).
                            let view_bytes = view_u128.to_le_bytes();
                            let value = &view_bytes[4..4 + len as usize];
                            let payload = make_payload_fn(Some(value));
                            self.views.push(view_u128);
                            (view_u128, payload)
                        } else {
                            let value: &[u8] = values.value(i).as_ref();
                            let payload = make_payload_fn(Some(value));
                            let new_view = append_outlined_value(
                                &mut self.views,
                                &mut self.in_progress,
                                &mut self.completed,
                                value,
                            );
                            (new_view, payload)
                        };

                        let new_header = Entry {
                            view: new_view,
                            hash,
                            view_idx,
                            payload,
                        };

                        match vacant {
                            BytesViewEntry::MissNeedsGrow => {
                                self.map.insert_unique(hash, new_header);
                            }
                            vacant => {
                                let check_promote = vacant.insert_vacant(new_header);
                                if check_promote {
                                    self.map.maybe_promote();
                                }
                            }
                        }
                        Some(payload)
                    }
                }
            };
            observe_payload_fn(maybe_payload);
        }
    }

    /// Returns the bytes for the key at `index`, irrespective of nullness.
    fn key(&self, index: usize) -> &[u8] {
        let view = &self.views[index];
        let byte_view = ByteView::from(*view);
        let length = byte_view.length as usize;
        if length <= 12 {
            // SAFETY: `view` is a valid inline view with `length` bytes.
            unsafe { BinaryViewArray::inline_value(view, length) }
        } else {
            let buffer_index = byte_view.buffer_index as usize;
            let offset = byte_view.offset as usize;
            if buffer_index < self.completed.len() {
                &self.completed[buffer_index][offset..offset + length]
            } else {
                &self.in_progress[offset..offset + length]
            }
        }
    }

    /// Converts this set into a `StringViewArray`, or `BinaryViewArray`,
    /// containing each distinct value
    /// that was inserted. This is done without copying the values.
    ///
    /// The values are guaranteed to be returned in the same order in which
    /// they were first seen.
    pub fn into_state(mut self) -> ArrayRef {
        // Flush any remaining in-progress buffer
        if !self.in_progress.is_empty() {
            let flushed = std::mem::take(&mut self.in_progress);
            self.completed.push(Buffer::from_vec(flushed));
        }

        // Build null buffer if we have any nulls
        let null_buffer = match self.null {
            Some((_payload, index)) => Some(single_null_buffer(self.views.len(), index)),
            None => None,
        };

        let views = ScalarBuffer::from(self.views);
        let array = unsafe {
            BinaryViewArray::new_unchecked(views, self.completed.into(), null_buffer)
        };

        match self.output_type {
            OutputType::BinaryView => Arc::new(array),
            OutputType::Utf8View => {
                // SAFETY: all input was valid utf8
                let array = unsafe { array.to_string_view_unchecked() };
                Arc::new(array)
            }
            _ => unreachable!("Utf8/Binary should use `ArrowBytesMap`"),
        }
    }

    /// Copies keys at `indices` into an array without changing this map.
    ///
    /// Keys are returned in index order, and duplicate indices are supported.
    pub fn keys<I>(&self, indices: I) -> Result<ArrayRef>
    where
        I: IntoIterator<Item = usize>,
    {
        let indices = indices.into_iter();
        let capacity = indices.size_hint().0;
        let num_keys = self.views.len();
        let null_index = self.null.map(|(_, index)| index);

        macro_rules! build_keys {
            ($builder:ty, $value:expr) => {{
                let mut builder = <$builder>::with_capacity(capacity);
                for index in indices {
                    if index >= num_keys {
                        return exec_err!(
                            "Key index {index} is out of bounds for {num_keys} keys"
                        );
                    }
                    if null_index == Some(index) {
                        builder.append_null();
                    } else {
                        builder.append_value($value(self.key(index)));
                    }
                }
                Arc::new(builder.finish()) as ArrayRef
            }};
        }

        Ok(match self.output_type {
            OutputType::BinaryView => build_keys!(BinaryViewBuilder, |value| value),
            OutputType::Utf8View => build_keys!(StringViewBuilder, |value| unsafe {
                // Inputs to an Utf8View map are validated UTF-8.
                std::str::from_utf8_unchecked(value)
            }),
            _ => unreachable!("Utf8/Binary should use `ArrowBytesMap`"),
        })
    }

    /// Total number of entries (including null, if present)
    pub fn len(&self) -> usize {
        self.non_null_len() + self.null.map(|_| 1).unwrap_or(0)
    }

    /// Is the set empty?
    pub fn is_empty(&self) -> bool {
        self.map.is_empty() && self.null.is_none()
    }

    /// Number of non null entries
    pub fn non_null_len(&self) -> usize {
        self.map.len()
    }

    /// Return the total size, in bytes, of memory used to store the data in
    /// this set, not including `self` or input-array buffers.
    pub fn size(&self) -> usize {
        // All fields below own their allocations. Count retained capacity rather
        // than used length because this value drives memory accounting.
        //
        // `HashTable::allocation_size` reports the whole hashbrown allocation,
        // which is the entry array plus the control bytes plus the trailing
        // group, so it is larger than `capacity() * size_of::<Entry<V>>()`. It
        // is a constant time layout calculation, not a walk of the table.
        let map_size = self.map.allocation_size();
        let views_size = self.views.allocated_size();
        let in_progress_size = self.in_progress.allocated_size();
        let completed_size = self.completed.allocated_size()
            + self.completed.iter().map(Buffer::capacity).sum::<usize>();

        map_size
            + views_size
            + in_progress_size
            + completed_size
            + self.hashes_buffer.allocated_size()
    }
}

impl<V> Debug for ArrowBytesViewMap<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrowBytesMap")
            .field("map", &"<map>")
            .field("map_allocation_size", &self.map.allocation_size())
            .field("views_len", &self.views.len())
            .field("completed_buffers", &self.completed.len())
            .field("random_state", &self.random_state)
            .field("hashes_buffer", &self.hashes_buffer)
            .finish()
    }
}

/// Entry in the hash table -- see [`ArrowBytesViewMap`] for more details
///
/// Stores the view pointing to our internal buffers, eliminating the need
/// for a separate builder index. For inline strings (<=12 bytes), the view
/// contains the entire value. For out-of-line strings, the view contains
/// buffer_index and offset pointing directly to our storage.
#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
struct Entry<V>
where
    V: Debug + PartialEq + Eq + Clone + Copy + Default,
{
    /// The u128 view pointing to our internal buffers. For inline strings,
    /// this contains the complete value. For larger strings, this contains
    /// the buffer_index/offset into our completed/in_progress buffers.
    view: u128,

    hash: u64,

    /// Index into `ArrowBytesViewMap::views` for this entry's `u128` view.
    view_idx: u32,

    /// value stored by the entry
    payload: V,
}

#[cfg(test)]
mod tests {
    use arrow::array::{GenericByteViewArray, StringViewArray};
    use datafusion_common::HashMap;
    use std::mem::size_of;

    use super::*;

    // asserts that the set contains the expected strings, in the same order
    fn assert_set(set: ArrowBytesViewSet, expected: &[Option<&str>]) {
        let strings = set.into_state();
        let strings = strings.as_string_view();
        let state = strings.into_iter().collect::<Vec<_>>();
        assert_eq!(state, expected);
    }

    #[test]
    fn string_view_set_empty() {
        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let array: ArrayRef = Arc::new(StringViewArray::new_null(0));
        set.insert(&array);
        assert_eq!(set.len(), 0);
        assert_eq!(set.non_null_len(), 0);
        assert_set(set, &[]);
    }

    #[test]
    fn string_view_set_one_null() {
        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let array: ArrayRef = Arc::new(StringViewArray::new_null(1));
        set.insert(&array);
        assert_eq!(set.len(), 1);
        assert_eq!(set.non_null_len(), 0);
        assert_set(set, &[None]);
    }

    #[test]
    fn string_view_set_many_null() {
        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let array: ArrayRef = Arc::new(StringViewArray::new_null(11));
        set.insert(&array);
        assert_eq!(set.len(), 1);
        assert_eq!(set.non_null_len(), 0);
        assert_set(set, &[None]);
    }

    #[test]
    fn test_string_view_set_basic() {
        // basic test for mixed small and large string values
        let values = GenericByteViewArray::from(vec![
            Some("a"),
            Some("b"),
            Some("CXCCCCCCCCAABB"), // 14 bytes
            Some(""),
            Some("cbcxx"), // 5 bytes
            None,
            Some("AAAAAAAA"),     // 8 bytes
            Some("BBBBBQBBBAAA"), // 12 bytes
            Some("a"),
            Some("cbcxx"),
            Some("b"),
            Some("cbcxx"),
            Some(""),
            None,
            Some("BBBBBQBBBAAA"),
            Some("BBBBBQBBBAAA"),
            Some("AAAAAAAA"),
            Some("CXCCCCCCCCAABB"),
        ]);

        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let array: ArrayRef = Arc::new(values);
        set.insert(&array);
        // values mut appear be in the order they were inserted
        assert_set(
            set,
            &[
                Some("a"),
                Some("b"),
                Some("CXCCCCCCCCAABB"),
                Some(""),
                Some("cbcxx"),
                None,
                Some("AAAAAAAA"),
                Some("BBBBBQBBBAAA"),
            ],
        );
    }

    #[test]
    fn test_string_set_non_utf8() {
        // basic test for mixed small and large string values
        let values = GenericByteViewArray::from(vec![
            Some("a"),
            Some("✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥"),
            Some("🔥"),
            Some("✨✨✨"),
            Some("foobarbaz"),
            Some("🔥"),
            Some("✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥"),
        ]);

        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let array: ArrayRef = Arc::new(values);
        set.insert(&array);
        // strings mut appear be in the order they were inserted
        assert_set(
            set,
            &[
                Some("a"),
                Some("✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥✨🔥"),
                Some("🔥"),
                Some("✨✨✨"),
                Some("foobarbaz"),
            ],
        );
    }

    // Test use of binary output type
    #[test]
    fn test_binary_set() {
        let v: Vec<Option<&[u8]>> = vec![
            Some(b"a"),
            Some(b"CXCCCCCCCCCCCCC"),
            None,
            Some(b"CXCCCCCCCCCCCCC"),
        ];
        let values: ArrayRef = Arc::new(BinaryViewArray::from(v));

        let expected: Vec<Option<&[u8]>> =
            vec![Some(b"a"), Some(b"CXCCCCCCCCCCCCC"), None];
        let expected: ArrayRef = Arc::new(GenericByteViewArray::from(expected));

        let mut set = ArrowBytesViewSet::new(OutputType::BinaryView);
        set.insert(&values);
        assert_eq!(&set.into_state(), &expected);
    }

    // inserting strings into the set does not increase reported memory
    #[test]
    fn test_string_set_memory_usage() {
        let strings1 = StringViewArray::from(vec![
            Some("a"),
            Some("b"),
            Some("CXCCCCCCCCCCC"), // 13 bytes
            Some("AAAAAAAA"),      // 8 bytes
            Some("BBBBBQBBB"),     // 9 bytes
        ]);
        let total_strings1_len = strings1
            .iter()
            .map(|s| s.map(|s| s.len()).unwrap_or(0))
            .sum::<usize>();
        let values1: ArrayRef = Arc::new(StringViewArray::from(strings1));

        // Much larger strings in strings2
        let strings2 = StringViewArray::from(vec![
            "FOO".repeat(1000),
            "BAR larger than 12 bytes.".repeat(100_000),
            "more unique.".repeat(1000),
            "more unique2.".repeat(1000),
            "FOO".repeat(3000),
        ]);
        let total_strings2_len = strings2
            .iter()
            .map(|s| s.map(|s| s.len()).unwrap_or(0))
            .sum::<usize>();
        let values2: ArrayRef = Arc::new(StringViewArray::from(strings2));

        let mut set = ArrowBytesViewSet::new(OutputType::Utf8View);
        let size_empty = set.size();

        set.insert(&values1);
        let size_after_values1 = set.size();
        assert!(size_empty < size_after_values1);
        assert!(
            size_after_values1 > total_strings1_len,
            "expect {size_after_values1} to be more than {total_strings1_len}"
        );
        assert!(size_after_values1 < total_strings1_len + total_strings2_len);

        // inserting the same strings should not affect the size
        set.insert(&values1);
        assert_eq!(set.size(), size_after_values1);
        assert_eq!(set.len(), 5);

        // inserting the large strings should increase the reported size
        set.insert(&values2);
        let size_after_values2 = set.size();
        assert!(size_after_values2 > size_after_values1);

        assert_eq!(set.len(), 10);
    }

    /// A lower bound on the bytes a hashbrown table holding `entries` entries
    /// of type `T` must allocate: one entry slot and one control byte each.
    /// Derived independently of the production accounting so it can bracket it.
    fn min_table_bytes<T>(entries: usize) -> usize {
        entries * (size_of::<T>() + 1)
    }

    #[test]
    fn map_new_does_not_allocate() {
        let map = ArrowBytesViewMap::<()>::new(OutputType::Utf8View);

        assert_eq!(map.map.capacity(), 0);
        assert_eq!(map.map.allocation_size(), 0);
        assert_eq!(map.size(), 0);
    }

    #[test]
    fn test_size_counts_initial_hash_table_capacity() {
        let map = ArrowBytesViewMap::<()>::with_capacity(
            OutputType::Utf8View,
            INITIAL_MAP_CAPACITY,
        );

        assert!(map.map.capacity() >= INITIAL_MAP_CAPACITY);
        assert_eq!(map.size(), map.map.allocation_size());

        // Before this accounting was corrected the map reported exactly
        // `capacity() * size_of::<Entry<V>>()`, which leaves out the control
        // bytes and undercounts the real allocation by roughly half.
        let lower_bound = min_table_bytes::<Entry<()>>(map.map.capacity());
        assert!(
            map.size() >= lower_bound,
            "expected {} to be at least {lower_bound}",
            map.size()
        );
        assert!(
            map.size() <= 2 * lower_bound + 64,
            "expected {} to be within a small factor of {lower_bound}",
            map.size()
        );
        assert!(
            map.size() > map.map.capacity() * size_of::<Entry<()>>(),
            "expected {} to exceed {}",
            map.size(),
            map.map.capacity() * size_of::<Entry<()>>()
        );
    }

    #[test]
    fn take_preserves_the_capacity_the_map_was_built_with() {
        let mut preallocated = ArrowBytesViewMap::<()>::with_capacity(
            OutputType::Utf8View,
            INITIAL_MAP_CAPACITY,
        );
        let capacity = preallocated.map.capacity();
        preallocated.take();
        assert_eq!(preallocated.map.capacity(), capacity);

        let mut lazy = ArrowBytesViewMap::<()>::new(OutputType::Utf8View);
        lazy.take();
        assert_eq!(lazy.map.capacity(), 0);
    }

    #[test]
    fn clear_and_release_frees_the_preallocation_that_take_keeps() {
        let mut map = ArrowBytesViewMap::<()>::with_capacity(
            OutputType::Utf8View,
            INITIAL_MAP_CAPACITY,
        );
        let values: ArrayRef = Arc::new(StringViewArray::from_iter_values(
            (0..1_000).map(|i| format!("distinct value number {i}")),
        ));
        map.insert_if_new(&values, |_| (), |_| ());

        let warm_size = map.map.allocation_size();
        assert!(warm_size > 0);

        // `take` deliberately keeps the map warm, so it does not release the
        // configured capacity.
        map.take();
        let taken_size = map.size();
        assert!(
            taken_size >= min_table_bytes::<Entry<()>>(INITIAL_MAP_CAPACITY),
            "expected take to retain the warm up allocation, got {taken_size}"
        );

        map.clear_and_release();
        assert_eq!(map.map.allocation_size(), 0);
        let released_size = map.size();
        assert!(
            released_size < 128,
            "expected the released map to report approximately zero bytes, got {released_size}"
        );

        // The configured capacity survives, so the map warms back up when it is
        // emitted from again.
        map.take();
        assert!(map.map.capacity() >= INITIAL_MAP_CAPACITY);
    }

    #[test]
    fn test_size_counts_retained_buffer_capacities() {
        let first = "a".repeat(BYTE_VIEW_MAX_BLOCK_SIZE / 2 + 1);
        let second = "b".repeat(BYTE_VIEW_MAX_BLOCK_SIZE / 2 + 1);
        let third = "c".repeat(BYTE_VIEW_MAX_BLOCK_SIZE / 2 + 1);
        let values: ArrayRef = Arc::new(StringViewArray::from(vec![
            first.as_str(),
            second.as_str(),
            third.as_str(),
        ]));

        let mut map = ArrowBytesViewMap::new(OutputType::Utf8View);
        map.insert_if_new(&values, |_| (), |_| {});

        // Make unused vector capacity explicit; the completed buffers were created
        // by the map's flush path.
        map.views.shrink_to_fit();
        map.views.reserve_exact(1);
        map.completed.shrink_to_fit();
        map.completed.reserve_exact(1);

        // The map owns these allocations; `values` and its Arrow buffers remain external.
        assert!(map.views.capacity() > map.views.len());
        assert!(map.completed.capacity() > map.completed.len());
        assert!(
            map.completed
                .iter()
                .any(|buffer| buffer.capacity() > buffer.len())
        );

        let expected_size = map.map.allocation_size()
            + map.views.allocated_size()
            + map.in_progress.allocated_size()
            + map.completed.allocated_size()
            + map.completed.iter().map(Buffer::capacity).sum::<usize>()
            + map.hashes_buffer.allocated_size();
        assert_eq!(map.size(), expected_size);

        // Verify the retained-capacity delta independently from the production formula.
        let legacy_size = map.map.allocation_size()
            + map.views.len() * size_of::<u128>()
            + map.in_progress.capacity()
            + map.completed.iter().map(Buffer::len).sum::<usize>()
            + map.hashes_buffer.allocated_size();
        let retained_capacity_delta = (map.views.capacity() - map.views.len())
            * size_of::<u128>()
            + map.completed.capacity() * size_of::<Buffer>()
            + map
                .completed
                .iter()
                .map(|buffer| buffer.capacity() - buffer.len())
                .sum::<usize>();
        assert_eq!(map.size() - legacy_size, retained_capacity_delta);

        let size_after_insert = map.size();
        map.insert_if_new(&values, |_| (), |_| {});
        assert_eq!(map.size(), size_after_insert);
    }

    #[derive(Debug, PartialEq, Eq, Default, Clone, Copy)]
    struct TestPayload {
        // store the string value to check against input
        index: usize, // store the index of the string (each new string gets the next sequential input)
    }

    /// Wraps an [`ArrowBytesViewMap`], validating its invariants
    struct TestMap {
        map: ArrowBytesViewMap<TestPayload>,
        // stores distinct strings seen, in order
        strings: Vec<Option<String>>,
        // map strings to index in strings
        indexes: HashMap<Option<String>, usize>,
    }

    impl TestMap {
        /// creates a map with TestPayloads for the given strings and then
        /// validates the payloads
        fn new() -> Self {
            Self {
                map: ArrowBytesViewMap::new(OutputType::Utf8View),
                strings: vec![],
                indexes: HashMap::new(),
            }
        }

        /// Inserts strings into the map
        fn insert(&mut self, strings: &[Option<&str>]) {
            let string_array = StringViewArray::from(strings.to_vec());
            let arr: ArrayRef = Arc::new(string_array);

            let mut next_index = self.indexes.len();
            let mut actual_new_strings = vec![];
            let mut actual_seen_indexes = vec![];
            // update self with new values, keeping track of newly added values
            for str in strings {
                let str = str.map(|s| s.to_string());
                let index = self.indexes.get(&str).copied().unwrap_or_else(|| {
                    actual_new_strings.push(str.clone());
                    let index = self.strings.len();
                    self.strings.push(str.clone());
                    self.indexes.insert(str, index);
                    index
                });
                actual_seen_indexes.push(index);
            }

            // insert the values into the map, recording what we did
            let mut seen_new_strings = vec![];
            let mut seen_indexes = vec![];
            self.map.insert_if_new(
                &arr,
                |s| {
                    let value = s
                        .map(|s| String::from_utf8(s.to_vec()).expect("Non utf8 string"));
                    let index = next_index;
                    next_index += 1;
                    seen_new_strings.push(value);
                    TestPayload { index }
                },
                |payload| {
                    seen_indexes.push(payload.index);
                },
            );

            assert_eq!(actual_seen_indexes, seen_indexes);
            assert_eq!(actual_new_strings, seen_new_strings);
        }

        /// Call `self.map.into_array()` validating that the strings are in the same
        /// order as they were inserted
        fn into_array(self) -> ArrayRef {
            let Self {
                map,
                strings,
                indexes: _,
            } = self;

            let arr = map.into_state();
            let expected: ArrayRef = Arc::new(StringViewArray::from(strings));
            assert_eq!(&arr, &expected);
            arr
        }
    }

    #[test]
    fn test_map() {
        let input = vec![
            // Note mix of short/long strings
            Some("A"),
            Some("bcdefghijklmnop1234567"),
            Some("X"),
            Some("Y"),
            None,
            Some("qrstuvqxyzhjwya"),
            Some("✨🔥"),
            Some("🔥"),
            Some("🔥🔥🔥🔥🔥🔥"),
        ];

        let mut test_map = TestMap::new();
        test_map.insert(&input);
        test_map.insert(&input); // put it in twice
        let expected_output: ArrayRef = Arc::new(StringViewArray::from(input));
        assert_eq!(&test_map.into_array(), &expected_output);
    }

    #[test]
    fn test_two_level_promotion_and_accounting() {
        let mut map = ArrowBytesViewMap::<usize>::with_capacity(
            OutputType::Utf8View,
            INITIAL_MAP_CAPACITY,
        );
        assert!(!map.map.is_two_level());

        // Insert 70,000 distinct values (mix of inline <=12B and out-of-line >12B) plus a NULL.
        let total_distinct = TWO_LEVEL_THRESHOLD + 4_464;
        let mut values: Vec<Option<String>> = Vec::with_capacity(total_distinct + 1);
        for i in 0..total_distinct {
            if i % 2 == 0 {
                values.push(Some(format!("k{i}")));
            } else {
                values.push(Some(format!("https://example.com/path/item-{i:08}")));
            }
        }
        values.push(None);

        let arr: ArrayRef = Arc::new(StringViewArray::from(
            values.iter().map(|v| v.as_deref()).collect::<Vec<_>>(),
        ));

        let mut next_id = 0usize;
        let mut first_pass_ids = Vec::with_capacity(values.len());
        map.insert_if_new(
            &arr,
            |_| {
                let id = next_id;
                next_id += 1;
                id
            },
            |id| first_pass_ids.push(id),
        );

        assert!(map.map.is_two_level());
        assert_eq!(map.non_null_len(), total_distinct);
        assert_eq!(map.len(), total_distinct + 1);
        assert_eq!(first_pass_ids, (0..values.len()).collect::<Vec<_>>());
        let promoted_size = map.size();
        assert!(promoted_size > total_distinct * size_of::<Entry<usize>>());

        // Second pass over the exact same array must find every entry without inserting.
        let mut second_pass_ids = Vec::with_capacity(values.len());
        map.insert_if_new(
            &arr,
            |_| panic!("unexpected new entry on duplicate pass"),
            |id| second_pass_ids.push(id),
        );
        assert_eq!(second_pass_ids, first_pass_ids);

        // `keys` preserves exact values by index across inline, out-of-line, and NULL.
        let sampled = map
            .keys([0, 1, TWO_LEVEL_THRESHOLD - 1, TWO_LEVEL_THRESHOLD, total_distinct])
            .unwrap();
        let sampled = sampled.as_string_view();
        assert_eq!(sampled.value(0), "k0");
        assert_eq!(sampled.value(1), "https://example.com/path/item-00000001");
        assert_eq!(
            sampled.value(2),
            format!("https://example.com/path/item-{:08}", TWO_LEVEL_THRESHOLD - 1)
        );
        assert_eq!(sampled.value(3), format!("k{TWO_LEVEL_THRESHOLD}"));
        assert!(sampled.is_null(4));

        // `take` returns the full array in exact insertion order and resets to single-level.
        let taken = map.take();
        assert!(!map.map.is_two_level());
        assert!(map.is_empty());
        let state = taken.into_state();
        assert_eq!(state.as_ref(), arr.as_ref());

        // Re-populate past threshold and verify `clear_and_release` releases all buckets.
        next_id = 0;
        map.insert_if_new(
            &arr,
            |_| {
                let id = next_id;
                next_id += 1;
                id
            },
            |_| {},
        );
        assert!(map.map.is_two_level());
        map.clear_and_release();
        assert!(!map.map.is_two_level());
        assert!(map.is_empty());
        assert_eq!(map.size(), 0);
    }

    #[test]
    fn test_radix_bucket_compact_slot_size_and_prefetch_bounds() {
        assert_eq!(size_of::<BucketSlot<usize>>(), 16);
        assert_eq!(size_of::<BucketSlot<()>>(), 8);

        let mut bucket = RadixBucket::<usize>::with_capacity(16);
        for i in 0..200usize {
            let sub_hash = two_level_sub_hash(i as u64);
            bucket.prefetch(sub_hash);
            let tag = bucket_tag(sub_hash);
            let slot_idx = bucket.probe(tag, |v| v == i as u32).unwrap_err();
            bucket.insert_at(slot_idx, tag, i as u32, i * 3);
        }
        for i in 0..200usize {
            let sub_hash = two_level_sub_hash(i as u64);
            bucket.prefetch(sub_hash);
            let tag = bucket_tag(sub_hash);
            assert_eq!(bucket.probe(tag, |v| v == i as u32), Ok(i * 3));
        }
    }
}
