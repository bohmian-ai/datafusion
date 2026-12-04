// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Specialized [`GroupValues`] for two fixed-width integer/temporal primitive
//! columns packed into a compact `u128` key with adaptive two-level radix
//! partitioning.

use std::hash::BuildHasher;
use std::mem::size_of;

use arrow::array::{Array, ArrayData, ArrayRef, AsArray, NullBufferBuilder, make_array};
use arrow::buffer::Buffer;
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, DurationMicrosecondType, DurationMillisecondType,
    DurationNanosecondType, DurationSecondType, Int8Type, Int16Type, Int32Type,
    Int64Type, Schema, SchemaRef, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::Result;
use datafusion_common::hash_utils::RandomState;
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use hashbrown::hash_table::{Entry as HashEntry, HashTable};

use crate::aggregates::group_values::GroupValues;

/// Entry count at which the primary `(Some, Some)` hash table promotes from a
/// single flat table to 256 radix-partitioned sub-tables.
const TWO_LEVEL_THRESHOLD: usize = 65_536;

/// Number of radix buckets in two-level mode (top 8 hash bits).
const NUM_BUCKETS: usize = 256;

/// Shift to extract the top 8 bits of a 64-bit hash.
const BUCKET_SHIFT: u32 = 56;

/// Odd Fibonacci multiplier to remix hashes for two-level sub-tables so
/// hashbrown's top-7-bit H2 SIMD tag retains full entropy.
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

/// Keyed 64-bit hash for a packed `u128` primitive-pair key.
///
/// Uses `aHash` via [`RandomState::hash_one`] so neither half can linearly
/// cancel the other under correlated or affine inputs.
#[inline]
fn hash_u128(key: u128, random_state: &RandomState) -> u64 {
    #[cfg(not(feature = "force_hash_collisions"))]
    {
        random_state.hash_one(key)
    }
    #[cfg(feature = "force_hash_collisions")]
    {
        let _ = (key, random_state);
        0
    }
}

/// Keyed 64-bit hash for single-side nullable `u64` keys.
#[inline]
fn hash_u64(key: u64, random_state: &RandomState) -> u64 {
    #[cfg(not(feature = "force_hash_collisions"))]
    {
        random_state.hash_one(key)
    }
    #[cfg(feature = "force_hash_collisions")]
    {
        let _ = (key, random_state);
        0
    }
}

/// Fixed-width byte representation supported by [`GroupValuesTwoPrimitive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimWidth {
    W1,
    W2,
    W4,
    W8,
}

impl PrimWidth {
    /// Returns the fixed byte width if `dt` is a bit-exact primitive type
    /// (integers, dates, times, timestamps, durations) of at most 8 bytes.
    fn from_data_type(dt: &DataType) -> Option<Self> {
        match dt {
            DataType::Int8 | DataType::UInt8 => Some(Self::W1),
            DataType::Int16 | DataType::UInt16 => Some(Self::W2),
            DataType::Int32 | DataType::UInt32 | DataType::Date32 | DataType::Time32(_) => {
                Some(Self::W4)
            }
            DataType::Int64
            | DataType::UInt64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_) => Some(Self::W8),
            _ => None,
        }
    }
}

/// Raw typed storage for one fixed-width primitive column, preserving the exact
/// Arrow [`DataType`] on emission.
enum RawValues {
    W1(Vec<u8>),
    W2(Vec<u16>),
    W4(Vec<u32>),
    W8(Vec<u64>),
}

impl RawValues {
    /// Creates an empty typed value buffer for `width`.
    fn new(width: PrimWidth) -> Self {
        match width {
            PrimWidth::W1 => Self::W1(Vec::new()),
            PrimWidth::W2 => Self::W2(Vec::new()),
            PrimWidth::W4 => Self::W4(Vec::new()),
            PrimWidth::W8 => Self::W8(Vec::new()),
        }
    }

    /// Returns the number of stored elements.
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::W1(v) => v.len(),
            Self::W2(v) => v.len(),
            Self::W4(v) => v.len(),
            Self::W8(v) => v.len(),
        }
    }

    /// Appends the low bits of `v` truncated to this column's native width.
    #[inline]
    fn push_u64(&mut self, v: u64) {
        match self {
            Self::W1(vec) => vec.push(v as u8),
            Self::W2(vec) => vec.push(v as u16),
            Self::W4(vec) => vec.push(v as u32),
            Self::W8(vec) => vec.push(v),
        }
    }

    /// Returns the heap allocation size in bytes.
    fn size(&self) -> usize {
        match self {
            Self::W1(v) => v.allocated_size(),
            Self::W2(v) => v.allocated_size(),
            Self::W4(v) => v.allocated_size(),
            Self::W8(v) => v.allocated_size(),
        }
    }

    /// Clears all stored values and shrinks capacity to at most `num_rows`.
    fn clear_shrink(&mut self, num_rows: usize) {
        match self {
            Self::W1(v) => {
                v.clear();
                v.shrink_to(num_rows);
            }
            Self::W2(v) => {
                v.clear();
                v.shrink_to(num_rows);
            }
            Self::W4(v) => {
                v.clear();
                v.shrink_to(num_rows);
            }
            Self::W8(v) => {
                v.clear();
                v.shrink_to(num_rows);
            }
        }
    }

    /// Shrinks the backing vector capacity to fit its current length.
    fn shrink_to_fit(&mut self) {
        match self {
            Self::W1(v) => v.shrink_to_fit(),
            Self::W2(v) => v.shrink_to_fit(),
            Self::W4(v) => v.shrink_to_fit(),
            Self::W8(v) => v.shrink_to_fit(),
        }
    }

    /// Moves all stored elements out into an Arrow [`Buffer`], returning `(buffer, len)`.
    fn take_all_buffer(&mut self) -> (Buffer, usize) {
        match self {
            Self::W1(v) => {
                let taken = std::mem::take(v);
                let len = taken.len();
                (Buffer::from_vec(taken), len)
            }
            Self::W2(v) => {
                let taken = std::mem::take(v);
                let len = taken.len();
                (Buffer::from_vec(taken), len)
            }
            Self::W4(v) => {
                let taken = std::mem::take(v);
                let len = taken.len();
                (Buffer::from_vec(taken), len)
            }
            Self::W8(v) => {
                let taken = std::mem::take(v);
                let len = taken.len();
                (Buffer::from_vec(taken), len)
            }
        }
    }

    /// Splits off the first `n` elements into an Arrow [`Buffer`], leaving the
    /// remaining tail shifted down to index `0`.
    fn take_first_buffer(&mut self, n: usize) -> Buffer {
        match self {
            Self::W1(v) => {
                let remaining = v.split_off(n);
                let first = std::mem::replace(v, remaining);
                Buffer::from_vec(first)
            }
            Self::W2(v) => {
                let remaining = v.split_off(n);
                let first = std::mem::replace(v, remaining);
                Buffer::from_vec(first)
            }
            Self::W4(v) => {
                let remaining = v.split_off(n);
                let first = std::mem::replace(v, remaining);
                Buffer::from_vec(first)
            }
            Self::W8(v) => {
                let remaining = v.split_off(n);
                let first = std::mem::replace(v, remaining);
                Buffer::from_vec(first)
            }
        }
    }

    /// Copies the elements at `indices` into a new Arrow [`Buffer`] without
    /// mutating the stored values.
    fn gather_buffer(&self, indices: impl Iterator<Item = usize>) -> (Buffer, usize) {
        let cap = indices.size_hint().0;
        match self {
            Self::W1(v) => {
                let mut out = Vec::with_capacity(cap);
                for idx in indices {
                    out.push(v[idx]);
                }
                let len = out.len();
                (Buffer::from_vec(out), len)
            }
            Self::W2(v) => {
                let mut out = Vec::with_capacity(cap);
                for idx in indices {
                    out.push(v[idx]);
                }
                let len = out.len();
                (Buffer::from_vec(out), len)
            }
            Self::W4(v) => {
                let mut out = Vec::with_capacity(cap);
                for idx in indices {
                    out.push(v[idx]);
                }
                let len = out.len();
                (Buffer::from_vec(out), len)
            }
            Self::W8(v) => {
                let mut out = Vec::with_capacity(cap);
                for idx in indices {
                    out.push(v[idx]);
                }
                let len = out.len();
                (Buffer::from_vec(out), len)
            }
        }
    }
}

/// Column buffer storing values and null validity for one of the two primitive
/// group keys.
struct PrimitiveColumnStorage {
    data_type: DataType,
    values: RawValues,
    nulls: NullBufferBuilder,
}

impl PrimitiveColumnStorage {
    /// Creates an empty column buffer for `data_type` with byte width `width`.
    fn new(data_type: DataType, width: PrimWidth) -> Self {
        Self {
            data_type,
            values: RawValues::new(width),
            nulls: NullBufferBuilder::new(0),
        }
    }

    /// Returns the number of stored group rows (including nulls).
    #[inline]
    fn len(&self) -> usize {
        self.values.len()
    }

    /// Appends a non-null primitive value `v`.
    #[inline]
    fn push_value(&mut self, v: u64) {
        self.values.push_u64(v);
        self.nulls.append_non_null();
    }

    /// Appends a null entry with a zeroed placeholder value.
    #[inline]
    fn push_null(&mut self) {
        self.values.push_u64(0);
        self.nulls.append_null();
    }

    /// Returns total heap bytes retained by values and null bitmap.
    fn size(&self) -> usize {
        self.values.size() + self.nulls.allocated_size()
    }

    /// Clears all stored values and null state, shrinking to `num_rows`.
    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear_shrink(num_rows);
        self.nulls = NullBufferBuilder::new(num_rows);
    }

    /// Shrinks the value buffer capacity to fit its current length.
    fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
    }

    /// Emits all stored rows as an Arrow array and resets this column to empty.
    ///
    /// # Errors
    ///
    /// Propagates any [`ArrayData::try_new`] validation error.
    fn emit_all(&mut self) -> Result<ArrayRef> {
        let (buffer, len) = self.values.take_all_buffer();
        let nulls = self.nulls.finish();
        let data = ArrayData::try_new(
            self.data_type.clone(),
            len,
            nulls.map(|n| n.into_inner().into_inner()),
            0,
            vec![buffer],
            vec![],
        )?;
        Ok(make_array(data))
    }

    /// Emits the first `n` stored rows as an Arrow array and shifts the
    /// remaining rows down to index `0`.
    ///
    /// # Errors
    ///
    /// Propagates any [`ArrayData::try_new`] validation error.
    fn emit_first(&mut self, n: usize) -> Result<ArrayRef> {
        let total = self.len();
        let buffer = self.values.take_first_buffer(n);
        let all_nulls = self.nulls.finish();
        let (first_nulls, remaining_nulls) = match all_nulls {
            Some(nb) => {
                let first = nb.slice(0, n);
                let rem = nb.slice(n, total - n);
                let mut next_builder = NullBufferBuilder::new(total - n);
                if rem.null_count() == 0 {
                    next_builder.append_n_non_nulls(total - n);
                } else {
                    for i in 0..(total - n) {
                        next_builder.append(rem.is_valid(i));
                    }
                }
                let first_buf = if first.null_count() == 0 {
                    None
                } else {
                    Some(first.into_inner().into_inner())
                };
                (first_buf, next_builder)
            }
            None => {
                let mut next_builder = NullBufferBuilder::new(total - n);
                next_builder.append_n_non_nulls(total - n);
                (None, next_builder)
            }
        };
        self.nulls = remaining_nulls;
        let data = ArrayData::try_new(
            self.data_type.clone(),
            n,
            first_nulls,
            0,
            vec![buffer],
            vec![],
        )?;
        Ok(make_array(data))
    }

    /// Materializes selected rows in `selection` order without mutating stored
    /// values or null flags.
    ///
    /// # Errors
    ///
    /// Propagates any [`ArrayData::try_new`] validation error.
    fn values_preserving(&self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        let (buffer, len) = self.values.gather_buffer(selection.iter());
        let nulls = if let Some(validity) = self.nulls.as_slice() {
            let mut nb = NullBufferBuilder::new(len);
            for idx in selection.iter() {
                let byte = validity[idx / 8];
                let valid = (byte & (1 << (idx % 8))) != 0;
                nb.append(valid);
            }
            nb.finish().map(|n| n.into_inner().into_inner())
        } else {
            None
        };
        let data = ArrayData::try_new(
            self.data_type.clone(),
            len,
            nulls,
            0,
            vec![buffer],
            vec![],
        )?;
        Ok(make_array(data))
    }
}

/// Borrowed slice of raw fixed-width primitive values from an input Arrow array.
enum InputSlice<'a> {
    W1(&'a [u8]),
    W2(&'a [u16]),
    W4(&'a [u32]),
    W8(&'a [u64]),
}

impl InputSlice<'_> {
    /// Reads the raw zero-extended `u64` bit pattern at `row`.
    #[inline]
    fn get(&self, row: usize) -> u64 {
        match self {
            Self::W1(s) => s[row] as u64,
            Self::W2(s) => s[row] as u64,
            Self::W4(s) => s[row] as u64,
            Self::W8(s) => s[row],
        }
    }
}

/// Lookahead distance (in rows) for prefetching two-level radix bucket
/// descriptors during batch probing.
const PREFETCH_DISTANCE: usize = 16;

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

/// Extracts an offset-adjusted typed slice directly from a typed Arrow
/// `PrimitiveArray` without allocating an [`ArrayData`] via `to_data()`.
///
/// The caller must ensure `arr.data_type()` is one of the fixed-width
/// integer/temporal types accepted by [`PrimWidth::from_data_type`] (i.e.,
/// validated via [`GroupValuesTwoPrimitive::supports_schema`]).
///
/// # Panics
///
/// Panics if `arr.data_type()` is not a supported fixed-width primitive type.
fn extract_input_slice(arr: &dyn Array) -> InputSlice<'_> {
    macro_rules! as_unsigned_slice {
        ($arr:expr, $ty:ty, $u:ty, $variant:ident) => {{
            let slice = $arr.as_primitive::<$ty>().values().as_ref();
            // SAFETY: `$ty::Native` and `$u` have identical size and alignment
            // with no padding bytes; every bit pattern is valid for `$u`.
            let raw = unsafe {
                std::slice::from_raw_parts(slice.as_ptr().cast::<$u>(), slice.len())
            };
            InputSlice::$variant(raw)
        }};
    }

    match arr.data_type() {
        DataType::Int8 => as_unsigned_slice!(arr, Int8Type, u8, W1),
        DataType::UInt8 => InputSlice::W1(arr.as_primitive::<UInt8Type>().values()),
        DataType::Int16 => as_unsigned_slice!(arr, Int16Type, u16, W2),
        DataType::UInt16 => InputSlice::W2(arr.as_primitive::<UInt16Type>().values()),
        DataType::Int32 => as_unsigned_slice!(arr, Int32Type, u32, W4),
        DataType::UInt32 => InputSlice::W4(arr.as_primitive::<UInt32Type>().values()),
        DataType::Date32 => as_unsigned_slice!(arr, Date32Type, u32, W4),
        DataType::Time32(TimeUnit::Second) => {
            as_unsigned_slice!(arr, Time32SecondType, u32, W4)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            as_unsigned_slice!(arr, Time32MillisecondType, u32, W4)
        }
        DataType::Int64 => as_unsigned_slice!(arr, Int64Type, u64, W8),
        DataType::UInt64 => InputSlice::W8(arr.as_primitive::<UInt64Type>().values()),
        DataType::Date64 => as_unsigned_slice!(arr, Date64Type, u64, W8),
        DataType::Time64(TimeUnit::Microsecond) => {
            as_unsigned_slice!(arr, Time64MicrosecondType, u64, W8)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            as_unsigned_slice!(arr, Time64NanosecondType, u64, W8)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            as_unsigned_slice!(arr, TimestampSecondType, u64, W8)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            as_unsigned_slice!(arr, TimestampMillisecondType, u64, W8)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            as_unsigned_slice!(arr, TimestampMicrosecondType, u64, W8)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            as_unsigned_slice!(arr, TimestampNanosecondType, u64, W8)
        }
        DataType::Duration(TimeUnit::Second) => {
            as_unsigned_slice!(arr, DurationSecondType, u64, W8)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            as_unsigned_slice!(arr, DurationMillisecondType, u64, W8)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            as_unsigned_slice!(arr, DurationMicrosecondType, u64, W8)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            as_unsigned_slice!(arr, DurationNanosecondType, u64, W8)
        }
        dt => unreachable!("unsupported primitive data type: {dt}"),
    }
}

/// Probes a single-null `u64` hash table for `key`, inserting a new group index
/// produced by `make_group_idx` only when `can_insert` is `true`.
///
/// Uses `entry` when insertion is allowed and spare capacity exists to avoid
/// double probing; otherwise falls back to `find` so capped misses and
/// duplicate hits at exact table capacity never allocate or grow the table.
#[inline]
fn get_or_insert_u64_limited(
    table: &mut HashTable<(u64, usize)>,
    hash: u64,
    key: u64,
    can_insert: bool,
    make_group_idx: impl FnOnce() -> usize,
    random_state: &RandomState,
) -> Option<usize> {
    if can_insert && table.len() < table.capacity() {
        match table.entry(
            hash,
            |&(k, _)| k == key,
            |&(k, _)| hash_u64(k, random_state),
        ) {
            HashEntry::Occupied(occ) => Some(occ.get().1),
            HashEntry::Vacant(vac) => {
                let idx = make_group_idx();
                vac.insert((key, idx));
                Some(idx)
            }
        }
    } else if let Some(&(_, idx)) = table.find(hash, |&(k, _)| k == key) {
        Some(idx)
    } else if can_insert {
        let idx = make_group_idx();
        table.insert_unique(hash, (key, idx), |&(k, _)| hash_u64(k, random_state));
        Some(idx)
    } else {
        None
    }
}

/// Non-zero 32-bit hash tag derived from `sub_hash` (`0` marks an empty slot in
/// [`U128RadixBucket`]).
#[inline]
fn u128_bucket_tag(sub_hash: u64) -> u32 {
    let h = sub_hash as u32;
    if h == 0 { 1 } else { h }
}

/// Compact 24-byte (8-byte aligned, zero padding) open-addressed slot stored in
/// [`U128RadixBucket`].
///
/// Storing `key` as `(key_lo, key_hi)` avoids the 8-byte alignment padding that
/// a `u128` field would introduce, cutting per-slot size from 33 bytes
/// (`hashbrown::HashTable<U128Entry>`) to 24 bytes and enabling zero-rehash
/// bucket growth via the stored 32-bit `tag`.
#[derive(Clone, Copy)]
struct U128Slot {
    key_lo: u64,
    key_hi: u64,
    /// Non-zero 32-bit mixed hash tag (`0` denotes an empty slot).
    tag: u32,
    /// Group index (`0..u32::MAX`).
    group_idx: u32,
}

impl U128Slot {
    const EMPTY: Self = Self {
        key_lo: 0,
        key_hi: 0,
        tag: 0,
        group_idx: 0,
    };

    #[inline]
    fn from_key(key: u128, tag: u32, group_idx: u32) -> Self {
        Self {
            key_lo: key as u64,
            key_hi: (key >> 64) as u64,
            tag,
            group_idx,
        }
    }

    #[inline]
    fn matches_key(self, key: u128) -> bool {
        self.key_lo == (key as u64) && self.key_hi == ((key >> 64) as u64)
    }
}

/// Power-of-two linear-probing hash table used for each of the 256 radix
/// buckets in [`U128GroupTable::TwoLevel`].
///
/// Directly owns its slot array and bitmask so [`Self::prefetch`] issues a real
/// DRAM cache-line prefetch for the exact target slot address.
struct U128RadixBucket {
    slots: Vec<U128Slot>,
    mask: usize,
    len: usize,
    grow_at: usize,
}

impl U128RadixBucket {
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
        Self {
            slots: vec![U128Slot::EMPTY; needed_slots],
            mask: needed_slots - 1,
            len: 0,
            grow_at: (needed_slots * 5) / 8,
        }
    }

    /// Returns the heap allocation size in bytes.
    #[inline]
    fn allocation_size(&self) -> usize {
        self.slots.capacity() * size_of::<U128Slot>()
    }

    /// Prefetches the exact DRAM cache line containing the initial probe slot
    /// for `sub_hash`.
    #[inline]
    fn prefetch(&self, sub_hash: u64) {
        let tag = u128_bucket_tag(sub_hash);
        let idx = (tag as usize) & self.mask;
        // SAFETY: `self.slots` is always non-empty (`>= MIN_SLOTS`) and
        // `idx <= self.mask == self.slots.len() - 1`.
        prefetch_read(unsafe { self.slots.as_ptr().add(idx) });
    }

    /// Probes for `(tag, key)`, returning `Ok(group_idx)` on hit or
    /// `Err(empty_slot_idx)` on miss.
    #[inline]
    fn probe(&self, tag: u32, key: u128) -> Result<usize, usize> {
        let mut idx = (tag as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`, and `self.len < self.grow_at < self.slots.len()`
            // guarantees an empty slot is always reachable.
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.tag == 0 {
                return Err(idx);
            }
            if slot.tag == tag && slot.matches_key(key) {
                return Ok(slot.group_idx as usize);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Inserts a new entry directly at `empty_idx` and doubles the slot array
    /// if the load factor reaches 62.5%.
    #[inline]
    fn insert_at(&mut self, empty_idx: usize, tag: u32, key: u128, group_idx: usize) {
        debug_assert_ne!(tag, 0);
        let group_idx_u32 =
            u32::try_from(group_idx).expect("U128GroupTable group index fits in u32");
        // SAFETY: `empty_idx` was returned by `probe` and is `< self.slots.len()`.
        unsafe {
            *self.slots.get_unchecked_mut(empty_idx) =
                U128Slot::from_key(key, tag, group_idx_u32);
        }
        self.len += 1;
        if self.len >= self.grow_at {
            self.grow();
        }
    }

    /// Inserts a known-unique entry without key equality checks.
    #[inline]
    fn insert_unique(&mut self, tag: u32, key: u128, group_idx: usize) {
        debug_assert_ne!(tag, 0);
        let group_idx_u32 =
            u32::try_from(group_idx).expect("U128GroupTable group index fits in u32");
        let mut idx = (tag as usize) & self.mask;
        loop {
            // SAFETY: `idx <= self.mask < self.slots.len()`.
            let slot = unsafe { self.slots.get_unchecked_mut(idx) };
            if slot.tag == 0 {
                *slot = U128Slot::from_key(key, tag, group_idx_u32);
                break;
            }
            idx = (idx + 1) & self.mask;
        }
        self.len += 1;
        if self.len >= self.grow_at {
            self.grow();
        }
    }

    /// Doubles the slot array and redistributes occupied slots using their
    /// stored 32-bit `tag` without rehashing keys.
    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(Self::MIN_SLOTS);
        self.rehash_to(new_cap);
    }

    /// Rebuilds the slot array with `new_cap` (a power of two) slots.
    fn rehash_to(&mut self, new_cap: usize) {
        debug_assert!(new_cap.is_power_of_two() && new_cap >= Self::MIN_SLOTS);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![U128Slot::EMPTY; new_cap];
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

    /// Retains entries with `group_idx >= n`, shifting their indices down by
    /// `n`, and rebuilds a tombstone-free slot table.
    fn retain_shift(&mut self, n: usize) {
        let mut kept = 0usize;
        for slot in &self.slots {
            if slot.tag != 0 && (slot.group_idx as usize) >= n {
                kept += 1;
            }
        }
        let target_cap = kept
            .saturating_mul(8)
            .div_ceil(5)
            .max(Self::MIN_SLOTS)
            .next_power_of_two();
        let new_mask = target_cap - 1;
        let mut new_slots = vec![U128Slot::EMPTY; target_cap];
        for slot in &self.slots {
            if slot.tag != 0
                && let Some(shifted) = (slot.group_idx as usize).checked_sub(n)
            {
                let mut updated = *slot;
                updated.group_idx = shifted as u32;
                let mut idx = (updated.tag as usize) & new_mask;
                while new_slots[idx].tag != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = updated;
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.len = kept;
        self.grow_at = (target_cap * 5) / 8;
    }

    /// Shrinks the slot array to the smallest power of two that keeps load
    /// factor <= 62.5%.
    fn shrink_to_fit(&mut self) {
        let target_cap = self
            .len
            .saturating_mul(8)
            .div_ceil(5)
            .max(Self::MIN_SLOTS)
            .next_power_of_two();
        if target_cap < self.slots.len() {
            self.rehash_to(target_cap);
        }
    }
}

/// Entry stored in [`U128GroupTable::Single`].
#[derive(Clone, Copy)]
struct U128Entry {
    key: u128,
    group_idx: usize,
}

/// Adaptive single-level / two-level hash table mapping packed `u128` keys to
/// group indices.
enum U128GroupTable {
    Single(HashTable<U128Entry>),
    TwoLevel {
        buckets: Box<[U128RadixBucket; NUM_BUCKETS]>,
        len: usize,
    },
}

impl U128GroupTable {
    /// Creates an empty single-level `u128` hash table.
    fn new() -> Self {
        Self::Single(HashTable::new())
    }

    /// Returns `true` once promoted to the 256-bucket two-level representation.
    #[cfg(test)]
    fn is_two_level(&self) -> bool {
        matches!(self, Self::TwoLevel { .. })
    }

    /// Returns exact heap allocation size in bytes (including the boxed bucket
    /// array in two-level mode).
    fn allocation_size(&self) -> usize {
        match self {
            Self::Single(t) => t.allocation_size(),
            Self::TwoLevel { buckets, .. } => {
                size_of::<[U128RadixBucket; NUM_BUCKETS]>()
                    + buckets
                        .iter()
                        .map(U128RadixBucket::allocation_size)
                        .sum::<usize>()
            }
        }
    }

    /// Prefetches the exact DRAM slot cache line for `hash` when in two-level
    /// mode.
    #[inline]
    fn prefetch(&self, hash: u64) {
        if let Self::TwoLevel { buckets, .. } = self {
            buckets[two_level_bucket(hash)].prefetch(two_level_sub_hash(hash));
        }
    }

    /// Probes once for `key` by its 64-bit `hash`, returning the existing group
    /// index or inserting a new one built by `make_group_idx` without re-probing.
    #[inline]
    fn get_or_insert_with(
        &mut self,
        hash: u64,
        key: u128,
        make_group_idx: impl FnOnce() -> usize,
        random_state: &RandomState,
    ) -> usize {
        let mut should_promote = false;
        let group_idx = match self {
            Self::Single(table) => {
                if table.len() < table.capacity() {
                    match table.entry(
                        hash,
                        |e| e.key == key,
                        |e| hash_u128(e.key, random_state),
                    ) {
                        HashEntry::Occupied(occ) => occ.get().group_idx,
                        HashEntry::Vacant(vac) => {
                            let group_idx = make_group_idx();
                            vac.insert(U128Entry { key, group_idx });
                            should_promote = table.len() >= TWO_LEVEL_THRESHOLD;
                            group_idx
                        }
                    }
                } else if let Some(found) = table.find(hash, |e| e.key == key) {
                    found.group_idx
                } else {
                    let group_idx = make_group_idx();
                    table.insert_unique(hash, U128Entry { key, group_idx }, |e| {
                        hash_u128(e.key, random_state)
                    });
                    should_promote = table.len() >= TWO_LEVEL_THRESHOLD;
                    group_idx
                }
            }
            Self::TwoLevel { buckets, len } => {
                let tag = u128_bucket_tag(two_level_sub_hash(hash));
                let bucket = &mut buckets[two_level_bucket(hash)];
                match bucket.probe(tag, key) {
                    Ok(group_idx) => group_idx,
                    Err(slot_idx) => {
                        let group_idx = make_group_idx();
                        bucket.insert_at(slot_idx, tag, key, group_idx);
                        *len += 1;
                        group_idx
                    }
                }
            }
        };
        if should_promote {
            self.promote_to_two_level(random_state);
        }
        group_idx
    }

    /// Probes once for `key` by its 64-bit `hash`, inserting a new group only
    /// when `can_insert` is `true`; returns `None` when the key is absent and
    /// `can_insert` is `false`.
    #[inline]
    fn get_or_insert_limited(
        &mut self,
        hash: u64,
        key: u128,
        can_insert: bool,
        make_group_idx: impl FnOnce() -> usize,
        random_state: &RandomState,
    ) -> Option<usize> {
        let mut should_promote = false;
        let result = match self {
            Self::Single(table) => {
                if can_insert && table.len() < table.capacity() {
                    match table.entry(
                        hash,
                        |e| e.key == key,
                        |e| hash_u128(e.key, random_state),
                    ) {
                        HashEntry::Occupied(occ) => Some(occ.get().group_idx),
                        HashEntry::Vacant(vac) => {
                            let group_idx = make_group_idx();
                            vac.insert(U128Entry { key, group_idx });
                            should_promote = table.len() >= TWO_LEVEL_THRESHOLD;
                            Some(group_idx)
                        }
                    }
                } else if let Some(found) = table.find(hash, |e| e.key == key) {
                    Some(found.group_idx)
                } else if can_insert {
                    let group_idx = make_group_idx();
                    table.insert_unique(hash, U128Entry { key, group_idx }, |e| {
                        hash_u128(e.key, random_state)
                    });
                    should_promote = table.len() >= TWO_LEVEL_THRESHOLD;
                    Some(group_idx)
                } else {
                    None
                }
            }
            Self::TwoLevel { buckets, len } => {
                let tag = u128_bucket_tag(two_level_sub_hash(hash));
                let bucket = &mut buckets[two_level_bucket(hash)];
                match bucket.probe(tag, key) {
                    Ok(group_idx) => Some(group_idx),
                    Err(slot_idx) if can_insert => {
                        let group_idx = make_group_idx();
                        bucket.insert_at(slot_idx, tag, key, group_idx);
                        *len += 1;
                        Some(group_idx)
                    }
                    Err(_) => None,
                }
            }
        };
        if should_promote {
            self.promote_to_two_level(random_state);
        }
        result
    }

    /// Migrates all entries from the single flat table into 256 compact
    /// [`U128RadixBucket`]s.
    #[cold]
    fn promote_to_two_level(&mut self, random_state: &RandomState) {
        let old = std::mem::replace(self, Self::Single(HashTable::new()));
        let Self::Single(mut table) = old else {
            *self = old;
            return;
        };

        let len = table.len();
        let per_bucket_cap = (len / NUM_BUCKETS).max(U128RadixBucket::MIN_SLOTS);
        let mut buckets_vec = Vec::with_capacity(NUM_BUCKETS);
        for _ in 0..NUM_BUCKETS {
            buckets_vec.push(U128RadixBucket::with_capacity(per_bucket_cap));
        }
        let mut buckets: Box<[U128RadixBucket; NUM_BUCKETS]> = buckets_vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("NUM_BUCKETS buckets constructed");

        for entry in table.drain() {
            let h = hash_u128(entry.key, random_state);
            let tag = u128_bucket_tag(two_level_sub_hash(h));
            let bucket = &mut buckets[two_level_bucket(h)];
            bucket.insert_unique(tag, entry.key, entry.group_idx);
        }

        *self = Self::TwoLevel { buckets, len };
    }

    /// Removes entries with `group_idx < n` and shifts surviving group indices
    /// down by `n` after `EmitTo::First(n)`.
    fn retain_shift(&mut self, n: usize) {
        match self {
            Self::Single(table) => {
                table.retain(|e| match e.group_idx.checked_sub(n) {
                    Some(new_idx) => {
                        e.group_idx = new_idx;
                        true
                    }
                    None => false,
                });
            }
            Self::TwoLevel { buckets, len } => {
                let mut kept = 0usize;
                for bucket in buckets.iter_mut() {
                    bucket.retain_shift(n);
                    kept += bucket.len;
                }
                *len = kept;
            }
        }
    }

    /// Shrinks the underlying table(s) to fit their current entries.
    fn shrink_to_fit(&mut self, random_state: &RandomState) {
        match self {
            Self::Single(table) => {
                table.shrink_to_fit(|e| hash_u128(e.key, random_state));
            }
            Self::TwoLevel { buckets, .. } => {
                for bucket in buckets.iter_mut() {
                    bucket.shrink_to_fit();
                }
            }
        }
    }

    /// Resets the table back to an empty single-level table reserved for `num_rows`.
    fn clear_shrink(&mut self, num_rows: usize) {
        let mut fresh = HashTable::new();
        if num_rows > 0 {
            fresh.reserve(num_rows, |_| 0);
        }
        *self = Self::Single(fresh);
    }
}

/// A specialized [`GroupValues`] for two fixed-width non-float primitive
/// columns (each <= 8 bytes), packing `(col0, col1)` into a `u128` key with
/// adaptive two-level radix partitioning above [`TWO_LEVEL_THRESHOLD`].
///
/// Exact NULL semantics are preserved without sentinel collisions by storing
/// `(Some, Some)` pairs in the primary `u128` table, single-null pairs in
/// dedicated `u64` tables, and `(None, None)` in a dedicated slot.
pub struct GroupValuesTwoPrimitive {
    col0: PrimitiveColumnStorage,
    col1: PrimitiveColumnStorage,
    /// Primary table for `(Some(v0), Some(v1))` keys.
    table: U128GroupTable,
    /// Secondary table for `(Some(v0), None)` keys.
    col0_only: HashTable<(u64, usize)>,
    /// Secondary table for `(None, Some(v1))` keys.
    col1_only: HashTable<(u64, usize)>,
    /// Group index for `(None, None)`, if seen.
    both_null: Option<usize>,
    /// Reusable per-batch hash buffer enabling batch hashing + bucket prefetching.
    hashes_buffer: Vec<u64>,
    /// Keyed hasher state for this instance.
    random_state: RandomState,
}

impl GroupValuesTwoPrimitive {
    /// Returns `true` if `schema` has exactly two bit-exact primitive columns
    /// of at most 8 bytes each.
    pub fn supports_schema(schema: &Schema) -> bool {
        schema.fields().len() == 2
            && PrimWidth::from_data_type(schema.field(0).data_type()).is_some()
            && PrimWidth::from_data_type(schema.field(1).data_type()).is_some()
    }

    /// Creates a new [`GroupValuesTwoPrimitive`] for a supported 2-column
    /// schema.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::supports_schema`] returns `false` for `schema`.
    pub fn new(schema: &SchemaRef) -> Self {
        assert_eq!(schema.fields().len(), 2);
        let dt0 = schema.field(0).data_type().clone();
        let dt1 = schema.field(1).data_type().clone();
        let width0 =
            PrimWidth::from_data_type(&dt0).expect("column 0 must be supported primitive");
        let width1 =
            PrimWidth::from_data_type(&dt1).expect("column 1 must be supported primitive");
        Self {
            col0: PrimitiveColumnStorage::new(dt0, width0),
            col1: PrimitiveColumnStorage::new(dt1, width1),
            table: U128GroupTable::new(),
            col0_only: HashTable::new(),
            col1_only: HashTable::new(),
            both_null: None,
            hashes_buffer: Vec::new(),
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
        }
    }
}

impl GroupValues for GroupValuesTwoPrimitive {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        debug_assert_eq!(cols.len(), 2);
        let arr0 = &cols[0];
        let arr1 = &cols[1];
        let n_rows = arr0.len();
        debug_assert_eq!(n_rows, arr1.len());

        groups.clear();
        groups
            .try_reserve(n_rows)
            .map_err(|e| datafusion_common::DataFusionError::ResourcesExhausted(e.to_string()))?;

        let slice0 = extract_input_slice(arr0.as_ref());
        let slice1 = extract_input_slice(arr1.as_ref());

        let random_state = self.random_state.clone();
        let has_nulls = arr0.null_count() > 0 || arr1.null_count() > 0;

        if !has_nulls {
            self.hashes_buffer.clear();
            self.hashes_buffer
                .try_reserve(n_rows)
                .map_err(|e| datafusion_common::DataFusionError::ResourcesExhausted(e.to_string()))?;
            for row in 0..n_rows {
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                self.hashes_buffer.push(hash_u128(key, &random_state));
            }

            for row in 0..n_rows {
                if let Some(&next_h) = self.hashes_buffer.get(row + PREFETCH_DISTANCE) {
                    self.table.prefetch(next_h);
                }
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                let h = self.hashes_buffer[row];
                let col0 = &mut self.col0;
                let col1 = &mut self.col1;
                let group_idx = self.table.get_or_insert_with(
                    h,
                    key,
                    || {
                        let idx = col0.len();
                        col0.push_value(v0);
                        col1.push_value(v1);
                        idx
                    },
                    &random_state,
                );
                groups.push(group_idx);
            }
        } else {
            let nulls0 = arr0.nulls();
            let nulls1 = arr1.nulls();
            for row in 0..n_rows {
                let valid0 = nulls0.is_none_or(|n| n.is_valid(row));
                let valid1 = nulls1.is_none_or(|n| n.is_valid(row));
                let group_idx = match (valid0, valid1) {
                    (true, true) => {
                        let v0 = slice0.get(row);
                        let v1 = slice1.get(row);
                        let key = (v0 as u128) | ((v1 as u128) << 64);
                        let h = hash_u128(key, &random_state);
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        self.table.get_or_insert_with(
                            h,
                            key,
                            || {
                                let idx = col0.len();
                                col0.push_value(v0);
                                col1.push_value(v1);
                                idx
                            },
                            &random_state,
                        )
                    }
                    (true, false) => {
                        let v0 = slice0.get(row);
                        let h = hash_u64(v0, &random_state);
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        get_or_insert_u64_limited(
                            &mut self.col0_only,
                            h,
                            v0,
                            true,
                            || {
                                let idx = col0.len();
                                col0.push_value(v0);
                                col1.push_null();
                                idx
                            },
                            &random_state,
                        )
                        .expect("can_insert is true")
                    }
                    (false, true) => {
                        let v1 = slice1.get(row);
                        let h = hash_u64(v1, &random_state);
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        get_or_insert_u64_limited(
                            &mut self.col1_only,
                            h,
                            v1,
                            true,
                            || {
                                let idx = col0.len();
                                col0.push_null();
                                col1.push_value(v1);
                                idx
                            },
                            &random_state,
                        )
                        .expect("can_insert is true")
                    }
                    (false, false) => {
                        if let Some(idx) = self.both_null {
                            idx
                        } else {
                            let idx = self.col0.len();
                            self.col0.push_null();
                            self.col1.push_null();
                            self.both_null = Some(idx);
                            idx
                        }
                    }
                };
                groups.push(group_idx);
            }
        }

        Ok(())
    }

    fn supports_limited_intern(&self) -> bool {
        true
    }

    /// Interns rows into existing groups or inserts new groups up to
    /// `max_groups`, writing `usize::MAX` for skipped rows and returning `true`
    /// if any row was skipped.
    ///
    /// Guarantees that capped misses and duplicate hits at exact table capacity
    /// never allocate or grow any of the primary or single-null hash tables.
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<bool>` to satisfy [`GroupValues`].
    fn intern_limited(
        &mut self,
        cols: &[ArrayRef],
        groups: &mut Vec<usize>,
        max_groups: usize,
    ) -> Result<bool> {
        debug_assert_eq!(cols.len(), 2);
        let arr0 = &cols[0];
        let arr1 = &cols[1];
        let n_rows = arr0.len();
        debug_assert_eq!(n_rows, arr1.len());

        groups.clear();
        groups
            .try_reserve(n_rows)
            .map_err(|e| datafusion_common::DataFusionError::ResourcesExhausted(e.to_string()))?;

        let slice0 = extract_input_slice(arr0.as_ref());
        let slice1 = extract_input_slice(arr1.as_ref());

        let random_state = self.random_state.clone();
        let has_nulls = arr0.null_count() > 0 || arr1.null_count() > 0;
        let mut skipped_any = false;

        if !has_nulls {
            self.hashes_buffer.clear();
            self.hashes_buffer
                .try_reserve(n_rows)
                .map_err(|e| datafusion_common::DataFusionError::ResourcesExhausted(e.to_string()))?;
            for row in 0..n_rows {
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                self.hashes_buffer.push(hash_u128(key, &random_state));
            }

            for row in 0..n_rows {
                if let Some(&next_h) = self.hashes_buffer.get(row + PREFETCH_DISTANCE) {
                    self.table.prefetch(next_h);
                }
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                let h = self.hashes_buffer[row];
                let can_insert = self.col0.len() < max_groups;
                let col0 = &mut self.col0;
                let col1 = &mut self.col1;
                match self.table.get_or_insert_limited(
                    h,
                    key,
                    can_insert,
                    || {
                        let idx = col0.len();
                        col0.push_value(v0);
                        col1.push_value(v1);
                        idx
                    },
                    &random_state,
                ) {
                    Some(idx) => groups.push(idx),
                    None => {
                        groups.push(usize::MAX);
                        skipped_any = true;
                    }
                }
            }
        } else {
            let nulls0 = arr0.nulls();
            let nulls1 = arr1.nulls();
            for row in 0..n_rows {
                let valid0 = nulls0.is_none_or(|n| n.is_valid(row));
                let valid1 = nulls1.is_none_or(|n| n.is_valid(row));
                let group_idx = match (valid0, valid1) {
                    (true, true) => {
                        let v0 = slice0.get(row);
                        let v1 = slice1.get(row);
                        let key = (v0 as u128) | ((v1 as u128) << 64);
                        let h = hash_u128(key, &random_state);
                        let can_insert = self.col0.len() < max_groups;
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        match self.table.get_or_insert_limited(
                            h,
                            key,
                            can_insert,
                            || {
                                let idx = col0.len();
                                col0.push_value(v0);
                                col1.push_value(v1);
                                idx
                            },
                            &random_state,
                        ) {
                            Some(idx) => idx,
                            None => {
                                skipped_any = true;
                                usize::MAX
                            }
                        }
                    }
                    (true, false) => {
                        let v0 = slice0.get(row);
                        let h = hash_u64(v0, &random_state);
                        let can_insert = self.col0.len() < max_groups;
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        match get_or_insert_u64_limited(
                            &mut self.col0_only,
                            h,
                            v0,
                            can_insert,
                            || {
                                let idx = col0.len();
                                col0.push_value(v0);
                                col1.push_null();
                                idx
                            },
                            &random_state,
                        ) {
                            Some(idx) => idx,
                            None => {
                                skipped_any = true;
                                usize::MAX
                            }
                        }
                    }
                    (false, true) => {
                        let v1 = slice1.get(row);
                        let h = hash_u64(v1, &random_state);
                        let can_insert = self.col0.len() < max_groups;
                        let col0 = &mut self.col0;
                        let col1 = &mut self.col1;
                        match get_or_insert_u64_limited(
                            &mut self.col1_only,
                            h,
                            v1,
                            can_insert,
                            || {
                                let idx = col0.len();
                                col0.push_null();
                                col1.push_value(v1);
                                idx
                            },
                            &random_state,
                        ) {
                            Some(idx) => idx,
                            None => {
                                skipped_any = true;
                                usize::MAX
                            }
                        }
                    }
                    (false, false) => {
                        if let Some(idx) = self.both_null {
                            idx
                        } else if self.col0.len() < max_groups {
                            let idx = self.col0.len();
                            self.col0.push_null();
                            self.col1.push_null();
                            self.both_null = Some(idx);
                            idx
                        } else {
                            skipped_any = true;
                            usize::MAX
                        }
                    }
                };
                groups.push(group_idx);
            }
        }

        Ok(skipped_any)
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.col0.size()
            + self.col1.size()
            + self.table.allocation_size()
            + self.col0_only.allocation_size()
            + self.col1_only.allocation_size()
            + self.hashes_buffer.allocated_size()
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn len(&self) -> usize {
        self.col0.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        match emit_to {
            EmitTo::All => {
                let a0 = self.col0.emit_all()?;
                let a1 = self.col1.emit_all()?;
                self.table.clear_shrink(0);
                // Drop hash tables instead of memset-clearing their control bytes.
                let _ = std::mem::take(&mut self.col0_only);
                let _ = std::mem::take(&mut self.col1_only);
                self.both_null = None;
                Ok(vec![a0, a1])
            }
            EmitTo::First(n) => {
                if n == self.len() {
                    return self.emit(EmitTo::All);
                }
                let a0 = self.col0.emit_first(n)?;
                let a1 = self.col1.emit_first(n)?;
                self.table.retain_shift(n);
                self.col0_only.retain(|(_, idx)| match idx.checked_sub(n) {
                    Some(new_idx) => {
                        *idx = new_idx;
                        true
                    }
                    None => false,
                });
                self.col1_only.retain(|(_, idx)| match idx.checked_sub(n) {
                    Some(new_idx) => {
                        *idx = new_idx;
                        true
                    }
                    None => false,
                });
                self.both_null = self.both_null.and_then(|idx| idx.checked_sub(n));
                Ok(vec![a0, a1])
            }
        }
    }

    fn values_preserving(&mut self, selection: GroupSelection<'_>) -> Result<Vec<ArrayRef>> {
        selection.validate_num_groups(self.len())?;
        Ok(vec![
            self.col0.values_preserving(selection)?,
            self.col1.values_preserving(selection)?,
        ])
    }

    fn supports_values_preserving(&self) -> bool {
        true
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.col0.clear_shrink(num_rows);
        self.col1.clear_shrink(num_rows);
        self.table.clear_shrink(num_rows);
        self.col0_only.clear();
        self.col0_only.shrink_to(0, |_| 0);
        self.col1_only.clear();
        self.col1_only.shrink_to(0, |_| 0);
        self.both_null = None;
        self.hashes_buffer.clear();
        self.hashes_buffer.shrink_to(num_rows);
    }

    fn shrink_to_fit(&mut self) {
        let random_state = self.random_state.clone();
        self.col0.shrink_to_fit();
        self.col1.shrink_to_fit();
        self.table.shrink_to_fit(&random_state);
        self.col0_only
            .shrink_to_fit(|&(k, _)| hash_u64(k, &random_state));
        self.col1_only
            .shrink_to_fit(|&(k, _)| hash_u64(k, &random_state));
        self.hashes_buffer.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{AsArray, Date32Array, Int32Array, Int64Array};
    use arrow::datatypes::{Date32Type, Field, Int32Type, Int64Type};

    use super::*;

    #[test]
    fn test_two_primitive_null_combinations_and_emit() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        assert!(GroupValuesTwoPrimitive::supports_schema(&schema));

        let mut gv = GroupValuesTwoPrimitive::new(&schema);
        let col0: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(1),
            Some(1),
            Some(1),
            None,
            None,
            Some(1),
            None,
            None,
            Some(i64::MIN),
            Some(i64::MAX),
        ]));
        let col1: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(10),
            None,
            Some(10),
            Some(10),
            None,
            None,
            Some(10),
            None,
            Some(i32::MIN),
            Some(i32::MAX),
        ]));

        let mut groups = Vec::new();
        gv.intern(&[col0, col1], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 0, 2, 3, 1, 2, 3, 4, 5]);
        assert_eq!(gv.len(), 6);

        // Preserve selected indices
        let sel = GroupSelection::try_from_indices(&[3, 0, 5, 1, 2], gv.len()).unwrap();
        let preserved = gv.values_preserving(sel).unwrap();
        assert_eq!(
            preserved[0].as_primitive::<Int64Type>(),
            &Int64Array::from(vec![None, Some(1), Some(i64::MAX), Some(1), None])
        );
        assert_eq!(
            preserved[1].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![None, Some(10), Some(i32::MAX), None, Some(10)])
        );

        // Emit first 2 groups and verify remaining indices shift cleanly
        let first = gv.emit(EmitTo::First(2)).unwrap();
        assert_eq!(
            first[0].as_primitive::<Int64Type>(),
            &Int64Array::from(vec![Some(1), Some(1)])
        );
        assert_eq!(
            first[1].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(10), None])
        );
        assert_eq!(gv.len(), 4);

        // Re-intern previously remaining keys (None, Some(10)) -> 0, (None, None) -> 1, and a new (Some(1), Some(10)) -> 4
        let c0: ArrayRef = Arc::new(Int64Array::from(vec![None, None, Some(1)]));
        let c1: ArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(10)]));
        gv.intern(&[c0, c1], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 4]);

        let rest = gv.emit(EmitTo::All).unwrap();
        assert_eq!(
            rest[0].as_primitive::<Int64Type>(),
            &Int64Array::from(vec![None, None, Some(i64::MIN), Some(i64::MAX), Some(1)])
        );
        assert_eq!(
            rest[1].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(10), None, Some(i32::MIN), Some(i32::MAX), Some(10)])
        );
        assert!(gv.is_empty());
    }

    #[test]
    fn test_two_primitive_two_level_promotion_and_dates() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("url_hash", DataType::Int64, false),
            Field::new("event_date", DataType::Date32, false),
        ]));
        let mut gv = GroupValuesTwoPrimitive::new(&schema);
        let n = TWO_LEVEL_THRESHOLD + 2_000;
        let c0: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let c1: ArrayRef = Arc::new(Date32Array::from_iter_values((0..n as i32).map(|i| i % 365)));

        let mut groups = Vec::new();
        gv.intern(&[Arc::clone(&c0), Arc::clone(&c1)], &mut groups)
            .unwrap();
        assert!(gv.table.is_two_level());
        assert_eq!(gv.len(), n);
        assert_eq!(groups, (0..n).collect::<Vec<_>>());

        // Duplicate pass must match every group without inserting.
        let mut groups2 = Vec::new();
        gv.intern(&[Arc::clone(&c0), Arc::clone(&c1)], &mut groups2)
            .unwrap();
        assert_eq!(groups2, groups);
        assert_eq!(gv.len(), n);

        let emitted = gv.emit(EmitTo::All).unwrap();
        assert_eq!(emitted[0].as_primitive::<Int64Type>(), c0.as_primitive::<Int64Type>());
        assert_eq!(emitted[1].as_primitive::<Date32Type>(), c1.as_primitive::<Date32Type>());
        assert!(!gv.table.is_two_level());
    }

    #[test]
    fn test_two_primitive_collision_family_distribution_and_promotion() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt64, false),
            Field::new("b", DataType::UInt64, false),
        ]));
        let mut gv = GroupValuesTwoPrimitive::new(&schema);

        // Verify the old linear-XOR cancellation family `col0 = b * C, col1 = b`
        // distributes across many radix buckets rather than collapsing to one.
        let mut seen_buckets = std::collections::HashSet::new();
        for b in 0..1_024u64 {
            let col0 = b.wrapping_mul(TWO_LEVEL_HASH_MIX);
            let key = (col0 as u128) | ((b as u128) << 64);
            seen_buckets.insert(two_level_bucket(hash_u128(key, &gv.random_state)));
        }
        assert!(
            seen_buckets.len() > 100,
            "expected collision-family hashes to spread across >100 buckets, got {}",
            seen_buckets.len()
        );

        // Insert collision-family pairs before and across two-level promotion,
        // verifying distinctness and exact duplicate lookup.
        let n = TWO_LEVEL_THRESHOLD + 512;
        let c0: ArrayRef = Arc::new(arrow::array::UInt64Array::from_iter_values(
            (0..n as u64).map(|b| b.wrapping_mul(TWO_LEVEL_HASH_MIX)),
        ));
        let c1: ArrayRef = Arc::new(arrow::array::UInt64Array::from_iter_values(0..n as u64));

        // First insert a pre-promotion slice.
        let mut groups = Vec::new();
        gv.intern(&[c0.slice(0, 1_024), c1.slice(0, 1_024)], &mut groups)
            .unwrap();
        assert!(!gv.table.is_two_level());
        assert_eq!(gv.len(), 1_024);
        assert_eq!(groups, (0..1_024).collect::<Vec<_>>());

        // Duplicate lookup before promotion.
        let mut dup_groups = Vec::new();
        gv.intern(&[c0.slice(0, 1_024), c1.slice(0, 1_024)], &mut dup_groups)
            .unwrap();
        assert_eq!(dup_groups, groups);
        assert_eq!(gv.len(), 1_024);

        // Insert the remainder to trigger two-level promotion.
        gv.intern(&[c0.slice(1_024, n - 1_024), c1.slice(1_024, n - 1_024)], &mut groups)
            .unwrap();
        assert!(gv.table.is_two_level());
        assert_eq!(gv.len(), n);
        assert_eq!(groups, (1_024..n).collect::<Vec<_>>());

        // Duplicate lookup after promotion.
        gv.intern(&[c0, c1], &mut dup_groups).unwrap();
        assert_eq!(dup_groups, (0..n).collect::<Vec<_>>());
        assert_eq!(gv.len(), n);
    }

    #[test]
    fn test_two_primitive_single_null_capped_and_at_capacity_no_alloc() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));

        // 1. max_groups == 0: rejected single-null keys in both orientations must
        //    never allocate `col0_only` or `col1_only`.
        let mut gv = GroupValuesTwoPrimitive::new(&schema);
        let c0: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(2), None]));
        let c1: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(10), None, Some(20)]));
        let mut groups = Vec::new();
        let skipped = gv.intern_limited(&[c0, c1], &mut groups, 0).unwrap();
        assert!(skipped);
        assert_eq!(groups, vec![usize::MAX; 4]);
        assert_eq!(gv.len(), 0);
        assert_eq!(gv.col0_only.allocation_size(), 0);
        assert_eq!(gv.col1_only.allocation_size(), 0);

        // 2. Fill `col0_only` to its exact capacity, then verify duplicate hits
        //    and capped misses do not grow `col0_only`.
        let mut gv0 = GroupValuesTwoPrimitive::new(&schema);
        let seed_c0: ArrayRef = Arc::new(Int64Array::from(vec![Some(0)]));
        let seed_c1: ArrayRef = Arc::new(Int32Array::from(vec![None]));
        gv0.intern(&[seed_c0, seed_c1], &mut groups).unwrap();
        let cap0 = gv0.col0_only.capacity();
        assert!(cap0 >= 1);
        if cap0 > 1 {
            let fill_c0: ArrayRef =
                Arc::new(Int64Array::from_iter((1..cap0 as i64).map(Some)));
            let fill_c1: ArrayRef = Arc::new(Int32Array::from(vec![None; cap0 - 1]));
            gv0.intern(&[fill_c0, fill_c1], &mut groups).unwrap();
        }
        assert_eq!(gv0.col0_only.len(), gv0.col0_only.capacity());
        let alloc_before = gv0.col0_only.allocation_size();

        // Duplicate hits at exact capacity (both `intern` and `intern_limited`).
        let dup_c0: ArrayRef = Arc::new(Int64Array::from(vec![Some(0), Some((cap0 - 1) as i64)]));
        let dup_c1: ArrayRef = Arc::new(Int32Array::from(vec![None, None]));
        gv0.intern(&[Arc::clone(&dup_c0), Arc::clone(&dup_c1)], &mut groups)
            .unwrap();
        assert_eq!(groups, vec![0, cap0 - 1]);
        assert_eq!(gv0.col0_only.allocation_size(), alloc_before);

        // Capped miss + duplicate hit at exact capacity.
        let cap_c0: ArrayRef = Arc::new(Int64Array::from(vec![Some(0), Some(999_999)]));
        let cap_c1: ArrayRef = Arc::new(Int32Array::from(vec![None, None]));
        let skipped = gv0.intern_limited(&[cap_c0, cap_c1], &mut groups, cap0).unwrap();
        assert!(skipped);
        assert_eq!(groups, vec![0, usize::MAX]);
        assert_eq!(gv0.col0_only.allocation_size(), alloc_before);

        // 3. Same check for `col1_only` (`(None, Some(v1))`).
        let mut gv1 = GroupValuesTwoPrimitive::new(&schema);
        let seed_c0: ArrayRef = Arc::new(Int64Array::from(vec![None]));
        let seed_c1: ArrayRef = Arc::new(Int32Array::from(vec![Some(0)]));
        gv1.intern(&[seed_c0, seed_c1], &mut groups).unwrap();
        let cap1 = gv1.col1_only.capacity();
        assert!(cap1 >= 1);
        if cap1 > 1 {
            let fill_c0: ArrayRef = Arc::new(Int64Array::from(vec![None; cap1 - 1]));
            let fill_c1: ArrayRef =
                Arc::new(Int32Array::from_iter((1..cap1 as i32).map(Some)));
            gv1.intern(&[fill_c0, fill_c1], &mut groups).unwrap();
        }
        assert_eq!(gv1.col1_only.len(), gv1.col1_only.capacity());
        let alloc_before = gv1.col1_only.allocation_size();

        let dup_c0: ArrayRef = Arc::new(Int64Array::from(vec![None, None]));
        let dup_c1: ArrayRef = Arc::new(Int32Array::from(vec![Some(0), Some((cap1 - 1) as i32)]));
        gv1.intern(&[dup_c0, dup_c1], &mut groups).unwrap();
        assert_eq!(groups, vec![0, cap1 - 1]);
        assert_eq!(gv1.col1_only.allocation_size(), alloc_before);

        let cap_c0: ArrayRef = Arc::new(Int64Array::from(vec![None, None]));
        let cap_c1: ArrayRef = Arc::new(Int32Array::from(vec![Some(0), Some(999_999)]));
        let skipped = gv1.intern_limited(&[cap_c0, cap_c1], &mut groups, cap1).unwrap();
        assert!(skipped);
        assert_eq!(groups, vec![0, usize::MAX]);
        assert_eq!(gv1.col1_only.allocation_size(), alloc_before);
    }

    #[test]
    fn test_u128_radix_bucket_compact_slot_and_retain_shift() {
        assert_eq!(size_of::<U128Slot>(), 24);

        let mut bucket = U128RadixBucket::with_capacity(16);
        for i in 0..150usize {
            let key = ((i as u128) << 64) | (i as u128 * 7);
            let sub_hash = two_level_sub_hash(i as u64);
            bucket.prefetch(sub_hash);
            let tag = u128_bucket_tag(sub_hash);
            let slot_idx = bucket.probe(tag, key).unwrap_err();
            bucket.insert_at(slot_idx, tag, key, i);
        }
        bucket.retain_shift(50);
        assert_eq!(bucket.len, 100);
        for i in 0..50usize {
            let key = ((i as u128) << 64) | (i as u128 * 7);
            let tag = u128_bucket_tag(two_level_sub_hash(i as u64));
            assert!(bucket.probe(tag, key).is_err());
        }
        for i in 50..150usize {
            let key = ((i as u128) << 64) | (i as u128 * 7);
            let tag = u128_bucket_tag(two_level_sub_hash(i as u64));
            assert_eq!(bucket.probe(tag, key), Ok(i - 50));
        }
        bucket.shrink_to_fit();
        for i in 50..150usize {
            let key = ((i as u128) << 64) | (i as u128 * 7);
            let tag = u128_bucket_tag(two_level_sub_hash(i as u64));
            assert_eq!(bucket.probe(tag, key), Ok(i - 50));
        }
    }
}
