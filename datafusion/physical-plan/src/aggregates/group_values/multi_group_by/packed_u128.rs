// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Flat `u128`-packed [`GroupValues`] specialization for multi-column (`2..=8`)
//! fixed-width integer, temporal, and boolean `GROUP BY` keys whose total
//! packed byte width fits in at most 16 bytes.

#[cfg(not(feature = "force_hash_collisions"))]
use std::hash::BuildHasher;
use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayData, ArrayRef, AsArray, BooleanArray, BooleanBufferBuilder,
    NullBufferBuilder, make_array,
};
use arrow::buffer::Buffer;
use arrow::datatypes::{
    DataType, Date32Type, Date64Type, DurationMicrosecondType, DurationMillisecondType,
    DurationNanosecondType, DurationSecondType, Int8Type, Int16Type, Int32Type,
    Int64Type, Schema, SchemaRef, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimeUnit, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::hash_utils::RandomState;
use datafusion_common::{Result, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};

use crate::aggregates::group_values::GroupValues;

/// Lookahead distance (in rows) for AMAC software-pipelined prefetching of
/// hash-table `ctrl`/`slots` during batch probing.
const PREFETCH_DISTANCE: usize = 16;

/// Issues a non-blocking read prefetch hint for `ptr` into L1 cache.
#[inline]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting architectural cache hint.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Number of control bytes probed in parallel per SwissTable group step.
const GROUP_WIDTH: usize = 16;

/// Portable 16-byte SWAR exact byte match on two `u64` words (zero carries
/// across byte lanes; bit `i` of the returned `u16` is 1 iff byte `i == byte`).
#[cfg(any(not(target_arch = "x86_64"), test))]
#[inline]
fn swar_match_byte_16(lo: u64, hi: u64, byte: u8) -> u16 {
    const LO_BITS: u64 = 0x0101_0101_0101_0101;
    const HI_MASK: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const PACK_MUL: u64 = 0x0102_0408_1020_4080;

    let splat = LO_BITS.wrapping_mul(byte as u64);

    let x_lo = lo ^ splat;
    let eq_lo = !(((x_lo & HI_MASK).wrapping_add(HI_MASK)) | x_lo | HI_MASK);
    let m_lo = ((eq_lo >> 7).wrapping_mul(PACK_MUL) >> 56) as u8;

    let x_hi = hi ^ splat;
    let eq_hi = !(((x_hi & HI_MASK).wrapping_add(HI_MASK)) | x_hi | HI_MASK);
    let m_hi = ((eq_hi >> 7).wrapping_mul(PACK_MUL) >> 56) as u8;

    (m_lo as u16) | ((m_hi as u16) << 8)
}

/// 16-byte SwissTable control group loaded from `ctrl[pos..pos + 16]`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct CtrlGroup(std::arch::x86_64::__m128i);

#[cfg(target_arch = "x86_64")]
impl CtrlGroup {
    /// # Safety
    /// `ptr` must be valid for reading [`GROUP_WIDTH`] (16) contiguous bytes.
    #[inline]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: SSE2 is baseline on all x86_64 targets; caller guarantees 16 readable bytes.
        Self(unsafe { std::arch::x86_64::_mm_loadu_si128(ptr.cast()) })
    }

    #[inline]
    fn match_byte(self, byte: u8) -> u16 {
        // SAFETY: SSE2 is baseline on all x86_64 targets.
        unsafe {
            let cmp = std::arch::x86_64::_mm_cmpeq_epi8(
                self.0,
                std::arch::x86_64::_mm_set1_epi8(byte as i8),
            );
            std::arch::x86_64::_mm_movemask_epi8(cmp) as u16
        }
    }

    #[inline]
    fn match_empty(self) -> u16 {
        self.match_byte(0)
    }
}

/// 16-byte SwissTable control group loaded from `ctrl[pos..pos + 16]`.
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct CtrlGroup(u64, u64);

#[cfg(not(target_arch = "x86_64"))]
impl CtrlGroup {
    /// # Safety
    /// `ptr` must be valid for reading [`GROUP_WIDTH`] (16) contiguous bytes.
    #[inline]
    unsafe fn load(ptr: *const u8) -> Self {
        // SAFETY: caller guarantees 16 readable bytes at `ptr`.
        let bytes: [u8; GROUP_WIDTH] =
            unsafe { ptr.cast::<[u8; GROUP_WIDTH]>().read_unaligned() };
        let lo = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
            bytes[7],
        ]);
        let hi = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
            bytes[15],
        ]);
        Self(lo, hi)
    }

    #[inline]
    fn match_byte(self, byte: u8) -> u16 {
        swar_match_byte_16(self.0, self.1, byte)
    }

    #[inline]
    fn match_empty(self) -> u16 {
        self.match_byte(0)
    }
}

/// Computes a non-zero 7-bit H2 tag from the top 7 bits of `hash`.
#[inline]
const fn h2_tag(hash: u64) -> u8 {
    ((hash >> 57) as u8) | 0x80
}

/// 16-byte group-probed SwissTable storing `(hash, group_idx)` pairs with a
/// mirrored 1-byte H2 tag directory (`ctrl`) at `<= 75%` load factor and dense
/// `slots` array, supporting 16-slot AMAC software-pipelined prefetching of
/// both `ctrl[idx]` and `slots[idx]`.
struct FlatPackedMap {
    ctrl: Vec<u8>,
    slots: Vec<(u64, usize)>,
    len: usize,
    mask: usize,
    growth_limit: usize,
}

impl FlatPackedMap {
    fn new() -> Self {
        Self {
            ctrl: Vec::new(),
            slots: Vec::new(),
            len: 0,
            mask: 0,
            growth_limit: 0,
        }
    }

    fn with_capacity(min_entries: usize) -> Self {
        if min_entries == 0 {
            return Self::new();
        }
        let needed = min_entries.saturating_mul(4).div_ceil(3).max(GROUP_WIDTH);
        let cap = needed.next_power_of_two();
        Self {
            ctrl: vec![0u8; cap + GROUP_WIDTH],
            slots: vec![(0, 0); cap],
            len: 0,
            mask: cap - 1,
            growth_limit: cap - (cap >> 2),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.growth_limit
    }

    #[inline]
    fn allocation_size(&self) -> usize {
        self.ctrl.allocated_size() + self.slots.allocated_size()
    }

    /// Writes `tag` into `ctrl[idx]` and its mirrored sentinel byte when
    /// `idx < GROUP_WIDTH`.
    #[inline]
    fn set_ctrl(&mut self, idx: usize, tag: u8) {
        let mirror = (idx.wrapping_sub(GROUP_WIDTH) & self.mask) + GROUP_WIDTH;
        debug_assert!(idx < self.slots.len());
        debug_assert!(mirror < self.ctrl.len());
        // SAFETY: `idx < cap` and `mirror < cap + GROUP_WIDTH == self.ctrl.len()`.
        unsafe {
            *self.ctrl.get_unchecked_mut(idx) = tag;
            *self.ctrl.get_unchecked_mut(mirror) = tag;
        }
    }

    #[inline]
    fn prefetch(&self, hash: u64) {
        if !self.slots.is_empty() {
            let idx = (hash as usize) & self.mask;
            // SAFETY: `idx <= self.mask < self.slots.len() < self.ctrl.len()`.
            unsafe {
                prefetch_read(self.ctrl.as_ptr().add(idx));
                prefetch_read(self.slots.as_ptr().add(idx));
            }
        }
    }

    fn reserve(&mut self, min_entries: usize) {
        if self.growth_limit >= min_entries {
            return;
        }
        let needed = min_entries.saturating_mul(4).div_ceil(3).max(GROUP_WIDTH);
        let new_cap = needed.next_power_of_two();
        self.rehash_to(new_cap);
    }

    #[inline]
    fn clear(&mut self) {
        if !self.ctrl.is_empty() {
            self.ctrl.fill(0);
        }
        self.len = 0;
    }

    #[inline]
    fn find(&self, hash: u64, key: u128, keys: &[u128]) -> Option<usize> {
        if self.len == 0 {
            return None;
        }
        let tag = h2_tag(hash);
        let mask = self.mask;
        let mut pos = (hash as usize) & mask;
        let mut stride = 0usize;
        loop {
            // SAFETY: `pos <= mask < cap` and `ctrl.len() == cap + GROUP_WIDTH`.
            let group = unsafe { CtrlGroup::load(self.ctrl.as_ptr().add(pos)) };
            let mut matches = group.match_byte(tag);
            while matches != 0 {
                let bit = matches.trailing_zeros() as usize;
                matches &= matches - 1;
                let idx = (pos + bit) & mask;
                // SAFETY: `idx <= mask < self.slots.len()`.
                let &(h, g) = unsafe { self.slots.get_unchecked(idx) };
                // SAFETY: every `g` stored in `slots` is a valid index in `keys`.
                if h == hash && unsafe { *keys.get_unchecked(g) } == key {
                    return Some(g);
                }
            }
            if group.match_empty() != 0 {
                return None;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & mask;
        }
    }

    /// Looks up `(hash, key)` or inserts a new group into `keys` and this map
    /// in a single 16-byte group probe.
    #[inline]
    fn get_or_insert(&mut self, hash: u64, key: u128, keys: &mut Vec<u128>) -> usize {
        if self.len < self.growth_limit {
            let tag = h2_tag(hash);
            let mask = self.mask;
            let mut pos = (hash as usize) & mask;
            let mut stride = 0usize;
            loop {
                // SAFETY: `pos <= mask < cap` and `ctrl.len() == cap + GROUP_WIDTH`.
                let group = unsafe { CtrlGroup::load(self.ctrl.as_ptr().add(pos)) };
                let mut matches = group.match_byte(tag);
                while matches != 0 {
                    let bit = matches.trailing_zeros() as usize;
                    matches &= matches - 1;
                    let idx = (pos + bit) & mask;
                    // SAFETY: `idx <= mask < self.slots.len()`.
                    let &(h, g) = unsafe { self.slots.get_unchecked(idx) };
                    // SAFETY: every `g` stored in `slots` is a valid index in `keys`.
                    if h == hash && unsafe { *keys.get_unchecked(g) } == key {
                        return g;
                    }
                }
                let empty = group.match_empty();
                if empty != 0 {
                    let idx = (pos + empty.trailing_zeros() as usize) & mask;
                    let g = keys.len();
                    keys.push(key);
                    self.set_ctrl(idx, tag);
                    // SAFETY: `idx <= mask < self.slots.len()`.
                    unsafe {
                        *self.slots.get_unchecked_mut(idx) = (hash, g);
                    }
                    self.len += 1;
                    return g;
                }
                stride += GROUP_WIDTH;
                pos = (pos + stride) & mask;
            }
        }

        if let Some(g) = self.find(hash, key, keys) {
            return g;
        }
        let old_cap = self.slots.len();
        let new_cap = if old_cap == 0 {
            GROUP_WIDTH
        } else {
            old_cap
                .checked_mul(2)
                .expect("FlatPackedMap capacity overflow")
        };
        self.rehash_to(new_cap);
        let g = keys.len();
        keys.push(key);
        self.insert_unique_unchecked(hash, g);
        g
    }

    #[inline]
    fn insert_unique_unchecked(&mut self, hash: u64, g: usize) {
        let tag = h2_tag(hash);
        let mask = self.mask;
        let mut pos = (hash as usize) & mask;
        let mut stride = 0usize;
        loop {
            // SAFETY: `pos <= mask < cap` and `ctrl.len() == cap + GROUP_WIDTH`.
            let group = unsafe { CtrlGroup::load(self.ctrl.as_ptr().add(pos)) };
            let empty = group.match_empty();
            if empty != 0 {
                let idx = (pos + empty.trailing_zeros() as usize) & mask;
                self.set_ctrl(idx, tag);
                // SAFETY: `idx <= mask < self.slots.len()`.
                unsafe {
                    *self.slots.get_unchecked_mut(idx) = (hash, g);
                }
                self.len += 1;
                return;
            }
            stride += GROUP_WIDTH;
            pos = (pos + stride) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn rehash_to(&mut self, new_cap: usize) {
        let old_cap = self.slots.len();
        let mut new_ctrl = vec![0u8; new_cap + GROUP_WIDTH];
        let mut new_slots = vec![(0u64, 0usize); new_cap];
        let new_mask = new_cap - 1;

        for i in 0..old_cap {
            if self.ctrl[i] != 0 {
                let (h, g) = self.slots[i];
                let tag = h2_tag(h);
                let mut pos = (h as usize) & new_mask;
                let mut stride = 0usize;
                loop {
                    // SAFETY: `pos <= new_mask < new_cap` and `new_ctrl.len() == new_cap + GROUP_WIDTH`.
                    let group = unsafe { CtrlGroup::load(new_ctrl.as_ptr().add(pos)) };
                    let empty = group.match_empty();
                    if empty != 0 {
                        let idx = (pos + empty.trailing_zeros() as usize) & new_mask;
                        let mirror =
                            (idx.wrapping_sub(GROUP_WIDTH) & new_mask) + GROUP_WIDTH;
                        new_ctrl[idx] = tag;
                        new_ctrl[mirror] = tag;
                        new_slots[idx] = (h, g);
                        break;
                    }
                    stride += GROUP_WIDTH;
                    pos = (pos + stride) & new_mask;
                }
            }
        }

        self.ctrl = new_ctrl;
        self.slots = new_slots;
        self.mask = new_mask;
        self.growth_limit = new_cap - (new_cap >> 2);
    }

    /// Removes all entries with `group_idx < n` and shifts surviving group
    /// indices down by `n`, rebuilding the open-addressed table cleanly.
    fn retain_shifted(&mut self, n: usize) {
        let remaining = self.len.saturating_sub(n);
        if remaining == 0 {
            self.clear();
            return;
        }
        let needed = remaining.saturating_mul(4).div_ceil(3).max(GROUP_WIDTH);
        let new_cap = needed.next_power_of_two();
        let mut new_ctrl = vec![0u8; new_cap + GROUP_WIDTH];
        let mut new_slots = vec![(0u64, 0usize); new_cap];
        let new_mask = new_cap - 1;
        let mut new_len = 0usize;

        for i in 0..self.slots.len() {
            if self.ctrl[i] != 0 {
                let (h, g) = self.slots[i];
                if let Some(new_g) = g.checked_sub(n) {
                    let tag = h2_tag(h);
                    let mut pos = (h as usize) & new_mask;
                    let mut stride = 0usize;
                    loop {
                        // SAFETY: `pos <= new_mask < new_cap` and `new_ctrl.len() == new_cap + GROUP_WIDTH`.
                        let group =
                            unsafe { CtrlGroup::load(new_ctrl.as_ptr().add(pos)) };
                        let empty = group.match_empty();
                        if empty != 0 {
                            let idx = (pos + empty.trailing_zeros() as usize) & new_mask;
                            let mirror =
                                (idx.wrapping_sub(GROUP_WIDTH) & new_mask) + GROUP_WIDTH;
                            new_ctrl[idx] = tag;
                            new_ctrl[mirror] = tag;
                            new_slots[idx] = (h, new_g);
                            new_len += 1;
                            break;
                        }
                        stride += GROUP_WIDTH;
                        pos = (pos + stride) & new_mask;
                    }
                }
            }
        }

        self.ctrl = new_ctrl;
        self.slots = new_slots;
        self.len = new_len;
        self.mask = new_mask;
        self.growth_limit = new_cap - (new_cap >> 2);
    }

    fn shrink_to_fit(&mut self) {
        if self.len == 0 {
            *self = Self::new();
            return;
        }
        let needed = self.len.saturating_mul(4).div_ceil(3).max(GROUP_WIDTH);
        let target_cap = needed.next_power_of_two();
        if target_cap < self.slots.len() {
            self.rehash_to(target_cap);
        }
    }
}

/// Maximum number of columns packed into a single `u128` key (matches the 8
/// bits available in the reserved high null-bitmask byte).
const MAX_PACKED_COLS: usize = 8;

/// Bit offset of the per-column null bitmask byte (`bits 120..127`) when total
/// payload width is at most 15 bytes.
const NULL_MASK_BIT_SHIFT: u32 = 120;

/// Hashes a packed `u128` key using DataFusion's standard [`RandomState`].
#[inline]
fn hash_packed_u128(key: u128, random_state: &RandomState) -> u64 {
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

/// Fixed-width byte representation of one column packed into a `u128` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackedColKind {
    Bool,
    W1,
    W2,
    W4,
    W8,
}

impl PackedColKind {
    /// Returns the packed representation if `dt` is a bit-exact fixed-width
    /// integer, temporal, or boolean type (explicitly excluding floats to
    /// preserve IEEE `NaN` / `-0.0` normalization semantics).
    fn from_data_type(dt: &DataType) -> Option<Self> {
        match dt {
            DataType::Boolean => Some(Self::Bool),
            DataType::Int8 | DataType::UInt8 => Some(Self::W1),
            DataType::Int16 | DataType::UInt16 => Some(Self::W2),
            DataType::Int32
            | DataType::UInt32
            | DataType::Date32
            | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond) => {
                Some(Self::W4)
            }
            DataType::Int64
            | DataType::UInt64
            | DataType::Date64
            | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_) => Some(Self::W8),
            _ => None,
        }
    }

    /// Packed width in bytes within the `u128` key.
    #[inline]
    const fn byte_width(self) -> usize {
        match self {
            Self::Bool | Self::W1 => 1,
            Self::W2 => 2,
            Self::W4 => 4,
            Self::W8 => 8,
        }
    }
}

/// Per-column layout descriptor for packing and unpacking a `u128` key.
#[derive(Debug, Clone)]
struct PackedColMeta {
    data_type: DataType,
    kind: PackedColKind,
    bit_shift: u32,
}

/// Borrowed raw typed slice for one input column during batch packing.
enum PackedInputCol<'a> {
    Bool(&'a BooleanArray),
    W1(&'a [u8]),
    W2(&'a [u16]),
    W4(&'a [u32]),
    W8(&'a [u64]),
}

/// Extracts an offset-adjusted typed slice directly from a supported Arrow
/// column without allocating an [`ArrayData`].
///
/// # Panics
///
/// Panics if `arr.data_type()` is not accepted by [`PackedColKind::from_data_type`].
fn extract_input_col(arr: &dyn Array) -> PackedInputCol<'_> {
    macro_rules! as_unsigned_slice {
        ($arr:expr, $ty:ty, $u:ty, $variant:ident) => {{
            let slice = $arr.as_primitive::<$ty>().values().as_ref();
            // SAFETY: `$ty::Native` and `$u` have identical size and alignment
            // with no padding bytes; every bit pattern is valid for `$u`.
            let raw = unsafe {
                std::slice::from_raw_parts(slice.as_ptr().cast::<$u>(), slice.len())
            };
            PackedInputCol::$variant(raw)
        }};
    }

    match arr.data_type() {
        DataType::Boolean => PackedInputCol::Bool(arr.as_boolean()),
        DataType::Int8 => as_unsigned_slice!(arr, Int8Type, u8, W1),
        DataType::UInt8 => PackedInputCol::W1(arr.as_primitive::<UInt8Type>().values()),
        DataType::Int16 => as_unsigned_slice!(arr, Int16Type, u16, W2),
        DataType::UInt16 => PackedInputCol::W2(arr.as_primitive::<UInt16Type>().values()),
        DataType::Int32 => as_unsigned_slice!(arr, Int32Type, u32, W4),
        DataType::UInt32 => PackedInputCol::W4(arr.as_primitive::<UInt32Type>().values()),
        DataType::Date32 => as_unsigned_slice!(arr, Date32Type, u32, W4),
        DataType::Time32(TimeUnit::Second) => {
            as_unsigned_slice!(arr, Time32SecondType, u32, W4)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            as_unsigned_slice!(arr, Time32MillisecondType, u32, W4)
        }
        DataType::Int64 => as_unsigned_slice!(arr, Int64Type, u64, W8),
        DataType::UInt64 => PackedInputCol::W8(arr.as_primitive::<UInt64Type>().values()),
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
        dt => unreachable!("unsupported packed u128 data type: {dt}"),
    }
}

/// Flat `u128`-packed [`GroupValues`] for `2..=8` fixed-width non-float
/// primitive / temporal / boolean columns whose combined byte width is at most
/// 16 bytes.
///
/// # Null handling
///
/// - When total payload width is `<= 15` bytes, the high byte (`bits 120..127`)
///   stores a 1-bit-per-column null bitmask (`1` = NULL, with payload bits
///   canonicalized to `0`), supporting arbitrary null combinations across up to
///   8 columns in a single `u128` without fallback tables.
/// - When total payload width is exactly `16` bytes (e.g. `(Int64, Int64)`),
///   [`Self::supports_schema`] requires every field to be non-nullable so no
///   null-bitmask collision is possible.
///
/// # Storage layout
///
/// Distinct keys are stored densely in `keys: Vec<u128>` indexed by group ID,
/// and `map: HashTable<(u64, usize)>` stores `(hash, group_idx)` pairs (16 bytes
/// per slot on 64-bit targets). Storing the hash alongside `group_idx` avoids
/// recomputing hashes during table growth and supports caller-supplied hashes
/// via [`GroupValues::intern_with_hashes`].
pub struct GroupValuesPackedU128 {
    /// Column layout descriptors in schema order.
    cols: Vec<PackedColMeta>,
    /// True when total payload width <= 15 bytes and bits 120..127 store nulls.
    has_null_byte: bool,
    /// Dense group-id-indexed packed `u128` keys.
    keys: Vec<u128>,
    /// Flat tag-indexed hash table storing `(hash, group_idx)` pairs.
    map: FlatPackedMap,
    /// Reusable per-batch scratch buffer of packed `u128` keys.
    packed_keys_buf: Vec<u128>,
    /// Reusable per-batch scratch buffer of 64-bit hashes for AMAC prefetching.
    hashes_buf: Vec<u64>,
    /// Per-instance hash state for internal hashing.
    random_state: RandomState,
    /// True when the currently populated entries were inserted via
    /// [`GroupValues::intern_with_hashes`] rather than internal hashing.
    using_external_hashes: bool,
}

impl GroupValuesPackedU128 {
    /// Returns `true` if `schema` has `2..=8` supported fixed-width non-float
    /// primitive/temporal/boolean columns whose total packed width is at most
    /// 16 bytes (requiring non-nullable fields when total width equals 16).
    pub fn supports_schema(schema: &Schema) -> bool {
        let num_cols = schema.fields().len();
        if !(2..=MAX_PACKED_COLS).contains(&num_cols) {
            return false;
        }
        let mut total_bytes = 0usize;
        for field in schema.fields() {
            let Some(kind) = PackedColKind::from_data_type(field.data_type()) else {
                return false;
            };
            total_bytes += kind.byte_width();
            if total_bytes > 16 {
                return false;
            }
        }
        if total_bytes == 16 {
            schema.fields().iter().all(|f| !f.is_nullable())
        } else {
            true
        }
    }

    /// Creates a new [`GroupValuesPackedU128`] for a supported multi-column
    /// schema.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::supports_schema`] returns `false` for `schema`.
    pub fn new(schema: &SchemaRef) -> Self {
        assert!(
            Self::supports_schema(schema.as_ref()),
            "schema not supported by GroupValuesPackedU128: {schema:?}"
        );
        let mut cols = Vec::with_capacity(schema.fields().len());
        let mut byte_offset = 0usize;
        for field in schema.fields() {
            let kind = PackedColKind::from_data_type(field.data_type())
                .expect("validated by supports_schema");
            cols.push(PackedColMeta {
                data_type: field.data_type().clone(),
                kind,
                bit_shift: (byte_offset * 8) as u32,
            });
            byte_offset += kind.byte_width();
        }
        Self {
            cols,
            has_null_byte: byte_offset <= 15,
            keys: Vec::new(),
            map: FlatPackedMap::new(),
            packed_keys_buf: Vec::new(),
            hashes_buf: Vec::new(),
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
            using_external_hashes: false,
        }
    }

    /// Packs all rows of `cols` into `self.packed_keys_buf` column-by-column.
    fn pack_batch(&mut self, cols: &[ArrayRef]) {
        assert_eq!(cols.len(), self.cols.len());
        let num_rows = cols[0].len();
        self.packed_keys_buf.clear();
        self.packed_keys_buf.resize(num_rows, 0u128);
        if num_rows == 0 {
            return;
        }

        for (col_idx, (arr, meta)) in cols.iter().zip(self.cols.iter()).enumerate() {
            let shift = meta.bit_shift;
            let has_nulls = arr.null_count() > 0;
            debug_assert!(
                !has_nulls || self.has_null_byte,
                "null value encountered in 16-byte non-nullable GroupValuesPackedU128 column {col_idx}"
            );
            let null_bit = 1u128 << (NULL_MASK_BIT_SHIFT + col_idx as u32);
            let input = extract_input_col(arr.as_ref());

            if !has_nulls {
                match input {
                    PackedInputCol::Bool(bool_arr) => {
                        for (row, dst) in self.packed_keys_buf.iter_mut().enumerate() {
                            *dst |= (bool_arr.value(row) as u128) << shift;
                        }
                    }
                    PackedInputCol::W1(slice) => {
                        for (dst, &v) in self.packed_keys_buf.iter_mut().zip(slice) {
                            *dst |= (v as u128) << shift;
                        }
                    }
                    PackedInputCol::W2(slice) => {
                        for (dst, &v) in self.packed_keys_buf.iter_mut().zip(slice) {
                            *dst |= (v as u128) << shift;
                        }
                    }
                    PackedInputCol::W4(slice) => {
                        for (dst, &v) in self.packed_keys_buf.iter_mut().zip(slice) {
                            *dst |= (v as u128) << shift;
                        }
                    }
                    PackedInputCol::W8(slice) => {
                        for (dst, &v) in self.packed_keys_buf.iter_mut().zip(slice) {
                            *dst |= (v as u128) << shift;
                        }
                    }
                }
            } else {
                let nulls = arr.nulls().expect("null_count > 0 implies nulls buffer");
                match input {
                    PackedInputCol::Bool(bool_arr) => {
                        for (row, dst) in self.packed_keys_buf.iter_mut().enumerate() {
                            if nulls.is_valid(row) {
                                *dst |= (bool_arr.value(row) as u128) << shift;
                            } else {
                                *dst |= null_bit;
                            }
                        }
                    }
                    PackedInputCol::W1(slice) => {
                        for (row, (dst, &v)) in
                            self.packed_keys_buf.iter_mut().zip(slice).enumerate()
                        {
                            if nulls.is_valid(row) {
                                *dst |= (v as u128) << shift;
                            } else {
                                *dst |= null_bit;
                            }
                        }
                    }
                    PackedInputCol::W2(slice) => {
                        for (row, (dst, &v)) in
                            self.packed_keys_buf.iter_mut().zip(slice).enumerate()
                        {
                            if nulls.is_valid(row) {
                                *dst |= (v as u128) << shift;
                            } else {
                                *dst |= null_bit;
                            }
                        }
                    }
                    PackedInputCol::W4(slice) => {
                        for (row, (dst, &v)) in
                            self.packed_keys_buf.iter_mut().zip(slice).enumerate()
                        {
                            if nulls.is_valid(row) {
                                *dst |= (v as u128) << shift;
                            } else {
                                *dst |= null_bit;
                            }
                        }
                    }
                    PackedInputCol::W8(slice) => {
                        for (row, (dst, &v)) in
                            self.packed_keys_buf.iter_mut().zip(slice).enumerate()
                        {
                            if nulls.is_valid(row) {
                                *dst |= (v as u128) << shift;
                            } else {
                                *dst |= null_bit;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Unpacks `keys` into typed Arrow arrays matching `self.cols` in exact
    /// schema order (preserving `DataType`, `TimeUnit`, `Timezone`, and nulls).
    ///
    /// # Errors
    ///
    /// Propagates any [`ArrayData::try_new`] validation error.
    fn unpack_keys(&self, keys: &[u128]) -> Result<Vec<ArrayRef>> {
        let len = keys.len();
        let combined_null_bits = if self.has_null_byte {
            keys.iter().fold(0u128, |acc, &k| acc | k)
        } else {
            0
        };

        let mut out = Vec::with_capacity(self.cols.len());
        for (col_idx, meta) in self.cols.iter().enumerate() {
            let shift = meta.bit_shift;
            let null_bit = 1u128 << (NULL_MASK_BIT_SHIFT + col_idx as u32);
            let col_has_nulls =
                self.has_null_byte && (combined_null_bits & null_bit) != 0;

            let nulls = if col_has_nulls {
                let mut builder = NullBufferBuilder::new(len);
                for &k in keys {
                    builder.append((k & null_bit) == 0);
                }
                builder.finish()
            } else {
                None
            };

            let array: ArrayRef = match meta.kind {
                PackedColKind::Bool => {
                    let mut values = BooleanBufferBuilder::new(len);
                    for &k in keys {
                        values.append(((k >> shift) & 1) != 0);
                    }
                    Arc::new(BooleanArray::new(values.finish(), nulls))
                }
                PackedColKind::W1 => {
                    let mut values = Vec::<u8>::with_capacity(len);
                    for &k in keys {
                        values.push((k >> shift) as u8);
                    }
                    let data = ArrayData::try_new(
                        meta.data_type.clone(),
                        len,
                        nulls.map(|n| n.into_inner().into_inner()),
                        0,
                        vec![Buffer::from_vec(values)],
                        vec![],
                    )?;
                    make_array(data)
                }
                PackedColKind::W2 => {
                    let mut values = Vec::<u16>::with_capacity(len);
                    for &k in keys {
                        values.push((k >> shift) as u16);
                    }
                    let data = ArrayData::try_new(
                        meta.data_type.clone(),
                        len,
                        nulls.map(|n| n.into_inner().into_inner()),
                        0,
                        vec![Buffer::from_vec(values)],
                        vec![],
                    )?;
                    make_array(data)
                }
                PackedColKind::W4 => {
                    let mut values = Vec::<u32>::with_capacity(len);
                    for &k in keys {
                        values.push((k >> shift) as u32);
                    }
                    let data = ArrayData::try_new(
                        meta.data_type.clone(),
                        len,
                        nulls.map(|n| n.into_inner().into_inner()),
                        0,
                        vec![Buffer::from_vec(values)],
                        vec![],
                    )?;
                    make_array(data)
                }
                PackedColKind::W8 => {
                    let mut values = Vec::<u64>::with_capacity(len);
                    for &k in keys {
                        values.push((k >> shift) as u64);
                    }
                    let data = ArrayData::try_new(
                        meta.data_type.clone(),
                        len,
                        nulls.map(|n| n.into_inner().into_inner()),
                        0,
                        vec![Buffer::from_vec(values)],
                        vec![],
                    )?;
                    make_array(data)
                }
            };
            out.push(array);
        }
        Ok(out)
    }

    /// Pre-reserves initial hash table and key storage capacity on the first
    /// non-empty batch to avoid repeated tiny reallocations.
    #[inline]
    fn maybe_reserve_initial(&mut self, num_rows: usize) {
        if self.map.is_empty() && num_rows > 0 {
            let initial = num_rows.min(4096);
            if self.map.capacity() < initial {
                self.map.reserve(initial);
            }
            if self.keys.capacity() < initial {
                let _ = self.keys.try_reserve(initial);
            }
        }
    }
}

impl GroupValues for GroupValuesPackedU128 {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        if !self.is_empty() && self.using_external_hashes {
            return internal_err!(
                "Cannot call intern on non-empty GroupValuesPackedU128 populated via intern_with_hashes"
            );
        }
        let num_rows = cols[0].len();
        groups.clear();
        if num_rows == 0 {
            return Ok(());
        }
        self.using_external_hashes = false;
        groups.try_reserve(num_rows).map_err(|e| {
            datafusion_common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        self.pack_batch(cols);
        self.maybe_reserve_initial(num_rows);

        let random_state = &self.random_state;
        self.hashes_buf.clear();
        self.hashes_buf.try_reserve(num_rows).map_err(|e| {
            datafusion_common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        for &key in &self.packed_keys_buf {
            self.hashes_buf.push(hash_packed_u128(key, random_state));
        }

        let keys = &mut self.keys;
        let map = &mut self.map;
        let packed_keys = &self.packed_keys_buf;
        let hashes = &self.hashes_buf;

        for i in 0..num_rows {
            if let Some(&next_hash) = hashes.get(i + PREFETCH_DISTANCE) {
                map.prefetch(next_hash);
            }
            let group_idx = map.get_or_insert(hashes[i], packed_keys[i], keys);
            groups.push(group_idx);
        }

        Ok(())
    }

    fn intern_with_hashes(
        &mut self,
        cols: &[ArrayRef],
        hashes: &[u64],
        groups: &mut Vec<usize>,
    ) -> Result<()> {
        let num_rows = cols[0].len();
        assert_eq!(hashes.len(), num_rows);
        if !self.is_empty() && !self.using_external_hashes {
            return internal_err!(
                "Cannot call intern_with_hashes on non-empty GroupValuesPackedU128 populated via intern"
            );
        }
        groups.clear();
        if num_rows == 0 {
            return Ok(());
        }
        self.using_external_hashes = true;
        groups.try_reserve(num_rows).map_err(|e| {
            datafusion_common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        self.pack_batch(cols);
        self.maybe_reserve_initial(num_rows);

        let keys = &mut self.keys;
        let map = &mut self.map;
        let packed_keys = &self.packed_keys_buf;

        for i in 0..num_rows {
            if let Some(&next_hash) = hashes.get(i + PREFETCH_DISTANCE) {
                map.prefetch(next_hash);
            }
            let group_idx = map.get_or_insert(hashes[i], packed_keys[i], keys);
            groups.push(group_idx);
        }

        Ok(())
    }

    fn supports_limited_intern(&self) -> bool {
        true
    }

    fn intern_limited(
        &mut self,
        cols: &[ArrayRef],
        groups: &mut Vec<usize>,
        max_groups: usize,
    ) -> Result<bool> {
        if !self.is_empty() && self.using_external_hashes {
            return internal_err!(
                "Cannot call intern_limited on non-empty GroupValuesPackedU128 populated via intern_with_hashes"
            );
        }
        let num_rows = cols[0].len();
        groups.clear();
        if num_rows == 0 {
            return Ok(false);
        }
        self.using_external_hashes = false;
        groups.try_reserve(num_rows).map_err(|e| {
            datafusion_common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        self.pack_batch(cols);
        if self.map.is_empty() && max_groups > 0 {
            let initial = num_rows.min(max_groups).min(4096);
            if self.map.capacity() < initial {
                self.map.reserve(initial);
            }
            if self.keys.capacity() < initial {
                let _ = self.keys.try_reserve(initial);
            }
        }

        let random_state = &self.random_state;
        self.hashes_buf.clear();
        self.hashes_buf.try_reserve(num_rows).map_err(|e| {
            datafusion_common::DataFusionError::ResourcesExhausted(e.to_string())
        })?;
        for &key in &self.packed_keys_buf {
            self.hashes_buf.push(hash_packed_u128(key, random_state));
        }

        let keys = &mut self.keys;
        let map = &mut self.map;
        let packed_keys = &self.packed_keys_buf;
        let hashes = &self.hashes_buf;
        let mut has_skipped = false;

        for i in 0..num_rows {
            if let Some(&next_hash) = hashes.get(i + PREFETCH_DISTANCE) {
                map.prefetch(next_hash);
            }
            let key = packed_keys[i];
            let hash = hashes[i];
            let group_idx = if keys.len() >= max_groups {
                match map.find(hash, key, keys) {
                    Some(g) => g,
                    None => {
                        has_skipped = true;
                        usize::MAX
                    }
                }
            } else {
                map.get_or_insert(hash, key, keys)
            };
            groups.push(group_idx);
        }

        Ok(has_skipped)
    }

    fn size(&self) -> usize {
        size_of::<Self>()
            + self.cols.allocated_size()
            + self.keys.allocated_size()
            + self.packed_keys_buf.allocated_size()
            + self.hashes_buf.allocated_size()
            + self.map.allocation_size()
    }

    fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn len(&self) -> usize {
        self.keys.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        match emit_to {
            EmitTo::All => {
                let arrays = self.unpack_keys(&self.keys)?;
                self.keys.clear();
                self.map.clear();
                self.using_external_hashes = false;
                Ok(arrays)
            }
            EmitTo::First(n) if n == self.keys.len() => {
                let arrays = self.unpack_keys(&self.keys)?;
                self.keys.clear();
                self.map.clear();
                self.using_external_hashes = false;
                Ok(arrays)
            }
            EmitTo::First(n) => {
                let arrays = self.unpack_keys(&self.keys[..n])?;
                self.keys.drain(..n);
                self.map.retain_shifted(n);
                Ok(arrays)
            }
        }
    }

    fn supports_values_preserving(&self) -> bool {
        true
    }

    fn values_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        selection.validate_num_groups(self.keys.len())?;
        let selected: Vec<u128> = selection.iter().map(|idx| self.keys[idx]).collect();
        self.unpack_keys(&selected)
    }

    fn emit_indices(&mut self, indices: &[usize]) -> Result<Vec<ArrayRef>> {
        let selection = GroupSelection::try_from_indices(indices, self.keys.len())?;
        let arrays = self.values_preserving(selection)?;
        // Keep `keys` and `map` allocations warm for reuse across radix sub-buckets.
        self.keys.clear();
        self.map.clear();
        self.using_external_hashes = false;
        Ok(arrays)
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.keys.clear();
        self.keys.shrink_to(num_rows);
        self.packed_keys_buf.clear();
        self.packed_keys_buf.shrink_to_fit();
        self.hashes_buf.clear();
        self.hashes_buf.shrink_to_fit();
        self.map = FlatPackedMap::with_capacity(num_rows);
        self.using_external_hashes = false;
    }

    fn shrink_to_fit(&mut self) {
        self.keys.shrink_to_fit();
        self.packed_keys_buf.clear();
        self.packed_keys_buf.shrink_to_fit();
        self.hashes_buf.clear();
        self.hashes_buf.shrink_to_fit();
        self.map.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, AsArray, BooleanArray, Date32Array, Int8Array, Int16Array, Int32Array,
        Int64Array, Time32SecondArray, TimestampMicrosecondArray, UInt32Array,
    };
    use arrow::datatypes::{
        DataType, Date32Type, Field, Int16Type, Int32Type, Schema, TimeUnit,
        TimestampMicrosecondType,
    };
    use datafusion_expr::{EmitTo, GroupSelection};

    use super::*;
    use crate::aggregates::group_values::multi_group_by::GroupValuesColumn;

    fn assert_parity_with_column(schema: SchemaRef, batches: &[Vec<ArrayRef>]) {
        let mut packed = GroupValuesPackedU128::new(&schema);
        let mut col_gv =
            GroupValuesColumn::<false>::try_new(Arc::clone(&schema)).unwrap();

        let mut g_packed = Vec::new();
        let mut g_col = Vec::new();

        for batch in batches {
            packed.intern(batch, &mut g_packed).unwrap();
            col_gv.intern(batch, &mut g_col).unwrap();
            assert_eq!(g_packed, g_col);
            assert_eq!(packed.len(), col_gv.len());
            assert_eq!(packed.is_empty(), col_gv.is_empty());
        }

        let out_packed = packed.emit(EmitTo::All).unwrap();
        let out_col = col_gv.emit(EmitTo::All).unwrap();
        assert_eq!(out_packed.len(), out_col.len());
        for (a, b) in out_packed.iter().zip(out_col.iter()) {
            assert_eq!(a.data_type(), b.data_type());
            assert_eq!(a.as_ref(), b.as_ref());
        }
        assert!(packed.is_empty());
    }

    #[test]
    fn supports_schema_accepts_and_rejects_expected_schemas() {
        // Accepted: 2..=8 fixed-width non-float columns <= 15B nullable
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ])));
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int16, true),
            Field::new("c", DataType::Int16, true),
        ])));
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true
            ),
            Field::new("d", DataType::Date32, true),
            Field::new("s", DataType::Int16, true),
            Field::new("flag", DataType::Boolean, true),
        ])));
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(
            (0..8)
                .map(|i| Field::new(format!("c{i}"), DataType::Int8, true))
                .collect::<Vec<_>>()
        )));
        // Accepted: exactly 16B when non-nullable
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ])));
        assert!(GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::UInt32, false),
            Field::new("c", DataType::Date32, false),
            Field::new("d", DataType::Time32(TimeUnit::Second), false),
        ])));

        // Rejected: single column
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, false),
        ])));
        // Rejected: > 8 columns
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(
            (0..9)
                .map(|i| Field::new(format!("c{i}"), DataType::Int8, false))
                .collect::<Vec<_>>()
        )));
        // Rejected: > 16 bytes
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Int8, false),
        ])));
        // Rejected: 16 bytes with nullable field
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, false),
        ])));
        // Rejected: float types (IEEE NaN / -0.0 semantics)
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Float64, false),
        ])));
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Float32, false),
            Field::new("b", DataType::Int32, false),
        ])));
        // Rejected: variable-width strings
        assert!(!GroupValuesPackedU128::supports_schema(&Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8View, false),
        ])));
    }

    #[test]
    fn packed_u128_two_col_nulls_do_not_collide_with_zero() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("watch_id", DataType::Int64, true),
            Field::new("client_ip", DataType::Int32, true),
        ]));
        let batch1: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![
                Some(0),
                None,
                Some(0),
                None,
                Some(i64::MIN),
                Some(i64::MAX),
                Some(-42),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(0),
                Some(0),
                None,
                None,
                Some(i32::MIN),
                Some(i32::MAX),
                Some(100),
            ])),
        ];
        // Second batch repeats all 7 keys in reverse order plus one new key
        let batch2: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![
                Some(-42),
                Some(i64::MAX),
                Some(i64::MIN),
                None,
                Some(0),
                None,
                Some(0),
                Some(999),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(100),
                Some(i32::MAX),
                Some(i32::MIN),
                None,
                None,
                Some(0),
                Some(0),
                Some(-1),
            ])),
        ];
        assert_parity_with_column(schema, &[batch1, batch2]);
    }

    #[test]
    fn packed_u128_four_col_temporal_and_boolean_parity() {
        let tz: Arc<str> = Arc::from("UTC");
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::clone(&tz))),
                true,
            ),
            Field::new("d", DataType::Date32, true),
            Field::new("s", DataType::Int16, true),
            Field::new("b", DataType::Boolean, true),
        ]));
        let ts = TimestampMicrosecondArray::from(vec![
            Some(1_000_000),
            Some(1_000_000),
            None,
            None,
            Some(0),
            Some(1_000_000),
        ])
        .with_timezone(Arc::clone(&tz));
        let d = Date32Array::from(vec![
            Some(19_000),
            Some(19_000),
            None,
            Some(0),
            None,
            Some(19_000),
        ]);
        let s =
            Int16Array::from(vec![Some(7), Some(7), None, Some(0), Some(0), Some(-7)]);
        let b = BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
            Some(false),
            Some(false),
            Some(true),
        ]);
        let batch: Vec<ArrayRef> =
            vec![Arc::new(ts), Arc::new(d), Arc::new(s), Arc::new(b)];
        assert_parity_with_column(Arc::clone(&schema), &[batch.clone(), batch]);

        // Verify emitted array preserves exact Timestamp timezone metadata.
        let mut gv = GroupValuesPackedU128::new(&schema);
        let mut groups = Vec::new();
        let ts_single = TimestampMicrosecondArray::from(vec![Some(42)]).with_timezone(tz);
        gv.intern(
            &[
                Arc::new(ts_single),
                Arc::new(Date32Array::from(vec![Some(1)])),
                Arc::new(Int16Array::from(vec![Some(2)])),
                Arc::new(BooleanArray::from(vec![Some(true)])),
            ],
            &mut groups,
        )
        .unwrap();
        let emitted = gv.emit(EmitTo::All).unwrap();
        assert_eq!(emitted[0].data_type(), schema.field(0).data_type());
        assert_eq!(
            emitted[0]
                .as_primitive::<TimestampMicrosecondType>()
                .value(0),
            42
        );
        assert_eq!(emitted[1].as_primitive::<Date32Type>().value(0), 1);
        assert_eq!(emitted[2].as_primitive::<Int16Type>().value(0), 2);
        assert!(emitted[3].as_boolean().value(0));
    }

    #[test]
    fn packed_u128_sixteen_byte_non_nullable_and_eight_col() {
        // 16-byte non-nullable (Int64, Int64)
        let schema16 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch16: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2, 1, i64::MIN, i64::MAX, 2])),
            Arc::new(Int64Array::from(vec![10, 20, 10, i64::MAX, i64::MIN, 20])),
        ];
        assert_parity_with_column(schema16, &[batch16]);

        // 16-byte non-nullable 4-column
        let schema4x4 = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt32, false),
            Field::new("b", DataType::Int32, false),
            Field::new("c", DataType::Date32, false),
            Field::new("d", DataType::Time32(TimeUnit::Second), false),
        ]));
        let batch4x4: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(vec![1, 2, 1])),
            Arc::new(Int32Array::from(vec![-5, 5, -5])),
            Arc::new(Date32Array::from(vec![100, 200, 100])),
            Arc::new(Time32SecondArray::from(vec![3600, 7200, 3600])),
        ];
        assert_parity_with_column(schema4x4, &[batch4x4]);

        // 8-column nullable Int8
        let schema8 = Arc::new(Schema::new(
            (0..8)
                .map(|i| Field::new(format!("c{i}"), DataType::Int8, true))
                .collect::<Vec<_>>(),
        ));
        let batch8: Vec<ArrayRef> = (0..8)
            .map(|c| {
                Arc::new(Int8Array::from(vec![
                    Some(c as i8),
                    if c % 2 == 0 { None } else { Some(0) },
                    None,
                    Some(c as i8),
                ])) as ArrayRef
            })
            .collect();
        assert_parity_with_column(schema8, &[batch8]);
    }

    #[test]
    fn packed_u128_emit_first_values_preserving_and_clear_shrink() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int16, true),
        ]));
        let mut gv = GroupValuesPackedU128::new(&schema);
        let mut groups = Vec::new();
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![
                Some(10),
                Some(20),
                None,
                Some(30),
                Some(10),
            ])),
            Arc::new(Int16Array::from(vec![
                Some(1),
                Some(2),
                None,
                Some(3),
                Some(1),
            ])),
        ];
        gv.intern(&cols, &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 2, 3, 0]);
        assert_eq!(gv.len(), 4);

        // values_preserving does not mutate stored groups
        let sel = GroupSelection::try_from_indices(&[3, 2, 0], gv.len()).unwrap();
        let preserved = gv.values_preserving(sel).unwrap();
        assert_eq!(
            preserved[0].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(30), None, Some(10)])
        );
        assert_eq!(
            preserved[1].as_primitive::<Int16Type>(),
            &Int16Array::from(vec![Some(3), None, Some(1)])
        );
        assert_eq!(gv.len(), 4);

        // EmitTo::First(2) removes groups 0 and 1, shifting groups 2 and 3 to 0 and 1
        let first = gv.emit(EmitTo::First(2)).unwrap();
        assert_eq!(
            first[0].as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(10), Some(20)])
        );
        assert_eq!(gv.len(), 2);

        // Re-interning surviving keys hits shifted indices 0 and 1; evicted key gets 2
        let cols2: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![Some(30), None, Some(10)])),
            Arc::new(Int16Array::from(vec![Some(3), None, Some(1)])),
        ];
        gv.intern(&cols2, &mut groups).unwrap();
        assert_eq!(groups, vec![1, 0, 2]);
        assert_eq!(gv.len(), 3);

        gv.shrink_to_fit();
        assert_eq!(gv.len(), 3);
        let size_before_clear = gv.size();
        gv.clear_shrink(0);
        assert!(gv.is_empty());
        assert!(gv.size() <= size_before_clear);
    }

    #[test]
    fn packed_u128_intern_limited_enforces_bound() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let mut gv = GroupValuesPackedU128::new(&schema);
        assert!(gv.supports_limited_intern());

        let mut groups = Vec::new();
        let batch1: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                None,
                Some(2),
                Some(3),
                Some(1),
                None,
            ])),
            Arc::new(Int32Array::from(vec![
                Some(10),
                None,
                Some(20),
                Some(30),
                Some(10),
                None,
            ])),
        ];
        let skipped = gv.intern_limited(&batch1, &mut groups, 2).unwrap();
        assert!(skipped);
        assert_eq!(gv.len(), 2);
        assert_eq!(groups, vec![0, 1, usize::MAX, usize::MAX, 0, 1]);

        let batch2: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(2), None, Some(1), Some(99)])),
            Arc::new(Int32Array::from(vec![Some(20), None, Some(10), Some(99)])),
        ];
        let skipped = gv.intern_limited(&batch2, &mut groups, 2).unwrap();
        assert!(skipped);
        assert_eq!(gv.len(), 2);
        assert_eq!(groups, vec![usize::MAX, 1, 0, usize::MAX]);
    }

    #[test]
    fn packed_u128_hash_avoids_multiplicative_zero_collision_families() {
        use std::collections::HashSet;

        let random_state = crate::aggregates::AGGREGATION_HASH_SEED;
        let count = 4_096usize;

        // Family 1: (i, 7046029254386353131u64) previously hashed every key to 0.
        let family1: HashSet<u64> = (0..count as u64)
            .map(|i| {
                let key = (i as u128) | ((7_046_029_254_386_353_131_u64 as u128) << 64);
                hash_packed_u128(key, &random_state)
            })
            .collect();
        // Family 2: (-5871781006564002453i64, i) previously hashed every key to 0.
        let fixed_lo = (-5_871_781_006_564_002_453_i64) as u64;
        let family2: HashSet<u64> = (0..count as u64)
            .map(|i| {
                let key = (fixed_lo as u128) | ((i as u128) << 64);
                hash_packed_u128(key, &random_state)
            })
            .collect();

        #[cfg(not(feature = "force_hash_collisions"))]
        {
            assert_eq!(family1.len(), count);
            assert_eq!(family2.len(), count);
        }
    }

    #[test]
    fn packed_u128_enforces_hash_domain_and_preserves_external_hashes_on_emit_first() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let mut gv = GroupValuesPackedU128::new(&schema);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![10, 20])),
            Arc::new(Int32Array::from(vec![1, 2])),
        ];
        let hashes = [0x1111_u64, 0x2222_u64];
        let mut groups = Vec::new();

        gv.intern_with_hashes(&cols, &hashes, &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1]);
        assert!(gv.intern(&cols, &mut groups).is_err());
        assert!(gv.intern_limited(&cols, &mut groups, 10).is_err());

        // Partial emit preserves stored external hashes for surviving key (20, 2).
        gv.emit(EmitTo::First(1)).unwrap();
        let repeat: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![20])),
            Arc::new(Int32Array::from(vec![2])),
        ];
        gv.intern_with_hashes(&repeat, &[0x2222_u64], &mut groups)
            .unwrap();
        assert_eq!(groups, vec![0]);
        assert_eq!(gv.len(), 1);

        // Full emit resets domain, allowing ordinary intern and rejecting mixed external hashes.
        gv.emit(EmitTo::All).unwrap();
        gv.intern(&cols, &mut groups).unwrap();
        assert!(gv.intern_with_hashes(&cols, &hashes, &mut groups).is_err());
    }

    #[test]
    fn packed_u128_amac_collisions_resize_and_emit_indices_reuse() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let mut gv = GroupValuesPackedU128::new(&schema);
        let n = 100usize;
        let col_a: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let col_b: ArrayRef = Arc::new(Int32Array::from_iter_values(0..n as i32));
        // Force identical hashes across all 100 entries to test collision probing & resize.
        let hashes = vec![0xABCD_1234_5678_9ABCu64; n];
        let mut groups = Vec::new();
        gv.intern_with_hashes(
            &[Arc::clone(&col_a), Arc::clone(&col_b)],
            &hashes,
            &mut groups,
        )
        .unwrap();
        assert_eq!(groups, (0..n).collect::<Vec<_>>());
        assert_eq!(gv.len(), n);
        assert!(gv.size() > 0);

        // emit_indices emits only the selected rows and resets for reuse.
        let emitted = gv.emit_indices(&[99, 0, 42]).unwrap();
        assert!(gv.is_empty());
        assert_eq!(
            emitted[0].as_primitive::<Int64Type>().values().as_ref(),
            &[99, 0, 42]
        );
        assert_eq!(
            emitted[1].as_primitive::<Int32Type>().values().as_ref(),
            &[99, 0, 42]
        );

        // Reuse the warm table with ordinary intern.
        let small_a: ArrayRef = Arc::new(Int64Array::from(vec![7, 8, 7]));
        let small_b: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 1]));
        gv.intern(&[small_a, small_b], &mut groups).unwrap();
        assert_eq!(groups, vec![0, 1, 0]);
        assert_eq!(gv.len(), 2);
    }

    #[test]
    fn flat_packed_map_swisstable_group_probe_and_mirror() {
        let buf: [u8; 16] = [
            0x00, 0x01, 0x00, 0x80, 0x81, 0xFF, 0x00, 0x01, 0x80, 0x00, 0x01, 0xFF, 0x00,
            0x80, 0x01, 0x00,
        ];
        let group = unsafe { CtrlGroup::load(buf.as_ptr()) };
        let lo = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        for needle in [0x00u8, 0x01, 0x80, 0x81, 0xFF] {
            let mut expected = 0u16;
            for (i, &b) in buf.iter().enumerate() {
                if b == needle {
                    expected |= 1u16 << i;
                }
            }
            assert_eq!(group.match_byte(needle), expected);
            assert_eq!(swar_match_byte_16(lo, hi, needle), expected);
        }

        let mut map = FlatPackedMap::with_capacity(12);
        assert_eq!(map.slots.len(), 16);
        assert_eq!(map.ctrl.len(), 16 + GROUP_WIDTH);
        assert_eq!(map.capacity(), 12);

        let mut keys = Vec::new();
        let base_hash = (0xCDu64 << 57) | 0x0F;
        for k in 0..12u128 {
            assert_eq!(map.get_or_insert(base_hash, k, &mut keys), k as usize);
        }
        assert_eq!(&map.ctrl[0..GROUP_WIDTH], &map.ctrl[16..16 + GROUP_WIDTH]);
        for k in 0..12u128 {
            assert_eq!(map.find(base_hash, k, &keys), Some(k as usize));
        }

        // retain_shifted keeps mirror invariant intact.
        map.retain_shifted(4);
        keys.drain(..4);
        let cap = map.slots.len();
        assert_eq!(&map.ctrl[0..GROUP_WIDTH], &map.ctrl[cap..cap + GROUP_WIDTH]);
        for k in 4..12u128 {
            assert_eq!(map.find(base_hash, k, &keys), Some((k - 4) as usize));
        }
    }
}
