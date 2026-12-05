// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::aggregates::group_values::GroupValues;
use arrow::array::types::{IntervalDayTime, IntervalMonthDayNano};
use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, NullBufferBuilder,
    PrimitiveArray, cast::AsArray,
};
use arrow::datatypes::{DataType, i256};
use datafusion_common::float_semantics::normalize_float;
use datafusion_common::hash_utils::RandomState;
use datafusion_common::utils::split_vec_min_alloc;
use datafusion_common::{Result, internal_err};
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use half::f16;
use hashbrown::hash_table::HashTable;
#[cfg(not(feature = "force_hash_collisions"))]
use std::hash::BuildHasher;
use std::sync::Arc;

/// A trait to allow hashing of floating point numbers and optional
/// direct-indexed flat-array grouping for bounded integer domains.
pub trait HashValue {
    /// Whether this native type supports the direct-indexed flat-array fast
    /// path in [`GroupValuesPrimitive`].
    const SUPPORTS_DIRECT_INDEX: bool = false;

    /// For tiny fixed-domain integer types (`i8`, `u8`), the `(min, len)`
    /// covering their entire value domain so the direct table never resizes or
    /// falls back to hashing.
    const FIXED_DIRECT_DOMAIN: Option<(i128, usize)> = None;

    fn hash(&self, state: &RandomState) -> u64;

    /// Return a canonical representative whose bit pattern is identical for
    /// all values that should be grouped together. Default is the identity;
    /// floats override this with [`normalize_float`] so the bit-equal
    /// `is_eq` check used during insertion follows SQL equality.
    #[inline]
    fn normalize_key(self) -> Self
    where
        Self: Sized,
    {
        self
    }

    /// Converts this native value to `i128` for direct-indexed offset
    /// arithmetic when [`Self::SUPPORTS_DIRECT_INDEX`] is `true`.
    #[inline]
    fn as_direct_index_key(&self) -> Option<i128> {
        None
    }
}

macro_rules! hash_small_fixed_integer {
    ($($t:ty => ($min:expr, $len:expr)),+ $(,)?) => {
        $(impl HashValue for $t {
            const SUPPORTS_DIRECT_INDEX: bool = true;
            const FIXED_DIRECT_DOMAIN: Option<(i128, usize)> = Some(($min, $len));

            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }

            #[inline]
            fn as_direct_index_key(&self) -> Option<i128> {
                Some(*self as i128)
            }
        })+
    };
}
hash_small_fixed_integer!(
    i8 => (i8::MIN as i128, 256),
    u8 => (0, 256),
);

macro_rules! hash_direct_integer {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            const SUPPORTS_DIRECT_INDEX: bool = true;

            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }

            #[inline]
            fn as_direct_index_key(&self) -> Option<i128> {
                Some(*self as i128)
            }
        })+
    };
}
hash_direct_integer!(i16, i32, i64, u16, u32, u64);

macro_rules! hash_integer {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(self)
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }
        })+
    };
}
hash_integer!(i128, i256);
hash_integer!(IntervalDayTime, IntervalMonthDayNano);

macro_rules! hash_float {
    ($($t:ty),+) => {
        $(impl HashValue for $t {
            #[cfg(not(feature = "force_hash_collisions"))]
            fn hash(&self, state: &RandomState) -> u64 {
                state.hash_one(datafusion_common::float_semantics::hash_input(*self).to_bits())
            }

            #[cfg(feature = "force_hash_collisions")]
            fn hash(&self, _state: &RandomState) -> u64 {
                0
            }

            #[inline]
            fn normalize_key(self) -> Self {
                normalize_float(self)
            }
        })+
    };
}

hash_float!(f16, f32, f64);

/// Sentinel value indicating an empty slot in the direct-indexed flat array.
const DIRECT_INDEX_EMPTY: u32 = u32::MAX;

/// Maximum span `[min, min + DIRECT_INDEX_MAX_RANGE)` supported by the
/// direct-indexed flat array before dynamically falling back to [`HashTable`].
const DIRECT_INDEX_MAX_RANGE: usize = 65_536;

/// Initial flat-array capacity (256 bytes, L1d-resident) for dynamic integer keys.
const DIRECT_INDEX_INITIAL_CAPACITY: usize = 64;

/// Maximum flat-array length allowed before the sparsity guard engages.
/// Arrays up to 256 slots (1 KiB) stay L1d-resident unconditionally.
const DIRECT_INDEX_UNCONDITIONAL_CAPACITY: usize = 256;

/// Maximum sparsity factor (`slots.len() / max(num_groups, 16)`) allowed when
/// expanding the direct-indexed array past [`DIRECT_INDEX_UNCONDITIONAL_CAPACITY`].
/// Sparse integer domains fall back to [`HashTable`] instead of allocating
/// large mostly-empty arrays.
const DIRECT_INDEX_MAX_SPARSITY: usize = 8;

/// Backing index structure for [`GroupValuesPrimitive`].
enum PrimitiveGroupMap {
    /// Direct-indexed flat array mapping `key - base` to `group_id as u32`
    /// (`DIRECT_INDEX_EMPTY` for unoccupied slots).
    ///
    /// Active for bounded integer keys whose observed values fit within
    /// `[base, base + DIRECT_INDEX_MAX_RANGE)`. Dynamically transitions to
    /// [`Self::Hash`] if any key falls outside that window.
    Direct {
        /// Inclusive lower bound of the indexed window, anchored on first key.
        base: Option<i128>,
        /// Flat lookup table of length `<= DIRECT_INDEX_MAX_RANGE`.
        slots: Vec<u32>,
    },
    /// General hash table storing `(group_index, hash)` for wide-domain
    /// integers, floats, 128/256-bit integers, and intervals.
    ///
    /// Storing `hash` avoids recomputing hashes during growth/rehashing:
    /// <https://github.com/apache/datafusion/issues/15961>
    Hash(HashTable<(usize, u64)>),
}

impl PrimitiveGroupMap {
    /// Exact heap allocation size in bytes for memory pool accounting.
    #[inline]
    fn allocation_size(&self) -> usize {
        match self {
            Self::Direct { slots, .. } => slots.allocated_size(),
            Self::Hash(map) => map.allocation_size(),
        }
    }
}

/// Grows or shifts a direct-indexed flat array so that `key_i128` falls within
/// `[base, base + slots.len())`. Returns `false` if `key_i128` cannot fit
/// within `DIRECT_INDEX_MAX_RANGE`, signaling fallback to [`HashTable`].
#[cold]
#[inline(never)]
fn grow_direct_for_key<N: HashValue>(
    base: &mut Option<i128>,
    slots: &mut Vec<u32>,
    key_i128: i128,
    num_groups: usize,
) -> bool {
    match *base {
        None => {
            if let Some((fixed_base, fixed_len)) = N::FIXED_DIRECT_DOMAIN {
                *base = Some(fixed_base);
                if slots.len() < fixed_len {
                    slots.resize(fixed_len, DIRECT_INDEX_EMPTY);
                }
            } else {
                let cap = slots.len().max(DIRECT_INDEX_INITIAL_CAPACITY);
                let anchored = if (0..cap as i128).contains(&key_i128) {
                    0
                } else {
                    key_i128
                };
                *base = Some(anchored);
                if slots.len() < cap {
                    slots.resize(cap, DIRECT_INDEX_EMPTY);
                }
            }
            true
        }
        Some(b) => {
            let offset = key_i128 - b;
            if offset >= 0 {
                if offset < DIRECT_INDEX_MAX_RANGE as i128 {
                    let needed = (offset as usize) + 1;
                    let new_len = needed.next_power_of_two().min(DIRECT_INDEX_MAX_RANGE);
                    if new_len > DIRECT_INDEX_UNCONDITIONAL_CAPACITY
                        && new_len
                            > num_groups.max(16).saturating_mul(DIRECT_INDEX_MAX_SPARSITY)
                    {
                        return false;
                    }
                    slots.resize(new_len, DIRECT_INDEX_EMPTY);
                    true
                } else {
                    false
                }
            } else {
                let shift_i128 = b - key_i128;
                if shift_i128 >= DIRECT_INDEX_MAX_RANGE as i128 {
                    return false;
                }
                let shift = shift_i128 as usize;
                let old_len = slots.len();
                let Some(min_needed) = old_len.checked_add(shift) else {
                    return false;
                };
                if min_needed > DIRECT_INDEX_MAX_RANGE {
                    return false;
                }
                let new_len = min_needed.next_power_of_two().min(DIRECT_INDEX_MAX_RANGE);
                if new_len > DIRECT_INDEX_UNCONDITIONAL_CAPACITY
                    && new_len
                        > num_groups.max(16).saturating_mul(DIRECT_INDEX_MAX_SPARSITY)
                {
                    return false;
                }
                slots.resize(new_len, DIRECT_INDEX_EMPTY);
                slots.copy_within(0..old_len, shift);
                slots[..shift].fill(DIRECT_INDEX_EMPTY);
                *base = Some(key_i128);
                true
            }
        }
    }
}

/// Tracks the active hash domain of a non-empty [`GroupValuesPrimitive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrimitiveHashDomain {
    /// Table is empty; the next non-empty batch establishes the domain.
    Unset,
    /// Populated via ordinary `intern` / `intern_limited` (uses `self.random_state`).
    Internal,
    /// Populated via `intern_with_hashes` (uses caller-supplied hashes in `Hash`
    /// mode, or direct array indexing in `Direct` mode).
    External,
    /// Populated via `intern_with_hashes` starting in `Direct` mode, which later
    /// overflowed the direct-index range and fell back to `Hash` mode using
    /// `self.random_state`. Subsequent `intern_with_hashes` calls continue using
    /// `self.random_state` so the table stays in one consistent hash domain.
    DirectFallbackToInternal,
}

/// A [`GroupValues`] storing a single column of primitive values.
///
/// Uses an L1/L2-resident direct-indexed flat array (`Vec<u32>`) for bounded
/// integer domains (`i8`, `u8`, `i16`, `u16`, and `i32`/`u32`/`i64`/`u64`
/// staying within a 65,536-value window) with zero hashing, and dynamically
/// falls back to a [`HashTable`] when keys exceed that window or for
/// non-integer primitives.
pub struct GroupValuesPrimitive<T: ArrowPrimitiveType> {
    /// The data type of the output array
    data_type: DataType,
    /// Direct-indexed flat array or hash table mapping keys to group indices
    map: PrimitiveGroupMap,
    /// The group index of the null value if any
    null_group: Option<usize>,
    /// The values for each group index
    values: Vec<T::Native>,
    /// The random state used to generate hashes
    random_state: RandomState,
    /// Active hash domain for the currently populated entries.
    hash_domain: PrimitiveHashDomain,
}

impl<T: ArrowPrimitiveType> GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    pub fn new(data_type: DataType) -> Self {
        assert!(PrimitiveArray::<T>::is_compatible(&data_type));
        let map = if T::Native::SUPPORTS_DIRECT_INDEX {
            PrimitiveGroupMap::Direct {
                base: None,
                slots: Vec::new(),
            }
        } else {
            PrimitiveGroupMap::Hash(HashTable::with_capacity(128))
        };
        Self {
            data_type,
            map,
            values: Vec::with_capacity(128),
            null_group: None,
            random_state: crate::aggregates::AGGREGATION_HASH_SEED,
            hash_domain: PrimitiveHashDomain::Unset,
        }
    }

    /// Transitions from direct-indexed mode to hash-table mode, re-inserting
    /// all currently tracked non-null groups with their exact existing group IDs.
    #[cold]
    #[inline(never)]
    fn fallback_to_hash(&mut self) {
        let mut table = HashTable::with_capacity(self.values.len().max(128));
        for (g, &val) in self.values.iter().enumerate() {
            if self.null_group == Some(g) {
                continue;
            }
            let hash = val.hash(&self.random_state);
            table.insert_unique(hash, (g, hash), |&(_, h)| h);
        }
        self.map = PrimitiveGroupMap::Hash(table);
    }

    /// Inserts or looks up a non-null key in hash-table mode using a
    /// precomputed 64-bit `hash`.
    #[inline]
    fn intern_hash_key_with_hash(
        map: &mut HashTable<(usize, u64)>,
        values: &mut Vec<T::Native>,
        key: T::Native,
        hash: u64,
    ) -> usize {
        let key = key.normalize_key();
        let insert = map.entry(
            hash,
            |&(g, h)| unsafe { hash == h && values.get_unchecked(g).is_eq(key) },
            |&(_, h)| h,
        );

        match insert {
            hashbrown::hash_table::Entry::Occupied(o) => o.get().0,
            hashbrown::hash_table::Entry::Vacant(v) => {
                let g = values.len();
                v.insert((g, hash));
                values.push(key);
                g
            }
        }
    }

    /// Inserts or looks up a non-null key in hash-table mode.
    #[inline]
    fn intern_hash_key(
        map: &mut HashTable<(usize, u64)>,
        values: &mut Vec<T::Native>,
        random_state: &RandomState,
        key: T::Native,
    ) -> usize {
        let key = key.normalize_key();
        let hash = key.hash(random_state);
        Self::intern_hash_key_with_hash(map, values, key, hash)
    }

    /// Inserts or looks up a non-null key in hash-table mode with a group cap.
    #[inline]
    fn intern_limited_hash_key(
        map: &mut HashTable<(usize, u64)>,
        values: &mut Vec<T::Native>,
        random_state: &RandomState,
        key: T::Native,
        max_groups: usize,
        has_skipped: &mut bool,
    ) -> usize {
        let key = key.normalize_key();
        let hash = key.hash(random_state);
        if values.len() >= max_groups {
            match map.find(hash, |&(g, h)| unsafe {
                hash == h && values.get_unchecked(g).is_eq(key)
            }) {
                Some(&(g, _)) => g,
                None => {
                    *has_skipped = true;
                    usize::MAX
                }
            }
        } else {
            match map.entry(
                hash,
                |&(g, h)| unsafe { hash == h && values.get_unchecked(g).is_eq(key) },
                |&(_, h)| h,
            ) {
                hashbrown::hash_table::Entry::Occupied(o) => o.get().0,
                hashbrown::hash_table::Entry::Vacant(v) => {
                    let g = values.len();
                    v.insert((g, hash));
                    values.push(key);
                    g
                }
            }
        }
    }
    /// Interns `arr` using direct-indexed mode, falling back to internal
    /// hash-table mode if any key overflows the direct-index range.
    ///
    /// Returns `true` if a `Direct -> Hash` fallback occurred during this call.
    fn intern_direct_or_fallback(
        &mut self,
        arr: &PrimitiveArray<T>,
        groups: &mut Vec<usize>,
    ) -> bool {
        let mut fallback_idx: Option<usize> = None;
        if let PrimitiveGroupMap::Direct { base, slots } = &mut self.map {
            if arr.null_count() == 0 {
                for (row_idx, &key) in arr.values().iter().enumerate() {
                    let key_i128 = key.as_direct_index_key().expect(
                        "Direct mode only active for SUPPORTS_DIRECT_INDEX types",
                    );
                    if let Some(b) = *base {
                        let offset = key_i128 - b;
                        if offset >= 0 && offset < slots.len() as i128 {
                            // SAFETY: `offset` is non-negative and `< slots.len() as i128`,
                            // so `offset as usize` cannot truncate or go out of bounds.
                            let slot =
                                unsafe { slots.get_unchecked_mut(offset as usize) };
                            let g = if *slot != DIRECT_INDEX_EMPTY {
                                *slot as usize
                            } else {
                                let g = self.values.len();
                                *slot = g as u32;
                                self.values.push(key);
                                g
                            };
                            groups.push(g);
                            continue;
                        }
                    }

                    if grow_direct_for_key::<T::Native>(
                        base,
                        slots,
                        key_i128,
                        self.values.len(),
                    ) {
                        let idx = (key_i128 - base.expect("base initialized")) as usize;
                        // SAFETY: `grow_direct_for_key` guarantees `idx < slots.len()`.
                        let slot = unsafe { slots.get_unchecked_mut(idx) };
                        let g = if *slot != DIRECT_INDEX_EMPTY {
                            *slot as usize
                        } else {
                            let g = self.values.len();
                            *slot = g as u32;
                            self.values.push(key);
                            g
                        };
                        groups.push(g);
                    } else {
                        fallback_idx = Some(row_idx);
                        break;
                    }
                }
            } else {
                for (row_idx, v) in arr.iter().enumerate() {
                    match v {
                        None => {
                            let g = *self.null_group.get_or_insert_with(|| {
                                let group_id = self.values.len();
                                self.values.push(Default::default());
                                group_id
                            });
                            groups.push(g);
                        }
                        Some(key) => {
                            let key_i128 = key.as_direct_index_key().expect(
                                "Direct mode only active for SUPPORTS_DIRECT_INDEX types",
                            );
                            if let Some(b) = *base {
                                let offset = key_i128 - b;
                                if offset >= 0 && offset < slots.len() as i128 {
                                    // SAFETY: `offset` is non-negative and `< slots.len() as i128`,
                                    // so `offset as usize` cannot truncate or go out of bounds.
                                    let slot = unsafe {
                                        slots.get_unchecked_mut(offset as usize)
                                    };
                                    let g = if *slot != DIRECT_INDEX_EMPTY {
                                        *slot as usize
                                    } else {
                                        let g = self.values.len();
                                        *slot = g as u32;
                                        self.values.push(key);
                                        g
                                    };
                                    groups.push(g);
                                    continue;
                                }
                            }

                            if grow_direct_for_key::<T::Native>(
                                base,
                                slots,
                                key_i128,
                                self.values.len(),
                            ) {
                                let idx =
                                    (key_i128 - base.expect("base initialized")) as usize;
                                // SAFETY: `grow_direct_for_key` guarantees `idx < slots.len()`.
                                let slot = unsafe { slots.get_unchecked_mut(idx) };
                                let g = if *slot != DIRECT_INDEX_EMPTY {
                                    *slot as usize
                                } else {
                                    let g = self.values.len();
                                    *slot = g as u32;
                                    self.values.push(key);
                                    g
                                };
                                groups.push(g);
                            } else {
                                fallback_idx = Some(row_idx);
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some(start_idx) = fallback_idx {
            self.fallback_to_hash();
            let PrimitiveGroupMap::Hash(map) = &mut self.map else {
                unreachable!("fallback_to_hash sets PrimitiveGroupMap::Hash");
            };
            if arr.null_count() == 0 {
                if let Some((&first, rest)) = arr.values()[start_idx..].split_first() {
                    let mut prev_key = first.normalize_key();
                    let mut prev_group = Self::intern_hash_key(
                        map,
                        &mut self.values,
                        &self.random_state,
                        prev_key,
                    );
                    groups.push(prev_group);
                    for &key in rest {
                        let norm = key.normalize_key();
                        if !norm.is_eq(prev_key) {
                            prev_key = norm;
                            prev_group = Self::intern_hash_key(
                                map,
                                &mut self.values,
                                &self.random_state,
                                norm,
                            );
                        }
                        groups.push(prev_group);
                    }
                }
            } else {
                for v in arr.iter().skip(start_idx) {
                    let g = match v {
                        None => *self.null_group.get_or_insert_with(|| {
                            let group_id = self.values.len();
                            self.values.push(Default::default());
                            group_id
                        }),
                        Some(key) => Self::intern_hash_key(
                            map,
                            &mut self.values,
                            &self.random_state,
                            key,
                        ),
                    };
                    groups.push(g);
                }
            }
            return true;
        }
        false
    }

    /// Interns `arr` into `PrimitiveGroupMap::Hash` using `self.random_state`.
    fn intern_hash_internal(&mut self, arr: &PrimitiveArray<T>, groups: &mut Vec<usize>) {
        let PrimitiveGroupMap::Hash(map) = &mut self.map else {
            unreachable!("intern_hash_internal requires PrimitiveGroupMap::Hash");
        };
        if arr.null_count() == 0 {
            if let Some((&first, rest)) = arr.values().split_first() {
                let mut prev_key = first.normalize_key();
                let mut prev_group = Self::intern_hash_key(
                    map,
                    &mut self.values,
                    &self.random_state,
                    prev_key,
                );
                groups.push(prev_group);
                for &key in rest {
                    let norm = key.normalize_key();
                    if !norm.is_eq(prev_key) {
                        prev_key = norm;
                        prev_group = Self::intern_hash_key(
                            map,
                            &mut self.values,
                            &self.random_state,
                            norm,
                        );
                    }
                    groups.push(prev_group);
                }
            }
        } else {
            for v in arr {
                let group_id = match v {
                    None => *self.null_group.get_or_insert_with(|| {
                        let group_id = self.values.len();
                        self.values.push(Default::default());
                        group_id
                    }),
                    Some(key) => Self::intern_hash_key(
                        map,
                        &mut self.values,
                        &self.random_state,
                        key,
                    ),
                };
                groups.push(group_id);
            }
        }
    }
}

impl<T: ArrowPrimitiveType> GroupValues for GroupValuesPrimitive<T>
where
    T::Native: HashValue,
{
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        assert_eq!(cols.len(), 1);
        if !self.is_empty()
            && matches!(
                self.hash_domain,
                PrimitiveHashDomain::External
                    | PrimitiveHashDomain::DirectFallbackToInternal
            )
        {
            return internal_err!(
                "Cannot call intern on non-empty GroupValuesPrimitive populated via intern_with_hashes"
            );
        }
        groups.clear();

        let arr = cols[0].as_primitive::<T>();
        if !arr.is_empty() {
            self.hash_domain = PrimitiveHashDomain::Internal;
        }
        let _ = groups.try_reserve(arr.len());

        // Fast path: direct-indexed flat array for bounded integer domains.
        if matches!(self.map, PrimitiveGroupMap::Direct { .. }) {
            self.intern_direct_or_fallback(arr, groups);
            return Ok(());
        }

        self.intern_hash_internal(arr, groups);
        Ok(())
    }

    fn intern_with_hashes(
        &mut self,
        cols: &[ArrayRef],
        hashes: &[u64],
        groups: &mut Vec<usize>,
    ) -> Result<()> {
        assert_eq!(cols.len(), 1);
        let arr = cols[0].as_primitive::<T>();
        assert_eq!(hashes.len(), arr.len());
        if !self.is_empty() && self.hash_domain == PrimitiveHashDomain::Internal {
            return internal_err!(
                "Cannot call intern_with_hashes on non-empty GroupValuesPrimitive populated via intern"
            );
        }

        groups.clear();
        let _ = groups.try_reserve(arr.len());

        // Keep direct-indexed mode when supported (ignoring the supplied hash
        // hint while keys fit the direct array). If a key overflows direct
        // indexing, `fallback_to_hash` rehashes existing keys with
        // `self.random_state`, and `DirectFallbackToInternal` keeps subsequent
        // `intern_with_hashes` calls in that same internal hash domain.
        if matches!(self.map, PrimitiveGroupMap::Direct { .. }) {
            if !arr.is_empty() && self.hash_domain == PrimitiveHashDomain::Unset {
                self.hash_domain = PrimitiveHashDomain::External;
            }
            if self.intern_direct_or_fallback(arr, groups) {
                self.hash_domain = PrimitiveHashDomain::DirectFallbackToInternal;
            }
            return Ok(());
        }

        if self.hash_domain == PrimitiveHashDomain::DirectFallbackToInternal {
            self.intern_hash_internal(arr, groups);
            return Ok(());
        }

        if !arr.is_empty() {
            self.hash_domain = PrimitiveHashDomain::External;
        }

        let PrimitiveGroupMap::Hash(map) = &mut self.map else {
            unreachable!("Direct mode handled above");
        };
        if arr.null_count() == 0 {
            if let Some((&first, rest)) = arr.values().split_first() {
                let mut prev_key = first.normalize_key();
                let mut prev_group = Self::intern_hash_key_with_hash(
                    map,
                    &mut self.values,
                    prev_key,
                    hashes[0],
                );
                groups.push(prev_group);
                for (&key, &hash) in rest.iter().zip(&hashes[1..]) {
                    let norm = key.normalize_key();
                    if !norm.is_eq(prev_key) {
                        prev_key = norm;
                        prev_group = Self::intern_hash_key_with_hash(
                            map,
                            &mut self.values,
                            norm,
                            hash,
                        );
                    }
                    groups.push(prev_group);
                }
            }
        } else {
            for (v, &hash) in arr.iter().zip(hashes.iter()) {
                let group_id = match v {
                    None => *self.null_group.get_or_insert_with(|| {
                        let group_id = self.values.len();
                        self.values.push(Default::default());
                        group_id
                    }),
                    Some(key) => {
                        Self::intern_hash_key_with_hash(map, &mut self.values, key, hash)
                    }
                };
                groups.push(group_id);
            }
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
        assert_eq!(cols.len(), 1);
        if !self.is_empty()
            && matches!(
                self.hash_domain,
                PrimitiveHashDomain::External
                    | PrimitiveHashDomain::DirectFallbackToInternal
            )
        {
            return internal_err!(
                "Cannot call intern_limited on non-empty GroupValuesPrimitive populated via intern_with_hashes"
            );
        }
        groups.clear();
        let arr = cols[0].as_primitive::<T>();
        if !arr.is_empty() {
            self.hash_domain = PrimitiveHashDomain::Internal;
        }
        let _ = groups.try_reserve(arr.len());
        let mut has_skipped = false;

        let mut fallback_idx: Option<usize> = None;
        if let PrimitiveGroupMap::Direct { base, slots } = &mut self.map {
            for (row_idx, v) in arr.iter().enumerate() {
                match v {
                    None => {
                        let g = if let Some(g) = self.null_group {
                            g
                        } else if self.values.len() >= max_groups {
                            has_skipped = true;
                            usize::MAX
                        } else {
                            let g = self.values.len();
                            self.values.push(Default::default());
                            self.null_group = Some(g);
                            g
                        };
                        groups.push(g);
                    }
                    Some(key) => {
                        let key_i128 = key.as_direct_index_key().expect(
                            "Direct mode only active for SUPPORTS_DIRECT_INDEX types",
                        );
                        if let Some(b) = *base {
                            let offset = key_i128 - b;
                            if offset >= 0 && offset < slots.len() as i128 {
                                // SAFETY: `offset` is non-negative and `< slots.len() as i128`,
                                // so `offset as usize` cannot truncate or go out of bounds.
                                let slot =
                                    unsafe { slots.get_unchecked_mut(offset as usize) };
                                let g = if *slot != DIRECT_INDEX_EMPTY {
                                    *slot as usize
                                } else if self.values.len() >= max_groups {
                                    has_skipped = true;
                                    usize::MAX
                                } else {
                                    let g = self.values.len();
                                    *slot = g as u32;
                                    self.values.push(key);
                                    g
                                };
                                groups.push(g);
                                continue;
                            }
                        }

                        if self.values.len() >= max_groups {
                            has_skipped = true;
                            groups.push(usize::MAX);
                            continue;
                        }

                        if grow_direct_for_key::<T::Native>(
                            base,
                            slots,
                            key_i128,
                            self.values.len(),
                        ) {
                            let idx =
                                (key_i128 - base.expect("base initialized")) as usize;
                            // SAFETY: `grow_direct_for_key` guarantees `idx < slots.len()`.
                            let slot = unsafe { slots.get_unchecked_mut(idx) };
                            let g = if *slot != DIRECT_INDEX_EMPTY {
                                *slot as usize
                            } else {
                                let g = self.values.len();
                                *slot = g as u32;
                                self.values.push(key);
                                g
                            };
                            groups.push(g);
                        } else {
                            fallback_idx = Some(row_idx);
                            break;
                        }
                    }
                }
            }

            if let Some(start_idx) = fallback_idx {
                self.fallback_to_hash();
                let PrimitiveGroupMap::Hash(map) = &mut self.map else {
                    unreachable!("fallback_to_hash sets PrimitiveGroupMap::Hash");
                };
                for v in arr.iter().skip(start_idx) {
                    let group_id = match v {
                        None => {
                            if let Some(g) = self.null_group {
                                g
                            } else if self.values.len() >= max_groups {
                                has_skipped = true;
                                usize::MAX
                            } else {
                                let g = self.values.len();
                                self.values.push(Default::default());
                                self.null_group = Some(g);
                                g
                            }
                        }
                        Some(key) => Self::intern_limited_hash_key(
                            map,
                            &mut self.values,
                            &self.random_state,
                            key,
                            max_groups,
                            &mut has_skipped,
                        ),
                    };
                    groups.push(group_id);
                }
            }
            return Ok(has_skipped);
        }

        let PrimitiveGroupMap::Hash(map) = &mut self.map else {
            unreachable!("Direct mode returned above");
        };
        if arr.null_count() == 0 {
            for &key in arr.values().iter() {
                let group_id = Self::intern_limited_hash_key(
                    map,
                    &mut self.values,
                    &self.random_state,
                    key,
                    max_groups,
                    &mut has_skipped,
                );
                groups.push(group_id);
            }
            return Ok(has_skipped);
        }
        for v in arr {
            let group_id = match v {
                None => {
                    if let Some(g) = self.null_group {
                        g
                    } else if self.values.len() >= max_groups {
                        has_skipped = true;
                        usize::MAX
                    } else {
                        let g = self.values.len();
                        self.values.push(Default::default());
                        self.null_group = Some(g);
                        g
                    }
                }
                Some(key) => Self::intern_limited_hash_key(
                    map,
                    &mut self.values,
                    &self.random_state,
                    key,
                    max_groups,
                    &mut has_skipped,
                ),
            };
            groups.push(group_id);
        }
        Ok(has_skipped)
    }

    fn size(&self) -> usize {
        size_of::<Self>() + self.map.allocation_size() + self.values.allocated_size()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        fn build_primitive<T: ArrowPrimitiveType>(
            values: Vec<T::Native>,
            null_idx: Option<usize>,
        ) -> PrimitiveArray<T> {
            let nulls = null_idx.map(|null_idx| {
                let mut buffer = NullBufferBuilder::new(values.len());
                buffer.append_n_non_nulls(null_idx);
                buffer.append_null();
                buffer.append_n_non_nulls(values.len() - null_idx - 1);
                // NOTE: The inner builder must be constructed as there is at least one null
                buffer.finish().unwrap()
            });
            PrimitiveArray::<T>::new(values.into(), nulls)
        }

        let array: PrimitiveArray<T> = match emit_to {
            EmitTo::All => {
                match &mut self.map {
                    PrimitiveGroupMap::Direct { base, slots } => {
                        if let Some(b) = *base {
                            if self.values.len() * 4 < slots.len() {
                                for (g, &val) in self.values.iter().enumerate() {
                                    if self.null_group == Some(g) {
                                        continue;
                                    }
                                    let idx = (val
                                        .as_direct_index_key()
                                        .expect("Direct mode key")
                                        - b)
                                        as usize;
                                    slots[idx] = DIRECT_INDEX_EMPTY;
                                }
                            } else {
                                slots.fill(DIRECT_INDEX_EMPTY);
                            }
                            if T::Native::FIXED_DIRECT_DOMAIN.is_none() {
                                *base = None;
                            }
                        }
                    }
                    PrimitiveGroupMap::Hash(map) => {
                        // Keep small tables warm for reuse, but drop large tables
                        // instead of memset-clearing megabytes of control bytes right
                        // before stream teardown or OOM recovery.
                        const LARGE_TABLE_DROP_THRESHOLD: usize = 65_536;
                        if map.capacity() >= LARGE_TABLE_DROP_THRESHOLD {
                            let _ = std::mem::take(map);
                        } else {
                            map.clear();
                        }
                    }
                }
                self.hash_domain = PrimitiveHashDomain::Unset;
                build_primitive(std::mem::take(&mut self.values), self.null_group.take())
            }
            EmitTo::First(n) => {
                match &mut self.map {
                    PrimitiveGroupMap::Direct { base, slots } => {
                        if let Some(b) = *base {
                            let remaining = self.values.len().saturating_sub(n);
                            if remaining <= 1 && T::Native::FIXED_DIRECT_DOMAIN.is_none()
                            {
                                // Clustered/sorted streams emit all completed
                                // groups leaving 0 or 1 active group. Clear
                                // occupied slots, release oversized backing,
                                // and re-anchor `base` so monotonically
                                // increasing sorted keys stay L1-resident.
                                if self.values.len() * 4 < slots.len() {
                                    for (g, &val) in self.values.iter().enumerate() {
                                        if self.null_group == Some(g) {
                                            continue;
                                        }
                                        let idx = (val
                                            .as_direct_index_key()
                                            .expect("Direct mode key")
                                            - b)
                                            as usize;
                                        slots[idx] = DIRECT_INDEX_EMPTY;
                                    }
                                } else {
                                    slots.fill(DIRECT_INDEX_EMPTY);
                                }
                                if slots.len() > DIRECT_INDEX_UNCONDITIONAL_CAPACITY {
                                    slots.truncate(DIRECT_INDEX_INITIAL_CAPACITY);
                                    slots.shrink_to(DIRECT_INDEX_INITIAL_CAPACITY);
                                }
                                if remaining == 1 && self.null_group != Some(n) {
                                    let key_i128 = self.values[n]
                                        .as_direct_index_key()
                                        .expect("Direct mode key");
                                    let anchored =
                                        if (0..slots.len() as i128).contains(&key_i128) {
                                            0
                                        } else {
                                            key_i128
                                        };
                                    *base = Some(anchored);
                                    let idx = (key_i128 - anchored) as usize;
                                    slots[idx] = 0;
                                } else {
                                    *base = None;
                                }
                            } else {
                                for (g, &val) in self.values.iter().enumerate().take(n) {
                                    if self.null_group == Some(g) {
                                        continue;
                                    }
                                    let idx = (val
                                        .as_direct_index_key()
                                        .expect("Direct mode key")
                                        - b)
                                        as usize;
                                    slots[idx] = DIRECT_INDEX_EMPTY;
                                }
                                for (g, &val) in self.values.iter().enumerate().skip(n) {
                                    if self.null_group == Some(g) {
                                        continue;
                                    }
                                    let idx = (val
                                        .as_direct_index_key()
                                        .expect("Direct mode key")
                                        - b)
                                        as usize;
                                    slots[idx] = (g - n) as u32;
                                }
                            }
                        }
                    }
                    PrimitiveGroupMap::Hash(map) => {
                        map.retain(|entry| {
                            // Decrement group index by n
                            let group_idx = entry.0;
                            match group_idx.checked_sub(n) {
                                // Group index was >= n, shift value down
                                Some(sub) => {
                                    entry.0 = sub;
                                    true
                                }
                                // Group index was < n, so remove from table
                                None => false,
                            }
                        });
                    }
                }
                let null_group = match &mut self.null_group {
                    Some(v) if *v >= n => {
                        *v -= n;
                        None
                    }
                    Some(_) => self.null_group.take(),
                    None => None,
                };
                let emitted =
                    build_primitive(split_vec_min_alloc(&mut self.values, n), null_group);
                if self.values.is_empty() {
                    self.hash_domain = PrimitiveHashDomain::Unset;
                }
                emitted
            }
        };

        Ok(vec![Arc::new(array.with_data_type(self.data_type.clone()))])
    }

    fn values_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        selection.validate_num_groups(self.values.len())?;
        let values: Vec<T::Native> =
            selection.iter().map(|index| self.values[index]).collect();
        let nulls = if let Some(null_group) = self.null_group {
            let mut nulls = NullBufferBuilder::new(values.len());
            for index in selection.iter() {
                if index == null_group {
                    nulls.append_null();
                } else {
                    nulls.append_non_null();
                }
            }
            nulls.finish()
        } else {
            None
        };
        let array = PrimitiveArray::<T>::new(values.into(), nulls)
            .with_data_type(self.data_type.clone());
        Ok(vec![Arc::new(array)])
    }

    fn supports_values_preserving(&self) -> bool {
        true
    }

    fn emit_indices(&mut self, indices: &[usize]) -> Result<Vec<ArrayRef>> {
        let selection = GroupSelection::try_from_indices(indices, self.values.len())?;
        let cols = self.values_preserving(selection)?;
        match &mut self.map {
            PrimitiveGroupMap::Direct { base, slots } => {
                if let Some(b) = *base {
                    if self.values.len() * 4 < slots.len() {
                        for (g, &val) in self.values.iter().enumerate() {
                            if self.null_group == Some(g) {
                                continue;
                            }
                            let idx =
                                (val.as_direct_index_key().expect("Direct mode key") - b)
                                    as usize;
                            slots[idx] = DIRECT_INDEX_EMPTY;
                        }
                    } else {
                        slots.fill(DIRECT_INDEX_EMPTY);
                    }
                    if T::Native::FIXED_DIRECT_DOMAIN.is_none() {
                        *base = None;
                    }
                }
            }
            PrimitiveGroupMap::Hash(map) => {
                map.clear();
            }
        }
        self.values.clear();
        self.null_group = None;
        self.hash_domain = PrimitiveHashDomain::Unset;
        Ok(cols)
    }

    fn shrink_to_fit(&mut self) {
        match &mut self.map {
            PrimitiveGroupMap::Direct { slots, .. } => slots.shrink_to_fit(),
            PrimitiveGroupMap::Hash(map) => map.shrink_to_fit(|&(_, hash)| hash),
        }
        self.values.shrink_to_fit();
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear();
        self.values.shrink_to(num_rows);
        match &mut self.map {
            PrimitiveGroupMap::Direct { base, slots } => {
                *base = None;
                slots.clear();
                slots.shrink_to(num_rows);
            }
            PrimitiveGroupMap::Hash(map) => {
                map.clear();
                map.shrink_to(num_rows, |_| 0); // hasher does not matter since the map is cleared
            }
        }

        // Reset the null group index and hash domain
        self.null_group = None;
        self.hash_domain = PrimitiveHashDomain::Unset;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::types::{Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type};
    use arrow::array::{
        ArrayRef, Int8Array, Int16Array, Int32Array, Int64Array, UInt8Array,
    };
    use arrow::datatypes::DataType;
    use datafusion_expr::EmitTo;
    use std::mem::size_of;
    use std::sync::Arc;

    /// Mirror of the `EmitTo::take_needed` regression test, applied to the
    /// concrete `GroupValuesPrimitive` accumulator.
    ///
    /// When `n` is small, the old `split_off(n) + swap` pattern used inside
    /// `emit(EmitTo::First(n))` left `self.values` with a small fresh allocation
    /// and returned the emitted prefix carrying the original large backing.
    ///
    /// With `split_vec_min_alloc` and `n * 2 <= len`, the drain branch is taken:
    /// the emitted prefix gets a compact allocation and `self.values` retains the
    /// original large one.
    #[test]
    fn emit_first_small_n_allocates_minimally() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);

        // Intern 20 distinct values; `new()` pre-allocates capacity 128 for `values`.
        let arr: ArrayRef = Arc::new(Int32Array::from_iter_values(0..20i32));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;
        let capacity_before = gv.values.capacity(); // 128

        // n=4, n*2=8 <= len=20 -> drain branch
        let emitted = gv.emit(EmitTo::First(4))?;

        assert_eq!(emitted[0].len(), 4);

        // `self.values` must retain its original large allocation.
        // Old split_off+swap left it with a fresh small allocation (~16).
        assert_eq!(
            gv.values.capacity(),
            capacity_before,
            "self.values capacity {} should equal original {} after small First(n) emit",
            gv.values.capacity(),
            capacity_before,
        );

        Ok(())
    }

    #[test]
    fn test_exact_hash_table_allocation_accounting() {
        let mut group_values = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let self_size = size_of::<GroupValuesPrimitive<Int32Type>>();

        // 1. Initial state for integer types starts in direct-indexed mode with
        //    zero slot allocation until the first non-null key arrives.
        assert!(matches!(group_values.map, PrimitiveGroupMap::Direct { .. }));
        assert_eq!(
            group_values.size(),
            self_size + group_values.values.allocated_size(),
        );

        // 2. Insert wide-range keys to trigger dynamic fallback to HashTable,
        //    then verify exact hashbrown allocation accounting.
        let num_distinct = 500_i32;
        let arr: ArrayRef = Arc::new(Int32Array::from_iter_values(
            (0..num_distinct).map(|i| i * 1_000),
        ));
        let mut groups = vec![];
        group_values.intern(&[arr], &mut groups).unwrap();
        assert_eq!(groups.len(), num_distinct as usize);

        let PrimitiveGroupMap::Hash(ref map) = group_values.map else {
            panic!("wide-range keys must fall back to HashTable");
        };
        let table_bytes = map.allocation_size();
        assert!(map.capacity() >= num_distinct as usize);
        assert!(table_bytes > 0);

        // Hashbrown's layout contains entry slots, control bytes, and trailing group bytes.
        // It must strictly exceed the naive entry-only size
        let entry_only_bytes = map.capacity() * size_of::<(usize, u64)>();
        assert!(table_bytes > entry_only_bytes);

        assert_eq!(
            group_values.size(),
            self_size + group_values.values.allocated_size() + table_bytes,
        );

        // 3. Partial emit (EmitTo::First)
        let emit_count = 200;
        let emitted = group_values.emit(EmitTo::First(emit_count)).unwrap();
        assert_eq!(emitted[0].len(), emit_count);
        assert_eq!(group_values.len(), (num_distinct as usize) - emit_count);

        // Retained capacity is still charged until the table releases it
        assert_eq!(group_values.map.allocation_size(), table_bytes);
        assert_eq!(
            group_values.size(),
            self_size + group_values.values.allocated_size() + table_bytes,
        );

        // 4. Emit all (EmitTo::All)
        let remaining_count = group_values.len();
        let emitted_all = group_values.emit(EmitTo::All).unwrap();
        assert_eq!(emitted_all[0].len(), remaining_count);
        assert_eq!(group_values.len(), 0);

        // Clear preserves table capacity
        assert_eq!(group_values.map.allocation_size(), table_bytes);

        // 5. clear_shrink: releases/shrinks map capacity
        group_values.clear_shrink(16);
        let shrunken_table_bytes = group_values.map.allocation_size();
        assert!(shrunken_table_bytes < table_bytes);
        assert_eq!(
            group_values.size(),
            self_size + group_values.values.allocated_size() + shrunken_table_bytes,
        );

        // 6. Reinsert new distinct values into the shrunken table
        let new_arr: ArrayRef = Arc::new(Int32Array::from_iter_values(
            (num_distinct..(num_distinct * 2)).map(|i| i * 1_000),
        ));
        group_values.intern(&[new_arr], &mut groups).unwrap();
        assert_eq!(groups.len(), num_distinct as usize);
        assert!(group_values.map.allocation_size() > shrunken_table_bytes);
        assert_eq!(
            group_values.size(),
            self_size
                + group_values.values.allocated_size()
                + group_values.map.allocation_size(),
        );
    }

    #[test]
    fn clear_shrink_reset_null_group() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);

        // Intern some values including a null
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(2)]));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;

        assert_eq!(groups.len(), 3);

        let null_group = groups[1];
        assert_eq!(null_group, 1);

        // Clear and shrink
        gv.clear_shrink(0);

        let arr: ArrayRef = Arc::new(Int32Array::from(vec![None::<i32>]));
        let mut groups = vec![];
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups.len(), 1);

        let new_null_group = groups[0];
        assert_eq!(new_null_group, 0);

        Ok(())
    }

    #[test]
    fn large_emit_all_drops_hash_table_instead_of_clear_churn() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let arr: ArrayRef = Arc::new(Int32Array::from_iter_values(0..70_000i32));
        let mut groups = Vec::new();
        gv.intern(&[arr], &mut groups)?;
        match &gv.map {
            PrimitiveGroupMap::Hash(map) => assert!(map.capacity() >= 65_536),
            PrimitiveGroupMap::Direct { .. } => {
                panic!("70,000 distinct keys must fall back to HashTable");
            }
        }

        let emitted = gv.emit(EmitTo::All)?;
        assert_eq!(emitted[0].len(), 70_000);
        assert_eq!(gv.map.allocation_size(), 0);
        Ok(())
    }

    #[test]
    fn direct_index_fixed_small_integers_with_nulls() -> Result<()> {
        // i8 covers [-128, 127] in a fixed 256-slot array without ever falling back.
        let mut gv_i8 = GroupValuesPrimitive::<Int8Type>::new(DataType::Int8);
        let arr: ArrayRef = Arc::new(Int8Array::from(vec![
            Some(-128),
            None,
            Some(127),
            Some(0),
            Some(-128),
            None,
        ]));
        let mut groups = Vec::new();
        gv_i8.intern(&[arr], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 3, 0, 1]);
        assert!(matches!(gv_i8.map, PrimitiveGroupMap::Direct { .. }));
        assert_eq!(gv_i8.map.allocation_size(), 256 * size_of::<u32>());

        let emitted = gv_i8.emit(EmitTo::All)?;
        let out = emitted[0].as_primitive::<Int8Type>();
        assert_eq!(out.len(), 4);
        assert_eq!(out.value(0), -128);
        assert!(out.is_null(1));
        assert_eq!(out.value(2), 127);
        assert_eq!(out.value(3), 0);

        // u8 covers [0, 255] in a fixed 256-slot array.
        let mut gv_u8 = GroupValuesPrimitive::<UInt8Type>::new(DataType::UInt8);
        let arr_u8: ArrayRef =
            Arc::new(UInt8Array::from(vec![Some(255), Some(0), Some(255)]));
        gv_u8.intern(&[arr_u8], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 0]);
        assert!(matches!(gv_u8.map, PrimitiveGroupMap::Direct { .. }));

        Ok(())
    }

    #[test]
    fn direct_index_dynamic_window_shift_and_emit_first_with_nulls() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int16Type>::new(DataType::Int16);
        let mut groups = Vec::new();

        // First key anchors around 100; later negative key shifts window downward.
        let arr1: ArrayRef = Arc::new(Int16Array::from(vec![
            Some(100),
            None,
            Some(50),
            Some(-20),
            Some(100),
            None,
            Some(200),
        ]));
        gv.intern(&[arr1], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 3, 0, 1, 4]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Direct { .. }));

        // Emit first 2 groups (100 and NULL); remaining groups shift down by 2:
        // 50 -> 0, -20 -> 1, 200 -> 2.
        let first = gv.emit(EmitTo::First(2))?;
        let first_arr = first[0].as_primitive::<Int16Type>();
        assert_eq!(first_arr.len(), 2);
        assert_eq!(first_arr.value(0), 100);
        assert!(first_arr.is_null(1));
        assert_eq!(gv.len(), 3);

        // Re-intern surviving keys (50, -20, 200) and previously-emitted keys (100, NULL).
        let arr2: ArrayRef = Arc::new(Int16Array::from(vec![
            Some(50),
            Some(-20),
            Some(200),
            Some(100),
            None,
        ]));
        gv.intern(&[arr2], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 3, 4]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Direct { .. }));

        let rest = gv.emit(EmitTo::All)?;
        let rest_arr = rest[0].as_primitive::<Int16Type>();
        assert_eq!(rest_arr.len(), 5);
        assert_eq!(rest_arr.value(0), 50);
        assert_eq!(rest_arr.value(1), -20);
        assert_eq!(rest_arr.value(2), 200);
        assert_eq!(rest_arr.value(3), 100);
        assert!(rest_arr.is_null(4));

        Ok(())
    }

    #[test]
    fn direct_index_dynamic_fallback_to_hash_mid_batch_preserves_groups() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let mut groups = Vec::new();

        // Start in direct mode with compact keys and a NULL.
        let arr1: ArrayRef =
            Arc::new(Int64Array::from(vec![Some(10), None, Some(20), Some(10)]));
        gv.intern(&[arr1], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Direct { .. }));

        // Mid-batch key far outside [10, 10 + 65_536) forces fallback to HashTable,
        // including extreme i64::MIN / i64::MAX values (testing i128 arithmetic safety).
        let arr2: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(20),
            Some(i64::MAX),
            None,
            Some(i64::MIN),
            Some(10),
            Some(i64::MAX),
        ]));
        gv.intern(&[arr2], &mut groups)?;
        assert_eq!(groups, vec![2, 3, 1, 4, 0, 3]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Hash(_)));

        let emitted = gv.emit(EmitTo::All)?;
        let out = emitted[0].as_primitive::<Int64Type>();
        assert_eq!(out.len(), 5);
        assert_eq!(out.value(0), 10);
        assert!(out.is_null(1));
        assert_eq!(out.value(2), 20);
        assert_eq!(out.value(3), i64::MAX);
        assert_eq!(out.value(4), i64::MIN);

        Ok(())
    }

    #[test]
    fn direct_index_intern_limited_respects_max_groups_and_fallback() -> Result<()> {
        let mut gv = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let mut groups = Vec::new();

        let arr: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(5),
            None,
            Some(10),
            Some(5),
            Some(999_999), // skipped because max_groups == 2 already reached
        ]));
        let skipped = gv.intern_limited(&[arr], &mut groups, 2)?;
        assert!(skipped);
        assert_eq!(groups, vec![0, 1, usize::MAX, 0, usize::MAX]);
        // Must NOT have fallen back to HashTable for a skipped out-of-range key.
        assert!(matches!(gv.map, PrimitiveGroupMap::Direct { .. }));

        // With higher max_groups, an out-of-range key triggers fallback cleanly.
        let arr2: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(5),
            Some(999_999),
            Some(1_000_000),
        ]));
        let skipped2 = gv.intern_limited(&[arr2], &mut groups, 3)?;
        assert!(skipped2);
        assert_eq!(groups, vec![0, 2, usize::MAX]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Hash(_)));

        Ok(())
    }

    #[test]
    fn direct_index_offset_2_pow_32_does_not_alias_zero() -> Result<()> {
        const TWO_POW_32: i64 = 4_294_967_296;

        // Non-null `intern` path
        let mut gv = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let mut groups = Vec::new();
        let arr: ArrayRef =
            Arc::new(Int64Array::from(vec![0, TWO_POW_32, 0, TWO_POW_32]));
        gv.intern(&[arr], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 0, 1]);
        assert!(matches!(gv.map, PrimitiveGroupMap::Hash(_)));

        // Nullable `intern` path
        let mut gv_null = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let arr_null: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(0),
            None,
            Some(TWO_POW_32),
            Some(0),
            Some(TWO_POW_32),
        ]));
        gv_null.intern(&[arr_null], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0, 2]);
        assert!(matches!(gv_null.map, PrimitiveGroupMap::Hash(_)));

        // `intern_limited` path: when max_groups == 1, 2^32 must be skipped
        // (not aliased to slot 0); when max_groups == 2, it gets a distinct group.
        let mut gv_lim = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let arr_lim: ArrayRef =
            Arc::new(Int64Array::from(vec![Some(0), Some(TWO_POW_32)]));
        let skipped = gv_lim.intern_limited(&[Arc::clone(&arr_lim)], &mut groups, 1)?;
        assert!(skipped);
        assert_eq!(groups, vec![0, usize::MAX]);
        assert!(matches!(gv_lim.map, PrimitiveGroupMap::Direct { .. }));

        let skipped2 = gv_lim.intern_limited(&[arr_lim], &mut groups, 2)?;
        assert!(!skipped2);
        assert_eq!(groups, vec![0, 1]);
        assert!(matches!(gv_lim.map, PrimitiveGroupMap::Hash(_)));

        Ok(())
    }

    #[test]
    fn intern_with_hashes_retains_direct_indexing_and_handles_fallback() -> Result<()> {
        // Int8 stays in Direct mode across intern_with_hashes batches.
        let mut gv_i8 = GroupValuesPrimitive::<Int8Type>::new(DataType::Int8);
        let mut groups = Vec::new();
        let arr_i8: ArrayRef =
            Arc::new(Int8Array::from(vec![Some(-5), Some(42), None, Some(-5)]));
        gv_i8.intern_with_hashes(&[arr_i8], &[11, 22, 33, 44], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0]);
        assert!(matches!(gv_i8.map, PrimitiveGroupMap::Direct { .. }));

        // Dense Int32 stays in Direct mode, then falls back cleanly to Hash on
        // an out-of-range key and remains exact on subsequent intern_with_hashes batches.
        let mut gv_i32 = GroupValuesPrimitive::<Int32Type>::new(DataType::Int32);
        let dense: ArrayRef =
            Arc::new(Int32Array::from(vec![Some(1), Some(2), None, Some(1)]));
        gv_i32.intern_with_hashes(&[dense], &[101, 202, 303, 101], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0]);
        assert!(matches!(gv_i32.map, PrimitiveGroupMap::Direct { .. }));

        // Trigger Direct -> Hash fallback via out-of-range key.
        let wide: ArrayRef = Arc::new(Int32Array::from(vec![Some(2), Some(10_000_000)]));
        gv_i32.intern_with_hashes(&[wide], &[202, 404], &mut groups)?;
        assert_eq!(groups, vec![1, 3]);
        assert!(matches!(gv_i32.map, PrimitiveGroupMap::Hash(_)));

        // Subsequent intern_with_hashes batches must match existing keys accurately
        // even with arbitrary supplied hashes (internal hash domain is consistent).
        let follow_up: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(10_000_000),
            Some(1),
            None,
            Some(20_000_000),
            Some(2),
        ]));
        gv_i32.intern_with_hashes(&[follow_up], &[9, 8, 7, 6, 5], &mut groups)?;
        assert_eq!(groups, vec![3, 0, 2, 4, 1]);
        assert_eq!(gv_i32.len(), 5);

        // Mixing ordinary intern while non-empty is rejected.
        let probe: ArrayRef = Arc::new(Int32Array::from(vec![Some(1)]));
        assert!(gv_i32.intern(&[Arc::clone(&probe)], &mut groups).is_err());
        assert!(gv_i32.intern_limited(&[probe], &mut groups, 10).is_err());

        // EmitTo::All resets domain, allowing ordinary intern and rejecting mixed calls.
        let emitted = gv_i32.emit(EmitTo::All)?;
        assert_eq!(emitted[0].len(), 5);
        let ordinary: ArrayRef = Arc::new(Int32Array::from(vec![Some(7), Some(8)]));
        gv_i32.intern(&[Arc::clone(&ordinary)], &mut groups)?;
        assert_eq!(groups, vec![0, 1]);
        assert!(
            gv_i32
                .intern_with_hashes(&[ordinary], &[1, 2], &mut groups)
                .is_err()
        );

        Ok(())
    }

    #[test]
    fn consecutive_duplicate_fast_path_in_hash_mode_and_floats() -> Result<()> {
        use arrow::array::Float64Array;
        use arrow::datatypes::{Float64Type, Int64Type};

        // 1. Wide-domain Int64 triggers Hash mode fallback; verify clustered runs,
        // single-row batches, and alternating values.
        let mut gv = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let clustered: ArrayRef = Arc::new(Int64Array::from(vec![
            0,
            1_000_000_000,
            1_000_000_000,
            1_000_000_000,
            2_000_000_000,
            2_000_000_000,
            1_000_000_000,
            3_000_000_000,
        ]));
        let mut groups = Vec::new();
        gv.intern(&[clustered], &mut groups)?;
        assert_eq!(groups, vec![0, 1, 1, 1, 2, 2, 1, 3]);
        assert_eq!(gv.len(), 4);

        // Single-row batch
        let single: ArrayRef = Arc::new(Int64Array::from(vec![2_000_000_000]));
        gv.intern(&[single], &mut groups)?;
        assert_eq!(groups, vec![2]);

        // 2. Float64 consecutive duplicates with -0.0 / +0.0 / NaN normalization
        let mut gv_f = GroupValuesPrimitive::<Float64Type>::new(DataType::Float64);
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![
            -0.0,
            0.0,
            0.0,
            f64::NAN,
            f64::NAN,
            1.5,
            1.5,
            -0.0,
        ]));
        gv_f.intern(&[floats], &mut groups)?;
        assert_eq!(groups, vec![0, 0, 0, 1, 1, 2, 2, 0]);
        assert_eq!(gv_f.len(), 3);

        // 3. intern_with_hashes consecutive duplicates on Float64
        let mut gv_fh = GroupValuesPrimitive::<Float64Type>::new(DataType::Float64);
        let fh_arr: ArrayRef = Arc::new(Float64Array::from(vec![
            10.0,
            10.0,
            10.0,
            f64::NAN,
            f64::NAN,
            20.0,
            10.0,
        ]));
        let hashes = vec![101, 101, 101, 202, 202, 303, 101];
        gv_fh.intern_with_hashes(&[fh_arr], &hashes, &mut groups)?;
        assert_eq!(groups, vec![0, 0, 0, 1, 1, 2, 0]);
        assert_eq!(gv_fh.len(), 3);

        Ok(())
    }

    #[test]
    fn emit_indices_preserves_capacity_and_supports_reinsertion_cycles() -> Result<()> {
        // 1. Direct-indexed mode (dense Int64 keys + null)
        let mut direct = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        let mut groups = Vec::new();
        for cycle in 0..3_i64 {
            let base = cycle * 100;
            let input: ArrayRef = Arc::new(Int64Array::from(vec![
                Some(base),
                None,
                Some(base + 1),
                Some(base + 2),
                Some(base),
                None,
            ]));
            direct.intern(&[input], &mut groups)?;
            assert_eq!(groups, vec![0, 1, 2, 3, 0, 1]);
            let cap_before = direct.values.capacity();
            let size_before = direct.size();

            let emitted = direct.emit_indices(&[3, 1, 0])?;
            assert!(direct.is_empty());
            assert_eq!(direct.null_group, None);
            assert!(direct.values.capacity() >= cap_before);
            assert_eq!(direct.size(), size_before);

            let out = emitted[0].as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(out.len(), 3);
            assert_eq!(out.value(0), base + 2);
            assert!(out.is_null(1));
            assert_eq!(out.value(2), base);
        }

        // 2. Hash mode (sparse Int64 keys + null + alternating hash domains)
        let mut hashed = GroupValuesPrimitive::<Int64Type>::new(DataType::Int64);
        for cycle in 0..3_i64 {
            let k0 = cycle * 10 + 1;
            let k1 = 2_000_000_000 + cycle * 10;
            let k2 = -2_000_000_000 - cycle * 10;
            let input: ArrayRef =
                Arc::new(Int64Array::from(vec![Some(k0), Some(k1), None, Some(k2)]));
            if cycle % 2 == 0 {
                hashed.intern(&[input], &mut groups)?;
            } else {
                let hashes = vec![11u64, 22, 33, 44];
                hashed.intern_with_hashes(&[input], &hashes, &mut groups)?;
            }
            assert_eq!(groups, vec![0, 1, 2, 3]);
            let cap_before = hashed.values.capacity();
            let size_before = hashed.size();

            let emitted = hashed.emit_indices(&[2, 3, 1])?;
            assert!(hashed.is_empty());
            assert_eq!(hashed.null_group, None);
            assert!(hashed.values.capacity() >= cap_before);
            assert_eq!(hashed.size(), size_before);

            let out = emitted[0].as_any().downcast_ref::<Int64Array>().unwrap();
            assert!(out.is_null(0));
            assert_eq!(out.value(1), k2);
            assert_eq!(out.value(2), k1);
        }

        Ok(())
    }
}
