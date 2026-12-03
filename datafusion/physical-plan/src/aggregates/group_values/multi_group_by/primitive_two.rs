// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Specialized [`GroupValues`] for two fixed-width integer/temporal primitive
//! columns packed into a compact `u128` key with adaptive two-level radix
//! partitioning.

use std::mem::size_of;

use arrow::array::{Array, ArrayData, ArrayRef, NullBufferBuilder, make_array};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Schema, SchemaRef};
use datafusion_common::Result;
use datafusion_execution::memory_pool::proxy::VecAllocExt;
use datafusion_expr::{EmitTo, GroupSelection};
use hashbrown::hash_table::HashTable;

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

#[inline]
fn two_level_bucket(hash: u64) -> usize {
    (hash >> BUCKET_SHIFT) as usize
}

#[inline]
fn two_level_sub_hash(hash: u64) -> u64 {
    hash.wrapping_mul(TWO_LEVEL_HASH_MIX)
}

/// Fast, full-avalanche 64-bit hash for a packed `u128` key.
#[inline]
fn hash_u128(key: u128, seed: u64) -> u64 {
    let lo = (key as u64) ^ seed;
    let hi = ((key >> 64) as u64).wrapping_mul(TWO_LEVEL_HASH_MIX);
    let mut h = lo ^ hi;
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Fast 64-bit hash for single-side nullable `u64` keys.
#[inline]
fn hash_u64(key: u64, seed: u64) -> u64 {
    let mut h = key ^ seed;
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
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
    fn new(width: PrimWidth) -> Self {
        match width {
            PrimWidth::W1 => Self::W1(Vec::new()),
            PrimWidth::W2 => Self::W2(Vec::new()),
            PrimWidth::W4 => Self::W4(Vec::new()),
            PrimWidth::W8 => Self::W8(Vec::new()),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::W1(v) => v.len(),
            Self::W2(v) => v.len(),
            Self::W4(v) => v.len(),
            Self::W8(v) => v.len(),
        }
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        match self {
            Self::W1(vec) => vec.push(v as u8),
            Self::W2(vec) => vec.push(v as u16),
            Self::W4(vec) => vec.push(v as u32),
            Self::W8(vec) => vec.push(v),
        }
    }

    fn size(&self) -> usize {
        match self {
            Self::W1(v) => v.allocated_size(),
            Self::W2(v) => v.allocated_size(),
            Self::W4(v) => v.allocated_size(),
            Self::W8(v) => v.allocated_size(),
        }
    }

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

    fn shrink_to_fit(&mut self) {
        match self {
            Self::W1(v) => v.shrink_to_fit(),
            Self::W2(v) => v.shrink_to_fit(),
            Self::W4(v) => v.shrink_to_fit(),
            Self::W8(v) => v.shrink_to_fit(),
        }
    }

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
    fn new(data_type: DataType, width: PrimWidth) -> Self {
        Self {
            data_type,
            values: RawValues::new(width),
            nulls: NullBufferBuilder::new(0),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    fn push_value(&mut self, v: u64) {
        self.values.push_u64(v);
        self.nulls.append_non_null();
    }

    #[inline]
    fn push_null(&mut self) {
        self.values.push_u64(0);
        self.nulls.append_null();
    }

    fn size(&self) -> usize {
        self.values.size() + self.nulls.allocated_size()
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.values.clear_shrink(num_rows);
        self.nulls = NullBufferBuilder::new(num_rows);
    }

    fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
    }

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

impl<'a> InputSlice<'a> {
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

/// Extracts an offset-adjusted typed slice from an Arrow primitive array.
fn extract_input_slice<'a>(buf: &'a Buffer, width: PrimWidth, offset: usize, len: usize) -> InputSlice<'a> {
    match width {
        PrimWidth::W1 => InputSlice::W1(&buf.typed_data::<u8>()[offset..offset + len]),
        PrimWidth::W2 => InputSlice::W2(&buf.typed_data::<u16>()[offset..offset + len]),
        PrimWidth::W4 => InputSlice::W4(&buf.typed_data::<u32>()[offset..offset + len]),
        PrimWidth::W8 => InputSlice::W8(&buf.typed_data::<u64>()[offset..offset + len]),
    }
}

/// Entry stored in [`U128GroupTable`].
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
        buckets: Box<[HashTable<U128Entry>; NUM_BUCKETS]>,
        len: usize,
    },
}

impl U128GroupTable {
    fn new() -> Self {
        Self::Single(HashTable::new())
    }

    #[cfg(test)]
    fn is_two_level(&self) -> bool {
        matches!(self, Self::TwoLevel { .. })
    }

    fn allocation_size(&self) -> usize {
        match self {
            Self::Single(t) => t.allocation_size(),
            Self::TwoLevel { buckets, .. } => {
                size_of::<[HashTable<U128Entry>; NUM_BUCKETS]>()
                    + buckets.iter().map(HashTable::allocation_size).sum::<usize>()
            }
        }
    }

    #[inline]
    fn find(&self, hash: u64, key: u128) -> Option<usize> {
        match self {
            Self::Single(table) => table.find(hash, |e| e.key == key).map(|e| e.group_idx),
            Self::TwoLevel { buckets, .. } => {
                let bucket = &buckets[two_level_bucket(hash)];
                bucket
                    .find(two_level_sub_hash(hash), |e| e.key == key)
                    .map(|e| e.group_idx)
            }
        }
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, key: u128, group_idx: usize, seed: u64) {
        let entry = U128Entry { key, group_idx };
        match self {
            Self::Single(table) => {
                table.insert_unique(hash, entry, |e| hash_u128(e.key, seed));
                if table.len() >= TWO_LEVEL_THRESHOLD {
                    self.promote_to_two_level(seed);
                }
            }
            Self::TwoLevel { buckets, len } => {
                let bucket = &mut buckets[two_level_bucket(hash)];
                bucket.insert_unique(two_level_sub_hash(hash), entry, |e| {
                    two_level_sub_hash(hash_u128(e.key, seed))
                });
                *len += 1;
            }
        }
    }

    #[cold]
    fn promote_to_two_level(&mut self, seed: u64) {
        let old = std::mem::replace(self, Self::Single(HashTable::new()));
        let Self::Single(mut table) = old else {
            *self = old;
            return;
        };

        let len = table.len();
        let per_bucket_cap = (len / NUM_BUCKETS).max(16);
        let mut buckets_vec = Vec::with_capacity(NUM_BUCKETS);
        for _ in 0..NUM_BUCKETS {
            buckets_vec.push(HashTable::with_capacity(per_bucket_cap));
        }
        let mut buckets: Box<[HashTable<U128Entry>; NUM_BUCKETS]> = buckets_vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("NUM_BUCKETS tables constructed");

        for entry in table.drain() {
            let h = hash_u128(entry.key, seed);
            let bucket = &mut buckets[two_level_bucket(h)];
            bucket.insert_unique(two_level_sub_hash(h), entry, |e| {
                two_level_sub_hash(hash_u128(e.key, seed))
            });
        }

        *self = Self::TwoLevel { buckets, len };
    }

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
                    bucket.retain(|e| match e.group_idx.checked_sub(n) {
                        Some(new_idx) => {
                            e.group_idx = new_idx;
                            true
                        }
                        None => false,
                    });
                    kept += bucket.len();
                }
                *len = kept;
            }
        }
    }

    fn shrink_to_fit(&mut self, seed: u64) {
        match self {
            Self::Single(table) => {
                table.shrink_to_fit(|e| hash_u128(e.key, seed));
            }
            Self::TwoLevel { buckets, .. } => {
                for bucket in buckets.iter_mut() {
                    bucket.shrink_to_fit(|e| two_level_sub_hash(hash_u128(e.key, seed)));
                }
            }
        }
    }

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
    width0: PrimWidth,
    width1: PrimWidth,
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
    /// Hash seed for this instance.
    seed: u64,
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
    pub fn new(schema: SchemaRef) -> Self {
        assert_eq!(schema.fields().len(), 2);
        let dt0 = schema.field(0).data_type().clone();
        let dt1 = schema.field(1).data_type().clone();
        let width0 =
            PrimWidth::from_data_type(&dt0).expect("column 0 must be supported primitive");
        let width1 =
            PrimWidth::from_data_type(&dt1).expect("column 1 must be supported primitive");
        Self {
            width0,
            width1,
            col0: PrimitiveColumnStorage::new(dt0, width0),
            col1: PrimitiveColumnStorage::new(dt1, width1),
            table: U128GroupTable::new(),
            col0_only: HashTable::new(),
            col1_only: HashTable::new(),
            both_null: None,
            seed: 0x517C_C1B7_2722_0A95,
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
        groups.reserve(n_rows);

        let data0 = arr0.to_data();
        let data1 = arr1.to_data();
        let slice0 = extract_input_slice(&data0.buffers()[0], self.width0, arr0.offset(), n_rows);
        let slice1 = extract_input_slice(&data1.buffers()[0], self.width1, arr1.offset(), n_rows);

        let seed = self.seed;
        let has_nulls = arr0.null_count() > 0 || arr1.null_count() > 0;

        if !has_nulls {
            for row in 0..n_rows {
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                let h = hash_u128(key, seed);
                let group_idx = if let Some(idx) = self.table.find(h, key) {
                    idx
                } else {
                    let idx = self.col0.len();
                    self.col0.push_value(v0);
                    self.col1.push_value(v1);
                    self.table.insert_unique(h, key, idx, seed);
                    idx
                };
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
                        let h = hash_u128(key, seed);
                        if let Some(idx) = self.table.find(h, key) {
                            idx
                        } else {
                            let idx = self.col0.len();
                            self.col0.push_value(v0);
                            self.col1.push_value(v1);
                            self.table.insert_unique(h, key, idx, seed);
                            idx
                        }
                    }
                    (true, false) => {
                        let v0 = slice0.get(row);
                        let h = hash_u64(v0, seed);
                        if let Some(&(_, idx)) =
                            self.col0_only.find(h, |&(k, _)| k == v0)
                        {
                            idx
                        } else {
                            let idx = self.col0.len();
                            self.col0.push_value(v0);
                            self.col1.push_null();
                            self.col0_only
                                .insert_unique(h, (v0, idx), |&(k, _)| hash_u64(k, seed));
                            idx
                        }
                    }
                    (false, true) => {
                        let v1 = slice1.get(row);
                        let h = hash_u64(v1, seed);
                        if let Some(&(_, idx)) =
                            self.col1_only.find(h, |&(k, _)| k == v1)
                        {
                            idx
                        } else {
                            let idx = self.col0.len();
                            self.col0.push_null();
                            self.col1.push_value(v1);
                            self.col1_only
                                .insert_unique(h, (v1, idx), |&(k, _)| hash_u64(k, seed));
                            idx
                        }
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
        groups.reserve(n_rows);

        let data0 = arr0.to_data();
        let data1 = arr1.to_data();
        let slice0 =
            extract_input_slice(&data0.buffers()[0], self.width0, arr0.offset(), n_rows);
        let slice1 =
            extract_input_slice(&data1.buffers()[0], self.width1, arr1.offset(), n_rows);

        let seed = self.seed;
        let has_nulls = arr0.null_count() > 0 || arr1.null_count() > 0;
        let mut skipped_any = false;

        if !has_nulls {
            for row in 0..n_rows {
                let v0 = slice0.get(row);
                let v1 = slice1.get(row);
                let key = (v0 as u128) | ((v1 as u128) << 64);
                let h = hash_u128(key, seed);
                if let Some(idx) = self.table.find(h, key) {
                    groups.push(idx);
                } else if self.col0.len() < max_groups {
                    let idx = self.col0.len();
                    self.col0.push_value(v0);
                    self.col1.push_value(v1);
                    self.table.insert_unique(h, key, idx, seed);
                    groups.push(idx);
                } else {
                    groups.push(usize::MAX);
                    skipped_any = true;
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
                        let h = hash_u128(key, seed);
                        if let Some(idx) = self.table.find(h, key) {
                            idx
                        } else if self.col0.len() < max_groups {
                            let idx = self.col0.len();
                            self.col0.push_value(v0);
                            self.col1.push_value(v1);
                            self.table.insert_unique(h, key, idx, seed);
                            idx
                        } else {
                            skipped_any = true;
                            usize::MAX
                        }
                    }
                    (true, false) => {
                        let v0 = slice0.get(row);
                        let h = hash_u64(v0, seed);
                        if let Some(&(_, idx)) =
                            self.col0_only.find(h, |&(k, _)| k == v0)
                        {
                            idx
                        } else if self.col0.len() < max_groups {
                            let idx = self.col0.len();
                            self.col0.push_value(v0);
                            self.col1.push_null();
                            self.col0_only
                                .insert_unique(h, (v0, idx), |&(k, _)| hash_u64(k, seed));
                            idx
                        } else {
                            skipped_any = true;
                            usize::MAX
                        }
                    }
                    (false, true) => {
                        let v1 = slice1.get(row);
                        let h = hash_u64(v1, seed);
                        if let Some(&(_, idx)) =
                            self.col1_only.find(h, |&(k, _)| k == v1)
                        {
                            idx
                        } else if self.col0.len() < max_groups {
                            let idx = self.col0.len();
                            self.col0.push_null();
                            self.col1.push_value(v1);
                            self.col1_only
                                .insert_unique(h, (v1, idx), |&(k, _)| hash_u64(k, seed));
                            idx
                        } else {
                            skipped_any = true;
                            usize::MAX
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
                self.col0_only.clear();
                self.col1_only.clear();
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
    }

    fn shrink_to_fit(&mut self) {
        let seed = self.seed;
        self.col0.shrink_to_fit();
        self.col1.shrink_to_fit();
        self.table.shrink_to_fit(seed);
        self.col0_only.shrink_to_fit(|&(k, _)| hash_u64(k, seed));
        self.col1_only.shrink_to_fit(|&(k, _)| hash_u64(k, seed));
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

        let mut gv = GroupValuesTwoPrimitive::new(Arc::clone(&schema));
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
        let mut gv = GroupValuesTwoPrimitive::new(schema);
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
}
