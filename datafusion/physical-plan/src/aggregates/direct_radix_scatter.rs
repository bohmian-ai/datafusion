// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Column-major typed radix scatter buffers for high-cardinality direct
//! aggregation.
//!
//! Instead of invoking `arrow::compute::take_record_batch` per bucket on every
//! incoming batch, [`DirectRadixScatterTable`] scatters each column in a single
//! monomorphized pass into per-bucket contiguous buffers (`Vec<T>`, compact
//! `Vec<u8>` + `Vec<u128>` for `Utf8View`/`BinaryView`) and flushes completed
//! buckets directly as zero-copy [`RecordBatch`]es paired with their
//! precomputed remixed 64-bit hashes.

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, BooleanBufferBuilder, ByteView, FixedSizeBinaryArray,
    GenericByteArray, GenericByteViewArray, NullBufferBuilder, OffsetSizeTrait,
    PrimitiveArray,
};
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{
    ArrowNativeType, ArrowPrimitiveType, BinaryType, BinaryViewType, ByteArrayType,
    ByteViewType, DataType, Date32Type, Date64Type, Decimal128Type, Decimal256Type,
    DurationMicrosecondType, DurationMillisecondType, DurationNanosecondType,
    DurationSecondType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, LargeBinaryType, LargeUtf8Type, Schema, SchemaRef, StringViewType,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimeUnit, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type, Utf8Type,
};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, internal_datafusion_err};

/// Sentinel bucket index indicating a row belongs to a closed output partition
/// and should be skipped during scatter.
pub(super) const SKIP_BUCKET: u32 = u32::MAX;

/// Returns `true` if every column in `schema` is supported by
/// [`DirectRadixScatterTable`].
pub(super) fn supports_direct_radix_schema(schema: &Schema) -> bool {
    schema.fields().iter().all(|f| {
        matches!(
            f.data_type(),
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Float32
                | DataType::Float64
                | DataType::Date32
                | DataType::Date64
                | DataType::Time32(TimeUnit::Second | TimeUnit::Millisecond)
                | DataType::Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond)
                | DataType::Timestamp(
                    TimeUnit::Second
                        | TimeUnit::Millisecond
                        | TimeUnit::Microsecond
                        | TimeUnit::Nanosecond,
                    _,
                )
                | DataType::Duration(
                    TimeUnit::Second
                        | TimeUnit::Millisecond
                        | TimeUnit::Microsecond
                        | TimeUnit::Nanosecond,
                )
                | DataType::Decimal128(_, _)
                | DataType::Decimal256(_, _)
                | DataType::Boolean
                | DataType::Utf8View
                | DataType::BinaryView
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::FixedSizeBinary(_)
        )
    })
}

/// Per-bucket typed primitive staging buffer.
///
/// `nulls` is created lazily only if a null value is ever scattered into this
/// bucket, allowing pure non-null primitive columns to scatter with zero
/// validity-bitmap writes.
struct PrimitiveBucket<T: ArrowPrimitiveType> {
    values: Vec<T::Native>,
    nulls: Option<NullBufferBuilder>,
}

impl<T: ArrowPrimitiveType> PrimitiveBucket<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            nulls: None,
        }
    }

    #[inline]
    fn finish(&mut self, data_type: &DataType) -> ArrayRef {
        let values = ScalarBuffer::from(std::mem::take(&mut self.values));
        let nulls = self.nulls.take().and_then(|mut nb| nb.finish());
        let array =
            PrimitiveArray::<T>::new(values, nulls).with_data_type(data_type.clone());
        Arc::new(array)
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.values
            .capacity()
            .saturating_mul(size_of::<T::Native>())
            .saturating_add(
                self.nulls
                    .as_ref()
                    .map_or(0, NullBufferBuilder::allocated_size),
            )
    }
}

/// Scatters one primitive column into `buckets` in a tight monomorphized loop
/// and updates `bucket_bytes` with the approximate newly buffered bytes.
fn scatter_primitive<T: ArrowPrimitiveType>(
    col: &ArrayRef,
    bucket_ids: &[u32],
    buckets: &mut [PrimitiveBucket<T>],
    bucket_bytes: &mut [usize],
) -> Result<()> {
    let array = col
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "DirectRadixScatterTable: expected {:?} primitive array, got {:?}",
                T::DATA_TYPE,
                col.data_type()
            )
        })?;
    let src = array.values();
    let elem_bytes = size_of::<T::Native>();
    if array.null_count() == 0 {
        if buckets.iter().all(|b| b.nulls.is_none()) {
            // Non-null fast path: skip `NullBufferBuilder` completely.
            for (row, &b) in bucket_ids.iter().enumerate() {
                if b == SKIP_BUCKET {
                    continue;
                }
                let idx = b as usize;
                buckets[idx].values.push(src[row]);
                bucket_bytes[idx] += elem_bytes;
            }
        } else {
            for (row, &b) in bucket_ids.iter().enumerate() {
                if b == SKIP_BUCKET {
                    continue;
                }
                let idx = b as usize;
                let dst = &mut buckets[idx];
                dst.values.push(src[row]);
                if let Some(nb) = &mut dst.nulls {
                    nb.append_non_null();
                }
                bucket_bytes[idx] += elem_bytes;
            }
        }
    } else if let Some(nulls) = array.nulls() {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            let is_valid = nulls.is_valid(row);
            if let Some(nb) = &mut dst.nulls {
                nb.append(is_valid);
            } else if !is_valid {
                let prior_len = dst.values.len();
                let mut nb = NullBufferBuilder::new(prior_len + 1);
                nb.append_n_non_nulls(prior_len);
                nb.append_null();
                dst.nulls = Some(nb);
            }
            dst.values.push(src[row]);
            bucket_bytes[idx] += elem_bytes;
        }
    }
    Ok(())
}

/// Per-bucket boolean staging buffer.
struct BooleanBucket {
    values: BooleanBufferBuilder,
    nulls: NullBufferBuilder,
}

impl BooleanBucket {
    fn new() -> Self {
        Self {
            values: BooleanBufferBuilder::new(0),
            nulls: NullBufferBuilder::new(0),
        }
    }

    fn finish(&mut self) -> ArrayRef {
        let values = self.values.finish();
        let nulls = self.nulls.finish();
        Arc::new(BooleanArray::new(values, nulls))
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        (self.values.capacity() / 8).saturating_add(self.nulls.allocated_size())
    }
}

fn scatter_boolean(
    col: &ArrayRef,
    bucket_ids: &[u32],
    buckets: &mut [BooleanBucket],
    bucket_bytes: &mut [usize],
) -> Result<()> {
    let array = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
        internal_datafusion_err!(
            "DirectRadixScatterTable: expected BooleanArray, got {:?}",
            col.data_type()
        )
    })?;
    if let Some(nulls) = array.nulls() {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            dst.values.append(array.value(row));
            dst.nulls.append(nulls.is_valid(row));
            bucket_bytes[idx] += 1;
        }
    } else {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            dst.values.append(array.value(row));
            dst.nulls.append_non_null();
            bucket_bytes[idx] += 1;
        }
    }
    Ok(())
}

/// Per-bucket compact `Utf8View` / `BinaryView` staging buffer.
///
/// Inline strings (`len <= 12`) are copied as a single `u128` with zero byte
/// copies. Outlined strings (`len > 12`) are copied sequentially into a
/// compact bucket-owned `Vec<u8>` so flushed buckets own 100% garbage-collected
/// buffers with exact 1.0× memory accounting and zero shared-buffer retention.
///
/// `nulls` is created lazily only if a null value is ever scattered into this
/// bucket, allowing pure non-null string/binary view columns to scatter with
/// zero validity-bitmap writes.
struct ByteViewBucket {
    views: Vec<u128>,
    data: Vec<u8>,
    completed_buffers: Vec<Buffer>,
    nulls: Option<NullBufferBuilder>,
}

impl ByteViewBucket {
    fn new() -> Self {
        Self {
            views: Vec::new(),
            data: Vec::new(),
            completed_buffers: Vec::new(),
            nulls: None,
        }
    }

    #[inline]
    fn push_view(&mut self, raw_view: u128, data_buffers: &[Buffer]) -> Result<usize> {
        let len = raw_view as u32;
        if len <= 12 {
            self.views.push(raw_view);
            Ok(size_of::<u128>())
        } else {
            let bv = ByteView::from(raw_view);
            let bytes = &data_buffers[bv.buffer_index as usize].as_slice()
                [bv.offset as usize..(bv.offset as usize + len as usize)];
            if self.data.len().saturating_add(bytes.len()) > u32::MAX as usize {
                let full = std::mem::take(&mut self.data);
                self.completed_buffers.push(Buffer::from(full));
            }
            let buffer_index =
                u32::try_from(self.completed_buffers.len()).map_err(|_| {
                    internal_datafusion_err!(
                        "DirectRadixScatterTable: ByteView buffer index overflow"
                    )
                })?;
            let offset = u32::try_from(self.data.len()).map_err(|_| {
                internal_datafusion_err!(
                    "DirectRadixScatterTable: ByteView offset overflow"
                )
            })?;
            self.data.extend_from_slice(bytes);
            let new_bv = ByteView {
                length: len,
                prefix: bv.prefix,
                buffer_index,
                offset,
            };
            self.views.push(new_bv.as_u128());
            Ok(size_of::<u128>() + bytes.len())
        }
    }

    fn finish<T: ByteViewType>(&mut self) -> ArrayRef {
        if !self.data.is_empty() {
            let data = std::mem::take(&mut self.data);
            self.completed_buffers.push(Buffer::from(data));
        }
        let buffers = std::mem::take(&mut self.completed_buffers);
        let views = ScalarBuffer::from(std::mem::take(&mut self.views));
        let nulls = self.nulls.take().and_then(|mut nb| nb.finish());
        // SAFETY: Every view and outlined byte slice was copied verbatim from a
        // validated `GenericByteViewArray<T>` with valid UTF-8 (for Utf8View),
        // valid prefix, and in-bounds `(buffer_index, offset, length)`.
        let array = unsafe {
            GenericByteViewArray::<T>::new_unchecked(views, buffers.into(), nulls)
        };
        Arc::new(array)
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        let completed_data: usize = self
            .completed_buffers
            .iter()
            .map(Buffer::capacity)
            .fold(0, usize::saturating_add);
        self.views
            .capacity()
            .saturating_mul(size_of::<u128>())
            .saturating_add(self.data.capacity())
            .saturating_add(
                self.completed_buffers
                    .capacity()
                    .saturating_mul(size_of::<Buffer>()),
            )
            .saturating_add(completed_data)
            .saturating_add(
                self.nulls
                    .as_ref()
                    .map_or(0, NullBufferBuilder::allocated_size),
            )
    }
}

fn scatter_byte_view<T: ByteViewType>(
    col: &ArrayRef,
    bucket_ids: &[u32],
    buckets: &mut [ByteViewBucket],
    bucket_bytes: &mut [usize],
) -> Result<()> {
    let array = col
        .as_any()
        .downcast_ref::<GenericByteViewArray<T>>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "DirectRadixScatterTable: expected {:?} array, got {:?}",
                T::DATA_TYPE,
                col.data_type()
            )
        })?;
    let views = array.views();
    let data_buffers = array.data_buffers();
    if array.null_count() == 0 {
        if buckets.iter().all(|b| b.nulls.is_none()) {
            // Non-null fast path: skip `NullBufferBuilder` completely.
            for (row, &b) in bucket_ids.iter().enumerate() {
                if b == SKIP_BUCKET {
                    continue;
                }
                let idx = b as usize;
                let added = buckets[idx].push_view(views[row], data_buffers)?;
                bucket_bytes[idx] += added;
            }
        } else {
            for (row, &b) in bucket_ids.iter().enumerate() {
                if b == SKIP_BUCKET {
                    continue;
                }
                let idx = b as usize;
                let dst = &mut buckets[idx];
                let added = dst.push_view(views[row], data_buffers)?;
                if let Some(nb) = &mut dst.nulls {
                    nb.append_non_null();
                }
                bucket_bytes[idx] += added;
            }
        }
    } else if let Some(nulls) = array.nulls() {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            if nulls.is_valid(row) {
                let added = dst.push_view(views[row], data_buffers)?;
                if let Some(nb) = &mut dst.nulls {
                    nb.append_non_null();
                }
                bucket_bytes[idx] += added;
            } else {
                if let Some(nb) = &mut dst.nulls {
                    nb.append_null();
                } else {
                    let prior_len = dst.views.len();
                    let mut nb = NullBufferBuilder::new(prior_len + 1);
                    nb.append_n_non_nulls(prior_len);
                    nb.append_null();
                    dst.nulls = Some(nb);
                }
                dst.views.push(0);
                bucket_bytes[idx] += size_of::<u128>();
            }
        }
    }
    Ok(())
}

/// Per-bucket `Utf8` / `LargeUtf8` / `Binary` / `LargeBinary` staging buffer.
struct ByteArrayBucket<O: OffsetSizeTrait> {
    offsets: Vec<O>,
    data: Vec<u8>,
    nulls: NullBufferBuilder,
}

impl<O: OffsetSizeTrait> ByteArrayBucket<O> {
    fn new() -> Self {
        Self {
            offsets: vec![O::zero()],
            data: Vec::new(),
            nulls: NullBufferBuilder::new(0),
        }
    }

    fn finish<T: ByteArrayType<Offset = O>>(&mut self) -> ArrayRef {
        let offsets = OffsetBuffer::new(ScalarBuffer::from(std::mem::replace(
            &mut self.offsets,
            vec![O::zero()],
        )));
        let data = Buffer::from(std::mem::take(&mut self.data));
        let nulls = self.nulls.finish();
        // SAFETY: Every byte slice was copied verbatim from a validated
        // `GenericByteArray<T>` and offsets are monotonically non-decreasing.
        let array = unsafe { GenericByteArray::<T>::new_unchecked(offsets, data, nulls) };
        Arc::new(array)
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.offsets
            .capacity()
            .saturating_mul(size_of::<O>())
            .saturating_add(self.data.capacity())
            .saturating_add(self.nulls.allocated_size())
    }
}

fn scatter_byte_array<T: ByteArrayType>(
    col: &ArrayRef,
    bucket_ids: &[u32],
    buckets: &mut [ByteArrayBucket<T::Offset>],
    bucket_bytes: &mut [usize],
) -> Result<()> {
    let array = col
        .as_any()
        .downcast_ref::<GenericByteArray<T>>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "DirectRadixScatterTable: expected {:?} array, got {:?}",
                T::DATA_TYPE,
                col.data_type()
            )
        })?;
    let offsets = array.value_offsets();
    let raw_data = array.value_data();
    let off_bytes = size_of::<T::Offset>();
    if let Some(nulls) = array.nulls() {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            if nulls.is_valid(row) {
                let start = offsets[row].as_usize();
                let end = offsets[row + 1].as_usize();
                let slice = &raw_data[start..end];
                dst.data.extend_from_slice(slice);
                dst.offsets
                    .push(T::Offset::from_usize(dst.data.len()).ok_or_else(|| {
                        internal_datafusion_err!(
                            "DirectRadixScatterTable: byte array offset overflow"
                        )
                    })?);
                dst.nulls.append_non_null();
                bucket_bytes[idx] += off_bytes + slice.len();
            } else {
                let last = *dst.offsets.last().expect("offsets initialized with 0");
                dst.offsets.push(last);
                dst.nulls.append_null();
                bucket_bytes[idx] += off_bytes;
            }
        }
    } else {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            let start = offsets[row].as_usize();
            let end = offsets[row + 1].as_usize();
            let slice = &raw_data[start..end];
            dst.data.extend_from_slice(slice);
            dst.offsets
                .push(T::Offset::from_usize(dst.data.len()).ok_or_else(|| {
                    internal_datafusion_err!(
                        "DirectRadixScatterTable: byte array offset overflow"
                    )
                })?);
            dst.nulls.append_non_null();
            bucket_bytes[idx] += off_bytes + slice.len();
        }
    }
    Ok(())
}

/// Per-bucket `FixedSizeBinary(len)` staging buffer.
struct FixedSizeBinaryBucket {
    data: Vec<u8>,
    nulls: NullBufferBuilder,
    len: usize,
}

impl FixedSizeBinaryBucket {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            nulls: NullBufferBuilder::new(0),
            len: 0,
        }
    }

    fn finish(&mut self, byte_width: i32) -> Result<ArrayRef> {
        let data = Buffer::from(std::mem::take(&mut self.data));
        let nulls = self.nulls.finish();
        let len = std::mem::replace(&mut self.len, 0);
        Ok(Arc::new(FixedSizeBinaryArray::try_new_with_len(
            byte_width, data, nulls, len,
        )?))
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.data
            .capacity()
            .saturating_add(self.nulls.allocated_size())
    }
}

fn scatter_fixed_size_binary(
    col: &ArrayRef,
    byte_width: i32,
    bucket_ids: &[u32],
    buckets: &mut [FixedSizeBinaryBucket],
    bucket_bytes: &mut [usize],
) -> Result<()> {
    let array = col
        .as_any()
        .downcast_ref::<FixedSizeBinaryArray>()
        .ok_or_else(|| {
            internal_datafusion_err!(
                "DirectRadixScatterTable: expected FixedSizeBinaryArray, got {:?}",
                col.data_type()
            )
        })?;
    let width = byte_width as usize;
    if let Some(nulls) = array.nulls() {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            if nulls.is_valid(row) {
                dst.data.extend_from_slice(array.value(row));
                dst.nulls.append_non_null();
            } else {
                dst.data.resize(dst.data.len() + width, 0);
                dst.nulls.append_null();
            }
            dst.len += 1;
            bucket_bytes[idx] += width;
        }
    } else {
        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            let dst = &mut buckets[idx];
            dst.data.extend_from_slice(array.value(row));
            dst.nulls.append_non_null();
            dst.len += 1;
            bucket_bytes[idx] += width;
        }
    }
    Ok(())
}

/// Column-major array of per-bucket staging buffers for one schema column.
enum ColumnScatterArray {
    Int8(Vec<PrimitiveBucket<Int8Type>>, DataType),
    Int16(Vec<PrimitiveBucket<Int16Type>>, DataType),
    Int32(Vec<PrimitiveBucket<Int32Type>>, DataType),
    Int64(Vec<PrimitiveBucket<Int64Type>>, DataType),
    UInt8(Vec<PrimitiveBucket<UInt8Type>>, DataType),
    UInt16(Vec<PrimitiveBucket<UInt16Type>>, DataType),
    UInt32(Vec<PrimitiveBucket<UInt32Type>>, DataType),
    UInt64(Vec<PrimitiveBucket<UInt64Type>>, DataType),
    Float32(Vec<PrimitiveBucket<Float32Type>>, DataType),
    Float64(Vec<PrimitiveBucket<Float64Type>>, DataType),
    Date32(Vec<PrimitiveBucket<Date32Type>>, DataType),
    Date64(Vec<PrimitiveBucket<Date64Type>>, DataType),
    Time32Second(Vec<PrimitiveBucket<Time32SecondType>>, DataType),
    Time32Millisecond(Vec<PrimitiveBucket<Time32MillisecondType>>, DataType),
    Time64Microsecond(Vec<PrimitiveBucket<Time64MicrosecondType>>, DataType),
    Time64Nanosecond(Vec<PrimitiveBucket<Time64NanosecondType>>, DataType),
    TimestampSecond(Vec<PrimitiveBucket<TimestampSecondType>>, DataType),
    TimestampMillisecond(Vec<PrimitiveBucket<TimestampMillisecondType>>, DataType),
    TimestampMicrosecond(Vec<PrimitiveBucket<TimestampMicrosecondType>>, DataType),
    TimestampNanosecond(Vec<PrimitiveBucket<TimestampNanosecondType>>, DataType),
    DurationSecond(Vec<PrimitiveBucket<DurationSecondType>>, DataType),
    DurationMillisecond(Vec<PrimitiveBucket<DurationMillisecondType>>, DataType),
    DurationMicrosecond(Vec<PrimitiveBucket<DurationMicrosecondType>>, DataType),
    DurationNanosecond(Vec<PrimitiveBucket<DurationNanosecondType>>, DataType),
    Decimal128(Vec<PrimitiveBucket<Decimal128Type>>, DataType),
    Decimal256(Vec<PrimitiveBucket<Decimal256Type>>, DataType),
    Boolean(Vec<BooleanBucket>),
    Utf8View(Vec<ByteViewBucket>),
    BinaryView(Vec<ByteViewBucket>),
    Utf8(Vec<ByteArrayBucket<i32>>),
    LargeUtf8(Vec<ByteArrayBucket<i64>>),
    Binary(Vec<ByteArrayBucket<i32>>),
    LargeBinary(Vec<ByteArrayBucket<i64>>),
    FixedSizeBinary(Vec<FixedSizeBinaryBucket>, i32),
}

impl ColumnScatterArray {
    fn try_new(data_type: &DataType, num_buckets: usize) -> Result<Self> {
        fn mk_prim<T: ArrowPrimitiveType>(n: usize) -> Vec<PrimitiveBucket<T>> {
            (0..n).map(|_| PrimitiveBucket::new()).collect()
        }
        let dt = data_type.clone();
        let col = match data_type {
            DataType::Int8 => Self::Int8(mk_prim(num_buckets), dt),
            DataType::Int16 => Self::Int16(mk_prim(num_buckets), dt),
            DataType::Int32 => Self::Int32(mk_prim(num_buckets), dt),
            DataType::Int64 => Self::Int64(mk_prim(num_buckets), dt),
            DataType::UInt8 => Self::UInt8(mk_prim(num_buckets), dt),
            DataType::UInt16 => Self::UInt16(mk_prim(num_buckets), dt),
            DataType::UInt32 => Self::UInt32(mk_prim(num_buckets), dt),
            DataType::UInt64 => Self::UInt64(mk_prim(num_buckets), dt),
            DataType::Float32 => Self::Float32(mk_prim(num_buckets), dt),
            DataType::Float64 => Self::Float64(mk_prim(num_buckets), dt),
            DataType::Date32 => Self::Date32(mk_prim(num_buckets), dt),
            DataType::Date64 => Self::Date64(mk_prim(num_buckets), dt),
            DataType::Time32(TimeUnit::Second) => {
                Self::Time32Second(mk_prim(num_buckets), dt)
            }
            DataType::Time32(TimeUnit::Millisecond) => {
                Self::Time32Millisecond(mk_prim(num_buckets), dt)
            }
            DataType::Time64(TimeUnit::Microsecond) => {
                Self::Time64Microsecond(mk_prim(num_buckets), dt)
            }
            DataType::Time64(TimeUnit::Nanosecond) => {
                Self::Time64Nanosecond(mk_prim(num_buckets), dt)
            }
            DataType::Timestamp(TimeUnit::Second, _) => {
                Self::TimestampSecond(mk_prim(num_buckets), dt)
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                Self::TimestampMillisecond(mk_prim(num_buckets), dt)
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                Self::TimestampMicrosecond(mk_prim(num_buckets), dt)
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                Self::TimestampNanosecond(mk_prim(num_buckets), dt)
            }
            DataType::Duration(TimeUnit::Second) => {
                Self::DurationSecond(mk_prim(num_buckets), dt)
            }
            DataType::Duration(TimeUnit::Millisecond) => {
                Self::DurationMillisecond(mk_prim(num_buckets), dt)
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                Self::DurationMicrosecond(mk_prim(num_buckets), dt)
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                Self::DurationNanosecond(mk_prim(num_buckets), dt)
            }
            DataType::Decimal128(_, _) => Self::Decimal128(mk_prim(num_buckets), dt),
            DataType::Decimal256(_, _) => Self::Decimal256(mk_prim(num_buckets), dt),
            DataType::Boolean => {
                Self::Boolean((0..num_buckets).map(|_| BooleanBucket::new()).collect())
            }
            DataType::Utf8View => {
                Self::Utf8View((0..num_buckets).map(|_| ByteViewBucket::new()).collect())
            }
            DataType::BinaryView => Self::BinaryView(
                (0..num_buckets).map(|_| ByteViewBucket::new()).collect(),
            ),
            DataType::Utf8 => {
                Self::Utf8((0..num_buckets).map(|_| ByteArrayBucket::new()).collect())
            }
            DataType::LargeUtf8 => Self::LargeUtf8(
                (0..num_buckets).map(|_| ByteArrayBucket::new()).collect(),
            ),
            DataType::Binary => {
                Self::Binary((0..num_buckets).map(|_| ByteArrayBucket::new()).collect())
            }
            DataType::LargeBinary => Self::LargeBinary(
                (0..num_buckets).map(|_| ByteArrayBucket::new()).collect(),
            ),
            DataType::FixedSizeBinary(width) => Self::FixedSizeBinary(
                (0..num_buckets)
                    .map(|_| FixedSizeBinaryBucket::new())
                    .collect(),
                *width,
            ),
            other => {
                return Err(internal_datafusion_err!(
                    "DirectRadixScatterTable does not support data type {other:?}"
                ));
            }
        };
        Ok(col)
    }

    fn scatter(
        &mut self,
        col: &ArrayRef,
        bucket_ids: &[u32],
        bucket_bytes: &mut [usize],
    ) -> Result<()> {
        match self {
            Self::Int8(b, _) => {
                scatter_primitive::<Int8Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Int16(b, _) => {
                scatter_primitive::<Int16Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Int32(b, _) => {
                scatter_primitive::<Int32Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Int64(b, _) => {
                scatter_primitive::<Int64Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::UInt8(b, _) => {
                scatter_primitive::<UInt8Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::UInt16(b, _) => {
                scatter_primitive::<UInt16Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::UInt32(b, _) => {
                scatter_primitive::<UInt32Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::UInt64(b, _) => {
                scatter_primitive::<UInt64Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Float32(b, _) => {
                scatter_primitive::<Float32Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Float64(b, _) => {
                scatter_primitive::<Float64Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Date32(b, _) => {
                scatter_primitive::<Date32Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Date64(b, _) => {
                scatter_primitive::<Date64Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Time32Second(b, _) => {
                scatter_primitive::<Time32SecondType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Time32Millisecond(b, _) => scatter_primitive::<Time32MillisecondType>(
                col,
                bucket_ids,
                b,
                bucket_bytes,
            ),
            Self::Time64Microsecond(b, _) => scatter_primitive::<Time64MicrosecondType>(
                col,
                bucket_ids,
                b,
                bucket_bytes,
            ),
            Self::Time64Nanosecond(b, _) => scatter_primitive::<Time64NanosecondType>(
                col,
                bucket_ids,
                b,
                bucket_bytes,
            ),
            Self::TimestampSecond(b, _) => {
                scatter_primitive::<TimestampSecondType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::TimestampMillisecond(b, _) => scatter_primitive::<
                TimestampMillisecondType,
            >(
                col, bucket_ids, b, bucket_bytes
            ),
            Self::TimestampMicrosecond(b, _) => scatter_primitive::<
                TimestampMicrosecondType,
            >(
                col, bucket_ids, b, bucket_bytes
            ),
            Self::TimestampNanosecond(b, _) => {
                scatter_primitive::<TimestampNanosecondType>(
                    col,
                    bucket_ids,
                    b,
                    bucket_bytes,
                )
            }
            Self::DurationSecond(b, _) => {
                scatter_primitive::<DurationSecondType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::DurationMillisecond(b, _) => {
                scatter_primitive::<DurationMillisecondType>(
                    col,
                    bucket_ids,
                    b,
                    bucket_bytes,
                )
            }
            Self::DurationMicrosecond(b, _) => {
                scatter_primitive::<DurationMicrosecondType>(
                    col,
                    bucket_ids,
                    b,
                    bucket_bytes,
                )
            }
            Self::DurationNanosecond(b, _) => {
                scatter_primitive::<DurationNanosecondType>(
                    col,
                    bucket_ids,
                    b,
                    bucket_bytes,
                )
            }
            Self::Decimal128(b, _) => {
                scatter_primitive::<Decimal128Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Decimal256(b, _) => {
                scatter_primitive::<Decimal256Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Boolean(b) => scatter_boolean(col, bucket_ids, b, bucket_bytes),
            Self::Utf8View(b) => {
                scatter_byte_view::<StringViewType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::BinaryView(b) => {
                scatter_byte_view::<BinaryViewType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Utf8(b) => {
                scatter_byte_array::<Utf8Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::LargeUtf8(b) => {
                scatter_byte_array::<LargeUtf8Type>(col, bucket_ids, b, bucket_bytes)
            }
            Self::Binary(b) => {
                scatter_byte_array::<BinaryType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::LargeBinary(b) => {
                scatter_byte_array::<LargeBinaryType>(col, bucket_ids, b, bucket_bytes)
            }
            Self::FixedSizeBinary(b, width) => {
                scatter_fixed_size_binary(col, *width, bucket_ids, b, bucket_bytes)
            }
        }
    }

    fn finish_bucket(&mut self, bucket_idx: usize) -> Result<ArrayRef> {
        let array = match self {
            Self::Int8(b, dt) => b[bucket_idx].finish(dt),
            Self::Int16(b, dt) => b[bucket_idx].finish(dt),
            Self::Int32(b, dt) => b[bucket_idx].finish(dt),
            Self::Int64(b, dt) => b[bucket_idx].finish(dt),
            Self::UInt8(b, dt) => b[bucket_idx].finish(dt),
            Self::UInt16(b, dt) => b[bucket_idx].finish(dt),
            Self::UInt32(b, dt) => b[bucket_idx].finish(dt),
            Self::UInt64(b, dt) => b[bucket_idx].finish(dt),
            Self::Float32(b, dt) => b[bucket_idx].finish(dt),
            Self::Float64(b, dt) => b[bucket_idx].finish(dt),
            Self::Date32(b, dt) => b[bucket_idx].finish(dt),
            Self::Date64(b, dt) => b[bucket_idx].finish(dt),
            Self::Time32Second(b, dt) => b[bucket_idx].finish(dt),
            Self::Time32Millisecond(b, dt) => b[bucket_idx].finish(dt),
            Self::Time64Microsecond(b, dt) => b[bucket_idx].finish(dt),
            Self::Time64Nanosecond(b, dt) => b[bucket_idx].finish(dt),
            Self::TimestampSecond(b, dt) => b[bucket_idx].finish(dt),
            Self::TimestampMillisecond(b, dt) => b[bucket_idx].finish(dt),
            Self::TimestampMicrosecond(b, dt) => b[bucket_idx].finish(dt),
            Self::TimestampNanosecond(b, dt) => b[bucket_idx].finish(dt),
            Self::DurationSecond(b, dt) => b[bucket_idx].finish(dt),
            Self::DurationMillisecond(b, dt) => b[bucket_idx].finish(dt),
            Self::DurationMicrosecond(b, dt) => b[bucket_idx].finish(dt),
            Self::DurationNanosecond(b, dt) => b[bucket_idx].finish(dt),
            Self::Decimal128(b, dt) => b[bucket_idx].finish(dt),
            Self::Decimal256(b, dt) => b[bucket_idx].finish(dt),
            Self::Boolean(b) => b[bucket_idx].finish(),
            Self::Utf8View(b) => b[bucket_idx].finish::<StringViewType>(),
            Self::BinaryView(b) => b[bucket_idx].finish::<BinaryViewType>(),
            Self::Utf8(b) => b[bucket_idx].finish::<Utf8Type>(),
            Self::LargeUtf8(b) => b[bucket_idx].finish::<LargeUtf8Type>(),
            Self::Binary(b) => b[bucket_idx].finish::<BinaryType>(),
            Self::LargeBinary(b) => b[bucket_idx].finish::<LargeBinaryType>(),
            Self::FixedSizeBinary(b, width) => b[bucket_idx].finish(*width)?,
        };
        Ok(array)
    }

    fn allocated_bytes(&self) -> usize {
        fn prim_bytes<T: ArrowPrimitiveType>(buckets: &[PrimitiveBucket<T>]) -> usize {
            buckets
                .iter()
                .map(PrimitiveBucket::allocated_bytes)
                .fold(0, usize::saturating_add)
        }
        match self {
            Self::Int8(b, _) => prim_bytes(b),
            Self::Int16(b, _) => prim_bytes(b),
            Self::Int32(b, _) => prim_bytes(b),
            Self::Int64(b, _) => prim_bytes(b),
            Self::UInt8(b, _) => prim_bytes(b),
            Self::UInt16(b, _) => prim_bytes(b),
            Self::UInt32(b, _) => prim_bytes(b),
            Self::UInt64(b, _) => prim_bytes(b),
            Self::Float32(b, _) => prim_bytes(b),
            Self::Float64(b, _) => prim_bytes(b),
            Self::Date32(b, _) => prim_bytes(b),
            Self::Date64(b, _) => prim_bytes(b),
            Self::Time32Second(b, _) => prim_bytes(b),
            Self::Time32Millisecond(b, _) => prim_bytes(b),
            Self::Time64Microsecond(b, _) => prim_bytes(b),
            Self::Time64Nanosecond(b, _) => prim_bytes(b),
            Self::TimestampSecond(b, _) => prim_bytes(b),
            Self::TimestampMillisecond(b, _) => prim_bytes(b),
            Self::TimestampMicrosecond(b, _) => prim_bytes(b),
            Self::TimestampNanosecond(b, _) => prim_bytes(b),
            Self::DurationSecond(b, _) => prim_bytes(b),
            Self::DurationMillisecond(b, _) => prim_bytes(b),
            Self::DurationMicrosecond(b, _) => prim_bytes(b),
            Self::DurationNanosecond(b, _) => prim_bytes(b),
            Self::Decimal128(b, _) => prim_bytes(b),
            Self::Decimal256(b, _) => prim_bytes(b),
            Self::Boolean(b) => b
                .iter()
                .map(BooleanBucket::allocated_bytes)
                .fold(0, usize::saturating_add),
            Self::Utf8View(b) | Self::BinaryView(b) => b
                .iter()
                .map(ByteViewBucket::allocated_bytes)
                .fold(0, usize::saturating_add),
            Self::Utf8(b) | Self::Binary(b) => b
                .iter()
                .map(ByteArrayBucket::allocated_bytes)
                .fold(0, usize::saturating_add),
            Self::LargeUtf8(b) | Self::LargeBinary(b) => b
                .iter()
                .map(ByteArrayBucket::allocated_bytes)
                .fold(0, usize::saturating_add),
            Self::FixedSizeBinary(b, _) => b
                .iter()
                .map(FixedSizeBinaryBucket::allocated_bytes)
                .fold(0, usize::saturating_add),
        }
    }
}

/// Per-worker column-major typed staging table scattering raw input batches
/// into `num_buckets` radix buckets without `take_record_batch`.
pub(super) struct DirectRadixScatterTable {
    schema: SchemaRef,
    num_buckets: usize,
    columns: Vec<ColumnScatterArray>,
    bucket_hashes: Vec<Vec<u64>>,
    bucket_bytes: Vec<usize>,
    total_bytes: usize,
}

impl DirectRadixScatterTable {
    /// Creates a new scatter table for `schema` and `num_buckets` radix buckets.
    pub(super) fn try_new(schema: SchemaRef, num_buckets: usize) -> Result<Self> {
        if num_buckets >= SKIP_BUCKET as usize {
            return Err(internal_datafusion_err!(
                "DirectRadixScatterTable: bucket count {num_buckets} exceeds sentinel-safe limit"
            ));
        }
        let mut columns = Vec::with_capacity(schema.fields().len());
        for field in schema.fields() {
            columns.push(ColumnScatterArray::try_new(field.data_type(), num_buckets)?);
        }
        Ok(Self {
            schema,
            num_buckets,
            columns,
            bucket_hashes: vec![Vec::new(); num_buckets],
            bucket_bytes: vec![0; num_buckets],
            total_bytes: 0,
        })
    }

    /// Scatters all rows of `batch` whose `bucket_ids[row] != SKIP_BUCKET` into
    /// their target radix buckets alongside `mixed_hashes[row]`.
    pub(super) fn scatter_batch(
        &mut self,
        batch: &RecordBatch,
        bucket_ids: &[u32],
        mixed_hashes: &[u64],
    ) -> Result<()> {
        debug_assert_eq!(batch.num_rows(), bucket_ids.len());
        debug_assert_eq!(batch.num_rows(), mixed_hashes.len());
        debug_assert_eq!(batch.num_columns(), self.columns.len());

        for (row, &b) in bucket_ids.iter().enumerate() {
            if b == SKIP_BUCKET {
                continue;
            }
            let idx = b as usize;
            self.bucket_hashes[idx].push(mixed_hashes[row]);
            self.bucket_bytes[idx] += size_of::<u64>();
        }

        for (col_buf, col_arr) in self.columns.iter_mut().zip(batch.columns().iter()) {
            col_buf.scatter(col_arr, bucket_ids, &mut self.bucket_bytes)?;
        }
        self.total_bytes = self.bucket_bytes.iter().sum();
        Ok(())
    }

    /// Returns the number of staged rows in `bucket_idx`.
    #[inline]
    pub(super) fn bucket_len(&self, bucket_idx: usize) -> usize {
        self.bucket_hashes[bucket_idx].len()
    }

    /// Returns the approximate staged bytes in `bucket_idx`.
    #[inline]
    pub(super) fn bucket_bytes(&self, bucket_idx: usize) -> usize {
        self.bucket_bytes[bucket_idx]
    }

    /// Returns the total approximate staged bytes across all buckets.
    #[cfg(test)]
    #[inline]
    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Returns the total allocated heap bytes held by this scatter table across
    /// all buckets, including `Vec` spare capacity and validity buffer bytes.
    pub(super) fn estimated_bytes(&self) -> usize {
        let hashes_bytes: usize = self
            .bucket_hashes
            .iter()
            .map(|h| h.capacity().saturating_mul(size_of::<u64>()))
            .fold(0, usize::saturating_add);
        let cols_bytes: usize = self
            .columns
            .iter()
            .map(ColumnScatterArray::allocated_bytes)
            .fold(0, usize::saturating_add);
        hashes_bytes.saturating_add(cols_bytes)
    }

    /// Returns the total number of buckets.
    #[inline]
    pub(super) fn num_buckets(&self) -> usize {
        self.num_buckets
    }

    /// Drains `bucket_idx` into a zero-copy `(RecordBatch, Vec<u64>)` pair,
    /// returning `Ok(None)` if the bucket is empty.
    pub(super) fn take_bucket(
        &mut self,
        bucket_idx: usize,
    ) -> Result<Option<(RecordBatch, Vec<u64>)>> {
        if self.bucket_hashes[bucket_idx].is_empty() {
            return Ok(None);
        }
        let hashes = std::mem::take(&mut self.bucket_hashes[bucket_idx]);
        let freed = std::mem::replace(&mut self.bucket_bytes[bucket_idx], 0);
        self.total_bytes = self.total_bytes.saturating_sub(freed);

        let mut arrays = Vec::with_capacity(self.columns.len());
        for col in &mut self.columns {
            arrays.push(col.finish_bucket(bucket_idx)?);
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), arrays)?;
        Ok(Some((batch, hashes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::Field;

    #[test]
    fn test_scatter_fixed_size_binary_zero_width_all_valid_and_nullable() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("fsb_valid", DataType::FixedSizeBinary(0), false),
            Field::new("fsb_nullable", DataType::FixedSizeBinary(0), true),
        ]));

        let all_valid = FixedSizeBinaryArray::try_new_with_len(
            0,
            Buffer::from(&[] as &[u8]),
            None,
            4,
        )?;
        let mut null_builder = NullBufferBuilder::new(4);
        null_builder.append_non_null();
        null_builder.append_null();
        null_builder.append_non_null();
        null_builder.append_null();
        let nullable = FixedSizeBinaryArray::try_new_with_len(
            0,
            Buffer::from(&[] as &[u8]),
            null_builder.finish(),
            4,
        )?;

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(all_valid),
                Arc::new(nullable),
            ],
        )?;

        let mut table = DirectRadixScatterTable::try_new(Arc::clone(&schema), 4)?;
        let bucket_ids = vec![0_u32, 1, 0, SKIP_BUCKET];
        let hashes = vec![100_u64, 200, 300, 400];
        table.scatter_batch(&batch, &bucket_ids, &hashes)?;

        // Bucket 0 receives rows 0 and 2 (both valid in both FSB(0) columns).
        let (b0, h0) = table.take_bucket(0)?.expect("bucket 0 non-empty");
        assert_eq!(b0.num_rows(), 2);
        assert_eq!(h0, vec![100, 300]);
        let b0_valid = b0
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(b0_valid.len(), 2);
        assert_eq!(b0_valid.null_count(), 0);
        let b0_nullable = b0
            .column(2)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(b0_nullable.len(), 2);
        assert_eq!(b0_nullable.null_count(), 0);

        // Bucket 1 receives row 1 (valid in col 1, null in col 2).
        let (b1, h1) = table.take_bucket(1)?.expect("bucket 1 non-empty");
        assert_eq!(b1.num_rows(), 1);
        assert_eq!(h1, vec![200]);
        let b1_valid = b1
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(b1_valid.len(), 1);
        assert_eq!(b1_valid.null_count(), 0);
        let b1_nullable = b1
            .column(2)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(b1_nullable.len(), 1);
        assert_eq!(b1_nullable.null_count(), 1);
        assert!(b1_nullable.is_null(0));

        assert!(table.take_bucket(2)?.is_none());
        assert!(table.take_bucket(3)?.is_none());
        Ok(())
    }

    #[test]
    fn test_scatter_estimated_bytes_includes_spare_capacity_and_nulls() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![
                Some(1),
                None,
                Some(3),
                Some(4),
                Some(5),
            ]))],
        )?;
        let mut table = DirectRadixScatterTable::try_new(schema, 2)?;
        assert_eq!(table.estimated_bytes(), 0);

        table.scatter_batch(&batch, &[0, 0, 0, 0, 0], &[1, 2, 3, 4, 5])?;
        // 5 rows in Vec<i64> + Vec<u64> have spare capacity (typically cap >= 8)
        // plus a validity bitmap allocated for the null at row 1.
        assert!(
            table.estimated_bytes() > table.total_bytes(),
            "estimated_bytes ({}) should exceed payload total_bytes ({}) due to Vec spare capacity and null buffer",
            table.estimated_bytes(),
            table.total_bytes()
        );

        let _ = table.take_bucket(0)?;
        assert_eq!(table.estimated_bytes(), 0);
        Ok(())
    }

    #[test]
    fn test_scatter_utf8view_inline_outlined_and_nulls() -> Result<()> {
        use arrow::array::StringViewArray;

        let schema = Arc::new(Schema::new(vec![
            Field::new("url", DataType::Utf8View, true),
            Field::new("v", DataType::Int64, false),
        ]));
        let urls = StringViewArray::from_iter(vec![
            Some("short"),
            None,
            Some("https://clickbench.example.org/page/item/00000042"),
            Some("skipped-row-payload"),
        ]);
        let vals = Int64Array::from(vec![10, 20, 30, 40]);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(urls), Arc::new(vals)],
        )?;

        let mut table = DirectRadixScatterTable::try_new(schema, 2)?;
        table.scatter_batch(&batch, &[0, 1, 0, SKIP_BUCKET], &[100, 200, 300, 400])?;

        let (b0, h0) = table.take_bucket(0)?.expect("bucket 0 non-empty");
        assert_eq!(h0, vec![100, 300]);
        let u0 = b0
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(u0.len(), 2);
        assert_eq!(u0.value(0), "short");
        assert_eq!(
            u0.value(1),
            "https://clickbench.example.org/page/item/00000042"
        );

        let (b1, h1) = table.take_bucket(1)?.expect("bucket 1 non-empty");
        assert_eq!(h1, vec![200]);
        let u1 = b1
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        assert_eq!(u1.len(), 1);
        assert!(u1.is_null(0));
        assert_eq!(table.estimated_bytes(), 0);
        Ok(())
    }

    #[test]
    fn test_scatter_primitive_non_null_fast_path_and_lazy_nulls() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let mut table = DirectRadixScatterTable::try_new(Arc::clone(&schema), 2)?;

        // Batch 1: purely non-null -> takes non-null fast path, no NullBufferBuilder allocated.
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![10, 20, 30]))],
        )?;
        table.scatter_batch(&b1, &[0, 1, 0], &[1, 2, 3])?;

        // Batch 2: introduces a null into bucket 0 only (bucket 1 stays non-null).
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![None, Some(40), Some(50)]))],
        )?;
        table.scatter_batch(&b2, &[0, 0, 1], &[4, 5, 6])?;

        // Batch 3: purely non-null again -> appends non-null to bucket 0's materialized
        // NullBufferBuilder and skips NullBufferBuilder for bucket 1.
        let b3 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(vec![60, 70]))],
        )?;
        table.scatter_batch(&b3, &[0, 1], &[7, 8])?;

        let (out0, h0) = table.take_bucket(0)?.expect("bucket 0 non-empty");
        assert_eq!(h0, vec![1, 3, 4, 5, 7]);
        let col0 = out0
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(
            col0.iter().collect::<Vec<_>>(),
            vec![Some(10), Some(30), None, Some(40), Some(60)]
        );

        let (out1, h1) = table.take_bucket(1)?.expect("bucket 1 non-empty");
        assert_eq!(h1, vec![2, 6, 8]);
        let col1 = out1
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(col1.null_count(), 0);
        assert!(col1.nulls().is_none());
        assert_eq!(col1.values(), &[20, 50, 70]);
        assert_eq!(table.estimated_bytes(), 0);
        Ok(())
    }
}
