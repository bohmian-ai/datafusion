// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryBuilder, BinaryViewBuilder, BooleanArray,
    LargeBinaryBuilder, LargeStringBuilder, StringBuilder, StringViewBuilder,
};
use arrow::datatypes::DataType;
use datafusion_common::{Result, internal_err};
use datafusion_expr::{EmitTo, GroupSelection, GroupsAccumulator};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::nulls::apply_filter_as_nulls;
use std::mem::size_of;
use std::sync::Arc;

use datafusion_common::utils::split_vec_min_alloc;

/// Implements fast Min/Max [`GroupsAccumulator`] for "bytes" types ([`StringArray`],
/// [`BinaryArray`], [`StringViewArray`], etc)
///
/// This implementation dispatches to the appropriate specialized code in
/// [`MinMaxBytesState`] based on data type and comparison function
///
/// [`StringArray`]: arrow::array::StringArray
/// [`BinaryArray`]: arrow::array::BinaryArray
/// [`StringViewArray`]: arrow::array::StringViewArray
#[derive(Debug)]
pub(crate) struct MinMaxBytesAccumulator {
    /// Inner data storage.
    inner: MinMaxBytesState,
    /// if true, is `MIN` otherwise is `MAX`
    is_min: bool,
}

impl MinMaxBytesAccumulator {
    /// Create a new accumulator for computing `min(val)`
    pub fn new_min(data_type: DataType) -> Self {
        Self {
            inner: MinMaxBytesState::new(data_type),
            is_min: true,
        }
    }

    /// Create a new accumulator fo computing `max(val)`
    pub fn new_max(data_type: DataType) -> Self {
        Self {
            inner: MinMaxBytesState::new(data_type),
            is_min: false,
        }
    }

    fn build_array<'a>(
        &self,
        min_maxes: impl Iterator<Item = Option<&'a [u8]>>,
        num_values: usize,
        data_capacity: usize,
    ) -> Result<ArrayRef> {
        let result: ArrayRef = match self.inner.data_type {
            DataType::Utf8 => {
                let mut builder = StringBuilder::with_capacity(num_values, data_capacity);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        // SAFETY: update_batch only accepts the configured input type.
                        Some(value) => builder.append_value(unsafe {
                            std::str::from_utf8_unchecked(value)
                        }),
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::LargeUtf8 => {
                let mut builder =
                    LargeStringBuilder::with_capacity(num_values, data_capacity);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        // SAFETY: update_batch only accepts the configured input type.
                        Some(value) => builder.append_value(unsafe {
                            std::str::from_utf8_unchecked(value)
                        }),
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::Utf8View => {
                let block_size = capacity_to_view_block_size(data_capacity);
                let mut builder = StringViewBuilder::with_capacity(num_values)
                    .with_fixed_block_size(block_size);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        // SAFETY: update_batch only accepts the configured input type.
                        Some(value) => builder.append_value(unsafe {
                            std::str::from_utf8_unchecked(value)
                        }),
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::Binary => {
                let mut builder = BinaryBuilder::with_capacity(num_values, data_capacity);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        Some(value) => builder.append_value(value),
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::LargeBinary => {
                let mut builder =
                    LargeBinaryBuilder::with_capacity(num_values, data_capacity);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        Some(value) => builder.append_value(value),
                    }
                }
                Arc::new(builder.finish())
            }
            DataType::BinaryView => {
                let block_size = capacity_to_view_block_size(data_capacity);
                let mut builder = BinaryViewBuilder::with_capacity(num_values)
                    .with_fixed_block_size(block_size);
                for value in min_maxes {
                    match value {
                        None => builder.append_null(),
                        Some(value) => builder.append_value(value),
                    }
                }
                Arc::new(builder.finish())
            }
            _ => {
                return internal_err!(
                    "Unexpected data type for MinMaxBytesAccumulator: {:?}",
                    self.inner.data_type
                );
            }
        };

        assert_eq!(&self.inner.data_type, result.data_type());
        Ok(result)
    }
}

impl GroupsAccumulator for MinMaxBytesAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        let array = &values[0];
        assert_eq!(array.len(), group_indices.len());
        assert_eq!(array.data_type(), &self.inner.data_type);

        // apply filter if needed
        let array = apply_filter_as_nulls(array, opt_filter)?;

        // dispatch to appropriate kernel / specialized implementation
        fn string_min(a: &[u8], b: &[u8]) -> bool {
            // safety: only called from this function, which ensures a and b come
            // from an array with valid utf8 data
            unsafe {
                let a = std::str::from_utf8_unchecked(a);
                let b = std::str::from_utf8_unchecked(b);
                a < b
            }
        }
        fn string_max(a: &[u8], b: &[u8]) -> bool {
            // safety: only called from this function, which ensures a and b come
            // from an array with valid utf8 data
            unsafe {
                let a = std::str::from_utf8_unchecked(a);
                let b = std::str::from_utf8_unchecked(b);
                a > b
            }
        }
        fn binary_min(a: &[u8], b: &[u8]) -> bool {
            a < b
        }

        fn binary_max(a: &[u8], b: &[u8]) -> bool {
            a > b
        }

        match (self.is_min, &self.inner.data_type) {
            // Utf8/LargeUtf8/Utf8View Min
            (true, &DataType::Utf8) => {
                let arr = array.as_string::<i32>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_min,
                )
            }
            (true, &DataType::LargeUtf8) => {
                let arr = array.as_string::<i64>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_min,
                )
            }
            (true, &DataType::Utf8View) => {
                let arr = array.as_string_view();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_min,
                )
            }

            // Utf8/LargeUtf8/Utf8View Max
            (false, &DataType::Utf8) => {
                let arr = array.as_string::<i32>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_max,
                )
            }
            (false, &DataType::LargeUtf8) => {
                let arr = array.as_string::<i64>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_max,
                )
            }
            (false, &DataType::Utf8View) => {
                let arr = array.as_string_view();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i).as_bytes()),
                    group_indices,
                    total_num_groups,
                    string_max,
                )
            }

            // Binary/LargeBinary/BinaryView Min
            (true, &DataType::Binary) => {
                let arr = array.as_binary::<i32>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_min,
                )
            }
            (true, &DataType::LargeBinary) => {
                let arr = array.as_binary::<i64>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_min,
                )
            }
            (true, &DataType::BinaryView) => {
                let arr = array.as_binary_view();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_min,
                )
            }

            // Binary/LargeBinary/BinaryView Max
            (false, &DataType::Binary) => {
                let arr = array.as_binary::<i32>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_max,
                )
            }
            (false, &DataType::LargeBinary) => {
                let arr = array.as_binary::<i64>();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_max,
                )
            }
            (false, &DataType::BinaryView) => {
                let arr = array.as_binary_view();
                self.inner.update_batch(
                    |i| arr.is_valid(i).then(|| arr.value(i)),
                    group_indices,
                    total_num_groups,
                    binary_max,
                )
            }

            _ => internal_err!(
                "Unexpected combination for MinMaxBytesAccumulator: ({:?}, {:?})",
                self.is_min,
                self.inner.data_type
            ),
        }
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let (data_capacity, min_maxes) = self.inner.emit_to(emit_to);
        self.build_array(
            min_maxes.iter().map(|value| value.as_deref()),
            min_maxes.len(),
            data_capacity,
        )
    }

    fn evaluate_preserving(&mut self, selection: GroupSelection<'_>) -> Result<ArrayRef> {
        let num_groups = self.inner.min_max.len();
        selection.validate_num_groups(num_groups)?;
        let num_values = selection.len();
        let data_capacity = selection
            .iter()
            .filter_map(|index| self.inner.min_max[index].as_ref().map(Vec::len))
            .sum();
        let min_maxes = selection
            .iter()
            .map(|index| self.inner.min_max[index].as_deref());
        self.build_array(min_maxes, num_values, data_capacity)
    }

    fn supports_evaluate_preserving(&self) -> bool {
        true
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        // min/max are their own states (no transition needed)
        self.evaluate(emit_to).map(|arr| vec![arr])
    }

    fn state_preserving(
        &mut self,
        selection: GroupSelection<'_>,
    ) -> Result<Vec<ArrayRef>> {
        self.evaluate_preserving(selection).map(|array| vec![array])
    }

    fn supports_state_preserving(&self) -> bool {
        true
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        // min/max are their own states (no transition needed)
        self.update_batch(values, group_indices, None, total_num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        // Min/max do not change the values as they are their own states
        // apply the filter by combining with the null mask, if any
        let output = apply_filter_as_nulls(&values[0], opt_filter)?;
        Ok(vec![output])
    }
    fn size(&self) -> usize {
        self.inner.size()
    }
}

/// Returns the block size in (contiguous buffer size) to use
/// for a given data capacity (total string length)
///
/// This is a heuristic to avoid allocating too many small buffers
fn capacity_to_view_block_size(data_capacity: usize) -> u32 {
    let max_block_size = 2 * 1024 * 1024;
    // Avoid block size equal to zero when calling `with_fixed_block_size()`.
    if data_capacity == 0 {
        return 1;
    }
    if let Ok(block_size) = u32::try_from(data_capacity) {
        block_size.min(max_block_size)
    } else {
        max_block_size
    }
}

/// Stores internal Min/Max state for "bytes" types.
///
/// This implementation is general and stores the minimum/maximum for each
/// groups in an individual byte array, which balances allocations and memory
/// fragmentation (aka garbage).
///
/// ```text
///                    ┌─────────────────────────────────┐
///   ┌─────┐    ┌────▶│Option<Vec<u8>> (["A"])          │───────────▶   "A"
///   │  0  │────┘     └─────────────────────────────────┘
///   ├─────┤          ┌─────────────────────────────────┐
///   │  1  │─────────▶│Option<Vec<u8>> (["Z"])          │───────────▶   "Z"
///   └─────┘          └─────────────────────────────────┘               ...
///     ...               ...
///   ┌─────┐          ┌────────────────────────────────┐
///   │ N-2 │─────────▶│Option<Vec<u8>> (["A"])         │────────────▶   "A"
///   ├─────┤          └────────────────────────────────┘
///   │ N-1 │────┐     ┌────────────────────────────────┐
///   └─────┘    └────▶│Option<Vec<u8>> (["Q"])         │────────────▶   "Q"
///                    └────────────────────────────────┘
///
///                      min_max: Vec<Option<Vec<u8>>
/// ```
///
/// Note that for `StringViewArray` and `BinaryViewArray`, there are potentially
/// more efficient implementations (e.g. by managing a string data buffer
/// directly), but then garbage collection, memory management, and final array
/// construction becomes more complex.
///
/// See discussion on <https://github.com/apache/datafusion/issues/6906>
/// Sentinel stored in [`MinMaxBytesState::batch_winners`] indicating that a
/// group has no winning candidate in the current batch.
const NO_BATCH_WINNER: usize = usize::MAX;

#[derive(Debug)]
struct MinMaxBytesState {
    /// The minimum/maximum value for each group
    min_max: Vec<Option<Vec<u8>>>,
    /// The data type of the array
    data_type: DataType,
    /// The total length of the string data, for pre-allocating the final array.
    total_data_bytes: usize,
    /// The retained inner vector capacities, cached to keep `size()` O(1).
    total_data_capacity: usize,
    /// Reusable per-group scratch slot recording the winning row index in the
    /// active batch (`NO_BATCH_WINNER` between batches) so each group's batch
    /// winner is copied at most once without per-batch `HashMap` allocations.
    batch_winners: Vec<usize>,
    /// Reusable list of group indices that gained a batch winner in the active
    /// batch, enabling O(touched) commit and reset.
    touched_groups: Vec<usize>,
}

/// Implement the MinMaxBytesAccumulator with a comparison function
/// for comparing strings
impl MinMaxBytesState {
    /// Create a new MinMaxBytesAccumulator
    ///
    /// # Arguments:
    /// * `data_type`: The data type of the arrays that will be passed to this accumulator
    fn new(data_type: DataType) -> Self {
        Self {
            min_max: vec![],
            data_type,
            total_data_bytes: 0,
            total_data_capacity: 0,
            batch_winners: vec![],
            touched_groups: vec![],
        }
    }

    /// Updates the min/max values for the given byte/string values in place.
    ///
    /// `cmp` is called as `cmp(new_val, existing_val)` and returns `true` when
    /// `new_val` should replace `existing_val`. Selects at most one winning row
    /// per group using reusable scratch vectors (zero per-batch `HashMap` or
    /// heap allocation once warmed) and copies each group's batch winner at
    /// most once, reusing existing `Vec<u8>` capacity on replacement.
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result<()>` to match the accumulator
    /// trait signature.
    fn update_batch<'a, F, G>(
        &mut self,
        get_value: G,
        group_indices: &[usize],
        total_num_groups: usize,
        mut cmp: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8], &[u8]) -> bool,
        G: Fn(usize) -> Option<&'a [u8]>,
    {
        self.min_max.resize(total_num_groups, None);
        self.batch_winners.resize(total_num_groups, NO_BATCH_WINNER);
        self.touched_groups.clear();

        for (row_idx, &group_index) in group_indices.iter().enumerate() {
            let Some(new_val) = get_value(row_idx) else {
                continue; // skip nulls
            };

            let winner_row = self.batch_winners[group_index];
            if winner_row == NO_BATCH_WINNER {
                let should_update = match self.min_max[group_index].as_deref() {
                    None => true,
                    Some(existing_val) => cmp(new_val, existing_val),
                };
                if should_update {
                    self.batch_winners[group_index] = row_idx;
                    self.touched_groups.push(group_index);
                }
            } else {
                let current_best = get_value(winner_row)
                    .expect("recorded batch winner row must be non-null");
                if cmp(new_val, current_best) {
                    self.batch_winners[group_index] = row_idx;
                }
            }
        }

        for group_index in self.touched_groups.drain(..) {
            let winner_row =
                std::mem::replace(&mut self.batch_winners[group_index], NO_BATCH_WINNER);
            let new_val = get_value(winner_row)
                .expect("recorded batch winner row must be non-null");

            match self.min_max[group_index].as_mut() {
                None => {
                    let value = new_val.to_vec();
                    self.total_data_capacity += value.capacity();
                    self.total_data_bytes += new_val.len();
                    self.min_max[group_index] = Some(value);
                }
                Some(existing_val) => {
                    self.total_data_bytes -= existing_val.len();
                    self.total_data_bytes += new_val.len();
                    self.total_data_capacity -= existing_val.capacity();
                    existing_val.clear();
                    existing_val.extend_from_slice(new_val);
                    self.total_data_capacity += existing_val.capacity();
                }
            }
        }

        Ok(())
    }

    /// Emits the specified min_max values
    ///
    /// Returns (data_bytes, min_maxes), updating the current value of total_data_bytes
    ///
    /// - `data_bytes`: the total byte length of the emitted values,
    /// - `min_maxes`: the actual min/max values for each group
    fn emit_to(&mut self, emit_to: EmitTo) -> (usize, Vec<Option<Vec<u8>>>) {
        match emit_to {
            EmitTo::All => {
                self.total_data_capacity = 0;
                self.batch_winners = Vec::new();
                self.touched_groups = Vec::new();
                (
                    std::mem::take(&mut self.total_data_bytes), // reset total bytes and min_max
                    std::mem::take(&mut self.min_max),
                )
            }
            EmitTo::First(n) => {
                let first_min_maxes = split_vec_min_alloc(&mut self.min_max, n);
                self.batch_winners.truncate(self.min_max.len());
                let (first_data_bytes, first_data_capacity) = first_min_maxes
                    .iter()
                    .flatten()
                    .fold((0, 0), |(bytes, capacity), value| {
                        (bytes + value.len(), capacity + value.capacity())
                    });
                self.total_data_bytes -= first_data_bytes;
                self.total_data_capacity -= first_data_capacity;
                (first_data_bytes, first_min_maxes)
            }
        }
    }

    fn size(&self) -> usize {
        // Only retained heap allocations: the outer slots already include the
        // inline Option<Vec<u8>> descriptors.
        self.total_data_capacity
            + self.min_max.capacity() * size_of::<Option<Vec<u8>>>()
            + self.batch_winners.capacity() * size_of::<usize>()
            + self.touched_groups.capacity() * size_of::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::StringArray;

    fn expected_size(state: &MinMaxBytesState) -> usize {
        state.min_max.capacity() * size_of::<Option<Vec<u8>>>()
            + state.batch_winners.capacity() * size_of::<usize>()
            + state.touched_groups.capacity() * size_of::<usize>()
            + state
                .min_max
                .iter()
                .flatten()
                .map(Vec::capacity)
                .sum::<usize>()
    }

    #[test]
    fn size_tracks_growth_and_emit_reuse() -> Result<()> {
        let mut state = MinMaxBytesState::new(DataType::Binary);
        assert_eq!(state.size(), 0);

        let long_z = [b'z'; 128];
        let batch1: [Option<&[u8]>; 5] = [
            Some(b"a"),
            Some(&long_z),
            Some(b"b"),
            Some(b"c"),
            Some(b"d"),
        ];
        // MAX: group 0 grows from "a" -> [b'z'; 128] (coalesced in batch1).
        state.update_batch(|i| batch1[i], &[0, 0, 1, 2, 3], 4, |a, b| a > b)?;
        assert_eq!(state.min_max[0].as_deref(), Some(long_z.as_slice()));
        assert_eq!(state.total_data_bytes, 128 + 3);
        assert_eq!(state.size(), expected_size(&state));
        let size_before_shorter_replacement = state.size();

        // Shorter replacement via production `update_batch` (MIN: "x" < "zzz...")
        // reuses retained Vec capacity without shrinking it.
        let batch2: [Option<&[u8]>; 1] = [Some(b"x")];
        state.update_batch(|i| batch2[i], &[0], 4, |a, b| a < b)?;
        assert_eq!(state.size(), size_before_shorter_replacement);
        assert!(state.min_max[0].as_ref().unwrap().capacity() >= 128);
        assert_eq!(state.total_data_bytes, 4);
        assert_eq!(state.size(), expected_size(&state));

        let (bytes, emitted) = state.emit_to(EmitTo::First(1));
        assert_eq!(emitted[0].as_deref(), Some(b"x".as_slice()));
        assert_eq!(bytes, 1);
        assert_eq!(state.size(), expected_size(&state));
        assert_eq!(state.total_data_bytes, 3);

        let (bytes, emitted) = state.emit_to(EmitTo::First(2));
        assert_eq!(emitted[0].as_deref(), Some(b"b".as_slice()));
        assert_eq!(emitted[1].as_deref(), Some(b"c".as_slice()));
        assert_eq!(bytes, 2);
        assert_eq!(state.size(), expected_size(&state));
        assert_eq!(state.total_data_bytes, 1);

        let (bytes, emitted) = state.emit_to(EmitTo::All);
        assert_eq!(emitted[0].as_deref(), Some(b"d".as_slice()));
        assert_eq!(bytes, 1);
        assert_eq!(state.size(), 0);
        assert_eq!(state.total_data_bytes, 0);

        let batch3: [Option<&[u8]>; 1] = [Some(b"x")];
        state.update_batch(|i| batch3[i], &[0], 1, |a, b| a < b)?;
        assert_eq!(state.min_max[0].as_deref(), Some(b"x".as_slice()));
        assert_eq!(state.total_data_bytes, 1);
        assert_eq!(state.size(), expected_size(&state));
        Ok(())
    }

    #[test]
    fn monotonic_increasing_values_coalesce_and_account_size() -> Result<()> {
        let mut state = MinMaxBytesState::new(DataType::Utf8);

        // 1,000 monotonically increasing 1 KiB strings across 2 interleaved groups:
        // each group's batch winner is copied at most once.
        let n = 1_000usize;
        let payload = "x".repeat(1024);
        let strings: Vec<String> = (0..n).map(|i| format!("{i:06}_{payload}")).collect();
        let group_indices: Vec<usize> = (0..n).map(|i| i % 2).collect();

        state.update_batch(|i| Some(strings[i].as_bytes()), &group_indices, 2, |a, b| {
            a > b
        })?;
        assert_eq!(state.min_max[0].as_deref(), Some(strings[n - 2].as_bytes()));
        assert_eq!(state.min_max[1].as_deref(), Some(strings[n - 1].as_bytes()));
        assert_eq!(
            state.total_data_bytes,
            strings[n - 2].len() + strings[n - 1].len()
        );
        assert_eq!(state.size(), expected_size(&state));
        assert!(state.touched_groups.is_empty());
        assert!(state.batch_winners.iter().all(|&w| w == NO_BATCH_WINNER));

        // Second warmed batch with equal-length winning values must not grow
        // scratch vectors or inner Vec capacities.
        let winners_cap = state.batch_winners.capacity();
        let touched_cap = state.touched_groups.capacity();
        let size_before = state.size();
        let batch2_strings: Vec<String> = (n..n + 64)
            .map(|i| format!("{i:06}_{payload}"))
            .collect();
        let batch2_groups: Vec<usize> = (0..64).map(|i| i % 2).collect();
        state.update_batch(
            |i| Some(batch2_strings[i].as_bytes()),
            &batch2_groups,
            2,
            |a, b| a > b,
        )?;
        assert_eq!(
            state.min_max[0].as_deref(),
            Some(batch2_strings[62].as_bytes())
        );
        assert_eq!(
            state.min_max[1].as_deref(),
            Some(batch2_strings[63].as_bytes())
        );
        assert_eq!(state.batch_winners.capacity(), winners_cap);
        assert_eq!(state.touched_groups.capacity(), touched_cap);
        assert_eq!(state.size(), size_before);
        assert_eq!(state.size(), expected_size(&state));
        Ok(())
    }

    #[test]
    fn preserving_selected_min_values() -> Result<()> {
        let mut accumulator = MinMaxBytesAccumulator::new_min(DataType::Utf8);
        let values = Arc::new(StringArray::from(vec![
            Some("z"),
            Some("b"),
            None,
            Some("c"),
            Some("a"),
            Some("x"),
        ]));
        accumulator.update_batch(&[values], &[0, 0, 1, 2, 2, 3], None, 4)?;

        let selection = GroupSelection::try_from_indices(&[3, 0, 1, 2, 3], 4)?;
        let expected =
            StringArray::from(vec![Some("x"), Some("b"), None, Some("a"), Some("x")]);
        for _ in 0..2 {
            assert_eq!(
                accumulator
                    .evaluate_preserving(selection)?
                    .as_string::<i32>(),
                &expected
            );
        }

        let values = Arc::new(StringArray::from(vec!["aa", "w"]));
        accumulator.update_batch(&[values], &[0, 3], None, 4)?;
        let expected = StringArray::from(vec![Some("aa"), None, Some("a"), Some("w")]);
        assert_eq!(
            accumulator
                .evaluate_preserving(GroupSelection::all(4))?
                .as_string::<i32>(),
            &expected
        );
        Ok(())
    }

    #[test]
    fn in_place_min_max_across_types_nulls_and_batches() -> Result<()> {
        use arrow::array::{BinaryArray, LargeStringArray, StringViewArray};

        // Utf8 MIN & MAX across multiple batches + merge_batch + nulls
        let mut min_utf8 = MinMaxBytesAccumulator::new_min(DataType::Utf8);
        let mut max_utf8 = MinMaxBytesAccumulator::new_max(DataType::Utf8);
        let b1: ArrayRef = Arc::new(StringArray::from(vec![
            Some("delta"),
            Some("charlie"),
            None,
            Some("bravo"),
        ]));
        let b2: ArrayRef = Arc::new(StringArray::from(vec![
            Some("alpha"),
            None,
            Some("echo"),
            Some("foxtrot"),
        ]));
        min_utf8.update_batch(&[Arc::clone(&b1)], &[0, 0, 1, 2], None, 3)?;
        min_utf8.merge_batch(&[Arc::clone(&b2)], &[0, 1, 2, 1], 3)?;
        assert_eq!(
            min_utf8.evaluate(EmitTo::All)?.as_string::<i32>(),
            &StringArray::from(vec![Some("alpha"), Some("foxtrot"), Some("bravo")])
        );

        max_utf8.update_batch(&[b1], &[0, 0, 1, 2], None, 3)?;
        max_utf8.merge_batch(&[b2], &[0, 1, 2, 1], 3)?;
        assert_eq!(
            max_utf8.evaluate(EmitTo::All)?.as_string::<i32>(),
            &StringArray::from(vec![Some("delta"), Some("foxtrot"), Some("echo")])
        );

        // LargeUtf8 MIN
        let mut min_large = MinMaxBytesAccumulator::new_min(DataType::LargeUtf8);
        let lb1: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("zebra"),
            Some("apple"),
            None,
        ]));
        let lb2: ArrayRef = Arc::new(LargeStringArray::from(vec![Some("aardvark"), None]));
        min_large.update_batch(&[lb1], &[0, 0, 1], None, 2)?;
        min_large.update_batch(&[lb2], &[0, 1], None, 2)?;
        assert_eq!(
            min_large.evaluate(EmitTo::All)?.as_string::<i64>(),
            &LargeStringArray::from(vec![Some("aardvark"), None])
        );

        // Utf8View MIN & MAX (inline + outlined strings, nulls, multiple batches)
        let mut min_view = MinMaxBytesAccumulator::new_min(DataType::Utf8View);
        let mut max_view = MinMaxBytesAccumulator::new_max(DataType::Utf8View);
        let vb1: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("https://example.com/zzz"),
            Some("https://example.com/mmm"),
            None,
            Some("short"),
        ]));
        let vb2: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("https://example.com/aaa"),
            Some("tiny"),
            Some("https://example.com/yyy_long_outlined"),
        ]));
        min_view.update_batch(&[Arc::clone(&vb1)], &[0, 0, 1, 2], None, 3)?;
        min_view.update_batch(&[Arc::clone(&vb2)], &[0, 2, 0], None, 3)?;
        assert_eq!(
            min_view.evaluate(EmitTo::All)?.as_string_view(),
            &StringViewArray::from(vec![
                Some("https://example.com/aaa"),
                None,
                Some("short"),
            ])
        );

        max_view.update_batch(&[vb1], &[0, 0, 1, 2], None, 3)?;
        max_view.update_batch(&[vb2], &[0, 2, 0], None, 3)?;
        assert_eq!(
            max_view.evaluate(EmitTo::All)?.as_string_view(),
            &StringViewArray::from(vec![
                Some("https://example.com/zzz"),
                None,
                Some("tiny"),
            ])
        );

        // Binary MIN & MAX
        let mut min_bin = MinMaxBytesAccumulator::new_min(DataType::Binary);
        let mut max_bin = MinMaxBytesAccumulator::new_max(DataType::Binary);
        let bin1: ArrayRef = Arc::new(BinaryArray::from(vec![
            Some(b"\x02\xff".as_slice()),
            Some(b"\x01\x00".as_slice()),
            None,
        ]));
        let bin2: ArrayRef = Arc::new(BinaryArray::from(vec![
            Some(b"\x01\x01".as_slice()),
            Some(b"\xff\x00".as_slice()),
        ]));
        min_bin.update_batch(&[Arc::clone(&bin1)], &[0, 0, 1], None, 2)?;
        min_bin.update_batch(&[Arc::clone(&bin2)], &[0, 1], None, 2)?;
        assert_eq!(
            min_bin.evaluate(EmitTo::All)?.as_binary::<i32>(),
            &BinaryArray::from(vec![
                Some(b"\x01\x00".as_slice()),
                Some(b"\xff\x00".as_slice()),
            ])
        );

        max_bin.update_batch(&[bin1], &[0, 0, 1], None, 2)?;
        max_bin.update_batch(&[bin2], &[0, 1], None, 2)?;
        assert_eq!(
            max_bin.evaluate(EmitTo::All)?.as_binary::<i32>(),
            &BinaryArray::from(vec![
                Some(b"\x02\xff".as_slice()),
                Some(b"\xff\x00".as_slice()),
            ])
        );

        Ok(())
    }
}
