// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::utils::{
    make_scalar_function, transform_leaf_type_preserving_encoding, utf8_to_int_type,
};
use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, OffsetSizeTrait, PrimitiveArray,
    StringArrayType, StringViewArray,
};
use arrow::datatypes::{ArrowNativeType, DataType, Int32Type, Int64Type};
use datafusion_common::Result;
use datafusion_common::types::{NativeType, logical_string};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, EncodingPreservation, ScalarFunctionArgs,
    ScalarUDFImpl, Signature, TypeSignatureClass, Volatility,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns the number of characters in a string.",
    syntax_example = "character_length(str)",
    sql_example = r#"```sql
> select character_length('Ångström');
+------------------------------------+
| character_length(Utf8("Ångström")) |
+------------------------------------+
| 8                                  |
+------------------------------------+
```"#,
    standard_argument(name = "str", prefix = "String"),
    related_udf(name = "bit_length"),
    related_udf(name = "octet_length")
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct CharacterLengthFunc {
    signature: Signature,
    aliases: Vec<String>,
}

impl Default for CharacterLengthFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl CharacterLengthFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::coercible(
                vec![
                    Coercion::new_implicit(
                        TypeSignatureClass::Native(logical_string()),
                        vec![TypeSignatureClass::Any],
                        NativeType::String,
                    )
                    .with_encoding_preservation(EncodingPreservation::dictionary()),
                ],
                Volatility::Immutable,
            ),
            aliases: vec![String::from("length"), String::from("char_length")],
        }
    }
}

impl ScalarUDFImpl for CharacterLengthFunc {
    fn name(&self) -> &str {
        "character_length"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        transform_leaf_type_preserving_encoding(&arg_types[0], &|data_type| {
            utf8_to_int_type(data_type, "character_length")
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(character_length, vec![])(&args.args)
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// Returns number of characters in the string.
/// character_length('josé') = 4
/// The implementation counts UTF-8 code points to count the number of characters
fn character_length(args: &[ArrayRef]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => {
            let string_array = args[0].as_string::<i32>();
            character_length_general::<Int32Type, _>(&string_array)
        }
        DataType::LargeUtf8 => {
            let string_array = args[0].as_string::<i64>();
            character_length_general::<Int64Type, _>(&string_array)
        }
        DataType::Utf8View => {
            let string_array = args[0].as_string_view();
            character_length_view(string_array)
        }
        DataType::Dictionary(_, _) => {
            let dictionary = args[0].as_any_dictionary();
            let converted = character_length(&[Arc::clone(dictionary.values())])?;
            Ok(dictionary.with_values(converted))
        }
        _ => unreachable!("CharacterLengthFunc"),
    }
}

/// Returns `true` when every string in `array` is guaranteed to be ASCII.
///
/// Checks each underlying data buffer once using `slice::is_ascii` (which uses
/// vectorized word-at-a-time scanning) instead of per-row slice lookups, and
/// checks inline views (`len <= 12`) directly in their `u128` representation.
///
/// May conservatively return `false` if an unused region of a shared data
/// buffer (for example from a sliced `StringViewArray`) contains non-ASCII
/// bytes; callers fall back to exact per-row UTF-8 counting in that case.
fn string_view_is_ascii(array: &StringViewArray) -> bool {
    if !array
        .data_buffers()
        .iter()
        .all(|buf| buf.as_slice().is_ascii())
    {
        return false;
    }

    // Inline ByteView layout (little-endian u128):
    //   bytes 0..4:  length (u32, <= 12)
    //   bytes 4..16: inline string bytes, zero-padded past `length`
    // Checking the high bit of bytes 4..16 verifies ASCII in a single bitwise op.
    const INLINE_ASCII_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;
    array
        .views()
        .iter()
        .all(|&view| (view as u32) > 12 || (view & INLINE_ASCII_MASK) == 0)
}

/// Computes `character_length` for a [`StringViewArray`].
///
/// When [`string_view_is_ascii`] proves the array is ASCII-only, lengths are
/// read directly from the raw `views()` buffer (`view as u32`) without
/// dereferencing any string buffers. Otherwise falls back to exact per-row
/// UTF-8 character counting.
///
/// # Errors
///
/// Currently infallible; returns `Result<ArrayRef>` to match the scalar
/// function dispatch signature.
fn character_length_view(array: &StringViewArray) -> Result<ArrayRef> {
    let nulls = array.nulls().cloned();
    if string_view_is_ascii(array) {
        let values: Vec<i32> = array
            .views()
            .iter()
            .map(|&view| (view as u32) as i32)
            .collect();
        return Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
            values.into(),
            nulls,
        )));
    }

    let values: Vec<i32> = (0..array.len())
        .map(|i| {
            if array.is_null(i) {
                0
            } else {
                // SAFETY: `i < array.len()` and `i` is non-null.
                let value = unsafe { array.value_unchecked(i) };
                if value.is_empty() {
                    0
                } else if value.is_ascii() {
                    value.len() as i32
                } else {
                    value.chars().count() as i32
                }
            }
        })
        .collect();
    Ok(Arc::new(PrimitiveArray::<Int32Type>::new(
        values.into(),
        nulls,
    )))
}

fn character_length_general<'a, T, V>(array: &V) -> Result<ArrayRef>
where
    T: ArrowPrimitiveType,
    T::Native: OffsetSizeTrait,
    V: StringArrayType<'a>,
{
    // String characters are variable length encoded in UTF-8, counting the
    // number of chars requires expensive decoding, however checking if the
    // string is ASCII only is relatively cheap.
    // If strings are ASCII only, count bytes instead.
    let is_array_ascii_only = array.is_ascii();
    let nulls = array.nulls().cloned();
    let array = {
        if is_array_ascii_only {
            let values: Vec<_> = (0..array.len())
                .map(|i| {
                    // Safety: we are iterating with array.len() so the index is always valid
                    let value = unsafe { array.value_unchecked(i) };
                    T::Native::usize_as(value.len())
                })
                .collect();
            PrimitiveArray::<T>::new(values.into(), nulls)
        } else {
            let values: Vec<_> = (0..array.len())
                .map(|i| {
                    // Safety: we are iterating with array.len() so the index is always valid
                    if array.is_null(i) {
                        T::default_value()
                    } else {
                        let value = unsafe { array.value_unchecked(i) };
                        if value.is_empty() {
                            T::default_value()
                        } else if value.is_ascii() {
                            T::Native::usize_as(value.len())
                        } else {
                            T::Native::usize_as(value.chars().count())
                        }
                    }
                })
                .collect();
            PrimitiveArray::<T>::new(values.into(), nulls)
        }
    };

    Ok(Arc::new(array))
}

#[cfg(test)]
mod tests {
    use crate::unicode::character_length::CharacterLengthFunc;
    use crate::utils::test::test_function;
    use arrow::array::{Array, Int32Array, Int64Array};
    use arrow::datatypes::DataType::{Int32, Int64};
    use datafusion_common::{Result, ScalarValue};
    use datafusion_expr::{ColumnarValue, ScalarUDFImpl};

    macro_rules! test_character_length {
        ($INPUT:expr, $EXPECTED:expr) => {
            test_function!(
                CharacterLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::Utf8($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );

            test_function!(
                CharacterLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::LargeUtf8($INPUT))],
                $EXPECTED,
                i64,
                Int64,
                Int64Array
            );

            test_function!(
                CharacterLengthFunc::new(),
                vec![ColumnarValue::Scalar(ScalarValue::Utf8View($INPUT))],
                $EXPECTED,
                i32,
                Int32,
                Int32Array
            );
        };
    }

    #[test]
    fn test_functions() -> Result<()> {
        #[cfg(feature = "unicode_expressions")]
        {
            test_character_length!(Some(String::from("chars")), Ok(Some(5)));
            test_character_length!(Some(String::from("josé")), Ok(Some(4)));
            // test long strings (more than 12 bytes for StringView)
            test_character_length!(Some(String::from("joséjoséjoséjosé")), Ok(Some(16)));
            test_character_length!(Some(String::from("")), Ok(Some(0)));
            test_character_length!(None, Ok(None));
        }

        #[cfg(not(feature = "unicode_expressions"))]
        test_function!(
            CharacterLengthFunc::new(),
            &[ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                String::from("josé")
            )))],
            internal_err!(
                "function character_length requires compilation with feature flag: unicode_expressions."
            ),
            i32,
            Int32,
            Int32Array
        );

        Ok(())
    }

    #[test]
    fn test_string_view_character_length_ascii_utf8_nulls_and_slices() -> Result<()> {
        use super::character_length;
        use arrow::array::{ArrayRef, AsArray, StringViewArray};
        use std::sync::Arc;

        // 1. All-ASCII mix of inline (<= 12 bytes), outlined (> 12 bytes), empty, and nulls.
        let ascii_view: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some(""),
            Some("abc"),
            Some("exactly12chr"),
            Some("outlined_ascii_string_longer_than_12_bytes"),
            None,
        ]));
        let result = character_length(&[Arc::clone(&ascii_view)])?;
        let actual = result.as_primitive::<arrow::datatypes::Int32Type>();
        let expected = Int32Array::from(vec![Some(0), Some(3), Some(12), Some(42), None]);
        assert_eq!(actual, &expected);

        // 2. Sliced all-ASCII StringViewArray.
        let sliced_ascii = ascii_view.slice(1, 3);
        let result = character_length(&[sliced_ascii])?;
        let actual = result.as_primitive::<arrow::datatypes::Int32Type>();
        let expected = Int32Array::from(vec![Some(3), Some(12), Some(42)]);
        assert_eq!(actual, &expected);

        // 3. Mixed ASCII + multi-byte UTF-8 inline & outlined + nulls.
        let mixed_view: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("josé"),                             // inline, 4 chars, 5 bytes
            Some("🚀✨"),                             // inline, 2 chars, 8 bytes
            Some("plain_ascii_outlined_value_12345"), // outlined ASCII, 32 chars
            Some("joséjoséjoséjosé"),                 // outlined UTF-8, 16 chars, 20 bytes
            None,
            Some(""),
        ]));
        let result = character_length(&[Arc::clone(&mixed_view)])?;
        let actual = result.as_primitive::<arrow::datatypes::Int32Type>();
        let expected = Int32Array::from(vec![
            Some(4),
            Some(2),
            Some(32),
            Some(16),
            None,
            Some(0),
        ]);
        assert_eq!(actual, &expected);

        // 4. Slice containing only ASCII rows from an array whose shared data buffer
        //    also holds non-ASCII outlined bytes (must still produce exact results).
        let sliced_from_mixed = mixed_view.slice(2, 1);
        let result = character_length(&[sliced_from_mixed])?;
        let actual = result.as_primitive::<arrow::datatypes::Int32Type>();
        let expected = Int32Array::from(vec![Some(32)]);
        assert_eq!(actual, &expected);

        // 5. Non-ASCII inline only (no data buffers).
        let inline_utf8: ArrayRef = Arc::new(StringViewArray::from(vec![
            Some("café"),
            Some("a"),
            None,
            Some("日本"),
        ]));
        let result = character_length(&[inline_utf8])?;
        let actual = result.as_primitive::<arrow::datatypes::Int32Type>();
        let expected = Int32Array::from(vec![Some(4), Some(1), None, Some(2)]);
        assert_eq!(actual, &expected);

        Ok(())
    }
}
