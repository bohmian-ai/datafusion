// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! `variant_array_length(v)`: the element count of a Variant list, or SQL null
//! for null rows and non-list Variant values.

use std::sync::Arc;

use arrow::array::Int64Builder;
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{Result, ScalarValue, exec_datafusion_err};
use datafusion_expr::{
    ColumnarValue, InputFieldRequirement, ReturnFieldArgs, ScalarFunctionArgs,
    ScalarUDFImpl, Signature, Volatility,
};
use parquet_variant::Variant;
use parquet_variant_compute::unshred_variant;

use crate::{decode, require_variant};

/// `variant_array_length(v)`: element count of a Variant array as nullable
/// `Int64`. Returns SQL null for a SQL null row, a Variant null, or any
/// non-list Variant (object or primitive).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct VariantArrayLength {
    /// One Variant argument, validated in `return_field_from_args`.
    signature: Signature,
}

impl VariantArrayLength {
    /// Create a new `variant_array_length` scalar function implementation.
    pub fn new() -> Self {
        Self {
            signature: Signature::any(1, Volatility::Immutable),
        }
    }

    /// Compute the nullable list length of row `row` in an unshredded Variant array.
    fn row_length(
        &self,
        variant: &parquet_variant_compute::VariantArray,
        row: usize,
    ) -> Result<Option<i64>> {
        if variant.is_null(row) {
            return Ok(None);
        }
        match variant.try_value(row)? {
            Variant::List(list) => {
                let len = i64::try_from(list.len()).map_err(|_| {
                    exec_datafusion_err!(
                        "{}: list length {} exceeds Int64::MAX",
                        self.name(),
                        list.len()
                    )
                })?;
                Ok(Some(len))
            }
            _ => Ok(None),
        }
    }
}

impl Default for VariantArrayLength {
    fn default() -> Self {
        Self::new()
    }
}

impl ScalarUDFImpl for VariantArrayLength {
    fn name(&self) -> &str {
        "variant_array_length"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        require_variant(self.name(), args.arg_fields)?;
        Ok(Arc::new(Field::new(self.name(), DataType::Int64, true)))
    }

    /// Reads the Variant in any stored layout (shredded or unshredded).
    fn required_input_fields(
        &self,
        _args: ReturnFieldArgs,
    ) -> Option<Vec<InputFieldRequirement>> {
        Some(vec![InputFieldRequirement {
            arg_index: 0,
            field_paths: vec![vec![]],
            accepts_any_layout: true,
        }])
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if matches!(&args.args[0], ColumnarValue::Scalar(_)) {
            let variant = unshred_variant(&decode(&args.args[0], 1)?)?;
            let length = self.row_length(&variant, 0)?;
            return Ok(ColumnarValue::Scalar(ScalarValue::Int64(length)));
        }
        let variant = unshred_variant(&decode(&args.args[0], args.number_rows)?)?;
        let mut lengths = Int64Builder::with_capacity(variant.len());
        for row in 0..variant.len() {
            match self.row_length(&variant, row)? {
                Some(len) => lengths.append_value(len),
                None => lengths.append_null(),
            }
        }
        Ok(ColumnarValue::Array(Arc::new(lengths.finish())))
    }
}

#[cfg(test)]
mod tests {
    use arrow::array::{Array, ArrayRef, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::{
        ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    };
    use parquet_variant_compute::{VariantArrayBuilder, json_to_variant, shred_variant};
    use parquet_variant_json::append_json;

    use super::*;
    use crate::{canonical, variant_field};

    #[test]
    fn array_length_handles_lists_non_lists_and_nulls() {
        let mut builder = VariantArrayBuilder::new(6);
        let fifty_one = serde_json::Value::Array(
            (0..51).map(|i| serde_json::json!({ "id": i })).collect(),
        );
        for val in [
            Some(serde_json::json!([])),
            Some(serde_json::json!(["only"])),
            Some(fifty_one),
            Some(serde_json::json!({ "k": "v" })),
            Some(serde_json::Value::Null),
            None,
        ] {
            match val {
                Some(v) => append_json(&v, &mut builder).expect("append json"),
                None => builder.append_null(),
            }
        }
        let input = canonical(&builder.build()).expect("canonical variant");
        let udf = VariantArrayLength::new();
        let arg_field = Arc::new(variant_field("v", true));
        let return_field = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: std::slice::from_ref(&arg_field),
                scalar_arguments: &[None],
            })
            .expect("return field");
        assert_eq!(return_field.data_type(), &DataType::Int64);
        assert!(return_field.is_nullable());

        let result = udf
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![ColumnarValue::Array(input)],
                arg_fields: vec![arg_field],
                number_rows: 6,
                return_field,
                config_options: Arc::new(ConfigOptions::default()),
            })
            .expect("invoke variant_array_length");
        let arr = result.to_array(6).expect("to array");
        let ints = arr
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64Array");
        assert_eq!(ints.len(), 6);
        assert_eq!(ints.value(0), 0);
        assert_eq!(ints.value(1), 1);
        assert_eq!(ints.value(2), 51);
        assert!(ints.is_null(3));
        assert!(ints.is_null(4));
        assert!(ints.is_null(5));
    }

    #[test]
    fn scalar_input_preserves_scalar_output() {
        let mut builder = VariantArrayBuilder::new(3);
        append_json(&serde_json::json!([10, 20, 30]), &mut builder).expect("list");
        append_json(&serde_json::json!({ "a": 1 }), &mut builder).expect("object");
        builder.append_null();
        let arr = canonical(&builder.build()).expect("canonical variant");

        let udf = VariantArrayLength::new();
        let arg_field = Arc::new(variant_field("v", true));
        let return_field = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: std::slice::from_ref(&arg_field),
                scalar_arguments: &[None],
            })
            .expect("return field");

        for (row, expected) in [(0, Some(3)), (1, None), (2, None)] {
            let scalar =
                ScalarValue::try_from_array(arr.as_ref(), row).expect("variant scalar");
            let out = udf
                .invoke_with_args(ScalarFunctionArgs {
                    args: vec![ColumnarValue::Scalar(scalar)],
                    arg_fields: vec![Arc::clone(&arg_field)],
                    number_rows: 4,
                    return_field: Arc::clone(&return_field),
                    config_options: Arc::new(ConfigOptions::default()),
                })
                .expect("scalar invocation");
            match out {
                ColumnarValue::Scalar(ScalarValue::Int64(actual)) => {
                    assert_eq!(actual, expected, "row {row}");
                }
                other => panic!("expected Scalar Int64 for row {row}, got {other:?}"),
            }
        }
    }

    #[test]
    fn shredded_layout_handles_lists_and_non_lists() {
        let json: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"[1, 2, 3]"#),
            Some(r#"[]"#),
            Some(r#"{"a":"x"}"#),
            None,
        ]));
        let list_schema =
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
        let shredded =
            shred_variant(&json_to_variant(&json).expect("variant"), &list_schema)
                .expect("shredded variant");
        let shredded_arr: ArrayRef = ArrayRef::from(shredded);
        let arg_field = Arc::new(
            Field::new("v", shredded_arr.data_type().clone(), true)
                .with_metadata(variant_field("v", true).metadata().clone()),
        );
        let udf = VariantArrayLength::new();
        let return_field = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: std::slice::from_ref(&arg_field),
                scalar_arguments: &[None],
            })
            .expect("return field");
        let out = udf
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![ColumnarValue::Array(shredded_arr)],
                arg_fields: vec![arg_field],
                number_rows: 4,
                return_field,
                config_options: Arc::new(ConfigOptions::default()),
            })
            .expect("shredded invocation");
        let arr = out.to_array(4).expect("to array");
        let ints = arr
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64Array");
        assert_eq!(ints.len(), 4);
        assert_eq!(ints.value(0), 3);
        assert_eq!(ints.value(1), 0);
        assert!(ints.is_null(2));
        assert!(ints.is_null(3));
    }

    #[test]
    fn rejects_non_variant_argument() {
        let udf = VariantArrayLength::new();
        let bad_field = Arc::new(Field::new("x", DataType::Utf8, true));
        let err = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[bad_field],
                scalar_arguments: &[None],
            })
            .expect_err("non-variant must fail");
        assert!(
            err.to_string()
                .contains("variant_array_length requires one Variant argument"),
            "unexpected error: {err}"
        );
    }
}
