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

//! `variant_get(v, path...)` and `variant_get_text(v, path...)`.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, StringBuilder, make_array};
use arrow::buffer::NullBuffer;
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion_common::nested_struct::is_variant;
use datafusion_common::{Result, ScalarValue, plan_err};
use datafusion_expr::{
    ColumnarValue, ExpressionPlacement, InputFieldRequirement, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDFImpl, Signature, StoredValue, Volatility,
};
use parquet_variant::{Variant, VariantPath, VariantPathElement};
use parquet_variant_compute::{
    GetOptions, VariantArray, VariantArrayBuilder, unshred_variant, variant_get,
};
use parquet_variant_json::VariantToJson;

use crate::{canonical, decode, variant_field};

/// The value at a path of object keys and array indexes.
///
/// `variant_get` returns it as a Variant; `variant_get_text` returns it as
/// text: a string as itself, any other value as its JSON text, and SQL null
/// when the path is absent or holds a Variant null.
///
/// A fully literal path is one arrow-rs [`variant_get`] call over the
/// column; a path with a non-literal element is resolved row by row.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct VariantGet {
    /// Variadic: one Variant followed by one or more path elements.
    signature: Signature,
    /// Whether the result is text (`variant_get_text`).
    text: bool,
}

impl VariantGet {
    /// `variant_get` when `text` is false, `variant_get_text` otherwise.
    pub fn new(text: bool) -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
            text,
        }
    }
}

impl ScalarUDFImpl for VariantGet {
    fn name(&self) -> &str {
        if self.text {
            "variant_get_text"
        } else {
            "variant_get"
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    /// A literal path over a column moves toward the scan, as `get_field`
    /// does for a Struct field, so the scan can read only that path.
    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        match args.split_first() {
            Some((
                ExpressionPlacement::Column | ExpressionPlacement::MoveTowardsLeafNodes,
                path,
            )) if !path.is_empty()
                && path
                    .iter()
                    .all(|step| *step == ExpressionPlacement::Literal) =>
            {
                ExpressionPlacement::MoveTowardsLeafNodes
            }
            _ => ExpressionPlacement::KeepInPlace,
        }
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(if self.text {
            DataType::Utf8
        } else {
            variant_field("", true).data_type().clone()
        })
    }

    /// Requires a Variant root and string-key or integer-index path elements.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [root, path @ ..] = args.arg_fields else {
            return plan_err!("{} requires a Variant and a path", self.name());
        };
        if path.is_empty() || !is_variant(root) {
            return plan_err!("{} requires a Variant and a path", self.name());
        }
        if let Some(bad) = path.iter().find(|field| !is_path_type(field.data_type())) {
            return plan_err!(
                "{} path elements are string keys or integer indexes, not {}",
                self.name(),
                bad.data_type()
            );
        }
        Ok(Arc::new(if self.text {
            Field::new(self.name(), DataType::Utf8, true)
        } else {
            variant_field(self.name(), true)
        }))
    }

    /// Accepts the root in any Variant layout and declares the leaves it
    /// reads.
    ///
    /// Against a root that shreds an object, a literal key path needs the
    /// root `metadata` and, following each key through `typed_value.<key>`,
    /// either the whole shredded subtree of the last key or the residual
    /// `value` of the first level that does not shred the next key: the
    /// standard layout never repeats a shredded field in its residual. An
    /// unshredded root, an array index, or a non-literal key reads the whole
    /// root.
    fn required_input_fields(
        &self,
        args: ReturnFieldArgs,
    ) -> Option<Vec<InputFieldRequirement>> {
        let root = args.arg_fields.first()?;
        let field_paths = match VariantGetPath::from_literals(
            args.scalar_arguments.get(1..)?.iter().copied(),
        ) {
            Some(path) => path.required_storage_paths(root.data_type()),
            None => vec![vec![]],
        };
        Some(vec![InputFieldRequirement {
            arg_index: 0,
            field_paths,
            accepts_any_layout: true,
        }])
    }

    /// `variant_get_text` over a root that shreds every key of a literal key
    /// path is stored in the last key's `typed_value` wherever its residual
    /// `value` is null, when that field is a string, integer, or Boolean:
    /// casting those to text renders them exactly as this function does.
    fn stored_value(&self, args: ReturnFieldArgs) -> Option<StoredValue> {
        if !self.text {
            return None;
        }
        VariantGetPath::from_literals(args.scalar_arguments.get(1..)?.iter().copied())?
            .text_stored_value(args.arg_fields.first()?.data_type())
    }

    fn supports_is_not_null(&self) -> bool {
        true
    }

    fn invoke_is_not_null(
        &self,
        args: &ScalarFunctionArgs,
    ) -> Option<Result<ColumnarValue>> {
        let rows = args.number_rows;
        let (root, path) = args.args.split_first()?;
        let literal = path
            .iter()
            .map(|step| match step {
                ColumnarValue::Scalar(scalar) => Some(scalar),
                ColumnarValue::Array(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let root = match decode(root, rows) {
            Ok(root) => root,
            Err(err) => return Some(Err(err)),
        };
        let Some(parsed) = VariantGetPath::from_literals(literal.into_iter().map(Some))
        else {
            return Some(Ok(ColumnarValue::Array(Arc::new(
                arrow::array::BooleanArray::from(vec![false; rows]),
            ))));
        };
        let Some(steps) = parsed.elements() else {
            return Some(Ok(ColumnarValue::Array(Arc::new(
                arrow::array::BooleanArray::from(vec![false; rows]),
            ))));
        };
        let root_array = ArrayRef::from(root);
        let result = parquet_variant_compute::variant_get_is_not_null(
            &root_array,
            VariantPath::from(steps),
            self.text,
        )
        .map(|arr| ColumnarValue::Array(Arc::new(arr) as ArrayRef))
        .map_err(|err| {
            datafusion_common::DataFusionError::ArrowError(Box::new(err), None)
        });
        Some(result)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let rows = args.number_rows;
        let (root, path) = args
            .args
            .split_first()
            .expect("return_field_from_args requires a root and a path");
        let root = decode(root, rows)?;
        let literal = path
            .iter()
            .map(|step| match step {
                ColumnarValue::Scalar(scalar) => Some(scalar),
                ColumnarValue::Array(_) => None,
            })
            .collect::<Option<Vec<_>>>();
        Ok(ColumnarValue::Array(match literal {
            Some(literal) => {
                match VariantGetPath::from_literals(literal.into_iter().map(Some)) {
                    Some(path) => path.evaluate(&root, self.text)?,
                    // A literal null key matches nothing.
                    None => render(&null_variants(rows), self.text)?,
                }
            }
            // Row-wise decoding needs objects unshredded.
            None => render(
                &per_row_get(&unshred_variant(&root)?, path, rows)?,
                self.text,
            )?,
        }))
    }
}

/// One literal step of a `variant_get` path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VariantPathStep {
    /// An object key; dots, quotes and the empty string are part of the key.
    Key(String),
    /// An array index; a negative index matches nothing.
    Index(i64),
}

/// A fully literal `variant_get` / `variant_get_text` path and the
/// semantics both functions apply to it.
///
/// This is the one definition of what a literal path reads from shredded
/// storage, when its text is stored as-is, and how it evaluates and
/// renders; [`VariantGet`] and readers that execute the functions at the
/// source both call it, so they cannot disagree.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VariantGetPath {
    /// Steps from the root, in order; never empty.
    steps: Vec<VariantPathStep>,
}

impl VariantGetPath {
    /// The path of `steps`; `None` when `steps` is empty.
    pub fn new(steps: Vec<VariantPathStep>) -> Option<Self> {
        (!steps.is_empty()).then_some(Self { steps })
    }

    /// Parses the literal path arguments that follow the root: a string is
    /// a key and an integer an index. `None` when any element is not a
    /// literal, is SQL null, or is an integer outside `i64`, all of which
    /// match nothing or need row-wise resolution.
    pub fn from_literals<'a>(
        literals: impl IntoIterator<Item = Option<&'a ScalarValue>>,
    ) -> Option<Self> {
        let steps = literals
            .into_iter()
            .map(|literal| match literal? {
                scalar if scalar.is_null() => None,
                ScalarValue::Utf8(Some(key))
                | ScalarValue::LargeUtf8(Some(key))
                | ScalarValue::Utf8View(Some(key)) => {
                    Some(VariantPathStep::Key(key.clone()))
                }
                scalar => match scalar.cast_to(&DataType::Int64).ok()? {
                    ScalarValue::Int64(Some(index)) => {
                        Some(VariantPathStep::Index(index))
                    }
                    _ => None,
                },
            })
            .collect::<Option<Vec<_>>>()?;
        Self::new(steps)
    }

    /// The steps from the root.
    pub fn steps(&self) -> &[VariantPathStep] {
        &self.steps
    }

    /// The object keys of a path made only of keys; `None` when it has an
    /// index.
    fn keys(&self) -> Option<Vec<&str>> {
        self.steps
            .iter()
            .map(|step| match step {
                VariantPathStep::Key(key) => Some(key.as_str()),
                VariantPathStep::Index(_) => None,
            })
            .collect()
    }

    /// The arrow-rs path elements; `None` when an index is negative, which
    /// matches nothing.
    fn elements(&self) -> Option<Vec<VariantPathElement<'static>>> {
        self.steps
            .iter()
            .map(|step| match step {
                VariantPathStep::Key(key) => Some(VariantPathElement::field(key.clone())),
                VariantPathStep::Index(index) => {
                    usize::try_from(*index).ok().map(VariantPathElement::index)
                }
            })
            .collect()
    }

    /// The struct field paths of a root stored as `storage` that this path
    /// reads; an empty path means the whole root.
    ///
    /// Against a root that shreds an object, a key path needs the root
    /// `metadata` and, following each key through `typed_value.<key>`,
    /// either the whole shredded subtree of the last key or the residual
    /// `value` of the first level that does not shred the next key: the
    /// standard layout never repeats a shredded field in its residual. An
    /// unshredded root or a path with an index reads the whole root.
    pub fn required_storage_paths(&self, storage: &DataType) -> Vec<Vec<String>> {
        match self.keys().and_then(|keys| shredded_leaf(storage, &keys)) {
            Some(leaf) => vec![vec!["metadata".to_owned()], leaf],
            None => vec![vec![]],
        }
    }

    /// Where `variant_get_text` of this path over a root stored as `storage`
    /// is stored as-is: when every key is shredded and the last key's
    /// `typed_value` is a string, integer, or Boolean, its value is the
    /// result wherever that key's residual `value` is null, since casting
    /// those to text renders them exactly as the function does. `None` for
    /// any other path or storage.
    pub fn text_stored_value(&self, storage: &DataType) -> Option<StoredValue> {
        let keys = self.keys()?;
        let (last, parents) = keys.split_last()?;
        let mut fields = object_fields(storage)?;
        let mut path = Vec::new();
        for key in parents {
            let child = fields.find(key)?.1;
            path.extend(["typed_value".to_owned(), (*key).to_owned()]);
            fields = object_fields(child.data_type())?;
        }
        let DataType::Struct(leaf) = fields.find(last)?.1.data_type() else {
            return None;
        };
        leaf.find("value")?;
        let typed = leaf.find("typed_value")?.1.data_type();
        if !typed.is_integer()
            && !matches!(
                typed,
                DataType::Boolean
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Utf8View
            )
        {
            return None;
        }
        path.extend(["typed_value".to_owned(), (*last).to_owned()]);
        Some(StoredValue {
            arg_index: 0,
            typed_path: [path.as_slice(), &["typed_value".to_owned()]].concat(),
            residual_path: [path.as_slice(), &["value".to_owned()]].concat(),
        })
    }

    /// The value at this path in each row of `root`: a canonical nullable
    /// Variant, or, when `text`, nullable `Utf8` holding a string as itself,
    /// any other value as its JSON text, and SQL null for a null row, a
    /// missing step, a negative index, or a Variant null.
    ///
    /// `root` may be in any layout, including a partial shredded storage
    /// holding only [`Self::required_storage_paths`].
    ///
    /// # Errors
    ///
    /// Returns the arrow error raised while extracting, decoding, or
    /// rendering a value.
    pub fn evaluate(&self, root: &VariantArray, text: bool) -> Result<ArrayRef> {
        let rows = root.len();
        let Some(steps) = self.elements() else {
            return render(&null_variants(rows), text);
        };
        // No requested type keeps a shredded leaf shredded, so a string
        // column renders without row-wise decoding. A key arrow-rs proves
        // missing comes back as an untyped `NullArray`, which is a null
        // Variant in every row.
        let root: ArrayRef = root.clone().into();
        let found =
            variant_get(&root, GetOptions::new_with_path(VariantPath::new(steps)))?;
        if found.data_type() == &DataType::Null {
            render(&null_variants(rows), text)
        } else {
            render(&VariantArray::try_new(found.as_ref())?, text)
        }
    }
}

/// `rows` null Variants.
fn null_variants(rows: usize) -> VariantArray {
    let mut builder = VariantArrayBuilder::new(rows);
    builder.append_nulls(rows);
    builder.build()
}

/// The output of either function for the selected values `found`: text
/// when `text`, otherwise the canonical Variant.
///
/// # Errors
///
/// Returns the arrow error raised while decoding or rendering a value.
fn render(found: &VariantArray, text: bool) -> Result<ArrayRef> {
    if text {
        as_text(found)
    } else {
        canonical(found)
    }
}

/// Render each row: a string as itself, any other value as JSON text, and
/// SQL null for a null row or a Variant null. Shredded objects are
/// unshredded first, since row-wise decoding cannot read them.
///
/// # Errors
///
/// Returns the arrow error raised while decoding a row or rendering JSON.
fn as_text(variant: &VariantArray) -> Result<ArrayRef> {
    match shredded_text(variant)? {
        Some(text) => Ok(text),
        None => decoded_text(variant),
    }
}

/// [`as_text`] row by row over the unshredded array.
///
/// # Errors
///
/// Returns the arrow error raised while decoding a row or rendering JSON.
fn decoded_text(variant: &VariantArray) -> Result<ArrayRef> {
    let variant = unshred_variant(variant)?;
    let mut text = StringBuilder::with_capacity(variant.len(), 0);
    let mut json = Vec::new();
    for row in 0..variant.len() {
        if variant.is_null(row) {
            text.append_null();
            continue;
        }
        match variant.try_value(row)? {
            Variant::Null => text.append_null(),
            value => match value.as_string() {
                Some(string) => text.append_value(string),
                None => {
                    json.clear();
                    value.to_json(&mut json)?;
                    text.append_value(String::from_utf8_lossy(&json));
                }
            },
        }
    }
    Ok(Arc::new(text.finish()))
}

/// The text of a Variant whose every value is shredded as a string: its
/// `typed_value` column, null wherever the row or that column is null.
///
/// A string renders as itself, and a row with neither a residual `value` nor
/// a `typed_value` is a missing path, which renders as SQL null, so the
/// column already is the answer [`as_text`] would build row by row. `None`
/// when the array shreds no string or any row keeps a residual `value`,
/// which then needs row-wise decoding.
///
/// # Errors
///
/// Returns the arrow error raised while casting the string column to `Utf8`.
fn shredded_text(variant: &VariantArray) -> Result<Option<ArrayRef>> {
    let state = variant.shredding_state();
    let Some(typed) = state.typed_value_column() else {
        return Ok(None);
    };
    let residual = state.value_column();
    if residual.logical_null_count() != residual.len()
        || !matches!(
            typed.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        )
    {
        return Ok(None);
    }
    let text = cast(typed, &DataType::Utf8)?;
    let nulls = NullBuffer::union(variant.inner().nulls(), text.nulls());
    let data = text.to_data().into_builder().nulls(nulls).build()?;
    Ok(Some(make_array(data)))
}

/// Resolve a path with at least one non-literal element, row by row: each
/// row reads its own path from its root, and a null key, negative index, or
/// missing step yields null.
///
/// # Errors
///
/// Returns the arrow error raised while decoding a root or a path column.
fn per_row_get(
    root: &VariantArray,
    path: &[ColumnarValue],
    rows: usize,
) -> Result<VariantArray> {
    let columns = path
        .iter()
        .map(|step| step.to_array(rows))
        .collect::<Result<Vec<_>>>()?;
    let mut builder = VariantArrayBuilder::new(rows);
    for row in 0..rows {
        let literals = columns
            .iter()
            .map(|column| ScalarValue::try_from_array(column, row).ok())
            .collect::<Vec<_>>();
        let steps = VariantGetPath::from_literals(literals.iter().map(Option::as_ref))
            .and_then(|path| path.elements());
        let root_value = match steps {
            Some(steps) if root.is_valid(row) => {
                Some((root.try_value(row)?, VariantPath::new(steps)))
            }
            _ => None,
        };
        let value = root_value
            .as_ref()
            .and_then(|(value, path)| value.get_path(path));
        match value {
            Some(found) => builder.append_variant(found),
            None => builder.append_null(),
        }
    }
    Ok(builder.build())
}

/// Whether a path element type is a string key or an integer index.
fn is_path_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
    ) || data_type.is_integer()
}

/// The physical path, inside a shredded Variant of type `storage`, of the
/// subtree that holds the value at object-key path `keys`; `None` when
/// `storage` shreds no object.
///
/// Each key present in its level's shredded object descends into
/// `typed_value.<key>`; the last such key selects its whole subtree. A key
/// that level does not shred can only live in that level's residual `value`.
fn shredded_leaf(storage: &DataType, keys: &[&str]) -> Option<Vec<String>> {
    let mut fields = object_fields(storage)?;
    let mut path = Vec::new();
    for (depth, key) in keys.iter().enumerate() {
        let Some(child) = fields.iter().find(|field| field.name() == *key) else {
            path.push("value".to_owned());
            return Some(path);
        };
        path.extend(["typed_value".to_owned(), (*key).to_owned()]);
        if depth + 1 == keys.len() {
            break;
        }
        let Some(next) = object_fields(child.data_type()) else {
            path.push("value".to_owned());
            return Some(path);
        };
        fields = next;
    }
    Some(path)
}

/// The fields of `storage`'s `typed_value` when it shreds an object.
fn object_fields(storage: &DataType) -> Option<Fields> {
    let DataType::Struct(children) = storage else {
        return None;
    };
    match children.find("typed_value")?.1.data_type() {
        DataType::Struct(fields) => Some(fields.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::StringArray;
    use parquet_variant_compute::{json_to_variant, shred_variant};

    /// `rows` as JSON objects shredded as `{a: Utf8}`, read at key `a`.
    fn key_a(rows: Vec<Option<&str>>) -> VariantArray {
        let json: ArrayRef = Arc::new(StringArray::from(rows));
        let object = DataType::Struct(vec![Field::new("a", DataType::Utf8, true)].into());
        let shredded = shred_variant(&json_to_variant(&json).unwrap(), &object).unwrap();
        let root: ArrayRef = ArrayRef::from(shredded);
        let options =
            GetOptions::new_with_path(VariantPath::new(vec![VariantPathElement::field(
                "a".to_owned(),
            )]));
        VariantArray::try_new(variant_get(&root, options).unwrap().as_ref()).unwrap()
    }

    /// A literal path parses into keys and indexes, declares the shredded
    /// leaves it reads and its stored text, and evaluates over the root.
    #[test]
    fn literal_path_reads_and_renders_shredded_storage() {
        let a = ScalarValue::from("a");
        let null = ScalarValue::Utf8(None);
        let path = VariantGetPath::from_literals([Some(&a)]).unwrap();
        assert_eq!(path.steps(), [VariantPathStep::Key("a".to_owned())]);
        assert_eq!(VariantGetPath::from_literals([Some(&a), Some(&null)]), None);
        assert_eq!(VariantGetPath::from_literals([Some(&a), None]), None);

        let json: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"a":"x"}"#),
            Some(r#"{"a":7}"#),
            Some(r#"{"b":1}"#),
        ]));
        let object = DataType::Struct(vec![Field::new("a", DataType::Utf8, true)].into());
        let root = shred_variant(&json_to_variant(&json).unwrap(), &object).unwrap();
        let storage = ArrayRef::from(root.clone()).data_type().clone();
        assert_eq!(
            path.required_storage_paths(&storage),
            vec![
                vec!["metadata".to_owned()],
                vec!["typed_value".to_owned(), "a".to_owned()],
            ]
        );
        let stored = path.text_stored_value(&storage).unwrap();
        assert_eq!(stored.typed_path, ["typed_value", "a", "typed_value"]);
        assert_eq!(stored.residual_path, ["typed_value", "a", "value"]);

        let text = path.evaluate(&root, true).unwrap();
        let text = text.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            text.iter().collect::<Vec<_>>(),
            vec![Some("x"), Some("7"), None]
        );
        let negative = VariantGetPath::new(vec![VariantPathStep::Index(-1)]).unwrap();
        assert_eq!(
            negative.required_storage_paths(&storage),
            vec![Vec::<String>::new()]
        );
        assert_eq!(negative.evaluate(&root, true).unwrap().null_count(), 3);
    }

    /// Every value of a shredded string key comes straight from its column,
    /// with a missing key or null row null, exactly as row-wise rendering.
    #[test]
    fn shredded_strings_render_as_row_wise_text() {
        let found = key_a(vec![
            Some(r#"{"a":"x"}"#),
            Some(r#"{"b":1}"#),
            None,
            Some(r#"{"a":""}"#),
        ]);
        assert!(shredded_text(&found).unwrap().is_some());
        let text = as_text(&found).unwrap();
        assert_eq!(text.as_ref(), decoded_text(&found).unwrap().as_ref());
        let text = text.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            text.iter().collect::<Vec<_>>(),
            vec![Some("x"), None, None, Some("")]
        );
    }

    /// `variant_get` keeps each value's type: an int beside a shredded
    /// string key comes back as a Variant int, not text.
    #[test]
    fn residual_ints_stay_ints() {
        let found = key_a(vec![Some(r#"{"a":"x"}"#), Some(r#"{"a":7}"#)]);
        let out = VariantArray::try_new(canonical(&found).unwrap().as_ref()).unwrap();
        assert_eq!(out.value(0).as_string(), Some("x"));
        assert_eq!(out.value(1).as_int64(), Some(7));
    }

    /// A value kept in the residual, a number or a Variant null, needs
    /// row-wise rendering, which the fast path declines.
    #[test]
    fn residual_values_render_row_wise() {
        let found = key_a(vec![
            Some(r#"{"a":"x"}"#),
            Some(r#"{"a":7}"#),
            Some(r#"{"a":null}"#),
        ]);
        assert!(shredded_text(&found).unwrap().is_none());
        let text = as_text(&found).unwrap();
        let text = text.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            text.iter().collect::<Vec<_>>(),
            vec![Some("x"), Some("7"), None]
        );
    }

    /// Fused `IS NOT NULL` agrees with ordinary `variant_get` / `variant_get_text`
    /// validity across explicit JSON `null`, present values, missing paths, and
    /// SQL-null roots.
    #[test]
    fn fused_is_not_null_matches_variant_and_text_semantics() {
        use arrow::array::BooleanArray;
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::ScalarFunctionArgs;

        let json: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"a":null}"#),
            Some(r#"{"a":1}"#),
            Some(r#"{"b":2}"#),
            None,
        ]));
        let root: ArrayRef = json_to_variant(&json).unwrap().into();
        let root_field = Arc::new(Field::new("v", root.data_type().clone(), true));
        let path_field = Arc::new(Field::new("p", DataType::Utf8, false));

        for (text, expected) in [
            (false, vec![true, true, false, false]),
            (true, vec![false, true, false, false]),
        ] {
            let udf = VariantGet::new(text);
            assert!(udf.supports_is_not_null());
            let args = ScalarFunctionArgs {
                args: vec![
                    ColumnarValue::Array(Arc::clone(&root)),
                    ColumnarValue::Scalar(ScalarValue::Utf8(Some("a".to_owned()))),
                ],
                arg_fields: vec![Arc::clone(&root_field), Arc::clone(&path_field)],
                number_rows: 4,
                return_field: Arc::new(Field::new("out", DataType::Boolean, false)),
                config_options: Arc::new(ConfigOptions::default()),
            };
            let fused = udf
                .invoke_is_not_null(&args)
                .expect("literal path should fuse")
                .unwrap()
                .into_array(4)
                .unwrap();
            let ordinary = udf.invoke_with_args(args).unwrap().into_array(4).unwrap();
            let ordinary_not_null = arrow::compute::is_not_null(&ordinary).unwrap();
            let expected = BooleanArray::from(expected);
            assert_eq!(ordinary_not_null, expected, "text={text}");
            assert_eq!(
                fused.as_any().downcast_ref::<BooleanArray>().unwrap(),
                &expected,
                "text={text}"
            );
        }
    }
}
