// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Regex expressions
use memchr::{memchr, memchr2, memchr3};

use crate::utils::transform_leaf_type_preserving_encoding;
use arrow::array::ArrayDataBuilder;
use arrow::array::BufferBuilder;
use arrow::array::ByteView;
use arrow::array::GenericStringArray;
use arrow::array::make_view;
use arrow::array::{Array, ArrayRef, OffsetSizeTrait};
use arrow::array::{ArrayAccessor, StringViewArray};
use arrow::array::{ArrayIter, AsArray, new_null_array};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, FieldRef};
use arrow_select::dictionary::garbage_collect_any_dictionary;
use datafusion_common::ScalarValue;
use datafusion_common::cast::{
    as_large_string_array, as_string_array, as_string_view_array,
};
use datafusion_common::exec_err;
use datafusion_common::plan_err;
use datafusion_common::utils::offset_span_len;
use datafusion_common::{Result, cast::as_generic_string_array, internal_err};
use datafusion_expr::ColumnarValue;
use datafusion_expr::function::Hint;
use datafusion_expr::{
    Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use regex::{CaptureLocations, Regex};

use super::compile_regex;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Replaces substrings in a string that match a [regular expression](https://docs.rs/regex/latest/regex/#syntax).",
    syntax_example = "regexp_replace(str, regexp, replacement[, flags])",
    sql_example = r#"```sql
> select regexp_replace('foobarbaz', 'b(..)', 'X\\1Y', 'g');
+------------------------------------------------------------------------+
| regexp_replace(Utf8("foobarbaz"),Utf8("b(..)"),Utf8("X\1Y"),Utf8("g")) |
+------------------------------------------------------------------------+
| fooXarYXazY                                                            |
+------------------------------------------------------------------------+
SELECT regexp_replace('aBc', '(b|d)', 'Ab\\1a', 'i');
+-------------------------------------------------------------------+
| regexp_replace(Utf8("aBc"),Utf8("(b|d)"),Utf8("Ab\1a"),Utf8("i")) |
+-------------------------------------------------------------------+
| aAbBac                                                            |
+-------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/regexp.rs)
"#,
    standard_argument(name = "str", prefix = "String"),
    argument(
        name = "regexp",
        description = "Regular expression to match against.
  Can be a constant, column, or function."
    ),
    argument(
        name = "replacement",
        description = "Replacement string expression to operate on. Can be a constant, column, or function, and any combination of operators."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. Refer to the flags reference above for supported flags."#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplaceFunc {
    signature: Signature,
}
impl Default for RegexpReplaceFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpReplaceFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for RegexpReplaceFunc {
    fn name(&self) -> &str {
        "regexp_replace"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        transform_leaf_type_preserving_encoding(&arg_types[0], &regexp_replace_leaf_type)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let input = &args.arg_fields[0];
        let others_scalar = args.scalar_arguments.iter().skip(1).all(Option::is_some);
        let output_type = match input.data_type() {
            DataType::Dictionary(_, value_type) if !others_scalar => {
                regexp_replace_leaf_type(value_type.as_ref())?
            }
            other => self.return_type(std::slice::from_ref(other))?,
        };
        Ok(Arc::new(Field::new(self.name(), output_type, true)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if !(3..=4).contains(&arg_types.len()) {
            return plan_err!(
                "regexp_replace expects 3 or 4 arguments, got {}",
                arg_types.len()
            );
        }
        let leaf = match &arg_types[0] {
            DataType::Dictionary(_, v) => v.as_ref(),
            other => other,
        };
        let is_string_leaf = matches!(
            leaf,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
        );
        let target = if is_string_leaf {
            regexp_replace_leaf_type(leaf)?
        } else {
            DataType::Utf8View
        };
        let first = match &arg_types[0] {
            DataType::Dictionary(k, _) if is_string_leaf => {
                DataType::Dictionary(k.clone(), Box::new(target.clone()))
            }
            _ => target.clone(),
        };
        let mut out = Vec::with_capacity(arg_types.len());
        out.push(first);
        for _ in 1..arg_types.len() {
            out.push(target.clone());
        }
        Ok(out)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let preserve_dictionary =
            matches!(args.return_field.data_type(), DataType::Dictionary(_, _));
        let mut args = args.args;

        let scalar_dict_key = if let Some(ColumnarValue::Scalar(
            ScalarValue::Dictionary(key_type, value),
        )) = args.first()
        {
            let key = key_type.clone();
            args[0] = ColumnarValue::Scalar(value.as_ref().clone());
            preserve_dictionary.then_some(key)
        } else {
            None
        };

        if let ColumnarValue::Array(array) = &args[0]
            && let DataType::Dictionary(_, value_type) = array.data_type().clone()
        {
            if preserve_dictionary {
                let compacted;
                let mut dict = array.as_any_dictionary();
                if dict.values().len() > dict.keys().len() {
                    // Filtered batches and shared Parquet dictionaries can have more
                    // values than rows, so drop unreferenced values first.
                    compacted = garbage_collect_any_dictionary(dict)?;
                    dict = compacted.as_any_dictionary();
                }
                let mut inner: Vec<ColumnarValue> = Vec::with_capacity(args.len());
                inner.push(ColumnarValue::Array(Arc::clone(dict.values())));
                inner.extend_from_slice(&args[1..]);
                let values_out = regexp_replace_func(&inner)?;
                return Ok(ColumnarValue::Array(dict.with_values(values_out)));
            }
            args[0] = ColumnarValue::Array(arrow::compute::cast(array, &value_type)?);
        }

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let result = regexp_replace_func(&args)?;
        let out = if is_scalar {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&result, 0)?)
        } else {
            ColumnarValue::Array(result)
        };

        if let (Some(key_type), ColumnarValue::Scalar(scalar)) = (scalar_dict_key, &out) {
            return Ok(ColumnarValue::Scalar(ScalarValue::Dictionary(
                key_type,
                Box::new(scalar.clone()),
            )));
        }
        Ok(out)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn regexp_replace_leaf_type(dt: &DataType) -> Result<DataType> {
    use DataType::*;
    Ok(match dt {
        LargeUtf8 | LargeBinary => LargeUtf8,
        Utf8 | Binary => Utf8,
        Utf8View | BinaryView => Utf8View,
        Null => Null,
        other => {
            return plan_err!(
                "the regexp_replace can only accept strings but got {other:?}"
            );
        }
    })
}

fn regexp_replace_func(args: &[ColumnarValue]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => specialize_regexp_replace::<i32>(args),
        DataType::LargeUtf8 => specialize_regexp_replace::<i64>(args),
        DataType::Utf8View => specialize_regexp_replace::<i32>(args),
        other => {
            internal_err!("Unsupported data type {other:?} for function regexp_replace")
        }
    }
}

/// replace POSIX capture groups (like \1 or \\1) with Rust Regex group (like ${1})
/// used by regexp_replace
/// Handles both single backslash (\1) and double backslash (\\1) which can occur
/// when SQL strings with escaped backslashes are passed through
///
/// Note: \0 is converted to ${0}, which in Rust's regex replacement syntax
/// substitutes the entire match. This is consistent with POSIX behavior where
/// \0 (or &) refers to the entire matched string.
fn regex_replace_posix_groups(replacement: &str) -> String {
    static CAPTURE_GROUPS_RE_LOCK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\{1,2}(\d+)").unwrap());
    CAPTURE_GROUPS_RE_LOCK
        .replace_all(replacement, "$${$1}")
        .into_owned()
}

/// Atom in the anchored ASCII prefix of a [`PrefixDelimExtractor`].
enum PrefixAtom {
    /// Required literal ASCII bytes.
    Literal(Vec<u8>),
    /// Optional non-empty literal ASCII bytes (`c?` or `(?:literal)?`).
    Optional(Vec<u8>),
}

/// Compact, copyable descriptor indexing into [`PrefixDelimExtractor::prefix_bytes`].
#[derive(Clone, Copy, Debug)]
struct FlatPrefixAtom {
    start: u16,
    len: u16,
    optional: bool,
}

/// Set of 1 to 3 ASCII delimiter bytes scanned with SIMD `memchr`/`memchr2`/`memchr3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DelimSet {
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
}

impl DelimSet {
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > 3 {
            return None;
        }
        if !bytes.iter().all(|&b| is_plain_char_class_literal(b)) {
            return None;
        }
        match bytes {
            [a] => Some(Self::One(*a)),
            [a, b] if a != b => Some(Self::Two(*a, *b)),
            [a, b, c] if a != b && a != c && b != c => Some(Self::Three(*a, *b, *c)),
            _ => None,
        }
    }

    #[inline]
    fn contains(self, byte: u8) -> bool {
        match self {
            Self::One(a) => byte == a,
            Self::Two(a, b) => byte == a || byte == b,
            Self::Three(a, b, c) => byte == a || byte == b || byte == c,
        }
    }

    #[inline]
    fn find(self, haystack: &[u8]) -> Option<usize> {
        match self {
            Self::One(a) => memchr(a, haystack),
            Self::Two(a, b) => memchr2(a, b, haystack),
            Self::Three(a, b, c) => memchr3(a, b, c, haystack),
        }
    }

    fn same_set(self, other: Self) -> bool {
        let len = |s: Self| match s {
            Self::One(_) => 1,
            Self::Two(_, _) => 2,
            Self::Three(_, _, _) => 3,
        };
        if len(self) != len(other) {
            return false;
        }
        match self {
            Self::One(a) => other.contains(a),
            Self::Two(a, b) => other.contains(a) && other.contains(b),
            Self::Three(a, b, c) => {
                other.contains(a) && other.contains(b) && other.contains(c)
            }
        }
    }
}

/// Trailing anchor/suffix shape after `([^<delims>]+)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuffixMode {
    /// Required delimiter followed by `.*$` (e.g. `([^/]+)/.*$`).
    RequiredDelimDotStar,
    /// Optional delimiter followed by `.*$` (e.g. `([^/]+)(?:/.*)?$` or
    /// `([^/?#]+)(?:[/?#].*)?$`).
    OptionalDelimDotStar,
    /// Directly anchored to end of string `$` (e.g. `^prefix([^/]+)$`).
    EndOfString,
}

/// Fast direct extractor for anchored single-capture `regexp_replace` patterns.
///
/// Supports patterns of the form:
/// - `^<ascii-prefix>([^<d>]+)<d>.*$`
/// - `^<ascii-prefix>([^<delims>]+)(?:[<delims>].*)?$` or `(?:<d>.*)?$`
/// - `^<ascii-prefix>([^<delims>]+)$`
///
/// where `<ascii-prefix>` consists of required and/or non-overlapping optional
/// ASCII literals, `<delims>` is a set of 1 to 3 plain ASCII delimiter bytes,
/// the replacement substitutes capture group 1 (`\1`, `\\1`, or `${1}`), and
/// no regex flags are set (matching `regexp_replace` with `limit == 1`, such as
/// ClickBench Q28's URL domain extractor `^https?://(?:www\.)?([^/]+)/.*$`).
///
/// Replaces NFA/DFA execution with literal prefix matching and SIMD `memchr`
/// while preserving 100% exact Rust `regex` semantics, including greedy
/// backtracking of a trailing optional prefix and newline rejection in `.*$`.
#[derive(Clone, Debug)]
pub struct PrefixDelimExtractor {
    prefix_bytes: Vec<u8>,
    atoms: Vec<FlatPrefixAtom>,
    delims: DelimSet,
    suffix: SuffixMode,
    /// Minimum input byte length required for a match.
    min_input_len: usize,
    /// Bitmask over `ByteView::prefix` (`u32`) for the leading required literal
    /// (up to 4 bytes). Zero when the first atom is optional.
    first_prefix_mask: u32,
    /// Expected masked `ByteView::prefix` value for the leading required literal.
    first_prefix_expected: u32,
}

impl PrefixDelimExtractor {
    /// Attempts to compile a `regexp_replace(s, pattern, replacement[, flags])`
    /// specification into a [`PrefixDelimExtractor`].
    ///
    /// Accepts POSIX-style (`\1`, `\\1`) as well as Rust-style (`${1}`) single
    /// capture-group replacements, matching [`RegexpReplaceFunc`] semantics.
    ///
    /// Returns `None` if `flags` is non-empty (e.g. `"g"`, `"i"`, `"m"`, `"s"`),
    /// if `replacement` does not expand to capture group 1, or if `pattern`
    /// contains any construct outside the verified exact-equivalence subset.
    pub fn try_compile(
        pattern: &str,
        replacement: &str,
        flags: Option<&str>,
    ) -> Option<Self> {
        if flags.is_some_and(|f| !f.is_empty()) {
            return None;
        }
        let normalized_replacement = regex_replace_posix_groups(replacement);
        Self::try_new(pattern, &normalized_replacement)
    }

    /// Attempts to compile `(pattern, replacement)` (with `replacement` already
    /// normalized via [`regex_replace_posix_groups`]) into a
    /// [`PrefixDelimExtractor`]; returns `None` if the pattern contains any
    /// construct outside the verified exact-equivalence subset.
    fn try_new(pattern: &str, replacement: &str) -> Option<Self> {
        if replacement != "${1}" || !pattern.starts_with('^') || !pattern.ends_with('$') {
            return None;
        }
        let body = &pattern.as_bytes()[1..pattern.len() - 1];

        // Locate the single negated-character-class capture `([^<delims>]+)`.
        let cap_open = body.windows(3).position(|w| w == b"([^")?;
        let class_start = cap_open + 3;
        let rel_close = body[class_start..]
            .windows(3)
            .position(|w| w == b"]+)");
        let cap_close = class_start + rel_close?;
        let delims = DelimSet::from_bytes(&body[class_start..cap_close])?;

        let prefix_bytes_raw = &body[..cap_open];
        let suffix_bytes = &body[cap_close + 3..];

        let suffix = match suffix_bytes {
            [] => SuffixMode::EndOfString,
            [d, b'.', b'*']
                if is_plain_ascii_literal(*d) && delims == DelimSet::One(*d) =>
            {
                SuffixMode::RequiredDelimDotStar
            }
            [b'\\', esc, b'.', b'*']
                if parse_escaped_literal(*esc)
                    .is_some_and(|d| delims == DelimSet::One(d)) =>
            {
                SuffixMode::RequiredDelimDotStar
            }
            [b'(', b'?', b':', d, b'.', b'*', b')', b'?']
                if is_plain_ascii_literal(*d) && delims == DelimSet::One(*d) =>
            {
                SuffixMode::OptionalDelimDotStar
            }
            [b'(', b'?', b':', b'\\', esc, b'.', b'*', b')', b'?']
                if parse_escaped_literal(*esc)
                    .is_some_and(|d| delims == DelimSet::One(d)) =>
            {
                SuffixMode::OptionalDelimDotStar
            }
            bytes
                if bytes.starts_with(b"(?:[")
                    && bytes.ends_with(b"].*)?")
                    && bytes.len() > 9 =>
            {
                let suffix_class = &bytes[4..bytes.len() - 5];
                let suffix_delims = DelimSet::from_bytes(suffix_class)?;
                if !delims.same_set(suffix_delims) {
                    return None;
                }
                SuffixMode::OptionalDelimDotStar
            }
            _ => return None,
        };

        let parsed_atoms = parse_prefix_atoms(prefix_bytes_raw)?;

        // Verify deterministic non-overlapping transitions and exact 1-step
        // backtracking for an optional trailing atom before `([^<delims>]+)`.
        for i in 0..parsed_atoms.len() {
            if let PrefixAtom::Optional(opt) = &parsed_atoms[i] {
                if opt.is_empty() {
                    return None;
                }
                if i + 1 < parsed_atoms.len() {
                    match &parsed_atoms[i + 1] {
                        PrefixAtom::Literal(next_lit) => {
                            if next_lit.is_empty() || opt[0] == next_lit[0] {
                                return None;
                            }
                        }
                        PrefixAtom::Optional(_) => return None,
                    }
                } else if opt.iter().any(|&b| delims.contains(b)) {
                    return None;
                }
            }
        }

        // Flatten prefix atoms into a single contiguous byte buffer for
        // cache-friendly scanning and precompute the 4-byte `ByteView.prefix`
        // fast-reject filter.
        let mut prefix_bytes = Vec::new();
        let mut atoms = Vec::with_capacity(parsed_atoms.len());
        let mut min_prefix_len = 0usize;
        for atom in &parsed_atoms {
            let (slice, optional) = match atom {
                PrefixAtom::Literal(lit) => {
                    min_prefix_len += lit.len();
                    (lit.as_slice(), false)
                }
                PrefixAtom::Optional(opt) => (opt.as_slice(), true),
            };
            let start = u16::try_from(prefix_bytes.len()).ok()?;
            let len = u16::try_from(slice.len()).ok()?;
            prefix_bytes.extend_from_slice(slice);
            atoms.push(FlatPrefixAtom {
                start,
                len,
                optional,
            });
        }

        let min_input_len = min_prefix_len
            + 1
            + usize::from(suffix == SuffixMode::RequiredDelimDotStar);

        let (first_prefix_mask, first_prefix_expected) = match parsed_atoms.first() {
            Some(PrefixAtom::Literal(lit)) if !lit.is_empty() => {
                let n = lit.len().min(4);
                let mut expected = [0u8; 4];
                expected[..n].copy_from_slice(&lit[..n]);
                let mask = if n == 4 {
                    u32::MAX
                } else {
                    (1u32 << (n * 8)) - 1
                };
                (mask, u32::from_le_bytes(expected))
            }
            _ => (0, 0),
        };

        Some(Self {
            prefix_bytes,
            atoms,
            delims,
            suffix,
            min_input_len,
            first_prefix_mask,
            first_prefix_expected,
        })
    }

    /// Returns `true` if an Arrow `StringView` entry is guaranteed not to match
    /// based solely on its inline length and 4-byte prefix, avoiding any
    /// `data_buffers` dereference.
    #[inline]
    fn fast_reject_view(&self, in_view: u128) -> bool {
        let bv = ByteView::from(in_view);
        (bv.length as usize) < self.min_input_len
            || (bv.prefix & self.first_prefix_mask) != self.first_prefix_expected
    }

    /// Returns `Some((cap_start, cap_end))` byte offsets for capture group 1
    /// when the full anchored pattern matches `bytes`, or `None` when `bytes`
    /// does not match (meaning `regexp_replace` leaves the input unchanged).
    ///
    /// Because every prefix atom and delimiter byte is ASCII (`< 0x80`),
    /// `cap_start` and `cap_end` are guaranteed to lie on valid UTF-8 character
    /// boundaries with `0 <= cap_start <= cap_end <= bytes.len()` whenever
    /// `bytes` is valid UTF-8.
    #[inline]
    pub fn extract_range(&self, bytes: &[u8]) -> Option<(usize, usize)> {
        let mut pos = 0usize;
        let mut last_opt_start: Option<usize> = None;

        for (idx, atom) in self.atoms.iter().enumerate() {
            let start = atom.start as usize;
            let lit = &self.prefix_bytes[start..start + atom.len as usize];
            if !atom.optional {
                if !bytes[pos..].starts_with(lit) {
                    return None;
                }
                pos += lit.len();
            } else if bytes[pos..].starts_with(lit) {
                if idx + 1 == self.atoms.len() {
                    last_opt_start = Some(pos);
                }
                pos += lit.len();
            }
        }

        match self.delims.find(&bytes[pos..]) {
            Some(rel_delim) => {
                if self.suffix == SuffixMode::EndOfString {
                    return None;
                }
                let (cap_start, delim_pos) = if rel_delim == 0 {
                    (last_opt_start?, pos)
                } else {
                    (pos, pos + rel_delim)
                };

                if memchr(b'\n', &bytes[delim_pos + 1..]).is_some() {
                    return None;
                }

                Some((cap_start, delim_pos))
            }
            None => match self.suffix {
                SuffixMode::RequiredDelimDotStar => None,
                SuffixMode::OptionalDelimDotStar | SuffixMode::EndOfString => {
                    if pos == bytes.len() {
                        last_opt_start.map(|opt_start| (opt_start, pos))
                    } else {
                        Some((pos, bytes.len()))
                    }
                }
            },
        }
    }

    /// Extracts capture group 1 as a sub-slice of `s`, or returns `s`
    /// unchanged when the full anchored pattern does not match.
    ///
    /// This matches exact `regexp_replace(s, pattern, replacement)` semantics
    /// with zero allocations.
    #[inline]
    pub fn extract_str<'a>(&self, s: &'a str) -> &'a str {
        match self.extract_range(s.as_bytes()) {
            Some((start, end)) => &s[start..end],
            None => s,
        }
    }
}

/// Returns `true` if `b` is a plain ASCII literal inside a `[...]` character
/// class (excluding range/escape/bracket/newline characters).
#[inline]
fn is_plain_char_class_literal(b: u8) -> bool {
    b.is_ascii()
        && !matches!(b, b'\\' | b'[' | b']' | b'-' | b'^' | b'\n')
}

/// Returns `true` if `b` is an ASCII byte with no special meaning in regex syntax.
#[inline]
fn is_plain_ascii_literal(b: u8) -> bool {
    b.is_ascii()
        && !matches!(
            b,
            b'\\'
                | b'.'
                | b'+'
                | b'*'
                | b'?'
                | b'('
                | b')'
                | b'|'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'^'
                | b'$'
        )
}

/// Parses an escaped literal byte after `\` if it represents a literal ASCII
/// punctuation/metacharacter (never character classes like `\d`, `\w`, `\s`).
#[inline]
fn parse_escaped_literal(b: u8) -> Option<u8> {
    if b.is_ascii_punctuation() {
        Some(b)
    } else {
        None
    }
}

/// Parses an anchored ASCII prefix containing literals, `c?`, and `(?:lit)?`.
fn parse_prefix_atoms(bytes: &[u8]) -> Option<Vec<PrefixAtom>> {
    let mut atoms: Vec<PrefixAtom> = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i..].starts_with(b"(?:") {
            i += 3;
            let mut lit = Vec::new();
            while i < bytes.len() && bytes[i] != b')' {
                if bytes[i] == b'\\' {
                    i += 1;
                    let esc = *bytes.get(i)?;
                    lit.push(parse_escaped_literal(esc)?);
                    i += 1;
                } else if is_plain_ascii_literal(bytes[i]) {
                    lit.push(bytes[i]);
                    i += 1;
                } else {
                    return None;
                }
            }
            if i >= bytes.len() || bytes[i] != b')' || lit.is_empty() {
                return None;
            }
            i += 1;
            if bytes.get(i) != Some(&b'?') {
                return None;
            }
            i += 1;
            atoms.push(PrefixAtom::Optional(lit));
        } else {
            let ch = if bytes[i] == b'\\' {
                i += 1;
                let esc = *bytes.get(i)?;
                i += 1;
                parse_escaped_literal(esc)?
            } else if is_plain_ascii_literal(bytes[i]) {
                let b = bytes[i];
                i += 1;
                b
            } else {
                return None;
            };

            if bytes.get(i) == Some(&b'?') {
                i += 1;
                atoms.push(PrefixAtom::Optional(vec![ch]));
            } else if let Some(PrefixAtom::Literal(lit)) = atoms.last_mut() {
                lit.push(ch);
            } else {
                atoms.push(PrefixAtom::Literal(vec![ch]));
            }
        }
    }

    Some(atoms)
}

struct ShortRegex {
    /// Shortened anchored regex used to extract capture group 1 directly.
    /// See [`try_build_short_extract_regex`] for details.
    short_re: Regex,
    /// Reusable capture locations for `short_re` to avoid per-row allocation.
    locs: CaptureLocations,
}

/// Parses a replacement template of the exact form `${N}` (produced by
/// [`regex_replace_posix_groups`] for `\0`, `\1`, `\2`, etc.) and returns
/// capture group index `N`.
fn parse_single_capture_group(replacement: &str) -> Option<usize> {
    let inner = replacement.strip_prefix("${")?.strip_suffix('}')?;
    if inner.is_empty() || !inner.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    inner.parse::<usize>().ok()
}

/// Reusable capture-location state for single-capture-group (`${N}`)
/// replacements when `limit == 1`.
struct SingleCaptureGroup {
    group_idx: usize,
    locs: CaptureLocations,
}

/// Holds the normal compiled regex together with optional fast paths used for
/// anchored prefix-delimiter extraction, `regexp_replace(str, '^...(capture)...*$', '\1')`,
/// and general single-capture-group (`\1`, `\2`, ...) zero-copy slicing, plus a
/// reusable output scratch buffer to avoid per-row `String` allocations.
struct OptimizedRegex {
    /// Full regex used for the normal replacement path and as a correctness
    /// fallback. `None` when `prefix_delim` handles the pattern directly so
    /// per-batch regex compilation is skipped completely.
    re: Option<Regex>,
    /// Direct literal-prefix + `memchr` extractor when applicable.
    prefix_delim: Option<PrefixDelimExtractor>,
    /// Precomputed state for the direct-extraction regex fast path, when applicable.
    short_re: Option<ShortRegex>,
    /// Reusable capture locations for general `${N}` single-capture-group
    /// replacements (`limit == 1`).
    single_capture: Option<SingleCaptureGroup>,
    /// Reusable output buffer for general replacements across rows in a batch.
    scratch: String,
    /// Whether the replacement template contains `$` (capture expansion).
    has_dollar: bool,
}

impl OptimizedRegex {
    /// Builds any reusable state needed by the extraction fast paths and buffer reuse.
    fn try_new(limit: usize, pattern: &str, replacement: &str) -> Result<Self> {
        if limit == 1
            && let Some(extractor) = PrefixDelimExtractor::try_new(pattern, replacement)
        {
            return Ok(Self {
                re: None,
                prefix_delim: Some(extractor),
                short_re: None,
                single_capture: None,
                scratch: String::new(),
                has_dollar: true,
            });
        }

        let re = compile_regex("regexp_replace", pattern, None)?;

        let short_re = if limit == 1 {
            try_build_short_extract_regex(pattern, replacement).map(|short_re| {
                let locs = short_re.capture_locations();
                ShortRegex { short_re, locs }
            })
        } else {
            None
        };

        let single_capture = if limit == 1 && short_re.is_none() {
            parse_single_capture_group(replacement)
                .filter(|&idx| idx < re.captures_len())
                .map(|group_idx| SingleCaptureGroup {
                    group_idx,
                    locs: re.capture_locations(),
                })
        } else {
            None
        };

        Ok(Self {
            re: Some(re),
            prefix_delim: None,
            short_re,
            single_capture,
            scratch: String::new(),
            has_dollar: replacement.contains('$'),
        })
    }

    /// Replaces into `self.scratch` without per-row `String` allocation,
    /// returning a borrowed slice of either `val` (if unmatched) or `self.scratch`.
    fn replacen_buffered<'a>(
        &'a mut self,
        val: &'a str,
        limit: usize,
        replacement: &str,
    ) -> &'a str {
        let re = self
            .re
            .as_ref()
            .expect("re is always present when prefix_delim is None");
        if !self.has_dollar {
            // No capture expansion needed: DFA `find`/`find_iter` + direct copy.
            if limit == 1 {
                let Some(m) = re.find(val) else {
                    return val;
                };
                if replacement.is_empty() {
                    if m.start() == 0 {
                        return &val[m.end()..];
                    }
                    if m.end() == val.len() {
                        return &val[..m.start()];
                    }
                }
                self.scratch.clear();
                self.scratch.push_str(&val[..m.start()]);
                self.scratch.push_str(replacement);
                self.scratch.push_str(&val[m.end()..]);
                return &self.scratch;
            }
            let mut it = re.find_iter(val).peekable();
            if it.peek().is_none() {
                return val;
            }
            self.scratch.clear();
            let mut last = 0;
            for (count, m) in it.enumerate() {
                if limit > 0 && count >= limit {
                    break;
                }
                self.scratch.push_str(&val[last..m.start()]);
                self.scratch.push_str(replacement);
                last = m.end();
            }
            self.scratch.push_str(&val[last..]);
            return &self.scratch;
        }

        // Capture expansion needed: reuse `self.scratch` across rows.
        if limit == 1 {
            let Some(caps) = re.captures(val) else {
                return val;
            };
            let m = caps.get(0).unwrap();
            self.scratch.clear();
            self.scratch.push_str(&val[..m.start()]);
            caps.expand(replacement, &mut self.scratch);
            self.scratch.push_str(&val[m.end()..]);
            return &self.scratch;
        }

        let mut it = re.captures_iter(val).peekable();
        if it.peek().is_none() {
            return val;
        }
        self.scratch.clear();
        let mut last = 0;
        for (count, caps) in it.enumerate() {
            if limit > 0 && count >= limit {
                break;
            }
            let m = caps.get(0).unwrap();
            self.scratch.push_str(&val[last..m.start()]);
            caps.expand(replacement, &mut self.scratch);
            last = m.end();
        }
        self.scratch.push_str(&val[last..]);
        &self.scratch
    }

    /// Applies the direct-extraction fast path when it preserves the result of
    /// `Regex::replacen`; otherwise falls back to the buffer-reusing replacement path.
    fn replacen<'a>(
        &'a mut self,
        val: &'a str,
        limit: usize,
        replacement: &str,
    ) -> &'a str {
        if let Some(extractor) = self.prefix_delim.as_ref() {
            return extractor.extract_str(val);
        }

        if let Some(ShortRegex { short_re, locs }) = self.short_re.as_mut() {
            // If the shortened regex does not match, the original anchored regex would
            // also leave the input unchanged.
            if short_re.captures_read(locs, val).is_none() {
                return val;
            }

            // `captures_read` succeeded, so the overall shortened match is present.
            let match_end = locs.get(0).unwrap().1;
            if memchr(b'\n', &val.as_bytes()[match_end..]).is_none() {
                // The fast path only applies to `${1}` replacements, so the result is
                // either capture group 1 or the empty string if that group did not match.
                return if let Some((start, end)) = locs.get(1) {
                    &val[start..end]
                } else {
                    ""
                };
            }
        }

        if let Some(SingleCaptureGroup { group_idx, locs }) =
            self.single_capture.as_mut()
        {
            let re = self
                .re
                .as_ref()
                .expect("re is always present when prefix_delim is None");
            if re.captures_read(locs, val).is_none() {
                return val;
            }
            let (m_start, m_end) = locs.get(0).unwrap();
            let cap_slice = locs.get(*group_idx).map_or("", |(s, e)| &val[s..e]);
            if m_start == 0 && m_end == val.len() {
                // Full-string match replaced by a single capture group: return
                // the sub-slice directly so `StringViewArray` can slice zero-copy.
                return cap_slice;
            }
            self.scratch.clear();
            self.scratch.push_str(&val[..m_start]);
            self.scratch.push_str(cap_slice);
            self.scratch.push_str(&val[m_end..]);
            return &self.scratch;
        }

        self.replacen_buffered(val, limit, replacement)
    }
}

/// For anchored patterns like `^...(capture)....*$` where the replacement
/// is `\1`, build a shorter regex (stripping trailing `.*$`) and use
/// `captures_read` with `CaptureLocations` for direct extraction — no
/// `expand()`, no `String` allocation.
/// This pattern appears in ClickBench Q28: which uses a regexp like
/// `^https?://(?:www\.)?([^/]+)/.*$`
fn try_build_short_extract_regex(pattern: &str, replacement: &str) -> Option<Regex> {
    if replacement != "${1}" || !pattern.starts_with('^') || !pattern.ends_with(".*$") {
        return None;
    }
    let short = &pattern[..pattern.len() - 3];
    let re = Regex::new(short).ok()?;
    if re.captures_len() != 2 {
        return None;
    }
    Some(re)
}

/// Replaces substring(s) matching a PCRE-like regular expression.
///
/// The full list of supported features and syntax can be found at
/// <https://docs.rs/regex/latest/regex/#syntax>
///
/// Supported flags with the addition of 'g' can be found at
/// <https://docs.rs/regex/latest/regex/#grouping-and-flags>
///
/// # Examples
///
/// ```ignore
/// # use datafusion::prelude::*;
/// # use datafusion::error::Result;
/// # #[tokio::main]
/// # async fn main() -> Result<()> {
/// let ctx = SessionContext::new();
/// let df = ctx.read_csv("tests/data/regex.csv", CsvReadOptions::new()).await?;
///
/// // use the regexp_replace function to replace substring(s) without flags
/// let df = df.with_column(
///     "a",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement")])
/// )?;
/// // use the regexp_replace function to replace substring(s) with flags
/// let df = df.with_column(
///     "b",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement"), col("flags")]),
/// )?;
///
/// // literals can be used as well
/// let df = df.with_column(
///     "c",
///     regexp_replace(vec![lit("foobarbequebaz"), lit("(bar)(beque)"), lit(r"\2")]),
/// )?;
///
/// df.show().await?;
///
/// # Ok(())
/// # }
/// ```
pub fn regexp_replace<'a, T: OffsetSizeTrait, U>(
    string_array: U,
    pattern_array: U,
    replacement_array: U,
    flags_array: Option<U>,
) -> Result<ArrayRef>
where
    U: ArrayAccessor<Item = &'a str>,
{
    // Default implementation for regexp_replace, assumes all args are arrays
    // and args is a sequence of 3 or 4 elements.

    // creating Regex is expensive so create hashmap for memoization
    let mut patterns: HashMap<String, Regex> = HashMap::new();

    let datatype = string_array.data_type().to_owned();

    let string_array_iter = ArrayIter::new(string_array);
    let pattern_array_iter = ArrayIter::new(pattern_array);
    let replacement_array_iter = ArrayIter::new(replacement_array);

    match flags_array {
        None => {
            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .map(|((string, pattern), replacement)| {
                    match (string, pattern, replacement) {
                        (Some(string), Some(pattern), Some(replacement)) => {
                            let replacement = regex_replace_posix_groups(replacement);
                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => {
                                    match compile_regex("regexp_replace", pattern, None) {
                                        Ok(re) => {
                                            patterns.insert(pattern.to_string(), re);
                                            Ok(patterns.get(pattern).unwrap())
                                        }
                                        Err(err) => Err(err),
                                    }
                                }
                            };

                            Some(re.map(|re| re.replace(string, replacement.as_str())))
                                .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
        Some(flags_array) => {
            let flags_array_iter = ArrayIter::new(flags_array);
            // Reused across rows to build the pattern cache key
            let mut pattern_buf = String::new();

            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .zip(flags_array_iter)
                .map(|(((string, pattern), replacement), flags)| {
                    match (string, pattern, replacement, flags) {
                        (Some(string), Some(pattern), Some(replacement), Some(flags)) => {
                            let replacement = regex_replace_posix_groups(replacement);

                            // format flags into rust pattern
                            let replace_all = flags.contains('g');
                            let flags = flags.replace('g', "");
                            pattern_buf.clear();
                            if !flags.is_empty() {
                                pattern_buf.push_str("(?");
                                pattern_buf.push_str(&flags);
                                pattern_buf.push(')');
                            }
                            pattern_buf.push_str(pattern);
                            let pattern = pattern_buf.as_str();

                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => {
                                    match compile_regex("regexp_replace", pattern, None) {
                                        Ok(re) => {
                                            patterns.insert(pattern.to_string(), re);
                                            Ok(patterns.get(pattern).unwrap())
                                        }
                                        Err(err) => Err(err),
                                    }
                                }
                            };

                            Some(re.map(|re| {
                                if replace_all {
                                    re.replace_all(string, replacement.as_str())
                                } else {
                                    re.replace(string, replacement.as_str())
                                }
                            }))
                            .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}

/// Get the first argument from the given string array.
///
/// Note: If the array is empty or the first argument is null,
/// then aborts early.
macro_rules! fetch_string_arg {
    ($ARG:expr, $NAME:expr, $ARRAY_SIZE:expr) => {{
        let string_array_type = ($ARG).data_type();
        match string_array_type {
            dt if $ARG.len() == 0 || $ARG.is_null(0) => {
                // Mimicking the existing behavior of regexp_replace, if any of the scalar arguments
                // are actually null, then the result will be an array of the same size as the first argument with all nulls.
                //
                // Also acts like an early abort mechanism when the input array is empty.
                return Ok(new_null_array(dt, $ARRAY_SIZE));
            }
            DataType::Utf8 => {
                let array = as_string_array($ARG)?;
                array.value(0)
            }
            DataType::LargeUtf8 => {
                let array = as_large_string_array($ARG)?;
                array.value(0)
            }
            DataType::Utf8View => {
                let array = as_string_view_array($ARG)?;
                array.value(0)
            }
            _ => unreachable!(
                "Invalid data type for regexp_replace: {}",
                string_array_type
            ),
        }
    }};
}
/// Special cased regex_replace implementation for the scenario where
/// the pattern, replacement and flags are static (arrays that are derived
/// from scalars). This means we can skip regex caching system and basically
/// hold a single Regex object for the replace operation. This also speeds
/// up the pre-processing time of the replacement string, since it only
/// needs to processed once.
fn regexp_replace_static_pattern_replace<T: OffsetSizeTrait>(
    args: &[ArrayRef],
) -> Result<ArrayRef> {
    let array_size = args[0].len();
    let pattern = fetch_string_arg!(&args[1], "pattern", array_size);
    let replacement = fetch_string_arg!(&args[2], "replacement", array_size);
    let flags = match args.len() {
        3 => None,
        4 => Some(fetch_string_arg!(&args[3], "flags", array_size)),
        other => {
            return exec_err!(
                "regexp_replace was called with {other} arguments. It requires at least 3 and at most 4."
            );
        }
    };

    // Embed the flag (if it exists) into the pattern. Limit will determine
    // whether this is a global match (as in replace all) or just a single
    // replace operation.
    let (pattern, limit) = match flags {
        Some(flags) => {
            let limit = !flags.contains('g') as usize;
            let flags = flags.replace('g', "");
            let pattern = if flags.is_empty() {
                pattern.to_string()
            } else {
                format!("(?{flags}){pattern}")
            };
            (pattern, limit)
        }
        None => (pattern.to_string(), 1),
    };

    // Replaces the posix groups in the replacement string
    // with rust ones.
    let replacement = regex_replace_posix_groups(replacement);

    let mut opt_re = OptimizedRegex::try_new(limit, &pattern, &replacement)?;

    let string_array_type = args[0].data_type();
    match string_array_type {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let string_array = as_generic_string_array::<T>(&args[0])?;

            // We are going to create the underlying string buffer from its parts
            // to be able to re-use the existing null buffer for sparse arrays.
            let mut vals =
                BufferBuilder::<u8>::new(offset_span_len(string_array.offsets()));
            let mut new_offsets = BufferBuilder::<T>::new(string_array.len() + 1);
            new_offsets.append(T::zero());

            string_array.iter().for_each(|val| {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str());
                    vals.append_slice(result.as_bytes());
                }
                new_offsets.append(T::from_usize(vals.len()).unwrap());
            });

            let data = ArrayDataBuilder::new(GenericStringArray::<T>::DATA_TYPE)
                .len(string_array.len())
                .nulls(string_array.nulls().cloned())
                .buffers(vec![new_offsets.finish(), vals.finish()])
                .build()?;
            let result_array = GenericStringArray::<T>::from(data);
            Ok(Arc::new(result_array) as ArrayRef)
        }
        DataType::Utf8View => {
            let string_view_array = as_string_view_array(&args[0])?;
            let result = if let Some(extractor) = opt_re.prefix_delim.as_ref() {
                regexp_replace_string_view_prefix_delim(string_view_array, extractor)?
            } else {
                regexp_replace_string_view_zero_copy(
                    string_view_array,
                    &mut opt_re,
                    limit,
                    replacement.as_str(),
                )?
            };
            Ok(Arc::new(result) as ArrayRef)
        }
        _ => unreachable!(
            "Invalid data type for regexp_replace: {}",
            string_array_type
        ),
    }
}

/// Computes `base_offset + rel_offset` in `usize` and converts back to `u32`,
/// returning `None` if the resulting buffer offset cannot be represented in an
/// Arrow [`ByteView`].
#[inline]
fn checked_slice_offset(base_offset: u32, rel_offset: usize) -> Option<u32> {
    (base_offset as usize)
        .checked_add(rel_offset)
        .and_then(|off| u32::try_from(off).ok())
}

/// Validates that an outlined Arrow [`ByteView`]'s byte length, buffer index,
/// and buffer offset all fit within `u32` before calling [`make_view`].
///
/// # Errors
///
/// Returns an execution error if `byte_len`, `buffer_index`, or `offset`
/// exceeds `u32::MAX`.
#[inline]
fn validate_outlined_view_bounds(
    byte_len: usize,
    buffer_index: usize,
    offset: usize,
) -> Result<(u32, u32)> {
    if u32::try_from(byte_len).is_err() {
        return exec_err!(
            "regexp_replace output string length {byte_len} exceeds maximum Utf8View length ({})",
            u32::MAX
        );
    }
    let Ok(buffer_index) = u32::try_from(buffer_index) else {
        return exec_err!(
            "regexp_replace output buffer index {buffer_index} exceeds maximum Utf8View buffer index ({})",
            u32::MAX
        );
    };
    let Ok(offset) = u32::try_from(offset) else {
        return exec_err!(
            "regexp_replace output buffer offset {offset} exceeds maximum Utf8View offset ({})",
            u32::MAX
        );
    };
    Ok((buffer_index, offset))
}

/// Direct-mapped cache slot index for a non-zero Arrow `StringView` `u128`.
///
/// Mixes both 64-bit halves (length + prefix and buffer_index + offset) with a
/// Fibonacci multiplier so both inline and outlined views distribute evenly.
#[inline]
fn hash_view_slot(in_view: u128, mask: usize) -> usize {
    let mixed = ((in_view as u64) ^ ((in_view >> 64) as u64))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((mixed >> 32) as usize) & mask
}

/// Drops unreferenced input buffers from `out_buffers` and remaps all outlined
/// views in `out_views` to the compacted `0..` buffer indices.
fn compact_string_view_buffers(
    out_views: &mut [u128],
    out_buffers: &mut Vec<Buffer>,
    input_buf_count: usize,
    referenced_input_buffers: &[bool],
) {
    if input_buf_count == 0 || !referenced_input_buffers.iter().any(|&used| !used) {
        return;
    }
    let total_bufs = out_buffers.len();
    let mut remap = vec![0u32; total_bufs];
    let mut compacted = Vec::with_capacity(total_bufs);
    for (old_idx, buf) in std::mem::take(out_buffers).into_iter().enumerate() {
        let keep = old_idx >= input_buf_count || referenced_input_buffers[old_idx];
        if keep {
            remap[old_idx] = compacted.len() as u32;
            compacted.push(buf);
        }
    }
    *out_buffers = compacted;
    if !out_buffers.is_empty() {
        for view in out_views.iter_mut() {
            let mut bv = ByteView::from(*view);
            if bv.length > 12 {
                bv.buffer_index = remap[bv.buffer_index as usize];
                *view = bv.into();
            }
        }
    }
}

/// Evaluates a [`PrefixDelimExtractor`] directly over a [`StringViewArray`]
/// without allocating output string buffers.
///
/// Exploits three properties of Arrow `StringViewArray` and `PrefixDelimExtractor`:
/// 1. **View deduplication**: two non-null rows with identical `u128` views
///    (common when decoded from dictionary-encoded columns such as `vortex.dict`
///    or Parquet dictionaries) always produce the exact same output `ByteView`,
///    skipping buffer dereference and extraction via a 1-entry register cache
///    plus a direct-mapped L2 cache.
/// 2. **Inline prefix rejection**: `ByteView.length` and `ByteView.prefix`
///    reject non-matching rows without dereferencing `data_buffers`.
/// 3. **Zero-copy slicing**: every match is a contiguous sub-slice of the input,
///    so outputs are either inline (`<= 12` bytes) or sub-views of `input_buffers`.
///
/// # Errors
///
/// Returns an execution error only if an input `StringView` offset overflows
/// `u32` (unreachable for valid `StringViewArray` inputs).
fn regexp_replace_string_view_prefix_delim(
    string_view_array: &StringViewArray,
    extractor: &PrefixDelimExtractor,
) -> Result<StringViewArray> {
    const MAX_CACHE_SLOTS: usize = 4096;
    const MIN_CACHE_LEN: usize = 64;

    let len = string_view_array.len();
    let input_views = string_view_array.views();
    let input_buffers = string_view_array.data_buffers();
    let input_buf_count = input_buffers.len();
    let mut out_buffers: Vec<Buffer> = input_buffers.to_vec();
    let mut out_views: Vec<u128> = Vec::with_capacity(len);
    let mut referenced_input_buffers = vec![false; input_buf_count];

    let has_nulls = string_view_array.null_count() > 0;
    let mut prev_in: u128 = 0;
    let mut prev_out: u128 = 0;

    // `0u128` represents the empty string, which `PrefixDelimExtractor` never
    // matches (min_input_len >= 1) and handles before touching the cache, so
    // `0u128` is an impossible cache key and needs no separate validity tag.
    let cache_slots = if len >= MIN_CACHE_LEN {
        len.next_power_of_two().min(MAX_CACHE_SLOTS)
    } else {
        0
    };
    let cache_mask = cache_slots.saturating_sub(1);
    let mut cache: Vec<(u128, u128)> = if cache_slots > 0 {
        vec![(0u128, 0u128); cache_slots]
    } else {
        Vec::new()
    };

    for i in 0..len {
        if has_nulls && string_view_array.is_null(i) {
            out_views.push(0);
            continue;
        }

        let in_view = input_views[i];
        if in_view == 0 {
            out_views.push(0);
            continue;
        }
        if in_view == prev_in {
            out_views.push(prev_out);
            continue;
        }

        let slot = if cache_slots > 0 {
            let s = hash_view_slot(in_view, cache_mask);
            // SAFETY: `cache_slots` is a power of two and `s <= cache_mask < cache.len()`.
            let entry = unsafe { *cache.get_unchecked(s) };
            if entry.0 == in_view {
                prev_in = in_view;
                prev_out = entry.1;
                out_views.push(entry.1);
                continue;
            }
            s
        } else {
            0
        };

        let out_view = if extractor.fast_reject_view(in_view) {
            let input_bv = ByteView::from(in_view);
            if input_bv.length > 12 {
                referenced_input_buffers[input_bv.buffer_index as usize] = true;
            }
            in_view
        } else {
            // SAFETY: `i < string_view_array.len()` and row `i` is non-null.
            let val = unsafe { string_view_array.value_unchecked(i) };
            match extractor.extract_range(val.as_bytes()) {
                None => {
                    let input_bv = ByteView::from(in_view);
                    if input_bv.length > 12 {
                        referenced_input_buffers[input_bv.buffer_index as usize] = true;
                    }
                    in_view
                }
                Some((cap_start, cap_end)) => {
                    let res_bytes = &val.as_bytes()[cap_start..cap_end];
                    if res_bytes.len() <= 12 {
                        make_view(res_bytes, 0, 0)
                    } else {
                        let input_bv = ByteView::from(in_view);
                        let new_offset = checked_slice_offset(input_bv.offset, cap_start)
                            .ok_or_else(|| {
                                datafusion_common::DataFusionError::Execution(format!(
                                    "regexp_replace output buffer offset exceeds {}",
                                    u32::MAX
                                ))
                            })?;
                        referenced_input_buffers[input_bv.buffer_index as usize] = true;
                        make_view(res_bytes, input_bv.buffer_index, new_offset)
                    }
                }
            }
        };

        if cache_slots > 0 {
            // SAFETY: `slot <= cache_mask < cache.len()`.
            unsafe {
                *cache.get_unchecked_mut(slot) = (in_view, out_view);
            }
        }
        prev_in = in_view;
        prev_out = out_view;
        out_views.push(out_view);
    }

    compact_string_view_buffers(
        &mut out_views,
        &mut out_buffers,
        input_buf_count,
        &referenced_input_buffers,
    );

    let nulls = string_view_array.nulls().cloned();
    // SAFETY: Every view is either masked by `nulls`, an inline UTF-8 view
    // (`<= 12` bytes), or a valid UTF-8 sub-slice of an input `StringViewArray`
    // buffer with a checked `u32` offset whose buffer was retained and remapped.
    Ok(unsafe {
        StringViewArray::new_unchecked(
            ScalarBuffer::from(out_views),
            out_buffers.into(),
            nulls,
        )
    })
}

/// Applies `opt_re` to a [`StringViewArray`] using zero-copy `ByteView` slicing
/// whenever a row's replacement output is a contiguous sub-slice of the input
/// string whose adjusted offset fits in `u32` (including unmodified rows,
/// prefix/suffix removals, and capture-group extractions such as URL host
/// extraction), with `u128` view deduplication for repeated views.
///
/// Any output longer than 12 bytes that is not a representable contiguous slice
/// of the input is appended to newly allocated 2 MiB output buffers. When no
/// input buffers are referenced by any output view, the input buffer prefix is
/// dropped and generated views' `buffer_index` values are rebased to `0..`.
/// Null bitmaps are preserved directly from the input array.
///
/// # Errors
///
/// Returns an execution error if an outlined replacement result's byte length,
/// output buffer index, or buffer offset exceeds `u32::MAX`.
fn regexp_replace_string_view_zero_copy(
    string_view_array: &StringViewArray,
    opt_re: &mut OptimizedRegex,
    limit: usize,
    replacement: &str,
) -> Result<StringViewArray> {
    const OUT_BLOCK_SIZE: usize = 2 * 1024 * 1024;
    const MAX_CACHE_SLOTS: usize = 4096;
    const MIN_CACHE_LEN: usize = 64;

    let len = string_view_array.len();
    let input_views = string_view_array.views();
    let input_buffers = string_view_array.data_buffers();
    let input_buf_count = input_buffers.len();
    let mut out_buffers: Vec<Buffer> = input_buffers.to_vec();
    let mut in_progress: Vec<u8> = Vec::new();
    let mut out_views: Vec<u128> = Vec::with_capacity(len);
    let mut referenced_input_buffers = vec![false; input_buf_count];

    let has_nulls = string_view_array.null_count() > 0;
    let mut empty_out: Option<u128> = None;
    let mut prev_in: u128 = 0;
    let mut prev_out: u128 = 0;

    let cache_slots = if len >= MIN_CACHE_LEN {
        len.next_power_of_two().min(MAX_CACHE_SLOTS)
    } else {
        0
    };
    let cache_mask = cache_slots.saturating_sub(1);
    let mut cache: Vec<(u128, u128)> = if cache_slots > 0 {
        vec![(0u128, 0u128); cache_slots]
    } else {
        Vec::new()
    };

    for i in 0..len {
        if has_nulls && string_view_array.is_null(i) {
            out_views.push(0);
            continue;
        }

        let in_view = input_views[i];
        if in_view == 0 {
            if let Some(cached_empty) = empty_out {
                out_views.push(cached_empty);
                continue;
            }
        } else if in_view == prev_in {
            out_views.push(prev_out);
            continue;
        }

        let slot = if in_view != 0 && cache_slots > 0 {
            let s = hash_view_slot(in_view, cache_mask);
            // SAFETY: `cache_slots` is a power of two and `s <= cache_mask < cache.len()`.
            let entry = unsafe { *cache.get_unchecked(s) };
            if entry.0 == in_view {
                prev_in = in_view;
                prev_out = entry.1;
                out_views.push(entry.1);
                continue;
            }
            s
        } else {
            0
        };

        // SAFETY: `i < string_view_array.len()` and row `i` is non-null.
        let val = unsafe { string_view_array.value_unchecked(i) };
        let result = opt_re.replacen(val, limit, replacement);
        let res_bytes = result.as_bytes();
        let res_len = res_bytes.len();

        let out_view = if res_len <= 12 {
            make_view(res_bytes, 0, 0)
        } else {
            let val_start = val.as_ptr() as usize;
            let val_end = val_start + val.len();
            let res_start = res_bytes.as_ptr() as usize;
            let res_end = res_start + res_len;

            let mut maybe_zero_copy: Option<u128> = None;
            if res_start >= val_start && res_end <= val_end {
                // `result` is a contiguous UTF-8 slice of `val`. Since `res_len > 12`,
                // `val.len() > 12`, so `in_view` is an outlined view pointing
                // into `input_buffers[input_bv.buffer_index]`.
                let input_bv = ByteView::from(in_view);
                if res_start == val_start && res_len == val.len() {
                    referenced_input_buffers[input_bv.buffer_index as usize] = true;
                    maybe_zero_copy = Some(in_view);
                } else {
                    let rel_offset = res_start - val_start;
                    if let Some(new_offset) =
                        checked_slice_offset(input_bv.offset, rel_offset)
                    {
                        referenced_input_buffers[input_bv.buffer_index as usize] = true;
                        maybe_zero_copy = Some(make_view(
                            res_bytes,
                            input_bv.buffer_index,
                            new_offset,
                        ));
                    }
                }
            }

            if let Some(view) = maybe_zero_copy {
                view
            } else {
                if !in_progress.is_empty()
                    && in_progress
                        .len()
                        .checked_add(res_len)
                        .is_none_or(|n| n > OUT_BLOCK_SIZE)
                {
                    let flushed = std::mem::replace(
                        &mut in_progress,
                        Vec::with_capacity(OUT_BLOCK_SIZE.max(res_len)),
                    );
                    out_buffers.push(Buffer::from_vec(flushed));
                }
                let (buffer_index, offset) = validate_outlined_view_bounds(
                    res_len,
                    out_buffers.len(),
                    in_progress.len(),
                )?;
                in_progress.extend_from_slice(res_bytes);
                make_view(res_bytes, buffer_index, offset)
            }
        };

        if in_view == 0 {
            empty_out = Some(out_view);
        } else {
            if cache_slots > 0 {
                // SAFETY: `slot <= cache_mask < cache.len()`.
                unsafe {
                    *cache.get_unchecked_mut(slot) = (in_view, out_view);
                }
            }
            prev_in = in_view;
            prev_out = out_view;
        }
        out_views.push(out_view);
    }

    if !in_progress.is_empty() {
        out_buffers.push(Buffer::from_vec(in_progress));
    }
    compact_string_view_buffers(
        &mut out_views,
        &mut out_buffers,
        input_buf_count,
        &referenced_input_buffers,
    );

    let nulls = string_view_array.nulls().cloned();
    // SAFETY: Every view is either masked by `nulls`, an inline UTF-8 view
    // (`<= 12` bytes), a valid UTF-8 sub-slice of an input `StringViewArray`
    // buffer with a checked `u32` offset, or a valid UTF-8 slice appended to
    // `out_buffers` with `len`, `buffer_index`, and `offset` validated to fit
    // in `u32`. Unreferenced input buffers are dropped and all remaining
    // outlined views have their `buffer_index` remapped to valid `out_buffers`
    // indices.
    Ok(unsafe {
        StringViewArray::new_unchecked(
            ScalarBuffer::from(out_views),
            out_buffers.into(),
            nulls,
        )
    })
}

/// Determine which implementation of the regexp_replace to use based
/// on the given set of arguments.
fn specialize_regexp_replace<T: OffsetSizeTrait>(
    args: &[ColumnarValue],
) -> Result<ArrayRef> {
    // This will serve as a dispatch table where we can
    // leverage it in order to determine whether the scalarity
    // of the given set of arguments fits a better specialized
    // function.
    let (is_source_scalar, is_pattern_scalar, is_replacement_scalar, is_flags_scalar) = (
        matches!(args[0], ColumnarValue::Scalar(_)),
        matches!(args[1], ColumnarValue::Scalar(_)),
        matches!(args[2], ColumnarValue::Scalar(_)),
        // The forth argument (flags) is optional; so in the event that
        // it is not available, we'll claim that it is scalar.
        matches!(args.get(3), Some(ColumnarValue::Scalar(_)) | None),
    );
    let len = args
        .iter()
        .fold(Option::<usize>::None, |acc, arg| match arg {
            ColumnarValue::Scalar(_) => acc,
            ColumnarValue::Array(a) => Some(a.len()),
        });
    let inferred_length = len.unwrap_or(1);
    match (
        is_source_scalar,
        is_pattern_scalar,
        is_replacement_scalar,
        is_flags_scalar,
    ) {
        // This represents a very hot path for the case where the there is
        // a single pattern that is being matched against and a single replacement.
        // This is extremely important to specialize on since it removes the overhead
        // of DF's in-house regex pattern cache (since there will be at most a single
        // pattern) and the pre-processing of the same replacement pattern at each
        // query.
        //
        // The flags needs to be a scalar as well since each pattern is actually
        // constructed with the flags embedded into the pattern itself. This means
        // even if the pattern itself is scalar, if the flags are an array then
        // we will create many regexes and it is best to use the implementation
        // that caches it. If there are no flags, we can simply ignore it here,
        // and let the specialized function handle it.
        (_, true, true, true) => {
            let hints = [
                Hint::Pad,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
            ];
            let args = args
                .iter()
                .zip(hints.iter().chain(std::iter::repeat(&Hint::Pad)))
                .map(|(arg, hint)| {
                    // Decide on the length to expand this scalar to depending
                    // on the given hints.
                    let expansion_len = match hint {
                        Hint::AcceptsSingular => 1,
                        Hint::Pad => inferred_length,
                    };
                    arg.to_array(expansion_len)
                })
                .collect::<Result<Vec<_>>>()?;
            regexp_replace_static_pattern_replace::<T>(&args)
        }

        // If there are no specialized implementations, we'll fall back to the
        // generic implementation.
        (_, _, _, _) => {
            let args = args
                .iter()
                .map(|arg| arg.to_array(inferred_length))
                .collect::<Result<Vec<_>>>()?;

            match (
                args[0].data_type(),
                args[1].data_type(),
                args[2].data_type(),
                args.get(3).map(|a| a.data_type()),
            ) {
                (
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    Some(DataType::Utf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i32>();
                    let pattern_array = args[1].as_string::<i32>();
                    let replacement_array = args[2].as_string::<i32>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i32>());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::Utf8View,
                    DataType::Utf8View,
                    DataType::Utf8View,
                    Some(DataType::Utf8View) | None,
                ) => {
                    let string_array = args[0].as_string_view();
                    let pattern_array = args[1].as_string_view();
                    let replacement_array = args[2].as_string_view();
                    let flags_array = args.get(3).map(|a| a.as_string_view());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    Some(DataType::LargeUtf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i64>();
                    let pattern_array = args[1].as_string::<i64>();
                    let replacement_array = args[2].as_string::<i64>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i64>());
                    regexp_replace::<i64, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use arrow::array::*;

    use super::*;

    #[test]
    fn test_regex_replace_posix_groups() {
        // Test that \1, \2, etc. are replaced with ${1}, ${2}, etc.
        assert_eq!(regex_replace_posix_groups(r"\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"\12"), "${12}");
        assert_eq!(regex_replace_posix_groups(r"X\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\1\2"), "${1}${2}");

        // Test double backslash (from SQL escaped strings like '\\1')
        assert_eq!(regex_replace_posix_groups(r"\\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"X\\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\\1\\2"), "${1}${2}");

        // Test 3 or 4 backslashes before digits to document expected behavior
        assert_eq!(regex_replace_posix_groups(r"\\\1"), r"\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\\1"), r"\\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\1\\\\2"), r"\${1}\\${2}");

        // Test that a lone backslash is NOT replaced (requires at least one digit)
        assert_eq!(regex_replace_posix_groups(r"\"), r"\");
        assert_eq!(regex_replace_posix_groups(r"foo\bar"), r"foo\bar");

        // Test that backslash followed by non-digit is preserved
        assert_eq!(regex_replace_posix_groups(r"\n"), r"\n");
        assert_eq!(regex_replace_posix_groups(r"\t"), r"\t");

        // Test \0 behavior: \0 is converted to ${0}, which in Rust's regex
        // replacement syntax substitutes the entire match. This is consistent
        // with POSIX behavior where \0 (or &) refers to the entire matched string.
        assert_eq!(regex_replace_posix_groups(r"\0"), "${0}");
        assert_eq!(
            regex_replace_posix_groups(r"prefix\0suffix"),
            "prefix${0}suffix"
        );
    }

    macro_rules! static_pattern_regexp_replace {
        ($name:ident, $T:ty, $O:ty) => {
            #[test]
            fn $name() {
                let values = vec!["abc", "acd", "abcd1234567890123", "123456789012abc"];
                let patterns = vec!["b"; 4];
                let replacement = vec!["foo"; 4];
                let expected =
                    vec!["afooc", "acd", "afoocd1234567890123", "123456789012afooc"];

                let values = <$T>::from(values);
                let patterns = <$T>::from(patterns);
                let replacements = <$T>::from(replacement);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace!(string_array, StringArray, i32);
    static_pattern_regexp_replace!(string_view_array, StringViewArray, i32);
    static_pattern_regexp_replace!(large_string_array, LargeStringArray, i64);

    macro_rules! static_pattern_regexp_replace_with_flags {
        ($name:ident, $T:ty, $O: ty) => {
            #[test]
            fn $name() {
                let values = vec![
                    "abc",
                    "aBc",
                    "acd",
                    "abcd1234567890123",
                    "aBcd1234567890123",
                    "123456789012abc",
                    "123456789012aBc",
                ];
                let expected = vec![
                    "afooc",
                    "afooc",
                    "acd",
                    "afoocd1234567890123",
                    "afoocd1234567890123",
                    "123456789012afooc",
                    "123456789012afooc",
                ];

                let values = <$T>::from(values);
                let patterns = StringArray::from(vec!["b"; 7]);
                let replacements = StringArray::from(vec!["foo"; 7]);
                let flags = StringArray::from(vec!["i"; 5]);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                    Arc::new(flags),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace_with_flags!(string_array_with_flags, StringArray, i32);
    static_pattern_regexp_replace_with_flags!(
        string_view_array_with_flags,
        StringViewArray,
        i32
    );
    static_pattern_regexp_replace_with_flags!(
        large_string_array_with_flags,
        LargeStringArray,
        i64
    );

    #[test]
    fn test_static_pattern_regexp_replace_early_abort() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec![None::<&str>; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_when_empty() {
        let values = StringArray::from(Vec::<Option<&str>>::new());
        let patterns = StringArray::from(Vec::<Option<&str>>::new());
        let replacements = StringArray::from(Vec::<Option<&str>>::new());
        let expected = StringArray::from(Vec::<Option<&str>>::new());

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_flags() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec!["a"; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let flags = StringArray::from(vec![None::<&str>; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_empty_flags() {
        // An empty flags string must behave like no flags at all, matching
        // `compile_regex` in this module, which is used by the other regexp
        // functions.
        let values = StringArray::from(vec!["abc"; 3]);
        let patterns = StringArray::from(vec!["b"; 3]);
        let replacements = StringArray::from(vec!["X"; 3]);
        // `gg` collapses to an empty flags string once `g` is stripped.
        let flags = StringArray::from(vec![Some(""), Some("g"), Some("gg")]);
        let expected = StringArray::from(vec!["aXc"; 3]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_regexp_replace_empty_flags() {
        let values = StringArray::from(vec!["abc"; 3]);
        let patterns = StringArray::from(vec!["b"; 3]);
        let replacements = StringArray::from(vec!["X"; 3]);
        let flags = StringArray::from(vec![Some(""), Some("g"), Some("gg")]);
        let expected = StringArray::from(vec!["aXc"; 3]);

        let re =
            regexp_replace::<i32, _>(&values, &patterns, &replacements, Some(&flags))
                .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_pattern_error() {
        let values = StringArray::from(vec!["abc"; 5]);
        // Deliberately using an invalid pattern to see how the single pattern
        // error is propagated on regexp_replace.
        let patterns = StringArray::from(vec!["["; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ]);
        let pattern_err = re.expect_err("broken pattern should have failed");
        assert_eq!(
            pattern_err.strip_backtrace(),
            "Execution error: Regular expression did not compile: regex parse error:\n    [\n    ^\nerror: unclosed character class"
        );
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_null_buffers() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![
            Some("foo"),
            None,
            Some("b"),
            None,
            Some("foo"),
            None,
            None,
            Some("c"),
        ]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 4);
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_sliced_null_buffer() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let values = values.slice(2, 5);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![Some("b"), None, Some("foo"), None, None]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();
        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 3);
    }

    #[test]
    fn test_utf8view_zero_copy_and_prefix_delim_extractor_parity() {
        let inputs = vec![
            Some("https://www.very-long-domain-name.example.com/path/to/page?q=1"),
            Some("http://short.io/abc"),
            Some("http://www./backtrack-domain"),
            Some("https://subdomain.example.org/"),
            Some("https://www.example.com/has\nnewline"),
            Some("http://no-trailing-slash.example.com"),
            Some("ftp://other-scheme.example.com/path"),
            Some("https://www.café-ünicode-domain.example/p"),
            Some(""),
            None,
        ];

        let view_array = StringViewArray::from(inputs.clone());
        let pattern = "^https?://(?:www\\.)?([^/]+)/.*$";
        let replacement = "\\1";

        let actual = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(view_array.clone()),
            Arc::new(StringArray::from(vec![pattern])),
            Arc::new(StringArray::from(vec![replacement])),
        ])
        .unwrap();
        let actual_view = actual.as_string_view();

        // Verify 100% exact parity against raw `regex::Regex::replacen`.
        let reference_re = Regex::new(pattern).unwrap();
        let expected_vals: Vec<Option<String>> = inputs
            .iter()
            .map(|opt| opt.map(|s| reference_re.replacen(s, 1, "${1}").into_owned()))
            .collect();
        let expected = StringViewArray::from(
            expected_vals
                .iter()
                .map(|o| o.as_deref())
                .collect::<Vec<_>>(),
        );
        assert_eq!(actual_view, &expected);

        // Verify zero-copy: output shares the exact input data buffers without
        // allocating any extra buffer!
        assert_eq!(
            actual_view.data_buffers().len(),
            view_array.data_buffers().len()
        );
        for (out_buf, in_buf) in actual_view
            .data_buffers()
            .iter()
            .zip(view_array.data_buffers().iter())
        {
            assert_eq!(out_buf.as_ptr(), in_buf.as_ptr());
        }

        // Verify sliced StringViewArray parity.
        let sliced = view_array.slice(1, 6);
        let actual_sliced = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(sliced),
            Arc::new(StringArray::from(vec![pattern])),
            Arc::new(StringArray::from(vec![replacement])),
        ])
        .unwrap();
        assert_eq!(actual_sliced.as_string_view(), &expected.slice(1, 6));
    }

    #[test]
    fn test_utf8view_prefix_suffix_strip_and_buffered_fallback() {
        let inputs = vec![
            Some("prefix_long_outlined_string_value_12345"),
            Some("prefix_short"),
            Some("unmatched_long_outlined_string_value"),
            None,
        ];
        let view_array = StringViewArray::from(inputs.clone());

        // 1. Prefix removal -> zero-copy slice into input buffer.
        let stripped = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(view_array.clone()),
            Arc::new(StringArray::from(vec!["^prefix_"])),
            Arc::new(StringArray::from(vec![""])),
        ])
        .unwrap();
        let stripped_view = stripped.as_string_view();
        assert_eq!(
            stripped_view,
            &StringViewArray::from(vec![
                Some("long_outlined_string_value_12345"),
                Some("short"),
                Some("unmatched_long_outlined_string_value"),
                None,
            ])
        );
        assert_eq!(
            stripped_view.data_buffers().len(),
            view_array.data_buffers().len()
        );

        // 2. General multi-match replacement ('g') where every outlined string is
        //    regenerated -> falls back to buffered output and drops unreferenced
        //    input buffers.
        let input_buf_ptrs: Vec<*const u8> = view_array
            .data_buffers()
            .iter()
            .map(|b| b.as_ptr())
            .collect();
        let replaced = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(view_array),
            Arc::new(StringArray::from(vec!["_"])),
            Arc::new(StringArray::from(vec!["--"])),
            Arc::new(StringArray::from(vec!["g"])),
        ])
        .unwrap();
        let replaced_view = replaced.as_string_view();
        replaced_view.to_data().validate_full().unwrap();
        assert_eq!(
            replaced_view,
            &StringViewArray::from(vec![
                Some("prefix--long--outlined--string--value--12345"),
                Some("prefix--short"),
                Some("unmatched--long--outlined--string--value"),
                None,
            ])
        );
        // No input buffers should be retained when all outlined rows were regenerated.
        assert_eq!(replaced_view.data_buffers().len(), 1);
        for out_buf in replaced_view.data_buffers().iter() {
            assert!(!input_buf_ptrs.contains(&out_buf.as_ptr()));
        }
    }

    #[test]
    fn test_utf8view_checked_slice_offset_and_view_bounds() {
        // Below, at, and above u32::MAX for zero-copy slice offset arithmetic.
        assert_eq!(checked_slice_offset(10, 5), Some(15));
        assert_eq!(checked_slice_offset(u32::MAX - 4, 4), Some(u32::MAX));
        assert_eq!(checked_slice_offset(u32::MAX - 4, 5), None);
        assert_eq!(checked_slice_offset(u32::MAX, 0), Some(u32::MAX));
        assert_eq!(checked_slice_offset(u32::MAX, 1), None);
        assert_eq!(checked_slice_offset(1, usize::MAX), None);

        // Checked outlined view bounds: valid boundary values succeed.
        assert_eq!(
            validate_outlined_view_bounds(u32::MAX as usize, u32::MAX as usize, u32::MAX as usize)
                .unwrap(),
            (u32::MAX, u32::MAX)
        );

        #[cfg(target_pointer_width = "64")]
        {
            let over = (u32::MAX as usize) + 1;
            assert!(validate_outlined_view_bounds(over, 0, 0).is_err());
            assert!(validate_outlined_view_bounds(16, over, 0).is_err());
            assert!(validate_outlined_view_bounds(16, 0, over).is_err());
        }
    }

    #[test]
    fn test_utf8view_mixed_borrowed_and_generated_across_flush_and_drop() {
        // Mix rows that stay borrowed from input buffers with rows that regenerate
        // large outputs forcing an output-buffer flush (> 2 MiB), plus UTF-8
        // outputs around the 12-byte inline boundary.
        let large_a = format!("replace_{}", "a".repeat(1_200_000));
        let large_b = format!("replace_{}", "b".repeat(1_200_000));
        let borrowed = "keep_borrowed_outlined_value_without_match";
        let boundary_utf8_inline = "café_123456"; // 12 bytes UTF-8
        let boundary_utf8_outlined = "replace_café_12345"; // > 12 bytes UTF-8

        let input = StringViewArray::from(vec![
            Some(large_a.as_str()),
            Some(borrowed),
            Some(large_b.as_str()),
            Some(boundary_utf8_inline),
            Some(boundary_utf8_outlined),
            None,
        ]);
        let input_buf_count = input.data_buffers().len();
        let borrowed_buf_idx = ByteView::from(input.views()[1]).buffer_index as usize;
        let borrowed_buf_ptr = input.data_buffers()[borrowed_buf_idx].as_ptr();

        let result = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(input),
            Arc::new(StringArray::from(vec!["^replace_"])),
            Arc::new(StringArray::from(vec!["UPDATED_"])),
        ])
        .unwrap();
        // Input array is dropped; output must remain valid and readable.
        let out_view = result.as_string_view();
        out_view.to_data().validate_full().unwrap();

        // Only the borrowed input buffer is retained while unreferenced
        // input buffers are compacted away, alongside >= 2 flushed generated buffers.
        assert!(out_view.data_buffers().len() >= 3);
        assert!(out_view.data_buffers().len() <= input_buf_count + 2);
        assert_eq!(out_view.data_buffers()[0].as_ptr(), borrowed_buf_ptr);
        assert_eq!(out_view.value(0), format!("UPDATED_{}", "a".repeat(1_200_000)));
        assert_eq!(out_view.value(1), borrowed);
        assert_eq!(out_view.value(2), format!("UPDATED_{}", "b".repeat(1_200_000)));
        assert_eq!(out_view.value(3), boundary_utf8_inline);
        assert_eq!(out_view.value(4), "UPDATED_café_12345");
        assert!(out_view.is_null(5));
    }

    #[test]
    fn test_utf8view_general_single_capture_group_zero_copy_and_compaction() {
        // Pattern without trailing `.*$` exercises `SingleCaptureGroup` (not
        // `PrefixDelimExtractor` or `ShortRegex`), including `\2`, inline <=12 B,
        // outlined >12 B zero-copy slicing, non-matching rows, NULLs, and flags.
        let mut builder = StringViewBuilder::with_capacity(6)
            .with_fixed_block_size(128);
        builder.append_value("tag:aa:long-captured-domain-name.example.org:end");
        builder.append_value("tag:bb:short:end");
        builder.append_value("no-match-outlined-string-preserved-zero-copy");
        builder.append_null();
        // Force a second input buffer whose only string shrinks to inline <= 12 B
        // so that buffer becomes unreferenced and must be compacted out.
        builder.append_value(format!("tag:cc:tiny:end_{}", "z".repeat(140)));
        builder.append_value("TAG:DD:case-insensitive-capture-value:END");
        let input = builder.finish();
        assert!(input.data_buffers().len() >= 2);
        let first_buf_ptr = input.data_buffers()[0].as_ptr();

        // Case-sensitive `\2` extraction (row 4 does not match because of `_zzz...`).
        let out = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(input.clone()),
            Arc::new(StringArray::from(vec![r"^tag:([a-z]+):([^:]+):end$"])),
            Arc::new(StringArray::from(vec![r"\2"])),
        ])
        .unwrap();
        let out_view = out.as_string_view();
        out_view.to_data().validate_full().unwrap();
        assert_eq!(out_view.value(0), "long-captured-domain-name.example.org");
        assert_eq!(out_view.value(1), "short");
        assert_eq!(
            out_view.value(2),
            "no-match-outlined-string-preserved-zero-copy"
        );
        assert!(out_view.is_null(3));
        assert_eq!(
            out_view.value(4),
            format!("tag:cc:tiny:end_{}", "z".repeat(140))
        );
        assert_eq!(out_view.value(5), "TAG:DD:case-insensitive-capture-value:END");
        // Row 0 (`> 12 B`) and row 2 were zero-copy sliced from input buffer 0.
        assert_eq!(out_view.data_buffers()[0].as_ptr(), first_buf_ptr);

        // With `'i'` flag and optional `_z+` suffix, row 4 shrinks to inline `"tiny"`
        // so its dedicated input buffer is dropped during compaction!
        let out_ci = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(input.clone()),
            Arc::new(StringArray::from(vec![
                r"^tag:([a-z]+):([^:]+):end(?:_z+)?$",
            ])),
            Arc::new(StringArray::from(vec![r"\2"])),
            Arc::new(StringArray::from(vec!["i"])),
        ])
        .unwrap();
        let out_ci_view = out_ci.as_string_view();
        out_ci_view.to_data().validate_full().unwrap();
        assert_eq!(out_ci_view.value(0), "long-captured-domain-name.example.org");
        assert_eq!(out_ci_view.value(1), "short");
        assert_eq!(
            out_ci_view.value(2),
            "no-match-outlined-string-preserved-zero-copy"
        );
        assert!(out_ci_view.is_null(3));
        assert_eq!(out_ci_view.value(4), "tiny");
        assert_eq!(out_ci_view.value(5), "case-insensitive-capture-value");
        assert!(
            out_ci_view.data_buffers().len() < input.data_buffers().len(),
            "unreferenced input buffer should be compacted away"
        );
        assert_eq!(out_ci_view.data_buffers()[0].as_ptr(), first_buf_ptr);
    }

    #[test]
    fn test_prefix_delim_extractor_extended_shapes_exact_regex_equivalence() {
        let patterns = [
            // Required single delimiter + .*$
            r"^https?://(?:www\.)?([^/]+)/.*$",
            // Optional single delimiter + .*$
            r"^https?://(?:www\.)?([^/]+)(?:/.*)?$",
            // Multi-delimiter negated class + optional suffix
            r"^https?://(?:www\.)?([^/?#]+)(?:[/?#].*)?$",
            // End-of-string anchored capture
            r"^prefix:(?:opt_)?([^/]+)$",
        ];

        let corpus = [
            "",
            "/",
            "http://",
            "https://",
            "http:///",
            "https://www.",
            "https://www./",
            "https://www./path",
            "https://www./path\nnext",
            "http://example.com",
            "https://example.com/",
            "https://www.example.com/a/b/c",
            "https://www.example.com?q=1&x=2",
            "https://www.example.com#section",
            "https://www.example.com/path?q=1#sec",
            "https://www.example.com?q=1\nnewline",
            "https://foo\nbar",
            "https://foo\nbar/baz",
            "HTTP://EXAMPLE.COM/path",
            "https://www.日本語ドメイン.example.jp/パス/🚀",
            "https://www.café.example.org?query=é",
            "prefix:",
            "prefix:opt_",
            "prefix:opt_value",
            "prefix:opt_a/b",
            "prefix:plain_value",
            "prefix:plain\nvalue",
            "prefix:plain/slash",
            "unrelated string",
        ];

        for pattern in patterns {
            let extractor = PrefixDelimExtractor::try_new(pattern, "${1}")
                .unwrap_or_else(|| panic!("expected PrefixDelimExtractor for {pattern}"));
            let re = Regex::new(pattern).unwrap();

            for &input in &corpus {
                let actual = extractor.extract_str(input);
                let expected = re.replacen(input, 1, "${1}");
                assert_eq!(
                    actual, expected.as_ref(),
                    "mismatch for pattern={pattern:?} input={input:?}"
                );
            }
        }

        // Flags (`i`, `m`, `s`) must NOT match PrefixDelimExtractor and must
        // fall back cleanly to the general regex engine with exact semantics.
        for flagged in [
            r"(?i)^https?://(?:www\.)?([^/]+)(?:/.*)?$",
            r"(?m)^https?://(?:www\.)?([^/]+)(?:/.*)?$",
            r"(?s)^https?://(?:www\.)?([^/]+)(?:/.*)?$",
        ] {
            assert!(
                PrefixDelimExtractor::try_new(flagged, "${1}").is_none(),
                "flagged pattern {flagged} must not use PrefixDelimExtractor"
            );
        }

        // Verify zero-copy StringViewArray slicing + NULL handling end-to-end.
        let mut builder = StringViewBuilder::with_capacity(5).with_fixed_block_size(256);
        builder.append_value("https://www.very-long-domain-name.example.org?query=1");
        builder.append_value("https://www.very-long-domain-name.example.org");
        builder.append_value("https://www.");
        builder.append_null();
        builder.append_value("https://www.short.io#frag");
        let input = builder.finish();
        let input_buf_ptr = input.data_buffers()[0].as_ptr();

        let out = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(input),
            Arc::new(StringArray::from(vec![
                r"^https?://(?:www\.)?([^/?#]+)(?:[/?#].*)?$",
            ])),
            Arc::new(StringArray::from(vec![r"\1"])),
        ])
        .unwrap();
        let out_view = out.as_string_view();
        out_view.to_data().validate_full().unwrap();
        assert_eq!(out_view.value(0), "very-long-domain-name.example.org");
        assert_eq!(out_view.value(1), "very-long-domain-name.example.org");
        assert_eq!(out_view.value(2), "www.");
        assert!(out_view.is_null(3));
        assert_eq!(out_view.value(4), "short.io");
        // Zero-copy: outlined results reference the exact input buffer.
        assert_eq!(out_view.data_buffers()[0].as_ptr(), input_buf_ptr);
    }

    #[test]
    fn test_prefix_delim_extractor_rejects_unescaped_suffix_metacharacters_and_malformed() {
        // Unescaped regex metacharacters in the suffix must NOT be treated as
        // literal delimiters; they must fall back to `Regex::new` and match it
        // identically on all inputs.
        let metachar_patterns = [
            r"^p([^.]+)..*$",
            r"^p([^.]+)(?:..*)?$",
            r"^p([^?]+)?.*$",
            r"^p([^+]+)+.*$",
            r"^p([^*]+)*.*$",
        ];
        let corpus = [
            "pabc",
            "pabc.def",
            "pabcXdef",
            "pa",
            "p.",
            "pabc?def",
            "pabc+def",
            "pabc*def",
            "pabc\ndef",
            "other",
        ];

        for pattern in metachar_patterns {
            assert!(
                PrefixDelimExtractor::try_new(pattern, "${1}").is_none(),
                "unescaped metacharacter suffix in {pattern:?} must not use PrefixDelimExtractor"
            );
            let re = Regex::new(pattern).unwrap();
            let input = StringViewArray::from(
                corpus.iter().copied().map(Some).collect::<Vec<_>>(),
            );
            let out = regexp_replace_static_pattern_replace::<i32>(&[
                Arc::new(input),
                Arc::new(StringArray::from(vec![pattern])),
                Arc::new(StringArray::from(vec![r"\1"])),
            ])
            .unwrap();
            let out_view = out.as_string_view();
            for (i, &val) in corpus.iter().enumerate() {
                let expected = re.replacen(val, 1, "${1}");
                assert_eq!(
                    out_view.value(i),
                    expected.as_ref(),
                    "differential mismatch for pattern={pattern:?} input={val:?}"
                );
            }
        }

        // Escaped metacharacter suffixes ARE exact literal delimiters and must
        // match `Regex::new` identically.
        for pattern in [r"^p([^.]+)\..*$", r"^p([^.]+)(?:\..*)?$"] {
            let extractor = PrefixDelimExtractor::try_new(pattern, "${1}")
                .unwrap_or_else(|| panic!("expected PrefixDelimExtractor for {pattern}"));
            let re = Regex::new(pattern).unwrap();
            for &val in &corpus {
                let expected = re.replacen(val, 1, "${1}");
                assert_eq!(
                    extractor.extract_str(val),
                    expected.as_ref(),
                    "escaped suffix mismatch for pattern={pattern:?} input={val:?}"
                );
            }
        }

        // Malformed patterns with unclosed `(` in suffix must NOT be accepted by
        // `PrefixDelimExtractor` and must return a regex compilation error just
        // like `Regex::new`.
        for malformed in [r"^p([^(]+)(.*$", r"^p([^(]+)(?:(.*)?$"] {
            assert!(Regex::new(malformed).is_err());
            assert!(
                PrefixDelimExtractor::try_new(malformed, "${1}").is_none(),
                "malformed pattern {malformed:?} must not match PrefixDelimExtractor"
            );
            assert!(
                OptimizedRegex::try_new(1, malformed, "${1}").is_err(),
                "malformed pattern {malformed:?} must return an error"
            );
        }
    }

    #[test]
    fn test_dictionary_array_lifting_parity_and_edge_cases() {
        use arrow::array::{DictionaryArray, Int32Array, LargeStringArray};
        use arrow::datatypes::Int32Type;
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::ReturnFieldArgs;

        let func = RegexpReplaceFunc::new();
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let replacement = r"\1";

        let invoke_dict = |dict: ArrayRef, pat: &str, rep: &str| -> Result<ArrayRef> {
            let arg_fields = vec![
                Arc::new(Field::new("s", dict.data_type().clone(), true)),
                Arc::new(Field::new("p", DataType::Utf8View, true)),
                Arc::new(Field::new("r", DataType::Utf8View, true)),
            ];
            let pat_scalar = ScalarValue::Utf8View(Some(pat.to_string()));
            let rep_scalar = ScalarValue::Utf8View(Some(rep.to_string()));
            let return_field = func.return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, Some(&pat_scalar), Some(&rep_scalar)],
            })?;
            let out = func.invoke_with_args(ScalarFunctionArgs {
                args: vec![
                    ColumnarValue::Array(dict),
                    ColumnarValue::Scalar(pat_scalar),
                    ColumnarValue::Scalar(rep_scalar),
                ],
                arg_fields,
                number_rows: 0,
                return_field,
                config_options: Arc::new(ConfigOptions::default()),
            })?;
            match out {
                ColumnarValue::Array(arr) => Ok(arr),
                ColumnarValue::Scalar(_) => unreachable!("expected array"),
            }
        };

        let sample_values: Vec<Option<&str>> = vec![
            Some("https://www.example.com/a/b/c"),
            Some("http://short.io/x"),
            Some("https://www.very-long-domain-name.example.org/path?q=1"),
            Some(""),
            Some("not-a-url-outlined-string-preserved"),
            None, // NULL inside dictionary values
            Some("https://www.café.example.jp/パス/🚀"),
        ];
        // Keys with repeats, NULL keys, and referencing a NULL value entry (index 5).
        let keys = Int32Array::from(vec![
            Some(0),
            Some(1),
            None,
            Some(2),
            Some(0),
            Some(3),
            Some(5),
            Some(4),
            Some(6),
            Some(2),
            Some(0),
        ]);

        // Test across Utf8, LargeUtf8, and Utf8View dictionary value types.
        let value_arrays: Vec<(DataType, ArrayRef)> = vec![
            (
                DataType::Utf8,
                Arc::new(StringArray::from(sample_values.clone())),
            ),
            (
                DataType::LargeUtf8,
                Arc::new(LargeStringArray::from(sample_values.clone())),
            ),
            (
                DataType::Utf8View,
                Arc::new(StringViewArray::from(sample_values.clone())),
            ),
        ];

        let re = Regex::new(pattern).unwrap();
        for (leaf_dt, values) in value_arrays {
            let dict = Arc::new(
                DictionaryArray::<Int32Type>::try_new(keys.clone(), values).unwrap(),
            ) as ArrayRef;
            let out = invoke_dict(Arc::clone(&dict), pattern, replacement).unwrap();
            assert!(
                matches!(out.data_type(), DataType::Dictionary(_, v) if v.as_ref() == &leaf_dt),
                "expected Dictionary(_, {leaf_dt:?}), got {:?}",
                out.data_type()
            );
            out.to_data().validate_full().unwrap();

            // Cast output to Utf8View and compare row-for-row against Regex::replacen.
            let decoded = arrow::compute::cast(&out, &DataType::Utf8View).unwrap();
            let decoded_view = decoded.as_string_view();
            assert_eq!(decoded_view.len(), keys.len());
            for row in 0..keys.len() {
                if keys.is_null(row) {
                    assert!(decoded_view.is_null(row));
                    continue;
                }
                let val_idx = keys.value(row) as usize;
                match sample_values[val_idx] {
                    None => assert!(decoded_view.is_null(row)),
                    Some(s) => {
                        let expected = re.replacen(s, 1, "${1}");
                        assert_eq!(decoded_view.value(row), expected.as_ref());
                    }
                }
            }
        }

        // Oversized/filtered dictionary (`values.len() > keys.len()`): triggers
        // `garbage_collect_any_dictionary` before evaluating regexp_replace.
        let big_values: Vec<String> = (0..200)
            .map(|i| format!("https://www.host{i}.example.com/path/{i}"))
            .collect();
        let filtered_keys = Int32Array::from(vec![Some(17), None, Some(142), Some(17)]);
        let oversized_dict = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                filtered_keys,
                Arc::new(StringViewArray::from(big_values)),
            )
            .unwrap(),
        ) as ArrayRef;
        let out_filtered = invoke_dict(oversized_dict, pattern, replacement).unwrap();
        let out_filtered_dict = out_filtered.as_any_dictionary();
        assert!(
            out_filtered_dict.values().len() <= 4,
            "oversized dictionary should be compacted before evaluation"
        );
        let decoded_filtered =
            arrow::compute::cast(&out_filtered, &DataType::Utf8View).unwrap();
        let fv = decoded_filtered.as_string_view();
        assert_eq!(fv.value(0), "host17.example.com");
        assert!(fv.is_null(1));
        assert_eq!(fv.value(2), "host142.example.com");
        assert_eq!(fv.value(3), "host17.example.com");

        // Empty dictionary array returns empty dictionary array.
        let empty_dict = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(Vec::<Option<i32>>::new()),
                Arc::new(StringViewArray::from(Vec::<Option<&str>>::new())),
            )
            .unwrap(),
        ) as ArrayRef;
        let out_empty = invoke_dict(empty_dict, pattern, replacement).unwrap();
        assert_eq!(out_empty.len(), 0);
        assert!(matches!(out_empty.data_type(), DataType::Dictionary(_, _)));

        // Invalid regex on DictionaryArray must return an error just like non-dict.
        let err = invoke_dict(
            Arc::new(
                DictionaryArray::<Int32Type>::try_new(
                    Int32Array::from(vec![Some(0)]),
                    Arc::new(StringViewArray::from(vec!["http://a.com/"])),
                )
                .unwrap(),
            ),
            "[unclosed",
            "x",
        );
        assert!(err.is_err());
    }

    #[test]
    fn test_utf8view_dedup_cache_prefix_delim_and_general_parity() {
        use arrow::array::UInt32Array;

        // Build 1,859 unique URLs across multiple buffers and take 4,706 rows
        // (simulating `vortex.dict` decoded to `StringViewArray` with ~2.5x dedup,
        // repeated `u128` views, empty strings, inline <=12 B, outlined >12 B,
        // non-matching rows, and NULLs).
        let unique_count = 1_859usize;
        let row_count = 4_706usize;
        let mut builder = StringViewBuilder::with_capacity(unique_count)
            .with_fixed_block_size(4096);
        let mut unique_strings: Vec<Option<String>> = Vec::with_capacity(unique_count);
        for i in 0..unique_count {
            let s = match i % 10 {
                0 => Some(String::new()),
                1 => Some(format!("http://h{i}.io/p")), // inline output <= 12 B
                2 => Some(format!("https://www.very-long-domain-{i}.example.org/a/b/c?x={i}")),
                3 => Some(format!("not-a-url-row-{i}-without-http-prefix")),
                4 => Some(format!("https://www.host{i}.com/line1\nline2")), // newline rejects .*$
                5 => Some("short".to_string()),
                6 => None,
                7 => Some(format!("http://sub{i}.café.example.jp/パス/{i}")),
                8 => Some("https://www./path".to_string()), // trailing optional backtrack -> "www."
                _ => Some(format!("https://domain-{i}.net/index.html")),
            };
            match &s {
                Some(val) => builder.append_value(val),
                None => builder.append_null(),
            }
            unique_strings.push(s);
        }
        let unique_arr = builder.finish();
        assert!(unique_arr.data_buffers().len() > 1);

        // Build indices with both consecutive and non-consecutive repeats.
        let mut indices = Vec::with_capacity(row_count);
        for r in 0..row_count {
            let idx = if r % 7 == 0 {
                0 // frequent empty string
            } else if r % 5 == 1 && r > 0 {
                indices[r - 1] // consecutive duplicate
            } else {
                ((r * 73 + 19) % unique_count) as u32
            };
            indices.push(idx);
        }
        let taken = arrow::compute::take(
            &unique_arr,
            &UInt32Array::from(indices.clone()),
            None,
        )
        .unwrap();
        let input_view = taken.as_string_view().clone();

        // 1. PrefixDelimExtractor fast path (Q28 pattern).
        let q28_pat = r"^https?://(?:www\.)?([^/]+)/.*$";
        let q28_re = Regex::new(q28_pat).unwrap();
        let out_q28 = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(input_view.clone()),
            Arc::new(StringArray::from(vec![q28_pat])),
            Arc::new(StringArray::from(vec![r"\1"])),
        ])
        .unwrap();
        let out_q28_view = out_q28.as_string_view();
        out_q28_view.to_data().validate_full().unwrap();
        assert_eq!(out_q28_view.len(), row_count);
        for (row, &idx) in indices.iter().enumerate() {
            match &unique_strings[idx as usize] {
                None => assert!(out_q28_view.is_null(row)),
                Some(s) => {
                    let expected = q28_re.replacen(s, 1, "${1}");
                    assert_eq!(
                        out_q28_view.value(row),
                        expected.as_ref(),
                        "Q28 mismatch at row={row} input={s:?}"
                    );
                }
            }
        }

        // 2. General regex path with allocated outputs (> 12 B) AND empty-string match (`^$`).
        for (pat, rep) in [
            (r"^https?://", "REPLACED_SCHEME_PREFIX://"),
            (r"^$", "EMPTY_STRING_REPLACED_OUTLINED"),
        ] {
            let re = Regex::new(pat).unwrap();
            let out = regexp_replace_static_pattern_replace::<i32>(&[
                Arc::new(input_view.clone()),
                Arc::new(StringArray::from(vec![pat])),
                Arc::new(StringArray::from(vec![rep])),
            ])
            .unwrap();
            let out_v = out.as_string_view();
            out_v.to_data().validate_full().unwrap();
            assert_eq!(out_v.len(), row_count);
            for (row, &idx) in indices.iter().enumerate() {
                match &unique_strings[idx as usize] {
                    None => assert!(out_v.is_null(row)),
                    Some(s) => {
                        let expected = re.replacen(s, 1, rep);
                        assert_eq!(
                            out_v.value(row),
                            expected.as_ref(),
                            "general mismatch for pat={pat:?} at row={row} input={s:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_dictionary_and_dedup_stringview_timing_and_parity() {
        use arrow::array::{DictionaryArray, Int32Array};
        use arrow::datatypes::Int32Type;
        use datafusion_common::config::ConfigOptions;
        use datafusion_common::instant::Instant;
        use datafusion_expr::ReturnFieldArgs;

        // Simulate ClickBench Q28 `Referer` chunk: ~1,859 unique URLs across
        // ~4,706 rows repeated 20x (~94,120 rows) to measure dict-lifted vs
        // view-deduped `StringViewArray` vs unique-buffer `StringViewArray`.
        let unique_count = 1_859usize;
        let row_count = 47_060usize;
        let unique_urls: Vec<String> = (0..unique_count)
            .map(|i| {
                if i % 5 == 0 {
                    String::new()
                } else {
                    format!(
                        "https://www.domain-{i}.example.org/section/{}/page?id={i}&ref=clickbench",
                        i % 37
                    )
                }
            })
            .collect();
        let keys: Vec<i32> = (0..row_count)
            .map(|r| {
                if r % 3 == 0 {
                    0
                } else {
                    ((r * 73 + 19) % unique_count) as i32
                }
            })
            .collect();

        let dict_values = Arc::new(StringViewArray::from(unique_urls.clone())) as ArrayRef;
        let dict_arr = Arc::new(
            DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(keys.clone()),
                Arc::clone(&dict_values),
            )
            .unwrap(),
        ) as ArrayRef;
        // Decoded StringViewArray sharing the exact `u128` views (like `vortex.dict` -> `StringViewArray`).
        let shared_view_arr = arrow::compute::take(
            &dict_values,
            &Int32Array::from(keys.clone()),
            None,
        )
        .unwrap();
        // Materialized StringViewArray with distinct offsets per row (no shared `u128` views).
        let unique_offset_rows: Vec<&str> = keys
            .iter()
            .map(|&k| unique_urls[k as usize].as_str())
            .collect();
        let unshared_view_arr =
            Arc::new(StringViewArray::from(unique_offset_rows)) as ArrayRef;

        let func = RegexpReplaceFunc::new();
        let pat = r"^https?://(?:www\.)?([^/]+)/.*$";
        let rep = r"\1";
        let pat_scalar = ScalarValue::Utf8View(Some(pat.to_string()));
        let rep_scalar = ScalarValue::Utf8View(Some(rep.to_string()));

        let run_udf = |arr: ArrayRef| -> ArrayRef {
            let arg_fields = vec![
                Arc::new(Field::new("s", arr.data_type().clone(), true)),
                Arc::new(Field::new("p", DataType::Utf8View, true)),
                Arc::new(Field::new("r", DataType::Utf8View, true)),
            ];
            let return_field = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &arg_fields,
                    scalar_arguments: &[None, Some(&pat_scalar), Some(&rep_scalar)],
                })
                .unwrap();
            match func
                .invoke_with_args(ScalarFunctionArgs {
                    args: vec![
                        ColumnarValue::Array(arr),
                        ColumnarValue::Scalar(pat_scalar.clone()),
                        ColumnarValue::Scalar(rep_scalar.clone()),
                    ],
                    arg_fields,
                    number_rows: row_count,
                    return_field,
                    config_options: Arc::new(ConfigOptions::default()),
                })
                .unwrap()
            {
                ColumnarValue::Array(a) => a,
                ColumnarValue::Scalar(_) => unreachable!(),
            }
        };

        let t0 = Instant::now();
        let out_dict = run_udf(dict_arr);
        let d_dict = t0.elapsed();

        let t1 = Instant::now();
        let out_shared = run_udf(shared_view_arr);
        let d_shared = t1.elapsed();

        let t2 = Instant::now();
        let out_unshared = run_udf(unshared_view_arr);
        let d_unshared = t2.elapsed();

        eprintln!(
            "Q28 regexp_replace ({row_count} rows, {unique_count} unique): dict={d_dict:?}, shared_view_dedup={d_shared:?}, unshared_view={d_unshared:?}"
        );

        let decoded_dict = arrow::compute::cast(&out_dict, &DataType::Utf8View).unwrap();
        assert_eq!(decoded_dict.as_string_view(), out_shared.as_string_view());
        assert_eq!(out_shared.as_string_view(), out_unshared.as_string_view());
    }

    #[test]
    fn test_prefix_delim_extractor_try_compile_q28_parity() {
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let replacement = r"\1";

        let extractor = PrefixDelimExtractor::try_compile(pattern, replacement, None)
            .expect("Q28 pattern with \\1 and no flags must compile");
        assert!(
            PrefixDelimExtractor::try_compile(pattern, replacement, Some("")).is_some(),
            "empty flags must compile identically to None"
        );
        assert!(
            PrefixDelimExtractor::try_compile(pattern, r"\\1", None).is_some(),
            "SQL-escaped \\\\1 must compile"
        );
        assert!(
            PrefixDelimExtractor::try_compile(pattern, "${1}", None).is_some(),
            "Rust-style ${{1}} must compile"
        );

        // Non-empty flags and non-group-1 replacements must be rejected.
        for bad_flags in ["g", "i", "m", "s", "gi"] {
            assert!(
                PrefixDelimExtractor::try_compile(pattern, replacement, Some(bad_flags))
                    .is_none(),
                "non-empty flags {bad_flags:?} must return None"
            );
        }
        for bad_rep in [r"\2", "$1", "prefix\\1", ""] {
            assert!(
                PrefixDelimExtractor::try_compile(pattern, bad_rep, None).is_none(),
                "unsupported replacement {bad_rep:?} must return None"
            );
        }

        let cases = [
            // http:// vs https:// vs www. variants
            ("http://example.com/", "example.com"),
            ("http://example.com/a/b/c", "example.com"),
            ("https://example.com/path?x=1", "example.com"),
            ("http://www.example.com/index.html", "example.com"),
            ("https://www.example.com/a/b?c=d#e", "example.com"),
            ("https://www.sub.domain.org/foo", "sub.domain.org"),
            ("https://www./path", "www."),
            ("http://www./", "www."),
            // UTF-8 domains and paths
            ("https://www.café.example.jp/パス/🚀", "café.example.jp"),
            ("http://münchen.de/über", "münchen.de"),
            ("https://bücher.example/straße", "bücher.example"),
            ("http://www.日本語.jp/", "日本語.jp"),
            // Empty string
            ("", ""),
            // Non-matching URLs (returned unchanged)
            ("not-a-url", "not-a-url"),
            ("ftp://www.example.com/file", "ftp://www.example.com/file"),
            ("https://www.example.com", "https://www.example.com"),
            ("http://example.com", "http://example.com"),
            ("http:///empty-host", "http:///empty-host"),
            (
                "https://www.example.com/line1\nline2",
                "https://www.example.com/line1\nline2",
            ),
            ("HTTP://example.com/upper", "HTTP://example.com/upper"),
        ];

        let inputs: Vec<&str> = cases.iter().map(|(s, _)| *s).collect();
        let expected_arr = regexp_replace::<i32, _>(
            &StringArray::from(inputs.clone()),
            &StringArray::from(vec![pattern; inputs.len()]),
            &StringArray::from(vec![replacement; inputs.len()]),
            None,
        )
        .unwrap();
        let expected_strings = expected_arr.as_string::<i32>();

        for (idx, (input, expected)) in cases.iter().enumerate() {
            let actual = extractor.extract_str(input);
            assert_eq!(
                actual, *expected,
                "extract_str mismatch for input={input:?}"
            );
            assert_eq!(
                actual,
                expected_strings.value(idx),
                "regexp_replace parity mismatch for input={input:?}"
            );
            match extractor.extract_range(input.as_bytes()) {
                Some((start, end)) => assert_eq!(&input[start..end], actual),
                None => assert_eq!(actual, *input),
            }
        }
    }
}
