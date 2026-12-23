//! Zero-copy Apache Arrow C Data Interface bridge between Python (Polars / PyArrow) and Rust.
//!
//! Inputs use [`pyo3_arrow::input::AnyArray`] and [`pyo3_arrow::input::AnyRecordBatch`] so callers
//! can pass `polars.Series`, `polars.DataFrame`, `pyarrow.Array`, `pyarrow.ChunkedArray`,
//! `pyarrow.RecordBatch`, `pyarrow.Table`, or any object implementing the Arrow PyCapsule
//! Interface (`__arrow_c_array__` / `__arrow_c_stream__`) without copying buffers.
//!
//! Outputs return [`PyArray`] or [`PyTable`], which expose the Arrow PyCapsule Interface directly
//! to Polars (`pl.from_arrow(py_array)` for `Series`, `pl.DataFrame(py_table)` for `DataFrame`)
//! and `pyarrow` (`pa.array(...)`, `pa.table(...)`) with zero buffer copies.

use std::str::FromStr;
use std::sync::Arc;

use arrow_array::builder::{LargeStringBuilder, StringBuilder, StringViewBuilder};
use arrow_array::types::{
    ArrowPrimitiveType, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, UInt16Type,
    UInt32Type, UInt64Type, UInt8Type,
};
use arrow_array::{
    new_empty_array, Array, ArrayRef, BooleanArray, FixedSizeListArray, Float64Array, Int16Array,
    Int32Array, Int64Array, LargeListArray, LargeStringArray, ListArray, NullArray, PrimitiveArray,
    RecordBatch, StringArray, StringViewArray, UInt32Array, UInt64Array,
};
use arrow_buffer::{NullBuffer, ScalarBuffer};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use arrow_select::concat::concat;
use pyo3::exceptions::{
    PyFileNotFoundError, PyIOError, PyOverflowError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3_arrow::input::{AnyArray, AnyRecordBatch};
use pyo3_arrow::{PyArray, PyTable};
use scisci_core::graph::MISSING_YEAR;
use scisci_core::{ExternalId, IdInterner, NodeId, ScisciError};

/// Convert a [`ScisciError`] into an idiomatic Python exception.
pub fn to_py_err(err: ScisciError) -> PyErr {
    match err {
        ScisciError::Io(e) => PyIOError::new_err(e.to_string()),
        ScisciError::InvalidId(msg) | ScisciError::InvalidInput(msg) => PyValueError::new_err(msg),
        ScisciError::SchemaMismatch { expected, actual } => PyValueError::new_err(format!(
            "schema mismatch: expected {expected}, got {actual}"
        )),
        ScisciError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
        ScisciError::NodeIdOverflow { max } => PyOverflowError::new_err(format!(
            "node ID capacity exceeded: maximum supported unique nodes is {max}"
        )),
        ScisciError::Computation(msg) => PyRuntimeError::new_err(msg),
    }
}

fn arrow_err_to_py(err: ArrowError) -> PyErr {
    PyRuntimeError::new_err(format!("Arrow error: {err}"))
}

// ============================================================================
// Raw Arrow Input Extraction
// ============================================================================

/// Extract all Arrow array chunks from any Python Arrow-compatible column (`polars.Series`,
/// `pyarrow.Array`, `pyarrow.ChunkedArray`) without copying underlying buffers.
pub fn extract_array_chunks(input: AnyArray) -> PyResult<(Arc<Field>, Vec<ArrayRef>)> {
    let reader = input.into_reader()?;
    let field = reader.field().clone();
    let mut chunks = Vec::new();
    for batch in reader {
        let arr = batch.map_err(arrow_err_to_py)?;
        chunks.push(arr);
    }
    Ok((field, chunks))
}

/// Extract a single contiguous [`ArrayRef`] from any Python Arrow-compatible column.
///
/// When the input has a single chunk (the common case for rechunked Polars Series and PyArrow
/// Arrays), this performs zero memory copies. Multi-chunk inputs are concatenated.
pub fn extract_contiguous_array(input: AnyArray) -> PyResult<(Arc<Field>, ArrayRef)> {
    let (field, mut chunks) = extract_array_chunks(input)?;
    match chunks.len() {
        0 => Ok((Arc::clone(&field), new_empty_array(field.data_type()))),
        1 => Ok((field, chunks.pop().expect("single chunk present"))),
        _ => {
            let refs: Vec<&dyn Array> = chunks.iter().map(AsRef::as_ref).collect();
            let combined = concat(&refs).map_err(arrow_err_to_py)?;
            Ok((field, combined))
        }
    }
}

/// Convenience helper returning only the contiguous [`ArrayRef`] from a Python Arrow column.
pub fn extract_array(input: AnyArray) -> PyResult<ArrayRef> {
    let (_, arr) = extract_contiguous_array(input)?;
    Ok(arr)
}

/// Extract schema and zero-copy [`RecordBatch`] chunks from any Python Arrow-compatible table
/// (`polars.DataFrame`, `pyarrow.RecordBatch`, `pyarrow.Table`).
pub fn extract_record_batches(input: AnyRecordBatch) -> PyResult<(SchemaRef, Vec<RecordBatch>)> {
    let reader = input.into_reader()?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for batch in reader {
        let rb = batch.map_err(arrow_err_to_py)?;
        batches.push(rb);
    }
    Ok((schema, batches))
}

fn downcast_primitive<'a, T: ArrowPrimitiveType>(
    array: &'a dyn Array,
    type_name: &str,
) -> PyResult<&'a PrimitiveArray<T>> {
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .ok_or_else(|| PyValueError::new_err(format!("failed to downcast {type_name} array")))
}

// ============================================================================
// Bidirectional Arrow ID Column Interner (Polars 2.2 Utf8View + Int/Str)
// ============================================================================

/// Original Arrow logical type of an interned identifier column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdArrowType {
    /// Polars 2.2 default string column (`string_view` / `Utf8View`).
    Utf8View,
    /// Standard 32-bit offset Arrow UTF-8 string (`Utf8`).
    Utf8,
    /// 64-bit offset Arrow UTF-8 string (`LargeUtf8`).
    LargeUtf8,
    /// Signed 32-bit integer (`Int32`).
    Int32,
    /// Unsigned 32-bit integer (`UInt32`).
    UInt32,
    /// Signed 64-bit integer (`Int64`).
    Int64,
    /// Unsigned 64-bit integer (`UInt64`).
    UInt64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdFamily {
    String,
    Integer,
}

impl IdArrowType {
    /// Parse a supported Arrow [`DataType`] into an [`IdArrowType`].
    pub fn from_arrow(dt: &DataType, col_name: &str) -> PyResult<Self> {
        match dt {
            DataType::Utf8View => Ok(Self::Utf8View),
            DataType::Utf8 => Ok(Self::Utf8),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8),
            DataType::Int32 => Ok(Self::Int32),
            DataType::UInt32 => Ok(Self::UInt32),
            DataType::Int64 => Ok(Self::Int64),
            DataType::UInt64 => Ok(Self::UInt64),
            other => Err(PyValueError::new_err(format!(
                "column '{col_name}' has unsupported ID Arrow type {other:?}; expected Utf8View, Utf8, LargeUtf8, Int32, UInt32, Int64, or UInt64"
            ))),
        }
    }

    #[inline]
    fn family(self) -> IdFamily {
        match self {
            Self::Utf8View | Self::Utf8 | Self::LargeUtf8 => IdFamily::String,
            Self::Int32 | Self::UInt32 | Self::Int64 | Self::UInt64 => IdFamily::Integer,
        }
    }

    /// Return the corresponding Arrow [`DataType`].
    pub fn to_arrow(self) -> DataType {
        match self {
            Self::Utf8View => DataType::Utf8View,
            Self::Utf8 => DataType::Utf8,
            Self::LargeUtf8 => DataType::LargeUtf8,
            Self::Int32 => DataType::Int32,
            Self::UInt32 => DataType::UInt32,
            Self::Int64 => DataType::Int64,
            Self::UInt64 => DataType::UInt64,
        }
    }
}

/// Dispatch an Arrow ID array over the 7 supported `IdArrowType` variants into `on_str`,
/// `on_signed`, or `on_unsigned` closures without repeating downcast boilerplate.
enum IdVal<'a> {
    Str(&'a str),
    Signed(i64),
    Unsigned(u64),
}

fn visit_id_array<F>(array: &dyn Array, id_type: IdArrowType, mut visit: F) -> PyResult<()>
where
    F: FnMut(IdVal<'_>) -> PyResult<()>,
{
    let len = array.len();
    match id_type {
        IdArrowType::Utf8View => {
            let arr = array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast StringViewArray"))?;
            for i in 0..len {
                visit(IdVal::Str(arr.value(i)))?;
            }
        }
        IdArrowType::Utf8 => {
            let arr = array
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast StringArray"))?;
            for i in 0..len {
                visit(IdVal::Str(arr.value(i)))?;
            }
        }
        IdArrowType::LargeUtf8 => {
            let arr = array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast LargeStringArray"))?;
            for i in 0..len {
                visit(IdVal::Str(arr.value(i)))?;
            }
        }
        IdArrowType::Int32 => {
            let arr = downcast_primitive::<Int32Type>(array, "Int32")?;
            for &v in arr.values().as_ref() {
                visit(IdVal::Signed(i64::from(v)))?;
            }
        }
        IdArrowType::UInt32 => {
            let arr = downcast_primitive::<UInt32Type>(array, "UInt32")?;
            for &v in arr.values().as_ref() {
                visit(IdVal::Unsigned(u64::from(v)))?;
            }
        }
        IdArrowType::Int64 => {
            let arr = downcast_primitive::<Int64Type>(array, "Int64")?;
            for &v in arr.values().as_ref() {
                visit(IdVal::Signed(v))?;
            }
        }
        IdArrowType::UInt64 => {
            let arr = downcast_primitive::<UInt64Type>(array, "UInt64")?;
            for &v in arr.values().as_ref() {
                visit(IdVal::Unsigned(v))?;
            }
        }
    }
    Ok(())
}

macro_rules! materialize_string_builder {
    ($builder:expr, $nodes:expr, $interner:expr) => {{
        let mut builder = $builder;
        let mut buf = String::new();
        for &n in $nodes {
            buf.clear();
            if !$interner.write_resolved(n, &mut buf) {
                return Err(PyRuntimeError::new_err(format!(
                    "failed to resolve NodeId {n}"
                )));
            }
            builder.append_value(&buf);
        }
        Ok(Arc::new(builder.finish()) as ArrayRef)
    }};
}

fn materialize_signed_ints<T>(
    interner: &IdInterner,
    nodes: &[NodeId],
    type_name: &str,
) -> PyResult<Vec<T>>
where
    T: TryFrom<u64> + FromStr,
{
    let mut out = Vec::with_capacity(nodes.len());
    for &n in nodes {
        let v = match interner.resolve(n) {
            Some(ExternalId::U64(u)) => T::try_from(u)
                .map_err(|_| PyOverflowError::new_err(format!("ID {u} overflows {type_name}")))?,
            Some(ExternalId::Str(s)) => s.parse::<T>().map_err(|_| {
                PyRuntimeError::new_err(format!("cannot parse '{s}' as {type_name}"))
            })?,
            None => {
                return Err(PyRuntimeError::new_err(format!(
                    "failed to resolve NodeId {n} as {type_name}"
                )));
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn materialize_unsigned_ints<T>(
    interner: &IdInterner,
    nodes: &[NodeId],
    type_name: &str,
) -> PyResult<Vec<T>>
where
    T: TryFrom<u64>,
{
    let mut out = Vec::with_capacity(nodes.len());
    for &n in nodes {
        let u = interner.resolve_u64(n).ok_or_else(|| {
            PyRuntimeError::new_err(format!("failed to resolve NodeId {n} as {type_name}"))
        })?;
        let v = T::try_from(u)
            .map_err(|_| PyOverflowError::new_err(format!("ID {u} overflows {type_name}")))?;
        out.push(v);
    }
    Ok(out)
}

/// Transparent bidirectional Arrow ID interner wrapping [`scisci_core::IdInterner`].
///
/// Supports `Utf8View` (Polars 2.2 default), `Utf8`, `LargeUtf8`, `Int32`, `UInt32`, `Int64`,
/// and `UInt64` inputs, mapping them to dense `NodeId` (`u32`) values and materializing dense
/// node slices back to the exact original Arrow [`DataType`].
#[derive(Debug, Clone)]
pub struct IdColumnInterner {
    interner: IdInterner,
    arrow_type: Option<IdArrowType>,
}

impl Default for IdColumnInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl IdColumnInterner {
    /// Create a new empty ID column interner.
    pub fn new() -> Self {
        Self {
            interner: IdInterner::new(),
            arrow_type: None,
        }
    }

    /// Create an interner pre-sized for `capacity` unique identifiers.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            interner: IdInterner::with_capacity(capacity),
            arrow_type: None,
        }
    }

    /// Number of unique interned identifiers.
    #[inline]
    pub fn len(&self) -> usize {
        self.interner.len()
    }

    /// Returns `true` if no identifiers have been interned.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.interner.is_empty()
    }

    /// The resolved Arrow [`IdArrowType`], defaulting to [`IdArrowType::Int64`] if only empty
    /// `Null` columns were observed.
    pub fn arrow_type(&self) -> IdArrowType {
        self.arrow_type.unwrap_or(IdArrowType::Int64)
    }

    fn check_id_column(&self, array: &dyn Array, col_name: &str) -> PyResult<Option<IdArrowType>> {
        if array.is_empty() && array.data_type() == &DataType::Null {
            return Ok(None);
        }
        let incoming = IdArrowType::from_arrow(array.data_type(), col_name)?;
        if let Some(existing) = self.arrow_type {
            if existing.family() != incoming.family() {
                return Err(PyValueError::new_err(format!(
                    "incompatible ID column '{col_name}' type {incoming:?} for domain initialized with {existing:?}"
                )));
            }
        }
        if array.null_count() > 0 {
            return Err(PyValueError::new_err(format!(
                "ID column '{col_name}' contains {} null values",
                array.null_count()
            )));
        }
        Ok(Some(incoming))
    }

    /// Intern every element of a non-null Arrow ID column into dense `NodeId` values.
    pub fn intern_array(&mut self, array: &dyn Array, col_name: &str) -> PyResult<Vec<NodeId>> {
        let Some(id_type) = self.check_id_column(array, col_name)? else {
            return Ok(Vec::new());
        };
        if self.arrow_type.is_none() {
            self.arrow_type = Some(id_type);
        }

        let mut out = Vec::with_capacity(array.len());
        let interner = &mut self.interner;
        visit_id_array(array, id_type, |val| {
            let id = match val {
                IdVal::Str(s) => interner.try_intern_str(s).map_err(to_py_err)?,
                IdVal::Signed(v) if v >= 0 => {
                    interner.try_intern_u64(v as u64).map_err(to_py_err)?
                }
                IdVal::Signed(v) => interner.try_intern_str(&v.to_string()).map_err(to_py_err)?,
                IdVal::Unsigned(v) => interner.try_intern_u64(v).map_err(to_py_err)?,
            };
            out.push(id);
            Ok(())
        })?;
        Ok(out)
    }

    /// Look up every element of a non-null Arrow ID column without inserting unknown IDs.
    pub fn lookup_array(&self, array: &dyn Array, col_name: &str) -> PyResult<Vec<Option<NodeId>>> {
        let Some(id_type) = self.check_id_column(array, col_name)? else {
            return Ok(Vec::new());
        };

        let mut out = Vec::with_capacity(array.len());
        let interner = &self.interner;
        visit_id_array(array, id_type, |val| {
            let hit = match val {
                IdVal::Str(s) => interner.get_str(s),
                IdVal::Signed(v) if v >= 0 => interner.get_u64(v as u64),
                IdVal::Signed(v) => interner.get_str(&v.to_string()),
                IdVal::Unsigned(v) => interner.get_u64(v),
            };
            out.push(hit);
            Ok(())
        })?;
        Ok(out)
    }

    /// Materialize dense `NodeId` values back into an Arrow array preserving the original ID type.
    pub fn materialize(&self, nodes: &[NodeId]) -> PyResult<ArrayRef> {
        let Some(id_type) = self.arrow_type else {
            return Ok(Arc::new(NullArray::new(nodes.len())));
        };

        match id_type {
            IdArrowType::Utf8View => materialize_string_builder!(
                StringViewBuilder::with_capacity(nodes.len()),
                nodes,
                &self.interner
            ),
            IdArrowType::Utf8 => materialize_string_builder!(
                StringBuilder::with_capacity(nodes.len(), nodes.len() * 8),
                nodes,
                &self.interner
            ),
            IdArrowType::LargeUtf8 => materialize_string_builder!(
                LargeStringBuilder::with_capacity(nodes.len(), nodes.len() * 8),
                nodes,
                &self.interner
            ),
            IdArrowType::Int32 => {
                let out = materialize_signed_ints::<i32>(&self.interner, nodes, "Int32")?;
                Ok(Arc::new(Int32Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::UInt32 => {
                let out = materialize_unsigned_ints::<u32>(&self.interner, nodes, "UInt32")?;
                Ok(Arc::new(UInt32Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::Int64 => {
                let out = materialize_signed_ints::<i64>(&self.interner, nodes, "Int64")?;
                Ok(Arc::new(Int64Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::UInt64 => {
                let out = materialize_unsigned_ints::<u64>(&self.interner, nodes, "UInt64")?;
                Ok(Arc::new(UInt64Array::new(ScalarBuffer::from(out), None)))
            }
        }
    }

    /// Materialize all interned nodes `0..self.len()` in dense ID order.
    pub fn materialize_all(&self) -> PyResult<ArrayRef> {
        let all: Vec<NodeId> = (0..self.len() as NodeId).collect();
        self.materialize(&all)
    }

    /// Materialize dense `NodeId` values into a [`PyArray`] preserving the original ID type.
    pub fn materialize_py_array(&self, name: &str, nodes: &[NodeId]) -> PyResult<PyArray> {
        let arr = self.materialize(nodes)?;
        let field = Arc::new(Field::new(name, arr.data_type().clone(), false));
        Ok(PyArray::new(arr, field))
    }
}

// ============================================================================
// Flexible Numeric & Boolean Extractors
// ============================================================================

fn map_primitive<P, Out, F>(
    array: &dyn Array,
    type_name: &str,
    null_default: Option<Out>,
    mut f: F,
) -> PyResult<Vec<Out>>
where
    P: ArrowPrimitiveType,
    Out: Copy,
    F: FnMut(P::Native) -> PyResult<Out>,
{
    let arr = downcast_primitive::<P>(array, type_name)?;
    let n = arr.len();
    let mut out = Vec::with_capacity(n);
    if arr.null_count() == 0 {
        for &v in arr.values().as_ref() {
            out.push(f(v)?);
        }
    } else {
        let default = null_default.expect("non-null arrays checked before map_primitive");
        for i in 0..n {
            if arr.is_valid(i) {
                out.push(f(arr.value(i))?);
            } else {
                out.push(default);
            }
        }
    }
    Ok(out)
}

fn check_non_null_numeric(array: &dyn Array, col_name: &str) -> PyResult<bool> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(true);
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    Ok(false)
}

fn extract_i16_impl(
    array: &dyn Array,
    col_name: &str,
    null_default: Option<i16>,
) -> PyResult<Vec<i16>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(default) = null_default {
        if array.data_type() == &DataType::Null {
            return Ok(vec![default; n]);
        }
    } else if check_non_null_numeric(array, col_name)? {
        return Ok(Vec::new());
    }

    let try_cast = |v: i128| {
        i16::try_from(v)
            .map_err(|_| PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16")))
    };

    match array.data_type() {
        DataType::Int16 => map_primitive::<Int16Type, _, _>(array, "Int16", null_default, Ok),
        DataType::Int32 => {
            map_primitive::<Int32Type, _, _>(array, "Int32", null_default, |v| try_cast(v.into()))
        }
        DataType::Int64 => {
            map_primitive::<Int64Type, _, _>(array, "Int64", null_default, |v| try_cast(v.into()))
        }
        DataType::UInt16 => {
            map_primitive::<UInt16Type, _, _>(array, "UInt16", null_default, |v| try_cast(v.into()))
        }
        DataType::UInt32 => {
            map_primitive::<UInt32Type, _, _>(array, "UInt32", null_default, |v| try_cast(v.into()))
        }
        DataType::UInt64 => {
            map_primitive::<UInt64Type, _, _>(array, "UInt64", null_default, |v| try_cast(v.into()))
        }
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a non-null integer column as `Vec<i16>`.
pub fn extract_i16_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<i16>> {
    extract_i16_impl(array, col_name, None)
}

/// Extract a nullable integer year column as `Vec<i16>`, encoding Arrow nulls as [`MISSING_YEAR`].
pub fn extract_i16_nullable_as_missing(array: &dyn Array, col_name: &str) -> PyResult<Vec<i16>> {
    extract_i16_impl(array, col_name, Some(MISSING_YEAR))
}

/// Extract a non-null integer column as `Vec<i32>`.
pub fn extract_i32_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<i32>> {
    if check_non_null_numeric(array, col_name)? {
        return Ok(Vec::new());
    }
    let try_cast = |v: i128| {
        i32::try_from(v)
            .map_err(|_| PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i32")))
    };
    match array.data_type() {
        DataType::Int32 => map_primitive::<Int32Type, _, _>(array, "Int32", None, Ok),
        DataType::Int16 => {
            map_primitive::<Int16Type, _, _>(array, "Int16", None, |v| Ok(i32::from(v)))
        }
        DataType::Int64 => {
            map_primitive::<Int64Type, _, _>(array, "Int64", None, |v| try_cast(v.into()))
        }
        DataType::UInt16 => {
            map_primitive::<UInt16Type, _, _>(array, "UInt16", None, |v| Ok(i32::from(v)))
        }
        DataType::UInt32 => {
            map_primitive::<UInt32Type, _, _>(array, "UInt32", None, |v| try_cast(v.into()))
        }
        DataType::UInt64 => {
            map_primitive::<UInt64Type, _, _>(array, "UInt64", None, |v| try_cast(v.into()))
        }
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

fn extract_u32_impl(
    array: &dyn Array,
    col_name: &str,
    null_default: Option<u32>,
) -> PyResult<Vec<u32>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(default) = null_default {
        if array.data_type() == &DataType::Null {
            return Ok(vec![default; n]);
        }
    } else if check_non_null_numeric(array, col_name)? {
        return Ok(Vec::new());
    }

    match array.data_type() {
        DataType::UInt32 => map_primitive::<UInt32Type, _, _>(array, "UInt32", null_default, Ok),
        DataType::UInt16 => {
            map_primitive::<UInt16Type, _, _>(array, "UInt16", null_default, |v| Ok(u32::from(v)))
        }
        DataType::UInt8 => {
            map_primitive::<UInt8Type, _, _>(array, "UInt8", null_default, |v| Ok(u32::from(v)))
        }
        DataType::Int16 => map_primitive::<Int16Type, _, _>(array, "Int16", null_default, |v| {
            u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
            })
        }),
        DataType::Int32 => map_primitive::<Int32Type, _, _>(array, "Int32", null_default, |v| {
            u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
            })
        }),
        DataType::Int64 => map_primitive::<Int64Type, _, _>(array, "Int64", null_default, |v| {
            u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("'{col_name}' value {v} out of range for u32"))
            })
        }),
        DataType::UInt64 => map_primitive::<UInt64Type, _, _>(array, "UInt64", null_default, |v| {
            u32::try_from(v).map_err(|_| {
                PyOverflowError::new_err(format!("'{col_name}' value {v} overflows u32"))
            })
        }),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a non-null non-negative integer column as `Vec<u32>`.
pub fn extract_u32_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<u32>> {
    extract_u32_impl(array, col_name, None)
}

/// Extract a nullable non-negative integer column as `Vec<u32>`, mapping nulls to `0`.
pub fn extract_u32_nullable_as_zero(array: &dyn Array, col_name: &str) -> PyResult<Vec<u32>> {
    extract_u32_impl(array, col_name, Some(0))
}

fn extract_f64_impl(
    array: &dyn Array,
    col_name: &str,
    null_default: Option<f64>,
) -> PyResult<Vec<f64>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if let Some(default) = null_default {
        if array.data_type() == &DataType::Null {
            return Ok(vec![default; n]);
        }
    } else if check_non_null_numeric(array, col_name)? {
        return Ok(Vec::new());
    }

    match array.data_type() {
        DataType::Float64 => map_primitive::<Float64Type, _, _>(array, "Float64", null_default, Ok),
        DataType::Float32 => {
            map_primitive::<Float32Type, _, _>(array, "Float32", null_default, |v| Ok(f64::from(v)))
        }
        DataType::Int64 => {
            map_primitive::<Int64Type, _, _>(array, "Int64", null_default, |v| Ok(v as f64))
        }
        DataType::Int32 => {
            map_primitive::<Int32Type, _, _>(array, "Int32", null_default, |v| Ok(f64::from(v)))
        }
        DataType::Int16 => {
            map_primitive::<Int16Type, _, _>(array, "Int16", null_default, |v| Ok(f64::from(v)))
        }
        DataType::UInt64 => {
            map_primitive::<UInt64Type, _, _>(array, "UInt64", null_default, |v| Ok(v as f64))
        }
        DataType::UInt32 => {
            map_primitive::<UInt32Type, _, _>(array, "UInt32", null_default, |v| Ok(f64::from(v)))
        }
        DataType::UInt16 => {
            map_primitive::<UInt16Type, _, _>(array, "UInt16", null_default, |v| Ok(f64::from(v)))
        }
        DataType::UInt8 => {
            map_primitive::<UInt8Type, _, _>(array, "UInt8", null_default, |v| Ok(f64::from(v)))
        }
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects numeric type, got {other:?}"
        ))),
    }
}

/// Extract a non-null numeric column (float or integer) as `Vec<f64>`.
pub fn extract_f64_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<f64>> {
    extract_f64_impl(array, col_name, None)
}

/// Extract a nullable numeric column as `Vec<f64>`, mapping Arrow nulls to `f64::NAN`.
pub fn extract_f64_nullable_as_nan(array: &dyn Array, col_name: &str) -> PyResult<Vec<f64>> {
    extract_f64_impl(array, col_name, Some(f64::NAN))
}

/// Extract a boolean column as `Vec<bool>` (nulls treated as `false`).
pub fn extract_bool_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<bool>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if array.data_type() == &DataType::Null {
        return Ok(vec![false; n]);
    }
    let arr = array
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "column '{col_name}' expects Boolean type, got {:?}",
                array.data_type()
            ))
        })?;
    Ok((0..n).map(|i| arr.is_valid(i) && arr.value(i)).collect())
}

/// Returns `true` if the Arrow array has a floating-point data type (`Float32` or `Float64`).
#[inline]
pub fn is_float_array(array: &dyn Array) -> bool {
    matches!(array.data_type(), DataType::Float32 | DataType::Float64)
}

// ============================================================================
// Embedding Matrix Extraction (Zero-Copy FixedSizeList + List / LargeList)
// ============================================================================

/// Zero-copy borrowed or owned flat numeric buffer backing a row-major embedding matrix.
#[derive(Debug)]
pub enum FlatBuffer<P: ArrowPrimitiveType> {
    /// Zero-copy slice into an Arrow [`PrimitiveArray<P>`] backing a `FixedSizeList`.
    Borrowed {
        /// Retained reference to the backing Arrow buffer array.
        array: Arc<PrimitiveArray<P>>,
        /// Start element offset.
        start: usize,
        /// End element offset (exclusive).
        end: usize,
    },
    /// Contiguous owned buffer (constructed for `List`/`LargeList` or remapped embeddings).
    Owned(Vec<P::Native>),
}

impl<P: ArrowPrimitiveType> FlatBuffer<P> {
    /// Borrow the contiguous flat slice.
    #[inline]
    pub fn as_slice(&self) -> &[P::Native] {
        match self {
            Self::Borrowed { array, start, end } => &array.values().as_ref()[*start..*end],
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn remap_to_nodes(
        &self,
        dim: usize,
        valid_mask: Option<&[bool]>,
        row_nodes: &[NodeId],
        unique_len: usize,
        zero: P::Native,
    ) -> (Self, Vec<bool>) {
        let src = self.as_slice();
        let mut out = vec![zero; unique_len * dim];
        let mut out_valid = vec![false; unique_len];
        for (row_idx, &node) in row_nodes.iter().enumerate() {
            let is_ok = valid_mask.is_none_or(|m| m[row_idx]);
            let dst_idx = node as usize;
            if is_ok {
                let s = row_idx * dim;
                let d = dst_idx * dim;
                out[d..d + dim].copy_from_slice(&src[s..s + dim]);
                out_valid[dst_idx] = true;
            }
        }
        (Self::Owned(out), out_valid)
    }
}

/// Extracted contiguous row-major embedding matrix supporting both `f32` and `f64`.
#[derive(Debug)]
pub enum ExtractedEmbeddings {
    /// `f32` embedding matrix (`data.as_slice().len() == n_items * dim`).
    F32 {
        /// Flat row-major data (zero-copy for `FixedSizeList<Float32>`).
        data: FlatBuffer<Float32Type>,
        /// Embedding dimensionality `d`.
        dim: usize,
        /// Optional per-row validity mask (`false` for null rows or rows with null coordinates).
        valid_mask: Option<Vec<bool>>,
    },
    /// `f64` embedding matrix (`data.as_slice().len() == n_items * dim`).
    F64 {
        /// Flat row-major data (zero-copy for `FixedSizeList<Float64>`).
        data: FlatBuffer<Float64Type>,
        /// Embedding dimensionality `d`.
        dim: usize,
        /// Optional per-row validity mask (`false` for null rows or rows with null coordinates).
        valid_mask: Option<Vec<bool>>,
    },
}

impl ExtractedEmbeddings {
    /// Embedding dimensionality `d`.
    #[inline]
    pub fn dim(&self) -> usize {
        match self {
            Self::F32 { dim, .. } | Self::F64 { dim, .. } => *dim,
        }
    }

    /// Number of embedding rows.
    #[inline]
    pub fn num_items(&self) -> usize {
        match self {
            Self::F32 { data, dim, .. } => data.as_slice().len().checked_div(*dim).unwrap_or(0),
            Self::F64 { data, dim, .. } => data.as_slice().len().checked_div(*dim).unwrap_or(0),
        }
    }

    /// Remap rows onto dense `unique_len` node indices (used only when duplicate `emb_paper_id`s
    /// were supplied; unique inputs keep the zero-copy borrowed buffer directly).
    pub fn remap_to_nodes(self, row_nodes: &[NodeId], unique_len: usize) -> Self {
        match self {
            Self::F32 {
                data,
                dim,
                valid_mask,
            } => {
                let (remapped, out_valid) =
                    data.remap_to_nodes(dim, valid_mask.as_deref(), row_nodes, unique_len, 0.0);
                Self::F32 {
                    data: remapped,
                    dim,
                    valid_mask: Some(out_valid),
                }
            }
            Self::F64 {
                data,
                dim,
                valid_mask,
            } => {
                let (remapped, out_valid) =
                    data.remap_to_nodes(dim, valid_mask.as_deref(), row_nodes, unique_len, 0.0);
                Self::F64 {
                    data: remapped,
                    dim,
                    valid_mask: Some(out_valid),
                }
            }
        }
    }
}

fn borrow_fixed_size_child<P: ArrowPrimitiveType>(
    child: &dyn Array,
    type_name: &str,
    start: usize,
    end: usize,
) -> PyResult<FlatBuffer<P>> {
    let typed = downcast_primitive::<P>(child, type_name)?.clone();
    Ok(FlatBuffer::Borrowed {
        array: Arc::new(typed),
        start,
        end,
    })
}

fn extract_variable_list_typed<P, FValid, FBounds>(
    n: usize,
    dim: usize,
    is_valid: FValid,
    bounds: FBounds,
    child: &dyn Array,
    type_name: &str,
    zero: P::Native,
) -> PyResult<(FlatBuffer<P>, Option<Vec<bool>>)>
where
    P: ArrowPrimitiveType,
    FValid: Fn(usize) -> bool,
    FBounds: Fn(usize) -> (usize, usize),
{
    let typed = downcast_primitive::<P>(child, type_name)?;
    let vals = typed.values().as_ref();
    let child_has_nulls = child.null_count() > 0;
    let mut flat = vec![zero; n * dim];
    let mut valid_mask = vec![false; n];
    let mut all_valid = true;

    for (i, slot) in valid_mask.iter_mut().enumerate() {
        if !is_valid(i) {
            all_valid = false;
            continue;
        }
        let (s, e) = bounds(i);
        if e - s != dim {
            all_valid = false;
            continue;
        }
        if child_has_nulls && (s..e).any(|idx| !child.is_valid(idx)) {
            all_valid = false;
            continue;
        }
        flat[i * dim..(i + 1) * dim].copy_from_slice(&vals[s..e]);
        *slot = true;
    }

    Ok((
        FlatBuffer::Owned(flat),
        if all_valid { None } else { Some(valid_mask) },
    ))
}

/// Extract an embedding matrix from `FixedSizeList<Float32/Float64>`, `List<Float32/Float64>`,
/// or `LargeList<Float32/Float64>`.
///
/// `FixedSizeList` columns use a zero-copy slice directly over the underlying Arrow value buffer.
pub fn extract_embedding_matrix(array: &ArrayRef, col_name: &str) -> PyResult<ExtractedEmbeddings> {
    let n = array.len();
    match array.data_type() {
        DataType::FixedSizeList(item_field, size) => {
            if *size <= 0 {
                return Err(PyValueError::new_err(format!(
                    "embedding column '{col_name}' must have fixed list length > 0, got {size}"
                )));
            }
            let dim = *size as usize;
            let list = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast FixedSizeListArray"))?;
            let child = list.values();
            let start = list.offset() * dim;
            let end = start + n * dim;

            let valid_mask = if list.null_count() == 0 && child.null_count() == 0 {
                None
            } else {
                let mut mask = vec![true; n];
                for (i, slot) in mask.iter_mut().enumerate() {
                    if !list.is_valid(i) {
                        *slot = false;
                        continue;
                    }
                    if child.null_count() > 0 {
                        let row_start = start + i * dim;
                        if (0..dim).any(|j| !child.is_valid(row_start + j)) {
                            *slot = false;
                        }
                    }
                }
                Some(mask)
            };

            match item_field.data_type() {
                DataType::Float32 => Ok(ExtractedEmbeddings::F32 {
                    data: borrow_fixed_size_child::<Float32Type>(
                        child.as_ref(),
                        "Float32",
                        start,
                        end,
                    )?,
                    dim,
                    valid_mask,
                }),
                DataType::Float64 => Ok(ExtractedEmbeddings::F64 {
                    data: borrow_fixed_size_child::<Float64Type>(
                        child.as_ref(),
                        "Float64",
                        start,
                        end,
                    )?,
                    dim,
                    valid_mask,
                }),
                other => Err(PyValueError::new_err(format!(
                    "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
                ))),
            }
        }
        DataType::List(item_field) => {
            let list = array
                .as_any()
                .downcast_ref::<ListArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast ListArray"))?;
            let offsets = list.value_offsets();
            extract_variable_list_embeddings(
                n,
                |i| list.is_valid(i),
                |i| (offsets[i] as usize, offsets[i + 1] as usize),
                list.values().as_ref(),
                item_field.data_type(),
                col_name,
            )
        }
        DataType::LargeList(item_field) => {
            let list = array
                .as_any()
                .downcast_ref::<LargeListArray>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast LargeListArray"))?;
            let offsets = list.value_offsets();
            extract_variable_list_embeddings(
                n,
                |i| list.is_valid(i),
                |i| (offsets[i] as usize, offsets[i + 1] as usize),
                list.values().as_ref(),
                item_field.data_type(),
                col_name,
            )
        }
        DataType::Null if n == 0 => Ok(ExtractedEmbeddings::F32 {
            data: FlatBuffer::Owned(Vec::new()),
            dim: 1,
            valid_mask: None,
        }),
        other => Err(PyValueError::new_err(format!(
            "embedding column '{col_name}' expects FixedSizeList, List, or LargeList of Float32/Float64, got {other:?}"
        ))),
    }
}

fn extract_variable_list_embeddings<FValid, FBounds>(
    n: usize,
    is_valid: FValid,
    bounds: FBounds,
    child: &dyn Array,
    item_dt: &DataType,
    col_name: &str,
) -> PyResult<ExtractedEmbeddings>
where
    FValid: Fn(usize) -> bool,
    FBounds: Fn(usize) -> (usize, usize),
{
    let empty_or_invalid = |len: usize, mask: Option<Vec<bool>>| match item_dt {
        DataType::Float32 => Ok(ExtractedEmbeddings::F32 {
            data: FlatBuffer::Owned(vec![0.0_f32; len]),
            dim: 1,
            valid_mask: mask,
        }),
        DataType::Float64 => Ok(ExtractedEmbeddings::F64 {
            data: FlatBuffer::Owned(vec![0.0_f64; len]),
            dim: 1,
            valid_mask: mask,
        }),
        other => Err(PyValueError::new_err(format!(
            "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
        ))),
    };

    if n == 0 {
        return empty_or_invalid(0, None);
    }

    let mut inferred_dim: Option<usize> = None;
    for i in 0..n {
        if !is_valid(i) {
            continue;
        }
        let (s, e) = bounds(i);
        let row_len = e - s;
        if row_len == 0 {
            continue;
        }
        if let Some(d) = inferred_dim {
            if row_len != d {
                return Err(PyValueError::new_err(format!(
                    "embedding column '{col_name}' has inconsistent vector length at row {i}: expected {d}, got {row_len}"
                )));
            }
        } else {
            inferred_dim = Some(row_len);
        }
    }

    let Some(dim) = inferred_dim else {
        return empty_or_invalid(n, Some(vec![false; n]));
    };

    match item_dt {
        DataType::Float32 => {
            let (data, valid_mask) = extract_variable_list_typed::<Float32Type, _, _>(
                n, dim, is_valid, bounds, child, "Float32", 0.0,
            )?;
            Ok(ExtractedEmbeddings::F32 {
                data,
                dim,
                valid_mask,
            })
        }
        DataType::Float64 => {
            let (data, valid_mask) = extract_variable_list_typed::<Float64Type, _, _>(
                n, dim, is_valid, bounds, child, "Float64", 0.0,
            )?;
            Ok(ExtractedEmbeddings::F64 {
                data,
                dim,
                valid_mask,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
        ))),
    }
}

// ============================================================================
// O(N + E) CSR Grouping Helpers
// ============================================================================

/// Group flat `(entity_nodes, values)` entries into CSR `(offsets, grouped_values)` in $O(N + E)$
/// time, preserving the original relative order of entries within each entity.
pub fn group_by_node<T: Copy + Default>(
    num_entities: usize,
    entity_nodes: &[NodeId],
    values: &[T],
) -> (Vec<u64>, Vec<T>) {
    debug_assert_eq!(entity_nodes.len(), values.len());
    let mut offsets = vec![0_u64; num_entities + 1];
    for &e in entity_nodes {
        offsets[e as usize + 1] += 1;
    }
    for i in 1..=num_entities {
        offsets[i] += offsets[i - 1];
    }
    let total = offsets[num_entities] as usize;
    let mut grouped = vec![T::default(); total];
    let mut write_pos: Vec<usize> = offsets[..num_entities]
        .iter()
        .map(|&o| o as usize)
        .collect();
    for (&e, &v) in entity_nodes.iter().zip(values.iter()) {
        let idx = e as usize;
        let pos = write_pos[idx];
        grouped[pos] = v;
        write_pos[idx] = pos + 1;
    }
    (offsets, grouped)
}

/// Group flat entity indices `0..entity_nodes.len()` into CSR `(offsets, row_indices)` in
/// $O(N + E)$ time, preserving relative order within each entity.
pub fn group_indices_by_node(
    num_entities: usize,
    entity_nodes: &[NodeId],
) -> (Vec<u64>, Vec<usize>) {
    let mut offsets = vec![0_u64; num_entities + 1];
    for &e in entity_nodes {
        offsets[e as usize + 1] += 1;
    }
    for i in 1..=num_entities {
        offsets[i] += offsets[i - 1];
    }
    let total = offsets[num_entities] as usize;
    let mut indices = vec![0_usize; total];
    let mut write_pos: Vec<usize> = offsets[..num_entities]
        .iter()
        .map(|&o| o as usize)
        .collect();
    for (row_idx, &e) in entity_nodes.iter().enumerate() {
        let idx = e as usize;
        let pos = write_pos[idx];
        indices[pos] = row_idx;
        write_pos[idx] = pos + 1;
    }
    (offsets, indices)
}

// ============================================================================
// Arrow Output Builders & PyTable Helpers
// ============================================================================

fn primitive_vec_to_array<P: ArrowPrimitiveType>(values: Vec<P::Native>) -> ArrayRef {
    Arc::new(PrimitiveArray::<P>::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<u8>` into a non-null `UInt8` [`ArrayRef`].
pub fn u8_vec_to_array(values: Vec<u8>) -> ArrayRef {
    primitive_vec_to_array::<UInt8Type>(values)
}

/// Wrap `Vec<u32>` into a non-null `UInt32` [`ArrayRef`].
pub fn u32_vec_to_array(values: Vec<u32>) -> ArrayRef {
    primitive_vec_to_array::<UInt32Type>(values)
}

/// Wrap `Vec<Option<u32>>` into a nullable `UInt32` [`ArrayRef`].
pub fn opt_u32_vec_to_array(values: Vec<Option<u32>>) -> ArrayRef {
    Arc::new(UInt32Array::from(values))
}

/// Wrap `Vec<u64>` into a non-null `UInt64` [`ArrayRef`].
pub fn u64_vec_to_array(values: Vec<u64>) -> ArrayRef {
    primitive_vec_to_array::<UInt64Type>(values)
}

/// Wrap `Vec<i16>` into a non-null `Int16` [`ArrayRef`].
pub fn i16_vec_to_array(values: Vec<i16>) -> ArrayRef {
    primitive_vec_to_array::<Int16Type>(values)
}

/// Wrap `Vec<Option<i16>>` into a nullable `Int16` [`ArrayRef`].
pub fn opt_i16_vec_to_array(values: Vec<Option<i16>>) -> ArrayRef {
    Arc::new(Int16Array::from(values))
}

/// Wrap `Vec<i16>` into a nullable `Int16` [`ArrayRef`], mapping [`MISSING_YEAR`] to Arrow null.
pub fn i16_vec_missing_to_null_array(values: Vec<i16>) -> ArrayRef {
    if values.iter().all(|&y| y != MISSING_YEAR) {
        return i16_vec_to_array(values);
    }
    let nulls = NullBuffer::from_iter(values.iter().map(|&y| y != MISSING_YEAR));
    Arc::new(Int16Array::new(ScalarBuffer::from(values), Some(nulls)))
}

/// Wrap `Vec<bool>` into a non-null `Boolean` [`ArrayRef`].
pub fn bool_vec_to_array(values: Vec<bool>) -> ArrayRef {
    Arc::new(BooleanArray::from(values))
}

/// Wrap `Vec<Option<bool>>` into a nullable `Boolean` [`ArrayRef`].
pub fn opt_bool_vec_to_array(values: Vec<Option<bool>>) -> ArrayRef {
    Arc::new(BooleanArray::from(values))
}

/// Wrap `Vec<f64>` into a non-null `Float64` [`ArrayRef`] without copying.
pub fn f64_vec_to_array(values: Vec<f64>) -> ArrayRef {
    primitive_vec_to_array::<Float64Type>(values)
}

/// Wrap `Vec<f64>` into a nullable `Float64` [`ArrayRef`] mapping `f64::NAN` to Arrow null
/// (zero-copy over the `Vec<f64>` values buffer).
pub fn f64_vec_nan_to_null_array(values: Vec<f64>) -> ArrayRef {
    if values.iter().all(|v| !v.is_nan()) {
        return f64_vec_to_array(values);
    }
    let nulls = NullBuffer::from_iter(values.iter().map(|v| !v.is_nan()));
    Arc::new(Float64Array::new(ScalarBuffer::from(values), Some(nulls)))
}

/// Wrap `Vec<Option<f64>>` into a nullable `Float64` [`ArrayRef`], mapping `None` and `NaN` to null.
pub fn opt_f64_vec_to_array(values: Vec<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from_iter(
        values.into_iter().map(|opt| opt.filter(|v| !v.is_nan())),
    ))
}

/// Build a [`PyTable`] from named `(column_name, array, nullable)` descriptors.
pub fn build_py_table(columns: Vec<(&str, ArrayRef, bool)>) -> PyResult<PyTable> {
    let mut fields = Vec::with_capacity(columns.len());
    let mut arrays = Vec::with_capacity(columns.len());
    for (name, arr, nullable) in columns {
        fields.push(Field::new(name, arr.data_type().clone(), nullable));
        arrays.push(arr);
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).map_err(arrow_err_to_py)?;
    PyTable::try_new(vec![batch], schema)
}

/// Wrap Arrow [`RecordBatch`] chunks and [`SchemaRef`] into a zero-copy [`PyTable`].
pub fn batches_to_py_table(schema: SchemaRef, batches: Vec<RecordBatch>) -> PyResult<PyTable> {
    PyTable::try_new(batches, schema)
}
