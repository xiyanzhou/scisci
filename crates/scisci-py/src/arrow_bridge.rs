//! Zero-copy Apache Arrow C Data Interface bridge between Python (Polars / PyArrow) and Rust.
//!
//! Inputs use [`pyo3_arrow::input::AnyArray`] and [`pyo3_arrow::input::AnyRecordBatch`] so callers
//! can pass `polars.Series`, `polars.DataFrame`, `pyarrow.Array`, `pyarrow.ChunkedArray`,
//! `pyarrow.RecordBatch`, `pyarrow.Table`, or any object implementing the Arrow PyCapsule
//! Interface (`__arrow_c_array__` / `__arrow_c_stream__`) without copying buffers.
//!
//! Outputs return [`PyArray`], [`PyRecordBatch`], or [`PyTable`], which expose the Arrow PyCapsule
//! Interface directly to Polars (`pl.from_arrow(py_array)` for `Series`, `pl.DataFrame(py_table)`
//! for `DataFrame`) and `pyarrow` (`pa.array(...)`, `pa.table(...)`) with zero buffer copies.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int16Array,
    Int32Array, Int64Array, LargeListArray, LargeStringArray, LargeStringBuilder, ListArray,
    NullArray, PrimitiveArray, RecordBatch, StringArray, StringBuilder, StringViewArray,
    StringViewBuilder, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use arrow::buffer::{NullBuffer, ScalarBuffer};
use arrow::compute::concat;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Field, Schema, SchemaRef};
use pyo3::exceptions::{
    PyFileNotFoundError, PyIOError, PyOverflowError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3_arrow::input::{AnyArray, AnyRecordBatch};
use pyo3_arrow::{PyArray, PyRecordBatch, PyTable};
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

fn arrow_err_to_py(err: arrow::error::ArrowError) -> PyErr {
    PyRuntimeError::new_err(format!("Arrow error: {err}"))
}

// ============================================================================
// Raw Arrow Input Extraction & Zero-Copy Slice Borrowers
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
/// Arrays), this performs zero memory copies. Multi-chunk inputs are concatenated cleanly.
pub fn extract_contiguous_array(input: AnyArray) -> PyResult<(Arc<Field>, ArrayRef)> {
    let (field, mut chunks) = extract_array_chunks(input)?;
    match chunks.len() {
        0 => Ok((
            Arc::clone(&field),
            arrow::array::new_empty_array(field.data_type()),
        )),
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

fn downcast_non_null_slice<'a, T: ArrowPrimitiveType>(
    array: &'a dyn Array,
    expected: &DataType,
) -> PyResult<&'a [T::Native]> {
    if array.data_type() != expected {
        return Err(PyValueError::new_err(format!(
            "expected Arrow type {expected:?}, got {:?}",
            array.data_type()
        )));
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "expected non-null {expected:?} column, found {} nulls",
            array.null_count()
        )));
    }
    let typed = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .ok_or_else(|| PyValueError::new_err(format!("failed to downcast {expected:?} array")))?;
    Ok(typed.values().as_ref())
}

/// Borrow a zero-copy `&[u32]` slice from a non-null `UInt32` Arrow array.
pub fn as_u32_slice(array: &dyn Array) -> PyResult<&[u32]> {
    downcast_non_null_slice::<arrow::datatypes::UInt32Type>(array, &DataType::UInt32)
}

/// Borrow a zero-copy `&[u64]` slice from a non-null `UInt64` Arrow array.
pub fn as_u64_slice(array: &dyn Array) -> PyResult<&[u64]> {
    downcast_non_null_slice::<arrow::datatypes::UInt64Type>(array, &DataType::UInt64)
}

/// Borrow a zero-copy `&[i16]` slice from a non-null `Int16` Arrow array.
pub fn as_i16_slice(array: &dyn Array) -> PyResult<&[i16]> {
    downcast_non_null_slice::<arrow::datatypes::Int16Type>(array, &DataType::Int16)
}

/// Borrow a zero-copy `&[i32]` slice from a non-null `Int32` Arrow array.
pub fn as_i32_slice(array: &dyn Array) -> PyResult<&[i32]> {
    downcast_non_null_slice::<arrow::datatypes::Int32Type>(array, &DataType::Int32)
}

/// Borrow a zero-copy `&[i64]` slice from a non-null `Int64` Arrow array.
pub fn as_i64_slice(array: &dyn Array) -> PyResult<&[i64]> {
    downcast_non_null_slice::<arrow::datatypes::Int64Type>(array, &DataType::Int64)
}

/// Borrow a zero-copy `&[f64]` slice from a non-null `Float64` Arrow array.
pub fn as_f64_slice(array: &dyn Array) -> PyResult<&[f64]> {
    downcast_non_null_slice::<arrow::datatypes::Float64Type>(array, &DataType::Float64)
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

    fn latch_or_check_type(
        &mut self,
        array: &dyn Array,
        col_name: &str,
    ) -> PyResult<Option<IdArrowType>> {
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
        } else {
            self.arrow_type = Some(incoming);
        }
        Ok(Some(incoming))
    }

    /// Intern every element of a non-null Arrow ID column into dense `NodeId` values.
    pub fn intern_array(&mut self, array: &dyn Array, col_name: &str) -> PyResult<Vec<NodeId>> {
        let Some(id_type) = self.latch_or_check_type(array, col_name)? else {
            return Ok(Vec::new());
        };
        if array.null_count() > 0 {
            return Err(PyValueError::new_err(format!(
                "ID column '{col_name}' contains {} null values",
                array.null_count()
            )));
        }

        let len = array.len();
        let mut out = Vec::with_capacity(len);
        match id_type {
            IdArrowType::Utf8View => {
                let arr = array
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast StringViewArray"))?;
                for i in 0..len {
                    let id = self
                        .interner
                        .try_intern_str(arr.value(i))
                        .map_err(to_py_err)?;
                    out.push(id);
                }
            }
            IdArrowType::Utf8 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast StringArray"))?;
                for i in 0..len {
                    let id = self
                        .interner
                        .try_intern_str(arr.value(i))
                        .map_err(to_py_err)?;
                    out.push(id);
                }
            }
            IdArrowType::LargeUtf8 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast LargeStringArray"))?;
                for i in 0..len {
                    let id = self
                        .interner
                        .try_intern_str(arr.value(i))
                        .map_err(to_py_err)?;
                    out.push(id);
                }
            }
            IdArrowType::Int32 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast Int32Array"))?;
                for &v in arr.values().as_ref() {
                    let id = if v >= 0 {
                        self.interner.try_intern_u64(v as u64).map_err(to_py_err)?
                    } else {
                        self.interner
                            .try_intern_str(&v.to_string())
                            .map_err(to_py_err)?
                    };
                    out.push(id);
                }
            }
            IdArrowType::UInt32 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast UInt32Array"))?;
                for &v in arr.values().as_ref() {
                    let id = self
                        .interner
                        .try_intern_u64(u64::from(v))
                        .map_err(to_py_err)?;
                    out.push(id);
                }
            }
            IdArrowType::Int64 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast Int64Array"))?;
                for &v in arr.values().as_ref() {
                    let id = if v >= 0 {
                        self.interner.try_intern_u64(v as u64).map_err(to_py_err)?
                    } else {
                        self.interner
                            .try_intern_str(&v.to_string())
                            .map_err(to_py_err)?
                    };
                    out.push(id);
                }
            }
            IdArrowType::UInt64 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast UInt64Array"))?;
                for &v in arr.values().as_ref() {
                    let id = self.interner.try_intern_u64(v).map_err(to_py_err)?;
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Look up every element of a non-null Arrow ID column without inserting unknown IDs.
    pub fn lookup_array(&self, array: &dyn Array, col_name: &str) -> PyResult<Vec<Option<NodeId>>> {
        if array.is_empty() && array.data_type() == &DataType::Null {
            return Ok(Vec::new());
        }
        let id_type = IdArrowType::from_arrow(array.data_type(), col_name)?;
        if let Some(existing) = self.arrow_type {
            if existing.family() != id_type.family() {
                return Err(PyValueError::new_err(format!(
                    "incompatible ID column '{col_name}' type {id_type:?} for domain initialized with {existing:?}"
                )));
            }
        }
        if array.null_count() > 0 {
            return Err(PyValueError::new_err(format!(
                "ID column '{col_name}' contains {} null values",
                array.null_count()
            )));
        }

        let len = array.len();
        let mut out = Vec::with_capacity(len);
        match id_type {
            IdArrowType::Utf8View => {
                let arr = array
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast StringViewArray"))?;
                for i in 0..len {
                    out.push(self.interner.get_str(arr.value(i)));
                }
            }
            IdArrowType::Utf8 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast StringArray"))?;
                for i in 0..len {
                    out.push(self.interner.get_str(arr.value(i)));
                }
            }
            IdArrowType::LargeUtf8 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast LargeStringArray"))?;
                for i in 0..len {
                    out.push(self.interner.get_str(arr.value(i)));
                }
            }
            IdArrowType::Int32 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast Int32Array"))?;
                for &v in arr.values().as_ref() {
                    let hit = if v >= 0 {
                        self.interner.get_u64(v as u64)
                    } else {
                        self.interner.get_str(&v.to_string())
                    };
                    out.push(hit);
                }
            }
            IdArrowType::UInt32 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast UInt32Array"))?;
                for &v in arr.values().as_ref() {
                    out.push(self.interner.get_u64(u64::from(v)));
                }
            }
            IdArrowType::Int64 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast Int64Array"))?;
                for &v in arr.values().as_ref() {
                    let hit = if v >= 0 {
                        self.interner.get_u64(v as u64)
                    } else {
                        self.interner.get_str(&v.to_string())
                    };
                    out.push(hit);
                }
            }
            IdArrowType::UInt64 => {
                let arr = array
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| PyValueError::new_err("failed to downcast UInt64Array"))?;
                for &v in arr.values().as_ref() {
                    out.push(self.interner.get_u64(v));
                }
            }
        }
        Ok(out)
    }

    /// Materialize dense `NodeId` values back into an Arrow array preserving the original ID type.
    pub fn materialize(&self, nodes: &[NodeId]) -> PyResult<ArrayRef> {
        let Some(id_type) = self.arrow_type else {
            return Ok(Arc::new(NullArray::new(nodes.len())));
        };

        match id_type {
            IdArrowType::Utf8View => {
                let mut builder = StringViewBuilder::with_capacity(nodes.len());
                let mut buf = String::new();
                for &n in nodes {
                    buf.clear();
                    if !self.interner.write_resolved(n, &mut buf) {
                        return Err(PyRuntimeError::new_err(format!(
                            "failed to resolve NodeId {n}"
                        )));
                    }
                    builder.append_value(&buf);
                }
                Ok(Arc::new(builder.finish()))
            }
            IdArrowType::Utf8 => {
                let mut builder = StringBuilder::with_capacity(nodes.len(), nodes.len() * 8);
                let mut buf = String::new();
                for &n in nodes {
                    buf.clear();
                    if !self.interner.write_resolved(n, &mut buf) {
                        return Err(PyRuntimeError::new_err(format!(
                            "failed to resolve NodeId {n}"
                        )));
                    }
                    builder.append_value(&buf);
                }
                Ok(Arc::new(builder.finish()))
            }
            IdArrowType::LargeUtf8 => {
                let mut builder = LargeStringBuilder::with_capacity(nodes.len(), nodes.len() * 8);
                let mut buf = String::new();
                for &n in nodes {
                    buf.clear();
                    if !self.interner.write_resolved(n, &mut buf) {
                        return Err(PyRuntimeError::new_err(format!(
                            "failed to resolve NodeId {n}"
                        )));
                    }
                    builder.append_value(&buf);
                }
                Ok(Arc::new(builder.finish()))
            }
            IdArrowType::Int32 => {
                let mut out = Vec::with_capacity(nodes.len());
                for &n in nodes {
                    let v = match self.interner.resolve(n) {
                        Some(ExternalId::U64(u)) => i32::try_from(u).map_err(|_| {
                            PyOverflowError::new_err(format!("ID {u} overflows Int32"))
                        })?,
                        Some(ExternalId::Str(s)) => s.parse::<i32>().map_err(|_| {
                            PyRuntimeError::new_err(format!("cannot parse '{s}' as Int32"))
                        })?,
                        _ => {
                            return Err(PyRuntimeError::new_err(format!(
                                "failed to resolve NodeId {n} as Int32"
                            )))
                        }
                    };
                    out.push(v);
                }
                Ok(Arc::new(Int32Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::UInt32 => {
                let mut out = Vec::with_capacity(nodes.len());
                for &n in nodes {
                    let u = self.interner.resolve_u64(n).ok_or_else(|| {
                        PyRuntimeError::new_err(format!("failed to resolve NodeId {n} as UInt32"))
                    })?;
                    let v = u32::try_from(u).map_err(|_| {
                        PyOverflowError::new_err(format!("ID {u} overflows UInt32"))
                    })?;
                    out.push(v);
                }
                Ok(Arc::new(UInt32Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::Int64 => {
                let mut out = Vec::with_capacity(nodes.len());
                for &n in nodes {
                    let v = match self.interner.resolve(n) {
                        Some(ExternalId::U64(u)) => i64::try_from(u).map_err(|_| {
                            PyOverflowError::new_err(format!("ID {u} overflows Int64"))
                        })?,
                        Some(ExternalId::Str(s)) => s.parse::<i64>().map_err(|_| {
                            PyRuntimeError::new_err(format!("cannot parse '{s}' as Int64"))
                        })?,
                        _ => {
                            return Err(PyRuntimeError::new_err(format!(
                                "failed to resolve NodeId {n} as Int64"
                            )))
                        }
                    };
                    out.push(v);
                }
                Ok(Arc::new(Int64Array::new(ScalarBuffer::from(out), None)))
            }
            IdArrowType::UInt64 => {
                let mut out = Vec::with_capacity(nodes.len());
                for &n in nodes {
                    let u = self.interner.resolve_u64(n).ok_or_else(|| {
                        PyRuntimeError::new_err(format!("failed to resolve NodeId {n} as UInt64"))
                    })?;
                    out.push(u);
                }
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

/// Extract a non-null integer column as `Vec<i16>`.
pub fn extract_i16_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<i16>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::Int16 => Ok(as_i16_slice(array)?.to_vec()),
        DataType::Int32 => as_i32_slice(array)?
            .iter()
            .map(|&v| {
                i16::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                })
            })
            .collect(),
        DataType::Int64 => as_i64_slice(array)?
            .iter()
            .map(|&v| {
                i16::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                })
            })
            .collect(),
        DataType::UInt16 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt16Array"))?;
            arr.values()
                .iter()
                .map(|&v| {
                    i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })
                })
                .collect()
        }
        DataType::UInt32 => as_u32_slice(array)?
            .iter()
            .map(|&v| {
                i16::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                })
            })
            .collect(),
        DataType::UInt64 => as_u64_slice(array)?
            .iter()
            .map(|&v| {
                i16::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                })
            })
            .collect(),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a nullable integer year column as `Vec<i16>`, encoding Arrow nulls as [`MISSING_YEAR`].
pub fn extract_i16_nullable_as_missing(array: &dyn Array, col_name: &str) -> PyResult<Vec<i16>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if array.data_type() == &DataType::Null {
        return Ok(vec![MISSING_YEAR; n]);
    }
    if array.null_count() == 0 {
        return extract_i16_vec(array, col_name);
    }

    let mut out = Vec::with_capacity(n);
    match array.data_type() {
        DataType::Int16 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int16Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    arr.value(i)
                } else {
                    MISSING_YEAR
                });
            }
        }
        DataType::Int32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int32Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })?);
                } else {
                    out.push(MISSING_YEAR);
                }
            }
        }
        DataType::Int64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int64Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })?);
                } else {
                    out.push(MISSING_YEAR);
                }
            }
        }
        DataType::UInt16 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt16Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })?);
                } else {
                    out.push(MISSING_YEAR);
                }
            }
        }
        DataType::UInt32 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt32Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })?);
                } else {
                    out.push(MISSING_YEAR);
                }
            }
        }
        DataType::UInt64 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt64Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(i16::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i16"))
                    })?);
                } else {
                    out.push(MISSING_YEAR);
                }
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "column '{col_name}' expects integer type, got {other:?}"
            )));
        }
    }
    Ok(out)
}

/// Extract a non-null integer column as `Vec<i32>`.
pub fn extract_i32_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<i32>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::Int32 => Ok(as_i32_slice(array)?.to_vec()),
        DataType::Int16 => Ok(as_i16_slice(array)?.iter().map(|&v| i32::from(v)).collect()),
        DataType::Int64 => as_i64_slice(array)?
            .iter()
            .map(|&v| {
                i32::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i32"))
                })
            })
            .collect(),
        DataType::UInt16 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt16Array"))?;
            Ok(arr.values().iter().map(|&v| i32::from(v)).collect())
        }
        DataType::UInt32 => as_u32_slice(array)?
            .iter()
            .map(|&v| {
                i32::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i32"))
                })
            })
            .collect(),
        DataType::UInt64 => as_u64_slice(array)?
            .iter()
            .map(|&v| {
                i32::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows i32"))
                })
            })
            .collect(),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a non-null non-negative integer column as `Vec<u32>`.
pub fn extract_u32_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<u32>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::UInt32 => Ok(as_u32_slice(array)?.to_vec()),
        DataType::UInt16 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt16Array"))?;
            Ok(arr.values().iter().map(|&v| u32::from(v)).collect())
        }
        DataType::UInt8 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt8Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt8Array"))?;
            Ok(arr.values().iter().map(|&v| u32::from(v)).collect())
        }
        DataType::Int16 => as_i16_slice(array)?
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
                })
            })
            .collect(),
        DataType::Int32 => as_i32_slice(array)?
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
                })
            })
            .collect(),
        DataType::Int64 => as_i64_slice(array)?
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("'{col_name}' value {v} out of range for u32"))
                })
            })
            .collect(),
        DataType::UInt64 => as_u64_slice(array)?
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    PyOverflowError::new_err(format!("'{col_name}' value {v} overflows u32"))
                })
            })
            .collect(),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a nullable non-negative integer column as `Vec<u32>`, mapping nulls to `0`.
pub fn extract_u32_nullable_as_zero(array: &dyn Array, col_name: &str) -> PyResult<Vec<u32>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if array.data_type() == &DataType::Null {
        return Ok(vec![0; n]);
    }
    if array.null_count() == 0 {
        return extract_u32_vec(array, col_name);
    }

    let mut out = Vec::with_capacity(n);
    match array.data_type() {
        DataType::UInt32 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt32Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) { arr.value(i) } else { 0 });
            }
        }
        DataType::Int32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int32Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(u32::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
                    })?);
                } else {
                    out.push(0);
                }
            }
        }
        DataType::Int64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int64Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(u32::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!("'{col_name}' value {v} out of u32 range"))
                    })?);
                } else {
                    out.push(0);
                }
            }
        }
        DataType::UInt64 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt64Array"))?;
            for i in 0..n {
                if arr.is_valid(i) {
                    let v = arr.value(i);
                    out.push(u32::try_from(v).map_err(|_| {
                        PyOverflowError::new_err(format!("'{col_name}' value {v} overflows u32"))
                    })?);
                } else {
                    out.push(0);
                }
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "column '{col_name}' expects integer type, got {other:?}"
            )));
        }
    }
    Ok(out)
}

/// Extract a non-null non-negative integer column as `Vec<u64>`.
pub fn extract_u64_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<u64>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::UInt64 => Ok(as_u64_slice(array)?.to_vec()),
        DataType::UInt32 => Ok(as_u32_slice(array)?.iter().map(|&v| u64::from(v)).collect()),
        DataType::Int32 => as_i32_slice(array)?
            .iter()
            .map(|&v| {
                u64::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
                })
            })
            .collect(),
        DataType::Int64 => as_i64_slice(array)?
            .iter()
            .map(|&v| {
                u64::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("'{col_name}' must be non-negative, got {v}"))
                })
            })
            .collect(),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects integer type, got {other:?}"
        ))),
    }
}

/// Extract a non-null numeric column as `Vec<f32>`.
pub fn extract_f32_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<f32>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::Float32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float32Array"))?;
            Ok(arr.values().as_ref().to_vec())
        }
        DataType::Float64 => Ok(as_f64_slice(array)?.iter().map(|&v| v as f32).collect()),
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects Float32 or Float64, got {other:?}"
        ))),
    }
}

/// Extract a non-null numeric column (float or integer) as `Vec<f64>`.
pub fn extract_f64_vec(array: &dyn Array, col_name: &str) -> PyResult<Vec<f64>> {
    if array.is_empty() && array.data_type() == &DataType::Null {
        return Ok(Vec::new());
    }
    if array.null_count() > 0 {
        return Err(PyValueError::new_err(format!(
            "column '{col_name}' contains {} null values",
            array.null_count()
        )));
    }
    match array.data_type() {
        DataType::Float64 => Ok(as_f64_slice(array)?.to_vec()),
        DataType::Float32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float32Array"))?;
            Ok(arr.values().iter().map(|&v| f64::from(v)).collect())
        }
        DataType::Int64 => Ok(as_i64_slice(array)?.iter().map(|&v| v as f64).collect()),
        DataType::Int32 => Ok(as_i32_slice(array)?.iter().map(|&v| f64::from(v)).collect()),
        DataType::Int16 => Ok(as_i16_slice(array)?.iter().map(|&v| f64::from(v)).collect()),
        DataType::UInt64 => Ok(as_u64_slice(array)?.iter().map(|&v| v as f64).collect()),
        DataType::UInt32 => Ok(as_u32_slice(array)?.iter().map(|&v| f64::from(v)).collect()),
        DataType::UInt16 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt16Array"))?;
            Ok(arr.values().iter().map(|&v| f64::from(v)).collect())
        }
        other => Err(PyValueError::new_err(format!(
            "column '{col_name}' expects numeric type, got {other:?}"
        ))),
    }
}

/// Extract a nullable numeric column as `Vec<f64>`, mapping Arrow nulls to `f64::NAN`.
pub fn extract_f64_nullable_as_nan(array: &dyn Array, col_name: &str) -> PyResult<Vec<f64>> {
    let n = array.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if array.data_type() == &DataType::Null {
        return Ok(vec![f64::NAN; n]);
    }
    if array.null_count() == 0 {
        return extract_f64_vec(array, col_name);
    }

    let mut out = Vec::with_capacity(n);
    match array.data_type() {
        DataType::Float64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float64Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    arr.value(i)
                } else {
                    f64::NAN
                });
            }
        }
        DataType::Float32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float32Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    f64::from(arr.value(i))
                } else {
                    f64::NAN
                });
            }
        }
        DataType::Int64 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int64Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    arr.value(i) as f64
                } else {
                    f64::NAN
                });
            }
        }
        DataType::Int32 => {
            let arr = array
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Int32Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    f64::from(arr.value(i))
                } else {
                    f64::NAN
                });
            }
        }
        DataType::UInt64 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt64Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    arr.value(i) as f64
                } else {
                    f64::NAN
                });
            }
        }
        DataType::UInt32 => {
            let arr = array
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast UInt32Array"))?;
            for i in 0..n {
                out.push(if arr.is_valid(i) {
                    f64::from(arr.value(i))
                } else {
                    f64::NAN
                });
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "column '{col_name}' expects numeric type, got {other:?}"
            )));
        }
    }
    Ok(out)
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

/// Zero-copy borrowed or owned flat `f32` embedding buffer.
#[derive(Debug)]
pub enum FlatF32 {
    /// Zero-copy slice into an Arrow [`Float32Array`] backing a `FixedSizeList<Float32>`.
    Borrowed {
        /// Retained reference to the backing Arrow buffer array.
        array: Arc<Float32Array>,
        /// Start element offset.
        start: usize,
        /// End element offset (exclusive).
        end: usize,
    },
    /// Contiguous owned buffer (constructed for `List`/`LargeList` or remapped embeddings).
    Owned(Vec<f32>),
}

impl FlatF32 {
    /// Borrow the contiguous flat `f32` slice.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        match self {
            Self::Borrowed { array, start, end } => &array.values().as_ref()[*start..*end],
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Zero-copy borrowed or owned flat `f64` embedding buffer.
#[derive(Debug)]
pub enum FlatF64 {
    /// Zero-copy slice into an Arrow [`Float64Array`] backing a `FixedSizeList<Float64>`.
    Borrowed {
        /// Retained reference to the backing Arrow buffer array.
        array: Arc<Float64Array>,
        /// Start element offset.
        start: usize,
        /// End element offset (exclusive).
        end: usize,
    },
    /// Contiguous owned buffer (constructed for `List`/`LargeList` or remapped embeddings).
    Owned(Vec<f64>),
}

impl FlatF64 {
    /// Borrow the contiguous flat `f64` slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed { array, start, end } => &array.values().as_ref()[*start..*end],
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Extracted contiguous row-major embedding matrix supporting both `f32` and `f64`.
#[derive(Debug)]
pub enum ExtractedEmbeddings {
    /// `f32` embedding matrix (`data.as_slice().len() == n_items * dim`).
    F32 {
        /// Flat row-major data (zero-copy for `FixedSizeList<Float32>`).
        data: FlatF32,
        /// Embedding dimensionality `d`.
        dim: usize,
        /// Optional per-row validity mask (`false` for null rows or rows with null coordinates).
        valid_mask: Option<Vec<bool>>,
    },
    /// `f64` embedding matrix (`data.as_slice().len() == n_items * dim`).
    F64 {
        /// Flat row-major data (zero-copy for `FixedSizeList<Float64>`).
        data: FlatF64,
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
        let dim = self.dim();
        match self {
            Self::F32 {
                data, valid_mask, ..
            } => {
                let src = data.as_slice();
                let mut out = vec![0.0_f32; unique_len * dim];
                let mut out_valid = vec![false; unique_len];
                for (row_idx, &node) in row_nodes.iter().enumerate() {
                    let is_ok = valid_mask.as_ref().is_none_or(|m| m[row_idx]);
                    let dst_idx = node as usize;
                    if is_ok {
                        let s = row_idx * dim;
                        let d = dst_idx * dim;
                        out[d..d + dim].copy_from_slice(&src[s..s + dim]);
                        out_valid[dst_idx] = true;
                    }
                }
                Self::F32 {
                    data: FlatF32::Owned(out),
                    dim,
                    valid_mask: Some(out_valid),
                }
            }
            Self::F64 {
                data, valid_mask, ..
            } => {
                let src = data.as_slice();
                let mut out = vec![0.0_f64; unique_len * dim];
                let mut out_valid = vec![false; unique_len];
                for (row_idx, &node) in row_nodes.iter().enumerate() {
                    let is_ok = valid_mask.as_ref().is_none_or(|m| m[row_idx]);
                    let dst_idx = node as usize;
                    if is_ok {
                        let s = row_idx * dim;
                        let d = dst_idx * dim;
                        out[d..d + dim].copy_from_slice(&src[s..s + dim]);
                        out_valid[dst_idx] = true;
                    }
                }
                Self::F64 {
                    data: FlatF64::Owned(out),
                    dim,
                    valid_mask: Some(out_valid),
                }
            }
        }
    }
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
                        for j in 0..dim {
                            if !child.is_valid(row_start + j) {
                                *slot = false;
                                break;
                            }
                        }
                    }
                }
                Some(mask)
            };

            match item_field.data_type() {
                DataType::Float32 => {
                    let f32_arr = child
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .ok_or_else(|| PyValueError::new_err("failed to downcast Float32Array"))?
                        .clone();
                    Ok(ExtractedEmbeddings::F32 {
                        data: FlatF32::Borrowed {
                            array: Arc::new(f32_arr),
                            start,
                            end,
                        },
                        dim,
                        valid_mask,
                    })
                }
                DataType::Float64 => {
                    let f64_arr = child
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| PyValueError::new_err("failed to downcast Float64Array"))?
                        .clone();
                    Ok(ExtractedEmbeddings::F64 {
                        data: FlatF64::Borrowed {
                            array: Arc::new(f64_arr),
                            start,
                            end,
                        },
                        dim,
                        valid_mask,
                    })
                }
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
            let child = list.values();
            extract_variable_list_embeddings(
                n,
                |i| list.is_valid(i),
                |i| (offsets[i] as usize, offsets[i + 1] as usize),
                child.as_ref(),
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
            let child = list.values();
            extract_variable_list_embeddings(
                n,
                |i| list.is_valid(i),
                |i| (offsets[i] as usize, offsets[i + 1] as usize),
                child.as_ref(),
                item_field.data_type(),
                col_name,
            )
        }
        DataType::Null if n == 0 => Ok(ExtractedEmbeddings::F32 {
            data: FlatF32::Owned(Vec::new()),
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
    if n == 0 {
        return match item_dt {
            DataType::Float32 => Ok(ExtractedEmbeddings::F32 {
                data: FlatF32::Owned(Vec::new()),
                dim: 1,
                valid_mask: None,
            }),
            DataType::Float64 => Ok(ExtractedEmbeddings::F64 {
                data: FlatF64::Owned(Vec::new()),
                dim: 1,
                valid_mask: None,
            }),
            other => Err(PyValueError::new_err(format!(
                "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
            ))),
        };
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

    // All rows are null or empty -> emit dummy dim=1 all-invalid matrix.
    let Some(dim) = inferred_dim else {
        let mask = Some(vec![false; n]);
        return match item_dt {
            DataType::Float32 => Ok(ExtractedEmbeddings::F32 {
                data: FlatF32::Owned(vec![0.0_f32; n]),
                dim: 1,
                valid_mask: mask,
            }),
            DataType::Float64 => Ok(ExtractedEmbeddings::F64 {
                data: FlatF64::Owned(vec![0.0_f64; n]),
                dim: 1,
                valid_mask: mask,
            }),
            other => Err(PyValueError::new_err(format!(
                "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
            ))),
        };
    };

    let child_has_nulls = child.null_count() > 0;
    let mut valid_mask = vec![false; n];
    let mut all_valid = true;

    match item_dt {
        DataType::Float32 => {
            let f32_arr = child
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float32Array"))?;
            let vals = f32_arr.values().as_ref();
            let mut flat = vec![0.0_f32; n * dim];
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
            Ok(ExtractedEmbeddings::F32 {
                data: FlatF32::Owned(flat),
                dim,
                valid_mask: if all_valid { None } else { Some(valid_mask) },
            })
        }
        DataType::Float64 => {
            let f64_arr = child
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| PyValueError::new_err("failed to downcast Float64Array"))?;
            let vals = f64_arr.values().as_ref();
            let mut flat = vec![0.0_f64; n * dim];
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
            Ok(ExtractedEmbeddings::F64 {
                data: FlatF64::Owned(flat),
                dim,
                valid_mask: if all_valid { None } else { Some(valid_mask) },
            })
        }
        other => Err(PyValueError::new_err(format!(
            "embedding column '{col_name}' expects Float32 or Float64 elements, got {other:?}"
        ))),
    }
}

// ============================================================================
// O(N + E) CSR Grouping Helper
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

/// Wrap `Vec<u8>` into a non-null `UInt8` [`ArrayRef`].
pub fn u8_vec_to_array(values: Vec<u8>) -> ArrayRef {
    Arc::new(UInt8Array::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<u32>` into a non-null `UInt32` [`ArrayRef`].
pub fn u32_vec_to_array(values: Vec<u32>) -> ArrayRef {
    Arc::new(UInt32Array::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<Option<u32>>` into a nullable `UInt32` [`ArrayRef`].
pub fn opt_u32_vec_to_array(values: Vec<Option<u32>>) -> ArrayRef {
    Arc::new(UInt32Array::from(values))
}

/// Wrap `Vec<u64>` into a non-null `UInt64` [`ArrayRef`].
pub fn u64_vec_to_array(values: Vec<u64>) -> ArrayRef {
    Arc::new(UInt64Array::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<i16>` into a non-null `Int16` [`ArrayRef`].
pub fn i16_vec_to_array(values: Vec<i16>) -> ArrayRef {
    Arc::new(Int16Array::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<Option<i16>>` into a nullable `Int16` [`ArrayRef`].
pub fn opt_i16_vec_to_array(values: Vec<Option<i16>>) -> ArrayRef {
    Arc::new(Int16Array::from(values))
}

/// Wrap `Vec<i16>` into a nullable `Int16` [`ArrayRef`], mapping [`MISSING_YEAR`] to Arrow null.
pub fn i16_vec_missing_to_null_array(values: Vec<i16>) -> ArrayRef {
    if values.iter().all(|&y| y != MISSING_YEAR) {
        return Arc::new(Int16Array::new(ScalarBuffer::from(values), None));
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
    Arc::new(Float64Array::new(ScalarBuffer::from(values), None))
}

/// Wrap `Vec<f64>` into a nullable `Float64` [`ArrayRef`] mapping `f64::NAN` to Arrow null
/// (zero-copy over the `Vec<f64>` values buffer).
pub fn f64_vec_nan_to_null_array(values: Vec<f64>) -> ArrayRef {
    if values.iter().all(|v| !v.is_nan()) {
        return Arc::new(Float64Array::new(ScalarBuffer::from(values), None));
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

/// Wrap an owned `Vec<u32>` into a zero-copy Arrow [`PyArray`].
pub fn u32_vec_to_py_array(name: &str, values: Vec<u32>) -> PyArray {
    let array: ArrayRef = Arc::new(UInt32Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::UInt32, false));
    PyArray::new(array, field)
}

/// Wrap an owned `Vec<u64>` into a zero-copy Arrow [`PyArray`].
pub fn u64_vec_to_py_array(name: &str, values: Vec<u64>) -> PyArray {
    let array: ArrayRef = Arc::new(UInt64Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::UInt64, false));
    PyArray::new(array, field)
}

/// Wrap an owned `Vec<i16>` into a zero-copy Arrow [`PyArray`].
pub fn i16_vec_to_py_array(name: &str, values: Vec<i16>) -> PyArray {
    let array: ArrayRef = Arc::new(Int16Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::Int16, false));
    PyArray::new(array, field)
}

/// Wrap an owned `Vec<i32>` into a zero-copy Arrow [`PyArray`].
pub fn i32_vec_to_py_array(name: &str, values: Vec<i32>) -> PyArray {
    let array: ArrayRef = Arc::new(Int32Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::Int32, false));
    PyArray::new(array, field)
}

/// Wrap an owned `Vec<i64>` into a zero-copy Arrow [`PyArray`].
pub fn i64_vec_to_py_array(name: &str, values: Vec<i64>) -> PyArray {
    let array: ArrayRef = Arc::new(Int64Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::Int64, false));
    PyArray::new(array, field)
}

/// Wrap an owned `Vec<f64>` into a zero-copy Arrow [`PyArray`].
pub fn f64_vec_to_py_array(name: &str, values: Vec<f64>) -> PyArray {
    let array: ArrayRef = Arc::new(Float64Array::new(ScalarBuffer::from(values), None));
    let field = Arc::new(Field::new(name, DataType::Float64, false));
    PyArray::new(array, field)
}

/// Wrap an Arrow [`RecordBatch`] into a zero-copy [`PyRecordBatch`].
pub fn record_batch_to_py(batch: RecordBatch) -> PyRecordBatch {
    PyRecordBatch::new(batch)
}

/// Wrap Arrow [`RecordBatch`] chunks and [`SchemaRef`] into a zero-copy [`PyTable`].
pub fn batches_to_py_table(schema: SchemaRef, batches: Vec<RecordBatch>) -> PyResult<PyTable> {
    PyTable::try_new(batches, schema)
}
