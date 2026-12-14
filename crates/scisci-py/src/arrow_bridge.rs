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
    Array, ArrayRef, Float64Array, Int16Array, Int32Array, Int64Array, PrimitiveArray, RecordBatch,
    UInt32Array, UInt64Array,
};
use arrow::buffer::ScalarBuffer;
use arrow::compute::concat;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Field, SchemaRef};
use pyo3::exceptions::{
    PyFileNotFoundError, PyIOError, PyOverflowError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3_arrow::input::{AnyArray, AnyRecordBatch};
use pyo3_arrow::{PyArray, PyRecordBatch, PyTable};
use scisci_core::ScisciError;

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
        ScisciError::Arrow(e) => PyRuntimeError::new_err(format!("Arrow error: {e}")),
        ScisciError::Parquet(e) => PyRuntimeError::new_err(format!("Parquet error: {e}")),
        ScisciError::Json(e) => PyRuntimeError::new_err(format!("JSON error: {e}")),
        ScisciError::Xml(e) => PyRuntimeError::new_err(format!("XML error: {e}")),
        ScisciError::Computation(msg) => PyRuntimeError::new_err(msg),
    }
}

/// Extract all Arrow array chunks from any Python Arrow-compatible column (`polars.Series`,
/// `pyarrow.Array`, `pyarrow.ChunkedArray`) without copying underlying buffers.
pub fn extract_array_chunks(input: AnyArray) -> PyResult<(Arc<Field>, Vec<ArrayRef>)> {
    let reader = input.into_reader()?;
    let field = reader.field().clone();
    let mut chunks = Vec::new();
    for batch in reader {
        let arr = batch.map_err(|e| to_py_err(ScisciError::Arrow(e)))?;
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
            let combined = concat(&refs).map_err(|e| to_py_err(ScisciError::Arrow(e)))?;
            Ok((field, combined))
        }
    }
}

/// Extract schema and zero-copy [`RecordBatch`] chunks from any Python Arrow-compatible table
/// (`polars.DataFrame`, `pyarrow.RecordBatch`, `pyarrow.Table`).
pub fn extract_record_batches(input: AnyRecordBatch) -> PyResult<(SchemaRef, Vec<RecordBatch>)> {
    let reader = input.into_reader()?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for batch in reader {
        let rb = batch.map_err(|e| to_py_err(ScisciError::Arrow(e)))?;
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
