//! PyO3 ABI3 + Arrow C Data Interface extension module (`scisci._core`).

#![deny(unsafe_code)]

pub mod arrow_bridge;
pub mod bindings;

use arrow_schema::DataType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::input::{AnyArray, AnyRecordBatch};
use pyo3_arrow::{PyArray, PyTable};

use crate::arrow_bridge::{batches_to_py_table, extract_contiguous_array, extract_record_batches};

/// Return the compiled Rust `scisci-py` extension version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Zero-copy Arrow C Data Interface smoke test for a `UInt32` column.
///
/// Accepts any Python object exposing `__arrow_c_array__` or `__arrow_c_stream__`
/// (such as `polars.Series` or `pyarrow.Array`) with dtype `UInt32`, verifies the schema,
/// and exports the underlying Arrow buffer back to Python without copying.
#[pyfunction]
fn roundtrip_u32_column(values: AnyArray) -> PyResult<PyArray> {
    let (field, array) = extract_contiguous_array(values)?;
    if array.data_type() != &DataType::UInt32 {
        return Err(PyValueError::new_err(format!(
            "roundtrip_u32_column expects UInt32 array, got {:?}",
            array.data_type()
        )));
    }
    Ok(PyArray::new(array, field))
}

/// Zero-copy Arrow C Data Interface smoke test for a tabular batch/stream.
///
/// Accepts `polars.DataFrame`, `pyarrow.Table`, or `pyarrow.RecordBatch` and exports the
/// batches back to Python without copying buffers.
#[pyfunction]
fn roundtrip_table(table: AnyRecordBatch) -> PyResult<PyTable> {
    let (schema, batches) = extract_record_batches(table)?;
    batches_to_py_table(schema, batches)
}

/// Native Rust extension module imported as `scisci._core`.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_u32_column, m)?)?;
    m.add_function(wrap_pyfunction!(roundtrip_table, m)?)?;
    bindings::register(m)?;
    Ok(())
}
