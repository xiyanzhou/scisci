//! Extension submodule registration point for downstream Rust-to-Python bindings.
//!
//! Downstream workers add focused binding modules (e.g., `graph.rs`, `metrics.rs`, `parsers.rs`)
//! inside this directory and register their functions/classes in [`register`].

use pyo3::prelude::*;

/// Register all domain-specific Python classes and functions onto the `_core` extension module.
pub fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
