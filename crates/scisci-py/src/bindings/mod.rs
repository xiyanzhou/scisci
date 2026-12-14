//! Extension submodule registration point for Rust-to-Python Arrow bindings.
//!
//! Exposes all graph (`graph.rs`) and scientometric metric (`metrics.rs`) kernels
//! under the native extension module `scisci._core`.

pub mod graph;
pub mod metrics;

use pyo3::prelude::*;

/// Register all graph and metric Python bindings onto the `_core` extension module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    graph::register(m)?;
    metrics::register(m)?;
    Ok(())
}
