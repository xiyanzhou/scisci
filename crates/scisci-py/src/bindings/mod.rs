//! Extension submodule registration point for Rust-to-Python Arrow bindings.
//!
//! Exposes all graph (`graph.rs`) and metric (`citation.rs`, `novelty.rs`, `diversity.rs`,
//! `career.rs`, `embedding.rs`) kernels under the native extension module `scisci._core`.

pub mod career;
pub mod citation;
pub(crate) mod common;
pub mod diversity;
pub mod embedding;
pub mod graph;
pub mod novelty;

use pyo3::prelude::*;

/// Register all graph and metric Python bindings onto the `_core` extension module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    graph::register(m)?;
    citation::register(m)?;
    novelty::register(m)?;
    diversity::register(m)?;
    career::register(m)?;
    embedding::register(m)?;
    Ok(())
}
