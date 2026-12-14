//! Unified error types for `scisci-core`.

use thiserror::Error;

/// Convenience result alias used across `scisci-core`.
pub type Result<T> = std::result::Result<T, ScisciError>;

/// Errors returned by core graph, metric, interning, and parsing operations.
#[derive(Debug, Error)]
pub enum ScisciError {
    /// Standard I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Apache Arrow computation or schema failure.
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    /// Apache Parquet reading or writing failure.
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// JSON deserialization or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Streaming XML parsing failure.
    #[error("XML error: {0}")]
    Xml(#[from] quick_xml::Error),

    /// Dense `u32` node ID space exhausted (`u32::MAX` is reserved as `INVALID_NODE_ID`).
    #[error("node ID capacity exceeded: maximum supported unique nodes is {max}")]
    NodeIdOverflow {
        /// Maximum valid node count (`u32::MAX`).
        max: u32,
    },

    /// Malformed or unresolvable external identifier.
    #[error("invalid identifier: {0}")]
    InvalidId(String),

    /// Invalid user input or domain constraint violation.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Expected Arrow/Parquet column or data type did not match input.
    #[error("schema mismatch: expected {expected}, got {actual}")]
    SchemaMismatch {
        /// Human-readable description of expected schema or type.
        expected: String,
        /// Human-readable description of observed schema or type.
        actual: String,
    },

    /// Missing table, column, file, or entity.
    #[error("not found: {0}")]
    NotFound(String),

    /// Numerical or algorithmic computation error.
    #[error("computation error: {0}")]
    Computation(String),
}
