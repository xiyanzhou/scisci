//! Core Rust computation engine for `scisci`.
//!
//! Modules:
//! - [`error`]: Unified error and result types.
//! - [`id_map`]: Dense `u32` node ID interning for integer and UTF-8 string IDs.
//! - [`graph`]: Flat CSR/CSC citation and bipartite network structures and graph algorithms.
//! - [`metrics`]: Publication, author, career, journal, and credit metric algorithms.

#![deny(unsafe_code)]

pub mod error;
pub mod graph;
pub mod id_map;
pub(crate) mod internal;
pub mod metrics;

pub use error::{Result, ScisciError};
pub use id_map::{ExternalId, IdInterner, NodeId, INVALID_NODE_ID};
