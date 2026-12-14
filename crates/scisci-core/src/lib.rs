//! Core Rust computation engine for `scisci`.
//!
//! This crate provides memory-compact, parallel scientometric primitives:
//! - [`error`]: Unified error and result types.
//! - [`id_map`]: Dense `u32` node ID interning with zero-hash and zero-allocation fast paths.
//! - [`graph`]: Flat CSR/CSC citation and bipartite network structures and graph algorithms.
//! - [`metrics`]: Publication, author, career, journal, and credit scientometric algorithms.
//! - [`parsers`]: Bounded-memory streaming parsers for heterogeneous bibliometric datasources.

#![deny(unsafe_code)]

pub mod error;
pub mod graph;
pub mod id_map;
pub mod metrics;
pub mod parsers;

pub use error::{Result, ScisciError};
pub use id_map::{ExternalId, IdInterner, NodeId, INVALID_NODE_ID};
