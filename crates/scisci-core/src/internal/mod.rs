//! Crate-internal shared utilities for `scisci-core`.
//!
//! Consolidates deterministic PRNGs, generic sorted-slice intersection / RLE / renumbering,
//! quantile/median helpers, and scratch/validation helpers without expanding the public API.

pub(crate) mod rng;
pub(crate) mod scratch;
pub(crate) mod sorted;
pub(crate) mod stats;
