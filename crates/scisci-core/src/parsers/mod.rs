//! Bounded-memory streaming parsers for heterogeneous bibliometric datasources.
//!
//! Downstream parser workers implement native streaming XML/JSONL.gz ingestion into Apache Arrow
//! / Parquet tables for the six equal-peer datasources (`SciSciNetV2`, `OpenAlex`,
//! `SemanticScholar`, `PubMed`, `WOS`, `CustomDataset`) within this module.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};

use crate::error::Result;

/// Summary statistics emitted by streaming datasource parsers.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParserStats {
    /// Total records scanned from input files.
    pub records_read: u64,
    /// Total canonical rows written to output Parquet tables.
    pub rows_written: u64,
    /// Records skipped due to missing required fields or malformed input.
    pub records_skipped: u64,
}

/// Open a plain or gzip-compressed (including multi-member `.gz`) file as a buffered reader.
pub fn open_maybe_gzip_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    let is_gz = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    if is_gz {
        Ok(Box::new(BufReader::with_capacity(
            256 * 1024,
            MultiGzDecoder::new(file),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, file)))
    }
}
