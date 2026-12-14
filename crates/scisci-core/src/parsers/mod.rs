//! Bounded-memory streaming parsers for heterogeneous bibliometric datasources.
//!
//! Streams native XML and JSONL (plain or multi-member `.gz` via [`flate2::read::MultiGzDecoder`])
//! into canonical ZSTD-compressed Apache Parquet tables in fixed-size Arrow `RecordBatch` chunks,
//! keeping peak RAM O(`batch_size`) per Rayon worker thread:
//! - [`common`]: [`ParseConfig`], [`ParquetTableWriter`], DOI/OpenAlex normalization helpers,
//!   O(N) inverted-index abstract reconstruction, and canonical Arrow schemas.
//! - [`openalex`]: Streaming OpenAlex JSONL / JSONL.gz snapshots (`works` single-pass fan-out,
//!   `authors`, `sources`, `institutions`, 4-level `topics`, and `funders`).
//! - [`semantic_scholar`]: Streaming S2AG `/datasets/v1` JSONL / JSONL.gz (`papers`, `authors`,
//!   `citations` with zero-alloc `IgnoredAny` context skipping, `abstracts`, `publication-venues`).
//! - [`pubmed`]: Streaming `quick-xml` PubMed baseline/update XML parser with `<DeleteCitation>`
//!   tombstones.
//! - [`wos`]: Streaming Clarivate WoS Bulk XML (`<REC>`, namespace-agnostic, stack-local `addr_no`
//!   resolution) and Expanded API JSON / JSONL parser sharing identical canonical builders.

pub mod common;
pub mod openalex;
pub mod pubmed;
pub mod semantic_scholar;
pub mod wos;

#[cfg(test)]
mod tests;

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use flate2::read::MultiGzDecoder;
use serde::{Deserialize, Serialize};

use crate::error::Result;

pub use common::{
    affiliation_associations_schema, affiliations_schema, authors_schema, deleted_pmids_schema,
    fields_schema, funders_schema, normalize_doi, paper_abstracts_schema,
    paper_author_affiliation_schema, paper_fields_schema, paper_grants_schema, paper_refs_schema,
    paper_refs_with_contexts_schema, paper_sources_schema, papers_schema,
    parse_date_to_days_since_epoch, reconstruct_abstract_from_inverted_index, sources_schema,
    strip_openalex_prefix, ParquetTableWriter, ParseConfig, DEFAULT_BATCH_SIZE, DEFAULT_ZSTD_LEVEL,
};
pub use openalex::{
    parse_openalex_authors_file, parse_openalex_authors_files, parse_openalex_funders_file,
    parse_openalex_funders_files, parse_openalex_institutions_file,
    parse_openalex_institutions_files, parse_openalex_sources_file, parse_openalex_sources_files,
    parse_openalex_topics_file, parse_openalex_topics_files, parse_openalex_works_file,
    parse_openalex_works_files,
};
pub use pubmed::{parse_pubmed_xml_file, parse_pubmed_xml_files};
pub use semantic_scholar::{
    parse_s2_abstracts_file, parse_s2_abstracts_files, parse_s2_authors_file,
    parse_s2_authors_files, parse_s2_citations_file, parse_s2_citations_files,
    parse_s2_papers_file, parse_s2_papers_files, parse_s2_venues_file, parse_s2_venues_files,
};
pub use wos::{parse_wos_json_file, parse_wos_json_files, parse_wos_xml_file, parse_wos_xml_files};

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

impl ParserStats {
    /// Accumulate another shard's statistics into `self`.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.records_read += other.records_read;
        self.rows_written += other.rows_written;
        self.records_skipped += other.records_skipped;
    }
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
