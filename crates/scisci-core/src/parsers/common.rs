//! Shared streaming parser configuration, Parquet writers, normalization helpers,
//! inverted-index abstract reconstruction, and canonical Apache Arrow schemas/sinks.

use std::borrow::Cow;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Date32Builder, Float64Builder, Int16Builder, Int32Builder,
    Int64Builder, Int8Builder, ListBuilder, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use quick_xml::escape::resolve_predefined_entity;
use quick_xml::events::{BytesRef, BytesStart};
use quick_xml::XmlVersion;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::{Result, ScisciError};

/// Default number of rows buffered per Arrow `RecordBatch` before flushing to Parquet.
pub const DEFAULT_BATCH_SIZE: usize = 65_536;

/// Default ZSTD compression level for canonical Parquet output.
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// In-progress Parquet row-group byte threshold (64 MiB) to keep writer memory strictly bounded.
const MAX_IN_PROGRESS_WRITER_BYTES: usize = 64 * 1024 * 1024;

/// Buffered UTF-8 payload cap (64 MiB) for text-heavy sinks such as `paper_abstracts`.
const MAX_TEXT_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Configuration controlling streaming parser memory bounds, compression, and optional payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParseConfig {
    /// Maximum rows accumulated per Arrow `RecordBatch` before flushing to Parquet.
    pub batch_size: usize,
    /// ZSTD compression level (typically `1..=22`; default `3` balances ratio and speed).
    pub zstd_level: i32,
    /// Whether to parse and emit heavy text tables such as `paper_abstracts`.
    pub include_text: bool,
    /// Whether to parse and emit heavy citation contexts/intents (e.g., S2AG citations).
    pub include_contexts: bool,
}

impl Default for ParseConfig {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            include_text: true,
            include_contexts: false,
        }
    }
}

impl ParseConfig {
    /// Return a validated non-zero batch size (`>= 1`).
    #[inline]
    pub fn effective_batch_size(&self) -> usize {
        self.batch_size.max(1)
    }

    /// Build the Parquet ZSTD [`Compression`] setting from `self.zstd_level`.
    pub fn zstd_compression(&self) -> Result<Compression> {
        let level = ZstdLevel::try_new(self.zstd_level).map_err(|e| {
            ScisciError::InvalidInput(format!("invalid ZSTD level {}: {e}", self.zstd_level))
        })?;
        Ok(Compression::ZSTD(level))
    }
}

/// Bounded-memory streaming Parquet writer backed by `parquet::arrow::ArrowWriter` with ZSTD.
pub struct ParquetTableWriter {
    writer: ArrowWriter<BufWriter<File>>,
    schema: SchemaRef,
    path: PathBuf,
    rows_written: u64,
    batches_written: u64,
}

impl fmt::Debug for ParquetTableWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParquetTableWriter")
            .field("path", &self.path)
            .field("rows_written", &self.rows_written)
            .field("batches_written", &self.batches_written)
            .field("num_fields", &self.schema.fields().len())
            .finish()
    }
}

impl ParquetTableWriter {
    /// Create a new ZSTD-compressed Parquet file at `path` for `schema`.
    ///
    /// Parent directories are created automatically if they do not exist.
    pub fn try_new(
        path: impl AsRef<Path>,
        schema: SchemaRef,
        config: &ParseConfig,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(&path)?;
        let buffered = BufWriter::with_capacity(256 * 1024, file);
        let compression = config.zstd_compression()?;
        let row_group_rows = config.effective_batch_size().max(DEFAULT_BATCH_SIZE);
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(Some(row_group_rows))
            .set_max_row_group_bytes(Some(MAX_IN_PROGRESS_WRITER_BYTES))
            .build();
        let writer = ArrowWriter::try_new(buffered, Arc::clone(&schema), Some(props))?;
        Ok(Self {
            writer,
            schema,
            path,
            rows_written: 0,
            batches_written: 0,
        })
    }

    /// Write a single Arrow [`RecordBatch`] into the Parquet stream.
    ///
    /// Empty batches are ignored. If the buffered row group exceeds the memory cap, it is
    /// flushed immediately to bound RAM usage.
    pub fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        self.writer.write(batch)?;
        self.rows_written += num_rows as u64;
        self.batches_written += 1;
        if self.writer.in_progress_size() >= MAX_IN_PROGRESS_WRITER_BYTES {
            self.writer.flush()?;
        }
        Ok(())
    }

    /// Flush any buffered row group to the underlying file without closing the writer.
    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }

    /// Finalize the Parquet footer, close the file, and return the total rows written.
    pub fn finish(self) -> Result<u64> {
        self.writer.close()?;
        Ok(self.rows_written)
    }

    /// Target Arrow schema enforced by this writer.
    #[inline]
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Destination Parquet file path.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total rows written so far.
    #[inline]
    pub fn rows_written(&self) -> u64 {
        self.rows_written
    }

    /// Total non-empty batches written so far.
    #[inline]
    pub fn batches_written(&self) -> u64 {
        self.batches_written
    }
}

/// Normalize a DOI by trimming whitespace, stripping URL/scheme prefixes (`https://doi.org/`,
/// `http://dx.doi.org/`, `doi:`, etc.), and lowercasing.
pub fn normalize_doi(raw: &str) -> String {
    let mut s = raw.trim();
    loop {
        let prev_len = s.len();
        for prefix in [
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "http://dx.doi.org/",
            "doi.org/",
            "dx.doi.org/",
            "doi:",
        ] {
            if s.len() >= prefix.len()
                && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
            {
                s = s[prefix.len()..].trim_start();
            }
        }
        if s.len() == prev_len {
            break;
        }
    }
    s.trim().to_lowercase()
}

/// Normalize an optional DOI, returning `None` if absent or empty after normalization.
pub(crate) fn normalize_doi_opt(raw: Option<&str>) -> Option<String> {
    let norm = normalize_doi(raw?);
    (!norm.is_empty()).then_some(norm)
}

/// Strip an OpenAlex entity URL prefix (`https://openalex.org/` or `http://openalex.org/`)
/// to produce the canonical short ID (e.g., `W2100837269`, `A...`, `I...`, `S...`, `T...`, `F...`,
/// or `domains/3`, `fields/17`, `subfields/1702`).
#[inline]
pub fn strip_openalex_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in ["https://openalex.org/", "http://openalex.org/"] {
        if trimmed.len() >= prefix.len()
            && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return &trimmed[prefix.len()..];
        }
    }
    trimmed
}

/// Strip `https://orcid.org/` or `http://orcid.org/` prefix and trim whitespace.
#[inline]
pub(crate) fn normalize_orcid(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in ["https://orcid.org/", "http://orcid.org/"] {
        if trimmed.len() >= prefix.len()
            && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return trimmed[prefix.len()..].trim_end_matches('/');
        }
    }
    trimmed
}

/// Strip PubMed / PMC URL prefixes from OpenAlex `ids` entries.
#[inline]
pub(crate) fn strip_pubmed_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in [
        "https://pubmed.ncbi.nlm.nih.gov/",
        "http://pubmed.ncbi.nlm.nih.gov/",
        "https://www.ncbi.nlm.nih.gov/pubmed/",
        "http://www.ncbi.nlm.nih.gov/pubmed/",
        "MEDLINE:",
    ] {
        if trimmed.len() >= prefix.len()
            && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return trimmed[prefix.len()..].trim_end_matches('/');
        }
    }
    trimmed.trim_end_matches('/')
}

/// Strip PubMed Central URL prefixes from OpenAlex `ids.pmcid` entries.
#[inline]
pub(crate) fn strip_pmcid_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    for prefix in [
        "https://www.ncbi.nlm.nih.gov/pmc/articles/",
        "http://www.ncbi.nlm.nih.gov/pmc/articles/",
        "https://pmc.ncbi.nlm.nih.gov/articles/",
        "http://pmc.ncbi.nlm.nih.gov/articles/",
    ] {
        if trimmed.len() >= prefix.len()
            && trimmed.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return trimmed[prefix.len()..].trim_end_matches('/');
        }
    }
    trimmed.trim_end_matches('/')
}

/// Reconstruct plain-text abstract from an OpenAlex / SciSciNet-v2 inverted index JSON object
/// (mapping token -> array of 0-based word positions) in O(N) time without intermediate hash maps.
///
/// Returns `Ok(None)` for empty strings, `"null"`, or empty JSON objects `{}`.
pub fn reconstruct_abstract_from_inverted_index(json_str: &str) -> Result<Option<String>> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() || trimmed == "null" || trimmed == "{}" {
        return Ok(None);
    }
    let decoded: InvertedIndexAbstract = serde_json::from_str(trimmed)?;
    Ok(decoded.0)
}

/// Internal O(N) slot-placement decoder shared by [`reconstruct_abstract_from_inverted_index`]
/// and streaming OpenAlex `works` deserialization.
#[derive(Debug, Default)]
pub(crate) struct InvertedIndexAbstract(pub Option<String>);

impl<'de> Deserialize<'de> for InvertedIndexAbstract {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct InvertedVisitor;

        impl<'de> Visitor<'de> for InvertedVisitor {
            type Value = InvertedIndexAbstract;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("null or inverted-index map of token to integer position list")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(InvertedIndexAbstract(None))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(InvertedIndexAbstract(None))
            }

            fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut pairs: Vec<(usize, Cow<'de, str>)> = Vec::new();
                let mut max_pos: usize = 0;
                let mut total_bytes: usize = 0;

                while let Some(token) = map.next_key::<Cow<'de, str>>()? {
                    let positions: PositionsVec = map.next_value()?;
                    if positions.0.is_empty() {
                        continue;
                    }
                    let token_len = token.len();
                    for &pos in &positions.0 {
                        if pos > max_pos {
                            max_pos = pos;
                        }
                        total_bytes = total_bytes.saturating_add(token_len);
                        pairs.push((pos, token.clone()));
                    }
                }

                if pairs.is_empty() {
                    return Ok(InvertedIndexAbstract(None));
                }

                let count = pairs.len();
                let mut out = String::with_capacity(total_bytes.saturating_add(count));

                // Fast O(N) direct placement for dense position arrays; safe sort fallback
                // guards against corrupt/sparse extreme indices causing giant allocations.
                if max_pos < 262_144 && max_pos <= count.saturating_mul(4).saturating_add(64) {
                    let mut slots: Vec<Option<&str>> = vec![None; max_pos + 1];
                    for (pos, tok) in &pairs {
                        slots[*pos] = Some(tok.as_ref());
                    }
                    let mut first = true;
                    for tok in slots.into_iter().flatten() {
                        if !first {
                            out.push(' ');
                        }
                        out.push_str(tok);
                        first = false;
                    }
                } else {
                    pairs.sort_unstable_by_key(|(pos, _)| *pos);
                    for (idx, (_, tok)) in pairs.iter().enumerate() {
                        if idx > 0 {
                            out.push(' ');
                        }
                        out.push_str(tok.as_ref());
                    }
                }

                if out.is_empty() {
                    Ok(InvertedIndexAbstract(None))
                } else {
                    Ok(InvertedIndexAbstract(Some(out)))
                }
            }
        }

        deserializer.deserialize_option(InvertedVisitor)
    }
}

/// Helper deserializing a JSON array of non-negative positions (tolerating occasional signed ints).
struct PositionsVec(Vec<usize>);

impl<'de> Deserialize<'de> for PositionsVec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct PosVisitor;

        impl<'de> Visitor<'de> for PosVisitor {
            type Value = PositionsVec;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("array of non-negative integer positions")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(v) = seq.next_element::<i64>()? {
                    if let Ok(pos) = usize::try_from(v) {
                        out.push(pos);
                    }
                }
                Ok(PositionsVec(out))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(PositionsVec(Vec::new()))
            }
        }

        deserializer.deserialize_any(PosVisitor)
    }
}

/// Zero-allocation serde helper that skips an inverted-index map while checking if it is non-empty.
#[derive(Debug, Default)]
pub(crate) struct InvertedIndexPresence(pub bool);

impl<'de> Deserialize<'de> for InvertedIndexPresence {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct PresenceVisitor;

        impl<'de> Visitor<'de> for PresenceVisitor {
            type Value = InvertedIndexPresence;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("null or inverted-index object")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(InvertedIndexPresence(false))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(InvertedIndexPresence(false))
            }

            fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut non_empty = false;
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {
                    non_empty = true;
                }
                Ok(InvertedIndexPresence(non_empty))
            }
        }

        deserializer.deserialize_option(PresenceVisitor)
    }
}

/// Convert a proleptic Gregorian `(year, month, day)` date into Arrow `Date32`
/// (days since `1970-01-01`) using Howard Hinnant's civil-date algorithm.
pub(crate) fn days_from_civil(year: i32, month: u32, day: u32) -> Option<i32> {
    if !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }
    let y = i64::from(year) - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    i32::try_from(days).ok()
}

#[inline]
fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse an ISO-like date string (`YYYY-MM-DD`, `YYYY-MM`, `YYYY`, `YYYYMMDD`, or RFC3339 prefix)
/// into Arrow `Date32` days since Unix epoch (`1970-01-01`).
pub fn parse_date_to_days_since_epoch(raw: &str) -> Option<i32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let date_part = s.split(['T', ' ']).next()?;
    let bytes = date_part.as_bytes();
    if bytes.len() == 8 && bytes.iter().all(u8::is_ascii_digit) {
        let y: i32 = date_part[0..4].parse().ok()?;
        let m: u32 = date_part[4..6].parse().ok()?;
        let d: u32 = date_part[6..8].parse().ok()?;
        return days_from_civil(y, m, d);
    }
    let mut parts = date_part.split('-');
    let y_str = parts.next()?;
    if y_str.len() != 4 || !y_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let y: i32 = y_str.parse().ok()?;
    let m: u32 = match parts.next() {
        Some(m_str) if !m_str.is_empty() => m_str.parse().ok()?,
        _ => 1,
    };
    let d: u32 = match parts.next() {
        Some(d_str) if !d_str.is_empty() => d_str.parse().ok()?,
        _ => 1,
    };
    days_from_civil(y, m, d)
}

/// Extract a 4-digit publication year (`1000..=2999`) from free-form text such as PubMed
/// `<MedlineDate>` (`"2024 Jan-Feb"`, `"Spring 2021"`).
pub(crate) fn parse_year_i16(raw: &str) -> Option<i16> {
    let bytes = raw.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    for window in bytes.windows(4) {
        if window.iter().all(u8::is_ascii_digit) {
            let y = i16::from(window[0] - b'0') * 1000
                + i16::from(window[1] - b'0') * 100
                + i16::from(window[2] - b'0') * 10
                + i16::from(window[3] - b'0');
            if (1000..=2999).contains(&y) {
                return Some(y);
            }
        }
    }
    None
}

/// Parse a numeric month (`"1"`..`"12"`) or English month name/abbreviation (`"Jan"`..`"Dec"`).
pub(crate) fn parse_month_name(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if let Ok(m) = trimmed.parse::<u32>() {
        return (1..=12).contains(&m).then_some(m);
    }
    let prefix = trimmed.get(..3)?;
    if prefix.eq_ignore_ascii_case("jan") {
        Some(1)
    } else if prefix.eq_ignore_ascii_case("feb") {
        Some(2)
    } else if prefix.eq_ignore_ascii_case("mar") {
        Some(3)
    } else if prefix.eq_ignore_ascii_case("apr") {
        Some(4)
    } else if prefix.eq_ignore_ascii_case("may") {
        Some(5)
    } else if prefix.eq_ignore_ascii_case("jun") {
        Some(6)
    } else if prefix.eq_ignore_ascii_case("jul") {
        Some(7)
    } else if prefix.eq_ignore_ascii_case("aug") {
        Some(8)
    } else if prefix.eq_ignore_ascii_case("sep") {
        Some(9)
    } else if prefix.eq_ignore_ascii_case("oct") {
        Some(10)
    } else if prefix.eq_ignore_ascii_case("nov") {
        Some(11)
    } else if prefix.eq_ignore_ascii_case("dec") {
        Some(12)
    } else {
        None
    }
}

/// Split a pagination string (e.g., `"123-135"`, `"S12-S18"`, `"e10023"`) into `(first_page, last_page)`.
pub(crate) fn split_pages(raw: &str) -> (Option<String>, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    if let Some((first, last)) = trimmed.split_once('-') {
        let f = first.trim();
        let l = last.trim();
        (
            (!f.is_empty()).then(|| f.to_owned()),
            (!l.is_empty()).then(|| l.to_owned()),
        )
    } else {
        (Some(trimmed.to_owned()), None)
    }
}

/// Compute canonical author position label (`"first"`, `"middle"`, or `"last"`) from 1-based index.
#[inline]
pub(crate) fn author_position_label(seq_1based: usize, total_authors: usize) -> &'static str {
    if seq_1based <= 1 {
        "first"
    } else if total_authors > 1 && seq_1based >= total_authors {
        "last"
    } else {
        "middle"
    }
}

/// Append a resolved XML general/character reference (`&amp;`, `&#x2013;`, etc.) into `buf`.
pub(crate) fn append_xml_general_ref(buf: &mut String, raw_ref: &BytesRef<'_>) {
    let name: &str = raw_ref.as_ref();
    if let Some(predefined) = resolve_predefined_entity(name) {
        buf.push_str(predefined);
        return;
    }
    if let Ok(Some(ch)) = raw_ref.resolve_char_ref() {
        buf.push(ch);
        return;
    }
    match name {
        "nbsp" => buf.push('\u{00A0}'),
        "ndash" => buf.push('\u{2013}'),
        "mdash" => buf.push('\u{2014}'),
        "minus" => buf.push('\u{2212}'),
        "plusmn" => buf.push('\u{00B1}'),
        "times" => buf.push('\u{00D7}'),
        "deg" => buf.push('\u{00B0}'),
        "micro" | "mu" => buf.push('\u{03BC}'),
        "alpha" => buf.push('\u{03B1}'),
        "beta" => buf.push('\u{03B2}'),
        "gamma" => buf.push('\u{03B3}'),
        "delta" => buf.push('\u{03B4}'),
        _ => {
            buf.push('&');
            buf.push_str(name);
            buf.push(';');
        }
    }
}

/// Look up an XML attribute value by its namespace-agnostic local name.
pub(crate) fn xml_attr_local(start: &BytesStart<'_>, local_name: &str) -> Option<String> {
    for attr in start.attributes().with_checks(false).flatten() {
        if attr.key.local_name().as_ref() == local_name {
            return match attr.normalized_value(XmlVersion::Explicit1_0) {
                Ok(v) => Some(v.into_owned()),
                Err(_) => Some(attr.value.into_owned()),
            };
        }
    }
    None
}

/// Read the next line from `reader` into a reusable buffer without reallocating per line.
#[inline]
pub(crate) fn read_line_reusing(
    reader: &mut dyn BufRead,
    buf: &mut String,
) -> std::io::Result<usize> {
    buf.clear();
    reader.read_line(buf)
}

/// Resolve output Parquet file path for either single-file (`<table>.parquet`) or multi-shard
/// (`<table>/part-00000.parquet`) execution.
pub(crate) fn table_output_path(
    output_dir: &Path,
    table: &str,
    shard_index: Option<usize>,
) -> PathBuf {
    match shard_index {
        None => output_dir.join(format!("{table}.parquet")),
        Some(idx) => output_dir
            .join(table)
            .join(format!("part-{idx:05}.parquet")),
    }
}

/// Deserialize a field that may be absent OR explicitly `null` into `T::default()`.
pub(crate) fn deserialize_null_default<'de, D, T>(
    deserializer: D,
) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Helper serde type that deserializes either a JSON string or integer into a `String`.
#[derive(Debug, Clone)]
pub(crate) struct StringOrInt(pub String);

impl<'de> Deserialize<'de> for StringOrInt {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct V;

        impl Visitor<'_> for V {
            type Value = StringOrInt;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("string or integer identifier")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(StringOrInt(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(StringOrInt(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(StringOrInt(v.to_string()))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(StringOrInt(v.to_string()))
            }
        }

        deserializer.deserialize_any(V)
    }
}

// ============================================================================
// Canonical Arrow Schema Builders (aligned with `python/scisci/schema.py`)
// ============================================================================

/// Canonical Arrow schema for the `papers` table.
pub fn papers_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("doi", DataType::Utf8, true),
        Field::new("title", DataType::Utf8, true),
        Field::new("year", DataType::Int16, true),
        Field::new("publication_date", DataType::Date32, true),
        Field::new("doc_type", DataType::Utf8, true),
        Field::new("language", DataType::Utf8, true),
        Field::new("is_retracted", DataType::Boolean, true),
        Field::new("is_open_access", DataType::Boolean, true),
        Field::new("cited_by_count", DataType::Int64, true),
        Field::new("reference_count", DataType::Int64, true),
        Field::new("team_size", DataType::Int32, true),
        Field::new("institution_count", DataType::Int32, true),
        Field::new("has_valid_abstract", DataType::Boolean, true),
        Field::new("source_id", DataType::Utf8, true),
        Field::new("volume", DataType::Utf8, true),
        Field::new("issue", DataType::Utf8, true),
        Field::new("first_page", DataType::Utf8, true),
        Field::new("last_page", DataType::Utf8, true),
        Field::new("pmid", DataType::Utf8, true),
        Field::new("pmcid", DataType::Utf8, true),
        Field::new("arxiv_id", DataType::Utf8, true),
        Field::new("wos_uid", DataType::Utf8, true),
        Field::new("s2_corpus_id", DataType::Int64, true),
    ]))
}

/// Canonical Arrow schema for the `paper_refs` table (without heavy citation contexts).
pub fn paper_refs_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("citing_paper_id", DataType::Utf8, false),
        Field::new("cited_paper_id", DataType::Utf8, true),
        Field::new("citing_year", DataType::Int16, true),
        Field::new("cited_year", DataType::Int16, true),
        Field::new("is_self_citation", DataType::Boolean, true),
        Field::new("is_influential", DataType::Boolean, true),
        Field::new("cited_doi", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for `paper_refs` when `include_contexts = true` (e.g., S2AG citations).
pub fn paper_refs_with_contexts_schema() -> SchemaRef {
    let list_utf8 = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
    Arc::new(Schema::new(vec![
        Field::new("citing_paper_id", DataType::Utf8, false),
        Field::new("cited_paper_id", DataType::Utf8, true),
        Field::new("citing_year", DataType::Int16, true),
        Field::new("cited_year", DataType::Int16, true),
        Field::new("is_self_citation", DataType::Boolean, true),
        Field::new("is_influential", DataType::Boolean, true),
        Field::new("cited_doi", DataType::Utf8, true),
        Field::new("contexts", list_utf8.clone(), true),
        Field::new("intents", list_utf8, true),
    ]))
}

/// Canonical Arrow schema for the `paper_author_affiliation` table.
pub fn paper_author_affiliation_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("author_id", DataType::Utf8, true),
        Field::new("affiliation_id", DataType::Utf8, true),
        Field::new("author_position", DataType::Int32, true),
        Field::new("author_position_label", DataType::Utf8, true),
        Field::new("is_corresponding", DataType::Boolean, true),
        Field::new("raw_author_name", DataType::Utf8, true),
        Field::new("orcid", DataType::Utf8, true),
        Field::new("raw_affiliation_string", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `authors` table.
pub fn authors_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("author_id", DataType::Utf8, false),
        Field::new("author_name", DataType::Utf8, true),
        Field::new("orcid", DataType::Utf8, true),
        Field::new("h_index", DataType::Int32, true),
        Field::new("productivity", DataType::Int32, true),
        Field::new("cited_by_count", DataType::Int64, true),
        Field::new("last_known_institution_id", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `affiliations` table.
pub fn affiliations_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("affiliation_id", DataType::Utf8, false),
        Field::new("affiliation_name", DataType::Utf8, true),
        Field::new("ror", DataType::Utf8, true),
        Field::new("country_code", DataType::Utf8, true),
        Field::new("affiliation_type", DataType::Utf8, true),
        Field::new("productivity", DataType::Int32, true),
        Field::new("cited_by_count", DataType::Int64, true),
        Field::new("homepage_url", DataType::Utf8, true),
        Field::new("city", DataType::Utf8, true),
        Field::new("latitude", DataType::Float64, true),
        Field::new("longitude", DataType::Float64, true),
    ]))
}

/// Canonical Arrow schema for the `sources` table.
pub fn sources_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("source_id", DataType::Utf8, false),
        Field::new("source_name", DataType::Utf8, true),
        Field::new("issn", DataType::Utf8, true),
        Field::new("issn_l", DataType::Utf8, true),
        Field::new("source_type", DataType::Utf8, true),
        Field::new("publisher", DataType::Utf8, true),
        Field::new("country_code", DataType::Utf8, true),
        Field::new("is_open_access", DataType::Boolean, true),
        Field::new("homepage_url", DataType::Utf8, true),
        Field::new("works_count", DataType::Int64, true),
        Field::new("cited_by_count", DataType::Int64, true),
    ]))
}

/// Canonical Arrow schema for the `fields` taxonomy table (supporting OpenAlex 4-level topics,
/// PubMed MeSH/Chemical descriptors, S2AG fields of study, and WoS categories).
pub fn fields_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("field_id", DataType::Utf8, false),
        Field::new("field_name", DataType::Utf8, false),
        Field::new("field_level", DataType::Int8, true),
        Field::new("field_type", DataType::Utf8, true),
        Field::new("parent_field_id", DataType::Utf8, true),
        Field::new("domain_id", DataType::Utf8, true),
        Field::new("domain_name", DataType::Utf8, true),
        Field::new("subfield_id", DataType::Utf8, true),
        Field::new("subfield_name", DataType::Utf8, true),
        Field::new("topic_id", DataType::Utf8, true),
        Field::new("topic_name", DataType::Utf8, true),
        Field::new("works_count", DataType::Int64, true),
        Field::new("cited_by_count", DataType::Int64, true),
    ]))
}

/// Canonical Arrow schema for the `paper_fields` assignment table.
pub fn paper_fields_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("field_id", DataType::Utf8, false),
        Field::new("field_level", DataType::Int8, true),
        Field::new("score", DataType::Float64, true),
        Field::new("is_primary", DataType::Boolean, true),
        Field::new("field_type", DataType::Utf8, true),
        Field::new("domain_id", DataType::Utf8, true),
        Field::new("subfield_id", DataType::Utf8, true),
        Field::new("field_id_l1", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `paper_sources` venue-assignment table.
pub fn paper_sources_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("source_id", DataType::Utf8, false),
        Field::new("is_primary", DataType::Boolean, true),
        Field::new("is_open_access", DataType::Boolean, true),
        Field::new("landing_page_url", DataType::Utf8, true),
        Field::new("pdf_url", DataType::Utf8, true),
        Field::new("license", DataType::Utf8, true),
        Field::new("version", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `paper_abstracts` text table.
pub fn paper_abstracts_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("title", DataType::Utf8, true),
        Field::new("abstract", DataType::Utf8, true),
        Field::new("language", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `paper_grants` funding linkage table.
pub fn paper_grants_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("paper_id", DataType::Utf8, false),
        Field::new("funder_id", DataType::Utf8, true),
        Field::new("funder_name", DataType::Utf8, true),
        Field::new("grant_id", DataType::Utf8, true),
        Field::new("acronym", DataType::Utf8, true),
        Field::new("country", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for the `funders` entity table.
pub fn funders_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("funder_id", DataType::Utf8, false),
        Field::new("funder_name", DataType::Utf8, true),
        Field::new("country_code", DataType::Utf8, true),
        Field::new("ror", DataType::Utf8, true),
        Field::new("homepage_url", DataType::Utf8, true),
        Field::new("grants_count", DataType::Int64, true),
        Field::new("works_count", DataType::Int64, true),
        Field::new("cited_by_count", DataType::Int64, true),
    ]))
}

/// Canonical Arrow schema for the `affiliation_associations` hierarchy table.
pub fn affiliation_associations_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("affiliation_id", DataType::Utf8, false),
        Field::new("associated_affiliation_id", DataType::Utf8, false),
        Field::new("relationship", DataType::Utf8, true),
    ]))
}

/// Canonical Arrow schema for PubMed `<DeleteCitation>` tombstones (`deleted_pmids.parquet`).
pub fn deleted_pmids_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("pmid", DataType::Utf8, false),
        Field::new("version", DataType::Utf8, true),
    ]))
}

// ============================================================================
// Bounded-Memory Streaming Table Sinks (shared by all 4 datasource parsers)
// ============================================================================

/// Borrowed row view inserted into [`PapersSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperRow<'a> {
    pub paper_id: &'a str,
    pub doi: Option<&'a str>,
    pub title: Option<&'a str>,
    pub year: Option<i16>,
    pub publication_date: Option<i32>,
    pub doc_type: Option<&'a str>,
    pub language: Option<&'a str>,
    pub is_retracted: Option<bool>,
    pub is_open_access: Option<bool>,
    pub cited_by_count: Option<i64>,
    pub reference_count: Option<i64>,
    pub team_size: Option<i32>,
    pub institution_count: Option<i32>,
    pub has_valid_abstract: Option<bool>,
    pub source_id: Option<&'a str>,
    pub volume: Option<&'a str>,
    pub issue: Option<&'a str>,
    pub first_page: Option<&'a str>,
    pub last_page: Option<&'a str>,
    pub pmid: Option<&'a str>,
    pub pmcid: Option<&'a str>,
    pub arxiv_id: Option<&'a str>,
    pub wos_uid: Option<&'a str>,
    pub s2_corpus_id: Option<i64>,
}

pub(crate) struct PapersSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    paper_id: StringBuilder,
    doi: StringBuilder,
    title: StringBuilder,
    year: Int16Builder,
    publication_date: Date32Builder,
    doc_type: StringBuilder,
    language: StringBuilder,
    is_retracted: BooleanBuilder,
    is_open_access: BooleanBuilder,
    cited_by_count: Int64Builder,
    reference_count: Int64Builder,
    team_size: Int32Builder,
    institution_count: Int32Builder,
    has_valid_abstract: BooleanBuilder,
    source_id: StringBuilder,
    volume: StringBuilder,
    issue: StringBuilder,
    first_page: StringBuilder,
    last_page: StringBuilder,
    pmid: StringBuilder,
    pmcid: StringBuilder,
    arxiv_id: StringBuilder,
    wos_uid: StringBuilder,
    s2_corpus_id: Int64Builder,
}

impl PapersSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, papers_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            paper_id: StringBuilder::new(),
            doi: StringBuilder::new(),
            title: StringBuilder::new(),
            year: Int16Builder::new(),
            publication_date: Date32Builder::new(),
            doc_type: StringBuilder::new(),
            language: StringBuilder::new(),
            is_retracted: BooleanBuilder::new(),
            is_open_access: BooleanBuilder::new(),
            cited_by_count: Int64Builder::new(),
            reference_count: Int64Builder::new(),
            team_size: Int32Builder::new(),
            institution_count: Int32Builder::new(),
            has_valid_abstract: BooleanBuilder::new(),
            source_id: StringBuilder::new(),
            volume: StringBuilder::new(),
            issue: StringBuilder::new(),
            first_page: StringBuilder::new(),
            last_page: StringBuilder::new(),
            pmid: StringBuilder::new(),
            pmcid: StringBuilder::new(),
            arxiv_id: StringBuilder::new(),
            wos_uid: StringBuilder::new(),
            s2_corpus_id: Int64Builder::new(),
        })
    }

    pub fn push(&mut self, row: PaperRow<'_>) -> Result<()> {
        self.paper_id.append_value(row.paper_id);
        self.doi.append_option(row.doi);
        self.title.append_option(row.title);
        self.year.append_option(row.year);
        self.publication_date.append_option(row.publication_date);
        self.doc_type.append_option(row.doc_type);
        self.language.append_option(row.language);
        self.is_retracted.append_option(row.is_retracted);
        self.is_open_access.append_option(row.is_open_access);
        self.cited_by_count.append_option(row.cited_by_count);
        self.reference_count.append_option(row.reference_count);
        self.team_size.append_option(row.team_size);
        self.institution_count.append_option(row.institution_count);
        self.has_valid_abstract
            .append_option(row.has_valid_abstract);
        self.source_id.append_option(row.source_id);
        self.volume.append_option(row.volume);
        self.issue.append_option(row.issue);
        self.first_page.append_option(row.first_page);
        self.last_page.append_option(row.last_page);
        self.pmid.append_option(row.pmid);
        self.pmcid.append_option(row.pmcid);
        self.arxiv_id.append_option(row.arxiv_id);
        self.wos_uid.append_option(row.wos_uid);
        self.s2_corpus_id.append_option(row.s2_corpus_id);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.doi.finish()),
            Arc::new(self.title.finish()),
            Arc::new(self.year.finish()),
            Arc::new(self.publication_date.finish()),
            Arc::new(self.doc_type.finish()),
            Arc::new(self.language.finish()),
            Arc::new(self.is_retracted.finish()),
            Arc::new(self.is_open_access.finish()),
            Arc::new(self.cited_by_count.finish()),
            Arc::new(self.reference_count.finish()),
            Arc::new(self.team_size.finish()),
            Arc::new(self.institution_count.finish()),
            Arc::new(self.has_valid_abstract.finish()),
            Arc::new(self.source_id.finish()),
            Arc::new(self.volume.finish()),
            Arc::new(self.issue.finish()),
            Arc::new(self.first_page.finish()),
            Arc::new(self.last_page.finish()),
            Arc::new(self.pmid.finish()),
            Arc::new(self.pmcid.finish()),
            Arc::new(self.arxiv_id.finish()),
            Arc::new(self.wos_uid.finish()),
            Arc::new(self.s2_corpus_id.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperRefsSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperRefRow<'a> {
    pub citing_paper_id: &'a str,
    pub cited_paper_id: Option<&'a str>,
    pub citing_year: Option<i16>,
    pub cited_year: Option<i16>,
    pub is_self_citation: Option<bool>,
    pub is_influential: Option<bool>,
    pub cited_doi: Option<&'a str>,
    pub contexts: Option<&'a [String]>,
    pub intents: Option<&'a [String]>,
}

pub(crate) struct PaperRefsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    buffered_bytes: usize,
    include_contexts: bool,
    citing_paper_id: StringBuilder,
    cited_paper_id: StringBuilder,
    citing_year: Int16Builder,
    cited_year: Int16Builder,
    is_self_citation: BooleanBuilder,
    is_influential: BooleanBuilder,
    cited_doi: StringBuilder,
    contexts: Option<ListBuilder<StringBuilder>>,
    intents: Option<ListBuilder<StringBuilder>>,
}

impl PaperRefsSink {
    pub fn try_new(
        path: impl AsRef<Path>,
        config: &ParseConfig,
        include_contexts: bool,
    ) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let schema = if include_contexts {
            paper_refs_with_contexts_schema()
        } else {
            paper_refs_schema()
        };
        let writer = ParquetTableWriter::try_new(path, schema, config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            buffered_bytes: 0,
            include_contexts,
            citing_paper_id: StringBuilder::new(),
            cited_paper_id: StringBuilder::new(),
            citing_year: Int16Builder::new(),
            cited_year: Int16Builder::new(),
            is_self_citation: BooleanBuilder::new(),
            is_influential: BooleanBuilder::new(),
            cited_doi: StringBuilder::new(),
            contexts: include_contexts.then(|| ListBuilder::new(StringBuilder::new())),
            intents: include_contexts.then(|| ListBuilder::new(StringBuilder::new())),
        })
    }

    pub fn push(&mut self, row: PaperRefRow<'_>) -> Result<()> {
        self.citing_paper_id.append_value(row.citing_paper_id);
        self.cited_paper_id.append_option(row.cited_paper_id);
        self.citing_year.append_option(row.citing_year);
        self.cited_year.append_option(row.cited_year);
        self.is_self_citation.append_option(row.is_self_citation);
        self.is_influential.append_option(row.is_influential);
        self.cited_doi.append_option(row.cited_doi);
        if self.include_contexts {
            if let Some(builder) = self.contexts.as_mut() {
                match row.contexts {
                    Some(items) => {
                        for item in items {
                            self.buffered_bytes += item.len();
                            builder.values().append_value(item);
                        }
                        builder.append(true);
                    }
                    None => builder.append(false),
                }
            }
            if let Some(builder) = self.intents.as_mut() {
                match row.intents {
                    Some(items) => {
                        for item in items {
                            self.buffered_bytes += item.len();
                            builder.values().append_value(item);
                        }
                        builder.append(true);
                    }
                    None => builder.append(false),
                }
            }
        }
        self.buffered += 1;
        if self.buffered >= self.batch_size || self.buffered_bytes >= MAX_TEXT_BUFFER_BYTES {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(self.citing_paper_id.finish()),
            Arc::new(self.cited_paper_id.finish()),
            Arc::new(self.citing_year.finish()),
            Arc::new(self.cited_year.finish()),
            Arc::new(self.is_self_citation.finish()),
            Arc::new(self.is_influential.finish()),
            Arc::new(self.cited_doi.finish()),
        ];
        if self.include_contexts {
            if let Some(b) = self.contexts.as_mut() {
                cols.push(Arc::new(b.finish()));
            }
            if let Some(b) = self.intents.as_mut() {
                cols.push(Arc::new(b.finish()));
            }
        }
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        self.buffered_bytes = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperAuthorAffiliationSink`].
#[derive(Debug, Default)]
pub(crate) struct PaaRow<'a> {
    pub paper_id: &'a str,
    pub author_id: Option<&'a str>,
    pub affiliation_id: Option<&'a str>,
    pub author_position: Option<i32>,
    pub author_position_label: Option<&'a str>,
    pub is_corresponding: Option<bool>,
    pub raw_author_name: Option<&'a str>,
    pub orcid: Option<&'a str>,
    pub raw_affiliation_string: Option<&'a str>,
}

pub(crate) struct PaperAuthorAffiliationSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    paper_id: StringBuilder,
    author_id: StringBuilder,
    affiliation_id: StringBuilder,
    author_position: Int32Builder,
    author_position_label: StringBuilder,
    is_corresponding: BooleanBuilder,
    raw_author_name: StringBuilder,
    orcid: StringBuilder,
    raw_affiliation_string: StringBuilder,
}

impl PaperAuthorAffiliationSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, paper_author_affiliation_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            paper_id: StringBuilder::new(),
            author_id: StringBuilder::new(),
            affiliation_id: StringBuilder::new(),
            author_position: Int32Builder::new(),
            author_position_label: StringBuilder::new(),
            is_corresponding: BooleanBuilder::new(),
            raw_author_name: StringBuilder::new(),
            orcid: StringBuilder::new(),
            raw_affiliation_string: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: PaaRow<'_>) -> Result<()> {
        self.paper_id.append_value(row.paper_id);
        self.author_id.append_option(row.author_id);
        self.affiliation_id.append_option(row.affiliation_id);
        self.author_position.append_option(row.author_position);
        self.author_position_label
            .append_option(row.author_position_label);
        self.is_corresponding.append_option(row.is_corresponding);
        self.raw_author_name.append_option(row.raw_author_name);
        self.orcid.append_option(row.orcid);
        self.raw_affiliation_string
            .append_option(row.raw_affiliation_string);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.author_id.finish()),
            Arc::new(self.affiliation_id.finish()),
            Arc::new(self.author_position.finish()),
            Arc::new(self.author_position_label.finish()),
            Arc::new(self.is_corresponding.finish()),
            Arc::new(self.raw_author_name.finish()),
            Arc::new(self.orcid.finish()),
            Arc::new(self.raw_affiliation_string.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`AuthorsSink`].
#[derive(Debug, Default)]
pub(crate) struct AuthorRow<'a> {
    pub author_id: &'a str,
    pub author_name: Option<&'a str>,
    pub orcid: Option<&'a str>,
    pub h_index: Option<i32>,
    pub productivity: Option<i32>,
    pub cited_by_count: Option<i64>,
    pub last_known_institution_id: Option<&'a str>,
}

pub(crate) struct AuthorsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    author_id: StringBuilder,
    author_name: StringBuilder,
    orcid: StringBuilder,
    h_index: Int32Builder,
    productivity: Int32Builder,
    cited_by_count: Int64Builder,
    last_known_institution_id: StringBuilder,
}

impl AuthorsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, authors_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            author_id: StringBuilder::new(),
            author_name: StringBuilder::new(),
            orcid: StringBuilder::new(),
            h_index: Int32Builder::new(),
            productivity: Int32Builder::new(),
            cited_by_count: Int64Builder::new(),
            last_known_institution_id: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: AuthorRow<'_>) -> Result<()> {
        self.author_id.append_value(row.author_id);
        self.author_name.append_option(row.author_name);
        self.orcid.append_option(row.orcid);
        self.h_index.append_option(row.h_index);
        self.productivity.append_option(row.productivity);
        self.cited_by_count.append_option(row.cited_by_count);
        self.last_known_institution_id
            .append_option(row.last_known_institution_id);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.author_id.finish()),
            Arc::new(self.author_name.finish()),
            Arc::new(self.orcid.finish()),
            Arc::new(self.h_index.finish()),
            Arc::new(self.productivity.finish()),
            Arc::new(self.cited_by_count.finish()),
            Arc::new(self.last_known_institution_id.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`AffiliationsSink`].
#[derive(Debug, Default)]
pub(crate) struct AffiliationRow<'a> {
    pub affiliation_id: &'a str,
    pub affiliation_name: Option<&'a str>,
    pub ror: Option<&'a str>,
    pub country_code: Option<&'a str>,
    pub affiliation_type: Option<&'a str>,
    pub productivity: Option<i32>,
    pub cited_by_count: Option<i64>,
    pub homepage_url: Option<&'a str>,
    pub city: Option<&'a str>,
    pub latitude: Option<f64>,
    pub longitude: Option<f64>,
}

pub(crate) struct AffiliationsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    affiliation_id: StringBuilder,
    affiliation_name: StringBuilder,
    ror: StringBuilder,
    country_code: StringBuilder,
    affiliation_type: StringBuilder,
    productivity: Int32Builder,
    cited_by_count: Int64Builder,
    homepage_url: StringBuilder,
    city: StringBuilder,
    latitude: Float64Builder,
    longitude: Float64Builder,
}

impl AffiliationsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, affiliations_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            affiliation_id: StringBuilder::new(),
            affiliation_name: StringBuilder::new(),
            ror: StringBuilder::new(),
            country_code: StringBuilder::new(),
            affiliation_type: StringBuilder::new(),
            productivity: Int32Builder::new(),
            cited_by_count: Int64Builder::new(),
            homepage_url: StringBuilder::new(),
            city: StringBuilder::new(),
            latitude: Float64Builder::new(),
            longitude: Float64Builder::new(),
        })
    }

    pub fn push(&mut self, row: AffiliationRow<'_>) -> Result<()> {
        self.affiliation_id.append_value(row.affiliation_id);
        self.affiliation_name.append_option(row.affiliation_name);
        self.ror.append_option(row.ror);
        self.country_code.append_option(row.country_code);
        self.affiliation_type.append_option(row.affiliation_type);
        self.productivity.append_option(row.productivity);
        self.cited_by_count.append_option(row.cited_by_count);
        self.homepage_url.append_option(row.homepage_url);
        self.city.append_option(row.city);
        self.latitude.append_option(row.latitude);
        self.longitude.append_option(row.longitude);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.affiliation_id.finish()),
            Arc::new(self.affiliation_name.finish()),
            Arc::new(self.ror.finish()),
            Arc::new(self.country_code.finish()),
            Arc::new(self.affiliation_type.finish()),
            Arc::new(self.productivity.finish()),
            Arc::new(self.cited_by_count.finish()),
            Arc::new(self.homepage_url.finish()),
            Arc::new(self.city.finish()),
            Arc::new(self.latitude.finish()),
            Arc::new(self.longitude.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`SourcesSink`].
#[derive(Debug, Default)]
pub(crate) struct SourceRow<'a> {
    pub source_id: &'a str,
    pub source_name: Option<&'a str>,
    pub issn: Option<&'a str>,
    pub issn_l: Option<&'a str>,
    pub source_type: Option<&'a str>,
    pub publisher: Option<&'a str>,
    pub country_code: Option<&'a str>,
    pub is_open_access: Option<bool>,
    pub homepage_url: Option<&'a str>,
    pub works_count: Option<i64>,
    pub cited_by_count: Option<i64>,
}

pub(crate) struct SourcesSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    source_id: StringBuilder,
    source_name: StringBuilder,
    issn: StringBuilder,
    issn_l: StringBuilder,
    source_type: StringBuilder,
    publisher: StringBuilder,
    country_code: StringBuilder,
    is_open_access: BooleanBuilder,
    homepage_url: StringBuilder,
    works_count: Int64Builder,
    cited_by_count: Int64Builder,
}

impl SourcesSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, sources_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            source_id: StringBuilder::new(),
            source_name: StringBuilder::new(),
            issn: StringBuilder::new(),
            issn_l: StringBuilder::new(),
            source_type: StringBuilder::new(),
            publisher: StringBuilder::new(),
            country_code: StringBuilder::new(),
            is_open_access: BooleanBuilder::new(),
            homepage_url: StringBuilder::new(),
            works_count: Int64Builder::new(),
            cited_by_count: Int64Builder::new(),
        })
    }

    pub fn push(&mut self, row: SourceRow<'_>) -> Result<()> {
        self.source_id.append_value(row.source_id);
        self.source_name.append_option(row.source_name);
        self.issn.append_option(row.issn);
        self.issn_l.append_option(row.issn_l);
        self.source_type.append_option(row.source_type);
        self.publisher.append_option(row.publisher);
        self.country_code.append_option(row.country_code);
        self.is_open_access.append_option(row.is_open_access);
        self.homepage_url.append_option(row.homepage_url);
        self.works_count.append_option(row.works_count);
        self.cited_by_count.append_option(row.cited_by_count);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.source_id.finish()),
            Arc::new(self.source_name.finish()),
            Arc::new(self.issn.finish()),
            Arc::new(self.issn_l.finish()),
            Arc::new(self.source_type.finish()),
            Arc::new(self.publisher.finish()),
            Arc::new(self.country_code.finish()),
            Arc::new(self.is_open_access.finish()),
            Arc::new(self.homepage_url.finish()),
            Arc::new(self.works_count.finish()),
            Arc::new(self.cited_by_count.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`FieldsSink`].
#[derive(Debug, Default)]
pub(crate) struct FieldRow<'a> {
    pub field_id: &'a str,
    pub field_name: &'a str,
    pub field_level: Option<i8>,
    pub field_type: Option<&'a str>,
    pub parent_field_id: Option<&'a str>,
    pub domain_id: Option<&'a str>,
    pub domain_name: Option<&'a str>,
    pub subfield_id: Option<&'a str>,
    pub subfield_name: Option<&'a str>,
    pub topic_id: Option<&'a str>,
    pub topic_name: Option<&'a str>,
    pub works_count: Option<i64>,
    pub cited_by_count: Option<i64>,
}

pub(crate) struct FieldsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    field_id: StringBuilder,
    field_name: StringBuilder,
    field_level: Int8Builder,
    field_type: StringBuilder,
    parent_field_id: StringBuilder,
    domain_id: StringBuilder,
    domain_name: StringBuilder,
    subfield_id: StringBuilder,
    subfield_name: StringBuilder,
    topic_id: StringBuilder,
    topic_name: StringBuilder,
    works_count: Int64Builder,
    cited_by_count: Int64Builder,
}

impl FieldsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, fields_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            field_id: StringBuilder::new(),
            field_name: StringBuilder::new(),
            field_level: Int8Builder::new(),
            field_type: StringBuilder::new(),
            parent_field_id: StringBuilder::new(),
            domain_id: StringBuilder::new(),
            domain_name: StringBuilder::new(),
            subfield_id: StringBuilder::new(),
            subfield_name: StringBuilder::new(),
            topic_id: StringBuilder::new(),
            topic_name: StringBuilder::new(),
            works_count: Int64Builder::new(),
            cited_by_count: Int64Builder::new(),
        })
    }

    pub fn push(&mut self, row: FieldRow<'_>) -> Result<()> {
        self.field_id.append_value(row.field_id);
        self.field_name.append_value(row.field_name);
        self.field_level.append_option(row.field_level);
        self.field_type.append_option(row.field_type);
        self.parent_field_id.append_option(row.parent_field_id);
        self.domain_id.append_option(row.domain_id);
        self.domain_name.append_option(row.domain_name);
        self.subfield_id.append_option(row.subfield_id);
        self.subfield_name.append_option(row.subfield_name);
        self.topic_id.append_option(row.topic_id);
        self.topic_name.append_option(row.topic_name);
        self.works_count.append_option(row.works_count);
        self.cited_by_count.append_option(row.cited_by_count);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.field_id.finish()),
            Arc::new(self.field_name.finish()),
            Arc::new(self.field_level.finish()),
            Arc::new(self.field_type.finish()),
            Arc::new(self.parent_field_id.finish()),
            Arc::new(self.domain_id.finish()),
            Arc::new(self.domain_name.finish()),
            Arc::new(self.subfield_id.finish()),
            Arc::new(self.subfield_name.finish()),
            Arc::new(self.topic_id.finish()),
            Arc::new(self.topic_name.finish()),
            Arc::new(self.works_count.finish()),
            Arc::new(self.cited_by_count.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperFieldsSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperFieldRow<'a> {
    pub paper_id: &'a str,
    pub field_id: &'a str,
    pub field_level: Option<i8>,
    pub score: Option<f64>,
    pub is_primary: Option<bool>,
    pub field_type: Option<&'a str>,
    pub domain_id: Option<&'a str>,
    pub subfield_id: Option<&'a str>,
    pub field_id_l1: Option<&'a str>,
}

pub(crate) struct PaperFieldsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    paper_id: StringBuilder,
    field_id: StringBuilder,
    field_level: Int8Builder,
    score: Float64Builder,
    is_primary: BooleanBuilder,
    field_type: StringBuilder,
    domain_id: StringBuilder,
    subfield_id: StringBuilder,
    field_id_l1: StringBuilder,
}

impl PaperFieldsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, paper_fields_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            paper_id: StringBuilder::new(),
            field_id: StringBuilder::new(),
            field_level: Int8Builder::new(),
            score: Float64Builder::new(),
            is_primary: BooleanBuilder::new(),
            field_type: StringBuilder::new(),
            domain_id: StringBuilder::new(),
            subfield_id: StringBuilder::new(),
            field_id_l1: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: PaperFieldRow<'_>) -> Result<()> {
        self.paper_id.append_value(row.paper_id);
        self.field_id.append_value(row.field_id);
        self.field_level.append_option(row.field_level);
        self.score.append_option(row.score);
        self.is_primary.append_option(row.is_primary);
        self.field_type.append_option(row.field_type);
        self.domain_id.append_option(row.domain_id);
        self.subfield_id.append_option(row.subfield_id);
        self.field_id_l1.append_option(row.field_id_l1);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.field_id.finish()),
            Arc::new(self.field_level.finish()),
            Arc::new(self.score.finish()),
            Arc::new(self.is_primary.finish()),
            Arc::new(self.field_type.finish()),
            Arc::new(self.domain_id.finish()),
            Arc::new(self.subfield_id.finish()),
            Arc::new(self.field_id_l1.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperSourcesSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperSourceRow<'a> {
    pub paper_id: &'a str,
    pub source_id: &'a str,
    pub is_primary: Option<bool>,
    pub is_open_access: Option<bool>,
    pub landing_page_url: Option<&'a str>,
    pub pdf_url: Option<&'a str>,
    pub license: Option<&'a str>,
    pub version: Option<&'a str>,
}

pub(crate) struct PaperSourcesSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    paper_id: StringBuilder,
    source_id: StringBuilder,
    is_primary: BooleanBuilder,
    is_open_access: BooleanBuilder,
    landing_page_url: StringBuilder,
    pdf_url: StringBuilder,
    license: StringBuilder,
    version: StringBuilder,
}

impl PaperSourcesSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, paper_sources_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            paper_id: StringBuilder::new(),
            source_id: StringBuilder::new(),
            is_primary: BooleanBuilder::new(),
            is_open_access: BooleanBuilder::new(),
            landing_page_url: StringBuilder::new(),
            pdf_url: StringBuilder::new(),
            license: StringBuilder::new(),
            version: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: PaperSourceRow<'_>) -> Result<()> {
        self.paper_id.append_value(row.paper_id);
        self.source_id.append_value(row.source_id);
        self.is_primary.append_option(row.is_primary);
        self.is_open_access.append_option(row.is_open_access);
        self.landing_page_url.append_option(row.landing_page_url);
        self.pdf_url.append_option(row.pdf_url);
        self.license.append_option(row.license);
        self.version.append_option(row.version);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.source_id.finish()),
            Arc::new(self.is_primary.finish()),
            Arc::new(self.is_open_access.finish()),
            Arc::new(self.landing_page_url.finish()),
            Arc::new(self.pdf_url.finish()),
            Arc::new(self.license.finish()),
            Arc::new(self.version.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperAbstractsSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperAbstractRow<'a> {
    pub paper_id: &'a str,
    pub title: Option<&'a str>,
    pub abstract_text: Option<&'a str>,
    pub language: Option<&'a str>,
}

pub(crate) struct PaperAbstractsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    buffered_bytes: usize,
    paper_id: StringBuilder,
    title: StringBuilder,
    abstract_text: StringBuilder,
    language: StringBuilder,
}

impl PaperAbstractsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, paper_abstracts_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            buffered_bytes: 0,
            paper_id: StringBuilder::new(),
            title: StringBuilder::new(),
            abstract_text: StringBuilder::new(),
            language: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: PaperAbstractRow<'_>) -> Result<()> {
        self.buffered_bytes += row.paper_id.len()
            + row.title.map_or(0, str::len)
            + row.abstract_text.map_or(0, str::len);
        self.paper_id.append_value(row.paper_id);
        self.title.append_option(row.title);
        self.abstract_text.append_option(row.abstract_text);
        self.language.append_option(row.language);
        self.buffered += 1;
        if self.buffered >= self.batch_size || self.buffered_bytes >= MAX_TEXT_BUFFER_BYTES {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.title.finish()),
            Arc::new(self.abstract_text.finish()),
            Arc::new(self.language.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        self.buffered_bytes = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`PaperGrantsSink`].
#[derive(Debug, Default)]
pub(crate) struct PaperGrantRow<'a> {
    pub paper_id: &'a str,
    pub funder_id: Option<&'a str>,
    pub funder_name: Option<&'a str>,
    pub grant_id: Option<&'a str>,
    pub acronym: Option<&'a str>,
    pub country: Option<&'a str>,
}

pub(crate) struct PaperGrantsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    paper_id: StringBuilder,
    funder_id: StringBuilder,
    funder_name: StringBuilder,
    grant_id: StringBuilder,
    acronym: StringBuilder,
    country: StringBuilder,
}

impl PaperGrantsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, paper_grants_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            paper_id: StringBuilder::new(),
            funder_id: StringBuilder::new(),
            funder_name: StringBuilder::new(),
            grant_id: StringBuilder::new(),
            acronym: StringBuilder::new(),
            country: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, row: PaperGrantRow<'_>) -> Result<()> {
        self.paper_id.append_value(row.paper_id);
        self.funder_id.append_option(row.funder_id);
        self.funder_name.append_option(row.funder_name);
        self.grant_id.append_option(row.grant_id);
        self.acronym.append_option(row.acronym);
        self.country.append_option(row.country);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.paper_id.finish()),
            Arc::new(self.funder_id.finish()),
            Arc::new(self.funder_name.finish()),
            Arc::new(self.grant_id.finish()),
            Arc::new(self.acronym.finish()),
            Arc::new(self.country.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

/// Borrowed row view inserted into [`FundersSink`].
#[derive(Debug, Default)]
pub(crate) struct FunderRow<'a> {
    pub funder_id: &'a str,
    pub funder_name: Option<&'a str>,
    pub country_code: Option<&'a str>,
    pub ror: Option<&'a str>,
    pub homepage_url: Option<&'a str>,
    pub grants_count: Option<i64>,
    pub works_count: Option<i64>,
    pub cited_by_count: Option<i64>,
}

pub(crate) struct FundersSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    funder_id: StringBuilder,
    funder_name: StringBuilder,
    country_code: StringBuilder,
    ror: StringBuilder,
    homepage_url: StringBuilder,
    grants_count: Int64Builder,
    works_count: Int64Builder,
    cited_by_count: Int64Builder,
}

impl FundersSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, funders_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            funder_id: StringBuilder::new(),
            funder_name: StringBuilder::new(),
            country_code: StringBuilder::new(),
            ror: StringBuilder::new(),
            homepage_url: StringBuilder::new(),
            grants_count: Int64Builder::new(),
            works_count: Int64Builder::new(),
            cited_by_count: Int64Builder::new(),
        })
    }

    pub fn push(&mut self, row: FunderRow<'_>) -> Result<()> {
        self.funder_id.append_value(row.funder_id);
        self.funder_name.append_option(row.funder_name);
        self.country_code.append_option(row.country_code);
        self.ror.append_option(row.ror);
        self.homepage_url.append_option(row.homepage_url);
        self.grants_count.append_option(row.grants_count);
        self.works_count.append_option(row.works_count);
        self.cited_by_count.append_option(row.cited_by_count);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.funder_id.finish()),
            Arc::new(self.funder_name.finish()),
            Arc::new(self.country_code.finish()),
            Arc::new(self.ror.finish()),
            Arc::new(self.homepage_url.finish()),
            Arc::new(self.grants_count.finish()),
            Arc::new(self.works_count.finish()),
            Arc::new(self.cited_by_count.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

pub(crate) struct AffiliationAssociationsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    affiliation_id: StringBuilder,
    associated_affiliation_id: StringBuilder,
    relationship: StringBuilder,
}

impl AffiliationAssociationsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, affiliation_associations_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            affiliation_id: StringBuilder::new(),
            associated_affiliation_id: StringBuilder::new(),
            relationship: StringBuilder::new(),
        })
    }

    pub fn push(
        &mut self,
        affiliation_id: &str,
        associated_affiliation_id: &str,
        relationship: Option<&str>,
    ) -> Result<()> {
        self.affiliation_id.append_value(affiliation_id);
        self.associated_affiliation_id
            .append_value(associated_affiliation_id);
        self.relationship.append_option(relationship);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.affiliation_id.finish()),
            Arc::new(self.associated_affiliation_id.finish()),
            Arc::new(self.relationship.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}

pub(crate) struct DeletedPmidsSink {
    writer: ParquetTableWriter,
    batch_size: usize,
    buffered: usize,
    pmid: StringBuilder,
    version: StringBuilder,
}

impl DeletedPmidsSink {
    pub fn try_new(path: impl AsRef<Path>, config: &ParseConfig) -> Result<Self> {
        let batch_size = config.effective_batch_size();
        let writer = ParquetTableWriter::try_new(path, deleted_pmids_schema(), config)?;
        Ok(Self {
            writer,
            batch_size,
            buffered: 0,
            pmid: StringBuilder::new(),
            version: StringBuilder::new(),
        })
    }

    pub fn push(&mut self, pmid: &str, version: Option<&str>) -> Result<()> {
        self.pmid.append_value(pmid);
        self.version.append_option(version);
        self.buffered += 1;
        if self.buffered >= self.batch_size {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let cols: Vec<ArrayRef> = vec![
            Arc::new(self.pmid.finish()),
            Arc::new(self.version.finish()),
        ];
        let batch = RecordBatch::try_new(Arc::clone(self.writer.schema()), cols)?;
        self.writer.write_batch(&batch)?;
        self.buffered = 0;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.flush_batch()?;
        self.writer.finish()
    }
}
