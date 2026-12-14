//! Bounded-memory streaming JSONL / JSONL.gz parser for Semantic Scholar Academic Graph (S2AG)
//! `/datasets/v1` releases.
//!
//! Supports `papers`, `authors`, `citations`, `abstracts`, and `publication-venues` using
//! `MultiGzDecoder` and fixed-size Arrow `RecordBatch` streaming to ZSTD Parquet. When
//! `ParseConfig::include_contexts` is `false`, heavy citation `contexts` and `intents` arrays are
//! discarded directly during JSON lexing via [`serde::de::IgnoredAny`] with zero allocations.

use std::fmt;
use std::path::Path;

use rayon::prelude::*;
use rustc_hash::FxHashSet;
use serde::de::{self, Deserializer, IgnoredAny, SeqAccess, Visitor};
use serde::Deserialize;

use crate::error::Result;
use crate::parsers::common::{
    author_position_label, deserialize_null_default, normalize_doi_opt, normalize_orcid,
    parse_date_to_days_since_epoch, read_line_reusing, split_pages, table_output_path, AuthorRow,
    AuthorsSink, FieldRow, FieldsSink, PaaRow, PaperAbstractRow, PaperAbstractsSink,
    PaperAuthorAffiliationSink, PaperFieldRow, PaperFieldsSink, PaperRefRow, PaperRefsSink,
    PaperRow, PapersSink, ParseConfig, SourceRow, SourcesSink, StringOrInt,
};
use crate::parsers::{open_maybe_gzip_reader, ParserStats};

// ============================================================================
// Serde Models for S2AG `/datasets/v1`
// ============================================================================

#[derive(Debug, Default, Deserialize)]
struct S2ExternalIds {
    #[serde(rename = "DOI", alias = "doi")]
    doi: Option<String>,
    #[serde(rename = "PubMed", alias = "pubmed")]
    pubmed: Option<StringOrInt>,
    #[serde(rename = "PubMedCentral", alias = "pmc")]
    pmc: Option<StringOrInt>,
    #[serde(rename = "ArXiv", alias = "arxiv")]
    arxiv: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct S2PaperJournal {
    pages: Option<String>,
    volume: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct S2PaperAuthor {
    #[serde(rename = "authorId", alias = "authorid")]
    author_id: Option<StringOrInt>,
    name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct S2FieldOfStudy {
    category: Option<String>,
    source: Option<String>,
}

#[derive(Debug, Deserialize)]
struct S2Paper {
    #[serde(alias = "corpusId")]
    corpusid: Option<i64>,
    title: Option<String>,
    year: Option<i32>,
    #[serde(alias = "publicationDate")]
    publicationdate: Option<String>,
    venue: Option<String>,
    #[serde(alias = "publicationVenueId")]
    publicationvenueid: Option<String>,
    #[serde(alias = "referenceCount")]
    referencecount: Option<i64>,
    #[serde(alias = "citationCount")]
    citationcount: Option<i64>,
    #[serde(alias = "isOpenAccess")]
    isopenaccess: Option<bool>,
    #[serde(
        alias = "publicationTypes",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    publicationtypes: Vec<String>,
    journal: Option<S2PaperJournal>,
    #[serde(alias = "externalIds")]
    externalids: Option<S2ExternalIds>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    authors: Vec<S2PaperAuthor>,
    #[serde(
        alias = "s2FieldsOfStudy",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    s2fieldsofstudy: Vec<S2FieldOfStudy>,
}

/// Accepts either a single string or an array of strings (for S2AG author `externalids.ORCID`).
#[derive(Debug, Default)]
struct S2FirstString(Option<String>);

impl<'de> Deserialize<'de> for S2FirstString {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct V;

        impl<'de> Visitor<'de> for V {
            type Value = S2FirstString;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("null, string, or array of strings")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(S2FirstString(None))
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(S2FirstString(None))
            }

            fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
            where
                D: Deserializer<'de>,
            {
                deserializer.deserialize_any(self)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(S2FirstString((!v.is_empty()).then(|| v.to_owned())))
            }

            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(S2FirstString((!v.is_empty()).then_some(v)))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut first = None;
                while let Some(elem) = seq.next_element::<Option<String>>()? {
                    if first.is_none() {
                        if let Some(s) = elem {
                            if !s.is_empty() {
                                first = Some(s);
                            }
                        }
                    }
                }
                Ok(S2FirstString(first))
            }
        }

        deserializer.deserialize_option(V)
    }
}

#[derive(Debug, Default, Deserialize)]
struct S2AuthorExternalIds {
    #[serde(rename = "ORCID", alias = "orcid", default)]
    orcid: S2FirstString,
}

#[derive(Debug, Deserialize)]
struct S2Author {
    #[serde(alias = "authorId")]
    authorid: Option<StringOrInt>,
    name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    affiliations: Vec<String>,
    #[serde(alias = "externalIds")]
    externalids: Option<S2AuthorExternalIds>,
    #[serde(alias = "paperCount")]
    papercount: Option<i64>,
    #[serde(alias = "citationCount")]
    citationcount: Option<i64>,
    #[serde(alias = "hIndex")]
    hindex: Option<i64>,
}

/// Deserializes S2AG `intents` whether encoded as `list<str>` or `list<list<str>>`.
#[derive(Debug, Default)]
struct S2Intents(Vec<String>);

impl<'de> Deserialize<'de> for S2Intents {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum IntentItem {
            Single(String),
            Nested(Vec<String>),
        }

        let raw = Option::<Vec<Option<IntentItem>>>::deserialize(deserializer)?;
        let mut flat = Vec::new();
        if let Some(items) = raw {
            for item in items.into_iter().flatten() {
                match item {
                    IntentItem::Single(s) => {
                        if !s.is_empty() {
                            flat.push(s);
                        }
                    }
                    IntentItem::Nested(vs) => {
                        for s in vs {
                            if !s.is_empty() {
                                flat.push(s);
                            }
                        }
                    }
                }
            }
        }
        Ok(S2Intents(flat))
    }
}

/// Generic S2AG citation record avoiding `#[serde(flatten)]` overhead.
///
/// Instantiated with `C = Option<IgnoredAny>, I = Option<IgnoredAny>` when
/// `config.include_contexts == false`, skipping heavy text payloads with zero heap allocations.
#[derive(Deserialize)]
struct S2Citation<C, I> {
    #[serde(alias = "citingCorpusId")]
    citingcorpusid: Option<i64>,
    #[serde(alias = "citedCorpusId")]
    citedcorpusid: Option<i64>,
    #[serde(alias = "isInfluential")]
    isinfluential: Option<bool>,
    #[serde(default)]
    contexts: C,
    #[serde(default)]
    intents: I,
}

#[derive(Debug, Deserialize)]
struct S2Abstract {
    #[serde(alias = "corpusId")]
    corpusid: Option<i64>,
    #[serde(rename = "abstract")]
    abstract_text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct S2Venue {
    id: Option<String>,
    name: Option<String>,
    #[serde(rename = "type")]
    venue_type: Option<String>,
    issn: Option<String>,
    url: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    alternate_issns: Vec<String>,
}

// ============================================================================
// Papers Single-Pass Fan-Out Parser
// ============================================================================

/// Stream a single S2AG `papers` JSONL / JSONL.gz file into `papers.parquet`,
/// `paper_author_affiliation.parquet`, `paper_fields.parquet`, and `fields.parquet`.
pub fn parse_s2_papers_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_s2_papers_shard(input, output_dir, None, config)
}

/// Parse multiple S2AG `papers` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_s2_papers_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_s2_papers_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_s2_papers_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut papers =
        PapersSink::try_new(table_output_path(output_dir, "papers", shard_index), config)?;
    let mut paa = PaperAuthorAffiliationSink::try_new(
        table_output_path(output_dir, "paper_author_affiliation", shard_index),
        config,
    )?;
    let mut paper_fields = PaperFieldsSink::try_new(
        table_output_path(output_dir, "paper_fields", shard_index),
        config,
    )?;
    let mut fields =
        FieldsSink::try_new(table_output_path(output_dir, "fields", shard_index), config)?;

    // S2AG has ~23 distinct field-of-study categories, so per-shard dedup uses < 4 KiB.
    let mut seen_fields: FxHashSet<String> = FxHashSet::default();
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(4096);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: S2Paper = serde_json::from_str(trimmed)?;
        let Some(corpus_id) = rec.corpusid else {
            stats.records_skipped += 1;
            continue;
        };
        let paper_id = corpus_id.to_string();
        let year = rec.year.and_then(|y| i16::try_from(y).ok());
        let pub_date = rec
            .publicationdate
            .as_deref()
            .and_then(parse_date_to_days_since_epoch);
        let doc_type = rec
            .publicationtypes
            .first()
            .map(String::as_str)
            .filter(|s| !s.is_empty());
        let source_id = rec
            .publicationvenueid
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| rec.venue.as_deref().filter(|s| !s.is_empty()));
        let (first_page, last_page) = rec
            .journal
            .as_ref()
            .and_then(|j| j.pages.as_deref())
            .map(split_pages)
            .unwrap_or((None, None));
        let doi = normalize_doi_opt(rec.externalids.as_ref().and_then(|e| e.doi.as_deref()));
        let pmid = rec
            .externalids
            .as_ref()
            .and_then(|e| e.pubmed.as_ref())
            .map(|s| s.0.as_str())
            .filter(|s| !s.is_empty());
        let pmcid = rec
            .externalids
            .as_ref()
            .and_then(|e| e.pmc.as_ref())
            .map(|s| s.0.as_str())
            .filter(|s| !s.is_empty());
        let arxiv_id = rec
            .externalids
            .as_ref()
            .and_then(|e| e.arxiv.as_deref())
            .filter(|s| !s.is_empty());
        let team_size = i32::try_from(rec.authors.len()).ok();

        papers.push(PaperRow {
            paper_id: &paper_id,
            doi: doi.as_deref(),
            title: rec.title.as_deref().filter(|s| !s.is_empty()),
            year,
            publication_date: pub_date,
            doc_type,
            language: None,
            is_retracted: None,
            is_open_access: rec.isopenaccess,
            cited_by_count: rec.citationcount,
            reference_count: rec.referencecount,
            team_size,
            institution_count: None,
            has_valid_abstract: None,
            source_id,
            volume: rec
                .journal
                .as_ref()
                .and_then(|j| j.volume.as_deref())
                .filter(|s| !s.is_empty()),
            issue: None,
            first_page: first_page.as_deref(),
            last_page: last_page.as_deref(),
            pmid,
            pmcid,
            arxiv_id,
            wos_uid: None,
            s2_corpus_id: Some(corpus_id),
        })?;

        let n_authors = rec.authors.len();
        for (idx, auth) in rec.authors.iter().enumerate() {
            let seq = idx + 1;
            let author_id = auth
                .author_id
                .as_ref()
                .map(|s| s.0.as_str())
                .filter(|s| !s.is_empty());
            paa.push(PaaRow {
                paper_id: &paper_id,
                author_id,
                affiliation_id: None,
                author_position: i32::try_from(seq).ok(),
                author_position_label: Some(author_position_label(seq, n_authors)),
                is_corresponding: None,
                raw_author_name: auth.name.as_deref().filter(|s| !s.is_empty()),
                orcid: None,
                raw_affiliation_string: None,
            })?;
        }

        for fos in &rec.s2fieldsofstudy {
            let Some(category) = fos
                .category
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let source = fos.source.as_deref().filter(|s| !s.is_empty());
            paper_fields.push(PaperFieldRow {
                paper_id: &paper_id,
                field_id: category,
                field_level: Some(0),
                score: None,
                is_primary: None,
                field_type: source,
                domain_id: None,
                subfield_id: None,
                field_id_l1: None,
            })?;
            if seen_fields.insert(category.to_owned()) {
                fields.push(FieldRow {
                    field_id: category,
                    field_name: category,
                    field_level: Some(0),
                    field_type: Some("s2_fos"),
                    ..FieldRow::default()
                })?;
            }
        }
    }

    stats.rows_written += papers.finish()?;
    stats.rows_written += paa.finish()?;
    stats.rows_written += paper_fields.finish()?;
    stats.rows_written += fields.finish()?;
    Ok(stats)
}

// ============================================================================
// Authors, Citations, Abstracts, and Publication Venues
// ============================================================================

/// Stream a single S2AG `authors` JSONL / JSONL.gz file into `output_dir/authors.parquet`.
pub fn parse_s2_authors_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_s2_authors_shard(input, output_dir, None, config)
}

/// Stream multiple S2AG `authors` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_s2_authors_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_s2_authors_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_s2_authors_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = AuthorsSink::try_new(
        table_output_path(output_dir, "authors", shard_index),
        config,
    )?;
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(2048);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: S2Author = serde_json::from_str(trimmed)?;
        let Some(author_id) = rec
            .authorid
            .as_ref()
            .map(|s| s.0.trim())
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };
        let orcid = rec
            .externalids
            .as_ref()
            .and_then(|e| e.orcid.0.as_deref())
            .map(normalize_orcid)
            .filter(|s| !s.is_empty());
        let first_affil = rec
            .affiliations
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .find(|s| !s.is_empty());

        sink.push(AuthorRow {
            author_id,
            author_name: rec.name.as_deref().filter(|s| !s.is_empty()),
            orcid,
            h_index: rec.hindex.and_then(|v| i32::try_from(v).ok()),
            productivity: rec.papercount.and_then(|v| i32::try_from(v).ok()),
            cited_by_count: rec.citationcount,
            last_known_institution_id: first_affil,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single S2AG `citations` JSONL / JSONL.gz file into `output_dir/paper_refs.parquet`.
///
/// When `config.include_contexts` is `false`, `contexts` and `intents` are skipped via
/// [`serde::de::IgnoredAny`] without allocating.
pub fn parse_s2_citations_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_s2_citations_shard(input, output_dir, None, config)
}

/// Stream multiple S2AG `citations` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_s2_citations_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_s2_citations_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_s2_citations_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = PaperRefsSink::try_new(
        table_output_path(output_dir, "paper_refs", shard_index),
        config,
        config.include_contexts,
    )?;
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(4096);

    if config.include_contexts {
        while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            stats.records_read += 1;
            let rec: S2Citation<Option<Vec<String>>, Option<S2Intents>> =
                serde_json::from_str(trimmed)?;
            let (Some(citing), Some(cited)) = (rec.citingcorpusid, rec.citedcorpusid) else {
                stats.records_skipped += 1;
                continue;
            };
            let citing_s = citing.to_string();
            let cited_s = cited.to_string();
            let intents_slice = rec.intents.as_ref().map(|v| v.0.as_slice());
            sink.push(PaperRefRow {
                citing_paper_id: &citing_s,
                cited_paper_id: Some(&cited_s),
                citing_year: None,
                cited_year: None,
                is_self_citation: None,
                is_influential: rec.isinfluential,
                cited_doi: None,
                contexts: rec.contexts.as_deref(),
                intents: intents_slice,
            })?;
        }
    } else {
        while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            stats.records_read += 1;
            let rec: S2Citation<Option<IgnoredAny>, Option<IgnoredAny>> =
                serde_json::from_str(trimmed)?;
            let _ = (&rec.contexts, &rec.intents);
            let (Some(citing), Some(cited)) = (rec.citingcorpusid, rec.citedcorpusid) else {
                stats.records_skipped += 1;
                continue;
            };
            let citing_s = citing.to_string();
            let cited_s = cited.to_string();
            sink.push(PaperRefRow {
                citing_paper_id: &citing_s,
                cited_paper_id: Some(&cited_s),
                citing_year: None,
                cited_year: None,
                is_self_citation: None,
                is_influential: rec.isinfluential,
                cited_doi: None,
                contexts: None,
                intents: None,
            })?;
        }
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single S2AG `abstracts` JSONL / JSONL.gz file into `output_dir/paper_abstracts.parquet`.
pub fn parse_s2_abstracts_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_s2_abstracts_shard(input, output_dir, None, config)
}

/// Stream multiple S2AG `abstracts` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_s2_abstracts_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_s2_abstracts_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_s2_abstracts_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = PaperAbstractsSink::try_new(
        table_output_path(output_dir, "paper_abstracts", shard_index),
        config,
    )?;
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(4096);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: S2Abstract = serde_json::from_str(trimmed)?;
        let Some(corpus_id) = rec.corpusid else {
            stats.records_skipped += 1;
            continue;
        };
        let paper_id = corpus_id.to_string();
        sink.push(PaperAbstractRow {
            paper_id: &paper_id,
            title: None,
            abstract_text: rec.abstract_text.as_deref().filter(|s| !s.is_empty()),
            language: None,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single S2AG `publication-venues` JSONL / JSONL.gz file into `output_dir/sources.parquet`.
pub fn parse_s2_venues_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_s2_venues_shard(input, output_dir, None, config)
}

/// Stream multiple S2AG `publication-venues` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_s2_venues_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_s2_venues_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_s2_venues_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = SourcesSink::try_new(
        table_output_path(output_dir, "sources", shard_index),
        config,
    )?;
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(2048);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: S2Venue = serde_json::from_str(trimmed)?;
        let Some(source_id) = rec.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
            stats.records_skipped += 1;
            continue;
        };
        let issn = rec.issn.as_deref().filter(|s| !s.is_empty()).or_else(|| {
            rec.alternate_issns
                .iter()
                .map(String::as_str)
                .find(|s| !s.is_empty())
        });

        sink.push(SourceRow {
            source_id,
            source_name: rec.name.as_deref().filter(|s| !s.is_empty()),
            issn,
            issn_l: None,
            source_type: rec.venue_type.as_deref().filter(|s| !s.is_empty()),
            publisher: None,
            country_code: None,
            is_open_access: None,
            homepage_url: rec.url.as_deref().filter(|s| !s.is_empty()),
            works_count: None,
            cited_by_count: None,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}
