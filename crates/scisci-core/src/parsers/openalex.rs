//! Bounded-memory streaming JSONL / JSONL.gz parser for modern 2026 OpenAlex snapshots.
//!
//! Supports `works`, `authors`, `sources`, `institutions`, `topics` (including the 4-level
//! `domain -> field -> subfield -> topic` hierarchy), and `funders` using `MultiGzDecoder` and
//! single-pass fan-out into canonical ZSTD Parquet shards. Deprecated OpenAlex `concepts` and
//! `x_concepts` fields are intentionally ignored.

use std::path::Path;

use rayon::prelude::*;
use serde::Deserialize;

use crate::error::Result;
use crate::parsers::common::{
    deserialize_null_default, normalize_doi_opt, normalize_orcid, parse_date_to_days_since_epoch,
    read_line_reusing, strip_openalex_prefix, strip_pmcid_prefix, strip_pubmed_prefix,
    table_output_path, AffiliationAssociationsSink, AffiliationRow, AffiliationsSink, AuthorRow,
    AuthorsSink, FieldRow, FieldsSink, FunderRow, FundersSink, InvertedIndexAbstract,
    InvertedIndexPresence, PaaRow, PaperAbstractRow, PaperAbstractsSink,
    PaperAuthorAffiliationSink, PaperFieldRow, PaperFieldsSink, PaperGrantRow, PaperGrantsSink,
    PaperRefRow, PaperRefsSink, PaperRow, PaperSourceRow, PaperSourcesSink, PapersSink,
    ParseConfig, SourceRow, SourcesSink,
};
use crate::parsers::{open_maybe_gzip_reader, ParserStats};

// ============================================================================
// Serde Deserialization Models (zero deprecated `concepts` / `x_concepts`)
// ============================================================================

#[derive(Debug, Default, Deserialize)]
struct OaIdName {
    id: Option<String>,
    display_name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaTopicRef {
    id: Option<String>,
    score: Option<f64>,
    subfield: Option<OaIdName>,
    field: Option<OaIdName>,
    domain: Option<OaIdName>,
}

#[derive(Debug, Default, Deserialize)]
struct OaBiblio {
    volume: Option<String>,
    issue: Option<String>,
    first_page: Option<String>,
    last_page: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaOpenAccess {
    is_oa: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct OaWorkIds {
    pmid: Option<String>,
    pmcid: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaLocationSource {
    id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaLocation {
    is_oa: Option<bool>,
    landing_page_url: Option<String>,
    pdf_url: Option<String>,
    license: Option<String>,
    version: Option<String>,
    source: Option<OaLocationSource>,
}

#[derive(Debug, Default, Deserialize)]
struct OaAuthorshipAuthor {
    id: Option<String>,
    display_name: Option<String>,
    orcid: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaAuthorshipInstitution {
    id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaAuthorship {
    author_position: Option<String>,
    is_corresponding: Option<bool>,
    raw_author_name: Option<String>,
    raw_affiliation_string: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    raw_affiliation_strings: Vec<String>,
    author: Option<OaAuthorshipAuthor>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    institutions: Vec<OaAuthorshipInstitution>,
}

#[derive(Debug, Default, Deserialize)]
struct OaAward {
    funder_award_id: Option<String>,
    funder_id: Option<String>,
    funder_display_name: Option<String>,
    id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct OaLegacyGrant {
    funder: Option<String>,
    funder_display_name: Option<String>,
    award_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OaWork<A> {
    id: Option<String>,
    doi: Option<String>,
    title: Option<String>,
    display_name: Option<String>,
    publication_year: Option<i32>,
    publication_date: Option<String>,
    #[serde(rename = "type")]
    doc_type: Option<String>,
    language: Option<String>,
    is_retracted: Option<bool>,
    open_access: Option<OaOpenAccess>,
    cited_by_count: Option<i64>,
    referenced_works_count: Option<i64>,
    authors_count: Option<i32>,
    institutions_distinct_count: Option<i32>,
    ids: Option<OaWorkIds>,
    biblio: Option<OaBiblio>,
    primary_location: Option<OaLocation>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    locations: Vec<OaLocation>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    referenced_works: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    authorships: Vec<OaAuthorship>,
    primary_topic: Option<OaTopicRef>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    topics: Vec<OaTopicRef>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    awards: Vec<OaAward>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    grants: Vec<OaLegacyGrant>,
    #[serde(default)]
    abstract_inverted_index: A,
}

impl<A> OaWork<A> {
    fn into_unit(self) -> OaWork<()> {
        OaWork {
            id: self.id,
            doi: self.doi,
            title: self.title,
            display_name: self.display_name,
            publication_year: self.publication_year,
            publication_date: self.publication_date,
            doc_type: self.doc_type,
            language: self.language,
            is_retracted: self.is_retracted,
            open_access: self.open_access,
            cited_by_count: self.cited_by_count,
            referenced_works_count: self.referenced_works_count,
            authors_count: self.authors_count,
            institutions_distinct_count: self.institutions_distinct_count,
            ids: self.ids,
            biblio: self.biblio,
            primary_location: self.primary_location,
            locations: self.locations,
            referenced_works: self.referenced_works,
            authorships: self.authorships,
            primary_topic: self.primary_topic,
            topics: self.topics,
            awards: self.awards,
            grants: self.grants,
            abstract_inverted_index: (),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct OaSummaryStats {
    h_index: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct OaAuthor {
    id: Option<String>,
    display_name: Option<String>,
    orcid: Option<String>,
    works_count: Option<i32>,
    cited_by_count: Option<i64>,
    summary_stats: Option<OaSummaryStats>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    last_known_institutions: Vec<OaIdName>,
    last_known_institution: Option<OaIdName>,
}

#[derive(Debug, Deserialize)]
struct OaSource {
    id: Option<String>,
    display_name: Option<String>,
    #[serde(default)]
    issn: Option<Vec<String>>,
    issn_l: Option<String>,
    #[serde(rename = "type")]
    source_type: Option<String>,
    host_organization: Option<String>,
    host_organization_name: Option<String>,
    country_code: Option<String>,
    is_oa: Option<bool>,
    homepage_url: Option<String>,
    works_count: Option<i64>,
    cited_by_count: Option<i64>,
}

#[derive(Debug, Default, Deserialize)]
struct OaGeo {
    city: Option<String>,
    latitude: Option<f64>,
    longitude: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct OaAssociatedInstitution {
    id: Option<String>,
    relationship: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OaInstitution {
    id: Option<String>,
    display_name: Option<String>,
    ror: Option<String>,
    country_code: Option<String>,
    #[serde(rename = "type")]
    affiliation_type: Option<String>,
    works_count: Option<i32>,
    cited_by_count: Option<i64>,
    homepage_url: Option<String>,
    geo: Option<OaGeo>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    associated_institutions: Vec<OaAssociatedInstitution>,
}

#[derive(Debug, Deserialize)]
struct OaTaxonomyEntity {
    id: Option<String>,
    display_name: Option<String>,
    domain: Option<OaIdName>,
    field: Option<OaIdName>,
    subfield: Option<OaIdName>,
    works_count: Option<i64>,
    cited_by_count: Option<i64>,
}

#[derive(Debug, Default, Deserialize)]
struct OaFunderIds {
    ror: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OaFunder {
    id: Option<String>,
    display_name: Option<String>,
    country_code: Option<String>,
    ids: Option<OaFunderIds>,
    homepage_url: Option<String>,
    awards_count: Option<i64>,
    grants_count: Option<i64>,
    works_count: Option<i64>,
    cited_by_count: Option<i64>,
}

// ============================================================================
// Works Single-Pass Fan-Out Parser
// ============================================================================

/// Stream a single OpenAlex `works` JSONL / JSONL.gz file into canonical Parquet tables inside
/// `output_dir`: `papers.parquet`, `paper_refs.parquet`, `paper_author_affiliation.parquet`,
/// `paper_fields.parquet`, `paper_sources.parquet`, `paper_grants.parquet`, and (when
/// `config.include_text` is `true`) `paper_abstracts.parquet`.
pub fn parse_openalex_works_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_works_shard(input, output_dir, None, config)
}

/// Parse multiple OpenAlex `works` JSONL / JSONL.gz shards in parallel via Rayon.
///
/// Each input file is streamed on a worker thread into its own shard files under
/// `output_dir/<table>/part-XXXXX.parquet` so peak memory stays O(`batch_size`) per worker.
pub fn parse_openalex_works_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, path)| parse_openalex_works_shard(path.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_works_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut papers =
        PapersSink::try_new(table_output_path(output_dir, "papers", shard_index), config)?;
    let mut refs = PaperRefsSink::try_new(
        table_output_path(output_dir, "paper_refs", shard_index),
        config,
        false,
    )?;
    let mut paa = PaperAuthorAffiliationSink::try_new(
        table_output_path(output_dir, "paper_author_affiliation", shard_index),
        config,
    )?;
    let mut paper_fields = PaperFieldsSink::try_new(
        table_output_path(output_dir, "paper_fields", shard_index),
        config,
    )?;
    let mut paper_sources = PaperSourcesSink::try_new(
        table_output_path(output_dir, "paper_sources", shard_index),
        config,
    )?;
    let mut paper_grants = PaperGrantsSink::try_new(
        table_output_path(output_dir, "paper_grants", shard_index),
        config,
    )?;
    let mut abstracts = if config.include_text {
        Some(PaperAbstractsSink::try_new(
            table_output_path(output_dir, "paper_abstracts", shard_index),
            config,
        )?)
    } else {
        None
    };

    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(8192);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;

        let (work, abstract_text, has_valid_abstract) = if config.include_text {
            let mut parsed: OaWork<InvertedIndexAbstract> = serde_json::from_str(trimmed)?;
            let abs = parsed.abstract_inverted_index.0.take();
            let has_abs = abs.is_some();
            (parsed.into_unit(), abs, has_abs)
        } else {
            let parsed: OaWork<InvertedIndexPresence> = serde_json::from_str(trimmed)?;
            let has_abs = parsed.abstract_inverted_index.0;
            (parsed.into_unit(), None, has_abs)
        };

        let Some(raw_id) = work.id.as_deref() else {
            stats.records_skipped += 1;
            continue;
        };
        let paper_id = strip_openalex_prefix(raw_id);
        if paper_id.is_empty() {
            stats.records_skipped += 1;
            continue;
        }

        let doi = normalize_doi_opt(work.doi.as_deref());
        let title = work
            .title
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| work.display_name.as_deref().filter(|s| !s.is_empty()));
        let year = work.publication_year.and_then(|y| i16::try_from(y).ok());
        let pub_date = work
            .publication_date
            .as_deref()
            .and_then(parse_date_to_days_since_epoch);
        let primary_source_id = work
            .primary_location
            .as_ref()
            .and_then(|loc| loc.source.as_ref())
            .and_then(|src| src.id.as_deref())
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());

        let reference_count = work
            .referenced_works_count
            .or(Some(work.referenced_works.len() as i64));
        let team_size = work
            .authors_count
            .or_else(|| i32::try_from(work.authorships.len()).ok());
        let pmid = work
            .ids
            .as_ref()
            .and_then(|ids| ids.pmid.as_deref())
            .map(strip_pubmed_prefix)
            .filter(|s| !s.is_empty());
        let pmcid = work
            .ids
            .as_ref()
            .and_then(|ids| ids.pmcid.as_deref())
            .map(strip_pmcid_prefix)
            .filter(|s| !s.is_empty());
        let biblio = work.biblio.as_ref();

        papers.push(PaperRow {
            paper_id,
            doi: doi.as_deref(),
            title,
            year,
            publication_date: pub_date,
            doc_type: work.doc_type.as_deref(),
            language: work.language.as_deref(),
            is_retracted: work.is_retracted,
            is_open_access: work.open_access.as_ref().and_then(|oa| oa.is_oa),
            cited_by_count: work.cited_by_count,
            reference_count,
            team_size,
            institution_count: work.institutions_distinct_count,
            has_valid_abstract: Some(has_valid_abstract),
            source_id: primary_source_id,
            volume: biblio.and_then(|b| b.volume.as_deref()),
            issue: biblio.and_then(|b| b.issue.as_deref()),
            first_page: biblio.and_then(|b| b.first_page.as_deref()),
            last_page: biblio.and_then(|b| b.last_page.as_deref()),
            pmid,
            pmcid,
            arxiv_id: None,
            wos_uid: None,
            s2_corpus_id: None,
        })?;

        // Fan-out 1: references
        for raw_ref in &work.referenced_works {
            let cited_id = strip_openalex_prefix(raw_ref);
            if !cited_id.is_empty() {
                refs.push(PaperRefRow {
                    citing_paper_id: paper_id,
                    cited_paper_id: Some(cited_id),
                    citing_year: year,
                    ..PaperRefRow::default()
                })?;
            }
        }

        // Fan-out 2: paper_author_affiliation
        for (idx, auth) in work.authorships.iter().enumerate() {
            let seq = i32::try_from(idx + 1).ok();
            let author_id = auth
                .author
                .as_ref()
                .and_then(|a| a.id.as_deref())
                .map(strip_openalex_prefix)
                .filter(|s| !s.is_empty());
            let orcid = auth
                .author
                .as_ref()
                .and_then(|a| a.orcid.as_deref())
                .map(normalize_orcid)
                .filter(|s| !s.is_empty());
            let raw_author_name = auth
                .raw_author_name
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    auth.author
                        .as_ref()
                        .and_then(|a| a.display_name.as_deref())
                        .filter(|s| !s.is_empty())
                });
            let joined_affils: Option<String> = if !auth.raw_affiliation_strings.is_empty() {
                let joined = auth
                    .raw_affiliation_strings
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("; ");
                (!joined.is_empty()).then_some(joined)
            } else {
                auth.raw_affiliation_string
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            };

            let inst_ids: Vec<&str> = auth
                .institutions
                .iter()
                .filter_map(|inst| inst.id.as_deref())
                .map(strip_openalex_prefix)
                .filter(|s| !s.is_empty())
                .collect();

            if inst_ids.is_empty() {
                paa.push(PaaRow {
                    paper_id,
                    author_id,
                    affiliation_id: None,
                    author_position: seq,
                    author_position_label: auth.author_position.as_deref(),
                    is_corresponding: auth.is_corresponding,
                    raw_author_name,
                    orcid,
                    raw_affiliation_string: joined_affils.as_deref(),
                })?;
            } else {
                for inst_id in inst_ids {
                    paa.push(PaaRow {
                        paper_id,
                        author_id,
                        affiliation_id: Some(inst_id),
                        author_position: seq,
                        author_position_label: auth.author_position.as_deref(),
                        is_corresponding: auth.is_corresponding,
                        raw_author_name,
                        orcid,
                        raw_affiliation_string: joined_affils.as_deref(),
                    })?;
                }
            }
        }

        // Fan-out 3: paper_fields (modern 4-level topics: domain -> field -> subfield -> topic)
        let primary_topic_id = work
            .primary_topic
            .as_ref()
            .and_then(|t| t.id.as_deref())
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());

        if !work.topics.is_empty() {
            for topic in &work.topics {
                emit_oa_topic_row(&mut paper_fields, paper_id, topic, primary_topic_id)?;
            }
        } else if let Some(ref primary) = work.primary_topic {
            emit_oa_topic_row(&mut paper_fields, paper_id, primary, primary_topic_id)?;
        }

        // Fan-out 4: paper_sources
        let mut emitted_any_source = false;
        for loc in &work.locations {
            let Some(src_id) = loc
                .source
                .as_ref()
                .and_then(|s| s.id.as_deref())
                .map(strip_openalex_prefix)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            emitted_any_source = true;
            paper_sources.push(PaperSourceRow {
                paper_id,
                source_id: src_id,
                is_primary: Some(primary_source_id == Some(src_id)),
                is_open_access: loc.is_oa,
                landing_page_url: loc.landing_page_url.as_deref(),
                pdf_url: loc.pdf_url.as_deref(),
                license: loc.license.as_deref(),
                version: loc.version.as_deref(),
            })?;
        }
        if !emitted_any_source {
            if let Some(loc) = work.primary_location.as_ref() {
                if let Some(src_id) = primary_source_id {
                    paper_sources.push(PaperSourceRow {
                        paper_id,
                        source_id: src_id,
                        is_primary: Some(true),
                        is_open_access: loc.is_oa,
                        landing_page_url: loc.landing_page_url.as_deref(),
                        pdf_url: loc.pdf_url.as_deref(),
                        license: loc.license.as_deref(),
                        version: loc.version.as_deref(),
                    })?;
                }
            }
        }

        // Fan-out 5: paper_grants (2026 `awards` with fallback to legacy `grants`)
        if !work.awards.is_empty() {
            for award in &work.awards {
                let funder_id = award
                    .funder_id
                    .as_deref()
                    .map(strip_openalex_prefix)
                    .filter(|s| !s.is_empty());
                let grant_id = award
                    .funder_award_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        award
                            .id
                            .as_deref()
                            .map(strip_openalex_prefix)
                            .filter(|s| !s.is_empty())
                    });
                if funder_id.is_some() || grant_id.is_some() {
                    paper_grants.push(PaperGrantRow {
                        paper_id,
                        funder_id,
                        funder_name: award.funder_display_name.as_deref(),
                        grant_id,
                        acronym: None,
                        country: None,
                    })?;
                }
            }
        } else {
            for grant in &work.grants {
                let funder_id = grant
                    .funder
                    .as_deref()
                    .map(strip_openalex_prefix)
                    .filter(|s| !s.is_empty());
                let grant_id = grant.award_id.as_deref().filter(|s| !s.is_empty());
                if funder_id.is_some() || grant_id.is_some() {
                    paper_grants.push(PaperGrantRow {
                        paper_id,
                        funder_id,
                        funder_name: grant.funder_display_name.as_deref(),
                        grant_id,
                        acronym: None,
                        country: None,
                    })?;
                }
            }
        }

        // Fan-out 6: optional paper_abstracts
        if let Some(abs_sink) = abstracts.as_mut() {
            if title.is_some() || abstract_text.is_some() {
                abs_sink.push(PaperAbstractRow {
                    paper_id,
                    title,
                    abstract_text: abstract_text.as_deref(),
                    language: work.language.as_deref(),
                })?;
            }
        }
    }

    stats.rows_written += papers.finish()?;
    stats.rows_written += refs.finish()?;
    stats.rows_written += paa.finish()?;
    stats.rows_written += paper_fields.finish()?;
    stats.rows_written += paper_sources.finish()?;
    stats.rows_written += paper_grants.finish()?;
    if let Some(abs_sink) = abstracts {
        stats.rows_written += abs_sink.finish()?;
    }

    Ok(stats)
}

fn emit_oa_topic_row(
    sink: &mut PaperFieldsSink,
    paper_id: &str,
    topic: &OaTopicRef,
    primary_topic_id: Option<&str>,
) -> Result<()> {
    let Some(topic_id) = topic
        .id
        .as_deref()
        .map(strip_openalex_prefix)
        .filter(|s| !s.is_empty())
    else {
        return Ok(());
    };
    let domain_id = topic
        .domain
        .as_ref()
        .and_then(|d| d.id.as_deref())
        .map(strip_openalex_prefix)
        .filter(|s| !s.is_empty());
    let field_id_l1 = topic
        .field
        .as_ref()
        .and_then(|f| f.id.as_deref())
        .map(strip_openalex_prefix)
        .filter(|s| !s.is_empty());
    let subfield_id = topic
        .subfield
        .as_ref()
        .and_then(|sf| sf.id.as_deref())
        .map(strip_openalex_prefix)
        .filter(|s| !s.is_empty());

    sink.push(PaperFieldRow {
        paper_id,
        field_id: topic_id,
        field_level: Some(3),
        score: topic.score,
        is_primary: Some(primary_topic_id == Some(topic_id)),
        field_type: Some("topic"),
        domain_id,
        subfield_id,
        field_id_l1,
    })
}

// ============================================================================
// Entity Snapshot Parsers: authors, sources, institutions, topics, funders
// ============================================================================

/// Stream a single OpenAlex `authors` JSONL / JSONL.gz file into `output_dir/authors.parquet`.
pub fn parse_openalex_authors_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_authors_shard(input, output_dir, None, config)
}

/// Stream multiple OpenAlex `authors` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_openalex_authors_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_openalex_authors_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_authors_shard(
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
    let mut line = String::with_capacity(4096);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: OaAuthor = serde_json::from_str(trimmed)?;
        let Some(author_id) = rec
            .id
            .as_deref()
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };
        let orcid = rec
            .orcid
            .as_deref()
            .map(normalize_orcid)
            .filter(|s| !s.is_empty());
        let last_inst = rec
            .last_known_institutions
            .first()
            .and_then(|i| i.id.as_deref())
            .or_else(|| {
                rec.last_known_institution
                    .as_ref()
                    .and_then(|i| i.id.as_deref())
            })
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());

        sink.push(AuthorRow {
            author_id,
            author_name: rec.display_name.as_deref(),
            orcid,
            h_index: rec.summary_stats.as_ref().and_then(|s| s.h_index),
            productivity: rec.works_count,
            cited_by_count: rec.cited_by_count,
            last_known_institution_id: last_inst,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single OpenAlex `sources` JSONL / JSONL.gz file into `output_dir/sources.parquet`.
pub fn parse_openalex_sources_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_sources_shard(input, output_dir, None, config)
}

/// Stream multiple OpenAlex `sources` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_openalex_sources_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_openalex_sources_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_sources_shard(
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
    let mut line = String::with_capacity(4096);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: OaSource = serde_json::from_str(trimmed)?;
        let Some(source_id) = rec
            .id
            .as_deref()
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };
        let issn_joined = rec.issn.as_ref().and_then(|list| {
            let joined = list
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(";");
            (!joined.is_empty()).then_some(joined)
        });
        let publisher = rec
            .host_organization_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                rec.host_organization
                    .as_deref()
                    .map(strip_openalex_prefix)
                    .filter(|s| !s.is_empty())
            });

        sink.push(SourceRow {
            source_id,
            source_name: rec.display_name.as_deref(),
            issn: issn_joined.as_deref().or(rec.issn_l.as_deref()),
            issn_l: rec.issn_l.as_deref(),
            source_type: rec.source_type.as_deref(),
            publisher,
            country_code: rec.country_code.as_deref(),
            is_open_access: rec.is_oa,
            homepage_url: rec.homepage_url.as_deref(),
            works_count: rec.works_count,
            cited_by_count: rec.cited_by_count,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single OpenAlex `institutions` JSONL / JSONL.gz file into `affiliations.parquet` and
/// `affiliation_associations.parquet` inside `output_dir`.
pub fn parse_openalex_institutions_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_institutions_shard(input, output_dir, None, config)
}

/// Stream multiple OpenAlex `institutions` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_openalex_institutions_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| {
            parse_openalex_institutions_shard(p.as_ref(), output_dir, Some(idx), config)
        })
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_institutions_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = AffiliationsSink::try_new(
        table_output_path(output_dir, "affiliations", shard_index),
        config,
    )?;
    let mut assoc_sink = AffiliationAssociationsSink::try_new(
        table_output_path(output_dir, "affiliation_associations", shard_index),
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
        let rec: OaInstitution = serde_json::from_str(trimmed)?;
        let Some(affiliation_id) = rec
            .id
            .as_deref()
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };

        sink.push(AffiliationRow {
            affiliation_id,
            affiliation_name: rec.display_name.as_deref(),
            ror: rec.ror.as_deref(),
            country_code: rec.country_code.as_deref(),
            affiliation_type: rec.affiliation_type.as_deref(),
            productivity: rec.works_count,
            cited_by_count: rec.cited_by_count,
            homepage_url: rec.homepage_url.as_deref(),
            city: rec.geo.as_ref().and_then(|g| g.city.as_deref()),
            latitude: rec.geo.as_ref().and_then(|g| g.latitude),
            longitude: rec.geo.as_ref().and_then(|g| g.longitude),
        })?;

        for assoc in &rec.associated_institutions {
            if let Some(assoc_id) = assoc
                .id
                .as_deref()
                .map(strip_openalex_prefix)
                .filter(|s| !s.is_empty())
            {
                assoc_sink.push(affiliation_id, assoc_id, assoc.relationship.as_deref())?;
            }
        }
    }

    stats.rows_written += sink.finish()?;
    stats.rows_written += assoc_sink.finish()?;
    Ok(stats)
}

/// Stream an OpenAlex 4-level topic hierarchy JSONL / JSONL.gz file (`domains`, `fields`,
/// `subfields`, or `topics`) into `output_dir/fields.parquet`.
///
/// Preserves level prefixes (`domains/3`, `fields/17`, `subfields/1702`, `T10001`) so numeric IDs
/// across levels never collide.
pub fn parse_openalex_topics_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_topics_shard(input, output_dir, None, config)
}

/// Stream multiple OpenAlex `domains`/`fields`/`subfields`/`topics` JSONL.gz shards in parallel.
pub fn parse_openalex_topics_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_openalex_topics_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_topics_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink =
        FieldsSink::try_new(table_output_path(output_dir, "fields", shard_index), config)?;
    let mut stats = ParserStats::default();
    let mut line = String::with_capacity(4096);

    while read_line_reusing(reader.as_mut(), &mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        stats.records_read += 1;
        let rec: OaTaxonomyEntity = serde_json::from_str(trimmed)?;
        let Some(field_id) = rec
            .id
            .as_deref()
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };
        let field_name = rec.display_name.as_deref().unwrap_or(field_id);

        let domain_id = rec
            .domain
            .as_ref()
            .and_then(|d| d.id.as_deref())
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());
        let domain_name = rec.domain.as_ref().and_then(|d| d.display_name.as_deref());
        let l1_field_id = rec
            .field
            .as_ref()
            .and_then(|f| f.id.as_deref())
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());
        let subfield_id = rec
            .subfield
            .as_ref()
            .and_then(|sf| sf.id.as_deref())
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty());
        let subfield_name = rec
            .subfield
            .as_ref()
            .and_then(|sf| sf.display_name.as_deref());

        let (level, ftype, parent_id, dom_id, dom_name, sub_id, sub_name, top_id, top_name) =
            if field_id.starts_with("domains/") {
                (
                    0i8,
                    "domain",
                    None,
                    Some(field_id),
                    Some(field_name),
                    None,
                    None,
                    None,
                    None,
                )
            } else if field_id.starts_with("fields/") {
                (
                    1i8,
                    "field",
                    domain_id,
                    domain_id,
                    domain_name,
                    None,
                    None,
                    None,
                    None,
                )
            } else if field_id.starts_with("subfields/") {
                (
                    2i8,
                    "subfield",
                    l1_field_id,
                    domain_id,
                    domain_name,
                    Some(field_id),
                    Some(field_name),
                    None,
                    None,
                )
            } else {
                // Topic entity (`T...`)
                (
                    3i8,
                    "topic",
                    subfield_id.or(l1_field_id),
                    domain_id,
                    domain_name,
                    subfield_id,
                    subfield_name,
                    Some(field_id),
                    Some(field_name),
                )
            };

        sink.push(FieldRow {
            field_id,
            field_name,
            field_level: Some(level),
            field_type: Some(ftype),
            parent_field_id: parent_id,
            domain_id: dom_id,
            domain_name: dom_name,
            subfield_id: sub_id,
            subfield_name: sub_name,
            topic_id: top_id,
            topic_name: top_name,
            works_count: rec.works_count,
            cited_by_count: rec.cited_by_count,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}

/// Stream a single OpenAlex `funders` JSONL / JSONL.gz file into `output_dir/funders.parquet`.
pub fn parse_openalex_funders_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_openalex_funders_shard(input, output_dir, None, config)
}

/// Stream multiple OpenAlex `funders` JSONL / JSONL.gz shards in parallel via Rayon.
pub fn parse_openalex_funders_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_openalex_funders_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_openalex_funders_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sink = FundersSink::try_new(
        table_output_path(output_dir, "funders", shard_index),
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
        let rec: OaFunder = serde_json::from_str(trimmed)?;
        let Some(funder_id) = rec
            .id
            .as_deref()
            .map(strip_openalex_prefix)
            .filter(|s| !s.is_empty())
        else {
            stats.records_skipped += 1;
            continue;
        };

        sink.push(FunderRow {
            funder_id,
            funder_name: rec.display_name.as_deref(),
            country_code: rec.country_code.as_deref(),
            ror: rec.ids.as_ref().and_then(|ids| ids.ror.as_deref()),
            homepage_url: rec.homepage_url.as_deref(),
            grants_count: rec.awards_count.or(rec.grants_count),
            works_count: rec.works_count,
            cited_by_count: rec.cited_by_count,
        })?;
    }

    stats.rows_written += sink.finish()?;
    Ok(stats)
}
