//! Bounded-memory streaming `quick-xml` parser for PubMed baseline and update XML files
//! (`pubmed26n*.xml` / `.xml.gz`).
//!
//! Streams `<PubmedArticle>` and `<DeleteCitation>` elements using `MultiGzDecoder` and emits
//! canonical ZSTD Parquet tables (`papers`, `paper_refs`, `paper_author_affiliation`, `sources`,
//! `paper_sources`, `fields`, `paper_fields`, `paper_grants`, `deleted_pmids`, and optionally
//! `paper_abstracts`) with O(`batch_size`) RAM per Rayon worker thread.

use std::path::Path;

use quick_xml::events::Event;
use quick_xml::reader::Reader;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::error::Result;
use crate::parsers::common::{
    append_xml_general_ref, author_position_label, days_from_civil, normalize_doi, normalize_orcid,
    parse_month_name, parse_year_i16, split_pages, table_output_path, xml_attr_local,
    DeletedPmidsSink, FieldRow, FieldsSink, PaaRow, PaperAbstractRow, PaperAbstractsSink,
    PaperAuthorAffiliationSink, PaperFieldRow, PaperFieldsSink, PaperGrantRow, PaperGrantsSink,
    PaperRefRow, PaperRefsSink, PaperRow, PaperSourceRow, PaperSourcesSink, PapersSink,
    ParseConfig, SourceRow, SourcesSink,
};
use crate::parsers::{open_maybe_gzip_reader, ParserStats};

const BOILERPLATE_AFFILIATION_PREFIX: &str =
    "for a full list of the authors' affiliations please see";

// ============================================================================
// Compact Tag Stack & Reusable Per-Article Accumulator
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PmTag {
    Other,
    PubmedArticle,
    MedlineCitation,
    Pmid,
    Article,
    Journal,
    JournalIssue,
    PubDate,
    ArticleDate,
    Title,
    Issn,
    Volume,
    Issue,
    Year,
    Month,
    Day,
    MedlineDate,
    ArticleTitle,
    Pagination,
    StartPage,
    EndPage,
    MedlinePgn,
    Abstract,
    AbstractText,
    AuthorList,
    Author,
    LastName,
    ForeName,
    Initials,
    CollectiveName,
    Identifier,
    AffiliationInfo,
    Affiliation,
    Language,
    GrantList,
    Grant,
    GrantId,
    Acronym,
    Agency,
    Country,
    PublicationTypeList,
    PublicationType,
    MedlineJournalInfo,
    NlmUniqueId,
    IssnLinking,
    ChemicalList,
    Chemical,
    NameOfSubstance,
    MeshHeadingList,
    MeshHeading,
    DescriptorName,
    PubmedData,
    History,
    PubMedPubDate,
    ArticleIdList,
    ArticleId,
    ReferenceList,
    Reference,
    DeleteCitation,
}

impl PmTag {
    #[inline]
    fn from_local_name(name: &str) -> Self {
        match name {
            "PubmedArticle" => Self::PubmedArticle,
            "MedlineCitation" => Self::MedlineCitation,
            "PMID" => Self::Pmid,
            "Article" => Self::Article,
            "Journal" => Self::Journal,
            "JournalIssue" => Self::JournalIssue,
            "PubDate" => Self::PubDate,
            "ArticleDate" => Self::ArticleDate,
            "Title" => Self::Title,
            "ISSN" => Self::Issn,
            "Volume" => Self::Volume,
            "Issue" => Self::Issue,
            "Year" => Self::Year,
            "Month" => Self::Month,
            "Day" => Self::Day,
            "MedlineDate" => Self::MedlineDate,
            "ArticleTitle" => Self::ArticleTitle,
            "Pagination" => Self::Pagination,
            "StartPage" => Self::StartPage,
            "EndPage" => Self::EndPage,
            "MedlinePgn" => Self::MedlinePgn,
            "Abstract" => Self::Abstract,
            "AbstractText" => Self::AbstractText,
            "AuthorList" => Self::AuthorList,
            "Author" => Self::Author,
            "LastName" => Self::LastName,
            "ForeName" => Self::ForeName,
            "Initials" => Self::Initials,
            "CollectiveName" => Self::CollectiveName,
            "Identifier" => Self::Identifier,
            "AffiliationInfo" => Self::AffiliationInfo,
            "Affiliation" => Self::Affiliation,
            "Language" => Self::Language,
            "GrantList" => Self::GrantList,
            "Grant" => Self::Grant,
            "GrantID" => Self::GrantId,
            "Acronym" => Self::Acronym,
            "Agency" => Self::Agency,
            "Country" => Self::Country,
            "PublicationTypeList" => Self::PublicationTypeList,
            "PublicationType" => Self::PublicationType,
            "MedlineJournalInfo" => Self::MedlineJournalInfo,
            "NlmUniqueID" => Self::NlmUniqueId,
            "ISSNLinking" => Self::IssnLinking,
            "ChemicalList" => Self::ChemicalList,
            "Chemical" => Self::Chemical,
            "NameOfSubstance" => Self::NameOfSubstance,
            "MeshHeadingList" => Self::MeshHeadingList,
            "MeshHeading" => Self::MeshHeading,
            "DescriptorName" => Self::DescriptorName,
            "PubmedData" => Self::PubmedData,
            "History" => Self::History,
            "PubMedPubDate" => Self::PubMedPubDate,
            "ArticleIdList" => Self::ArticleIdList,
            "ArticleId" => Self::ArticleId,
            "ReferenceList" => Self::ReferenceList,
            "Reference" => Self::Reference,
            "DeleteCitation" => Self::DeleteCitation,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureKind {
    MedlinePmid,
    DeletePmid,
    ArticleTitle,
    JournalTitle,
    JournalIssn,
    JournalVolume,
    JournalIssue,
    PubDateYear,
    PubDateMonth,
    PubDateDay,
    PubDateMedline,
    ArticleDateYear,
    ArticleDateMonth,
    ArticleDateDay,
    HistoryPubmedYear,
    HistoryPubmedMonth,
    HistoryPubmedDay,
    PaginationStart,
    PaginationEnd,
    PaginationMedlinePgn,
    AbstractText,
    AuthorLastName,
    AuthorForeName,
    AuthorInitials,
    AuthorCollectiveName,
    AuthorOrcid,
    AuthorAffiliation,
    Language,
    GrantId,
    GrantAcronym,
    GrantAgency,
    GrantCountry,
    PublicationType,
    JournalCountry,
    JournalNlmUniqueId,
    JournalIssnLinking,
    ChemicalName,
    MeshDescriptor,
    ArticleIdDoi,
    ArticleIdPmc,
    RefArticleIdPubmed,
    RefArticleIdDoi,
}

#[derive(Debug, Default)]
struct PartialDate {
    year: Option<i16>,
    month: Option<u32>,
    day: Option<u32>,
}

impl PartialDate {
    fn clear(&mut self) {
        self.year = None;
        self.month = None;
        self.day = None;
    }

    fn to_days(&self) -> Option<i32> {
        let y = i32::from(self.year?);
        let m = self.month.unwrap_or(1);
        let d = self.day.unwrap_or(1);
        days_from_civil(y, m, d).or_else(|| days_from_civil(y, m, 1))
    }
}

#[derive(Debug, Default)]
struct PmAuthor {
    last_name: String,
    fore_name: String,
    initials: String,
    collective_name: String,
    orcid: Option<String>,
    affiliations: Vec<String>,
}

impl PmAuthor {
    fn display_name(&self) -> Option<String> {
        if !self.collective_name.is_empty() {
            return Some(self.collective_name.clone());
        }
        let fore = if !self.fore_name.is_empty() {
            self.fore_name.as_str()
        } else {
            self.initials.as_str()
        };
        match (!fore.is_empty(), !self.last_name.is_empty()) {
            (true, true) => Some(format!("{fore} {}", self.last_name)),
            (false, true) => Some(self.last_name.clone()),
            (true, false) => Some(fore.to_owned()),
            (false, false) => None,
        }
    }
}

#[derive(Debug, Default)]
struct PmReference {
    cited_pmid: Option<String>,
    cited_doi: Option<String>,
}

#[derive(Debug, Default)]
struct PmField {
    field_id: String,
    field_name: String,
    is_major: Option<bool>,
    field_type: &'static str,
}

#[derive(Debug, Default)]
struct PmGrant {
    grant_id: Option<String>,
    acronym: Option<String>,
    agency: Option<String>,
    country: Option<String>,
}

#[derive(Debug, Default)]
struct PubMedArticleAcc {
    pmid: String,
    title: String,
    journal_title: String,
    journal_issn: String,
    journal_issn_linking: String,
    journal_nlm_id: String,
    journal_country: String,
    volume: String,
    issue: String,
    pub_date: PartialDate,
    article_date: PartialDate,
    history_pubmed_date: PartialDate,
    start_page: String,
    end_page: String,
    medline_pgn: String,
    language: String,
    doc_type: String,
    is_retracted: bool,
    doi: Option<String>,
    pmcid: Option<String>,
    abstract_parts: Vec<String>,
    authors: Vec<PmAuthor>,
    references: Vec<PmReference>,
    fields: Vec<PmField>,
    grants: Vec<PmGrant>,
}

impl PubMedArticleAcc {
    fn clear(&mut self) {
        self.pmid.clear();
        self.title.clear();
        self.journal_title.clear();
        self.journal_issn.clear();
        self.journal_issn_linking.clear();
        self.journal_nlm_id.clear();
        self.journal_country.clear();
        self.volume.clear();
        self.issue.clear();
        self.pub_date.clear();
        self.article_date.clear();
        self.history_pubmed_date.clear();
        self.start_page.clear();
        self.end_page.clear();
        self.medline_pgn.clear();
        self.language.clear();
        self.doc_type.clear();
        self.is_retracted = false;
        self.doi = None;
        self.pmcid = None;
        self.abstract_parts.clear();
        self.authors.clear();
        self.references.clear();
        self.fields.clear();
        self.grants.clear();
    }
}

/// Collapse internal ASCII whitespace runs (newlines/tabs/multiple spaces) into single spaces.
fn normalize_whitespace(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_ws = true;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn is_boilerplate_affiliation(affil: &str) -> bool {
    let trimmed = affil.trim();
    trimmed.len() >= BOILERPLATE_AFFILIATION_PREFIX.len()
        && trimmed.as_bytes()[..BOILERPLATE_AFFILIATION_PREFIX.len()]
            .eq_ignore_ascii_case(BOILERPLATE_AFFILIATION_PREFIX.as_bytes())
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Stream a single PubMed baseline or update `.xml` / `.xml.gz` file into canonical Parquet
/// tables inside `output_dir`: `papers.parquet`, `paper_refs.parquet`,
/// `paper_author_affiliation.parquet`, `sources.parquet`, `paper_sources.parquet`,
/// `fields.parquet`, `paper_fields.parquet`, `paper_grants.parquet`, `deleted_pmids.parquet`,
/// and (when `config.include_text` is `true`) `paper_abstracts.parquet`.
pub fn parse_pubmed_xml_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_pubmed_xml_shard(input, output_dir, None, config)
}

/// Stream multiple PubMed `.xml` / `.xml.gz` files in parallel via Rayon.
///
/// Each file runs independently on a worker thread, writing shards under
/// `output_dir/<table>/part-XXXXX.parquet` with bounded O(`batch_size`) memory per worker.
pub fn parse_pubmed_xml_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_pubmed_xml_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

#[allow(clippy::too_many_lines)]
fn parse_pubmed_xml_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let buf_reader = open_maybe_gzip_reader(input)?;
    let mut xml = Reader::from_reader(buf_reader);
    xml.config_mut().trim_text(false);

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
    let mut sources = SourcesSink::try_new(
        table_output_path(output_dir, "sources", shard_index),
        config,
    )?;
    let mut paper_sources = PaperSourcesSink::try_new(
        table_output_path(output_dir, "paper_sources", shard_index),
        config,
    )?;
    let mut fields =
        FieldsSink::try_new(table_output_path(output_dir, "fields", shard_index), config)?;
    let mut paper_fields = PaperFieldsSink::try_new(
        table_output_path(output_dir, "paper_fields", shard_index),
        config,
    )?;
    let mut paper_grants = PaperGrantsSink::try_new(
        table_output_path(output_dir, "paper_grants", shard_index),
        config,
    )?;
    let mut deleted_pmids = DeletedPmidsSink::try_new(
        table_output_path(output_dir, "deleted_pmids", shard_index),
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

    // Per-shard dedup for bounded vocabularies (journals and MeSH/chemical descriptors).
    let mut seen_sources: FxHashSet<String> = FxHashSet::default();
    let mut seen_fields: FxHashSet<String> = FxHashSet::default();

    let mut stats = ParserStats::default();
    let mut xml_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut stack: Vec<PmTag> = Vec::with_capacity(16);

    let mut in_article = false;
    let mut in_delete_citation = false;
    let mut in_history_pubmed_date = false;
    let mut ref_list_depth: usize = 0;

    let mut article = PubMedArticleAcc::default();
    let mut cur_author: Option<PmAuthor> = None;
    let mut cur_ref: Option<PmReference> = None;
    let mut cur_grant: Option<PmGrant> = None;

    let mut capture: Option<(CaptureKind, usize)> = None;
    let mut text_buf = String::with_capacity(512);
    let mut pending_label: Option<String> = None;
    let mut pending_ui: Option<String> = None;
    let mut pending_major: Option<bool> = None;
    let mut pending_pmid_version: Option<String> = None;

    loop {
        xml_buf.clear();
        match xml.read_event_into(&mut xml_buf)? {
            Event::Start(e) => {
                let tag = PmTag::from_local_name(e.local_name().as_ref());
                let parent = stack.last().copied();
                let grandparent = stack
                    .len()
                    .checked_sub(2)
                    .and_then(|i| stack.get(i).copied());
                stack.push(tag);
                let depth = stack.len();

                if tag == PmTag::PubmedArticle {
                    in_article = true;
                    in_history_pubmed_date = false;
                    ref_list_depth = 0;
                    article.clear();
                    cur_author = None;
                    cur_ref = None;
                    cur_grant = None;
                    continue;
                }

                if tag == PmTag::DeleteCitation {
                    in_delete_citation = true;
                    continue;
                }

                if in_delete_citation && tag == PmTag::Pmid && parent == Some(PmTag::DeleteCitation)
                {
                    pending_pmid_version = xml_attr_local(&e, "Version");
                    capture = Some((CaptureKind::DeletePmid, depth));
                    text_buf.clear();
                    continue;
                }

                if !in_article {
                    continue;
                }

                // If currently capturing inline markup (e.g. `<i>` inside `ArticleTitle`),
                // do not interrupt or nest captures.
                if capture.is_some() {
                    continue;
                }

                match tag {
                    PmTag::ReferenceList => {
                        ref_list_depth += 1;
                    }
                    PmTag::Reference if ref_list_depth > 0 => {
                        cur_ref = Some(PmReference::default());
                    }
                    PmTag::Author if parent == Some(PmTag::AuthorList) => {
                        cur_author = Some(PmAuthor::default());
                    }
                    PmTag::Grant if parent == Some(PmTag::GrantList) => {
                        cur_grant = Some(PmGrant::default());
                    }
                    PmTag::PubMedPubDate if parent == Some(PmTag::History) => {
                        in_history_pubmed_date = xml_attr_local(&e, "PubStatus")
                            .is_some_and(|v| v.eq_ignore_ascii_case("pubmed"));
                    }
                    PmTag::Pmid if parent == Some(PmTag::MedlineCitation) => {
                        capture = Some((CaptureKind::MedlinePmid, depth));
                        text_buf.clear();
                    }
                    PmTag::ArticleTitle if parent == Some(PmTag::Article) => {
                        capture = Some((CaptureKind::ArticleTitle, depth));
                        text_buf.clear();
                    }
                    PmTag::Title if parent == Some(PmTag::Journal) => {
                        capture = Some((CaptureKind::JournalTitle, depth));
                        text_buf.clear();
                    }
                    PmTag::Issn if parent == Some(PmTag::Journal) => {
                        capture = Some((CaptureKind::JournalIssn, depth));
                        text_buf.clear();
                    }
                    PmTag::Volume if parent == Some(PmTag::JournalIssue) => {
                        capture = Some((CaptureKind::JournalVolume, depth));
                        text_buf.clear();
                    }
                    PmTag::Issue if parent == Some(PmTag::JournalIssue) => {
                        capture = Some((CaptureKind::JournalIssue, depth));
                        text_buf.clear();
                    }
                    PmTag::Year => {
                        let kind = match parent {
                            Some(PmTag::PubDate) if grandparent == Some(PmTag::JournalIssue) => {
                                Some(CaptureKind::PubDateYear)
                            }
                            Some(PmTag::ArticleDate) if grandparent == Some(PmTag::Article) => {
                                Some(CaptureKind::ArticleDateYear)
                            }
                            Some(PmTag::PubMedPubDate) if in_history_pubmed_date => {
                                Some(CaptureKind::HistoryPubmedYear)
                            }
                            _ => None,
                        };
                        if let Some(k) = kind {
                            capture = Some((k, depth));
                            text_buf.clear();
                        }
                    }
                    PmTag::Month => {
                        let kind = match parent {
                            Some(PmTag::PubDate) if grandparent == Some(PmTag::JournalIssue) => {
                                Some(CaptureKind::PubDateMonth)
                            }
                            Some(PmTag::ArticleDate) if grandparent == Some(PmTag::Article) => {
                                Some(CaptureKind::ArticleDateMonth)
                            }
                            Some(PmTag::PubMedPubDate) if in_history_pubmed_date => {
                                Some(CaptureKind::HistoryPubmedMonth)
                            }
                            _ => None,
                        };
                        if let Some(k) = kind {
                            capture = Some((k, depth));
                            text_buf.clear();
                        }
                    }
                    PmTag::Day => {
                        let kind = match parent {
                            Some(PmTag::PubDate) if grandparent == Some(PmTag::JournalIssue) => {
                                Some(CaptureKind::PubDateDay)
                            }
                            Some(PmTag::ArticleDate) if grandparent == Some(PmTag::Article) => {
                                Some(CaptureKind::ArticleDateDay)
                            }
                            Some(PmTag::PubMedPubDate) if in_history_pubmed_date => {
                                Some(CaptureKind::HistoryPubmedDay)
                            }
                            _ => None,
                        };
                        if let Some(k) = kind {
                            capture = Some((k, depth));
                            text_buf.clear();
                        }
                    }
                    PmTag::MedlineDate
                        if parent == Some(PmTag::PubDate)
                            && grandparent == Some(PmTag::JournalIssue) =>
                    {
                        capture = Some((CaptureKind::PubDateMedline, depth));
                        text_buf.clear();
                    }
                    PmTag::StartPage if parent == Some(PmTag::Pagination) => {
                        capture = Some((CaptureKind::PaginationStart, depth));
                        text_buf.clear();
                    }
                    PmTag::EndPage if parent == Some(PmTag::Pagination) => {
                        capture = Some((CaptureKind::PaginationEnd, depth));
                        text_buf.clear();
                    }
                    PmTag::MedlinePgn if parent == Some(PmTag::Pagination) => {
                        capture = Some((CaptureKind::PaginationMedlinePgn, depth));
                        text_buf.clear();
                    }
                    PmTag::AbstractText
                        if parent == Some(PmTag::Abstract)
                            && grandparent == Some(PmTag::Article) =>
                    {
                        pending_label = xml_attr_local(&e, "Label").filter(|s| !s.is_empty());
                        capture = Some((CaptureKind::AbstractText, depth));
                        text_buf.clear();
                    }
                    PmTag::LastName if parent == Some(PmTag::Author) && cur_author.is_some() => {
                        capture = Some((CaptureKind::AuthorLastName, depth));
                        text_buf.clear();
                    }
                    PmTag::ForeName if parent == Some(PmTag::Author) && cur_author.is_some() => {
                        capture = Some((CaptureKind::AuthorForeName, depth));
                        text_buf.clear();
                    }
                    PmTag::Initials if parent == Some(PmTag::Author) && cur_author.is_some() => {
                        capture = Some((CaptureKind::AuthorInitials, depth));
                        text_buf.clear();
                    }
                    PmTag::CollectiveName
                        if parent == Some(PmTag::Author) && cur_author.is_some() =>
                    {
                        capture = Some((CaptureKind::AuthorCollectiveName, depth));
                        text_buf.clear();
                    }
                    PmTag::Identifier if parent == Some(PmTag::Author) && cur_author.is_some() => {
                        if xml_attr_local(&e, "Source")
                            .is_some_and(|s| s.eq_ignore_ascii_case("ORCID"))
                        {
                            capture = Some((CaptureKind::AuthorOrcid, depth));
                            text_buf.clear();
                        }
                    }
                    PmTag::Affiliation
                        if parent == Some(PmTag::AffiliationInfo) && cur_author.is_some() =>
                    {
                        capture = Some((CaptureKind::AuthorAffiliation, depth));
                        text_buf.clear();
                    }
                    PmTag::Language if parent == Some(PmTag::Article) => {
                        capture = Some((CaptureKind::Language, depth));
                        text_buf.clear();
                    }
                    PmTag::GrantId if parent == Some(PmTag::Grant) && cur_grant.is_some() => {
                        capture = Some((CaptureKind::GrantId, depth));
                        text_buf.clear();
                    }
                    PmTag::Acronym if parent == Some(PmTag::Grant) && cur_grant.is_some() => {
                        capture = Some((CaptureKind::GrantAcronym, depth));
                        text_buf.clear();
                    }
                    PmTag::Agency if parent == Some(PmTag::Grant) && cur_grant.is_some() => {
                        capture = Some((CaptureKind::GrantAgency, depth));
                        text_buf.clear();
                    }
                    PmTag::Country => {
                        if parent == Some(PmTag::Grant) && cur_grant.is_some() {
                            capture = Some((CaptureKind::GrantCountry, depth));
                            text_buf.clear();
                        } else if parent == Some(PmTag::MedlineJournalInfo) {
                            capture = Some((CaptureKind::JournalCountry, depth));
                            text_buf.clear();
                        }
                    }
                    PmTag::PublicationType if parent == Some(PmTag::PublicationTypeList) => {
                        capture = Some((CaptureKind::PublicationType, depth));
                        text_buf.clear();
                    }
                    PmTag::NlmUniqueId if parent == Some(PmTag::MedlineJournalInfo) => {
                        capture = Some((CaptureKind::JournalNlmUniqueId, depth));
                        text_buf.clear();
                    }
                    PmTag::IssnLinking if parent == Some(PmTag::MedlineJournalInfo) => {
                        capture = Some((CaptureKind::JournalIssnLinking, depth));
                        text_buf.clear();
                    }
                    PmTag::NameOfSubstance if parent == Some(PmTag::Chemical) => {
                        pending_ui = xml_attr_local(&e, "UI").filter(|s| !s.is_empty());
                        capture = Some((CaptureKind::ChemicalName, depth));
                        text_buf.clear();
                    }
                    PmTag::DescriptorName if parent == Some(PmTag::MeshHeading) => {
                        pending_ui = xml_attr_local(&e, "UI").filter(|s| !s.is_empty());
                        pending_major =
                            xml_attr_local(&e, "MajorTopicYN").map(|v| v.eq_ignore_ascii_case("Y"));
                        capture = Some((CaptureKind::MeshDescriptor, depth));
                        text_buf.clear();
                    }
                    PmTag::ArticleId if parent == Some(PmTag::ArticleIdList) => {
                        let id_type = xml_attr_local(&e, "IdType");
                        if cur_ref.is_some() {
                            match id_type.as_deref() {
                                Some("pubmed") => {
                                    capture = Some((CaptureKind::RefArticleIdPubmed, depth));
                                    text_buf.clear();
                                }
                                Some("doi") => {
                                    capture = Some((CaptureKind::RefArticleIdDoi, depth));
                                    text_buf.clear();
                                }
                                _ => {}
                            }
                        } else if grandparent == Some(PmTag::PubmedData) {
                            match id_type.as_deref() {
                                Some("doi") => {
                                    capture = Some((CaptureKind::ArticleIdDoi, depth));
                                    text_buf.clear();
                                }
                                Some("pmc") => {
                                    capture = Some((CaptureKind::ArticleIdPmc, depth));
                                    text_buf.clear();
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::Text(e) => {
                if capture.is_some() {
                    text_buf.push_str(&e.xml10_content());
                }
            }
            Event::CData(e) => {
                if capture.is_some() {
                    text_buf.push_str(&e);
                }
            }
            Event::GeneralRef(e) => {
                if capture.is_some() {
                    append_xml_general_ref(&mut text_buf, &e);
                }
            }
            Event::End(_) => {
                let closing_depth = stack.len();
                let popped = stack.pop();

                if let Some((kind, cap_depth)) = capture {
                    if closing_depth == cap_depth {
                        capture = None;
                        let cleaned = normalize_whitespace(&text_buf);
                        match kind {
                            CaptureKind::DeletePmid => {
                                if !cleaned.is_empty() {
                                    deleted_pmids
                                        .push(&cleaned, pending_pmid_version.as_deref())?;
                                }
                                pending_pmid_version = None;
                            }
                            CaptureKind::MedlinePmid => {
                                if article.pmid.is_empty() {
                                    article.pmid = cleaned;
                                }
                            }
                            CaptureKind::ArticleTitle => {
                                if !cleaned.is_empty() {
                                    article.title = cleaned;
                                }
                            }
                            CaptureKind::JournalTitle => {
                                if article.journal_title.is_empty() {
                                    article.journal_title = cleaned;
                                }
                            }
                            CaptureKind::JournalIssn => {
                                if article.journal_issn.is_empty() {
                                    article.journal_issn = cleaned;
                                }
                            }
                            CaptureKind::JournalVolume => article.volume = cleaned,
                            CaptureKind::JournalIssue => article.issue = cleaned,
                            CaptureKind::PubDateYear => {
                                article.pub_date.year = parse_year_i16(&cleaned);
                            }
                            CaptureKind::PubDateMonth => {
                                article.pub_date.month = parse_month_name(&cleaned);
                            }
                            CaptureKind::PubDateDay => {
                                article.pub_date.day = cleaned.parse::<u32>().ok();
                            }
                            CaptureKind::PubDateMedline => {
                                if article.pub_date.year.is_none() {
                                    article.pub_date.year = parse_year_i16(&cleaned);
                                }
                            }
                            CaptureKind::ArticleDateYear => {
                                if article.article_date.year.is_none() {
                                    article.article_date.year = parse_year_i16(&cleaned);
                                }
                            }
                            CaptureKind::ArticleDateMonth => {
                                if article.article_date.month.is_none() {
                                    article.article_date.month = parse_month_name(&cleaned);
                                }
                            }
                            CaptureKind::ArticleDateDay => {
                                if article.article_date.day.is_none() {
                                    article.article_date.day = cleaned.parse::<u32>().ok();
                                }
                            }
                            CaptureKind::HistoryPubmedYear => {
                                if article.history_pubmed_date.year.is_none() {
                                    article.history_pubmed_date.year = parse_year_i16(&cleaned);
                                }
                            }
                            CaptureKind::HistoryPubmedMonth => {
                                if article.history_pubmed_date.month.is_none() {
                                    article.history_pubmed_date.month = parse_month_name(&cleaned);
                                }
                            }
                            CaptureKind::HistoryPubmedDay => {
                                if article.history_pubmed_date.day.is_none() {
                                    article.history_pubmed_date.day = cleaned.parse::<u32>().ok();
                                }
                            }
                            CaptureKind::PaginationStart => article.start_page = cleaned,
                            CaptureKind::PaginationEnd => article.end_page = cleaned,
                            CaptureKind::PaginationMedlinePgn => article.medline_pgn = cleaned,
                            CaptureKind::AbstractText => {
                                if !cleaned.is_empty() {
                                    if let Some(label) = pending_label.take() {
                                        article.abstract_parts.push(format!("{label}: {cleaned}"));
                                    } else {
                                        article.abstract_parts.push(cleaned);
                                    }
                                } else {
                                    pending_label = None;
                                }
                            }
                            CaptureKind::AuthorLastName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.last_name = cleaned;
                                }
                            }
                            CaptureKind::AuthorForeName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.fore_name = cleaned;
                                }
                            }
                            CaptureKind::AuthorInitials => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.initials = cleaned;
                                }
                            }
                            CaptureKind::AuthorCollectiveName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.collective_name = cleaned;
                                }
                            }
                            CaptureKind::AuthorOrcid => {
                                if let Some(a) = cur_author.as_mut() {
                                    let norm = normalize_orcid(&cleaned);
                                    if !norm.is_empty() {
                                        a.orcid = Some(norm.to_owned());
                                    }
                                }
                            }
                            CaptureKind::AuthorAffiliation => {
                                if let Some(a) = cur_author.as_mut() {
                                    if !cleaned.is_empty() && !is_boilerplate_affiliation(&cleaned)
                                    {
                                        a.affiliations.push(cleaned);
                                    }
                                }
                            }
                            CaptureKind::Language => {
                                if article.language.is_empty() && !cleaned.is_empty() {
                                    article.language = cleaned;
                                }
                            }
                            CaptureKind::GrantId => {
                                if let Some(g) = cur_grant.as_mut() {
                                    if !cleaned.is_empty() {
                                        g.grant_id = Some(cleaned);
                                    }
                                }
                            }
                            CaptureKind::GrantAcronym => {
                                if let Some(g) = cur_grant.as_mut() {
                                    if !cleaned.is_empty() {
                                        g.acronym = Some(cleaned);
                                    }
                                }
                            }
                            CaptureKind::GrantAgency => {
                                if let Some(g) = cur_grant.as_mut() {
                                    if !cleaned.is_empty() {
                                        g.agency = Some(cleaned);
                                    }
                                }
                            }
                            CaptureKind::GrantCountry => {
                                if let Some(g) = cur_grant.as_mut() {
                                    if !cleaned.is_empty() {
                                        g.country = Some(cleaned);
                                    }
                                }
                            }
                            CaptureKind::PublicationType => {
                                if cleaned.eq_ignore_ascii_case("Retracted Publication") {
                                    article.is_retracted = true;
                                }
                                if article.doc_type.is_empty() && !cleaned.is_empty() {
                                    article.doc_type = cleaned;
                                }
                            }
                            CaptureKind::JournalCountry => {
                                if article.journal_country.is_empty() {
                                    article.journal_country = cleaned;
                                }
                            }
                            CaptureKind::JournalNlmUniqueId => {
                                if article.journal_nlm_id.is_empty() {
                                    article.journal_nlm_id = cleaned;
                                }
                            }
                            CaptureKind::JournalIssnLinking => {
                                if article.journal_issn_linking.is_empty() {
                                    article.journal_issn_linking = cleaned;
                                }
                            }
                            CaptureKind::ChemicalName => {
                                let ui = pending_ui.take();
                                if let Some(field_id) = ui.filter(|s| !s.is_empty()) {
                                    let field_name = if cleaned.is_empty() {
                                        field_id.clone()
                                    } else {
                                        cleaned
                                    };
                                    article.fields.push(PmField {
                                        field_id,
                                        field_name,
                                        is_major: None,
                                        field_type: "chem",
                                    });
                                }
                            }
                            CaptureKind::MeshDescriptor => {
                                let ui = pending_ui.take();
                                let is_major = pending_major.take();
                                if let Some(field_id) = ui.filter(|s| !s.is_empty()) {
                                    let field_name = if cleaned.is_empty() {
                                        field_id.clone()
                                    } else {
                                        cleaned
                                    };
                                    article.fields.push(PmField {
                                        field_id,
                                        field_name,
                                        is_major,
                                        field_type: "mesh",
                                    });
                                }
                            }
                            CaptureKind::ArticleIdDoi => {
                                let norm = normalize_doi(&cleaned);
                                if !norm.is_empty() && article.doi.is_none() {
                                    article.doi = Some(norm);
                                }
                            }
                            CaptureKind::ArticleIdPmc => {
                                if !cleaned.is_empty() && article.pmcid.is_none() {
                                    article.pmcid = Some(cleaned);
                                }
                            }
                            CaptureKind::RefArticleIdPubmed => {
                                if let Some(r) = cur_ref.as_mut() {
                                    if !cleaned.is_empty() && r.cited_pmid.is_none() {
                                        r.cited_pmid = Some(cleaned);
                                    }
                                }
                            }
                            CaptureKind::RefArticleIdDoi => {
                                if let Some(r) = cur_ref.as_mut() {
                                    let norm = normalize_doi(&cleaned);
                                    if !norm.is_empty() && r.cited_doi.is_none() {
                                        r.cited_doi = Some(norm);
                                    }
                                }
                            }
                        }
                    }
                }

                match popped {
                    Some(PmTag::Author) if cur_author.is_some() => {
                        if let Some(a) = cur_author.take() {
                            article.authors.push(a);
                        }
                    }
                    Some(PmTag::Reference) if cur_ref.is_some() => {
                        if let Some(r) = cur_ref.take() {
                            if r.cited_pmid.is_some() || r.cited_doi.is_some() {
                                article.references.push(r);
                            }
                        }
                    }
                    Some(PmTag::ReferenceList) if ref_list_depth > 0 => {
                        ref_list_depth -= 1;
                    }
                    Some(PmTag::Grant) if cur_grant.is_some() => {
                        if let Some(g) = cur_grant.take() {
                            if g.grant_id.is_some() || g.agency.is_some() {
                                article.grants.push(g);
                            }
                        }
                    }
                    Some(PmTag::PubMedPubDate) => {
                        in_history_pubmed_date = false;
                    }
                    Some(PmTag::DeleteCitation) => {
                        in_delete_citation = false;
                    }
                    Some(PmTag::PubmedArticle) => {
                        in_article = false;
                        stats.records_read += 1;
                        if article.pmid.is_empty() {
                            stats.records_skipped += 1;
                        } else {
                            emit_pubmed_article(
                                &article,
                                &mut papers,
                                &mut refs,
                                &mut paa,
                                &mut sources,
                                &mut paper_sources,
                                &mut fields,
                                &mut paper_fields,
                                &mut paper_grants,
                                abstracts.as_mut(),
                                &mut seen_sources,
                                &mut seen_fields,
                            )?;
                        }
                    }
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }

    stats.rows_written += papers.finish()?;
    stats.rows_written += refs.finish()?;
    stats.rows_written += paa.finish()?;
    stats.rows_written += sources.finish()?;
    stats.rows_written += paper_sources.finish()?;
    stats.rows_written += fields.finish()?;
    stats.rows_written += paper_fields.finish()?;
    stats.rows_written += paper_grants.finish()?;
    stats.rows_written += deleted_pmids.finish()?;
    if let Some(abs_sink) = abstracts {
        stats.rows_written += abs_sink.finish()?;
    }

    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
fn emit_pubmed_article(
    art: &PubMedArticleAcc,
    papers: &mut PapersSink,
    refs: &mut PaperRefsSink,
    paa: &mut PaperAuthorAffiliationSink,
    sources: &mut SourcesSink,
    paper_sources: &mut PaperSourcesSink,
    fields: &mut FieldsSink,
    paper_fields: &mut PaperFieldsSink,
    paper_grants: &mut PaperGrantsSink,
    abstracts: Option<&mut PaperAbstractsSink>,
    seen_sources: &mut FxHashSet<String>,
    seen_fields: &mut FxHashSet<String>,
) -> Result<()> {
    let paper_id = art.pmid.as_str();
    let year = art
        .pub_date
        .year
        .or(art.article_date.year)
        .or(art.history_pubmed_date.year);
    let pub_date = art
        .pub_date
        .to_days()
        .or_else(|| art.article_date.to_days())
        .or_else(|| art.history_pubmed_date.to_days());

    let (first_page, last_page) = if !art.start_page.is_empty() || !art.end_page.is_empty() {
        (
            (!art.start_page.is_empty()).then(|| art.start_page.clone()),
            (!art.end_page.is_empty()).then(|| art.end_page.clone()),
        )
    } else {
        split_pages(&art.medline_pgn)
    };

    let source_id = if !art.journal_nlm_id.is_empty() {
        Some(art.journal_nlm_id.as_str())
    } else if !art.journal_title.is_empty() {
        Some(art.journal_title.as_str())
    } else {
        None
    };

    let issn = (!art.journal_issn.is_empty())
        .then_some(art.journal_issn.as_str())
        .or((!art.journal_issn_linking.is_empty()).then_some(art.journal_issn_linking.as_str()));

    let joined_abstract = if art.abstract_parts.is_empty() {
        None
    } else {
        Some(art.abstract_parts.join("\n"))
    };

    papers.push(PaperRow {
        paper_id,
        doi: art.doi.as_deref(),
        title: (!art.title.is_empty()).then_some(art.title.as_str()),
        year,
        publication_date: pub_date,
        doc_type: (!art.doc_type.is_empty()).then_some(art.doc_type.as_str()),
        language: (!art.language.is_empty()).then_some(art.language.as_str()),
        is_retracted: Some(art.is_retracted),
        is_open_access: None,
        cited_by_count: None,
        reference_count: Some(art.references.len() as i64),
        team_size: i32::try_from(art.authors.len()).ok(),
        institution_count: None,
        has_valid_abstract: Some(joined_abstract.is_some()),
        source_id,
        volume: (!art.volume.is_empty()).then_some(art.volume.as_str()),
        issue: (!art.issue.is_empty()).then_some(art.issue.as_str()),
        first_page: first_page.as_deref(),
        last_page: last_page.as_deref(),
        pmid: Some(paper_id),
        pmcid: art.pmcid.as_deref(),
        arxiv_id: None,
        wos_uid: None,
        s2_corpus_id: None,
    })?;

    if let Some(src_id) = source_id {
        paper_sources.push(PaperSourceRow {
            paper_id,
            source_id: src_id,
            is_primary: Some(true),
            is_open_access: None,
            landing_page_url: None,
            pdf_url: None,
            license: None,
            version: None,
        })?;
        if seen_sources.insert(src_id.to_owned()) {
            sources.push(SourceRow {
                source_id: src_id,
                source_name: (!art.journal_title.is_empty()).then_some(art.journal_title.as_str()),
                issn,
                issn_l: (!art.journal_issn_linking.is_empty())
                    .then_some(art.journal_issn_linking.as_str()),
                source_type: Some("journal"),
                publisher: None,
                country_code: (!art.journal_country.is_empty())
                    .then_some(art.journal_country.as_str()),
                is_open_access: None,
                homepage_url: None,
                works_count: None,
                cited_by_count: None,
            })?;
        }
    }

    let n_authors = art.authors.len();
    for (idx, auth) in art.authors.iter().enumerate() {
        let seq = idx + 1;
        let name = auth.display_name();
        let label = author_position_label(seq, n_authors);
        if auth.affiliations.is_empty() {
            paa.push(PaaRow {
                paper_id,
                author_id: None,
                affiliation_id: None,
                author_position: i32::try_from(seq).ok(),
                author_position_label: Some(label),
                is_corresponding: None,
                raw_author_name: name.as_deref(),
                orcid: auth.orcid.as_deref(),
                raw_affiliation_string: None,
            })?;
        } else {
            for affil in &auth.affiliations {
                paa.push(PaaRow {
                    paper_id,
                    author_id: None,
                    affiliation_id: None,
                    author_position: i32::try_from(seq).ok(),
                    author_position_label: Some(label),
                    is_corresponding: None,
                    raw_author_name: name.as_deref(),
                    orcid: auth.orcid.as_deref(),
                    raw_affiliation_string: Some(affil.as_str()),
                })?;
            }
        }
    }

    for r in &art.references {
        refs.push(PaperRefRow {
            citing_paper_id: paper_id,
            cited_paper_id: r.cited_pmid.as_deref(),
            citing_year: year,
            cited_year: None,
            is_self_citation: None,
            is_influential: None,
            cited_doi: r.cited_doi.as_deref(),
            contexts: None,
            intents: None,
        })?;
    }

    for fld in &art.fields {
        paper_fields.push(PaperFieldRow {
            paper_id,
            field_id: &fld.field_id,
            field_level: None,
            score: None,
            is_primary: fld.is_major,
            field_type: Some(fld.field_type),
            domain_id: None,
            subfield_id: None,
            field_id_l1: None,
        })?;
        if seen_fields.insert(fld.field_id.clone()) {
            fields.push(FieldRow {
                field_id: &fld.field_id,
                field_name: &fld.field_name,
                field_level: None,
                field_type: Some(fld.field_type),
                ..FieldRow::default()
            })?;
        }
    }

    for grant in &art.grants {
        paper_grants.push(PaperGrantRow {
            paper_id,
            funder_id: None,
            funder_name: grant.agency.as_deref(),
            grant_id: grant.grant_id.as_deref(),
            acronym: grant.acronym.as_deref(),
            country: grant.country.as_deref(),
        })?;
    }

    if let Some(abs_sink) = abstracts {
        if !art.title.is_empty() || joined_abstract.is_some() {
            abs_sink.push(PaperAbstractRow {
                paper_id,
                title: (!art.title.is_empty()).then_some(art.title.as_str()),
                abstract_text: joined_abstract.as_deref(),
                language: (!art.language.is_empty()).then_some(art.language.as_str()),
            })?;
        }
    }

    Ok(())
}
