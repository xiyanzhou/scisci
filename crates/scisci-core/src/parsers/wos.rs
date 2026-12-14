//! Bounded-memory streaming parsers for Clarivate Web of Science (WoS):
//!
//! 1. **Clarivate WoS Bulk XML** (`.xml` / `.xml.gz`): Namespace-agnostic `quick-xml` streaming
//!    state machine over `<REC>` records with stack-local per-record `addr_no` resolution.
//! 2. **Clarivate WoS Expanded API JSON / JSONL** (`.json` / `.jsonl` / `.gz`): Streaming
//!    `serde_json` parser handling JSONL, JSON arrays, and Clarivate `Data.Records.records.REC`
//!    envelopes while sharing the exact same canonical record model and Parquet builders.
//!
//! Preserves the `WOS:` prefix consistently on both `papers.paper_id` and
//! `paper_refs.cited_paper_id`.

use std::fmt;
use std::io::BufRead;
use std::path::Path;

use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;
use rayon::prelude::*;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use crate::error::Result;
use crate::parsers::common::{
    append_xml_general_ref, author_position_label, normalize_doi, normalize_orcid,
    parse_date_to_days_since_epoch, parse_year_i16, split_pages, strip_pubmed_prefix,
    table_output_path, xml_attr_local, AffiliationRow, AffiliationsSink, PaaRow, PaperAbstractRow,
    PaperAbstractsSink, PaperAuthorAffiliationSink, PaperFieldRow, PaperFieldsSink, PaperRefRow,
    PaperRefsSink, PaperRow, PapersSink, ParseConfig, StringOrInt,
};
use crate::parsers::{open_maybe_gzip_reader, ParserStats};

// ============================================================================
// Shared Intermediate WoS Record & Canonical Parquet Sinks
// ============================================================================

#[derive(Debug, Default)]
struct WosAddress {
    addr_no: String,
    preferred_org: Option<String>,
    first_org: Option<String>,
    full_address: Option<String>,
    city: Option<String>,
    country: Option<String>,
}

impl WosAddress {
    fn affiliation_id(&self) -> Option<&str> {
        self.preferred_org
            .as_deref()
            .or(self.first_org.as_deref())
            .or(self.full_address.as_deref())
            .filter(|s| !s.is_empty())
    }

    fn raw_string(&self) -> Option<&str> {
        self.full_address
            .as_deref()
            .or(self.preferred_org.as_deref())
            .or(self.first_org.as_deref())
            .filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Default)]
struct WosAuthor {
    author_id: Option<String>,
    seq_no: Option<i32>,
    is_corresponding: Option<bool>,
    orcid: Option<String>,
    addr_nos: Vec<String>,
    full_name: String,
    display_name: String,
    first_name: String,
    last_name: String,
}

impl WosAuthor {
    fn resolved_name(&self) -> Option<String> {
        if !self.full_name.is_empty() {
            return Some(self.full_name.clone());
        }
        if !self.display_name.is_empty() {
            return Some(self.display_name.clone());
        }
        match (!self.first_name.is_empty(), !self.last_name.is_empty()) {
            (true, true) => Some(format!("{} {}", self.first_name, self.last_name)),
            (false, true) => Some(self.last_name.clone()),
            (true, false) => Some(self.first_name.clone()),
            (false, false) => None,
        }
    }
}

#[derive(Debug, Default)]
struct WosReference {
    uid: Option<String>,
    year: Option<i16>,
    doi: Option<String>,
}

#[derive(Debug, Default)]
struct WosField {
    value: String,
    field_type: &'static str,
}

#[derive(Debug, Default)]
struct WosRecord {
    uid: String,
    title: String,
    source_title: String,
    year: Option<i16>,
    publication_date: Option<i32>,
    volume: String,
    issue: String,
    first_page: Option<String>,
    last_page: Option<String>,
    doc_type: String,
    language: String,
    doi: Option<String>,
    xref_doi: Option<String>,
    pmid: Option<String>,
    cited_by_count: Option<i64>,
    authors: Vec<WosAuthor>,
    addresses: Vec<WosAddress>,
    references: Vec<WosReference>,
    fields: Vec<WosField>,
    abstract_paragraphs: Vec<String>,
}

impl WosRecord {
    fn clear(&mut self) {
        self.uid.clear();
        self.title.clear();
        self.source_title.clear();
        self.year = None;
        self.publication_date = None;
        self.volume.clear();
        self.issue.clear();
        self.first_page = None;
        self.last_page = None;
        self.doc_type.clear();
        self.language.clear();
        self.doi = None;
        self.xref_doi = None;
        self.pmid = None;
        self.cited_by_count = None;
        self.authors.clear();
        self.addresses.clear();
        self.references.clear();
        self.fields.clear();
        self.abstract_paragraphs.clear();
    }
}

struct WosSinks {
    papers: PapersSink,
    refs: PaperRefsSink,
    paa: PaperAuthorAffiliationSink,
    affiliations: AffiliationsSink,
    paper_fields: PaperFieldsSink,
    abstracts: Option<PaperAbstractsSink>,
}

impl WosSinks {
    fn try_new(
        output_dir: &Path,
        shard_index: Option<usize>,
        config: &ParseConfig,
    ) -> Result<Self> {
        Ok(Self {
            papers: PapersSink::try_new(
                table_output_path(output_dir, "papers", shard_index),
                config,
            )?,
            refs: PaperRefsSink::try_new(
                table_output_path(output_dir, "paper_refs", shard_index),
                config,
                false,
            )?,
            paa: PaperAuthorAffiliationSink::try_new(
                table_output_path(output_dir, "paper_author_affiliation", shard_index),
                config,
            )?,
            affiliations: AffiliationsSink::try_new(
                table_output_path(output_dir, "affiliations", shard_index),
                config,
            )?,
            paper_fields: PaperFieldsSink::try_new(
                table_output_path(output_dir, "paper_fields", shard_index),
                config,
            )?,
            abstracts: if config.include_text {
                Some(PaperAbstractsSink::try_new(
                    table_output_path(output_dir, "paper_abstracts", shard_index),
                    config,
                )?)
            } else {
                None
            },
        })
    }

    fn emit_record(&mut self, rec: &WosRecord, stats: &mut ParserStats) -> Result<()> {
        stats.records_read += 1;
        let uid = rec.uid.trim();
        if uid.is_empty() {
            stats.records_skipped += 1;
            return Ok(());
        }

        let doi = rec.doi.as_deref().or(rec.xref_doi.as_deref());
        let joined_abstract = if rec.abstract_paragraphs.is_empty() {
            None
        } else {
            Some(rec.abstract_paragraphs.join("\n"))
        };

        self.papers.push(PaperRow {
            paper_id: uid,
            doi,
            title: (!rec.title.is_empty()).then_some(rec.title.as_str()),
            year: rec.year,
            publication_date: rec.publication_date,
            doc_type: (!rec.doc_type.is_empty()).then_some(rec.doc_type.as_str()),
            language: (!rec.language.is_empty()).then_some(rec.language.as_str()),
            is_retracted: None,
            is_open_access: None,
            cited_by_count: rec.cited_by_count,
            reference_count: Some(rec.references.len() as i64),
            team_size: i32::try_from(rec.authors.len()).ok(),
            institution_count: i32::try_from(rec.addresses.len()).ok(),
            has_valid_abstract: Some(joined_abstract.is_some()),
            source_id: (!rec.source_title.is_empty()).then_some(rec.source_title.as_str()),
            volume: (!rec.volume.is_empty()).then_some(rec.volume.as_str()),
            issue: (!rec.issue.is_empty()).then_some(rec.issue.as_str()),
            first_page: rec.first_page.as_deref(),
            last_page: rec.last_page.as_deref(),
            pmid: rec.pmid.as_deref(),
            pmcid: None,
            arxiv_id: None,
            wos_uid: Some(uid),
            s2_corpus_id: None,
        })?;

        // Emit per-record resolved affiliations
        for addr in &rec.addresses {
            if let Some(affil_id) = addr.affiliation_id() {
                self.affiliations.push(AffiliationRow {
                    affiliation_id: affil_id,
                    affiliation_name: addr
                        .preferred_org
                        .as_deref()
                        .or(addr.first_org.as_deref())
                        .or(Some(affil_id)),
                    ror: None,
                    country_code: addr.country.as_deref(),
                    affiliation_type: None,
                    productivity: None,
                    cited_by_count: None,
                    homepage_url: None,
                    city: addr.city.as_deref(),
                    latitude: None,
                    longitude: None,
                })?;
            }
        }

        // Resolve author `addr_no` references in stack-local per-record slice
        let n_authors = rec.authors.len();
        for (idx, auth) in rec.authors.iter().enumerate() {
            let seq_usize = auth
                .seq_no
                .and_then(|s| usize::try_from(s).ok())
                .filter(|&s| s > 0)
                .unwrap_or(idx + 1);
            let seq_i32 = i32::try_from(seq_usize).ok();
            let pos_label = author_position_label(seq_usize, n_authors);
            let name = auth.resolved_name();

            let mut matched_any = false;
            for addr_no in &auth.addr_nos {
                if let Some(addr) = rec.addresses.iter().find(|a| a.addr_no == *addr_no) {
                    matched_any = true;
                    self.paa.push(PaaRow {
                        paper_id: uid,
                        author_id: auth.author_id.as_deref(),
                        affiliation_id: addr.affiliation_id(),
                        author_position: seq_i32,
                        author_position_label: Some(pos_label),
                        is_corresponding: auth.is_corresponding,
                        raw_author_name: name.as_deref(),
                        orcid: auth.orcid.as_deref(),
                        raw_affiliation_string: addr.raw_string(),
                    })?;
                }
            }
            if !matched_any {
                self.paa.push(PaaRow {
                    paper_id: uid,
                    author_id: auth.author_id.as_deref(),
                    affiliation_id: None,
                    author_position: seq_i32,
                    author_position_label: Some(pos_label),
                    is_corresponding: auth.is_corresponding,
                    raw_author_name: name.as_deref(),
                    orcid: auth.orcid.as_deref(),
                    raw_affiliation_string: None,
                })?;
            }
        }

        // References (preserve `WOS:` prefix consistently on cited UIDs!)
        for r in &rec.references {
            if r.uid.is_some() || r.doi.is_some() {
                self.refs.push(PaperRefRow {
                    citing_paper_id: uid,
                    cited_paper_id: r.uid.as_deref(),
                    citing_year: rec.year,
                    cited_year: r.year,
                    is_self_citation: None,
                    is_influential: None,
                    cited_doi: r.doi.as_deref(),
                    contexts: None,
                    intents: None,
                })?;
            }
        }

        // Categories & keywords -> paper_fields
        for f in &rec.fields {
            if !f.value.is_empty() {
                self.paper_fields.push(PaperFieldRow {
                    paper_id: uid,
                    field_id: &f.value,
                    field_level: None,
                    score: None,
                    is_primary: None,
                    field_type: Some(f.field_type),
                    domain_id: None,
                    subfield_id: None,
                    field_id_l1: None,
                })?;
            }
        }

        // Optional paper_abstracts
        if let Some(abs_sink) = self.abstracts.as_mut() {
            if !rec.title.is_empty() || joined_abstract.is_some() {
                abs_sink.push(PaperAbstractRow {
                    paper_id: uid,
                    title: (!rec.title.is_empty()).then_some(rec.title.as_str()),
                    abstract_text: joined_abstract.as_deref(),
                    language: (!rec.language.is_empty()).then_some(rec.language.as_str()),
                })?;
            }
        }

        Ok(())
    }

    fn finish(self) -> Result<u64> {
        let mut total = 0u64;
        total += self.papers.finish()?;
        total += self.refs.finish()?;
        total += self.paa.finish()?;
        total += self.affiliations.finish()?;
        total += self.paper_fields.finish()?;
        if let Some(abs) = self.abstracts {
            total += abs.finish()?;
        }
        Ok(total)
    }
}

fn normalize_ws(raw: &str) -> String {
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

fn parse_addr_no_list(raw: &str) -> Vec<String> {
    raw.split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

// ============================================================================
// Mode A: Streaming `quick-xml` Clarivate WoS Bulk XML Parser
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WosTag {
    Other,
    Rec,
    Uid,
    StaticData,
    Summary,
    PubInfo,
    Page,
    Titles,
    Title,
    Names,
    Name,
    FullName,
    DisplayName,
    FirstName,
    LastName,
    Doctypes,
    Doctype,
    FullrecordMetadata,
    Languages,
    Language,
    Addresses,
    AddressName,
    AddressSpec,
    FullAddress,
    Organizations,
    Organization,
    City,
    Country,
    CategoryInfo,
    Headings,
    Heading,
    Subheadings,
    Subheading,
    Subjects,
    Subject,
    Keywords,
    KeywordsPlus,
    Keyword,
    Abstracts,
    Abstract,
    AbstractText,
    P,
    References,
    Reference,
    RefUid,
    RefYear,
    RefDoi,
    Item,
    DynamicData,
    CitationRelated,
    TcList,
    SiloTc,
    ClusterRelated,
    Identifiers,
    Identifier,
}

impl WosTag {
    #[inline]
    fn from_local_name(name: &str) -> Self {
        match name {
            "REC" => Self::Rec,
            "UID" => Self::Uid,
            "static_data" => Self::StaticData,
            "summary" => Self::Summary,
            "pub_info" => Self::PubInfo,
            "page" => Self::Page,
            "titles" => Self::Titles,
            "title" => Self::Title,
            "names" => Self::Names,
            "name" => Self::Name,
            "full_name" => Self::FullName,
            "display_name" => Self::DisplayName,
            "first_name" => Self::FirstName,
            "last_name" => Self::LastName,
            "doctypes" => Self::Doctypes,
            "doctype" => Self::Doctype,
            "fullrecord_metadata" => Self::FullrecordMetadata,
            "languages" => Self::Languages,
            "language" => Self::Language,
            "addresses" => Self::Addresses,
            "address_name" => Self::AddressName,
            "address_spec" => Self::AddressSpec,
            "full_address" => Self::FullAddress,
            "organizations" => Self::Organizations,
            "organization" => Self::Organization,
            "city" => Self::City,
            "country" => Self::Country,
            "category_info" => Self::CategoryInfo,
            "headings" => Self::Headings,
            "heading" => Self::Heading,
            "subheadings" => Self::Subheadings,
            "subheading" => Self::Subheading,
            "subjects" => Self::Subjects,
            "subject" => Self::Subject,
            "keywords" => Self::Keywords,
            "keywords_plus" => Self::KeywordsPlus,
            "keyword" => Self::Keyword,
            "abstracts" => Self::Abstracts,
            "abstract" => Self::Abstract,
            "abstract_text" => Self::AbstractText,
            "p" => Self::P,
            "references" => Self::References,
            "reference" => Self::Reference,
            "uid" => Self::RefUid,
            "year" => Self::RefYear,
            "doi" => Self::RefDoi,
            "item" => Self::Item,
            "dynamic_data" => Self::DynamicData,
            "citation_related" => Self::CitationRelated,
            "tc_list" => Self::TcList,
            "silo_tc" => Self::SiloTc,
            "cluster_related" => Self::ClusterRelated,
            "identifiers" => Self::Identifiers,
            "identifier" => Self::Identifier,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WosCapture {
    Uid,
    TitleItem,
    TitleSource,
    Page,
    Doctype,
    LanguagePrimary,
    LanguageAny,
    AuthorFullName,
    AuthorDisplayName,
    AuthorFirstName,
    AuthorLastName,
    AddrFullAddress,
    AddrOrgPreferred,
    AddrOrgOther,
    AddrCity,
    AddrCountry,
    Heading,
    Subheading,
    SubjectTraditional,
    SubjectExtended,
    Keyword,
    KeywordPlus,
    AbstractP,
    RefUid,
    RefYear,
    RefDoi,
}

/// Stream a single Clarivate WoS Bulk XML (`.xml` / `.xml.gz`) file into canonical Parquet tables
/// inside `output_dir`: `papers.parquet`, `paper_refs.parquet`,
/// `paper_author_affiliation.parquet`, `affiliations.parquet`, `paper_fields.parquet`, and (when
/// `config.include_text` is `true`) `paper_abstracts.parquet`.
pub fn parse_wos_xml_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_wos_xml_shard(input, output_dir, None, config)
}

/// Stream multiple Clarivate WoS Bulk XML (`.xml` / `.xml.gz`) files in parallel via Rayon.
pub fn parse_wos_xml_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_wos_xml_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn handle_wos_empty_or_start_attrs(
    tag: WosTag,
    parent: Option<WosTag>,
    e: &BytesStart<'_>,
    rec: &mut WosRecord,
) {
    match tag {
        WosTag::PubInfo if parent == Some(WosTag::Summary) => {
            if let Some(y) = xml_attr_local(e, "pubyear").and_then(|v| parse_year_i16(&v)) {
                rec.year = Some(y);
            }
            if let Some(d) = xml_attr_local(e, "sortdate")
                .as_deref()
                .and_then(parse_date_to_days_since_epoch)
            {
                rec.publication_date = Some(d);
            }
            if let Some(vol) = xml_attr_local(e, "vol").filter(|s| !s.is_empty()) {
                rec.volume = vol;
            }
            if let Some(iss) = xml_attr_local(e, "issue").filter(|s| !s.is_empty()) {
                rec.issue = iss;
            }
        }
        WosTag::Page if parent == Some(WosTag::PubInfo) => {
            if let Some(begin) = xml_attr_local(e, "begin").filter(|s| !s.is_empty()) {
                rec.first_page = Some(begin);
            }
            if let Some(end) = xml_attr_local(e, "end").filter(|s| !s.is_empty()) {
                rec.last_page = Some(end);
            }
        }
        WosTag::SiloTc if parent == Some(WosTag::TcList) => {
            let is_wos =
                xml_attr_local(e, "coll_id").is_some_and(|c| c.eq_ignore_ascii_case("WOS"));
            if is_wos || rec.cited_by_count.is_none() {
                if let Some(cnt) = xml_attr_local(e, "local_count").and_then(|v| v.parse().ok()) {
                    rec.cited_by_count = Some(cnt);
                }
            }
        }
        WosTag::Identifier if parent == Some(WosTag::Identifiers) => {
            let id_type = xml_attr_local(e, "type");
            let val = xml_attr_local(e, "value");
            if let (Some(t), Some(v)) = (id_type, val) {
                if t.eq_ignore_ascii_case("doi") {
                    let norm = normalize_doi(&v);
                    if !norm.is_empty() {
                        rec.doi = Some(norm);
                    }
                } else if t.eq_ignore_ascii_case("xref_doi") {
                    let norm = normalize_doi(&v);
                    if !norm.is_empty() && rec.xref_doi.is_none() {
                        rec.xref_doi = Some(norm);
                    }
                } else if t.eq_ignore_ascii_case("pmid") {
                    let p = strip_pubmed_prefix(&v);
                    if !p.is_empty() && rec.pmid.is_none() {
                        rec.pmid = Some(p.to_owned());
                    }
                }
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_lines)]
fn parse_wos_xml_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let buf_reader = open_maybe_gzip_reader(input)?;
    let mut xml = Reader::from_reader(buf_reader);
    xml.config_mut().trim_text(false);

    let mut sinks = WosSinks::try_new(output_dir, shard_index, config)?;
    let mut stats = ParserStats::default();

    let mut xml_buf: Vec<u8> = Vec::with_capacity(8192);
    let mut stack: Vec<WosTag> = Vec::with_capacity(16);
    let mut in_rec = false;

    let mut rec = WosRecord::default();
    let mut cur_author: Option<WosAuthor> = None;
    let mut cur_addr: Option<WosAddress> = None;
    let mut cur_ref: Option<WosReference> = None;
    let mut capture: Option<(WosCapture, usize)> = None;
    let mut text_buf = String::with_capacity(512);

    loop {
        xml_buf.clear();
        match xml.read_event_into(&mut xml_buf)? {
            Event::Empty(e) => {
                if !in_rec || capture.is_some() {
                    continue;
                }
                let tag = WosTag::from_local_name(e.local_name().as_ref());
                let parent = stack.last().copied();
                handle_wos_empty_or_start_attrs(tag, parent, &e, &mut rec);
            }
            Event::Start(e) => {
                let tag = WosTag::from_local_name(e.local_name().as_ref());
                let parent = stack.last().copied();
                let grandparent = stack
                    .len()
                    .checked_sub(2)
                    .and_then(|i| stack.get(i).copied());
                stack.push(tag);
                let depth = stack.len();

                if tag == WosTag::Rec {
                    in_rec = true;
                    rec.clear();
                    cur_author = None;
                    cur_addr = None;
                    cur_ref = None;
                    capture = None;
                    continue;
                }

                if !in_rec || capture.is_some() {
                    continue;
                }

                handle_wos_empty_or_start_attrs(tag, parent, &e, &mut rec);

                match tag {
                    WosTag::Uid if parent == Some(WosTag::Rec) => {
                        capture = Some((WosCapture::Uid, depth));
                        text_buf.clear();
                    }
                    WosTag::Page if parent == Some(WosTag::PubInfo) => {
                        capture = Some((WosCapture::Page, depth));
                        text_buf.clear();
                    }
                    WosTag::Title
                        if parent == Some(WosTag::Titles)
                            && grandparent == Some(WosTag::Summary) =>
                    {
                        match xml_attr_local(&e, "type").as_deref() {
                            Some("item") => {
                                capture = Some((WosCapture::TitleItem, depth));
                                text_buf.clear();
                            }
                            Some("source") => {
                                capture = Some((WosCapture::TitleSource, depth));
                                text_buf.clear();
                            }
                            _ => {}
                        }
                    }
                    WosTag::Name
                        if parent == Some(WosTag::Names)
                            && grandparent == Some(WosTag::Summary) =>
                    {
                        let role = xml_attr_local(&e, "role");
                        if role
                            .as_deref()
                            .is_none_or(|r| r.eq_ignore_ascii_case("author"))
                        {
                            let author_id = xml_attr_local(&e, "daisng_id")
                                .filter(|s| !s.is_empty())
                                .or_else(|| xml_attr_local(&e, "dais_id").filter(|s| !s.is_empty()))
                                .or_else(|| xml_attr_local(&e, "r_id").filter(|s| !s.is_empty()));
                            let seq_no =
                                xml_attr_local(&e, "seq_no").and_then(|s| s.parse::<i32>().ok());
                            let is_corresponding =
                                xml_attr_local(&e, "reprint").map(|v| v.eq_ignore_ascii_case("Y"));
                            let orcid = xml_attr_local(&e, "orcid_id")
                                .map(|v| normalize_orcid(&v).to_owned())
                                .filter(|s| !s.is_empty());
                            let addr_nos = xml_attr_local(&e, "addr_no")
                                .map(|v| parse_addr_no_list(&v))
                                .unwrap_or_default();
                            cur_author = Some(WosAuthor {
                                author_id,
                                seq_no,
                                is_corresponding,
                                orcid,
                                addr_nos,
                                ..WosAuthor::default()
                            });
                        }
                    }
                    WosTag::FullName if parent == Some(WosTag::Name) && cur_author.is_some() => {
                        capture = Some((WosCapture::AuthorFullName, depth));
                        text_buf.clear();
                    }
                    WosTag::DisplayName if parent == Some(WosTag::Name) && cur_author.is_some() => {
                        capture = Some((WosCapture::AuthorDisplayName, depth));
                        text_buf.clear();
                    }
                    WosTag::FirstName if parent == Some(WosTag::Name) && cur_author.is_some() => {
                        capture = Some((WosCapture::AuthorFirstName, depth));
                        text_buf.clear();
                    }
                    WosTag::LastName if parent == Some(WosTag::Name) && cur_author.is_some() => {
                        capture = Some((WosCapture::AuthorLastName, depth));
                        text_buf.clear();
                    }
                    WosTag::Doctype if parent == Some(WosTag::Doctypes) => {
                        capture = Some((WosCapture::Doctype, depth));
                        text_buf.clear();
                    }
                    WosTag::Language if parent == Some(WosTag::Languages) => {
                        let is_primary = xml_attr_local(&e, "type")
                            .is_some_and(|v| v.eq_ignore_ascii_case("primary"));
                        capture = Some((
                            if is_primary {
                                WosCapture::LanguagePrimary
                            } else {
                                WosCapture::LanguageAny
                            },
                            depth,
                        ));
                        text_buf.clear();
                    }
                    WosTag::AddressSpec if parent == Some(WosTag::AddressName) => {
                        let addr_no = xml_attr_local(&e, "addr_no").unwrap_or_default();
                        cur_addr = Some(WosAddress {
                            addr_no,
                            ..WosAddress::default()
                        });
                    }
                    WosTag::FullAddress
                        if parent == Some(WosTag::AddressSpec) && cur_addr.is_some() =>
                    {
                        capture = Some((WosCapture::AddrFullAddress, depth));
                        text_buf.clear();
                    }
                    WosTag::Organization
                        if parent == Some(WosTag::Organizations) && cur_addr.is_some() =>
                    {
                        let is_pref =
                            xml_attr_local(&e, "pref").is_some_and(|v| v.eq_ignore_ascii_case("Y"));
                        capture = Some((
                            if is_pref {
                                WosCapture::AddrOrgPreferred
                            } else {
                                WosCapture::AddrOrgOther
                            },
                            depth,
                        ));
                        text_buf.clear();
                    }
                    WosTag::City if parent == Some(WosTag::AddressSpec) && cur_addr.is_some() => {
                        capture = Some((WosCapture::AddrCity, depth));
                        text_buf.clear();
                    }
                    WosTag::Country
                        if parent == Some(WosTag::AddressSpec) && cur_addr.is_some() =>
                    {
                        capture = Some((WosCapture::AddrCountry, depth));
                        text_buf.clear();
                    }
                    WosTag::Heading if parent == Some(WosTag::Headings) => {
                        capture = Some((WosCapture::Heading, depth));
                        text_buf.clear();
                    }
                    WosTag::Subheading if parent == Some(WosTag::Subheadings) => {
                        capture = Some((WosCapture::Subheading, depth));
                        text_buf.clear();
                    }
                    WosTag::Subject if parent == Some(WosTag::Subjects) => {
                        let cap = match xml_attr_local(&e, "ascatype").as_deref() {
                            Some(v) if v.eq_ignore_ascii_case("extended") => {
                                WosCapture::SubjectExtended
                            }
                            _ => WosCapture::SubjectTraditional,
                        };
                        capture = Some((cap, depth));
                        text_buf.clear();
                    }
                    WosTag::Keyword => {
                        if parent == Some(WosTag::Keywords) {
                            capture = Some((WosCapture::Keyword, depth));
                            text_buf.clear();
                        } else if parent == Some(WosTag::KeywordsPlus) {
                            capture = Some((WosCapture::KeywordPlus, depth));
                            text_buf.clear();
                        }
                    }
                    WosTag::P if parent == Some(WosTag::AbstractText) => {
                        capture = Some((WosCapture::AbstractP, depth));
                        text_buf.clear();
                    }
                    WosTag::Reference if parent == Some(WosTag::References) => {
                        cur_ref = Some(WosReference::default());
                    }
                    WosTag::RefUid if parent == Some(WosTag::Reference) && cur_ref.is_some() => {
                        capture = Some((WosCapture::RefUid, depth));
                        text_buf.clear();
                    }
                    WosTag::RefYear if parent == Some(WosTag::Reference) && cur_ref.is_some() => {
                        capture = Some((WosCapture::RefYear, depth));
                        text_buf.clear();
                    }
                    WosTag::RefDoi if parent == Some(WosTag::Reference) && cur_ref.is_some() => {
                        capture = Some((WosCapture::RefDoi, depth));
                        text_buf.clear();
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
                        let cleaned = normalize_ws(&text_buf);
                        match kind {
                            WosCapture::Uid => {
                                if rec.uid.is_empty() && !cleaned.is_empty() {
                                    rec.uid = cleaned;
                                }
                            }
                            WosCapture::TitleItem => {
                                if !cleaned.is_empty() {
                                    rec.title = cleaned;
                                }
                            }
                            WosCapture::TitleSource => {
                                if rec.source_title.is_empty() && !cleaned.is_empty() {
                                    rec.source_title = cleaned;
                                }
                            }
                            WosCapture::Page => {
                                if rec.first_page.is_none() && !cleaned.is_empty() {
                                    let (first, last) = split_pages(&cleaned);
                                    rec.first_page = first;
                                    if rec.last_page.is_none() {
                                        rec.last_page = last;
                                    }
                                }
                            }
                            WosCapture::Doctype => {
                                if rec.doc_type.is_empty() && !cleaned.is_empty() {
                                    rec.doc_type = cleaned;
                                }
                            }
                            WosCapture::LanguagePrimary => {
                                if !cleaned.is_empty() {
                                    rec.language = cleaned;
                                }
                            }
                            WosCapture::LanguageAny => {
                                if rec.language.is_empty() && !cleaned.is_empty() {
                                    rec.language = cleaned;
                                }
                            }
                            WosCapture::AuthorFullName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.full_name = cleaned;
                                }
                            }
                            WosCapture::AuthorDisplayName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.display_name = cleaned;
                                }
                            }
                            WosCapture::AuthorFirstName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.first_name = cleaned;
                                }
                            }
                            WosCapture::AuthorLastName => {
                                if let Some(a) = cur_author.as_mut() {
                                    a.last_name = cleaned;
                                }
                            }
                            WosCapture::AddrFullAddress => {
                                if let Some(addr) = cur_addr.as_mut() {
                                    if !cleaned.is_empty() {
                                        addr.full_address = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::AddrOrgPreferred => {
                                if let Some(addr) = cur_addr.as_mut() {
                                    if !cleaned.is_empty() && addr.preferred_org.is_none() {
                                        addr.preferred_org = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::AddrOrgOther => {
                                if let Some(addr) = cur_addr.as_mut() {
                                    if !cleaned.is_empty() && addr.first_org.is_none() {
                                        addr.first_org = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::AddrCity => {
                                if let Some(addr) = cur_addr.as_mut() {
                                    if !cleaned.is_empty() {
                                        addr.city = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::AddrCountry => {
                                if let Some(addr) = cur_addr.as_mut() {
                                    if !cleaned.is_empty() {
                                        addr.country = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::Heading => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "heading",
                                    });
                                }
                            }
                            WosCapture::Subheading => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "subheading",
                                    });
                                }
                            }
                            WosCapture::SubjectTraditional => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "ASCA traditional subject",
                                    });
                                }
                            }
                            WosCapture::SubjectExtended => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "ASCA extended subject",
                                    });
                                }
                            }
                            WosCapture::Keyword => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "keyword",
                                    });
                                }
                            }
                            WosCapture::KeywordPlus => {
                                if !cleaned.is_empty() {
                                    rec.fields.push(WosField {
                                        value: cleaned,
                                        field_type: "keyword plus",
                                    });
                                }
                            }
                            WosCapture::AbstractP => {
                                if !cleaned.is_empty() {
                                    rec.abstract_paragraphs.push(cleaned);
                                }
                            }
                            WosCapture::RefUid => {
                                if let Some(r) = cur_ref.as_mut() {
                                    if !cleaned.is_empty() {
                                        r.uid = Some(cleaned);
                                    }
                                }
                            }
                            WosCapture::RefYear => {
                                if let Some(r) = cur_ref.as_mut() {
                                    r.year = parse_year_i16(&cleaned);
                                }
                            }
                            WosCapture::RefDoi => {
                                if let Some(r) = cur_ref.as_mut() {
                                    let norm = normalize_doi(&cleaned);
                                    if !norm.is_empty() {
                                        r.doi = Some(norm);
                                    }
                                }
                            }
                        }
                    }
                }

                match popped {
                    Some(WosTag::Name) if cur_author.is_some() => {
                        if let Some(a) = cur_author.take() {
                            rec.authors.push(a);
                        }
                    }
                    Some(WosTag::AddressSpec) if cur_addr.is_some() => {
                        if let Some(addr) = cur_addr.take() {
                            rec.addresses.push(addr);
                        }
                    }
                    Some(WosTag::Reference) if cur_ref.is_some() => {
                        if let Some(r) = cur_ref.take() {
                            rec.references.push(r);
                        }
                    }
                    Some(WosTag::Rec) => {
                        in_rec = false;
                        sinks.emit_record(&rec, &mut stats)?;
                    }
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }

    stats.rows_written += sinks.finish()?;
    Ok(stats)
}

// ============================================================================
// Mode B: Streaming `serde_json` Clarivate WoS Expanded API JSON / JSONL Parser
// ============================================================================

/// Helper deserializing either a single JSON item `T` or an array `[T, ...]` (or `null`)
/// into `Vec<T>`, accommodating Clarivate's XML-to-JSON single-element collapsing quirk.
#[derive(Debug)]
struct OneOrMany<T>(Vec<T>);

impl<T> Default for OneOrMany<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for OneOrMany<T> {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Helper<U> {
            Many(Vec<U>),
            One(U),
        }

        match Option::<Helper<T>>::deserialize(deserializer)? {
            None => Ok(Self(Vec::new())),
            Some(Helper::One(item)) => Ok(Self(vec![item])),
            Some(Helper::Many(items)) => Ok(Self(items)),
        }
    }
}

/// Deserializes either a plain string/number or an object `{"content": "..."}`.
#[derive(Debug, Default)]
struct JsonTextOrContent(Option<String>);

impl<'de> Deserialize<'de> for JsonTextOrContent {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Obj {
            content: Option<StringOrInt>,
        }

        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Helper {
            Scalar(StringOrInt),
            Wrapped(Obj),
        }

        match Option::<Helper>::deserialize(deserializer)? {
            None => Ok(Self(None)),
            Some(Helper::Scalar(s)) => Ok(Self((!s.0.is_empty()).then_some(s.0))),
            Some(Helper::Wrapped(o)) => Ok(Self(o.content.map(|s| s.0).filter(|s| !s.is_empty()))),
        }
    }
}

#[derive(Debug, Deserialize)]
struct WosJsonRec {
    #[serde(rename = "UID", alias = "uid")]
    uid: Option<String>,
    static_data: Option<WosJsonStaticData>,
    dynamic_data: Option<WosJsonDynamicData>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonStaticData {
    summary: Option<WosJsonSummary>,
    fullrecord_metadata: Option<WosJsonFullrecordMetadata>,
    item: Option<WosJsonItem>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonSummary {
    pub_info: Option<WosJsonPubInfo>,
    titles: Option<WosJsonTitles>,
    names: Option<WosJsonNames>,
    doctypes: Option<WosJsonDoctypes>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonPubInfo {
    pubyear: Option<StringOrInt>,
    sortdate: Option<String>,
    vol: Option<StringOrInt>,
    issue: Option<StringOrInt>,
    page: Option<WosJsonPage>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonPage {
    begin: Option<StringOrInt>,
    end: Option<StringOrInt>,
    content: Option<StringOrInt>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonTitles {
    #[serde(default)]
    title: OneOrMany<WosJsonTitle>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonTitle {
    #[serde(rename = "type")]
    title_type: Option<String>,
    content: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonNames {
    #[serde(default)]
    name: OneOrMany<WosJsonName>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonName {
    role: Option<String>,
    seq_no: Option<StringOrInt>,
    reprint: Option<String>,
    addr_no: Option<StringOrInt>,
    daisng_id: Option<StringOrInt>,
    dais_id: Option<StringOrInt>,
    r_id: Option<String>,
    orcid_id: Option<String>,
    full_name: Option<String>,
    display_name: Option<String>,
    first_name: Option<String>,
    last_name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonDoctypes {
    #[serde(default)]
    doctype: OneOrMany<JsonTextOrContent>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonFullrecordMetadata {
    languages: Option<WosJsonLanguages>,
    addresses: Option<WosJsonAddresses>,
    category_info: Option<WosJsonCategoryInfo>,
    keywords: Option<WosJsonKeywords>,
    abstracts: Option<WosJsonAbstracts>,
    references: Option<WosJsonReferences>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonLanguages {
    #[serde(default)]
    language: OneOrMany<WosJsonLanguage>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonLanguage {
    #[serde(rename = "type")]
    lang_type: Option<String>,
    content: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAddresses {
    #[serde(default)]
    address_name: OneOrMany<WosJsonAddressName>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAddressName {
    address_spec: Option<WosJsonAddressSpec>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAddressSpec {
    addr_no: Option<StringOrInt>,
    full_address: Option<String>,
    organizations: Option<WosJsonOrganizations>,
    city: Option<String>,
    country: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonOrganizations {
    #[serde(default)]
    organization: OneOrMany<WosJsonOrganization>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum WosJsonOrganization {
    Plain(String),
    Detailed {
        pref: Option<String>,
        content: Option<String>,
    },
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonCategoryInfo {
    headings: Option<WosJsonHeadings>,
    subheadings: Option<WosJsonSubheadings>,
    subjects: Option<WosJsonSubjects>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonHeadings {
    #[serde(default)]
    heading: OneOrMany<JsonTextOrContent>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonSubheadings {
    #[serde(default)]
    subheading: OneOrMany<JsonTextOrContent>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonSubjects {
    #[serde(default)]
    subject: OneOrMany<WosJsonSubject>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonSubject {
    ascatype: Option<String>,
    content: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonKeywords {
    #[serde(default)]
    keyword: OneOrMany<JsonTextOrContent>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonItem {
    keywords_plus: Option<WosJsonKeywords>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAbstracts {
    #[serde(rename = "abstract", default)]
    abstract_list: OneOrMany<WosJsonAbstract>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAbstract {
    abstract_text: Option<WosJsonAbstractText>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonAbstractText {
    #[serde(default)]
    p: OneOrMany<JsonTextOrContent>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonReferences {
    #[serde(default)]
    reference: OneOrMany<WosJsonReference>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonReference {
    uid: Option<String>,
    year: Option<StringOrInt>,
    doi: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonDynamicData {
    citation_related: Option<WosJsonCitationRelated>,
    cluster_related: Option<WosJsonClusterRelated>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonCitationRelated {
    tc_list: Option<WosJsonTcList>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonTcList {
    #[serde(default)]
    silo_tc: OneOrMany<WosJsonSiloTc>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonSiloTc {
    coll_id: Option<String>,
    local_count: Option<i64>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonClusterRelated {
    identifiers: Option<WosJsonIdentifiers>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonIdentifiers {
    #[serde(default)]
    identifier: OneOrMany<WosJsonIdentifier>,
}

#[derive(Debug, Default, Deserialize)]
struct WosJsonIdentifier {
    #[serde(rename = "type")]
    id_type: Option<String>,
    value: Option<StringOrInt>,
}

fn convert_wos_json_rec(src: WosJsonRec, out: &mut WosRecord) {
    out.clear();
    if let Some(uid) = src.uid {
        out.uid = uid.trim().to_owned();
    }

    if let Some(sd) = src.static_data {
        if let Some(summary) = sd.summary {
            if let Some(pub_info) = summary.pub_info {
                if let Some(y) = pub_info.pubyear.as_ref().and_then(|v| parse_year_i16(&v.0)) {
                    out.year = Some(y);
                }
                if let Some(d) = pub_info
                    .sortdate
                    .as_deref()
                    .and_then(parse_date_to_days_since_epoch)
                {
                    out.publication_date = Some(d);
                }
                if let Some(vol) = pub_info.vol {
                    out.volume = vol.0;
                }
                if let Some(iss) = pub_info.issue {
                    out.issue = iss.0;
                }
                if let Some(page) = pub_info.page {
                    out.first_page = page.begin.map(|s| s.0).filter(|s| !s.is_empty());
                    out.last_page = page.end.map(|s| s.0).filter(|s| !s.is_empty());
                    if out.first_page.is_none() {
                        if let Some(content) = page.content {
                            let (f, l) = split_pages(&content.0);
                            out.first_page = f;
                            if out.last_page.is_none() {
                                out.last_page = l;
                            }
                        }
                    }
                }
            }
            if let Some(titles) = summary.titles {
                for t in titles.title.0 {
                    let Some(content) = t
                        .content
                        .map(|s| normalize_ws(&s))
                        .filter(|s| !s.is_empty())
                    else {
                        continue;
                    };
                    match t.title_type.as_deref() {
                        Some("item") => out.title = content,
                        Some("source") if out.source_title.is_empty() => out.source_title = content,
                        _ => {}
                    }
                }
            }
            if let Some(names) = summary.names {
                for n in names.name.0 {
                    if n.role
                        .as_deref()
                        .is_some_and(|r| !r.eq_ignore_ascii_case("author"))
                    {
                        continue;
                    }
                    let author_id = n
                        .daisng_id
                        .map(|s| s.0)
                        .filter(|s| !s.is_empty())
                        .or_else(|| n.dais_id.map(|s| s.0).filter(|s| !s.is_empty()))
                        .or_else(|| n.r_id.filter(|s| !s.is_empty()));
                    let seq_no = n.seq_no.and_then(|s| s.0.parse::<i32>().ok());
                    let is_corresponding = n.reprint.map(|v| v.eq_ignore_ascii_case("Y"));
                    let orcid = n
                        .orcid_id
                        .map(|v| normalize_orcid(&v).to_owned())
                        .filter(|s| !s.is_empty());
                    let addr_nos = n
                        .addr_no
                        .map(|v| parse_addr_no_list(&v.0))
                        .unwrap_or_default();
                    out.authors.push(WosAuthor {
                        author_id,
                        seq_no,
                        is_corresponding,
                        orcid,
                        addr_nos,
                        full_name: n.full_name.unwrap_or_default(),
                        display_name: n.display_name.unwrap_or_default(),
                        first_name: n.first_name.unwrap_or_default(),
                        last_name: n.last_name.unwrap_or_default(),
                    });
                }
            }
            if let Some(doctypes) = summary.doctypes {
                if let Some(dt) = doctypes.doctype.0.into_iter().find_map(|d| d.0) {
                    out.doc_type = dt;
                }
            }
        }

        if let Some(meta) = sd.fullrecord_metadata {
            if let Some(langs) = meta.languages {
                for lang in langs.language.0 {
                    let Some(c) = lang.content.filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    if lang
                        .lang_type
                        .as_deref()
                        .is_some_and(|t| t.eq_ignore_ascii_case("primary"))
                    {
                        out.language = c;
                        break;
                    } else if out.language.is_empty() {
                        out.language = c;
                    }
                }
            }
            if let Some(addrs) = meta.addresses {
                for an in addrs.address_name.0 {
                    let Some(spec) = an.address_spec else {
                        continue;
                    };
                    let mut addr = WosAddress {
                        addr_no: spec.addr_no.map(|s| s.0).unwrap_or_default(),
                        full_address: spec
                            .full_address
                            .map(|s| normalize_ws(&s))
                            .filter(|s| !s.is_empty()),
                        city: spec.city.filter(|s| !s.is_empty()),
                        country: spec.country.filter(|s| !s.is_empty()),
                        ..WosAddress::default()
                    };
                    if let Some(orgs) = spec.organizations {
                        for org in orgs.organization.0 {
                            match org {
                                WosJsonOrganization::Plain(s) => {
                                    let c = normalize_ws(&s);
                                    if !c.is_empty() && addr.first_org.is_none() {
                                        addr.first_org = Some(c);
                                    }
                                }
                                WosJsonOrganization::Detailed { pref, content } => {
                                    if let Some(c) =
                                        content.map(|s| normalize_ws(&s)).filter(|s| !s.is_empty())
                                    {
                                        if pref
                                            .as_deref()
                                            .is_some_and(|p| p.eq_ignore_ascii_case("Y"))
                                        {
                                            if addr.preferred_org.is_none() {
                                                addr.preferred_org = Some(c);
                                            }
                                        } else if addr.first_org.is_none() {
                                            addr.first_org = Some(c);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out.addresses.push(addr);
                }
            }
            if let Some(cat) = meta.category_info {
                if let Some(hs) = cat.headings {
                    for h in hs.heading.0.into_iter().filter_map(|x| x.0) {
                        out.fields.push(WosField {
                            value: h,
                            field_type: "heading",
                        });
                    }
                }
                if let Some(shs) = cat.subheadings {
                    for sh in shs.subheading.0.into_iter().filter_map(|x| x.0) {
                        out.fields.push(WosField {
                            value: sh,
                            field_type: "subheading",
                        });
                    }
                }
                if let Some(subs) = cat.subjects {
                    for s in subs.subject.0 {
                        if let Some(c) = s
                            .content
                            .map(|v| normalize_ws(&v))
                            .filter(|v| !v.is_empty())
                        {
                            let ftype = match s.ascatype.as_deref() {
                                Some(t) if t.eq_ignore_ascii_case("extended") => {
                                    "ASCA extended subject"
                                }
                                _ => "ASCA traditional subject",
                            };
                            out.fields.push(WosField {
                                value: c,
                                field_type: ftype,
                            });
                        }
                    }
                }
            }
            if let Some(kws) = meta.keywords {
                for k in kws.keyword.0.into_iter().filter_map(|x| x.0) {
                    out.fields.push(WosField {
                        value: k,
                        field_type: "keyword",
                    });
                }
            }
            if let Some(abs) = meta.abstracts {
                for a in abs.abstract_list.0 {
                    if let Some(at) = a.abstract_text {
                        for p in at.p.0.into_iter().filter_map(|x| x.0) {
                            let c = normalize_ws(&p);
                            if !c.is_empty() {
                                out.abstract_paragraphs.push(c);
                            }
                        }
                    }
                }
            }
            if let Some(refs) = meta.references {
                for r in refs.reference.0 {
                    let uid = r.uid.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
                    let year = r.year.as_ref().and_then(|y| parse_year_i16(&y.0));
                    let doi = r
                        .doi
                        .as_deref()
                        .map(normalize_doi)
                        .filter(|s| !s.is_empty());
                    out.references.push(WosReference { uid, year, doi });
                }
            }
        }

        if let Some(item) = sd.item {
            if let Some(kp) = item.keywords_plus {
                for k in kp.keyword.0.into_iter().filter_map(|x| x.0) {
                    out.fields.push(WosField {
                        value: k,
                        field_type: "keyword plus",
                    });
                }
            }
        }
    }

    if let Some(dd) = src.dynamic_data {
        if let Some(cr) = dd.citation_related {
            if let Some(tc) = cr.tc_list {
                for silo in tc.silo_tc.0 {
                    let is_wos = silo
                        .coll_id
                        .as_deref()
                        .is_some_and(|c| c.eq_ignore_ascii_case("WOS"));
                    if is_wos || out.cited_by_count.is_none() {
                        if let Some(cnt) = silo.local_count {
                            out.cited_by_count = Some(cnt);
                        }
                    }
                }
            }
        }
        if let Some(cl) = dd.cluster_related {
            if let Some(ids) = cl.identifiers {
                for id in ids.identifier.0 {
                    let (Some(t), Some(v)) = (id.id_type, id.value) else {
                        continue;
                    };
                    if t.eq_ignore_ascii_case("doi") {
                        let norm = normalize_doi(&v.0);
                        if !norm.is_empty() {
                            out.doi = Some(norm);
                        }
                    } else if t.eq_ignore_ascii_case("xref_doi") {
                        let norm = normalize_doi(&v.0);
                        if !norm.is_empty() && out.xref_doi.is_none() {
                            out.xref_doi = Some(norm);
                        }
                    } else if t.eq_ignore_ascii_case("pmid") {
                        let p = strip_pubmed_prefix(&v.0);
                        if !p.is_empty() && out.pmid.is_none() {
                            out.pmid = Some(p.to_owned());
                        }
                    }
                }
            }
        }
    }
}

/// Streaming `DeserializeSeed` sink that emits each `WosJsonRec` directly into `WosSinks` without
/// materializing full API envelopes or JSON arrays in memory.
struct WosJsonStreamSeed<'a> {
    sinks: &'a mut WosSinks,
    stats: &'a mut ParserStats,
    scratch: &'a mut WosRecord,
    sink_err: &'a mut Option<crate::error::ScisciError>,
}

impl<'a> WosJsonStreamSeed<'a> {
    fn emit_json_rec(&mut self, rec: WosJsonRec) {
        if self.sink_err.is_some() {
            return;
        }
        convert_wos_json_rec(rec, self.scratch);
        if let Err(err) = self.sinks.emit_record(self.scratch, self.stats) {
            *self.sink_err = Some(err);
        }
    }
}

/// Streams a JSON array of `WosJsonRec` objects one element at a time.
struct WosRecSeqSeed<'a, 'b> {
    state: &'a mut WosJsonStreamSeed<'b>,
}

impl<'de> DeserializeSeed<'de> for WosRecSeqSeed<'_, '_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct SeqOrOneVisitor<'a, 'b>(&'a mut WosJsonStreamSeed<'b>);

        impl<'de> Visitor<'de> for SeqOrOneVisitor<'_, '_> {
            type Value = ();

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("WoS record object or array of WoS record objects")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while let Some(rec) = seq.next_element::<WosJsonRec>()? {
                    self.0.emit_json_rec(rec);
                }
                Ok(())
            }

            fn visit_map<A>(self, map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let rec = WosJsonRec::deserialize(de::value::MapAccessDeserializer::new(map))?;
                self.0.emit_json_rec(rec);
                Ok(())
            }
        }

        deserializer.deserialize_any(SeqOrOneVisitor(self.state))
    }
}

/// Streams a WoS Expanded API JSON envelope (`Data` / `Records` / `records` / `REC`) OR a direct
/// `WosJsonRec` object without buffering all records in RAM.
struct WosEnvelopeOrRecSeed<'a, 'b> {
    state: &'a mut WosJsonStreamSeed<'b>,
}

impl<'de> DeserializeSeed<'de> for WosEnvelopeOrRecSeed<'_, '_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct RootVisitor<'a, 'b>(&'a mut WosJsonStreamSeed<'b>);

        impl<'de> Visitor<'de> for RootVisitor<'_, '_> {
            type Value = ();

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("WoS Expanded API JSON record, array, or envelope")
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                while let Some(rec) = seq.next_element::<WosJsonRec>()? {
                    self.0.emit_json_rec(rec);
                }
                Ok(())
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut is_direct_rec = false;
                let mut direct = WosJsonRec {
                    uid: None,
                    static_data: None,
                    dynamic_data: None,
                };

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "REC" => {
                            map.next_value_seed(WosRecSeqSeed { state: self.0 })?;
                        }
                        "Data" | "Records" | "records" => {
                            map.next_value_seed(WosEnvelopeOrRecSeed { state: self.0 })?;
                        }
                        "UID" | "uid" => {
                            is_direct_rec = true;
                            direct.uid = map.next_value()?;
                        }
                        "static_data" => {
                            is_direct_rec = true;
                            direct.static_data = map.next_value()?;
                        }
                        "dynamic_data" => {
                            is_direct_rec = true;
                            direct.dynamic_data = map.next_value()?;
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }

                if is_direct_rec {
                    self.0.emit_json_rec(direct);
                }
                Ok(())
            }
        }

        deserializer.deserialize_any(RootVisitor(self.state))
    }
}

/// Advance a `BufRead` past leading ASCII whitespace and return whether any bytes remain.
fn skip_ascii_whitespace(reader: &mut dyn BufRead) -> std::io::Result<bool> {
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(false);
        }
        let non_ws = buf.iter().position(|b| !b.is_ascii_whitespace());
        match non_ws {
            Some(pos) => {
                if pos > 0 {
                    reader.consume(pos);
                }
                return Ok(true);
            }
            None => {
                let len = buf.len();
                reader.consume(len);
            }
        }
    }
}

/// Stream a single Clarivate WoS Expanded API JSON / JSONL (or `.gz`) file into canonical Parquet
/// tables sharing the exact same builders as [`parse_wos_xml_file`].
///
/// Automatically supports JSONL (one record per line), top-level JSON arrays `[...]`, and
/// Clarivate Expanded API envelopes (`{"Data": {"Records": {"records": {"REC": [...]}}}}`).
pub fn parse_wos_json_file(
    input: &Path,
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    parse_wos_json_shard(input, output_dir, None, config)
}

/// Stream multiple Clarivate WoS Expanded API JSON / JSONL files in parallel via Rayon.
pub fn parse_wos_json_files<P: AsRef<Path> + Sync>(
    inputs: &[P],
    output_dir: &Path,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let per_shard: Result<Vec<ParserStats>> = inputs
        .par_iter()
        .enumerate()
        .map(|(idx, p)| parse_wos_json_shard(p.as_ref(), output_dir, Some(idx), config))
        .collect();
    Ok(per_shard?
        .into_iter()
        .fold(ParserStats::default(), |mut acc, s| {
            acc.merge(&s);
            acc
        }))
}

fn parse_wos_json_shard(
    input: &Path,
    output_dir: &Path,
    shard_index: Option<usize>,
    config: &ParseConfig,
) -> Result<ParserStats> {
    let mut reader = open_maybe_gzip_reader(input)?;
    let mut sinks = WosSinks::try_new(output_dir, shard_index, config)?;
    let mut stats = ParserStats::default();
    let mut scratch = WosRecord::default();
    let mut sink_err: Option<crate::error::ScisciError> = None;

    while skip_ascii_whitespace(reader.as_mut())? {
        let mut de = serde_json::Deserializer::from_reader(reader.as_mut());
        let mut state = WosJsonStreamSeed {
            sinks: &mut sinks,
            stats: &mut stats,
            scratch: &mut scratch,
            sink_err: &mut sink_err,
        };
        WosEnvelopeOrRecSeed { state: &mut state }.deserialize(&mut de)?;
        if let Some(err) = sink_err.take() {
            return Err(err);
        }
    }

    stats.rows_written += sinks.finish()?;
    Ok(stats)
}
