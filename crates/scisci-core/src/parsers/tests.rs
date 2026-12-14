//! Comprehensive unit tests for streaming bibliometric parsers, canonical Parquet schemas,
//! multi-member gzip streams, and datasource-specific edge cases.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arrow::array::{
    Array, BooleanArray, Date32Array, Float64Array, Int16Array, Int32Array, Int64Array, Int8Array,
    ListArray, StringArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use flate2::write::GzEncoder;
use flate2::Compression;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::parsers::*;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Minimal RAII temporary directory helper (zero extra crate dependencies).
struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "scisci-parsers-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Write an authentic RFC 1952 multi-member gzip file by concatenating independent gzip streams.
///
/// Single-member `GzDecoder` would silently stop after member 1; `MultiGzDecoder` reads all.
fn write_multi_member_gz(path: &Path, members: &[&[u8]]) {
    let mut out = Vec::new();
    for chunk in members {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(chunk).expect("write gzip member");
        out.extend_from_slice(&enc.finish().expect("finish gzip member"));
    }
    fs::write(path, out).expect("write multi-member gz file");
}

/// Read all `RecordBatch`es and schema from a Parquet file via `parquet::arrow::arrow_reader`.
fn read_parquet_all(path: &Path) -> (Arc<Schema>, Vec<RecordBatch>) {
    let file = File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|e| panic!("parquet builder {}: {e}", path.display()));
    let schema = Arc::clone(builder.schema());
    let reader = builder.build().expect("build parquet reader");
    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("read parquet batches");
    (schema, batches)
}

fn concat_batches(schema: &Arc<Schema>, batches: &[RecordBatch]) -> RecordBatch {
    if batches.is_empty() {
        RecordBatch::new_empty(Arc::clone(schema))
    } else if batches.len() == 1 {
        batches[0].clone()
    } else {
        arrow::compute::concat_batches(schema, batches).expect("concat batches")
    }
}

fn read_parquet_table(path: &Path) -> RecordBatch {
    let (schema, batches) = read_parquet_all(path);
    concat_batches(&schema, &batches)
}

fn str_col(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap_or_else(|| panic!("column {name} is not Utf8"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i).to_owned()))
        .collect()
}

fn i16_col(batch: &RecordBatch, name: &str) -> Vec<Option<i16>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Int16Array>()
        .unwrap_or_else(|| panic!("column {name} is not Int16"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn i32_col(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap_or_else(|| panic!("column {name} is not Int32"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn i64_col(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap_or_else(|| panic!("column {name} is not Int64"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn i8_col(batch: &RecordBatch, name: &str) -> Vec<Option<i8>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Int8Array>()
        .unwrap_or_else(|| panic!("column {name} is not Int8"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn date32_col(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Date32Array>()
        .unwrap_or_else(|| panic!("column {name} is not Date32"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn bool_col(batch: &RecordBatch, name: &str) -> Vec<Option<bool>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap_or_else(|| panic!("column {name} is not Boolean"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn f64_col(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap_or_else(|| panic!("column {name} is not Float64"));
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn list_str_col(batch: &RecordBatch, name: &str) -> Vec<Option<Vec<String>>> {
    let arr = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column {name}"))
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap_or_else(|| panic!("column {name} is not List"));
    (0..arr.len())
        .map(|i| {
            if arr.is_null(i) {
                None
            } else {
                let vals = arr.value(i);
                let strs = vals
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("list item Utf8");
                Some(
                    (0..strs.len())
                        .filter(|&j| !strs.is_null(j))
                        .map(|j| strs.value(j).to_owned())
                        .collect(),
                )
            }
        })
        .collect()
}

// ============================================================================
// 1. Common Utilities, Multi-Member Gzip, Inverted Index, & ParquetTableWriter
// ============================================================================

#[test]
fn normalize_doi_and_strip_openalex_prefix_handle_variants() {
    assert_eq!(
        normalize_doi("  https://doi.org/10.1038/NATURE12373 "),
        "10.1038/nature12373"
    );
    assert_eq!(
        normalize_doi("HTTP://DX.DOI.ORG/10.1126/Science.ABC"),
        "10.1126/science.abc"
    );
    assert_eq!(normalize_doi("DOI: 10.1000/XYZ"), "10.1000/xyz");
    assert_eq!(
        normalize_doi("https://doi.org/doi:10.1000/Nested"),
        "10.1000/nested"
    );
    assert_eq!(normalize_doi("   "), "");

    assert_eq!(
        strip_openalex_prefix("https://openalex.org/W2100837269"),
        "W2100837269"
    );
    assert_eq!(strip_openalex_prefix("http://openalex.org/A42"), "A42");
    assert_eq!(
        strip_openalex_prefix("https://openalex.org/domains/3"),
        "domains/3"
    );
    assert_eq!(
        strip_openalex_prefix("https://openalex.org/subfields/1702"),
        "subfields/1702"
    );
    assert_eq!(strip_openalex_prefix("  T10001  "), "T10001");
}

#[test]
fn reconstruct_abstract_from_inverted_index_dense_and_sparse() {
    let idx = r#"{"science":[2,5],"The":[0],"of":[1,4],"study":[3],"works.":[6]}"#;
    assert_eq!(
        reconstruct_abstract_from_inverted_index(idx).unwrap(),
        Some("The of science study of science works.".to_owned())
    );

    let escaped = r#"{"\"alpha\"":[1],"Beta":[0],"γ":[2]}"#;
    assert_eq!(
        reconstruct_abstract_from_inverted_index(escaped).unwrap(),
        Some("Beta \"alpha\" γ".to_owned())
    );

    // Sparse extreme indices fall back cleanly to sorting without giant allocations.
    let sparse = r#"{"end":[999999999],"start":[10]}"#;
    assert_eq!(
        reconstruct_abstract_from_inverted_index(sparse).unwrap(),
        Some("start end".to_owned())
    );

    assert_eq!(
        reconstruct_abstract_from_inverted_index("{}").unwrap(),
        None
    );
    assert_eq!(
        reconstruct_abstract_from_inverted_index("null").unwrap(),
        None
    );
    assert_eq!(reconstruct_abstract_from_inverted_index("").unwrap(), None);
    assert!(reconstruct_abstract_from_inverted_index("{bad json").is_err());
}

#[test]
fn date_parsing_converts_civil_dates_to_date32_epoch_days() {
    assert_eq!(parse_date_to_days_since_epoch("1970-01-01"), Some(0));
    assert_eq!(parse_date_to_days_since_epoch("1969-12-31"), Some(-1));
    assert_eq!(parse_date_to_days_since_epoch("2000-01-01"), Some(10957));
    assert_eq!(parse_date_to_days_since_epoch("2024-02-29"), Some(19782));
    assert_eq!(
        parse_date_to_days_since_epoch("20240229"),
        parse_date_to_days_since_epoch("2024-02-29")
    );
    assert_eq!(
        parse_date_to_days_since_epoch("2024-03"),
        parse_date_to_days_since_epoch("2024-03-01")
    );
    assert_eq!(parse_date_to_days_since_epoch("2023-02-29"), None);
    assert_eq!(parse_date_to_days_since_epoch("invalid"), None);
}

#[test]
fn multi_member_gzip_reader_reads_all_concatenated_streams() {
    let dir = TestTempDir::new("multigz");
    let gz_path = dir.path().join("concat.txt.gz");
    write_multi_member_gz(
        &gz_path,
        &[b"member-one\n", b"member-two\n", b"member-three\n"],
    );

    let mut reader = open_maybe_gzip_reader(&gz_path).unwrap();
    let mut content = String::new();
    reader.read_to_string(&mut content).unwrap();
    assert_eq!(content, "member-one\nmember-two\nmember-three\n");
}

#[test]
fn parquet_table_writer_flushes_batches_with_zstd_and_validates_level() {
    let dir = TestTempDir::new("writer");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("val", DataType::Int32, false),
    ]));

    let bad_cfg = ParseConfig {
        zstd_level: 99,
        ..ParseConfig::default()
    };
    assert!(ParquetTableWriter::try_new(
        dir.path().join("bad.parquet"),
        Arc::clone(&schema),
        &bad_cfg
    )
    .is_err());

    let out_path = dir.path().join("nested").join("sample.parquet");
    let cfg = ParseConfig {
        batch_size: 2,
        zstd_level: 3,
        ..ParseConfig::default()
    };
    let mut writer = ParquetTableWriter::try_new(&out_path, Arc::clone(&schema), &cfg).unwrap();

    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(Int32Array::from(vec![10, 20])),
        ],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec!["c"])),
            Arc::new(Int32Array::from(vec![30])),
        ],
    )
    .unwrap();

    writer.write_batch(&b1).unwrap();
    writer.flush().unwrap();
    writer.write_batch(&b2).unwrap();
    assert_eq!(writer.batches_written(), 2);
    let rows = writer.finish().unwrap();
    assert_eq!(rows, 3);

    let table = read_parquet_table(&out_path);
    assert_eq!(table.num_rows(), 3);
    assert_eq!(
        str_col(&table, "id"),
        vec![Some("a".into()), Some("b".into()), Some("c".into())]
    );
    assert_eq!(i32_col(&table, "val"), vec![Some(10), Some(20), Some(30)]);
}

// ============================================================================
// 2. OpenAlex Streaming JSONL.gz Tests (4-level Topics, Works Fan-out, Entities)
// ============================================================================

#[test]
fn openalex_works_single_pass_fanout_and_multimember_gz() {
    let dir = TestTempDir::new("openalex-works");
    let input = dir.path().join("works_part_000.jsonl.gz");

    let work1 = r#"{"id":"https://openalex.org/W1001","doi":"https://doi.org/10.1038/S41586-024-0001","title":"Scaling Laws in Science","publication_year":2024,"publication_date":"2024-05-15","type":"article","language":"en","is_retracted":false,"open_access":{"is_oa":true},"cited_by_count":42,"referenced_works_count":2,"authors_count":2,"institutions_distinct_count":2,"ids":{"pmid":"https://pubmed.ncbi.nlm.nih.gov/38123456","pmcid":"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10765432/"},"biblio":{"volume":"625","issue":"7993","first_page":"10","last_page":"18"},"primary_location":{"is_oa":true,"landing_page_url":"https://nature.com/1","pdf_url":"https://nature.com/1.pdf","license":"cc-by","version":"publishedVersion","source":{"id":"https://openalex.org/S137773608"}},"locations":[{"is_oa":true,"landing_page_url":"https://nature.com/1","pdf_url":"https://nature.com/1.pdf","license":"cc-by","version":"publishedVersion","source":{"id":"https://openalex.org/S137773608"}},{"is_oa":true,"landing_page_url":"https://arxiv.org/abs/2401.00001","source":{"id":"https://openalex.org/S4306400194"}}],"referenced_works":["https://openalex.org/W2001","https://openalex.org/W2002"],"authorships":[{"author_position":"first","is_corresponding":true,"raw_author_name":"Alice Smith","raw_affiliation_strings":["MIT","Broad Institute"],"author":{"id":"https://openalex.org/A10","display_name":"Alice Smith","orcid":"https://orcid.org/0000-0001-2345-6789"},"institutions":[{"id":"https://openalex.org/I63966007"},{"id":"https://openalex.org/I107606265"}]},{"author_position":"last","is_corresponding":false,"raw_affiliation_string":"Independent","author":{"id":"https://openalex.org/A20","display_name":"Bob Jones"},"institutions":[]}],"primary_topic":{"id":"https://openalex.org/T10101","display_name":"Scientometrics","score":0.98,"subfield":{"id":"https://openalex.org/subfields/1802"},"field":{"id":"https://openalex.org/fields/18"},"domain":{"id":"https://openalex.org/domains/2"}},"topics":[{"id":"https://openalex.org/T10101","display_name":"Scientometrics","score":0.98,"subfield":{"id":"https://openalex.org/subfields/1802"},"field":{"id":"https://openalex.org/fields/18"},"domain":{"id":"https://openalex.org/domains/2"}},{"id":"https://openalex.org/T10202","display_name":"Network Science","score":0.75,"subfield":{"id":"https://openalex.org/subfields/1705"},"field":{"id":"https://openalex.org/fields/17"},"domain":{"id":"https://openalex.org/domains/3"}}],"concepts":[{"id":"https://openalex.org/C41008148","display_name":"Deprecated Concept","score":0.9}],"awards":[{"id":"https://openalex.org/G99","funder_award_id":"R01-GM123","funder_id":"https://openalex.org/F4320332161","funder_display_name":"NIH"}],"abstract_inverted_index":{"Science":[0],"of":[1],"science":[2],"scales.":[3]}}"#;

    let work2 = r#"{"id":"https://openalex.org/W1002","display_name":"Legacy Grant Work","publication_year":2022,"referenced_works":null,"topics":null,"primary_topic":{"id":"https://openalex.org/T10999","score":0.88,"subfield":{"id":"https://openalex.org/subfields/2200"},"field":{"id":"https://openalex.org/fields/22"},"domain":{"id":"https://openalex.org/domains/3"}},"grants":[{"funder":"https://openalex.org/F4320306076","funder_display_name":"NSF","award_id":"DMS-220001"}],"abstract_inverted_index":null}"#;

    let missing_id = r#"{"title":"Malformed without ID"}"#;

    // Split across two independent gzip members to verify MultiGzDecoder.
    write_multi_member_gz(
        &input,
        &[
            format!("{work1}\n").as_bytes(),
            format!("{work2}\n{missing_id}\n").as_bytes(),
        ],
    );

    let out_dir = dir.path().join("out_with_text");
    let cfg = ParseConfig {
        batch_size: 1, // Force flush on every row to stress multi-batch streaming.
        zstd_level: 3,
        include_text: true,
        include_contexts: false,
    };
    let stats = parse_openalex_works_file(&input, &out_dir, &cfg).unwrap();
    assert_eq!(stats.records_read, 3);
    assert_eq!(stats.records_skipped, 1);

    // Verify `papers.parquet`
    let papers = read_parquet_table(&out_dir.join("papers.parquet"));
    assert_eq!(papers.schema(), papers_schema());
    assert_eq!(papers.num_rows(), 2);
    assert_eq!(
        str_col(&papers, "paper_id"),
        vec![Some("W1001".into()), Some("W1002".into())]
    );
    assert_eq!(
        str_col(&papers, "doi"),
        vec![Some("10.1038/s41586-024-0001".into()), None]
    );
    assert_eq!(i16_col(&papers, "year"), vec![Some(2024), Some(2022)]);
    assert_eq!(
        date32_col(&papers, "publication_date"),
        vec![parse_date_to_days_since_epoch("2024-05-15"), None]
    );
    assert_eq!(str_col(&papers, "language"), vec![Some("en".into()), None]);
    assert_eq!(
        str_col(&papers, "pmid"),
        vec![Some("38123456".into()), None]
    );
    assert_eq!(
        str_col(&papers, "pmcid"),
        vec![Some("PMC10765432".into()), None]
    );
    assert_eq!(
        bool_col(&papers, "has_valid_abstract"),
        vec![Some(true), Some(false)]
    );

    // Verify `paper_refs.parquet`
    let refs = read_parquet_table(&out_dir.join("paper_refs.parquet"));
    assert_eq!(refs.schema(), paper_refs_schema());
    assert_eq!(
        str_col(&refs, "citing_paper_id"),
        vec![Some("W1001".into()), Some("W1001".into())]
    );
    assert_eq!(
        str_col(&refs, "cited_paper_id"),
        vec![Some("W2001".into()), Some("W2002".into())]
    );
    assert_eq!(i16_col(&refs, "citing_year"), vec![Some(2024), Some(2024)]);

    // Verify `paper_author_affiliation.parquet` (2 institutions for author 1 + 1 null row for author 2)
    let paa = read_parquet_table(&out_dir.join("paper_author_affiliation.parquet"));
    assert_eq!(paa.schema(), paper_author_affiliation_schema());
    assert_eq!(paa.num_rows(), 3);
    assert_eq!(
        str_col(&paa, "author_id"),
        vec![Some("A10".into()), Some("A10".into()), Some("A20".into())]
    );
    assert_eq!(
        str_col(&paa, "affiliation_id"),
        vec![Some("I63966007".into()), Some("I107606265".into()), None]
    );
    assert_eq!(
        i32_col(&paa, "author_position"),
        vec![Some(1), Some(1), Some(2)]
    );
    assert_eq!(
        str_col(&paa, "orcid"),
        vec![
            Some("0000-0001-2345-6789".into()),
            Some("0000-0001-2345-6789".into()),
            None
        ]
    );
    assert_eq!(
        str_col(&paa, "raw_affiliation_string"),
        vec![
            Some("MIT; Broad Institute".into()),
            Some("MIT; Broad Institute".into()),
            Some("Independent".into())
        ]
    );

    // Verify `paper_fields.parquet` (modern topics only — deprecated C41008148 ignored!)
    let pf = read_parquet_table(&out_dir.join("paper_fields.parquet"));
    assert_eq!(pf.schema(), paper_fields_schema());
    assert_eq!(
        str_col(&pf, "field_id"),
        vec![
            Some("T10101".into()),
            Some("T10202".into()),
            Some("T10999".into())
        ]
    );
    assert_eq!(i8_col(&pf, "field_level"), vec![Some(3), Some(3), Some(3)]);
    assert_eq!(
        bool_col(&pf, "is_primary"),
        vec![Some(true), Some(false), Some(true)]
    );
    assert_eq!(
        str_col(&pf, "domain_id"),
        vec![
            Some("domains/2".into()),
            Some("domains/3".into()),
            Some("domains/3".into())
        ]
    );
    assert_eq!(
        str_col(&pf, "subfield_id"),
        vec![
            Some("subfields/1802".into()),
            Some("subfields/1705".into()),
            Some("subfields/2200".into())
        ]
    );

    // Verify `paper_sources.parquet`
    let ps = read_parquet_table(&out_dir.join("paper_sources.parquet"));
    assert_eq!(ps.schema(), paper_sources_schema());
    assert_eq!(
        str_col(&ps, "source_id"),
        vec![Some("S137773608".into()), Some("S4306400194".into())]
    );
    assert_eq!(bool_col(&ps, "is_primary"), vec![Some(true), Some(false)]);

    // Verify `paper_grants.parquet` (2026 `awards` + legacy `grants`)
    let pg = read_parquet_table(&out_dir.join("paper_grants.parquet"));
    assert_eq!(pg.schema(), paper_grants_schema());
    assert_eq!(
        str_col(&pg, "funder_id"),
        vec![Some("F4320332161".into()), Some("F4320306076".into())]
    );
    assert_eq!(
        str_col(&pg, "grant_id"),
        vec![Some("R01-GM123".into()), Some("DMS-220001".into())]
    );

    // Verify `paper_abstracts.parquet`
    let abs = read_parquet_table(&out_dir.join("paper_abstracts.parquet"));
    assert_eq!(abs.schema(), paper_abstracts_schema());
    assert_eq!(
        str_col(&abs, "abstract"),
        vec![Some("Science of science scales.".into()), None]
    );

    // Re-run with `include_text = false` and verify `paper_abstracts.parquet` is skipped while
    // `has_valid_abstract` still tracks presence accurately via zero-alloc `IgnoredAny`.
    let out_no_text = dir.path().join("out_no_text");
    let cfg_no_text = ParseConfig {
        include_text: false,
        ..cfg
    };
    parse_openalex_works_file(&input, &out_no_text, &cfg_no_text).unwrap();
    assert!(!out_no_text.join("paper_abstracts.parquet").exists());
    let papers_nt = read_parquet_table(&out_no_text.join("papers.parquet"));
    assert_eq!(
        bool_col(&papers_nt, "has_valid_abstract"),
        vec![Some(true), Some(false)]
    );

    // Multi-file Rayon sharded ingestion check.
    let sharded_dir = dir.path().join("sharded");
    let shard_stats =
        parse_openalex_works_files(&[&input, &input], &sharded_dir, &cfg_no_text).unwrap();
    assert_eq!(shard_stats.records_read, 6);
    assert!(sharded_dir.join("papers/part-00000.parquet").exists());
    assert!(sharded_dir.join("papers/part-00001.parquet").exists());
}

#[test]
fn openalex_entities_authors_sources_institutions_topics_funders() {
    let dir = TestTempDir::new("openalex-entities");
    let cfg = ParseConfig {
        batch_size: 2,
        ..ParseConfig::default()
    };

    // Authors
    let authors_gz = dir.path().join("authors.jsonl.gz");
    write_multi_member_gz(
        &authors_gz,
        &[
            br#"{"id":"https://openalex.org/A1","display_name":"Ada Lovelace","orcid":"https://orcid.org/0000-0002-1111-2222","works_count":15,"cited_by_count":900,"summary_stats":{"h_index":10},"last_known_institutions":[{"id":"https://openalex.org/I10"}]}"#,
            b"\n",
            br#"{"id":"https://openalex.org/A2","display_name":"Alan Turing","last_known_institution":{"id":"https://openalex.org/I20"}}"#,
            b"\n",
        ],
    );
    parse_openalex_authors_file(&authors_gz, dir.path(), &cfg).unwrap();
    let authors = read_parquet_table(&dir.path().join("authors.parquet"));
    assert_eq!(authors.schema(), authors_schema());
    assert_eq!(
        str_col(&authors, "author_id"),
        vec![Some("A1".into()), Some("A2".into())]
    );
    assert_eq!(
        str_col(&authors, "last_known_institution_id"),
        vec![Some("I10".into()), Some("I20".into())]
    );
    assert_eq!(i32_col(&authors, "h_index"), vec![Some(10), None]);

    // Sources
    let sources_in = dir.path().join("sources.jsonl");
    fs::write(
        &sources_in,
        r#"{"id":"https://openalex.org/S1","display_name":"Nature","issn":["0028-0836","1476-4687"],"issn_l":"0028-0836","type":"journal","host_organization_name":"Springer Nature","country_code":"GB","is_oa":false,"works_count":500000,"cited_by_count":9000000}"#,
    )
    .unwrap();
    parse_openalex_sources_file(&sources_in, dir.path(), &cfg).unwrap();
    let sources = read_parquet_table(&dir.path().join("sources.parquet"));
    assert_eq!(sources.schema(), sources_schema());
    assert_eq!(str_col(&sources, "source_id"), vec![Some("S1".into())]);
    assert_eq!(
        str_col(&sources, "issn"),
        vec![Some("0028-0836;1476-4687".into())]
    );
    assert_eq!(
        str_col(&sources, "publisher"),
        vec![Some("Springer Nature".into())]
    );

    // Institutions + associations
    let inst_in = dir.path().join("institutions.jsonl");
    fs::write(
        &inst_in,
        r#"{"id":"https://openalex.org/I10","display_name":"MIT","ror":"https://ror.org/042nb2s44","country_code":"US","type":"education","works_count":200000,"cited_by_count":5000000,"geo":{"city":"Cambridge","latitude":42.36,"longitude":-71.09},"associated_institutions":[{"id":"https://openalex.org/I11","relationship":"child"}]}"#,
    )
    .unwrap();
    parse_openalex_institutions_file(&inst_in, dir.path(), &cfg).unwrap();
    let affils = read_parquet_table(&dir.path().join("affiliations.parquet"));
    assert_eq!(affils.schema(), affiliations_schema());
    assert_eq!(str_col(&affils, "affiliation_id"), vec![Some("I10".into())]);
    assert_eq!(f64_col(&affils, "latitude"), vec![Some(42.36)]);
    let assocs = read_parquet_table(&dir.path().join("affiliation_associations.parquet"));
    assert_eq!(assocs.schema(), affiliation_associations_schema());
    assert_eq!(
        str_col(&assocs, "associated_affiliation_id"),
        vec![Some("I11".into())]
    );
    assert_eq!(str_col(&assocs, "relationship"), vec![Some("child".into())]);

    // 4-level topics hierarchy (domain -> field -> subfield -> topic) without numeric ID collision
    let topics_in = dir.path().join("topics.jsonl");
    fs::write(
        &topics_in,
        concat!(
            r#"{"id":"https://openalex.org/domains/3","display_name":"Physical Sciences","works_count":1000}"#,
            "\n",
            r#"{"id":"https://openalex.org/fields/17","display_name":"Computer Science","domain":{"id":"https://openalex.org/domains/3","display_name":"Physical Sciences"}}"#,
            "\n",
            r#"{"id":"https://openalex.org/subfields/1702","display_name":"Artificial Intelligence","field":{"id":"https://openalex.org/fields/17","display_name":"Computer Science"},"domain":{"id":"https://openalex.org/domains/3","display_name":"Physical Sciences"}}"#,
            "\n",
            r#"{"id":"https://openalex.org/T10001","display_name":"Deep Learning","subfield":{"id":"https://openalex.org/subfields/1702","display_name":"Artificial Intelligence"},"field":{"id":"https://openalex.org/fields/17","display_name":"Computer Science"},"domain":{"id":"https://openalex.org/domains/3","display_name":"Physical Sciences"}}"#,
            "\n",
        ),
    )
    .unwrap();
    parse_openalex_topics_file(&topics_in, dir.path(), &cfg).unwrap();
    let fields = read_parquet_table(&dir.path().join("fields.parquet"));
    assert_eq!(fields.schema(), fields_schema());
    assert_eq!(
        str_col(&fields, "field_id"),
        vec![
            Some("domains/3".into()),
            Some("fields/17".into()),
            Some("subfields/1702".into()),
            Some("T10001".into()),
        ]
    );
    assert_eq!(
        i8_col(&fields, "field_level"),
        vec![Some(0), Some(1), Some(2), Some(3)]
    );
    assert_eq!(
        str_col(&fields, "parent_field_id"),
        vec![
            None,
            Some("domains/3".into()),
            Some("fields/17".into()),
            Some("subfields/1702".into()),
        ]
    );

    // Funders (2026 `awards_count` and legacy `grants_count`)
    let funders_in = dir.path().join("funders.jsonl");
    fs::write(
        &funders_in,
        concat!(
            r#"{"id":"https://openalex.org/F1","display_name":"NIH","country_code":"US","ids":{"ror":"https://ror.org/01cwqze88"},"awards_count":50000,"works_count":100000}"#,
            "\n",
            r#"{"id":"https://openalex.org/F2","display_name":"Legacy Funder","grants_count":123}"#,
            "\n",
        ),
    )
    .unwrap();
    parse_openalex_funders_file(&funders_in, dir.path(), &cfg).unwrap();
    let funders = read_parquet_table(&dir.path().join("funders.parquet"));
    assert_eq!(funders.schema(), funders_schema());
    assert_eq!(
        i64_col(&funders, "grants_count"),
        vec![Some(50000), Some(123)]
    );
}

// ============================================================================
// 3. Semantic Scholar S2AG `/datasets/v1` Tests
// ============================================================================

#[test]
fn semantic_scholar_papers_authors_citations_abstracts_venues() {
    let dir = TestTempDir::new("s2ag");
    let cfg_slim = ParseConfig {
        batch_size: 2,
        include_contexts: false,
        ..ParseConfig::default()
    };

    // Papers (multi-member gz, with explicit null arrays on row 2)
    let papers_gz = dir.path().join("s2_papers.jsonl.gz");
    write_multi_member_gz(
        &papers_gz,
        &[
            br#"{"corpusid":215416146,"title":"Graph Neural Networks","year":2021,"publicationdate":"2021-06-01","publicationvenueid":"venue-uuid-1","referencecount":35,"citationcount":120,"isopenaccess":true,"publicationtypes":["JournalArticle"],"journal":{"volume":"14","pages":"101-115"},"externalids":{"DOI":"10.1000/GNN.2021","PubMed":"34123456","PubMedCentral":"PMC8123456","ArXiv":"2101.00001"},"authors":[{"authorId":"101","name":"Jane Doe"},{"authorId":"102","name":"John Roe"}],"s2fieldsofstudy":[{"category":"Computer Science","source":"s2-fos-model"},{"category":"Mathematics","source":"external"}]}"#,
            b"\n",
            br#"{"corpusid":215416147,"title":"Minimal Paper","year":2020,"publicationtypes":null,"authors":null,"s2fieldsofstudy":null}"#,
            b"\n",
        ],
    );
    let p_stats = parse_s2_papers_file(&papers_gz, dir.path(), &cfg_slim).unwrap();
    assert_eq!(p_stats.records_read, 2);

    let papers = read_parquet_table(&dir.path().join("papers.parquet"));
    assert_eq!(papers.schema(), papers_schema());
    assert_eq!(
        str_col(&papers, "paper_id"),
        vec![Some("215416146".into()), Some("215416147".into())]
    );
    assert_eq!(
        i64_col(&papers, "s2_corpus_id"),
        vec![Some(215416146), Some(215416147)]
    );
    assert_eq!(
        str_col(&papers, "doi"),
        vec![Some("10.1000/gnn.2021".into()), None]
    );
    assert_eq!(
        str_col(&papers, "arxiv_id"),
        vec![Some("2101.00001".into()), None]
    );
    assert_eq!(
        str_col(&papers, "first_page"),
        vec![Some("101".into()), None]
    );
    assert_eq!(
        str_col(&papers, "last_page"),
        vec![Some("115".into()), None]
    );

    let paa = read_parquet_table(&dir.path().join("paper_author_affiliation.parquet"));
    assert_eq!(
        str_col(&paa, "author_id"),
        vec![Some("101".into()), Some("102".into())]
    );
    assert_eq!(
        str_col(&paa, "author_position_label"),
        vec![Some("first".into()), Some("last".into())]
    );

    let pf = read_parquet_table(&dir.path().join("paper_fields.parquet"));
    assert_eq!(
        str_col(&pf, "field_id"),
        vec![Some("Computer Science".into()), Some("Mathematics".into())]
    );
    let fields = read_parquet_table(&dir.path().join("fields.parquet"));
    assert_eq!(fields.num_rows(), 2);

    // Citations: test BOTH `include_contexts = false` (IgnoredAny) AND `include_contexts = true`
    let cit_gz = dir.path().join("s2_citations.jsonl.gz");
    write_multi_member_gz(
        &cit_gz,
        &[
            br#"{"citationid":1,"citingcorpusid":215416146,"citedcorpusid":1000001,"isinfluential":true,"contexts":["As shown in prior work..."],"intents":[["Methodology","Background"]]}"#,
            b"\n",
            br#"{"citationid":2,"citingcorpusid":215416146,"citedcorpusid":1000002,"isinfluential":false,"contexts":["Second context"],"intents":["ResultComparison"]}"#,
            b"\n",
            br#"{"citationid":3,"citingcorpusid":215416146,"citedcorpusid":null,"isinfluential":false}"#,
            b"\n",
        ],
    );

    let slim_out = dir.path().join("cit_slim");
    let c_stats = parse_s2_citations_file(&cit_gz, &slim_out, &cfg_slim).unwrap();
    assert_eq!(c_stats.records_read, 3);
    assert_eq!(c_stats.records_skipped, 1);
    let refs_slim = read_parquet_table(&slim_out.join("paper_refs.parquet"));
    assert_eq!(refs_slim.schema(), paper_refs_schema());
    assert_eq!(refs_slim.num_rows(), 2);
    assert!(refs_slim.column_by_name("contexts").is_none());
    assert_eq!(
        bool_col(&refs_slim, "is_influential"),
        vec![Some(true), Some(false)]
    );

    let full_out = dir.path().join("cit_full");
    let cfg_full = ParseConfig {
        include_contexts: true,
        ..cfg_slim
    };
    parse_s2_citations_file(&cit_gz, &full_out, &cfg_full).unwrap();
    let refs_full = read_parquet_table(&full_out.join("paper_refs.parquet"));
    assert_eq!(refs_full.schema(), paper_refs_with_contexts_schema());
    assert_eq!(
        list_str_col(&refs_full, "contexts"),
        vec![
            Some(vec!["As shown in prior work...".into()]),
            Some(vec!["Second context".into()]),
        ]
    );
    assert_eq!(
        list_str_col(&refs_full, "intents"),
        vec![
            Some(vec!["Methodology".into(), "Background".into()]),
            Some(vec!["ResultComparison".into()]),
        ]
    );

    // Authors, abstracts, publication-venues
    let auth_in = dir.path().join("s2_authors.jsonl");
    fs::write(
        &auth_in,
        r#"{"authorid":"101","name":"Jane Doe","affiliations":["MIT"],"externalids":{"ORCID":["https://orcid.org/0000-0001-0000-0001"]},"papercount":40,"citationcount":1500,"hindex":18}"#,
    )
    .unwrap();
    parse_s2_authors_file(&auth_in, dir.path(), &cfg_slim).unwrap();
    let s2_authors = read_parquet_table(&dir.path().join("authors.parquet"));
    assert_eq!(str_col(&s2_authors, "author_id"), vec![Some("101".into())]);
    assert_eq!(
        str_col(&s2_authors, "orcid"),
        vec![Some("0000-0001-0000-0001".into())]
    );
    assert_eq!(i32_col(&s2_authors, "h_index"), vec![Some(18)]);

    let abs_in = dir.path().join("s2_abstracts.jsonl");
    fs::write(
        &abs_in,
        r#"{"corpusid":215416146,"abstract":"We introduce a scalable GNN architecture."}"#,
    )
    .unwrap();
    parse_s2_abstracts_file(&abs_in, dir.path(), &cfg_slim).unwrap();
    let s2_abs = read_parquet_table(&dir.path().join("paper_abstracts.parquet"));
    assert_eq!(
        str_col(&s2_abs, "abstract"),
        vec![Some("We introduce a scalable GNN architecture.".into())]
    );

    let venues_in = dir.path().join("s2_venues.jsonl");
    fs::write(
        &venues_in,
        r#"{"id":"venue-uuid-1","name":"NeurIPS","type":"conference","issn":null,"alternate_issns":["1049-5258"],"url":"https://neurips.cc"}"#,
    )
    .unwrap();
    parse_s2_venues_file(&venues_in, dir.path(), &cfg_slim).unwrap();
    let venues = read_parquet_table(&dir.path().join("sources.parquet"));
    assert_eq!(
        str_col(&venues, "source_id"),
        vec![Some("venue-uuid-1".into())]
    );
    assert_eq!(str_col(&venues, "issn"), vec![Some("1049-5258".into())]);
}

// ============================================================================
// 4. PubMed Streaming `quick-xml` Baseline/Update XML Tests
// ============================================================================

#[test]
fn pubmed_xml_streaming_inline_markup_dates_refs_mesh_and_delete_citation() {
    let dir = TestTempDir::new("pubmed");
    let xml_gz = dir.path().join("pubmed26n0001.xml.gz");

    let part1 = br#"<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">38123456</PMID>
      <Article>
        <Journal>
          <ISSN IssnType="Electronic">1476-4687</ISSN>
          <JournalIssue>
            <Volume>625</Volume>
            <Issue>7993</Issue>
            <PubDate>
              <Year>2024</Year>
              <Month>Jan</Month>
              <Day>04</Day>
            </PubDate>
          </JournalIssue>
          <Title>Nature</Title>
        </Journal>
        <ArticleTitle>Discovery of <i>novel</i> markers in CO<sub>2</sub> &amp; O<sub>2</sub> signaling.</ArticleTitle>
        <Pagination>
          <MedlinePgn>12-20</MedlinePgn>
        </Pagination>
        <Abstract>
          <AbstractText Label="BACKGROUND">First <i>inline</i> paragraph.</AbstractText>
          <AbstractText Label="RESULTS">Second paragraph &amp; findings.</AbstractText>
        </Abstract>
        <AuthorList>
          <Author>
            <LastName>Smith</LastName>
            <ForeName>Jane A</ForeName>
            <Identifier Source="ORCID">https://orcid.org/0000-0001-2345-6789</Identifier>
            <AffiliationInfo>
              <Affiliation>Department of Biology, MIT.</Affiliation>
            </AffiliationInfo>
            <AffiliationInfo>
              <Affiliation>For a full list of the authors' affiliations please see the Acknowledgements section.</Affiliation>
            </AffiliationInfo>
            <AffiliationInfo>
              <Affiliation>Broad Institute, Cambridge.</Affiliation>
            </AffiliationInfo>
          </Author>
          <Author>
            <CollectiveName>Genomics Consortium</CollectiveName>
          </Author>
        </AuthorList>
        <Language>eng</Language>
        <GrantList>
          <Grant>
            <GrantID>R01 GM123456</GrantID>
            <Acronym>GM</Acronym>
            <Agency>NIGMS NIH HHS</Agency>
            <Country>United States</Country>
          </Grant>
        </GrantList>
        <PublicationTypeList>
          <PublicationType UI="D016428">Journal Article</PublicationType>
        </PublicationTypeList>
      </Article>
      <MedlineJournalInfo>
        <Country>England</Country>
        <NlmUniqueID>0410462</NlmUniqueID>
        <ISSNLinking>0028-0836</ISSNLinking>
      </MedlineJournalInfo>
      <ChemicalList>
        <Chemical>
          <NameOfSubstance UI="D002245">Carbon Dioxide</NameOfSubstance>
        </Chemical>
      </ChemicalList>
      <MeshHeadingList>
        <MeshHeading>
          <DescriptorName UI="D015398" MajorTopicYN="Y">Signal Transduction</DescriptorName>
        </MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
    <PubmedData>
      <History>
        <PubMedPubDate PubStatus="received">
          <Year>2022</Year><Month>05</Month><Day>10</Day>
        </PubMedPubDate>
        <PubMedPubDate PubStatus="pubmed">
          <Year>2024</Year><Month>01</Month><Day>05</Day>
        </PubMedPubDate>
      </History>
      <ArticleIdList>
        <ArticleId IdType="pubmed">38123456</ArticleId>
        <ArticleId IdType="doi">10.1038/S41586-024-00001-X</ArticleId>
        <ArticleId IdType="pmc">PMC10765432</ArticleId>
      </ArticleIdList>
      <ReferenceList>
        <Reference>
          <ArticleIdList>
            <ArticleId IdType="pubmed">32000001</ArticleId>
            <ArticleId IdType="doi">10.1126/SCIENCE.ABC1234</ArticleId>
          </ArticleIdList>
        </Reference>
        <ReferenceList>
          <Reference>
            <ArticleIdList>
              <ArticleId IdType="pubmed">31000002</ArticleId>
            </ArticleIdList>
          </Reference>
        </ReferenceList>
      </ReferenceList>
    </PubmedData>
  </PubmedArticle>
"#;

    let part2 = br#"  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">39000009</PMID>
      <Article>
        <Journal>
          <JournalIssue>
            <PubDate>
              <MedlineDate>2021 Jan-Feb</MedlineDate>
            </PubDate>
          </JournalIssue>
          <Title>Seasonal Journal</Title>
        </Journal>
        <ArticleTitle>Retracted Study</ArticleTitle>
        <PublicationTypeList>
          <PublicationType UI="D016428">Journal Article</PublicationType>
          <PublicationType UI="D016441">Retracted Publication</PublicationType>
        </PublicationTypeList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <History>
        <PubMedPubDate PubStatus="received">
          <Year>2019</Year><Month>11</Month><Day>01</Day>
        </PubMedPubDate>
        <PubMedPubDate PubStatus="pubmed">
          <Year>2021</Year><Month>02</Month><Day>15</Day>
        </PubMedPubDate>
      </History>
    </PubmedData>
  </PubmedArticle>
  <DeleteCitation>
    <PMID Version="1">11111111</PMID>
    <PMID Version="2">22222222</PMID>
  </DeleteCitation>
</PubmedArticleSet>
"#;

    write_multi_member_gz(&xml_gz, &[part1, part2]);

    let cfg = ParseConfig {
        batch_size: 1,
        include_text: true,
        ..ParseConfig::default()
    };
    let stats = parse_pubmed_xml_file(&xml_gz, dir.path(), &cfg).unwrap();
    assert_eq!(stats.records_read, 2);

    // Verify `papers.parquet`
    let papers = read_parquet_table(&dir.path().join("papers.parquet"));
    assert_eq!(papers.schema(), papers_schema());
    assert_eq!(
        str_col(&papers, "paper_id"),
        vec![Some("38123456".into()), Some("39000009".into())]
    );
    assert_eq!(
        str_col(&papers, "title"),
        vec![
            Some("Discovery of novel markers in CO2 & O2 signaling.".into()),
            Some("Retracted Study".into()),
        ]
    );
    // PubDate (2024) overrides received (2022); MedlineDate (2021) overrides received (2019).
    assert_eq!(i16_col(&papers, "year"), vec![Some(2024), Some(2021)]);
    assert_eq!(
        date32_col(&papers, "publication_date"),
        vec![
            parse_date_to_days_since_epoch("2024-01-04"),
            parse_date_to_days_since_epoch("2021-01-01"),
        ]
    );
    assert_eq!(
        str_col(&papers, "doi"),
        vec![Some("10.1038/s41586-024-00001-x".into()), None]
    );
    assert_eq!(
        bool_col(&papers, "is_retracted"),
        vec![Some(false), Some(true)]
    );

    // Verify `paper_refs.parquet` (citing = 38123456 -> cited = 32000001, 31000002; nested list!)
    let refs = read_parquet_table(&dir.path().join("paper_refs.parquet"));
    assert_eq!(
        str_col(&refs, "citing_paper_id"),
        vec![Some("38123456".into()), Some("38123456".into())]
    );
    assert_eq!(
        str_col(&refs, "cited_paper_id"),
        vec![Some("32000001".into()), Some("31000002".into())]
    );
    assert_eq!(
        str_col(&refs, "cited_doi"),
        vec![Some("10.1126/science.abc1234".into()), None]
    );

    // Verify `paper_author_affiliation.parquet` (boilerplate stripped, 2 affils for Jane + 1 null row for Consortium)
    let paa = read_parquet_table(&dir.path().join("paper_author_affiliation.parquet"));
    assert_eq!(paa.num_rows(), 3);
    assert_eq!(
        str_col(&paa, "raw_author_name"),
        vec![
            Some("Jane A Smith".into()),
            Some("Jane A Smith".into()),
            Some("Genomics Consortium".into()),
        ]
    );
    assert_eq!(
        str_col(&paa, "raw_affiliation_string"),
        vec![
            Some("Department of Biology, MIT.".into()),
            Some("Broad Institute, Cambridge.".into()),
            None,
        ]
    );
    assert_eq!(
        str_col(&paa, "orcid"),
        vec![
            Some("0000-0001-2345-6789".into()),
            Some("0000-0001-2345-6789".into()),
            None,
        ]
    );

    // Verify `paper_fields.parquet` & `fields.parquet` (string UIs D002245 & D015398 preserved!)
    let pf = read_parquet_table(&dir.path().join("paper_fields.parquet"));
    assert_eq!(
        str_col(&pf, "field_id"),
        vec![Some("D002245".into()), Some("D015398".into())]
    );
    assert_eq!(bool_col(&pf, "is_primary"), vec![None, Some(true)]);

    // Verify `paper_grants.parquet`
    let grants = read_parquet_table(&dir.path().join("paper_grants.parquet"));
    assert_eq!(
        str_col(&grants, "grant_id"),
        vec![Some("R01 GM123456".into())]
    );
    assert_eq!(
        str_col(&grants, "funder_name"),
        vec![Some("NIGMS NIH HHS".into())]
    );

    // Verify `paper_abstracts.parquet` (all AbstractText sections + inline markup concatenated!)
    let abs = read_parquet_table(&dir.path().join("paper_abstracts.parquet"));
    assert_eq!(
        str_col(&abs, "abstract"),
        vec![
            Some(
                "BACKGROUND: First inline paragraph.\nRESULTS: Second paragraph & findings.".into()
            ),
            None,
        ]
    );

    // Verify `deleted_pmids.parquet` tombstones!
    let del = read_parquet_table(&dir.path().join("deleted_pmids.parquet"));
    assert_eq!(del.schema(), deleted_pmids_schema());
    assert_eq!(
        str_col(&del, "pmid"),
        vec![Some("11111111".into()), Some("22222222".into())]
    );
    assert_eq!(
        str_col(&del, "version"),
        vec![Some("1".into()), Some("2".into())]
    );

    // Multi-file Rayon test
    let sharded = dir.path().join("pm_sharded");
    let multi = parse_pubmed_xml_files(&[&xml_gz], &sharded, &cfg).unwrap();
    assert_eq!(multi.records_read, 2);
    assert!(sharded.join("deleted_pmids/part-00000.parquet").exists());
}

// ============================================================================
// 5. Clarivate WoS Bulk XML & Expanded API JSON/JSONL Tests
// ============================================================================

#[test]
fn wos_bulk_xml_namespace_agnostic_and_addr_no_resolution() {
    let dir = TestTempDir::new("wos-xml");
    let xml_gz = dir.path().join("wos_2024.xml.gz");

    // Deliberately use both default namespace and `wok:` prefixed namespace to verify local-name matching.
    let part1 = br#"<?xml version="1.0" encoding="UTF-8"?>
<wok:records xmlns:wok="http://scientific.thomsonreuters.com/schema/wok5.4/public/FullRecord">
  <wok:REC>
    <wok:UID>WOS:000123456700001</wok:UID>
    <wok:static_data>
      <wok:summary>
        <wok:pub_info sortdate="2024-03-15" pubyear="2024" vol="625" issue="7993">
          <wok:page begin="100" end="110">100-110</wok:page>
        </wok:pub_info>
        <wok:titles>
          <wok:title type="source">NATURE</wok:title>
          <wok:title type="item">Quantum Scaling &amp; Complexity</wok:title>
        </wok:titles>
        <wok:names>
          <wok:name seq_no="1" role="author" reprint="Y" addr_no="1 2" daisng_id="D1001" orcid_id="https://orcid.org/0000-0001-2345-6789">
            <wok:full_name>Smith, Alice</wok:full_name>
          </wok:name>
          <wok:name seq_no="2" role="author" addr_no="2" dais_id="D2002">
            <wok:first_name>Bob</wok:first_name>
            <wok:last_name>Jones</wok:last_name>
          </wok:name>
          <wok:name seq_no="3" role="author">
            <wok:display_name>Unaffiliated Author</wok:display_name>
          </wok:name>
          <wok:name seq_no="4" role="book_editor">
            <wok:full_name>Editor Ignored</wok:full_name>
          </wok:name>
        </wok:names>
        <wok:doctypes>
          <wok:doctype>Article</wok:doctype>
        </wok:doctypes>
      </wok:summary>
"#;

    let part2 = br#"      <wok:fullrecord_metadata>
        <wok:languages>
          <wok:language type="primary">English</wok:language>
        </wok:languages>
        <wok:addresses>
          <wok:address_name>
            <wok:address_spec addr_no="1">
              <wok:full_address>MIT, Dept Phys, Cambridge, MA 02139 USA</wok:full_address>
              <wok:organizations>
                <wok:organization pref="null">MIT</wok:organization>
                <wok:organization pref="Y">Massachusetts Institute of Technology</wok:organization>
              </wok:organizations>
              <wok:city>Cambridge</wok:city>
              <wok:country>USA</wok:country>
            </wok:address_spec>
            <wok:names>
              <wok:name seq_no="1" role="author"><wok:full_name>Duplicate Inside Address</wok:full_name></wok:name>
            </wok:names>
          </wok:address_name>
          <wok:address_name>
            <wok:address_spec addr_no="2">
              <wok:full_address>Harvard Univ, Cambridge, MA 02138 USA</wok:full_address>
              <wok:organizations>
                <wok:organization pref="Y">Harvard University</wok:organization>
              </wok:organizations>
              <wok:city>Cambridge</wok:city>
              <wok:country>USA</wok:country>
            </wok:address_spec>
          </wok:address_name>
        </wok:addresses>
        <wok:category_info>
          <wok:headings><wok:heading>Science &amp; Technology</wok:heading></wok:headings>
          <wok:subheadings><wok:subheading>Physical Sciences</wok:subheading></wok:subheadings>
          <wok:subjects>
            <wok:subject ascatype="traditional">Multidisciplinary Sciences</wok:subject>
            <wok:subject ascatype="extended">Science &amp; Technology - Other Topics</wok:subject>
          </wok:subjects>
        </wok:category_info>
        <wok:keywords>
          <wok:keyword>complex networks</wok:keyword>
        </wok:keywords>
        <wok:abstracts>
          <wok:abstract>
            <wok:abstract_text>
              <wok:p>Paragraph one.</wok:p>
              <wok:p>Paragraph two.</wok:p>
            </wok:abstract_text>
          </wok:abstract>
        </wok:abstracts>
        <wok:references>
          <wok:reference>
            <wok:uid>WOS:000099988800002</wok:uid>
            <wok:year>2020</wok:year>
            <wok:doi>10.1038/S41586-020-0001-1</wok:doi>
          </wok:reference>
        </wok:references>
      </wok:fullrecord_metadata>
      <wok:item>
        <wok:keywords_plus>
          <wok:keyword>SCALE-FREE</wok:keyword>
        </wok:keywords_plus>
      </wok:item>
    </wok:static_data>
    <wok:dynamic_data>
      <wok:citation_related>
        <wok:tc_list>
          <wok:silo_tc coll_id="WOS" local_count="42"/>
        </wok:tc_list>
      </wok:citation_related>
      <wok:cluster_related>
        <wok:identifiers>
          <wok:identifier type="doi" value="10.1038/S41586-024-99999-Z"/>
          <wok:identifier type="pmid" value="MEDLINE:38999999"/>
        </wok:identifiers>
      </wok:cluster_related>
    </wok:dynamic_data>
  </wok:REC>
</wok:records>
"#;

    write_multi_member_gz(&xml_gz, &[part1, part2]);

    let cfg = ParseConfig {
        batch_size: 2,
        include_text: true,
        ..ParseConfig::default()
    };
    let stats = parse_wos_xml_file(&xml_gz, dir.path(), &cfg).unwrap();
    assert_eq!(stats.records_read, 1);

    // Verify `papers.parquet`
    let papers = read_parquet_table(&dir.path().join("papers.parquet"));
    assert_eq!(papers.schema(), papers_schema());
    assert_eq!(
        str_col(&papers, "paper_id"),
        vec![Some("WOS:000123456700001".into())]
    );
    assert_eq!(
        str_col(&papers, "wos_uid"),
        vec![Some("WOS:000123456700001".into())]
    );
    assert_eq!(
        str_col(&papers, "title"),
        vec![Some("Quantum Scaling & Complexity".into())]
    );
    assert_eq!(i16_col(&papers, "year"), vec![Some(2024)]);
    assert_eq!(
        date32_col(&papers, "publication_date"),
        vec![parse_date_to_days_since_epoch("2024-03-15")]
    );
    assert_eq!(i64_col(&papers, "cited_by_count"), vec![Some(42)]);
    assert_eq!(i32_col(&papers, "team_size"), vec![Some(3)]);
    assert_eq!(
        str_col(&papers, "doi"),
        vec![Some("10.1038/s41586-024-99999-z".into())]
    );
    assert_eq!(str_col(&papers, "pmid"), vec![Some("38999999".into())]);

    // Verify `paper_refs.parquet` preserves `WOS:` prefix consistently on cited UIDs!
    let refs = read_parquet_table(&dir.path().join("paper_refs.parquet"));
    assert_eq!(
        str_col(&refs, "citing_paper_id"),
        vec![Some("WOS:000123456700001".into())]
    );
    assert_eq!(
        str_col(&refs, "cited_paper_id"),
        vec![Some("WOS:000099988800002".into())]
    );
    assert_eq!(i16_col(&refs, "cited_year"), vec![Some(2020)]);
    assert_eq!(
        str_col(&refs, "cited_doi"),
        vec![Some("10.1038/s41586-020-0001-1".into())]
    );

    // Verify `paper_author_affiliation.parquet` stack-local `addr_no` resolution!
    // Author 1 has `addr_no="1 2"` -> 2 rows; Author 2 has `addr_no="2"` -> 1 row; Author 3 has none -> 1 null row.
    let paa = read_parquet_table(&dir.path().join("paper_author_affiliation.parquet"));
    assert_eq!(paa.num_rows(), 4);
    assert_eq!(
        str_col(&paa, "author_id"),
        vec![
            Some("D1001".into()),
            Some("D1001".into()),
            Some("D2002".into()),
            None,
        ]
    );
    assert_eq!(
        str_col(&paa, "affiliation_id"),
        vec![
            Some("Massachusetts Institute of Technology".into()),
            Some("Harvard University".into()),
            Some("Harvard University".into()),
            None,
        ]
    );
    assert_eq!(
        bool_col(&paa, "is_corresponding"),
        vec![Some(true), Some(true), None, None]
    );

    // Verify all 6 WoS `paper_fields` categories
    let pf = read_parquet_table(&dir.path().join("paper_fields.parquet"));
    assert_eq!(pf.num_rows(), 6);
    assert_eq!(
        str_col(&pf, "field_type"),
        vec![
            Some("heading".into()),
            Some("subheading".into()),
            Some("ASCA traditional subject".into()),
            Some("ASCA extended subject".into()),
            Some("keyword".into()),
            Some("keyword plus".into()),
        ]
    );

    // Verify `paper_abstracts.parquet`
    let abs = read_parquet_table(&dir.path().join("paper_abstracts.parquet"));
    assert_eq!(
        str_col(&abs, "abstract"),
        vec![Some("Paragraph one.\nParagraph two.".into())]
    );
}

#[test]
fn wos_expanded_api_json_envelope_and_jsonl_share_canonical_builders() {
    let dir = TestTempDir::new("wos-json");
    let envelope_path = dir.path().join("wos_envelope.json");

    // Clarivate Expanded API response envelope with single-object collapsing on `doctype`/`p`/`reference`.
    let envelope = r#"{
      "Data": {
        "Records": {
          "records": {
            "REC": [
              {
                "UID": "WOS:000555555500001",
                "static_data": {
                  "summary": {
                    "pub_info": {
                      "pubyear": 2023,
                      "sortdate": "2023-08-20",
                      "vol": 12,
                      "issue": "4",
                      "page": {"begin": 50, "end": 62}
                    },
                    "titles": {
                      "title": [
                        {"type": "source", "content": "SCIENCE"},
                        {"type": "item", "content": "Streaming Bibliometrics"}
                      ]
                    },
                    "names": {
                      "name": [
                        {"seq_no": 1, "role": "author", "reprint": "Y", "addr_no": "1", "daisng_id": 9001, "full_name": "Lin, Grace"}
                      ]
                    },
                    "doctypes": {
                      "doctype": "Article"
                    }
                  },
                  "fullrecord_metadata": {
                    "languages": {"language": {"type": "primary", "content": "English"}},
                    "addresses": {
                      "address_name": {
                        "address_spec": {
                          "addr_no": 1,
                          "full_address": "Stanford Univ, Stanford, CA USA",
                          "organizations": {
                            "organization": [
                              {"pref": "Y", "content": "Stanford University"}
                            ]
                          },
                          "city": "Stanford",
                          "country": "USA"
                        }
                      }
                    },
                    "category_info": {
                      "subjects": {
                        "subject": {"ascatype": "traditional", "content": "Information Science"}
                      }
                    },
                    "abstracts": {
                      "abstract": {
                        "abstract_text": {
                          "p": "Single collapsed paragraph."
                        }
                      }
                    },
                    "references": {
                      "reference": {
                        "uid": "WOS:000444444400009",
                        "year": 2019,
                        "doi": "10.1126/SCIENCE.OLD"
                      }
                    }
                  }
                },
                "dynamic_data": {
                  "citation_related": {
                    "tc_list": {"silo_tc": {"coll_id": "WOS", "local_count": 17}}
                  },
                  "cluster_related": {
                    "identifiers": {
                      "identifier": {"type": "doi", "value": "https://doi.org/10.1126/SCIENCE.NEW"}
                    }
                  }
                }
              }
            ]
          }
        }
      }
    }"#;
    fs::write(&envelope_path, envelope).unwrap();

    let env_out = dir.path().join("env_out");
    let cfg = ParseConfig::default();
    let stats = parse_wos_json_file(&envelope_path, &env_out, &cfg).unwrap();
    assert_eq!(stats.records_read, 1);

    let papers = read_parquet_table(&env_out.join("papers.parquet"));
    assert_eq!(papers.schema(), papers_schema());
    assert_eq!(
        str_col(&papers, "paper_id"),
        vec![Some("WOS:000555555500001".into())]
    );
    assert_eq!(
        str_col(&papers, "doi"),
        vec![Some("10.1126/science.new".into())]
    );
    assert_eq!(i64_col(&papers, "cited_by_count"), vec![Some(17)]);

    let paa = read_parquet_table(&env_out.join("paper_author_affiliation.parquet"));
    assert_eq!(
        str_col(&paa, "affiliation_id"),
        vec![Some("Stanford University".into())]
    );

    let refs = read_parquet_table(&env_out.join("paper_refs.parquet"));
    assert_eq!(
        str_col(&refs, "cited_paper_id"),
        vec![Some("WOS:000444444400009".into())]
    );

    let abs = read_parquet_table(&env_out.join("paper_abstracts.parquet"));
    assert_eq!(
        str_col(&abs, "abstract"),
        vec![Some("Single collapsed paragraph.".into())]
    );

    // Also test multi-member gzipped JSONL mode (`parse_wos_json_files`)
    let jsonl_gz = dir.path().join("wos_records.jsonl.gz");
    write_multi_member_gz(
        &jsonl_gz,
        &[
            br#"{"UID":"WOS:0001","static_data":{"summary":{"pub_info":{"pubyear":2021}}}}"#,
            b"\n",
            br#"{"UID":"WOS:0002","static_data":{"summary":{"pub_info":{"pubyear":2022}}}}"#,
            b"\n",
        ],
    );
    let jsonl_out = dir.path().join("jsonl_out");
    let j_stats = parse_wos_json_files(&[&jsonl_gz], &jsonl_out, &cfg).unwrap();
    assert_eq!(j_stats.records_read, 2);
    let jp = read_parquet_table(&jsonl_out.join("papers/part-00000.parquet"));
    assert_eq!(
        str_col(&jp, "paper_id"),
        vec![Some("WOS:0001".into()), Some("WOS:0002".into())]
    );

    // Also test collapsed single-object `REC` envelope AND top-level JSON array `[...]`
    let single_rec_path = dir.path().join("wos_single_rec.json");
    fs::write(
        &single_rec_path,
        r#"{"REC":{"UID":"WOS:SINGLE","static_data":{"summary":{"pub_info":{"pubyear":2025}}}}}"#,
    )
    .unwrap();
    let single_out = dir.path().join("single_out");
    let s_stats = parse_wos_json_file(&single_rec_path, &single_out, &cfg).unwrap();
    assert_eq!(s_stats.records_read, 1);
    let sp = read_parquet_table(&single_out.join("papers.parquet"));
    assert_eq!(str_col(&sp, "paper_id"), vec![Some("WOS:SINGLE".into())]);

    let arr_path = dir.path().join("wos_array.json");
    fs::write(
        &arr_path,
        r#"[{"UID":"WOS:A1","static_data":{"summary":{"pub_info":{"pubyear":2020}}}},{"UID":"WOS:A2","static_data":{"summary":{"pub_info":{"pubyear":2021}}}}]"#,
    )
    .unwrap();
    let arr_out = dir.path().join("arr_out");
    let a_stats = parse_wos_json_file(&arr_path, &arr_out, &cfg).unwrap();
    assert_eq!(a_stats.records_read, 2);
    let ap = read_parquet_table(&arr_out.join("papers.parquet"));
    assert_eq!(
        str_col(&ap, "paper_id"),
        vec![Some("WOS:A1".into()), Some("WOS:A2".into())]
    );
}

#[test]
fn pubmed_date_fallback_ignores_received_and_uses_pubmed_status() {
    let dir = TestTempDir::new("pubmed-date-fallback");
    let xml_path = dir.path().join("fallback.xml");
    fs::write(
        &xml_path,
        r#"<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID Version="1">40000001</PMID>
      <Article>
        <Journal>
          <JournalIssue>
            <PubDate />
          </JournalIssue>
          <Title>No PubDate Journal</Title>
        </Journal>
        <ArticleTitle>Fallback Date Test</ArticleTitle>
        <AuthorList>
          <Author>
            <LastName>Lee</LastName>
            <Initials>K</Initials>
            <AffiliationInfo>
              <Affiliation>Dept of <i>Physics</i> &amp; Astronomy</Affiliation>
            </AffiliationInfo>
          </Author>
        </AuthorList>
      </Article>
    </MedlineCitation>
    <PubmedData>
      <History>
        <PubMedPubDate PubStatus="received">
          <Year>2018</Year><Month>01</Month><Day>02</Day>
        </PubMedPubDate>
        <PubMedPubDate PubStatus="pubmed">
          <Year>2023</Year><Month>07</Month><Day>19</Day>
        </PubMedPubDate>
      </History>
      <ReferenceList>
        <Reference>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1000/DOI-ONLY-REF</ArticleId>
          </ArticleIdList>
        </Reference>
      </ReferenceList>
    </PubmedData>
  </PubmedArticle>
</PubmedArticleSet>"#,
    )
    .unwrap();

    let cfg = ParseConfig::default();
    let stats = parse_pubmed_xml_file(&xml_path, dir.path(), &cfg).unwrap();
    assert_eq!(stats.records_read, 1);

    let papers = read_parquet_table(&dir.path().join("papers.parquet"));
    assert_eq!(i16_col(&papers, "year"), vec![Some(2023)]);
    assert_eq!(
        date32_col(&papers, "publication_date"),
        vec![parse_date_to_days_since_epoch("2023-07-19")]
    );

    let paa = read_parquet_table(&dir.path().join("paper_author_affiliation.parquet"));
    assert_eq!(str_col(&paa, "raw_author_name"), vec![Some("K Lee".into())]);
    assert_eq!(
        str_col(&paa, "raw_affiliation_string"),
        vec![Some("Dept of Physics & Astronomy".into())]
    );

    let refs = read_parquet_table(&dir.path().join("paper_refs.parquet"));
    assert_eq!(str_col(&refs, "cited_paper_id"), vec![None]);
    assert_eq!(
        str_col(&refs, "cited_doi"),
        vec![Some("10.1000/doi-only-ref".into())]
    );
}

#[test]
fn empty_inputs_write_valid_zero_row_canonical_parquet_files() {
    let dir = TestTempDir::new("empty-inputs");
    let cfg = ParseConfig::default();

    let empty_jsonl = dir.path().join("empty.jsonl");
    fs::write(&empty_jsonl, "\n   \n").unwrap();
    let oa_out = dir.path().join("oa");
    let oa_stats = parse_openalex_works_file(&empty_jsonl, &oa_out, &cfg).unwrap();
    assert_eq!(oa_stats, ParserStats::default());
    let oa_papers = read_parquet_table(&oa_out.join("papers.parquet"));
    assert_eq!(oa_papers.schema(), papers_schema());
    assert_eq!(oa_papers.num_rows(), 0);

    let s2_out = dir.path().join("s2");
    let s2_stats = parse_s2_citations_file(&empty_jsonl, &s2_out, &cfg).unwrap();
    assert_eq!(s2_stats, ParserStats::default());
    let s2_refs = read_parquet_table(&s2_out.join("paper_refs.parquet"));
    assert_eq!(s2_refs.schema(), paper_refs_schema());
    assert_eq!(s2_refs.num_rows(), 0);

    let empty_xml = dir.path().join("empty.xml");
    fs::write(&empty_xml, "<PubmedArticleSet></PubmedArticleSet>").unwrap();
    let pm_out = dir.path().join("pm");
    let pm_stats = parse_pubmed_xml_file(&empty_xml, &pm_out, &cfg).unwrap();
    assert_eq!(pm_stats, ParserStats::default());
    let del = read_parquet_table(&pm_out.join("deleted_pmids.parquet"));
    assert_eq!(del.schema(), deleted_pmids_schema());
    assert_eq!(del.num_rows(), 0);

    let empty_wos = dir.path().join("empty_wos.xml");
    fs::write(&empty_wos, "<records></records>").unwrap();
    let wos_out = dir.path().join("wos");
    let wos_stats = parse_wos_xml_files(&[&empty_wos], &wos_out, &cfg).unwrap();
    assert_eq!(wos_stats, ParserStats::default());
    let wos_papers = read_parquet_table(&wos_out.join("papers/part-00000.parquet"));
    assert_eq!(wos_papers.schema(), papers_schema());
    assert_eq!(wos_papers.num_rows(), 0);
}
