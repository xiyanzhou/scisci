"""End-to-end unit tests for all 6 equal-peer datasources and BibDatabase preprocessing."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from scisci.datasources import (
    WOS,
    BibDatabase,
    CustomDataset,
    OpenAlex,
    PubMed,
    SciSciNetV2,
    SemanticScholar,
    TableSpec,
)
from scisci.filters import doc_type, field, source, year
from scisci.schema import Cols, SchemaValidationError, TableName, validate_table


class TestSciSciNetV2(unittest.TestCase):
    """Tests for `SciSciNetV2` core tables, precomputed metrics, linkages, and quirks."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        pl.DataFrame(
            {
                "paperid": ["W1", "W2", "W3", "W4"],
                "doi": [
                    "https://doi.org/10.1038/Paper1",
                    "https://doi.org/10.1126/Paper2",
                    None,
                    "https://doi.org/10.1000/Paper4",
                ],
                "year": [2015, 2016, 2018, 2021],
                "date": ["2015-03-01", "2016-07-10", "2018-01-20", "2021-11-05"],
                "doctype": ["article", "article", "review", "article"],
                "cited_by_count": [100, 20, 5, 0],
                "is_retracted": [False, False, False, True],
                "reference_count": pl.Series([10, 12, 8, 4], dtype=pl.UInt32),
                "citation_count": pl.Series([90, 18, 4, 0], dtype=pl.UInt32),
                "C3": pl.Series([15, 5, 2, 0], dtype=pl.UInt32),
                "C5": pl.Series([30, 10, 4, 0], dtype=pl.UInt32),
                "C10": pl.Series([80, 18, 4, 0], dtype=pl.UInt32),
                "disruption": [0.42, -0.15, 0.05, None],
                "Atyp_Median_Z": [12.5, 4.2, -1.0, None],
                "Atyp_10pct_Z": [-2.3, 0.5, -4.1, None],
                "Atyp_Pairs": [20, 15, 10, 0],
                "WSB_mu": [1.2, 0.8, 0.5, None],
                "WSB_sigma": [0.7, 0.6, 0.5, None],
                "WSB_Cinf": [120.0, 25.0, 6.0, None],
                "SB_B": [15.0, 2.0, 0.0, None],
                "SB_T": [3, 1, 0, None],
                "team_size": pl.Series([2, 2, 1, 1], dtype=pl.UInt32),
                "institution_count": pl.Series([2, 1, 1, 1], dtype=pl.UInt32),
                "patent_count": pl.Series([1, 0, 0, 0], dtype=pl.UInt32),
                "newsfeed_count": pl.Series([2, 0, 0, 0], dtype=pl.UInt32),
                "nct_count": pl.Series([1, 0, 0, 0], dtype=pl.UInt32),
                "nih_count": pl.Series([1, 0, 0, 0], dtype=pl.UInt32),
                "nsf_count": pl.Series([0, 1, 0, 0], dtype=pl.UInt32),
            }
        ).write_parquet(self.root / "sciscinet_papers.parquet")

        pl.DataFrame(
            {
                "citing_paperid": ["W2", "W3", "W4", "W3"],
                "cited_paperid": ["W1", "W1", "W2", "W2"],
                "year": [2016, 2018, 2021, 2018],
                "ref_year": [2015, 2015, 2016, 2016],
                "year_diff": [1, 3, 5, 2],
            }
        ).write_parquet(self.root / "sciscinet_paperrefs.parquet")

        # Note live schema quirk: `institutionid` without underscore!
        pl.DataFrame(
            {
                "paperid": ["W1", "W1", "W2", "W2", "W3", "W4"],
                "author_position": ["first", "last", "first", "last", "first", "first"],
                "authorid": ["A1", "A2", "A1", "A3", "A4", "A5"],
                "institutionid": ["I1", "I2", "I1", "I1", "I2", None],
                "raw_affiliation_string": ["Inst 1", "Inst 2", "Inst 1", "Inst 1", "Inst 2", None],
            }
        ).write_parquet(self.root / "sciscinet_paper_author_affiliation.parquet")

        # Both `sciscinet_authors.parquet` (P(gf)) and `sciscinet_authors_bq.parquet` (P_gf).
        pl.DataFrame(
            {
                "authorid": ["A1", "A2"],
                "avg_c10": [50.0, 30.0],
                "avg_logc10": [3.9, 3.4],
                "productivity": pl.Series([10, 5], dtype=pl.UInt32),
                "h_index": pl.Series([8, 4], dtype=pl.UInt32),
                "display_name": ["Alice", "Bob"],
                "inference_sources": [2, 1],
                "inference_counts": [10, 5],
                "P(gf)": [0.95, 0.05],
            }
        ).write_parquet(self.root / "sciscinet_authors.parquet")

        pl.DataFrame(
            {
                "authorid": ["A1", "A2"],
                "avg_c10": [50.0, 30.0],
                "avg_logc10": [3.9, 3.4],
                "productivity": pl.Series([10, 5], dtype=pl.UInt32),
                "h_index": pl.Series([8, 4], dtype=pl.UInt32),
                "display_name": ["Alice", "Bob"],
                "inference_sources": [2, 1],
                "inference_counts": [10, 5],
                "P_gf": [0.95, 0.05],
            }
        ).write_parquet(self.root / "sciscinet_authors_bq.parquet")

        pl.DataFrame(
            {
                "authorid": ["A1"],
                "orcid": ["https://orcid.org/0000-0001-2345-6789"],
                "display_name": ["Alice"],
                "display_name_alternatives": ["A. Smith"],
                "works_count": [10],
                "cited_by_count": [500],
                "last_known_institution": ["https://openalex.org/I1"],
                "works_api_url": ["https://api.openalex.org/works?filter=author.id:A1"],
                "updated_date": ["2026-01-01"],
            }
        ).write_parquet(self.root / "sciscinet_author_details.parquet")

        pl.DataFrame(
            {"authorid": ["A1", "A2"], "display_name": ["Alice", "Bob"], "paperid": ["W1", "W1"]}
        ).write_parquet(self.root / "sciscinet_authors_paperid.parquet")

        # Note live schema quirk: `institution_id` WITH underscore!
        pl.DataFrame(
            {
                "institution_id": ["I1", "I2"],
                "display_name": ["MIT", "Stanford"],
                "ror": ["https://ror.org/042nb2s44", "https://ror.org/00f54p054"],
                "homepage_url": ["https://mit.edu", "https://stanford.edu"],
                "country_code": ["US", "US"],
                "type": ["education", "education"],
                "h_index": pl.Series([500, 480], dtype=pl.UInt32),
                "productivity": pl.Series([10000, 9000], dtype=pl.UInt32),
                "avg_c10": [25.0, 24.0],
                "avg_logc10": [3.2, 3.1],
            }
        ).write_parquet(self.root / "sciscinet_affiliations.parquet")

        pl.DataFrame(
            {
                "institution_id": ["I1"],
                "associated_institution_id": ["I2"],
                "relationship": ["related"],
            }
        ).write_parquet(self.root / "sciscinet_affl_assoc_affl.parquet")

        pl.DataFrame(
            {
                "id": ["https://openalex.org/C1", "https://openalex.org/C2"],
                "wikidata": ["Q1", "Q2"],
                "display_name": ["Physics", "Quantum Physics"],
                "level": [0, 1],
                "description": ["Physics", "Subfield"],
                "works_count": [1000, 200],
                "cited_by_count": [5000, 1000],
                "image_url": [None, None],
                "image_thumbnail_url": [None, None],
                "works_api_url": ["u1", "u2"],
                "updated_date": ["2026-01-01", "2026-01-01"],
                "fieldid": ["C1", "C2"],
            }
        ).write_parquet(self.root / "sciscinet_fields.parquet")

        pl.DataFrame(
            {
                "paperid": ["W1", "W1", "W2", "W3"],
                "fieldid": ["C1", "C2", "C1", "C1"],
                "score_openalex": [0.9, 0.8, 0.7, 0.85],
            }
        ).write_parquet(self.root / "sciscinet_paperfields.parquet")

        pl.DataFrame(
            {
                "sourceid": ["S1"],
                "display_name": ["Nature"],
                "issn": ["0028-0836"],
                "publisher": ["Springer Nature"],
                "homepage_url": ["https://nature.com"],
                "is_oa": [False],
            }
        ).write_parquet(self.root / "sciscinet_sources.parquet")

        pl.DataFrame(
            {
                "paperid": ["W1", "W2"],
                "sourceid": ["S1", "S1"],
                "landing_page_url": ["https://nature.com/1", "https://nature.com/2"],
                "pdf_url": [None, None],
                "is_oa": [False, True],
                "version": ["publishedVersion", "publishedVersion"],
                "license": [None, "cc-by"],
            }
        ).write_parquet(self.root / "sciscinet_papersources.parquet")

        # Exact GCS name has NO `sciscinet_` prefix!
        pl.DataFrame(
            {
                "id": ["https://openalex.org/F1"],
                "display_name": ["NIH"],
                "ids": [{"openalex": "https://openalex.org/F1", "ror": "https://ror.org/01cwqze88"}],
                "country_code": ["US"],
                "x_concepts": [["deprecated"]],
            }
        ).write_parquet(self.root / "funders.parquet")

        pl.DataFrame(
            {
                "paperid": ["W1", "W2"],
                "doi": ["https://doi.org/10.1038/Paper1", "https://doi.org/10.1126/Paper2"],
                "title": ["Paper One", "Paper Two"],
                "display_name": ["Paper One", "Paper Two"],
                "year": [2015, 2016],
                "date": ["2015-03-01", "2016-07-10"],
                "doctype": ["article", "article"],
                "cited_by_count": [100, 20],
                "is_retracted": [False, False],
                "is_paratext": [False, False],
                "cited_by_api_url": ["u1", "u2"],
                "abstract_inverted_index": ['{"Quantum": [0], "paper": [1]}', None],
                "language": ["en", "en"],
            }
        ).write_parquet(self.root / "sciscinet_paperdetails.parquet")

        pl.DataFrame(
            {
                "paperid": ["W1", "W2"],
                "title": ["Paper One", "Paper Two"],
                "abstract_inverted_index": ['{"Quantum": [0], "paper": [1]}', "{}"],
                "language": ["en", "en"],
            }
        ).write_parquet(self.root / "sciscinet_papertitleabstract.parquet")

        pl.DataFrame(
            {"paperid": ["W1"], "doi": ["https://doi.org/10.1038/Paper1"], "mag": [111], "pmid": [123456], "pmcid": [7890]}
        ).write_parquet(self.root / "sciscinet_papers_pmid_pmcid.parquet")

        # Precomputed tables (NO `sciscinet_` prefix!)
        for lvl in (0, 1):
            pl.DataFrame(
                {
                    "paperid": ["W1", "W2"],
                    "fieldid": [f"C{lvl + 1}", f"C{lvl + 1}"],
                    "year": [2015, 2016],
                    "citation_count": [90.0, 18.0],
                    "c0": [30.0, 18.0],
                    "normalized_citations": [3.0, 1.0],
                    "level": [lvl, lvl],
                }
            ).write_parquet(self.root / f"normalized_citations_level{lvl}.parquet")

            pl.DataFrame(
                {
                    "paperid": ["W1", "W2"],
                    "fieldid": [f"C{lvl + 1}", f"C{lvl + 1}"],
                    "year": [2015, 2016],
                    "citation_count": pl.Series([90, 18], dtype=pl.UInt32),
                    "Hit_1pct": pl.Series([1, 0], dtype=pl.Int32),
                    "Hit_5pct": pl.Series([1, 0], dtype=pl.Int32),
                    "Hit_10pct": pl.Series([1, 1], dtype=pl.Int32),
                }
            ).write_parquet(self.root / f"hit_papers_level{lvl}.parquet")

        # Linkages & metadata
        pl.DataFrame({"paperid": ["W1"], "award_id": ["R01GM001"]}).write_parquet(
            self.root / "sciscinet_link_nih.parquet"
        )
        pl.DataFrame(
            {
                "paperid": ["W1"],
                "doi": ["https://doi.org/10.1038/Paper1"],
                "type_crossref": ["journal-article"],
                "funder_display_name": ["NIH"],
                "award_id": ["R01GM001"],
                "funderid": ["F1"],
            }
        ).write_parquet(self.root / "sciscinet_nih_metadata.parquet")
        pl.DataFrame({"paperid": ["W2"], "award_id": ["NSF-123"]}).write_parquet(
            self.root / "sciscinet_link_nsf.parquet"
        )
        pl.DataFrame(
            {
                "paperid": ["W2"],
                "doi": ["https://doi.org/10.1126/Paper2"],
                "type_crossref": ["journal-article"],
                "funder_display_name": ["NSF"],
                "award_id": ["NSF-123"],
                "funderid": ["F2"],
            }
        ).write_parquet(self.root / "sciscinet_nsf_metadata.parquet")
        pl.DataFrame({"paperid": ["W1"], "patent": ["US-9999999"], "uspto": [1]}).write_parquet(
            self.root / "sciscinet_link_patents.parquet"
        )
        pl.DataFrame({"paperid": ["W1"], "nct_id": ["NCT00001"]}).write_parquet(
            self.root / "sciscinet_link_clinicaltrials.parquet"
        )
        pl.DataFrame(
            {
                "paperid": ["W1"],
                "nct_id": ["NCT00001"],
                "pmid": [123456],
                "pmcid": [7890],
                "doi": ["https://doi.org/10.1038/Paper1"],
                "reference_type": ["background"],
                "citation": ["Paper One"],
            }
        ).write_parquet(self.root / "sciscinet_clinicaltrials_metadata.parquet")
        pl.DataFrame({"paperid": ["W1"], "newsfeed_id": ["N1"]}).write_parquet(
            self.root / "sciscinet_link_newsfeed.parquet"
        )
        pl.DataFrame(
            {
                "paperid": ["W1"],
                "doi": ["https://doi.org/10.1038/Paper1"],
                "subj_id": ["SUB1"],
                "newsfeed_id": ["N1"],
                "timestamp": ["2015-04-01T00:00:00Z"],
            }
        ).write_parquet(self.root / "sciscinet_newsfeed_metadata.parquet")
        pl.DataFrame({"paperid": ["W1"], "tweet_id": [9876543210]}).write_parquet(
            self.root / "sciscinet_link_twitter.parquet"
        )
        pl.DataFrame(
            {
                "tweet_id": [9876543210],
                "occurred_time": ["2015-04-02T00:00:00Z"],
                "doi": ["https://doi.org/10.1038/Paper1"],
                "original_tweet_url": ["https://twitter.com/x/status/9876543210"],
            }
        ).write_parquet(self.root / "sciscinet_twitter_metadata.parquet")
        pl.DataFrame({"paperid": ["W1"], "laureate_id": [42], "type": [1]}).write_parquet(
            self.root / "sciscinet_link_nobellaureates.parquet"
        )

        # Optional embeddings directory
        emb = self.root / "embeddings"
        emb.mkdir()
        (emb / "sciscinet_emb_chunk_0000.jsonl").write_text('{"paperid":"W1","vec":[0.1]}\n')

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_core_tables_canonical_and_schema_validation(self) -> None:
        db = SciSciNetV2(self.root)
        self.assertIsInstance(db, BibDatabase)
        self.assertIsNotNone(db.embeddings_dir)
        self.assertEqual(len(db.embedding_files()), 1)

        # Validate every canonical table schema!
        for tname in (
            TableName.PAPERS,
            TableName.PAPER_REFS,
            TableName.PAPER_AUTHOR_AFFILIATION,
            TableName.AUTHORS,
            TableName.AFFILIATIONS,
            TableName.AFFILIATION_ASSOCIATIONS,
            TableName.FIELDS,
            TableName.PAPER_FIELDS,
            TableName.SOURCES,
            TableName.PAPER_SOURCES,
            TableName.FUNDERS,
            TableName.PAPER_DETAILS,
            TableName.PAPER_ABSTRACTS,
            TableName.PAPER_EXTERNAL_IDS,
            TableName.LINK_NIH,
            TableName.NIH_METADATA,
            TableName.LINK_NSF,
            TableName.NSF_METADATA,
            TableName.LINK_PATENTS,
            TableName.LINK_CLINICALTRIALS,
            TableName.CLINICALTRIALS_METADATA,
            TableName.LINK_NEWSFEED,
            TableName.NEWSFEED_METADATA,
            TableName.LINK_TWITTER,
            TableName.TWITTER_METADATA,
            TableName.LINK_NOBELLAUREATES,
        ):
            lf = db.table(tname)
            self.assertIsInstance(lf, pl.LazyFrame)
            validate_table(tname, lf)

        # Check DOI normalization & institutionid quirk & P(gf) normalization
        papers_df = db.papers.collect(engine="streaming")
        self.assertEqual(papers_df[Cols.DOI].to_list()[0], "10.1038/paper1")
        self.assertEqual(papers_df.schema[Cols.PUBLICATION_DATE], pl.Date)

        paa_df = db.paa.collect(engine="streaming")
        self.assertIn(Cols.AFFILIATION_ID, paa_df.columns)
        self.assertEqual(paa_df[Cols.AFFILIATION_ID].to_list()[:2], ["I1", "I2"])
        self.assertEqual(paa_df["author_position_label"].to_list()[:2], ["first", "last"])

        authors_df = db.authors.collect(engine="streaming")
        self.assertIn("p_gf", authors_df.columns)
        self.assertAlmostEqual(authors_df["p_gf"].to_list()[0], 0.95)

        # Verify `sciscinet_authors_bq.parquet` (`P_gf`) also normalizes to `p_gf`
        db_bq = SciSciNetV2(self.root, prefer_bq_authors=True)
        bq_df = db_bq.authors.collect(engine="streaming")
        self.assertIn("p_gf", bq_df.columns)
        self.assertAlmostEqual(bq_df["p_gf"].to_list()[0], 0.95)

        # Check `funders.parquet` drops deprecated `x_concepts` and extracts `ror`
        funders_df = db.funders.collect(engine="streaming")
        self.assertNotIn("x_concepts", funders_df.columns)
        self.assertEqual(funders_df[Cols.FUNDER_ID].to_list(), ["F1"])
        self.assertEqual(funders_df[Cols.ROR].to_list(), ["01cwqze88"])

        # Check lazy abstract reconstruction
        abs_df = db.paper_abstracts.collect(engine="streaming")
        self.assertEqual(abs_df[Cols.ABSTRACT].to_list(), ["Quantum paper", None])

        # Check author_details and authors_paperid
        ad_df = db.author_details.collect(engine="streaming")
        self.assertEqual(ad_df[Cols.ORCID].to_list(), ["0000-0001-2345-6789"])
        self.assertEqual(ad_df["last_known_institution_id"].to_list(), ["I1"])
        self.assertEqual(db.authors_paperid.collect(engine="streaming").height, 2)

    def test_precomputed_metrics_and_level_tables(self) -> None:
        db = SciSciNetV2(self.root)
        pm_df = db.precomputed_metrics().collect(engine="streaming")
        self.assertIn(Cols.C3, pm_df.columns)
        self.assertIn(Cols.DISRUPTION, pm_df.columns)
        self.assertIn(Cols.WSB_CINF, pm_df.columns)
        self.assertIn(Cols.SB_B, pm_df.columns)

        nc0 = db.normalized_citations(level=0)
        validate_table(TableName.NORMALIZED_CITATIONS, nc0)
        self.assertEqual(nc0.collect(engine="streaming")[Cols.FIELD_ID].to_list(), ["C1", "C1"])

        nc1 = db.normalized_citations(level=1)
        validate_table(TableName.NORMALIZED_CITATIONS, nc1)
        self.assertEqual(nc1.collect(engine="streaming")[Cols.FIELD_ID].to_list(), ["C2", "C2"])

        hp0 = db.hit_papers(level=0)
        validate_table(TableName.HIT_PAPERS, hp0)
        hp0_df = hp0.collect(engine="streaming")
        self.assertEqual(hp0_df[Cols.HIT_1PCT].to_list(), [True, False])
        self.assertEqual(hp0_df[Cols.HIT_10PCT].to_list(), [True, True])

        with self.assertRaises(ValueError):
            db.normalized_citations(level=2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            db.hit_papers(level=2)  # type: ignore[arg-type]

    def test_raw_mode_and_describe(self) -> None:
        raw_db = SciSciNetV2(self.root, canonical=False, filters=year(2015, 2016))
        raw_papers = raw_db.papers.collect(engine="streaming")
        self.assertIn("paperid", raw_papers.columns)
        self.assertIn("Atyp_Median_Z", raw_papers.columns)
        self.assertEqual(raw_papers["paperid"].to_list(), ["W1", "W2"])
        self.assertIn("P(gf)", raw_db.authors.collect_schema().names())
        self.assertIn("institutionid", raw_db.paa.collect_schema().names())

        desc = raw_db.describe()
        self.assertIn("papers", desc)
        self.assertGreater(desc["papers"]["total_bytes"], 0)
        self.assertEqual(desc["papers"]["n_files"], 1)

    def test_filter_propagation_to_linkages_and_bq_fallbacks(self) -> None:
        filtered = SciSciNetV2(self.root, filters=year(2015, 2015))
        self.assertEqual(filtered.link_nih.collect(engine="streaming").height, 1)
        self.assertEqual(filtered.link_nsf.collect(engine="streaming").height, 0)
        self.assertEqual(
            filtered.normalized_citations(level=0).collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["W1"],
        )
        self.assertEqual(
            filtered.hit_papers(level=1).collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["W1"],
        )
        self.assertEqual(
            filtered.precomputed_metrics().collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["W1"],
        )

        # Fallback directory with ONLY `sciscinet_authors_bq.parquet` & `sciscinet_funders.parquet`
        with tempfile.TemporaryDirectory() as alt_td:
            alt = Path(alt_td)
            pl.DataFrame(
                {"authorid": ["A9"], "display_name": ["Zoe"], "P_gf": [0.88]}
            ).write_parquet(alt / "sciscinet_authors_bq.parquet")
            pl.DataFrame({"id": ["https://openalex.org/F9"], "display_name": ["ERC"]}).write_parquet(
                alt / "sciscinet_funders.parquet"
            )
            alt_db = SciSciNetV2(alt)
            self.assertAlmostEqual(
                alt_db.authors.collect(engine="streaming")["p_gf"].to_list()[0], 0.88
            )
            self.assertEqual(
                alt_db.funders.collect(engine="streaming")[Cols.FUNDER_ID].to_list(), ["F9"]
            )


class TestOpenAlex(unittest.TestCase):
    """Tests for 2026 `OpenAlex` native Parquet snapshots, normalized mode, and topics."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        pq_root = self.root / "data" / "parquet"

        def write_part(entity: str, df: pl.DataFrame) -> None:
            part_dir = pq_root / entity / "updated_date=2026-10-14"
            part_dir.mkdir(parents=True, exist_ok=True)
            df.write_parquet(part_dir / "part_000.parquet")

        write_part(
            "works",
            pl.DataFrame(
                {
                    "id": [
                        "https://openalex.org/W10",
                        "https://openalex.org/W20",
                        "https://openalex.org/W99",
                    ],
                    "publication_year": pl.Series([2020, 2022, 2023], dtype=pl.Int32),
                    "publication_date": ["2020-05-10", "2022-08-15", "2023-01-01"],
                    "type": ["article", "review", "article"],
                    "language": ["en", "en", "fr"],
                    "title": ["Deep Graph Learning", "Science Dynamics", "Deleted Work"],
                    "doi": [
                        "https://doi.org/10.1000/OA10",
                        "https://doi.org/10.1000/OA20",
                        None,
                    ],
                    "is_retracted": [False, False, False],
                    "open_access": [
                        {"is_oa": True, "oa_status": "gold"},
                        {"is_oa": False, "oa_status": "closed"},
                        {"is_oa": False, "oa_status": "closed"},
                    ],
                    "cited_by_count": pl.Series([50, 12, 0], dtype=pl.Int32),
                    "referenced_works_count": pl.Series([1, 1, 0], dtype=pl.Int32),
                    "referenced_works": [
                        ["https://openalex.org/W1"],
                        ["https://openalex.org/W10"],
                        [],
                    ],
                    "authors_count": pl.Series([2, 1, 1], dtype=pl.Int32),
                    "authorships": [
                        [
                            {
                                "author": {"id": "https://openalex.org/A1"},
                                "author_position": "first",
                                "is_corresponding": True,
                                "raw_author_name": "Ada Lovelace",
                                "raw_affiliation_strings": ["Univ A", "Lab B"],
                                "institutions": [
                                    {"id": "https://openalex.org/I1"},
                                    {"id": "https://openalex.org/I2"},
                                ],
                            },
                            {
                                "author": {"id": "https://openalex.org/A2"},
                                "author_position": "last",
                                "is_corresponding": False,
                                "raw_author_name": "Alan Turing",
                                "raw_affiliation_strings": [],
                                "institutions": [],
                            },
                        ],
                        [
                            {
                                "author": {"id": "https://openalex.org/A2"},
                                "author_position": "first",
                                "is_corresponding": True,
                                "raw_author_name": "Alan Turing",
                                "raw_affiliation_strings": ["Univ B"],
                                "institutions": [{"id": "https://openalex.org/I2"}],
                            }
                        ],
                        [],
                    ],
                    "primary_topic": [
                        {"id": "https://openalex.org/T100"},
                        {"id": "https://openalex.org/T200"},
                        None,
                    ],
                    "topics": [
                        [
                            {
                                "id": "https://openalex.org/T100",
                                "display_name": "Graph Neural Networks",
                                "score": 0.99,
                                "subfield": {"id": "https://openalex.org/subfields/1702"},
                                "field": {"id": "https://openalex.org/fields/17"},
                                "domain": {"id": "https://openalex.org/domains/3"},
                            }
                        ],
                        [
                            {
                                "id": "https://openalex.org/T200",
                                "display_name": "Scientometrics",
                                "score": 0.95,
                                "subfield": {"id": "https://openalex.org/subfields/1802"},
                                "field": {"id": "https://openalex.org/fields/18"},
                                "domain": {"id": "https://openalex.org/domains/2"},
                            }
                        ],
                        [],
                    ],
                    "primary_location": [
                        {"source": {"id": "https://openalex.org/S1"}, "is_oa": True},
                        {"source": {"id": "https://openalex.org/S2"}, "is_oa": False},
                        {"source": {"id": None}, "is_oa": False},
                    ],
                    "locations": [
                        [{"source": {"id": "https://openalex.org/S1"}, "is_oa": True}],
                        [{"source": {"id": "https://openalex.org/S2"}, "is_oa": False}],
                        [],
                    ],
                    "biblio": [
                        {"volume": "12", "issue": "3", "first_page": "10", "last_page": "25"},
                        {"volume": "5", "issue": "1", "first_page": "1", "last_page": "15"},
                        {"volume": None, "issue": None, "first_page": None, "last_page": None},
                    ],
                    "abstract_inverted_index": [
                        '{"Graphs": [0], "learn": [1], "fast": [2]}',
                        '{"Science": [0], "grows": [1]}',
                        None,
                    ],
                    "ids": [
                        {"pmid": "https://pubmed.ncbi.nlm.nih.gov/111222/", "pmcid": "PMC1", "mag": "999"},
                        {"pmid": None, "pmcid": None, "mag": None},
                        {"pmid": None, "pmcid": None, "mag": None},
                    ],
                    "awards": [
                        [
                            {
                                "id": "https://openalex.org/G1",
                                "funder_award_id": "NSF-999",
                                "funder_id": "https://openalex.org/F1",
                                "funder_display_name": "NSF",
                            }
                        ],
                        [],
                        [],
                    ],
                }
            ),
        )

        # Tombstone file for W99
        (pq_root / "works" / "deleted_ids.csv").write_text(
            "id\nhttps://openalex.org/W99\n", encoding="utf-8"
        )

        write_part(
            "authors",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/A1", "https://openalex.org/A2"],
                    "display_name": ["Ada Lovelace", "Alan Turing"],
                    "orcid": ["https://orcid.org/0000-0001-0000-0001", None],
                    "works_count": pl.Series([20, 40], dtype=pl.Int32),
                    "cited_by_count": pl.Series([200, 900], dtype=pl.Int32),
                    "summary_stats": [{"h_index": 10}, {"h_index": 25}],
                    "last_known_institutions": [
                        [{"id": "https://openalex.org/I1"}],
                        [{"id": "https://openalex.org/I2"}],
                    ],
                }
            ),
        )
        write_part(
            "sources",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/S1"],
                    "display_name": ["Nature MI"],
                    "type": ["journal"],
                    "issn_l": ["2522-5839"],
                    "issn": [["2522-5839"]],
                    "host_organization_name": ["Springer Nature"],
                    "country_code": ["GB"],
                    "is_oa": [True],
                }
            ),
        )
        write_part(
            "institutions",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/I1", "https://openalex.org/I2"],
                    "display_name": ["Inst A", "Inst B"],
                    "type": ["education", "facility"],
                    "ror": ["https://ror.org/01", "https://ror.org/02"],
                    "country_code": ["US", "GB"],
                    "works_count": [100, 200],
                    "cited_by_count": [1000, 2000],
                    "geo": [
                        {"latitude": 42.36, "longitude": -71.09},
                        {"latitude": 51.50, "longitude": -0.12},
                    ],
                    "associated_institutions": [
                        [{"id": "https://openalex.org/I2", "relationship": "related"}],
                        [],
                    ],
                }
            ),
        )
        write_part(
            "domains",
            pl.DataFrame({"id": ["https://openalex.org/domains/3"], "display_name": ["Physical Sciences"]}),
        )
        write_part(
            "fields",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/fields/17"],
                    "display_name": ["Computer Science"],
                    "domain": [{"id": "https://openalex.org/domains/3", "display_name": "Physical Sciences"}],
                }
            ),
        )
        write_part(
            "subfields",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/subfields/1702"],
                    "display_name": ["Artificial Intelligence"],
                    "field": [{"id": "https://openalex.org/fields/17"}],
                    "domain": [{"id": "https://openalex.org/domains/3", "display_name": "Physical Sciences"}],
                }
            ),
        )
        write_part(
            "topics",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/T100"],
                    "display_name": ["Graph Neural Networks"],
                    "subfield": [{"id": "https://openalex.org/subfields/1702", "display_name": "Artificial Intelligence"}],
                    "domain": [{"id": "https://openalex.org/domains/3", "display_name": "Physical Sciences"}],
                }
            ),
        )
        write_part(
            "funders",
            pl.DataFrame(
                {
                    "id": ["https://openalex.org/F1"],
                    "display_name": ["NSF"],
                    "country_code": ["US"],
                    "ids": [{"ror": "https://ror.org/021nxhr62"}],
                    "awards_count": [500],
                }
            ),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_native_parquet_flattening_and_deleted_ids(self) -> None:
        db = OpenAlex(self.root)
        self.assertEqual(db.layout_mode, "native_parquet")

        for tname in (
            TableName.PAPERS,
            TableName.PAPER_REFS,
            TableName.PAPER_AUTHOR_AFFILIATION,
            TableName.PAPER_FIELDS,
            TableName.PAPER_SOURCES,
            TableName.PAPER_DETAILS,
            TableName.PAPER_ABSTRACTS,
            TableName.PAPER_EXTERNAL_IDS,
            TableName.AUTHORS,
            TableName.SOURCES,
            TableName.AFFILIATIONS,
            TableName.AFFILIATION_ASSOCIATIONS,
            TableName.FIELDS,
            TableName.FUNDERS,
        ):
            validate_table(tname, db.table(tname))

        # Deleted W99 must be filtered out automatically.
        papers_df = db.papers.collect(engine="streaming")
        self.assertEqual(papers_df[Cols.PAPER_ID].to_list(), ["W10", "W20"])
        self.assertEqual(papers_df[Cols.DOI].to_list(), ["10.1000/oa10", "10.1000/oa20"])

        # Authorship flattening preserves author with empty institutions (`A2` on `W10`)!
        paa_df = db.paa.collect(engine="streaming")
        w10_paa = paa_df.filter(pl.col(Cols.PAPER_ID) == "W10").sort([Cols.AUTHOR_POSITION, Cols.AFFILIATION_ID])
        self.assertEqual(w10_paa[Cols.AUTHOR_ID].to_list(), ["A1", "A1", "A2"])
        self.assertEqual(w10_paa[Cols.AUTHOR_POSITION].to_list(), [1, 1, 2])
        self.assertEqual(w10_paa[Cols.AFFILIATION_ID].to_list(), ["I1", "I2", None])

        # Modern 4-level topics taxonomy
        fields_df = db.fields.collect(engine="streaming").sort(Cols.FIELD_LEVEL)
        self.assertEqual(
            fields_df[Cols.FIELD_ID].to_list(),
            ["domains/3", "fields/17", "subfields/1702", "T100"],
        )
        self.assertEqual(fields_df[Cols.FIELD_LEVEL].to_list(), [0, 1, 2, 3])

        pf_df = db.paper_fields.collect(engine="streaming")
        self.assertEqual(pf_df[Cols.FIELD_ID].to_list(), ["T100", "T200"])
        self.assertEqual(pf_df[Cols.IS_PRIMARY].to_list(), [True, True])
        self.assertEqual(pf_df[Cols.DOMAIN_ID].to_list(), ["domains/3", "domains/2"])

        # Reconstructed abstracts, external IDs, and grants
        self.assertEqual(
            db.paper_abstracts.collect(engine="streaming")[Cols.ABSTRACT].to_list(),
            ["Graphs learn fast", "Science grows"],
        )
        ext_df = db.paper_external_ids.collect(engine="streaming")
        self.assertEqual(ext_df[Cols.PMID].to_list(), ["111222", None])
        grants_df = db.paper_grants.collect(engine="streaming")
        self.assertEqual(grants_df[Cols.GRANT_ID].to_list(), ["NSF-999"])

    def test_normalized_mode_and_ingest_hook(self) -> None:
        with tempfile.TemporaryDirectory() as out_td:
            db = OpenAlex(self.root)
            db.materialize(out_td, tables=["papers", "paper_refs", "paper_author_affiliation"])
            norm_db = OpenAlex(out_td)
            self.assertEqual(norm_db.layout_mode, "normalized")
            self.assertEqual(norm_db.papers.collect(engine="streaming").height, 2)

        with self.assertRaises(NotImplementedError):
            OpenAlex.ingest_jsonl(self.root, self.root / "out")

    def test_arrow_map_ids_in_2026_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as map_td:
            part = Path(map_td) / "data" / "parquet" / "works" / "updated_date=2026-10-14"
            part.mkdir(parents=True)
            tbl = pa.table(
                {
                    "id": ["https://openalex.org/W1", "https://openalex.org/W2"],
                    "publication_year": pa.array([2024, 2025], type=pa.int32()),
                    "doi": ["https://doi.org/10.1000/M1", None],
                    "ids": pa.array(
                        [
                            [("pmid", "https://pubmed.ncbi.nlm.nih.gov/555666/"), ("mag", "777")],
                            [],
                        ],
                        type=pa.map_(pa.string(), pa.string()),
                    ),
                }
            )
            pq.write_table(tbl, part / "part_000.parquet")
            db = OpenAlex(map_td)
            ext = db.paper_external_ids.collect(engine="streaming").sort(Cols.PAPER_ID)
            self.assertEqual(ext[Cols.PMID].to_list(), ["555666", None])
            self.assertEqual(ext["mag_id"].to_list(), ["777", None])


class TestSemanticScholar(unittest.TestCase):
    """Tests for `SemanticScholar` S2AG Parquet and JSONL.gz lazy loading."""

    def test_parquet_and_jsonl_gz_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            papers_dir = root / "papers"
            papers_dir.mkdir()
            with gzip.open(papers_dir / "part_000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "corpusid": 1001,
                            "title": "Transformers",
                            "year": 2017,
                            "publicationdate": "2017-06-12",
                            "publicationvenueid": "v-neurips",
                            "venue": "NeurIPS",
                            "referencecount": 40,
                            "citationcount": 50000,
                            "influentialcitationcount": 5000,
                            "isopenaccess": True,
                            "publicationtypes": ["Conference"],
                            "journal": {"name": "NeurIPS", "volume": "30", "pages": "5998-6008"},
                            "externalids": {
                                "DOI": "10.5555/NeurIPS.2017",
                                "ArXiv": "1706.03762",
                                "PubMed": None,
                            },
                            "authors": [
                                {"authorId": "501", "name": "Ashish Vaswani"},
                                {"authorId": "502", "name": "Noam Shazeer"},
                            ],
                            "s2fieldsofstudy": [
                                {"category": "Computer Science", "source": "s2-fos-model"}
                            ],
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "corpusid": 1002,
                            "title": "Follow-up Paper",
                            "year": 2020,
                            "publicationdate": "2020-01-15",
                            "publicationvenueid": "v-neurips",
                            "venue": "NeurIPS",
                            "referencecount": 10,
                            "citationcount": 100,
                            "influentialcitationcount": 10,
                            "isopenaccess": False,
                            "publicationtypes": ["JournalArticle"],
                            "journal": {"name": "NeurIPS", "volume": "33", "pages": "10-20"},
                            "externalids": {"DOI": "10.1000/FOLLOWUP", "ArXiv": None, "PubMed": "999"},
                            "authors": [{"authorId": "503", "name": "Jane Researcher"}],
                            "s2fieldsofstudy": [
                                {"category": "Computer Science", "source": "external"}
                            ],
                        }
                    )
                    + "\n"
                )

            pl.DataFrame(
                {
                    "citationid": [1],
                    "citingcorpusid": [1002],
                    "citedcorpusid": [1001],
                    "isinfluential": [True],
                    "contexts": [["Building on Transformers..."]],
                    "intents": [["Methodology"]],
                }
            ).write_parquet(root / "citations.parquet")

            pl.DataFrame(
                {
                    "authorid": ["501", "502", "503"],
                    "name": ["Ashish Vaswani", "Noam Shazeer", "Jane Researcher"],
                    "externalids": [{"ORCID": ["0000-0001-1111-1111"]}, {"ORCID": None}, {"ORCID": None}],
                    "papercount": [30, 50, 12],
                    "citationcount": [100000, 120000, 500],
                    "hindex": [25, 35, 8],
                }
            ).write_parquet(root / "authors.parquet")

            pl.DataFrame(
                {"corpusid": [1001, 1002], "abstract": ["Attention is all you need.", "We extend it."]}
            ).write_parquet(root / "abstracts.parquet")

            pl.DataFrame(
                {
                    "id": ["v-neurips"],
                    "name": ["NeurIPS"],
                    "type": ["conference"],
                    "issn": ["1049-5258"],
                    "url": ["https://neurips.cc"],
                }
            ).write_parquet(root / "publication-venues.parquet")

            db = SemanticScholar(root, include_contexts=False)
            for tname in (
                TableName.PAPERS,
                TableName.PAPER_REFS,
                TableName.PAPER_AUTHOR_AFFILIATION,
                TableName.AUTHORS,
                TableName.SOURCES,
                TableName.FIELDS,
                TableName.PAPER_FIELDS,
                TableName.PAPER_SOURCES,
                TableName.PAPER_DETAILS,
                TableName.PAPER_ABSTRACTS,
                TableName.PAPER_EXTERNAL_IDS,
            ):
                validate_table(tname, db.table(tname))

            papers_df = db.papers.collect(engine="streaming")
            self.assertEqual(papers_df[Cols.PAPER_ID].to_list(), ["1001", "1002"])
            self.assertEqual(papers_df[Cols.DOI].to_list(), ["10.5555/neurips.2017", "10.1000/followup"])
            self.assertEqual(papers_df[Cols.TEAM_SIZE].to_list(), [2, 1])

            # Contexts excluded by default
            refs_df = db.paper_refs.collect(engine="streaming")
            self.assertNotIn("contexts", refs_df.columns)
            self.assertEqual(refs_df[Cols.CITING_PAPER_ID].to_list(), ["1002"])
            self.assertEqual(refs_df[Cols.CITED_PAPER_ID].to_list(), ["1001"])

            # Contexts included on demand
            db_ctx = SemanticScholar(root, include_contexts=True)
            self.assertIn("contexts", db_ctx.paper_refs.collect_schema().names())

            with self.assertRaises(NotImplementedError):
                SemanticScholar.ingest_jsonl(root, root / "out")


class TestPubMed(unittest.TestCase):
    """Tests for `PubMed` Parquet tables, tombstones, NIH OCC, and iCite lazy loading."""

    def test_pubmed_parquet_occ_icite_and_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pl.DataFrame(
                {
                    "pmid": [100, 200, 300],
                    "year": [2018, 2020, 2019],
                    "date": ["2018-04-01", "2020-09-12", "2019-01-01"],
                    "title": ["Clinical Study", "Follow-up Trial", "Deleted Record"],
                    "doi": ["https://doi.org/10.1056/NEJM1", "10.1056/NEJM2", None],
                    "doctype": ["Journal Article", "Clinical Trial", "Journal Article"],
                    "team_size": [2, 1, 1],
                }
            ).write_parquet(root / "papers.parquet")

            # XML tombstone deleting PMID 300
            pl.DataFrame({"pmid": [300]}).write_parquet(root / "deleted_pmids.parquet")

            # Sparse XML references
            pl.DataFrame({"citing_pmid": [200], "cited_pmid": [100]}).write_parquet(
                root / "paper_refs.parquet"
            )

            # Native NIH OCC CSV augmenting references
            (root / "open_citation_collection.csv").write_text(
                "citing,cited\n200,100\n200,50\n", encoding="utf-8"
            )

            # Native NIH iCite metadata CSV
            (root / "icite_metadata.csv").write_text(
                "pmid,doi,year,citation_count,relative_citation_ratio,nih_percentile,apt,is_clinical\n"
                "100,10.1056/NEJM1,2018,45,2.5,85.0,0.75,true\n"
                "200,10.1056/NEJM2,2020,10,1.2,60.0,0.50,false\n",
                encoding="utf-8",
            )

            pl.DataFrame(
                {
                    "pmid": [100, 100, 200],
                    "author_sequence": [1, 2, 1],
                    "raw_author_name": ["Smith J", "Doe A", "Lee W"],
                }
            ).write_parquet(root / "paper_author_affiliation.parquet")

            pl.DataFrame({"field_id": ["D001"], "display_name": ["Cardiology"]}).write_parquet(
                root / "fields.parquet"
            )
            pl.DataFrame({"pmid": [100, 200], "field_id": ["D001", "D001"]}).write_parquet(
                root / "paper_fields.parquet"
            )
            pl.DataFrame({"pmid": [100], "title": ["Clinical Study"], "abstract": ["Results..."]}).write_parquet(
                root / "paper_abstracts.parquet"
            )

            db = PubMed(root, occ_mode="augment")
            for tname in (
                TableName.PAPERS,
                TableName.PAPER_REFS,
                TableName.PAPER_AUTHOR_AFFILIATION,
                TableName.FIELDS,
                TableName.PAPER_FIELDS,
                TableName.PAPER_ABSTRACTS,
            ):
                validate_table(tname, db.table(tname))

            # Tombstoned PMID 300 excluded automatically!
            papers_df = db.papers.collect(engine="streaming")
            self.assertEqual(papers_df[Cols.PAPER_ID].to_list(), ["100", "200"])
            self.assertEqual(papers_df[Cols.DOI].to_list(), ["10.1056/nejm1", "10.1056/nejm2"])

            # Augmented deduplicated XML + OCC references
            refs_df = db.paper_refs.collect(engine="streaming").sort(Cols.CITED_PAPER_ID)
            self.assertEqual(refs_df[Cols.CITED_PAPER_ID].to_list(), ["100", "50"])

            # Separate mode keeps XML-only on paper_refs while exposing occ_references
            db_sep = PubMed(root, occ_mode="separate")
            self.assertEqual(db_sep.paper_refs.collect(engine="streaming").height, 1)
            self.assertEqual(db_sep.occ_references.collect(engine="streaming").height, 2)

            # Lazy iCite join
            joined = db.papers_with_icite().collect(engine="streaming").sort(Cols.PAPER_ID)
            self.assertEqual(joined["rcr"].to_list(), [2.5, 1.2])
            self.assertEqual(joined["is_clinical"].to_list(), [True, False])

            with self.assertRaises(NotImplementedError):
                PubMed.ingest_xml(root, root / "out")

    def test_pubmed_occ_parquet_and_icite_only_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pl.DataFrame({"citing_pmid": [20, 30], "cited_pmid": [10, 20]}).write_parquet(
                root / "open_citation_collection.parquet"
            )
            pl.DataFrame(
                {"pmid": [10, 20, 30], "year": [2019, 2020, 2021], "citation_count": [5, 2, 0]}
            ).write_parquet(root / "icite_metadata.parquet")

            db = PubMed(root)
            self.assertEqual(db.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(), ["10", "20", "30"])
            self.assertEqual(db.paper_refs.collect(engine="streaming").height, 2)


class TestWOS(unittest.TestCase):
    """Tests for `WOS` Clarivate Tab-Delimited TSV (`C1`/`CR` parsing) and Parquet mode."""

    def test_tab_delimited_export_c1_cr_and_bom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tsv_path = Path(td) / "savedrecs.txt"
            header = "\ufeffPT\tUT\tTI\tSO\tPY\tDI\tDT\tVL\tIS\tBP\tEP\tAF\tC1\tCR\tWC\tSC\tTC\tNR\tAB\tFU\n"
            row1 = (
                "J\tWOS:0001\tFoundations of Science\tNATURE\t2015\t10.1038/WOS1\tArticle\t520\t1\t10\t20\t"
                "Smith, Jane; Doe, John\t"
                "[Smith, Jane; Doe, John] MIT, Dept Phys, Cambridge, USA; [Smith, Jane] Harvard Univ, Boston, USA\t"
                "Old Author, 2000, SCIENCE, V290, P1, DOI 10.1126/OLD2000\t"
                "Physics, Multidisciplinary; Computer Science\tPhysics\t120\t1\tFoundational abstract.\t"
                "NSF [12345]; NIH [R01-99]\n"
            )
            row2 = (
                "J\tWOS:0002\tExtensions of Science\tSCIENCE\t2018\t10.1126/WOS2\tReview\t360\t2\t50\t65\t"
                "Lee, Wei; Smith, Jane\t"
                "[Lee, Wei] Stanford Univ, Dept Stat, Stanford, USA\t"
                "Smith J, 2015, NATURE, V520, P10, DOI 10.1038/WOS1; External Ref, 2010, J STAT, V5, P1, DOI [10.1000/EXT1, 10.1000/EXT2]\t"
                "Statistics & Probability\tMathematics\t30\t2\tExtension abstract.\t\n"
            )
            tsv_path.write_text(header + row1 + row2, encoding="utf-8")

            db = WOS(tsv_path)
            self.assertEqual(db.layout_mode, "tsv")
            for tname in (
                TableName.PAPERS,
                TableName.PAPER_REFS,
                TableName.PAPER_AUTHOR_AFFILIATION,
                TableName.AUTHORS,
                TableName.AFFILIATIONS,
                TableName.SOURCES,
                TableName.PAPER_SOURCES,
                TableName.FIELDS,
                TableName.PAPER_FIELDS,
                TableName.PAPER_DETAILS,
                TableName.PAPER_ABSTRACTS,
                TableName.PAPER_EXTERNAL_IDS,
            ):
                validate_table(tname, db.table(tname))

            # WOS: prefix preserved consistently!
            papers_df = db.papers.collect(engine="streaming").sort(Cols.PAPER_ID)
            self.assertEqual(papers_df[Cols.PAPER_ID].to_list(), ["WOS:0001", "WOS:0002"])
            self.assertEqual(papers_df[Cols.DOI].to_list(), ["10.1038/wos1", "10.1126/wos2"])
            self.assertEqual(papers_df[Cols.TEAM_SIZE].to_list(), [2, 2])

            # C1 bracket parsing: shared bracket + dual affiliation + author missing from C1!
            paa_df = db.paa.collect(engine="streaming").sort(
                [Cols.PAPER_ID, Cols.AUTHOR_POSITION, Cols.AFFILIATION_ID]
            )
            w1_rows = paa_df.filter(pl.col(Cols.PAPER_ID) == "WOS:0001")
            self.assertEqual(w1_rows[Cols.AUTHOR_ID].to_list(), ["Smith, Jane", "Smith, Jane", "Doe, John"])
            self.assertEqual(w1_rows[Cols.AFFILIATION_ID].to_list(), ["Harvard Univ", "MIT", "MIT"])

            w2_rows = paa_df.filter(pl.col(Cols.PAPER_ID) == "WOS:0002")
            self.assertEqual(w2_rows[Cols.AUTHOR_ID].to_list(), ["Lee, Wei", "Smith, Jane"])
            self.assertEqual(w2_rows[Cols.AFFILIATION_ID].to_list(), ["Stanford Univ", None])

            # CR parsing: DOI resolved to in-corpus WOS:0001 AND external DOI extracted!
            refs_df = db.paper_refs.collect(engine="streaming").sort(
                [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID]
            )
            w2_cited = refs_df.filter(pl.col(Cols.CITING_PAPER_ID) == "WOS:0002")[
                Cols.CITED_PAPER_ID
            ].to_list()
            self.assertEqual(w2_cited, ["10.1000/ext1", "WOS:0001"])

            # Funding grants parsed
            grants_df = db.paper_grants.collect(engine="streaming")
            self.assertEqual(grants_df[Cols.GRANT_ID].to_list(), ["12345", "R01-99"])

            # Materialize to Parquet and re-open in Parquet mode
            pq_dir = Path(td) / "wos_pq"
            db.materialize(pq_dir, tables=["papers", "paper_refs"])
            pq_db = WOS(pq_dir)
            self.assertEqual(pq_db.layout_mode, "parquet")
            self.assertEqual(pq_db.papers.collect(engine="streaming").height, 2)

            with self.assertRaises(NotImplementedError):
                WOS.ingest_xml(td, pq_dir)
            with self.assertRaises(NotImplementedError):
                WOS.ingest_json(td, pq_dir)

    def test_wos_multifile_tsv_dir_and_non_doi_cr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "part1.tsv").write_text(
                "UT\tPY\tAF\tCR\nWOS:A\t2019\tAlpha, A.\tLegacy Ref, 1995, J BIO, V10, P1\n",
                encoding="utf-8",
            )
            (root / "part2.tsv").write_text(
                "UT\tPY\tAF\tCR\nWOS:B\t2021\tBeta, B.\tAnother Ref, 2001, J CHEM, V2, P5\n",
                encoding="utf-8",
            )
            db = WOS(root, filters=year(2020, 2025))
            self.assertEqual(db.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(), ["WOS:B"])
            refs = WOS(root).paper_refs.collect(engine="streaming").sort(Cols.CITING_PAPER_ID)
            self.assertEqual(refs[Cols.CITED_YEAR].to_list(), [1995, 2001])
            self.assertEqual(
                refs[Cols.CITED_PAPER_ID].to_list()[0],
                "Legacy Ref, 1995, J BIO, V10, P1",
            )


class TestCustomDataset(unittest.TestCase):
    """Tests for `CustomDataset` + `TableSpec` across all supported input formats."""

    def test_all_source_formats_mapping_validation_and_materialize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. CSV papers (Scopus-like columns)
            csv_path = root / "scopus_papers.csv"
            csv_path.write_text(
                "EID,Year,DOI,DocType\n"
                "S1,2018,https://doi.org/10.1016/SCOPUS1,Article\n"
                "S2,2020,10.1016/SCOPUS2,Review\n"
                "S3,2022,DOI: 10.1016/SCOPUS3,Article\n",
                encoding="utf-8",
            )
            # 2. TSV references
            tsv_path = root / "refs.tsv"
            tsv_path.write_text("src\tdst\nS2\tS1\nS3\tS2\n", encoding="utf-8")
            # 3. Arrow IPC / Feather authors
            ipc_path = root / "authors.ipc"
            pl.DataFrame({"aid": ["AU1", "AU2"], "full_name": ["Alice", "Bob"]}).write_ipc(ipc_path)
            # 4. NDJSON paper_fields
            ndjson_path = root / "pf.ndjson"
            ndjson_path.write_text(
                '{"eid":"S1","cat":"CS"}\n{"eid":"S2","cat":"CS"}\n{"eid":"S3","cat":"BIO"}\n',
                encoding="utf-8",
            )
            # 5. PyArrow Table for paa
            paa_arrow = pa.table(
                {"eid": ["S1", "S2", "S3"], "aid": ["AU1", "AU2", "AU1"]}
            )
            # 6. PyArrow Dataset for sources
            src_pq = root / "src.parquet"
            pl.DataFrame({"sid": ["J1"], "jname": ["Journal A"]}).write_parquet(src_pq)
            src_ds = pa_ds.dataset(src_pq)
            # 7. Polars LazyFrame custom extra table
            extra_lf = pl.LazyFrame({"eid": ["S1"], "score": [42.0]})

            db = CustomDataset(
                {
                    "publications": TableSpec(
                        source=csv_path,
                        columns={
                            Cols.PAPER_ID: "EID",
                            Cols.YEAR: "Year",
                            Cols.DOI: "DOI",
                            Cols.DOC_TYPE: "DocType",
                        },
                        dtypes={Cols.YEAR: pl.Int16},
                        defaults={Cols.IS_RETRACTED: False},
                    ),
                    "references": TableSpec(
                        source=tsv_path,
                        columns={Cols.CITING_PAPER_ID: "src", Cols.CITED_PAPER_ID: "dst"},
                    ),
                    TableName.AUTHORS: TableSpec.from_source_mapping(
                        ipc_path, {"aid": Cols.AUTHOR_ID, "full_name": Cols.AUTHOR_NAME}
                    ),
                    "paper_fields": TableSpec(
                        source=ndjson_path,
                        columns={Cols.PAPER_ID: "eid", Cols.FIELD_ID: "cat"},
                    ),
                    "paa": TableSpec(
                        source=paa_arrow,
                        columns={Cols.PAPER_ID: "eid", Cols.AUTHOR_ID: "aid"},
                    ),
                    "journals": TableSpec(
                        source=src_ds,
                        columns={Cols.SOURCE_ID: "sid", Cols.SOURCE_NAME: "jname"},
                    ),
                    "custom_scores": TableSpec(
                        source=extra_lf,
                        columns={Cols.PAPER_ID: "eid"},
                    ),
                },
                validate=True,
                strict_types=False,
            )

            self.assertIn("papers", db.available_tables())
            self.assertIn("custom_scores", db.available_tables())
            validate_table(TableName.PAPERS, db.papers)
            validate_table(TableName.PAPER_REFS, db.paper_refs)

            papers_df = db.papers.collect(engine="streaming")
            self.assertEqual(
                papers_df[Cols.DOI].to_list(),
                ["10.1016/scopus1", "10.1016/scopus2", "10.1016/scopus3"],
            )
            self.assertEqual(papers_df[Cols.IS_RETRACTED].to_list(), [False, False, False])
            self.assertEqual(db["custom_scores"].collect(engine="streaming")["score"].to_list(), [42.0])

            # Materialize to ZSTD Parquet
            out_dir = root / "materialized"
            written = db.materialize(out_dir, tables=["papers", "paper_refs", "custom_scores"])
            self.assertEqual(set(written.keys()), {"papers", "paper_refs", "custom_scores"})
            self.assertEqual(pl.read_parquet(written["papers"]).height, 3)

            # Schema validation error on missing required column
            with self.assertRaises(SchemaValidationError):
                CustomDataset({"papers": TableSpec(source=pl.DataFrame({"paper_id": ["P1"]}))})

            # Glob source, normalize_doi=False, and strict_types validation
            glob_dir = root / "shards"
            glob_dir.mkdir()
            pl.DataFrame(
                {
                    "id": ["G1"],
                    "yr": pl.Series([2020], dtype=pl.Int16),
                    "doi_raw": ["https://doi.org/10.1/RAW"],
                }
            ).write_parquet(glob_dir / "part_0.parquet")
            pl.DataFrame(
                {
                    "id": ["G2"],
                    "yr": pl.Series([2021], dtype=pl.Int16),
                    "doi_raw": ["https://doi.org/10.1/RAW2"],
                }
            ).write_parquet(glob_dir / "part_1.parquet")

            glob_db = CustomDataset(
                {
                    "papers": TableSpec(
                        source=str(glob_dir / "*.parquet"),
                        columns={Cols.PAPER_ID: "id", Cols.YEAR: "yr", Cols.DOI: "doi_raw"},
                        normalize_doi=False,
                    )
                },
                validate=True,
                strict_types=True,
            )
            gdf = glob_db.papers.collect(engine="streaming").sort(Cols.PAPER_ID)
            self.assertEqual(gdf[Cols.DOI].to_list()[0], "https://doi.org/10.1/RAW")
            self.assertEqual(len(glob_db.describe()["papers"]["files"]), 2)

            with self.assertRaises(SchemaValidationError):
                CustomDataset(
                    {
                        "papers": TableSpec(
                            source=pl.DataFrame({"id": ["G1"], "yr": [2020]}),
                            columns={Cols.PAPER_ID: "missing_col", Cols.YEAR: "yr"},
                        )
                    },
                    validate=True,
                )


class TestBibDatabasePreprocessingAndFilters(unittest.TestCase):
    """Tests for global filter pushdown, semi-joins, and built-in lazy preprocessing pipelines."""

    def setUp(self) -> None:
        self.papers_df = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5", "P6"],
                Cols.YEAR: pl.Series([2010, 2010, 2010, 2012, 2014, 2021], dtype=pl.Int16),
                Cols.DOC_TYPE: ["article", "article", "article", "article", "review", "article"],
                Cols.CITED_BY_COUNT: [10, 5, 0, 2, 1, 0],
            }
        )
        # Citations:
        # P4 (2012) -> P1 (2010): dt=2, shared author A1 => SELF-CITATION!
        # P5 (2014) -> P1 (2010): dt=4, non-self (A3 -> A1, A2)
        # P6 (2021) -> P1 (2010): dt=11, non-self (A4 -> A1, A2)
        # P5 (2014) -> P2 (2010): dt=4, non-self (A3 -> A2)
        # P4 (2012) -> P4 (2012): direct self-loop!
        # P2 (2010) -> P4 (2012): negative year_diff=-2 (pre-pub noise; counted in total, excluded from C_k)
        # P6 (2021) -> P5 (2014): 2-hop chain P6 -> P5 -> P1
        self.refs_df = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P4", "P5", "P6", "P5", "P4", "P2", "P6"],
                Cols.CITED_PAPER_ID: ["P1", "P1", "P1", "P2", "P4", "P4", "P5"],
            }
        )
        self.paa_df = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P1", "P2", "P3", "P4", "P5", "P6"],
                Cols.AUTHOR_ID: ["A1", "A1", "A2", "A2", None, "A1", "A3", "A4"],
                Cols.AFFILIATION_ID: ["I1", "I2", "I1", "I2", "I3", "I1", "I3", "I4"],
                Cols.AUTHOR_POSITION: pl.Series([1, 1, 2, 1, 1, 1, 1, 1], dtype=pl.Int32),
            }
        )
        self.fields_df = pl.DataFrame(
            {
                Cols.FIELD_ID: ["F0", "F1"],
                Cols.FIELD_NAME: ["Physics", "Quantum"],
                Cols.FIELD_LEVEL: pl.Series([0, 1], dtype=pl.Int8),
            }
        )
        self.pf_df = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P1", "P4", "P5", "P6"],
                Cols.FIELD_ID: ["F0", "F0", "F0", "F1", "F0", "F0", "F0"],
            }
        )
        self.ps_df = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P4"],
                Cols.SOURCE_ID: ["S1", "S2", "S1"],
            }
        )
        self.db = CustomDataset(
            {
                TableName.PAPERS: self.papers_df,
                TableName.PAPER_REFS: self.refs_df,
                TableName.PAPER_AUTHOR_AFFILIATION: self.paa_df,
                TableName.FIELDS: self.fields_df,
                TableName.PAPER_FIELDS: self.pf_df,
                TableName.PAPER_SOURCES: self.ps_df,
            }
        )

    def test_global_filter_pushdown_and_relational_semi_joins(self) -> None:
        # Paper-level filter + cross-table source filter
        filtered = self.db.filter(year(2010, 2014) & doc_type("article") & source("S1"))
        # Original db stays immutable
        self.assertIsNone(self.db.filters)
        self.assertEqual(
            filtered.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["P1", "P4"],
        )
        # Relational semi-join on paa and paper_fields
        self.assertEqual(
            sorted(filtered.paa.collect(engine="streaming")[Cols.PAPER_ID].unique().to_list()),
            ["P1", "P4"],
        )
        self.assertEqual(
            sorted(filtered.paper_fields.collect(engine="streaming")[Cols.PAPER_ID].unique().to_list()),
            ["P1", "P4"],
        )
        # ref_filter_mode = "both" keeps only edges among {P1, P4}: P4->P1, P4->P4
        refs_both = filtered.paper_refs.collect(engine="streaming").sort(
            [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID]
        )
        self.assertEqual(
            list(zip(refs_both[Cols.CITING_PAPER_ID].to_list(), refs_both[Cols.CITED_PAPER_ID].to_list(), strict=True)),
            [("P4", "P1"), ("P4", "P4")],
        )

        # Test ref_filter_mode = "cited", "citing", "either"
        for mode, expected_count in (("citing", 2), ("cited", 5), ("either", 5)):
            m_db = CustomDataset(
                {
                    TableName.PAPERS: self.papers_df,
                    TableName.PAPER_REFS: self.refs_df,
                    TableName.PAPER_SOURCES: self.ps_df,
                },
                filters=year(2010, 2014) & source("S1"),
                ref_filter_mode=mode,  # type: ignore[arg-type]
            )
            self.assertEqual(m_db.paper_refs.collect(engine="streaming").height, expected_count)

        # Cross-table field filter
        f1_db = self.db.filter(field("F1"))
        self.assertEqual(f1_db.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(), ["P1"])

    def test_remove_self_citations(self) -> None:
        cleaned = self.db.remove_self_citations().collect(engine="streaming").sort(
            [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID]
        )
        edges = list(
            zip(cleaned[Cols.CITING_PAPER_ID].to_list(), cleaned[Cols.CITED_PAPER_ID].to_list(), strict=True)
        )
        # P4->P1 (shared author A1) and P4->P4 (direct self-loop) removed!
        self.assertNotIn(("P4", "P1"), edges)
        self.assertNotIn(("P4", "P4"), edges)
        self.assertEqual(
            edges,
            [("P2", "P4"), ("P5", "P1"), ("P5", "P2"), ("P6", "P1"), ("P6", "P5")],
        )

    def test_compute_citation_counts_with_and_without_self_citations(self) -> None:
        counts = (
            self.db.compute_citation_counts(horizons=(3, 5, 10), remove_self_citations=False)
            .collect(engine="streaming")
            .sort(Cols.PAPER_ID)
        )
        by_id = {r[Cols.PAPER_ID]: r for r in counts.to_dicts()}
        # P1 cited by P4 (+2y), P5 (+4y), P6 (+11y)
        self.assertEqual(by_id["P1"]["citation_count"], 3)
        self.assertEqual(by_id["P1"]["c3"], 1)
        self.assertEqual(by_id["P1"]["c5"], 2)
        self.assertEqual(by_id["P1"]["c10"], 2)
        # P3 uncited -> all zeros
        self.assertEqual(by_id["P3"]["citation_count"], 0)
        self.assertEqual(by_id["P3"]["c3"], 0)
        # P4 cited by P4 (0y) and P2 (-2y, excluded from C_k)
        self.assertEqual(by_id["P4"]["citation_count"], 2)
        self.assertEqual(by_id["P4"]["c3"], 1)

        counts_no_self = (
            self.db.compute_citation_counts(horizons=(3, 5, 10), remove_self_citations=True)
            .collect(engine="streaming")
            .sort(Cols.PAPER_ID)
        )
        by_id_ns = {r[Cols.PAPER_ID]: r for r in counts_no_self.to_dicts()}
        # Self-citation P4->P1 removed => P1 has c3=0, c5=1, total=2
        self.assertEqual(by_id_ns["P1"]["citation_count"], 2)
        self.assertEqual(by_id_ns["P1"]["c3"], 0)
        self.assertEqual(by_id_ns["P1"]["c5"], 1)
        self.assertEqual(by_id_ns["P4"]["c3"], 0)

    def test_compute_team_size(self) -> None:
        ts = self.db.compute_team_size().collect(engine="streaming").sort(Cols.PAPER_ID)
        by_id = {r[Cols.PAPER_ID]: r[Cols.TEAM_SIZE] for r in ts.to_dicts()}
        # P1 has A1 twice (two affiliations) and A2 once => team_size == 2!
        self.assertEqual(by_id["P1"], 2)
        # P3 has null author_id but author_position == 1 => team_size == 1!
        self.assertEqual(by_id["P3"], 1)

    def test_compute_normalized_citations(self) -> None:
        # In 2010, field F0 (level 0): P1=10, P2=5, P3=0 => c0 = 5.0
        norm = (
            self.db.compute_normalized_citations(field_level=0, horizon_col="citation_count")
            .collect(engine="streaming")
            .sort([Cols.YEAR, Cols.PAPER_ID])
        )
        y2010 = {
            r[Cols.PAPER_ID]: r[Cols.NORMALIZED_CITATIONS]
            for r in norm.filter(pl.col(Cols.YEAR) == 2010).to_dicts()
        }
        self.assertAlmostEqual(y2010["P1"], 2.0)
        self.assertAlmostEqual(y2010["P2"], 1.0)
        self.assertAlmostEqual(y2010["P3"], 0.0)

        # In 2021, P6 has 0 citations => c0 == 0 => normalized_citations is None!
        y2021 = norm.filter(pl.col(Cols.PAPER_ID) == "P6")[Cols.NORMALIZED_CITATIONS].to_list()
        self.assertEqual(y2021, [None])

        # On-the-fly citation computation when papers lacks citation_count/cited_by_count/c5!
        bare_db = CustomDataset(
            {
                TableName.PAPERS: self.papers_df.select(Cols.PAPER_ID, Cols.YEAR),
                TableName.PAPER_REFS: self.refs_df,
                TableName.PAPER_FIELDS: self.pf_df,
                TableName.FIELDS: self.fields_df,
            }
        )
        norm_c5 = (
            bare_db.compute_normalized_citations(field_level=0, horizon_col="c5")
            .collect(engine="streaming")
            .filter(pl.col(Cols.YEAR) == 2010)
            .sort(Cols.PAPER_ID)
        )
        # In 2010 F0: P1 has c5=2, P2 has c5=1, P3 has c5=0 => c0 = 1.0 => norm = [2.0, 1.0, 0.0]
        self.assertEqual(norm_c5[Cols.NORMALIZED_CITATIONS].to_list(), [2.0, 1.0, 0.0])

    def test_compute_hit_papers_inclusive_and_fractional(self) -> None:
        # Cohort of 10 papers in same (F0, 2020) with citations [100, 50, 50, 20, 10, 5, 1, 0, 0, 0]
        cohort_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"X{i}" for i in range(10)],
                Cols.YEAR: pl.Series([2020] * 10, dtype=pl.Int16),
                "citation_count": [100, 50, 50, 20, 10, 5, 1, 0, 0, 0],
            }
        )
        cohort_pf = pl.DataFrame(
            {Cols.PAPER_ID: [f"X{i}" for i in range(10)], Cols.FIELD_ID: ["F0"] * 10}
        )
        cdb = CustomDataset({TableName.PAPERS: cohort_papers, TableName.PAPER_FIELDS: cohort_pf})

        # Inclusive (SciSciNet parity): N=10
        # 10% threshold = 1.0 -> r_lt < 1.0 -> only X0 (r_lt=0)
        # 20% threshold = 2.0 -> r_lt < 2.0 -> X0 (r_lt=0), X1 (r_lt=1), X2 (r_lt=1)
        # 100% threshold = 10.0 -> still excludes c==0 (X7, X8, X9)!
        hits_inc = (
            cdb.compute_hit_papers(percentiles=(0.10, 0.20, 1.0), tie_policy="inclusive")
            .collect(engine="streaming")
            .sort(Cols.PAPER_ID)
        )
        self.assertEqual(hits_inc["hit_10pct"].to_list(), [True] + [False] * 9)
        self.assertEqual(hits_inc["hit_20pct"].to_list(), [True, True, True] + [False] * 7)
        self.assertEqual(hits_inc["hit_100pct"].to_list(), [True] * 7 + [False] * 3)

        # Fractional (Waltman & Schreiber 2013): at q=0.20 (q*N=2.0),
        # X0 gets 1.0; X1 & X2 tie at r_lt=1, t_eq=2 => each gets (2 - 1)/2 = 0.5!
        hits_frac = (
            cdb.compute_hit_papers(percentiles=(0.20,), tie_policy="fractional")
            .collect(engine="streaming")
            .sort(Cols.PAPER_ID)
        )
        self.assertAlmostEqual(hits_frac["hit_20pct"].to_list()[0], 1.0)
        self.assertAlmostEqual(hits_frac["hit_20pct"].to_list()[1], 0.5)
        self.assertAlmostEqual(hits_frac["hit_20pct"].to_list()[2], 0.5)
        self.assertAlmostEqual(hits_frac["hit_20pct"].to_list()[3], 0.0)

    def test_extract_ego_citation_subgraph(self) -> None:
        # Chain: E4 -> E3 -> E2 -> E1 -> E0, plus isolated E9 -> E8
        chain_refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["E4", "E3", "E2", "E1", "E9"],
                Cols.CITED_PAPER_ID: ["E3", "E2", "E1", "E0", "E8"],
            }
        )
        chain_db = CustomDataset({TableName.PAPER_REFS: chain_refs})

        # 1-hop both from E2 reaches {E1, E2, E3} -> edges E3->E2, E2->E1
        ego1 = chain_db.extract_ego_citation_subgraph(["E2"], hops=1).collect(engine="streaming")
        self.assertEqual(
            sorted(zip(ego1[Cols.CITING_PAPER_ID].to_list(), ego1[Cols.CITED_PAPER_ID].to_list(), strict=True)),
            [("E2", "E1"), ("E3", "E2")],
        )

        # 2-hop out from E3 reaches {E3, E2, E1} -> edges E3->E2, E2->E1
        ego2_out = chain_db.extract_ego_citation_subgraph(["E3"], hops=2, direction="out").collect(
            engine="streaming"
        )
        self.assertEqual(
            sorted(zip(ego2_out[Cols.CITING_PAPER_ID].to_list(), ego2_out[Cols.CITED_PAPER_ID].to_list(), strict=True)),
            [("E2", "E1"), ("E3", "E2")],
        )

        # Empty focus list returns empty frame with valid schema
        empty_ego = chain_db.extract_ego_citation_subgraph([], hops=2).collect(engine="streaming")
        self.assertEqual(empty_ego.height, 0)
        self.assertEqual(empty_ego.columns, [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID])

        # hops=0 returns induced edges among focus nodes only
        ego0 = chain_db.extract_ego_citation_subgraph(["E3", "E2", "E9"], hops=0).collect(
            engine="streaming"
        )
        self.assertEqual(ego0.to_dicts(), [{Cols.CITING_PAPER_ID: "E3", Cols.CITED_PAPER_ID: "E2"}])

        # direction="in" with LazyFrame focus input
        ego_in = chain_db.extract_ego_citation_subgraph(
            pl.LazyFrame({"pid": ["E1"]}), hops=2, direction="in"
        ).collect(engine="streaming")
        self.assertEqual(
            sorted(zip(ego_in[Cols.CITING_PAPER_ID].to_list(), ego_in[Cols.CITED_PAPER_ID].to_list(), strict=True)),
            [("E2", "E1"), ("E3", "E2")],
        )

        with self.assertRaises(ValueError):
            self.db.compute_citation_counts(horizons=(-1,))


if __name__ == "__main__":
    unittest.main()
