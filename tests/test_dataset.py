"""Comprehensive unit tests for the general-purpose `Dataset` and `TableSpec` engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.dataset as pa_ds

from scisci import (
    Cols,
    ColumnMapping,
    Dataset,
    SchemaValidationError,
    TableName,
    TableSpec,
    doc_type,
    expr,
    field,
    source,
    year,
)


class TestTableSpecAndLoading(unittest.TestCase):
    """Tests for loading heterogeneous tabular formats and in-memory Arrow/Polars sources."""

    def test_all_file_and_inmemory_sources_with_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Parquet glob (multiple shards) with raw SciSciNet-style columns
            pq_dir = root / "papers_shards"
            pq_dir.mkdir()
            pl.DataFrame(
                {
                    "paperid": ["P1", "P2"],
                    "pub_year": [2015, 2018],
                    "doctype": ["article", "review"],
                    "raw_doi": ["https://doi.org/10.1000/P1", "DOI: 10.1000/P2"],
                }
            ).write_parquet(pq_dir / "part_0.parquet")
            pl.DataFrame(
                {
                    "paperid": ["P3"],
                    "pub_year": [2022],
                    "doctype": ["article"],
                    "raw_doi": [None],
                }
            ).write_parquet(pq_dir / "part_1.parquet")

            # 2. CSV citation edges with custom headers
            refs_csv = root / "refs.csv"
            refs_csv.write_text(
                "src,dst\nP2,P1\nP3,P1\nP3,P2\n",
                encoding="utf-8",
            )

            # 3. TSV paper_authors with explicit mapping dict shorthand
            pa_tsv = root / "paper_authors.tsv"
            pa_tsv.write_text(
                "pid\taid\tinst\tpos\nP1\tA1\tI1\t1\nP1\tA2\tI2\t2\nP2\tA1\tI1\t1\nP3\tA3\tI2\t1\n",
                encoding="utf-8",
            )

            # 4. Arrow IPC / Feather authors table
            authors_ipc = root / "authors.feather"
            pl.DataFrame(
                {"author_id": ["A1", "A2", "A3"], "author_name": ["Ada", "Bob", "Cleo"]}
            ).write_ipc(authors_ipc)

            # 5. NDJSON affiliations table
            aff_ndjson = root / "affiliations.ndjson"
            aff_ndjson.write_text(
                '{"affiliation_id":"I1","affiliation_name":"Inst 1"}\n'
                '{"affiliation_id":"I2","affiliation_name":"Inst 2"}\n',
                encoding="utf-8",
            )

            # 6. PyArrow Table for fields & PyArrow Dataset for paper_fields
            fields_pa = pa.table(
                {
                    "field_id": ["F1", "F2"],
                    "field_name": ["Physics", "CS"],
                    "field_level": pa.array([0, 0], type=pa.int8()),
                }
            )
            pf_dir = root / "pf_ds"
            pf_dir.mkdir()
            pl.DataFrame(
                {"paper_id": ["P1", "P2", "P3"], "field_id": ["F1", "F1", "F2"]}
            ).write_parquet(pf_dir / "data.parquet")
            pf_pa_ds = pa_ds.dataset(pf_dir, format="parquet")

            # 7. Polars DataFrame for paper_sources & LazyFrame for sources/embeddings/custom
            sources_lf = pl.LazyFrame({"source_id": ["S1"], "source_name": ["Nature"]})
            paper_sources_df = pl.DataFrame({"paper_id": ["P1", "P3"], "source_id": ["S1", "S1"]})
            embeddings_lf = pl.LazyFrame(
                {
                    "paper_id": ["P1", "P2"],
                    "embedding": pl.Series([[0.1, 0.2], [0.3, 0.4]], dtype=pl.List(pl.Float32)),
                }
            )
            custom_df = pl.DataFrame({"paper_id": ["P1", "P3"], "grant_amount": [100.0, 250.0]})

            ds = Dataset(
                {
                    TableName.PAPERS: TableSpec(
                        str(pq_dir / "part_*.parquet"),
                        mapping=ColumnMapping(
                            rename={
                                "paperid": Cols.PAPER_ID,
                                "pub_year": Cols.YEAR,
                                "doctype": Cols.DOC_TYPE,
                                "raw_doi": Cols.DOI,
                            },
                            casts={Cols.YEAR: pl.Int16, Cols.IS_RETRACTED: pl.Boolean},
                            defaults={Cols.IS_RETRACTED: False},
                        ),
                        normalize_doi=True,
                    ),
                    TableName.PAPER_REFS: TableSpec(
                        refs_csv,
                        mapping={"src": Cols.CITING_PAPER_ID, "dst": Cols.CITED_PAPER_ID},
                    ),
                    TableName.PAPER_AUTHORS: TableSpec(
                        pa_tsv,
                        mapping={
                            "pid": Cols.PAPER_ID,
                            "aid": Cols.AUTHOR_ID,
                            "inst": Cols.AFFILIATION_ID,
                            "pos": Cols.AUTHOR_POSITION,
                        },
                    ),
                    TableName.AUTHORS: authors_ipc,
                    TableName.AFFILIATIONS: aff_ndjson,
                    TableName.FIELDS: fields_pa,
                    TableName.PAPER_FIELDS: pf_pa_ds,
                    TableName.SOURCES: sources_lf,
                    TableName.PAPER_SOURCES: paper_sources_df,
                    TableName.PAPER_EMBEDDINGS: embeddings_lf,
                    "grants": custom_df,
                }
            )

            self.assertEqual(len(ds.available_tables()), 11)
            self.assertIn("grants", ds)
            self.assertIn(TableName.PAPERS, ds)
            self.assertFalse(ds.has_table("missing_table"))

            papers_df = ds.papers.sort(Cols.PAPER_ID).collect(engine="streaming")
            self.assertEqual(papers_df[Cols.PAPER_ID].to_list(), ["P1", "P2", "P3"])
            self.assertEqual(papers_df.schema[Cols.YEAR], pl.Int16)
            self.assertEqual(papers_df[Cols.DOI].to_list(), ["10.1000/p1", "10.1000/p2", None])
            self.assertEqual(papers_df[Cols.IS_RETRACTED].to_list(), [False, False, False])

            self.assertEqual(ds.paper_refs.collect(engine="streaming").height, 3)
            self.assertEqual(ds.paper_authors.collect(engine="streaming").height, 4)
            self.assertEqual(ds.authors.collect(engine="streaming").height, 3)
            self.assertEqual(ds.affiliations.collect(engine="streaming").height, 2)
            self.assertEqual(ds.fields.collect(engine="streaming").height, 2)
            self.assertEqual(ds.paper_fields.collect(engine="streaming").height, 3)
            self.assertEqual(ds.sources.collect(engine="streaming").height, 1)
            self.assertEqual(ds.paper_sources.collect(engine="streaming").height, 2)
            self.assertEqual(ds.paper_embeddings.collect(engine="streaming").height, 2)
            self.assertEqual(ds["grants"].collect(engine="streaming").height, 2)

            desc = ds.describe()
            self.assertEqual(desc["papers"]["n_files"], 2)
            self.assertGreater(desc["papers"]["total_bytes"], 0)
            self.assertEqual(desc["fields"]["n_files"], 0)
            self.assertIn(Cols.PAPER_ID, desc["papers"]["columns"])

    def test_directory_source_ignores_stray_files_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_dir = root / "papers"
            p_dir.mkdir()
            pl.DataFrame({"paper_id": ["P1"], "year": [2020]}).write_parquet(
                p_dir / "shard_0.parquet"
            )
            (p_dir / "README.md").write_text("ignore me", encoding="utf-8")

            ds = Dataset({"papers": p_dir})
            self.assertEqual(ds.papers.collect(engine="streaming").height, 1)

        with self.assertRaises(SchemaValidationError):
            Dataset({"papers": pl.DataFrame({"paper_id": ["P1"]})})

        with self.assertRaises(SchemaValidationError):
            Dataset(
                {
                    "papers": TableSpec(
                        pl.DataFrame({"paper_id": ["P1"], "year": [2020]}),
                        mapping={"missing_col": Cols.DOI},
                    )
                }
            )

        with self.assertRaises(TypeError):
            TableSpec(source=12345).scan_raw()

        with self.assertRaises(ValueError):
            TableSpec(source="data.unknown_ext").scan_raw()

        with self.assertRaises(ValueError):
            TableSpec(source="data.parquet", format="excel")  # type: ignore[arg-type]

        with self.assertRaises(KeyError):
            Dataset({}).table("papers")


class TestFilterPushdownAndImmutability(unittest.TestCase):
    """Tests for immutable `.filter()`, Parquet predicate pushdown, and semi-join propagation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        self.papers_pq = self.root / "raw_papers.parquet"
        pl.DataFrame(
            {
                "pid": ["P1", "P2", "P3", "P4"],
                "pub_year": pl.Series([2014, 2018, 2020, 2023], dtype=pl.Int64),
                "doctype": ["article", "review", "article", "article"],
            }
        ).write_parquet(self.papers_pq)

        self.ds = Dataset(
            {
                TableName.PAPERS: TableSpec(
                    self.papers_pq,
                    mapping=ColumnMapping(
                        rename={"pid": Cols.PAPER_ID, "pub_year": Cols.YEAR, "doctype": Cols.DOC_TYPE},
                        casts={Cols.YEAR: pl.Int16},
                    ),
                ),
                TableName.PAPER_REFS: pl.DataFrame(
                    {
                        Cols.CITING_PAPER_ID: ["P2", "P3", "P4", "P4"],
                        Cols.CITED_PAPER_ID: ["P1", "P2", "P3", "P1"],
                    }
                ),
                TableName.PAPER_AUTHORS: pl.DataFrame(
                    {
                        Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                        Cols.AUTHOR_ID: ["A1", "A2", "A3", "A4"],
                    }
                ),
                TableName.AUTHORS: pl.DataFrame({Cols.AUTHOR_ID: ["A1", "A2", "A3", "A4"]}),
                TableName.PAPER_FIELDS: pl.DataFrame(
                    {
                        Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                        Cols.FIELD_ID: ["F1", "F1", "F2", "F2"],
                    }
                ),
                TableName.PAPER_SOURCES: pl.DataFrame(
                    {
                        Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                        Cols.SOURCE_ID: ["S1", "S2", "S1", "S2"],
                    }
                ),
                "custom_paper_meta": pl.DataFrame(
                    {Cols.PAPER_ID: ["P1", "P3", "P4"], "score": [1.0, 2.0, 3.0]}
                ),
            }
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parquet_predicate_pushdown_and_immutability(self) -> None:
        filtered = self.ds.filter(year(2018, 2023)).filter(doc_type("article"))

        # Original Dataset is untouched (immutable).
        self.assertIsNone(self.ds.filters)
        self.assertEqual(self.ds.papers.collect(engine="streaming").height, 4)

        # Verify Parquet predicate pushdown happens BEFORE Int64 -> Int16 cast!
        plan = filtered.papers.explain()
        self.assertIn("Parquet SCAN", plan)
        self.assertIn("SELECTION:", plan)
        self.assertIn("pub_year", plan.split("SELECTION:", 1)[1])

        res_ids = filtered.papers.sort(Cols.PAPER_ID).collect(engine="streaming")[Cols.PAPER_ID].to_list()
        self.assertEqual(res_ids, ["P3", "P4"])

        # Replacing or clearing filter returns a clean new view.
        replaced = filtered.filter(year(2014, 2018), replace=True)
        self.assertEqual(
            replaced.papers.sort(Cols.PAPER_ID).collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["P1", "P2"],
        )
        cleared = filtered.filter(None)
        self.assertEqual(cleared.papers.collect(engine="streaming").height, 4)

        # with_table returns a new immutable Dataset without mutating self.
        extended = self.ds.with_table("extra", pl.DataFrame({"k": [1, 2]}))
        self.assertIn("extra", extended)
        self.assertNotIn("extra", self.ds)

    def test_cross_table_field_source_and_ref_filter_modes(self) -> None:
        # Cross-table field & source semi-join clauses on `papers`.
        f_view = self.ds.filter(field("F2") & source("S1"))
        self.assertEqual(
            f_view.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["P3"],
        )

        # Paper-scoped tables (including custom table with `paper_id`) semi-join lazily;
        # entity tables (`authors`) remain unfiltered.
        self.assertEqual(
            f_view.paper_authors.collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["P3"],
        )
        self.assertEqual(
            f_view["custom_paper_meta"].collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["P3"],
        )
        self.assertEqual(f_view.authors.collect(engine="streaming").height, 4)
        self.assertEqual(
            f_view.table(TableName.PAPERS, apply_filters=False).collect(engine="streaming").height,
            4,
        )

        # Check all four `ref_filter_mode` values on year >= 2020 (papers = {P3, P4}).
        # Edges: (P2->P1), (P3->P2), (P4->P3), (P4->P1)
        both = self.ds.filter(year(start=2020), ref_filter_mode="both")
        citing = self.ds.filter(year(start=2020), ref_filter_mode="citing")
        cited = self.ds.filter(year(start=2020), ref_filter_mode="cited")
        either = self.ds.filter(year(start=2020), ref_filter_mode="either")

        def edge_set(d: Dataset) -> set[tuple[str, str]]:
            df = d.paper_refs.collect(engine="streaming")
            return set(zip(df[Cols.CITING_PAPER_ID].to_list(), df[Cols.CITED_PAPER_ID].to_list(), strict=True))

        self.assertEqual(edge_set(both), {("P4", "P3")})
        self.assertEqual(edge_set(citing), {("P3", "P2"), ("P4", "P3"), ("P4", "P1")})
        self.assertEqual(edge_set(cited), {("P4", "P3")})
        self.assertEqual(edge_set(either), {("P3", "P2"), ("P4", "P3"), ("P4", "P1")})

        # Also test `either` when an edge has ONLY cited in filtered set (papers = {P1, P2}).
        early_either = self.ds.filter(year(end=2018), ref_filter_mode="either")
        self.assertEqual(edge_set(early_either), {("P2", "P1"), ("P3", "P2"), ("P4", "P1")})

    def test_post_cast_filter_for_string_year_and_expr_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "str_years.csv"
            csv_path.write_text("paper_id,year\nP1,2018\nP2,2021\n", encoding="utf-8")
            ds = Dataset(
                {
                    "papers": TableSpec(
                        csv_path,
                        mapping=ColumnMapping(casts={Cols.YEAR: pl.Int16}),
                        scan_kwargs={"schema_overrides": {"year": pl.String}},
                    )
                }
            )
            f1 = ds.filter(year(start=2020))
            self.assertEqual(f1.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(), ["P2"])

            f2 = ds.filter(expr(pl.col(Cols.YEAR) == 2018))
            self.assertEqual(f2.papers.collect(engine="streaming")[Cols.PAPER_ID].to_list(), ["P1"])


class TestPreprocessingPipelines(unittest.TestCase):
    """Tests for all lazy streaming Polars preprocessing pipelines and materialize roundtrip."""

    def setUp(self) -> None:
        self.papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5", "P6"],
                Cols.YEAR: pl.Series([2010, 2012, 2015, 2018, 2022, 2010], dtype=pl.Int16),
            }
        )
        # Edges include:
        # - P2 -> P1 (diff=2, shared author A1 -> self-citation!)
        # - P3 -> P1 (diff=5, external author)
        # - P3 -> P1 (duplicate edge -> must deduplicate!)
        # - P4 -> P1 (diff=8, external author)
        # - P5 -> P1 (diff=12, external author)
        # - P1 -> P1 (direct self-loop -> must drop in remove_self_citations!)
        # - P1 -> P2 (negative year diff=-2 -> counted in total citation_count, NOT in c3/c5/c10)
        # - P4 -> P3 (diff=3, external author)
        # - P5 -> P4 (diff=4, external author)
        self.paper_refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P2", "P3", "P3", "P4", "P5", "P1", "P1", "P4", "P5"],
                Cols.CITED_PAPER_ID: ["P1", "P1", "P1", "P1", "P1", "P1", "P2", "P3", "P4"],
            }
        )
        # Author incidence with duplicate affiliations on same author & missing author_id fallback
        self.paper_authors = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P1", "P2", "P3", "P4", "P5", "P5"],
                Cols.AUTHOR_ID: ["A1", "A1", "A2", "A1", "A3", "A4", None, None],
                Cols.AFFILIATION_ID: ["I1", "I2", "I1", "I1", "I2", "I3", None, None],
                Cols.AUTHOR_POSITION: [1, 1, 2, 1, 1, 1, 1, 2],
            }
        )
        self.fields = pl.DataFrame(
            {
                Cols.FIELD_ID: ["F1", "F2", "F1_SUB"],
                Cols.FIELD_NAME: ["Physics", "CS", "Quantum"],
                Cols.FIELD_LEVEL: pl.Series([0, 0, 1], dtype=pl.Int8),
            }
        )
        self.paper_fields = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P6", "P2", "P3", "P4", "P1"],
                Cols.FIELD_ID: ["F1", "F1", "F1", "F2", "F2", "F1_SUB"],
            }
        )
        self.ds = Dataset(
            {
                TableName.PAPERS: self.papers,
                TableName.PAPER_REFS: self.paper_refs,
                TableName.PAPER_AUTHORS: self.paper_authors,
                TableName.FIELDS: self.fields,
                TableName.PAPER_FIELDS: self.paper_fields,
            }
        )

    def test_remove_self_citations(self) -> None:
        cleaned = self.ds.remove_self_citations().collect(engine="streaming")
        edges = list(
            zip(
                cleaned[Cols.CITING_PAPER_ID].to_list(),
                cleaned[Cols.CITED_PAPER_ID].to_list(),
                strict=True,
            )
        )
        # P1->P1 (self-loop), P2->P1 (shared A1), P1->P2 (shared A1) all removed.
        self.assertNotIn(("P1", "P1"), edges)
        self.assertNotIn(("P2", "P1"), edges)
        self.assertNotIn(("P1", "P2"), edges)
        self.assertIn(("P3", "P1"), edges)
        self.assertIn(("P4", "P1"), edges)
        self.assertIn(("P5", "P1"), edges)
        self.assertIn(("P4", "P3"), edges)
        self.assertIn(("P5", "P4"), edges)

    def test_citation_counts_horizons_and_self_citation_removal(self) -> None:
        counts = (
            self.ds.citation_counts(horizons=(3, 5, 10))
            .sort(Cols.PAPER_ID)
            .collect(engine="streaming")
        )
        by_id = {row[Cols.PAPER_ID]: row for row in counts.to_dicts()}

        # P1 (2010) cited by: P1(2010, diff=0), P2(2012, diff=2), P3(2015, diff=5, deduped),
        # P4(2018, diff=8), P5(2022, diff=12) => total=5, c3=2, c5=3, c10=4
        self.assertEqual(by_id["P1"]["citation_count"], 5)
        self.assertEqual(by_id["P1"]["c3"], 2)
        self.assertEqual(by_id["P1"]["c5"], 3)
        self.assertEqual(by_id["P1"]["c10"], 4)

        # P2 (2012) cited by P1 (2010, diff=-2) => total=1, c3=0, c5=0, c10=0
        self.assertEqual(by_id["P2"]["citation_count"], 1)
        self.assertEqual(by_id["P2"]["c3"], 0)
        self.assertEqual(by_id["P2"]["c10"], 0)

        # Uncited paper P6 preserved with 0s
        self.assertEqual(by_id["P6"]["citation_count"], 0)
        self.assertEqual(by_id["P6"]["c10"], 0)

        # With remove_self_citations=True: P1 loses P1->P1 and P2->P1 => total=3, c3=0, c5=1, c10=2
        no_sc = (
            self.ds.citation_counts(horizons=(3, 5, 10), remove_self_citations=True)
            .sort(Cols.PAPER_ID)
            .collect(engine="streaming")
        )
        p1_no_sc = no_sc.filter(pl.col(Cols.PAPER_ID) == "P1").to_dicts()[0]
        self.assertEqual(p1_no_sc["citation_count"], 3)
        self.assertEqual(p1_no_sc["c3"], 0)
        self.assertEqual(p1_no_sc["c5"], 1)
        self.assertEqual(p1_no_sc["c10"], 2)

        # Filtered with ref_filter_mode="cited" still resolves citing years from unfiltered papers!
        focal_2010 = self.ds.filter(year(2010, 2010), ref_filter_mode="cited")
        c_2010 = focal_2010.citation_counts(horizons=(5,)).sort(Cols.PAPER_ID).collect(engine="streaming")
        p1_row = c_2010.filter(pl.col(Cols.PAPER_ID) == "P1").to_dicts()[0]
        self.assertEqual(p1_row["c5"], 3)

        with self.assertRaises(ValueError):
            self.ds.citation_counts(horizons=(-1,))

    def test_team_size_dedup_and_position_fallback(self) -> None:
        ts = self.ds.team_size().sort(Cols.PAPER_ID).collect(engine="streaming")
        got = dict(zip(ts[Cols.PAPER_ID].to_list(), ts[Cols.TEAM_SIZE].to_list(), strict=True))
        # P1 has A1 (2 affiliations) + A2 => team_size 2
        # P5 has 2 rows with null author_id, positions 1 & 2 => team_size 2
        # P6 has no rows in paper_authors => team_size 0
        self.assertEqual(got, {"P1": 2, "P2": 1, "P3": 1, "P4": 1, "P5": 2, "P6": 0})

    def test_normalized_citations_and_field_level_filter(self) -> None:
        # Lazily computes citation_count from paper_refs when not in papers!
        nc = (
            self.ds.normalized_citations(field_level=0)
            .sort([Cols.FIELD_ID, Cols.YEAR, Cols.PAPER_ID])
            .collect(engine="streaming")
        )
        # Cohort (F1, 2010): P1 has 5 citations, P6 has 0 => c0 = 2.5 => P1 norm=2.0, P6 norm=0.0
        f1_2010 = {
            r[Cols.PAPER_ID]: r
            for r in nc.filter((pl.col(Cols.FIELD_ID) == "F1") & (pl.col(Cols.YEAR) == 2010)).to_dicts()
        }
        self.assertAlmostEqual(f1_2010["P1"]["c0"], 2.5)
        self.assertAlmostEqual(f1_2010["P1"][Cols.NORMALIZED_CITATIONS], 2.0)
        self.assertAlmostEqual(f1_2010["P6"][Cols.NORMALIZED_CITATIONS], 0.0)
        # Level-1 field F1_SUB excluded
        self.assertNotIn("F1_SUB", nc[Cols.FIELD_ID].to_list())

        # Also test horizon metric_col="c3" and zero-mean cohort yielding None
        nc_c3 = self.ds.normalized_citations(metric_col="c3", field_level=0).collect(engine="streaming")
        p2_row = nc_c3.filter(pl.col(Cols.PAPER_ID) == "P2").to_dicts()[0]
        self.assertAlmostEqual(p2_row["c0"], 0.0)
        self.assertIsNone(p2_row[Cols.NORMALIZED_CITATIONS])

    def test_hit_papers_inclusive_and_fractional(self) -> None:
        # 10 papers in one (F1, 2020) cohort: citations = [100, 50, 50, 10, 10, 10, 5, 1, 0, 0]
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"W{i}" for i in range(10)],
                Cols.YEAR: pl.Series([2020] * 10, dtype=pl.Int16),
                Cols.CITED_BY_COUNT: [100, 50, 50, 10, 10, 10, 5, 1, 0, 0],
            }
        )
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"W{i}" for i in range(10)],
                Cols.FIELD_ID: ["F1"] * 10,
            }
        )
        ds = Dataset({TableName.PAPERS: papers, TableName.PAPER_FIELDS: pf})

        # Inclusive: top 20% (threshold = 2.0):
        # W0: r_lt=0 < 2 -> True; W1, W2: r_lt=1 < 2 -> True; W3..W9: r_lt>=3 -> False
        inc = ds.hit_papers(percentiles=(0.10, 0.20, 0.90), tie_policy="inclusive").sort(Cols.PAPER_ID).collect(engine="streaming")
        self.assertEqual(inc["hit_10pct"].to_list(), [True] + [False] * 9)
        self.assertEqual(inc["hit_20pct"].to_list(), [True, True, True] + [False] * 7)
        # Uncited papers W8, W9 must NEVER be hits even at top 90%!
        self.assertEqual(inc["hit_90pct"].to_list()[-2:], [False, False])

        # Fractional (Waltman & Schreiber 2013): top 20% (threshold = 2.0):
        # W0 gets 1.0; W1 & W2 tie for ranks 1..2 (threshold - 1 = 1.0 split across 2 => 0.5 each)
        frac = ds.hit_papers(percentiles=(0.20,), tie_policy="fractional").sort(Cols.PAPER_ID).collect(engine="streaming")
        vals = frac["hit_20pct"].to_list()
        self.assertAlmostEqual(vals[0], 1.0)
        self.assertAlmostEqual(vals[1], 0.5)
        self.assertAlmostEqual(vals[2], 0.5)
        self.assertAlmostEqual(sum(vals), 2.0)

        with self.assertRaises(ValueError):
            ds.hit_papers(percentiles=(0.0,))
        with self.assertRaises(ValueError):
            ds.hit_papers(tie_policy="invalid")  # type: ignore[arg-type]

    def test_extract_ego_subgraph_hops_and_directions(self) -> None:
        # Chain: 1 -> 2 -> 3 -> 4 -> 5 plus disconnected 10 -> 11
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [1, 2, 3, 4, 10],
                Cols.CITED_PAPER_ID: [2, 3, 4, 5, 11],
            }
        )
        ds = Dataset({TableName.PAPER_REFS: refs})

        def pairs(lf: pl.LazyFrame) -> set[tuple[int, int]]:
            df = lf.collect(engine="streaming")
            return set(zip(df[Cols.CITING_PAPER_ID].to_list(), df[Cols.CITED_PAPER_ID].to_list(), strict=True))

        # 0-hop induced subgraph among [2, 3]
        self.assertEqual(pairs(ds.extract_ego_subgraph([2, 3], hops=0)), {(2, 3)})
        # 1-hop undirected around 3: nodes {2, 3, 4} => edges (2, 3), (3, 4)
        self.assertEqual(pairs(ds.extract_ego_subgraph([3], hops=1)), {(2, 3), (3, 4)})
        # 2-hop undirected around 3: nodes {1, 2, 3, 4, 5} => excludes (10, 11)
        self.assertEqual(
            pairs(ds.extract_ego_subgraph(pl.Series([3]), hops=2)),
            {(1, 2), (2, 3), (3, 4), (4, 5)},
        )
        # Out-only 1-hop from 3: nodes {3, 4} => edge (3, 4)
        self.assertEqual(
            pairs(ds.extract_ego_subgraph(pl.LazyFrame({"id": [3]}), hops=1, direction="out")),
            {(3, 4)},
        )
        # In-only 1-hop from 3: nodes {2, 3} => edge (2, 3)
        self.assertEqual(
            pairs(ds.extract_ego_subgraph(pl.DataFrame({"id": [3]}), hops=1, direction="in")),
            {(2, 3)},
        )
        # Empty focus set returns empty frame cleanly
        self.assertEqual(pairs(ds.extract_ego_subgraph([], hops=2)), set())

        with self.assertRaises(ValueError):
            ds.extract_ego_subgraph([1], hops=-1)
        with self.assertRaises(ValueError):
            ds.extract_ego_subgraph([1], direction="sideways")  # type: ignore[arg-type]

    def test_materialize_and_from_directory_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "materialized"
            filtered = self.ds.filter(year(2010, 2015))
            written = filtered.materialize(
                out_dir,
                tables=[TableName.PAPERS, TableName.PAPER_REFS, TableName.PAPER_AUTHORS],
            )
            self.assertEqual(set(written.keys()), {"papers", "paper_refs", "paper_authors"})
            for path in written.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

            reloaded = Dataset.from_directory(out_dir)
            self.assertEqual(
                reloaded.available_tables(),
                ["paper_authors", "paper_refs", "papers"],
            )
            self.assertEqual(
                reloaded.papers.sort(Cols.PAPER_ID).collect(engine="streaming")[Cols.PAPER_ID].to_list(),
                ["P1", "P2", "P3", "P6"],
            )
            # Edges restricted to papers in 2010..2015 (P1, P2, P3, P6)
            reloaded_refs = reloaded.paper_refs.collect(engine="streaming")
            self.assertTrue(
                set(reloaded_refs[Cols.CITING_PAPER_ID].to_list()) <= {"P1", "P2", "P3", "P6"}
            )
            self.assertTrue(
                set(reloaded_refs[Cols.CITED_PAPER_ID].to_list()) <= {"P1", "P2", "P3", "P6"}
            )


if __name__ == "__main__":
    unittest.main()
