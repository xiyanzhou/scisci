"""Unit tests for canonical schemas, composable Filter AST, and text/ID normalization."""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import polars as pl

from scisci.filters import (
    AndFilter,
    Filter,
    NotFilter,
    OrFilter,
    doc_type,
    expr,
    field,
    isin,
    language,
    source,
    valid_abstract,
    year,
)
from scisci.io.text import (
    normalize_doi,
    normalize_doi_expr,
    reconstruct_abstract_expr,
    reconstruct_abstract_inverted_index,
    strip_openalex_prefix,
    strip_openalex_prefix_expr,
)
from scisci.schema import (
    CANONICAL_SCHEMAS,
    DATASOURCE_NAMES,
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    get_table_spec,
    validate_table,
)


class TestCanonicalSchema(unittest.TestCase):
    """Tests for `scisci.schema` contracts, specs, and ColumnMapping."""

    def test_locked_six_datasources(self) -> None:
        self.assertEqual(
            DATASOURCE_NAMES,
            ("sciscinet_v2", "openalex", "semantic_scholar", "pubmed", "wos", "custom"),
        )
        self.assertEqual(len(CANONICAL_SCHEMAS), len(TableName))

    def test_validate_papers_compatible_and_strict_types(self) -> None:
        lf = pl.LazyFrame(
            {
                Cols.PAPER_ID: ["W1", "W2"],
                Cols.YEAR: pl.Series([2020, 2021], dtype=pl.Int64),
                Cols.DOI: ["10.1000/a", None],
                Cols.PUBLICATION_DATE: [dt.date(2020, 1, 1), dt.date(2021, 6, 15)],
                Cols.CITED_BY_COUNT: pl.Series([10, 5], dtype=pl.UInt32),
            }
        )
        # Non-strict accepts compatible integer widths (Int64 for Int16, UInt32 for Int64).
        validate_table(TableName.PAPERS, lf, strict_types=False)
        validate_table("papers", lf.collect(engine="streaming"), strict_types=False)

        with self.assertRaises(SchemaValidationError):
            validate_table(TableName.PAPERS, lf, strict_types=True)

    def test_validate_missing_required_and_bad_optional_dtype(self) -> None:
        missing_year = pl.LazyFrame({Cols.PAPER_ID: ["W1"]})
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_table(TableName.PAPERS, missing_year)
        self.assertIn("missing required column 'year'", str(ctx.exception))

        bad_optional = pl.LazyFrame(
            {
                Cols.PAPER_ID: ["W1"],
                Cols.YEAR: pl.Series([2020], dtype=pl.Int16),
                Cols.IS_RETRACTED: ["not_a_bool"],
            }
        )
        with self.assertRaises(SchemaValidationError) as ctx2:
            validate_table(TableName.PAPERS, bad_optional)
        self.assertIn("is_retracted", str(ctx2.exception))

    def test_get_table_spec_and_all_columns(self) -> None:
        spec = get_table_spec(TableName.FIELDS)
        all_cols = spec.all_columns()
        self.assertIn(Cols.FIELD_ID, all_cols)
        self.assertIn(Cols.DOMAIN_ID, all_cols)
        self.assertIn(Cols.SUBFIELD_ID, all_cols)
        self.assertIn(Cols.TOPIC_ID, all_cols)

    def test_column_mapping_lazy_apply_and_invert(self) -> None:
        mapping = ColumnMapping(
            rename={"paperid": Cols.PAPER_ID, "pub_yr": Cols.YEAR},
            casts={Cols.YEAR: pl.Int16, Cols.IS_RETRACTED: pl.Boolean},
            defaults={Cols.IS_RETRACTED: False},
        )
        self.assertEqual(mapping.resolve_column(Cols.PAPER_ID), "paperid")
        self.assertEqual(mapping.resolve_column("unmapped"), "unmapped")
        self.assertEqual(mapping.invert(), {Cols.PAPER_ID: "paperid", Cols.YEAR: "pub_yr"})

        lf = pl.LazyFrame({"paperid": ["W1", "W2"], "pub_yr": [2019, 2022]})
        projected = mapping.apply(lf)
        self.assertIsInstance(projected, pl.LazyFrame)
        df = projected.collect(engine="streaming")
        self.assertEqual(df.schema[Cols.YEAR], pl.Int16)
        self.assertEqual(df.schema[Cols.IS_RETRACTED], pl.Boolean)
        self.assertEqual(df[Cols.IS_RETRACTED].to_list(), [False, False])

        with self.assertRaises(SchemaValidationError):
            ColumnMapping(rename={"nonexistent": Cols.PAPER_ID}).apply(lf, strict=True)


class TestFilters(unittest.TestCase):
    """Tests for `scisci.filters` AST composition, expression compilation, and Parquet pushdown."""

    def setUp(self) -> None:
        self.lf = pl.LazyFrame(
            {
                Cols.PAPER_ID: ["W1", "W2", "W3", "W4", "W5"],
                Cols.YEAR: [2010, 2015, 2018, 2020, 2024],
                Cols.DOC_TYPE: ["article", "Review", "article", "editorial", "article"],
                Cols.LANGUAGE: ["en", "EN", "de", "en", "zxx"],
                Cols.FIELD_ID: ["F1", "F2", "F1", "F3", "F2"],
                Cols.SOURCE_ID: ["S1", "S2", "S1", "S3", "S2"],
                Cols.ABSTRACT: [
                    "Quantum mechanics study",
                    "   ",
                    None,
                    "Short",
                    "Longer valid abstract text here",
                ],
                Cols.VALID_ABSTRACT: [True, False, None, True, True],
            }
        )

    def test_year_filter_bounds_and_validation(self) -> None:
        df_incl = year(2015, 2020).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_incl[Cols.PAPER_ID].to_list(), ["W2", "W3", "W4"])

        df_excl = year(2015, 2020, inclusive=False).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_excl[Cols.PAPER_ID].to_list(), ["W3"])

        df_exact = year(2018, 2018).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_exact[Cols.PAPER_ID].to_list(), ["W3"])

        df_start = Filter.year(start=2020).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_start[Cols.PAPER_ID].to_list(), ["W4", "W5"])

        df_end = Filter.year(end=2015, inclusive=False).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_end[Cols.PAPER_ID].to_list(), ["W1"])

        with self.assertRaises(ValueError):
            year()
        with self.assertRaises(ValueError):
            year(2022, 2010)

    def test_string_isin_and_valid_abstract_filters(self) -> None:
        df_dt = doc_type(["article", "review"], case_insensitive=True).apply(self.lf).collect(
            engine="streaming"
        )
        self.assertEqual(df_dt[Cols.PAPER_ID].to_list(), ["W1", "W2", "W3", "W5"])

        df_empty = doc_type([]).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_empty.height, 0)

        df_lang = language("en", case_insensitive=True).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_lang[Cols.PAPER_ID].to_list(), ["W1", "W2", "W4"])

        df_fld = field(["F1", "F3"]).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_fld[Cols.PAPER_ID].to_list(), ["W1", "W3", "W4"])

        df_src = source("S2").apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_src[Cols.PAPER_ID].to_list(), ["W2", "W5"])

        df_abs = valid_abstract(min_chars=10).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df_abs[Cols.PAPER_ID].to_list(), ["W1", "W5"])

        df_flag = valid_abstract(flag_col=Cols.VALID_ABSTRACT).apply(self.lf).collect(
            engine="streaming"
        )
        self.assertEqual(df_flag[Cols.PAPER_ID].to_list(), ["W1", "W4", "W5"])

        with self.assertRaises(ValueError):
            valid_abstract(min_chars=0)

    def test_boolean_ast_combinators_and_required_columns(self) -> None:
        f = (year(2010, 2024) & doc_type("article")) & ~language("zxx")
        self.assertIsInstance(f, AndFilter)
        self.assertEqual(len(f.children), 3)
        self.assertEqual(f.required_columns(), frozenset({Cols.YEAR, Cols.DOC_TYPE, Cols.LANGUAGE}))

        # Double negation simplifies cleanly.
        base_f = language("en")
        self.assertIsInstance(~base_f, NotFilter)
        self.assertEqual(~~base_f, base_f)

        disj = isin(Cols.PAPER_ID, ["W1"]) | isin(Cols.PAPER_ID, ["W4"])
        self.assertIsInstance(disj, OrFilter)
        df = (f | disj).apply(self.lf).collect(engine="streaming")
        self.assertEqual(df[Cols.PAPER_ID].to_list(), ["W1", "W3", "W4"])

        custom = expr(pl.col(Cols.YEAR) % 2 == 0)
        self.assertEqual(custom.required_columns(), frozenset({Cols.YEAR}))
        self.assertEqual(
            custom.apply(self.lf).collect(engine="streaming")[Cols.PAPER_ID].to_list(),
            ["W1", "W3", "W4", "W5"],
        )

    def test_column_mapping_and_parquet_predicate_pushdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pq_path = Path(td) / "raw_papers.parquet"
            pl.DataFrame(
                {
                    "paperid": ["W1", "W2", "W3"],
                    "pub_year": [2012, 2018, 2023],
                    "doctype": ["article", "review", "article"],
                }
            ).write_parquet(pq_path)

            mapping = ColumnMapping(
                rename={"paperid": Cols.PAPER_ID, "pub_year": Cols.YEAR, "doctype": Cols.DOC_TYPE}
            )
            flt = year(2015, 2023) & doc_type("article")
            q = flt.apply(pl.scan_parquet(pq_path), mapping=mapping)
            plan = q.explain()
            self.assertIn("SELECTION:", plan)
            self.assertEqual(q.collect(engine="streaming")["paperid"].to_list(), ["W3"])


class TestIOTextUtilities(unittest.TestCase):
    """Tests for `scisci.io.text` DOI normalization, OpenAlex prefix stripping, and abstracts."""

    def test_normalize_doi_scalar_and_expr(self) -> None:
        self.assertEqual(normalize_doi("https://doi.org/10.1038/Nature12345"), "10.1038/nature12345")
        self.assertEqual(normalize_doi("http://dx.doi.org/10.1126/SCI.1"), "10.1126/sci.1")
        self.assertEqual(normalize_doi("  DOI: 10.1000/XYZ  "), "10.1000/xyz")
        self.assertEqual(normalize_doi("doi.org/10.1000/abc"), "10.1000/abc")
        self.assertIsNone(normalize_doi(None))
        self.assertIsNone(normalize_doi("   "))
        self.assertIsNone(normalize_doi("https://doi.org/"))

        lf = pl.LazyFrame(
            {
                "doi": [
                    "https://doi.org/10.1038/Nature12345",
                    "http://dx.doi.org/10.1126/SCI.1",
                    "DOI: 10.1000/XYZ",
                    "  ",
                    None,
                ]
            }
        )
        res = lf.select(
            normalize_doi_expr("doi").alias("via_helper"),
            normalize_doi(pl.col("doi")).alias("via_overload"),
        ).collect(engine="streaming")
        expected = ["10.1038/nature12345", "10.1126/sci.1", "10.1000/xyz", None, None]
        self.assertEqual(res["via_helper"].to_list(), expected)
        self.assertEqual(res["via_overload"].to_list(), expected)

    def test_strip_openalex_prefix_scalar_and_expr(self) -> None:
        self.assertEqual(strip_openalex_prefix("https://openalex.org/W2100837269"), "W2100837269")
        self.assertEqual(strip_openalex_prefix("http://openalex.org/domains/3"), "domains/3")
        self.assertEqual(strip_openalex_prefix("https://api.openalex.org/A123"), "A123")
        self.assertEqual(strip_openalex_prefix("W42"), "W42")
        self.assertIsNone(strip_openalex_prefix(None))
        self.assertIsNone(strip_openalex_prefix("https://openalex.org/"))

        lf = pl.LazyFrame(
            {
                "id": [
                    "https://openalex.org/W1",
                    "https://openalex.org/subfields/1702",
                    "I999",
                    None,
                ]
            }
        )
        res = lf.select(
            strip_openalex_prefix_expr("id").alias("a"),
            strip_openalex_prefix(pl.col("id")).alias("b"),
        ).collect(engine="streaming")
        expected = ["W1", "subfields/1702", "I999", None]
        self.assertEqual(res["a"].to_list(), expected)
        self.assertEqual(res["b"].to_list(), expected)

    def test_reconstruct_abstract_inverted_index_and_expr(self) -> None:
        inv_json = '{"science": [2, 5], "The": [0], "of": [1, 4], "scales": [3]}'
        self.assertEqual(
            reconstruct_abstract_inverted_index(inv_json),
            "The of science scales of science",
        )
        self.assertEqual(
            reconstruct_abstract_inverted_index({"Hello": [0], "world!": [1]}),
            "Hello world!",
        )
        # Sparse huge position safety (must not OOM)
        self.assertEqual(
            reconstruct_abstract_inverted_index({"alpha": [0], "omega": [10_000_000]}),
            "alpha omega",
        )
        self.assertIsNone(reconstruct_abstract_inverted_index(None))
        self.assertIsNone(reconstruct_abstract_inverted_index(""))
        self.assertIsNone(reconstruct_abstract_inverted_index("{}"))
        self.assertIsNone(reconstruct_abstract_inverted_index("not valid json"))

        lf = pl.LazyFrame({"inv": [inv_json, "{}", None]})
        out = lf.select(reconstruct_abstract_expr("inv").alias("abstract")).collect(
            engine="streaming"
        )
        self.assertEqual(
            out["abstract"].to_list(),
            ["The of science scales of science", None, None],
        )


if __name__ == "__main__":
    unittest.main()
