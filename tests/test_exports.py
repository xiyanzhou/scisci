"""Unit tests for ``scisci.schema`` constants and v0.3.0 public exports."""

from __future__ import annotations

import unittest

import scisci
from scisci.schema import Cols, SchemaValidationError


class TestPublicExports(unittest.TestCase):
    """Verify top-level ``scisci`` exposes only the clean v0.3.0 public API."""

    def test_top_level_exports(self) -> None:
        self.assertEqual(scisci.__version__, "0.3.1")
        for attr in (
            "paper",
            "novelty",
            "author",
            "team",
            "networks",
            "io",
            "schema",
            "Cols",
            "SchemaValidationError",
            "ColSpec",
            "OutputPath",
            "TableInput",
            "read_table",
            "scan_table",
            "write_table",
        ):
            self.assertTrue(hasattr(scisci, attr), f"scisci missing export '{attr}'")

        for removed in (
            "Dataset",
            "TableSpec",
            "Filter",
            "filters",
            "metrics",
            "ColumnMapping",
            "CANONICAL_SCHEMAS",
            "TableName",
            "DATASOURCE_NAMES",
        ):
            self.assertFalse(hasattr(scisci, removed), f"scisci should not export '{removed}'")

        for removed_io in (
            "normalize_doi",
            "normalize_doi_expr",
            "reconstruct_abstract_inverted_index",
            "reconstruct_abstract_expr",
        ):
            self.assertFalse(
                hasattr(scisci.io, removed_io),
                f"scisci.io should not export '{removed_io}'",
            )


class TestSchemaConstants(unittest.TestCase):
    """Verify ``Cols`` defaults and ``SchemaValidationError`` inheritance."""

    def test_default_column_names(self) -> None:
        self.assertEqual(Cols.PAPER_ID, "paper_id")
        self.assertEqual(Cols.CITING_PAPER_ID, "citing_paper_id")
        self.assertEqual(Cols.CITED_PAPER_ID, "cited_paper_id")
        self.assertEqual(Cols.AUTHOR_ID, "author_id")
        self.assertEqual(Cols.FIELD_ID, "field_id")
        self.assertEqual(Cols.SOURCE_ID, "source_id")
        self.assertEqual(Cols.AFFILIATION_ID, "affiliation_id")
        self.assertEqual(Cols.YEAR, "year")
        self.assertEqual(Cols.EMBEDDING, "embedding")

    def test_schema_validation_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaValidationError, ValueError))


if __name__ == "__main__":
    unittest.main()
