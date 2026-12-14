"""Canonical table names, column constants, schemas, and column mapping contracts for `scisci`.

`scisci` is datasource-agnostic: users can pass any Polars ``LazyFrame``/``DataFrame``,
Apache Arrow table/dataset, or Parquet/IPC/CSV/TSV/NDJSON files and project them lazily
into this clean, general-purpose scientometrics schema via :class:`ColumnMapping`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import polars as pl


class SchemaValidationError(ValueError):
    """Raised when a table schema fails canonical validation."""


class TableName(StrEnum):
    """Canonical general-purpose scientometric entity and relation table names."""

    # Core entity tables
    PAPERS = "papers"
    AUTHORS = "authors"
    AFFILIATIONS = "affiliations"
    SOURCES = "sources"
    FIELDS = "fields"

    # Core relational and representation tables
    PAPER_REFS = "paper_refs"
    PAPER_AUTHORS = "paper_authors"
    PAPER_FIELDS = "paper_fields"
    PAPER_SOURCES = "paper_sources"
    PAPER_EMBEDDINGS = "paper_embeddings"


class Cols:
    """Canonical column name constants shared across schemas, filters, datasets, metrics, and networks."""

    # Paper core columns
    PAPER_ID = "paper_id"
    DOI = "doi"
    TITLE = "title"
    ABSTRACT = "abstract"
    YEAR = "year"
    PUBLICATION_DATE = "publication_date"
    DOC_TYPE = "doc_type"
    LANGUAGE = "language"
    IS_RETRACTED = "is_retracted"
    IS_OPEN_ACCESS = "is_open_access"
    CITED_BY_COUNT = "cited_by_count"
    REFERENCE_COUNT = "reference_count"
    TEAM_SIZE = "team_size"
    INSTITUTION_COUNT = "institution_count"
    VALID_ABSTRACT = "has_valid_abstract"

    # Paper citation and impact columns
    C3 = "c3"
    C5 = "c5"
    C10 = "c10"
    DISRUPTION = "disruption"
    ATYPICALITY_MEDIAN = "atypicality_median"
    ATYPICALITY_10PCT = "atypicality_10pct"
    SB_B = "sb_b"
    SB_T = "sb_t"
    WSB_MU = "wsb_mu"
    WSB_SIGMA = "wsb_sigma"
    WSB_CINF = "wsb_cinf"
    NORMALIZED_CITATIONS = "normalized_citations"
    HIT_1PCT = "hit_1pct"
    HIT_5PCT = "hit_5pct"
    HIT_10PCT = "hit_10pct"

    # Citation edge columns
    CITING_PAPER_ID = "citing_paper_id"
    CITED_PAPER_ID = "cited_paper_id"
    CITING_YEAR = "citing_year"
    CITED_YEAR = "cited_year"
    IS_SELF_CITATION = "is_self_citation"

    # Author and authorship columns
    AUTHOR_ID = "author_id"
    AUTHOR_NAME = "author_name"
    ORCID = "orcid"
    AUTHOR_POSITION = "author_position"
    IS_CORRESPONDING = "is_corresponding"
    H_INDEX = "h_index"
    PRODUCTIVITY = "productivity"

    # Affiliation columns
    AFFILIATION_ID = "affiliation_id"
    AFFILIATION_NAME = "affiliation_name"
    ROR = "ror"
    COUNTRY_CODE = "country_code"
    CITY = "city"
    LATITUDE = "latitude"
    LONGITUDE = "longitude"
    AFFILIATION_TYPE = "affiliation_type"

    # Source / venue columns
    SOURCE_ID = "source_id"
    SOURCE_NAME = "source_name"
    ISSN = "issn"
    ISSN_L = "issn_l"
    SOURCE_TYPE = "source_type"
    PUBLISHER = "publisher"
    IS_PRIMARY = "is_primary"

    # Field / discipline / topic columns
    FIELD_ID = "field_id"
    FIELD_NAME = "field_name"
    FIELD_LEVEL = "field_level"
    FIELD_SCORE = "score"
    PARENT_FIELD_ID = "parent_field_id"

    # Embedding columns
    EMBEDDING = "embedding"
    EMBEDDING_MODEL = "model"


def _is_id_column(col: str) -> bool:
    return col == "id" or col.endswith("_id")


def _dtype_compatible(
    expected: pl.DataType,
    actual: pl.DataType,
    *,
    is_id: bool = False,
    allow_null: bool = False,
) -> bool:
    """Check whether ``actual`` is compatible with ``expected`` in non-strict validation.

    Allows compatible integer/float bit widths, ``String``/``Categorical`` interchange,
    either integer or string identifiers on ``*_id`` columns, and ``List[Float*]`` or
    fixed-size ``Array[Float*, D]`` vectors for embedding columns.
    """
    if expected == actual:
        return True
    if allow_null and actual == pl.Null:
        return True
    if is_id and (actual.is_integer() or actual in (pl.String, pl.Categorical)):
        return True
    if expected.is_integer() and actual.is_integer():
        return True
    if expected.is_float() and actual.is_float():
        return True
    if expected == pl.String and actual in (pl.String, pl.Categorical):
        return True
    if isinstance(expected, pl.List) and isinstance(actual, (pl.List, pl.Array)):
        if expected.inner is not None and actual.inner is not None:
            return _dtype_compatible(expected.inner, actual.inner)
        return True
    return False


@dataclass(frozen=True, slots=True)
class TableSchema:
    """Canonical schema contract for a general-purpose `scisci` table."""

    name: TableName
    required_columns: Mapping[str, pl.DataType]
    optional_columns: Mapping[str, pl.DataType] = field(default_factory=dict)
    primary_key: tuple[str, ...] = ()
    description: str = ""

    def all_columns(self) -> dict[str, pl.DataType]:
        """Return merged mapping of required and optional columns to canonical Polars dtypes."""
        merged: dict[str, pl.DataType] = dict(self.required_columns)
        merged.update(self.optional_columns)
        return merged

    def validate_schema(
        self,
        schema: pl.Schema | Mapping[str, pl.DataType],
        *,
        strict_types: bool = False,
    ) -> list[str]:
        """Validate a Polars schema against this table contract, returning error messages."""
        errors: list[str] = []
        for col, expected_dtype in self.required_columns.items():
            if col not in schema:
                errors.append(f"table '{self.name}': missing required column '{col}'")
                continue
            actual_dtype = schema[col]
            if strict_types:
                if actual_dtype != expected_dtype:
                    errors.append(
                        f"table '{self.name}': column '{col}' expected {expected_dtype}, got {actual_dtype}"
                    )
            elif not _dtype_compatible(expected_dtype, actual_dtype, is_id=_is_id_column(col)):
                errors.append(
                    f"table '{self.name}': column '{col}' incompatible dtype {actual_dtype} (expected {expected_dtype})"
                )

        for col, expected_dtype in self.optional_columns.items():
            if col not in schema:
                continue
            actual_dtype = schema[col]
            if strict_types:
                if actual_dtype != expected_dtype:
                    errors.append(
                        f"table '{self.name}': optional column '{col}' expected {expected_dtype}, got {actual_dtype}"
                    )
            elif not _dtype_compatible(
                expected_dtype,
                actual_dtype,
                is_id=_is_id_column(col),
                allow_null=True,
            ):
                errors.append(
                    f"table '{self.name}': optional column '{col}' incompatible dtype {actual_dtype} (expected {expected_dtype})"
                )

        return errors

    def assert_valid(
        self,
        frame: pl.LazyFrame | pl.DataFrame | pl.Schema | Mapping[str, pl.DataType],
        *,
        strict_types: bool = False,
    ) -> None:
        """Raise :class:`SchemaValidationError` if ``frame`` does not satisfy this contract."""
        if isinstance(frame, pl.LazyFrame):
            schema: Mapping[str, pl.DataType] = frame.collect_schema()
        elif isinstance(frame, pl.DataFrame):
            schema = frame.schema
        else:
            schema = frame
        errors = self.validate_schema(schema, strict_types=strict_types)
        if errors:
            raise SchemaValidationError("; ".join(errors))


CANONICAL_SCHEMAS: dict[TableName, TableSchema] = {
    TableName.PAPERS: TableSchema(
        name=TableName.PAPERS,
        primary_key=(Cols.PAPER_ID,),
        description="Core publication records.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.YEAR: pl.Int16(),
        },
        optional_columns={
            Cols.DOI: pl.String(),
            Cols.TITLE: pl.String(),
            Cols.ABSTRACT: pl.String(),
            Cols.PUBLICATION_DATE: pl.Date(),
            Cols.DOC_TYPE: pl.String(),
            Cols.LANGUAGE: pl.String(),
            Cols.IS_RETRACTED: pl.Boolean(),
            Cols.IS_OPEN_ACCESS: pl.Boolean(),
            Cols.CITED_BY_COUNT: pl.Int64(),
            Cols.REFERENCE_COUNT: pl.Int64(),
            Cols.TEAM_SIZE: pl.Int32(),
            Cols.INSTITUTION_COUNT: pl.Int32(),
            Cols.VALID_ABSTRACT: pl.Boolean(),
            Cols.C3: pl.Int32(),
            Cols.C5: pl.Int32(),
            Cols.C10: pl.Int32(),
            Cols.DISRUPTION: pl.Float64(),
            Cols.ATYPICALITY_MEDIAN: pl.Float64(),
            Cols.ATYPICALITY_10PCT: pl.Float64(),
            Cols.SB_B: pl.Float64(),
            Cols.SB_T: pl.Int16(),
            Cols.WSB_MU: pl.Float64(),
            Cols.WSB_SIGMA: pl.Float64(),
            Cols.WSB_CINF: pl.Float64(),
            Cols.NORMALIZED_CITATIONS: pl.Float64(),
            Cols.HIT_1PCT: pl.Boolean(),
            Cols.HIT_5PCT: pl.Boolean(),
            Cols.HIT_10PCT: pl.Boolean(),
        },
    ),
    TableName.PAPER_REFS: TableSchema(
        name=TableName.PAPER_REFS,
        primary_key=(Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID),
        description="Directed citation edges (citing_paper_id -> cited_paper_id).",
        required_columns={
            Cols.CITING_PAPER_ID: pl.String(),
            Cols.CITED_PAPER_ID: pl.String(),
        },
        optional_columns={
            Cols.CITING_YEAR: pl.Int16(),
            Cols.CITED_YEAR: pl.Int16(),
            Cols.IS_SELF_CITATION: pl.Boolean(),
        },
    ),
    TableName.PAPER_AUTHORS: TableSchema(
        name=TableName.PAPER_AUTHORS,
        primary_key=(Cols.PAPER_ID, Cols.AUTHOR_ID),
        description="Paper-author incidence table with optional affiliation and position metadata.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.AUTHOR_ID: pl.String(),
        },
        optional_columns={
            Cols.AFFILIATION_ID: pl.String(),
            Cols.AUTHOR_POSITION: pl.Int32(),
            Cols.IS_CORRESPONDING: pl.Boolean(),
        },
    ),
    TableName.AUTHORS: TableSchema(
        name=TableName.AUTHORS,
        primary_key=(Cols.AUTHOR_ID,),
        description="Disambiguated author entities.",
        required_columns={
            Cols.AUTHOR_ID: pl.String(),
        },
        optional_columns={
            Cols.AUTHOR_NAME: pl.String(),
            Cols.ORCID: pl.String(),
            Cols.H_INDEX: pl.Int32(),
            Cols.PRODUCTIVITY: pl.Int32(),
            Cols.CITED_BY_COUNT: pl.Int64(),
        },
    ),
    TableName.AFFILIATIONS: TableSchema(
        name=TableName.AFFILIATIONS,
        primary_key=(Cols.AFFILIATION_ID,),
        description="Institutional affiliation entities.",
        required_columns={
            Cols.AFFILIATION_ID: pl.String(),
        },
        optional_columns={
            Cols.AFFILIATION_NAME: pl.String(),
            Cols.ROR: pl.String(),
            Cols.COUNTRY_CODE: pl.String(),
            Cols.CITY: pl.String(),
            Cols.LATITUDE: pl.Float64(),
            Cols.LONGITUDE: pl.Float64(),
            Cols.AFFILIATION_TYPE: pl.String(),
            Cols.PRODUCTIVITY: pl.Int32(),
            Cols.CITED_BY_COUNT: pl.Int64(),
        },
    ),
    TableName.SOURCES: TableSchema(
        name=TableName.SOURCES,
        primary_key=(Cols.SOURCE_ID,),
        description="Publication venues (journals, conferences, repositories, books).",
        required_columns={
            Cols.SOURCE_ID: pl.String(),
        },
        optional_columns={
            Cols.SOURCE_NAME: pl.String(),
            Cols.ISSN: pl.String(),
            Cols.ISSN_L: pl.String(),
            Cols.SOURCE_TYPE: pl.String(),
            Cols.PUBLISHER: pl.String(),
            Cols.COUNTRY_CODE: pl.String(),
            Cols.IS_OPEN_ACCESS: pl.Boolean(),
        },
    ),
    TableName.FIELDS: TableSchema(
        name=TableName.FIELDS,
        primary_key=(Cols.FIELD_ID,),
        description="Field, discipline, or hierarchical topic taxonomy.",
        required_columns={
            Cols.FIELD_ID: pl.String(),
            Cols.FIELD_NAME: pl.String(),
        },
        optional_columns={
            Cols.FIELD_LEVEL: pl.Int8(),
            Cols.PARENT_FIELD_ID: pl.String(),
        },
    ),
    TableName.PAPER_FIELDS: TableSchema(
        name=TableName.PAPER_FIELDS,
        primary_key=(Cols.PAPER_ID, Cols.FIELD_ID),
        description="Paper-to-field/topic assignment table.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.FIELD_ID: pl.String(),
        },
        optional_columns={
            Cols.FIELD_LEVEL: pl.Int8(),
            Cols.FIELD_SCORE: pl.Float64(),
            Cols.IS_PRIMARY: pl.Boolean(),
        },
    ),
    TableName.PAPER_SOURCES: TableSchema(
        name=TableName.PAPER_SOURCES,
        primary_key=(Cols.PAPER_ID, Cols.SOURCE_ID),
        description="Paper-to-venue assignment table.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.SOURCE_ID: pl.String(),
        },
        optional_columns={
            Cols.IS_PRIMARY: pl.Boolean(),
            Cols.IS_OPEN_ACCESS: pl.Boolean(),
        },
    ),
    TableName.PAPER_EMBEDDINGS: TableSchema(
        name=TableName.PAPER_EMBEDDINGS,
        primary_key=(Cols.PAPER_ID,),
        description="Dense vector representations per publication.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.EMBEDDING: pl.List(pl.Float32()),
        },
        optional_columns={
            Cols.EMBEDDING_MODEL: pl.String(),
        },
    ),
}


def get_table_schema(table: TableName | str) -> TableSchema:
    """Look up the canonical :class:`TableSchema` for ``table``."""
    key = table if isinstance(table, TableName) else TableName(table)
    return CANONICAL_SCHEMAS[key]


def validate_table(
    table: TableName | str,
    frame: pl.LazyFrame | pl.DataFrame | pl.Schema | Mapping[str, pl.DataType],
    *,
    strict_types: bool = False,
) -> None:
    """Validate ``frame`` against the canonical schema for ``table``."""
    get_table_schema(table).assert_valid(frame, strict_types=strict_types)


@dataclass(frozen=True, slots=True)
class ColumnMapping:
    """Declarative lazy column rename, type cast, and default mapping for any tabular input.

    Maps arbitrary source column names (e.g., ``paperid``/``doctype``, ``publication_year``,
    or custom headers) into canonical ``scisci`` column names without materializing data.
    """

    rename: Mapping[str, str] = field(default_factory=dict)
    casts: Mapping[str, pl.DataType] = field(default_factory=dict)
    defaults: Mapping[str, Any] = field(default_factory=dict)

    def resolve_column(self, canonical_name: str) -> str:
        """Return the raw source column name corresponding to ``canonical_name``, if mapped."""
        for raw, canonical in self.rename.items():
            if canonical == canonical_name:
                return raw
        return canonical_name

    def invert(self) -> dict[str, str]:
        """Return a mapping from canonical column names back to raw source column names."""
        return {canonical: raw for raw, canonical in self.rename.items()}

    def apply(self, lf: pl.LazyFrame, *, strict: bool = False) -> pl.LazyFrame:
        """Apply renames, casts, and missing-column defaults lazily to ``lf``."""
        schema = lf.collect_schema()
        existing = set(schema.names())

        active_renames: dict[str, str] = {}
        for raw, canonical in self.rename.items():
            if raw in existing:
                if raw != canonical:
                    active_renames[raw] = canonical
            elif strict:
                raise SchemaValidationError(f"mapped source column '{raw}' not found in LazyFrame")

        result = lf.rename(active_renames) if active_renames else lf
        renamed_names = set(result.collect_schema().names())

        cast_exprs: list[pl.Expr] = []
        for col, dtype in self.casts.items():
            if col in renamed_names:
                cast_exprs.append(pl.col(col).cast(dtype, strict=strict))
            elif strict and col not in self.defaults:
                raise SchemaValidationError(f"cast target column '{col}' not found in LazyFrame")

        for col, default_val in self.defaults.items():
            if col not in renamed_names:
                expr = pl.lit(default_val)
                if col in self.casts:
                    expr = expr.cast(self.casts[col], strict=strict)
                cast_exprs.append(expr.alias(col))

        if cast_exprs:
            result = result.with_columns(cast_exprs)

        return result


__all__ = [
    "CANONICAL_SCHEMAS",
    "Cols",
    "ColumnMapping",
    "SchemaValidationError",
    "TableName",
    "TableSchema",
    "get_table_schema",
    "validate_table",
]
