"""Canonical table names, column constants, schemas, and column mapping contracts for `scisci`.

All six supported datasources — `SciSciNetV2`, `OpenAlex`, `SemanticScholar`, `PubMed`, `WOS`,
and `CustomDataset` — are equal peers projecting into this unified Apache Arrow / Polars schema.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import polars as pl

DATASOURCE_NAMES: tuple[str, ...] = (
    "sciscinet_v2",
    "openalex",
    "semantic_scholar",
    "pubmed",
    "wos",
    "custom",
)


class SchemaValidationError(ValueError):
    """Raised when a table schema fails canonical validation."""


class TableName(StrEnum):
    """Canonical Parquet/Polars table names shared across all equal-peer datasources."""

    # Core entity tables
    PAPERS = "papers"
    AUTHORS = "authors"
    AFFILIATIONS = "affiliations"
    SOURCES = "sources"
    FIELDS = "fields"
    FUNDERS = "funders"

    # Core relational / bridge tables
    PAPER_REFS = "paper_refs"
    PAPER_AUTHOR_AFFILIATION = "paper_author_affiliation"
    PAPER_FIELDS = "paper_fields"
    PAPER_SOURCES = "paper_sources"
    PAPER_DETAILS = "paper_details"
    PAPER_ABSTRACTS = "paper_abstracts"
    PAPER_EXTERNAL_IDS = "paper_external_ids"
    AFFILIATION_ASSOCIATIONS = "affiliation_associations"

    # SciSciNet-v2 precomputed metric tables
    NORMALIZED_CITATIONS = "normalized_citations"
    HIT_PAPERS = "hit_papers"

    # SciSciNet-v2 external linkage and metadata tables
    LINK_NIH = "link_nih"
    NIH_METADATA = "nih_metadata"
    LINK_NSF = "link_nsf"
    NSF_METADATA = "nsf_metadata"
    LINK_PATENTS = "link_patents"
    PATENTS_METADATA = "patents_metadata"
    LINK_CLINICALTRIALS = "link_clinicaltrials"
    CLINICALTRIALS_METADATA = "clinicaltrials_metadata"
    LINK_NEWSFEED = "link_newsfeed"
    NEWSFEED_METADATA = "newsfeed_metadata"
    LINK_TWITTER = "link_twitter"
    TWITTER_METADATA = "twitter_metadata"
    LINK_NOBELLAUREATES = "link_nobellaureates"


class Cols:
    """Canonical column name constants used across schemas, filters, metrics, and networks."""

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

    # Paper precomputed citation and impact columns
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

    # Paper bibliographic details and external IDs
    VOLUME = "volume"
    ISSUE = "issue"
    FIRST_PAGE = "first_page"
    LAST_PAGE = "last_page"
    PMID = "pmid"
    PMCID = "pmcid"
    ARXIV_ID = "arxiv_id"
    WOS_UID = "wos_uid"
    S2_CORPUS_ID = "s2_corpus_id"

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
    AVERAGE_C10 = "average_c10"
    AVERAGE_LOGC10 = "average_logc10"

    # Affiliation columns
    AFFILIATION_ID = "affiliation_id"
    AFFILIATION_NAME = "affiliation_name"
    ASSOCIATED_AFFILIATION_ID = "associated_affiliation_id"
    RELATIONSHIP = "relationship"
    ROR = "ror"
    COUNTRY_CODE = "country_code"
    AFFILIATION_TYPE = "affiliation_type"

    # Source / venue columns
    SOURCE_ID = "source_id"
    SOURCE_NAME = "source_name"
    ISSN = "issn"
    ISSN_L = "issn_l"
    SOURCE_TYPE = "source_type"
    PUBLISHER = "publisher"
    IS_PRIMARY = "is_primary"

    # Field / OpenAlex hierarchical topic columns (domain -> field -> subfield -> topic)
    FIELD_ID = "field_id"
    FIELD_NAME = "field_name"
    FIELD_LEVEL = "field_level"
    FIELD_SCORE = "score"
    PARENT_FIELD_ID = "parent_field_id"
    DOMAIN_ID = "domain_id"
    DOMAIN_NAME = "domain_name"
    SUBFIELD_ID = "subfield_id"
    SUBFIELD_NAME = "subfield_name"
    TOPIC_ID = "topic_id"
    TOPIC_NAME = "topic_name"

    # Funder columns
    FUNDER_ID = "funder_id"
    FUNDER_NAME = "funder_name"

    # Linkage identifier columns
    GRANT_ID = "grant_id"
    PATENT_ID = "patent_id"
    NCT_ID = "nct_id"
    NEWS_ID = "news_id"
    TWEET_ID = "tweet_id"
    LAUREATE_ID = "laureate_id"


def _dtype_compatible(expected: pl.DataType, actual: pl.DataType) -> bool:
    """Check whether `actual` is compatible with `expected` (allowing compatible integer/float widths)."""
    if expected == actual:
        return True
    if expected.is_integer() and actual.is_integer():
        return True
    if expected.is_float() and actual.is_float():
        return True
    if expected == pl.String and actual in (pl.String, pl.Categorical):
        return True
    return False


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Schema specification for a canonical `scisci` table."""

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
        """Validate a Polars schema against this table specification, returning error messages."""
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
            elif not _dtype_compatible(expected_dtype, actual_dtype):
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
            elif not _dtype_compatible(expected_dtype, actual_dtype):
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
        """Raise :class:`SchemaValidationError` if `frame` does not satisfy this specification."""
        if isinstance(frame, pl.LazyFrame):
            schema: Mapping[str, pl.DataType] = frame.collect_schema()
        elif isinstance(frame, pl.DataFrame):
            schema = frame.schema
        else:
            schema = frame
        errors = self.validate_schema(schema, strict_types=strict_types)
        if errors:
            raise SchemaValidationError("; ".join(errors))


CANONICAL_SCHEMAS: dict[TableName, TableSpec] = {
    TableName.PAPERS: TableSpec(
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
            Cols.PUBLICATION_DATE: pl.Date(),
            Cols.DOC_TYPE: pl.String(),
            Cols.LANGUAGE: pl.String(),
            Cols.IS_RETRACTED: pl.Boolean(),
            Cols.IS_OPEN_ACCESS: pl.Boolean(),
            Cols.CITED_BY_COUNT: pl.Int64(),
            Cols.REFERENCE_COUNT: pl.Int64(),
            Cols.TEAM_SIZE: pl.Int32(),
            Cols.INSTITUTION_COUNT: pl.Int32(),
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
            Cols.VALID_ABSTRACT: pl.Boolean(),
        },
    ),
    TableName.AUTHORS: TableSpec(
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
            Cols.AVERAGE_C10: pl.Float64(),
            Cols.AVERAGE_LOGC10: pl.Float64(),
        },
    ),
    TableName.AFFILIATIONS: TableSpec(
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
            Cols.AFFILIATION_TYPE: pl.String(),
            Cols.PRODUCTIVITY: pl.Int32(),
            Cols.CITED_BY_COUNT: pl.Int64(),
        },
    ),
    TableName.SOURCES: TableSpec(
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
    TableName.FIELDS: TableSpec(
        name=TableName.FIELDS,
        primary_key=(Cols.FIELD_ID,),
        description="Field and OpenAlex hierarchical topic taxonomy (domain -> field -> subfield -> topic).",
        required_columns={
            Cols.FIELD_ID: pl.String(),
            Cols.FIELD_NAME: pl.String(),
        },
        optional_columns={
            Cols.FIELD_LEVEL: pl.Int8(),
            Cols.PARENT_FIELD_ID: pl.String(),
            Cols.DOMAIN_ID: pl.String(),
            Cols.DOMAIN_NAME: pl.String(),
            Cols.SUBFIELD_ID: pl.String(),
            Cols.SUBFIELD_NAME: pl.String(),
            Cols.TOPIC_ID: pl.String(),
            Cols.TOPIC_NAME: pl.String(),
        },
    ),
    TableName.FUNDERS: TableSpec(
        name=TableName.FUNDERS,
        primary_key=(Cols.FUNDER_ID,),
        description="Research funding agencies.",
        required_columns={
            Cols.FUNDER_ID: pl.String(),
        },
        optional_columns={
            Cols.FUNDER_NAME: pl.String(),
            Cols.COUNTRY_CODE: pl.String(),
            Cols.ROR: pl.String(),
        },
    ),
    TableName.PAPER_REFS: TableSpec(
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
    TableName.PAPER_AUTHOR_AFFILIATION: TableSpec(
        name=TableName.PAPER_AUTHOR_AFFILIATION,
        primary_key=(Cols.PAPER_ID, Cols.AUTHOR_ID, Cols.AFFILIATION_ID),
        description="Paper-author-affiliation incidence table.",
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
    TableName.PAPER_FIELDS: TableSpec(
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
    TableName.PAPER_SOURCES: TableSpec(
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
    TableName.PAPER_DETAILS: TableSpec(
        name=TableName.PAPER_DETAILS,
        primary_key=(Cols.PAPER_ID,),
        description="Extended bibliographic pagination and issue metadata.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
        },
        optional_columns={
            Cols.VOLUME: pl.String(),
            Cols.ISSUE: pl.String(),
            Cols.FIRST_PAGE: pl.String(),
            Cols.LAST_PAGE: pl.String(),
        },
    ),
    TableName.PAPER_ABSTRACTS: TableSpec(
        name=TableName.PAPER_ABSTRACTS,
        primary_key=(Cols.PAPER_ID,),
        description="Paper titles and reconstructed plain-text abstracts.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
        },
        optional_columns={
            Cols.TITLE: pl.String(),
            Cols.ABSTRACT: pl.String(),
        },
    ),
    TableName.PAPER_EXTERNAL_IDS: TableSpec(
        name=TableName.PAPER_EXTERNAL_IDS,
        primary_key=(Cols.PAPER_ID,),
        description="Crosswalk between canonical paper IDs and external registries (DOI, PMID, PMCID, arXiv, WOS, S2).",
        required_columns={
            Cols.PAPER_ID: pl.String(),
        },
        optional_columns={
            Cols.DOI: pl.String(),
            Cols.PMID: pl.String(),
            Cols.PMCID: pl.String(),
            Cols.ARXIV_ID: pl.String(),
            Cols.WOS_UID: pl.String(),
            Cols.S2_CORPUS_ID: pl.Int64(),
        },
    ),
    TableName.AFFILIATION_ASSOCIATIONS: TableSpec(
        name=TableName.AFFILIATION_ASSOCIATIONS,
        primary_key=(Cols.AFFILIATION_ID, Cols.ASSOCIATED_AFFILIATION_ID),
        description="Parent/child/related affiliation hierarchy.",
        required_columns={
            Cols.AFFILIATION_ID: pl.String(),
            Cols.ASSOCIATED_AFFILIATION_ID: pl.String(),
        },
        optional_columns={
            Cols.RELATIONSHIP: pl.String(),
        },
    ),
    TableName.NORMALIZED_CITATIONS: TableSpec(
        name=TableName.NORMALIZED_CITATIONS,
        primary_key=(Cols.PAPER_ID, Cols.FIELD_ID),
        description="Precomputed field-year normalized citation counts (e.g., SciSciNet-v2 level 0/1).",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.FIELD_ID: pl.String(),
            Cols.NORMALIZED_CITATIONS: pl.Float64(),
        },
        optional_columns={
            Cols.YEAR: pl.Int16(),
            Cols.FIELD_LEVEL: pl.Int8(),
        },
    ),
    TableName.HIT_PAPERS: TableSpec(
        name=TableName.HIT_PAPERS,
        primary_key=(Cols.PAPER_ID, Cols.FIELD_ID),
        description="Precomputed top-1%/5%/10% hit-paper indicators by field and year.",
        required_columns={
            Cols.PAPER_ID: pl.String(),
            Cols.FIELD_ID: pl.String(),
        },
        optional_columns={
            Cols.YEAR: pl.Int16(),
            Cols.FIELD_LEVEL: pl.Int8(),
            Cols.HIT_1PCT: pl.Boolean(),
            Cols.HIT_5PCT: pl.Boolean(),
            Cols.HIT_10PCT: pl.Boolean(),
        },
    ),
    TableName.LINK_NIH: TableSpec(
        name=TableName.LINK_NIH,
        primary_key=(Cols.PAPER_ID, Cols.GRANT_ID),
        description="SciSciNet-v2 paper-to-NIH grant linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.GRANT_ID: pl.String()},
    ),
    TableName.NIH_METADATA: TableSpec(
        name=TableName.NIH_METADATA,
        primary_key=(Cols.GRANT_ID,),
        description="NIH grant metadata.",
        required_columns={Cols.GRANT_ID: pl.String()},
    ),
    TableName.LINK_NSF: TableSpec(
        name=TableName.LINK_NSF,
        primary_key=(Cols.PAPER_ID, Cols.GRANT_ID),
        description="SciSciNet-v2 paper-to-NSF grant linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.GRANT_ID: pl.String()},
    ),
    TableName.NSF_METADATA: TableSpec(
        name=TableName.NSF_METADATA,
        primary_key=(Cols.GRANT_ID,),
        description="NSF award metadata.",
        required_columns={Cols.GRANT_ID: pl.String()},
    ),
    TableName.LINK_PATENTS: TableSpec(
        name=TableName.LINK_PATENTS,
        primary_key=(Cols.PAPER_ID, Cols.PATENT_ID),
        description="SciSciNet-v2 paper-to-patent citation linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.PATENT_ID: pl.String()},
    ),
    TableName.PATENTS_METADATA: TableSpec(
        name=TableName.PATENTS_METADATA,
        primary_key=(Cols.PATENT_ID,),
        description="Patent metadata.",
        required_columns={Cols.PATENT_ID: pl.String()},
    ),
    TableName.LINK_CLINICALTRIALS: TableSpec(
        name=TableName.LINK_CLINICALTRIALS,
        primary_key=(Cols.PAPER_ID, Cols.NCT_ID),
        description="SciSciNet-v2 paper-to-ClinicalTrials.gov linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.NCT_ID: pl.String()},
    ),
    TableName.CLINICALTRIALS_METADATA: TableSpec(
        name=TableName.CLINICALTRIALS_METADATA,
        primary_key=(Cols.NCT_ID,),
        description="Clinical trial metadata.",
        required_columns={Cols.NCT_ID: pl.String()},
    ),
    TableName.LINK_NEWSFEED: TableSpec(
        name=TableName.LINK_NEWSFEED,
        primary_key=(Cols.PAPER_ID, Cols.NEWS_ID),
        description="SciSciNet-v2 paper-to-news mention linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.NEWS_ID: pl.String()},
    ),
    TableName.NEWSFEED_METADATA: TableSpec(
        name=TableName.NEWSFEED_METADATA,
        primary_key=(Cols.NEWS_ID,),
        description="News mention metadata.",
        required_columns={Cols.NEWS_ID: pl.String()},
    ),
    TableName.LINK_TWITTER: TableSpec(
        name=TableName.LINK_TWITTER,
        primary_key=(Cols.PAPER_ID, Cols.TWEET_ID),
        description="SciSciNet-v2 paper-to-social-media mention linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.TWEET_ID: pl.String()},
    ),
    TableName.TWITTER_METADATA: TableSpec(
        name=TableName.TWITTER_METADATA,
        primary_key=(Cols.TWEET_ID,),
        description="Social-media mention metadata.",
        required_columns={Cols.TWEET_ID: pl.String()},
    ),
    TableName.LINK_NOBELLAUREATES: TableSpec(
        name=TableName.LINK_NOBELLAUREATES,
        primary_key=(Cols.PAPER_ID, Cols.LAUREATE_ID),
        description="SciSciNet-v2 Nobel laureate publication linkage.",
        required_columns={Cols.PAPER_ID: pl.String(), Cols.LAUREATE_ID: pl.String()},
        optional_columns={Cols.AUTHOR_ID: pl.String()},
    ),
}


def get_table_spec(table: TableName | str) -> TableSpec:
    """Look up the canonical :class:`TableSpec` for `table`."""
    key = table if isinstance(table, TableName) else TableName(table)
    return CANONICAL_SCHEMAS[key]


def validate_table(
    table: TableName | str,
    frame: pl.LazyFrame | pl.DataFrame | pl.Schema | Mapping[str, pl.DataType],
    *,
    strict_types: bool = False,
) -> None:
    """Validate `frame` against the canonical schema for `table`."""
    get_table_spec(table).assert_valid(frame, strict_types=strict_types)


@dataclass(frozen=True, slots=True)
class ColumnMapping:
    """Declarative lazy column rename, type cast, and default mapping for any datasource.

    Maps source-specific column names (e.g., SciSciNet-v2 `paperid`/`doctype`, OpenAlex
    `id`/`publication_year`, or arbitrary `CustomDataset` headers) into canonical `scisci`
    column names without materializing data.
    """

    rename: Mapping[str, str] = field(default_factory=dict)
    casts: Mapping[str, pl.DataType] = field(default_factory=dict)
    defaults: Mapping[str, Any] = field(default_factory=dict)

    def resolve_column(self, canonical_name: str) -> str:
        """Return the raw source column name corresponding to `canonical_name`, if mapped."""
        for raw, canonical in self.rename.items():
            if canonical == canonical_name:
                return raw
        return canonical_name

    def invert(self) -> dict[str, str]:
        """Return a mapping from canonical column names back to raw source column names."""
        return {canonical: raw for raw, canonical in self.rename.items()}

    def apply(self, lf: pl.LazyFrame, *, strict: bool = False) -> pl.LazyFrame:
        """Apply renames, casts, and missing-column defaults lazily to `lf`."""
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
            elif strict:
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
    "DATASOURCE_NAMES",
    "Cols",
    "ColumnMapping",
    "SchemaValidationError",
    "TableName",
    "TableSpec",
    "get_table_spec",
    "validate_table",
]
