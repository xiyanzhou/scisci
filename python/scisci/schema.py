"""Default column name constants and validation error for ``scisci``."""

from __future__ import annotations


class SchemaValidationError(ValueError):
    """Raised when an input table is missing a required column."""


class Cols:
    """Default column name constants used by ``scisci`` functions."""

    # Paper columns
    PAPER_ID = "paper_id"
    YEAR = "year"
    PUBLICATION_DATE = "publication_date"
    DOC_TYPE = "doc_type"
    CITED_BY_COUNT = "cited_by_count"
    TEAM_SIZE = "team_size"
    NORMALIZED_CITATIONS = "normalized_citations"
    EMBEDDING = "embedding"

    # Citation edge columns
    CITING_PAPER_ID = "citing_paper_id"
    CITED_PAPER_ID = "cited_paper_id"
    CITING_YEAR = "citing_year"
    CITED_YEAR = "cited_year"

    # Author and authorship columns
    AUTHOR_ID = "author_id"
    AUTHOR_POSITION = "author_position"
    IS_CORRESPONDING = "is_corresponding"
    PRODUCTIVITY = "productivity"

    # Affiliation and geography columns
    AFFILIATION_ID = "affiliation_id"
    COUNTRY_CODE = "country_code"
    LATITUDE = "latitude"
    LONGITUDE = "longitude"

    # Venue and field columns
    SOURCE_ID = "source_id"
    FIELD_ID = "field_id"


__all__ = [
    "Cols",
    "SchemaValidationError",
]
