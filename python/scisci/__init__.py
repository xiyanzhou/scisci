"""`scisci`: High-performance, low-memory Science of Science analytics library.

Built on a minimal-dependency pure Rust core (`scisci-core`), zero-copy Apache Arrow
C Data Interface bindings (`scisci._core`), and a general-purpose, datasource-agnostic
Polars `LazyFrame` + streaming engine (`Dataset` / `TableSpec`).
"""

from __future__ import annotations

from scisci import filters, io, metrics, networks, schema
from scisci.dataset import Dataset, TableSpec
from scisci.filters import (
    Filter,
    doc_type,
    expr,
    field,
    isin,
    language,
    source,
    valid_abstract,
    year,
)
from scisci.schema import (
    CANONICAL_SCHEMAS,
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    TableSchema,
    get_table_schema,
    validate_table,
)

__version__ = "0.1.0"

__all__ = [
    "CANONICAL_SCHEMAS",
    "Cols",
    "ColumnMapping",
    "Dataset",
    "Filter",
    "SchemaValidationError",
    "TableName",
    "TableSchema",
    "TableSpec",
    "__version__",
    "doc_type",
    "expr",
    "field",
    "filters",
    "get_table_schema",
    "io",
    "isin",
    "language",
    "metrics",
    "networks",
    "schema",
    "source",
    "valid_abstract",
    "validate_table",
    "year",
]
