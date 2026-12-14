"""`scisci`: High-performance, low-memory Science of Science analytics library.

Built on a pure Rust core (`scisci-core`), zero-copy Arrow C Data Interface bindings
(`scisci._core`), and lazy streaming Polars execution across six equal-peer datasources:
`SciSciNetV2`, `OpenAlex`, `SemanticScholar`, `PubMed`, `WOS`, and `CustomDataset`.
"""

from __future__ import annotations

from scisci import filters, schema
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
    DATASOURCE_NAMES,
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    TableSpec,
    get_table_spec,
    validate_table,
)

__version__ = "0.1.0"

__all__ = [
    "CANONICAL_SCHEMAS",
    "DATASOURCE_NAMES",
    "Cols",
    "ColumnMapping",
    "Filter",
    "SchemaValidationError",
    "TableName",
    "TableSpec",
    "__version__",
    "doc_type",
    "expr",
    "field",
    "filters",
    "get_table_spec",
    "isin",
    "language",
    "schema",
    "source",
    "valid_abstract",
    "validate_table",
    "year",
]
