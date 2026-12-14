"""``scisci``: Science of Science metrics and sparse citation-network analysis.

Computes scientometric indicators and graph metrics directly on tabular files
(Parquet, CSV, TSV, Arrow IPC/Feather, NDJSON/JSONL, globs, directories) or in-memory
Polars, PyArrow, and pandas tables with explicit column names, with optional direct
file output via ``output=``.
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
from scisci.io.tabular import (
    OutputPath,
    TableInput,
    read_table,
    scan_table,
    write_table,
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
    "OutputPath",
    "SchemaValidationError",
    "TableInput",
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
    "read_table",
    "scan_table",
    "schema",
    "source",
    "valid_abstract",
    "validate_table",
    "write_table",
    "year",
]
