"""Tabular file I/O and text normalization utilities for ``scisci``."""

from __future__ import annotations

from scisci.io.tabular import (
    ColSpec,
    OutputPath,
    PathLikeStr,
    TableInput,
    finalize_output,
    is_pandas_frame,
    is_table_source,
    read_table,
    resolve_table_cols,
    scan_table,
    write_table,
)
from scisci.io.text import (
    normalize_doi,
    normalize_doi_expr,
    reconstruct_abstract_expr,
    reconstruct_abstract_inverted_index,
)

__all__ = [
    "ColSpec",
    "OutputPath",
    "PathLikeStr",
    "TableInput",
    "finalize_output",
    "is_pandas_frame",
    "is_table_source",
    "normalize_doi",
    "normalize_doi_expr",
    "read_table",
    "reconstruct_abstract_expr",
    "reconstruct_abstract_inverted_index",
    "resolve_table_cols",
    "scan_table",
    "write_table",
]
