"""Tabular file I/O and text normalization utilities for ``scisci``."""

from __future__ import annotations

from scisci.io.tabular import (
    OutputPath,
    PathLikeStr,
    TableInput,
    finalize_output,
    is_table_source,
    read_table,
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
    "OutputPath",
    "PathLikeStr",
    "TableInput",
    "finalize_output",
    "is_table_source",
    "normalize_doi",
    "normalize_doi_expr",
    "read_table",
    "reconstruct_abstract_expr",
    "reconstruct_abstract_inverted_index",
    "scan_table",
    "write_table",
]
