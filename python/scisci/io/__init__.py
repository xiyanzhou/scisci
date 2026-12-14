"""Direct tabular file/DataFrame I/O and lightweight text normalization for `scisci`.

The tabular helpers let every metric and network function work purely in terms of files:
:func:`scan_table` resolves a path, glob, directory, list of paths, Polars frame,
PyArrow table/dataset, or pandas / Arrow C stream / DataFrame-interchange table to a
``polars.LazyFrame``; :func:`read_table` collects it; :func:`write_table` writes a table
with the format chosen by suffix; and :func:`finalize_output` implements the shared
``output=`` behaviour of the public API.
"""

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
