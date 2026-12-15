"""Tabular file and DataFrame I/O utilities for ``scisci``."""

from __future__ import annotations

from scisci.io.tabular import (
    ColSpec,
    OutputPath,
    TableInput,
    read_table,
    scan_table,
    write_table,
)

__all__ = [
    "ColSpec",
    "OutputPath",
    "TableInput",
    "read_table",
    "scan_table",
    "write_table",
]
