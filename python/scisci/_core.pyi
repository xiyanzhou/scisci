"""Type stubs for the native Rust extension module `scisci._core`."""

from __future__ import annotations

from typing import Any

def version() -> str:
    """Return the compiled Rust `scisci-py` extension version string."""
    ...

def roundtrip_u32_column(values: Any) -> Any:
    """Zero-copy Arrow C Data Interface roundtrip for a `UInt32` column."""
    ...

def roundtrip_table(table: Any) -> Any:
    """Zero-copy Arrow C Data Interface roundtrip for a tabular record batch/stream."""
    ...
