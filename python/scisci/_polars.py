"""Shared internal Polars helpers for lazy/streaming pure-Polars metric modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import polars as pl

from scisci._bridge import (
    ColSpec,
    Frame,
    IdInput,
    OutputPath,
    TableInput,
    _normalize_id_input,
    _require_columns,
    _resolve_citation_col,
    _to_lazy,
    finalize_output,
    is_pandas_frame,
    resolve_table_cols,
    scan_table,
    write_table,
)


def _preserve_frame_type(
    result: pl.LazyFrame,
    *inputs: Any,
    output: OutputPath | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Return a lazy result when any input is lazy, else stream-collect (and write ``output``).

    Laziness rule: a ``polars.LazyFrame`` input keeps the result lazy (the output file is
    still written eagerly when ``output`` is given); a ``pandas.DataFrame`` input returns a
    ``pandas.DataFrame`` after writing ``output``; every other input form (``DataFrame``,
    PyArrow table, file path, glob, directory, or list of paths) yields an eager
    ``polars.DataFrame`` collected with the streaming engine.
    """
    if any(isinstance(inp, pl.LazyFrame) for inp in inputs):
        if output is not None:
            df = write_table(result, output)
            return df.lazy()
        return result
    df = result.collect(engine="streaming")
    return finalize_output(df, output, inputs=inputs)


def _over(expr: pl.Expr, group_cols: Sequence[str]) -> pl.Expr:
    """Apply ``expr.over(group_cols)`` when ``group_cols`` is non-empty, else leave global."""
    if group_cols:
        return expr.over(list(group_cols))
    return expr


def _format_hit_col_name(percentile: float) -> str:
    """Format a top-percentile threshold (e.g. ``0.01``) into a canonical column name (``hit_1pct``)."""
    pct = percentile * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return f"hit_{rounded}pct"
    return f"hit_{pct:g}pct"


def _focus_ids_lazy(
    focus_ids: IdInput,
    *,
    id_dtype: pl.DataType,
    col_name: str,
    param_name: str = "focus_paper_ids",
) -> pl.LazyFrame:
    """Normalize a focus-ID collection/Series/table into a deduplicated 1-column ``LazyFrame``."""
    out = _normalize_id_input(
        focus_ids,
        id_dtype=id_dtype,
        col_name=col_name,
        param_name=param_name,
    )
    if isinstance(out, pl.Series):
        return out.to_frame(col_name).lazy().unique()
    return out.unique()


__all__ = [
    "ColSpec",
    "Frame",
    "OutputPath",
    "TableInput",
    "_focus_ids_lazy",
    "_format_hit_col_name",
    "_over",
    "_preserve_frame_type",
    "_require_columns",
    "_resolve_citation_col",
    "_to_lazy",
    "finalize_output",
    "is_pandas_frame",
    "resolve_table_cols",
    "scan_table",
    "write_table",
]
