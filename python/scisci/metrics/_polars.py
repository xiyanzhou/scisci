"""Shared internal Polars helpers for lazy/streaming pure-Polars metric modules."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import Any, TypeAlias

import polars as pl

from scisci.io.tabular import (
    ColSpec,
    OutputPath,
    TableInput,
    finalize_output,
    is_pandas_frame,
    is_table_source,
    resolve_table_cols,
    scan_table,
    write_table,
)
from scisci.schema import Cols, SchemaValidationError

#: Any accepted table argument: files/globs/directories/paths, Arrow/pandas tables, or Polars frames.
Frame: TypeAlias = TableInput


def _to_lazy(frame: Frame) -> pl.LazyFrame:
    """Resolve any table input (path/glob/directory/Arrow/pandas/frame) to a ``LazyFrame``."""
    if isinstance(frame, pl.LazyFrame):
        return frame
    if isinstance(frame, pl.DataFrame):
        return frame.lazy()
    return scan_table(frame)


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


def _require_columns(
    frame: Frame,
    required: Iterable[str],
    *,
    table_name: str,
) -> pl.Schema:
    """Validate that ``frame`` contains all ``required`` columns and return its schema."""
    schema = _to_lazy(frame).collect_schema()
    names = set(schema.names())
    missing = [col for col in required if col not in names]
    if missing:
        raise SchemaValidationError(
            f"Table '{table_name}' missing required column(s): {missing} "
            f"(available: {sorted(names)})"
        )
    return schema


def _resolve_metric_col(
    schema: pl.Schema,
    col: str,
    *,
    table_name: str = "papers",
    default_col: str = "citation_count",
    fallback_col: str = Cols.CITED_BY_COUNT,
) -> str:
    """Resolve a metric column name, falling back from default ``citation_count`` to ``cited_by_count``."""
    names = set(schema.names())
    if col in names:
        return col
    if col == default_col and fallback_col in names:
        return fallback_col
    raise SchemaValidationError(
        f"Table '{table_name}' missing required column '{col}' (available: {sorted(names)})"
    )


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
    focus_ids: Sequence[Any] | pl.Series | Frame,
    *,
    id_dtype: pl.DataType,
    col_name: str,
) -> pl.LazyFrame:
    """Normalize a focus-ID collection/Series/table into a deduplicated 1-column ``LazyFrame``."""
    if isinstance(focus_ids, (bytes, bytearray)):
        raise TypeError(
            f"focus_paper_ids must be a sequence, table/file path, polars.Series, or "
            f"DataFrame/LazyFrame of IDs, not {type(focus_ids).__name__!r}"
        )
    if isinstance(focus_ids, pl.Series):
        return (
            pl.DataFrame({col_name: focus_ids.cast(id_dtype)})
            .lazy()
            .filter(pl.col(col_name).is_not_null())
            .unique()
        )
    if isinstance(focus_ids, (pl.LazyFrame, pl.DataFrame, str, os.PathLike)) or is_table_source(
        focus_ids
    ):
        lf = _to_lazy(focus_ids)
        schema = lf.collect_schema()
        if not schema:
            raise ValueError("focus_paper_ids frame must have at least one column")
        src_col = col_name if col_name in schema else schema.names()[0]
        return (
            lf.select(pl.col(src_col).cast(id_dtype).alias(col_name))
            .filter(pl.col(col_name).is_not_null())
            .unique()
        )
    items = [item for item in focus_ids if item is not None]
    return (
        pl.DataFrame({col_name: pl.Series(col_name, items, dtype=id_dtype)})
        .lazy()
        .unique()
    )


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
    "_resolve_metric_col",
    "_to_lazy",
    "finalize_output",
    "is_pandas_frame",
    "resolve_table_cols",
    "scan_table",
    "write_table",
]
