"""Internal Polars <-> Arrow C Data Interface bridge helpers for ``scisci``.

Provides streaming column-projection collection, ID-series normalization, column-name
resolution, and zero-copy Arrow table wrapping shared by ``scisci.metrics`` and
``scisci.networks``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeAlias, TypedDict

import polars as pl

from scisci.io.tabular import (
    OutputPath,
    PathLikeStr,
    TableInput,
    finalize_output,
    is_table_source,
    scan_table,
    write_table,
)
from scisci.schema import SchemaValidationError

#: Any accepted table argument: files/globs/directories/paths, Arrow/pandas tables, or Polars frames.
Frame: TypeAlias = TableInput
IdInput: TypeAlias = Sequence[Any] | pl.Series | PathLikeStr | Frame


class ConvergenceMeta(TypedDict):
    """Convergence metadata for iterative spectral and diffusion kernels."""

    converged: bool
    iterations: int


class ComponentsMeta(TypedDict):
    """Summary metadata for connected-components decomposition."""

    num_components: int


class LouvainMeta(TypedDict):
    """Summary metadata for Louvain community detection."""

    num_communities: int
    modularity: float
    levels: int


class ClusteringMeta(TypedDict):
    """Global and average clustering coefficient summary metadata."""

    global_transitivity: float
    average_clustering: float | None
    average_clustering_deg_ge2: float | None


class KCoreMeta(TypedDict):
    """Summary metadata for k-core decomposition."""

    max_core: int


def _get_core() -> Any:
    """Import and return the compiled Rust extension module ``scisci._core``."""
    try:
        from scisci import _core
    except ImportError as exc:
        raise ImportError(
            "Native Rust extension 'scisci._core' is not available. "
            "Build it with `maturin develop --release` or install a prebuilt wheel."
        ) from exc
    return _core


def _to_lazy(frame: Frame) -> pl.LazyFrame:
    """Resolve any table input (path/glob/directory/Arrow/pandas/frame) to a ``LazyFrame``."""
    if isinstance(frame, pl.LazyFrame):
        return frame
    if isinstance(frame, pl.DataFrame):
        return frame.lazy()
    return scan_table(frame)


def _schema_of(frame: Frame) -> pl.Schema:
    """Return the Polars schema of ``frame`` without scanning rows."""
    if isinstance(frame, pl.DataFrame):
        return frame.schema
    if isinstance(frame, pl.LazyFrame):
        return frame.collect_schema()
    return scan_table(frame).collect_schema()


def _require_columns(
    frame: Frame,
    required: Iterable[str],
    *,
    table_name: str,
) -> pl.Schema:
    """Validate that ``frame`` contains all ``required`` columns and return its schema."""
    schema = _schema_of(frame)
    names = set(schema.names())
    missing = [col for col in required if col not in names]
    if missing:
        raise SchemaValidationError(
            f"Table '{table_name}' missing required column(s): {missing} "
            f"(available: {sorted(names)})"
        )
    return schema


def _resolve_column(
    schema: pl.Schema,
    col: str,
    *,
    default_col: str,
    fallbacks: Sequence[str],
    table_name: str,
) -> str:
    """Resolve ``col`` in ``schema``, trying ``fallbacks`` only when ``col == default_col``."""
    names = set(schema.names())
    if col in names:
        return col
    if col == default_col:
        for fb in fallbacks:
            if fb in names:
                return fb
    raise SchemaValidationError(
        f"Table '{table_name}' missing required column '{col}' (available: {sorted(names)})"
    )


def _collect_columns(
    frame: Frame,
    cols: Sequence[str],
    *,
    non_null: Sequence[str] = (),
    table_name: str = "table",
) -> pl.DataFrame:
    """Project only ``cols``, drop nulls on ``non_null``, and stream-collect if lazy.

    For eager ``DataFrame`` inputs with no nulls in ``non_null``, avoids copying column
    buffers so the resulting ``Series`` pass zero-copy into ``scisci._core``.
    """
    unique_cols = list(dict.fromkeys(cols))
    non_null_cols = list(dict.fromkeys(non_null))
    if not isinstance(frame, (pl.LazyFrame, pl.DataFrame)):
        frame = scan_table(frame)
    _require_columns(frame, (*unique_cols, *non_null_cols), table_name=table_name)

    if isinstance(frame, pl.DataFrame):
        df = frame.select(unique_cols)
        if non_null_cols and any(df[c].null_count() > 0 for c in non_null_cols):
            df = df.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in non_null_cols))
        return df

    lf = frame.select(unique_cols)
    if non_null_cols:
        lf = lf.filter(pl.all_horizontal(pl.col(c).is_not_null() for c in non_null_cols))
    return lf.collect(engine="streaming")


def _extract_id_series(
    ids: IdInput,
    *,
    id_dtype: pl.DataType,
    col_name: str,
    param_name: str = "focus_paper_ids",
) -> pl.Series:
    """Normalize an ID collection, table file, ``Series``, or frame into a non-null series."""
    if isinstance(ids, (bytes, bytearray)):
        raise TypeError(
            f"{param_name} must be a sequence, table/file path, polars.Series, or "
            f"DataFrame/LazyFrame of IDs, not {type(ids).__name__!r}"
        )

    if isinstance(ids, pl.Series):
        s = ids.drop_nulls()
        if id_dtype != pl.Null and s.dtype != id_dtype:
            s = s.cast(id_dtype)
        return s.alias(col_name)

    if isinstance(ids, pl.DataFrame):
        schema = ids.schema
        if not schema:
            raise ValueError(f"{param_name} frame must have at least one column")
        src_col = col_name if col_name in schema else schema.names()[0]
        s = ids[src_col].drop_nulls()
        if id_dtype != pl.Null and s.dtype != id_dtype:
            s = s.cast(id_dtype)
        return s.alias(col_name)

    if isinstance(ids, (pl.LazyFrame, str, os.PathLike)) or is_table_source(ids):
        frame = _to_lazy(ids)
        schema = frame.collect_schema()
        if not schema:
            raise ValueError(f"{param_name} frame must have at least one column")
        src_col = col_name if col_name in schema else schema.names()[0]
        expr = pl.col(src_col).cast(id_dtype) if id_dtype != pl.Null else pl.col(src_col)
        df = (
            frame.select(expr.alias(col_name))
            .filter(pl.col(col_name).is_not_null())
            .collect(engine="streaming")
        )
        return df[col_name]

    items = [item for item in ids if item is not None]
    if id_dtype != pl.Null:
        return pl.Series(col_name, items, dtype=id_dtype)
    return pl.Series(col_name, items)


def _parse_vector_column(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Parse a text vector column (JSON ``[1.0, 2.0]`` or ``1.0,2.0``) into ``List(Float64)``.

    Embeddings stored in CSV/TSV files round-trip as strings; the Rust kernels need a
    numeric list, so this coercion runs only when ``col`` is actually a ``String`` column.
    """
    if col not in df.columns or df.schema[col] != pl.String:
        return df
    text = pl.col(col).str.strip_chars()
    elements = pl.element().str.strip_chars().cast(pl.Float64)
    return df.with_columns(
        pl.when(text.is_not_null() & (text != ""))
        .then(text.str.strip_chars("[]").str.split(",").list.eval(elements))
        .otherwise(None)
        .alias(col)
    )


def _to_df(table: Any, rename: Mapping[str, str] | None = None) -> pl.DataFrame:
    """Wrap a ``pyo3_arrow.PyTable`` zero-copy as a Polars ``DataFrame`` with optional renames."""
    df = pl.DataFrame(table)
    if rename:
        active = {old: new for old, new in rename.items() if old != new and old in df.columns}
        if active:
            df = df.rename(active)
    return df


__all__ = [
    "ClusteringMeta",
    "ComponentsMeta",
    "ConvergenceMeta",
    "Frame",
    "IdInput",
    "KCoreMeta",
    "LouvainMeta",
    "OutputPath",
    "TableInput",
    "_collect_columns",
    "_extract_id_series",
    "_get_core",
    "_parse_vector_column",
    "_require_columns",
    "_resolve_column",
    "_schema_of",
    "_to_df",
    "_to_lazy",
    "finalize_output",
    "scan_table",
    "write_table",
]
