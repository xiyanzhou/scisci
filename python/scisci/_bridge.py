"""Internal Polars <-> Arrow C Data Interface bridge helpers for ``scisci``.

Provides streaming column-projection collection, ID-series normalization, column-name
resolution, and zero-copy Arrow table wrapping shared by ``scisci.metrics`` and
``scisci.networks``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeAlias, TypedDict

import polars as pl

from scisci.schema import SchemaValidationError

Frame: TypeAlias = pl.LazyFrame | pl.DataFrame
IdInput: TypeAlias = Sequence[Any] | pl.Series | Frame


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
    """Convert a Polars ``DataFrame`` or ``LazyFrame`` to a ``LazyFrame``."""
    if isinstance(frame, pl.LazyFrame):
        return frame
    if isinstance(frame, pl.DataFrame):
        return frame.lazy()
    raise TypeError(
        f"Expected polars.LazyFrame or polars.DataFrame, got {type(frame).__name__!r}"
    )


def _schema_of(frame: Frame) -> pl.Schema:
    """Return the Polars schema of ``frame`` without scanning rows."""
    if isinstance(frame, pl.DataFrame):
        return frame.schema
    if isinstance(frame, pl.LazyFrame):
        return frame.collect_schema()
    raise TypeError(
        f"Expected polars.LazyFrame or polars.DataFrame, got {type(frame).__name__!r}"
    )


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
    """Normalize a sequence, ``Series``, or ``Frame`` of IDs into a non-null ``pl.Series``."""
    if isinstance(ids, (str, bytes, bytearray)):
        raise TypeError(
            f"{param_name} must be a sequence, polars.Series, or DataFrame/LazyFrame of IDs, "
            f"not {type(ids).__name__!r}"
        )

    if isinstance(ids, (pl.LazyFrame, pl.DataFrame)):
        schema = _schema_of(ids)
        if not schema:
            raise ValueError(f"{param_name} frame must have at least one column")
        src_col = col_name if col_name in schema else schema.names()[0]
        if isinstance(ids, pl.DataFrame):
            s = ids[src_col].drop_nulls()
            if id_dtype != pl.Null and s.dtype != id_dtype:
                s = s.cast(id_dtype)
            return s.alias(col_name)
        expr = pl.col(src_col).cast(id_dtype) if id_dtype != pl.Null else pl.col(src_col)
        df = (
            ids.select(expr.alias(col_name))
            .filter(pl.col(col_name).is_not_null())
            .collect(engine="streaming")
        )
        return df[col_name]

    if isinstance(ids, pl.Series):
        s = ids.drop_nulls()
        if id_dtype != pl.Null and s.dtype != id_dtype:
            s = s.cast(id_dtype)
        return s.alias(col_name)

    items = [item for item in ids if item is not None]
    if id_dtype != pl.Null:
        return pl.Series(col_name, items, dtype=id_dtype)
    return pl.Series(col_name, items)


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
    "_collect_columns",
    "_extract_id_series",
    "_get_core",
    "_require_columns",
    "_resolve_column",
    "_schema_of",
    "_to_df",
    "_to_lazy",
]
