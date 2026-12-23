"""Internal Polars <-> Arrow C Data Interface bridge helpers for ``scisci``.

Provides streaming column-projection collection, ID-series normalization, column-name
resolution, multi-table ``ColSpec`` resolution, shared Polars join/collection helpers,
and zero-copy Arrow table wrapping across ``scisci`` modules.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, TypeAlias, TypedDict

import polars as pl

from scisci.io.tabular import (
    ColSpec,
    OutputPath,
    PathLikeStr,
    TableInput,
    _is_1d_array_like,
    _is_pandas_1d,
    finalize_output,
    is_pandas_frame,
    is_table_source,
    read_table,
    resolve_table_cols,
    scan_table,
    write_table,
)
from scisci.schema import Cols, SchemaValidationError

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


def _resolve_citation_col(
    schema: pl.Schema,
    col: str = "citation_count",
    *,
    table_name: str = "papers",
) -> str:
    """Resolve a citation column name, falling back from ``citation_count`` to ``cited_by_count``."""
    return _resolve_column(
        schema,
        col,
        default_col="citation_count",
        fallbacks=(Cols.CITED_BY_COUNT,),
        table_name=table_name,
    )


def _resolve_active_cols(
    col_spec: ColSpec,
    tables: Sequence[tuple[str, Any]],
    *,
    default: str = Cols.PAPER_ID,
    aliases: Mapping[str, Sequence[str]] | None = None,
    infer_trailing_from_schema: bool = False,
) -> dict[str, str]:
    """Resolve a ``ColSpec`` across a mix of required and optional ``(table_name, table)`` pairs.

    Supports:
    - ``str``: applied uniformly to every table name.
    - ``Mapping[str, str]``: looks up each table name (or any alias in ``aliases``), falling
      back to ``default``.
    - ``Sequence[str]``: matches active (non-``None``) tables first, then full ``tables``
      length; when ``infer_trailing_from_schema=True`` and a 2-tuple is supplied for 3 active
      tables, the third table's column is inferred from whichever of the first two columns
      exists in its schema.
    """
    all_names = [name for name, _ in tables]
    if isinstance(col_spec, str):
        return dict.fromkeys(all_names, col_spec)

    if isinstance(col_spec, Mapping):
        if aliases:
            normalized = dict(col_spec)
            for canonical, alt_names in aliases.items():
                if canonical not in normalized:
                    for alt in alt_names:
                        if alt in normalized:
                            normalized[canonical] = normalized[alt]
                            break
            col_spec = normalized
        resolved = resolve_table_cols(col_spec, all_names, default=default)
        return dict(zip(all_names, resolved, strict=True))

    active = [(name, tbl) for name, tbl in tables if tbl is not None]
    active_names = [name for name, _ in active]
    if not active_names:
        (only,) = resolve_table_cols(col_spec, (all_names[0],), default=default)
        return dict.fromkeys(all_names, only)

    if isinstance(col_spec, Sequence) and not isinstance(col_spec, (bytes, bytearray)):
        if len(col_spec) == len(active_names):
            resolved = resolve_table_cols(col_spec, active_names, default=default)
            out = dict(zip(active_names, resolved, strict=True))
            fallback = out[active_names[0]]
            for name in all_names:
                out.setdefault(name, fallback)
            return out
        if infer_trailing_from_schema and len(active) == 3 and len(col_spec) == 2:
            first_two = resolve_table_cols(
                col_spec, (active_names[0], active_names[1]), default=default
            )
            third_names = set(_schema_of(active[2][1]).names())
            third_col = first_two[0] if first_two[0] in third_names else first_two[1]
            out = {
                active_names[0]: first_two[0],
                active_names[1]: first_two[1],
                active_names[2]: third_col,
            }
            for name in all_names:
                out.setdefault(name, first_two[0])
            return out
        if len(col_spec) == len(all_names):
            resolved = resolve_table_cols(col_spec, all_names, default=default)
            return dict(zip(all_names, resolved, strict=True))

    resolved = resolve_table_cols(col_spec, active_names, default=default)
    out = dict(zip(active_names, resolved, strict=True))
    fallback = out[active_names[0]]
    for name in all_names:
        out.setdefault(name, fallback)
    return out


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


def _series_from_1d(obj: Any) -> pl.Series:
    """Convert a 1-D Polars/pandas/PyArrow series or array into a ``pl.Series``."""
    if isinstance(obj, pl.Series):
        return obj
    out: Any = pl.from_pandas(obj) if _is_pandas_1d(obj) else pl.from_arrow(obj)
    assert isinstance(out, pl.Series)
    return out


def _normalize_id_input(
    ids: IdInput,
    *,
    id_dtype: pl.DataType,
    col_name: str,
    param_name: str = "focus_paper_ids",
) -> pl.Series | pl.LazyFrame:
    """Normalize an ID input into a non-null ``pl.Series`` (eager) or 1-column ``pl.LazyFrame``."""
    if isinstance(ids, (bytes, bytearray)):
        raise TypeError(
            f"{param_name} must be a sequence, table/file path, polars.Series, or "
            f"DataFrame/LazyFrame of IDs, not {type(ids).__name__!r}"
        )

    if _is_1d_array_like(ids):
        s = _series_from_1d(ids).drop_nulls()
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
        lf = scan_table(ids)
        schema = lf.collect_schema()
        if not schema:
            raise ValueError(f"{param_name} frame must have at least one column")
        src_col = col_name if col_name in schema else schema.names()[0]
        expr = pl.col(src_col).cast(id_dtype) if id_dtype != pl.Null else pl.col(src_col)
        return lf.select(expr.alias(col_name)).filter(pl.col(col_name).is_not_null())

    items = [item for item in ids if item is not None]
    if id_dtype != pl.Null:
        return pl.Series(col_name, items, dtype=id_dtype)
    return pl.Series(col_name, items)


def _extract_id_series(
    ids: IdInput,
    *,
    id_dtype: pl.DataType,
    col_name: str,
    param_name: str = "focus_paper_ids",
) -> pl.Series:
    """Normalize an ID collection, table file, ``Series``, or frame into a non-null series."""
    out = _normalize_id_input(ids, id_dtype=id_dtype, col_name=col_name, param_name=param_name)
    if isinstance(out, pl.Series):
        return out
    return out.collect(engine="streaming")[col_name]


def _extract_optional_id_series(
    ids: IdInput | None,
    *,
    id_dtype: pl.DataType,
    col_name: str,
    param_name: str = "focus_paper_ids",
) -> pl.Series | None:
    """Normalize an optional ID input into a non-null ``pl.Series`` or ``None``."""
    if ids is None:
        return None
    return _extract_id_series(ids, id_dtype=id_dtype, col_name=col_name, param_name=param_name)


def _parse_vector_column(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Parse a string embedding column (JSON ``[0.1, 0.2]`` or whitespace/comma floats) into ``List(Float64)``.

    Embeddings stored in CSV/TSV files round-trip as strings; the Rust kernels need a
    numeric list or fixed-size array, so this coercion runs only when ``col`` is
    ``String``, ``Categorical``, or ``Null``.
    """
    if col not in df.columns:
        return df
    dtype = df.schema[col]
    if isinstance(dtype, (pl.List, pl.Array)):
        return df
    if dtype == pl.Null:
        return df.with_columns(pl.col(col).cast(pl.List(pl.Float64)))
    if dtype not in (pl.String, pl.Categorical):
        return df

    col_expr = pl.col(col).cast(pl.String) if dtype == pl.Categorical else pl.col(col)
    try:
        return df.with_columns(col_expr.str.json_decode(pl.List(pl.Float64)).alias(col))
    except (pl.exceptions.ComputeError, ValueError):
        stripped = col_expr.str.strip_chars(" \t\r\n[]()")
        return df.with_columns(
            pl.when(col_expr.is_null() | (stripped == ""))
            .then(pl.lit(None, dtype=pl.List(pl.Float64)))
            .otherwise(
                stripped.str.replace_all(r"[\s,]+", ",").str.split(",").cast(pl.List(pl.Float64))
            )
            .alias(col)
        )


def _collect_embeddings(
    paper_embeddings: Frame,
    *,
    paper_col: str,
    embedding_col: str,
    table_name: str = "paper_embeddings",
) -> pl.DataFrame:
    """Stream-collect ``[paper_col, embedding_col]`` and coerce string vectors to ``List(Float64)``."""
    return _parse_vector_column(
        _collect_columns(
            paper_embeddings,
            [paper_col, embedding_col],
            non_null=[paper_col],
            table_name=table_name,
        ),
        embedding_col,
    )


def _join_ref_years(
    edges: pl.LazyFrame,
    papers_lf: pl.LazyFrame,
    *,
    has_citing_year: bool,
    has_cited_year: bool,
    paper_col: str,
    year_col: str,
    cast_i32: bool = True,
    filter_non_null_year: bool = True,
    keep: Literal["any", "last"] = "any",
    maintain_order: Literal["none", "left"] = "none",
    filter_non_null_cited: bool = False,
) -> pl.LazyFrame:
    """Left-join missing ``_citing_year`` and/or ``_cited_year`` from ``papers_lf`` onto ``edges``."""
    if has_citing_year and has_cited_year:
        return edges
    _require_columns(papers_lf, [paper_col, year_col], table_name="papers")
    yr_expr = (
        pl.col(year_col).cast(pl.Int32).alias("_pyear")
        if cast_i32
        else pl.col(year_col).alias("_pyear")
    )
    cond = pl.col("_ypid").is_not_null()
    if filter_non_null_year:
        cond = cond & pl.col("_pyear").is_not_null()
    pub_years = (
        papers_lf.select(pl.col(paper_col).alias("_ypid"), yr_expr)
        .filter(cond)
        .unique(subset=["_ypid"], keep=keep)
    )
    if not has_citing_year:
        edges = edges.join(
            pub_years.rename({"_pyear": "_citing_year"}),
            left_on="_citing",
            right_on="_ypid",
            how="left",
            maintain_order=maintain_order,
        )
    if not has_cited_year:
        if filter_non_null_cited:
            edges = edges.filter(pl.col("_cited").is_not_null())
        edges = edges.join(
            pub_years.rename({"_pyear": "_cited_year"}),
            left_on="_cited",
            right_on="_ypid",
            how="left",
            maintain_order=maintain_order,
        )
    return edges


def _collect_entity_citations(
    entity_table: Frame,
    papers: Frame | None,
    *,
    entity_col: str,
    paper_col: ColSpec,
    citation_col: str,
    entity_table_name: str,
    papers_first: bool = False,
) -> pl.DataFrame:
    """Collect deduplicated ``(entity_col, _cit)`` via streaming Polars for h/g/c/p/q indices."""
    ent_lf = scan_table(entity_table)
    if papers is not None:
        table_order = (
            ("papers", entity_table_name) if papers_first else (entity_table_name, "papers")
        )
        col_a, col_b = resolve_table_cols(paper_col, table_order, default=Cols.PAPER_ID)
        p_paper_col, ent_paper_col = (col_a, col_b) if papers_first else (col_b, col_a)

        p_lf = scan_table(papers)
        _require_columns(ent_lf, [entity_col, ent_paper_col], table_name=entity_table_name)
        p_schema = _require_columns(p_lf, [p_paper_col], table_name="papers")
        resolved_cit = _resolve_citation_col(p_schema, citation_col, table_name="papers")
        ent_clean = (
            ent_lf.select(pl.col(entity_col), pl.col(ent_paper_col).alias("_ent_pid"))
            .filter(pl.col(entity_col).is_not_null() & pl.col("_ent_pid").is_not_null())
            .unique(subset=[entity_col, "_ent_pid"])
        )
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(resolved_cit).alias("_cit"))
            .filter(pl.col("_p_join").is_not_null())
            .unique(subset=["_p_join"], keep="last")
        )
        return (
            ent_clean.join(p_clean, left_on="_ent_pid", right_on="_p_join", how="inner")
            .select(pl.col(entity_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    (ent_paper_col,) = resolve_table_cols(paper_col, (entity_table_name,), default=Cols.PAPER_ID)
    ent_schema = _require_columns(ent_lf, [entity_col], table_name=entity_table_name)
    resolved_cit = _resolve_citation_col(ent_schema, citation_col, table_name=entity_table_name)
    if ent_paper_col in ent_schema:
        return (
            ent_lf.select(
                pl.col(entity_col),
                pl.col(ent_paper_col),
                pl.col(resolved_cit).alias("_cit"),
            )
            .filter(pl.col(entity_col).is_not_null() & pl.col(ent_paper_col).is_not_null())
            .unique(subset=[entity_col, ent_paper_col], keep="last")
            .select(pl.col(entity_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    return (
        ent_lf.select(pl.col(entity_col), pl.col(resolved_cit).alias("_cit"))
        .filter(pl.col(entity_col).is_not_null())
        .collect(engine="streaming")
    )


def _to_df(table: Any, rename: Mapping[str, str] | None = None) -> pl.DataFrame:
    """Convert a ``pyo3_arrow.PyTable`` (zero-copy) or any ``TableInput`` to a ``DataFrame``."""
    if isinstance(table, pl.DataFrame):
        df = table
    elif isinstance(table, pl.LazyFrame):
        df = table.collect(engine="streaming")
    elif hasattr(table, "__arrow_c_stream__") or hasattr(table, "__arrow_c_array__"):
        df = pl.DataFrame(table)
    else:
        df = scan_table(table).collect(engine="streaming")
    if rename:
        active = {old: new for old, new in rename.items() if old != new and old in df.columns}
        if active:
            df = df.rename(active)
    return df


__all__ = [
    "ClusteringMeta",
    "ColSpec",
    "ComponentsMeta",
    "ConvergenceMeta",
    "Frame",
    "IdInput",
    "KCoreMeta",
    "LouvainMeta",
    "OutputPath",
    "PathLikeStr",
    "TableInput",
    "_collect_columns",
    "_collect_embeddings",
    "_collect_entity_citations",
    "_extract_id_series",
    "_extract_optional_id_series",
    "_get_core",
    "_is_1d_array_like",
    "_join_ref_years",
    "_normalize_id_input",
    "_parse_vector_column",
    "_require_columns",
    "_resolve_active_cols",
    "_resolve_citation_col",
    "_resolve_column",
    "_schema_of",
    "_series_from_1d",
    "_to_df",
    "_to_lazy",
    "finalize_output",
    "is_pandas_frame",
    "is_table_source",
    "read_table",
    "resolve_table_cols",
    "scan_table",
    "write_table",
]
