"""Rust-backed sparse graph filtering, centrality, community, and topology analyzers.

All functions accept edge tables as file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs, ``Path``), Polars ``DataFrame``/``LazyFrame`` objects, or PyArrow
tables (defaulting to ``[source, target]`` with automatic fallback to
``[citing_paper_id, cited_paper_id]``), collect only the needed columns via
``engine="streaming"``, and dispatch over Arrow to ``scisci._core``. ``nodes`` and the
node-aligned vectors (``personalization``, ``initialization``, ``dangling``) may also be
given as tables or file paths. Pass ``output=`` to also write the result table to disk.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypeAlias, overload

import polars as pl

from scisci._bridge import (
    ClusteringMeta,
    ComponentsMeta,
    ConvergenceMeta,
    Frame,
    IdInput,
    KCoreMeta,
    LouvainMeta,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _schema_of,
    _to_df,
)
from scisci.io.tabular import OutputPath, finalize_output
from scisci.schema import Cols, SchemaValidationError

ConnectionMode = Literal["weak", "strong"]
NodeVectorInput: TypeAlias = (
    Sequence[float]
    | pl.Series
    | Mapping[Any, float]
    | pl.DataFrame
    | pl.LazyFrame
    | str
    | os.PathLike[str]
)


def _is_table_like(value: object) -> bool:
    """Return ``True`` for file paths and Polars/Arrow tables (not plain sequences/mappings)."""
    if isinstance(value, (str, os.PathLike, pl.DataFrame, pl.LazyFrame)):
        return True
    return hasattr(value, "__arrow_c_stream__") and not isinstance(value, pl.Series)


def _vector_table_to_mapping(
    table: Any,
    *,
    node_col: str,
    param_name: str,
) -> dict[Any, float]:
    """Read a 2-column ``[node, value]`` table (or file path) into a ``{node: value}`` mapping.

    The ID column is ``node_col`` when present, else the first column; the value column is
    the first remaining numeric column (or the second column).
    """
    schema = _schema_of(table)
    names = schema.names()
    if len(names) < 2:
        raise ValueError(
            f"{param_name} table must have an ID column and a value column (got {names})"
        )
    id_col = node_col if node_col in names else names[0]
    rest = [c for c in names if c != id_col]
    numeric = [c for c in rest if schema[c].is_numeric()]
    value_col = numeric[0] if numeric else rest[0]
    df = _collect_columns(table, [id_col, value_col], non_null=[id_col], table_name=param_name)
    values = df[value_col].cast(pl.Float64).fill_null(0.0).to_list()
    return dict(zip(df[id_col].to_list(), values, strict=True))


def _resolve_edge_columns(
    schema: pl.Schema,
    source_col: str,
    target_col: str,
) -> tuple[str, str]:
    """Resolve ``(source_col, target_col)``, falling back to citation columns on default names."""
    names = set(schema.names())
    if source_col in names and target_col in names:
        return source_col, target_col
    if (
        source_col == "source"
        and target_col == "target"
        and Cols.CITING_PAPER_ID in names
        and Cols.CITED_PAPER_ID in names
    ):
        return Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID
    missing = [c for c in (source_col, target_col) if c not in names]
    raise SchemaValidationError(
        f"Edge table missing required column(s): {missing} (available: {sorted(names)})"
    )


def _collect_edges(
    edges: Frame,
    *,
    source_col: str,
    target_col: str,
    weight_col: str | None,
    require_weight: bool,
) -> tuple[pl.DataFrame, str, str, str | None]:
    """Stream-collect projected edge columns with validated names and non-null endpoints/weights."""
    schema = _schema_of(edges)
    src, dst = _resolve_edge_columns(schema, source_col, target_col)
    names = set(schema.names())

    resolved_weight: str | None = None
    if require_weight:
        assert weight_col is not None
        if weight_col not in names:
            raise SchemaValidationError(
                f"Edge table missing required weight column '{weight_col}' "
                f"(available: {sorted(names)})"
            )
        resolved_weight = weight_col
    elif weight_col is not None:
        if weight_col in names:
            resolved_weight = weight_col
        elif weight_col != "weight":
            raise SchemaValidationError(
                f"Edge table missing requested weight column '{weight_col}' "
                f"(available: {sorted(names)})"
            )

    cols = [src, dst] if resolved_weight is None else [src, dst, resolved_weight]
    df = _collect_columns(edges, cols, non_null=cols, table_name="edges")
    return df, src, dst, resolved_weight


def _prepare_node_ids_and_vectors(
    nodes: IdInput | None,
    vectors: Mapping[str, NodeVectorInput | None],
    *,
    id_dtype: pl.DataType,
    node_col: str,
) -> tuple[pl.Series | None, dict[str, pl.Series | None]]:
    """Normalize optional ``nodes`` and node-aligned float vectors for spectral solvers."""
    vectors = {
        name: (
            _vector_table_to_mapping(vec, node_col=node_col, param_name=name)
            if vec is not None and _is_table_like(vec)
            else vec
        )
        for name, vec in vectors.items()
    }
    has_mapping = any(isinstance(v, Mapping) for v in vectors.values() if v is not None)

    node_series: pl.Series | None = None
    if nodes is not None:
        node_series = _extract_id_series(
            nodes,
            id_dtype=id_dtype,
            col_name=node_col,
            param_name="nodes",
        )
    elif has_mapping:
        keys: list[Any] = []
        seen: set[Any] = set()
        for vec in vectors.values():
            if isinstance(vec, Mapping):
                for key in vec:
                    if key is not None and key not in seen:
                        seen.add(key)
                        keys.append(key)
        node_series = (
            pl.Series(node_col, keys, dtype=id_dtype)
            if id_dtype != pl.Null
            else pl.Series(node_col, keys)
        )

    out_vecs: dict[str, pl.Series | None] = {}
    node_list: list[Any] | None = (
        node_series.to_list() if node_series is not None and has_mapping else None
    )

    for name, vec in vectors.items():
        if vec is None:
            out_vecs[name] = None
        elif isinstance(vec, Mapping):
            assert node_list is not None
            out_vecs[name] = pl.Series(
                name,
                [float(vec.get(k, 0.0)) for k in node_list],
                dtype=pl.Float64,
            )
        elif isinstance(vec, pl.Series):
            out_vecs[name] = vec
        else:
            assert not isinstance(vec, (str, os.PathLike, pl.DataFrame, pl.LazyFrame))
            out_vecs[name] = pl.Series(name, list(vec), dtype=pl.Float64)

    return node_series, out_vecs


def extract_multiscale_backbone(
    edges: Frame,
    *,
    alpha: float = 0.05,
    undirected: bool = False,
    keep_degree1: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "weight",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Extract the Serrano et al. (2009) multiscale disparity backbone in Rust.

    Returns a Polars ``DataFrame`` with columns ``[source_col, target_col, weight_col]``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=True,
    )
    assert w is not None
    tbl = core.extract_multiscale_backbone(
        df[src],
        df[dst],
        df[w],
        alpha=alpha,
        undirected=undirected,
        keep_degree1=keep_degree1,
    )
    return finalize_output(_to_df(tbl, {"source": src, "target": dst, "weight": w}), output)


def schubert_glanzel_normalization(
    edges: Frame,
    *,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "weight",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Apply Schubert & Glanzel (2006) sparse matrix normalization in Rust.

    Returns a Polars ``DataFrame`` with columns ``[source_col, target_col, weight_col]``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=True,
    )
    assert w is not None
    tbl = core.schubert_glanzel_normalization(df[src], df[dst], df[w])
    return finalize_output(_to_df(tbl, {"source": src, "target": dst, "weight": w}), output)


def threshold_network(
    edges: Frame,
    *,
    threshold: float,
    inclusive: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "weight",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Filter weighted edges by weight threshold (``w > threshold`` or ``w >= threshold``).

    Returns a Polars ``DataFrame`` with columns ``[source_col, target_col, weight_col]``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=True,
    )
    assert w is not None
    tbl = core.threshold_network(
        df[src],
        df[dst],
        df[w],
        threshold=threshold,
        inclusive=inclusive,
    )
    return finalize_output(_to_df(tbl, {"source": src, "target": dst, "weight": w}), output)


@overload
def sparse_pagerank(
    edges: Frame,
    *,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    nodes: IdInput | None = None,
    personalization: NodeVectorInput | None = None,
    initialization: NodeVectorInput | None = None,
    dangling: NodeVectorInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def sparse_pagerank(
    edges: Frame,
    *,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    nodes: IdInput | None = None,
    personalization: NodeVectorInput | None = None,
    initialization: NodeVectorInput | None = None,
    dangling: NodeVectorInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ConvergenceMeta]: ...


def sparse_pagerank(
    edges: Frame,
    *,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    nodes: IdInput | None = None,
    personalization: NodeVectorInput | None = None,
    initialization: NodeVectorInput | None = None,
    dangling: NodeVectorInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ConvergenceMeta]:
    """Compute sparse PageRank over a directed unweighted or weighted graph in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, score]``, or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series, vecs = _prepare_node_ids_and_vectors(
        nodes,
        {
            "personalization": personalization,
            "initialization": initialization,
            "dangling": dangling,
        },
        id_dtype=df[src].dtype,
        node_col=node_col,
    )
    tbl, meta = core.sparse_pagerank(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        tol_scaled_by_n=tol_scaled_by_n,
        node_ids=node_series,
        personalization=vecs["personalization"],
        initialization=vecs["initialization"],
        dangling=vecs["dangling"],
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


@overload
def sparse_eigenvector_centrality(
    edges: Frame,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
    nodes: IdInput | None = None,
    initialization: NodeVectorInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def sparse_eigenvector_centrality(
    edges: Frame,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
    nodes: IdInput | None = None,
    initialization: NodeVectorInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ConvergenceMeta]: ...


def sparse_eigenvector_centrality(
    edges: Frame,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
    nodes: IdInput | None = None,
    initialization: NodeVectorInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ConvergenceMeta]:
    """Compute sparse principal eigenvector centrality (shifted ``A + I`` by default) in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, score]``, or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series, vecs = _prepare_node_ids_and_vectors(
        nodes,
        {"initialization": initialization},
        id_dtype=df[src].dtype,
        node_col=node_col,
    )
    tbl, meta = core.sparse_eigenvector_centrality(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        max_iter=max_iter,
        tol=tol,
        tol_scaled_by_n=tol_scaled_by_n,
        shift=shift,
        node_ids=node_series,
        initialization=vecs["initialization"],
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


@overload
def connected_components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def connected_components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ComponentsMeta]: ...


def connected_components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ComponentsMeta]:
    """Compute weakly or strongly connected components in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, component_id]``, or
    ``(df, {"num_components": int})`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    tbl, meta = core.connected_components(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
        mode=mode,
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


def largest_connected_component(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    nodes: IdInput | None = None,
    return_edges: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute the largest weakly or strongly connected component in Rust.

    By default returns a 1-column Polars ``DataFrame`` ``[node_col]`` containing the node
    IDs in the largest connected component. When ``return_edges=True``, returns the induced
    LCC edge ``DataFrame``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    lcc_arr = core.largest_connected_component(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
        mode=mode,
    )
    lcc_series = pl.from_arrow(lcc_arr)
    assert isinstance(lcc_series, pl.Series)
    lcc_df = pl.DataFrame({node_col: lcc_series})
    if not return_edges:
        return finalize_output(lcc_df, output)
    lcc_edges = df.join(lcc_df, left_on=src, right_on=node_col, how="semi").join(
        lcc_df, left_on=dst, right_on=node_col, how="semi"
    )
    return finalize_output(lcc_edges, output)


@overload
def louvain_communities(
    edges: Frame,
    *,
    resolution: float = 1.0,
    min_gain: float = 1e-7,
    max_iter_per_level: int = 100,
    max_levels: int = 50,
    seed: int | None = None,
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def louvain_communities(
    edges: Frame,
    *,
    resolution: float = 1.0,
    min_gain: float = 1e-7,
    max_iter_per_level: int = 100,
    max_levels: int = 50,
    seed: int | None = None,
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, LouvainMeta]: ...


def louvain_communities(
    edges: Frame,
    *,
    resolution: float = 1.0,
    min_gain: float = 1e-7,
    max_iter_per_level: int = 100,
    max_levels: int = 50,
    seed: int | None = None,
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, LouvainMeta]:
    """Run deterministic iterative Louvain community detection in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, community_id]``, or
    ``(df, {"num_communities", "modularity", "levels"})`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    tbl, meta = core.louvain_communities(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
        resolution=resolution,
        min_gain=min_gain,
        max_iter_per_level=max_iter_per_level,
        max_levels=max_levels,
        seed=seed,
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


def structural_holes(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Burt's structural holes metrics (constraint, effective size, efficiency) in Rust.

    Returns a Polars ``DataFrame`` with columns
    ``[node_col, constraint, effective_size, efficiency]``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    tbl = core.structural_holes(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
    )
    return finalize_output(_to_df(tbl, {"node_id": node_col}), output)


@overload
def clustering_coefficient(
    edges: Frame,
    *,
    zero_if_lt2: bool = True,
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def clustering_coefficient(
    edges: Frame,
    *,
    zero_if_lt2: bool = True,
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ClusteringMeta]: ...


def clustering_coefficient(
    edges: Frame,
    *,
    zero_if_lt2: bool = True,
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ClusteringMeta]:
    """Compute exact local clustering coefficients, triangle counts, and global transitivity in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, local_clustering, triangles]``,
    or ``(df, ClusteringMeta)`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, _ = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=None,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    tbl, meta = core.clustering_coefficient(
        df[src],
        df[dst],
        node_ids=node_series,
        zero_if_lt2=zero_if_lt2,
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


@overload
def k_core_decomposition(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def k_core_decomposition(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, KCoreMeta]: ...


def k_core_decomposition(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, KCoreMeta]:
    """Compute Batagelj & Zaversnik (2003) exact $O(V + E)$ k-core decomposition in Rust.

    Returns a Polars ``DataFrame`` with columns ``[node_col, core_number]``, or
    ``(df, {"max_core": int})`` when ``return_meta=True``.

    Table inputs and outputs
    ------------------------
    Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``,
    ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl``, optionally ``.gz`` for
    text formats), a glob pattern, a directory, or a list of paths, as well as a
    ``polars.DataFrame``/``polars.LazyFrame``, a ``pyarrow.Table``/
    ``pyarrow.dataset.Dataset``, or any pandas / Arrow C stream / DataFrame-interchange
    table, always with explicit ``*_col`` column names. Pass ``output=`` to write the
    result to ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` (format chosen by
    suffix); ``LazyFrame`` inputs still return a ``LazyFrame`` while the file is written.
    """
    core = _get_core()
    df, src, dst, _ = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=None,
        require_weight=False,
    )
    node_series = (
        _extract_id_series(nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes")
        if nodes is not None
        else None
    )
    tbl, meta = core.k_core_decomposition(
        df[src],
        df[dst],
        node_ids=node_series,
    )
    out = _to_df(tbl, {"node_id": node_col})
    out = finalize_output(out, output)
    if return_meta:
        return out, meta
    return out


__all__ = [
    "ClusteringMeta",
    "ComponentsMeta",
    "ConnectionMode",
    "ConvergenceMeta",
    "KCoreMeta",
    "LouvainMeta",
    "NodeVectorInput",
    "clustering_coefficient",
    "connected_components",
    "extract_multiscale_backbone",
    "k_core_decomposition",
    "largest_connected_component",
    "louvain_communities",
    "schubert_glanzel_normalization",
    "sparse_eigenvector_centrality",
    "sparse_pagerank",
    "structural_holes",
    "threshold_network",
]
