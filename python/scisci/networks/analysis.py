"""Rust-backed sparse graph filtering, centrality, community, and topology analyzers.

All functions accept edge tables as file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs, ``Path``), Polars ``DataFrame``/``LazyFrame`` objects, pandas
``DataFrame`` objects, or PyArrow tables (defaulting to ``[source, target]`` with
automatic fallback to ``[citing_paper_id, cited_paper_id]``), collect only the needed
columns via ``engine="streaming"``, and dispatch over Arrow to ``scisci._core``. ``nodes``
and the node-aligned vectors (``personalization``, ``initialization``, ``dangling``) may
also be given as tables or file paths. Pass ``output=`` to write the result table to disk.
"""

from __future__ import annotations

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
    _extract_optional_id_series,
    _get_core,
    _is_1d_array_like,
    _schema_of,
    _series_from_1d,
    _to_df,
)
from scisci.io.tabular import OutputPath, PathLikeStr, finalize_output, is_table_source
from scisci.schema import Cols, SchemaValidationError

BackboneMethod = Literal["disparity", "threshold", "schubert_glanzel"]
CentralityMethod = Literal["pagerank", "eigenvector"]
ConnectionMode = Literal["weak", "strong"]
NodeVectorInput: TypeAlias = Sequence[float] | pl.Series | Mapping[Any, float] | PathLikeStr | Frame


def _collect_vector_table(
    table: Any,
    *,
    node_col: str,
    val_col: str,
    id_dtype: pl.DataType,
    param_name: str,
) -> pl.DataFrame:
    """Read a 2-column ``[node, value]`` table into a deduplicated ``[node_col, val_col]`` frame.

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
    id_expr = (
        pl.col(id_col).cast(id_dtype).alias(node_col)
        if id_dtype != pl.Null and df.schema[id_col] != id_dtype
        else pl.col(id_col).alias(node_col)
    )
    return df.select(
        id_expr,
        pl.col(value_col).cast(pl.Float64).fill_null(0.0).alias(val_col),
    ).unique(subset=[node_col], keep="last")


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
    val_col = "_vec_val" if node_col != "_vec_val" else "__vec_val__"
    table_vecs: dict[str, pl.DataFrame] = {}
    parsed: dict[str, Any] = {}
    for name, vec in vectors.items():
        if vec is not None and is_table_source(vec):
            table_vecs[name] = _collect_vector_table(
                vec, node_col=node_col, val_col=val_col, id_dtype=id_dtype, param_name=name
            )
            parsed[name] = table_vecs[name]
        else:
            parsed[name] = vec

    has_mapping = any(isinstance(v, Mapping) for v in parsed.values())
    has_keyed = has_mapping or bool(table_vecs)

    node_series: pl.Series | None = None
    if nodes is not None:
        node_series = _extract_id_series(
            nodes,
            id_dtype=id_dtype,
            col_name=node_col,
            param_name="nodes",
        )
    elif has_keyed:
        key_parts: list[pl.Series] = []
        for vec in parsed.values():
            if isinstance(vec, pl.DataFrame):
                key_parts.append(vec[node_col])
            elif isinstance(vec, Mapping):
                keys = [k for k in vec if k is not None]
                s = (
                    pl.Series(node_col, keys, dtype=id_dtype)
                    if id_dtype != pl.Null
                    else pl.Series(node_col, keys)
                )
                key_parts.append(s)
        if key_parts:
            node_series = pl.concat(key_parts).unique(maintain_order=True).alias(node_col)

    out_vecs: dict[str, pl.Series | None] = {}
    node_frame: pl.DataFrame | None = (
        node_series.to_frame(node_col) if node_series is not None and table_vecs else None
    )
    node_list: list[Any] | None = (
        node_series.to_list() if node_series is not None and has_mapping else None
    )

    for name, vec in parsed.items():
        if vec is None:
            out_vecs[name] = None
        elif isinstance(vec, pl.DataFrame):
            assert node_frame is not None
            out_vecs[name] = (
                node_frame.join(vec, on=node_col, how="left", maintain_order="left")[val_col]
                .fill_null(0.0)
                .alias(name)
            )
        elif isinstance(vec, Mapping):
            assert node_list is not None
            out_vecs[name] = pl.Series(
                name,
                [float(vec.get(k, 0.0)) for k in node_list],
                dtype=pl.Float64,
            )
        elif isinstance(vec, pl.Series):
            out_vecs[name] = vec
        elif _is_1d_array_like(vec):
            out_vecs[name] = _series_from_1d(vec).cast(pl.Float64).alias(name)
        else:
            out_vecs[name] = pl.Series(name, list(vec), dtype=pl.Float64)

    return node_series, out_vecs


def backbone(
    edges: Frame,
    *,
    method: BackboneMethod = "disparity",
    alpha: float = 0.05,
    undirected: bool = False,
    keep_degree1: bool = False,
    threshold: float | None = None,
    inclusive: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "weight",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Filter or normalize weighted edges using disparity, threshold, or Schubert-Glanzel.

    Returns a Polars ``DataFrame`` with columns ``[source_col, target_col, weight_col]``.
    """
    if method not in ("disparity", "threshold", "schubert_glanzel"):
        raise ValueError(
            f"Unknown backbone method {method!r}; expected 'disparity', 'threshold', or "
            "'schubert_glanzel'"
        )
    if method == "threshold" and threshold is None:
        raise ValueError("threshold is required when method='threshold'")

    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=True,
    )
    assert w is not None

    if method == "disparity":
        tbl = core.extract_multiscale_backbone(
            df[src],
            df[dst],
            df[w],
            alpha=alpha,
            undirected=undirected,
            keep_degree1=keep_degree1,
        )
    elif method == "threshold":
        assert threshold is not None
        tbl = core.threshold_network(
            df[src],
            df[dst],
            df[w],
            threshold=threshold,
            inclusive=inclusive,
        )
    else:
        tbl = core.schubert_glanzel_normalization(df[src], df[dst], df[w])

    return finalize_output(
        _to_df(tbl, {"source": src, "target": dst, "weight": w}),
        output,
        inputs=(edges,),
    )


@overload
def centrality(
    edges: Frame,
    *,
    method: CentralityMethod = "pagerank",
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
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
def centrality(
    edges: Frame,
    *,
    method: CentralityMethod = "pagerank",
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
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


def centrality(
    edges: Frame,
    *,
    method: CentralityMethod = "pagerank",
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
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
    """Compute PageRank or principal eigenvector centrality over a sparse graph.

    Returns a Polars ``DataFrame`` with columns ``[node_col, score]``, or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``.
    """
    if method not in ("pagerank", "eigenvector"):
        raise ValueError(
            f"Unknown centrality method {method!r}; expected 'pagerank' or 'eigenvector'"
        )

    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )

    if method == "pagerank":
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
        inputs: tuple[Any, ...] = (edges, nodes, personalization, initialization, dangling)
    else:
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
        inputs = (edges, nodes, initialization)

    out = finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=inputs)
    if return_meta:
        return out, meta
    return out


@overload
def components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    largest_only: Literal[False] = False,
    return_edges: bool = False,
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    largest_only: Literal[False] = False,
    return_edges: bool = False,
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ComponentsMeta]: ...


@overload
def components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    largest_only: Literal[True],
    return_edges: bool = False,
    nodes: IdInput | None = None,
    return_meta: Literal[False] = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


def components(
    edges: Frame,
    *,
    mode: ConnectionMode = "weak",
    largest_only: bool = False,
    return_edges: bool = False,
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ComponentsMeta]:
    """Compute weakly or strongly connected components, or extract the largest component.

    When ``largest_only=False`` (default), returns ``[node_col, component_id]`` (or
    ``(df, {"num_components": int})`` with ``return_meta=True``). When
    ``largest_only=True``, returns the largest component nodes ``[node_col]`` or induced
    edges when ``return_edges=True``.
    """
    if largest_only and return_meta:
        raise ValueError("return_meta=True is not supported when largest_only=True")
    if not largest_only and return_edges:
        raise ValueError("return_edges=True requires largest_only=True")

    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = _extract_optional_id_series(
        nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes"
    )

    if largest_only:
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
            return finalize_output(lcc_df, output, inputs=(edges, nodes))
        lcc_edges = df.join(lcc_df, left_on=src, right_on=node_col, how="semi").join(
            lcc_df, left_on=dst, right_on=node_col, how="semi"
        )
        return finalize_output(lcc_edges, output, inputs=(edges, nodes))

    tbl, meta = core.connected_components(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
        mode=mode,
    )
    out = finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=(edges, nodes))
    if return_meta:
        return out, meta
    return out


@overload
def communities(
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
def communities(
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


def communities(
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
    """Run deterministic iterative Louvain community detection.

    Returns a Polars ``DataFrame`` with columns ``[node_col, community_id]``, or
    ``(df, {"num_communities", "modularity", "levels"})`` when ``return_meta=True``.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = _extract_optional_id_series(
        nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes"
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
    out = finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=(edges, nodes))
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
    """Compute Burt's structural holes metrics (constraint, effective size, efficiency).

    Returns a Polars ``DataFrame`` with columns
    ``[node_col, constraint, effective_size, efficiency]``.
    """
    core = _get_core()
    df, src, dst, w = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        require_weight=False,
    )
    node_series = _extract_optional_id_series(
        nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes"
    )
    tbl = core.structural_holes(
        df[src],
        df[dst],
        weights=df[w] if w is not None else None,
        node_ids=node_series,
    )
    return finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=(edges, nodes))


@overload
def clustering(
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
def clustering(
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


def clustering(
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
    """Compute local clustering coefficients, triangle counts, and global transitivity.

    Returns a Polars ``DataFrame`` with columns ``[node_col, local_clustering, triangles]``,
    or ``(df, ClusteringMeta)`` when ``return_meta=True``.
    """
    core = _get_core()
    df, src, dst, _ = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=None,
        require_weight=False,
    )
    node_series = _extract_optional_id_series(
        nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes"
    )
    tbl, meta = core.clustering_coefficient(
        df[src],
        df[dst],
        node_ids=node_series,
        zero_if_lt2=zero_if_lt2,
    )
    out = finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=(edges, nodes))
    if return_meta:
        return out, meta
    return out


@overload
def k_core(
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
def k_core(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    return_meta: Literal[True],
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, KCoreMeta]: ...


def k_core(
    edges: Frame,
    *,
    nodes: IdInput | None = None,
    return_meta: bool = False,
    source_col: str = "source",
    target_col: str = "target",
    node_col: str = "node_id",
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, KCoreMeta]:
    """Compute Batagelj-Zaversnik k-core decomposition.

    Returns a Polars ``DataFrame`` with columns ``[node_col, core_number]``, or
    ``(df, {"max_core": int})`` when ``return_meta=True``.
    """
    core = _get_core()
    df, src, dst, _ = _collect_edges(
        edges,
        source_col=source_col,
        target_col=target_col,
        weight_col=None,
        require_weight=False,
    )
    node_series = _extract_optional_id_series(
        nodes, id_dtype=df[src].dtype, col_name=node_col, param_name="nodes"
    )
    tbl, meta = core.k_core_decomposition(
        df[src],
        df[dst],
        node_ids=node_series,
    )
    out = finalize_output(_to_df(tbl, {"node_id": node_col}), output, inputs=(edges, nodes))
    if return_meta:
        return out, meta
    return out


__all__ = [
    "BackboneMethod",
    "CentralityMethod",
    "ClusteringMeta",
    "ComponentsMeta",
    "ConnectionMode",
    "ConvergenceMeta",
    "KCoreMeta",
    "LouvainMeta",
    "NodeVectorInput",
    "backbone",
    "centrality",
    "clustering",
    "communities",
    "components",
    "k_core",
    "structural_holes",
]
