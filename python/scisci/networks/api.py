"""Concise v0.2.0 network construction and analysis API.

Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs, ``Path``), a Polars ``DataFrame``/``LazyFrame``, a pandas
``DataFrame``, or a PyArrow table. Pass ``output=`` to write the result table to disk.
"""

from __future__ import annotations

from typing import Literal, overload

import polars as pl

from scisci._bridge import (
    ComponentsMeta,
    ConvergenceMeta,
    Frame,
    IdInput,
)
from scisci.io.tabular import OutputPath
from scisci.networks.analysis import (
    ConnectionMode,
    NodeVectorInput,
    clustering_coefficient,
    connected_components,
    extract_multiscale_backbone,
    k_core_decomposition,
    largest_connected_component,
    louvain_communities,
    schubert_glanzel_normalization,
    sparse_eigenvector_centrality,
    sparse_pagerank,
    structural_holes,
    threshold_network,
)
from scisci.networks.builders import (
    citation_network,
    coauthorship_network,
    cocitation_network,
    cociting_network,
    project_bipartite,
    trajectory_network,
)

BackboneMethod = Literal["disparity", "threshold", "schubert_glanzel"]
CentralityMethod = Literal["pagerank", "eigenvector"]

# Builders (6 concise names)
citation_net = citation_network
coauthor_net = coauthorship_network
cocitation_net = cocitation_network
cociting_net = cociting_network
bipartite_proj = project_bipartite
trajectory_net = trajectory_network

# Direct analyzer aliases
communities = louvain_communities
k_core = k_core_decomposition
clustering = clustering_coefficient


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

    Returns a ``DataFrame`` with columns ``[source_col, target_col, weight_col]``.
    """
    if method == "disparity":
        return extract_multiscale_backbone(
            edges,
            alpha=alpha,
            undirected=undirected,
            keep_degree1=keep_degree1,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            output=output,
        )
    if method == "threshold":
        if threshold is None:
            raise ValueError("threshold is required when method='threshold'")
        return threshold_network(
            edges,
            threshold=threshold,
            inclusive=inclusive,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            output=output,
        )
    if method == "schubert_glanzel":
        return schubert_glanzel_normalization(
            edges,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            output=output,
        )
    raise ValueError(
        f"Unknown backbone method {method!r}; expected 'disparity', 'threshold', or "
        "'schubert_glanzel'"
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

    Returns a ``DataFrame`` with columns ``[node_col, score]``, or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``.
    """
    if method == "pagerank":
        if return_meta:
            return sparse_pagerank(
                edges,
                alpha=alpha,
                max_iter=max_iter,
                tol=tol,
                tol_scaled_by_n=tol_scaled_by_n,
                nodes=nodes,
                personalization=personalization,
                initialization=initialization,
                dangling=dangling,
                return_meta=True,
                source_col=source_col,
                target_col=target_col,
                weight_col=weight_col,
                node_col=node_col,
                output=output,
            )
        return sparse_pagerank(
            edges,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
            tol_scaled_by_n=tol_scaled_by_n,
            nodes=nodes,
            personalization=personalization,
            initialization=initialization,
            dangling=dangling,
            return_meta=False,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            node_col=node_col,
            output=output,
        )
    if method == "eigenvector":
        if return_meta:
            return sparse_eigenvector_centrality(
                edges,
                max_iter=max_iter,
                tol=tol,
                tol_scaled_by_n=tol_scaled_by_n,
                shift=shift,
                nodes=nodes,
                initialization=initialization,
                return_meta=True,
                source_col=source_col,
                target_col=target_col,
                weight_col=weight_col,
                node_col=node_col,
                output=output,
            )
        return sparse_eigenvector_centrality(
            edges,
            max_iter=max_iter,
            tol=tol,
            tol_scaled_by_n=tol_scaled_by_n,
            shift=shift,
            nodes=nodes,
            initialization=initialization,
            return_meta=False,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            node_col=node_col,
            output=output,
        )
    raise ValueError(f"Unknown centrality method {method!r}; expected 'pagerank' or 'eigenvector'")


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
    if largest_only:
        if return_meta:
            raise ValueError("return_meta=True is not supported when largest_only=True")
        return largest_connected_component(
            edges,
            mode=mode,
            nodes=nodes,
            return_edges=return_edges,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            node_col=node_col,
            output=output,
        )
    if return_edges:
        raise ValueError("return_edges=True requires largest_only=True")
    if return_meta:
        return connected_components(
            edges,
            mode=mode,
            nodes=nodes,
            return_meta=True,
            source_col=source_col,
            target_col=target_col,
            weight_col=weight_col,
            node_col=node_col,
            output=output,
        )
    return connected_components(
        edges,
        mode=mode,
        nodes=nodes,
        return_meta=False,
        source_col=source_col,
        target_col=target_col,
        weight_col=weight_col,
        node_col=node_col,
        output=output,
    )


__all__ = [
    "BackboneMethod",
    "CentralityMethod",
    "backbone",
    "bipartite_proj",
    "centrality",
    "citation_net",
    "clustering",
    "coauthor_net",
    "cocitation_net",
    "cociting_net",
    "communities",
    "components",
    "k_core",
    "structural_holes",
    "trajectory_net",
]
