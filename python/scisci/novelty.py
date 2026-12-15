"""Novelty, interdisciplinarity, field citation flows, and reference distance functions.

Table arguments accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pyarrow.Table``, or
``pandas.DataFrame`` with explicit ``*_col`` column names (including ``ColSpec``
tuples or dicts when tables use different paper ID column names). Pass ``output=``
to write results directly to disk.
"""

from __future__ import annotations

import math
from typing import Literal

import polars as pl

from scisci._bridge import ColSpec, Frame, IdInput, OutputPath
from scisci.metrics.embedding import embedding_novelty, semantic_reference_distance
from scisci.metrics.novelty import (
    CommonnessBaseline,
    analytical_commonness,
    novelty_conventionality,
    recombination_novelty,
)
from scisci.metrics.publication import (
    CitationDirection,
    FieldDistanceMetric,
    FieldNormMode,
    field_citation_distance,
    field_citation_share,
    field_citation_strength,
    rao_stirling_interdisciplinarity,
)
from scisci.metrics.reach import CrossFieldMode, field_diversity
from scisci.schema import Cols

NoveltyMethod = Literal["uzzi", "commonness", "recombination", "embedding"]
InterdisciplinarityMethod = Literal["rao_stirling", "diversity"]
FieldFlowMode = Literal["share", "strength", "distance"]

_VALID_NOVELTY_METHODS: frozenset[str] = frozenset(
    {"uzzi", "commonness", "recombination", "embedding"}
)
_VALID_INTERDISCIPLINARITY_METHODS: frozenset[str] = frozenset({"rao_stirling", "diversity"})
_VALID_FIELD_FLOW_MODES: frozenset[str] = frozenset({"share", "strength", "distance"})


def novelty(
    paper_refs: Frame,
    papers: Frame | None = None,
    paper_items: Frame | None = None,
    *,
    method: NoveltyMethod = "uzzi",
    paper_embeddings: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    n_samples: int = 10,
    seed: int = 42,
    ddof: int | None = None,
    baseline: CommonnessBaseline = "endpoint",
    include_self_pairs: bool = False,
    cos_window: int | None = 3,
    require_known_items: bool = True,
    min_prior_years: int = 1,
    mean_only: bool = False,
    max_refs: int | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    cited_source_col: str = "cited_source_id",
    cited_item_col: str | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_col: str = Cols.SOURCE_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute paper-level combinatorial or embedding novelty.

    - ``method="uzzi"``: stratified null-ensemble atypicality and conventionality z-scores.
    - ``method="commonness"``: analytical PMI commonness and novelty.
    - ``method="recombination"``: first-time pair recombination novelty and distance.
    - ``method="embedding"``: pairwise cosine distance among cited reference embeddings
      (requires ``paper_embeddings``).
    """
    if method not in _VALID_NOVELTY_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_NOVELTY_METHODS)}, got {method!r}"
        )
    if method == "uzzi":
        return novelty_conventionality(
            paper_refs,
            papers,
            paper_items,
            focus_paper_ids=focus_paper_ids,
            n_samples=n_samples,
            seed=seed,
            ddof=0 if ddof is None else ddof,
            citing_col=citing_col,
            cited_col=cited_col,
            citing_year_col=citing_year_col,
            cited_year_col=cited_year_col,
            cited_source_col=cited_source_col,
            paper_col=paper_col,
            year_col=year_col,
            source_col=item_col,
            output=output,
        )
    if method == "commonness":
        return analytical_commonness(
            paper_refs,
            papers,
            paper_items,
            focus_paper_ids=focus_paper_ids,
            baseline=baseline,
            include_self_pairs=include_self_pairs,
            citing_col=citing_col,
            cited_col=cited_col,
            citing_year_col=citing_year_col,
            cited_item_col=cited_item_col,
            paper_col=paper_col,
            year_col=year_col,
            item_col=item_col,
            output=output,
        )
    if method == "recombination":
        return recombination_novelty(
            paper_refs,
            papers,
            paper_items,
            focus_paper_ids=focus_paper_ids,
            cos_window=cos_window,
            require_known_items=require_known_items,
            min_prior_years=min_prior_years,
            citing_col=citing_col,
            cited_col=cited_col,
            citing_year_col=citing_year_col,
            cited_item_col=cited_item_col,
            paper_col=paper_col,
            year_col=year_col,
            item_col=item_col,
            output=output,
        )
    if paper_embeddings is None:
        raise ValueError("paper_embeddings is required when method='embedding'")
    return embedding_novelty(
        paper_refs,
        paper_embeddings,
        focus_paper_ids=focus_paper_ids,
        mean_only=mean_only,
        max_refs=max_refs,
        seed=seed,
        ddof=1 if ddof is None else ddof,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        embedding_col=embedding_col,
        output=output,
    )


def interdisciplinarity(
    paper_fields: Frame,
    paper_refs: Frame,
    *,
    method: InterdisciplinarityMethod = "rao_stirling",
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode = "none",
    metric: FieldDistanceMetric = "cosine",
    log_base: float = math.e,
    finite_correction: bool = False,
    normalized_shannon: bool = False,
    cross_field_mode: CrossFieldMode = "fractional",
    focus_paper_ids: IdInput | None = None,
    papers: Frame | None = None,
    temporal: bool = False,
    field_distances: Frame | None = None,
    cite_window: tuple[int, int] | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    year_col: str = Cols.YEAR,
    dist_i_col: str = "i_field_id",
    dist_j_col: str = "j_field_id",
    dist_col: str = "distance",
    output: OutputPath | None = None,
) -> Frame:
    """Compute reference-side interdisciplinarity or citing-side citation reach.

    - ``method="rao_stirling"`` computes distance-weighted Rao-Stirling interdisciplinarity.
    - ``method="diversity"`` computes Shannon, Simpson, effective fields, and
      cross-field share via ``field_diversity``.
    """
    if method not in _VALID_INTERDISCIPLINARITY_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_INTERDISCIPLINARITY_METHODS)}, got {method!r}"
        )
    if method == "rao_stirling":
        return rao_stirling_interdisciplinarity(
            paper_fields,
            paper_refs,
            focus_paper_ids=focus_paper_ids,
            direction=direction,
            fractional_fields=fractional_fields,
            norm_mode=norm_mode,
            metric=metric,
            papers=papers,
            temporal=temporal,
            field_distances=field_distances,
            paper_col=paper_col,
            field_col=field_col,
            citing_col=citing_col,
            cited_col=cited_col,
            year_col=year_col,
            dist_i_col=dist_i_col,
            dist_j_col=dist_j_col,
            dist_col=dist_col,
            output=output,
        )
    return field_diversity(
        paper_refs,
        paper_fields,
        direction=direction,
        fractional_fields=fractional_fields,
        log_base=log_base,
        finite_correction=finite_correction,
        normalized_shannon=normalized_shannon,
        cross_field_mode=cross_field_mode,
        focus_paper_ids=focus_paper_ids,
        papers=papers,
        cite_window=cite_window,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        cited_year_col=cited_year_col,
        paper_col=paper_col,
        field_col=field_col,
        year_col=year_col,
        output=output,
    )


def field_flows(
    paper_fields: Frame,
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    mode: FieldFlowMode = "share",
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode | None = None,
    baseline_year: int | None = None,
    temporal: bool = False,
    metric: FieldDistanceMetric = "cosine",
    paper_col: ColSpec = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute field-to-field citation shares, strengths, or pairwise distances.

    - ``mode="share"``: citation share matrix between fields.
    - ``mode="strength"``: field-to-field citation strength (requires ``papers``).
    - ``mode="distance"``: upper-triangular pairwise field citation distances.
    """
    if mode not in _VALID_FIELD_FLOW_MODES:
        raise ValueError(
            f"mode must be one of {sorted(_VALID_FIELD_FLOW_MODES)}, got {mode!r}"
        )
    if mode == "share":
        return field_citation_share(
            paper_fields,
            paper_refs,
            papers=papers,
            direction=direction,
            fractional_fields=fractional_fields,
            norm_mode="row" if norm_mode is None else norm_mode,
            paper_col=paper_col,
            field_col=field_col,
            citing_col=citing_col,
            cited_col=cited_col,
            year_col=year_col,
            output=output,
        )
    if mode == "strength":
        if papers is None:
            raise ValueError("papers is required when mode='strength'")
        return field_citation_strength(
            paper_fields,
            paper_refs,
            papers,
            direction=direction,
            fractional_fields=fractional_fields,
            baseline_year=baseline_year,
            norm_mode=norm_mode,
            temporal=temporal,
            paper_col=paper_col,
            field_col=field_col,
            citing_col=citing_col,
            cited_col=cited_col,
            year_col=year_col,
            output=output,
        )
    return field_citation_distance(
        paper_fields,
        paper_refs,
        papers=papers,
        direction=direction,
        fractional_fields=fractional_fields,
        norm_mode="none" if norm_mode is None else norm_mode,
        metric=metric,
        paper_col=paper_col,
        field_col=field_col,
        citing_col=citing_col,
        cited_col=cited_col,
        year_col=year_col,
        output=output,
    )


def ref_distance(
    paper_refs: Frame,
    paper_embeddings: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute focal-to-reference semantic centroid and mean pairwise cosine distance."""
    return semantic_reference_distance(
        paper_refs,
        paper_embeddings,
        focus_paper_ids=focus_paper_ids,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        embedding_col=embedding_col,
        output=output,
    )


__all__ = [
    "FieldFlowMode",
    "InterdisciplinarityMethod",
    "NoveltyMethod",
    "field_flows",
    "interdisciplinarity",
    "novelty",
    "ref_distance",
]
