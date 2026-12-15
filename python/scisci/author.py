"""Author-level productivity, impact indices, career hits, hot streaks, pivots, and topics.

Table inputs accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pandas.DataFrame``,
or ``pyarrow.Table``, with explicit ``*_col`` column names. Multi-table functions
accept ``ColSpec`` (a single column name, a tuple per table, or a ``{table: col}``
mapping). Pass ``output=`` to write results to disk (format inferred from suffix).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import polars as pl

from scisci._bridge import (
    ColSpec,
    Frame,
    IdInput,
    OutputPath,
    _schema_of,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
)
from scisci.metrics._polars import _preserve_frame_type
from scisci.metrics.author import (
    CareerTopicsResult,
    HotStreakPenaltyMode,
    HotStreakResult,
    PivotMetric,
    QFactorBaseline,
    author_career_span,
    author_productivity,
    author_top_field,
    author_yearly_productivity,
    c_index,
    career_cociting_network_topics,
    career_hotstreak,
    g_index,
    h_index,
    p_index,
    pivot_score,
    q_factor,
    yearly_productivity_trajectory,
)
from scisci.metrics.embedding import semantic_career_pivot
from scisci.metrics.hit import (
    NNormMode,
    TieBreak,
    career_hit_events,
    career_hit_timing,
)
from scisci.schema import Cols

AuthorImpactMetric = Literal["h", "g", "c", "p", "q"]
CareerHitsDetail = Literal["summary", "events"]
CareerPivotMethod = Literal["discrete", "semantic"]

_VALID_IMPACT_METRICS: frozenset[str] = frozenset({"h", "g", "c", "p", "q"})
_VALID_HITS_DETAIL: frozenset[str] = frozenset({"summary", "events"})
_VALID_PIVOT_METHODS: frozenset[str] = frozenset({"discrete", "semantic"})


def author_impact(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    metrics: Sequence[AuthorImpactMetric] = ("h", "g", "c", "p", "q"),
    baseline: QFactorBaseline | None = None,
    mu_p: float | None = None,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute one or more author citation impact indices in a single table.

    Supported ``metrics`` entries: ``"h"`` (h-index), ``"g"`` (g-index),
    ``"c"`` (c-index), ``"p"`` (p-index), and ``"q"`` (Sinatra Q-factor).
    """
    requested = tuple(dict.fromkeys(metrics))
    if not requested:
        raise ValueError("metrics must contain at least one of 'h', 'g', 'c', 'p', 'q'")
    invalid = [m for m in requested if m not in _VALID_IMPACT_METRICS]
    if invalid:
        raise ValueError(
            f"Unsupported metrics {invalid!r}; expected a subset of {sorted(_VALID_IMPACT_METRICS)}"
        )

    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers) if papers is not None else None
    q_baseline: QFactorBaseline = "global_mean" if baseline is None else baseline

    tables: list[pl.DataFrame] = []
    for metric in requested:
        if metric == "h":
            tables.append(
                h_index(
                    pa_lf,
                    p_lf,
                    author_col=author_col,
                    paper_col=paper_col,
                    citation_col=citation_col,
                )
            )
        elif metric == "g":
            tables.append(
                g_index(
                    pa_lf,
                    p_lf,
                    author_col=author_col,
                    paper_col=paper_col,
                    citation_col=citation_col,
                )
            )
        elif metric == "c":
            tables.append(
                c_index(
                    pa_lf,
                    p_lf,
                    author_col=author_col,
                    paper_col=paper_col,
                    citation_col=citation_col,
                )
            )
        elif metric == "p":
            tables.append(
                p_index(
                    pa_lf,
                    p_lf,
                    author_col=author_col,
                    paper_col=paper_col,
                    citation_col=citation_col,
                )
            )
        else:
            tables.append(
                q_factor(
                    pa_lf,
                    p_lf,
                    baseline=q_baseline,
                    mu_p=mu_p,
                    author_col=author_col,
                    paper_col=paper_col,
                    citation_col=citation_col,
                )
            )

    combined = tables[0]
    for tbl in tables[1:]:
        combined = combined.join(tbl, on=author_col, how="full", coalesce=True)

    return finalize_output(combined, output, inputs=(paper_authors, papers))


def author_profile(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    paper_fields: Frame | None = None,
    yearly: bool = False,
    fill_missing_years: bool = False,
    inclusive: bool = True,
    fractional_field_counts: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    field_col: str = Cols.FIELD_ID,
    output: OutputPath | None = None,
) -> Frame:
    """Compute author productivity, career span, top field, or yearly trajectories.

    When ``yearly=True``, returns yearly publication counts per ``(author_id, year)``
    (or piecewise-linear career trajectories when ``fill_missing_years=True``).
    When ``yearly=False``, returns one row per author with ``productivity``, plus
    ``start_year``/``end_year``/``career_length`` if ``papers`` is provided and
    ``field_id``/``field_weight`` if ``paper_fields`` is provided.
    """
    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers) if papers is not None else None
    pf_lf = _to_lazy(paper_fields) if paper_fields is not None else None

    if yearly:
        yearly_res = author_yearly_productivity(
            pa_lf,
            p_lf,
            author_col=author_col,
            paper_col=paper_col,
            year_col=year_col,
        )
        if fill_missing_years:
            traj = yearly_productivity_trajectory(
                yearly_res,
                fill_missing_years=True,
                author_col=author_col,
                year_col=year_col,
                count_col="yearly_productivity",
            )
            return finalize_output(traj, output, inputs=(paper_authors, papers))
        return _preserve_frame_type(
            _to_lazy(yearly_res),
            paper_authors,
            papers,
            output=output,
        )

    pa_paper_col: str
    p_paper_col: str
    pf_paper_col: str
    if p_lf is not None and pf_lf is not None:
        if (isinstance(paper_col, (tuple, list)) and len(paper_col) == 3) or (
            isinstance(paper_col, Mapping) and "paper_fields" in paper_col
        ):
            pa_paper_col, p_paper_col, pf_paper_col = resolve_table_cols(
                paper_col,
                ("paper_authors", "papers", "paper_fields"),
                default=Cols.PAPER_ID,
            )
        else:
            pa_paper_col, p_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
            )
            pf_names = set(_schema_of(pf_lf).names())
            pf_paper_col = pa_paper_col if pa_paper_col in pf_names else p_paper_col
    elif p_lf is not None:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        pf_paper_col = pa_paper_col
    elif pf_lf is not None:
        pa_paper_col, pf_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "paper_fields"), default=Cols.PAPER_ID
        )
        p_paper_col = pa_paper_col
    else:
        (pa_paper_col,) = resolve_table_cols(
            paper_col, ("paper_authors",), default=Cols.PAPER_ID
        )
        p_paper_col = pa_paper_col
        pf_paper_col = pa_paper_col

    out = _to_lazy(
        author_productivity(
            pa_lf,
            author_col=author_col,
            paper_col=pa_paper_col,
        )
    )
    if p_lf is not None:
        span_lf = _to_lazy(
            author_career_span(
                pa_lf,
                p_lf,
                inclusive=inclusive,
                author_col=author_col,
                paper_col=(pa_paper_col, p_paper_col),
                year_col=year_col,
            )
        )
        out = out.join(span_lf, on=author_col, how="left")
    if pf_lf is not None:
        field_lf = _to_lazy(
            author_top_field(
                pa_lf,
                pf_lf,
                fractional_field_counts=fractional_field_counts,
                author_col=author_col,
                paper_col=(pa_paper_col, pf_paper_col),
                field_col=field_col,
            )
        )
        out = out.join(field_lf, on=author_col, how="left")

    return _preserve_frame_type(
        out,
        paper_authors,
        papers,
        paper_fields,
        output=output,
    )


def career_hits(
    paper_authors: Frame,
    papers: Frame,
    *,
    detail: CareerHitsDetail = "summary",
    impact_col: str = "citation_count",
    hit_col: str | None = None,
    n_norm_mode: NNormMode = "sinatra",
    tie_break: TieBreak = "first",
    min_papers: int = 1,
    require_positive_max: bool = True,
    ddof: int = 1,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    date_col: str | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Compute career hit timing summaries (``detail="summary"``) or per-hit events (``detail="events"``)."""
    if detail not in _VALID_HITS_DETAIL:
        raise ValueError(
            f"detail must be one of {sorted(_VALID_HITS_DETAIL)}, got {detail!r}"
        )
    if detail == "summary":
        return career_hit_timing(
            paper_authors,
            papers,
            impact_col=impact_col,
            hit_col=hit_col,
            n_norm_mode=n_norm_mode,
            tie_break=tie_break,
            min_papers=min_papers,
            require_positive_max=require_positive_max,
            ddof=ddof,
            paper_col=paper_col,
            author_col=author_col,
            year_col=year_col,
            date_col=date_col,
            output=output,
        )
    if hit_col is None:
        raise ValueError("hit_col is required when detail='events'")
    return career_hit_events(
        paper_authors,
        papers,
        hit_col=hit_col,
        n_norm_mode=n_norm_mode,
        min_papers=min_papers,
        paper_col=paper_col,
        author_col=author_col,
        year_col=year_col,
        date_col=date_col,
        output=output,
    )


def hotstreak(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    max_k: int = 1,
    l1_lambda: float = 1.0,
    log_offset: float = 1.0,
    hot_only: bool = False,
    penalty_mode: HotStreakPenaltyMode = "full",
    allow_start_at_zero: bool = True,
    min_window: int = 5,
    window_fraction: float = 0.1,
    grid_points: int = 33,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> HotStreakResult:
    """Detect career hot streaks via 1D dynamic programming (Liu et al. 2018/2021)."""
    return career_hotstreak(
        paper_authors,
        papers,
        max_k=max_k,
        l1_lambda=l1_lambda,
        log_offset=log_offset,
        hot_only=hot_only,
        penalty_mode=penalty_mode,
        allow_start_at_zero=allow_start_at_zero,
        min_window=min_window,
        window_fraction=window_fraction,
        grid_points=grid_points,
        author_col=author_col,
        paper_col=paper_col,
        year_col=year_col,
        citation_col=citation_col,
        output=output,
    )


def career_pivot(
    paper_authors: Frame,
    papers: Frame,
    paper_items: Frame | None = None,
    *,
    method: CareerPivotMethod = "discrete",
    paper_embeddings: Frame | None = None,
    metric: PivotMetric = "cosine",
    previous_k: int | None = None,
    year_window: int | None = None,
    strict_prior_year: bool | None = None,
    use_idf: bool = False,
    idf_smooth: bool = True,
    item_weights: Frame | None = None,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_paper_col: str | None = None,
    item_col: str | None = None,
    weight_col: str = "weight",
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute author career pivot trajectories using discrete items or paper embeddings.

    - ``method="discrete"``: requires ``paper_items`` and computes Hill et al. (2025) pivot scores.
    - ``method="semantic"``: requires ``paper_embeddings`` and computes embedding cosine pivot distance.
    """
    if method not in _VALID_PIVOT_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_PIVOT_METHODS)}, got {method!r}"
        )
    if method == "discrete":
        if paper_items is None:
            raise ValueError("paper_items is required when method='discrete'")
        return pivot_score(
            paper_authors,
            papers,
            paper_items,
            metric=metric,
            previous_k=previous_k,
            year_window=year_window,
            strict_prior_year=False if strict_prior_year is None else strict_prior_year,
            use_idf=use_idf,
            idf_smooth=idf_smooth,
            item_weights=item_weights,
            author_col=author_col,
            paper_col=paper_col,
            year_col=year_col,
            item_paper_col=item_paper_col,
            item_col=item_col,
            weight_col=weight_col,
            output=output,
        )
    if paper_embeddings is None:
        raise ValueError("paper_embeddings is required when method='semantic'")
    return semantic_career_pivot(
        paper_authors,
        papers,
        paper_embeddings,
        previous_k=previous_k,
        year_window=year_window,
        strict_prior_year=True if strict_prior_year is None else strict_prior_year,
        author_col=author_col,
        paper_col=paper_col,
        year_col=year_col,
        embedding_col=embedding_col,
        output=output,
    )


def career_topics(
    paper_authors: Frame,
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    focus_author_ids: IdInput | None = None,
    min_shared_refs: int = 1,
    drop_unreferenced_papers: bool = True,
    resolution: float = 1.0,
    seed: int | None = None,
    null_shuffles: int = 0,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> CareerTopicsResult:
    """Compute Zeng et al. (2019) career co-citing topic communities and switching statistics."""
    if papers is None:
        pa_schema = _schema_of(paper_authors)
        if year_col not in pa_schema:
            raise ValueError(
                f"papers is required unless paper_authors contains '{year_col}'"
            )
        papers_input: Frame = paper_authors
    else:
        papers_input = papers

    return career_cociting_network_topics(
        paper_authors,
        paper_refs,
        papers_input,
        focus_author_ids=focus_author_ids,
        min_shared_refs=min_shared_refs,
        drop_unreferenced_papers=drop_unreferenced_papers,
        resolution=resolution,
        seed=seed,
        null_shuffles=null_shuffles,
        author_col=author_col,
        paper_col=paper_col,
        citing_col=citing_col,
        cited_col=cited_col,
        year_col=year_col,
        output=output,
    )


__all__ = [
    "AuthorImpactMetric",
    "CareerHitsDetail",
    "CareerPivotMethod",
    "CareerTopicsResult",
    "HotStreakResult",
    "author_impact",
    "author_profile",
    "career_hits",
    "career_pivot",
    "career_topics",
    "hotstreak",
]
