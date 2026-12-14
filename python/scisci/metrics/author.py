"""Author productivity, impact indices, career trajectories, and topic-switching metrics.

Every table argument accepts a ``.csv``/``.tsv``/``.parquet``/``.ipc``/``.ndjson`` path (or glob),
a Polars ``DataFrame``/``LazyFrame``, or a ``pyarrow.Table``, with explicit ``*_col`` column names.
Every function takes ``output=`` to also write the result to a table file.

Combines pure-Polars streaming metrics (``author_productivity``,
``author_yearly_productivity``, ``author_career_span``, ``author_top_field``) with
zero-copy Rust-backed kernels (``h_index``, ``g_index``, ``c_index``, ``p_index``,
``q_factor``, ``career_hotstreak``, ``yearly_productivity_trajectory``,
``pivot_score``, ``career_cociting_network_topics``).
"""

from __future__ import annotations

from typing import Literal, NamedTuple

import polars as pl

from scisci._bridge import (
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _resolve_column,
    _schema_of,
    _to_df,
    finalize_output,
)
from scisci.metrics._polars import (
    Frame,
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

QFactorBaseline = Literal["zero", "global_mean", "fixed"]
HotStreakPenaltyMode = Literal["full", "streak_only"]
PivotMetric = Literal["cosine", "jaccard"]


class HotStreakResult(NamedTuple):
    """Structured result for :func:`career_hotstreak` (unpackable as ``(authors, streaks)``)."""

    authors: pl.DataFrame
    streaks: pl.DataFrame


class CareerTopicsResult(NamedTuple):
    """Structured result for :func:`career_cociting_network_topics` (unpackable as ``(papers, authors)``)."""

    papers: pl.DataFrame
    authors: pl.DataFrame


def author_productivity(
    paper_authors: Frame,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    output: OutputPath | None = None,
) -> Frame:
    """Compute distinct publication count per author.

    Returns ``(author_id, productivity: UInt32)``.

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
    pa_lf = _to_lazy(paper_authors)
    _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")

    out = (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .group_by(author_col)
        .agg(pl.col(paper_col).n_unique().cast(pl.UInt32).alias(Cols.PRODUCTIVITY))
    )
    return _preserve_frame_type(out, paper_authors, output=output)


def author_yearly_productivity(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute distinct publication count per ``(author_id, year)``.

    If ``papers`` is ``None``, ``year_col`` is read directly from ``paper_authors``.
    Returns ``(author_id, year, yearly_productivity: UInt32)``.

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
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(year_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col])
        )
        joined = pa_clean.join(p_clean, on=paper_col, how="inner")
    else:
        _require_columns(pa_lf, [author_col, paper_col, year_col], table_name="paper_authors")
        joined = pa_lf.select(
            pl.col(author_col), pl.col(paper_col), pl.col(year_col)
        ).filter(
            pl.col(author_col).is_not_null()
            & pl.col(paper_col).is_not_null()
            & pl.col(year_col).is_not_null()
        )

    out = joined.group_by([author_col, year_col]).agg(
        pl.col(paper_col).n_unique().cast(pl.UInt32).alias("yearly_productivity")
    )
    return _preserve_frame_type(out, paper_authors, papers, output=output)


def author_career_span(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    inclusive: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute each author's ``start_year``, ``end_year``, and ``career_length``.

    ``career_length`` equals ``end_year - start_year`` (``0`` for a single-year career),
    or ``end_year - start_year + 1`` when ``inclusive=True``.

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
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(year_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col])
        )
        joined = pa_clean.join(p_clean, on=paper_col, how="inner")
    else:
        _require_columns(pa_lf, [author_col, year_col], table_name="paper_authors")
        joined = pa_lf.select(pl.col(author_col), pl.col(year_col)).filter(
            pl.col(author_col).is_not_null() & pl.col(year_col).is_not_null()
        )

    offset = 1 if inclusive else 0
    out = (
        joined.group_by(author_col)
        .agg(
            pl.col(year_col).min().alias("start_year"),
            pl.col(year_col).max().alias("end_year"),
        )
        .with_columns(
            (
                pl.col("end_year").cast(pl.Int32)
                - pl.col("start_year").cast(pl.Int32)
                + offset
            )
            .cast(pl.Int32)
            .alias("career_length")
        )
    )
    return _preserve_frame_type(out, paper_authors, papers, output=output)


def author_top_field(
    paper_authors: Frame,
    paper_fields: Frame,
    *,
    fractional_field_counts: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    output: OutputPath | None = None,
) -> Frame:
    """Identify each author's primary field with deterministic smallest-``field_id`` tie-breaking.

    When ``fractional_field_counts=True``, each multi-field paper contributes ``1 / |F(p)|``
    to each of its assigned fields; otherwise each ``(paper, field)`` contributes ``1.0``.
    Returns ``(author_id, field_id, field_weight)``.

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
    pa_lf = _to_lazy(paper_authors)
    pf_lf = _to_lazy(paper_fields)

    _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
    _require_columns(pf_lf, [paper_col, field_col], table_name="paper_fields")

    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .unique(subset=[author_col, paper_col])
    )
    pf_clean = (
        pf_lf.select(pl.col(paper_col), pl.col(field_col))
        .filter(pl.col(paper_col).is_not_null() & pl.col(field_col).is_not_null())
        .unique(subset=[paper_col, field_col])
    )

    if fractional_field_counts:
        pf_weighted = pf_clean.with_columns(
            (1.0 / pl.len().over(paper_col).cast(pl.Float64)).alias("_w")
        )
    else:
        pf_weighted = pf_clean.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    field_totals = (
        pa_clean.join(pf_weighted, on=paper_col, how="inner")
        .group_by([author_col, field_col])
        .agg(pl.col("_w").sum().alias("field_weight"))
    )

    out = field_totals.group_by(author_col).agg(
        pl.col(field_col)
        .sort_by(["field_weight", field_col], descending=[True, False])
        .first()
        .alias(field_col),
        pl.col("field_weight").max().alias("field_weight"),
    )
    return _preserve_frame_type(out, paper_authors, paper_fields, output=output)


def _collect_author_citations(
    paper_authors: Frame,
    papers: Frame | None,
    *,
    author_col: str,
    paper_col: str,
    citation_col: str,
) -> pl.DataFrame:
    """Collect deduplicated ``(author_col, _cit)`` via streaming Polars for impact indices."""
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        p_schema = _require_columns(p_lf, [paper_col], table_name="papers")
        resolved_cit = _resolve_column(
            p_schema,
            citation_col,
            default_col="citation_count",
            fallbacks=(Cols.CITED_BY_COUNT,),
            table_name="papers",
        )
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(resolved_cit).alias("_cit"))
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col], keep="last")
        )
        return (
            pa_clean.join(p_clean, on=paper_col, how="inner")
            .select(pl.col(author_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    pa_schema = _require_columns(pa_lf, [author_col], table_name="paper_authors")
    resolved_cit = _resolve_column(
        pa_schema,
        citation_col,
        default_col="citation_count",
        fallbacks=(Cols.CITED_BY_COUNT,),
        table_name="paper_authors",
    )
    if paper_col in pa_schema:
        return (
            pa_lf.select(
                pl.col(author_col),
                pl.col(paper_col),
                pl.col(resolved_cit).alias("_cit"),
            )
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col], keep="last")
            .select(pl.col(author_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    return (
        pa_lf.select(pl.col(author_col), pl.col(resolved_cit).alias("_cit"))
        .filter(pl.col(author_col).is_not_null())
        .collect(engine="streaming")
    )


def h_index(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Hirsch's h-index per author in Rust ($O(N)$ bucket counting).

    Accepts either ``(paper_authors, papers)`` or a pre-joined frame with ``papers=None``.
    Returns columns ``[author_id, h_index]``.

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
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    tbl = core.compute_h_index(df[author_col], df["_cit"])
    return finalize_output(_to_df(tbl, {"entity_id": author_col}), output)


def g_index(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Egghe's g-index per author in Rust.

    Returns columns ``[author_id, g_index]``.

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
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    tbl = core.compute_g_index(df[author_col], df["_cit"])
    return finalize_output(_to_df(tbl, {"entity_id": author_col}), output)


def c_index(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute maximum citation count (c-index) per author in Rust.

    Returns columns ``[author_id, c_index]``.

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
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    tbl = core.compute_c_index(df[author_col], df["_cit"])
    return finalize_output(_to_df(tbl, {"entity_id": author_col}), output)


def p_index(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute count of cited papers (p-index) per author in Rust.

    Returns columns ``[author_id, p_index]``.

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
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    tbl = core.compute_p_index(df[author_col], df["_cit"])
    return finalize_output(_to_df(tbl, {"entity_id": author_col}), output)


def q_factor(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    baseline: QFactorBaseline = "global_mean",
    mu_p: float | None = None,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Sinatra et al. (2016) Q-factor per author in Rust.

    Returns columns ``[author_id, q_factor]``.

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
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    tbl = core.compute_q_factor(
        df[author_col],
        df["_cit"],
        baseline=baseline,
        mu_p=mu_p,
    )
    return finalize_output(_to_df(tbl, {"entity_id": author_col}), output)


def career_hotstreak(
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
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> HotStreakResult:
    """Detect career hot streaks via exact 1D dynamic programming (Liu et al. 2018/2021).

    Returns :class:`HotStreakResult` ``(authors, streaks)`` where:

    - ``authors`` has ``[author_id, streak_count, baseline, error, objective, window_size]``
    - ``streaks`` has ``[author_id, streak_index, gamma, start, end, smoothed_start, smoothed_end]``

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

    With ``output=``, the primary ``authors`` table is written to the given path and
    ``streaks`` is written beside it with the field name inserted before the suffix
    (for example ``result.parquet`` plus ``result.streaks.parquet``).
    """
    core = _get_core()
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        p_schema = _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        resolved_cit = _resolve_column(
            p_schema,
            citation_col,
            default_col="citation_count",
            fallbacks=(Cols.CITED_BY_COUNT,),
            table_name="papers",
        )
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(
                pl.col(paper_col),
                pl.col(year_col),
                pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_cit"),
            )
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col], keep="last")
        )
        df = (
            pa_clean.join(p_clean, on=paper_col, how="inner")
            .select(pl.col(author_col), pl.col(paper_col), pl.col(year_col), pl.col("_cit"))
            .collect(engine="streaming")
        )
    else:
        pa_schema = _require_columns(
            pa_lf,
            [author_col, paper_col, year_col],
            table_name="paper_authors",
        )
        resolved_cit = _resolve_column(
            pa_schema,
            citation_col,
            default_col="citation_count",
            fallbacks=(Cols.CITED_BY_COUNT,),
            table_name="paper_authors",
        )
        df = (
            pa_lf.select(
                pl.col(author_col),
                pl.col(paper_col),
                pl.col(year_col),
                pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_cit"),
            )
            .filter(
                pl.col(author_col).is_not_null()
                & pl.col(paper_col).is_not_null()
                & pl.col(year_col).is_not_null()
            )
            .unique(subset=[author_col, paper_col], keep="last")
            .collect(engine="streaming")
        )

    authors_tbl, streaks_tbl = core.career_hotstreak(
        df[author_col],
        df[paper_col],
        df[year_col],
        df["_cit"],
        max_k=max_k,
        l1_lambda=l1_lambda,
        log_offset=log_offset,
        hot_only=hot_only,
        penalty_mode=penalty_mode,
        allow_start_at_zero=allow_start_at_zero,
        min_window=min_window,
        window_fraction=window_fraction,
        grid_points=grid_points,
    )
    return finalize_output(
        HotStreakResult(
            authors=_to_df(authors_tbl, {"author_id": author_col}),
            streaks=_to_df(streaks_tbl, {"author_id": author_col}),
        ),
        output,
    )


def yearly_productivity_trajectory(
    yearly_counts: Frame,
    *,
    fill_missing_years: bool = True,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    count_col: str = "yearly_productivity",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Fit Way et al. (2017) continuous 2-segment piecewise-linear career trajectories.

    Accepts the output of :func:`author_yearly_productivity` directly (default
    ``count_col="yearly_productivity"``, with fallback to ``"productivity"`` or ``"count"``).

    Returns columns ``[author_id, t_break, b, m1, m2, rss]``.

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
    schema = _schema_of(yearly_counts)
    resolved_count = _resolve_column(
        schema,
        count_col,
        default_col="yearly_productivity",
        fallbacks=(Cols.PRODUCTIVITY, "count"),
        table_name="yearly_counts",
    )
    df = _collect_columns(
        yearly_counts,
        [author_col, year_col, resolved_count],
        non_null=[author_col, year_col, resolved_count],
        table_name="yearly_counts",
    )
    tbl = core.yearly_productivity_trajectory(
        df[author_col],
        df[year_col],
        df[resolved_count],
        fill_missing_years=fill_missing_years,
    )
    return finalize_output(_to_df(tbl, {"author_id": author_col}), output)


def pivot_score(
    paper_authors: Frame,
    papers: Frame,
    paper_items: Frame,
    *,
    metric: PivotMetric = "cosine",
    previous_k: int | None = None,
    year_window: int | None = None,
    strict_prior_year: bool = False,
    use_idf: bool = False,
    idf_smooth: bool = True,
    item_weights: Frame | None = None,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_paper_col: str | None = None,
    item_col: str | None = None,
    weight_col: str = "weight",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Hill et al. (2025) research pivot scores across author careers.

    ``paper_items`` maps papers to fields, venues, or cited items (auto-detecting
    ``paper_id``/``citing_paper_id`` and ``field_id``/``source_id``/``cited_paper_id``
    when ``item_paper_col`` or ``item_col`` are omitted).

    Returns columns ``[author_id, paper_id, year, pivot_score, similarity,
    cosine_similarity]``.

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
    pa_df = _collect_columns(
        paper_authors,
        [author_col, paper_col],
        non_null=[author_col, paper_col],
        table_name="paper_authors",
    )
    p_df = _collect_columns(
        papers,
        [paper_col, year_col],
        non_null=[paper_col],
        table_name="papers",
    )

    pi_schema = _schema_of(paper_items)
    pi_names = set(pi_schema.names())
    if item_paper_col is not None:
        resolved_pi_paper = item_paper_col
    elif paper_col in pi_names:
        resolved_pi_paper = paper_col
    elif Cols.CITING_PAPER_ID in pi_names:
        resolved_pi_paper = Cols.CITING_PAPER_ID
    else:
        raise SchemaValidationError(
            f"Table 'paper_items' missing paper column ('{paper_col}' or "
            f"'{Cols.CITING_PAPER_ID}'); available: {sorted(pi_names)}"
        )

    if item_col is not None:
        resolved_item = item_col
    else:
        resolved_item_opt = next(
            (
                cand
                for cand in (
                    Cols.FIELD_ID,
                    Cols.SOURCE_ID,
                    Cols.CITED_PAPER_ID,
                    "item_id",
                )
                if cand in pi_names
            ),
            None,
        )
        if resolved_item_opt is None:
            raise SchemaValidationError(
                f"Could not infer item column in 'paper_items'; specify 'item_col' "
                f"(available: {sorted(pi_names)})"
            )
        resolved_item = resolved_item_opt

    pi_df = _collect_columns(
        paper_items,
        [resolved_pi_paper, resolved_item],
        non_null=[resolved_pi_paper, resolved_item],
        table_name="paper_items",
    )

    w_item_ids: pl.Series | None = None
    w_vals: pl.Series | None = None
    if item_weights is not None:
        iw_schema = _schema_of(item_weights)
        iw_names = set(iw_schema.names())
        iw_id_col = (
            resolved_item
            if resolved_item in iw_names
            else ("item_id" if "item_id" in iw_names else resolved_item)
        )
        iw_df = _collect_columns(
            item_weights,
            [iw_id_col, weight_col],
            non_null=[iw_id_col, weight_col],
            table_name="item_weights",
        )
        w_item_ids = iw_df[iw_id_col]
        w_vals = iw_df[weight_col]

    tbl = core.pivot_score(
        pa_df[author_col],
        pa_df[paper_col],
        p_df[paper_col],
        p_df[year_col],
        pi_df[resolved_pi_paper],
        pi_df[resolved_item],
        metric=metric,
        previous_k=previous_k,
        year_window=year_window,
        strict_prior_year=strict_prior_year,
        use_idf=use_idf,
        idf_smooth=idf_smooth,
        weight_item_ids=w_item_ids,
        item_weights=w_vals,
    )
    return finalize_output(
        _to_df(
            tbl,
            {"author_id": author_col, "paper_id": paper_col, "year": year_col},
        ),
        output,
    )


def career_cociting_network_topics(
    paper_authors: Frame,
    paper_refs: Frame,
    papers: Frame,
    *,
    focus_author_ids: IdInput | None = None,
    min_shared_refs: int = 1,
    drop_unreferenced_papers: bool = True,
    resolution: float = 1.0,
    seed: int | None = None,
    null_shuffles: int = 0,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> CareerTopicsResult:
    """Compute Zeng et al. (2019) career co-citing topic communities and switching stats.

    Returns :class:`CareerTopicsResult` ``(papers, authors)`` where:

    - ``papers`` has ``[author_id, paper_id, year, topic_community, degree]``
    - ``authors`` has ``[author_id, lcc_size, num_topics, modularity, switch_count,
      switch_probability, null_switch_mean, null_switch_std, switch_z_score,
      relative_switching]``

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

    With ``output=``, the primary ``papers`` table is written to the given path and
    ``authors`` is written beside it with the field name inserted before the suffix
    (for example ``result.parquet`` plus ``result.authors.parquet``).
    """
    core = _get_core()
    pa_df = _collect_columns(
        paper_authors,
        [author_col, paper_col],
        non_null=[author_col, paper_col],
        table_name="paper_authors",
    )
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    p_df = _collect_columns(
        papers,
        [paper_col, year_col],
        non_null=[paper_col],
        table_name="papers",
    )
    focus_series = (
        _extract_id_series(
            focus_author_ids,
            id_dtype=pa_df[author_col].dtype,
            col_name=author_col,
            param_name="focus_author_ids",
        )
        if focus_author_ids is not None
        else None
    )

    papers_tbl, authors_tbl = core.career_cociting_network_topics(
        pa_df[author_col],
        pa_df[paper_col],
        refs_df[citing_col],
        refs_df[cited_col],
        p_df[paper_col],
        p_df[year_col],
        focus_author_ids=focus_series,
        min_shared_refs=min_shared_refs,
        drop_unreferenced_papers=drop_unreferenced_papers,
        resolution=resolution,
        seed=seed,
        null_shuffles=null_shuffles,
    )
    return finalize_output(
        CareerTopicsResult(
            papers=_to_df(
                papers_tbl,
                {"author_id": author_col, "paper_id": paper_col, "year": year_col},
            ),
            authors=_to_df(authors_tbl, {"author_id": author_col}),
        ),
        output,
    )


__all__ = [
    "CareerTopicsResult",
    "HotStreakPenaltyMode",
    "HotStreakResult",
    "PivotMetric",
    "QFactorBaseline",
    "author_career_span",
    "author_productivity",
    "author_top_field",
    "author_yearly_productivity",
    "c_index",
    "career_cociting_network_topics",
    "career_hotstreak",
    "g_index",
    "h_index",
    "p_index",
    "pivot_score",
    "q_factor",
    "yearly_productivity_trajectory",
]
