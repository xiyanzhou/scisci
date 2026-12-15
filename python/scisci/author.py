"""Author-level productivity, impact indices, career hits, hot streaks, pivots, and topics.

Table inputs accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pandas.DataFrame``,
or ``pyarrow.Table``, with explicit ``*_col`` column names. Multi-table functions
accept ``ColSpec`` (a single column name, a tuple per table, or a ``{table: col}``
mapping). Pass ``output=`` to write results to disk (format inferred from suffix).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import polars as pl

from scisci._bridge import (
    ColSpec,
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _parse_vector_column,
    _resolve_column,
    _schema_of,
    _to_df,
    finalize_output,
    resolve_table_cols,
)
from scisci._polars import (
    _preserve_frame_type,
    _require_columns,
    _resolve_metric_col,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

AuthorImpactMetric = Literal["h", "g", "c", "p", "q"]
CareerHitsDetail = Literal["summary", "events"]
CareerPivotMethod = Literal["discrete", "semantic"]
QFactorBaseline = Literal["zero", "global_mean", "fixed"]
HotStreakPenaltyMode = Literal["full", "streak_only"]
PivotMetric = Literal["cosine", "jaccard"]
NNormMode = Literal["sinatra", "zero_one"]
TieBreak = Literal["first", "last", "mean"]

_VALID_IMPACT_METRICS: frozenset[str] = frozenset({"h", "g", "c", "p", "q"})
_VALID_HITS_DETAIL: frozenset[str] = frozenset({"summary", "events"})
_VALID_PIVOT_METHODS: frozenset[str] = frozenset({"discrete", "semantic"})
_VALID_N_NORM_MODES: frozenset[str] = frozenset({"sinatra", "zero_one"})
_VALID_TIE_BREAKS: frozenset[str] = frozenset({"first", "last", "mean"})


class HotStreakResult(NamedTuple):
    """Structured result for :func:`hotstreak` (unpackable as ``(authors, streaks)``)."""

    authors: pl.DataFrame
    streaks: pl.DataFrame


class CareerTopicsResult(NamedTuple):
    """Structured result for :func:`career_topics` (unpackable as ``(papers, authors)``)."""

    papers: pl.DataFrame
    authors: pl.DataFrame


def _collect_author_citations(
    paper_authors: Frame,
    papers: Frame | None,
    *,
    author_col: str,
    paper_col: ColSpec,
    citation_col: str,
) -> pl.DataFrame:
    """Collect deduplicated ``(author_col, _cit)`` via streaming Polars for impact indices."""
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, pa_paper_col], table_name="paper_authors")
        p_schema = _require_columns(p_lf, [p_paper_col], table_name="papers")
        resolved_cit = _resolve_column(
            p_schema,
            citation_col,
            default_col="citation_count",
            fallbacks=(Cols.CITED_BY_COUNT,),
            table_name="papers",
        )
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
            .unique(subset=[author_col, pa_paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(resolved_cit).alias("_cit"))
            .filter(pl.col("_p_join").is_not_null())
            .unique(subset=["_p_join"], keep="last")
        )
        return (
            pa_clean.join(p_clean, left_on=pa_paper_col, right_on="_p_join", how="inner")
            .select(pl.col(author_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    (pa_paper_col,) = resolve_table_cols(paper_col, ("paper_authors",), default=Cols.PAPER_ID)
    pa_schema = _require_columns(pa_lf, [author_col], table_name="paper_authors")
    resolved_cit = _resolve_column(
        pa_schema,
        citation_col,
        default_col="citation_count",
        fallbacks=(Cols.CITED_BY_COUNT,),
        table_name="paper_authors",
    )
    if pa_paper_col in pa_schema:
        return (
            pa_lf.select(
                pl.col(author_col),
                pl.col(pa_paper_col),
                pl.col(resolved_cit).alias("_cit"),
            )
            .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
            .unique(subset=[author_col, pa_paper_col], keep="last")
            .select(pl.col(author_col), pl.col("_cit"))
            .collect(engine="streaming")
        )

    return (
        pa_lf.select(pl.col(author_col), pl.col(resolved_cit).alias("_cit"))
        .filter(pl.col(author_col).is_not_null())
        .collect(engine="streaming")
    )


def _author_productivity_lf(
    pa_lf: pl.LazyFrame,
    *,
    author_col: str,
    paper_col: str,
) -> pl.LazyFrame:
    _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
    return (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .group_by(author_col)
        .agg(pl.col(paper_col).n_unique().cast(pl.UInt32).alias(Cols.PRODUCTIVITY))
    )


def _author_yearly_productivity_lf(
    pa_lf: pl.LazyFrame,
    p_lf: pl.LazyFrame | None,
    *,
    author_col: str,
    paper_col: ColSpec,
    year_col: str,
) -> pl.LazyFrame:
    if p_lf is not None:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        _require_columns(pa_lf, [author_col, pa_paper_col], table_name="paper_authors")
        _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
            .unique(subset=[author_col, pa_paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(year_col))
            .filter(pl.col("_p_join").is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=["_p_join"])
        )
        joined = pa_clean.join(p_clean, left_on=pa_paper_col, right_on="_p_join", how="inner")
    else:
        (pa_paper_col,) = resolve_table_cols(
            paper_col, ("paper_authors",), default=Cols.PAPER_ID
        )
        _require_columns(
            pa_lf, [author_col, pa_paper_col, year_col], table_name="paper_authors"
        )
        joined = pa_lf.select(
            pl.col(author_col), pl.col(pa_paper_col), pl.col(year_col)
        ).filter(
            pl.col(author_col).is_not_null()
            & pl.col(pa_paper_col).is_not_null()
            & pl.col(year_col).is_not_null()
        )

    return joined.group_by([author_col, year_col]).agg(
        pl.col(pa_paper_col).n_unique().cast(pl.UInt32).alias("yearly_productivity")
    )


def _author_career_span_lf(
    pa_lf: pl.LazyFrame,
    p_lf: pl.LazyFrame,
    *,
    inclusive: bool,
    author_col: str,
    pa_paper_col: str,
    p_paper_col: str,
    year_col: str,
) -> pl.LazyFrame:
    _require_columns(pa_lf, [author_col, pa_paper_col], table_name="paper_authors")
    _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
        .unique(subset=[author_col, pa_paper_col])
    )
    p_clean = (
        p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(year_col))
        .filter(pl.col("_p_join").is_not_null() & pl.col(year_col).is_not_null())
        .unique(subset=["_p_join"])
    )
    joined = pa_clean.join(p_clean, left_on=pa_paper_col, right_on="_p_join", how="inner")
    offset = 1 if inclusive else 0
    return (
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


def _author_top_field_lf(
    pa_lf: pl.LazyFrame,
    pf_lf: pl.LazyFrame,
    *,
    fractional_field_counts: bool,
    author_col: str,
    pa_paper_col: str,
    pf_paper_col: str,
    field_col: str,
) -> pl.LazyFrame:
    _require_columns(pa_lf, [author_col, pa_paper_col], table_name="paper_authors")
    _require_columns(pf_lf, [pf_paper_col, field_col], table_name="paper_fields")

    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
        .unique(subset=[author_col, pa_paper_col])
    )
    pf_clean = (
        pf_lf.select(pl.col(pf_paper_col).alias("_pf_join"), pl.col(field_col))
        .filter(pl.col("_pf_join").is_not_null() & pl.col(field_col).is_not_null())
        .unique(subset=["_pf_join", field_col])
    )
    if fractional_field_counts:
        pf_weighted = pf_clean.with_columns(
            (1.0 / pl.len().over("_pf_join").cast(pl.Float64)).alias("_w")
        )
    else:
        pf_weighted = pf_clean.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    field_totals = (
        pa_clean.join(pf_weighted, left_on=pa_paper_col, right_on="_pf_join", how="inner")
        .group_by([author_col, field_col])
        .agg(pl.col("_w").sum().alias("field_weight"))
    )
    return field_totals.group_by(author_col).agg(
        pl.col(field_col)
        .sort_by(["field_weight", field_col], descending=[True, False])
        .first()
        .alias(field_col),
        pl.col("field_weight").max().alias("field_weight"),
    )


def _build_author_careers(
    paper_authors: Frame,
    papers: Frame,
    *,
    paper_col: ColSpec,
    author_col: str,
    year_col: str,
    date_col: str | None,
    extra_cols: Sequence[str],
    min_papers: int,
) -> tuple[pl.LazyFrame, list[str], str]:
    """Build chronologically ordered, 1-indexed per-author publication sequences."""
    if min_papers < 1:
        raise ValueError(f"min_papers must be >= 1, got {min_papers}")

    pa_paper_col, p_paper_col = resolve_table_cols(
        paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
    )
    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers)

    _require_columns(pa_lf, [pa_paper_col, author_col], table_name="paper_authors")
    p_schema = _require_columns(p_lf, [p_paper_col, year_col, *extra_cols], table_name="papers")
    p_names = set(p_schema.names())

    resolved_date_col: str | None = None
    if date_col is not None:
        _require_columns(p_lf, [date_col], table_name="papers")
        resolved_date_col = date_col
    elif Cols.PUBLICATION_DATE in p_names:
        resolved_date_col = Cols.PUBLICATION_DATE

    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
        .unique(subset=[author_col, pa_paper_col])
    )

    p_select_cols = list(dict.fromkeys([p_paper_col, year_col, *extra_cols]))
    if resolved_date_col is not None and resolved_date_col not in p_select_cols:
        p_select_cols.append(resolved_date_col)

    p_clean = (
        p_lf.select(
            [
                pl.col(c).alias(pa_paper_col) if c == p_paper_col else pl.col(c)
                for c in p_select_cols
            ]
        )
        .filter(pl.col(pa_paper_col).is_not_null() & pl.col(year_col).is_not_null())
        .unique(subset=[pa_paper_col])
    )

    sort_cols = [author_col, year_col]
    if resolved_date_col is not None:
        sort_cols.append(resolved_date_col)
    sort_cols.append(pa_paper_col)

    careers = (
        pa_clean.join(p_clean, on=pa_paper_col, how="inner")
        .sort(sort_cols, nulls_last=True)
        .with_columns(
            pl.int_range(1, pl.len() + 1).over(author_col).cast(pl.Int64).alias("_k"),
            pl.len().over(author_col).cast(pl.UInt32).alias("_n"),
            pl.col(year_col).cast(pl.Int32).min().over(author_col).alias("_y_first"),
            pl.col(year_col).cast(pl.Int32).max().over(author_col).alias("_y_last"),
        )
    )
    if min_papers > 1:
        careers = careers.filter(pl.col("_n") >= min_papers)

    return careers, sort_cols, pa_paper_col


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

    core = _get_core()
    df = _collect_author_citations(
        paper_authors,
        papers,
        author_col=author_col,
        paper_col=paper_col,
        citation_col=citation_col,
    )
    q_baseline: QFactorBaseline = "global_mean" if baseline is None else baseline

    tables: list[pl.DataFrame] = []
    for metric in requested:
        if metric == "h":
            tbl = core.compute_h_index(df[author_col], df["_cit"])
        elif metric == "g":
            tbl = core.compute_g_index(df[author_col], df["_cit"])
        elif metric == "c":
            tbl = core.compute_c_index(df[author_col], df["_cit"])
        elif metric == "p":
            tbl = core.compute_p_index(df[author_col], df["_cit"])
        else:
            tbl = core.compute_q_factor(
                df[author_col],
                df["_cit"],
                baseline=q_baseline,
                mu_p=mu_p,
            )
        tables.append(_to_df(tbl, {"entity_id": author_col}))

    combined = tables[0]
    for tbl_df in tables[1:]:
        combined = combined.join(tbl_df, on=author_col, how="full", coalesce=True)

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
        yearly_lf = _author_yearly_productivity_lf(
            pa_lf,
            p_lf,
            author_col=author_col,
            paper_col=paper_col,
            year_col=year_col,
        )
        if fill_missing_years:
            core = _get_core()
            y_df = yearly_lf.filter(
                pl.col(author_col).is_not_null()
                & pl.col(year_col).is_not_null()
                & pl.col("yearly_productivity").is_not_null()
            ).collect(engine="streaming")
            tbl = core.yearly_productivity_trajectory(
                y_df[author_col],
                y_df[year_col],
                y_df["yearly_productivity"],
                fill_missing_years=True,
            )
            return finalize_output(
                _to_df(tbl, {"author_id": author_col}),
                output,
                inputs=(paper_authors, papers),
            )
        return _preserve_frame_type(
            yearly_lf,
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

    out = _author_productivity_lf(pa_lf, author_col=author_col, paper_col=pa_paper_col)
    if p_lf is not None:
        span_lf = _author_career_span_lf(
            pa_lf,
            p_lf,
            inclusive=inclusive,
            author_col=author_col,
            pa_paper_col=pa_paper_col,
            p_paper_col=p_paper_col,
            year_col=year_col,
        )
        out = out.join(span_lf, on=author_col, how="left")
    if pf_lf is not None:
        field_lf = _author_top_field_lf(
            pa_lf,
            pf_lf,
            fractional_field_counts=fractional_field_counts,
            author_col=author_col,
            pa_paper_col=pa_paper_col,
            pf_paper_col=pf_paper_col,
            field_col=field_col,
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
    if n_norm_mode not in _VALID_N_NORM_MODES:
        raise ValueError(
            f"n_norm_mode must be one of {sorted(_VALID_N_NORM_MODES)}, got {n_norm_mode!r}"
        )

    if detail == "events":
        if hit_col is None:
            raise ValueError("hit_col is required when detail='events'")
        careers, _, out_paper_col = _build_author_careers(
            paper_authors,
            papers,
            paper_col=paper_col,
            author_col=author_col,
            year_col=year_col,
            date_col=date_col,
            extra_cols=[hit_col],
            min_papers=min_papers,
        )
        hits = (
            careers.filter(pl.col(hit_col).cast(pl.Float64).fill_null(0.0) > 0.0)
            .sort([author_col, "_k"])
            .with_columns(
                (pl.col("_y_last") - pl.col("_y_first")).cast(pl.Int32).alias("_span"),
                (pl.col("_k") - pl.col("_k").shift(1).over(author_col))
                .cast(pl.UInt32)
                .alias("prev_hit_index_gap"),
                (
                    pl.col(year_col).cast(pl.Int32)
                    - pl.col(year_col).cast(pl.Int32).shift(1).over(author_col)
                )
                .cast(pl.Int32)
                .alias("prev_hit_year_gap"),
            )
        )
        if n_norm_mode == "sinatra":
            n_norm_expr = (pl.col("_k").cast(pl.Float64) / pl.col("_n").cast(pl.Float64)).alias(
                "n_norm"
            )
        else:
            n_norm_expr = (
                pl.when(pl.col("_n") >= 2)
                .then(
                    (pl.col("_k").cast(pl.Float64) - 1.0)
                    / (pl.col("_n").cast(pl.Float64) - 1.0)
                )
                .otherwise(None)
                .alias("n_norm")
            )
        out = hits.select(
            pl.col(author_col),
            pl.col(out_paper_col),
            pl.col(year_col),
            pl.col("_k").cast(pl.UInt32).alias("career_index"),
            pl.col("_n").alias("n_total"),
            n_norm_expr,
            pl.when(pl.col("_span") > 0)
            .then(
                (pl.col(year_col).cast(pl.Int32) - pl.col("_y_first")).cast(pl.Float64)
                / pl.col("_span").cast(pl.Float64)
            )
            .otherwise(None)
            .alias("t_norm"),
            pl.col("prev_hit_index_gap"),
            pl.col("prev_hit_year_gap"),
        )
        return _preserve_frame_type(out, paper_authors, papers, output=output)

    if tie_break not in _VALID_TIE_BREAKS:
        raise ValueError(
            f"tie_break must be one of {sorted(_VALID_TIE_BREAKS)}, got {tie_break!r}"
        )
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")

    p_schema = _to_lazy(papers).collect_schema()
    resolved_impact = _resolve_metric_col(p_schema, impact_col, table_name="papers")
    extra_cols = [resolved_impact]
    if hit_col is not None and hit_col != resolved_impact:
        extra_cols.append(hit_col)

    careers, _, _ = _build_author_careers(
        paper_authors,
        papers,
        paper_col=paper_col,
        author_col=author_col,
        year_col=year_col,
        date_col=date_col,
        extra_cols=extra_cols,
        min_papers=min_papers,
    )

    careers = careers.with_columns(
        pl.col(resolved_impact).cast(pl.Float64).fill_null(0.0).alias("_impact"),
        pl.col(year_col).cast(pl.Int32).alias("_year_i32"),
    ).with_columns(
        pl.col("_impact").max().over(author_col).alias("_c_max"),
    )

    is_max = pl.col("_impact") == pl.col("_c_max")
    if tie_break == "first":
        n_star_agg = pl.col("_k").filter(is_max).min().cast(pl.Float64).alias("_n_star_raw")
        y_star_agg = pl.col("_year_i32").filter(is_max).min().cast(pl.Float64).alias("_y_star_raw")
    elif tie_break == "last":
        n_star_agg = pl.col("_k").filter(is_max).max().cast(pl.Float64).alias("_n_star_raw")
        y_star_agg = pl.col("_year_i32").filter(is_max).max().cast(pl.Float64).alias("_y_star_raw")
    else:
        n_star_agg = pl.col("_k").filter(is_max).mean().cast(pl.Float64).alias("_n_star_raw")
        y_star_agg = pl.col("_year_i32").filter(is_max).mean().cast(pl.Float64).alias("_y_star_raw")

    k_desc = tie_break == "last"
    summary = careers.group_by(author_col).agg(
        pl.len().cast(pl.UInt32).alias("n_total"),
        pl.col("_y_first").first().alias("_y_first"),
        (pl.col("_y_last").first() - pl.col("_y_first").first())
        .cast(pl.Int32)
        .alias("career_length"),
        pl.col("_c_max").first().alias("max_impact"),
        n_star_agg,
        y_star_agg,
        pl.col("_k")
        .sort_by(["_impact", "_k"], descending=[True, k_desc])
        .get(0, null_on_oob=True)
        .alias("_k1"),
        pl.col("_k")
        .sort_by(["_impact", "_k"], descending=[True, k_desc])
        .get(1, null_on_oob=True)
        .alias("_k2"),
        pl.col("_year_i32")
        .sort_by(["_impact", "_k"], descending=[True, k_desc])
        .get(0, null_on_oob=True)
        .alias("_y1"),
        pl.col("_year_i32")
        .sort_by(["_impact", "_k"], descending=[True, k_desc])
        .get(1, null_on_oob=True)
        .alias("_y2"),
    )

    valid_max = (pl.col("max_impact") > 0.0) if require_positive_max else pl.lit(True)
    if n_norm_mode == "sinatra":
        n_star_norm_expr = (
            pl.when(valid_max)
            .then(pl.col("_n_star_raw") / pl.col("n_total").cast(pl.Float64))
            .otherwise(None)
            .alias("n_star_norm")
        )
    else:
        n_star_norm_expr = (
            pl.when(valid_max & (pl.col("n_total") >= 2))
            .then((pl.col("_n_star_raw") - 1.0) / (pl.col("n_total").cast(pl.Float64) - 1.0))
            .otherwise(None)
            .alias("n_star_norm")
        )

    t_star_raw = pl.col("_y_star_raw") - pl.col("_y_first").cast(pl.Float64)
    has_top2 = valid_max & (pl.col("n_total") >= 2)
    top2_idx_gap_raw = (pl.col("_k1") - pl.col("_k2")).abs().cast(pl.UInt32)
    top2_yr_gap_raw = (pl.col("_y1") - pl.col("_y2")).abs().cast(pl.Int32)

    out = summary.select(
        pl.col(author_col),
        pl.when(valid_max).then(pl.col("_n_star_raw")).otherwise(None).alias("n_star"),
        pl.col("n_total"),
        n_star_norm_expr,
        pl.when(valid_max).then(t_star_raw).otherwise(None).alias("t_star"),
        pl.col("career_length"),
        pl.when(valid_max & (pl.col("career_length") > 0))
        .then(t_star_raw / pl.col("career_length").cast(pl.Float64))
        .otherwise(None)
        .alias("t_star_norm"),
        pl.col("max_impact"),
        pl.when(has_top2).then(top2_idx_gap_raw).otherwise(None).alias("top2_index_gap"),
        pl.when(has_top2)
        .then(top2_idx_gap_raw.cast(pl.Float64) / pl.col("n_total").cast(pl.Float64))
        .otherwise(None)
        .alias("top2_index_gap_norm"),
        pl.when(has_top2).then(top2_yr_gap_raw).otherwise(None).alias("top2_year_gap"),
        pl.when(has_top2 & (pl.col("career_length") > 0))
        .then(top2_yr_gap_raw.cast(pl.Float64) / pl.col("career_length").cast(pl.Float64))
        .otherwise(None)
        .alias("top2_year_gap_norm"),
    )

    if hit_col is not None:
        hit_stats = (
            careers.filter(pl.col(hit_col).cast(pl.Float64).fill_null(0.0) > 0.0)
            .sort([author_col, "_k"])
            .with_columns(
                (pl.col("_k") - pl.col("_k").shift(1).over(author_col))
                .cast(pl.Float64)
                .alias("_gap_k"),
                (pl.col("_year_i32") - pl.col("_year_i32").shift(1).over(author_col))
                .cast(pl.Float64)
                .alias("_gap_y"),
            )
            .group_by(author_col)
            .agg(
                pl.len().cast(pl.UInt32).alias("hit_count"),
                pl.col("_gap_k").mean().alias("mean_inter_hit_index_gap"),
                pl.col("_gap_k").std(ddof=ddof).alias("std_inter_hit_index_gap"),
                pl.col("_gap_y").mean().alias("mean_inter_hit_year_gap"),
            )
        )
        out = (
            out.join(hit_stats, on=author_col, how="left")
            .with_columns(pl.col("hit_count").fill_null(0).cast(pl.UInt32))
            .with_columns(
                pl.when(
                    (pl.col("hit_count") >= 3)
                    & pl.col("std_inter_hit_index_gap").is_not_null()
                    & pl.col("mean_inter_hit_index_gap").is_not_null()
                    & (
                        (pl.col("std_inter_hit_index_gap") + pl.col("mean_inter_hit_index_gap"))
                        > 0.0
                    )
                )
                .then(
                    (pl.col("std_inter_hit_index_gap") - pl.col("mean_inter_hit_index_gap"))
                    / (pl.col("std_inter_hit_index_gap") + pl.col("mean_inter_hit_index_gap"))
                )
                .otherwise(None)
                .alias("burstiness")
            )
        )

    return _preserve_frame_type(out, paper_authors, papers, output=output)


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
    """Detect career hot streaks via 1D dynamic programming (Liu et al. 2018/2021).

    Returns :class:`HotStreakResult` ``(authors, streaks)``. With ``output=``,
    writes ``authors`` to ``output`` and ``streaks`` beside it with ``.streaks``
    inserted before the suffix.
    """
    core = _get_core()
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, pa_paper_col], table_name="paper_authors")
        p_schema = _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
        resolved_cit = _resolve_column(
            p_schema,
            citation_col,
            default_col="citation_count",
            fallbacks=(Cols.CITED_BY_COUNT,),
            table_name="papers",
        )
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(pa_paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(pa_paper_col).is_not_null())
            .unique(subset=[author_col, pa_paper_col])
        )
        p_clean = (
            p_lf.select(
                pl.col(p_paper_col).alias("_p_join"),
                pl.col(year_col),
                pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_cit"),
            )
            .filter(pl.col("_p_join").is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=["_p_join"], keep="last")
        )
        df = (
            pa_clean.join(p_clean, left_on=pa_paper_col, right_on="_p_join", how="inner")
            .select(
                pl.col(author_col), pl.col(pa_paper_col), pl.col(year_col), pl.col("_cit")
            )
            .collect(engine="streaming")
        )
    else:
        (pa_paper_col,) = resolve_table_cols(
            paper_col, ("paper_authors",), default=Cols.PAPER_ID
        )
        pa_schema = _require_columns(
            pa_lf,
            [author_col, pa_paper_col, year_col],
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
                pl.col(pa_paper_col),
                pl.col(year_col),
                pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_cit"),
            )
            .filter(
                pl.col(author_col).is_not_null()
                & pl.col(pa_paper_col).is_not_null()
                & pl.col(year_col).is_not_null()
            )
            .unique(subset=[author_col, pa_paper_col], keep="last")
            .collect(engine="streaming")
        )

    authors_tbl, streaks_tbl = core.career_hotstreak(
        df[author_col],
        df[pa_paper_col],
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
        inputs=(paper_authors, papers),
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

    core = _get_core()
    if method == "semantic":
        if paper_embeddings is None:
            raise ValueError("paper_embeddings is required when method='semantic'")
        pa_paper_col, p_paper_col, emb_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers", "paper_embeddings"), default=Cols.PAPER_ID
        )
        pa_df = _collect_columns(
            paper_authors,
            [author_col, pa_paper_col],
            non_null=[author_col, pa_paper_col],
            table_name="paper_authors",
        )
        p_df = _collect_columns(
            papers,
            [p_paper_col, year_col],
            non_null=[p_paper_col],
            table_name="papers",
        )
        emb_df = _parse_vector_column(
            _collect_columns(
                paper_embeddings,
                [emb_paper_col, embedding_col],
                non_null=[emb_paper_col],
                table_name="paper_embeddings",
            ),
            embedding_col,
        )
        tbl = core.semantic_career_pivot(
            pa_df[author_col],
            pa_df[pa_paper_col],
            p_df[p_paper_col],
            p_df[year_col],
            emb_df[emb_paper_col],
            emb_df[embedding_col],
            previous_k=previous_k,
            year_window=year_window,
            strict_prior_year=True if strict_prior_year is None else strict_prior_year,
        )
        return finalize_output(
            _to_df(tbl, {"author_id": author_col, "paper_id": pa_paper_col, "year": year_col}),
            output,
            inputs=(paper_authors, papers, paper_embeddings),
        )

    if paper_items is None:
        raise ValueError("paper_items is required when method='discrete'")

    pi_paper_from_spec: str | None = None
    if (isinstance(paper_col, (tuple, list)) and len(paper_col) == 3) or (
        isinstance(paper_col, Mapping) and "paper_items" in paper_col
    ):
        pa_paper_col, p_paper_col, pi_paper_from_spec = resolve_table_cols(
            paper_col, ("paper_authors", "papers", "paper_items"), default=Cols.PAPER_ID
        )
    else:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )

    pa_df = _collect_columns(
        paper_authors,
        [author_col, pa_paper_col],
        non_null=[author_col, pa_paper_col],
        table_name="paper_authors",
    )
    p_df = _collect_columns(
        papers,
        [p_paper_col, year_col],
        non_null=[p_paper_col],
        table_name="papers",
    )

    pi_schema = _schema_of(paper_items)
    pi_names = set(pi_schema.names())
    if item_paper_col is not None:
        resolved_pi_paper = item_paper_col
    elif pi_paper_from_spec is not None:
        resolved_pi_paper = pi_paper_from_spec
    elif pa_paper_col in pi_names:
        resolved_pi_paper = pa_paper_col
    elif p_paper_col in pi_names:
        resolved_pi_paper = p_paper_col
    elif Cols.CITING_PAPER_ID in pi_names:
        resolved_pi_paper = Cols.CITING_PAPER_ID
    else:
        raise SchemaValidationError(
            f"Table 'paper_items' missing paper column ('{pa_paper_col}' or "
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
        pa_df[pa_paper_col],
        p_df[p_paper_col],
        p_df[year_col],
        pi_df[resolved_pi_paper],
        pi_df[resolved_item],
        metric=metric,
        previous_k=previous_k,
        year_window=year_window,
        strict_prior_year=False if strict_prior_year is None else strict_prior_year,
        use_idf=use_idf,
        idf_smooth=idf_smooth,
        weight_item_ids=w_item_ids,
        item_weights=w_vals,
    )
    return finalize_output(
        _to_df(tbl, {"author_id": author_col, "paper_id": pa_paper_col, "year": year_col}),
        output,
        inputs=(paper_authors, papers, paper_items, item_weights),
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
    """Compute Zeng et al. (2019) career co-citing topic communities and switching statistics.

    Returns :class:`CareerTopicsResult` ``(papers, authors)``. With ``output=``,
    writes ``papers`` to ``output`` and ``authors`` beside it with ``.authors``
    inserted before the suffix.
    """
    if papers is None:
        pa_schema = _schema_of(paper_authors)
        if year_col not in pa_schema:
            raise ValueError(
                f"papers is required unless paper_authors contains '{year_col}'"
            )
        papers_input: Frame = paper_authors
    else:
        papers_input = papers

    core = _get_core()
    pa_paper_col, p_paper_col = resolve_table_cols(
        paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
    )
    pa_df = _collect_columns(
        paper_authors,
        [author_col, pa_paper_col],
        non_null=[author_col, pa_paper_col],
        table_name="paper_authors",
    )
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    p_df = _collect_columns(
        papers_input,
        [p_paper_col, year_col],
        non_null=[p_paper_col],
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
        pa_df[pa_paper_col],
        refs_df[citing_col],
        refs_df[cited_col],
        p_df[p_paper_col],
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
                {"author_id": author_col, "paper_id": pa_paper_col, "year": year_col},
            ),
            authors=_to_df(authors_tbl, {"author_id": author_col}),
        ),
        output,
        inputs=(paper_authors, paper_refs, papers, focus_author_ids),
    )


__all__ = [
    "AuthorImpactMetric",
    "CareerHitsDetail",
    "CareerPivotMethod",
    "CareerTopicsResult",
    "HotStreakPenaltyMode",
    "HotStreakResult",
    "NNormMode",
    "PivotMetric",
    "QFactorBaseline",
    "TieBreak",
    "author_impact",
    "author_profile",
    "career_hits",
    "career_pivot",
    "career_topics",
    "hotstreak",
]
