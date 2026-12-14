"""Hit paper, normalized citation, percentile, impact summary, and career hit timing metrics.

All functions in this module are pure-Polars streaming pipelines accepting either
:class:`polars.LazyFrame` or :class:`polars.DataFrame` and preserving input laziness.

References
----------
- Radicchi, Fortunato & Castellano (2008) *PNAS* 105:17268-17272 (field-normalized citations)
- Waltman, van Eck, van Leeuwen, Visser & van Raan (2011) *JOI* 5:37-47 (MNCS / PP_top)
- Waltman & Schreiber (2013) *JASIST* 64:829-841 (exact fractional tie-breaking ``PP_top_p``)
- Sinatra, Wang, Deville, Song & Barabasi (2016) *Science* 354:aaf5239 (Random Impact Rule)
- Liu, Wang, Sinatra, Giles, Song & Wang (2018) *Nature* 559:396-399 (career hot streaks & spacing)
- Goh & Barabasi (2008) *EPL* 81:48002 (inter-event burstiness)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import polars as pl

from scisci.io.tabular import OutputPath
from scisci.metrics._polars import (
    Frame,
    _format_hit_col_name,
    _over,
    _preserve_frame_type,
    _require_columns,
    _resolve_metric_col,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

MultiFieldPolicy = Literal["per_field", "mean"]
HitMultiFieldPolicy = Literal["per_field", "any", "mean"]
PercentileMethod = Literal["hazen", "strict"]
HitMethod = Literal["inclusive", "fractional"]
NNormMode = Literal["sinatra", "zero_one"]
TieBreak = Literal["first", "last", "mean"]
RankTieMethod = Literal["average", "min", "max", "dense", "ordinal"]

_VALID_MULTI_FIELD: frozenset[str] = frozenset({"per_field", "mean"})
_VALID_HIT_MULTI_FIELD: frozenset[str] = frozenset({"per_field", "any", "mean"})
_VALID_PERCENTILE_METHODS: frozenset[str] = frozenset({"hazen", "strict"})
_VALID_HIT_METHODS: frozenset[str] = frozenset({"inclusive", "fractional"})
_VALID_N_NORM_MODES: frozenset[str] = frozenset({"sinatra", "zero_one"})
_VALID_TIE_BREAKS: frozenset[str] = frozenset({"first", "last", "mean"})
_VALID_RANK_TIE_METHODS: frozenset[str] = frozenset({"average", "min", "max", "dense", "ordinal"})


def _prepare_cohort(
    papers: Frame,
    *,
    paper_fields: Frame | None,
    citation_col: str,
    paper_col: str,
    year_col: str,
    field_col: str,
    group_cols: Sequence[str] | None,
) -> tuple[pl.LazyFrame, str, tuple[str, ...]]:
    """Build a deduplicated lazy paper-cohort frame with ``_c`` (Float64) and validated groups."""
    papers_lf = _to_lazy(papers)
    p_schema = papers_lf.collect_schema()
    resolved_cit = _resolve_metric_col(p_schema, citation_col, table_name="papers")

    if paper_fields is not None:
        pf_lf = _to_lazy(paper_fields)
        _require_columns(pf_lf, [paper_col, field_col], table_name="paper_fields")
        groups = (field_col, year_col) if group_cols is None else tuple(dict.fromkeys(group_cols))

        paper_needed = [paper_col, *(c for c in groups if c != field_col)]
        paper_needed = list(dict.fromkeys(paper_needed))
        _require_columns(papers_lf, paper_needed, table_name="papers")

        pf_clean = (
            pf_lf.select(pl.col(paper_col), pl.col(field_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(field_col).is_not_null())
            .unique(subset=[paper_col, field_col])
        )

        non_null_expr = pl.col(paper_col).is_not_null()
        for col in groups:
            if col != field_col:
                non_null_expr = non_null_expr & pl.col(col).is_not_null()

        p_select = [pl.col(c) for c in paper_needed]
        p_select.append(pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_c"))
        p_clean = (
            papers_lf.select(p_select)
            .filter(non_null_expr)
            .unique(subset=[paper_col])
        )
        if field_col in groups:
            cohort = pf_clean.join(p_clean, on=paper_col, how="inner")
        else:
            cohort = p_clean.join(
                pf_clean.select(pl.col(paper_col)).unique(subset=[paper_col]),
                on=paper_col,
                how="semi",
            )
        return cohort, resolved_cit, groups

    p_names = set(p_schema.names())
    if group_cols is None:
        groups = (field_col, year_col) if field_col in p_names else (year_col,)
    else:
        groups = tuple(dict.fromkeys(group_cols))

    key_cols = list(dict.fromkeys([paper_col, *groups]))
    _require_columns(papers_lf, key_cols, table_name="papers")

    non_null_expr = pl.col(paper_col).is_not_null()
    for col in groups:
        non_null_expr = non_null_expr & pl.col(col).is_not_null()

    select_exprs = [pl.col(c) for c in key_cols]
    select_exprs.append(pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_c"))
    cohort = (
        papers_lf.select(select_exprs)
        .filter(non_null_expr)
        .unique(subset=key_cols)
    )
    return cohort, resolved_cit, groups


def normalized_citations(
    papers: Frame,
    *,
    paper_fields: Frame | None = None,
    citation_col: str = "citation_count",
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    field_col: str = Cols.FIELD_ID,
    group_cols: Sequence[str] | None = None,
    multi_field: MultiFieldPolicy = "per_field",
    output: OutputPath | None = None,
) -> Frame:
    """Compute Radicchi et al. (2008) cohort-normalized citations ``c_f = c / c_0``.

    Within each cohort defined by ``group_cols`` (defaulting to ``(field_id, year)``
    when ``paper_fields`` is provided or ``field_id`` exists in ``papers``, otherwise
    ``(year,)``), computes the cohort mean ``c0`` and ``normalized_citations = c / c0``
    (``null`` when ``c0 == 0``).

    Parameters
    ----------
    papers:
        Publication table containing ``paper_col``, ``citation_col`` (or fallback
        ``cited_by_count`` when using default ``"citation_count"``), and grouping columns.
    paper_fields:
        Optional paper-to-field table with ``(paper_col, field_col)``.
    citation_col:
        Citation metric column name (e.g., ``"citation_count"``, ``"c5"``, ``"c10"``).
    paper_col, year_col, field_col:
        Column name overrides.
    group_cols:
        Cohort grouping columns. Pass ``()`` for a single global cohort.
    multi_field:
        ``"per_field"`` emits one row per ``(paper, cohort)``; ``"mean"`` averages
        ``normalized_citations`` across all fields assigned to each paper (CWTS
        fractional field normalization).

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
    if multi_field not in _VALID_MULTI_FIELD:
        raise ValueError(
            f"multi_field must be one of {sorted(_VALID_MULTI_FIELD)}, got {multi_field!r}"
        )

    cohort, resolved_cit, groups = _prepare_cohort(
        papers,
        paper_fields=paper_fields,
        citation_col=citation_col,
        paper_col=paper_col,
        year_col=year_col,
        field_col=field_col,
        group_cols=group_cols,
    )

    scored = cohort.with_columns(
        _over(pl.col("_c").mean(), groups).alias("c0"),
    ).with_columns(
        pl.when(pl.col("c0") > 0.0)
        .then(pl.col("_c") / pl.col("c0"))
        .otherwise(None)
        .alias(Cols.NORMALIZED_CITATIONS)
    )

    if multi_field == "per_field":
        out = scored.select(
            pl.col(paper_col),
            *(pl.col(c) for c in groups),
            pl.col("_c").alias(resolved_cit),
            pl.col("c0"),
            pl.col(Cols.NORMALIZED_CITATIONS),
        )
    else:
        keep_groups = [c for c in groups if c != field_col]
        agg_keys = [paper_col, *keep_groups]
        out = scored.group_by(agg_keys).agg(
            pl.col("_c").first().alias(resolved_cit),
            pl.len().cast(pl.UInt32).alias("field_count"),
            pl.col(Cols.NORMALIZED_CITATIONS).mean().alias(Cols.NORMALIZED_CITATIONS),
        )

    return _preserve_frame_type(out, papers, paper_fields, output=output)


def citation_percentile(
    papers: Frame,
    *,
    paper_fields: Frame | None = None,
    method: PercentileMethod = "hazen",
    citation_col: str = "citation_count",
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    field_col: str = Cols.FIELD_ID,
    group_cols: Sequence[str] | None = None,
    multi_field: MultiFieldPolicy = "per_field",
    output: OutputPath | None = None,
) -> Frame:
    """Compute cohort citation percentiles in ``(0, 100)`` or ``[0, 100)``.

    - ``method="hazen"`` (default): exact Hazen mid-rank percentile
      ``100 * (n_< + 0.5 * n_=) / N``, whose exact cohort mean is ``50.0`` even
      under arbitrary integer citation ties.
    - ``method="strict"``: strict lower-tail percentile ``100 * n_< / N``.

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
    if method not in _VALID_PERCENTILE_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_PERCENTILE_METHODS)}, got {method!r}"
        )
    if multi_field not in _VALID_MULTI_FIELD:
        raise ValueError(
            f"multi_field must be one of {sorted(_VALID_MULTI_FIELD)}, got {multi_field!r}"
        )

    cohort, resolved_cit, groups = _prepare_cohort(
        papers,
        paper_fields=paper_fields,
        citation_col=citation_col,
        paper_col=paper_col,
        year_col=year_col,
        field_col=field_col,
        group_cols=group_cols,
    )

    n_expr = _over(pl.len(), groups).cast(pl.Float64)
    if method == "hazen":
        # Average 1-based rank satisfies r_avg = n_< + (n_= + 1) / 2, so r_avg - 0.5 = n_< + 0.5 * n_=.
        pct_expr = (
            (_over(pl.col("_c").rank(method="average", descending=False), groups) - 0.5)
            * 100.0
            / n_expr
        ).alias("citation_percentile")
    else:
        pct_expr = (
            (_over(pl.col("_c").rank(method="min", descending=False), groups).cast(pl.Float64) - 1.0)
            * 100.0
            / n_expr
        ).alias("citation_percentile")

    scored = cohort.with_columns(pct_expr)

    if multi_field == "per_field":
        out = scored.select(
            pl.col(paper_col),
            *(pl.col(c) for c in groups),
            pl.col("_c").alias(resolved_cit),
            pl.col("citation_percentile"),
        )
    else:
        keep_groups = [c for c in groups if c != field_col]
        agg_keys = [paper_col, *keep_groups]
        out = scored.group_by(agg_keys).agg(
            pl.col("_c").first().alias(resolved_cit),
            pl.len().cast(pl.UInt32).alias("field_count"),
            pl.col("citation_percentile").mean().alias("citation_percentile"),
        )

    return _preserve_frame_type(out, papers, paper_fields, output=output)


def hit_papers(
    papers: Frame,
    *,
    paper_fields: Frame | None = None,
    percentiles: Sequence[float] = (0.01, 0.05, 0.10),
    method: HitMethod = "inclusive",
    multi_field: HitMultiFieldPolicy = "per_field",
    require_positive: bool | None = None,
    citation_col: str = "citation_count",
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    field_col: str = Cols.FIELD_ID,
    group_cols: Sequence[str] | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Identify top-percentile hit papers within each cohort.

    Parameters
    ----------
    papers:
        Publication table with ``paper_col`` and ``citation_col`` (or ``cited_by_count``).
    paper_fields:
        Optional paper-to-field table with ``(paper_col, field_col)``.
    percentiles:
        Upper-tail fractions in ``(0, 1]`` (default ``(0.01, 0.05, 0.10)`` producing
        ``hit_1pct``, ``hit_5pct``, ``hit_10pct``).
    method:
        - ``"inclusive"``: boolean hit indicator ``(n_> < q * N)`` (gated by ``c > 0`` by
          default), matching Uzzi et al. (2013), Wu et al. (2019), and SciSciNet.
        - ``"fractional"``: exact Waltman & Schreiber (2013) fractional ``PP_top_p`` score
          in ``[0.0, 1.0]`` splitting boundary ties so every cohort sums to ``q * N``
          (mean ``=== q``) when ``require_positive=False``.
    multi_field:
        - ``"per_field"``: one row per ``(paper, cohort)``.
        - ``"any"``: collapse across fields per paper using logical OR (``inclusive``)
          or ``max`` (``fractional``).
        - ``"mean"``: CWTS fractional field average across each paper's assigned fields.
    require_positive:
        When ``True``, zero-citation papers are never hits. Defaults to ``True`` for
        ``method="inclusive"`` and ``False`` for ``method="fractional"`` (preserving the
        exact Waltman-Schreiber cohort sum ``q * N`` even when ties occur at zero).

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
    if method not in _VALID_HIT_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_HIT_METHODS)}, got {method!r}"
        )
    if multi_field not in _VALID_HIT_MULTI_FIELD:
        raise ValueError(
            f"multi_field must be one of {sorted(_VALID_HIT_MULTI_FIELD)}, got {multi_field!r}"
        )
    unique_percentiles = tuple(dict.fromkeys(percentiles))
    if not unique_percentiles:
        raise ValueError("percentiles must contain at least one value in (0, 1]")
    for q in unique_percentiles:
        if not (0.0 < q <= 1.0):
            raise ValueError(f"Percentile must be in (0, 1], got {q}")

    req_pos = (method == "inclusive") if require_positive is None else require_positive

    cohort, resolved_cit, groups = _prepare_cohort(
        papers,
        paper_fields=paper_fields,
        citation_col=citation_col,
        paper_col=paper_col,
        year_col=year_col,
        field_col=field_col,
        group_cols=group_cols,
    )

    rank_exprs: list[pl.Expr] = [
        _over(pl.col("_c").rank(method="min", descending=True), groups)
        .cast(pl.Float64)
        .alias("_r_min"),
        _over(pl.len(), groups).cast(pl.Float64).alias("_cohort_n"),
    ]
    if method == "fractional":
        rank_exprs.append(
            _over(pl.col("_c").rank(method="max", descending=True), groups)
            .cast(pl.Float64)
            .alias("_r_max")
        )

    ranked = cohort.with_columns(rank_exprs).with_columns(
        (pl.col("_r_min") - 1.0).alias("_n_gt")
    )
    if method == "fractional":
        ranked = ranked.with_columns((pl.col("_r_max") - pl.col("_r_min") + 1.0).alias("_n_eq"))

    hit_col_names: list[str] = []
    hit_exprs: list[pl.Expr] = []
    for q in unique_percentiles:
        col_name = _format_hit_col_name(q)
        hit_col_names.append(col_name)
        threshold = pl.col("_cohort_n") * pl.lit(float(q))
        if method == "inclusive":
            cond = pl.col("_n_gt") < threshold
            if req_pos:
                cond = (pl.col("_c") > 0.0) & cond
            hit_exprs.append(cond.alias(col_name))
        else:
            frac = (
                pl.when(pl.col("_r_max") <= threshold)
                .then(1.0)
                .when(pl.col("_n_gt") >= threshold)
                .then(0.0)
                .otherwise((threshold - pl.col("_n_gt")) / pl.col("_n_eq"))
                .cast(pl.Float64)
            )
            if req_pos:
                frac = pl.when(pl.col("_c") <= 0.0).then(0.0).otherwise(frac).cast(pl.Float64)
            hit_exprs.append(frac.alias(col_name))

    scored = ranked.with_columns(hit_exprs)

    if multi_field == "per_field":
        out = scored.select(
            pl.col(paper_col),
            *(pl.col(c) for c in groups),
            pl.col("_c").alias(resolved_cit),
            *(pl.col(c) for c in hit_col_names),
        )
    else:
        keep_groups = [c for c in groups if c != field_col]
        agg_keys = [paper_col, *keep_groups]
        aggs: list[pl.Expr] = [
            pl.col("_c").first().alias(resolved_cit),
            pl.len().cast(pl.UInt32).alias("field_count"),
        ]
        if multi_field == "any":
            for col_name in hit_col_names:
                if method == "inclusive":
                    aggs.append(pl.col(col_name).any().alias(col_name))
                else:
                    aggs.append(pl.col(col_name).max().alias(col_name))
        else:
            for col_name in hit_col_names:
                aggs.append(pl.col(col_name).cast(pl.Float64).mean().alias(col_name))
        out = scored.group_by(agg_keys).agg(aggs)

    return _preserve_frame_type(out, papers, paper_fields, output=output)


def group_impact_summary(
    papers_with_metrics: Frame,
    entity_table: Frame,
    *,
    group_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    fractional_credit: bool = False,
    normalized_col: str | None = Cols.NORMALIZED_CITATIONS,
    percentile_col: str | None = "citation_percentile",
    hit_cols: Sequence[str] | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Aggregate paper-level impact metrics to authors, institutions, venues, or custom groups.

    Computes ``pub_count``, ``mncs`` (Mean Normalized Citation Score), ``mean_percentile``,
    and for each hit column ``hit_<p>`` both ``hit_count_<p>`` and ``pp_top_<p>`` (hit rate).
    Multi-field rows in ``papers_with_metrics`` are first collapsed to paper-level means so
    multi-field papers are never double-counted.

    Parameters
    ----------
    papers_with_metrics:
        Paper-level (or paper-field-level) frame containing ``paper_col`` and one or more
        of ``normalized_col``, ``percentile_col``, or ``hit_*`` columns.
    entity_table:
        Relational frame mapping ``paper_col`` to ``group_col`` (e.g., ``paper_authors``
        or ``paper_sources``).
    group_col:
        Entity grouping column (default ``"author_id"``).
    paper_col:
        Paper identifier column (default ``"paper_id"``).
    fractional_credit:
        If ``True``, assigns weight ``w_{g,p} = 1 / k_p`` where ``k_p`` is the number of
        distinct entities of ``group_col`` on paper ``p``.
    normalized_col:
        Optional normalized-citation column name (defaults to ``"normalized_citations"``).
    percentile_col:
        Optional citation-percentile column name (defaults to ``"citation_percentile"``).
    hit_cols:
        Explicit hit columns to aggregate. When ``None``, auto-detects all columns in
        ``papers_with_metrics`` starting with ``"hit_"``.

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
    pm_lf = _to_lazy(papers_with_metrics)
    ent_lf = _to_lazy(entity_table)

    pm_schema = _require_columns(pm_lf, [paper_col], table_name="papers_with_metrics")
    _require_columns(ent_lf, [paper_col, group_col], table_name="entity_table")

    pm_names = set(pm_schema.names())
    has_norm = normalized_col is not None and normalized_col in pm_names
    has_pct = percentile_col is not None and percentile_col in pm_names

    if hit_cols is None:
        resolved_hits = [c for c in pm_schema.names() if c.startswith("hit_")]
    else:
        resolved_hits = list(dict.fromkeys(hit_cols))
        missing_hits = [c for c in resolved_hits if c not in pm_names]
        if missing_hits:
            raise SchemaValidationError(
                f"Table 'papers_with_metrics' missing hit column(s): {missing_hits} "
                f"(available: {sorted(pm_names)})"
            )

    if not has_norm and not has_pct and not resolved_hits:
        raise SchemaValidationError(
            "papers_with_metrics must contain at least one impact metric column "
            f"({normalized_col!r}, {percentile_col!r}, or 'hit_*'; available: {sorted(pm_names)})"
        )

    # Collapse potential multi-field rows to 1 paper-level row via CWTS mean across fields.
    paper_aggs: list[pl.Expr] = []
    if has_norm:
        assert normalized_col is not None
        paper_aggs.append(pl.col(normalized_col).cast(pl.Float64).mean().alias("_norm"))
    if has_pct:
        assert percentile_col is not None
        paper_aggs.append(pl.col(percentile_col).cast(pl.Float64).mean().alias("_pct"))
    for idx, hcol in enumerate(resolved_hits):
        paper_aggs.append(pl.col(hcol).cast(pl.Float64).mean().alias(f"_hit_{idx}"))

    paper_metrics = (
        pm_lf.filter(pl.col(paper_col).is_not_null())
        .group_by(paper_col)
        .agg(paper_aggs)
    )

    entities = (
        ent_lf.select(pl.col(paper_col), pl.col(group_col))
        .filter(pl.col(paper_col).is_not_null() & pl.col(group_col).is_not_null())
        .unique(subset=[paper_col, group_col])
    )
    if fractional_credit:
        entities = entities.with_columns(
            (1.0 / pl.len().over(paper_col).cast(pl.Float64)).alias("_w")
        )
    else:
        entities = entities.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    joined = entities.join(paper_metrics, on=paper_col, how="inner")

    def _weighted_mean(val_col: str, alias: str) -> pl.Expr:
        valid = pl.col(val_col).is_not_null()
        w_sum = pl.when(valid).then(pl.col("_w")).otherwise(0.0).sum()
        wv_sum = pl.when(valid).then(pl.col("_w") * pl.col(val_col)).otherwise(0.0).sum()
        return pl.when(w_sum > 0.0).then(wv_sum / w_sum).otherwise(None).alias(alias)

    summary_aggs: list[pl.Expr] = []
    if fractional_credit:
        summary_aggs.append(pl.col("_w").sum().alias("pub_count"))
    else:
        summary_aggs.append(pl.len().cast(pl.UInt32).alias("pub_count"))

    if has_norm:
        summary_aggs.append(_weighted_mean("_norm", "mncs"))
    if has_pct:
        summary_aggs.append(_weighted_mean("_pct", "mean_percentile"))

    for idx, hcol in enumerate(resolved_hits):
        suffix = hcol[4:] if hcol.startswith("hit_") else hcol
        val_name = f"_hit_{idx}"
        valid = pl.col(val_name).is_not_null()
        summary_aggs.append(
            pl.when(valid)
            .then(pl.col("_w") * pl.col(val_name))
            .otherwise(0.0)
            .sum()
            .alias(f"hit_count_{suffix}")
        )
        summary_aggs.append(_weighted_mean(val_name, f"pp_top_{suffix}"))

    out = joined.group_by(group_col).agg(summary_aggs)
    return _preserve_frame_type(out, papers_with_metrics, entity_table, output=output)


def _build_author_careers(
    paper_authors: Frame,
    papers: Frame,
    *,
    paper_col: str,
    author_col: str,
    year_col: str,
    date_col: str | None,
    extra_cols: Sequence[str],
    min_papers: int,
) -> tuple[pl.LazyFrame, list[str]]:
    """Build chronologically ordered, 1-indexed per-author publication sequences."""
    if min_papers < 1:
        raise ValueError(f"min_papers must be >= 1, got {min_papers}")

    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers)

    _require_columns(pa_lf, [paper_col, author_col], table_name="paper_authors")
    p_schema = _require_columns(p_lf, [paper_col, year_col, *extra_cols], table_name="papers")
    p_names = set(p_schema.names())

    resolved_date_col: str | None = None
    if date_col is not None:
        _require_columns(p_lf, [date_col], table_name="papers")
        resolved_date_col = date_col
    elif Cols.PUBLICATION_DATE in p_names:
        resolved_date_col = Cols.PUBLICATION_DATE

    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .unique(subset=[author_col, paper_col])
    )

    p_select_cols = list(dict.fromkeys([paper_col, year_col, *extra_cols]))
    if resolved_date_col is not None and resolved_date_col not in p_select_cols:
        p_select_cols.append(resolved_date_col)

    p_clean = (
        p_lf.select([pl.col(c) for c in p_select_cols])
        .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
        .unique(subset=[paper_col])
    )

    sort_cols = [author_col, year_col]
    if resolved_date_col is not None:
        sort_cols.append(resolved_date_col)
    sort_cols.append(paper_col)

    careers = (
        pa_clean.join(p_clean, on=paper_col, how="inner")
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

    return careers, sort_cols


def career_hit_timing(
    paper_authors: Frame,
    papers: Frame,
    *,
    impact_col: str = "citation_count",
    hit_col: str | None = None,
    n_norm_mode: NNormMode = "sinatra",
    tie_break: TieBreak = "first",
    min_papers: int = 1,
    require_positive_max: bool = True,
    ddof: int = 1,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    date_col: str | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Compute Sinatra et al. (2016) career hit timing and Liu et al. (2018) inter-hit spacing.

    For each author with at least ``min_papers`` publications ordered chronologically into
    ``1 .. N`` (career span ``T = y_N - y_1``), computes:

    - Highest-impact paper ``p*`` timing: ``n_star``, ``n_total``, ``n_star_norm``
      (``k* / N`` for ``n_norm_mode="sinatra"`` or ``(k* - 1) / (N - 1)`` for
      ``"zero_one"``), ``t_star``, ``career_length``, ``t_star_norm``, ``max_impact``.
    - Top-2 hit spacing (for ``N >= 2``): ``top2_index_gap``, ``top2_index_gap_norm``,
      ``top2_year_gap``, ``top2_year_gap_norm``.
    - When ``hit_col`` is provided: ``hit_count``, ``mean_inter_hit_index_gap``,
      ``std_inter_hit_index_gap``, ``mean_inter_hit_year_gap``, and Goh-Barabasi
      ``burstiness = (sigma - mu) / (sigma + mu)`` (defined for ``hit_count >= 3``).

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
    if n_norm_mode not in _VALID_N_NORM_MODES:
        raise ValueError(
            f"n_norm_mode must be one of {sorted(_VALID_N_NORM_MODES)}, got {n_norm_mode!r}"
        )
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

    careers, _ = _build_author_careers(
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
                    & ((pl.col("std_inter_hit_index_gap") + pl.col("mean_inter_hit_index_gap")) > 0.0)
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


def career_hit_events(
    paper_authors: Frame,
    papers: Frame,
    *,
    hit_col: str,
    n_norm_mode: NNormMode = "sinatra",
    min_papers: int = 1,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    date_col: str | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Emit per-hit career positions and inter-hit gaps for all hit papers per author.

    Returns one row per ``(author_id, paper_id)`` where ``hit_col`` is truthy / positive,
    with ``career_index``, ``n_total``, ``n_norm``, ``t_norm``, ``prev_hit_index_gap``,
    and ``prev_hit_year_gap``.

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
    if n_norm_mode not in _VALID_N_NORM_MODES:
        raise ValueError(
            f"n_norm_mode must be one of {sorted(_VALID_N_NORM_MODES)}, got {n_norm_mode!r}"
        )

    careers, _ = _build_author_careers(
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
            (pl.col(year_col).cast(pl.Int32) - pl.col(year_col).cast(pl.Int32).shift(1).over(author_col))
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
            .then((pl.col("_k").cast(pl.Float64) - 1.0) / (pl.col("_n").cast(pl.Float64) - 1.0))
            .otherwise(None)
            .alias("n_norm")
        )

    out = hits.select(
        pl.col(author_col),
        pl.col(paper_col),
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


def citation_rank(
    papers: Frame,
    *,
    rank_col: str = "citation_count",
    paper_col: str = Cols.PAPER_ID,
    group_cols: Sequence[str] = (Cols.YEAR,),
    ascending: bool = True,
    normalized: bool = False,
    tie_method: RankTieMethod = "average",
    output: OutputPath | None = None,
) -> Frame:
    """Compute within-cohort 0-indexed citation rank (optionally normalized to ``[0, 1]``).

    Fixes legacy division-by-zero ``NaN`` behavior on singleton cohorts by returning
    ``0.0`` when ``normalized=True`` and cohort size is ``1``.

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
    if tie_method not in _VALID_RANK_TIE_METHODS:
        raise ValueError(
            f"tie_method must be one of {sorted(_VALID_RANK_TIE_METHODS)}, got {tie_method!r}"
        )

    papers_lf = _to_lazy(papers)
    schema = papers_lf.collect_schema()
    resolved_col = _resolve_metric_col(schema, rank_col, table_name="papers")

    groups = tuple(dict.fromkeys(group_cols))
    key_cols = list(dict.fromkeys([paper_col, *groups]))
    _require_columns(papers_lf, key_cols, table_name="papers")

    non_null = pl.col(paper_col).is_not_null()
    for col in groups:
        non_null = non_null & pl.col(col).is_not_null()

    base = (
        papers_lf.select(
            *(pl.col(c) for c in key_cols),
            pl.col(resolved_col).cast(pl.Float64).fill_null(0.0).alias("_val"),
        )
        .filter(non_null)
        .unique(subset=key_cols)
    )

    raw_rank = (
        _over(pl.col("_val").rank(method=tie_method, descending=not ascending), groups).cast(
            pl.Float64
        )
        - 1.0
    )

    if normalized:
        if tie_method == "dense":
            scored = base.with_columns(raw_rank.alias("_raw_rank")).with_columns(
                pl.when(_over(pl.col("_raw_rank").max(), groups) > 0.0)
                .then(pl.col("_raw_rank") / _over(pl.col("_raw_rank").max(), groups))
                .otherwise(0.0)
                .alias("citation_rank")
            )
        else:
            n_cohort = _over(pl.len(), groups).cast(pl.Float64)
            scored = base.with_columns(
                pl.when(n_cohort > 1.0)
                .then(raw_rank / (n_cohort - 1.0))
                .otherwise(0.0)
                .alias("citation_rank")
            )
    else:
        scored = base.with_columns(raw_rank.alias("citation_rank"))

    out = scored.select(
        pl.col(paper_col),
        *(pl.col(c) for c in groups),
        pl.col("_val").alias(resolved_col),
        pl.col("citation_rank"),
    )
    return _preserve_frame_type(out, papers, output=output)


__all__ = [
    "HitMethod",
    "HitMultiFieldPolicy",
    "MultiFieldPolicy",
    "NNormMode",
    "PercentileMethod",
    "RankTieMethod",
    "TieBreak",
    "career_hit_events",
    "career_hit_timing",
    "citation_percentile",
    "citation_rank",
    "group_impact_summary",
    "hit_papers",
    "normalized_citations",
]
