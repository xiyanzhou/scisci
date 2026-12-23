"""Paper-level impact, disruption, and reference-age functions.

Table arguments accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pyarrow.Table``, or
``pandas.DataFrame`` with explicit ``*_col`` column names (including ``ColSpec``
tuples or dicts when tables use different paper ID column names). Pass ``output=``
to write results directly to disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import polars as pl

from scisci._bridge import (
    ColSpec,
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _collect_embeddings,
    _extract_id_series,
    _extract_optional_id_series,
    _get_core,
    _join_ref_years,
    _require_columns,
    _resolve_active_cols,
    _resolve_citation_col,
    _resolve_column,
    _schema_of,
    _to_df,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
    write_table,
)
from scisci._polars import (
    _format_hit_col_name,
    _over,
    _preserve_frame_type,
)
from scisci.schema import Cols, SchemaValidationError

DisruptionMode = Literal["citation", "semantic"]
HitMethod = Literal["inclusive", "fractional"]
HitMultiFieldPolicy = Literal["per_field", "any", "mean"]
PercentileMethod = Literal["hazen", "strict"]
RankTieMethod = Literal["average", "min", "max", "dense", "ordinal"]
FcrWeighting = Literal["unique", "frequency"]
RcrRegression = Literal["binned_median_ols", "ols", "quantile_median"]
NegativeAgePolicy = Literal["drop", "zero", "keep"]

_VALID_DISRUPTION_MODES: frozenset[str] = frozenset({"citation", "semantic"})
_VALID_HIT_METHODS: frozenset[str] = frozenset({"inclusive", "fractional"})
_VALID_HIT_MULTI_FIELD: frozenset[str] = frozenset({"per_field", "any", "mean"})
_VALID_PERCENTILE_METHODS: frozenset[str] = frozenset({"hazen", "strict"})
_VALID_RANK_TIE_METHODS: frozenset[str] = frozenset({"average", "min", "max", "dense", "ordinal"})
_VALID_RCR_REGRESSIONS: frozenset[str] = frozenset({"binned_median_ols", "ols", "quantile_median"})
_VALID_NEGATIVE_POLICIES: frozenset[str] = frozenset({"drop", "zero", "keep"})


def _collect_cited_with_citing_years(
    papers: Frame,
    paper_refs: Frame,
    *,
    paper_col: str,
    year_col: str,
    citing_col: str,
    cited_col: str,
    citing_year_col: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Collect projected ``papers`` and ``(cited_paper_id, citing_year)`` via streaming Polars."""
    p_df = _collect_columns(
        papers,
        [paper_col, year_col],
        non_null=[paper_col],
        table_name="papers",
    )

    refs_lf = _to_lazy(paper_refs)
    refs_schema = _schema_of(refs_lf)
    if citing_year_col in refs_schema:
        cites_df = _collect_columns(
            refs_lf,
            [cited_col, citing_year_col],
            non_null=[cited_col],
            table_name="paper_refs",
        ).rename({citing_year_col: "_citing_year"})
        return p_df, cites_df

    _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    p_years = (
        p_df.lazy()
        .select(pl.col(paper_col).alias("_ypid"), pl.col(year_col).alias("_citing_year"))
        .unique(subset=["_ypid"], keep="last")
    )
    cites_df = (
        refs_lf.select(pl.col(citing_col).alias("_citing"), pl.col(cited_col).alias("_cited"))
        .filter(pl.col("_citing").is_not_null() & pl.col("_cited").is_not_null())
        .join(p_years, left_on="_citing", right_on="_ypid", how="left", maintain_order="left")
        .select(pl.col("_cited").alias(cited_col), pl.col("_citing_year"))
        .collect(engine="streaming")
    )
    return p_df, cites_df


def _prepare_cohort(
    papers: Frame,
    *,
    paper_fields: Frame | None,
    citation_col: str,
    paper_col: ColSpec,
    year_col: str,
    field_col: str,
    group_cols: Sequence[str] | None,
) -> tuple[pl.LazyFrame, str, tuple[str, ...], str]:
    """Build a deduplicated lazy paper-cohort frame with ``_c`` (Float64) and validated groups."""
    papers_lf = _to_lazy(papers)
    p_schema = papers_lf.collect_schema()
    resolved_cit = _resolve_citation_col(p_schema, citation_col, table_name="papers")

    if paper_fields is not None:
        p_paper_col, pf_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_fields"), default=Cols.PAPER_ID
        )
        pf_lf = _to_lazy(paper_fields)
        _require_columns(pf_lf, [pf_paper_col, field_col], table_name="paper_fields")
        groups = (field_col, year_col) if group_cols is None else tuple(dict.fromkeys(group_cols))

        paper_needed = list(dict.fromkeys([p_paper_col, *(c for c in groups if c != field_col)]))
        _require_columns(papers_lf, paper_needed, table_name="papers")

        pf_clean = (
            pf_lf.select(pl.col(pf_paper_col).alias(p_paper_col), pl.col(field_col))
            .filter(pl.col(p_paper_col).is_not_null() & pl.col(field_col).is_not_null())
            .unique(subset=[p_paper_col, field_col])
        )

        non_null_expr = pl.col(p_paper_col).is_not_null()
        for col in groups:
            if col != field_col:
                non_null_expr = non_null_expr & pl.col(col).is_not_null()

        p_select = [pl.col(c) for c in paper_needed]
        p_select.append(pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_c"))
        p_clean = papers_lf.select(p_select).filter(non_null_expr).unique(subset=[p_paper_col])
        if field_col in groups:
            cohort = pf_clean.join(p_clean, on=p_paper_col, how="inner")
        else:
            cohort = p_clean.join(
                pf_clean.select(pl.col(p_paper_col)).unique(subset=[p_paper_col]),
                on=p_paper_col,
                how="semi",
            )
        return cohort, resolved_cit, groups, p_paper_col

    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
    p_names = set(p_schema.names())
    if group_cols is None:
        groups = (field_col, year_col) if field_col in p_names else (year_col,)
    else:
        groups = tuple(dict.fromkeys(group_cols))

    key_cols = list(dict.fromkeys([p_paper_col, *groups]))
    _require_columns(papers_lf, key_cols, table_name="papers")

    non_null_expr = pl.col(p_paper_col).is_not_null()
    for col in groups:
        non_null_expr = non_null_expr & pl.col(col).is_not_null()

    select_exprs = [pl.col(c) for c in key_cols]
    select_exprs.append(pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_c"))
    cohort = papers_lf.select(select_exprs).filter(non_null_expr).unique(subset=key_cols)
    return cohort, resolved_cit, groups, p_paper_col


def _collect_optional_papers(
    papers: Frame | None,
    *,
    paper_col: str,
    year_col: str,
    needs_year: bool,
) -> tuple[pl.Series | None, pl.Series | None]:
    """Collect optional ``(paper_ids, pub_years)`` series from ``papers``."""
    if papers is None:
        return None, None
    paper_cols = [paper_col, year_col] if needs_year else [paper_col]
    p_df = _collect_columns(papers, paper_cols, non_null=[paper_col], table_name="papers")
    return p_df[paper_col], (p_df[year_col] if needs_year else None)


def _compute_fcr_df(
    paper_refs: Frame,
    paper_jcr: Frame,
    *,
    papers: Frame | None,
    weighting: FcrWeighting,
    max_citing_year: int | None,
    fallback_own_jcr: bool,
    include_focal_paper: bool,
    citing_col: str,
    cited_col: str,
    jcr_paper_col: str,
    p_paper_col: str,
    jcr_col: str,
    year_col: str,
) -> pl.DataFrame:
    """Compute 2-hop co-citation Field Citation Rate (FCR) via ``scisci._core``."""
    core = _get_core()
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    jcr_schema = _schema_of(paper_jcr)
    resolved_jcr = _resolve_column(
        jcr_schema,
        jcr_col,
        default_col="jcr",
        fallbacks=("jcr2", "impact_factor"),
        table_name="paper_jcr",
    )
    jcr_cols = [jcr_paper_col, resolved_jcr]
    use_jcr_years = papers is None and year_col in jcr_schema and max_citing_year is not None
    if use_jcr_years:
        jcr_cols.append(year_col)

    jcr_df = _collect_columns(
        paper_jcr,
        jcr_cols,
        non_null=[jcr_paper_col],
        table_name="paper_jcr",
    )

    year_p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        p_df = _collect_columns(
            papers,
            [p_paper_col, year_col],
            non_null=[p_paper_col],
            table_name="papers",
        )
        year_p_ids = p_df[p_paper_col]
        p_yrs = p_df[year_col]
    elif use_jcr_years:
        year_p_ids = jcr_df[jcr_paper_col]
        p_yrs = jcr_df[year_col]

    tbl = core.field_citation_rate(
        refs_df[citing_col],
        refs_df[cited_col],
        jcr_df[jcr_paper_col],
        jcr_df[resolved_jcr],
        year_paper_ids=year_p_ids,
        pub_years=p_yrs,
        focus_paper_ids=None,
        weighting=weighting,
        max_citing_year=max_citing_year,
        fallback_own_jcr=fallback_own_jcr,
        include_focal_paper=include_focal_paper,
    )
    return _to_df(tbl, {"paper_id": jcr_paper_col})


def _compute_rcr_rust(
    papers_lf: pl.LazyFrame,
    *,
    fcr: Frame | None,
    acr: Frame | None,
    eval_year: int | None,
    min_age_years: int,
    fallback_own_jcr: bool,
    jcr_col: str,
    benchmark_paper_ids: IdInput | None,
    benchmark_col: str | None,
    regression: RcrRegression,
    num_bins: int,
    calibrate_median: bool,
    p_paper_col: str,
    fcr_paper_col: str,
    acr_paper_col: str,
    citation_col: str,
    acr_col: str,
    fcr_col: str,
    year_col: str,
) -> pl.DataFrame:
    """Fit calibrated ECR and RCR in ``scisci._core`` and return ``[paper_id, year, acr, fcr, ecr, rcr]``."""
    core = _get_core()
    p_schema = _require_columns(papers_lf, [p_paper_col, year_col], table_name="papers")
    p_names = set(p_schema.names())

    base_cols: list[str] = [p_paper_col, year_col]
    compute_acr_from_cites = acr is None and acr_col not in p_names
    resolved_cit: str | None = None
    if compute_acr_from_cites:
        resolved_cit = _resolve_citation_col(p_schema, citation_col, table_name="papers")
        base_cols.append(resolved_cit)
    elif acr is None:
        base_cols.append(acr_col)

    if fcr is None:
        if fcr_col not in p_names:
            raise SchemaValidationError(
                f"Table 'papers' missing '{fcr_col}' and no separate fcr table provided"
            )
        base_cols.append(fcr_col)

    resolved_own_jcr: str | None = None
    if fallback_own_jcr:
        if jcr_col in p_names:
            resolved_own_jcr = jcr_col
        elif jcr_col == "jcr":
            resolved_own_jcr = next((fb for fb in ("jcr2", "impact_factor") if fb in p_names), None)
        if resolved_own_jcr is not None:
            base_cols.append(resolved_own_jcr)

    if benchmark_col is not None:
        _require_columns(papers_lf, [benchmark_col], table_name="papers")
        base_cols.append(benchmark_col)

    work = (
        papers_lf.select(list(dict.fromkeys(base_cols)))
        .filter(pl.col(p_paper_col).is_not_null())
        .unique(subset=[p_paper_col], keep="last", maintain_order=True)
    )

    if acr is not None:
        acr_lf = _to_lazy(acr)
        _require_columns(acr_lf, [acr_paper_col, acr_col], table_name="acr")
        acr_clean = (
            acr_lf.select(
                pl.col(acr_paper_col).alias("_acr_pid"),
                pl.col(acr_col).cast(pl.Float64).alias("_acr"),
            )
            .filter(pl.col("_acr_pid").is_not_null())
            .unique(subset=["_acr_pid"], keep="last")
        )
        work = work.join(
            acr_clean, left_on=p_paper_col, right_on="_acr_pid", how="left", maintain_order="left"
        )
    elif compute_acr_from_cites:
        assert resolved_cit is not None
        eval_yr_expr = (
            pl.lit(int(eval_year), dtype=pl.Int32)
            if eval_year is not None
            else pl.col(year_col).cast(pl.Int32).max()
        )
        age_expr = eval_yr_expr - pl.col(year_col).cast(pl.Int32)
        work = work.with_columns(
            pl.when(pl.col(year_col).is_not_null() & (age_expr >= min_age_years))
            .then(pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0) / age_expr.cast(pl.Float64))
            .otherwise(None)
            .alias("_acr")
        )
    else:
        work = work.with_columns(pl.col(acr_col).cast(pl.Float64).alias("_acr"))

    if fcr is not None:
        fcr_lf = _to_lazy(fcr)
        _require_columns(fcr_lf, [fcr_paper_col, fcr_col], table_name="fcr")
        fcr_clean = (
            fcr_lf.select(
                pl.col(fcr_paper_col).alias("_fcr_pid"),
                pl.col(fcr_col).cast(pl.Float64).alias("_fcr"),
            )
            .filter(pl.col("_fcr_pid").is_not_null())
            .unique(subset=["_fcr_pid"], keep="last")
        )
        work = work.join(
            fcr_clean, left_on=p_paper_col, right_on="_fcr_pid", how="left", maintain_order="left"
        )
    else:
        work = work.with_columns(pl.col(fcr_col).cast(pl.Float64).alias("_fcr"))

    if resolved_own_jcr is not None:
        work = work.with_columns(
            pl.coalesce(
                [
                    pl.col("_fcr").fill_nan(None),
                    pl.col(resolved_own_jcr).cast(pl.Float64).fill_nan(None),
                ]
            ).alias("_fcr")
        )

    work = work.with_columns(
        pl.col("_acr").fill_nan(None),
        pl.col("_fcr").fill_nan(None),
    )

    df = work.collect(engine="streaming")

    mask_series: pl.Series | None = None
    if benchmark_col is not None:
        mask_series = df[benchmark_col].cast(pl.Boolean).fill_null(False)
    elif benchmark_paper_ids is not None:
        bench_ids = _extract_id_series(
            benchmark_paper_ids,
            id_dtype=df[p_paper_col].dtype,
            col_name=p_paper_col,
            param_name="benchmark_paper_ids",
        )
        mask_series = df[p_paper_col].is_in(bench_ids.implode()).fill_null(False)

    tbl = core.relative_citation_ratio(
        df[p_paper_col],
        df["_acr"],
        df["_fcr"],
        df[year_col],
        benchmark_mask=mask_series,
        regression=regression,
        num_bins=num_bins,
        calibrate_median=calibrate_median,
    )
    rcr_df = _to_df(tbl, {"paper_id": p_paper_col})
    return pl.DataFrame(
        {
            p_paper_col: rcr_df[p_paper_col],
            year_col: df[year_col],
            "acr": df["_acr"],
            "fcr": df["_fcr"],
            "ecr": rcr_df["ecr"],
            "rcr": rcr_df["rcr"],
        }
    )


def disruption(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    mode: DisruptionMode = "citation",
    paper_embeddings: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    zero_if_uncited: bool = False,
    threshold_l: int = 1,
    nk_threshold: int = 1,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute citation or semantic disruption for papers.

    - ``mode="citation"`` computes $CD$, $DI_l$, $DI_{\\text{nok}}$, and $m$-index
      with counts ``ni``, ``nj``, ``nk``.
    - ``mode="semantic"`` computes semantic disruption and centroid distances from
      ``paper_embeddings``.
    """
    if mode not in _VALID_DISRUPTION_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_DISRUPTION_MODES)}, got {mode!r}")

    core = _get_core()
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    if mode == "citation":
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        needs_year = cite_window is not None or ref_window is not None
        p_ids, p_yrs = _collect_optional_papers(
            papers, paper_col=p_paper_col, year_col=year_col, needs_year=needs_year
        )
        id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
        focus_series = _extract_optional_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=p_paper_col,
            param_name="focus_paper_ids",
        )
        tbl = core.disruption_index(
            refs_df[citing_col],
            refs_df[cited_col],
            paper_ids=p_ids,
            pub_years=p_yrs,
            focus_paper_ids=focus_series,
            cite_window=cite_window,
            ref_window=ref_window,
            zero_if_uncited=zero_if_uncited,
            threshold_l=threshold_l,
            nk_threshold=nk_threshold,
        )
        return finalize_output(
            _to_df(tbl, {"paper_id": p_paper_col}),
            output,
            inputs=(paper_refs, papers, focus_paper_ids),
        )

    if paper_embeddings is None:
        raise ValueError("paper_embeddings is required when mode='semantic'")

    resolved_pcols = _resolve_active_cols(
        paper_col,
        (("paper_embeddings", paper_embeddings), ("papers", papers)),
        default=Cols.PAPER_ID,
    )
    emb_paper_col = resolved_pcols["paper_embeddings"]
    p_paper_col = resolved_pcols["papers"]

    emb_df = _collect_embeddings(
        paper_embeddings, paper_col=emb_paper_col, embedding_col=embedding_col
    )
    p_ids, p_yrs = _collect_optional_papers(
        papers, paper_col=p_paper_col, year_col=year_col, needs_year=True
    )

    id_dtype = emb_df[emb_paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
    focus_series = _extract_optional_id_series(
        focus_paper_ids,
        id_dtype=id_dtype,
        col_name=emb_paper_col,
        param_name="focus_paper_ids",
    )
    tbl = core.semantic_disruption(
        refs_df[citing_col],
        refs_df[cited_col],
        emb_df[emb_paper_col],
        emb_df[embedding_col],
        focus_paper_ids=focus_series,
        paper_ids=p_ids,
        pub_years=p_yrs,
        cite_window=cite_window,
        ref_window=ref_window,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": emb_paper_col}),
        output,
        inputs=(paper_refs, paper_embeddings, papers, focus_paper_ids),
    )


def citation_impact(
    papers: Frame,
    *,
    paper_fields: Frame | None = None,
    percentiles: Sequence[float] = (0.01, 0.05, 0.10),
    hit_method: HitMethod = "inclusive",
    percentile_method: PercentileMethod = "hazen",
    rank_tie_method: RankTieMethod = "average",
    rank_ascending: bool = True,
    rank_normalized: bool = False,
    multi_field: HitMultiFieldPolicy = "per_field",
    require_positive: bool | None = None,
    citation_col: str = "citation_count",
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    field_col: str = Cols.FIELD_ID,
    group_cols: Sequence[str] | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Compute cohort-normalized citations, percentiles, ranks, and hit indicators.

    Computes ``c0``, ``normalized_citations``, ``citation_percentile``,
    ``citation_rank``, and ``hit_*pct`` columns in a single lazy Polars pass.
    """
    if hit_method not in _VALID_HIT_METHODS:
        raise ValueError(
            f"hit_method must be one of {sorted(_VALID_HIT_METHODS)}, got {hit_method!r}"
        )
    if percentile_method not in _VALID_PERCENTILE_METHODS:
        raise ValueError(
            f"percentile_method must be one of {sorted(_VALID_PERCENTILE_METHODS)}, "
            f"got {percentile_method!r}"
        )
    if rank_tie_method not in _VALID_RANK_TIE_METHODS:
        raise ValueError(
            f"rank_tie_method must be one of {sorted(_VALID_RANK_TIE_METHODS)}, "
            f"got {rank_tie_method!r}"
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

    req_pos = (hit_method == "inclusive") if require_positive is None else require_positive

    cohort, resolved_cit, groups, p_paper_col = _prepare_cohort(
        papers,
        paper_fields=paper_fields,
        citation_col=citation_col,
        paper_col=paper_col,
        year_col=year_col,
        field_col=field_col,
        group_cols=group_cols,
    )

    n_expr = _over(pl.len(), groups).cast(pl.Float64)
    if percentile_method == "hazen":
        pct_expr = (
            (_over(pl.col("_c").rank(method="average", descending=False), groups) - 0.5)
            * 100.0
            / n_expr
        ).alias("citation_percentile")
    else:
        pct_expr = (
            (
                _over(pl.col("_c").rank(method="min", descending=False), groups).cast(pl.Float64)
                - 1.0
            )
            * 100.0
            / n_expr
        ).alias("citation_percentile")

    raw_rank = (
        _over(
            pl.col("_c").rank(method=rank_tie_method, descending=not rank_ascending), groups
        ).cast(pl.Float64)
        - 1.0
    )

    stage1_exprs: list[pl.Expr] = [
        _over(pl.col("_c").mean(), groups).alias("c0"),
        pct_expr,
        raw_rank.alias("_raw_rank"),
        _over(pl.col("_c").rank(method="min", descending=True), groups)
        .cast(pl.Float64)
        .alias("_r_min"),
        n_expr.alias("_cohort_n"),
    ]
    if hit_method == "fractional":
        stage1_exprs.append(
            _over(pl.col("_c").rank(method="max", descending=True), groups)
            .cast(pl.Float64)
            .alias("_r_max")
        )

    ranked = cohort.with_columns(stage1_exprs)

    if rank_normalized:
        if rank_tie_method == "dense":
            rank_expr = (
                pl.when(_over(pl.col("_raw_rank").max(), groups) > 0.0)
                .then(pl.col("_raw_rank") / _over(pl.col("_raw_rank").max(), groups))
                .otherwise(0.0)
                .alias("citation_rank")
            )
        else:
            rank_expr = (
                pl.when(pl.col("_cohort_n") > 1.0)
                .then(pl.col("_raw_rank") / (pl.col("_cohort_n") - 1.0))
                .otherwise(0.0)
                .alias("citation_rank")
            )
    else:
        rank_expr = pl.col("_raw_rank").alias("citation_rank")

    stage2_exprs: list[pl.Expr] = [
        pl.when(pl.col("c0") > 0.0)
        .then(pl.col("_c") / pl.col("c0"))
        .otherwise(None)
        .alias(Cols.NORMALIZED_CITATIONS),
        rank_expr,
        (pl.col("_r_min") - 1.0).alias("_n_gt"),
    ]
    if hit_method == "fractional":
        stage2_exprs.append((pl.col("_r_max") - pl.col("_r_min") + 1.0).alias("_n_eq"))

    ranked = ranked.with_columns(stage2_exprs)

    hit_col_names: list[str] = []
    hit_exprs: list[pl.Expr] = []
    for q in unique_percentiles:
        col_name = _format_hit_col_name(q)
        hit_col_names.append(col_name)
        threshold = pl.col("_cohort_n") * pl.lit(float(q))
        if hit_method == "inclusive":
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
            pl.col(p_paper_col),
            *(pl.col(c) for c in groups),
            pl.col("_c").alias(resolved_cit),
            pl.col("c0"),
            pl.col(Cols.NORMALIZED_CITATIONS),
            pl.col("citation_percentile"),
            pl.col("citation_rank"),
            *(pl.col(c) for c in hit_col_names),
        )
    else:
        keep_groups = [c for c in groups if c != field_col]
        agg_keys = [p_paper_col, *keep_groups]
        aggs: list[pl.Expr] = [
            pl.col("_c").first().alias(resolved_cit),
            pl.len().cast(pl.UInt32).alias("field_count"),
            pl.col(Cols.NORMALIZED_CITATIONS).mean().alias(Cols.NORMALIZED_CITATIONS),
            pl.col("citation_percentile").mean().alias("citation_percentile"),
            pl.col("citation_rank").mean().alias("citation_rank"),
        ]
        if multi_field == "any":
            for col_name in hit_col_names:
                if hit_method == "inclusive":
                    aggs.append(pl.col(col_name).any().alias(col_name))
                else:
                    aggs.append(pl.col(col_name).max().alias(col_name))
        else:
            aggs.extend(
                pl.col(col_name).cast(pl.Float64).mean().alias(col_name)
                for col_name in hit_col_names
            )
        out = scored.group_by(agg_keys).agg(aggs)

    return _preserve_frame_type(out, papers, paper_fields, output=output)


def rcr(
    papers: Frame,
    paper_refs: Frame | None = None,
    paper_jcr: Frame | None = None,
    *,
    fcr: Frame | None = None,
    acr: Frame | None = None,
    eval_year: int | None = None,
    min_age_years: int = 1,
    weighting: FcrWeighting = "unique",
    max_citing_year: int | None = None,
    fallback_own_jcr: bool = False,
    include_focal_paper: bool = False,
    benchmark_paper_ids: IdInput | None = None,
    benchmark_col: str | None = None,
    regression: RcrRegression = "binned_median_ols",
    num_bins: int = 20,
    calibrate_median: bool = True,
    paper_col: ColSpec = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    year_col: str = Cols.YEAR,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    jcr_col: str = "jcr",
    acr_col: str = "acr",
    fcr_col: str = "fcr",
    output: OutputPath | None = None,
) -> Frame:
    """Compute Relative Citation Ratio (RCR) together with ACR, FCR, and ECR.

    - When ``fcr`` is omitted and ``paper_refs`` and ``paper_jcr`` are provided,
      computes FCR (and ACR when needed) before fitting calibrated ECR and RCR.
    - When ``fcr`` is provided directly (or already on ``papers``), fits ECR and RCR
      directly from the supplied values.
    """
    if benchmark_paper_ids is not None and benchmark_col is not None:
        raise ValueError("Specify at most one of 'benchmark_paper_ids' or 'benchmark_col'")
    if min_age_years < 1:
        raise ValueError(f"min_age_years must be >= 1, got {min_age_years}")
    if regression not in _VALID_RCR_REGRESSIONS:
        raise ValueError(
            f"regression must be one of {sorted(_VALID_RCR_REGRESSIONS)}, got {regression!r}"
        )
    if num_bins < 1 or (regression == "binned_median_ols" and num_bins < 2):
        raise ValueError(f"num_bins must be >= 2 for binned_median_ols (and >= 1), got {num_bins}")

    papers_lf = _to_lazy(papers)
    has_fcr_graph = fcr is None and paper_refs is not None and paper_jcr is not None

    if has_fcr_graph:
        assert paper_refs is not None
        assert paper_jcr is not None
        resolved_pcols = _resolve_active_cols(
            paper_col,
            (("papers", papers), ("paper_jcr", paper_jcr), ("acr", acr)),
            default=Cols.PAPER_ID,
        )
        p_paper_col = resolved_pcols["papers"]
        jcr_paper_col = resolved_pcols["paper_jcr"]
        acr_paper_col = resolved_pcols["acr"]
        fcr_df = _compute_fcr_df(
            _to_lazy(paper_refs),
            _to_lazy(paper_jcr),
            papers=papers_lf,
            weighting=weighting,
            max_citing_year=max_citing_year,
            fallback_own_jcr=fallback_own_jcr,
            include_focal_paper=include_focal_paper,
            citing_col=citing_col,
            cited_col=cited_col,
            jcr_paper_col=jcr_paper_col,
            p_paper_col=p_paper_col,
            jcr_col=jcr_col,
            year_col=year_col,
        )
        if jcr_paper_col != p_paper_col:
            fcr_df = fcr_df.rename({jcr_paper_col: p_paper_col})
        eff_fcr: Frame | None = fcr_df
        eff_fcr_pcol = p_paper_col
        eff_fcr_col = "fcr"
    else:
        resolved_pcols = _resolve_active_cols(
            paper_col,
            (("papers", papers), ("fcr", fcr), ("acr", acr)),
            default=Cols.PAPER_ID,
        )
        p_paper_col = resolved_pcols["papers"]
        eff_fcr_pcol = resolved_pcols["fcr"]
        acr_paper_col = resolved_pcols["acr"]
        eff_fcr = _to_lazy(fcr) if fcr is not None else None
        eff_fcr_col = fcr_col

    out_df = _compute_rcr_rust(
        papers_lf,
        fcr=eff_fcr,
        acr=_to_lazy(acr) if acr is not None else None,
        eval_year=eval_year,
        min_age_years=min_age_years,
        fallback_own_jcr=fallback_own_jcr and not has_fcr_graph,
        jcr_col=jcr_col,
        benchmark_paper_ids=benchmark_paper_ids,
        benchmark_col=benchmark_col,
        regression=regression,
        num_bins=num_bins,
        calibrate_median=calibrate_median,
        p_paper_col=p_paper_col,
        fcr_paper_col=eff_fcr_pcol,
        acr_paper_col=acr_paper_col,
        citation_col=citation_col,
        acr_col=acr_col,
        fcr_col=eff_fcr_col,
        year_col=year_col,
    )
    all_inputs = (papers, paper_refs, paper_jcr, fcr, acr, benchmark_paper_ids)
    if not has_fcr_graph and any(isinstance(inp, pl.LazyFrame) for inp in all_inputs):
        if output is not None:
            write_table(out_df, output)
        return out_df.lazy()
    return finalize_output(out_df, output, inputs=all_inputs)


def depth_breadth(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute multi-dimensional citation depth, breadth, and dependence.

    Returns columns ``[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0,
    citation_breadth, citing_components, normalized_citing_components, tr_cited,
    mean_shared_refs, citation_dependence, citation_independence]``.
    """
    core = _get_core()
    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    needs_year = cite_window is not None or ref_window is not None
    p_ids, p_yrs = _collect_optional_papers(
        papers, paper_col=p_paper_col, year_col=year_col, needs_year=needs_year
    )
    id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
    focus_series = _extract_optional_id_series(
        focus_paper_ids,
        id_dtype=id_dtype,
        col_name=p_paper_col,
        param_name="focus_paper_ids",
    )

    tbl = core.multidimensional_impact(
        refs_df[citing_col],
        refs_df[cited_col],
        paper_ids=p_ids,
        pub_years=p_yrs,
        focus_paper_ids=focus_series,
        cite_window=cite_window,
        ref_window=ref_window,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": p_paper_col}),
        output,
        inputs=(paper_refs, papers, focus_paper_ids),
    )


def netnormcite(
    paper_refs: Frame,
    papers: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    horizon_years: int = 5,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute network-normalized citation index $C_{\\text{norm}}^T$.

    Returns columns ``[paper_id, year, cnorm]``.
    """
    core = _get_core()
    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    p_df = _collect_columns(
        papers,
        [p_paper_col, year_col],
        non_null=[p_paper_col],
        table_name="papers",
    )
    focus_series = _extract_optional_id_series(
        focus_paper_ids,
        id_dtype=p_df[p_paper_col].dtype,
        col_name=p_paper_col,
        param_name="focus_paper_ids",
    )

    tbl = core.netnormcite_index(
        refs_df[citing_col],
        refs_df[cited_col],
        p_df[p_paper_col],
        p_df[year_col],
        focus_paper_ids=focus_series,
        horizon_years=horizon_years,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": p_paper_col, "year": year_col}),
        output,
        inputs=(paper_refs, papers, focus_paper_ids),
    )


def sleeping_beauty(
    papers: Frame,
    paper_refs: Frame,
    *,
    null_if_uncited: bool = True,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Sleeping Beauty coefficient $B$ and awakening time/year.

    Returns columns ``[paper_id, beauty_coefficient, awakening_time, awakening_year]``.
    """
    core = _get_core()
    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
    p_df, cites_df = _collect_cited_with_citing_years(
        papers,
        paper_refs,
        paper_col=p_paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
    )
    tbl = core.sleeping_beauty(
        p_df[p_paper_col],
        p_df[year_col],
        cites_df[cited_col],
        cites_df["_citing_year"],
        null_if_uncited=null_if_uncited,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": p_paper_col}),
        output,
        inputs=(papers, paper_refs),
    )


def wsb_impact(
    papers: Frame,
    paper_refs: Frame,
    *,
    m: float = 30.0,
    min_citations: int = 10,
    min_time_points: int = 3,
    time_offset: float = 0.5,
    max_iter: int = 200,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    max_lambda: float = 20.0,
    min_sigma: float = 1e-3,
    max_sigma: float = 20.0,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Fit WSB long-term citation impact parameters.

    Returns columns ``[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]``.
    """
    core = _get_core()
    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
    p_df, cites_df = _collect_cited_with_citing_years(
        papers,
        paper_refs,
        paper_col=p_paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
    )
    tbl = core.longterm_impact(
        p_df[p_paper_col],
        p_df[year_col],
        cites_df[cited_col],
        cites_df["_citing_year"],
        m=m,
        min_citations=min_citations,
        min_time_points=min_time_points,
        time_offset=time_offset,
        max_iter=max_iter,
        ftol=ftol,
        xtol=xtol,
        max_lambda=max_lambda,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": p_paper_col}),
        output,
        inputs=(papers, paper_refs),
    )


def ref_age(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    price_window: int = 5,
    drop_negative_ages: bool = True,
    negative_policy: NegativeAgePolicy | None = None,
    ddof: int = 1,
    include_all_papers: bool = False,
    include_hotspot: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute per-paper reference age statistics, Price Index, and hotspots."""
    if price_window < 0:
        raise ValueError(f"price_window must be >= 0, got {price_window}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")

    policy: NegativeAgePolicy = (
        negative_policy
        if negative_policy is not None
        else ("drop" if drop_negative_ages else "keep")
    )
    if policy not in _VALID_NEGATIVE_POLICIES:
        raise ValueError(
            f"negative_policy must be one of {sorted(_VALID_NEGATIVE_POLICIES)}, got {policy!r}"
        )

    (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)

    refs_lf = _to_lazy(paper_refs)
    refs_schema = _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    refs_names = set(refs_schema.names())

    has_citing_year = citing_year_col in refs_names
    has_cited_year = cited_year_col in refs_names

    papers_lf: pl.LazyFrame | None = None
    if papers is not None:
        papers_lf = _to_lazy(papers)
        _require_columns(papers_lf, [p_paper_col, year_col], table_name="papers")
    elif not has_citing_year or not has_cited_year:
        raise SchemaValidationError(
            "papers table with 'year' is required when paper_refs does not include both "
            f"'{citing_year_col}' and '{cited_year_col}'"
        )
    elif include_all_papers:
        raise SchemaValidationError("include_all_papers=True requires passing the papers table")

    refs_valid_endpoints = refs_lf.filter(
        pl.col(citing_col).is_not_null() & pl.col(cited_col).is_not_null()
    )

    if include_all_papers:
        assert papers_lf is not None
        base_papers = (
            papers_lf.select(pl.col(p_paper_col))
            .filter(pl.col(p_paper_col).is_not_null())
            .unique(subset=[p_paper_col])
        )
    else:
        base_papers = refs_valid_endpoints.select(pl.col(citing_col).alias(p_paper_col)).unique(
            subset=[p_paper_col]
        )

    select_cols: list[pl.Expr] = [
        pl.col(citing_col).alias("_citing"),
        pl.col(cited_col).alias("_cited"),
    ]
    if has_citing_year:
        select_cols.append(pl.col(citing_year_col).cast(pl.Int32).alias("_citing_year"))
    if has_cited_year:
        select_cols.append(pl.col(cited_year_col).cast(pl.Int32).alias("_cited_year"))

    edges = (
        refs_valid_endpoints.select(select_cols)
        .filter(pl.col("_citing") != pl.col("_cited"))
        .unique(subset=["_citing", "_cited"])
    )

    if not has_citing_year or not has_cited_year:
        assert papers_lf is not None
        edges = _join_ref_years(
            edges,
            papers_lf,
            has_citing_year=has_citing_year,
            has_cited_year=has_cited_year,
            paper_col=p_paper_col,
            year_col=year_col,
        )

    aged = edges.filter(
        pl.col("_citing_year").is_not_null() & pl.col("_cited_year").is_not_null()
    ).with_columns((pl.col("_citing_year") - pl.col("_cited_year")).cast(pl.Float64).alias("_age"))

    if policy == "drop":
        aged = aged.filter(pl.col("_age") >= 0.0)
    elif policy == "zero":
        aged = aged.with_columns(pl.col("_age").clip(lower_bound=0.0))

    stats = (
        aged.group_by("_citing")
        .agg(
            pl.len().cast(pl.UInt32).alias("ref_count"),
            pl.col("_age").mean().alias("mean_ref_age"),
            pl.col("_age").median().alias("median_ref_age"),
            pl.col("_age").std(ddof=ddof).alias("std_ref_age"),
            pl.col("_age").quantile(0.25, interpolation="linear").alias("_p25"),
            pl.col("_age").quantile(0.75, interpolation="linear").alias("_p75"),
            pl.col("_age").quantile(0.10, interpolation="linear").alias("p10_ref_age"),
            pl.col("_age").quantile(0.90, interpolation="linear").alias("p90_ref_age"),
            pl.col("_age")
            .is_between(0.0, float(price_window), closed="both")
            .mean()
            .alias("price_index"),
        )
        .with_columns(
            pl.when(
                (pl.col("ref_count") >= 2)
                & pl.col("std_ref_age").is_not_null()
                & (pl.col("mean_ref_age") > 0.0)
            )
            .then(pl.col("std_ref_age") / pl.col("mean_ref_age"))
            .otherwise(None)
            .alias("cv_ref_age"),
            (pl.col("_p75") - pl.col("_p25")).alias("iqr_ref_age"),
        )
        .rename({"_citing": p_paper_col})
    )

    out = base_papers.join(stats, on=p_paper_col, how="left").with_columns(
        pl.col("ref_count").fill_null(0).cast(pl.UInt32)
    )

    out_cols: list[pl.Expr] = [
        pl.col(p_paper_col),
        pl.col("ref_count"),
        pl.col("mean_ref_age"),
        pl.col("median_ref_age"),
        pl.col("std_ref_age"),
        pl.col("cv_ref_age"),
        pl.col("iqr_ref_age"),
        pl.col("p10_ref_age"),
        pl.col("p90_ref_age"),
        pl.col("price_index"),
    ]

    if include_hotspot:
        if papers_lf is not None:
            yr_lookup = (
                papers_lf.select(pl.col(p_paper_col), pl.col(year_col).alias("_hs_year"))
                .filter(pl.col(p_paper_col).is_not_null())
                .unique(subset=[p_paper_col])
            )
            out = out.join(yr_lookup, on=p_paper_col, how="left")
            cohort_cols: tuple[str, ...] = ("_hs_year",)
        else:
            cohort_cols = ()

        both_valid = pl.col("mean_ref_age").is_not_null() & pl.col("cv_ref_age").is_not_null()
        med_mean = _over(
            pl.when(both_valid).then(pl.col("mean_ref_age")).otherwise(None).median(),
            cohort_cols,
        )
        med_cv = _over(
            pl.when(both_valid).then(pl.col("cv_ref_age")).otherwise(None).median(),
            cohort_cols,
        )
        out = out.with_columns(
            pl.when(both_valid)
            .then((pl.col("mean_ref_age") < med_mean) & (pl.col("cv_ref_age") > med_cv))
            .otherwise(None)
            .alias("is_hotspot")
        )
        out_cols.append(pl.col("is_hotspot"))

    return _preserve_frame_type(out.select(out_cols), paper_refs, papers, output=output)


__all__ = [
    "DisruptionMode",
    "FcrWeighting",
    "HitMethod",
    "HitMultiFieldPolicy",
    "NegativeAgePolicy",
    "PercentileMethod",
    "RankTieMethod",
    "RcrRegression",
    "citation_impact",
    "depth_breadth",
    "disruption",
    "netnormcite",
    "rcr",
    "ref_age",
    "sleeping_beauty",
    "wsb_impact",
]
