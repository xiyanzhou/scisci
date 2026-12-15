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
    _schema_of,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
)
from scisci.metrics._polars import _preserve_frame_type
from scisci.metrics.embedding import semantic_disruption
from scisci.metrics.hit import (
    HitMethod,
    HitMultiFieldPolicy,
    PercentileMethod,
    RankTieMethod,
    citation_percentile,
    citation_rank,
    hit_papers,
    normalized_citations,
)
from scisci.metrics.journal import compute_rcr_from_fcr
from scisci.metrics.publication import (
    FcrWeighting,
    RcrRegression,
    article_citation_rate,
    disruption_index,
    field_citation_rate,
    longterm_impact,
    multidimensional_impact,
    netnormcite_index,
    relative_citation_ratio,
)
from scisci.metrics.publication import (
    sleeping_beauty as _sleeping_beauty,
)
from scisci.metrics.reference_age import NegativeAgePolicy, reference_age_stats
from scisci.schema import Cols

DisruptionMode = Literal["citation", "semantic"]

_VALID_DISRUPTION_MODES: frozenset[str] = frozenset({"citation", "semantic"})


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
        raise ValueError(
            f"mode must be one of {sorted(_VALID_DISRUPTION_MODES)}, got {mode!r}"
        )
    if mode == "citation":
        return disruption_index(
            paper_refs,
            papers,
            focus_paper_ids=focus_paper_ids,
            cite_window=cite_window,
            ref_window=ref_window,
            zero_if_uncited=zero_if_uncited,
            threshold_l=threshold_l,
            nk_threshold=nk_threshold,
            citing_col=citing_col,
            cited_col=cited_col,
            paper_col=paper_col,
            year_col=year_col,
            output=output,
        )
    if paper_embeddings is None:
        raise ValueError("paper_embeddings is required when mode='semantic'")
    return semantic_disruption(
        paper_refs,
        paper_embeddings,
        papers=papers,
        focus_paper_ids=focus_paper_ids,
        cite_window=cite_window,
        ref_window=ref_window,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        embedding_col=embedding_col,
        year_col=year_col,
        output=output,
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

    Combines ``normalized_citations``, ``citation_percentile``, ``citation_rank``,
    and ``hit_papers`` into one table containing ``c0``, ``normalized_citations``,
    ``citation_percentile``, ``citation_rank``, and ``hit_*pct`` columns.
    """
    papers_lf = _to_lazy(papers)
    pf_lf = _to_lazy(paper_fields) if paper_fields is not None else None

    norm_policy: Literal["per_field", "mean"] = (
        "per_field" if multi_field == "per_field" else "mean"
    )

    norm_per_field_lf = _to_lazy(
        normalized_citations(
            papers_lf,
            paper_fields=pf_lf,
            citation_col=citation_col,
            paper_col=paper_col,
            year_col=year_col,
            field_col=field_col,
            group_cols=group_cols,
            multi_field="per_field",
        )
    )
    npf_cols = norm_per_field_lf.collect_schema().names()
    p_paper_col = npf_cols[0]
    resolved_cit = npf_cols[-3]
    cohort_groups = tuple(npf_cols[1:-3])

    rank_per_field_lf = _to_lazy(
        citation_rank(
            norm_per_field_lf,
            rank_col=resolved_cit,
            paper_col=p_paper_col,
            group_cols=cohort_groups,
            ascending=rank_ascending,
            normalized=rank_normalized,
            tie_method=rank_tie_method,
        )
    )

    if multi_field == "per_field":
        norm_lf = norm_per_field_lf
        rank_lf = rank_per_field_lf
        join_keys = [p_paper_col, *cohort_groups]
    else:
        norm_lf = _to_lazy(
            normalized_citations(
                papers_lf,
                paper_fields=pf_lf,
                citation_col=citation_col,
                paper_col=paper_col,
                year_col=year_col,
                field_col=field_col,
                group_cols=group_cols,
                multi_field=norm_policy,
            )
        )
        keep_groups = [c for c in cohort_groups if c != field_col]
        join_keys = [p_paper_col, *keep_groups]
        rank_lf = rank_per_field_lf.group_by(join_keys).agg(
            pl.col("citation_rank").mean().alias("citation_rank")
        )

    pct_lf = _to_lazy(
        citation_percentile(
            papers_lf,
            paper_fields=pf_lf,
            method=percentile_method,
            citation_col=citation_col,
            paper_col=paper_col,
            year_col=year_col,
            field_col=field_col,
            group_cols=group_cols,
            multi_field=norm_policy,
        )
    )
    hits_lf = _to_lazy(
        hit_papers(
            papers_lf,
            paper_fields=pf_lf,
            percentiles=percentiles,
            method=hit_method,
            multi_field=multi_field,
            require_positive=require_positive,
            citation_col=citation_col,
            paper_col=paper_col,
            year_col=year_col,
            field_col=field_col,
            group_cols=group_cols,
        )
    )

    hit_cols = [c for c in hits_lf.collect_schema().names() if c.startswith("hit_")]

    combined = (
        norm_lf.join(
            pct_lf.select(*join_keys, "citation_percentile"),
            on=join_keys,
            how="left",
        )
        .join(
            rank_lf.select(*join_keys, "citation_rank"),
            on=join_keys,
            how="left",
        )
        .join(
            hits_lf.select(*join_keys, *hit_cols),
            on=join_keys,
            how="left",
        )
    )
    return _preserve_frame_type(combined, papers, paper_fields, output=output)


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
      computes FCR via ``field_citation_rate`` (and ACR via ``article_citation_rate``
      when needed) before fitting calibrated ECR and RCR.
    - When ``fcr`` is provided directly (or already on ``papers``), delegates to
      ``compute_rcr_from_fcr`` or ``relative_citation_ratio``.
    """
    if benchmark_paper_ids is not None and benchmark_col is not None:
        raise ValueError("Specify at most one of 'benchmark_paper_ids' or 'benchmark_col'")

    papers_lf = _to_lazy(papers)
    p_schema = _schema_of(papers_lf)
    p_names = set(p_schema.names())

    # End-to-end pipeline: compute FCR from (paper_refs, paper_jcr) first.
    if fcr is None and paper_refs is not None and paper_jcr is not None:
        p_paper_col, jcr_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_jcr"), default=Cols.PAPER_ID
        )
        fcr_df = field_citation_rate(
            _to_lazy(paper_refs),
            _to_lazy(paper_jcr),
            papers=papers_lf,
            weighting=weighting,
            max_citing_year=max_citing_year,
            fallback_own_jcr=fallback_own_jcr,
            include_focal_paper=include_focal_paper,
            citing_col=citing_col,
            cited_col=cited_col,
            paper_col=(jcr_paper_col, p_paper_col),
            jcr_col=jcr_col,
            year_col=year_col,
        )
        fcr_df = fcr_df.rename({jcr_paper_col: p_paper_col}) if jcr_paper_col != p_paper_col else fcr_df

        if acr is None and acr_col not in p_names:
            eff_eval_year = eval_year
            if eff_eval_year is None:
                max_yr = (
                    papers_lf.select(pl.col(year_col).cast(pl.Int32).max())
                    .collect(engine="streaming")
                    .item()
                )
                eff_eval_year = int(max_yr) if max_yr is not None else 0
            acr_df: pl.DataFrame | None = article_citation_rate(
                papers_lf,
                eval_year=eff_eval_year,
                min_age_years=min_age_years,
                paper_col=p_paper_col,
                citation_col=citation_col,
                year_col=year_col,
            )
            eff_acr_col = "acr"
        elif acr is not None:
            acr_df = _to_lazy(acr).collect(engine="streaming")
            eff_acr_col = acr_col
        else:
            acr_df = None
            eff_acr_col = acr_col

        rcr_df = relative_citation_ratio(
            papers_lf,
            fcr=fcr_df,
            acr=acr_df,
            benchmark_paper_ids=benchmark_paper_ids,
            benchmark_col=benchmark_col,
            regression=regression,
            num_bins=num_bins,
            calibrate_median=calibrate_median,
            paper_col=p_paper_col,
            acr_col=eff_acr_col,
            fcr_col="fcr",
            year_col=year_col,
        )
        out_df = rcr_df
        if acr_df is not None:
            out_df = out_df.join(
                acr_df.select(pl.col(p_paper_col), pl.col(eff_acr_col).alias("acr")).unique(
                    subset=[p_paper_col], keep="last"
                ),
                on=p_paper_col,
                how="left",
            )
        else:
            p_acr = (
                papers_lf.select(pl.col(p_paper_col), pl.col(acr_col).alias("acr"))
                .unique(subset=[p_paper_col], keep="last")
                .collect(engine="streaming")
            )
            out_df = out_df.join(p_acr, on=p_paper_col, how="left")
        out_df = out_df.join(
            fcr_df.select(pl.col(p_paper_col), pl.col("fcr")).unique(
                subset=[p_paper_col], keep="last"
            ),
            on=p_paper_col,
            how="left",
        ).select(p_paper_col, "acr", "fcr", "ecr", "rcr")
        return finalize_output(
            out_df,
            output,
            inputs=(papers, paper_refs, paper_jcr, fcr, acr, benchmark_paper_ids),
        )

    # Precomputed FCR (separate table or on papers), without precomputed ACR -> compute_rcr_from_fcr.
    if acr is None and acr_col not in p_names and benchmark_col is None:
        return compute_rcr_from_fcr(
            papers,
            fcr=fcr,
            evaluation_year=eval_year,
            min_age_years=min_age_years,
            benchmark_paper_ids=benchmark_paper_ids,
            regression=regression,
            n_bins=num_bins,
            calibrate_median=calibrate_median,
            fallback_own_jcr=fallback_own_jcr,
            paper_col=paper_col,
            year_col=year_col,
            citation_col=citation_col,
            fcr_col=fcr_col,
            jcr_col=jcr_col,
            output=output,
        )

    # Precomputed ACR + FCR (separate tables or on papers) -> relative_citation_ratio.
    active_tables = ["papers"]
    if fcr is not None:
        active_tables.append("fcr")
    if acr is not None:
        active_tables.append("acr")
    resolved_pcols = dict(
        zip(
            active_tables,
            resolve_table_cols(paper_col, active_tables, default=Cols.PAPER_ID),
            strict=True,
        )
    )
    p_paper_col = resolved_pcols["papers"]

    rcr_df = relative_citation_ratio(
        papers_lf,
        fcr=_to_lazy(fcr) if fcr is not None else None,
        acr=_to_lazy(acr) if acr is not None else None,
        benchmark_paper_ids=benchmark_paper_ids,
        benchmark_col=benchmark_col,
        regression=regression,
        num_bins=num_bins,
        calibrate_median=calibrate_median,
        paper_col=paper_col,
        acr_col=acr_col,
        fcr_col=fcr_col,
        year_col=year_col,
    )
    if acr is not None:
        acr_pcol = resolved_pcols["acr"]
        acr_join = (
            _to_lazy(acr)
            .select(pl.col(acr_pcol).alias(p_paper_col), pl.col(acr_col).alias("acr"))
            .unique(subset=[p_paper_col], keep="last")
            .collect(engine="streaming")
        )
    else:
        acr_join = (
            papers_lf.select(pl.col(p_paper_col), pl.col(acr_col).alias("acr"))
            .unique(subset=[p_paper_col], keep="last")
            .collect(engine="streaming")
        )
    if fcr is not None:
        fcr_pcol = resolved_pcols["fcr"]
        fcr_join = (
            _to_lazy(fcr)
            .select(pl.col(fcr_pcol).alias(p_paper_col), pl.col(fcr_col).alias("fcr"))
            .unique(subset=[p_paper_col], keep="last")
            .collect(engine="streaming")
        )
    else:
        fcr_join = (
            papers_lf.select(pl.col(p_paper_col), pl.col(fcr_col).alias("fcr"))
            .unique(subset=[p_paper_col], keep="last")
            .collect(engine="streaming")
        )
    out_df = (
        rcr_df.join(acr_join, on=p_paper_col, how="left")
        .join(fcr_join, on=p_paper_col, how="left")
        .select(p_paper_col, "acr", "fcr", "ecr", "rcr")
    )
    return finalize_output(
        out_df,
        output,
        inputs=(papers, paper_refs, paper_jcr, fcr, acr, benchmark_paper_ids),
    )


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
    """Compute multi-dimensional citation depth, breadth, and dependence."""
    return multidimensional_impact(
        paper_refs,
        papers,
        focus_paper_ids=focus_paper_ids,
        cite_window=cite_window,
        ref_window=ref_window,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        year_col=year_col,
        output=output,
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
    """Compute network-normalized citation index $C_{\\text{norm}}^T$."""
    return netnormcite_index(
        paper_refs,
        papers,
        focus_paper_ids=focus_paper_ids,
        horizon_years=horizon_years,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        year_col=year_col,
        output=output,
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
    """Compute Sleeping Beauty coefficient $B$ and awakening time/year."""
    return _sleeping_beauty(
        papers,
        paper_refs,
        null_if_uncited=null_if_uncited,
        paper_col=paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        output=output,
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
    """Fit WSB long-term citation impact parameters."""
    return longterm_impact(
        papers,
        paper_refs,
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
        paper_col=paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        output=output,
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
    return reference_age_stats(
        paper_refs,
        papers,
        price_window=price_window,
        drop_negative_ages=drop_negative_ages,
        negative_policy=negative_policy,
        ddof=ddof,
        include_all_papers=include_all_papers,
        include_hotspot=include_hotspot,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        cited_year_col=cited_year_col,
        paper_col=paper_col,
        year_col=year_col,
        output=output,
    )


__all__ = [
    "DisruptionMode",
    "citation_impact",
    "depth_breadth",
    "disruption",
    "netnormcite",
    "rcr",
    "ref_age",
    "sleeping_beauty",
    "wsb_impact",
]
