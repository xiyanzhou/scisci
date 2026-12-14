"""Venue productivity, h-index, Journal Impact Factor (JIF), and RCR metrics.

Combines pure-Polars streaming implementations (``journal_productivity``,
``journal_yearly_productivity``, ``journal_impact_factor``, ``compute_rcr_from_fcr``)
with the zero-copy Rust-backed ``journal_h_index`` kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import polars as pl

from scisci._bridge import OutputPath, _get_core, _schema_of, _to_df, finalize_output
from scisci.metrics._polars import (
    Frame,
    _focus_ids_lazy,
    _preserve_frame_type,
    _require_columns,
    _resolve_metric_col,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

RcrRegression = Literal["binned_median_ols", "ols", "quantile_median"]

_VALID_RCR_REGRESSIONS: frozenset[str] = frozenset(
    {"binned_median_ols", "ols", "quantile_median"}
)


def journal_productivity(
    paper_sources: Frame,
    *,
    source_col: str = Cols.SOURCE_ID,
    paper_col: str = Cols.PAPER_ID,
    output: OutputPath | None = None,
) -> Frame:
    """Compute total distinct publication count per venue (``source_id``).

    Accepts either ``paper_sources`` or a ``papers`` table containing ``source_col``.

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
    src_lf = _to_lazy(paper_sources)
    _require_columns(src_lf, [source_col, paper_col], table_name="paper_sources")

    out = (
        src_lf.select(pl.col(source_col), pl.col(paper_col))
        .filter(pl.col(source_col).is_not_null() & pl.col(paper_col).is_not_null())
        .group_by(source_col)
        .agg(pl.col(paper_col).n_unique().cast(pl.UInt32).alias(Cols.PRODUCTIVITY))
    )
    return _preserve_frame_type(out, paper_sources, output=output)


def journal_yearly_productivity(
    papers: Frame,
    *,
    paper_sources: Frame | None = None,
    source_col: str = Cols.SOURCE_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute distinct publication count per ``(source_id, year)``.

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
    p_lf = _to_lazy(papers)

    if paper_sources is not None:
        ps_lf = _to_lazy(paper_sources)
        _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        _require_columns(ps_lf, [paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(year_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col])
        )
        ps_clean = (
            ps_lf.select(pl.col(paper_col), pl.col(source_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=[paper_col, source_col])
        )
        joined = ps_clean.join(p_clean, on=paper_col, how="inner")
    else:
        _require_columns(p_lf, [paper_col, year_col, source_col], table_name="papers")
        joined = p_lf.select(
            pl.col(paper_col), pl.col(source_col), pl.col(year_col)
        ).filter(
            pl.col(paper_col).is_not_null()
            & pl.col(source_col).is_not_null()
            & pl.col(year_col).is_not_null()
        )

    out = joined.group_by([source_col, year_col]).agg(
        pl.col(paper_col).n_unique().cast(pl.UInt32).alias("yearly_productivity")
    )
    return _preserve_frame_type(out, papers, paper_sources, output=output)


def journal_impact_factor(
    papers: Frame,
    paper_refs: Frame,
    *,
    paper_sources: Frame | None = None,
    window: int = 2,
    include_publication_year: bool = False,
    citable_doc_types: Sequence[str] | None = None,
    eval_years: Sequence[int] | None = None,
    source_col: str = Cols.SOURCE_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    doc_type_col: str = Cols.DOC_TYPE,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute rolling-window Journal Impact Factor (2-year JIF, 5-year JIF, or custom window).

    For venue ``j`` and evaluation year ``Y``:

    - When ``include_publication_year=False`` (default, classic Clarivate JCR):
      counts citations occurring in year ``Y`` to items published in ``j`` during
      ``[Y - window, Y - 1]`` divided by citable items published in ``j`` during
      ``[Y - window, Y - 1]``.
    - When ``include_publication_year=True``:
      uses inclusive window ``[Y - window, Y]`` (lags ``0 .. window``).

    Handles missing publication years via exact lag projection without gap bugs or
    dense year-grid materialization. Returns ``(source_id, year, impact_factor,
    citations, publications)``.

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
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    p_lf = _to_lazy(papers)
    refs_lf = _to_lazy(paper_refs)

    p_schema = _require_columns(p_lf, [paper_col, year_col], table_name="papers")
    refs_schema = _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    p_names = set(p_schema.names())
    refs_names = set(refs_schema.names())

    if citable_doc_types is not None:
        _require_columns(p_lf, [doc_type_col], table_name="papers")

    # Resolve (paper_id, year, source_id[, doc_type]) for papers.
    p_base_cols = [pl.col(paper_col), pl.col(year_col).cast(pl.Int32).alias("_pyear")]
    if citable_doc_types is not None:
        p_base_cols.append(pl.col(doc_type_col).alias("_doc_type"))

    if paper_sources is not None:
        ps_lf = _to_lazy(paper_sources)
        _require_columns(ps_lf, [paper_col, source_col], table_name="paper_sources")
        p_unique = (
            p_lf.select(p_base_cols)
            .filter(pl.col(paper_col).is_not_null() & pl.col("_pyear").is_not_null())
            .unique(subset=[paper_col])
        )
        ps_unique = (
            ps_lf.select(pl.col(paper_col), pl.col(source_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=[paper_col, source_col])
        )
        venue_papers = p_unique.join(ps_unique, on=paper_col, how="inner")
    else:
        if source_col not in p_names:
            raise SchemaValidationError(
                f"Table 'papers' missing '{source_col}' and no paper_sources table provided"
            )
        p_base_cols.append(pl.col(source_col))
        venue_papers = (
            p_lf.select(p_base_cols)
            .filter(
                pl.col(paper_col).is_not_null()
                & pl.col("_pyear").is_not_null()
                & pl.col(source_col).is_not_null()
            )
            .unique(subset=[paper_col, source_col])
        )

    # Numerator: citations in year Y to items published in venue j within lag window.
    min_lag = 0 if include_publication_year else 1
    has_citing_yr = citing_year_col in refs_names
    has_cited_yr = cited_year_col in refs_names

    edge_select: list[pl.Expr] = [
        pl.col(citing_col).alias("_citing"),
        pl.col(cited_col).alias("_cited"),
    ]
    if has_citing_yr:
        edge_select.append(pl.col(citing_year_col).cast(pl.Int32).alias("_citing_year"))
    if has_cited_yr:
        edge_select.append(pl.col(cited_year_col).cast(pl.Int32).alias("_cited_year"))

    edges = (
        refs_lf.select(edge_select)
        .filter(
            pl.col("_citing").is_not_null()
            & pl.col("_cited").is_not_null()
            & (pl.col("_citing") != pl.col("_cited"))
        )
        .unique(subset=["_citing", "_cited"])
    )

    all_paper_years = (
        p_lf.select(
            pl.col(paper_col).alias("_ypid"),
            pl.col(year_col).cast(pl.Int32).alias("_yr"),
        )
        .filter(pl.col("_ypid").is_not_null() & pl.col("_yr").is_not_null())
        .unique(subset=["_ypid"])
    )

    if not has_citing_yr:
        edges = edges.join(
            all_paper_years.rename({"_yr": "_citing_year"}),
            left_on="_citing",
            right_on="_ypid",
            how="left",
        )
    if not has_cited_yr:
        edges = edges.join(
            all_paper_years.rename({"_yr": "_cited_year"}),
            left_on="_cited",
            right_on="_ypid",
            how="left",
        )

    cited_sources = venue_papers.select(
        pl.col(paper_col).alias("_cited_pid"),
        pl.col(source_col),
    ).unique(subset=["_cited_pid", source_col])

    window_edges = (
        edges.filter(
            pl.col("_citing_year").is_not_null()
            & pl.col("_cited_year").is_not_null()
            & (pl.col("_citing_year") - pl.col("_cited_year")).is_between(
                min_lag, window, closed="both"
            )
        )
        .join(cited_sources, left_on="_cited", right_on="_cited_pid", how="inner")
    )

    numer = window_edges.group_by([source_col, "_citing_year"]).agg(
        pl.len().cast(pl.UInt64).alias("citations")
    ).rename({"_citing_year": "_eval_year"})

    # Denominator: citable items published in venue j within [Y - window, Y - min_lag].
    citable = venue_papers
    if citable_doc_types is not None:
        citable = citable.filter(pl.col("_doc_type").is_in(list(citable_doc_types)))

    yearly_pubs = citable.group_by([source_col, "_pyear"]).agg(
        pl.col(paper_col).n_unique().cast(pl.UInt64).alias("_n_pubs")
    )

    offsets = range(min_lag, window + 1)
    shifted_frames = [
        yearly_pubs.select(
            pl.col(source_col),
            (pl.col("_pyear") + d).cast(pl.Int32).alias("_eval_year"),
            pl.col("_n_pubs"),
        )
        for d in offsets
    ]
    denom = pl.concat(shifted_frames, how="vertical").group_by([source_col, "_eval_year"]).agg(
        pl.col("_n_pubs").sum().cast(pl.UInt64).alias("publications")
    )

    # Restrict evaluation years to corpus range (<= max observed year) or explicit eval_years.
    if eval_years is not None:
        eval_list = [int(y) for y in eval_years]
        denom = denom.filter(pl.col("_eval_year").is_in(eval_list))
        numer = numer.filter(pl.col("_eval_year").is_in(eval_list))
    else:
        max_yr_lf = all_paper_years.select(pl.col("_yr").max().alias("_max_yr"))
        denom = (
            denom.join(max_yr_lf, how="cross")
            .filter(pl.col("_max_yr").is_not_null() & (pl.col("_eval_year") <= pl.col("_max_yr")))
            .drop("_max_yr")
        )

    if citable_doc_types is not None:
        combined = denom.join(
            numer, on=[source_col, "_eval_year"], how="full", coalesce=True
        )
    else:
        combined = denom.join(numer, on=[source_col, "_eval_year"], how="left")

    year_dtype = p_schema[year_col]
    out = (
        combined.with_columns(
            pl.col("citations").fill_null(0).cast(pl.UInt64),
            pl.col("publications").fill_null(0).cast(pl.UInt64),
        )
        .with_columns(
            pl.when(pl.col("publications") > 0)
            .then(pl.col("citations").cast(pl.Float64) / pl.col("publications").cast(pl.Float64))
            .otherwise(None)
            .alias("impact_factor")
        )
        .select(
            pl.col(source_col),
            pl.col("_eval_year").cast(year_dtype).alias(year_col),
            pl.col("impact_factor"),
            pl.col("citations"),
            pl.col("publications"),
        )
    )
    return _preserve_frame_type(out, papers, paper_refs, paper_sources, output=output)


def _fit_ols_per_year(
    points: pl.LazyFrame,
    *,
    year_col: str,
    x_col: str,
    y_col: str,
    prefix: str,
) -> pl.LazyFrame:
    """Pure-Polars centered OLS slope/intercept fit per publication year."""
    centered = points.with_columns(
        pl.col(x_col).mean().over(year_col).alias("_mx"),
        pl.col(y_col).mean().over(year_col).alias("_my"),
    ).with_columns(
        (pl.col(x_col) - pl.col("_mx")).alias("_dx"),
        (pl.col(y_col) - pl.col("_my")).alias("_dy"),
    )
    return (
        centered.group_by(year_col)
        .agg(
            (pl.col("_dx") * pl.col("_dy")).sum().alias("_sxy"),
            (pl.col("_dx") * pl.col("_dx")).sum().alias("_sxx"),
            pl.col("_mx").first().alias("_mx"),
            pl.col("_my").first().alias("_my"),
            pl.len().alias("_n_pts"),
        )
        .select(
            pl.col(year_col),
            ((pl.col("_n_pts") >= 2) & (pl.col("_sxx") > 0.0)).alias(f"{prefix}_ok"),
            pl.when((pl.col("_n_pts") >= 2) & (pl.col("_sxx") > 0.0))
            .then(pl.col("_sxy") / pl.col("_sxx"))
            .otherwise(None)
            .alias(f"{prefix}_beta"),
            pl.when((pl.col("_n_pts") >= 2) & (pl.col("_sxx") > 0.0))
            .then(pl.col("_my") - (pl.col("_sxy") / pl.col("_sxx")) * pl.col("_mx"))
            .otherwise(None)
            .alias(f"{prefix}_alpha"),
        )
    )


def compute_rcr_from_fcr(
    papers: Frame,
    fcr: Frame | None = None,
    *,
    benchmark_paper_ids: Sequence[Any] | pl.Series | Frame | None = None,
    evaluation_year: int | None = None,
    min_age_years: int = 1,
    regression: RcrRegression = "binned_median_ols",
    n_bins: int = 20,
    calibrate_median: bool = True,
    fallback_own_jcr: bool = False,
    jcr_col: str = "jcr2",
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citation_col: str = "citation_count",
    fcr_col: str = "fcr",
    output: OutputPath | None = None,
) -> Frame:
    """Compute Hutchins et al. (2016) ACR, Expected Citation Rate (ECR), and RCR from FCR.

    Implements stages 1 and 4 of the NIH iCite Relative Citation Ratio pipeline purely in
    Polars streaming expressions:

    1. **Article Citation Rate (ACR)**: ``ACR(p) = C(p) / (Y_cur - y_p)`` for papers with
       ``Y_cur - y_p >= min_age_years`` (otherwise ``null``).
    2. **Expected Citation Rate (ECR)** per publication year ``y`` fitted on the benchmark
       cohort ``B_y`` (default: all corpus papers with valid ACR & FCR):
       ``ECR_0(p) = alpha_y + beta_y * FCR(p)`` using ``"binned_median_ols"`` (Hutchins
       2016 Methods default), ``"ols"``, or ``"quantile_median"`` (resistant 2-half median
       regression). Falls back to ``ECR_y = median_{B_y}(ACR)`` when ``|B_y| < 2`` or
       ``Var(FCR) == 0``.
    3. **Post-fit median calibration** (when ``calibrate_median=True``): multiplies
       ``ECR_0`` by ``s_y = median_{B_y}(ACR / ECR_0)`` so the benchmark cohort median
       RCR equals ``1.0`` exactly.
    4. **Relative Citation Ratio (RCR)**: ``RCR(p) = ACR(p) / ECR(p)`` (``null`` when
       ``ECR(p) <= 0`` or ``ACR`` / ``FCR`` is missing).

    Returns ``(paper_id, year, acr, fcr, ecr, rcr)``.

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
    if min_age_years < 1:
        raise ValueError(f"min_age_years must be >= 1, got {min_age_years}")
    if regression not in _VALID_RCR_REGRESSIONS:
        raise ValueError(
            f"regression must be one of {sorted(_VALID_RCR_REGRESSIONS)}, got {regression!r}"
        )
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    p_lf = _to_lazy(papers)
    p_schema = _require_columns(p_lf, [paper_col, year_col], table_name="papers")
    resolved_cit = _resolve_metric_col(p_schema, citation_col, table_name="papers")
    p_names = set(p_schema.names())

    if fcr is not None:
        fcr_lf = _to_lazy(fcr)
        _require_columns(fcr_lf, [paper_col, fcr_col], table_name="fcr")
        fcr_clean = (
            fcr_lf.select(
                pl.col(paper_col),
                pl.col(fcr_col).cast(pl.Float64).alias("_fcr_joined"),
            )
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col])
        )
    elif fcr_col not in p_names:
        raise SchemaValidationError(
            f"Table 'papers' missing '{fcr_col}' and no separate fcr table provided"
        )
    else:
        fcr_clean = None

    p_select: list[pl.Expr] = [
        pl.col(paper_col),
        pl.col(year_col),
        pl.col(resolved_cit).cast(pl.Float64).fill_null(0.0).alias("_c"),
    ]
    if fcr_clean is None:
        p_select.append(pl.col(fcr_col).cast(pl.Float64).alias("_fcr_raw"))
    has_jcr = fallback_own_jcr and (jcr_col in p_names)
    if has_jcr:
        p_select.append(pl.col(jcr_col).cast(pl.Float64).alias("_jcr_fallback"))

    base = (
        p_lf.select(p_select)
        .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
        .unique(subset=[paper_col])
    )
    if fcr_clean is not None:
        base = base.join(fcr_clean, on=paper_col, how="left").rename(
            {"_fcr_joined": "_fcr_raw"}
        )

    if has_jcr:
        fcr_eff = pl.coalesce([pl.col("_fcr_raw"), pl.col("_jcr_fallback")])
    else:
        fcr_eff = pl.col("_fcr_raw")

    eval_yr_expr = (
        pl.lit(int(evaluation_year), dtype=pl.Int32)
        if evaluation_year is not None
        else pl.col(year_col).cast(pl.Int32).max()
    )

    base = base.with_columns(
        (eval_yr_expr - pl.col(year_col).cast(pl.Int32)).alias("_age"),
        pl.when(fcr_eff.is_not_null() & fcr_eff.is_finite())
        .then(fcr_eff)
        .otherwise(None)
        .alias("fcr"),
    ).with_columns(
        pl.when(pl.col("_age") >= min_age_years)
        .then(pl.col("_c") / pl.col("_age").cast(pl.Float64))
        .otherwise(None)
        .alias("acr")
    )

    bench = base.filter(
        pl.col("acr").is_not_null()
        & pl.col("fcr").is_not_null()
        & pl.col("acr").is_finite()
        & pl.col("fcr").is_finite()
    )
    if benchmark_paper_ids is not None:
        bench_ids = _focus_ids_lazy(
            benchmark_paper_ids,
            id_dtype=p_schema[paper_col],
            col_name=paper_col,
        )
        bench = bench.join(bench_ids, on=paper_col, how="semi")

    bench_fallback = bench.group_by(year_col).agg(
        pl.col("acr").median().alias("_med_acr"),
    )

    raw_ols = _fit_ols_per_year(
        bench, year_col=year_col, x_col="fcr", y_col="acr", prefix="_ols"
    )

    if regression == "ols":
        params = bench_fallback.join(raw_ols, on=year_col, how="left").select(
            pl.col(year_col),
            pl.when(pl.col("_ols_ok").fill_null(False))
            .then(pl.col("_ols_alpha"))
            .otherwise(pl.col("_med_acr"))
            .alias("_alpha"),
            pl.when(pl.col("_ols_ok").fill_null(False))
            .then(pl.col("_ols_beta"))
            .otherwise(0.0)
            .alias("_beta"),
        )
    elif regression == "binned_median_ols":
        binned = (
            bench.with_columns(
                (pl.col("fcr").rank(method="ordinal").over(year_col) - 1)
                .cast(pl.Int64)
                .alias("_rk"),
                pl.len().over(year_col).cast(pl.Int64).alias("_ny"),
            )
            .with_columns(
                pl.min_horizontal(pl.lit(n_bins, dtype=pl.Int64), pl.col("_ny")).alias("_ky")
            )
            .with_columns(((pl.col("_rk") * pl.col("_ky")) // pl.col("_ny")).alias("_bin"))
            .group_by([year_col, "_bin"])
            .agg(
                pl.col("fcr").median().alias("_bx"),
                pl.col("acr").median().alias("_by"),
            )
        )
        bin_ols = _fit_ols_per_year(
            binned, year_col=year_col, x_col="_bx", y_col="_by", prefix="_bin"
        )
        params = (
            bench_fallback.join(bin_ols, on=year_col, how="left")
            .join(raw_ols, on=year_col, how="left")
            .select(
                pl.col(year_col),
                pl.when(pl.col("_bin_ok").fill_null(False))
                .then(pl.col("_bin_alpha"))
                .when(pl.col("_ols_ok").fill_null(False))
                .then(pl.col("_ols_alpha"))
                .otherwise(pl.col("_med_acr"))
                .alias("_alpha"),
                pl.when(pl.col("_bin_ok").fill_null(False))
                .then(pl.col("_bin_beta"))
                .when(pl.col("_ols_ok").fill_null(False))
                .then(pl.col("_ols_beta"))
                .otherwise(0.0)
                .alias("_beta"),
            )
        )
    else:
        # Resistant 2-half median regression (Tukey resistant line):
        # splits each year's benchmark cohort at median FCR rank, fits median slope,
        # and sets intercept to median(ACR - beta * FCR).
        halves = (
            bench.with_columns(
                (pl.col("fcr").rank(method="ordinal").over(year_col) - 1)
                .cast(pl.Int64)
                .alias("_rk"),
                pl.len().over(year_col).cast(pl.Int64).alias("_ny"),
            )
            .group_by(year_col)
            .agg(
                pl.col("fcr").filter(pl.col("_rk") < (pl.col("_ny") // 2)).median().alias("_x_lo"),
                pl.col("acr").filter(pl.col("_rk") < (pl.col("_ny") // 2)).median().alias("_y_lo"),
                pl.col("fcr")
                .filter(pl.col("_rk") >= ((pl.col("_ny") + 1) // 2))
                .median()
                .alias("_x_hi"),
                pl.col("acr")
                .filter(pl.col("_rk") >= ((pl.col("_ny") + 1) // 2))
                .median()
                .alias("_y_hi"),
            )
            .select(
                pl.col(year_col),
                pl.when(
                    pl.col("_x_lo").is_not_null()
                    & pl.col("_x_hi").is_not_null()
                    & ((pl.col("_x_hi") - pl.col("_x_lo")).abs() > 0.0)
                )
                .then((pl.col("_y_hi") - pl.col("_y_lo")) / (pl.col("_x_hi") - pl.col("_x_lo")))
                .otherwise(0.0)
                .alias("_beta"),
            )
        )
        params = (
            bench.join(halves, on=year_col, how="inner")
            .group_by(year_col)
            .agg(
                (pl.col("acr") - pl.col("_beta") * pl.col("fcr")).median().alias("_alpha"),
                pl.col("_beta").first().alias("_beta"),
            )
        )

    if calibrate_median:
        scales = (
            bench.join(params, on=year_col, how="inner")
            .with_columns((pl.col("_alpha") + pl.col("_beta") * pl.col("fcr")).alias("_ecr0"))
            .group_by(year_col)
            .agg(
                pl.when(pl.col("_ecr0") > 0.0)
                .then(pl.col("acr") / pl.col("_ecr0"))
                .otherwise(None)
                .median()
                .alias("_scale")
            )
            .select(
                pl.col(year_col),
                pl.when(
                    pl.col("_scale").is_not_null()
                    & pl.col("_scale").is_finite()
                    & (pl.col("_scale") > 0.0)
                )
                .then(pl.col("_scale"))
                .otherwise(1.0)
                .alias("_scale"),
            )
        )
        params = params.join(scales, on=year_col, how="left").with_columns(
            pl.col("_scale").fill_null(1.0)
        )
    else:
        params = params.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_scale"))

    scored = base.join(params, on=year_col, how="left").with_columns(
        pl.when(
            pl.col("acr").is_not_null()
            & pl.col("fcr").is_not_null()
            & pl.col("_alpha").is_not_null()
        )
        .then(pl.col("_scale") * (pl.col("_alpha") + pl.col("_beta") * pl.col("fcr")))
        .otherwise(None)
        .alias("ecr")
    ).with_columns(
        pl.when(
            pl.col("acr").is_not_null()
            & pl.col("ecr").is_not_null()
            & (pl.col("ecr") > 0.0)
        )
        .then(pl.col("acr") / pl.col("ecr"))
        .otherwise(None)
        .alias("rcr")
    )

    out = scored.select(
        pl.col(paper_col),
        pl.col(year_col),
        pl.col("acr"),
        pl.col("fcr"),
        pl.col("ecr"),
        pl.col("rcr"),
    )

    return _preserve_frame_type(
        out,
        papers,
        fcr,
        benchmark_paper_ids
        if isinstance(benchmark_paper_ids, (pl.LazyFrame, pl.DataFrame))
        else None,
        output=output,
    )


def journal_h_index(
    papers: Frame,
    *,
    paper_sources: Frame | None = None,
    source_col: str = Cols.SOURCE_ID,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Hirsch's h-index per publication venue (``source_id``) in Rust.

    Accepts either ``papers`` containing ``source_col`` or a separate ``paper_sources``
    mapping table joined lazily on ``paper_col``.

    Returns columns ``[source_id, h_index]``.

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
    p_lf = _to_lazy(papers)
    p_schema = _schema_of(p_lf)
    resolved_cit = _resolve_metric_col(p_schema, citation_col, table_name="papers")

    if paper_sources is not None:
        ps_lf = _to_lazy(paper_sources)
        _require_columns(p_lf, [paper_col], table_name="papers")
        _require_columns(ps_lf, [paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(resolved_cit).alias("_cit"))
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col], keep="last")
        )
        ps_clean = (
            ps_lf.select(pl.col(paper_col), pl.col(source_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=[paper_col, source_col])
        )
        df = (
            ps_clean.join(p_clean, on=paper_col, how="inner")
            .select(pl.col(source_col), pl.col("_cit"))
            .collect(engine="streaming")
        )
    else:
        _require_columns(p_lf, [source_col], table_name="papers")
        if paper_col in p_schema:
            df = (
                p_lf.select(
                    pl.col(source_col),
                    pl.col(paper_col),
                    pl.col(resolved_cit).alias("_cit"),
                )
                .filter(pl.col(source_col).is_not_null() & pl.col(paper_col).is_not_null())
                .unique(subset=[source_col, paper_col], keep="last")
                .select(pl.col(source_col), pl.col("_cit"))
                .collect(engine="streaming")
            )
        else:
            df = (
                p_lf.select(pl.col(source_col), pl.col(resolved_cit).alias("_cit"))
                .filter(pl.col(source_col).is_not_null())
                .collect(engine="streaming")
            )

    tbl = core.compute_h_index(df[source_col], df["_cit"])
    return finalize_output(_to_df(tbl, {"entity_id": source_col}), output)


__all__ = [
    "RcrRegression",
    "compute_rcr_from_fcr",
    "journal_h_index",
    "journal_impact_factor",
    "journal_productivity",
    "journal_yearly_productivity",
]
