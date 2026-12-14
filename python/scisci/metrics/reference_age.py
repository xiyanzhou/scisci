"""Reference age distribution, knowledge frontier, and Price Index metrics.

Pure-Polars streaming implementations of Mukherjee et al. (2017) reference-age hotspot
statistics, de Solla Price (1970) immediacy index, and reference-age quantiles used in
Wu et al. (2019) and Park et al. (2023).

References
----------
- de Solla Price (1970) *Communication among Scientists and Engineers* (Price Index)
- Mukherjee, Romero, Jones & Uzzi (2017) *Science Advances* 3:e1601315 (reference age hotspots)
- Wu, Wang & Evans (2019) *Nature* 566:378-382
- Park, Leahey & Funk (2023) *Nature* 613:138-144
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from scisci.io.tabular import OutputPath
from scisci.metrics._polars import (
    Frame,
    _over,
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

NegativeAgePolicy = Literal["drop", "zero", "keep"]

_VALID_NEGATIVE_POLICIES: frozenset[str] = frozenset({"drop", "zero", "keep"})


def reference_age_stats(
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
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute per-paper reference age statistics and Price Index.

    For each focal paper ``p`` (year ``y_p``), computes reference ages
    ``delta_t(p, r) = y_p - y_r`` over deduplicated non-self-loop outgoing citations
    and summarizes:

    - ``ref_count``: count of valid aged references (``UInt32``)
    - ``mean_ref_age``, ``median_ref_age``, ``std_ref_age``, ``cv_ref_age``
      (``std / mean``, ``null`` if ``ref_count < 2`` or ``mean_ref_age <= 0``)
    - ``iqr_ref_age`` (``Q75 - Q25``), ``p10_ref_age``, ``p90_ref_age``
      (linear quantile interpolation)
    - ``price_index``: fraction of valid references with ``0 <= delta_t <= price_window``
    - Optional ``is_hotspot`` (Mukherjee et al. 2017):
      ``(mean_ref_age < cohort_median_mean_age) & (cv_ref_age > cohort_median_cv_age)``

    Parameters
    ----------
    paper_refs:
        Directed citation edges ``(citing_paper_id, cited_paper_id)``, optionally
        including ``citing_year`` and ``cited_year``.
    papers:
        Publication metadata table ``(paper_id, year)`` used to resolve missing edge
        years (and required if ``include_all_papers=True``).
    price_window:
        Maximum non-negative reference age (years, inclusive) counted in ``price_index``
        (default ``5``).
    drop_negative_ages:
        Shorthand negative-age toggle used when ``negative_policy is None``:
        ``True`` drops edges with ``delta_t < 0``; ``False`` keeps them.
    negative_policy:
        Explicit policy overriding ``drop_negative_ages``: ``"drop"``, ``"zero"``
        (clip negative ages to ``0``), or ``"keep"``.
    ddof:
        Degrees of freedom for ``std_ref_age`` (``1`` default, or ``0``).
    include_all_papers:
        When ``True`` (requires ``papers``), preserves every paper in ``papers`` with
        ``ref_count = 0`` and ``null`` statistics when it has no valid references.
        When ``False`` (default), preserves every citing paper appearing in ``paper_refs``.
    include_hotspot:
        When ``True``, appends boolean column ``is_hotspot`` evaluated within each
        publication-year cohort (when ``papers`` is provided) or globally.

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

    refs_lf = _to_lazy(paper_refs)
    refs_schema = _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    refs_names = set(refs_schema.names())

    has_citing_year = citing_year_col in refs_names
    has_cited_year = cited_year_col in refs_names

    papers_lf: pl.LazyFrame | None = None
    if papers is not None:
        papers_lf = _to_lazy(papers)
        _require_columns(papers_lf, [paper_col, year_col], table_name="papers")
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
            papers_lf.select(pl.col(paper_col))
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col])
        )
    else:
        base_papers = refs_valid_endpoints.select(pl.col(citing_col).alias(paper_col)).unique(
            subset=[paper_col]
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
        pub_years = (
            papers_lf.select(
                pl.col(paper_col).alias("_ypid"),
                pl.col(year_col).cast(pl.Int32).alias("_pyear"),
            )
            .filter(pl.col("_ypid").is_not_null() & pl.col("_pyear").is_not_null())
            .unique(subset=["_ypid"])
        )
        if not has_citing_year:
            edges = edges.join(
                pub_years.rename({"_pyear": "_citing_year"}),
                left_on="_citing",
                right_on="_ypid",
                how="left",
            )
        if not has_cited_year:
            edges = edges.join(
                pub_years.rename({"_pyear": "_cited_year"}),
                left_on="_cited",
                right_on="_ypid",
                how="left",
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
        .rename({"_citing": paper_col})
    )

    out = base_papers.join(stats, on=paper_col, how="left").with_columns(
        pl.col("ref_count").fill_null(0).cast(pl.UInt32)
    )

    out_cols: list[pl.Expr] = [
        pl.col(paper_col),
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
                papers_lf.select(pl.col(paper_col), pl.col(year_col).alias("_hs_year"))
                .filter(pl.col(paper_col).is_not_null())
                .unique(subset=[paper_col])
            )
            out = out.join(yr_lookup, on=paper_col, how="left")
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
    "NegativeAgePolicy",
    "reference_age_stats",
]
