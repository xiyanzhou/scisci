"""Reference-side interdisciplinarity and citing-side Broad Impact / Citation Reach metrics.

Pure-Polars streaming implementation unifying Stirling (2007) reference-side Shannon and
Simpson diversity with Gates, Ke, Varol & Barabasi (2019) forward-citation Broad Impact
(Citation Reach), effective fields, and cross-field citation share.

References
----------
- Stirling (2007) *J. R. Soc. Interface* 4:707-721 (interdisciplinarity diversity indices)
- Gates, Ke, Varol & Barabasi (2019) *Nature* 575:32-34 (Nature's reach / Broad Impact)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import polars as pl

from scisci.io.tabular import OutputPath
from scisci.metrics._polars import (
    Frame,
    _focus_ids_lazy,
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

CitationDirection = Literal["references", "citations"]
CrossFieldMode = Literal["fractional", "disjoint"]

_VALID_DIRECTIONS: frozenset[str] = frozenset({"references", "citations"})
_VALID_CROSS_FIELD_MODES: frozenset[str] = frozenset({"fractional", "disjoint"})


def field_diversity(
    paper_refs: Frame,
    paper_fields: Frame,
    *,
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    log_base: float = math.e,
    finite_correction: bool = False,
    normalized_shannon: bool = False,
    cross_field_mode: CrossFieldMode = "fractional",
    focus_paper_ids: Sequence[Any] | pl.Series | Frame | None = None,
    papers: Frame | None = None,
    cite_window: tuple[int, int] | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute reference-side interdisciplinarity or citing-side Broad Impact / Citation Reach.

    For each focal paper ``p`` and its deduplicated neighbor set ``N(p)`` (references when
    ``direction="references"``, or citing papers when ``direction="citations"``), aggregates
    field weights ``w(q, f)`` across field-annotated neighbors ``q in N_F(p)`` (where
    ``w(q, f) = 1 / |F(q)|`` if ``fractional_fields=True`` else ``1.0``) to compute:

    - ``neighbor_count``: number of distinct field-annotated neighbors ``|N_F(p)|``
    - ``num_fields``: number of distinct fields represented with positive weight
    - ``shannon``: ``-sum_f p_f * log_b(p_f)`` (or normalized by ``log_b(K)`` when
      ``normalized_shannon=True``)
    - ``simpson``: ``1 - sum_f p_f^2`` (or finite-sample corrected
      ``1 - sum n_f(n_f - 1) / (N(N - 1))`` when ``finite_correction=True``, ``null`` if ``N <= 1``)
    - ``effective_fields``: Hill number ``exp(H_nat)`` (independent of ``log_base``)
    - ``cross_field_share``:
      - ``"fractional"``: ``1 - sum_{f in F(p)} p_f`` in ``[0, 1]``
      - ``"disjoint"``: ``|{q in N_F(p) : F(q) intersect F(p) == empty}| / |N_F(p)|``
      (``null`` when focal paper ``p`` has no field assignment in ``paper_fields``).

    Parameters
    ----------
    paper_refs:
        Directed citation edges ``(citing_paper_id, cited_paper_id)``.
    paper_fields:
        Paper-to-field table ``(paper_id, field_id)``.
    direction:
        ``"references"`` for reference-side interdisciplinarity (backward links) or
        ``"citations"`` for Gates et al. (2019) Broad Impact / Citation Reach (forward links).
    fractional_fields:
        When ``True`` (default), splits each multi-field paper's contribution equally
        (``1 / |F(q)|``) across its assigned fields.
    log_base:
        Logarithm base for ``shannon`` (default ``math.e``; e.g. ``2.0`` for bits).
    finite_correction:
        When ``True``, applies the finite-sample unbiased Simpson correction.
    normalized_shannon:
        When ``True``, divides ``shannon`` by ``log_b(K)`` where ``K`` is the total
        number of distinct fields in ``paper_fields`` (``0.0`` if ``K <= 1``).
    cross_field_mode:
        ``"fractional"`` (default) or ``"disjoint"``.
    focus_paper_ids:
        Optional focal paper subset; filters edges early via semi-join and preserves
        focus papers with zero field-annotated neighbors as ``neighbor_count=0``,
        ``num_fields=0``, and ``null`` diversity metrics.
    papers:
        Optional ``papers(paper_id, year)`` table required when ``cite_window`` is set
        and year columns are absent from ``paper_refs``.
    cite_window:
        Optional inclusive ``(min_lag, max_lag)`` filter on ``citing_year - cited_year``.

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
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {sorted(_VALID_DIRECTIONS)}, got {direction!r}"
        )
    if not (math.isfinite(log_base) and log_base > 0.0 and log_base != 1.0):
        raise ValueError(f"log_base must be finite, > 0, and != 1, got {log_base}")
    if cross_field_mode not in _VALID_CROSS_FIELD_MODES:
        raise ValueError(
            f"cross_field_mode must be one of {sorted(_VALID_CROSS_FIELD_MODES)}, "
            f"got {cross_field_mode!r}"
        )
    if cite_window is not None and (len(cite_window) != 2 or cite_window[0] > cite_window[1]):
        raise ValueError(
            f"cite_window must be a (min_lag, max_lag) pair with min_lag <= max_lag, "
            f"got {cite_window!r}"
        )

    refs_lf = _to_lazy(paper_refs)
    pf_lf = _to_lazy(paper_fields)

    refs_schema = _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    _require_columns(pf_lf, [paper_col, field_col], table_name="paper_fields")

    refs_names = set(refs_schema.names())
    has_citing_year = citing_year_col in refs_names
    has_cited_year = cited_year_col in refs_names

    select_edges: list[pl.Expr] = [
        pl.col(citing_col).alias("_citing"),
        pl.col(cited_col).alias("_cited"),
    ]
    if cite_window is not None:
        if has_citing_year:
            select_edges.append(pl.col(citing_year_col).cast(pl.Int32).alias("_citing_year"))
        if has_cited_year:
            select_edges.append(pl.col(cited_year_col).cast(pl.Int32).alias("_cited_year"))

    edges = (
        refs_lf.select(select_edges)
        .filter(
            pl.col("_citing").is_not_null()
            & pl.col("_cited").is_not_null()
            & (pl.col("_citing") != pl.col("_cited"))
        )
        .unique(subset=["_citing", "_cited"])
    )

    if cite_window is not None:
        if not has_citing_year or not has_cited_year:
            if papers is None:
                raise SchemaValidationError(
                    "papers table with 'year' is required when cite_window is set and "
                    f"paper_refs lacks '{citing_year_col}' or '{cited_year_col}'"
                )
            papers_lf = _to_lazy(papers)
            _require_columns(papers_lf, [paper_col, year_col], table_name="papers")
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
        lag = pl.col("_citing_year") - pl.col("_cited_year")
        edges = edges.filter(
            pl.col("_citing_year").is_not_null()
            & pl.col("_cited_year").is_not_null()
            & lag.is_between(cite_window[0], cite_window[1], closed="both")
        )

    if direction == "references":
        focal_src, neighbor_src = "_citing", "_cited"
        focal_dtype = refs_schema[citing_col]
    else:
        focal_src, neighbor_src = "_cited", "_citing"
        focal_dtype = refs_schema[cited_col]

    directed = edges.select(
        pl.col(focal_src).alias("_focal"),
        pl.col(neighbor_src).alias("_neighbor"),
    )

    focus_lf: pl.LazyFrame | None = None
    if focus_paper_ids is not None:
        focus_lf = _focus_ids_lazy(focus_paper_ids, id_dtype=focal_dtype, col_name="_focal")
        directed = directed.join(focus_lf, on="_focal", how="semi")

    pf_clean = (
        pf_lf.select(pl.col(paper_col).alias("_pf_pid"), pl.col(field_col).alias("_fid"))
        .filter(pl.col("_pf_pid").is_not_null() & pl.col("_fid").is_not_null())
        .unique(subset=["_pf_pid", "_fid"])
    )

    if fractional_fields:
        pf_weighted = pf_clean.with_columns(
            (1.0 / pl.len().over("_pf_pid").cast(pl.Float64)).alias("_w")
        )
    else:
        pf_weighted = pf_clean.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    edge_fields = directed.join(
        pf_weighted,
        left_on="_neighbor",
        right_on="_pf_pid",
        how="inner",
    )

    neighbor_counts = edge_fields.group_by("_focal").agg(
        pl.col("_neighbor").n_unique().cast(pl.UInt32).alias("neighbor_count")
    )

    field_weights = (
        edge_fields.group_by(["_focal", "_fid"])
        .agg(pl.col("_w").sum().alias("_nf"))
        .with_columns(pl.col("_nf").sum().over("_focal").alias("_total_w"))
        .with_columns((pl.col("_nf") / pl.col("_total_w")).alias("_pf"))
    )

    h_raw = -(pl.col("_pf") * pl.col("_pf").log()).sum()
    div_aggs: list[pl.Expr] = [
        pl.len().cast(pl.UInt32).alias("num_fields"),
        pl.when(h_raw <= 0.0).then(0.0).otherwise(h_raw).alias("_h_nat"),
        pl.col("_total_w").first().alias("_N"),
    ]
    if finite_correction:
        div_aggs.append((pl.col("_nf") * (pl.col("_nf") - 1.0)).sum().alias("_num_simpson"))
    else:
        div_aggs.append((pl.col("_pf") * pl.col("_pf")).sum().alias("_sum_p2"))

    diversity = field_weights.group_by("_focal").agg(div_aggs)

    if finite_correction:
        simpson_expr = (
            pl.when(pl.col("_N") > 1.0)
            .then(
                (1.0 - pl.col("_num_simpson") / (pl.col("_N") * (pl.col("_N") - 1.0))).clip(
                    lower_bound=0.0
                )
            )
            .otherwise(None)
            .alias("simpson")
        )
    else:
        simpson_expr = (1.0 - pl.col("_sum_p2")).clip(lower_bound=0.0).alias("simpson")

    if normalized_shannon:
        k_lf = pf_clean.select(pl.col("_fid").n_unique().cast(pl.Float64).alias("_total_fields"))
        diversity = diversity.join(k_lf, how="cross").with_columns(
            pl.when(pl.col("_total_fields") > 1.0)
            .then((pl.col("_h_nat") / pl.col("_total_fields").log()).clip(0.0, 1.0))
            .otherwise(0.0)
            .alias("shannon"),
            pl.col("_h_nat").exp().alias("effective_fields"),
            simpson_expr,
        )
    else:
        inv_log_base = 1.0 / math.log(log_base)
        diversity = diversity.with_columns(
            (pl.col("_h_nat") * inv_log_base).alias("shannon"),
            pl.col("_h_nat").exp().alias("effective_fields"),
            simpson_expr,
        )

    # Cross-field share relative to focal paper's own field assignments F(p).
    own_fields = pf_clean.select(
        pl.col("_pf_pid").alias("_own_pid"),
        pl.col("_fid").alias("_own_fid"),
    ).with_columns(pl.lit(True).alias("_is_own"))

    focal_has_field = (
        pf_clean.select(pl.col("_pf_pid").alias("_focal"))
        .unique(subset=["_focal"])
        .with_columns(pl.lit(True).alias("_has_own_field"))
    )

    if cross_field_mode == "fractional":
        cross_df = (
            field_weights.join(
                own_fields,
                left_on=["_focal", "_fid"],
                right_on=["_own_pid", "_own_fid"],
                how="left",
            )
            .group_by("_focal")
            .agg(
                pl.when(pl.col("_is_own").fill_null(False))
                .then(pl.col("_pf"))
                .otherwise(0.0)
                .sum()
                .alias("_own_share")
            )
            .join(focal_has_field, on="_focal", how="left")
            .select(
                pl.col("_focal"),
                pl.when(pl.col("_has_own_field").fill_null(False))
                .then((1.0 - pl.col("_own_share")).clip(0.0, 1.0))
                .otherwise(None)
                .alias("cross_field_share"),
            )
        )
    else:
        cross_df = (
            edge_fields.join(
                own_fields,
                left_on=["_focal", "_fid"],
                right_on=["_own_pid", "_own_fid"],
                how="left",
            )
            .group_by(["_focal", "_neighbor"])
            .agg(pl.col("_is_own").fill_null(False).any().alias("_shares_field"))
            .group_by("_focal")
            .agg((~pl.col("_shares_field")).mean().alias("_disjoint_share"))
            .join(focal_has_field, on="_focal", how="left")
            .select(
                pl.col("_focal"),
                pl.when(pl.col("_has_own_field").fill_null(False))
                .then(pl.col("_disjoint_share"))
                .otherwise(None)
                .alias("cross_field_share"),
            )
        )

    combined = (
        diversity.select(
            pl.col("_focal"),
            pl.col("num_fields"),
            pl.col("shannon"),
            pl.col("simpson"),
            pl.col("effective_fields"),
        )
        .join(neighbor_counts, on="_focal", how="left")
        .join(cross_df, on="_focal", how="left")
    )

    if focus_lf is not None:
        combined = focus_lf.join(combined, on="_focal", how="left").with_columns(
            pl.col("neighbor_count").fill_null(0).cast(pl.UInt32),
            pl.col("num_fields").fill_null(0).cast(pl.UInt32),
        )

    out = combined.select(
        pl.col("_focal").alias(paper_col),
        pl.col("neighbor_count"),
        pl.col("num_fields"),
        pl.col("shannon"),
        pl.col("simpson"),
        pl.col("effective_fields"),
        pl.col("cross_field_share"),
    )

    return _preserve_frame_type(
        out,
        paper_refs,
        paper_fields,
        papers,
        focus_paper_ids if isinstance(focus_paper_ids, (pl.LazyFrame, pl.DataFrame)) else None,
        output=output,
    )


__all__ = [
    "CitationDirection",
    "CrossFieldMode",
    "field_diversity",
]
