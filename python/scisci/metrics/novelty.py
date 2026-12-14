"""Combinatorial novelty and conventionality metrics backed by ``scisci._core``.

Table arguments accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs) or Polars/PyArrow frames with explicit ``*_col`` column names.
Pass ``output=`` to write the returned ``DataFrame`` directly to disk.

Covers:

- Uzzi et al. (2013 *Science*) stratified null-ensemble ``novelty_conventionality``
- Lee, Walsh & Wang (2015 *Research Policy*) ``analytical_commonness`` (PMI novelty)
- Wang et al. (2017 *Research Policy*) & Lin et al. (2022 *JOI*) ``recombination_novelty``
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from scisci._bridge import (
    ColSpec,
    Frame,
    IdInput,
    OutputPath,
    _extract_id_series,
    _get_core,
    _require_columns,
    _schema_of,
    _to_df,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
)
from scisci.schema import Cols, SchemaValidationError

CommonnessBaseline = Literal["endpoint", "paper_marginal"]


def _prepare_novelty_item_edges(
    paper_refs: Frame,
    papers: Frame | None,
    paper_items: Frame | None,
    *,
    citing_col: str,
    cited_col: str,
    citing_year_col: str,
    cited_item_col: str | None,
    papers_paper_col: str,
    items_paper_col: str,
    year_col: str,
    item_col: str,
) -> pl.DataFrame:
    """Resolve ``(citing_paper_id, citing_year, cited_item_id)`` via streaming Polars."""
    refs_lf = _to_lazy(paper_refs)
    refs_schema = _schema_of(refs_lf)
    refs_names = set(refs_schema.names())
    _require_columns(refs_lf, [citing_col], table_name="paper_refs")

    # Determine source of citing year.
    has_ref_citing_year = citing_year_col in refs_names
    p_lf = _to_lazy(papers) if papers is not None else None
    p_names = set(_schema_of(p_lf).names()) if p_lf is not None else set()

    if not has_ref_citing_year:
        if p_lf is None:
            raise SchemaValidationError(
                f"Table 'paper_refs' missing '{citing_year_col}' and no 'papers' table provided"
            )
        _require_columns(p_lf, [papers_paper_col, year_col], table_name="papers")

    # Determine source of cited item.
    need_cited_paper = False
    item_source: Literal["paper_items", "refs_explicit", "papers", "refs_item", "refs_cited"]
    if paper_items is not None:
        _require_columns(paper_items, [items_paper_col, item_col], table_name="paper_items")
        _require_columns(refs_lf, [cited_col], table_name="paper_refs")
        item_source = "paper_items"
        need_cited_paper = True
    elif cited_item_col is not None:
        _require_columns(refs_lf, [cited_item_col], table_name="paper_refs")
        item_source = "refs_explicit"
    elif p_lf is not None and item_col in p_names and cited_col in refs_names:
        item_source = "papers"
        need_cited_paper = True
    elif item_col in refs_names:
        item_source = "refs_item"
    else:
        _require_columns(refs_lf, [cited_col], table_name="paper_refs")
        item_source = "refs_cited"

    ref_select: list[pl.Expr] = [pl.col(citing_col).alias("_citing")]
    if has_ref_citing_year:
        ref_select.append(pl.col(citing_year_col).alias("_citing_year"))
    if need_cited_paper:
        ref_select.append(pl.col(cited_col).alias("_cited"))
    if item_source == "refs_explicit":
        assert cited_item_col is not None
        ref_select.append(pl.col(cited_item_col).alias("_item"))
    elif item_source == "refs_item":
        ref_select.append(pl.col(item_col).alias("_item"))
    elif item_source == "refs_cited":
        ref_select.append(pl.col(cited_col).alias("_item"))

    work = refs_lf.select(ref_select).filter(pl.col("_citing").is_not_null())

    if not has_ref_citing_year:
        assert p_lf is not None
        p_years = (
            p_lf.select(
                pl.col(papers_paper_col).alias("_ypid"), pl.col(year_col).alias("_citing_year")
            )
            .filter(pl.col("_ypid").is_not_null())
            .unique(subset=["_ypid"], keep="last")
        )
        work = work.join(
            p_years, left_on="_citing", right_on="_ypid", how="left", maintain_order="left"
        )

    if item_source == "paper_items":
        assert paper_items is not None
        pi_clean = (
            _to_lazy(paper_items)
            .select(pl.col(items_paper_col).alias("_ipid"), pl.col(item_col).alias("_item"))
            .filter(pl.col("_ipid").is_not_null() & pl.col("_item").is_not_null())
            .unique(subset=["_ipid", "_item"])
        )
        work = work.filter(pl.col("_cited").is_not_null()).join(
            pi_clean, left_on="_cited", right_on="_ipid", how="inner", maintain_order="left"
        )
    elif item_source == "papers":
        assert p_lf is not None
        p_items = (
            p_lf.select(pl.col(papers_paper_col).alias("_ipid"), pl.col(item_col).alias("_item"))
            .filter(pl.col("_ipid").is_not_null() & pl.col("_item").is_not_null())
            .unique(subset=["_ipid"], keep="last")
        )
        work = work.filter(pl.col("_cited").is_not_null()).join(
            p_items, left_on="_cited", right_on="_ipid", how="inner", maintain_order="left"
        )

    return (
        work.filter(pl.col("_item").is_not_null())
        .select("_citing", "_citing_year", "_item")
        .collect(engine="streaming")
    )


def novelty_conventionality(
    paper_refs: Frame,
    papers: Frame | None = None,
    paper_sources: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    n_samples: int = 10,
    seed: int = 42,
    ddof: int = 0,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    cited_source_col: str = "cited_source_id",
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    source_col: str = Cols.SOURCE_ID,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Uzzi et al. (2013) atypicality novelty (10th pct) and conventionality (median) z-scores.

    Accepts either:

    - Canonical tables ``(paper_refs, papers, paper_sources)`` (or ``source_id`` on ``papers``)
    - Pre-enriched ``paper_refs`` already containing ``citing_year``, ``cited_year``, and
      ``cited_source_id`` (or ``source_id``).

    Returns columns ``[paper_id, atyp_10pct_z, atyp_median_z, atyp_pairs]``.
    """
    core = _get_core()
    active_tables = [
        name for name, tbl in (("papers", papers), ("paper_sources", paper_sources)) if tbl is not None
    ]
    if active_tables:
        resolved_pcols = dict(
            zip(
                active_tables,
                resolve_table_cols(paper_col, active_tables, default=Cols.PAPER_ID),
                strict=True,
            )
        )
    else:
        (default_pcol,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        resolved_pcols = {"papers": default_pcol}
    p_paper_col = resolved_pcols.get("papers", Cols.PAPER_ID)
    ps_paper_col = resolved_pcols.get("paper_sources", p_paper_col)
    out_paper_col = resolved_pcols[active_tables[0]] if active_tables else p_paper_col

    refs_lf = _to_lazy(paper_refs)
    refs_schema = _schema_of(refs_lf)
    refs_names = set(refs_schema.names())
    _require_columns(refs_lf, [citing_col], table_name="paper_refs")

    p_lf = _to_lazy(papers) if papers is not None else None
    p_names = set(_schema_of(p_lf).names()) if p_lf is not None else set()

    has_citing_year = citing_year_col in refs_names
    has_cited_year = cited_year_col in refs_names

    if (not has_citing_year or not has_cited_year) and p_lf is None:
        missing = [
            c
            for c, present in ((citing_year_col, has_citing_year), (cited_year_col, has_cited_year))
            if not present
        ]
        raise SchemaValidationError(
            f"Table 'paper_refs' missing {missing} and no 'papers' table provided"
        )
    if (not has_citing_year or not has_cited_year) and p_lf is not None:
        _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")

    # Resolve cited journal / source column.
    src_mode: Literal["paper_sources", "refs_cited_source", "papers_source", "refs_source"]
    if paper_sources is not None:
        _require_columns(paper_sources, [ps_paper_col, source_col], table_name="paper_sources")
        src_mode = "paper_sources"
    elif cited_source_col in refs_names:
        src_mode = "refs_cited_source"
    elif p_lf is not None and source_col in p_names:
        src_mode = "papers_source"
    elif source_col in refs_names:
        src_mode = "refs_source"
    else:
        raise SchemaValidationError(
            f"Could not resolve cited venue column: provide 'paper_sources', include "
            f"'{source_col}' in 'papers', or include '{cited_source_col}'/'{source_col}' in 'paper_refs'"
        )

    need_cited_id = (not has_cited_year) or src_mode in ("paper_sources", "papers_source")
    if need_cited_id:
        _require_columns(refs_lf, [cited_col], table_name="paper_refs")

    select_exprs: list[pl.Expr] = [pl.col(citing_col).alias("_citing")]
    if need_cited_id:
        select_exprs.append(pl.col(cited_col).alias("_cited"))
    if has_citing_year:
        select_exprs.append(pl.col(citing_year_col).alias("_citing_year"))
    if has_cited_year:
        select_exprs.append(pl.col(cited_year_col).alias("_cited_year"))
    if src_mode == "refs_cited_source":
        select_exprs.append(pl.col(cited_source_col).alias("_cited_src"))
    elif src_mode == "refs_source":
        select_exprs.append(pl.col(source_col).alias("_cited_src"))

    work = refs_lf.select(select_exprs).filter(pl.col("_citing").is_not_null())

    if not has_citing_year or not has_cited_year:
        assert p_lf is not None
        p_years = (
            p_lf.select(pl.col(p_paper_col).alias("_ypid"), pl.col(year_col).alias("_yr"))
            .filter(pl.col("_ypid").is_not_null())
            .unique(subset=["_ypid"], keep="last")
        )
        if not has_citing_year:
            work = work.join(
                p_years.rename({"_yr": "_citing_year"}),
                left_on="_citing",
                right_on="_ypid",
                how="left",
                maintain_order="left",
            )
        if not has_cited_year:
            work = work.filter(pl.col("_cited").is_not_null()).join(
                p_years.rename({"_yr": "_cited_year"}),
                left_on="_cited",
                right_on="_ypid",
                how="left",
                maintain_order="left",
            )

    if src_mode == "paper_sources":
        assert paper_sources is not None
        ps_clean = (
            _to_lazy(paper_sources)
            .select(pl.col(ps_paper_col).alias("_spid"), pl.col(source_col).alias("_cited_src"))
            .filter(pl.col("_spid").is_not_null() & pl.col("_cited_src").is_not_null())
            .unique(subset=["_spid"], keep="first")
        )
        work = work.filter(pl.col("_cited").is_not_null()).join(
            ps_clean, left_on="_cited", right_on="_spid", how="inner", maintain_order="left"
        )
    elif src_mode == "papers_source":
        assert p_lf is not None
        p_src = (
            p_lf.select(pl.col(p_paper_col).alias("_spid"), pl.col(source_col).alias("_cited_src"))
            .filter(pl.col("_spid").is_not_null() & pl.col("_cited_src").is_not_null())
            .unique(subset=["_spid"], keep="last")
        )
        work = work.filter(pl.col("_cited").is_not_null()).join(
            p_src, left_on="_cited", right_on="_spid", how="inner", maintain_order="left"
        )

    df = (
        work.filter(pl.col("_cited_src").is_not_null())
        .select("_citing", "_citing_year", "_cited_src", "_cited_year")
        .collect(engine="streaming")
    )

    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=df["_citing"].dtype,
            col_name=out_paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )

    tbl = core.novelty_conventionality(
        df["_citing"],
        df["_citing_year"],
        df["_cited_src"],
        df["_cited_year"],
        focus_paper_ids=focus_series,
        n_samples=n_samples,
        seed=seed,
        ddof=ddof,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": out_paper_col}),
        output,
        inputs=(paper_refs, papers, paper_sources, focus_paper_ids),
    )


def analytical_commonness(
    paper_refs: Frame,
    papers: Frame | None = None,
    paper_items: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    baseline: CommonnessBaseline = "endpoint",
    include_self_pairs: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_item_col: str | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_col: str = Cols.SOURCE_ID,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Lee, Walsh & Wang (2015) analytical PMI commonness and novelty.

    Cited items can be provided via ``paper_items`` (e.g., ``paper_sources`` or
    ``paper_fields`` with matching ``item_col``), a column on ``papers``, a pre-joined
    column on ``paper_refs``, or directly as ``cited_col``.

    Returns columns ``[paper_id, commonness_p10, commonness_median, commonness_min,
    novelty_p10, novelty_median, valid_pairs]``.
    """
    core = _get_core()
    active_tables = [
        name for name, tbl in (("papers", papers), ("paper_items", paper_items)) if tbl is not None
    ]
    if active_tables:
        resolved_pcols = dict(
            zip(
                active_tables,
                resolve_table_cols(paper_col, active_tables, default=Cols.PAPER_ID),
                strict=True,
            )
        )
    else:
        (default_pcol,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        resolved_pcols = {"papers": default_pcol}
    p_paper_col = resolved_pcols.get("papers", Cols.PAPER_ID)
    pi_paper_col = resolved_pcols.get("paper_items", p_paper_col)
    out_paper_col = resolved_pcols[active_tables[0]] if active_tables else p_paper_col

    df = _prepare_novelty_item_edges(
        paper_refs,
        papers,
        paper_items,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        cited_item_col=cited_item_col,
        papers_paper_col=p_paper_col,
        items_paper_col=pi_paper_col,
        year_col=year_col,
        item_col=item_col,
    )
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=df["_citing"].dtype,
            col_name=out_paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )
    tbl = core.analytical_commonness(
        df["_citing"],
        df["_citing_year"],
        df["_item"],
        focus_paper_ids=focus_series,
        baseline=baseline,
        include_self_pairs=include_self_pairs,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": out_paper_col}),
        output,
        inputs=(paper_refs, papers, paper_items, focus_paper_ids),
    )


def recombination_novelty(
    paper_refs: Frame,
    papers: Frame | None = None,
    paper_items: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    cos_window: int | None = 3,
    require_known_items: bool = True,
    min_prior_years: int = 1,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_item_col: str | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_col: str = Cols.SOURCE_ID,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Wang et al. (2017) & Lin et al. (2022) first-time recombination novelty.

    Returns columns ``[paper_id, wang_novelty, new_combination_share,
    mean_new_combination_distance, max_new_combination_distance,
    new_combination_count, total_combination_count]``.
    """
    core = _get_core()
    active_tables = [
        name for name, tbl in (("papers", papers), ("paper_items", paper_items)) if tbl is not None
    ]
    if active_tables:
        resolved_pcols = dict(
            zip(
                active_tables,
                resolve_table_cols(paper_col, active_tables, default=Cols.PAPER_ID),
                strict=True,
            )
        )
    else:
        (default_pcol,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        resolved_pcols = {"papers": default_pcol}
    p_paper_col = resolved_pcols.get("papers", Cols.PAPER_ID)
    pi_paper_col = resolved_pcols.get("paper_items", p_paper_col)
    out_paper_col = resolved_pcols[active_tables[0]] if active_tables else p_paper_col

    df = _prepare_novelty_item_edges(
        paper_refs,
        papers,
        paper_items,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
        cited_item_col=cited_item_col,
        papers_paper_col=p_paper_col,
        items_paper_col=pi_paper_col,
        year_col=year_col,
        item_col=item_col,
    )
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=df["_citing"].dtype,
            col_name=out_paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )
    tbl = core.recombination_novelty(
        df["_citing"],
        df["_citing_year"],
        df["_item"],
        focus_paper_ids=focus_series,
        cos_window=cos_window,
        require_known_items=require_known_items,
        min_prior_years=min_prior_years,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": out_paper_col}),
        output,
        inputs=(paper_refs, papers, paper_items, focus_paper_ids),
    )


__all__ = [
    "CommonnessBaseline",
    "analytical_commonness",
    "novelty_conventionality",
    "recombination_novelty",
]
