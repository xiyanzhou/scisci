"""Novelty, interdisciplinarity, field citation flows, and reference distance functions.

Table arguments accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pyarrow.Table``, or
``pandas.DataFrame`` with explicit ``*_col`` column names (including ``ColSpec``
tuples or dicts when tables use different paper ID column names). Pass ``output=``
to write results directly to disk.
"""

from __future__ import annotations

import math
from typing import Literal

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
    _require_columns,
    _schema_of,
    _to_df,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
)
from scisci._polars import _focus_ids_lazy, _preserve_frame_type
from scisci.schema import Cols, SchemaValidationError

NoveltyMethod = Literal["uzzi", "commonness", "recombination", "embedding"]
InterdisciplinarityMethod = Literal["rao_stirling", "diversity"]
FieldFlowMode = Literal["share", "strength", "distance"]
CommonnessBaseline = Literal["endpoint", "paper_marginal"]
CitationDirection = Literal["references", "citations"]
CrossFieldMode = Literal["fractional", "disjoint"]
FieldNormMode = Literal["none", "row", "col"]
FieldDistanceMetric = Literal["cosine", "euclidean", "l1", "l2"]

_VALID_NOVELTY_METHODS: frozenset[str] = frozenset(
    {"uzzi", "commonness", "recombination", "embedding"}
)
_VALID_INTERDISCIPLINARITY_METHODS: frozenset[str] = frozenset({"rao_stirling", "diversity"})
_VALID_FIELD_FLOW_MODES: frozenset[str] = frozenset({"share", "strength", "distance"})
_VALID_DIRECTIONS: frozenset[str] = frozenset({"references", "citations"})
_VALID_CROSS_FIELD_MODES: frozenset[str] = frozenset({"fractional", "disjoint"})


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

    has_ref_citing_year = citing_year_col in refs_names
    p_lf = _to_lazy(papers) if papers is not None else None
    p_names = set(_schema_of(p_lf).names()) if p_lf is not None else set()

    if not has_ref_citing_year:
        if p_lf is None:
            raise SchemaValidationError(
                f"Table 'paper_refs' missing '{citing_year_col}' and no 'papers' table provided"
            )
        _require_columns(p_lf, [papers_paper_col, year_col], table_name="papers")

    need_cited_paper = False
    pi_lf: pl.LazyFrame | None = None
    item_source: Literal["paper_items", "refs_explicit", "papers", "refs_item", "refs_cited"]
    if paper_items is not None:
        pi_lf = _to_lazy(paper_items)
        _require_columns(pi_lf, [items_paper_col, item_col], table_name="paper_items")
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
        assert pi_lf is not None
        pi_clean = (
            pi_lf.select(pl.col(items_paper_col).alias("_ipid"), pl.col(item_col).alias("_item"))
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


def novelty(
    paper_refs: Frame,
    papers: Frame | None = None,
    paper_items: Frame | None = None,
    *,
    method: NoveltyMethod = "uzzi",
    paper_embeddings: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    n_samples: int = 10,
    seed: int = 42,
    ddof: int | None = None,
    baseline: CommonnessBaseline = "endpoint",
    include_self_pairs: bool = False,
    cos_window: int | None = 3,
    require_known_items: bool = True,
    min_prior_years: int = 1,
    mean_only: bool = False,
    max_refs: int | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    cited_source_col: str = "cited_source_id",
    cited_item_col: str | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    item_col: str = Cols.SOURCE_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute paper-level combinatorial or embedding novelty.

    - ``method="uzzi"``: stratified null-ensemble atypicality and conventionality z-scores.
    - ``method="commonness"``: analytical PMI commonness and novelty.
    - ``method="recombination"``: first-time pair recombination novelty and distance.
    - ``method="embedding"``: pairwise cosine distance among cited reference embeddings
      (requires ``paper_embeddings``).
    """
    if method not in _VALID_NOVELTY_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_NOVELTY_METHODS)}, got {method!r}"
        )

    core = _get_core()

    if method == "embedding":
        if paper_embeddings is None:
            raise ValueError("paper_embeddings is required when method='embedding'")
        (emb_paper_col,) = resolve_table_cols(
            paper_col, ("paper_embeddings",), default=Cols.PAPER_ID
        )
        refs_df = _collect_columns(
            paper_refs,
            [citing_col, cited_col],
            non_null=[citing_col, cited_col],
            table_name="paper_refs",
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
        id_dtype = emb_df[emb_paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
        focus_series = (
            _extract_id_series(
                focus_paper_ids,
                id_dtype=id_dtype,
                col_name=emb_paper_col,
                param_name="focus_paper_ids",
            )
            if focus_paper_ids is not None
            else None
        )
        tbl = core.embedding_novelty(
            refs_df[citing_col],
            refs_df[cited_col],
            emb_df[emb_paper_col],
            emb_df[embedding_col],
            focus_paper_ids=focus_series,
            mean_only=mean_only,
            max_refs=max_refs,
            seed=seed,
            ddof=1 if ddof is None else ddof,
        )
        return finalize_output(
            _to_df(tbl, {"paper_id": emb_paper_col}),
            output,
            inputs=(paper_refs, paper_embeddings, focus_paper_ids),
        )

    if method == "uzzi":
        active_tables = [
            name
            for name, tbl_in in (("papers", papers), ("paper_sources", paper_items))
            if tbl_in is not None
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
                for c, present in (
                    (citing_year_col, has_citing_year),
                    (cited_year_col, has_cited_year),
                )
                if not present
            ]
            raise SchemaValidationError(
                f"Table 'paper_refs' missing {missing} and no 'papers' table provided"
            )
        if (not has_citing_year or not has_cited_year) and p_lf is not None:
            _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")

        ps_lf: pl.LazyFrame | None = None
        src_mode: Literal["paper_sources", "refs_cited_source", "papers_source", "refs_source"]
        if paper_items is not None:
            ps_lf = _to_lazy(paper_items)
            _require_columns(ps_lf, [ps_paper_col, item_col], table_name="paper_sources")
            src_mode = "paper_sources"
        elif cited_source_col in refs_names:
            src_mode = "refs_cited_source"
        elif p_lf is not None and item_col in p_names:
            src_mode = "papers_source"
        elif item_col in refs_names:
            src_mode = "refs_source"
        else:
            raise SchemaValidationError(
                f"Could not resolve cited venue column: provide 'paper_items', include "
                f"'{item_col}' in 'papers', or include '{cited_source_col}'/'{item_col}' in 'paper_refs'"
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
            select_exprs.append(pl.col(item_col).alias("_cited_src"))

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
            assert ps_lf is not None
            ps_clean = (
                ps_lf.select(pl.col(ps_paper_col).alias("_spid"), pl.col(item_col).alias("_cited_src"))
                .filter(pl.col("_spid").is_not_null() & pl.col("_cited_src").is_not_null())
                .unique(subset=["_spid"], keep="first")
            )
            work = work.filter(pl.col("_cited").is_not_null()).join(
                ps_clean, left_on="_cited", right_on="_spid", how="inner", maintain_order="left"
            )
        elif src_mode == "papers_source":
            assert p_lf is not None
            p_src = (
                p_lf.select(pl.col(p_paper_col).alias("_spid"), pl.col(item_col).alias("_cited_src"))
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
            ddof=0 if ddof is None else ddof,
        )
        return finalize_output(
            _to_df(tbl, {"paper_id": out_paper_col}),
            output,
            inputs=(paper_refs, papers, paper_items, focus_paper_ids),
        )

    # method in ("commonness", "recombination")
    active_tables = [
        name
        for name, tbl_in in (("papers", papers), ("paper_items", paper_items))
        if tbl_in is not None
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
    if method == "commonness":
        tbl = core.analytical_commonness(
            df["_citing"],
            df["_citing_year"],
            df["_item"],
            focus_paper_ids=focus_series,
            baseline=baseline,
            include_self_pairs=include_self_pairs,
        )
    else:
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


def interdisciplinarity(
    paper_fields: Frame,
    paper_refs: Frame,
    *,
    method: InterdisciplinarityMethod = "rao_stirling",
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode = "none",
    metric: FieldDistanceMetric = "cosine",
    log_base: float = math.e,
    finite_correction: bool = False,
    normalized_shannon: bool = False,
    cross_field_mode: CrossFieldMode = "fractional",
    focus_paper_ids: IdInput | None = None,
    papers: Frame | None = None,
    temporal: bool = False,
    field_distances: Frame | None = None,
    cite_window: tuple[int, int] | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    year_col: str = Cols.YEAR,
    dist_i_col: str = "i_field_id",
    dist_j_col: str = "j_field_id",
    dist_col: str = "distance",
    output: OutputPath | None = None,
) -> Frame:
    """Compute reference-side interdisciplinarity or citing-side citation reach.

    - ``method="rao_stirling"`` computes distance-weighted Rao-Stirling interdisciplinarity.
    - ``method="diversity"`` computes Shannon, Simpson, effective fields, and
      cross-field share.
    """
    if method not in _VALID_INTERDISCIPLINARITY_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_INTERDISCIPLINARITY_METHODS)}, got {method!r}"
        )

    if papers is not None:
        pf_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_fields", "papers"), default=Cols.PAPER_ID
        )
    else:
        (pf_paper_col,) = resolve_table_cols(paper_col, ("paper_fields",), default=Cols.PAPER_ID)
        p_paper_col = pf_paper_col

    if method == "rao_stirling":
        core = _get_core()
        pf_df = _collect_columns(
            paper_fields,
            [pf_paper_col, field_col],
            non_null=[pf_paper_col, field_col],
            table_name="paper_fields",
        )
        refs_df = _collect_columns(
            paper_refs,
            [citing_col, cited_col],
            non_null=[citing_col, cited_col],
            table_name="paper_refs",
        )

        needs_year = temporal
        p_ids: pl.Series | None = None
        p_yrs: pl.Series | None = None
        if papers is not None:
            paper_cols = [p_paper_col, year_col] if needs_year else [p_paper_col]
            p_df = _collect_columns(
                papers,
                paper_cols,
                non_null=[p_paper_col],
                table_name="papers",
            )
            p_ids = p_df[p_paper_col]
            p_yrs = p_df[year_col] if needs_year else None

        dist_i: pl.Series | None = None
        dist_j: pl.Series | None = None
        dist_v: pl.Series | None = None
        if field_distances is not None:
            d_df = _collect_columns(
                field_distances,
                [dist_i_col, dist_j_col, dist_col],
                non_null=[dist_i_col, dist_j_col, dist_col],
                table_name="field_distances",
            )
            dist_i = d_df[dist_i_col]
            dist_j = d_df[dist_j_col]
            dist_v = d_df[dist_col]

        id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
        focus_series = (
            _extract_id_series(
                focus_paper_ids,
                id_dtype=id_dtype,
                col_name=pf_paper_col,
                param_name="focus_paper_ids",
            )
            if focus_paper_ids is not None
            else None
        )
        tbl = core.rao_stirling_interdisciplinarity(
            pf_df[pf_paper_col],
            pf_df[field_col],
            refs_df[citing_col],
            refs_df[cited_col],
            focus_paper_ids=focus_series,
            direction=direction,
            fractional_fields=fractional_fields,
            norm_mode=norm_mode,
            metric=metric,
            paper_ids=p_ids,
            pub_years=p_yrs,
            temporal=temporal,
            dist_i_field_ids=dist_i,
            dist_j_field_ids=dist_j,
            dist_values=dist_v,
        )
        return finalize_output(
            _to_df(tbl, {"paper_id": pf_paper_col}),
            output,
            inputs=(paper_fields, paper_refs, papers, field_distances, focus_paper_ids),
        )

    # method == "diversity"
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
    _require_columns(pf_lf, [pf_paper_col, field_col], table_name="paper_fields")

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
            _require_columns(papers_lf, [p_paper_col, year_col], table_name="papers")
            pub_years = (
                papers_lf.select(
                    pl.col(p_paper_col).alias("_ypid"),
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
        pf_lf.select(pl.col(pf_paper_col).alias("_pf_pid"), pl.col(field_col).alias("_fid"))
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
        pl.col("_focal").alias(pf_paper_col),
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
        focus_paper_ids,
        output=output,
    )


def field_flows(
    paper_fields: Frame,
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    mode: FieldFlowMode = "share",
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode | None = None,
    baseline_year: int | None = None,
    temporal: bool = False,
    metric: FieldDistanceMetric = "cosine",
    paper_col: ColSpec = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute field-to-field citation shares, strengths, or pairwise distances.

    - ``mode="share"``: citation share matrix between fields.
    - ``mode="strength"``: field-to-field citation strength (requires ``papers``).
    - ``mode="distance"``: upper-triangular pairwise field citation distances.
    """
    if mode not in _VALID_FIELD_FLOW_MODES:
        raise ValueError(
            f"mode must be one of {sorted(_VALID_FIELD_FLOW_MODES)}, got {mode!r}"
        )
    if mode == "strength" and papers is None:
        raise ValueError("papers is required when mode='strength'")

    core = _get_core()
    if papers is not None:
        pf_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_fields", "papers"), default=Cols.PAPER_ID
        )
    else:
        (pf_paper_col,) = resolve_table_cols(paper_col, ("paper_fields",), default=Cols.PAPER_ID)
        p_paper_col = pf_paper_col

    pf_df = _collect_columns(
        paper_fields,
        [pf_paper_col, field_col],
        non_null=[pf_paper_col, field_col],
        table_name="paper_fields",
    )
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        p_df = _collect_columns(
            papers,
            [p_paper_col, year_col],
            non_null=[p_paper_col],
            table_name="papers",
        )
        p_ids = p_df[p_paper_col]
        p_yrs = p_df[year_col]

    if mode == "share":
        tbl = core.field_citation_share(
            pf_df[pf_paper_col],
            pf_df[field_col],
            refs_df[citing_col],
            refs_df[cited_col],
            direction=direction,
            fractional_fields=fractional_fields,
            norm_mode="row" if norm_mode is None else norm_mode,
            paper_ids=p_ids,
            pub_years=p_yrs,
        )
    elif mode == "strength":
        assert p_ids is not None and p_yrs is not None
        tbl = core.field_citation_strength(
            pf_df[pf_paper_col],
            pf_df[field_col],
            refs_df[citing_col],
            refs_df[cited_col],
            p_ids,
            p_yrs,
            direction=direction,
            fractional_fields=fractional_fields,
            baseline_year=baseline_year,
            norm_mode=norm_mode,
            temporal=temporal,
        )
    else:
        tbl = core.field_citation_distance(
            pf_df[pf_paper_col],
            pf_df[field_col],
            refs_df[citing_col],
            refs_df[cited_col],
            direction=direction,
            fractional_fields=fractional_fields,
            norm_mode="none" if norm_mode is None else norm_mode,
            metric=metric,
            paper_ids=p_ids,
            pub_years=p_yrs,
        )

    return finalize_output(
        _to_df(tbl, {"year": year_col}),
        output,
        inputs=(paper_fields, paper_refs, papers),
    )


def ref_distance(
    paper_refs: Frame,
    paper_embeddings: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute focal-to-reference semantic centroid and mean pairwise cosine distance.

    Returns columns ``[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]``.
    """
    core = _get_core()
    (emb_paper_col,) = resolve_table_cols(
        paper_col, ("paper_embeddings",), default=Cols.PAPER_ID
    )
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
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
    id_dtype = emb_df[emb_paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=emb_paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )
    tbl = core.semantic_reference_distance(
        refs_df[citing_col],
        refs_df[cited_col],
        emb_df[emb_paper_col],
        emb_df[embedding_col],
        focus_paper_ids=focus_series,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": emb_paper_col}),
        output,
        inputs=(paper_refs, paper_embeddings, focus_paper_ids),
    )


__all__ = [
    "CitationDirection",
    "CommonnessBaseline",
    "CrossFieldMode",
    "FieldDistanceMetric",
    "FieldFlowMode",
    "FieldNormMode",
    "InterdisciplinarityMethod",
    "NoveltyMethod",
    "field_flows",
    "interdisciplinarity",
    "novelty",
    "ref_distance",
]
