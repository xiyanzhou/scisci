"""Rust-backed publication-level scientometric metrics with zero-copy Arrow dispatch.

Covers:

- Extended disruption index family ($CD$, $CD_t$, Bornmann $DI_l$, $DI_{\\text{nok}}$, $m$-index)
- Multi-dimensional citation impact (Bu, Waltman & Huang 2021)
- Sleeping Beauty coefficient & awakening time (Ke et al. 2015)
- WSB long-term citation impact model (Wang, Song & Barabasi 2013)
- Network-normalized citation index $C_{\\text{norm}}^T$ (Ke, Gates & Barabasi 2023)
- Field citation share, strength, distance, and Rao-Stirling interdisciplinarity
- NIH iCite Field Citation Rate (FCR), Article Citation Rate (ACR), and RCR (Hutchins et al. 2016)
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from scisci._bridge import (
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _require_columns,
    _resolve_column,
    _schema_of,
    _to_df,
    _to_lazy,
    finalize_output,
)
from scisci.schema import Cols

CitationDirection = Literal["references", "citations"]
FieldNormMode = Literal["none", "row", "col"]
FieldDistanceMetric = Literal["cosine", "euclidean", "l1", "l2"]
FcrWeighting = Literal["unique", "frequency"]
RcrRegression = Literal["binned_median_ols", "ols", "quantile_median"]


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

    refs_schema = _schema_of(paper_refs)
    if citing_year_col in refs_schema:
        cites_df = _collect_columns(
            paper_refs,
            [cited_col, citing_year_col],
            non_null=[cited_col],
            table_name="paper_refs",
        ).rename({citing_year_col: "_citing_year"})
        return p_df, cites_df

    _require_columns(paper_refs, [citing_col, cited_col], table_name="paper_refs")
    p_years = (
        p_df.lazy()
        .select(pl.col(paper_col).alias("_ypid"), pl.col(year_col).alias("_citing_year"))
        .unique(subset=["_ypid"], keep="last")
    )
    cites_df = (
        _to_lazy(paper_refs)
        .select(pl.col(citing_col), pl.col(cited_col))
        .filter(pl.col(citing_col).is_not_null() & pl.col(cited_col).is_not_null())
        .join(p_years, left_on=citing_col, right_on="_ypid", how="left", maintain_order="left")
        .select(pl.col(cited_col), pl.col("_citing_year"))
        .collect(engine="streaming")
    )
    return p_df, cites_df


def disruption_index(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    zero_if_uncited: bool = False,
    threshold_l: int = 1,
    nk_threshold: int = 1,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute disruption index variants ($CD$, $CD_t$, Bornmann $DI_l$, $DI_{\\text{nok}}$, $m$-index).

    Accepts eager ``DataFrame`` or lazy ``LazyFrame`` inputs, collecting only the needed
    columns with ``engine="streaming"`` before zero-copy Arrow dispatch to Rust.

    Returns columns ``[paper_id, disruption, di_nok, d_disrupt, d_consolidate, m_index,
    ni, nj, nk]``.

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
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    needs_year = cite_window is not None or ref_window is not None
    p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        paper_cols = [paper_col, year_col] if needs_year else [paper_col]
        p_df = _collect_columns(
            papers,
            paper_cols,
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
        p_yrs = p_df[year_col] if needs_year else None

    id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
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
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def disruption_nok(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    threshold_l: int = 1,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Fast standalone computation of no-$n_k$ disruption index ($DI_{\\text{nok}}$).

    Returns columns ``[paper_id, di_nok, ni, nj]``.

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
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    needs_year = cite_window is not None or ref_window is not None
    p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        paper_cols = [paper_col, year_col] if needs_year else [paper_col]
        p_df = _collect_columns(
            papers,
            paper_cols,
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
        p_yrs = p_df[year_col] if needs_year else None

    id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )

    tbl = core.disruption_nok(
        refs_df[citing_col],
        refs_df[cited_col],
        paper_ids=p_ids,
        pub_years=p_yrs,
        focus_paper_ids=focus_series,
        cite_window=cite_window,
        ref_window=ref_window,
        threshold_l=threshold_l,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def multidimensional_impact(
    paper_refs: Frame,
    papers: Frame | None = None,
    *,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Bu, Waltman & Huang (2021) multi-dimensional citation depth, breadth, and dependence.

    Returns columns ``[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0,
    citation_breadth, citing_components, normalized_citing_components, tr_cited,
    mean_shared_refs, citation_dependence, citation_independence]``.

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
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    needs_year = cite_window is not None or ref_window is not None
    p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        paper_cols = [paper_col, year_col] if needs_year else [paper_col]
        p_df = _collect_columns(
            papers,
            paper_cols,
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
        p_yrs = p_df[year_col] if needs_year else None

    id_dtype = p_ids.dtype if p_ids is not None else refs_df[citing_col].dtype
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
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
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def sleeping_beauty(
    papers: Frame,
    paper_refs: Frame,
    *,
    null_if_uncited: bool = True,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Ke et al. (2015) Sleeping Beauty coefficient ($B$) and awakening time/year.

    If ``citing_year_col`` is present in ``paper_refs``, it is used directly; otherwise
    citing years are joined lazily from ``papers``.

    Returns columns ``[paper_id, beauty_coefficient, awakening_time, awakening_year]``.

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
    p_df, cites_df = _collect_cited_with_citing_years(
        papers,
        paper_refs,
        paper_col=paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
    )
    tbl = core.sleeping_beauty(
        p_df[paper_col],
        p_df[year_col],
        cites_df[cited_col],
        cites_df["_citing_year"],
        null_if_uncited=null_if_uncited,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def longterm_impact(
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
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Fit Wang, Song & Barabasi (2013) WSB long-term citation impact parameters.

    Returns columns ``[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]``.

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
    p_df, cites_df = _collect_cited_with_citing_years(
        papers,
        paper_refs,
        paper_col=paper_col,
        year_col=year_col,
        citing_col=citing_col,
        cited_col=cited_col,
        citing_year_col=citing_year_col,
    )
    tbl = core.longterm_impact(
        p_df[paper_col],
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
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def netnormcite_index(
    paper_refs: Frame,
    papers: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    horizon_years: int = 5,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Ke, Gates & Barabasi (2023) network-normalized citation index $C_{\\text{norm}}^T$.

    Returns columns ``[paper_id, year, cnorm]``.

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
            focus_paper_ids,
            id_dtype=p_df[paper_col].dtype,
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )

    tbl = core.netnormcite_index(
        refs_df[citing_col],
        refs_df[cited_col],
        p_df[paper_col],
        p_df[year_col],
        focus_paper_ids=focus_series,
        horizon_years=horizon_years,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col, "year": year_col}), output)


def field_citation_share(
    paper_fields: Frame,
    paper_refs: Frame,
    *,
    papers: Frame | None = None,
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode = "row",
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static or temporal field-to-field citation shares.

    Returns columns ``[source_field_id, target_field_id, share]`` (static) or
    ``[year, source_field_id, target_field_id, share]`` when ``papers`` is provided.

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
    pf_df = _collect_columns(
        paper_fields,
        [paper_col, field_col],
        non_null=[paper_col, field_col],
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
            [paper_col, year_col],
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
        p_yrs = p_df[year_col]

    tbl = core.field_citation_share(
        pf_df[paper_col],
        pf_df[field_col],
        refs_df[citing_col],
        refs_df[cited_col],
        direction=direction,
        fractional_fields=fractional_fields,
        norm_mode=norm_mode,
        paper_ids=p_ids,
        pub_years=p_yrs,
    )
    return finalize_output(_to_df(tbl, {"year": year_col}), output)


def field_citation_strength(
    paper_fields: Frame,
    paper_refs: Frame,
    papers: Frame,
    *,
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    baseline_year: int | None = None,
    norm_mode: FieldNormMode | None = None,
    temporal: bool = False,
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static or temporal field-to-field citation strengths.

    Returns columns ``[source_field_id, target_field_id, strength]`` (static) or
    ``[year, source_field_id, target_field_id, strength]`` (temporal).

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
    pf_df = _collect_columns(
        paper_fields,
        [paper_col, field_col],
        non_null=[paper_col, field_col],
        table_name="paper_fields",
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
    tbl = core.field_citation_strength(
        pf_df[paper_col],
        pf_df[field_col],
        refs_df[citing_col],
        refs_df[cited_col],
        p_df[paper_col],
        p_df[year_col],
        direction=direction,
        fractional_fields=fractional_fields,
        baseline_year=baseline_year,
        norm_mode=norm_mode,
        temporal=temporal,
    )
    return finalize_output(_to_df(tbl, {"year": year_col}), output)


def field_citation_distance(
    paper_fields: Frame,
    paper_refs: Frame,
    *,
    papers: Frame | None = None,
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode = "none",
    metric: FieldDistanceMetric = "cosine",
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static or temporal upper-triangular pairwise field citation distances.

    Returns columns ``[i_field_id, j_field_id, distance]`` (static) or
    ``[year, i_field_id, j_field_id, distance]`` when ``papers`` is provided.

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
    pf_df = _collect_columns(
        paper_fields,
        [paper_col, field_col],
        non_null=[paper_col, field_col],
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
            [paper_col, year_col],
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
        p_yrs = p_df[year_col]

    tbl = core.field_citation_distance(
        pf_df[paper_col],
        pf_df[field_col],
        refs_df[citing_col],
        refs_df[cited_col],
        direction=direction,
        fractional_fields=fractional_fields,
        norm_mode=norm_mode,
        metric=metric,
        paper_ids=p_ids,
        pub_years=p_yrs,
    )
    return finalize_output(_to_df(tbl, {"year": year_col}), output)


def rao_stirling_interdisciplinarity(
    paper_fields: Frame,
    paper_refs: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    direction: CitationDirection = "references",
    fractional_fields: bool = True,
    norm_mode: FieldNormMode = "none",
    metric: FieldDistanceMetric = "cosine",
    papers: Frame | None = None,
    temporal: bool = False,
    field_distances: Frame | None = None,
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    year_col: str = Cols.YEAR,
    dist_i_col: str = "i_field_id",
    dist_j_col: str = "j_field_id",
    dist_col: str = "distance",
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static or temporal Rao-Stirling interdisciplinarity (Stirling 2007; Gates 2019).

    Supports both reference-side (``direction="references"``) and citing-side Broad Impact
    (``direction="citations"``) evaluation, as well as precomputed ``field_distances``
    (e.g., from :func:`field_citation_distance`).

    Returns columns ``[paper_id, rao_stirling]``.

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
    pf_df = _collect_columns(
        paper_fields,
        [paper_col, field_col],
        non_null=[paper_col, field_col],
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
        paper_cols = [paper_col, year_col] if needs_year else [paper_col]
        p_df = _collect_columns(
            papers,
            paper_cols,
            non_null=[paper_col],
            table_name="papers",
        )
        p_ids = p_df[paper_col]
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
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )

    tbl = core.rao_stirling_interdisciplinarity(
        pf_df[paper_col],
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
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def field_citation_rate(
    paper_refs: Frame,
    paper_jcr: Frame,
    *,
    papers: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    weighting: FcrWeighting = "unique",
    max_citing_year: int | None = None,
    fallback_own_jcr: bool = False,
    include_focal_paper: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    jcr_col: str = "jcr",
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Hutchins et al. (2016) 2-hop co-citation Field Citation Rate (FCR).

    ``paper_jcr`` maps each paper to its 2-year Journal Citation Rate (default column
    ``"jcr"``, falling back automatically to ``"jcr2"`` or ``"impact_factor"``).

    Returns columns ``[paper_id, fcr, citing_count, cocited_count, cocitation_incidences]``.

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
    jcr_cols = [paper_col, resolved_jcr]
    use_jcr_years = papers is None and year_col in jcr_schema and max_citing_year is not None
    if use_jcr_years:
        jcr_cols.append(year_col)

    jcr_df = _collect_columns(
        paper_jcr,
        jcr_cols,
        non_null=[paper_col],
        table_name="paper_jcr",
    )

    year_p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if papers is not None:
        p_df = _collect_columns(
            papers,
            [paper_col, year_col],
            non_null=[paper_col],
            table_name="papers",
        )
        year_p_ids = p_df[paper_col]
        p_yrs = p_df[year_col]
    elif use_jcr_years:
        year_p_ids = jcr_df[paper_col]
        p_yrs = jcr_df[year_col]

    id_dtype = jcr_df[paper_col].dtype
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=id_dtype,
            col_name=paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )

    tbl = core.field_citation_rate(
        refs_df[citing_col],
        refs_df[cited_col],
        jcr_df[paper_col],
        jcr_df[resolved_jcr],
        year_paper_ids=year_p_ids,
        pub_years=p_yrs,
        focus_paper_ids=focus_series,
        weighting=weighting,
        max_citing_year=max_citing_year,
        fallback_own_jcr=fallback_own_jcr,
        include_focal_paper=include_focal_paper,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def article_citation_rate(
    papers: Frame,
    *,
    eval_year: int,
    min_age_years: int = 1,
    paper_col: str = Cols.PAPER_ID,
    citation_col: str = "citation_count",
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute annualized Article Citation Rate ``ACR(p) = C(p) / (eval_year - year_p)``.

    Returns columns ``[paper_id, acr]``.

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
    p_schema = _schema_of(papers)
    resolved_cit = _resolve_column(
        p_schema,
        citation_col,
        default_col="citation_count",
        fallbacks=(Cols.CITED_BY_COUNT,),
        table_name="papers",
    )
    p_df = _collect_columns(
        papers,
        [paper_col, resolved_cit, year_col],
        non_null=[paper_col],
        table_name="papers",
    )
    tbl = core.article_citation_rate(
        p_df[paper_col],
        p_df[resolved_cit],
        p_df[year_col],
        eval_year=eval_year,
        min_age_years=min_age_years,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def relative_citation_ratio(
    papers: Frame,
    *,
    fcr: Frame | None = None,
    acr: Frame | None = None,
    benchmark_paper_ids: IdInput | None = None,
    benchmark_col: str | None = None,
    regression: RcrRegression = "binned_median_ols",
    num_bins: int = 20,
    calibrate_median: bool = True,
    paper_col: str = Cols.PAPER_ID,
    acr_col: str = "acr",
    fcr_col: str = "fcr",
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Hutchins et al. (2016) calibrated ECR and Relative Citation Ratio (RCR) in Rust.

    Reads ``acr`` and ``fcr`` either directly from ``papers`` or by lazily left-joining
    separate ``acr`` / ``fcr`` frames on ``paper_col``.

    Returns columns ``[paper_id, ecr, rcr]``.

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
    if benchmark_paper_ids is not None and benchmark_col is not None:
        raise ValueError("Specify at most one of 'benchmark_paper_ids' or 'benchmark_col'")

    core = _get_core()
    p_lf = _to_lazy(papers)
    p_schema = _require_columns(p_lf, [paper_col, year_col], table_name="papers")

    base_cols: list[str] = [paper_col, year_col]
    if acr is None:
        _require_columns(p_lf, [acr_col], table_name="papers")
        base_cols.append(acr_col)
    if fcr is None:
        _require_columns(p_lf, [fcr_col], table_name="papers")
        base_cols.append(fcr_col)
    if benchmark_col is not None:
        _require_columns(p_lf, [benchmark_col], table_name="papers")
        base_cols.append(benchmark_col)

    work = p_lf.select(list(dict.fromkeys(base_cols))).filter(pl.col(paper_col).is_not_null())

    if acr is not None:
        acr_lf = _to_lazy(acr)
        _require_columns(acr_lf, [paper_col, acr_col], table_name="acr")
        acr_clean = (
            acr_lf.select(pl.col(paper_col), pl.col(acr_col).alias("_acr_j"))
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col], keep="last")
        )
        work = work.join(acr_clean, on=paper_col, how="left", maintain_order="left")
        acr_name = "_acr_j"
    else:
        acr_name = acr_col

    if fcr is not None:
        fcr_lf = _to_lazy(fcr)
        _require_columns(fcr_lf, [paper_col, fcr_col], table_name="fcr")
        fcr_clean = (
            fcr_lf.select(pl.col(paper_col), pl.col(fcr_col).alias("_fcr_j"))
            .filter(pl.col(paper_col).is_not_null())
            .unique(subset=[paper_col], keep="last")
        )
        work = work.join(fcr_clean, on=paper_col, how="left", maintain_order="left")
        fcr_name = "_fcr_j"
    else:
        fcr_name = fcr_col

    df = work.collect(engine="streaming")

    mask_series: pl.Series | None = None
    if benchmark_col is not None:
        mask_series = df[benchmark_col].cast(pl.Boolean).fill_null(False)
    elif benchmark_paper_ids is not None:
        bench_ids = _extract_id_series(
            benchmark_paper_ids,
            id_dtype=p_schema[paper_col],
            col_name=paper_col,
            param_name="benchmark_paper_ids",
        )
        mask_series = df[paper_col].is_in(bench_ids.implode()).fill_null(False)

    tbl = core.relative_citation_ratio(
        df[paper_col],
        df[acr_name],
        df[fcr_name],
        df[year_col],
        benchmark_mask=mask_series,
        regression=regression,
        num_bins=num_bins,
        calibrate_median=calibrate_median,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


__all__ = [
    "CitationDirection",
    "FcrWeighting",
    "FieldDistanceMetric",
    "FieldNormMode",
    "RcrRegression",
    "article_citation_rate",
    "disruption_index",
    "disruption_nok",
    "field_citation_distance",
    "field_citation_rate",
    "field_citation_share",
    "field_citation_strength",
    "longterm_impact",
    "multidimensional_impact",
    "netnormcite_index",
    "rao_stirling_interdisciplinarity",
    "relative_citation_ratio",
    "sleeping_beauty",
]
