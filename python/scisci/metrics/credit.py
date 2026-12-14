"""Rust-backed scientific credit allocation metrics.

Covers:

- Shen & Barabasi (2014 *PNAS*) collective ``credit_share`` and ``credit_share_temporal``
- Radicchi et al. (2009 *Phys. Rev. E*) factored 3-SpMV ``diffusion_of_scientific_credit``
"""

from __future__ import annotations

from typing import Literal, overload

import polars as pl

from scisci._bridge import (
    ConvergenceMeta,
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _to_df,
    finalize_output,
)
from scisci.schema import Cols


def credit_share(
    paper_refs: Frame,
    paper_authors: Frame,
    focus_paper_ids: IdInput,
    *,
    normed: bool = True,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static Shen & Barabasi (2014) collective credit share for focus papers.

    Returns columns ``[paper_id, author_id, credit_share]``.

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
    pa_df = _collect_columns(
        paper_authors,
        [paper_col, author_col],
        non_null=[paper_col, author_col],
        table_name="paper_authors",
    )
    id_dtype = pa_df[paper_col].dtype if pa_df.height > 0 else refs_df[citing_col].dtype
    focus_series = _extract_id_series(
        focus_paper_ids,
        id_dtype=id_dtype,
        col_name=paper_col,
        param_name="focus_paper_ids",
    )
    tbl = core.credit_share(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[paper_col],
        pa_df[author_col],
        focus_series,
        normed=normed,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col, "author_id": author_col}), output)


def credit_share_temporal(
    paper_refs: Frame,
    paper_authors: Frame,
    papers: Frame,
    focus_paper_ids: IdInput,
    *,
    normed: bool = True,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute temporal cumulative Shen & Barabasi (2014) collective credit share.

    Returns columns ``[paper_id, author_id, year, credit_share]``.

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
    pa_df = _collect_columns(
        paper_authors,
        [paper_col, author_col],
        non_null=[paper_col, author_col],
        table_name="paper_authors",
    )
    p_df = _collect_columns(
        papers,
        [paper_col, year_col],
        non_null=[paper_col],
        table_name="papers",
    )
    focus_series = _extract_id_series(
        focus_paper_ids,
        id_dtype=p_df[paper_col].dtype,
        col_name=paper_col,
        param_name="focus_paper_ids",
    )
    tbl = core.credit_share_temporal(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[paper_col],
        pa_df[author_col],
        p_df[paper_col],
        p_df[year_col],
        focus_series,
        normed=normed,
    )
    return _to_df(
        tbl,
        {"paper_id": paper_col, "author_id": author_col, "year": year_col},
    )


@overload
def diffusion_of_scientific_credit(
    paper_refs: Frame,
    paper_authors: Frame,
    *,
    papers: Frame | None = None,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: Literal[False] = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def diffusion_of_scientific_credit(
    paper_refs: Frame,
    paper_authors: Frame,
    *,
    papers: Frame | None = None,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: Literal[True],
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ConvergenceMeta]: ...


def diffusion_of_scientific_credit(
    paper_refs: Frame,
    paper_authors: Frame,
    *,
    papers: Frame | None = None,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ConvergenceMeta]:
    """Compute Radicchi et al. (2009) diffusion of scientific credit via factored 3-SpMV.

    When ``papers`` is provided, overrides inferred team sizes with ``papers[team_size_col]``.
    Returns a Polars ``DataFrame`` with columns ``[author_id, credit]`` (or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``).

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
    pa_df = _collect_columns(
        paper_authors,
        [paper_col, author_col],
        non_null=[paper_col, author_col],
        table_name="paper_authors",
    )

    ts_pids: pl.Series | None = None
    ts_vals: pl.Series | None = None
    if papers is not None:
        ts_df = _collect_columns(
            papers,
            [paper_col, team_size_col],
            non_null=[paper_col, team_size_col],
            table_name="papers",
        )
        ts_pids = ts_df[paper_col]
        ts_vals = ts_df[team_size_col]

    tbl, meta = core.diffusion_of_scientific_credit(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[paper_col],
        pa_df[author_col],
        team_size_paper_ids=ts_pids,
        team_sizes=ts_vals,
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        exclude_self_citations=exclude_self_citations,
    )
    df = _to_df(tbl, {"author_id": author_col})
    if return_meta:
        return df, meta
    return df


__all__ = [
    "credit_share",
    "credit_share_temporal",
    "diffusion_of_scientific_credit",
]
