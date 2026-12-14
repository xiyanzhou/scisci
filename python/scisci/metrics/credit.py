"""Scientific credit allocation metrics backed by ``scisci._core``.

Table arguments accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs) or Polars/PyArrow frames with explicit ``*_col`` column names.
Pass ``output=`` to write the returned ``DataFrame`` directly to disk.

Covers:

- Shen & Barabasi (2014 *PNAS*) collective ``credit_share`` and ``credit_share_temporal``
- Radicchi et al. (2009 *Phys. Rev. E*) factored 3-SpMV ``diffusion_of_scientific_credit``
"""

from __future__ import annotations

from typing import Literal, overload

import polars as pl

from scisci._bridge import (
    ColSpec,
    ConvergenceMeta,
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _to_df,
    finalize_output,
    resolve_table_cols,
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
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute static Shen & Barabasi (2014) collective credit share for focus papers.

    Returns columns ``[paper_id, author_id, credit_share]``.
    """
    core = _get_core()
    (pa_paper_col,) = resolve_table_cols(paper_col, ("paper_authors",), default=Cols.PAPER_ID)
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    pa_df = _collect_columns(
        paper_authors,
        [pa_paper_col, author_col],
        non_null=[pa_paper_col, author_col],
        table_name="paper_authors",
    )
    id_dtype = pa_df[pa_paper_col].dtype if pa_df.height > 0 else refs_df[citing_col].dtype
    focus_series = _extract_id_series(
        focus_paper_ids,
        id_dtype=id_dtype,
        col_name=pa_paper_col,
        param_name="focus_paper_ids",
    )
    tbl = core.credit_share(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[pa_paper_col],
        pa_df[author_col],
        focus_series,
        normed=normed,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": pa_paper_col, "author_id": author_col}),
        output,
        inputs=(paper_refs, paper_authors, focus_paper_ids),
    )


def credit_share_temporal(
    paper_refs: Frame,
    paper_authors: Frame,
    papers: Frame,
    focus_paper_ids: IdInput,
    *,
    normed: bool = True,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute temporal cumulative Shen & Barabasi (2014) collective credit share.

    Returns columns ``[paper_id, author_id, year, credit_share]``.
    """
    core = _get_core()
    pa_paper_col, p_paper_col = resolve_table_cols(
        paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
    )
    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    pa_df = _collect_columns(
        paper_authors,
        [pa_paper_col, author_col],
        non_null=[pa_paper_col, author_col],
        table_name="paper_authors",
    )
    p_df = _collect_columns(
        papers,
        [p_paper_col, year_col],
        non_null=[p_paper_col],
        table_name="papers",
    )
    focus_series = _extract_id_series(
        focus_paper_ids,
        id_dtype=p_df[p_paper_col].dtype,
        col_name=pa_paper_col,
        param_name="focus_paper_ids",
    )
    tbl = core.credit_share_temporal(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[pa_paper_col],
        pa_df[author_col],
        p_df[p_paper_col],
        p_df[year_col],
        focus_series,
        normed=normed,
    )
    return finalize_output(
        _to_df(
            tbl,
            {"paper_id": pa_paper_col, "author_id": author_col, "year": year_col},
        ),
        output,
        inputs=(paper_refs, paper_authors, papers, focus_paper_ids),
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
    paper_col: ColSpec = Cols.PAPER_ID,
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
    paper_col: ColSpec = Cols.PAPER_ID,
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
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ConvergenceMeta]:
    """Compute Radicchi et al. (2009) diffusion of scientific credit via factored 3-SpMV.

    When ``papers`` is provided, overrides inferred team sizes with ``papers[team_size_col]``.
    Returns a Polars ``DataFrame`` with columns ``[author_id, credit]`` (or
    ``(df, {"converged": bool, "iterations": int})`` when ``return_meta=True``).
    """
    core = _get_core()
    if papers is not None:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
    else:
        (pa_paper_col,) = resolve_table_cols(paper_col, ("paper_authors",), default=Cols.PAPER_ID)
        p_paper_col = pa_paper_col

    refs_df = _collect_columns(
        paper_refs,
        [citing_col, cited_col],
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )
    pa_df = _collect_columns(
        paper_authors,
        [pa_paper_col, author_col],
        non_null=[pa_paper_col, author_col],
        table_name="paper_authors",
    )

    ts_pids: pl.Series | None = None
    ts_vals: pl.Series | None = None
    if papers is not None:
        ts_df = _collect_columns(
            papers,
            [p_paper_col, team_size_col],
            non_null=[p_paper_col, team_size_col],
            table_name="papers",
        )
        ts_pids = ts_df[p_paper_col]
        ts_vals = ts_df[team_size_col]

    tbl, meta = core.diffusion_of_scientific_credit(
        refs_df[citing_col],
        refs_df[cited_col],
        pa_df[pa_paper_col],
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
        return finalize_output((df, meta), output, inputs=(paper_refs, paper_authors, papers))
    return finalize_output(df, output, inputs=(paper_refs, paper_authors, papers))


__all__ = [
    "credit_share",
    "credit_share_temporal",
    "diffusion_of_scientific_credit",
]
