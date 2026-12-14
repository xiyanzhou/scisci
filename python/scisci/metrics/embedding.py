"""Rust-backed embedding-space semantic scientometric metrics.

Accepts Polars ``Array(Float32/Float64, D)`` (zero-copy ``FixedSizeList``) or
``List(Float32/Float64)`` embedding columns and dispatches directly to the 4-way
auto-vectorized Rust kernels in ``scisci._core``:

- ``embedding_novelty`` (Shibayama, Yin & Matsumoto 2021 *PLOS ONE*)
- ``semantic_reference_distance`` (focal-to-reference centroid & mean cosine distance)
- ``semantic_disruption`` (semantic centroid shift & citing dispersion)
- ``semantic_career_pivot`` (sliding-window author semantic career pivot)
"""

from __future__ import annotations

import polars as pl

from scisci._bridge import (
    Frame,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _parse_vector_column,
    _to_df,
    finalize_output,
)
from scisci.schema import Cols


def embedding_novelty(
    paper_refs: Frame,
    paper_embeddings: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    mean_only: bool = False,
    max_refs: int | None = None,
    seed: int = 42,
    ddof: int = 1,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Shibayama et al. (2021) embedding novelty over pairwise referenced vectors.

    Returns columns ``[paper_id, mean, max, p90, p95, median, std, valid_ref_count]``.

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
    emb_df = _parse_vector_column(
        _collect_columns(
            paper_embeddings,
            [paper_col, embedding_col],
            non_null=[paper_col],
            table_name="paper_embeddings",
        ),
        embedding_col,
    )
    id_dtype = emb_df[paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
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
    tbl = core.embedding_novelty(
        refs_df[citing_col],
        refs_df[cited_col],
        emb_df[paper_col],
        emb_df[embedding_col],
        focus_paper_ids=focus_series,
        mean_only=mean_only,
        max_refs=max_refs,
        seed=seed,
        ddof=ddof,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def semantic_reference_distance(
    paper_refs: Frame,
    paper_embeddings: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute focal-to-reference semantic centroid and mean pairwise cosine distance.

    Returns columns ``[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]``.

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
    emb_df = _parse_vector_column(
        _collect_columns(
            paper_embeddings,
            [paper_col, embedding_col],
            non_null=[paper_col],
            table_name="paper_embeddings",
        ),
        embedding_col,
    )
    id_dtype = emb_df[paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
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
    tbl = core.semantic_reference_distance(
        refs_df[citing_col],
        refs_df[cited_col],
        emb_df[paper_col],
        emb_df[embedding_col],
        focus_paper_ids=focus_series,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def semantic_disruption(
    paper_refs: Frame,
    paper_embeddings: Frame,
    *,
    papers: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    embedding_col: str = Cols.EMBEDDING,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute semantic disruption, centroid shifts, and citing semantic dispersion.

    Returns columns ``[paper_id, ref_centroid_distance, mean_ref_distance,
    cite_centroid_distance, cite_ref_centroid_distance, semantic_disruption,
    citing_semantic_dispersion, valid_ref_count, valid_cite_count]``.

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
    emb_df = _parse_vector_column(
        _collect_columns(
            paper_embeddings,
            [paper_col, embedding_col],
            non_null=[paper_col],
            table_name="paper_embeddings",
        ),
        embedding_col,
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

    id_dtype = emb_df[paper_col].dtype if emb_df.height > 0 else refs_df[citing_col].dtype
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
    tbl = core.semantic_disruption(
        refs_df[citing_col],
        refs_df[cited_col],
        emb_df[paper_col],
        emb_df[embedding_col],
        focus_paper_ids=focus_series,
        paper_ids=p_ids,
        pub_years=p_yrs,
        cite_window=cite_window,
        ref_window=ref_window,
    )
    return finalize_output(_to_df(tbl, {"paper_id": paper_col}), output)


def semantic_career_pivot(
    paper_authors: Frame,
    papers: Frame,
    paper_embeddings: Frame,
    *,
    previous_k: int | None = None,
    year_window: int | None = None,
    strict_prior_year: bool = True,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    embedding_col: str = Cols.EMBEDDING,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute sliding-window semantic career pivot trajectories across authors.

    Returns columns ``[author_id, paper_id, year, pivot_distance, cosine_similarity,
    prior_valid_count]``.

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
    pa_df = _collect_columns(
        paper_authors,
        [author_col, paper_col],
        non_null=[author_col, paper_col],
        table_name="paper_authors",
    )
    p_df = _collect_columns(
        papers,
        [paper_col, year_col],
        non_null=[paper_col],
        table_name="papers",
    )
    emb_df = _parse_vector_column(
        _collect_columns(
            paper_embeddings,
            [paper_col, embedding_col],
            non_null=[paper_col],
            table_name="paper_embeddings",
        ),
        embedding_col,
    )
    tbl = core.semantic_career_pivot(
        pa_df[author_col],
        pa_df[paper_col],
        p_df[paper_col],
        p_df[year_col],
        emb_df[paper_col],
        emb_df[embedding_col],
        previous_k=previous_k,
        year_window=year_window,
        strict_prior_year=strict_prior_year,
    )
    return finalize_output(_to_df(tbl, {"author_id": author_col, "paper_id": paper_col, "year": year_col}), output)


__all__ = [
    "embedding_novelty",
    "semantic_career_pivot",
    "semantic_disruption",
    "semantic_reference_distance",
]
