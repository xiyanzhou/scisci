"""Network constructors for citation, co-authorship, co-citation, co-citing, and trajectory graphs.

Every table argument accepts a file path (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, globs, ``Path``), a Polars ``DataFrame``/``LazyFrame``, or a PyArrow table,
together with explicit ``*_col`` column names. Rust-backed bipartite projections and
directed citation subgraphs stream only the needed columns and dispatch over Arrow to
``scisci._core``. ``trajectory_network`` is implemented in pure lazy/streaming Polars.
Pass ``output="edges.parquet"`` (or ``.csv``/``.tsv``/``.ipc``/``.ndjson``) to also write
the result to disk.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

from scisci._bridge import (
    Frame,
    IdInput,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _schema_of,
    _to_df,
)
from scisci.io.tabular import OutputPath, finalize_output
from scisci.metrics._polars import (
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols

BipartiteMode = Literal["rows", "cols", "coauthorship", "cocitation", "cociting"]
FocusConstraint = Literal["full", "subset", "bridge", "ego", "bridge_subset"]
CitationFocusConstraint = Literal["full", "induced", "citing", "cited", "ego"]
ProjectionWeighting = Literal["count", "newman", "newman_fractional", "inverse_degree"]
TemporalBy = Literal["col", "row", "bridge", "primary"]


def project_bipartite(
    edges: Frame,
    *,
    row_col: str,
    col_col: str,
    mode: BipartiteMode = "rows",
    weight_col: str | None = None,
    focus_ids: IdInput | None = None,
    focus_constraint: FocusConstraint | None = None,
    weighting: ProjectionWeighting = "count",
    remove_diagonal: bool = True,
    max_bridge_degree: int | None = None,
    years: Frame | None = None,
    year_id_col: str | None = None,
    year_col: str | None = None,
    temporal_by: TemporalBy = "col",
    upper_triangle: bool = False,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Project a bipartite edge table statically or temporally via parallel Gustavson SpGEMM.

    Returns a tidy Polars ``DataFrame`` with columns ``[source, target, weight]`` (static)
    or ``[year, source, target, weight]`` (temporal).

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
    project_row_side = mode in ("rows", "coauthorship", "cocitation")

    effective_constraint: FocusConstraint
    if focus_constraint is not None:
        effective_constraint = focus_constraint
    elif focus_ids is not None:
        effective_constraint = "subset"
    else:
        effective_constraint = "full"

    edge_cols = [row_col, col_col]
    non_null_cols = [row_col, col_col]
    if weight_col is not None:
        edge_cols.append(weight_col)
        non_null_cols.append(weight_col)

    edge_aligned_year = years is None and year_col is not None
    if edge_aligned_year:
        assert year_col is not None
        edge_cols.append(year_col)

    edges_df = _collect_columns(
        edges,
        edge_cols,
        non_null=non_null_cols,
        table_name="edges",
    )

    year_ids_series: pl.Series | None = None
    years_series: pl.Series | None = None
    out_year_col = Cols.YEAR
    if years is not None:
        resolved_ycol = year_col if year_col is not None else Cols.YEAR
        out_year_col = resolved_ycol
        use_col_years = (
            temporal_by == "col"
            or (temporal_by == "bridge" and project_row_side)
            or (temporal_by == "primary" and not project_row_side)
        )
        if year_id_col is not None:
            resolved_yid = year_id_col
        else:
            y_schema = _schema_of(years)
            preferred = col_col if use_col_years else row_col
            resolved_yid = preferred if preferred in y_schema else Cols.PAPER_ID
        y_df = _collect_columns(
            years,
            [resolved_yid, resolved_ycol],
            non_null=[resolved_yid],
            table_name="years",
        )
        year_ids_series = y_df[resolved_yid]
        years_series = y_df[resolved_ycol]
    elif edge_aligned_year:
        assert year_col is not None
        out_year_col = year_col
        years_series = edges_df[year_col]

    focus_series: pl.Series | None = None
    if focus_ids is not None:
        focus_is_col = project_row_side == (effective_constraint == "bridge_subset")
        focus_col = col_col if focus_is_col else row_col
        focus_series = _extract_id_series(
            focus_ids,
            id_dtype=edges_df[focus_col].dtype,
            col_name=focus_col,
            param_name="focus_ids",
        )

    tbl = core.project_bipartite(
        edges_df[row_col],
        edges_df[col_col],
        mode=mode,
        weights=edges_df[weight_col] if weight_col is not None else None,
        focus_ids=focus_series,
        focus_constraint=effective_constraint,
        weighting=weighting,
        remove_diagonal=remove_diagonal,
        max_bridge_degree=max_bridge_degree,
        year_ids=year_ids_series,
        years=years_series,
        temporal_by=temporal_by,
        upper_triangle=upper_triangle,
    )
    return finalize_output(
        _to_df(tbl, {"year": out_year_col} if years_series is not None else None),
        output,
    )


def citation_network(
    paper_refs: Frame,
    *,
    papers: Frame | None = None,
    paper_authors: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    focus_constraint: CitationFocusConstraint | None = None,
    remove_self_loops: bool = True,
    remove_author_self_citations: bool = False,
    temporal: bool | None = None,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Build a filtered static or temporal directed citation network in Rust.

    Returns a tidy Polars ``DataFrame`` with columns ``[citing_paper_id, cited_paper_id]``
    (static) or ``[year, citing_paper_id, cited_paper_id]`` (temporal).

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
    if remove_author_self_citations and paper_authors is None:
        raise ValueError("paper_authors is required when remove_author_self_citations=True")

    core = _get_core()
    effective_constraint: CitationFocusConstraint
    if focus_constraint is not None:
        effective_constraint = focus_constraint
    elif focus_paper_ids is not None:
        effective_constraint = "induced"
    else:
        effective_constraint = "full"

    is_temporal = (papers is not None) if temporal is None else temporal

    refs_schema = _schema_of(paper_refs)
    use_edge_year = is_temporal and papers is None
    if use_edge_year and citing_year_col not in refs_schema:
        raise ValueError(
            f"temporal=True requires 'papers' or column '{citing_year_col}' in 'paper_refs'"
        )

    ref_cols = [citing_col, cited_col]
    if use_edge_year:
        ref_cols.append(citing_year_col)
    refs_df = _collect_columns(
        paper_refs,
        ref_cols,
        non_null=[citing_col, cited_col],
        table_name="paper_refs",
    )

    pa_p: pl.Series | None = None
    pa_a: pl.Series | None = None
    if remove_author_self_citations:
        assert paper_authors is not None
        pa_df = _collect_columns(
            paper_authors,
            [paper_col, author_col],
            non_null=[paper_col, author_col],
            table_name="paper_authors",
        )
        pa_p = pa_df[paper_col]
        pa_a = pa_df[author_col]

    p_ids: pl.Series | None = None
    p_yrs: pl.Series | None = None
    if is_temporal:
        if papers is not None:
            p_df = _collect_columns(
                papers,
                [paper_col, year_col],
                non_null=[paper_col],
                table_name="papers",
            )
            p_ids = p_df[paper_col]
            p_yrs = p_df[year_col]
        else:
            p_yrs = refs_df[citing_year_col]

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

    tbl = core.citation_subgraph(
        refs_df[citing_col],
        refs_df[cited_col],
        focus_paper_ids=focus_series,
        focus_constraint=effective_constraint,
        remove_self_loops=remove_self_loops,
        remove_author_self_citations=remove_author_self_citations,
        pa_paper_ids=pa_p,
        pa_author_ids=pa_a,
        paper_ids=p_ids,
        pub_years=p_yrs,
    )
    rename = {"citing_paper_id": citing_col, "cited_paper_id": cited_col}
    if is_temporal:
        rename["year"] = year_col
    return finalize_output(_to_df(tbl, rename), output)


def coauthorship_network(
    paper_authors: Frame,
    *,
    papers: Frame | None = None,
    focus_author_ids: IdInput | None = None,
    focus_paper_ids: IdInput | None = None,
    focus_constraint: FocusConstraint | None = None,
    weighting: ProjectionWeighting = "count",
    remove_diagonal: bool = True,
    max_bridge_degree: int | None = None,
    temporal: bool | None = None,
    upper_triangle: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    weight_col: str | None = None,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Build a static or temporal weighted co-authorship network from ``paper_authors``.

    Returns columns ``[source, target, weight]`` (static) or
    ``[year, source, target, weight]`` (temporal).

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
    if focus_author_ids is not None and focus_paper_ids is not None:
        raise ValueError("Specify at most one of 'focus_author_ids' or 'focus_paper_ids'")

    effective_constraint: FocusConstraint | None = focus_constraint
    focus_ids: IdInput | None = None
    if focus_paper_ids is not None:
        if effective_constraint is None:
            effective_constraint = "bridge_subset"
        elif effective_constraint != "bridge_subset":
            raise ValueError("focus_paper_ids requires focus_constraint='bridge_subset'")
        focus_ids = focus_paper_ids
    elif focus_author_ids is not None:
        focus_ids = focus_author_ids

    is_temporal = (papers is not None) if temporal is None else temporal
    years_frame: Frame | None = None
    resolved_year_col: str | None = None
    if is_temporal:
        if papers is not None:
            years_frame = papers
            resolved_year_col = year_col
        elif year_col in _schema_of(paper_authors):
            resolved_year_col = year_col
        else:
            raise ValueError(
                f"temporal=True requires 'papers' or column '{year_col}' in 'paper_authors'"
            )

    return project_bipartite(
        paper_authors,
        row_col=author_col,
        col_col=paper_col,
        mode="coauthorship",
        weight_col=weight_col,
        focus_ids=focus_ids,
        focus_constraint=effective_constraint,
        weighting=weighting,
        remove_diagonal=remove_diagonal,
        max_bridge_degree=max_bridge_degree,
        years=years_frame,
        year_id_col=paper_col if years_frame is not None else None,
        year_col=resolved_year_col,
        temporal_by="col",
        upper_triangle=upper_triangle,
        output=output,
    )


def cocitation_network(
    paper_refs: Frame,
    *,
    papers: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    focus_constraint: FocusConstraint | None = None,
    weighting: ProjectionWeighting = "count",
    remove_diagonal: bool = True,
    max_bridge_degree: int | None = None,
    temporal: bool | None = None,
    upper_triangle: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Build a static or temporal weighted co-citation network among cited papers.

    Links pairs of cited papers co-cited by the same citing papers. Temporal slicing
    groups edges by citing paper publication year.

    Returns columns ``[source, target, weight]`` (static) or
    ``[year, source, target, weight]`` (temporal).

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
    is_temporal = (papers is not None) if temporal is None else temporal
    years_frame: Frame | None = None
    resolved_year_col: str | None = None
    if is_temporal:
        if papers is not None:
            years_frame = papers
            resolved_year_col = year_col
        elif citing_year_col in _schema_of(paper_refs):
            resolved_year_col = citing_year_col
        else:
            raise ValueError(
                f"temporal=True requires 'papers' or column '{citing_year_col}' in 'paper_refs'"
            )

    df = project_bipartite(
        paper_refs,
        row_col=cited_col,
        col_col=citing_col,
        mode="cocitation",
        focus_ids=focus_paper_ids,
        focus_constraint=focus_constraint,
        weighting=weighting,
        remove_diagonal=remove_diagonal,
        max_bridge_degree=max_bridge_degree,
        years=years_frame,
        year_id_col=paper_col if years_frame is not None else None,
        year_col=resolved_year_col,
        temporal_by="col",
        upper_triangle=upper_triangle,
    )
    if is_temporal and resolved_year_col is not None and resolved_year_col != year_col:
        df = df.rename({resolved_year_col: year_col})
    return finalize_output(df, output)


def cociting_network(
    paper_refs: Frame,
    *,
    papers: Frame | None = None,
    focus_paper_ids: IdInput | None = None,
    focus_constraint: FocusConstraint | None = None,
    weighting: ProjectionWeighting = "count",
    remove_diagonal: bool = True,
    max_bridge_degree: int | None = None,
    temporal: bool | None = None,
    upper_triangle: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citing_year_col: str = Cols.CITING_YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Build a static or temporal weighted co-citing (bibliographic coupling) network.

    Links pairs of citing papers that share cited references. Temporal slicing groups
    edges by citing paper publication year.

    Returns columns ``[source, target, weight]`` (static) or
    ``[year, source, target, weight]`` (temporal).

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
    is_temporal = (papers is not None) if temporal is None else temporal
    years_frame: Frame | None = None
    resolved_year_col: str | None = None
    if is_temporal:
        if papers is not None:
            years_frame = papers
            resolved_year_col = year_col
        elif citing_year_col in _schema_of(paper_refs):
            resolved_year_col = citing_year_col
        else:
            raise ValueError(
                f"temporal=True requires 'papers' or column '{citing_year_col}' in 'paper_refs'"
            )

    df = project_bipartite(
        paper_refs,
        row_col=cited_col,
        col_col=citing_col,
        mode="cociting",
        focus_ids=focus_paper_ids,
        focus_constraint=focus_constraint,
        weighting=weighting,
        remove_diagonal=remove_diagonal,
        max_bridge_degree=max_bridge_degree,
        years=years_frame,
        year_id_col=paper_col if years_frame is not None else None,
        year_col=resolved_year_col,
        temporal_by="col",
        upper_triangle=upper_triangle,
    )
    if is_temporal and resolved_year_col is not None and resolved_year_col != year_col:
        df = df.rename({resolved_year_col: year_col})
    return finalize_output(df, output)


def trajectory_network(
    events: Frame,
    *,
    entity_col: str = Cols.AUTHOR_ID,
    time_col: str = Cols.YEAR,
    state_col: str = Cols.AFFILIATION_ID,
    collapse_consecutive: bool = True,
    aggregate: bool = False,
    temporal: bool = False,
    allow_self_transitions: bool = False,
    output: OutputPath | None = None,
) -> Frame:
    """Build a lazy/streaming career or institutional trajectory transition network in Polars.

    Drops nulls on ``(entity_col, time_col, state_col)``, deduplicates identical
    ``(entity, time, state)`` records, sorts deterministically by
    ``(entity_col, time_col, state_col)``, optionally collapses consecutive identical states
    per entity (preserving later returns to a prior state), and emits directed transitions:

    - When ``aggregate=False`` (default):
      ``[entity_col, time_col, state_col, next_state, next_time]``
    - When ``aggregate=True`` and ``temporal=False``:
      ``[source, target, weight]`` (``Float64`` transition counts, ready for
      :mod:`scisci.networks.analysis`)
    - When ``aggregate=True`` and ``temporal=True``:
      ``[time_col, source, target, weight]`` grouped by transition arrival time ``next_time``.

    Preserves input laziness: returns ``LazyFrame`` for ``LazyFrame`` input and
    stream-collects ``DataFrame`` for ``DataFrame`` input.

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
    if temporal and not aggregate:
        raise ValueError("temporal=True is only supported when aggregate=True")

    lf = _to_lazy(events)
    _require_columns(lf, [entity_col, time_col, state_col], table_name="events")

    ordered = (
        lf.select(pl.col(entity_col), pl.col(time_col), pl.col(state_col))
        .filter(
            pl.col(entity_col).is_not_null()
            & pl.col(time_col).is_not_null()
            & pl.col(state_col).is_not_null()
        )
        .unique(subset=[entity_col, time_col, state_col])
        .sort([entity_col, time_col, state_col])
    )

    if collapse_consecutive:
        ordered = ordered.filter(
            (pl.col(state_col) != pl.col(state_col).shift(1).over(entity_col)).fill_null(True)
        )

    transitions = ordered.with_columns(
        pl.col(state_col).shift(-1).over(entity_col).alias("next_state"),
        pl.col(time_col).shift(-1).over(entity_col).alias("next_time"),
    ).filter(pl.col("next_state").is_not_null())

    if not allow_self_transitions:
        transitions = transitions.filter(pl.col(state_col) != pl.col("next_state"))

    if not aggregate:
        out = transitions.select(
            pl.col(entity_col),
            pl.col(time_col),
            pl.col(state_col),
            pl.col("next_state"),
            pl.col("next_time"),
        )
        return _preserve_frame_type(out, events, output=output)

    if temporal:
        out = (
            transitions.group_by(
                pl.col("next_time").alias(time_col),
                pl.col(state_col).alias("source"),
                pl.col("next_state").alias("target"),
            )
            .agg(pl.len().cast(pl.Float64).alias("weight"))
            .sort([time_col, "source", "target"])
        )
    else:
        out = (
            transitions.group_by(
                pl.col(state_col).alias("source"),
                pl.col("next_state").alias("target"),
            )
            .agg(pl.len().cast(pl.Float64).alias("weight"))
            .sort(["source", "target"])
        )
    return _preserve_frame_type(out, events, output=output)


__all__ = [
    "BipartiteMode",
    "CitationFocusConstraint",
    "FocusConstraint",
    "ProjectionWeighting",
    "TemporalBy",
    "citation_network",
    "coauthorship_network",
    "cocitation_network",
    "cociting_network",
    "project_bipartite",
    "trajectory_network",
]
