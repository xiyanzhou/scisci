"""Team composition, mentorship, geography, credit allocation, journal, and group metrics.

Table inputs accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pandas.DataFrame``,
or ``pyarrow.Table``, with explicit ``*_col`` column names. Multi-table functions
accept ``ColSpec`` (a single column name, a tuple per table, or a ``{table: col}``
mapping). Pass ``output=`` to write results to disk (format inferred from suffix).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, overload

import polars as pl

from scisci._bridge import (
    ColSpec,
    ConvergenceMeta,
    Frame,
    IdInput,
    OutputPath,
    _schema_of,
    _to_lazy,
    finalize_output,
    resolve_table_cols,
)
from scisci.metrics._polars import _preserve_frame_type
from scisci.metrics.credit import (
    credit_share,
    credit_share_temporal,
    diffusion_of_scientific_credit,
)
from scisci.metrics.hit import group_impact_summary
from scisci.metrics.journal import (
    journal_h_index,
    journal_impact_factor,
    journal_productivity,
    journal_yearly_productivity,
)
from scisci.metrics.team import (
    RemoteMode,
    SeniorPosition,
    chaperone_status,
    chaperone_venue_index,
    collaboration_scope,
    geo_dispersion,
    team_career_age,
)
from scisci.metrics.team import (
    team_freshness as _team_freshness,
)
from scisci.schema import Cols

ChaperoneMode = Literal["author", "paper", "venue"]
TeamGeoMode = Literal["dispersion", "scope"]
CreditMethod = Literal["share", "diffusion"]

_VALID_CHAPERONE_LEVELS: frozenset[str] = frozenset({"author", "paper", "venue"})
_VALID_GEO_MODES: frozenset[str] = frozenset({"dispersion", "scope"})
_VALID_CREDIT_METHODS: frozenset[str] = frozenset({"share", "diffusion"})


def team_freshness(
    paper_authors: Frame,
    papers: Frame,
    *,
    focus_paper_ids: IdInput | None = None,
    strict_prior_year: bool = True,
    max_team_size: int | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Zeng et al. (2021) team freshness, prior familiarity, and newcomer share."""
    return _team_freshness(
        paper_authors,
        papers,
        focus_paper_ids=focus_paper_ids,
        strict_prior_year=strict_prior_year,
        max_team_size=max_team_size,
        paper_col=paper_col,
        author_col=author_col,
        year_col=year_col,
        output=output,
    )


def team_age(
    paper_authors: Frame,
    papers: Frame,
    *,
    rookie_max_age: int = 5,
    ddof: int = 1,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    position_col: str | None = Cols.AUTHOR_POSITION,
    output: OutputPath | None = None,
) -> Frame:
    """Compute per-paper team academic career age statistics."""
    return team_career_age(
        paper_authors,
        papers,
        rookie_max_age=rookie_max_age,
        ddof=ddof,
        paper_col=paper_col,
        author_col=author_col,
        year_col=year_col,
        position_col=position_col,
        output=output,
    )


def chaperone(
    paper_authors: Frame,
    papers: Frame,
    *,
    paper_sources: Frame | None = None,
    level: ChaperoneMode = "author",
    senior_position: SeniorPosition = "last",
    include_solo: bool = True,
    strict_prior_year: bool = True,
    n_shuffles: int = 100,
    seed: int = 42,
    eval_start_year: int | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    source_col: str = Cols.SOURCE_ID,
    position_col: str | None = Cols.AUTHOR_POSITION,
    corresponding_col: str = Cols.IS_CORRESPONDING,
    output: OutputPath | None = None,
) -> Frame:
    """Compute Sekara et al. (2018) chaperone status or venue-level chaperone index.

    - ``level="author"``: per-``(paper, author, source)`` status and team indicators.
    - ``level="paper"``: paper-level aggregated chaperone indicators.
    - ``level="venue"``: venue-level chaperone effect index ``C(v)`` with null shuffles.
    """
    if level not in _VALID_CHAPERONE_LEVELS:
        raise ValueError(
            f"level must be one of {sorted(_VALID_CHAPERONE_LEVELS)}, got {level!r}"
        )
    if level == "venue":
        if senior_position == "corresponding":
            raise ValueError(
                "senior_position='corresponding' is not supported when level='venue'; "
                "use 'last' or 'first'"
            )
        return chaperone_venue_index(
            paper_authors,
            papers,
            paper_sources=paper_sources,
            n_shuffles=n_shuffles,
            seed=seed,
            senior_role=senior_position,
            include_solo=include_solo,
            strict_prior_year=strict_prior_year,
            eval_start_year=eval_start_year,
            paper_col=paper_col,
            author_col=author_col,
            year_col=year_col,
            source_col=source_col,
            position_col=position_col,
            output=output,
        )
    return chaperone_status(
        paper_authors,
        papers,
        paper_sources=paper_sources,
        senior_position=senior_position,
        include_solo=include_solo,
        strict_prior_year=strict_prior_year,
        level="author_paper" if level == "author" else "paper",
        paper_col=paper_col,
        author_col=author_col,
        year_col=year_col,
        source_col=source_col,
        position_col=Cols.AUTHOR_POSITION if position_col is None else position_col,
        corresponding_col=corresponding_col,
        output=output,
    )


def team_geo(
    paper_table: Frame,
    affiliations: Frame | None = None,
    *,
    mode: TeamGeoMode = "dispersion",
    remote_threshold_km: float = 10.0,
    remote_mode: RemoteMode = "max",
    earth_radius_km: float = 6371.0088,
    paper_col: str = Cols.PAPER_ID,
    affiliation_col: ColSpec = Cols.AFFILIATION_ID,
    latitude_col: str = Cols.LATITUDE,
    longitude_col: str = Cols.LONGITUDE,
    country_col: str = Cols.COUNTRY_CODE,
    output: OutputPath | None = None,
) -> Frame:
    """Compute geographic team dispersion (``mode="dispersion"``) or institutional/international scope (``mode="scope"``)."""
    if mode not in _VALID_GEO_MODES:
        raise ValueError(
            f"mode must be one of {sorted(_VALID_GEO_MODES)}, got {mode!r}"
        )
    if mode == "dispersion":
        return geo_dispersion(
            paper_table,
            affiliations,
            remote_threshold_km=remote_threshold_km,
            remote_mode=remote_mode,
            earth_radius_km=earth_radius_km,
            paper_col=paper_col,
            affiliation_col=affiliation_col,
            latitude_col=latitude_col,
            longitude_col=longitude_col,
            output=output,
        )
    return collaboration_scope(
        paper_table,
        affiliations,
        paper_col=paper_col,
        affiliation_col=affiliation_col,
        country_col=country_col,
        output=output,
    )


@overload
def credit(
    paper_refs: Frame,
    paper_authors: Frame,
    focus_paper_ids: IdInput | None = None,
    *,
    method: CreditMethod = "share",
    temporal: bool = False,
    papers: Frame | None = None,
    normed: bool = True,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: Literal[False] = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> pl.DataFrame: ...


@overload
def credit(
    paper_refs: Frame,
    paper_authors: Frame,
    focus_paper_ids: IdInput | None = None,
    *,
    method: Literal["diffusion"],
    temporal: bool = False,
    papers: Frame | None = None,
    normed: bool = True,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: Literal[True],
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> tuple[pl.DataFrame, ConvergenceMeta]: ...


def credit(
    paper_refs: Frame,
    paper_authors: Frame,
    focus_paper_ids: IdInput | None = None,
    *,
    method: CreditMethod = "share",
    temporal: bool = False,
    papers: Frame | None = None,
    normed: bool = True,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
    return_meta: bool = False,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    team_size_col: str = Cols.TEAM_SIZE,
    output: OutputPath | None = None,
) -> pl.DataFrame | tuple[pl.DataFrame, ConvergenceMeta]:
    """Compute collective credit share (Shen & Barabasi 2014) or credit diffusion (Radicchi et al. 2009).

    - ``method="share"``, ``temporal=False``: static credit share (requires ``focus_paper_ids``).
    - ``method="share"``, ``temporal=True``: temporal cumulative credit share (requires ``focus_paper_ids`` and ``papers``).
    - ``method="diffusion"``: global author credit diffusion.
    """
    if method not in _VALID_CREDIT_METHODS:
        raise ValueError(
            f"method must be one of {sorted(_VALID_CREDIT_METHODS)}, got {method!r}"
        )
    if method == "diffusion":
        if return_meta:
            return diffusion_of_scientific_credit(
                paper_refs,
                paper_authors,
                papers=papers,
                alpha=alpha,
                max_iter=max_iter,
                tol=tol,
                exclude_self_citations=exclude_self_citations,
                return_meta=True,
                citing_col=citing_col,
                cited_col=cited_col,
                paper_col=paper_col,
                author_col=author_col,
                team_size_col=team_size_col,
                output=output,
            )
        return diffusion_of_scientific_credit(
            paper_refs,
            paper_authors,
            papers=papers,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
            exclude_self_citations=exclude_self_citations,
            return_meta=False,
            citing_col=citing_col,
            cited_col=cited_col,
            paper_col=paper_col,
            author_col=author_col,
            team_size_col=team_size_col,
            output=output,
        )

    if focus_paper_ids is None:
        raise ValueError("focus_paper_ids is required when method='share'")
    if temporal:
        if papers is None:
            raise ValueError("papers is required when method='share' and temporal=True")
        return credit_share_temporal(
            paper_refs,
            paper_authors,
            papers,
            focus_paper_ids,
            normed=normed,
            citing_col=citing_col,
            cited_col=cited_col,
            paper_col=paper_col,
            author_col=author_col,
            year_col=year_col,
            output=output,
        )
    return credit_share(
        paper_refs,
        paper_authors,
        focus_paper_ids,
        normed=normed,
        citing_col=citing_col,
        cited_col=cited_col,
        paper_col=paper_col,
        author_col=author_col,
        output=output,
    )


def journal_metrics(
    papers: Frame,
    paper_refs: Frame | None = None,
    *,
    paper_sources: Frame | None = None,
    yearly: bool = False,
    window: int = 2,
    include_publication_year: bool = False,
    citable_doc_types: Sequence[str] | None = None,
    eval_years: Sequence[int] | None = None,
    source_col: str = Cols.SOURCE_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
    citation_col: str = "citation_count",
    doc_type_col: str = Cols.DOC_TYPE,
    citing_col: str = Cols.CITING_PAPER_ID,
    cited_col: str = Cols.CITED_PAPER_ID,
    citing_year_col: str = Cols.CITING_YEAR,
    cited_year_col: str = Cols.CITED_YEAR,
    output: OutputPath | None = None,
) -> Frame:
    """Compute venue productivity, h-index, yearly output, and rolling Journal Impact Factor.

    - ``yearly=True``, ``paper_refs=None``: yearly publication counts per ``(source_id, year)``.
    - ``yearly=True``, ``paper_refs`` provided: yearly publication counts joined with JIF.
    - ``yearly=False``, ``paper_refs=None``: per-venue ``productivity`` (plus ``h_index`` if citation counts are available).
    - ``yearly=False``, ``paper_refs`` provided: rolling JIF joined with venue ``productivity`` (and ``h_index`` if available).
    """
    p_lf = _to_lazy(papers)
    ps_lf = _to_lazy(paper_sources) if paper_sources is not None else None
    refs_lf = _to_lazy(paper_refs) if paper_refs is not None else None

    if yearly:
        jyp_lf = _to_lazy(
            journal_yearly_productivity(
                p_lf,
                paper_sources=ps_lf,
                source_col=source_col,
                paper_col=paper_col,
                year_col=year_col,
            )
        )
        if refs_lf is not None:
            jif_lf = _to_lazy(
                journal_impact_factor(
                    p_lf,
                    refs_lf,
                    paper_sources=ps_lf,
                    window=window,
                    include_publication_year=include_publication_year,
                    citable_doc_types=citable_doc_types,
                    eval_years=eval_years,
                    source_col=source_col,
                    paper_col=paper_col,
                    year_col=year_col,
                    doc_type_col=doc_type_col,
                    citing_col=citing_col,
                    cited_col=cited_col,
                    citing_year_col=citing_year_col,
                    cited_year_col=cited_year_col,
                )
            )
            out = jyp_lf.join(jif_lf, on=[source_col, year_col], how="full", coalesce=True)
        else:
            out = jyp_lf
        return _preserve_frame_type(
            out,
            papers,
            paper_refs,
            paper_sources,
            output=output,
        )

    if ps_lf is not None:
        p_paper_col, ps_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_sources"), default=Cols.PAPER_ID
        )
        prod_df = _to_lazy(
            journal_productivity(ps_lf, source_col=source_col, paper_col=ps_paper_col)
        ).collect(engine="streaming")
    else:
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        prod_df = _to_lazy(
            journal_productivity(p_lf, source_col=source_col, paper_col=p_paper_col)
        ).collect(engine="streaming")

    p_names = set(_schema_of(p_lf).names())
    has_cit = citation_col in p_names or (
        citation_col == "citation_count" and Cols.CITED_BY_COUNT in p_names
    )
    summary = prod_df
    if has_cit:
        h_df = journal_h_index(
            p_lf,
            paper_sources=ps_lf,
            source_col=source_col,
            paper_col=paper_col,
            citation_col=citation_col,
        )
        summary = summary.join(h_df, on=source_col, how="full", coalesce=True)

    if refs_lf is not None:
        jif_df = _to_lazy(
            journal_impact_factor(
                p_lf,
                refs_lf,
                paper_sources=ps_lf,
                window=window,
                include_publication_year=include_publication_year,
                citable_doc_types=citable_doc_types,
                eval_years=eval_years,
                source_col=source_col,
                paper_col=paper_col,
                year_col=year_col,
                doc_type_col=doc_type_col,
                citing_col=citing_col,
                cited_col=cited_col,
                citing_year_col=citing_year_col,
                cited_year_col=cited_year_col,
            )
        ).collect(engine="streaming")
        result_df = jif_df.join(summary, on=source_col, how="left")
    else:
        result_df = summary

    return finalize_output(
        result_df,
        output,
        inputs=(papers, paper_refs, paper_sources),
    )


def group_impact(
    papers_with_metrics: Frame,
    entity_table: Frame,
    *,
    group_col: str = Cols.AUTHOR_ID,
    paper_col: ColSpec = Cols.PAPER_ID,
    fractional_credit: bool = False,
    normalized_col: str | None = Cols.NORMALIZED_CITATIONS,
    percentile_col: str | None = "citation_percentile",
    hit_cols: Sequence[str] | None = None,
    output: OutputPath | None = None,
) -> Frame:
    """Aggregate paper-level impact metrics to authors, institutions, venues, or custom groups."""
    return group_impact_summary(
        papers_with_metrics,
        entity_table,
        group_col=group_col,
        paper_col=paper_col,
        fractional_credit=fractional_credit,
        normalized_col=normalized_col,
        percentile_col=percentile_col,
        hit_cols=hit_cols,
        output=output,
    )


__all__ = [
    "ChaperoneMode",
    "CreditMethod",
    "TeamGeoMode",
    "chaperone",
    "credit",
    "group_impact",
    "journal_metrics",
    "team_age",
    "team_freshness",
    "team_geo",
]
