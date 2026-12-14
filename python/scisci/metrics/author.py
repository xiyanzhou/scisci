"""Pure-Polars streaming author productivity, career span, and top-field metrics.

All functions accept :class:`polars.LazyFrame` or :class:`polars.DataFrame`, preserve
input laziness, and use deterministic tie-breaking.
"""

from __future__ import annotations

import polars as pl

from scisci.metrics._polars import (
    Frame,
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols


def author_productivity(
    paper_authors: Frame,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
) -> Frame:
    """Compute distinct publication count per author.

    Returns ``(author_id, productivity: UInt32)``.
    """
    pa_lf = _to_lazy(paper_authors)
    _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")

    out = (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .group_by(author_col)
        .agg(pl.col(paper_col).n_unique().cast(pl.UInt32).alias(Cols.PRODUCTIVITY))
    )
    return _preserve_frame_type(out, paper_authors)


def author_yearly_productivity(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
) -> Frame:
    """Compute distinct publication count per ``(author_id, year)``.

    If ``papers`` is ``None``, ``year_col`` is read directly from ``paper_authors``.
    Returns ``(author_id, year, yearly_productivity: UInt32)``.
    """
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(year_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col])
        )
        joined = pa_clean.join(p_clean, on=paper_col, how="inner")
    else:
        _require_columns(pa_lf, [author_col, paper_col, year_col], table_name="paper_authors")
        joined = pa_lf.select(
            pl.col(author_col), pl.col(paper_col), pl.col(year_col)
        ).filter(
            pl.col(author_col).is_not_null()
            & pl.col(paper_col).is_not_null()
            & pl.col(year_col).is_not_null()
        )

    out = joined.group_by([author_col, year_col]).agg(
        pl.col(paper_col).n_unique().cast(pl.UInt32).alias("yearly_productivity")
    )
    return _preserve_frame_type(out, paper_authors, papers)


def author_career_span(
    paper_authors: Frame,
    papers: Frame | None = None,
    *,
    inclusive: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    year_col: str = Cols.YEAR,
) -> Frame:
    """Compute each author's ``start_year``, ``end_year``, and ``career_length``.

    ``career_length`` equals ``end_year - start_year`` (``0`` for a single-year career),
    or ``end_year - start_year + 1`` when ``inclusive=True``.
    """
    pa_lf = _to_lazy(paper_authors)

    if papers is not None:
        p_lf = _to_lazy(papers)
        _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
        _require_columns(p_lf, [paper_col, year_col], table_name="papers")
        pa_clean = (
            pa_lf.select(pl.col(author_col), pl.col(paper_col))
            .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
            .unique(subset=[author_col, paper_col])
        )
        p_clean = (
            p_lf.select(pl.col(paper_col), pl.col(year_col))
            .filter(pl.col(paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[paper_col])
        )
        joined = pa_clean.join(p_clean, on=paper_col, how="inner")
    else:
        _require_columns(pa_lf, [author_col, year_col], table_name="paper_authors")
        joined = pa_lf.select(pl.col(author_col), pl.col(year_col)).filter(
            pl.col(author_col).is_not_null() & pl.col(year_col).is_not_null()
        )

    offset = 1 if inclusive else 0
    out = (
        joined.group_by(author_col)
        .agg(
            pl.col(year_col).min().alias("start_year"),
            pl.col(year_col).max().alias("end_year"),
        )
        .with_columns(
            (
                pl.col("end_year").cast(pl.Int32)
                - pl.col("start_year").cast(pl.Int32)
                + offset
            )
            .cast(pl.Int32)
            .alias("career_length")
        )
    )
    return _preserve_frame_type(out, paper_authors, papers)


def author_top_field(
    paper_authors: Frame,
    paper_fields: Frame,
    *,
    fractional_field_counts: bool = False,
    author_col: str = Cols.AUTHOR_ID,
    paper_col: str = Cols.PAPER_ID,
    field_col: str = Cols.FIELD_ID,
) -> Frame:
    """Identify each author's primary field with deterministic smallest-``field_id`` tie-breaking.

    When ``fractional_field_counts=True``, each multi-field paper contributes ``1 / |F(p)|``
    to each of its assigned fields; otherwise each ``(paper, field)`` contributes ``1.0``.
    Returns ``(author_id, field_id, field_weight)``.
    """
    pa_lf = _to_lazy(paper_authors)
    pf_lf = _to_lazy(paper_fields)

    _require_columns(pa_lf, [author_col, paper_col], table_name="paper_authors")
    _require_columns(pf_lf, [paper_col, field_col], table_name="paper_fields")

    pa_clean = (
        pa_lf.select(pl.col(author_col), pl.col(paper_col))
        .filter(pl.col(author_col).is_not_null() & pl.col(paper_col).is_not_null())
        .unique(subset=[author_col, paper_col])
    )
    pf_clean = (
        pf_lf.select(pl.col(paper_col), pl.col(field_col))
        .filter(pl.col(paper_col).is_not_null() & pl.col(field_col).is_not_null())
        .unique(subset=[paper_col, field_col])
    )

    if fractional_field_counts:
        pf_weighted = pf_clean.with_columns(
            (1.0 / pl.len().over(paper_col).cast(pl.Float64)).alias("_w")
        )
    else:
        pf_weighted = pf_clean.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    field_totals = (
        pa_clean.join(pf_weighted, on=paper_col, how="inner")
        .group_by([author_col, field_col])
        .agg(pl.col("_w").sum().alias("field_weight"))
    )

    out = field_totals.group_by(author_col).agg(
        pl.col(field_col)
        .sort_by(["field_weight", field_col], descending=[True, False])
        .first()
        .alias(field_col),
        pl.col("field_weight").max().alias("field_weight"),
    )
    return _preserve_frame_type(out, paper_authors, paper_fields)


__all__ = [
    "author_career_span",
    "author_productivity",
    "author_top_field",
    "author_yearly_productivity",
]
