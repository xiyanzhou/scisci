"""Team academic age diversity, freshness, geographic dispersion, and chaperone metrics.

Table inputs accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, or ``pyarrow.Table``,
with explicit ``*_col`` column names. Pass ``output=`` to any function to write
its result to disk (format inferred from suffix).

Includes ``team_career_age``, ``collaboration_scope``, ``chaperone_status``,
``team_freshness`` (Zeng et al. 2021), ``geo_dispersion`` (Lin, Frey & Wu 2023),
and ``chaperone_venue_index`` (Sekara et al. 2018).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import polars as pl

from scisci._bridge import (
    ColSpec,
    IdInput,
    OutputPath,
    _collect_columns,
    _extract_id_series,
    _get_core,
    _schema_of,
    _to_df,
    finalize_output,
    resolve_table_cols,
)
from scisci.metrics._polars import (
    Frame,
    _preserve_frame_type,
    _require_columns,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

SeniorPosition = Literal["last", "first", "corresponding"]
SeniorRole = Literal["last", "first"]
ChaperoneLevel = Literal["author_paper", "paper"]
RemoteMode = Literal["max", "mean"]

_VALID_SENIOR_POSITIONS: frozenset[str] = frozenset({"last", "first", "corresponding"})
_VALID_CHAPERONE_LEVELS: frozenset[str] = frozenset({"author_paper", "paper"})


def team_career_age(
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
    """Compute per-paper team academic career age statistics.

    An author's academic career age on paper ``p`` (published in year ``y_p``) is
    ``age(a, p) = y_p - y_first(a) >= 0``, where ``y_first(a)`` is author ``a``'s
    earliest observed publication year in ``papers``.

    Returns one row per paper present in ``paper_authors`` with:
    ``paper_id``, ``team_size``, ``mean_career_age``, ``min_career_age``,
    ``max_career_age``, ``std_career_age``, ``career_age_span``, ``rookie_fraction``,
    ``first_author_age``, and ``last_author_age``.
    """
    if rookie_max_age < 0:
        raise ValueError(f"rookie_max_age must be >= 0, got {rookie_max_age}")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")

    pa_paper_col, p_paper_col = resolve_table_cols(
        paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
    )
    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers)

    pa_schema = _require_columns(pa_lf, [pa_paper_col, author_col], table_name="paper_authors")
    _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")

    has_pos = position_col is not None and position_col in set(pa_schema.names())

    pa_valid = pa_lf.filter(pl.col(pa_paper_col).is_not_null() & pl.col(author_col).is_not_null())
    if has_pos:
        assert position_col is not None
        pa_dedup = pa_valid.group_by([pa_paper_col, author_col]).agg(
            pl.col(position_col).min().alias("_pos")
        )
    else:
        pa_dedup = pa_valid.select(pl.col(pa_paper_col), pl.col(author_col)).unique(
            subset=[pa_paper_col, author_col]
        )

    p_clean = (
        p_lf.select(
            pl.col(p_paper_col).alias("_p_join"),
            pl.col(year_col).cast(pl.Int32).alias("_year"),
        )
        .filter(pl.col("_p_join").is_not_null() & pl.col("_year").is_not_null())
        .unique(subset=["_p_join"])
    )

    aged = (
        pa_dedup.join(p_clean, left_on=pa_paper_col, right_on="_p_join", how="inner")
        .with_columns(pl.col("_year").min().over(author_col).alias("_y_first"))
        .with_columns((pl.col("_year") - pl.col("_y_first")).cast(pl.Float64).alias("_age"))
    )

    aggs: list[pl.Expr] = [
        pl.len().cast(pl.UInt32).alias(Cols.TEAM_SIZE),
        pl.col("_age").mean().alias("mean_career_age"),
        pl.col("_age").min().alias("min_career_age"),
        pl.col("_age").max().alias("max_career_age"),
        pl.col("_age").std(ddof=ddof).alias("std_career_age"),
        (pl.col("_age").max() - pl.col("_age").min()).alias("career_age_span"),
        (pl.col("_age") <= float(rookie_max_age)).mean().alias("rookie_fraction"),
    ]

    if has_pos:
        aggs.append(
            pl.when(pl.col("_pos").is_not_null().any())
            .then(
                pl.col("_age")
                .sort_by(["_pos", author_col], descending=[False, False], nulls_last=True)
                .first()
            )
            .otherwise(None)
            .alias("first_author_age")
        )
        aggs.append(
            pl.when(pl.col("_pos").is_not_null().any())
            .then(
                pl.col("_age")
                .sort_by(["_pos", author_col], descending=[True, False], nulls_last=True)
                .first()
            )
            .otherwise(None)
            .alias("last_author_age")
        )
    else:
        aggs.append(pl.lit(None, dtype=pl.Float64).alias("first_author_age"))
        aggs.append(pl.lit(None, dtype=pl.Float64).alias("last_author_age"))

    out = aged.group_by(pa_paper_col).agg(aggs)
    return _preserve_frame_type(out, paper_authors, papers, output=output)


def collaboration_scope(
    paper_authors: Frame,
    affiliations: Frame | None = None,
    *,
    paper_col: str = Cols.PAPER_ID,
    affiliation_col: ColSpec = Cols.AFFILIATION_ID,
    country_col: str = Cols.COUNTRY_CODE,
    output: OutputPath | None = None,
) -> Frame:
    """Compute per-paper institutional and international collaboration scope indicators.

    Returns ``paper_id``, ``num_institutions`` (``UInt32``), ``num_countries`` (``UInt32``),
    ``is_cross_institution`` (``Boolean``, ``null`` if ``num_institutions == 0``), and
    ``is_international`` (``Boolean``, ``null`` if ``num_countries == 0``).

    If ``affiliations`` is provided, joins ``country_code`` via ``affiliation_id``;
    otherwise uses ``country_code`` directly from ``paper_authors`` when present.
    """
    pa_lf = _to_lazy(paper_authors)
    pa_schema = _require_columns(pa_lf, [paper_col], table_name="paper_authors")
    pa_names = set(pa_schema.names())

    has_pa_country = country_col in pa_names

    if affiliations is not None:
        pa_aff_col, aff_aff_col = resolve_table_cols(
            affiliation_col, ("paper_authors", "affiliations"), default=Cols.AFFILIATION_ID
        )
        if pa_aff_col not in pa_names:
            raise SchemaValidationError(
                f"Table 'paper_authors' missing '{pa_aff_col}' required to join affiliations"
            )
        aff_lf = _to_lazy(affiliations)
        _require_columns(aff_lf, [aff_aff_col, country_col], table_name="affiliations")

        aff_clean = (
            aff_lf.select(pl.col(aff_aff_col).alias("_aff_join"), pl.col(country_col))
            .filter(pl.col("_aff_join").is_not_null())
            .group_by("_aff_join")
            .agg(pl.col(country_col).drop_nulls().first().alias("_aff_country"))
        )

        select_pa = [pl.col(paper_col), pl.col(pa_aff_col).alias("_aff")]
        if has_pa_country:
            select_pa.append(pl.col(country_col).alias("_pa_country"))

        joined = (
            pa_lf.select(select_pa)
            .filter(pl.col(paper_col).is_not_null())
            .join(aff_clean, left_on="_aff", right_on="_aff_join", how="left")
        )
        if has_pa_country:
            country_expr = pl.coalesce([pl.col("_pa_country"), pl.col("_aff_country")]).alias(
                "_country"
            )
        else:
            country_expr = pl.col("_aff_country").alias("_country")
        work = joined.with_columns(country_expr)
    else:
        (pa_aff_col,) = resolve_table_cols(
            affiliation_col, ("paper_authors",), default=Cols.AFFILIATION_ID
        )
        has_aff_col = pa_aff_col in pa_names
        aff_expr = (
            pl.col(pa_aff_col).alias("_aff")
            if has_aff_col
            else pl.lit(None, dtype=pl.String).alias("_aff")
        )
        country_expr = (
            pl.col(country_col).alias("_country")
            if has_pa_country
            else pl.lit(None, dtype=pl.String).alias("_country")
        )
        work = pa_lf.filter(pl.col(paper_col).is_not_null()).select(
            pl.col(paper_col), aff_expr, country_expr
        )

    out = (
        work.group_by(paper_col)
        .agg(
            pl.col("_aff").drop_nulls().n_unique().cast(pl.UInt32).alias("num_institutions"),
            pl.col("_country").drop_nulls().n_unique().cast(pl.UInt32).alias("num_countries"),
        )
        .with_columns(
            pl.when(pl.col("num_institutions") > 0)
            .then(pl.col("num_institutions") > 1)
            .otherwise(None)
            .alias("is_cross_institution"),
            pl.when(pl.col("num_countries") > 0)
            .then(pl.col("num_countries") > 1)
            .otherwise(None)
            .alias("is_international"),
        )
    )
    return _preserve_frame_type(out, paper_authors, affiliations, output=output)


def chaperone_status(
    paper_authors: Frame,
    papers: Frame,
    *,
    paper_sources: Frame | None = None,
    senior_position: SeniorPosition = "last",
    include_solo: bool = True,
    strict_prior_year: bool = True,
    level: ChaperoneLevel = "author_paper",
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    source_col: str = Cols.SOURCE_ID,
    position_col: str = Cols.AUTHOR_POSITION,
    corresponding_col: str = Cols.IS_CORRESPONDING,
    output: OutputPath | None = None,
) -> Frame:
    """Classify Sekara et al. (2018) chaperone status and paper-level venue veteran indicators.

    For every ``(author, source, paper)`` in venue ``v`` at year ``y_p``:

    - Sekara (2018) status (when senior role metadata is available):
      - ``"established"``: author previously published as senior author in venue ``v``
        (``y_sen(a, v) < y_p`` under ``strict_prior_year=True``).
      - ``"chaperoned"``: author has prior publication in venue ``v`` (``y_any(a, v) < y_p``),
        but not previously as senior author.
      - ``"new"``: author has no prior publication in venue ``v``.
    - Team co-author chaperone indicators:
      - ``is_venue_veteran``: author published previously in venue ``v``.
      - ``is_team_chaperoned``: author is new to venue ``v`` and at least one co-author on
        paper ``p`` is a venue veteran.
      - Paper-level ``pi_status`` (senior author's Sekara status), ``has_venue_veteran``,
        ``has_chaperone`` (paper contains at least one venue-veteran-chaperoned newcomer),
        ``venue_veteran_fraction``, and ``team_chaperoned_newcomer_count``.

    Parameters
    ----------
    paper_authors:
        Paper-author table with ``(paper_id, author_id)`` and optional ``author_position``
        or ``is_corresponding``.
    papers:
        Publication table with ``(paper_id, year)`` (and ``source_id`` when ``paper_sources``
        is not provided).
    paper_sources:
        Optional paper-to-venue table ``(paper_id, source_id)``.
    senior_position:
        Definition of senior (PI) slot: ``"last"`` (default, max ``author_position``),
        ``"first"`` (min ``author_position``), or ``"corresponding"`` (``is_corresponding``).
    include_solo:
        Whether solo-authored papers (team size 1) qualify as senior publications.
    strict_prior_year:
        When ``True`` (default, Sekara 2018), only strictly earlier calendar years count
        as prior venue history. When ``False``, earlier papers in the same year ordered by
        ``(year, paper_id)`` also count.
    level:
        ``"author_paper"`` (default) emits one row per ``(paper, author, source)`` with
        both author-level and paper-level columns; ``"paper"`` aggregates to one row per
        ``(paper, source)``.
    """
    if senior_position not in _VALID_SENIOR_POSITIONS:
        raise ValueError(
            f"senior_position must be one of {sorted(_VALID_SENIOR_POSITIONS)}, "
            f"got {senior_position!r}"
        )
    if level not in _VALID_CHAPERONE_LEVELS:
        raise ValueError(
            f"level must be one of {sorted(_VALID_CHAPERONE_LEVELS)}, got {level!r}"
        )

    pa_lf = _to_lazy(paper_authors)
    p_lf = _to_lazy(papers)

    if paper_sources is not None:
        ps_lf = _to_lazy(paper_sources)
        if (isinstance(paper_col, (tuple, list)) and len(paper_col) == 3) or (
            isinstance(paper_col, Mapping) and "paper_sources" in paper_col
        ):
            pa_paper_col, p_paper_col, ps_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers", "paper_sources"), default=Cols.PAPER_ID
            )
        else:
            pa_paper_col, p_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
            )
            ps_names = set(_schema_of(ps_lf).names())
            ps_paper_col = pa_paper_col if pa_paper_col in ps_names else p_paper_col
        pa_schema = _require_columns(pa_lf, [pa_paper_col, author_col], table_name="paper_authors")
        pa_names = set(pa_schema.names())
        _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
        _require_columns(ps_lf, [ps_paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias(pa_paper_col), pl.col(year_col))
            .filter(pl.col(pa_paper_col).is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=[pa_paper_col])
        )
        ps_clean = (
            ps_lf.select(pl.col(ps_paper_col).alias(pa_paper_col), pl.col(source_col))
            .filter(pl.col(pa_paper_col).is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=[pa_paper_col, source_col])
        )
        paper_venues = p_clean.join(ps_clean, on=pa_paper_col, how="inner")
    else:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        pa_schema = _require_columns(pa_lf, [pa_paper_col, author_col], table_name="paper_authors")
        pa_names = set(pa_schema.names())
        _require_columns(p_lf, [p_paper_col, year_col, source_col], table_name="papers")
        paper_venues = (
            p_lf.select(
                pl.col(p_paper_col).alias(pa_paper_col),
                pl.col(year_col),
                pl.col(source_col),
            )
            .filter(
                pl.col(pa_paper_col).is_not_null()
                & pl.col(year_col).is_not_null()
                & pl.col(source_col).is_not_null()
            )
            .unique(subset=[pa_paper_col, source_col])
        )

    has_role_col = (
        (senior_position in ("last", "first") and position_col in pa_names)
        or (senior_position == "corresponding" and corresponding_col in pa_names)
    )

    pa_valid = pa_lf.filter(pl.col(pa_paper_col).is_not_null() & pl.col(author_col).is_not_null())
    if senior_position in ("last", "first") and has_role_col:
        pa_dedup = pa_valid.group_by([pa_paper_col, author_col]).agg(
            pl.col(position_col).min().alias("_pos")
        )
    elif senior_position == "corresponding" and has_role_col:
        pa_dedup = pa_valid.group_by([pa_paper_col, author_col]).agg(
            pl.col(corresponding_col).cast(pl.Boolean).any().alias("_corr")
        )
    else:
        pa_dedup = pa_valid.select(pl.col(pa_paper_col), pl.col(author_col)).unique(
            subset=[pa_paper_col, author_col]
        )

    pa_dedup = pa_dedup.with_columns(
        pl.len().over(pa_paper_col).cast(pl.UInt32).alias("_team_n")
    )
    solo_gate = (pl.col("_team_n") > 1) | pl.lit(include_solo)

    if senior_position == "last" and has_role_col:
        pa_roles = pa_dedup.with_columns(
            pl.when(pl.col("_pos").is_not_null())
            .then((pl.col("_pos") == pl.col("_pos").max().over(pa_paper_col)) & solo_gate)
            .otherwise(None)
            .alias("is_senior")
        )
    elif senior_position == "first" and has_role_col:
        pa_roles = pa_dedup.with_columns(
            pl.when(pl.col("_pos").is_not_null())
            .then((pl.col("_pos") == pl.col("_pos").min().over(pa_paper_col)) & solo_gate)
            .otherwise(None)
            .alias("is_senior")
        )
    elif senior_position == "corresponding" and has_role_col:
        pa_roles = pa_dedup.with_columns(
            pl.when(pl.col("_corr").is_not_null())
            .then(pl.col("_corr") & solo_gate)
            .otherwise(None)
            .alias("is_senior")
        )
    else:
        pa_roles = pa_dedup.with_columns(pl.lit(None, dtype=pl.Boolean).alias("is_senior"))

    joined = pa_roles.select(
        pl.col(pa_paper_col),
        pl.col(author_col),
        pl.col("is_senior"),
    ).join(paper_venues, on=pa_paper_col, how="inner")

    if strict_prior_year:
        hist = joined.with_columns(
            pl.col(year_col).cast(pl.Int32).alias("_yr"),
        ).with_columns(
            pl.col("_yr").min().over([author_col, source_col]).alias("_y_any"),
            pl.when(pl.col("is_senior").fill_null(False))
            .then(pl.col("_yr"))
            .otherwise(None)
            .min()
            .over([author_col, source_col])
            .alias("_y_sen"),
        ).with_columns(
            (pl.col("_y_any") < pl.col("_yr")).alias("is_venue_veteran"),
            (pl.col("_y_sen").is_not_null() & (pl.col("_y_sen") < pl.col("_yr"))).alias(
                "_has_prior_sen"
            ),
        )
    else:
        hist = (
            joined.sort([author_col, source_col, year_col, pa_paper_col])
            .with_columns(
                pl.int_range(0, pl.len()).over([author_col, source_col]).alias("_ord")
            )
            .with_columns(
                pl.when(pl.col("is_senior").fill_null(False))
                .then(pl.col("_ord"))
                .otherwise(None)
                .min()
                .over([author_col, source_col])
                .alias("_first_sen_ord")
            )
            .with_columns(
                (pl.col("_ord") > 0).alias("is_venue_veteran"),
                (
                    pl.col("_first_sen_ord").is_not_null()
                    & (pl.col("_first_sen_ord") < pl.col("_ord"))
                ).alias("_has_prior_sen"),
            )
        )

    if has_role_col:
        status_code_expr = (
            pl.when(pl.col("_has_prior_sen"))
            .then(pl.lit(3, dtype=pl.Int8))
            .when(pl.col("is_venue_veteran"))
            .then(pl.lit(2, dtype=pl.Int8))
            .otherwise(pl.lit(1, dtype=pl.Int8))
            .alias("_status_code")
        )
        status_expr = (
            pl.when(pl.col("_status_code") == 3)
            .then(pl.lit("established"))
            .when(pl.col("_status_code") == 2)
            .then(pl.lit("chaperoned"))
            .otherwise(pl.lit("new"))
            .alias("status")
        )
    else:
        status_code_expr = pl.lit(None, dtype=pl.Int8).alias("_status_code")
        status_expr = pl.lit(None, dtype=pl.String).alias("status")

    classified = (
        hist.with_columns(status_code_expr)
        .with_columns(
            status_expr,
            pl.col("is_venue_veteran")
            .sum()
            .over([pa_paper_col, source_col])
            .cast(pl.UInt32)
            .alias("_vet_count"),
            pl.col("is_venue_veteran")
            .cast(pl.Float64)
            .mean()
            .over([pa_paper_col, source_col])
            .alias("venue_veteran_fraction"),
            pl.when(pl.col("is_senior").fill_null(False))
            .then(pl.col("_status_code"))
            .otherwise(None)
            .max()
            .over([pa_paper_col, source_col])
            .alias("_pi_code"),
        )
        .with_columns(
            ((~pl.col("is_venue_veteran")) & (pl.col("_vet_count") > 0)).alias(
                "is_team_chaperoned"
            ),
            (pl.col("_vet_count") > 0).alias("has_venue_veteran"),
            pl.when(pl.col("_pi_code") == 3)
            .then(pl.lit("established"))
            .when(pl.col("_pi_code") == 2)
            .then(pl.lit("chaperoned"))
            .when(pl.col("_pi_code") == 1)
            .then(pl.lit("new"))
            .otherwise(None)
            .alias("pi_status"),
        )
        .with_columns(
            pl.col("is_team_chaperoned")
            .sum()
            .over([pa_paper_col, source_col])
            .cast(pl.UInt32)
            .alias("team_chaperoned_newcomer_count"),
        )
        .with_columns(
            (pl.col("team_chaperoned_newcomer_count") > 0).alias("has_chaperone"),
        )
    )

    if level == "author_paper":
        out = classified.select(
            pl.col(pa_paper_col),
            pl.col(author_col),
            pl.col(source_col),
            pl.col(year_col),
            pl.col("is_senior"),
            pl.col("status"),
            pl.col("is_venue_veteran"),
            pl.col("is_team_chaperoned"),
            pl.col("pi_status"),
            pl.col("has_venue_veteran"),
            pl.col("has_chaperone"),
            pl.col("venue_veteran_fraction"),
            pl.col("team_chaperoned_newcomer_count"),
        )
    else:
        out = classified.group_by([pa_paper_col, source_col, year_col]).agg(
            pl.col("pi_status").first(),
            pl.col("has_venue_veteran").first(),
            pl.col("has_chaperone").first(),
            pl.col("venue_veteran_fraction").first(),
            pl.col("team_chaperoned_newcomer_count").first(),
        )

    return _preserve_frame_type(out, paper_authors, papers, paper_sources, output=output)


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
    """Compute Zeng et al. (2021) team freshness, prior familiarity, and newcomer share in Rust.

    Returns columns ``[paper_id, freshness, prior_familiarity, repeat_pair_share,
    newcomer_share, career_newcomer_fraction, repeat_pair_count, total_pairs, team_size]``.
    """
    core = _get_core()
    pa_paper_col, p_paper_col = resolve_table_cols(
        paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
    )
    p_df = _collect_columns(
        papers,
        [p_paper_col, year_col],
        non_null=[p_paper_col],
        table_name="papers",
    )
    pa_df = _collect_columns(
        paper_authors,
        [pa_paper_col, author_col],
        non_null=[pa_paper_col, author_col],
        table_name="paper_authors",
    )
    focus_series = (
        _extract_id_series(
            focus_paper_ids,
            id_dtype=p_df[p_paper_col].dtype,
            col_name=pa_paper_col,
            param_name="focus_paper_ids",
        )
        if focus_paper_ids is not None
        else None
    )
    tbl = core.team_freshness(
        p_df[p_paper_col],
        p_df[year_col],
        pa_df[pa_paper_col],
        pa_df[author_col],
        focus_paper_ids=focus_series,
        strict_prior_year=strict_prior_year,
        max_team_size=max_team_size,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": pa_paper_col}),
        output,
        inputs=(paper_authors, papers, focus_paper_ids),
    )


def geo_dispersion(
    paper_locations: Frame,
    affiliations: Frame | None = None,
    *,
    remote_threshold_km: float = 10.0,
    remote_mode: RemoteMode = "max",
    earth_radius_km: float = 6371.0088,
    paper_col: str = Cols.PAPER_ID,
    affiliation_col: ColSpec = Cols.AFFILIATION_ID,
    latitude_col: str = Cols.LATITUDE,
    longitude_col: str = Cols.LONGITUDE,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Lin, Frey & Wu (2023) geographic team dispersion and remote indicators in Rust.

    Accepts either:

    - ``(paper_authors, affiliations)``: joins ``latitude`` and ``longitude`` lazily via
      ``affiliation_id`` before collecting; or
    - a single ``paper_locations`` table already containing ``(paper_id, latitude, longitude)``
      with ``affiliations=None``.

    Returns columns ``[paper_id, mean_distance_km, max_distance_km, min_distance_km,
    median_distance_km, is_remote, unique_locations, valid_points]``.
    """
    core = _get_core()
    if affiliations is not None:
        loc_aff_col, aff_aff_col = resolve_table_cols(
            affiliation_col, ("paper_locations", "affiliations"), default=Cols.AFFILIATION_ID
        )
        loc_lf = _to_lazy(paper_locations)
        aff_lf = _to_lazy(affiliations)
        _require_columns(loc_lf, [paper_col, loc_aff_col], table_name="paper_locations")
        _require_columns(
            aff_lf,
            [aff_aff_col, latitude_col, longitude_col],
            table_name="affiliations",
        )
        aff_clean = (
            aff_lf.select(
                pl.col(aff_aff_col).alias("_aff_join"),
                pl.col(latitude_col),
                pl.col(longitude_col),
            )
            .filter(pl.col("_aff_join").is_not_null())
            .unique(subset=["_aff_join"], keep="first")
        )
        df = (
            loc_lf.select(pl.col(paper_col), pl.col(loc_aff_col))
            .filter(pl.col(paper_col).is_not_null())
            .join(
                aff_clean,
                left_on=loc_aff_col,
                right_on="_aff_join",
                how="left",
                maintain_order="left",
            )
            .select(pl.col(paper_col), pl.col(latitude_col), pl.col(longitude_col))
            .collect(engine="streaming")
        )
    else:
        df = _collect_columns(
            paper_locations,
            [paper_col, latitude_col, longitude_col],
            non_null=[paper_col],
            table_name="paper_locations",
        )

    tbl = core.geo_dispersion(
        df[paper_col],
        df[latitude_col],
        df[longitude_col],
        remote_threshold_km=remote_threshold_km,
        remote_mode=remote_mode,
        earth_radius_km=earth_radius_km,
    )
    return finalize_output(
        _to_df(tbl, {"paper_id": paper_col}),
        output,
        inputs=(paper_locations, affiliations),
    )


def chaperone_venue_index(
    paper_authors: Frame,
    papers: Frame,
    *,
    paper_sources: Frame | None = None,
    n_shuffles: int = 100,
    seed: int = 42,
    senior_role: SeniorRole = "last",
    include_solo: bool = True,
    strict_prior_year: bool = True,
    eval_start_year: int | None = None,
    paper_col: ColSpec = Cols.PAPER_ID,
    author_col: str = Cols.AUTHOR_ID,
    year_col: str = Cols.YEAR,
    source_col: str = Cols.SOURCE_ID,
    position_col: str | None = Cols.AUTHOR_POSITION,
    output: OutputPath | None = None,
) -> pl.DataFrame:
    """Compute Sekara et al. (2018) venue-level chaperone effect index $C(v)$ in Rust.

    Returns columns ``[source_id, n_new, n_chaperoned, n_established, observed_ratio,
    null_mean_ratio, null_std_ratio, chaperone_index, chaperoned_share, valid_shuffles]``.
    """
    core = _get_core()
    p_lf = _to_lazy(papers)
    if paper_sources is not None:
        ps_lf = _to_lazy(paper_sources)
        if (isinstance(paper_col, (tuple, list)) and len(paper_col) == 3) or (
            isinstance(paper_col, Mapping) and "paper_sources" in paper_col
        ):
            pa_paper_col, p_paper_col, ps_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers", "paper_sources"), default=Cols.PAPER_ID
            )
        else:
            pa_paper_col, p_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
            )
            ps_names = set(_schema_of(ps_lf).names())
            ps_paper_col = pa_paper_col if pa_paper_col in ps_names else p_paper_col
        _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
        _require_columns(ps_lf, [ps_paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_pv_pid"), pl.col(year_col))
            .filter(pl.col("_pv_pid").is_not_null())
            .unique(subset=["_pv_pid"], keep="last")
        )
        ps_clean = (
            ps_lf.select(pl.col(ps_paper_col).alias("_pv_pid"), pl.col(source_col))
            .filter(pl.col("_pv_pid").is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=["_pv_pid", source_col])
        )
        pv_df = (
            ps_clean.join(p_clean, on="_pv_pid", how="inner")
            .select(pl.col("_pv_pid").alias(pa_paper_col), pl.col(source_col), pl.col(year_col))
            .collect(engine="streaming")
        )
        pv_paper_col = pa_paper_col
    else:
        pa_paper_col, p_paper_col = resolve_table_cols(
            paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
        )
        pv_df = _collect_columns(
            papers,
            [p_paper_col, source_col, year_col],
            non_null=[p_paper_col, source_col],
            table_name="papers",
        )
        pv_paper_col = p_paper_col

    pa_schema = _schema_of(paper_authors)
    use_pos = position_col is not None and position_col in pa_schema
    if use_pos:
        assert position_col is not None
        pa_df = _collect_columns(
            paper_authors,
            [pa_paper_col, author_col, position_col],
            non_null=[pa_paper_col, author_col],
            table_name="paper_authors",
        )
        pos_series: pl.Series | None = (
            None
            if pa_df.height > 0 and pa_df[position_col].null_count() == pa_df.height
            else pa_df[position_col]
        )
    else:
        pa_df = _collect_columns(
            paper_authors,
            [pa_paper_col, author_col],
            non_null=[pa_paper_col, author_col],
            table_name="paper_authors",
        )
        pos_series = None

    tbl = core.chaperone_venue_index(
        pv_df[pv_paper_col],
        pv_df[source_col],
        pv_df[year_col],
        pa_df[pa_paper_col],
        pa_df[author_col],
        pa_author_positions=pos_series,
        n_shuffles=n_shuffles,
        seed=seed,
        senior_role=senior_role,
        include_solo=include_solo,
        strict_prior_year=strict_prior_year,
        eval_start_year=eval_start_year,
    )
    return finalize_output(
        _to_df(tbl, {"venue_id": source_col}),
        output,
        inputs=(paper_authors, papers, paper_sources),
    )


__all__ = [
    "ChaperoneLevel",
    "RemoteMode",
    "SeniorPosition",
    "SeniorRole",
    "chaperone_status",
    "chaperone_venue_index",
    "collaboration_scope",
    "geo_dispersion",
    "team_career_age",
    "team_freshness",
]
