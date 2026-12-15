"""Team composition, mentorship, geography, credit allocation, journal, and group metrics.

Table inputs accept file paths (``.parquet``, ``.csv``, ``.tsv``, ``.ipc``,
``.ndjson``, or globs), Polars ``DataFrame``/``LazyFrame``, ``pandas.DataFrame``,
or ``pyarrow.Table``, with explicit ``*_col`` column names. Multi-table functions
accept ``ColSpec`` (a single column name, a tuple per table, or a ``{table: col}``
mapping). Pass ``output=`` to write results to disk (format inferred from suffix).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    _schema_of,
    _to_df,
    finalize_output,
    resolve_table_cols,
)
from scisci._polars import (
    _preserve_frame_type,
    _require_columns,
    _resolve_metric_col,
    _to_lazy,
)
from scisci.schema import Cols, SchemaValidationError

ChaperoneMode = Literal["author", "paper", "venue"]
TeamGeoMode = Literal["dispersion", "scope"]
CreditMethod = Literal["share", "diffusion"]
SeniorPosition = Literal["last", "first", "corresponding"]
RemoteMode = Literal["max", "mean"]

_VALID_CHAPERONE_LEVELS: frozenset[str] = frozenset({"author", "paper", "venue"})
_VALID_GEO_MODES: frozenset[str] = frozenset({"dispersion", "scope"})
_VALID_CREDIT_METHODS: frozenset[str] = frozenset({"share", "diffusion"})
_VALID_SENIOR_POSITIONS: frozenset[str] = frozenset({"last", "first", "corresponding"})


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
    if senior_position not in _VALID_SENIOR_POSITIONS:
        raise ValueError(
            f"senior_position must be one of {sorted(_VALID_SENIOR_POSITIONS)}, "
            f"got {senior_position!r}"
        )

    if level == "venue":
        if senior_position == "corresponding":
            raise ValueError(
                "senior_position='corresponding' is not supported when level='venue'; "
                "use 'last' or 'first'"
            )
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
            senior_role=senior_position,
            include_solo=include_solo,
            strict_prior_year=strict_prior_year,
            eval_start_year=eval_start_year,
        )
        return finalize_output(
            _to_df(tbl, {"venue_id": source_col}),
            output,
            inputs=(paper_authors, papers, paper_sources),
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

    eff_pos_col = Cols.AUTHOR_POSITION if position_col is None else position_col
    has_role_col = (
        (senior_position in ("last", "first") and eff_pos_col in pa_names)
        or (senior_position == "corresponding" and corresponding_col in pa_names)
    )

    pa_valid = pa_lf.filter(pl.col(pa_paper_col).is_not_null() & pl.col(author_col).is_not_null())
    if senior_position in ("last", "first") and has_role_col:
        pa_dedup = pa_valid.group_by([pa_paper_col, author_col]).agg(
            pl.col(eff_pos_col).min().alias("_pos")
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
        hist = (
            joined.with_columns(pl.col(year_col).cast(pl.Int32).alias("_yr"))
            .with_columns(
                pl.col("_yr").min().over([author_col, source_col]).alias("_y_any"),
                pl.when(pl.col("is_senior").fill_null(False))
                .then(pl.col("_yr"))
                .otherwise(None)
                .min()
                .over([author_col, source_col])
                .alias("_y_sen"),
            )
            .with_columns(
                (pl.col("_y_any") < pl.col("_yr")).alias("is_venue_veteran"),
                (pl.col("_y_sen").is_not_null() & (pl.col("_y_sen") < pl.col("_yr"))).alias(
                    "_has_prior_sen"
                ),
            )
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

    if level == "author":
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
        core = _get_core()
        if affiliations is not None:
            loc_aff_col, aff_aff_col = resolve_table_cols(
                affiliation_col, ("paper_locations", "affiliations"), default=Cols.AFFILIATION_ID
            )
            loc_lf = _to_lazy(paper_table)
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
                paper_table,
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
            inputs=(paper_table, affiliations),
        )

    pa_lf = _to_lazy(paper_table)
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
    return _preserve_frame_type(out, paper_table, affiliations, output=output)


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

    core = _get_core()
    if method == "diffusion":
        if papers is not None:
            pa_paper_col, p_paper_col = resolve_table_cols(
                paper_col, ("paper_authors", "papers"), default=Cols.PAPER_ID
            )
        else:
            (pa_paper_col,) = resolve_table_cols(
                paper_col, ("paper_authors",), default=Cols.PAPER_ID
            )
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

        tbl, meta_raw = core.diffusion_of_scientific_credit(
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
        meta: ConvergenceMeta = {
            "converged": bool(meta_raw["converged"]),
            "iterations": int(meta_raw["iterations"]),
        }
        if return_meta:
            return finalize_output((df, meta), output, inputs=(paper_refs, paper_authors, papers))
        return finalize_output(df, output, inputs=(paper_refs, paper_authors, papers))

    if focus_paper_ids is None:
        raise ValueError("focus_paper_ids is required when method='share'")

    if temporal:
        if papers is None:
            raise ValueError("papers is required when method='share' and temporal=True")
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


def _journal_productivity_lf(
    src_lf: pl.LazyFrame,
    *,
    source_col: str,
    paper_col: str,
) -> pl.LazyFrame:
    _require_columns(src_lf, [source_col, paper_col], table_name="paper_sources")
    return (
        src_lf.select(pl.col(source_col), pl.col(paper_col))
        .filter(pl.col(source_col).is_not_null() & pl.col(paper_col).is_not_null())
        .group_by(source_col)
        .agg(pl.col(paper_col).n_unique().cast(pl.UInt32).alias(Cols.PRODUCTIVITY))
    )


def _journal_yearly_productivity_lf(
    p_lf: pl.LazyFrame,
    ps_lf: pl.LazyFrame | None,
    *,
    source_col: str,
    paper_col: ColSpec,
    year_col: str,
) -> pl.LazyFrame:
    if ps_lf is not None:
        p_paper_col, ps_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_sources"), default=Cols.PAPER_ID
        )
        _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
        _require_columns(ps_lf, [ps_paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(year_col))
            .filter(pl.col("_p_join").is_not_null() & pl.col(year_col).is_not_null())
            .unique(subset=["_p_join"])
        )
        ps_clean = (
            ps_lf.select(pl.col(ps_paper_col).alias("_ps_pid"), pl.col(source_col))
            .filter(pl.col("_ps_pid").is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=["_ps_pid", source_col])
        )
        joined = ps_clean.join(p_clean, left_on="_ps_pid", right_on="_p_join", how="inner")
        count_col = "_ps_pid"
    else:
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        _require_columns(p_lf, [p_paper_col, year_col, source_col], table_name="papers")
        joined = p_lf.select(
            pl.col(p_paper_col), pl.col(source_col), pl.col(year_col)
        ).filter(
            pl.col(p_paper_col).is_not_null()
            & pl.col(source_col).is_not_null()
            & pl.col(year_col).is_not_null()
        )
        count_col = p_paper_col

    return joined.group_by([source_col, year_col]).agg(
        pl.col(count_col).n_unique().cast(pl.UInt32).alias("yearly_productivity")
    )


def _journal_impact_factor_lf(
    p_lf: pl.LazyFrame,
    refs_lf: pl.LazyFrame,
    ps_lf: pl.LazyFrame | None,
    *,
    window: int,
    include_publication_year: bool,
    citable_doc_types: Sequence[str] | None,
    eval_years: Sequence[int] | None,
    source_col: str,
    paper_col: ColSpec,
    year_col: str,
    doc_type_col: str,
    citing_col: str,
    cited_col: str,
    citing_year_col: str,
    cited_year_col: str,
) -> pl.LazyFrame:
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    if ps_lf is not None:
        p_paper_col, ps_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_sources"), default=Cols.PAPER_ID
        )
    else:
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        ps_paper_col = p_paper_col

    p_schema = _require_columns(p_lf, [p_paper_col, year_col], table_name="papers")
    refs_schema = _require_columns(refs_lf, [citing_col, cited_col], table_name="paper_refs")
    p_names = set(p_schema.names())
    refs_names = set(refs_schema.names())

    if citable_doc_types is not None:
        _require_columns(p_lf, [doc_type_col], table_name="papers")

    p_base_cols = [pl.col(p_paper_col), pl.col(year_col).cast(pl.Int32).alias("_pyear")]
    if citable_doc_types is not None:
        p_base_cols.append(pl.col(doc_type_col).alias("_doc_type"))

    if ps_lf is not None:
        _require_columns(ps_lf, [ps_paper_col, source_col], table_name="paper_sources")
        p_unique = (
            p_lf.select(p_base_cols)
            .filter(pl.col(p_paper_col).is_not_null() & pl.col("_pyear").is_not_null())
            .unique(subset=[p_paper_col])
        )
        ps_unique = (
            ps_lf.select(pl.col(ps_paper_col).alias(p_paper_col), pl.col(source_col))
            .filter(pl.col(p_paper_col).is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=[p_paper_col, source_col])
        )
        venue_papers = p_unique.join(ps_unique, on=p_paper_col, how="inner")
    else:
        if source_col not in p_names:
            raise SchemaValidationError(
                f"Table 'papers' missing '{source_col}' and no paper_sources table provided"
            )
        p_base_cols.append(pl.col(source_col))
        venue_papers = (
            p_lf.select(p_base_cols)
            .filter(
                pl.col(p_paper_col).is_not_null()
                & pl.col("_pyear").is_not_null()
                & pl.col(source_col).is_not_null()
            )
            .unique(subset=[p_paper_col, source_col])
        )

    min_lag = 0 if include_publication_year else 1
    has_citing_yr = citing_year_col in refs_names
    has_cited_yr = cited_year_col in refs_names

    edge_select: list[pl.Expr] = [
        pl.col(citing_col).alias("_citing"),
        pl.col(cited_col).alias("_cited"),
    ]
    if has_citing_yr:
        edge_select.append(pl.col(citing_year_col).cast(pl.Int32).alias("_citing_year"))
    if has_cited_yr:
        edge_select.append(pl.col(cited_year_col).cast(pl.Int32).alias("_cited_year"))

    edges = (
        refs_lf.select(edge_select)
        .filter(
            pl.col("_citing").is_not_null()
            & pl.col("_cited").is_not_null()
            & (pl.col("_citing") != pl.col("_cited"))
        )
        .unique(subset=["_citing", "_cited"])
    )

    all_paper_years = (
        p_lf.select(
            pl.col(p_paper_col).alias("_ypid"),
            pl.col(year_col).cast(pl.Int32).alias("_yr"),
        )
        .filter(pl.col("_ypid").is_not_null() & pl.col("_yr").is_not_null())
        .unique(subset=["_ypid"])
    )

    if not has_citing_yr:
        edges = edges.join(
            all_paper_years.rename({"_yr": "_citing_year"}),
            left_on="_citing",
            right_on="_ypid",
            how="left",
        )
    if not has_cited_yr:
        edges = edges.join(
            all_paper_years.rename({"_yr": "_cited_year"}),
            left_on="_cited",
            right_on="_ypid",
            how="left",
        )

    cited_sources = venue_papers.select(
        pl.col(p_paper_col).alias("_cited_pid"),
        pl.col(source_col),
    ).unique(subset=["_cited_pid", source_col])

    window_edges = (
        edges.filter(
            pl.col("_citing_year").is_not_null()
            & pl.col("_cited_year").is_not_null()
            & (pl.col("_citing_year") - pl.col("_cited_year")).is_between(
                min_lag, window, closed="both"
            )
        )
        .join(cited_sources, left_on="_cited", right_on="_cited_pid", how="inner")
    )

    numer = (
        window_edges.group_by([source_col, "_citing_year"])
        .agg(pl.len().cast(pl.UInt64).alias("citations"))
        .rename({"_citing_year": "_eval_year"})
    )

    citable = venue_papers
    if citable_doc_types is not None:
        citable = citable.filter(pl.col("_doc_type").is_in(list(citable_doc_types)))

    yearly_pubs = citable.group_by([source_col, "_pyear"]).agg(
        pl.col(p_paper_col).n_unique().cast(pl.UInt64).alias("_n_pubs")
    )

    shifted_frames = [
        yearly_pubs.select(
            pl.col(source_col),
            (pl.col("_pyear") + d).cast(pl.Int32).alias("_eval_year"),
            pl.col("_n_pubs"),
        )
        for d in range(min_lag, window + 1)
    ]
    denom = (
        pl.concat(shifted_frames, how="vertical")
        .group_by([source_col, "_eval_year"])
        .agg(pl.col("_n_pubs").sum().cast(pl.UInt64).alias("publications"))
    )

    if eval_years is not None:
        eval_list = [int(y) for y in eval_years]
        denom = denom.filter(pl.col("_eval_year").is_in(eval_list))
        numer = numer.filter(pl.col("_eval_year").is_in(eval_list))
    else:
        max_yr_lf = all_paper_years.select(pl.col("_yr").max().alias("_max_yr"))
        denom = (
            denom.join(max_yr_lf, how="cross")
            .filter(pl.col("_max_yr").is_not_null() & (pl.col("_eval_year") <= pl.col("_max_yr")))
            .drop("_max_yr")
        )

    if citable_doc_types is not None:
        combined = denom.join(
            numer, on=[source_col, "_eval_year"], how="full", coalesce=True
        )
    else:
        combined = denom.join(numer, on=[source_col, "_eval_year"], how="left")

    year_dtype = p_schema[year_col]
    return (
        combined.with_columns(
            pl.col("citations").fill_null(0).cast(pl.UInt64),
            pl.col("publications").fill_null(0).cast(pl.UInt64),
        )
        .with_columns(
            pl.when(pl.col("publications") > 0)
            .then(pl.col("citations").cast(pl.Float64) / pl.col("publications").cast(pl.Float64))
            .otherwise(None)
            .alias("impact_factor")
        )
        .select(
            pl.col(source_col),
            pl.col("_eval_year").cast(year_dtype).alias(year_col),
            pl.col("impact_factor"),
            pl.col("citations"),
            pl.col("publications"),
        )
    )


def _journal_h_index_df(
    p_lf: pl.LazyFrame,
    ps_lf: pl.LazyFrame | None,
    *,
    source_col: str,
    paper_col: ColSpec,
    citation_col: str,
) -> pl.DataFrame:
    core = _get_core()
    p_schema = _schema_of(p_lf)
    resolved_cit = _resolve_metric_col(p_schema, citation_col, table_name="papers")

    if ps_lf is not None:
        p_paper_col, ps_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_sources"), default=Cols.PAPER_ID
        )
        _require_columns(p_lf, [p_paper_col], table_name="papers")
        _require_columns(ps_lf, [ps_paper_col, source_col], table_name="paper_sources")
        p_clean = (
            p_lf.select(pl.col(p_paper_col).alias("_p_join"), pl.col(resolved_cit).alias("_cit"))
            .filter(pl.col("_p_join").is_not_null())
            .unique(subset=["_p_join"], keep="last")
        )
        ps_clean = (
            ps_lf.select(pl.col(ps_paper_col).alias("_ps_join"), pl.col(source_col))
            .filter(pl.col("_ps_join").is_not_null() & pl.col(source_col).is_not_null())
            .unique(subset=["_ps_join", source_col])
        )
        df = (
            ps_clean.join(p_clean, left_on="_ps_join", right_on="_p_join", how="inner")
            .select(pl.col(source_col), pl.col("_cit"))
            .collect(engine="streaming")
        )
    else:
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        _require_columns(p_lf, [source_col], table_name="papers")
        if p_paper_col in p_schema:
            df = (
                p_lf.select(
                    pl.col(source_col),
                    pl.col(p_paper_col),
                    pl.col(resolved_cit).alias("_cit"),
                )
                .filter(pl.col(source_col).is_not_null() & pl.col(p_paper_col).is_not_null())
                .unique(subset=[source_col, p_paper_col], keep="last")
                .select(pl.col(source_col), pl.col("_cit"))
                .collect(engine="streaming")
            )
        else:
            df = (
                p_lf.select(pl.col(source_col), pl.col(resolved_cit).alias("_cit"))
                .filter(pl.col(source_col).is_not_null())
                .collect(engine="streaming")
            )

    tbl = core.compute_h_index(df[source_col], df["_cit"])
    return _to_df(tbl, {"entity_id": source_col})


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
        jyp_lf = _journal_yearly_productivity_lf(
            p_lf,
            ps_lf,
            source_col=source_col,
            paper_col=paper_col,
            year_col=year_col,
        )
        if refs_lf is not None:
            jif_lf = _journal_impact_factor_lf(
                p_lf,
                refs_lf,
                ps_lf,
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
        _, ps_paper_col = resolve_table_cols(
            paper_col, ("papers", "paper_sources"), default=Cols.PAPER_ID
        )
        prod_df = _journal_productivity_lf(
            ps_lf, source_col=source_col, paper_col=ps_paper_col
        ).collect(engine="streaming")
    else:
        (p_paper_col,) = resolve_table_cols(paper_col, ("papers",), default=Cols.PAPER_ID)
        prod_df = _journal_productivity_lf(
            p_lf, source_col=source_col, paper_col=p_paper_col
        ).collect(engine="streaming")

    p_names = set(_schema_of(p_lf).names())
    has_cit = citation_col in p_names or (
        citation_col == "citation_count" and Cols.CITED_BY_COUNT in p_names
    )
    summary = prod_df
    if has_cit:
        h_df = _journal_h_index_df(
            p_lf,
            ps_lf,
            source_col=source_col,
            paper_col=paper_col,
            citation_col=citation_col,
        )
        summary = summary.join(h_df, on=source_col, how="full", coalesce=True)

    if refs_lf is not None:
        jif_df = _journal_impact_factor_lf(
            p_lf,
            refs_lf,
            ps_lf,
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
    pm_paper_col, ent_paper_col = resolve_table_cols(
        paper_col, ("papers_with_metrics", "entity_table"), default=Cols.PAPER_ID
    )
    pm_lf = _to_lazy(papers_with_metrics)
    ent_lf = _to_lazy(entity_table)

    pm_schema = _require_columns(pm_lf, [pm_paper_col], table_name="papers_with_metrics")
    _require_columns(ent_lf, [ent_paper_col, group_col], table_name="entity_table")

    pm_names = set(pm_schema.names())
    has_norm = normalized_col is not None and normalized_col in pm_names
    has_pct = percentile_col is not None and percentile_col in pm_names

    if hit_cols is None:
        resolved_hits = [c for c in pm_schema.names() if c.startswith("hit_")]
    else:
        resolved_hits = list(dict.fromkeys(hit_cols))
        missing_hits = [c for c in resolved_hits if c not in pm_names]
        if missing_hits:
            raise SchemaValidationError(
                f"Table 'papers_with_metrics' missing hit column(s): {missing_hits} "
                f"(available: {sorted(pm_names)})"
            )

    if not has_norm and not has_pct and not resolved_hits:
        raise SchemaValidationError(
            "papers_with_metrics must contain at least one impact metric column "
            f"({normalized_col!r}, {percentile_col!r}, or 'hit_*'; available: {sorted(pm_names)})"
        )

    paper_aggs: list[pl.Expr] = []
    if has_norm:
        assert normalized_col is not None
        paper_aggs.append(pl.col(normalized_col).cast(pl.Float64).mean().alias("_norm"))
    if has_pct:
        assert percentile_col is not None
        paper_aggs.append(pl.col(percentile_col).cast(pl.Float64).mean().alias("_pct"))
    for idx, hcol in enumerate(resolved_hits):
        paper_aggs.append(pl.col(hcol).cast(pl.Float64).mean().alias(f"_hit_{idx}"))

    paper_metrics = (
        pm_lf.filter(pl.col(pm_paper_col).is_not_null())
        .group_by(pm_paper_col)
        .agg(paper_aggs)
    )

    entities = (
        ent_lf.select(pl.col(ent_paper_col).alias("_ent_pid"), pl.col(group_col))
        .filter(pl.col("_ent_pid").is_not_null() & pl.col(group_col).is_not_null())
        .unique(subset=["_ent_pid", group_col])
    )
    if fractional_credit:
        entities = entities.with_columns(
            (1.0 / pl.len().over("_ent_pid").cast(pl.Float64)).alias("_w")
        )
    else:
        entities = entities.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("_w"))

    joined = entities.join(
        paper_metrics, left_on="_ent_pid", right_on=pm_paper_col, how="inner"
    )

    def _weighted_mean(val_col: str, alias: str) -> pl.Expr:
        valid = pl.col(val_col).is_not_null()
        w_sum = pl.when(valid).then(pl.col("_w")).otherwise(0.0).sum()
        wv_sum = pl.when(valid).then(pl.col("_w") * pl.col(val_col)).otherwise(0.0).sum()
        return pl.when(w_sum > 0.0).then(wv_sum / w_sum).otherwise(None).alias(alias)

    summary_aggs: list[pl.Expr] = []
    if fractional_credit:
        summary_aggs.append(pl.col("_w").sum().alias("pub_count"))
    else:
        summary_aggs.append(pl.len().cast(pl.UInt32).alias("pub_count"))

    if has_norm:
        summary_aggs.append(_weighted_mean("_norm", "mncs"))
    if has_pct:
        summary_aggs.append(_weighted_mean("_pct", "mean_percentile"))

    for idx, hcol in enumerate(resolved_hits):
        suffix = hcol[4:] if hcol.startswith("hit_") else hcol
        val_name = f"_hit_{idx}"
        valid = pl.col(val_name).is_not_null()
        summary_aggs.append(
            pl.when(valid)
            .then(pl.col("_w") * pl.col(val_name))
            .otherwise(0.0)
            .sum()
            .alias(f"hit_count_{suffix}")
        )
        summary_aggs.append(_weighted_mean(val_name, f"pp_top_{suffix}"))

    out = joined.group_by(group_col).agg(summary_aggs)
    return _preserve_frame_type(out, papers_with_metrics, entity_table, output=output)


__all__ = [
    "ChaperoneMode",
    "CreditMethod",
    "RemoteMode",
    "SeniorPosition",
    "TeamGeoMode",
    "chaperone",
    "credit",
    "group_impact",
    "journal_metrics",
    "team_age",
    "team_freshness",
    "team_geo",
]
