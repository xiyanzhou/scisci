"""Abstract base class (`BibDatabase`) and lazy Polars preprocessing pipelines for `scisci`.

Every equal-peer datasource (`SciSciNetV2`, `OpenAlex`, `SemanticScholar`, `PubMed`,
`WOS`, and `CustomDataset`) inherits from :class:`BibDatabase`. All table accessors
and preprocessing methods return :class:`polars.LazyFrame` objects suitable for
streaming execution (`collect(engine="streaming")` / `sink_parquet`) with zero
eager full-table materialization.
"""

from __future__ import annotations

import copy
import inspect
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import polars as pl

from scisci.filters import AndFilter, Filter
from scisci.schema import Cols, ColumnMapping, SchemaValidationError, TableName

PathLikeStr = str | os.PathLike[str]
RefFilterMode = Literal["both", "citing", "cited", "either"]
HitTiePolicy = Literal["inclusive", "fractional"]
EgoDirection = Literal["both", "out", "in"]

_VALID_REF_FILTER_MODES: frozenset[str] = frozenset({"both", "citing", "cited", "either"})
_HORIZON_COL_RE = re.compile(r"^c(\d+)$", flags=re.IGNORECASE)
_EXPLODE_HAS_EMPTY_AS_NULL: bool = (
    "empty_as_null" in inspect.signature(pl.LazyFrame.explode).parameters
)

# Tables whose rows are scoped to individual publications and therefore lazily
# semi-joined against filtered `papers` when a global `Filter` is active.
DEFAULT_PAPER_SCOPED_TABLES: frozenset[str] = frozenset(
    {
        str(TableName.PAPER_AUTHOR_AFFILIATION),
        str(TableName.PAPER_FIELDS),
        str(TableName.PAPER_SOURCES),
        str(TableName.PAPER_DETAILS),
        str(TableName.PAPER_ABSTRACTS),
        str(TableName.PAPER_EXTERNAL_IDS),
        str(TableName.NORMALIZED_CITATIONS),
        str(TableName.HIT_PAPERS),
        str(TableName.LINK_NIH),
        str(TableName.NIH_METADATA),
        str(TableName.LINK_NSF),
        str(TableName.NSF_METADATA),
        str(TableName.LINK_PATENTS),
        str(TableName.LINK_CLINICALTRIALS),
        str(TableName.CLINICALTRIALS_METADATA),
        str(TableName.LINK_NEWSFEED),
        str(TableName.NEWSFEED_METADATA),
        str(TableName.LINK_TWITTER),
        str(TableName.LINK_NOBELLAUREATES),
        # Extended optional paper-keyed tables across peers
        "paper_grants",
        "authors_paperid",
        "icite_metadata",
        "tldrs",
        "paper_ids",
    }
)


def explode_lazy(
    lf: pl.LazyFrame,
    columns: str | Sequence[str],
    *,
    empty_as_null: bool = False,
    keep_nulls: bool = True,
) -> pl.LazyFrame:
    """Version-safe wrapper around :meth:`polars.LazyFrame.explode`.

    Polars 2.x changed the default of ``empty_as_null`` to ``False``. Passing
    ``empty_as_null=True`` explicitly preserves parent rows whose list column is
    empty (e.g., an OpenAlex author with ``institutions=[]`` emitting a single
    row with ``affiliation_id=null``).
    """
    if _EXPLODE_HAS_EMPTY_AS_NULL:
        return lf.explode(columns, empty_as_null=empty_as_null, keep_nulls=keep_nulls)
    return lf.explode(columns)


def parse_date_expr(col: str | pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Convert a string, datetime, or date column lazily into canonical :class:`polars.Date`."""
    expr = pl.col(col) if isinstance(col, str) else col
    if dtype == pl.Date:
        return expr
    if isinstance(dtype, pl.Datetime):
        return expr.dt.date()
    if dtype == pl.String:
        return (
            expr.str.strip_chars()
            .str.slice(0, 10)
            .str.to_date("%Y-%m-%d", strict=False)
        )
    return expr.cast(pl.Date, strict=False)


def scan_parquet_source(
    source: PathLikeStr | Sequence[PathLikeStr],
    *,
    hive_partitioning: bool = False,
    **kwargs: Any,
) -> pl.LazyFrame:
    """Lazily scan one or more Parquet files, directories, or glob patterns."""
    if isinstance(source, (str, os.PathLike)):
        target: Any = os.fspath(source)
    else:
        items = [os.fspath(p) for p in source]
        if not items:
            raise FileNotFoundError("Cannot scan empty sequence of Parquet paths")
        target = items[0] if len(items) == 1 else items
    return pl.scan_parquet(target, hive_partitioning=hive_partitioning, **kwargs)


def collect_file_stats(paths: Sequence[Path]) -> tuple[list[str], int]:
    """Return sorted path strings and total on-disk byte size without reading file contents."""
    existing = sorted(p for p in paths if p.exists() and p.is_file())
    total_bytes = sum(p.stat().st_size for p in existing)
    return [str(p) for p in existing], total_bytes


def format_hit_col_name(percentile: float) -> str:
    """Format a top-percentile threshold (e.g., ``0.01`` -> ``'hit_1pct'``)."""
    pct = percentile * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return f"hit_{rounded}pct"
    return f"hit_{pct:g}pct"


def get_rust_core() -> Any | None:
    """Attempt to import compiled Rust extension `scisci._core`, returning ``None`` if absent."""
    try:
        from scisci import _core
    except ImportError:
        return None
    return _core


class BibDatabase(ABC):
    """Abstract base class for all equal-peer bibliometric datasources in `scisci`.

    Provides an immutable, 100% lazy Polars :class:`polars.LazyFrame` interface
    supporting streaming execution (`collect(engine="streaming")` / `sink_parquet`),
    predicate pushdown via composable :class:`scisci.filters.Filter` views
    (:meth:`filter`), and built-in bibliometric preprocessing pipelines.
    """

    datasource_name: ClassVar[str] = "custom"

    def __init__(
        self,
        path: PathLikeStr | None = None,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
    ) -> None:
        if ref_filter_mode not in _VALID_REF_FILTER_MODES:
            raise ValueError(
                f"ref_filter_mode must be one of {sorted(_VALID_REF_FILTER_MODES)}, "
                f"got {ref_filter_mode!r}"
            )
        self.path: Path | None = Path(path) if path is not None else None
        self.filters: Filter | None = filters
        self.canonical: bool = canonical
        self.ref_filter_mode: RefFilterMode = ref_filter_mode

    def filter(self, flt: Filter | None, *, replace: bool = False) -> Self:
        """Return a new immutable dataset view with ``flt`` combined (or replaced)."""
        clone = copy.copy(self)
        if replace or self.filters is None or flt is None:
            clone.filters = flt
        else:
            clone.filters = self.filters & flt
        return clone

    def with_filter(self, flt: Filter | None, *, replace: bool = False) -> Self:
        """Alias for :meth:`filter` returning a new filtered dataset view."""
        return self.filter(flt, replace=replace)

    # ------------------------------------------------------------------
    # Subclass extension hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def available_tables(self) -> list[str]:
        """Return sorted names of logical tables available in this datasource without scanning data."""

    @abstractmethod
    def _scan_table(self, name: str) -> pl.LazyFrame:
        """Scan logical table ``name`` lazily (before applying global ``self.filters``)."""

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        """Return raw->canonical :class:`ColumnMapping` when ``canonical=False``, else ``None``."""
        return None

    def _table_files(self, name: str) -> list[Path]:
        """Return backing files for table ``name`` (used by :meth:`describe`), if file-backed."""
        return []

    def _paper_scoped_tables(self) -> frozenset[str]:
        """Return table names lazily semi-joined on ``paper_id`` when ``self.filters`` is set."""
        return DEFAULT_PAPER_SCOPED_TABLES

    def has_table(self, name: TableName | str) -> bool:
        """Return ``True`` if logical table ``name`` is available in this datasource."""
        return str(name) in set(self.available_tables())

    # ------------------------------------------------------------------
    # Column resolution helpers (canonical or raw)
    # ------------------------------------------------------------------

    def _col(self, table: str, canonical_col: str) -> str:
        if self.canonical:
            return canonical_col
        mapping = self._table_column_mapping(table)
        return mapping.resolve_column(canonical_col) if mapping is not None else canonical_col

    def _paper_id_col(self, table: str = str(TableName.PAPERS)) -> str:
        return self._col(table, Cols.PAPER_ID)

    def _ref_cols(self) -> tuple[str, str]:
        return (
            self._col(str(TableName.PAPER_REFS), Cols.CITING_PAPER_ID),
            self._col(str(TableName.PAPER_REFS), Cols.CITED_PAPER_ID),
        )

    # ------------------------------------------------------------------
    # Generic table loader with automatic Filter pushdown & semi-joins
    # ------------------------------------------------------------------

    def _apply_papers_filter(self, lf: pl.LazyFrame, flt: Filter) -> pl.LazyFrame:
        """Push paper-level filter clauses onto ``papers`` and semi-join cross-table clauses."""
        clauses: tuple[Filter, ...] = (
            flt.children if isinstance(flt, AndFilter) else (flt,)
        )
        mapping = self._table_column_mapping(str(TableName.PAPERS))
        paper_cols = set(lf.collect_schema().names())
        paper_pid = self._paper_id_col(str(TableName.PAPERS))

        for clause in clauses:
            req = clause.required_columns()
            resolved = (
                {mapping.resolve_column(c) for c in req}
                if mapping is not None
                else set(req)
            )
            if resolved and resolved <= paper_cols:
                lf = clause.apply(lf, mapping=mapping)
            elif req == {Cols.FIELD_ID} and self.has_table(TableName.PAPER_FIELDS):
                pf_lf = self._scan_table(str(TableName.PAPER_FIELDS))
                pf_map = self._table_column_mapping(str(TableName.PAPER_FIELDS))
                pf_pid = self._paper_id_col(str(TableName.PAPER_FIELDS))
                matched = (
                    clause.apply(pf_lf, mapping=pf_map)
                    .select(pl.col(pf_pid).alias(paper_pid))
                    .unique()
                )
                lf = lf.join(matched, on=paper_pid, how="semi")
            elif req == {Cols.SOURCE_ID} and self.has_table(TableName.PAPER_SOURCES):
                ps_lf = self._scan_table(str(TableName.PAPER_SOURCES))
                ps_map = self._table_column_mapping(str(TableName.PAPER_SOURCES))
                ps_pid = self._paper_id_col(str(TableName.PAPER_SOURCES))
                matched = (
                    clause.apply(ps_lf, mapping=ps_map)
                    .select(pl.col(ps_pid).alias(paper_pid))
                    .unique()
                )
                lf = lf.join(matched, on=paper_pid, how="semi")
            elif req == {Cols.ABSTRACT} and self.has_table(TableName.PAPER_ABSTRACTS):
                pa_lf = self._scan_table(str(TableName.PAPER_ABSTRACTS))
                pa_map = self._table_column_mapping(str(TableName.PAPER_ABSTRACTS))
                pa_pid = self._paper_id_col(str(TableName.PAPER_ABSTRACTS))
                matched = (
                    clause.apply(pa_lf, mapping=pa_map)
                    .select(pl.col(pa_pid).alias(paper_pid))
                    .unique()
                )
                lf = lf.join(matched, on=paper_pid, how="semi")
            else:
                lf = clause.apply(lf, mapping=mapping)

        return lf

    def _filtered_paper_ids(self) -> pl.LazyFrame:
        """Return a 1-column LazyFrame of filtered paper IDs for lazy relational semi-joins."""
        paper_pid = self._paper_id_col(str(TableName.PAPERS))
        return self.table(TableName.PAPERS, apply_filters=True).select(pl.col(paper_pid))

    def table(self, name: TableName | str, *, apply_filters: bool = True) -> pl.LazyFrame:
        """Load logical table ``name`` as a :class:`polars.LazyFrame`.

        When ``apply_filters=True`` and :attr:`filters` is set:
        - Filters on ``papers`` compile into Polars expressions pushed down to scans
          (with automatic lazy semi-joins for cross-table `field`/`source`/`abstract` clauses).
        - Filters on ``paper_refs`` apply lazy semi-joins honoring :attr:`ref_filter_mode`.
        - Filters on paper-scoped relational tables (`paa`, `paper_fields`, `paper_sources`,
          `paper_details`, `paper_abstracts`, linkages, etc.) apply a lazy semi-join on
          ``paper_id``.
        """
        key = str(name)
        lf = self._scan_table(key)
        if not apply_filters or self.filters is None:
            return lf

        if key == str(TableName.PAPERS):
            return self._apply_papers_filter(lf, self.filters)

        if key == str(TableName.PAPER_REFS):
            if not self.has_table(TableName.PAPERS):
                return lf
            valid_ids = self._filtered_paper_ids()
            paper_pid = self._paper_id_col(str(TableName.PAPERS))
            citing_col, cited_col = self._ref_cols()
            if self.ref_filter_mode == "both":
                return lf.join(
                    valid_ids, left_on=citing_col, right_on=paper_pid, how="semi"
                ).join(
                    valid_ids, left_on=cited_col, right_on=paper_pid, how="semi"
                )
            if self.ref_filter_mode == "citing":
                return lf.join(valid_ids, left_on=citing_col, right_on=paper_pid, how="semi")
            if self.ref_filter_mode == "cited":
                return lf.join(valid_ids, left_on=cited_col, right_on=paper_pid, how="semi")
            # "either": disjoint union avoids requiring unique() over unhashable list columns.
            in_citing = lf.join(valid_ids, left_on=citing_col, right_on=paper_pid, how="semi")
            in_cited_only = lf.join(
                valid_ids, left_on=cited_col, right_on=paper_pid, how="semi"
            ).join(valid_ids, left_on=citing_col, right_on=paper_pid, how="anti")
            return pl.concat([in_citing, in_cited_only], how="vertical")

        if key in self._paper_scoped_tables() and self.has_table(TableName.PAPERS):
            table_pid = self._paper_id_col(key)
            if table_pid in lf.collect_schema().names():
                valid_ids = self._filtered_paper_ids()
                paper_pid = self._paper_id_col(str(TableName.PAPERS))
                return lf.join(valid_ids, left_on=table_pid, right_on=paper_pid, how="semi")

        return lf

    # ------------------------------------------------------------------
    # Standard lazy table properties across all 6 equal peers
    # ------------------------------------------------------------------

    @property
    def papers(self) -> pl.LazyFrame:
        """Core publication records table."""
        return self.table(TableName.PAPERS)

    @property
    def paper_refs(self) -> pl.LazyFrame:
        """Directed citation edges (`citing_paper_id` -> `cited_paper_id`)."""
        return self.table(TableName.PAPER_REFS)

    @property
    def paper_author_affiliation(self) -> pl.LazyFrame:
        """Paper-author-affiliation incidence table."""
        return self.table(TableName.PAPER_AUTHOR_AFFILIATION)

    @property
    def paa(self) -> pl.LazyFrame:
        """Short alias for :attr:`paper_author_affiliation`."""
        return self.paper_author_affiliation

    @property
    def authors(self) -> pl.LazyFrame:
        """Disambiguated author entity table."""
        return self.table(TableName.AUTHORS)

    @property
    def affiliations(self) -> pl.LazyFrame:
        """Institutional affiliation entity table."""
        return self.table(TableName.AFFILIATIONS)

    @property
    def affiliation_associations(self) -> pl.LazyFrame:
        """Parent/child/related affiliation hierarchy table."""
        return self.table(TableName.AFFILIATION_ASSOCIATIONS)

    @property
    def sources(self) -> pl.LazyFrame:
        """Publication venue (journals, conferences, repositories) table."""
        return self.table(TableName.SOURCES)

    @property
    def journals(self) -> pl.LazyFrame:
        """Alias for :attr:`sources`."""
        return self.sources

    @property
    def fields(self) -> pl.LazyFrame:
        """Field / topic taxonomy table."""
        return self.table(TableName.FIELDS)

    @property
    def paper_fields(self) -> pl.LazyFrame:
        """Paper-to-field/topic assignment table."""
        return self.table(TableName.PAPER_FIELDS)

    @property
    def paper_sources(self) -> pl.LazyFrame:
        """Paper-to-venue assignment table."""
        return self.table(TableName.PAPER_SOURCES)

    @property
    def paper_details(self) -> pl.LazyFrame:
        """Extended bibliographic details (volume, issue, pages, etc.)."""
        return self.table(TableName.PAPER_DETAILS)

    @property
    def paper_abstracts(self) -> pl.LazyFrame:
        """Paper titles and abstracts table."""
        return self.table(TableName.PAPER_ABSTRACTS)

    @property
    def paper_external_ids(self) -> pl.LazyFrame:
        """Crosswalk between canonical paper IDs and external identifiers."""
        return self.table(TableName.PAPER_EXTERNAL_IDS)

    @property
    def funders(self) -> pl.LazyFrame:
        """Research funding agencies table."""
        return self.table(TableName.FUNDERS)

    # ------------------------------------------------------------------
    # Built-in streaming Polars preprocessing pipelines
    # ------------------------------------------------------------------

    def remove_self_citations(
        self,
        paper_refs: pl.LazyFrame | None = None,
        paa: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily remove direct self-loops and author self-citations from citation edges.

        An edge ``(u -> v)`` is removed if ``u == v`` or if ``u`` and ``v`` share at
        least one non-null ``author_id`` in ``paa``. Uses a semi-join against unique
        ``(paper_id, author_id)`` pairs to avoid quadratic team-size Cartesian blowups.
        """
        refs_lf = self.paper_refs if paper_refs is None else paper_refs
        paa_lf = self.paper_author_affiliation if paa is None else paa

        refs_cols = refs_lf.collect_schema().names()
        paa_cols = paa_lf.collect_schema().names()

        citing_col, cited_col = self._ref_cols()
        if citing_col not in refs_cols and Cols.CITING_PAPER_ID in refs_cols:
            citing_col = Cols.CITING_PAPER_ID
        if cited_col not in refs_cols and Cols.CITED_PAPER_ID in refs_cols:
            cited_col = Cols.CITED_PAPER_ID

        pid_col = self._paper_id_col(str(TableName.PAPER_AUTHOR_AFFILIATION))
        if pid_col not in paa_cols and Cols.PAPER_ID in paa_cols:
            pid_col = Cols.PAPER_ID
        aid_col = self._col(str(TableName.PAPER_AUTHOR_AFFILIATION), Cols.AUTHOR_ID)
        if aid_col not in paa_cols and Cols.AUTHOR_ID in paa_cols:
            aid_col = Cols.AUTHOR_ID

        # Drop direct self-loops first.
        refs_no_loops = refs_lf.filter(pl.col(citing_col) != pl.col(cited_col))

        pa = (
            paa_lf.select(
                pl.col(pid_col).alias("_sc_pid"),
                pl.col(aid_col).alias("_sc_aid"),
            )
            .filter(pl.col("_sc_pid").is_not_null() & pl.col("_sc_aid").is_not_null())
            .unique()
        )

        # Semi-join avoids O(k_u * k_v) pair expansion on hyper-authored papers.
        self_edges = (
            refs_no_loops.select(
                pl.col(citing_col).alias("_sc_citing"),
                pl.col(cited_col).alias("_sc_cited"),
            )
            .unique()
            .join(pa, left_on="_sc_citing", right_on="_sc_pid", how="inner")
            .join(
                pa,
                left_on=["_sc_cited", "_sc_aid"],
                right_on=["_sc_pid", "_sc_aid"],
                how="semi",
            )
            .select("_sc_citing", "_sc_cited")
            .unique()
        )

        return refs_no_loops.join(
            self_edges,
            left_on=[citing_col, cited_col],
            right_on=["_sc_citing", "_sc_cited"],
            how="anti",
        )

    def compute_citation_counts(
        self,
        horizons: Sequence[int] = (3, 5, 10),
        remove_self_citations: bool = False,
        *,
        paper_refs: pl.LazyFrame | None = None,
        papers: pl.LazyFrame | None = None,
        paa: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute total and fixed-horizon citation counts (`C_t`) per paper.

        For each non-negative horizon ``h`` in ``horizons``, counts deduplicated
        incoming citations satisfying ``0 <= citing_year - cited_year <= h``, emitting
        columns ``paper_id``, ``citation_count``, and ``c{h}`` (all ``UInt32``).
        Uncited papers present in ``papers`` are preserved with count ``0``.
        """
        for h in horizons:
            if h < 0:
                raise ValueError(f"Citation horizon must be non-negative, got {h}")

        papers_lf = self.papers if papers is None else papers
        refs_lf = (
            self.remove_self_citations(paper_refs=paper_refs, paa=paa)
            if remove_self_citations
            else (self.paper_refs if paper_refs is None else paper_refs)
        )

        papers_schema = papers_lf.collect_schema().names()
        refs_schema = refs_lf.collect_schema().names()

        pid_col = self._paper_id_col(str(TableName.PAPERS))
        if pid_col not in papers_schema and Cols.PAPER_ID in papers_schema:
            pid_col = Cols.PAPER_ID
        year_col = self._col(str(TableName.PAPERS), Cols.YEAR)
        if year_col not in papers_schema and Cols.YEAR in papers_schema:
            year_col = Cols.YEAR

        citing_col, cited_col = self._ref_cols()
        if citing_col not in refs_schema and Cols.CITING_PAPER_ID in refs_schema:
            citing_col = Cols.CITING_PAPER_ID
        if cited_col not in refs_schema and Cols.CITED_PAPER_ID in refs_schema:
            cited_col = Cols.CITED_PAPER_ID

        citing_year_col = self._col(str(TableName.PAPER_REFS), Cols.CITING_YEAR)
        if citing_year_col not in refs_schema and Cols.CITING_YEAR in refs_schema:
            citing_year_col = Cols.CITING_YEAR
        cited_year_col = self._col(str(TableName.PAPER_REFS), Cols.CITED_YEAR)
        if cited_year_col not in refs_schema and Cols.CITED_YEAR in refs_schema:
            cited_year_col = Cols.CITED_YEAR

        has_citing_year = citing_year_col in refs_schema
        has_cited_year = cited_year_col in refs_schema

        keep_cols = [pl.col(citing_col).alias("_citing"), pl.col(cited_col).alias("_cited")]
        if has_citing_year:
            keep_cols.append(pl.col(citing_year_col).cast(pl.Int32).alias("_citing_year"))
        if has_cited_year:
            keep_cols.append(pl.col(cited_year_col).cast(pl.Int32).alias("_cited_year"))

        edges = (
            refs_lf.select(keep_cols)
            .filter(pl.col("_citing").is_not_null() & pl.col("_cited").is_not_null())
            .unique(subset=["_citing", "_cited"])
        )

        # Resolve missing citing/cited years from unfiltered papers if available so
        # `ref_filter_mode="cited"` retains citing years from outside the focal window.
        if horizons and (not has_citing_year or not has_cited_year):
            if papers is None and self.has_table(TableName.PAPERS):
                year_source = self.table(TableName.PAPERS, apply_filters=False)
            else:
                year_source = papers_lf
            pub_years = year_source.select(
                pl.col(pid_col).alias("_ypid"),
                pl.col(year_col).cast(pl.Int32).alias("_pyear"),
            ).unique(subset=["_ypid"])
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

        aggs: list[pl.Expr] = [pl.len().cast(pl.UInt32).alias("citation_count")]
        if horizons:
            edges = edges.with_columns(
                (pl.col("_citing_year") - pl.col("_cited_year")).alias("_year_diff")
            )
            for h in horizons:
                aggs.append(
                    pl.col("_year_diff")
                    .is_between(0, h)
                    .fill_null(False)
                    .sum()
                    .cast(pl.UInt32)
                    .alias(f"c{h}")
                )

        counts = edges.group_by("_cited").agg(aggs).rename({"_cited": pid_col})

        fill_cols = ["citation_count", *(f"c{h}" for h in horizons)]
        return (
            papers_lf.select(pl.col(pid_col))
            .join(counts, on=pid_col, how="left")
            .with_columns([pl.col(c).fill_null(0).cast(pl.UInt32) for c in fill_cols])
        )

    def compute_team_size(
        self,
        paa: pl.LazyFrame | None = None,
        papers: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute distinct author team size per publication from `paa`.

        Deduplicates multiple affiliations per author on the same paper. When
        ``author_id`` is null (e.g., un-disambiguated PubMed or WoS exports), falls
        back cleanly to ``author_position`` or ``raw_author_name``.
        """
        paa_lf = self.paper_author_affiliation if paa is None else paa
        paa_cols = set(paa_lf.collect_schema().names())

        pid_col = self._paper_id_col(str(TableName.PAPER_AUTHOR_AFFILIATION))
        if pid_col not in paa_cols and Cols.PAPER_ID in paa_cols:
            pid_col = Cols.PAPER_ID
        aid_col = self._col(str(TableName.PAPER_AUTHOR_AFFILIATION), Cols.AUTHOR_ID)
        if aid_col not in paa_cols and Cols.AUTHOR_ID in paa_cols:
            aid_col = Cols.AUTHOR_ID

        key_candidates: list[pl.Expr] = []
        if aid_col in paa_cols:
            key_candidates.append(
                pl.when(pl.col(aid_col).is_not_null())
                .then(pl.concat_str([pl.lit("id:"), pl.col(aid_col).cast(pl.String)]))
                .otherwise(None)
            )
        if Cols.AUTHOR_POSITION in paa_cols:
            key_candidates.append(
                pl.when(pl.col(Cols.AUTHOR_POSITION).is_not_null())
                .then(
                    pl.concat_str([pl.lit("pos:"), pl.col(Cols.AUTHOR_POSITION).cast(pl.String)])
                )
                .otherwise(None)
            )
        if "raw_author_name" in paa_cols:
            key_candidates.append(
                pl.when(pl.col("raw_author_name").is_not_null())
                .then(
                    pl.concat_str([pl.lit("name:"), pl.col("raw_author_name").cast(pl.String)])
                )
                .otherwise(None)
            )
        if not key_candidates:
            raise SchemaValidationError(
                "paa table must contain at least one of 'author_id', 'author_position', "
                "or 'raw_author_name' to compute team_size"
            )

        author_key = pl.coalesce(key_candidates) if len(key_candidates) > 1 else key_candidates[0]
        team_counts = (
            paa_lf.select(pl.col(pid_col), author_key.alias("_author_key"))
            .filter(pl.col(pid_col).is_not_null() & pl.col("_author_key").is_not_null())
            .group_by(pid_col)
            .agg(pl.col("_author_key").n_unique().cast(pl.UInt32).alias(Cols.TEAM_SIZE))
        )

        if papers is not None or self.has_table(TableName.PAPERS):
            papers_lf = self.papers if papers is None else papers
            papers_pid = self._paper_id_col(str(TableName.PAPERS))
            if papers_pid not in papers_lf.collect_schema().names():
                papers_pid = Cols.PAPER_ID
            return (
                papers_lf.select(pl.col(papers_pid))
                .join(team_counts, left_on=papers_pid, right_on=pid_col, how="left")
                .with_columns(pl.col(Cols.TEAM_SIZE).fill_null(0).cast(pl.UInt32))
            )

        return team_counts

    def _prepare_field_year_cohort(
        self,
        metric_col: str,
        field_level: int | None,
        *,
        papers: pl.LazyFrame | None = None,
        paper_fields: pl.LazyFrame | None = None,
        fields: pl.LazyFrame | None = None,
    ) -> tuple[pl.LazyFrame, str, str, str, bool]:
        """Build deduplicated `(paper_id, field_id, year, _metric)` LazyFrame for cohort metrics."""
        papers_lf = self.papers if papers is None else papers
        pf_lf = self.paper_fields if paper_fields is None else paper_fields

        p_cols = set(papers_lf.collect_schema().names())
        pf_cols = set(pf_lf.collect_schema().names())

        p_pid = self._paper_id_col(str(TableName.PAPERS))
        if p_pid not in p_cols and Cols.PAPER_ID in p_cols:
            p_pid = Cols.PAPER_ID
        year_col = self._col(str(TableName.PAPERS), Cols.YEAR)
        if year_col not in p_cols and Cols.YEAR in p_cols:
            year_col = Cols.YEAR

        pf_pid = self._paper_id_col(str(TableName.PAPER_FIELDS))
        if pf_pid not in pf_cols and Cols.PAPER_ID in pf_cols:
            pf_pid = Cols.PAPER_ID
        fid_col = self._col(str(TableName.PAPER_FIELDS), Cols.FIELD_ID)
        if fid_col not in pf_cols and Cols.FIELD_ID in pf_cols:
            fid_col = Cols.FIELD_ID

        # Resolve citation metric column from papers, fallback cited_by_count, or compute lazily.
        resolved_metric_col: str | None = None
        if metric_col in p_cols:
            resolved_metric_col = metric_col
        elif metric_col == "citation_count" and Cols.CITED_BY_COUNT in p_cols:
            resolved_metric_col = Cols.CITED_BY_COUNT

        if resolved_metric_col is not None:
            paper_metric = papers_lf.select(
                pl.col(p_pid),
                pl.col(year_col),
                pl.col(resolved_metric_col).cast(pl.Float64).fill_null(0.0).alias("_metric"),
            )
        else:
            horizon_match = _HORIZON_COL_RE.match(metric_col)
            if metric_col == "citation_count" and self.has_table(TableName.PAPER_REFS):
                computed = self.compute_citation_counts(horizons=(), papers=papers_lf)
                paper_metric = papers_lf.select(pl.col(p_pid), pl.col(year_col)).join(
                    computed.select(
                        pl.col(p_pid),
                        pl.col("citation_count").cast(pl.Float64).alias("_metric"),
                    ),
                    on=p_pid,
                    how="left",
                )
            elif horizon_match and self.has_table(TableName.PAPER_REFS):
                h = int(horizon_match.group(1))
                computed = self.compute_citation_counts(horizons=(h,), papers=papers_lf)
                paper_metric = papers_lf.select(pl.col(p_pid), pl.col(year_col)).join(
                    computed.select(
                        pl.col(p_pid),
                        pl.col(f"c{h}").cast(pl.Float64).alias("_metric"),
                    ),
                    on=p_pid,
                    how="left",
                )
            else:
                raise SchemaValidationError(
                    f"Metric column '{metric_col}' not found in papers table "
                    f"(available: {sorted(p_cols)})"
                )

        # Resolve optional field_level filter.
        flevel_col = self._col(str(TableName.PAPER_FIELDS), Cols.FIELD_LEVEL)
        if flevel_col not in pf_cols and Cols.FIELD_LEVEL in pf_cols:
            flevel_col = Cols.FIELD_LEVEL
        has_level = flevel_col in pf_cols

        if field_level is not None:
            if has_level:
                pf_filtered = pf_lf.filter(pl.col(flevel_col) == field_level).select(
                    pl.col(pf_pid),
                    pl.col(fid_col),
                    pl.col(flevel_col).cast(pl.Int8).alias(Cols.FIELD_LEVEL),
                )
            else:
                fields_lf = self.fields if fields is None else fields
                f_cols = set(fields_lf.collect_schema().names())
                f_fid = self._col(str(TableName.FIELDS), Cols.FIELD_ID)
                if f_fid not in f_cols and Cols.FIELD_ID in f_cols:
                    f_fid = Cols.FIELD_ID
                f_lvl = self._col(str(TableName.FIELDS), Cols.FIELD_LEVEL)
                if f_lvl not in f_cols and Cols.FIELD_LEVEL in f_cols:
                    f_lvl = Cols.FIELD_LEVEL
                if f_lvl not in f_cols:
                    raise SchemaValidationError(
                        "Cannot filter by field_level because neither 'paper_fields' nor "
                        "'fields' contains a field level column"
                    )
                pf_filtered = (
                    pf_lf.select(pl.col(pf_pid), pl.col(fid_col))
                    .join(
                        fields_lf.select(
                            pl.col(f_fid),
                            pl.col(f_lvl).cast(pl.Int8).alias(Cols.FIELD_LEVEL),
                        ),
                        left_on=fid_col,
                        right_on=f_fid,
                        how="inner",
                    )
                    .filter(pl.col(Cols.FIELD_LEVEL) == field_level)
                )
                has_level = True
        else:
            sel = [pl.col(pf_pid), pl.col(fid_col)]
            if has_level:
                sel.append(pl.col(flevel_col).cast(pl.Int8).alias(Cols.FIELD_LEVEL))
            pf_filtered = pf_lf.select(sel)

        cohort = (
            pf_filtered.filter(pl.col(pf_pid).is_not_null() & pl.col(fid_col).is_not_null())
            .unique(subset=[pf_pid, fid_col])
            .join(paper_metric, left_on=pf_pid, right_on=p_pid, how="inner")
            .filter(pl.col(year_col).is_not_null())
        )
        return cohort, pf_pid, fid_col, year_col, has_level

    def compute_normalized_citations(
        self,
        field_level: int | None = None,
        horizon_col: str = "citation_count",
        *,
        papers: pl.LazyFrame | None = None,
        paper_fields: pl.LazyFrame | None = None,
        fields: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute Radicchi et al. (2008) field-year normalized citations.

        Within each ``(field_id, year)`` cohort, computes mean citation count ``c0`` and
        ``normalized_citations = c / c0`` (or ``null`` when ``c0 == 0``).
        """
        cohort, pid_col, fid_col, year_col, has_level = self._prepare_field_year_cohort(
            metric_col=horizon_col,
            field_level=field_level,
            papers=papers,
            paper_fields=paper_fields,
            fields=fields,
        )

        c0_expr = pl.col("_metric").mean().over([fid_col, year_col]).alias("c0")
        result = cohort.with_columns(c0_expr).with_columns(
            pl.when(pl.col("c0") > 0.0)
            .then(pl.col("_metric") / pl.col("c0"))
            .otherwise(None)
            .alias(Cols.NORMALIZED_CITATIONS)
        )

        out_cols: list[pl.Expr] = [
            pl.col(pid_col),
            pl.col(fid_col),
            pl.col(year_col),
            pl.col("_metric").alias("citation_count"),
            pl.col("c0"),
            pl.col(Cols.NORMALIZED_CITATIONS),
        ]
        if has_level:
            out_cols.append(pl.col(Cols.FIELD_LEVEL))
        return result.select(out_cols)

    def compute_hit_papers(
        self,
        percentiles: Sequence[float] = (0.01, 0.05, 0.10),
        field_level: int | None = None,
        metric_col: str = "citation_count",
        *,
        tie_policy: HitTiePolicy = "inclusive",
        papers: pl.LazyFrame | None = None,
        paper_fields: pl.LazyFrame | None = None,
        fields: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily identify top-percentile hit papers within each ``(field_id, year)`` cohort.

        Follows SciSciNet / Waltman & Schreiber (2013):
        - ``tie_policy="inclusive"`` (default): boolean indicator
          ``(c > 0) & (r_lt < q * N)`` where ``r_lt`` is the count of papers in the
          cohort strictly exceeding ``c``. Excludes uncited papers (``c == 0``).
        - ``tie_policy="fractional"``: Waltman-Schreiber fractional top-``q`` share in
          ``[0.0, 1.0]`` splitting boundary tie groups evenly, gated by ``c > 0``.
        """
        if tie_policy not in ("inclusive", "fractional"):
            raise ValueError(
                f"tie_policy must be 'inclusive' or 'fractional', got {tie_policy!r}"
            )
        for q in percentiles:
            if not (0.0 < q <= 1.0):
                raise ValueError(f"Percentile must be in (0, 1], got {q}")

        cohort, pid_col, fid_col, year_col, has_level = self._prepare_field_year_cohort(
            metric_col=metric_col,
            field_level=field_level,
            papers=papers,
            paper_fields=paper_fields,
            fields=fields,
        )

        # r_lt = strict count of cohort members with strictly greater citations.
        ranked = cohort.with_columns(
            (pl.col("_metric").rank(method="min", descending=True).over([fid_col, year_col]) - 1)
            .cast(pl.Float64)
            .alias("_r_lt"),
            pl.len().over([fid_col, year_col]).cast(pl.Float64).alias("_cohort_n"),
        )

        if tie_policy == "fractional":
            ranked = ranked.with_columns(
                pl.len().over([fid_col, year_col, "_metric"]).cast(pl.Float64).alias("_t_eq")
            )

        hit_exprs: list[pl.Expr] = []
        hit_col_names: list[str] = []
        for q in percentiles:
            col_name = format_hit_col_name(q)
            hit_col_names.append(col_name)
            threshold = pl.col("_cohort_n") * pl.lit(float(q))
            if tie_policy == "inclusive":
                expr = (
                    (pl.col("_metric") > 0.0) & (pl.col("_r_lt") < threshold)
                ).alias(col_name)
            else:
                expr = (
                    pl.when(pl.col("_metric") <= 0.0)
                    .then(0.0)
                    .when((pl.col("_r_lt") + pl.col("_t_eq")) <= threshold)
                    .then(1.0)
                    .when(pl.col("_r_lt") >= threshold)
                    .then(0.0)
                    .otherwise((threshold - pl.col("_r_lt")) / pl.col("_t_eq"))
                    .cast(pl.Float64)
                    .alias(col_name)
                )
            hit_exprs.append(expr)

        out_cols: list[pl.Expr] = [
            pl.col(pid_col),
            pl.col(fid_col),
            pl.col(year_col),
            pl.col("_metric").alias("citation_count"),
            *(pl.col(c) for c in hit_col_names),
        ]
        if has_level:
            out_cols.append(pl.col(Cols.FIELD_LEVEL))

        return ranked.with_columns(hit_exprs).select(out_cols)

    def extract_ego_citation_subgraph(
        self,
        focus_paper_ids: Sequence[Any] | Iterable[Any] | pl.Series | pl.LazyFrame,
        hops: int = 2,
        *,
        direction: EgoDirection = "both",
        paper_refs: pl.LazyFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily prune the citation graph to the ``hops``-hop ego subgraph of focus papers.

        Designed for semi-join pruning of billion-edge citation tables prior to
        materializing compact subgraphs for Rust graph algorithms (e.g., 2-hop
        disruption index or co-citation networks).
        """
        if hops < 0:
            raise ValueError(f"hops must be >= 0, got {hops}")
        if direction not in ("both", "out", "in"):
            raise ValueError(f"direction must be 'both', 'out', or 'in', got {direction!r}")

        refs_lf = self.paper_refs if paper_refs is None else paper_refs
        refs_schema = refs_lf.collect_schema()
        refs_cols = set(refs_schema.names())

        citing_col, cited_col = self._ref_cols()
        if citing_col not in refs_cols and Cols.CITING_PAPER_ID in refs_cols:
            citing_col = Cols.CITING_PAPER_ID
        if cited_col not in refs_cols and Cols.CITED_PAPER_ID in refs_cols:
            cited_col = Cols.CITED_PAPER_ID
        id_dtype = refs_schema[citing_col]

        if isinstance(focus_paper_ids, pl.LazyFrame):
            first_col = focus_paper_ids.collect_schema().names()[0]
            frontier = focus_paper_ids.select(
                pl.col(first_col).cast(id_dtype).alias("_ego_id")
            ).unique()
        elif isinstance(focus_paper_ids, pl.Series):
            frontier = (
                pl.DataFrame({"_ego_id": focus_paper_ids.cast(id_dtype)}).lazy().unique()
            )
        else:
            items = list(focus_paper_ids)
            frontier = (
                pl.DataFrame({"_ego_id": pl.Series("_ego_id", items, dtype=id_dtype)})
                .lazy()
                .unique()
            )

        visited = frontier
        for _ in range(hops):
            neighbor_frames: list[pl.LazyFrame] = []
            if direction in ("both", "out"):
                neighbor_frames.append(
                    refs_lf.join(
                        frontier, left_on=citing_col, right_on="_ego_id", how="semi"
                    ).select(pl.col(cited_col).alias("_ego_id"))
                )
            if direction in ("both", "in"):
                neighbor_frames.append(
                    refs_lf.join(
                        frontier, left_on=cited_col, right_on="_ego_id", how="semi"
                    ).select(pl.col(citing_col).alias("_ego_id"))
                )
            new_neighbors = (
                pl.concat(neighbor_frames, how="vertical")
                if len(neighbor_frames) > 1
                else neighbor_frames[0]
            ).filter(pl.col("_ego_id").is_not_null()).unique()
            frontier = new_neighbors.join(visited, on="_ego_id", how="anti")
            visited = pl.concat([visited, frontier], how="vertical").unique()

        return refs_lf.join(
            visited, left_on=citing_col, right_on="_ego_id", how="semi"
        ).join(visited, left_on=cited_col, right_on="_ego_id", how="semi")

    # ------------------------------------------------------------------
    # Materialization & metadata inspection
    # ------------------------------------------------------------------

    def materialize(
        self,
        out_dir: PathLikeStr,
        *,
        tables: Sequence[str | TableName] | None = None,
        compression: str = "zstd",
        compression_level: int | None = 3,
        apply_filters: bool = True,
    ) -> dict[str, Path]:
        """Stream selected (or all available) tables to ZSTD Parquet files in ``out_dir``."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        selected = (
            [str(t) for t in tables]
            if tables is not None
            else self.available_tables()
        )
        written: dict[str, Path] = {}
        for name in selected:
            out_path = target_dir / f"{name}.parquet"
            lf = self.table(name, apply_filters=apply_filters)
            lf.sink_parquet(
                out_path,
                compression=compression,  # type: ignore[arg-type]
                compression_level=compression_level,
            )
            written[name] = out_path
        return written

    def describe(self) -> dict[str, dict[str, Any]]:
        """Inspect schemas and backing file metadata for all available tables without reading rows."""
        summary: dict[str, dict[str, Any]] = {}
        for name in self.available_tables():
            lf = self._scan_table(name)
            schema = lf.collect_schema()
            file_paths, total_bytes = collect_file_stats(self._table_files(name))
            summary[name] = {
                "columns": {col: str(dtype) for col, dtype in schema.items()},
                "n_columns": len(schema),
                "n_files": len(file_paths),
                "total_bytes": total_bytes,
                "files": file_paths,
            }
        return summary

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(path={str(self.path)!r}, "
            f"canonical={self.canonical}, filters={self.filters!r})"
        )


__all__ = [
    "DEFAULT_PAPER_SCOPED_TABLES",
    "BibDatabase",
    "EgoDirection",
    "HitTiePolicy",
    "PathLikeStr",
    "RefFilterMode",
    "collect_file_stats",
    "explode_lazy",
    "format_hit_col_name",
    "get_rust_core",
    "parse_date_expr",
    "scan_parquet_source",
]
