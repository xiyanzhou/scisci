"""General-purpose, immutable, lazy Polars :class:`Dataset` and :class:`TableSpec`.

`Dataset` is datasource-agnostic: pass any combination of Parquet, Arrow IPC/Feather,
CSV, TSV, NDJSON files/globs/directories, :class:`polars.LazyFrame`,
:class:`polars.DataFrame`, :class:`pyarrow.Table`, or :class:`pyarrow.dataset.Dataset`,
with optional :class:`scisci.schema.ColumnMapping` projections.

All table reads and preprocessing pipelines compile to lazy Polars query plans
supporting Parquet predicate pushdown, column projection pushdown, and out-of-core
streaming execution (``collect(engine="streaming")`` / ``sink_parquet``).
"""

from __future__ import annotations

import glob as _glob
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pyarrow as pa
import pyarrow.dataset as pa_ds

from scisci.filters import AndFilter, ExprFilter, Filter, NotFilter, OrFilter
from scisci.io.text import normalize_doi_expr
from scisci.schema import (
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    validate_table,
)

PathLikeStr = str | os.PathLike[str]
TabularFormat = Literal["parquet", "ipc", "csv", "tsv", "ndjson"]
RefFilterMode = Literal["both", "citing", "cited", "either"]
HitTiePolicy = Literal["inclusive", "fractional"]
EgoDirection = Literal["both", "out", "in"]

_VALID_FORMATS: frozenset[str] = frozenset({"parquet", "ipc", "csv", "tsv", "ndjson"})
_VALID_REF_FILTER_MODES: frozenset[str] = frozenset({"both", "citing", "cited", "either"})
_HORIZON_COL_RE = re.compile(r"^c(\d+)$", flags=re.IGNORECASE)

_FORMAT_SUFFIXES: tuple[tuple[str, TabularFormat], ...] = (
    (".ndjson.gz", "ndjson"),
    (".jsonl.gz", "ndjson"),
    (".parquet", "parquet"),
    (".feather", "ipc"),
    (".ndjson", "ndjson"),
    (".tsv.gz", "tsv"),
    (".csv.gz", "csv"),
    (".arrow", "ipc"),
    (".jsonl", "ndjson"),
    (".ipc", "ipc"),
    (".tsv", "tsv"),
    (".csv", "csv"),
    (".txt", "csv"),
    (".pq", "parquet"),
)


def _to_lazy(frame: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def _is_path_sequence(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) > 0
        and all(isinstance(item, (str, os.PathLike)) for item in value)
    )


def _detect_suffix_format(path_str: str) -> TabularFormat | None:
    lower = path_str.lower()
    for suffix, fmt in _FORMAT_SUFFIXES:
        if lower.endswith(suffix):
            return fmt
    return None


def _detect_path_format(path_str: str) -> TabularFormat:
    fmt = _detect_suffix_format(path_str)
    if fmt is not None:
        return fmt
    p = Path(path_str)
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file():
                child_fmt = _detect_suffix_format(child.name)
                if child_fmt is not None:
                    return child_fmt
    supported = sorted({suffix for suffix, _ in _FORMAT_SUFFIXES})
    raise ValueError(
        f"Cannot infer tabular format from path {path_str!r}; supported extensions: {supported}"
    )


def _expand_source_files(
    source: PathLikeStr | Sequence[PathLikeStr],
    *,
    fmt: TabularFormat | None = None,
) -> list[Path]:
    items = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    files: list[Path] = []
    for item in items:
        s = os.fspath(item)
        if any(ch in s for ch in "*?["):
            files.extend(Path(m) for m in sorted(_glob.glob(s, recursive=True)) if Path(m).is_file())
        else:
            p = Path(s)
            if p.is_dir():
                all_files = sorted(
                    c for c in p.rglob("*") if c.is_file() and not c.name.startswith(".")
                )
                if fmt is not None:
                    matched = [c for c in all_files if _detect_suffix_format(c.name) == fmt]
                    files.extend(matched if matched else all_files)
                else:
                    matched = [c for c in all_files if _detect_suffix_format(c.name) is not None]
                    files.extend(matched if matched else all_files)
            elif p.is_file():
                files.append(p)
    return files


def _strip_known_suffix(filename: str) -> str:
    lower = filename.lower()
    for suffix, _ in _FORMAT_SUFFIXES:
        if lower.endswith(suffix):
            return filename[: len(filename) - len(suffix)]
    return Path(filename).stem


def _format_hit_col_name(percentile: float) -> str:
    pct = percentile * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return f"hit_{rounded}pct"
    return f"hit_{pct:g}pct"


def _same_dtype_family(raw_dtype: pl.DataType, cast_dtype: pl.DataType) -> bool:
    """Return True when pushing a filter before casting preserves exact predicate semantics."""
    if raw_dtype == cast_dtype:
        return True
    if raw_dtype.is_integer() and cast_dtype.is_integer():
        return True
    if raw_dtype.is_float() and cast_dtype.is_float():
        return True
    return raw_dtype in (pl.String, pl.Categorical) and cast_dtype in (pl.String, pl.Categorical)


def _can_push_before_mapping(
    flt: Filter,
    raw_schema: pl.Schema,
    mapping: ColumnMapping | None,
    *,
    normalize_doi: bool,
) -> bool:
    """Return True if ``flt`` can be pushed onto the raw scan before casts/defaults."""
    if isinstance(flt, ExprFilter):
        return False
    if isinstance(flt, (AndFilter, OrFilter)):
        return all(
            _can_push_before_mapping(child, raw_schema, mapping, normalize_doi=normalize_doi)
            for child in flt.children
        )
    if isinstance(flt, NotFilter):
        return _can_push_before_mapping(
            flt.child, raw_schema, mapping, normalize_doi=normalize_doi
        )

    req = flt.required_columns()
    if not req:
        return False
    for col in req:
        if normalize_doi and col == Cols.DOI:
            return False
        raw_col = mapping.resolve_column(col) if mapping is not None else col
        if raw_col not in raw_schema:
            return False
        if mapping is not None and col in mapping.casts:
            target_dtype = mapping.casts[col]
            if not _same_dtype_family(raw_schema[raw_col], target_dtype):
                return False
    return True


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Declarative lazy source and optional :class:`ColumnMapping` for a single table.

    Parameters
    ----------
    source:
        File path, directory, glob pattern, or sequence of paths (Parquet, Arrow
        IPC/Feather, CSV, TSV, NDJSON/JSONL), :class:`polars.LazyFrame`,
        :class:`polars.DataFrame`, :class:`pyarrow.Table`, or
        :class:`pyarrow.dataset.Dataset`.
    mapping:
        Optional :class:`scisci.schema.ColumnMapping`, or a plain
        ``{raw_column: canonical_column}`` mapping shorthand for renames.
    format:
        Optional explicit tabular format (``"parquet"``, ``"ipc"``, ``"csv"``,
        ``"tsv"``, ``"ndjson"``), overriding file-extension detection.
    separator:
        Optional delimiter override for CSV/TSV sources (defaults to ``"\\t"``
        for TSV and ``","`` for CSV).
    has_header:
        Whether delimited text files include a header row (default ``True``).
    normalize_doi:
        When ``True`` and a string ``doi`` column is present, lazily normalizes
        DOIs to lowercase without URL/scheme prefixes.
    scan_kwargs:
        Additional keyword arguments forwarded to the underlying Polars
        ``scan_*`` function.
    """

    source: Any
    mapping: ColumnMapping | Mapping[str, str] | None = None
    format: TabularFormat | None = None
    separator: str | None = None
    has_header: bool = True
    normalize_doi: bool = False
    scan_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.format is not None and self.format not in _VALID_FORMATS:
            raise ValueError(
                f"TableSpec format must be one of {sorted(_VALID_FORMATS)}, got {self.format!r}"
            )
        if self.mapping is not None and not isinstance(self.mapping, ColumnMapping):
            object.__setattr__(self, "mapping", ColumnMapping(rename=dict(self.mapping)))
        if not isinstance(self.scan_kwargs, dict):
            object.__setattr__(self, "scan_kwargs", dict(self.scan_kwargs))

    def column_mapping(self) -> ColumnMapping | None:
        """Return the normalized :class:`ColumnMapping`, or ``None`` if unmapped."""
        assert self.mapping is None or isinstance(self.mapping, ColumnMapping)
        return self.mapping

    def backing_files(self) -> list[Path]:
        """Return backing filesystem paths when ``source`` is path-based, else ``[]``."""
        if isinstance(self.source, (str, os.PathLike)) or _is_path_sequence(self.source):
            return _expand_source_files(self.source, fmt=self.format)
        return []

    def scan_raw(self) -> pl.LazyFrame:
        """Return an unmapped :class:`polars.LazyFrame` for :attr:`source`."""
        src = self.source
        if isinstance(src, pl.LazyFrame):
            return src
        if isinstance(src, pl.DataFrame):
            return src.lazy()
        if isinstance(src, pa.Table):
            return pl.DataFrame(src).lazy()
        if isinstance(src, pa_ds.Dataset):
            return pl.scan_pyarrow_dataset(src)

        if isinstance(src, (str, os.PathLike)) or _is_path_sequence(src):
            target: Any
            if isinstance(src, (str, os.PathLike)):
                path_str = os.fspath(src)
                fmt = self.format if self.format is not None else _detect_path_format(path_str)
                p = Path(path_str)
                if p.is_dir():
                    files = _expand_source_files(p, fmt=fmt)
                    if not files:
                        raise FileNotFoundError(f"Directory '{p}' contains no readable data files")
                    target = [str(f) for f in files]
                else:
                    target = path_str
            else:
                path_list = [os.fspath(item) for item in src]
                fmt = self.format if self.format is not None else _detect_path_format(path_list[0])
                target = path_list[0] if len(path_list) == 1 else path_list

            kwargs = dict(self.scan_kwargs)
            if fmt == "parquet":
                return pl.scan_parquet(target, **kwargs)
            if fmt == "ipc":
                return pl.scan_ipc(target, **kwargs)
            if fmt == "tsv":
                sep = self.separator if self.separator is not None else "\t"
                return pl.scan_csv(
                    target,
                    separator=sep,
                    has_header=self.has_header,
                    **kwargs,
                )
            if fmt == "csv":
                sep = self.separator if self.separator is not None else ","
                return pl.scan_csv(
                    target,
                    separator=sep,
                    has_header=self.has_header,
                    **kwargs,
                )
            if fmt == "ndjson":
                return pl.scan_ndjson(target, **kwargs)

        if type(src).__module__.startswith("pandas"):
            return pl.from_pandas(src).lazy()
        if hasattr(src, "__arrow_c_stream__") or hasattr(src, "__arrow_c_array__"):
            return pl.DataFrame(src).lazy()

        raise TypeError(
            f"Unsupported TableSpec source type {type(src).__name__!r}. Expected path/glob, "
            "polars.LazyFrame, polars.DataFrame, pyarrow.Table, or pyarrow.dataset.Dataset."
        )

    def _finalize(self, lf: pl.LazyFrame, *, strict_mapping: bool = False) -> pl.LazyFrame:
        mapping = self.column_mapping()
        if mapping is not None:
            lf = mapping.apply(lf, strict=strict_mapping)
        if self.normalize_doi:
            schema = lf.collect_schema()
            if Cols.DOI in schema and schema[Cols.DOI] == pl.String:
                lf = lf.with_columns(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        return lf

    def scan(self, *, strict_mapping: bool = False) -> pl.LazyFrame:
        """Scan :attr:`source` lazily, applying :attr:`mapping` and optional DOI normalization."""
        return self._finalize(self.scan_raw(), strict_mapping=strict_mapping)


class Dataset:
    """Immutable, datasource-agnostic scientometrics dataset built on Polars ``LazyFrame``.

    Parameters
    ----------
    tables:
        Mapping of table names (canonical :class:`scisci.schema.TableName` or custom
        strings) to :class:`TableSpec` instances or raw tabular sources.
    filters:
        Optional composable :class:`scisci.filters.Filter` pushed down onto ``papers``
        and propagated via lazy semi-joins onto ``paper_refs`` and paper-scoped tables.
    ref_filter_mode:
        Controls how ``filters`` propagate to ``paper_refs``:
        ``"both"`` (both endpoints in filtered papers, default), ``"citing"``,
        ``"cited"``, or ``"either"``.
    validate:
        When ``True`` (default), lazily inspects ``collect_schema()`` on initialization
        to verify explicit column mappings and canonical table schemas without reading rows.
    strict_types:
        When ``True`` (with ``validate=True``), enforces exact canonical Polars dtypes.
    """

    __slots__ = ("_filters", "_ref_filter_mode", "_specs")

    def __init__(
        self,
        tables: Mapping[str | TableName, TableSpec | Any] | None = None,
        *,
        filters: Filter | None = None,
        ref_filter_mode: RefFilterMode = "both",
        validate: bool = True,
        strict_types: bool = False,
    ) -> None:
        if ref_filter_mode not in _VALID_REF_FILTER_MODES:
            raise ValueError(
                f"ref_filter_mode must be one of {sorted(_VALID_REF_FILTER_MODES)}, "
                f"got {ref_filter_mode!r}"
            )
        specs: dict[str, TableSpec] = {}
        if tables is not None:
            for raw_name, spec_or_source in tables.items():
                key = str(raw_name)
                specs[key] = (
                    spec_or_source
                    if isinstance(spec_or_source, TableSpec)
                    else TableSpec(source=spec_or_source)
                )
        self._specs: dict[str, TableSpec] = specs
        self._filters: Filter | None = filters
        self._ref_filter_mode: RefFilterMode = ref_filter_mode

        if validate:
            self.validate_schemas(strict_types=strict_types)

    @classmethod
    def from_directory(
        cls,
        directory: PathLikeStr,
        *,
        mappings: Mapping[str | TableName, ColumnMapping | Mapping[str, str]] | None = None,
        filters: Filter | None = None,
        ref_filter_mode: RefFilterMode = "both",
        validate: bool = True,
        strict_types: bool = False,
    ) -> Dataset:
        """Discover tabular files or subdirectories in ``directory`` lazily as a :class:`Dataset`.

        File stems (e.g., ``papers.parquet`` -> ``"papers"``) and subdirectories
        containing supported tabular files (e.g., ``paper_refs/`` -> ``"paper_refs"``)
        are registered automatically. Pairs seamlessly with :meth:`materialize`.
        """
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: '{root}'")

        norm_mappings: dict[str, ColumnMapping | Mapping[str, str]] = (
            {str(k): v for k, v in mappings.items()} if mappings is not None else {}
        )
        discovered: dict[str, TableSpec] = {}
        for entry in sorted(root.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_file():
                fmt = _detect_suffix_format(entry.name)
                if fmt is None:
                    continue
                name = _strip_known_suffix(entry.name)
                discovered[name] = TableSpec(
                    source=entry,
                    mapping=norm_mappings.get(name),
                    format=fmt,
                )
            elif entry.is_dir():
                try:
                    fmt = _detect_path_format(str(entry))
                except ValueError:
                    continue
                name = entry.name
                discovered[name] = TableSpec(
                    source=entry,
                    mapping=norm_mappings.get(name),
                    format=fmt,
                )

        return cls(
            discovered,
            filters=filters,
            ref_filter_mode=ref_filter_mode,
            validate=validate,
            strict_types=strict_types,
        )

    # ------------------------------------------------------------------
    # Immutable properties & view constructors
    # ------------------------------------------------------------------

    @property
    def filters(self) -> Filter | None:
        """Active global :class:`scisci.filters.Filter` on this immutable dataset view."""
        return self._filters

    @property
    def ref_filter_mode(self) -> RefFilterMode:
        """Edge-filtering policy applied to ``paper_refs`` when :attr:`filters` is active."""
        return self._ref_filter_mode

    def filter(
        self,
        flt: Filter | None,
        *,
        replace: bool = False,
        ref_filter_mode: RefFilterMode | None = None,
    ) -> Dataset:
        """Return a new immutable :class:`Dataset` view with ``flt`` combined (or replaced)."""
        mode = self._ref_filter_mode if ref_filter_mode is None else ref_filter_mode
        if mode not in _VALID_REF_FILTER_MODES:
            raise ValueError(
                f"ref_filter_mode must be one of {sorted(_VALID_REF_FILTER_MODES)}, got {mode!r}"
            )
        if replace or self._filters is None or flt is None:
            new_filter = flt
        else:
            new_filter = self._filters & flt
        return Dataset(
            self._specs,
            filters=new_filter,
            ref_filter_mode=mode,
            validate=False,
        )

    def with_table(
        self,
        name: str | TableName,
        source: TableSpec | Any,
        *,
        validate: bool = True,
        strict_types: bool = False,
    ) -> Dataset:
        """Return a new immutable :class:`Dataset` with table ``name`` added or replaced."""
        return self.with_tables({name: source}, validate=validate, strict_types=strict_types)

    def with_tables(
        self,
        tables: Mapping[str | TableName, TableSpec | Any],
        *,
        validate: bool = True,
        strict_types: bool = False,
    ) -> Dataset:
        """Return a new immutable :class:`Dataset` with ``tables`` added or replaced."""
        merged: dict[str, TableSpec] = dict(self._specs)
        for raw_name, spec_or_source in tables.items():
            key = str(raw_name)
            merged[key] = (
                spec_or_source
                if isinstance(spec_or_source, TableSpec)
                else TableSpec(source=spec_or_source)
            )
        return Dataset(
            merged,
            filters=self._filters,
            ref_filter_mode=self._ref_filter_mode,
            validate=validate,
            strict_types=strict_types,
        )

    # ------------------------------------------------------------------
    # Schema validation & table accessors
    # ------------------------------------------------------------------

    def validate_schemas(self, *, strict_types: bool = False) -> None:
        """Lazily validate all registered table schemas via ``collect_schema()`` without scanning rows."""
        for name, spec in self._specs.items():
            lf = spec.scan(strict_mapping=True)
            schema = lf.collect_schema()
            try:
                table_enum = TableName(name)
            except ValueError:
                continue
            validate_table(table_enum, schema, strict_types=strict_types)

    def available_tables(self) -> list[str]:
        """Return sorted names of registered tables without scanning data."""
        return sorted(self._specs)

    def has_table(self, name: str | TableName) -> bool:
        """Return ``True`` if table ``name`` is registered in this dataset."""
        return str(name) in self._specs

    def __contains__(self, name: object) -> bool:
        return isinstance(name, (str, TableName)) and str(name) in self._specs

    def _get_spec(self, name: str) -> TableSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(
                f"Dataset table '{name}' is not registered (available: {self.available_tables()})"
            )
        return spec

    def _scan_papers_filtered(self, flt: Filter) -> pl.LazyFrame:
        spec = self._get_spec(str(TableName.PAPERS))
        raw_lf = spec.scan_raw()
        raw_schema = raw_lf.collect_schema()
        mapping = spec.column_mapping()

        clauses: tuple[Filter, ...] = flt.children if isinstance(flt, AndFilter) else (flt,)
        deferred: list[Filter] = []
        for clause in clauses:
            if _can_push_before_mapping(
                clause,
                raw_schema,
                mapping,
                normalize_doi=spec.normalize_doi,
            ):
                raw_lf = clause.apply(raw_lf, mapping=mapping)
            else:
                deferred.append(clause)

        lf = spec._finalize(raw_lf, strict_mapping=False)
        if not deferred:
            return lf

        paper_cols = set(lf.collect_schema().names())
        for clause in deferred:
            req = clause.required_columns()
            if req and req <= paper_cols:
                lf = clause.apply(lf)
            elif req == {Cols.FIELD_ID} and self.has_table(TableName.PAPER_FIELDS):
                matched = (
                    clause.apply(self._get_spec(str(TableName.PAPER_FIELDS)).scan())
                    .select(pl.col(Cols.PAPER_ID))
                    .unique()
                )
                lf = lf.join(matched, on=Cols.PAPER_ID, how="semi")
            elif req == {Cols.SOURCE_ID} and self.has_table(TableName.PAPER_SOURCES):
                matched = (
                    clause.apply(self._get_spec(str(TableName.PAPER_SOURCES)).scan())
                    .select(pl.col(Cols.PAPER_ID))
                    .unique()
                )
                lf = lf.join(matched, on=Cols.PAPER_ID, how="semi")
            else:
                lf = clause.apply(lf)
        return lf

    def _filtered_paper_ids(self) -> pl.LazyFrame:
        return self.table(TableName.PAPERS, apply_filters=True).select(pl.col(Cols.PAPER_ID))

    def table(self, name: str | TableName, *, apply_filters: bool = True) -> pl.LazyFrame:
        """Return table ``name`` as a :class:`polars.LazyFrame`.

        When ``apply_filters=True`` and :attr:`filters` is set:
        - ``papers`` pushes predicates down onto the underlying scan (and semi-joins
          cross-table ``field``/``source`` clauses via ``paper_fields``/``paper_sources``).
        - ``paper_refs`` applies lazy semi-joins honoring :attr:`ref_filter_mode`.
        - Any other table containing ``paper_id`` applies a lazy semi-join against
          the filtered ``papers`` IDs.
        """
        key = str(name)
        spec = self._get_spec(key)
        if not apply_filters or self._filters is None:
            return spec.scan()

        if key == str(TableName.PAPERS):
            return self._scan_papers_filtered(self._filters)

        lf = spec.scan()
        if not self.has_table(TableName.PAPERS):
            return lf

        if key == str(TableName.PAPER_REFS):
            valid_ids = self._filtered_paper_ids()
            citing = Cols.CITING_PAPER_ID
            cited = Cols.CITED_PAPER_ID
            if self._ref_filter_mode == "both":
                return lf.join(
                    valid_ids, left_on=citing, right_on=Cols.PAPER_ID, how="semi"
                ).join(
                    valid_ids, left_on=cited, right_on=Cols.PAPER_ID, how="semi"
                )
            if self._ref_filter_mode == "citing":
                return lf.join(valid_ids, left_on=citing, right_on=Cols.PAPER_ID, how="semi")
            if self._ref_filter_mode == "cited":
                return lf.join(valid_ids, left_on=cited, right_on=Cols.PAPER_ID, how="semi")
            in_citing = lf.join(valid_ids, left_on=citing, right_on=Cols.PAPER_ID, how="semi")
            in_cited_only = lf.join(
                valid_ids, left_on=cited, right_on=Cols.PAPER_ID, how="semi"
            ).join(valid_ids, left_on=citing, right_on=Cols.PAPER_ID, how="anti")
            return pl.concat([in_citing, in_cited_only], how="vertical")

        if Cols.PAPER_ID in lf.collect_schema().names():
            valid_ids = self._filtered_paper_ids()
            return lf.join(valid_ids, on=Cols.PAPER_ID, how="semi")

        return lf

    def __getitem__(self, name: str | TableName) -> pl.LazyFrame:
        """Bracket shorthand for :meth:`table`."""
        return self.table(name)

    @property
    def papers(self) -> pl.LazyFrame:
        """Core publication records table."""
        return self.table(TableName.PAPERS)

    @property
    def paper_refs(self) -> pl.LazyFrame:
        """Directed citation edges (``citing_paper_id`` -> ``cited_paper_id``)."""
        return self.table(TableName.PAPER_REFS)

    @property
    def paper_authors(self) -> pl.LazyFrame:
        """Paper-author incidence table."""
        return self.table(TableName.PAPER_AUTHORS)

    @property
    def authors(self) -> pl.LazyFrame:
        """Disambiguated author entity table."""
        return self.table(TableName.AUTHORS)

    @property
    def affiliations(self) -> pl.LazyFrame:
        """Institutional affiliation entity table."""
        return self.table(TableName.AFFILIATIONS)

    @property
    def sources(self) -> pl.LazyFrame:
        """Publication venue entity table."""
        return self.table(TableName.SOURCES)

    @property
    def fields(self) -> pl.LazyFrame:
        """Field / discipline / topic taxonomy table."""
        return self.table(TableName.FIELDS)

    @property
    def paper_fields(self) -> pl.LazyFrame:
        """Paper-to-field assignment table."""
        return self.table(TableName.PAPER_FIELDS)

    @property
    def paper_sources(self) -> pl.LazyFrame:
        """Paper-to-venue assignment table."""
        return self.table(TableName.PAPER_SOURCES)

    @property
    def paper_embeddings(self) -> pl.LazyFrame:
        """Paper dense vector embedding table."""
        return self.table(TableName.PAPER_EMBEDDINGS)

    # ------------------------------------------------------------------
    # Streaming Polars preprocessing pipelines (zero Python loops)
    # ------------------------------------------------------------------

    def remove_self_citations(
        self,
        *,
        paper_refs: pl.LazyFrame | pl.DataFrame | None = None,
        paper_authors: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily remove direct self-loops and author self-citations from citation edges.

        An edge ``(u -> v)`` is dropped if ``u == v`` or if ``u`` and ``v`` share at
        least one non-null ``author_id`` in ``paper_authors``. Uses a semi-join against
        deduplicated ``(paper_id, author_id)`` pairs to avoid quadratic hyper-author
        Cartesian blowups.
        """
        refs_lf = self.paper_refs if paper_refs is None else _to_lazy(paper_refs)
        pa_src = self.paper_authors if paper_authors is None else _to_lazy(paper_authors)

        citing = Cols.CITING_PAPER_ID
        cited = Cols.CITED_PAPER_ID
        refs_no_loops = refs_lf.filter(pl.col(citing) != pl.col(cited))

        pa = (
            pa_src.select(
                pl.col(Cols.PAPER_ID).alias("_sc_pid"),
                pl.col(Cols.AUTHOR_ID).alias("_sc_aid"),
            )
            .filter(pl.col("_sc_pid").is_not_null() & pl.col("_sc_aid").is_not_null())
            .unique()
        )

        self_edges = (
            refs_no_loops.select(
                pl.col(citing).alias("_sc_citing"),
                pl.col(cited).alias("_sc_cited"),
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
            left_on=[citing, cited],
            right_on=["_sc_citing", "_sc_cited"],
            how="anti",
        )

    def citation_counts(
        self,
        horizons: Sequence[int] = (3, 5, 10),
        *,
        remove_self_citations: bool = False,
        paper_refs: pl.LazyFrame | pl.DataFrame | None = None,
        papers: pl.LazyFrame | pl.DataFrame | None = None,
        paper_authors: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute total and fixed-horizon citation counts (``C_t``) per paper.

        For each non-negative horizon ``h`` in ``horizons``, counts deduplicated
        incoming citations satisfying ``0 <= citing_year - cited_year <= h``, emitting
        columns ``paper_id``, ``citation_count``, and ``c{h}`` (all ``UInt32``).
        Uncited papers present in ``papers`` are preserved with count ``0``.
        """
        unique_horizons = tuple(dict.fromkeys(horizons))
        for h in unique_horizons:
            if h < 0:
                raise ValueError(f"Citation horizon must be non-negative, got {h}")

        papers_lf = self.papers if papers is None else _to_lazy(papers)
        refs_lf = (
            self.remove_self_citations(paper_refs=paper_refs, paper_authors=paper_authors)
            if remove_self_citations
            else (self.paper_refs if paper_refs is None else _to_lazy(paper_refs))
        )

        refs_names = set(refs_lf.collect_schema().names())
        has_citing_year = Cols.CITING_YEAR in refs_names
        has_cited_year = Cols.CITED_YEAR in refs_names

        keep_cols: list[pl.Expr] = [
            pl.col(Cols.CITING_PAPER_ID).alias("_citing"),
            pl.col(Cols.CITED_PAPER_ID).alias("_cited"),
        ]
        if has_citing_year:
            keep_cols.append(pl.col(Cols.CITING_YEAR).cast(pl.Int32).alias("_citing_year"))
        if has_cited_year:
            keep_cols.append(pl.col(Cols.CITED_YEAR).cast(pl.Int32).alias("_cited_year"))

        edges = (
            refs_lf.select(keep_cols)
            .filter(pl.col("_citing").is_not_null() & pl.col("_cited").is_not_null())
            .unique(subset=["_citing", "_cited"])
        )

        if unique_horizons and (not has_citing_year or not has_cited_year):
            year_source = (
                self.table(TableName.PAPERS, apply_filters=False)
                if papers is None and self.has_table(TableName.PAPERS)
                else papers_lf
            )
            pub_years = year_source.select(
                pl.col(Cols.PAPER_ID).alias("_ypid"),
                pl.col(Cols.YEAR).cast(pl.Int32).alias("_pyear"),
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
        if unique_horizons:
            edges = edges.with_columns(
                (pl.col("_citing_year") - pl.col("_cited_year")).alias("_year_diff")
            )
            for h in unique_horizons:
                aggs.append(
                    pl.col("_year_diff")
                    .is_between(0, h)
                    .fill_null(False)
                    .sum()
                    .cast(pl.UInt32)
                    .alias(f"c{h}")
                )

        counts = edges.group_by("_cited").agg(aggs).rename({"_cited": Cols.PAPER_ID})
        fill_cols = ["citation_count", *(f"c{h}" for h in unique_horizons)]
        return (
            papers_lf.select(pl.col(Cols.PAPER_ID))
            .join(counts, on=Cols.PAPER_ID, how="left")
            .with_columns([pl.col(c).fill_null(0).cast(pl.UInt32) for c in fill_cols])
        )

    def team_size(
        self,
        *,
        paper_authors: pl.LazyFrame | pl.DataFrame | None = None,
        papers: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute distinct author team size per publication from ``paper_authors``.

        Deduplicates repeated author rows (e.g., multiple affiliations per author on
        the same paper). Falls back to ``author_position`` when ``author_id`` is null.
        """
        pa_lf = self.paper_authors if paper_authors is None else _to_lazy(paper_authors)
        pa_cols = set(pa_lf.collect_schema().names())

        key_candidates: list[pl.Expr] = []
        if Cols.AUTHOR_ID in pa_cols:
            key_candidates.append(
                pl.when(pl.col(Cols.AUTHOR_ID).is_not_null())
                .then(pl.concat_str([pl.lit("id:"), pl.col(Cols.AUTHOR_ID).cast(pl.String)]))
                .otherwise(None)
            )
        if Cols.AUTHOR_POSITION in pa_cols:
            key_candidates.append(
                pl.when(pl.col(Cols.AUTHOR_POSITION).is_not_null())
                .then(
                    pl.concat_str([pl.lit("pos:"), pl.col(Cols.AUTHOR_POSITION).cast(pl.String)])
                )
                .otherwise(None)
            )
        if not key_candidates:
            raise SchemaValidationError(
                "paper_authors table must contain 'author_id' or 'author_position' to compute team_size"
            )

        author_key = pl.coalesce(key_candidates) if len(key_candidates) > 1 else key_candidates[0]
        team_counts = (
            pa_lf.select(pl.col(Cols.PAPER_ID), author_key.alias("_author_key"))
            .filter(pl.col(Cols.PAPER_ID).is_not_null() & pl.col("_author_key").is_not_null())
            .group_by(Cols.PAPER_ID)
            .agg(pl.col("_author_key").n_unique().cast(pl.UInt32).alias(Cols.TEAM_SIZE))
        )

        if papers is not None or self.has_table(TableName.PAPERS):
            papers_lf = self.papers if papers is None else _to_lazy(papers)
            return (
                papers_lf.select(pl.col(Cols.PAPER_ID))
                .join(team_counts, on=Cols.PAPER_ID, how="left")
                .with_columns(pl.col(Cols.TEAM_SIZE).fill_null(0).cast(pl.UInt32))
            )

        return team_counts

    def _prepare_field_year_cohort(
        self,
        *,
        metric_col: str,
        field_level: int | None,
        papers: pl.LazyFrame | pl.DataFrame | None = None,
        paper_fields: pl.LazyFrame | pl.DataFrame | None = None,
        fields: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> tuple[pl.LazyFrame, bool]:
        papers_lf = self.papers if papers is None else _to_lazy(papers)
        pf_lf = self.paper_fields if paper_fields is None else _to_lazy(paper_fields)

        p_cols = set(papers_lf.collect_schema().names())
        pf_cols = set(pf_lf.collect_schema().names())

        resolved_metric: str | None = None
        if metric_col in p_cols:
            resolved_metric = metric_col
        elif metric_col == "citation_count" and Cols.CITED_BY_COUNT in p_cols:
            resolved_metric = Cols.CITED_BY_COUNT

        if resolved_metric is not None:
            paper_metric = papers_lf.select(
                pl.col(Cols.PAPER_ID),
                pl.col(Cols.YEAR),
                pl.col(resolved_metric).cast(pl.Float64).fill_null(0.0).alias("_metric"),
            )
        else:
            horizon_match = _HORIZON_COL_RE.match(metric_col)
            if metric_col == "citation_count" and self.has_table(TableName.PAPER_REFS):
                computed = self.citation_counts(horizons=(), papers=papers_lf)
                paper_metric = papers_lf.select(pl.col(Cols.PAPER_ID), pl.col(Cols.YEAR)).join(
                    computed.select(
                        pl.col(Cols.PAPER_ID),
                        pl.col("citation_count").cast(pl.Float64).alias("_metric"),
                    ),
                    on=Cols.PAPER_ID,
                    how="left",
                )
            elif horizon_match and self.has_table(TableName.PAPER_REFS):
                h = int(horizon_match.group(1))
                computed = self.citation_counts(horizons=(h,), papers=papers_lf)
                paper_metric = papers_lf.select(pl.col(Cols.PAPER_ID), pl.col(Cols.YEAR)).join(
                    computed.select(
                        pl.col(Cols.PAPER_ID),
                        pl.col(f"c{h}").cast(pl.Float64).alias("_metric"),
                    ),
                    on=Cols.PAPER_ID,
                    how="left",
                )
            else:
                raise SchemaValidationError(
                    f"Metric column '{metric_col}' not found in papers table (available: {sorted(p_cols)})"
                )

        has_level = Cols.FIELD_LEVEL in pf_cols
        if field_level is not None:
            if has_level:
                pf_filtered = pf_lf.filter(pl.col(Cols.FIELD_LEVEL) == field_level).select(
                    pl.col(Cols.PAPER_ID),
                    pl.col(Cols.FIELD_ID),
                    pl.col(Cols.FIELD_LEVEL).cast(pl.Int8),
                )
            else:
                fields_lf = self.fields if fields is None else _to_lazy(fields)
                f_cols = set(fields_lf.collect_schema().names())
                if Cols.FIELD_LEVEL not in f_cols:
                    raise SchemaValidationError(
                        "Cannot filter by field_level because neither 'paper_fields' nor "
                        "'fields' contains a 'field_level' column"
                    )
                pf_filtered = (
                    pf_lf.select(pl.col(Cols.PAPER_ID), pl.col(Cols.FIELD_ID))
                    .join(
                        fields_lf.select(
                            pl.col(Cols.FIELD_ID),
                            pl.col(Cols.FIELD_LEVEL).cast(pl.Int8),
                        ),
                        on=Cols.FIELD_ID,
                        how="inner",
                    )
                    .filter(pl.col(Cols.FIELD_LEVEL) == field_level)
                )
                has_level = True
        else:
            sel = [pl.col(Cols.PAPER_ID), pl.col(Cols.FIELD_ID)]
            if has_level:
                sel.append(pl.col(Cols.FIELD_LEVEL).cast(pl.Int8))
            pf_filtered = pf_lf.select(sel)

        cohort = (
            pf_filtered.filter(pl.col(Cols.PAPER_ID).is_not_null() & pl.col(Cols.FIELD_ID).is_not_null())
            .unique(subset=[Cols.PAPER_ID, Cols.FIELD_ID])
            .join(paper_metric, on=Cols.PAPER_ID, how="inner")
            .filter(pl.col(Cols.YEAR).is_not_null())
        )
        return cohort, has_level

    def normalized_citations(
        self,
        *,
        metric_col: str = "citation_count",
        field_level: int | None = None,
        papers: pl.LazyFrame | pl.DataFrame | None = None,
        paper_fields: pl.LazyFrame | pl.DataFrame | None = None,
        fields: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily compute Radicchi et al. (2008) field-year normalized citations.

        Within each ``(field_id, year)`` cohort, computes mean citation count ``c0`` and
        ``normalized_citations = citation_count / c0`` (``null`` when ``c0 == 0``).
        """
        cohort, has_level = self._prepare_field_year_cohort(
            metric_col=metric_col,
            field_level=field_level,
            papers=papers,
            paper_fields=paper_fields,
            fields=fields,
        )

        result = cohort.with_columns(
            pl.col("_metric").mean().over([Cols.FIELD_ID, Cols.YEAR]).alias("c0")
        ).with_columns(
            pl.when(pl.col("c0") > 0.0)
            .then(pl.col("_metric") / pl.col("c0"))
            .otherwise(None)
            .alias(Cols.NORMALIZED_CITATIONS)
        )

        out_cols: list[pl.Expr] = [
            pl.col(Cols.PAPER_ID),
            pl.col(Cols.FIELD_ID),
            pl.col(Cols.YEAR),
            pl.col("_metric").alias("citation_count"),
            pl.col("c0"),
            pl.col(Cols.NORMALIZED_CITATIONS),
        ]
        if has_level:
            out_cols.append(pl.col(Cols.FIELD_LEVEL))
        return result.select(out_cols)

    def hit_papers(
        self,
        percentiles: Sequence[float] = (0.01, 0.05, 0.10),
        *,
        metric_col: str = "citation_count",
        field_level: int | None = None,
        tie_policy: HitTiePolicy = "inclusive",
        papers: pl.LazyFrame | pl.DataFrame | None = None,
        paper_fields: pl.LazyFrame | pl.DataFrame | None = None,
        fields: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily identify top-percentile hit papers within each ``(field_id, year)`` cohort.

        - ``tie_policy="inclusive"`` (default): boolean indicator ``(c > 0) & (r_lt < q * N)``
          where ``r_lt`` is the count of cohort papers strictly exceeding ``c``.
        - ``tie_policy="fractional"``: Waltman & Schreiber (2013) fractional top-``q``
          share in ``[0.0, 1.0]`` splitting boundary ties evenly, gated by ``c > 0``.
        """
        if tie_policy not in ("inclusive", "fractional"):
            raise ValueError(
                f"tie_policy must be 'inclusive' or 'fractional', got {tie_policy!r}"
            )
        unique_percentiles = tuple(dict.fromkeys(percentiles))
        for q in unique_percentiles:
            if not (0.0 < q <= 1.0):
                raise ValueError(f"Percentile must be in (0, 1], got {q}")

        cohort, has_level = self._prepare_field_year_cohort(
            metric_col=metric_col,
            field_level=field_level,
            papers=papers,
            paper_fields=paper_fields,
            fields=fields,
        )

        ranked = cohort.with_columns(
            (pl.col("_metric").rank(method="min", descending=True).over([Cols.FIELD_ID, Cols.YEAR]) - 1)
            .cast(pl.Float64)
            .alias("_r_lt"),
            pl.len().over([Cols.FIELD_ID, Cols.YEAR]).cast(pl.Float64).alias("_cohort_n"),
        )
        if tie_policy == "fractional":
            ranked = ranked.with_columns(
                pl.len().over([Cols.FIELD_ID, Cols.YEAR, "_metric"]).cast(pl.Float64).alias("_t_eq")
            )

        hit_exprs: list[pl.Expr] = []
        hit_col_names: list[str] = []
        for q in unique_percentiles:
            col_name = _format_hit_col_name(q)
            hit_col_names.append(col_name)
            threshold = pl.col("_cohort_n") * pl.lit(float(q))
            if tie_policy == "inclusive":
                expr = ((pl.col("_metric") > 0.0) & (pl.col("_r_lt") < threshold)).alias(col_name)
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
            pl.col(Cols.PAPER_ID),
            pl.col(Cols.FIELD_ID),
            pl.col(Cols.YEAR),
            pl.col("_metric").alias("citation_count"),
            *(pl.col(c) for c in hit_col_names),
        ]
        if has_level:
            out_cols.append(pl.col(Cols.FIELD_LEVEL))

        return ranked.with_columns(hit_exprs).select(out_cols)

    def extract_ego_subgraph(
        self,
        focus_paper_ids: Sequence[Any] | Iterable[Any] | pl.Series | pl.LazyFrame | pl.DataFrame,
        hops: int = 2,
        *,
        direction: EgoDirection = "both",
        paper_refs: pl.LazyFrame | pl.DataFrame | None = None,
    ) -> pl.LazyFrame:
        """Lazily prune ``paper_refs`` to the ``hops``-hop ego subgraph around ``focus_paper_ids``.

        Ideal for streaming semi-join pruning of massive citation graphs prior to
        materializing compact neighborhoods for Rust kernels (e.g., 2-hop disruption
        or co-citation networks).
        """
        if hops < 0:
            raise ValueError(f"hops must be >= 0, got {hops}")
        if direction not in ("both", "out", "in"):
            raise ValueError(f"direction must be 'both', 'out', or 'in', got {direction!r}")

        refs_lf = self.paper_refs if paper_refs is None else _to_lazy(paper_refs)
        citing = Cols.CITING_PAPER_ID
        cited = Cols.CITED_PAPER_ID
        id_dtype = refs_lf.collect_schema()[citing]

        if isinstance(focus_paper_ids, (pl.LazyFrame, pl.DataFrame)):
            focus_lf = _to_lazy(focus_paper_ids)
            first_col = focus_lf.collect_schema().names()[0]
            frontier = focus_lf.select(pl.col(first_col).cast(id_dtype).alias("_ego_id")).unique()
        elif isinstance(focus_paper_ids, pl.Series):
            frontier = pl.DataFrame({"_ego_id": focus_paper_ids.cast(id_dtype)}).lazy().unique()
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
                    refs_lf.join(frontier, left_on=citing, right_on="_ego_id", how="semi").select(
                        pl.col(cited).alias("_ego_id")
                    )
                )
            if direction in ("both", "in"):
                neighbor_frames.append(
                    refs_lf.join(frontier, left_on=cited, right_on="_ego_id", how="semi").select(
                        pl.col(citing).alias("_ego_id")
                    )
                )
            new_neighbors = (
                pl.concat(neighbor_frames, how="vertical")
                if len(neighbor_frames) > 1
                else neighbor_frames[0]
            ).filter(pl.col("_ego_id").is_not_null()).unique()
            frontier = new_neighbors.join(visited, on="_ego_id", how="anti")
            visited = pl.concat([visited, frontier], how="vertical").unique()

        return refs_lf.join(visited, left_on=citing, right_on="_ego_id", how="semi").join(
            visited, left_on=cited, right_on="_ego_id", how="semi"
        )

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
            spec = self._specs[name]
            schema = spec.scan().collect_schema()
            files = sorted(p for p in spec.backing_files() if p.exists() and p.is_file())
            total_bytes = sum(p.stat().st_size for p in files)
            summary[name] = {
                "columns": {col: str(dtype) for col, dtype in schema.items()},
                "n_columns": len(schema),
                "n_files": len(files),
                "total_bytes": total_bytes,
                "files": [str(p) for p in files],
            }
        return summary

    def __repr__(self) -> str:
        return (
            f"Dataset(tables={self.available_tables()!r}, "
            f"filters={self._filters!r}, ref_filter_mode={self._ref_filter_mode!r})"
        )


__all__ = [
    "Dataset",
    "EgoDirection",
    "HitTiePolicy",
    "PathLikeStr",
    "RefFilterMode",
    "TableSpec",
    "TabularFormat",
]
