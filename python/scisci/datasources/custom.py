"""Universal lazy adapter (`CustomDataset` + `TableSpec`) for arbitrary bibliometric datasets.

Covers Scopus, Crossref, Lens.org, PatentsView, or any custom/private tabular dataset
backed by Parquet, Arrow IPC/Feather, CSV, TSV, NDJSON/JSONL, :class:`polars.LazyFrame`,
:class:`polars.DataFrame`, :class:`pyarrow.Table`, or :class:`pyarrow.dataset.Dataset`.
"""

from __future__ import annotations

import glob as _glob
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import polars as pl
import pyarrow as pa
import pyarrow.dataset as pa_ds

from scisci.datasources.base import BibDatabase, PathLikeStr, RefFilterMode, scan_parquet_source
from scisci.filters import Filter
from scisci.io.text import normalize_doi_expr
from scisci.schema import (
    CANONICAL_SCHEMAS,
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    validate_table,
)

# Friendly table-name aliases accepted by CustomDataset (maps into canonical TableName).
_TABLE_ALIASES: dict[str, str] = {
    "publications": str(TableName.PAPERS),
    "references": str(TableName.PAPER_REFS),
    "paa": str(TableName.PAPER_AUTHOR_AFFILIATION),
    "journals": str(TableName.SOURCES),
    "paper_text": str(TableName.PAPER_ABSTRACTS),
}

_FORMAT_SUFFIXES: dict[str, str] = {
    ".parquet": "parquet",
    ".pq": "parquet",
    ".ipc": "ipc",
    ".arrow": "ipc",
    ".feather": "ipc",
    ".tsv": "tsv",
    ".tsv.gz": "tsv",
    ".csv": "csv",
    ".csv.gz": "csv",
    ".txt": "csv",
    ".jsonl": "ndjson",
    ".ndjson": "ndjson",
    ".jsonl.gz": "ndjson",
    ".ndjson.gz": "ndjson",
}


def _detect_path_format(path_str: str) -> str:
    lower = path_str.lower()
    for suffix, fmt in sorted(_FORMAT_SUFFIXES.items(), key=lambda kv: -len(kv[0])):
        if lower.endswith(suffix):
            return fmt
    p = Path(path_str)
    if p.is_dir():
        for child in sorted(p.iterdir()):
            if child.is_file():
                cl = child.name.lower()
                for suffix, fmt in sorted(_FORMAT_SUFFIXES.items(), key=lambda kv: -len(kv[0])):
                    if cl.endswith(suffix):
                        return fmt
    raise ValueError(
        f"Cannot infer tabular format from path {path_str!r}; supported extensions: "
        f"{sorted(_FORMAT_SUFFIXES)}"
    )


def _expand_source_files(source: PathLikeStr | Sequence[PathLikeStr]) -> list[Path]:
    items = [source] if isinstance(source, (str, os.PathLike)) else list(source)
    files: list[Path] = []
    for item in items:
        s = os.fspath(item)
        if any(ch in s for ch in "*?["):
            files.extend(Path(m) for m in sorted(_glob.glob(s)))
        else:
            p = Path(s)
            if p.is_dir():
                files.extend(sorted(c for c in p.iterdir() if c.is_file()))
            elif p.is_file():
                files.append(p)
    return files


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Declarative lazy source, column mapping, and casting specification for :class:`CustomDataset`.

    Parameters
    ----------
    source:
        File path, glob pattern, sequence of paths (Parquet, IPC/Arrow/Feather,
        CSV/TSV, NDJSON/JSONL), :class:`polars.LazyFrame`, :class:`polars.DataFrame`,
        :class:`pyarrow.Table`, or :class:`pyarrow.dataset.Dataset`.
    columns:
        Mapping of ``{canonical_column_name: raw_source_column_name}``, e.g.,
        ``{"paper_id": "EID", "year": "Year", "doi": "DOI"}``.
    dtypes:
        Optional mapping of ``{canonical_column_name: polars.DataType}`` to cast
        lazily after renaming.
    separator:
        Optional explicit field delimiter for CSV/TSV files (defaults to ``"\\t"``
        for ``.tsv`` and ``","`` for ``.csv``).
    has_header:
        Whether delimited text files include a header row (default ``True``).
    normalize_doi:
        When ``True`` (default) and ``doi`` is present as a string column, lazily
        normalizes DOIs to lowercase without ``https://doi.org/`` prefixes.
    defaults:
        Optional mapping of ``{canonical_column_name: default_value}`` injected
        lazily when absent from the source.
    scan_kwargs:
        Additional keyword arguments forwarded to the underlying Polars ``scan_*`` call.
    """

    source: Any
    columns: Mapping[str, str] = field(default_factory=dict)
    dtypes: Mapping[str, pl.DataType] | None = None
    separator: str | None = None
    has_header: bool = True
    normalize_doi: bool = True
    defaults: Mapping[str, Any] = field(default_factory=dict)
    scan_kwargs: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_source_mapping(
        cls,
        source: Any,
        source_to_canonical: Mapping[str, str],
        *,
        dtypes: Mapping[str, pl.DataType] | None = None,
        separator: str | None = None,
        has_header: bool = True,
        normalize_doi: bool = True,
        defaults: Mapping[str, Any] = (),  # type: ignore[assignment]
        scan_kwargs: Mapping[str, Any] = (),  # type: ignore[assignment]
    ) -> TableSpec:
        """Construct a :class:`TableSpec` using ``{source_col: canonical_col}`` order."""
        return cls(
            source=source,
            columns={canon: src for src, canon in source_to_canonical.items()},
            dtypes=dtypes,
            separator=separator,
            has_header=has_header,
            normalize_doi=normalize_doi,
            defaults=dict(defaults) if defaults else {},
            scan_kwargs=dict(scan_kwargs) if scan_kwargs else {},
        )

    def to_column_mapping(self) -> ColumnMapping:
        """Build a :class:`scisci.schema.ColumnMapping` (`source -> canonical`) from this spec."""
        return ColumnMapping(
            rename={src: canon for canon, src in self.columns.items()},
            casts=dict(self.dtypes) if self.dtypes is not None else {},
            defaults=dict(self.defaults),
        )

    def backing_files(self) -> list[Path]:
        """Return backing filesystem paths if ``source`` is path-based, else ``[]``."""
        if isinstance(self.source, (str, os.PathLike)):
            return _expand_source_files(self.source)
        if isinstance(self.source, Sequence) and not isinstance(self.source, (bytes, bytearray)):
            if all(isinstance(x, (str, os.PathLike)) for x in self.source):
                return _expand_source_files(self.source)
        return []

    def scan_raw(self) -> pl.LazyFrame:
        """Return an unprojected :class:`polars.LazyFrame` for :attr:`source`."""
        src = self.source
        if isinstance(src, pl.LazyFrame):
            return src
        if isinstance(src, pl.DataFrame):
            return src.lazy()
        if isinstance(src, pa.Table):
            # Polars 2.2: use `pl.DataFrame(pa_table)` for zero-copy Arrow import.
            return pl.DataFrame(src).lazy()
        if isinstance(src, pa_ds.Dataset):
            return pl.scan_pyarrow_dataset(src)

        if isinstance(src, (str, os.PathLike)) or (
            isinstance(src, Sequence)
            and not isinstance(src, (bytes, bytearray))
            and len(src) > 0
            and all(isinstance(x, (str, os.PathLike)) for x in src)
        ):
            target: Any
            if isinstance(src, (str, os.PathLike)):
                path_str = os.fspath(src)
                fmt = _detect_path_format(path_str)
                p = Path(path_str)
                if p.is_dir():
                    files = _expand_source_files(p)
                    if not files:
                        raise FileNotFoundError(f"Directory '{p}' contains no readable data files")
                    target = [str(f) for f in files]
                else:
                    target = path_str
            else:
                path_list = [os.fspath(x) for x in src]
                fmt = _detect_path_format(path_list[0])
                target = path_list[0] if len(path_list) == 1 else path_list

            kwargs = dict(self.scan_kwargs)
            if fmt == "parquet":
                return scan_parquet_source(target, **kwargs)
            if fmt == "ipc":
                return pl.scan_ipc(target, **kwargs)
            if fmt == "tsv":
                sep = self.separator if self.separator is not None else "\t"
                return pl.scan_csv(
                    target, separator=sep, has_header=self.has_header, **kwargs
                )
            if fmt == "csv":
                sep = self.separator if self.separator is not None else ","
                return pl.scan_csv(
                    target, separator=sep, has_header=self.has_header, **kwargs
                )
            if fmt == "ndjson":
                return pl.scan_ndjson(target, **kwargs)

        # Duck-typed pandas DataFrame or Arrow-compatible tabular object.
        if type(src).__module__.startswith("pandas"):
            return pl.from_pandas(src).lazy()
        if hasattr(src, "__arrow_c_stream__") or hasattr(src, "__arrow_c_array__"):
            return pl.DataFrame(src).lazy()

        raise TypeError(
            f"Unsupported TableSpec source type {type(src).__name__!r}. Expected path/glob, "
            "polars.LazyFrame, polars.DataFrame, pyarrow.Table, or pyarrow.dataset.Dataset."
        )

    def scan(self, *, canonical: bool = True, strict_mapping: bool = False) -> pl.LazyFrame:
        """Scan :attr:`source` lazily, optionally applying column mapping, casts, and DOI normalization."""
        lf = self.scan_raw()
        if not canonical:
            return lf
        mapping = self.to_column_mapping()
        lf = mapping.apply(lf, strict=strict_mapping)
        if self.normalize_doi:
            schema = lf.collect_schema()
            if Cols.DOI in schema and schema[Cols.DOI] == pl.String:
                lf = lf.with_columns(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        return lf


# Alias for callers who also import `scisci.schema.TableSpec` in the same namespace.
TableSourceSpec = TableSpec


def _normalize_table_key(key: str | TableName) -> str:
    raw = str(key)
    return _TABLE_ALIASES.get(raw, raw)


class CustomDataset(BibDatabase):
    """Universal lazy adapter accepting arbitrary user-supplied tables via :class:`TableSpec`.

    Parameters
    ----------
    tables:
        Mapping of table names (canonical :class:`scisci.schema.TableName`, friendly
        aliases such as ``"publications"``/``"references"``/``"paa"``/``"journals"``,
        or arbitrary custom names) to :class:`TableSpec` instances (or raw sources
        auto-wrapped in a default :class:`TableSpec`).
    filters:
        Optional global :class:`scisci.filters.Filter` pushed down onto ``papers``
        and semi-joined onto relational tables.
    canonical:
        When ``True`` (default), applies each :class:`TableSpec`'s column mapping,
        casts, defaults, and DOI normalization.
    validate:
        When ``True`` (default), lazily inspects ``collect_schema()`` on init to
        verify mapped columns exist and required canonical join keys are present.
    strict_types:
        When ``True`` (along with ``validate=True``), enforces exact canonical Polars
        dtypes via :func:`scisci.schema.validate_table`.
    """

    datasource_name: ClassVar[str] = "custom"

    def __init__(
        self,
        tables: Mapping[str | TableName, TableSpec | Any],
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
        validate: bool = True,
        strict_types: bool = False,
        path: PathLikeStr | None = None,
    ) -> None:
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        self._specs: dict[str, TableSpec] = {}
        for raw_name, spec_or_source in tables.items():
            key = _normalize_table_key(raw_name)
            spec = (
                spec_or_source
                if isinstance(spec_or_source, TableSpec)
                else TableSpec(source=spec_or_source)
            )
            self._specs[key] = spec

        if validate and self.canonical:
            self.validate_schemas(strict_types=strict_types)

    def validate_schemas(self, *, strict_types: bool = False) -> None:
        """Lazily validate all registered table schemas via ``collect_schema()`` without scanning rows."""
        for name, spec in self._specs.items():
            # Verify explicitly mapped source columns exist.
            lf = spec.scan(canonical=True, strict_mapping=True)
            schema = lf.collect_schema()
            try:
                table_enum = TableName(name)
            except ValueError:
                # Arbitrary user-defined table name outside canonical TableName enum.
                continue

            if strict_types:
                validate_table(table_enum, schema, strict_types=True)
            else:
                canonical_spec = CANONICAL_SCHEMAS[table_enum]
                missing = [
                    col
                    for col in canonical_spec.required_columns
                    if col not in schema
                ]
                if missing:
                    raise SchemaValidationError(
                        f"CustomDataset table '{name}': missing required canonical column(s) "
                        f"{missing} (available: {schema.names()})"
                    )

    def available_tables(self) -> list[str]:
        return sorted(self._specs)

    def _table_files(self, name: str) -> list[Path]:
        key = _normalize_table_key(name)
        spec = self._specs.get(key)
        return spec.backing_files() if spec is not None else []

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical:
            return None
        key = _normalize_table_key(name)
        spec = self._specs.get(key)
        return spec.to_column_mapping() if spec is not None else None

    def _scan_table(self, name: str) -> pl.LazyFrame:
        key = _normalize_table_key(name)
        spec = self._specs.get(key)
        if spec is None:
            raise KeyError(
                f"CustomDataset table '{name}' is not registered "
                f"(available: {self.available_tables()})"
            )
        return spec.scan(canonical=self.canonical, strict_mapping=False)

    def __getitem__(self, name: str | TableName) -> pl.LazyFrame:
        """Convenience bracket accessor for any canonical or custom user-named table."""
        return self.table(_normalize_table_key(name))

    def __repr__(self) -> str:
        return (
            f"CustomDataset(tables={self.available_tables()!r}, "
            f"canonical={self.canonical}, filters={self.filters!r})"
        )


__all__ = [
    "CustomDataset",
    "TableSourceSpec",
    "TableSpec",
]
