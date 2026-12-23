"""Direct tabular file and DataFrame input/output for ``scisci``.

Every ``scisci`` metric and network function accepts a *table input*: a file path
(Parquet, Arrow IPC/Feather, CSV, TSV, NDJSON/JSONL, optionally gzip-compressed text),
a glob pattern, a directory, a list of paths, a :class:`polars.DataFrame` or
:class:`polars.LazyFrame`, a :class:`pyarrow.Table` or :class:`pyarrow.dataset.Dataset`,
or any pandas / Arrow C stream / DataFrame-interchange table. Results can be written
straight to disk with an ``output=`` path whose suffix selects the file format.
"""

from __future__ import annotations

import glob as _glob
import gzip
import importlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal, TypeAlias, TypeVar, cast

import polars as pl

PathLikeStr: TypeAlias = str | os.PathLike[str]
OutputPath: TypeAlias = str | os.PathLike[str]
TableInput: TypeAlias = pl.LazyFrame | pl.DataFrame | PathLikeStr | Sequence[PathLikeStr] | Any
ColSpec: TypeAlias = str | tuple[str, ...] | Mapping[str, str]

TabularFormat = Literal["parquet", "ipc", "csv", "tsv", "ndjson"]

T = TypeVar("T")

_FORMAT_SUFFIXES: tuple[tuple[str, TabularFormat], ...] = (
    (".ndjson.gz", "ndjson"),
    (".jsonl.gz", "ndjson"),
    (".tsv.gz", "tsv"),
    (".csv.gz", "csv"),
    (".parquet", "parquet"),
    (".feather", "ipc"),
    (".ndjson", "ndjson"),
    (".arrow", "ipc"),
    (".jsonl", "ndjson"),
    (".ipc", "ipc"),
    (".tsv", "tsv"),
    (".tab", "tsv"),
    (".csv", "csv"),
    (".txt", "csv"),
    (".pq", "parquet"),
)

_SUPPORTED_INPUT_MESSAGE = (
    "file paths (.parquet, .csv, .tsv, .ipc/.arrow/.feather, .ndjson/.jsonl, optionally "
    ".gz for text formats), globs, directories, lists of paths, polars.DataFrame, "
    "polars.LazyFrame, pyarrow.Table, pyarrow.dataset.Dataset, or pandas / Arrow C stream / "
    "DataFrame-interchange tables"
)

_CSV_INFER_SCHEMA_LENGTH = 10_000


def _detect_format(path: str) -> TabularFormat | None:
    """Return the tabular format implied by the suffix of ``path`` (``None`` if unknown)."""
    lower = path.lower()
    for suffix, fmt in _FORMAT_SUFFIXES:
        if lower.endswith(suffix):
            return fmt
    return None


def _has_glob(path: str) -> bool:
    return any(ch in path for ch in "*?[")


def _is_path_sequence(value: Any) -> bool:
    """Return ``True`` for a non-empty list/tuple of ``str`` / ``PathLike`` (never ``str``)."""
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) > 0
        and all(isinstance(item, (str, os.PathLike)) for item in value)
    )


def _list_directory(directory: str) -> list[str]:
    return sorted(
        str(child)
        for child in Path(directory).rglob("*")
        if child.is_file() and not child.name.startswith(".")
    )


def _resolve_files(items: Sequence[PathLikeStr]) -> tuple[TabularFormat, list[str]]:
    """Expand paths, globs, and directories into a homogeneous list of data files."""
    entries: list[tuple[str, TabularFormat | None, bool]] = []
    for item in items:
        raw = os.fspath(item)
        if os.path.isdir(raw):
            found = _list_directory(raw)
            if not found:
                raise FileNotFoundError(f"Directory '{raw}' contains no files")
            entries.extend((f, _detect_format(f), False) for f in found)
        elif os.path.exists(raw):
            entries.append((raw, _detect_format(raw), True))
        elif _has_glob(raw):
            matches = sorted(
                m
                for m in _glob.glob(raw, recursive=True)
                if os.path.isfile(m) and not os.path.basename(m).startswith(".")
            )
            if not matches:
                raise FileNotFoundError(f"No files match pattern '{raw}'")
            entries.extend((m, _detect_format(m), False) for m in matches)
        else:
            raise FileNotFoundError(f"Table file or directory does not exist: '{raw}'")

    fmt: TabularFormat | None = next((f for _, f, _ in entries if f is not None), None)
    if fmt is None:
        sample = entries[0][0] if entries else "<empty>"
        supported = sorted({suffix for suffix, _ in _FORMAT_SUFFIXES})
        raise ValueError(
            f"Cannot infer tabular format from {sample!r}; supported extensions: {supported}"
        )

    files: list[str] = []
    for path, entry_fmt, explicit in entries:
        if entry_fmt == fmt:
            files.append(path)
        elif explicit:
            supported = sorted({suffix for suffix, _ in _FORMAT_SUFFIXES})
            if entry_fmt is None:
                raise ValueError(
                    f"Unsupported table file extension for {path!r}; supported: {supported}"
                )
            raise ValueError(
                f"Cannot mix tabular formats in one input ({fmt!r} and {entry_fmt!r}): {path!r}"
            )
    return fmt, files


def _scan_files(items: Sequence[PathLikeStr]) -> pl.LazyFrame:
    fmt, files = _resolve_files(items)
    target: Any = files[0] if len(files) == 1 else files
    if fmt == "parquet":
        return pl.scan_parquet(target)
    if fmt == "ipc":
        return pl.scan_ipc(target)
    if fmt == "ndjson":
        return pl.scan_ndjson(target)
    if fmt == "tsv":
        return pl.scan_csv(
            target,
            separator="\t",
            try_parse_dates=False,
            infer_schema_length=_CSV_INFER_SCHEMA_LENGTH,
        )
    return pl.scan_csv(
        target,
        try_parse_dates=False,
        infer_schema_length=_CSV_INFER_SCHEMA_LENGTH,
    )


def _has_mro_class(obj: Any, mod_root: str, names: tuple[str, ...]) -> bool:
    """Return ``True`` if any class in ``type(obj).__mro__`` matches ``mod_root`` and ``names``."""
    prefix = f"{mod_root}."
    return any(
        (c.__module__ == mod_root or c.__module__.startswith(prefix)) and c.__name__ in names
        for c in type(obj).__mro__
    )


def _is_pyarrow_dataset(obj: Any) -> bool:
    """Return ``True`` when ``obj`` is a ``pyarrow.dataset.Dataset`` without importing pyarrow."""
    return _has_mro_class(obj, "pyarrow", ("Dataset",))


def _is_pyarrow_record_batch(obj: Any) -> bool:
    """Return ``True`` when ``obj`` is a ``pyarrow.RecordBatch`` without importing pyarrow."""
    return _has_mro_class(obj, "pyarrow", ("RecordBatch",))


def _is_pandas_1d(obj: Any) -> bool:
    """Return ``True`` for ``pandas.Series`` / ``pandas.Index`` (and subclasses) without importing pandas."""
    return _has_mro_class(obj, "pandas", ("Series", "Index"))


def _is_1d_array_like(obj: Any) -> bool:
    """Return ``True`` for 1-D series/array objects that must not be treated as table sources."""
    return (
        isinstance(obj, pl.Series)
        or _is_pandas_1d(obj)
        or _has_mro_class(obj, "pyarrow", ("Array", "ChunkedArray"))
    )


def is_table_source(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a single table source (as opposed to a list/series of IDs).

    Strings and path-likes are treated as file paths; Python sequences/sets/dicts and
    1-D series/arrays (``polars.Series``, ``pandas.Series``, ``pandas.Index``,
    ``pyarrow.Array`` / ``ChunkedArray``) are *not* table sources.
    """
    if isinstance(obj, (list, tuple, set, frozenset, dict, bytes, bytearray)) or _is_1d_array_like(
        obj
    ):
        return False
    if isinstance(obj, (pl.DataFrame, pl.LazyFrame, str, os.PathLike)):
        return True
    return (
        is_pandas_frame(obj)
        or _is_pyarrow_dataset(obj)
        or _is_pyarrow_record_batch(obj)
        or hasattr(obj, "__arrow_c_stream__")
        or hasattr(obj, "__dataframe__")
    )


def scan_table(source: TableInput) -> pl.LazyFrame:
    """Return ``source`` as a :class:`polars.LazyFrame` without reading rows eagerly.

    Accepts file paths (format detected from the suffix: ``.parquet``/``.pq``,
    ``.csv``/``.txt``, ``.tsv``/``.tab``, ``.ipc``/``.arrow``/``.feather``,
    ``.ndjson``/``.jsonl``; ``.gz`` for the text formats), glob patterns, directories,
    sequences of paths, ``polars.DataFrame``/``LazyFrame``, ``pyarrow.Table``,
    ``pyarrow.RecordBatch``, ``pyarrow.dataset.Dataset``, and pandas / Arrow C stream /
    DataFrame-interchange tables.

    Raises
    ------
    FileNotFoundError
        If a path, directory, or glob matches nothing.
    ValueError
        If a file extension is unsupported or formats are mixed.
    TypeError
        If ``source`` is of an unsupported type.
    """
    if isinstance(source, pl.LazyFrame):
        return source
    if isinstance(source, pl.DataFrame):
        return source.lazy()
    if isinstance(source, (str, os.PathLike)):
        return _scan_files([source])
    if _is_path_sequence(source):
        return _scan_files(source)
    if _is_1d_array_like(source):
        raise TypeError(
            f"Unsupported table input of type {type(source).__name__!r}. "
            f"Expected one of: {_SUPPORTED_INPUT_MESSAGE}."
        )
    if _is_pyarrow_dataset(source):
        return pl.scan_pyarrow_dataset(source)
    if is_pandas_frame(source):
        return pl.from_pandas(source).lazy()
    if hasattr(source, "__arrow_c_stream__"):
        return pl.DataFrame(source).lazy()
    if _is_pyarrow_record_batch(source):
        out = pl.from_arrow(source)
        assert isinstance(out, pl.DataFrame)
        return out.lazy()
    if hasattr(source, "__dataframe__"):
        try:
            return pl.from_dataframe(cast("Any", source)).lazy()
        except TypeError:
            pai = importlib.import_module("pyarrow.interchange")
            return pl.DataFrame(pai.from_dataframe(source)).lazy()
    raise TypeError(
        f"Unsupported table input of type {type(source).__name__!r}. "
        f"Expected one of: {_SUPPORTED_INPUT_MESSAGE}."
    )


def read_table(source: TableInput, *, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Read ``source`` into an eager :class:`polars.DataFrame` using the streaming engine.

    ``columns`` optionally projects (and orders) a subset of columns before collecting,
    so only those columns are read from Parquet/IPC/CSV sources.
    """
    lf = scan_table(source)
    if columns is not None:
        lf = lf.select([pl.col(c) for c in columns])
    return lf.collect(engine="streaming")


def _stringify_nested(df: pl.DataFrame) -> pl.DataFrame:
    """Serialize ``List`` / ``Array`` / ``Struct`` columns to JSON strings for text formats."""
    exprs: list[pl.Expr] = []
    for name, dtype in df.schema.items():
        if isinstance(dtype, (pl.List, pl.Array, pl.Struct)):
            col = pl.col(name)
            encoded = (
                pl.struct(col.alias("_"))
                .struct.json_encode()
                .str.strip_prefix('{"_":')
                .str.strip_suffix("}")
            )
            exprs.append(
                pl.when(col.is_null())
                .then(pl.lit(None, dtype=pl.String))
                .otherwise(encoded)
                .alias(name)
            )
    return df.with_columns(exprs) if exprs else df


def _write_text(df: pl.DataFrame, path: Path, *, separator: str, gzipped: bool) -> None:
    df = _stringify_nested(df)
    if gzipped:
        with gzip.open(path, "wb") as fh:
            df.write_csv(cast("IO[bytes]", fh), separator=separator)
    else:
        df.write_csv(path, separator=separator)


def write_table(frame: pl.DataFrame | pl.LazyFrame, output: OutputPath) -> pl.DataFrame:
    """Write ``frame`` to ``output`` (format chosen by suffix) and return the collected frame.

    Supported suffixes: ``.parquet``/``.pq``, ``.csv``/``.csv.gz``, ``.tsv``/``.tsv.gz``/
    ``.tab``, ``.ipc``/``.arrow``/``.feather``, ``.ndjson``/``.jsonl`` (and ``.gz`` variants).
    Nested ``List``/``Array``/``Struct`` columns are written as JSON strings in CSV/TSV.
    Missing parent directories are created.
    """
    df = frame.collect(engine="streaming") if isinstance(frame, pl.LazyFrame) else frame
    path = Path(os.fspath(output))
    lower = path.name.lower()
    fmt = _detect_format(lower)
    if fmt is None:
        supported = sorted({suffix for suffix, _ in _FORMAT_SUFFIXES})
        raise ValueError(
            f"Cannot infer output format from {os.fspath(output)!r}; supported extensions: "
            f"{supported}"
        )
    parent = path.parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)

    gzipped = lower.endswith(".gz")
    if fmt == "parquet":
        df.write_parquet(path)
    elif fmt == "ipc":
        df.write_ipc(path)
    elif fmt == "csv":
        _write_text(df, path, separator=",", gzipped=gzipped)
    elif fmt == "tsv":
        _write_text(df, path, separator="\t", gzipped=gzipped)
    elif gzipped:
        with gzip.open(path, "wb") as fh:
            df.write_ndjson(cast("IO[bytes]", fh))
    else:
        df.write_ndjson(path)
    return df


def _suffixed_output(output: OutputPath, label: str) -> Path:
    """Return ``output`` with ``label`` inserted before its data-file suffix.

    ``result.parquet`` + ``"authors"`` becomes ``result.authors.parquet``; recognized suffixes
    are preserved verbatim, including `.gz` text variants.
    """
    path = Path(os.fspath(output))
    lower = path.name.lower()
    for suffix, _ in _FORMAT_SUFFIXES:
        if lower.endswith(suffix):
            stem = path.name[: len(path.name) - len(suffix)]
            ext = path.name[len(path.name) - len(suffix) :]
            return path.with_name(f"{stem}.{label}{ext}")
    supported = sorted({suffix for suffix, _ in _FORMAT_SUFFIXES})
    raise ValueError(
        f"Cannot infer output format from {os.fspath(output)!r}; supported extensions: {supported}"
    )


def _frame_components(result: Any) -> list[tuple[str, pl.DataFrame | pl.LazyFrame]]:
    """Return the named frame fields of a ``NamedTuple`` result, in declaration order."""
    fields = getattr(result, "_fields", None)
    if not fields:
        return []
    components: list[tuple[str, pl.DataFrame | pl.LazyFrame]] = []
    for name in fields:
        value = getattr(result, str(name), None)
        if isinstance(value, (pl.DataFrame, pl.LazyFrame)):
            components.append((str(name), value))
    return components


def is_pandas_frame(obj: Any) -> bool:
    """Return ``True`` when ``obj`` is a ``pandas.DataFrame`` (or subclass) without importing pandas."""
    return _has_mro_class(obj, "pandas", ("DataFrame",))


def resolve_table_cols(
    col_spec: ColSpec,
    table_names: Sequence[str],
    *,
    default: str | None = None,
) -> tuple[str, ...]:
    """Resolve a per-table column specification across ``table_names``.

    Accepts a single column name (applied to all tables), a tuple/sequence of names
    matching ``len(table_names)``, or a ``{table_name: col_name}`` mapping.
    """
    n = len(table_names)
    if isinstance(col_spec, str):
        return (col_spec,) * n
    if isinstance(col_spec, Mapping):
        resolved: list[str] = []
        missing: list[str] = []
        for name in table_names:
            if name in col_spec:
                val = col_spec[name]
                if not isinstance(val, str):
                    raise TypeError(
                        f"Column name for table {name!r} must be str, got {type(val).__name__!r}"
                    )
                resolved.append(val)
            elif default is not None:
                resolved.append(default)
            else:
                missing.append(name)
        if missing:
            raise ValueError(
                f"Column mapping missing key(s) {missing}; expected keys: {list(table_names)}"
            )
        return tuple(resolved)
    if isinstance(col_spec, Sequence) and not isinstance(col_spec, (bytes, bytearray)):
        if len(col_spec) != n:
            raise ValueError(
                f"Expected {n} column name(s) for tables {list(table_names)}, "
                f"got {len(col_spec)}: {list(col_spec)!r}"
            )
        for item in col_spec:
            if not isinstance(item, str):
                raise TypeError(
                    f"Column names in sequence must be str, got {type(item).__name__!r}"
                )
        return tuple(col_spec)
    raise TypeError(
        f"Column specification must be str, tuple[str, ...], or Mapping[str, str], "
        f"got {type(col_spec).__name__!r}"
    )


def _to_pandas_result(result: T) -> T:
    """Convert Polars DataFrame(s) inside ``result`` to ``pandas.DataFrame``."""
    if isinstance(result, pl.DataFrame):
        return cast("T", result.to_pandas())
    if isinstance(result, tuple) and hasattr(result, "_fields"):
        converted = tuple(v.to_pandas() if isinstance(v, pl.DataFrame) else v for v in result)
        return cast("T", type(result)(*converted))
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], pl.DataFrame):
        return cast("T", (result[0].to_pandas(), result[1]))
    return result


def finalize_output(
    result: T,
    output: OutputPath | None = None,
    *,
    inputs: Sequence[Any] = (),
) -> T:
    """Write the tabular part of ``result`` to ``output`` (if given) and return ``result``.

    Handles:

    - ``DataFrame``: written and returned unchanged (or converted to ``pandas.DataFrame``
      when any entry in ``inputs`` is a ``pandas.DataFrame`` and none is a ``LazyFrame``).
    - ``LazyFrame``: written eagerly and returned re-wrapped as a ``LazyFrame`` over the
      written data, so lazy callers keep a lazy result.
    - ``(frame, meta)`` tuples: the frame is written, the tuple is returned unchanged (with
      ``frame`` converted to ``pandas.DataFrame`` on pandas input).
    - ``NamedTuple`` results such as :class:`~scisci.author.HotStreakResult` with several
      frame fields: the first (primary) table is written to ``output`` itself, and each
      subsequent table is written beside it with its field name inserted before the suffix
      (for example ``streaks.parquet`` plus ``streaks.streaks.parquet``).

    ``output`` is ignored for any other result type.
    """
    out_result: T = result
    if output is not None:
        if isinstance(result, pl.DataFrame):
            write_table(result, output)
        elif isinstance(result, pl.LazyFrame):
            out_result = cast("T", write_table(result, output).lazy())
        else:
            components = _frame_components(result)
            if components:
                for index, (label, frame) in enumerate(components):
                    write_table(frame, output if index == 0 else _suffixed_output(output, label))
            elif (
                isinstance(result, tuple)
                and len(result) == 2
                and isinstance(result[0], (pl.DataFrame, pl.LazyFrame))
            ):
                write_table(result[0], output)

    if (
        inputs
        and any(is_pandas_frame(inp) for inp in inputs)
        and not any(isinstance(inp, pl.LazyFrame) for inp in inputs)
    ):
        return _to_pandas_result(out_result)
    return out_result


__all__ = [
    "ColSpec",
    "OutputPath",
    "PathLikeStr",
    "TableInput",
    "finalize_output",
    "is_pandas_frame",
    "is_table_source",
    "read_table",
    "resolve_table_cols",
    "scan_table",
    "write_table",
]
