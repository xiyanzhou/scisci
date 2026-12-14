"""Composable lazy Filter AST compiling directly to Polars expressions for Parquet pushdown.

Examples:
    >>> from scisci.filters import Filter, year, doc_type, valid_abstract
    >>> f = year(2010, 2024) & doc_type(["article", "review"]) & ~Filter.language("zxx")
    >>> expr = f.to_expr()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from scisci.schema import Cols, ColumnMapping


def _col_name(col: str, mapping: ColumnMapping | None) -> str:
    return mapping.resolve_column(col) if mapping is not None else col


class Filter(ABC):
    """Base class for composable, immutable lazy filter expressions."""

    def __and__(self, other: Filter) -> Filter:
        if not isinstance(other, Filter):
            return NotImplemented
        left = self.children if isinstance(self, AndFilter) else (self,)
        right = other.children if isinstance(other, AndFilter) else (other,)
        return AndFilter(children=left + right)

    def __or__(self, other: Filter) -> Filter:
        if not isinstance(other, Filter):
            return NotImplemented
        left = self.children if isinstance(self, OrFilter) else (self,)
        right = other.children if isinstance(other, OrFilter) else (other,)
        return OrFilter(children=left + right)

    def __invert__(self) -> Filter:
        if isinstance(self, NotFilter):
            return self.child
        return NotFilter(child=self)

    @abstractmethod
    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        """Compile this filter AST into a Polars :class:`polars.Expr` for predicate pushdown."""

    @abstractmethod
    def required_columns(self) -> frozenset[str]:
        """Return canonical column names referenced by this filter."""

    def apply(
        self,
        lf: pl.LazyFrame,
        mapping: ColumnMapping | None = None,
    ) -> pl.LazyFrame:
        """Filter a Polars :class:`polars.LazyFrame` lazily using this predicate."""
        return lf.filter(self.to_expr(mapping=mapping))

    # Ergonomic static constructors mirroring module-level helper functions
    @staticmethod
    def year(
        start: int | None = None,
        end: int | None = None,
        *,
        inclusive: bool = True,
        col: str = Cols.YEAR,
    ) -> YearFilter:
        return year(start=start, end=end, inclusive=inclusive, col=col)

    @staticmethod
    def doc_type(
        values: str | Sequence[str],
        *,
        case_insensitive: bool = False,
        col: str = Cols.DOC_TYPE,
    ) -> StringMatchFilter:
        return doc_type(values=values, case_insensitive=case_insensitive, col=col)

    @staticmethod
    def field(
        values: str | int | Sequence[str | int],
        *,
        col: str = Cols.FIELD_ID,
    ) -> IsInFilter:
        return field(values=values, col=col)

    @staticmethod
    def source(
        values: str | int | Sequence[str | int],
        *,
        col: str = Cols.SOURCE_ID,
    ) -> IsInFilter:
        return source(values=values, col=col)

    @staticmethod
    def language(
        values: str | Sequence[str],
        *,
        case_insensitive: bool = False,
        col: str = Cols.LANGUAGE,
    ) -> StringMatchFilter:
        return language(values=values, case_insensitive=case_insensitive, col=col)

    @staticmethod
    def valid_abstract(
        *,
        min_chars: int = 1,
        col: str = Cols.ABSTRACT,
        flag_col: str | None = None,
    ) -> ValidAbstractFilter:
        return valid_abstract(min_chars=min_chars, col=col, flag_col=flag_col)

    @staticmethod
    def isin(col: str, values: Sequence[Any]) -> IsInFilter:
        return isin(col=col, values=values)

    @staticmethod
    def expr(expression: pl.Expr, *, columns: Iterable[str] = ()) -> ExprFilter:
        return expr(expression=expression, columns=columns)


@dataclass(frozen=True, slots=True)
class AndFilter(Filter):
    """Logical conjunction (`&`) of two or more filters."""

    children: tuple[Filter, ...]

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        exprs = [child.to_expr(mapping=mapping) for child in self.children]
        result = exprs[0]
        for nxt in exprs[1:]:
            result = result & nxt
        return result

    def required_columns(self) -> frozenset[str]:
        cols: set[str] = set()
        for child in self.children:
            cols.update(child.required_columns())
        return frozenset(cols)


@dataclass(frozen=True, slots=True)
class OrFilter(Filter):
    """Logical disjunction (`|`) of two or more filters."""

    children: tuple[Filter, ...]

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        exprs = [child.to_expr(mapping=mapping) for child in self.children]
        result = exprs[0]
        for nxt in exprs[1:]:
            result = result | nxt
        return result

    def required_columns(self) -> frozenset[str]:
        cols: set[str] = set()
        for child in self.children:
            cols.update(child.required_columns())
        return frozenset(cols)


@dataclass(frozen=True, slots=True)
class NotFilter(Filter):
    """Logical negation (`~`) of a filter."""

    child: Filter

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        return ~self.child.to_expr(mapping=mapping)

    def required_columns(self) -> frozenset[str]:
        return self.child.required_columns()


@dataclass(frozen=True, slots=True)
class YearFilter(Filter):
    """Publication year range filter pushing down cleanly to Parquet statistics."""

    start: int | None = None
    end: int | None = None
    inclusive: bool = True
    col: str = Cols.YEAR

    def __post_init__(self) -> None:
        if self.start is None and self.end is None:
            raise ValueError("YearFilter requires at least one of 'start' or 'end'")
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(
                f"YearFilter 'start' ({self.start}) cannot be greater than 'end' ({self.end})"
            )

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        c = pl.col(_col_name(self.col, mapping))
        if self.start is not None and self.end is not None:
            if self.start == self.end and self.inclusive:
                return c == self.start
            closed = "both" if self.inclusive else "none"
            return c.is_between(self.start, self.end, closed=closed)
        if self.start is not None:
            return (c >= self.start) if self.inclusive else (c > self.start)
        assert self.end is not None
        return (c <= self.end) if self.inclusive else (c < self.end)

    def required_columns(self) -> frozenset[str]:
        return frozenset({self.col})


@dataclass(frozen=True, slots=True)
class StringMatchFilter(Filter):
    """Equality or membership filter over string columns with optional case folding."""

    col: str
    values: tuple[str, ...]
    case_insensitive: bool = False

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        if not self.values:
            return pl.lit(False)
        c = pl.col(_col_name(self.col, mapping))
        if self.case_insensitive:
            c = c.str.to_lowercase()
            targets = tuple(v.lower() for v in self.values)
        else:
            targets = self.values
        if len(targets) == 1:
            return c == targets[0]
        return c.is_in(list(targets))

    def required_columns(self) -> frozenset[str]:
        return frozenset({self.col})


@dataclass(frozen=True, slots=True)
class IsInFilter(Filter):
    """Equality or set-membership filter over arbitrary scalar columns."""

    col: str
    values: tuple[Any, ...]

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        if not self.values:
            return pl.lit(False)
        c = pl.col(_col_name(self.col, mapping))
        if len(self.values) == 1:
            return c == self.values[0]
        return c.is_in(list(self.values))

    def required_columns(self) -> frozenset[str]:
        return frozenset({self.col})


@dataclass(frozen=True, slots=True)
class ValidAbstractFilter(Filter):
    """Filter keeping only records with a non-empty valid abstract (or precomputed boolean flag)."""

    min_chars: int = 1
    col: str = Cols.ABSTRACT
    flag_col: str | None = None

    def __post_init__(self) -> None:
        if self.min_chars < 1:
            raise ValueError(f"min_chars must be >= 1, got {self.min_chars}")

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        if self.flag_col is not None:
            return pl.col(_col_name(self.flag_col, mapping)).fill_null(False)
        c = pl.col(_col_name(self.col, mapping))
        return c.is_not_null() & (c.str.strip_chars().str.len_chars() >= self.min_chars)

    def required_columns(self) -> frozenset[str]:
        if self.flag_col is not None:
            return frozenset({self.flag_col})
        return frozenset({self.col})


@dataclass(frozen=True, slots=True)
class ExprFilter(Filter):
    """Escape-hatch filter wrapping an arbitrary Polars :class:`polars.Expr`."""

    expression: pl.Expr
    columns: frozenset[str] = frozenset()

    def to_expr(self, mapping: ColumnMapping | None = None) -> pl.Expr:
        if mapping is None or not mapping.rename:
            return self.expression
        # Note: custom expressions are assumed to reference the target schema directly unless
        # callers construct them via `mapping.resolve_column(...)`.
        return self.expression

    def required_columns(self) -> frozenset[str]:
        if self.columns:
            return self.columns
        return frozenset(self.expression.meta.root_names())


def _normalize_str_values(values: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        return (values,)
    return tuple(values)


def _normalize_scalar_values(values: str | int | Sequence[Any]) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, int, float)):
        return (values,)
    return tuple(values)


def year(
    start: int | None = None,
    end: int | None = None,
    *,
    inclusive: bool = True,
    col: str = Cols.YEAR,
) -> YearFilter:
    """Create a publication year range filter."""
    return YearFilter(start=start, end=end, inclusive=inclusive, col=col)


def doc_type(
    values: str | Sequence[str],
    *,
    case_insensitive: bool = False,
    col: str = Cols.DOC_TYPE,
) -> StringMatchFilter:
    """Create a document type filter (e.g., ``doc_type(["article", "review"])``)."""
    return StringMatchFilter(
        col=col,
        values=_normalize_str_values(values),
        case_insensitive=case_insensitive,
    )


def field(
    values: str | int | Sequence[str | int],
    *,
    col: str = Cols.FIELD_ID,
) -> IsInFilter:
    """Create a field/topic identifier filter."""
    return IsInFilter(col=col, values=_normalize_scalar_values(values))


def source(
    values: str | int | Sequence[str | int],
    *,
    col: str = Cols.SOURCE_ID,
) -> IsInFilter:
    """Create a venue/source identifier filter."""
    return IsInFilter(col=col, values=_normalize_scalar_values(values))


def language(
    values: str | Sequence[str],
    *,
    case_insensitive: bool = False,
    col: str = Cols.LANGUAGE,
) -> StringMatchFilter:
    """Create a publication language filter (e.g., ``language("en")``)."""
    return StringMatchFilter(
        col=col,
        values=_normalize_str_values(values),
        case_insensitive=case_insensitive,
    )


def valid_abstract(
    *,
    min_chars: int = 1,
    col: str = Cols.ABSTRACT,
    flag_col: str | None = None,
) -> ValidAbstractFilter:
    """Create a filter retaining records with a valid non-empty abstract."""
    return ValidAbstractFilter(min_chars=min_chars, col=col, flag_col=flag_col)


def isin(col: str, values: Sequence[Any]) -> IsInFilter:
    """Create a general set-membership filter on column `col`."""
    return IsInFilter(col=col, values=tuple(values))


def expr(expression: pl.Expr, *, columns: Iterable[str] = ()) -> ExprFilter:
    """Wrap an arbitrary Polars :class:`polars.Expr` as a composable :class:`Filter`."""
    return ExprFilter(expression=expression, columns=frozenset(columns))


__all__ = [
    "AndFilter",
    "ExprFilter",
    "Filter",
    "IsInFilter",
    "NotFilter",
    "OrFilter",
    "StringMatchFilter",
    "ValidAbstractFilter",
    "YearFilter",
    "doc_type",
    "expr",
    "field",
    "isin",
    "language",
    "source",
    "valid_abstract",
    "year",
]
