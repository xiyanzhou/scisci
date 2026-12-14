"""Lightweight DOI and inverted-index abstract normalization utilities for `scisci`.

Polars expression helpers compile to native lazy expressions for streaming execution.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, overload

import polars as pl

from scisci.schema import Cols

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|(?:dx\.)?doi\.org/|doi:\s*)",
    flags=re.IGNORECASE,
)
_DOI_PREFIX_POLARS_PATTERN = r"(?i)^(?:https?://(?:dx\.)?doi\.org/|(?:dx\.)?doi\.org/|doi:\s*)"

# Guard against corrupted sparse indices (e.g., {"word": [10**9]}).
_DENSE_ARRAY_LIMIT = 65_536


def _normalize_doi_scalar(doi: str | None) -> str | None:
    if doi is None:
        return None
    cleaned = doi.strip()
    if not cleaned:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", cleaned).strip().lower()
    return cleaned if cleaned else None


def normalize_doi_expr(col: str | pl.Expr = Cols.DOI) -> pl.Expr:
    """Return a Polars expression normalizing DOIs to lowercase without URL/scheme prefixes.

    Strips ``https://doi.org/``, ``http://dx.doi.org/``, ``doi.org/``, and ``doi:``
    prefixes, trims whitespace, lowercases, and converts empty results to ``null``.
    """
    base = pl.col(col) if isinstance(col, str) else col
    cleaned = (
        base.cast(pl.String)
        .str.strip_chars()
        .str.replace(_DOI_PREFIX_POLARS_PATTERN, "")
        .str.strip_chars()
        .str.to_lowercase()
    )
    return pl.when(cleaned.str.len_chars() > 0).then(cleaned).otherwise(None)


@overload
def normalize_doi(value: str | None) -> str | None: ...


@overload
def normalize_doi(value: pl.Expr) -> pl.Expr: ...


def normalize_doi(value: str | pl.Expr | None) -> str | pl.Expr | None:
    """Normalize a scalar DOI string or a Polars :class:`polars.Expr`.

    Examples:
        >>> normalize_doi("https://doi.org/10.1038/Nature12345")
        '10.1038/nature12345'
        >>> normalize_doi("DOI: 10.1126/SCIENCE.123")
        '10.1126/science.123'
    """
    if isinstance(value, pl.Expr):
        return normalize_doi_expr(value)
    return _normalize_doi_scalar(value)


def reconstruct_abstract_inverted_index(
    inverted_index: str | Mapping[str, Sequence[int]] | None,
) -> str | None:
    """Reconstruct plain-text abstract from a JSON-encoded or dict inverted index.

    Accepts either a JSON string or a ``Mapping[str, Sequence[int]]`` mapping tokens
    to 0-based positions. Runs in O(N) time for normal dense indices, falling back
    to sorted sparse assembly when positions contain extreme gaps.

    Returns ``None`` if the input is ``None``, empty, malformed, or yields only
    whitespace.
    """
    if inverted_index is None:
        return None

    mapping: Any
    if isinstance(inverted_index, str):
        raw = inverted_index.strip()
        if not raw or raw in ("{}", "null", "None"):
            return None
        try:
            mapping = json.loads(raw)
        except (ValueError, TypeError):
            return None
    else:
        mapping = inverted_index

    if not isinstance(mapping, Mapping) or not mapping:
        return None

    max_pos = -1
    total_tokens = 0
    for positions in mapping.values():
        if not isinstance(positions, (list, tuple)):
            continue
        for pos in positions:
            if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                if pos > max_pos:
                    max_pos = pos
                total_tokens += 1

    if total_tokens == 0 or max_pos < 0:
        return None

    if max_pos <= max(2 * total_tokens + 64, _DENSE_ARRAY_LIMIT):
        slots: list[str | None] = [None] * (max_pos + 1)
        for token, positions in mapping.items():
            if not isinstance(positions, (list, tuple)):
                continue
            token_str = str(token)
            for pos in positions:
                if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                    slots[pos] = token_str
        text = " ".join(t for t in slots if t is not None).strip()
    else:
        pairs: list[tuple[int, str]] = []
        for token, positions in mapping.items():
            if not isinstance(positions, (list, tuple)):
                continue
            token_str = str(token)
            for pos in positions:
                if isinstance(pos, int) and not isinstance(pos, bool) and pos >= 0:
                    pairs.append((pos, token_str))
        pairs.sort(key=lambda item: item[0])
        text = " ".join(tok for _, tok in pairs).strip()

    return text if text else None


def reconstruct_abstract_expr(
    col: str | pl.Expr = "abstract_inverted_index",
) -> pl.Expr:
    """Return a lazy Polars expression decoding inverted-index JSON strings into plain text."""
    base = pl.col(col) if isinstance(col, str) else col
    return base.map_elements(
        reconstruct_abstract_inverted_index,
        return_dtype=pl.String,
        skip_nulls=True,
    )


__all__ = [
    "normalize_doi",
    "normalize_doi_expr",
    "reconstruct_abstract_expr",
    "reconstruct_abstract_inverted_index",
]
