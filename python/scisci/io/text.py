"""Lightweight text, identifier, and abstract normalization utilities for `scisci`.

All Polars expression helpers compile to pure native Polars expressions for
streaming, zero-Python-loop execution. Abstract inverted-index reconstruction
automatically dispatches to the compiled Rust core (`scisci._core`) when
available, falling back cleanly to a fast O(N) pure-Python implementation.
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

_OPENALEX_PREFIX_RE = re.compile(
    r"^https?://(?:api\.)?openalex\.org/",
    flags=re.IGNORECASE,
)
_OPENALEX_PREFIX_POLARS_PATTERN = r"(?i)^https?://(?:api\.)?openalex\.org/"

_ORCID_PREFIX_POLARS_PATTERN = r"(?i)^https?://orcid\.org/"
_PMID_PREFIX_POLARS_PATTERN = r"(?i)^https?://pubmed\.ncbi\.nlm\.nih\.gov/"
_ROR_PREFIX_POLARS_PATTERN = r"(?i)^https?://ror\.org/"

# Guard against malicious/corrupted sparse indices (e.g., {"word": [10**9]}).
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


def _strip_openalex_prefix_scalar(identifier: str | None) -> str | None:
    if identifier is None:
        return None
    cleaned = identifier.strip()
    if not cleaned:
        return None
    cleaned = _OPENALEX_PREFIX_RE.sub("", cleaned).strip()
    return cleaned if cleaned else None


def strip_openalex_prefix_expr(col: str | pl.Expr) -> pl.Expr:
    """Return a Polars expression stripping ``https://openalex.org/`` to short IDs.

    Preserves entity prefixes (``W...``, ``A...``, ``I...``, ``S...``, ``T...``,
    ``F...``, ``domains/...``, ``fields/...``, ``subfields/...``) for zero-cost
    joins between ``OpenAlex`` and ``SciSciNetV2``.
    """
    base = pl.col(col) if isinstance(col, str) else col
    cleaned = (
        base.cast(pl.String)
        .str.strip_chars()
        .str.replace(_OPENALEX_PREFIX_POLARS_PATTERN, "")
        .str.strip_chars()
    )
    return pl.when(cleaned.str.len_chars() > 0).then(cleaned).otherwise(None)


@overload
def strip_openalex_prefix(value: str | None) -> str | None: ...


@overload
def strip_openalex_prefix(value: pl.Expr) -> pl.Expr: ...


def strip_openalex_prefix(value: str | pl.Expr | None) -> str | pl.Expr | None:
    """Strip the ``https://openalex.org/`` URL prefix from a scalar ID or Polars expression."""
    if isinstance(value, pl.Expr):
        return strip_openalex_prefix_expr(value)
    return _strip_openalex_prefix_scalar(value)


def strip_url_prefix_expr(col: str | pl.Expr, pattern: str) -> pl.Expr:
    """Return a Polars expression stripping a regex URL prefix and nullifying blanks."""
    base = pl.col(col) if isinstance(col, str) else col
    cleaned = (
        base.cast(pl.String)
        .str.strip_chars()
        .str.replace(pattern, "")
        .str.strip_chars()
    )
    return pl.when(cleaned.str.len_chars() > 0).then(cleaned).otherwise(None)


def strip_orcid_prefix_expr(col: str | pl.Expr = Cols.ORCID) -> pl.Expr:
    """Strip ``https://orcid.org/`` prefix lazily in Polars."""
    return strip_url_prefix_expr(col, _ORCID_PREFIX_POLARS_PATTERN)


def strip_pmid_prefix_expr(col: str | pl.Expr = Cols.PMID) -> pl.Expr:
    """Strip ``https://pubmed.ncbi.nlm.nih.gov/`` prefix and trailing slashes lazily."""
    base = strip_url_prefix_expr(col, _PMID_PREFIX_POLARS_PATTERN)
    cleaned = base.str.strip_chars_end("/")
    return pl.when(cleaned.str.len_chars() > 0).then(cleaned).otherwise(None)


def strip_ror_prefix_expr(col: str | pl.Expr = Cols.ROR) -> pl.Expr:
    """Strip ``https://ror.org/`` prefix lazily in Polars."""
    return strip_url_prefix_expr(col, _ROR_PREFIX_POLARS_PATTERN)


def reconstruct_abstract_inverted_index(
    inverted_index: str | Mapping[str, Sequence[int]] | None,
) -> str | None:
    """Reconstruct plain-text abstract from an OpenAlex / SciSciNet inverted index.

    Accepts either a JSON-encoded string (as stored in OpenAlex 2026 Parquet and
    SciSciNet-v2 ``sciscinet_paperdetails`` / ``sciscinet_papertitleabstract``) or
    an already-parsed ``dict[str, list[int]]`` mapping token strings to 0-based
    positions. Reconstructs in O(N) time for normal dense indices, falling back to
    sorted sparse assembly if positions contain extreme gaps.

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


def _get_rust_abstract_decoder() -> Any | None:
    """Return compiled Rust batch abstract decoder from `scisci._core` if available."""
    try:
        from scisci import _core
    except ImportError:
        return None
    return getattr(_core, "reconstruct_abstracts", None)


def reconstruct_abstract_expr(
    col: str | pl.Expr = "abstract_inverted_index",
) -> pl.Expr:
    """Return a lazy Polars expression decoding inverted-index JSON strings into plain text.

    Automatically dispatches to ``scisci._core.reconstruct_abstracts`` via zero-copy
    Arrow batches when available (Wave 2B Rust acceleration), falling back to
    :func:`reconstruct_abstract_inverted_index`. Because the expression is lazy,
    Polars projection pushdown skips decoding entirely unless the output column is
    selected.
    """
    base = pl.col(col) if isinstance(col, str) else col
    rust_fn = _get_rust_abstract_decoder()
    if rust_fn is not None:

        def _decode_batch(series: pl.Series) -> pl.Series:
            return pl.from_arrow(rust_fn(series))  # type: ignore[return-value]

        return base.map_batches(_decode_batch, return_dtype=pl.String)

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
    "strip_openalex_prefix",
    "strip_openalex_prefix_expr",
    "strip_orcid_prefix_expr",
    "strip_pmid_prefix_expr",
    "strip_ror_prefix_expr",
    "strip_url_prefix_expr",
]
