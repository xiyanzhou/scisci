"""Equal-peer lazy adapter for Clarivate Web of Science (WoS).

Supports:
1. Modern Clarivate Tab-Delimited Exports (``.tsv`` / ``.txt`` with 2-character
   Clarivate field tags ``UT/TI/SO/PY/DI/DT/AF/AU/C1/CR/WC/SC/TC/Z9/NR/AB/VL/IS/BP/EP/FU``)
   parsed 100% lazily via Polars ``scan_csv(separator="\\t", quote_char=None)``,
   including ``[Author1; Author2] Affiliation`` bracket parsing for ``C1`` and
   ``DOI ...`` extraction + in-corpus ``UT`` resolution for ``CR``.
2. Normalized Parquet directories emitted by Clarivate Bulk XML or Expanded API
   JSON ingestion, consistently preserving the ``WOS:`` prefix across both
   ``paper_id`` and ``cited_paper_id``.
3. :meth:`WOS.ingest_xml` and :meth:`WOS.ingest_json` hooks ready for the Wave 2B
   Rust streaming parsers in ``scisci._core``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from scisci.datasources.base import (
    BibDatabase,
    PathLikeStr,
    RefFilterMode,
    explode_lazy,
    get_rust_core,
    parse_date_expr,
    scan_parquet_source,
)
from scisci.filters import Filter
from scisci.io.text import normalize_doi_expr
from scisci.schema import Cols, ColumnMapping, TableName

_PARQUET_TABLES: tuple[str, ...] = (
    str(TableName.PAPERS),
    str(TableName.PAPER_REFS),
    str(TableName.PAPER_AUTHOR_AFFILIATION),
    str(TableName.AUTHORS),
    str(TableName.AFFILIATIONS),
    str(TableName.SOURCES),
    str(TableName.PAPER_SOURCES),
    str(TableName.FIELDS),
    str(TableName.PAPER_FIELDS),
    str(TableName.PAPER_DETAILS),
    str(TableName.PAPER_ABSTRACTS),
    str(TableName.PAPER_EXTERNAL_IDS),
    "paper_grants",
)

# Regex patterns (Rust `regex` engine compatible — zero lookahead/lookbehind).
_C1_ENTRY_RE = r"\[[^\]]+\]\s*[^\[\]]+"
_C1_AUTHORS_RE = r"^\[([^\]]+)\]"
_C1_AFFIL_RE = r"^\[[^\]]+\]\s*(.+)$"
_CR_DOI_RE = r"(?i)\bDOI\s+\[?([^\s,;\]\[]+)"
_CR_YEAR_RE = r",\s*((?:18|19|20)\d{2})\b"

_RAW_TSV_MAPPING = ColumnMapping(
    rename={
        "UT": Cols.PAPER_ID,
        "TI": Cols.TITLE,
        "SO": Cols.SOURCE_ID,
        "PY": Cols.YEAR,
        "DI": Cols.DOI,
        "DT": Cols.DOC_TYPE,
        "LA": Cols.LANGUAGE,
        "TC": Cols.CITED_BY_COUNT,
        "NR": Cols.REFERENCE_COUNT,
        "AB": Cols.ABSTRACT,
    }
)


def _strip_bom_columns(lf: pl.LazyFrame) -> pl.LazyFrame:
    names = lf.collect_schema().names()
    renames = {n: n.lstrip("\ufeff").strip() for n in names if n != n.lstrip("\ufeff").strip()}
    return lf.rename(renames) if renames else lf


class WOS(BibDatabase):
    """Lazy Polars adapter for Clarivate Web of Science Parquet and Tab-Delimited exports.

    Auto-detects whether ``path`` points to:
    - a normalized Parquet directory (``papers.parquet`` or ``papers/*.parquet``), or
    - one or more Clarivate Tab-Delimited export files (``.tsv`` / ``.txt``).
    """

    datasource_name: ClassVar[str] = "wos"

    def __init__(
        self,
        path: PathLikeStr,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
    ) -> None:
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        assert self.path is not None
        self._mode, self._tsv_files = self._detect_mode()

    def _detect_mode(self) -> tuple[str, list[Path]]:
        assert self.path is not None
        if self.path.is_file():
            if self.path.suffix.lower() in (".tsv", ".txt"):
                return ("tsv", [self.path])
            return ("parquet", [])

        if self.path.is_dir():
            if (self.path / "papers.parquet").is_file() or (
                (self.path / "papers").is_dir() and any((self.path / "papers").glob("*.parquet"))
            ):
                return ("parquet", [])
            tsv_files = sorted(
                p
                for p in self.path.iterdir()
                if p.is_file() and p.suffix.lower() in (".tsv", ".txt")
            )
            if tsv_files:
                return ("tsv", tsv_files)

        # Glob pattern string
        if any(ch in str(self.path) for ch in "*?["):
            matched = sorted(self.path.parent.glob(self.path.name))
            if matched and all(p.suffix.lower() in (".tsv", ".txt") for p in matched):
                return ("tsv", matched)

        return ("parquet", [])

    @property
    def layout_mode(self) -> str:
        """Detected storage mode: ``'tsv'`` or ``'parquet'``."""
        return self._mode

    def _scan_tsv_raw(self) -> pl.LazyFrame:
        if not self._tsv_files:
            raise FileNotFoundError(f"No WoS TSV/TXT files found at '{self.path}'")
        target: Any = (
            str(self._tsv_files[0])
            if len(self._tsv_files) == 1
            else [str(p) for p in self._tsv_files]
        )
        lf = pl.scan_csv(
            target,
            separator="\t",
            quote_char=None,
            infer_schema_length=0,
            truncate_ragged_lines=True,
            null_values=[""],
        )
        return _strip_bom_columns(lf)

    def _find_parquet_table(self, name: str) -> list[Path]:
        assert self.path is not None
        aliases = {
            str(TableName.PAPERS): ("papers", "publications"),
            str(TableName.PAPER_REFS): ("paper_refs", "references"),
            str(TableName.PAPER_AUTHOR_AFFILIATION): ("paper_author_affiliation", "paa"),
            str(TableName.PAPER_ABSTRACTS): ("paper_abstracts", "paper_text"),
            str(TableName.SOURCES): ("sources", "journals"),
        }.get(name, (name,))
        for alias in aliases:
            f = self.path / f"{alias}.parquet"
            if f.is_file():
                return [f]
            d = self.path / alias
            if d.is_dir():
                shards = sorted(d.glob("*.parquet"))
                if shards:
                    return shards
        return []

    def _table_files(self, name: str) -> list[Path]:
        if self._mode == "tsv":
            return list(self._tsv_files)
        return self._find_parquet_table(name)

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical:
            return None
        if self._mode == "tsv" and name == str(TableName.PAPERS):
            return _RAW_TSV_MAPPING
        return None

    def available_tables(self) -> list[str]:
        if self._mode == "parquet":
            return sorted(t for t in _PARQUET_TABLES if self._find_parquet_table(t))

        if not self._tsv_files:
            return []
        cols = set(self._scan_tsv_raw().collect_schema().names())
        found: set[str] = {str(TableName.PAPERS)}
        if "CR" in cols:
            found.add(str(TableName.PAPER_REFS))
        if "AF" in cols or "AU" in cols:
            found.add(str(TableName.PAPER_AUTHOR_AFFILIATION))
            found.add(str(TableName.AUTHORS))
        if "C1" in cols:
            found.add(str(TableName.AFFILIATIONS))
        if "SO" in cols:
            found.add(str(TableName.SOURCES))
            found.add(str(TableName.PAPER_SOURCES))
        if "WC" in cols or "SC" in cols:
            found.add(str(TableName.FIELDS))
            found.add(str(TableName.PAPER_FIELDS))
        if any(c in cols for c in ("VL", "IS", "BP", "EP", "SN", "EI")):
            found.add(str(TableName.PAPER_DETAILS))
        if "AB" in cols or "TI" in cols:
            found.add(str(TableName.PAPER_ABSTRACTS))
        if "DI" in cols or "PM" in cols or "UT" in cols:
            found.add(str(TableName.PAPER_EXTERNAL_IDS))
        if "FU" in cols or "FX" in cols:
            found.add("paper_grants")
        return sorted(found)

    # ------------------------------------------------------------------
    # Clarivate Tab-Delimited (TSV) lazy projections
    # ------------------------------------------------------------------

    def _tsv_papers(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        out: list[pl.Expr] = [
            pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
        ]
        if "PY" in cols:
            out.append(pl.col("PY").str.strip_chars().cast(pl.Int16, strict=False).alias(Cols.YEAR))
        else:
            out.append(pl.lit(None, dtype=pl.Int16).alias(Cols.YEAR))
        if "TI" in cols:
            out.append(pl.col("TI").str.strip_chars().alias(Cols.TITLE))
        if "DI" in cols:
            out.append(normalize_doi_expr("DI").alias(Cols.DOI))
        if "DT" in cols:
            out.append(pl.col("DT").str.strip_chars().alias(Cols.DOC_TYPE))
        if "LA" in cols:
            out.append(pl.col("LA").str.strip_chars().alias(Cols.LANGUAGE))
        if "SO" in cols:
            out.append(pl.col("SO").str.strip_chars().alias(Cols.SOURCE_ID))
        if "TC" in cols and "Z9" in cols:
            out.append(
                pl.coalesce(
                    [
                        pl.col("TC").str.strip_chars().cast(pl.Int64, strict=False),
                        pl.col("Z9").str.strip_chars().cast(pl.Int64, strict=False),
                    ]
                ).alias(Cols.CITED_BY_COUNT)
            )
        elif "TC" in cols:
            out.append(
                pl.col("TC").str.strip_chars().cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT)
            )
        elif "Z9" in cols:
            out.append(
                pl.col("Z9").str.strip_chars().cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT)
            )
        if "NR" in cols:
            out.append(
                pl.col("NR").str.strip_chars().cast(pl.Int64, strict=False).alias(Cols.REFERENCE_COUNT)
            )
        author_src: pl.Expr | None = None
        if "AF" in cols and "AU" in cols:
            author_src = pl.coalesce([pl.col("AF"), pl.col("AU")])
        elif "AF" in cols:
            author_src = pl.col("AF")
        elif "AU" in cols:
            author_src = pl.col("AU")
        if author_src is not None:
            out.append(
                author_src.str.split(";")
                .list.eval(pl.element().str.strip_chars())
                .list.eval(pl.element().filter(pl.element().str.len_chars() > 0))
                .list.len()
                .cast(pl.Int32)
                .alias(Cols.TEAM_SIZE)
            )
        return raw.select(out).filter(pl.col(Cols.PAPER_ID).is_not_null())

    def _tsv_paa(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        if "AF" in cols and "AU" in cols:
            auth_col = pl.coalesce([pl.col("AF"), pl.col("AU")])
        elif "AF" in cols:
            auth_col = pl.col("AF")
        else:
            auth_col = pl.col("AU")

        authors_lf = (
            raw.select(
                pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
                auth_col.str.split(";")
                .list.eval(pl.element().str.strip_chars())
                .list.eval(pl.element().filter(pl.element().str.len_chars() > 0))
                .alias("_auth_list"),
            )
            .filter(pl.col(Cols.PAPER_ID).is_not_null())
            .with_columns(
                pl.int_ranges(1, pl.col("_auth_list").list.len() + 1, dtype=pl.Int32).alias(
                    Cols.AUTHOR_POSITION
                )
            )
            .pipe(
                explode_lazy,
                ["_auth_list", Cols.AUTHOR_POSITION],
                empty_as_null=False,
                keep_nulls=False,
            )
            .filter(pl.col("_auth_list").is_not_null())
            .select(
                pl.col(Cols.PAPER_ID),
                pl.col("_auth_list").alias(Cols.AUTHOR_ID),
                pl.col("_auth_list").alias("raw_author_name"),
                pl.col(Cols.AUTHOR_POSITION),
                pl.col("_auth_list").str.to_lowercase().alias("_match_key"),
            )
        )

        if "C1" not in cols:
            return authors_lf.select(
                pl.col(Cols.PAPER_ID),
                pl.col(Cols.AUTHOR_ID),
                pl.lit(None, dtype=pl.String).alias(Cols.AFFILIATION_ID),
                pl.col(Cols.AUTHOR_POSITION),
                pl.col("raw_author_name"),
                pl.lit(None, dtype=pl.String).alias("raw_affiliation_string"),
            )

        # Parse modern WoS C1 bracket syntax: `[Author1; Author2] Inst, Dept, City, Country`
        c1_lf = (
            raw.select(
                pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
                pl.col("C1").str.extract_all(_C1_ENTRY_RE).alias("_c1_entry"),
            )
            .filter(pl.col(Cols.PAPER_ID).is_not_null())
            .pipe(explode_lazy, "_c1_entry", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_c1_entry").is_not_null())
            .with_columns(
                pl.col("_c1_entry")
                .str.extract(_C1_AUTHORS_RE, 1)
                .str.split(";")
                .alias("_c1_authors"),
                pl.col("_c1_entry")
                .str.extract(_C1_AFFIL_RE, 1)
                .str.strip_chars()
                .str.strip_chars_end(";")
                .str.strip_chars()
                .alias("raw_affiliation_string"),
            )
            .pipe(explode_lazy, "_c1_authors", empty_as_null=False, keep_nulls=False)
            .with_columns(
                pl.col("_c1_authors").str.strip_chars().str.to_lowercase().alias("_match_key"),
                pl.col("raw_affiliation_string")
                .str.split(",")
                .list.first()
                .str.strip_chars()
                .alias(Cols.AFFILIATION_ID),
            )
            .filter(pl.col("_match_key").str.len_chars() > 0)
            .select(
                pl.col(Cols.PAPER_ID),
                pl.col("_match_key"),
                pl.col(Cols.AFFILIATION_ID),
                pl.col("raw_affiliation_string"),
            )
        )

        return (
            authors_lf.join(c1_lf, on=[Cols.PAPER_ID, "_match_key"], how="left")
            .select(
                pl.col(Cols.PAPER_ID),
                pl.col(Cols.AUTHOR_ID),
                pl.col(Cols.AFFILIATION_ID),
                pl.col(Cols.AUTHOR_POSITION),
                pl.col("raw_author_name"),
                pl.col("raw_affiliation_string"),
            )
        )

    def _tsv_refs(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        sel: list[pl.Expr] = [
            pl.col("UT").str.strip_chars().alias(Cols.CITING_PAPER_ID),
            pl.col("CR").str.split(";").alias("_cr_item"),
        ]
        if "PY" in cols:
            sel.append(
                pl.col("PY").str.strip_chars().cast(pl.Int16, strict=False).alias(Cols.CITING_YEAR)
            )

        refs = (
            raw.select(sel)
            .filter(pl.col(Cols.CITING_PAPER_ID).is_not_null())
            .pipe(explode_lazy, "_cr_item", empty_as_null=False, keep_nulls=False)
            .with_columns(pl.col("_cr_item").str.strip_chars().alias("raw_citation"))
            .filter(pl.col("raw_citation").str.len_chars() > 0)
            .with_columns(
                normalize_doi_expr(pl.col("raw_citation").str.extract(_CR_DOI_RE, 1)).alias(
                    "cited_doi"
                ),
                pl.col("raw_citation")
                .str.extract(_CR_YEAR_RE, 1)
                .cast(pl.Int16, strict=False)
                .alias(Cols.CITED_YEAR),
            )
        )

        # Resolve cited DOIs against in-corpus UTs (`WOS:...`) when `DI` is present!
        if "DI" in cols:
            doi_lookup = (
                raw.select(
                    normalize_doi_expr("DI").alias("_lookup_doi"),
                    pl.col("UT").str.strip_chars().alias("_resolved_ut"),
                )
                .filter(pl.col("_lookup_doi").is_not_null() & pl.col("_resolved_ut").is_not_null())
                .unique(subset=["_lookup_doi"])
            )
            refs = refs.join(
                doi_lookup, left_on="cited_doi", right_on="_lookup_doi", how="left"
            ).with_columns(
                pl.coalesce(
                    [pl.col("_resolved_ut"), pl.col("cited_doi"), pl.col("raw_citation")]
                ).alias(Cols.CITED_PAPER_ID)
            )
        else:
            refs = refs.with_columns(
                pl.coalesce([pl.col("cited_doi"), pl.col("raw_citation")]).alias(
                    Cols.CITED_PAPER_ID
                )
            )

        out_cols = [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID]
        if "PY" in cols:
            out_cols.append(Cols.CITING_YEAR)
        out_cols.extend([Cols.CITED_YEAR, "cited_doi", "raw_citation"])
        return refs.select(out_cols)

    def _tsv_paper_fields(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        frames: list[pl.LazyFrame] = []
        for tag, level, ftype in (("SC", 0, "sc"), ("WC", 1, "wc")):
            if tag not in cols:
                continue
            part = (
                raw.select(
                    pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
                    pl.col(tag).str.split(";").alias("_fval"),
                )
                .filter(pl.col(Cols.PAPER_ID).is_not_null())
                .pipe(explode_lazy, "_fval", empty_as_null=False, keep_nulls=False)
                .with_columns(pl.col("_fval").str.strip_chars().alias(Cols.FIELD_ID))
                .filter(pl.col(Cols.FIELD_ID).str.len_chars() > 0)
                .select(
                    pl.col(Cols.PAPER_ID),
                    pl.col(Cols.FIELD_ID),
                    pl.lit(level, dtype=pl.Int8).alias(Cols.FIELD_LEVEL),
                    pl.lit(ftype, dtype=pl.String).alias("field_type"),
                )
            )
            frames.append(part)
        if not frames:
            raise FileNotFoundError("WoS TSV does not contain 'WC' or 'SC' subject columns")
        return pl.concat(frames, how="vertical") if len(frames) > 1 else frames[0]

    def _tsv_sources(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        exprs: list[pl.Expr] = [
            pl.col("SO").str.strip_chars().alias(Cols.SOURCE_ID),
            pl.col("SO").str.strip_chars().alias(Cols.SOURCE_NAME),
        ]
        if "SN" in cols:
            exprs.append(pl.col("SN").str.strip_chars().alias(Cols.ISSN))
        if "EI" in cols:
            exprs.append(pl.col("EI").str.strip_chars().alias("eissn"))
        if "PU" in cols:
            exprs.append(pl.col("PU").str.strip_chars().alias(Cols.PUBLISHER))
        return (
            raw.select(exprs)
            .filter(pl.col(Cols.SOURCE_ID).is_not_null())
            .unique(subset=[Cols.SOURCE_ID])
        )

    def _tsv_details(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        exprs: list[pl.Expr] = [pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID)]
        for tag, cname in (
            ("VL", Cols.VOLUME),
            ("IS", Cols.ISSUE),
            ("BP", Cols.FIRST_PAGE),
            ("EP", Cols.LAST_PAGE),
        ):
            if tag in cols:
                exprs.append(pl.col(tag).str.strip_chars().alias(cname))
        return raw.select(exprs).filter(pl.col(Cols.PAPER_ID).is_not_null())

    def _tsv_abstracts(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        exprs: list[pl.Expr] = [pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID)]
        if "TI" in cols:
            exprs.append(pl.col("TI").str.strip_chars().alias(Cols.TITLE))
        if "AB" in cols:
            exprs.append(pl.col("AB").str.strip_chars().alias(Cols.ABSTRACT))
        return raw.select(exprs).filter(pl.col(Cols.PAPER_ID).is_not_null())

    def _tsv_external_ids(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        exprs: list[pl.Expr] = [
            pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
            pl.col("UT").str.strip_chars().alias(Cols.WOS_UID),
        ]
        if "DI" in cols:
            exprs.append(normalize_doi_expr("DI").alias(Cols.DOI))
        if "PM" in cols:
            exprs.append(pl.col("PM").str.strip_chars().alias(Cols.PMID))
        return raw.select(exprs).filter(pl.col(Cols.PAPER_ID).is_not_null())

    def _tsv_grants(self, raw: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(raw.collect_schema().names())
        exprs: list[pl.Expr] = [pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID)]
        if "FU" in cols:
            exprs.append(pl.col("FU").str.split(";").alias("_fu_item"))
            lf = (
                raw.select(exprs)
                .filter(pl.col(Cols.PAPER_ID).is_not_null())
                .pipe(explode_lazy, "_fu_item", empty_as_null=False, keep_nulls=False)
                .with_columns(pl.col("_fu_item").str.strip_chars().alias("funding_entry"))
                .filter(pl.col("funding_entry").str.len_chars() > 0)
                .with_columns(
                    pl.col("funding_entry")
                    .str.extract(r"^([^\[]+)", 1)
                    .str.strip_chars()
                    .alias(Cols.FUNDER_NAME),
                    pl.col("funding_entry")
                    .str.extract(r"\[([^\]]+)\]", 1)
                    .str.strip_chars()
                    .alias(Cols.GRANT_ID),
                )
                .select(Cols.PAPER_ID, Cols.FUNDER_NAME, Cols.GRANT_ID, "funding_entry")
            )
            return lf
        return raw.select(
            pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
            pl.col("FX").str.strip_chars().alias("funding_text"),
        ).filter(pl.col("funding_text").is_not_null())

    # ------------------------------------------------------------------
    # Normalized Parquet canonical projection
    # ------------------------------------------------------------------

    def _canonicalize_parquet(self, name: str, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        renames: dict[str, str] = {}
        if name == str(TableName.PAPERS):
            for src, dst in (
                ("uid", Cols.PAPER_ID),
                ("publication_id", Cols.PAPER_ID),
                ("doctype", Cols.DOC_TYPE),
                ("date", Cols.PUBLICATION_DATE),
                ("journal_id", Cols.SOURCE_ID),
            ):
                if src in cols and dst not in cols:
                    renames[src] = dst
        elif name == str(TableName.PAPER_REFS):
            for src, dst in (
                ("citing_publication_id", Cols.CITING_PAPER_ID),
                ("cited_publication_id", Cols.CITED_PAPER_ID),
            ):
                if src in cols and dst not in cols:
                    renames[src] = dst
        elif name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            for src, dst in (
                ("publication_id", Cols.PAPER_ID),
                ("author_sequence", Cols.AUTHOR_POSITION),
            ):
                if src in cols and dst not in cols:
                    renames[src] = dst
        else:
            if "publication_id" in cols and Cols.PAPER_ID not in cols:
                renames["publication_id"] = Cols.PAPER_ID
            if name == str(TableName.FIELDS) and "display_name" in cols and Cols.FIELD_NAME not in cols:
                renames["display_name"] = Cols.FIELD_NAME
            if name == str(TableName.SOURCES) and "display_name" in cols and Cols.SOURCE_NAME not in cols:
                renames["display_name"] = Cols.SOURCE_NAME
            if name == str(TableName.AUTHORS) and "display_name" in cols and Cols.AUTHOR_NAME not in cols:
                renames["display_name"] = Cols.AUTHOR_NAME
            if name == str(TableName.AFFILIATIONS) and "display_name" in cols and Cols.AFFILIATION_NAME not in cols:
                renames["display_name"] = Cols.AFFILIATION_NAME

        if renames:
            lf = lf.rename(renames)

        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = []
        if Cols.DOI in cols:
            exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        if Cols.YEAR in cols:
            exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
        if Cols.PUBLICATION_DATE in cols:
            exprs.append(
                parse_date_expr(Cols.PUBLICATION_DATE, schema[Cols.PUBLICATION_DATE]).alias(
                    Cols.PUBLICATION_DATE
                )
            )
        return lf.with_columns(exprs) if exprs else lf

    def _scan_table(self, name: str) -> pl.LazyFrame:
        if self._mode == "parquet":
            files = self._find_parquet_table(name)
            if not files:
                raise FileNotFoundError(f"WOS Parquet table '{name}' not found under '{self.path}'")
            lf = scan_parquet_source(files)
            return self._canonicalize_parquet(name, lf) if self.canonical else lf

        raw = self._scan_tsv_raw()
        if not self.canonical and name == str(TableName.PAPERS):
            return raw

        if name == str(TableName.PAPERS):
            return self._tsv_papers(raw)
        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            return self._tsv_paa(raw)
        if name == str(TableName.PAPER_REFS):
            return self._tsv_refs(raw)
        if name == str(TableName.PAPER_FIELDS):
            return self._tsv_paper_fields(raw)
        if name == str(TableName.FIELDS):
            pf = self._tsv_paper_fields(raw)
            return pf.select(
                pl.col(Cols.FIELD_ID),
                pl.col(Cols.FIELD_ID).alias(Cols.FIELD_NAME),
                pl.col(Cols.FIELD_LEVEL),
                pl.col("field_type"),
            ).unique(subset=[Cols.FIELD_ID, Cols.FIELD_LEVEL])
        if name == str(TableName.SOURCES):
            return self._tsv_sources(raw)
        if name == str(TableName.PAPER_SOURCES):
            return (
                raw.select(
                    pl.col("UT").str.strip_chars().alias(Cols.PAPER_ID),
                    pl.col("SO").str.strip_chars().alias(Cols.SOURCE_ID),
                    pl.lit(True).alias(Cols.IS_PRIMARY),
                )
                .filter(pl.col(Cols.PAPER_ID).is_not_null() & pl.col(Cols.SOURCE_ID).is_not_null())
            )
        if name == str(TableName.AUTHORS):
            paa = self._tsv_paa(raw)
            return (
                paa.select(
                    pl.col(Cols.AUTHOR_ID),
                    pl.col("raw_author_name").alias(Cols.AUTHOR_NAME),
                )
                .filter(pl.col(Cols.AUTHOR_ID).is_not_null())
                .unique(subset=[Cols.AUTHOR_ID])
            )
        if name == str(TableName.AFFILIATIONS):
            paa = self._tsv_paa(raw)
            return (
                paa.select(
                    pl.col(Cols.AFFILIATION_ID),
                    pl.col(Cols.AFFILIATION_ID).alias(Cols.AFFILIATION_NAME),
                )
                .filter(pl.col(Cols.AFFILIATION_ID).is_not_null())
                .unique(subset=[Cols.AFFILIATION_ID])
            )
        if name == str(TableName.PAPER_DETAILS):
            return self._tsv_details(raw)
        if name == str(TableName.PAPER_ABSTRACTS):
            return self._tsv_abstracts(raw)
        if name == str(TableName.PAPER_EXTERNAL_IDS):
            return self._tsv_external_ids(raw)
        if name == "paper_grants":
            return self._tsv_grants(raw)

        raise FileNotFoundError(f"WOS table '{name}' not available from '{self.path}'")

    @property
    def paper_grants(self) -> pl.LazyFrame:
        """WoS funding agency and grant acknowledgements (`FU`/`FX`)."""
        return self.table("paper_grants")

    @classmethod
    def ingest_xml(
        cls,
        source_dir: PathLikeStr,
        output_dir: PathLikeStr,
        *,
        include_text: bool = True,
        batch_size: int = 65_536,
        zstd_level: int = 3,
    ) -> dict[str, Any]:
        """Convert Clarivate WoS Bulk XML (``.xml`` / ``.xml.gz``) into ZSTD Parquet tables.

        Dispatches to the streaming Rust ``quick-xml`` parser ``scisci._core.parse_wos_xml``
        when available (Wave 2B).
        """
        core = get_rust_core()
        rust_fn = getattr(core, "parse_wos_xml", None) if core is not None else None
        if rust_fn is not None:
            return dict(
                rust_fn(
                    str(source_dir),
                    str(output_dir),
                    include_text=include_text,
                    batch_size=batch_size,
                    zstd_level=zstd_level,
                )
            )
        raise NotImplementedError(
            "WOS.ingest_xml requires the Rust streaming `quick-xml` parser binding "
            "`scisci._core.parse_wos_xml` (Wave 2B). For immediate lazy analytics, point "
            "WOS at Clarivate Tab-Delimited (.tsv/.txt) exports or converted Parquet tables."
        )

    @classmethod
    def ingest_json(
        cls,
        source_dir: PathLikeStr,
        output_dir: PathLikeStr,
        *,
        include_text: bool = True,
        batch_size: int = 65_536,
        zstd_level: int = 3,
    ) -> dict[str, Any]:
        """Convert Clarivate WoS Expanded API JSON / JSONL dumps into ZSTD Parquet tables.

        Dispatches to the streaming Rust parser ``scisci._core.parse_wos_json``
        when available (Wave 2B).
        """
        core = get_rust_core()
        rust_fn = getattr(core, "parse_wos_json", None) if core is not None else None
        if rust_fn is not None:
            return dict(
                rust_fn(
                    str(source_dir),
                    str(output_dir),
                    include_text=include_text,
                    batch_size=batch_size,
                    zstd_level=zstd_level,
                )
            )
        raise NotImplementedError(
            "WOS.ingest_json requires the Rust streaming parser binding "
            "`scisci._core.parse_wos_json` (Wave 2B). For immediate lazy analytics, point "
            "WOS at Clarivate Tab-Delimited (.tsv/.txt) exports or converted Parquet tables."
        )


__all__ = ["WOS"]
