"""Equal-peer lazy adapter for PubMed (Parquet tables + NIH iCite / Open Citation Collection).

Supports:
1. Canonical PubMed Parquet directories produced from NCBI baseline/update XML
   (``pubmed26n*.xml.gz``), including lazy anti-join of ``deleted_pmids.parquet``
   tombstones from ``<DeleteCitation><PMID>``.
2. Native lazy loading of **NIH Open Citation Collection (OCC)** CSV/Parquet edge
   lists (``citing,cited`` or ``citing_pmid,cited_pmid``) replacing or augmenting
   sparse XML ``<ReferenceList>`` citations.
3. Native lazy loading of **NIH iCite metadata** CSV/Parquet tables (RCR, NIH
   percentile, APT, clinical indicators).
4. :meth:`PubMed.ingest_xml` hook ready for the Wave 2B Rust streaming ``quick-xml``
   parser in ``scisci._core``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import polars as pl

from scisci.datasources.base import (
    BibDatabase,
    PathLikeStr,
    RefFilterMode,
    get_rust_core,
    parse_date_expr,
    scan_parquet_source,
)
from scisci.filters import Filter
from scisci.io.text import normalize_doi_expr
from scisci.schema import Cols, ColumnMapping, TableName

OccMode = Literal["augment", "replace", "separate"]

_PARQUET_TABLES: tuple[str, ...] = (
    str(TableName.PAPERS),
    str(TableName.PAPER_REFS),
    str(TableName.PAPER_AUTHOR_AFFILIATION),
    str(TableName.FIELDS),
    str(TableName.PAPER_FIELDS),
    str(TableName.SOURCES),
    str(TableName.PAPER_SOURCES),
    str(TableName.PAPER_DETAILS),
    str(TableName.PAPER_ABSTRACTS),
    str(TableName.PAPER_EXTERNAL_IDS),
    "paper_grants",
)

_OCC_CANDIDATES: tuple[str, ...] = (
    "open_citation_collection.parquet",
    "open_citation_collection.csv",
    "open_citation_collection.csv.gz",
    "occ.parquet",
    "occ.csv",
    "occ.csv.gz",
    "open_citation_collection",
)

_ICITE_CANDIDATES: tuple[str, ...] = (
    "icite_metadata.parquet",
    "icite_metadata.csv",
    "icite_metadata.csv.gz",
    "icite.parquet",
    "icite.csv",
    "icite.csv.gz",
    "icite_metadata",
)

_RAW_PUBMED_PAPERS_MAPPING = ColumnMapping(
    rename={
        "pmid": Cols.PAPER_ID,
        "publication_id": Cols.PAPER_ID,
        "doctype": Cols.DOC_TYPE,
        "date": Cols.PUBLICATION_DATE,
    }
)


def _scan_csv_or_parquet(files: Sequence[Path]) -> pl.LazyFrame:
    first = files[0]
    if first.suffix.lower() == ".parquet":
        return scan_parquet_source(files)
    target: Any = str(first) if len(files) == 1 else [str(p) for p in files]
    return pl.scan_csv(target, ignore_errors=False)


class PubMed(BibDatabase):
    """Lazy Polars adapter for PubMed Parquet archives and NIH iCite / OCC datasets.

    Parameters
    ----------
    path:
        Directory containing converted PubMed Parquet tables (and/or OCC / iCite
        CSV/Parquet files).
    occ_path:
        Optional explicit path to NIH Open Citation Collection file or directory
        (auto-detected under ``path`` if omitted).
    icite_path:
        Optional explicit path to NIH iCite metadata file or directory
        (auto-detected under ``path`` if omitted).
    occ_mode:
        Controls how OCC interacts with XML ``paper_refs`` when both exist:
        ``"augment"`` (default, deduplicated union), ``"replace"`` (use OCC only),
        or ``"separate"`` (keep XML in ``paper_refs`` and access OCC via
        :attr:`occ_references`).
    apply_deletions:
        When ``True`` (default), lazily anti-joins ``deleted_pmids.parquet``
        tombstones out of ``papers``.
    """

    datasource_name: ClassVar[str] = "pubmed"

    def __init__(
        self,
        path: PathLikeStr,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
        occ_path: PathLikeStr | None = None,
        icite_path: PathLikeStr | None = None,
        occ_mode: OccMode = "augment",
        apply_deletions: bool = True,
    ) -> None:
        if occ_mode not in ("augment", "replace", "separate"):
            raise ValueError(
                f"occ_mode must be 'augment', 'replace', or 'separate', got {occ_mode!r}"
            )
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        assert self.path is not None
        self.occ_path: Path | None = Path(occ_path) if occ_path is not None else None
        self.icite_path: Path | None = Path(icite_path) if icite_path is not None else None
        self.occ_mode: OccMode = occ_mode
        self.apply_deletions: bool = apply_deletions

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

    def _resolve_external_files(
        self, explicit: Path | None, candidates: Sequence[str]
    ) -> list[Path]:
        assert self.path is not None
        if explicit is not None:
            if explicit.is_file():
                return [explicit]
            if explicit.is_dir():
                pq = sorted(explicit.glob("*.parquet"))
                if pq:
                    return pq
                csvs = sorted(
                    p
                    for p in explicit.iterdir()
                    if p.is_file() and p.name.lower().endswith((".csv", ".csv.gz"))
                )
                return csvs
            return []

        for cand in candidates:
            target = self.path / cand
            if target.is_file():
                return [target]
            if target.is_dir():
                pq = sorted(target.glob("*.parquet"))
                if pq:
                    return pq
                csvs = sorted(
                    p
                    for p in target.iterdir()
                    if p.is_file() and p.name.lower().endswith((".csv", ".csv.gz"))
                )
                if csvs:
                    return csvs
        return []

    def _occ_files(self) -> list[Path]:
        return self._resolve_external_files(self.occ_path, _OCC_CANDIDATES)

    def _icite_files(self) -> list[Path]:
        return self._resolve_external_files(self.icite_path, _ICITE_CANDIDATES)

    def _deleted_pmids_files(self) -> list[Path]:
        assert self.path is not None
        for cand in ("deleted_pmids.parquet", "deleted_pmids.csv"):
            p = self.path / cand
            if p.is_file():
                return [p]
        return []

    def _table_files(self, name: str) -> list[Path]:
        if name == "occ_references":
            return self._occ_files()
        if name == "icite_metadata":
            return self._icite_files()
        if name == str(TableName.PAPER_REFS):
            xml_files = self._find_parquet_table(name)
            occ_files = self._occ_files()
            if self.occ_mode == "replace" and occ_files:
                return occ_files
            if self.occ_mode == "augment":
                return xml_files + occ_files
            return xml_files or occ_files
        files = self._find_parquet_table(name)
        if not files and name == str(TableName.PAPERS):
            return self._icite_files()
        return files

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical:
            return None
        if name == str(TableName.PAPERS):
            return _RAW_PUBMED_PAPERS_MAPPING
        return None

    def available_tables(self) -> list[str]:
        found: set[str] = set()
        for t in _PARQUET_TABLES:
            if self._find_parquet_table(t):
                found.add(t)
        if self._occ_files():
            found.add("occ_references")
            found.add(str(TableName.PAPER_REFS))
        if self._icite_files():
            found.add("icite_metadata")
            found.add(str(TableName.PAPERS))
        return sorted(found)

    # ------------------------------------------------------------------
    # Canonical projections
    # ------------------------------------------------------------------

    def _apply_tombstones(self, lf: pl.LazyFrame, pid_col: str) -> pl.LazyFrame:
        if not self.apply_deletions:
            return lf
        del_files = self._deleted_pmids_files()
        if not del_files:
            return lf
        del_lf = _scan_csv_or_parquet(del_files)
        del_col = del_lf.collect_schema().names()[0]
        target_dtype = lf.collect_schema()[pid_col]
        deleted = del_lf.select(pl.col(del_col).cast(target_dtype).alias("_del_pmid")).filter(
            pl.col("_del_pmid").is_not_null()
        )
        return lf.join(deleted, left_on=pid_col, right_on="_del_pmid", how="anti")

    def _canonicalize_papers(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        renames: dict[str, str] = {}
        if Cols.PAPER_ID not in cols:
            if "pmid" in cols:
                renames["pmid"] = Cols.PAPER_ID
            elif "publication_id" in cols:
                renames["publication_id"] = Cols.PAPER_ID
        if "doctype" in cols and Cols.DOC_TYPE not in cols:
            renames["doctype"] = Cols.DOC_TYPE
        if "date" in cols and Cols.PUBLICATION_DATE not in cols:
            renames["date"] = Cols.PUBLICATION_DATE
        if "journal_id" in cols and Cols.SOURCE_ID not in cols:
            renames["journal_id"] = Cols.SOURCE_ID
        if "citation_count" in cols and Cols.CITED_BY_COUNT not in cols:
            renames["citation_count"] = Cols.CITED_BY_COUNT
        if renames:
            lf = lf.rename(renames)

        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = []
        if Cols.PAPER_ID in cols:
            exprs.append(pl.col(Cols.PAPER_ID).cast(pl.String).alias(Cols.PAPER_ID))
            if Cols.PMID not in cols:
                exprs.append(pl.col(Cols.PAPER_ID).cast(pl.String).alias(Cols.PMID))
        if Cols.YEAR in cols:
            exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
        if Cols.PUBLICATION_DATE in cols:
            exprs.append(
                parse_date_expr(Cols.PUBLICATION_DATE, schema[Cols.PUBLICATION_DATE]).alias(
                    Cols.PUBLICATION_DATE
                )
            )
        if Cols.DOI in cols:
            exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        if Cols.CITED_BY_COUNT in cols:
            exprs.append(pl.col(Cols.CITED_BY_COUNT).cast(pl.Int64, strict=False))
        if Cols.TEAM_SIZE in cols:
            exprs.append(pl.col(Cols.TEAM_SIZE).cast(pl.Int32, strict=False))
        if exprs:
            lf = lf.with_columns(exprs)
        return self._apply_tombstones(lf, Cols.PAPER_ID)

    def _canonicalize_refs(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        citing_src = next(
            (
                c
                for c in (
                    Cols.CITING_PAPER_ID,
                    "citing_publication_id",
                    "citing_pmid",
                    "citing",
                )
                if c in cols
            ),
            None,
        )
        cited_src = next(
            (
                c
                for c in (
                    Cols.CITED_PAPER_ID,
                    "cited_publication_id",
                    "cited_pmid",
                    "cited",
                )
                if c in cols
            ),
            None,
        )
        if citing_src is None or cited_src is None:
            raise ValueError(
                f"Cannot identify citing/cited columns in PubMed references table: {sorted(cols)}"
            )
        out: list[pl.Expr] = [
            pl.col(citing_src).cast(pl.String).alias(Cols.CITING_PAPER_ID),
            pl.col(cited_src).cast(pl.String).alias(Cols.CITED_PAPER_ID),
        ]
        if Cols.CITING_YEAR in cols:
            out.append(pl.col(Cols.CITING_YEAR).cast(pl.Int16, strict=False))
        if Cols.CITED_YEAR in cols:
            out.append(pl.col(Cols.CITED_YEAR).cast(pl.Int16, strict=False))
        if "cited_doi" in cols:
            out.append(normalize_doi_expr("cited_doi").alias("cited_doi"))
        return lf.select(out).filter(
            pl.col(Cols.CITING_PAPER_ID).is_not_null() & pl.col(Cols.CITED_PAPER_ID).is_not_null()
        )

    def _canonicalize_icite(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        renames: dict[str, str] = {}
        if "pmid" in cols and Cols.PAPER_ID not in cols:
            renames["pmid"] = Cols.PAPER_ID
        if "citation_count" in cols and Cols.CITED_BY_COUNT not in cols:
            renames["citation_count"] = Cols.CITED_BY_COUNT
        if "relative_citation_ratio" in cols and "rcr" not in cols:
            renames["relative_citation_ratio"] = "rcr"
        if renames:
            lf = lf.rename(renames)
        cols = set(lf.collect_schema().names())
        exprs: list[pl.Expr] = []
        if Cols.PAPER_ID in cols:
            exprs.append(pl.col(Cols.PAPER_ID).cast(pl.String))
        if Cols.DOI in cols:
            exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        if Cols.YEAR in cols:
            exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
        if Cols.CITED_BY_COUNT in cols:
            exprs.append(pl.col(Cols.CITED_BY_COUNT).cast(pl.Int64, strict=False))
        for float_col in ("rcr", "nih_percentile", "apt"):
            if float_col in cols:
                exprs.append(pl.col(float_col).cast(pl.Float64, strict=False))
        for bool_col in ("is_research_article", "is_clinical", "provisional"):
            if bool_col in cols:
                exprs.append(pl.col(bool_col).cast(pl.Boolean, strict=False))
        return lf.with_columns(exprs) if exprs else lf

    def _canonicalize_paper_scoped(self, name: str, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        renames: dict[str, str] = {}
        if Cols.PAPER_ID not in cols:
            for alt in ("pmid", "publication_id"):
                if alt in cols:
                    renames[alt] = Cols.PAPER_ID
                    break
        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            if "author_sequence" in cols and Cols.AUTHOR_POSITION not in cols:
                renames["author_sequence"] = Cols.AUTHOR_POSITION
        if name == str(TableName.FIELDS):
            if "display_name" in cols and Cols.FIELD_NAME not in cols:
                renames["display_name"] = Cols.FIELD_NAME
        if name == str(TableName.SOURCES):
            if "journal_id" in cols and Cols.SOURCE_ID not in cols:
                renames["journal_id"] = Cols.SOURCE_ID
            if "display_name" in cols and Cols.SOURCE_NAME not in cols:
                renames["display_name"] = Cols.SOURCE_NAME
        if renames:
            lf = lf.rename(renames)

        cols = set(lf.collect_schema().names())
        exprs: list[pl.Expr] = []
        if Cols.PAPER_ID in cols:
            exprs.append(pl.col(Cols.PAPER_ID).cast(pl.String))
        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            if Cols.AUTHOR_ID not in cols:
                # PubMed has no disambiguated author IDs; use raw_author_name fallback if present.
                if "raw_author_name" in cols:
                    exprs.append(pl.col("raw_author_name").cast(pl.String).alias(Cols.AUTHOR_ID))
                else:
                    exprs.append(pl.lit(None, dtype=pl.String).alias(Cols.AUTHOR_ID))
            else:
                exprs.append(pl.col(Cols.AUTHOR_ID).cast(pl.String))
            if Cols.AUTHOR_POSITION in cols:
                exprs.append(pl.col(Cols.AUTHOR_POSITION).cast(pl.Int32, strict=False))
        if Cols.FIELD_ID in cols:
            exprs.append(pl.col(Cols.FIELD_ID).cast(pl.String))
        if Cols.DOI in cols:
            exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
        return lf.with_columns(exprs) if exprs else lf

    def _scan_occ_raw(self) -> pl.LazyFrame:
        files = self._occ_files()
        if not files:
            raise FileNotFoundError(
                f"NIH Open Citation Collection (OCC) files not found under '{self.path}'"
            )
        lf = _scan_csv_or_parquet(files)
        return self._canonicalize_refs(lf) if self.canonical else lf

    def _scan_icite_raw(self) -> pl.LazyFrame:
        files = self._icite_files()
        if not files:
            raise FileNotFoundError(
                f"NIH iCite metadata files not found under '{self.path}'"
            )
        lf = _scan_csv_or_parquet(files)
        return self._canonicalize_icite(lf) if self.canonical else lf

    def _scan_table(self, name: str) -> pl.LazyFrame:
        if name == "occ_references":
            return self._scan_occ_raw()
        if name == "icite_metadata":
            return self._scan_icite_raw()

        if name == str(TableName.PAPER_REFS):
            xml_files = self._find_parquet_table(name)
            occ_files = self._occ_files()
            if occ_files and (self.occ_mode == "replace" or not xml_files):
                return self._scan_occ_raw()
            if xml_files and occ_files and self.occ_mode == "augment":
                xml_lf = scan_parquet_source(xml_files)
                occ_lf = self._scan_occ_raw()
                if self.canonical:
                    xml_lf = self._canonicalize_refs(xml_lf)
                    base_cols = [Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID]
                    return pl.concat(
                        [xml_lf.select(base_cols), occ_lf.select(base_cols)],
                        how="vertical",
                    ).unique(subset=base_cols)
                return pl.concat([xml_lf, occ_lf], how="diagonal_relaxed").unique()
            if xml_files:
                lf = scan_parquet_source(xml_files)
                return self._canonicalize_refs(lf) if self.canonical else lf
            raise FileNotFoundError(
                f"PubMed 'paper_refs' and NIH OCC files not found under '{self.path}'"
            )

        if name == str(TableName.PAPERS):
            pq_files = self._find_parquet_table(name)
            if pq_files:
                lf = scan_parquet_source(pq_files)
                return self._canonicalize_papers(lf) if self.canonical else lf
            if self._icite_files():
                return self._scan_icite_raw()
            raise FileNotFoundError(
                f"PubMed 'papers' Parquet (and iCite fallback) not found under '{self.path}'"
            )

        pq_files = self._find_parquet_table(name)
        if not pq_files:
            raise FileNotFoundError(
                f"PubMed table '{name}' not found under '{self.path}'"
            )
        lf = scan_parquet_source(pq_files)
        return self._canonicalize_paper_scoped(name, lf) if self.canonical else lf

    # ------------------------------------------------------------------
    # NIH OCC & iCite convenience accessors + Wave 2B XML ingestion hook
    # ------------------------------------------------------------------

    @property
    def occ_references(self) -> pl.LazyFrame:
        """NIH Open Citation Collection (`citing_paper_id`, `cited_paper_id`) lazy edge list."""
        return self.table("occ_references")

    @property
    def icite_metadata(self) -> pl.LazyFrame:
        """NIH iCite paper-level bibliometric indicators (`rcr`, `nih_percentile`, `apt`, etc.)."""
        return self.table("icite_metadata")

    @property
    def paper_grants(self) -> pl.LazyFrame:
        """PubMed `<GrantList>` funding acknowledgements table."""
        return self.table("paper_grants")

    def papers_with_icite(self) -> pl.LazyFrame:
        """Lazily left-join NIH iCite impact indicators onto :attr:`papers` by ``paper_id``."""
        papers_lf = self.papers
        icite_lf = self.icite_metadata
        p_cols = set(papers_lf.collect_schema().names())
        pid_col = self._paper_id_col(str(TableName.PAPERS))
        icite_cols = icite_lf.collect_schema().names()
        keep_icite = [pid_col] + [c for c in icite_cols if c != pid_col and c not in p_cols]
        return papers_lf.join(icite_lf.select(keep_icite), on=pid_col, how="left")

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
        """Convert NCBI PubMed baseline/update ``.xml.gz`` files into ZSTD Parquet tables.

        Dispatches to the streaming Rust ``quick-xml`` parser ``scisci._core.parse_pubmed_xml``
        when available (Wave 2B).
        """
        core = get_rust_core()
        rust_fn = getattr(core, "parse_pubmed_xml", None) if core is not None else None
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
            "PubMed.ingest_xml requires the Rust streaming `quick-xml` parser binding "
            "`scisci._core.parse_pubmed_xml` (Wave 2B). Point PubMed at converted Parquet "
            "tables and/or NIH OCC/iCite CSV/Parquet files."
        )


__all__ = ["OccMode", "PubMed"]
