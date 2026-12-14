"""Equal-peer lazy adapter for Semantic Scholar Academic Graph (S2AG `/datasets/v1`).

Supports both Parquet and native JSONL / JSONL.gz S2AG dataset directories
(``papers``, ``authors``, ``citations``, ``abstracts``, ``publication-venues``, plus
optional ``tldrs`` and ``paper-ids``) and normalized canonical Parquet directories.
Includes an :meth:`SemanticScholar.ingest_jsonl` hook for Wave 2B Rust streaming
JSONL.gz -> ZSTD Parquet ingestion.
"""

from __future__ import annotations

from collections.abc import Sequence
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

_JSONL_SUFFIXES: tuple[str, ...] = (".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz", ".gz")

_S2_DATASET_ALIASES: dict[str, tuple[str, ...]] = {
    "papers": ("papers",),
    "authors": ("authors",),
    "citations": ("citations", "paper_refs"),
    "abstracts": ("abstracts", "paper_abstracts"),
    "publication-venues": ("publication-venues", "publication_venues", "sources", "journals"),
    "paper_author_affiliation": ("paper_author_affiliation", "paa"),
    "paper_fields": ("paper_fields",),
    "fields": ("fields",),
    "paper_sources": ("paper_sources",),
    "paper_details": ("paper_details",),
    "paper_external_ids": ("paper_external_ids",),
    "tldrs": ("tldrs",),
    "paper-ids": ("paper-ids", "paper_ids"),
}

_RAW_PAPERS_MAPPING = ColumnMapping(
    rename={
        "corpusid": Cols.PAPER_ID,
        "publicationdate": Cols.PUBLICATION_DATE,
        "isopenaccess": Cols.IS_OPEN_ACCESS,
        "citationcount": Cols.CITED_BY_COUNT,
        "referencecount": Cols.REFERENCE_COUNT,
        "publicationvenueid": Cols.SOURCE_ID,
    }
)

_RAW_CITATIONS_MAPPING = ColumnMapping(
    rename={
        "citingcorpusid": Cols.CITING_PAPER_ID,
        "citedcorpusid": Cols.CITED_PAPER_ID,
    }
)


def _struct_fields(dtype: pl.DataType) -> set[str]:
    if isinstance(dtype, pl.Struct):
        return {f.name for f in dtype.fields}
    return set()


def _struct_field_dtype(dtype: pl.DataType, name: str) -> pl.DataType | None:
    if isinstance(dtype, pl.Struct):
        for f in dtype.fields:
            if f.name == name:
                return f.dtype
    return None


def _is_jsonl_path(p: Path) -> bool:
    name = p.name.lower()
    return any(name.endswith(sfx) for sfx in _JSONL_SUFFIXES)


class SemanticScholar(BibDatabase):
    """Lazy Polars adapter for Semantic Scholar Academic Graph (S2AG v1) datasets.

    Automatically detects Parquet or JSONL / JSONL.gz shards under ``<path>``,
    ``<path>/parquet``, or ``<path>/data``. Handles S2AG's native key casing
    (lowercase top-level ``corpusid`` / ``citingcorpusid``, camelCase
    ``authors[].authorId``, PascalCase ``externalids.DOI``) and lazily projects
    into canonical `scisci.schema` tables.
    """

    datasource_name: ClassVar[str] = "semantic_scholar"

    def __init__(
        self,
        path: PathLikeStr,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
        include_contexts: bool = False,
    ) -> None:
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        assert self.path is not None
        self.include_contexts: bool = include_contexts
        self._root: Path = self._detect_root()

    def _detect_root(self) -> Path:
        assert self.path is not None
        for candidate in (self.path, self.path / "parquet", self.path / "data"):
            if candidate.is_dir():
                for aliases in _S2_DATASET_ALIASES.values():
                    if self._locate_files(candidate, aliases):
                        return candidate
        return self.path

    @staticmethod
    def _locate_files(root: Path, aliases: Sequence[str]) -> tuple[str, list[Path]] | None:
        for alias in aliases:
            # Prefer Parquet over JSONL if both exist side-by-side.
            pq_file = root / f"{alias}.parquet"
            if pq_file.is_file():
                return ("parquet", [pq_file])
            sub = root / alias
            if sub.is_dir():
                pq_shards = sorted(sub.glob("*.parquet"))
                if pq_shards:
                    return ("parquet", pq_shards)
                json_shards = sorted(p for p in sub.iterdir() if p.is_file() and _is_jsonl_path(p))
                if json_shards:
                    return ("ndjson", json_shards)
            for sfx in (".jsonl", ".ndjson", ".jsonl.gz", ".ndjson.gz", ".gz"):
                jfile = root / f"{alias}{sfx}"
                if jfile.is_file():
                    return ("ndjson", [jfile])
        return None

    def _resolve_dataset(self, key: str) -> tuple[str, list[Path]] | None:
        aliases = _S2_DATASET_ALIASES.get(key, (key,))
        return self._locate_files(self._root, aliases)

    def _scan_dataset(self, key: str) -> pl.LazyFrame:
        located = self._resolve_dataset(key)
        if located is None:
            raise FileNotFoundError(
                f"SemanticScholar dataset '{key}' not found under '{self._root}'"
            )
        fmt, files = located
        if fmt == "parquet":
            return scan_parquet_source(files)
        target: Any = str(files[0]) if len(files) == 1 else [str(f) for f in files]
        return pl.scan_ndjson(target)

    def _table_files(self, name: str) -> list[Path]:
        key_map = {
            str(TableName.PAPERS): "papers",
            str(TableName.PAPER_REFS): "citations",
            str(TableName.AUTHORS): "authors",
            str(TableName.SOURCES): "publication-venues",
            str(TableName.PAPER_ABSTRACTS): "abstracts",
            str(TableName.PAPER_AUTHOR_AFFILIATION): "paper_author_affiliation",
            str(TableName.PAPER_FIELDS): "paper_fields",
            str(TableName.FIELDS): "fields",
            str(TableName.PAPER_SOURCES): "paper_sources",
            str(TableName.PAPER_DETAILS): "paper_details",
            str(TableName.PAPER_EXTERNAL_IDS): "paper_external_ids",
            "tldrs": "tldrs",
            "paper_ids": "paper-ids",
        }
        primary_key = key_map.get(name, name)
        located = self._resolve_dataset(primary_key)
        if located is not None:
            return located[1]
        if name in (
            str(TableName.PAPER_AUTHOR_AFFILIATION),
            str(TableName.PAPER_FIELDS),
            str(TableName.FIELDS),
            str(TableName.PAPER_SOURCES),
            str(TableName.PAPER_DETAILS),
            str(TableName.PAPER_EXTERNAL_IDS),
        ):
            papers_loc = self._resolve_dataset("papers")
            return papers_loc[1] if papers_loc is not None else []
        return []

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical:
            return None
        if name == str(TableName.PAPERS):
            return _RAW_PAPERS_MAPPING
        if name == str(TableName.PAPER_REFS):
            return _RAW_CITATIONS_MAPPING
        return None

    def available_tables(self) -> list[str]:
        found: set[str] = set()
        if self._resolve_dataset("papers") is not None:
            found.add(str(TableName.PAPERS))
            pcols = set(self._scan_dataset("papers").collect_schema().names())
            if "authors" in pcols:
                found.add(str(TableName.PAPER_AUTHOR_AFFILIATION))
            if "s2fieldsofstudy" in pcols:
                found.add(str(TableName.PAPER_FIELDS))
                found.add(str(TableName.FIELDS))
            if "publicationvenueid" in pcols:
                found.add(str(TableName.PAPER_SOURCES))
            if "journal" in pcols:
                found.add(str(TableName.PAPER_DETAILS))
            if "externalids" in pcols or "corpusid" in pcols:
                found.add(str(TableName.PAPER_EXTERNAL_IDS))
        if self._resolve_dataset("citations") is not None:
            found.add(str(TableName.PAPER_REFS))
        if self._resolve_dataset("authors") is not None:
            found.add(str(TableName.AUTHORS))
        if self._resolve_dataset("publication-venues") is not None:
            found.add(str(TableName.SOURCES))
        if self._resolve_dataset("abstracts") is not None:
            found.add(str(TableName.PAPER_ABSTRACTS))
        for opt_key, table_name in (
            ("paper_author_affiliation", str(TableName.PAPER_AUTHOR_AFFILIATION)),
            ("paper_fields", str(TableName.PAPER_FIELDS)),
            ("fields", str(TableName.FIELDS)),
            ("paper_sources", str(TableName.PAPER_SOURCES)),
            ("paper_details", str(TableName.PAPER_DETAILS)),
            ("paper_external_ids", str(TableName.PAPER_EXTERNAL_IDS)),
            ("tldrs", "tldrs"),
            ("paper-ids", "paper_ids"),
        ):
            if self._resolve_dataset(opt_key) is not None:
                found.add(table_name)
        return sorted(found)

    # ------------------------------------------------------------------
    # Canonical lazy projections
    # ------------------------------------------------------------------

    def _project_papers(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        if Cols.PAPER_ID in cols and "corpusid" not in cols:
            # Already canonical Parquet.
            exprs: list[pl.Expr] = [pl.col(Cols.PAPER_ID).cast(pl.String)]
            if Cols.DOI in cols:
                exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            if Cols.YEAR in cols:
                exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
            return lf.with_columns(exprs)

        out: list[pl.Expr] = [
            pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID),
            pl.col("corpusid").cast(pl.Int64, strict=False).alias(Cols.S2_CORPUS_ID),
        ]
        if "year" in cols:
            out.append(pl.col("year").cast(pl.Int16, strict=False).alias(Cols.YEAR))
        if "publicationdate" in cols:
            out.append(
                parse_date_expr("publicationdate", schema["publicationdate"]).alias(
                    Cols.PUBLICATION_DATE
                )
            )
        if "title" in cols:
            out.append(pl.col("title").cast(pl.String).alias(Cols.TITLE))
        if "publicationtypes" in cols:
            if isinstance(schema["publicationtypes"], pl.List):
                out.append(
                    pl.col("publicationtypes").list.first().cast(pl.String).alias(Cols.DOC_TYPE)
                )
            else:
                out.append(pl.col("publicationtypes").cast(pl.String).alias(Cols.DOC_TYPE))
        if "isopenaccess" in cols:
            out.append(pl.col("isopenaccess").cast(pl.Boolean).alias(Cols.IS_OPEN_ACCESS))
        if "citationcount" in cols:
            out.append(pl.col("citationcount").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT))
        if "referencecount" in cols:
            out.append(pl.col("referencecount").cast(pl.Int64, strict=False).alias(Cols.REFERENCE_COUNT))
        if "influentialcitationcount" in cols:
            out.append(
                pl.col("influentialcitationcount")
                .cast(pl.Int64, strict=False)
                .alias("influential_citation_count")
            )
        if "publicationvenueid" in cols:
            out.append(pl.col("publicationvenueid").cast(pl.String).alias(Cols.SOURCE_ID))
        if "venue" in cols:
            out.append(pl.col("venue").cast(pl.String).alias("venue"))
        if "url" in cols:
            out.append(pl.col("url").cast(pl.String).alias("url"))
        if "authors" in cols and isinstance(schema["authors"], pl.List):
            out.append(pl.col("authors").list.len().cast(pl.Int32).alias(Cols.TEAM_SIZE))

        if "externalids" in cols and isinstance(schema["externalids"], pl.Struct):
            ext = _struct_fields(schema["externalids"])
            if "DOI" in ext:
                out.append(
                    normalize_doi_expr(pl.col("externalids").struct.field("DOI")).alias(Cols.DOI)
                )
            elif "doi" in ext:
                out.append(
                    normalize_doi_expr(pl.col("externalids").struct.field("doi")).alias(Cols.DOI)
                )
            for raw_k, canon_k in (
                ("PubMed", Cols.PMID),
                ("PubMedCentral", Cols.PMCID),
                ("ArXiv", Cols.ARXIV_ID),
                ("MAG", "mag_id"),
                ("ACL", "acl_id"),
                ("DBLP", "dblp_id"),
            ):
                if raw_k in ext:
                    out.append(
                        pl.col("externalids").struct.field(raw_k).cast(pl.String).alias(canon_k)
                    )

        return lf.select(out)

    def _project_refs(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        if Cols.CITING_PAPER_ID in cols and Cols.CITED_PAPER_ID in cols:
            out = [
                pl.col(Cols.CITING_PAPER_ID).cast(pl.String),
                pl.col(Cols.CITED_PAPER_ID).cast(pl.String),
            ]
            if "is_influential" in cols:
                out.append(pl.col("is_influential").cast(pl.Boolean))
            if self.include_contexts:
                for extra in ("contexts", "intents"):
                    if extra in cols:
                        out.append(pl.col(extra))
            return lf.select(out)

        out = [
            pl.col("citingcorpusid").cast(pl.String).alias(Cols.CITING_PAPER_ID),
            pl.col("citedcorpusid").cast(pl.String).alias(Cols.CITED_PAPER_ID),
        ]
        if "citationid" in cols:
            out.append(pl.col("citationid").cast(pl.Int64, strict=False).alias("citation_id"))
        if "isinfluential" in cols:
            out.append(pl.col("isinfluential").cast(pl.Boolean).alias("is_influential"))
        if self.include_contexts:
            if "contexts" in cols:
                out.append(pl.col("contexts"))
            if "intents" in cols:
                out.append(pl.col("intents"))
        return lf.select(out).filter(
            pl.col(Cols.CITING_PAPER_ID).is_not_null() & pl.col(Cols.CITED_PAPER_ID).is_not_null()
        )

    def _project_paa_from_papers(self, papers_lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = papers_lf.collect_schema()
        auth_dtype = schema["authors"]
        inner = auth_dtype.inner if isinstance(auth_dtype, pl.List) else None
        afields = _struct_fields(inner) if inner is not None else set()

        lf = (
            papers_lf.select(
                pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID),
                pl.col("authors").alias("_auth"),
            )
            .with_columns(
                pl.int_ranges(1, pl.col("_auth").list.len() + 1, dtype=pl.Int32).alias(
                    Cols.AUTHOR_POSITION
                )
            )
            .pipe(explode_lazy, ["_auth", Cols.AUTHOR_POSITION], empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_auth").is_not_null())
        )

        out: list[pl.Expr] = [pl.col(Cols.PAPER_ID), pl.col(Cols.AUTHOR_POSITION)]
        if "authorId" in afields:
            out.append(pl.col("_auth").struct.field("authorId").cast(pl.String).alias(Cols.AUTHOR_ID))
        elif "authorid" in afields:
            out.append(pl.col("_auth").struct.field("authorid").cast(pl.String).alias(Cols.AUTHOR_ID))
        else:
            out.append(pl.lit(None, dtype=pl.String).alias(Cols.AUTHOR_ID))
        if "name" in afields:
            out.append(pl.col("_auth").struct.field("name").cast(pl.String).alias("raw_author_name"))
        out.append(pl.lit(None, dtype=pl.String).alias(Cols.AFFILIATION_ID))
        return lf.select(out)

    def _project_paper_fields_from_papers(self, papers_lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = papers_lf.collect_schema()
        fos_dtype = schema["s2fieldsofstudy"]
        inner = fos_dtype.inner if isinstance(fos_dtype, pl.List) else None
        ffields = _struct_fields(inner) if inner is not None else set()

        lf = (
            papers_lf.select(
                pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID),
                pl.col("s2fieldsofstudy").alias("_fos"),
            )
            .pipe(explode_lazy, "_fos", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_fos").is_not_null())
        )
        out: list[pl.Expr] = [
            pl.col(Cols.PAPER_ID),
            pl.col("_fos").struct.field("category").cast(pl.String).alias(Cols.FIELD_ID),
        ]
        if "source" in ffields:
            out.append(pl.col("_fos").struct.field("source").cast(pl.String).alias("field_source"))
        return lf.select(out).filter(pl.col(Cols.FIELD_ID).is_not_null())

    def _project_authors(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        if Cols.AUTHOR_ID in cols and "authorid" not in cols:
            return lf.with_columns(pl.col(Cols.AUTHOR_ID).cast(pl.String))

        out: list[pl.Expr] = [pl.col("authorid").cast(pl.String).alias(Cols.AUTHOR_ID)]
        if "name" in cols:
            out.append(pl.col("name").cast(pl.String).alias(Cols.AUTHOR_NAME))
        if "externalids" in cols and isinstance(schema["externalids"], pl.Struct):
            orcid_dtype = _struct_field_dtype(schema["externalids"], "ORCID")
            if orcid_dtype is not None:
                if isinstance(orcid_dtype, pl.List):
                    out.append(
                        pl.col("externalids")
                        .struct.field("ORCID")
                        .list.first()
                        .cast(pl.String)
                        .alias(Cols.ORCID)
                    )
                else:
                    out.append(
                        pl.col("externalids")
                        .struct.field("ORCID")
                        .cast(pl.String)
                        .alias(Cols.ORCID)
                    )
        if "papercount" in cols:
            out.append(pl.col("papercount").cast(pl.Int32, strict=False).alias(Cols.PRODUCTIVITY))
        if "citationcount" in cols:
            out.append(pl.col("citationcount").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT))
        if "hindex" in cols:
            out.append(pl.col("hindex").cast(pl.Int32, strict=False).alias(Cols.H_INDEX))
        for extra in ("url", "homepage", "aliases", "affiliations"):
            if extra in cols:
                out.append(pl.col(extra))
        return lf.select(out)

    def _project_venues(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        if Cols.SOURCE_ID in cols and "id" not in cols:
            return lf.with_columns(pl.col(Cols.SOURCE_ID).cast(pl.String))
        out: list[pl.Expr] = [pl.col("id").cast(pl.String).alias(Cols.SOURCE_ID)]
        if "name" in cols:
            out.append(pl.col("name").cast(pl.String).alias(Cols.SOURCE_NAME))
        if "type" in cols:
            out.append(pl.col("type").cast(pl.String).alias(Cols.SOURCE_TYPE))
        if "issn" in cols:
            out.append(pl.col("issn").cast(pl.String).alias(Cols.ISSN))
        for extra in ("url", "alternate_names", "alternate_issns", "alternate_urls"):
            if extra in cols:
                out.append(pl.col(extra))
        return lf.select(out)

    def _project_abstracts(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(lf.collect_schema().names())
        if Cols.PAPER_ID in cols and "corpusid" not in cols:
            return lf.with_columns(pl.col(Cols.PAPER_ID).cast(pl.String))
        out: list[pl.Expr] = [pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID)]
        if "title" in cols:
            out.append(pl.col("title").cast(pl.String).alias(Cols.TITLE))
        if "abstract" in cols:
            out.append(pl.col("abstract").cast(pl.String).alias(Cols.ABSTRACT))
        return lf.select(out)

    def _project_details_from_papers(self, papers_lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = papers_lf.collect_schema()
        jfields = _struct_fields(schema["journal"]) if "journal" in schema else set()
        out: list[pl.Expr] = [pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID)]
        if "volume" in jfields:
            out.append(pl.col("journal").struct.field("volume").cast(pl.String).alias(Cols.VOLUME))
        if "pages" in jfields:
            pages = pl.col("journal").struct.field("pages").cast(pl.String)
            parts = pages.str.split("-")
            out.append(parts.list.first().str.strip_chars().alias(Cols.FIRST_PAGE))
            out.append(
                pl.when(parts.list.len() > 1)
                .then(parts.list.last().str.strip_chars())
                .otherwise(None)
                .alias(Cols.LAST_PAGE)
            )
            out.append(pages.alias("pages"))
        return papers_lf.select(out)

    def _scan_table(self, name: str) -> pl.LazyFrame:
        if name == str(TableName.PAPERS):
            raw = self._scan_dataset("papers")
            return self._project_papers(raw) if self.canonical else raw

        if name == str(TableName.PAPER_REFS):
            raw = self._scan_dataset("citations")
            return self._project_refs(raw) if self.canonical else raw

        if name == str(TableName.AUTHORS):
            raw = self._scan_dataset("authors")
            return self._project_authors(raw) if self.canonical else raw

        if name == str(TableName.SOURCES):
            raw = self._scan_dataset("publication-venues")
            return self._project_venues(raw) if self.canonical else raw

        if name == str(TableName.PAPER_ABSTRACTS):
            raw = self._scan_dataset("abstracts")
            return self._project_abstracts(raw) if self.canonical else raw

        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            if self._resolve_dataset("paper_author_affiliation") is not None:
                return self._scan_dataset("paper_author_affiliation")
            return self._project_paa_from_papers(self._scan_dataset("papers"))

        if name == str(TableName.PAPER_FIELDS):
            if self._resolve_dataset("paper_fields") is not None:
                return self._scan_dataset("paper_fields")
            return self._project_paper_fields_from_papers(self._scan_dataset("papers"))

        if name == str(TableName.FIELDS):
            if self._resolve_dataset("fields") is not None:
                return self._scan_dataset("fields")
            pf = self._scan_table(str(TableName.PAPER_FIELDS))
            return pf.select(
                pl.col(Cols.FIELD_ID),
                pl.col(Cols.FIELD_ID).alias(Cols.FIELD_NAME),
            ).unique()

        if name == str(TableName.PAPER_SOURCES):
            if self._resolve_dataset("paper_sources") is not None:
                return self._scan_dataset("paper_sources")
            p = self._scan_dataset("papers")
            return (
                p.select(
                    pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID),
                    pl.col("publicationvenueid").cast(pl.String).alias(Cols.SOURCE_ID),
                    pl.lit(True).alias(Cols.IS_PRIMARY),
                )
                .filter(pl.col(Cols.SOURCE_ID).is_not_null())
            )

        if name == str(TableName.PAPER_DETAILS):
            if self._resolve_dataset("paper_details") is not None:
                return self._scan_dataset("paper_details")
            return self._project_details_from_papers(self._scan_dataset("papers"))

        if name == str(TableName.PAPER_EXTERNAL_IDS):
            if self._resolve_dataset("paper_external_ids") is not None:
                return self._scan_dataset("paper_external_ids")
            projected = self._project_papers(self._scan_dataset("papers"))
            pcols = set(projected.collect_schema().names())
            sel = [
                c
                for c in (
                    Cols.PAPER_ID,
                    Cols.S2_CORPUS_ID,
                    Cols.DOI,
                    Cols.PMID,
                    Cols.PMCID,
                    Cols.ARXIV_ID,
                    "mag_id",
                    "acl_id",
                    "dblp_id",
                )
                if c in pcols
            ]
            return projected.select(sel)

        if name == "tldrs":
            raw = self._scan_dataset("tldrs")
            if self.canonical and "corpusid" in set(raw.collect_schema().names()):
                return raw.with_columns(pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID))
            return raw

        if name == "paper_ids":
            raw = self._scan_dataset("paper-ids")
            if self.canonical and "corpusid" in set(raw.collect_schema().names()):
                return raw.with_columns(pl.col("corpusid").cast(pl.String).alias(Cols.PAPER_ID))
            return raw

        raise FileNotFoundError(
            f"SemanticScholar table '{name}' not available under '{self._root}'"
        )

    @property
    def tldrs(self) -> pl.LazyFrame:
        """Optional S2AG generated TLDR summaries (`tldrs`)."""
        return self.table("tldrs")

    @property
    def paper_ids(self) -> pl.LazyFrame:
        """Optional S2AG SHA-to-corpusid crosswalk (`paper-ids`)."""
        return self.table("paper_ids")

    @classmethod
    def ingest_jsonl(
        cls,
        source_dir: PathLikeStr,
        output_dir: PathLikeStr,
        *,
        include_contexts: bool = False,
        include_text: bool = True,
        batch_size: int = 65_536,
        zstd_level: int = 3,
    ) -> dict[str, Any]:
        """Convert S2AG JSONL.gz release shards into canonical ZSTD Parquet tables.

        Dispatches to the streaming Rust parser ``scisci._core.parse_semantic_scholar_jsonl``
        when available (Wave 2B). Note that :class:`SemanticScholar` can also scan
        smaller JSONL / JSONL.gz files directly via Polars ``scan_ndjson``.
        """
        core = get_rust_core()
        rust_fn = (
            getattr(core, "parse_semantic_scholar_jsonl", None)
            if core is not None
            else None
        )
        if rust_fn is not None:
            return dict(
                rust_fn(
                    str(source_dir),
                    str(output_dir),
                    include_contexts=include_contexts,
                    include_text=include_text,
                    batch_size=batch_size,
                    zstd_level=zstd_level,
                )
            )
        raise NotImplementedError(
            "SemanticScholar.ingest_jsonl requires the Rust streaming parser binding "
            "`scisci._core.parse_semantic_scholar_jsonl` (Wave 2B). For immediate lazy "
            "analytics, point SemanticScholar directly at Parquet or JSONL.gz files."
        )


__all__ = ["SemanticScholar"]
