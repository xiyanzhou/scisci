"""Equal-peer lazy adapter for OpenAlex (2026 native Parquet snapshots & normalized Parquet).

Supports:
1. Native 2026 OpenAlex Parquet snapshots (``data/parquet/{entity}/updated_date=*/*.parquet``
   or ``{entity}/updated_date=*/*.parquet`` / ``{entity}/*.parquet``) with lazy Polars
   struct/list flattening for ``works``, ``authors``, ``sources``, ``institutions``,
   4-level ``topics`` (``domain -> field -> subfield -> topic``), and ``funders`` —
   explicitly ignoring deprecated ``concepts`` / ``x_concepts``.
2. Normalized canonical Parquet directory mode (e.g., emitted by ``ingest_jsonl`` or
   :meth:`materialize`).
3. :meth:`ingest_jsonl` hook dispatching to the Rust streaming JSONL.gz parser in
   ``scisci._core`` (Wave 2B).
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
from scisci.io.text import (
    normalize_doi_expr,
    reconstruct_abstract_expr,
    strip_openalex_prefix_expr,
    strip_orcid_prefix_expr,
    strip_pmid_prefix_expr,
    strip_ror_prefix_expr,
)
from scisci.schema import Cols, ColumnMapping, TableName

_OPENALEX_ENTITIES: tuple[str, ...] = (
    "works",
    "authors",
    "sources",
    "institutions",
    "topics",
    "subfields",
    "fields",
    "domains",
    "funders",
    "awards",
)

_NORMALIZED_TABLES: tuple[str, ...] = (
    str(TableName.PAPERS),
    str(TableName.PAPER_REFS),
    str(TableName.PAPER_AUTHOR_AFFILIATION),
    str(TableName.AUTHORS),
    str(TableName.AFFILIATIONS),
    str(TableName.AFFILIATION_ASSOCIATIONS),
    str(TableName.SOURCES),
    str(TableName.FIELDS),
    str(TableName.PAPER_FIELDS),
    str(TableName.PAPER_SOURCES),
    str(TableName.PAPER_DETAILS),
    str(TableName.PAPER_ABSTRACTS),
    str(TableName.PAPER_EXTERNAL_IDS),
    str(TableName.FUNDERS),
    "paper_grants",
)

_RAW_WORKS_MAPPING = ColumnMapping(
    rename={
        "id": Cols.PAPER_ID,
        "publication_year": Cols.YEAR,
        "type": Cols.DOC_TYPE,
        "authors_count": Cols.TEAM_SIZE,
        "referenced_works_count": Cols.REFERENCE_COUNT,
    }
)


def _struct_field_names(dtype: pl.DataType) -> set[str]:
    if isinstance(dtype, pl.Struct):
        return {f.name for f in dtype.fields}
    return set()


def _struct_field_dtype(dtype: pl.DataType, field_name: str) -> pl.DataType | None:
    if isinstance(dtype, pl.Struct):
        for f in dtype.fields:
            if f.name == field_name:
                return f.dtype
    return None


def _list_inner_dtype(dtype: pl.DataType) -> pl.DataType | None:
    if isinstance(dtype, pl.List):
        return dtype.inner
    return None


class OpenAlex(BibDatabase):
    """Lazy Polars adapter for 2026 OpenAlex Parquet snapshots and normalized Parquet exports.

    Auto-detects layout in priority order:
    1. Normalized canonical Parquet directory (``papers.parquet`` or ``papers/*.parquet``).
    2. 2026 Native OpenAlex Parquet snapshot (``data/parquet/{entity}/updated_date=*/*.parquet``,
       ``parquet/{entity}/...``, or ``{entity}/updated_date=*/*.parquet``).

    Deprecated ``concepts`` / ``x_concepts`` are intentionally ignored in favor of
    OpenAlex's 4-level ``topics`` hierarchy (``domain -> field -> subfield -> topic``).
    """

    datasource_name: ClassVar[str] = "openalex"

    def __init__(
        self,
        path: PathLikeStr,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
        apply_deletions: bool = True,
    ) -> None:
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        assert self.path is not None
        self.apply_deletions: bool = apply_deletions
        self._mode, self._parquet_root = self._detect_layout()

    def _detect_layout(self) -> tuple[str, Path]:
        assert self.path is not None
        # 1. Normalized canonical Parquet layout
        if (self.path / "papers.parquet").is_file() or (
            (self.path / "papers").is_dir() and any((self.path / "papers").glob("*.parquet"))
        ):
            return ("normalized", self.path)

        # 2. Native OpenAlex 2026 Parquet snapshot roots
        for candidate_root in (
            self.path / "data" / "parquet",
            self.path / "parquet",
            self.path,
        ):
            if candidate_root.is_dir():
                for entity in _OPENALEX_ENTITIES:
                    if self._find_entity_parquet_files(candidate_root, entity):
                        return ("native_parquet", candidate_root)

        return ("native_parquet", self.path)

    @property
    def layout_mode(self) -> str:
        """Detected storage mode: ``'native_parquet'`` or ``'normalized'``."""
        return self._mode

    @staticmethod
    def _find_entity_parquet_files(root: Path, entity: str) -> list[Path]:
        direct_file = root / f"{entity}.parquet"
        if direct_file.is_file():
            return [direct_file]
        entity_dir = root / entity
        if not entity_dir.is_dir():
            return []
        # Support both partitioned `updated_date=*/*.parquet` and flat `*.parquet`.
        partitioned = sorted(entity_dir.glob("updated_date=*/*.parquet"))
        if partitioned:
            return partitioned
        flat = sorted(entity_dir.glob("*.parquet"))
        if flat:
            return flat
        return sorted(entity_dir.rglob("*.parquet"))

    def _find_normalized_files(self, name: str) -> list[Path]:
        assert self.path is not None
        direct = self.path / f"{name}.parquet"
        if direct.is_file():
            return [direct]
        subdir = self.path / name
        if subdir.is_dir():
            return sorted(subdir.glob("*.parquet"))
        return []

    def _entity_files(self, entity: str) -> list[Path]:
        return self._find_entity_parquet_files(self._parquet_root, entity)

    def _scan_entity(self, entity: str) -> pl.LazyFrame:
        files = self._entity_files(entity)
        if not files:
            raise FileNotFoundError(
                f"OpenAlex entity '{entity}' Parquet files not found under '{self._parquet_root}'"
            )
        lf = scan_parquet_source(files, hive_partitioning=False)
        if self.apply_deletions:
            lf = self._apply_deleted_ids(entity, lf)
        return lf

    def _apply_deleted_ids(self, entity: str, lf: pl.LazyFrame) -> pl.LazyFrame:
        entity_dir = self._parquet_root / entity
        if not entity_dir.is_dir():
            return lf
        del_pq = entity_dir / "deleted_ids.parquet"
        del_csv_gz = entity_dir / "deleted_ids.csv.gz"
        del_csv = entity_dir / "deleted_ids.csv"
        del_lf: pl.LazyFrame | None = None
        if del_pq.is_file():
            del_lf = pl.scan_parquet(del_pq)
        elif del_csv_gz.is_file():
            del_lf = pl.scan_csv(del_csv_gz)
        elif del_csv.is_file():
            del_lf = pl.scan_csv(del_csv)
        if del_lf is None:
            return lf

        schema_names = lf.collect_schema().names()
        if "id" not in schema_names:
            return lf
        del_col = del_lf.collect_schema().names()[0]
        deleted_short = del_lf.select(
            strip_openalex_prefix_expr(del_col).alias("_oa_del_id")
        ).filter(pl.col("_oa_del_id").is_not_null())
        return (
            lf.with_columns(strip_openalex_prefix_expr("id").alias("_oa_short_id"))
            .join(deleted_short, left_on="_oa_short_id", right_on="_oa_del_id", how="anti")
            .drop("_oa_short_id")
        )

    def _table_files(self, name: str) -> list[Path]:
        if self._mode == "normalized":
            return self._find_normalized_files(name)
        entity_map: dict[str, tuple[str, ...]] = {
            str(TableName.PAPERS): ("works",),
            str(TableName.PAPER_REFS): ("works",),
            str(TableName.PAPER_AUTHOR_AFFILIATION): ("works",),
            str(TableName.PAPER_FIELDS): ("works",),
            str(TableName.PAPER_SOURCES): ("works",),
            str(TableName.PAPER_DETAILS): ("works",),
            str(TableName.PAPER_ABSTRACTS): ("works",),
            str(TableName.PAPER_EXTERNAL_IDS): ("works",),
            "paper_grants": ("works",),
            str(TableName.AUTHORS): ("authors",),
            str(TableName.SOURCES): ("sources",),
            str(TableName.AFFILIATIONS): ("institutions",),
            str(TableName.AFFILIATION_ASSOCIATIONS): ("institutions",),
            str(TableName.FIELDS): ("domains", "fields", "subfields", "topics"),
            str(TableName.FUNDERS): ("funders",),
        }
        files: list[Path] = []
        for ent in entity_map.get(name, (name,)):
            files.extend(self._entity_files(ent))
        return files

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical or self._mode == "normalized":
            return None
        if name == str(TableName.PAPERS):
            return _RAW_WORKS_MAPPING
        return None

    def available_tables(self) -> list[str]:
        if self._mode == "normalized":
            return sorted(t for t in _NORMALIZED_TABLES if self._find_normalized_files(t))

        available: set[str] = set()
        if self._entity_files("works"):
            works_schema = self._scan_entity("works").collect_schema()
            wcols = set(works_schema.names())
            available.add(str(TableName.PAPERS))
            if "referenced_works" in wcols:
                available.add(str(TableName.PAPER_REFS))
            if "authorships" in wcols:
                available.add(str(TableName.PAPER_AUTHOR_AFFILIATION))
            if "topics" in wcols:
                available.add(str(TableName.PAPER_FIELDS))
            if "locations" in wcols or "primary_location" in wcols:
                available.add(str(TableName.PAPER_SOURCES))
            if "biblio" in wcols:
                available.add(str(TableName.PAPER_DETAILS))
            if "abstract_inverted_index" in wcols or "abstract" in wcols or "title" in wcols:
                available.add(str(TableName.PAPER_ABSTRACTS))
            if "ids" in wcols or "doi" in wcols:
                available.add(str(TableName.PAPER_EXTERNAL_IDS))
            if "awards" in wcols or "grants" in wcols:
                available.add("paper_grants")

        if self._entity_files("authors"):
            available.add(str(TableName.AUTHORS))
        if self._entity_files("sources"):
            available.add(str(TableName.SOURCES))
        if self._entity_files("institutions"):
            available.add(str(TableName.AFFILIATIONS))
            inst_cols = set(self._scan_entity("institutions").collect_schema().names())
            if "associated_institutions" in inst_cols:
                available.add(str(TableName.AFFILIATION_ASSOCIATIONS))
        if any(self._entity_files(e) for e in ("domains", "fields", "subfields", "topics")):
            available.add(str(TableName.FIELDS))
        if self._entity_files("funders"):
            available.add(str(TableName.FUNDERS))
        return sorted(available)

    # ------------------------------------------------------------------
    # Native 2026 OpenAlex Parquet lazy flattening projections
    # ------------------------------------------------------------------

    def _project_works_papers(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        cols = set(schema.names())

        exprs: list[pl.Expr] = [
            strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
        ]
        if "publication_year" in cols:
            exprs.append(pl.col("publication_year").cast(pl.Int16, strict=False).alias(Cols.YEAR))
        if "publication_date" in cols:
            exprs.append(
                parse_date_expr("publication_date", schema["publication_date"]).alias(
                    Cols.PUBLICATION_DATE
                )
            )
        if "type" in cols:
            exprs.append(pl.col("type").cast(pl.String).alias(Cols.DOC_TYPE))
        if "title" in cols and "display_name" in cols:
            exprs.append(
                pl.coalesce([pl.col("title"), pl.col("display_name")]).alias(Cols.TITLE)
            )
        elif "title" in cols:
            exprs.append(pl.col("title").alias(Cols.TITLE))
        elif "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.TITLE))
        if "doi" in cols:
            exprs.append(normalize_doi_expr("doi").alias(Cols.DOI))
        if "language" in cols:
            exprs.append(pl.col("language").cast(pl.String).alias(Cols.LANGUAGE))
        if "is_retracted" in cols:
            exprs.append(pl.col("is_retracted").cast(pl.Boolean).alias(Cols.IS_RETRACTED))
        if "open_access" in cols and "is_oa" in _struct_field_names(schema["open_access"]):
            exprs.append(
                pl.col("open_access")
                .struct.field("is_oa")
                .cast(pl.Boolean)
                .alias(Cols.IS_OPEN_ACCESS)
            )
        if "cited_by_count" in cols:
            exprs.append(pl.col("cited_by_count").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT))
        if "referenced_works_count" in cols:
            exprs.append(
                pl.col("referenced_works_count").cast(pl.Int64, strict=False).alias(Cols.REFERENCE_COUNT)
            )
        elif "referenced_works" in cols:
            exprs.append(
                pl.col("referenced_works").list.len().cast(pl.Int64).alias(Cols.REFERENCE_COUNT)
            )
        if "authors_count" in cols:
            exprs.append(pl.col("authors_count").cast(pl.Int32, strict=False).alias(Cols.TEAM_SIZE))
        elif "authorships" in cols:
            exprs.append(pl.col("authorships").list.len().cast(pl.Int32).alias(Cols.TEAM_SIZE))
        if "institutions_distinct_count" in cols:
            exprs.append(
                pl.col("institutions_distinct_count")
                .cast(pl.Int32, strict=False)
                .alias(Cols.INSTITUTION_COUNT)
            )
        if "primary_location" in cols:
            ploc_source = _struct_field_dtype(schema["primary_location"], "source")
            if ploc_source is not None and "id" in _struct_field_names(ploc_source):
                exprs.append(
                    strip_openalex_prefix_expr(
                        pl.col("primary_location").struct.field("source").struct.field("id")
                    ).alias(Cols.SOURCE_ID)
                )
        if "fwci" in cols:
            exprs.append(pl.col("fwci").cast(pl.Float64, strict=False).alias("fwci"))
        if "is_paratext" in cols:
            exprs.append(pl.col("is_paratext").cast(pl.Boolean).alias("is_paratext"))

        return works.select(exprs)

    def _project_works_refs(self, works: pl.LazyFrame) -> pl.LazyFrame:
        return (
            works.select(
                strip_openalex_prefix_expr("id").alias(Cols.CITING_PAPER_ID),
                pl.col("referenced_works").alias("_ref"),
            )
            .pipe(explode_lazy, "_ref", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_ref").is_not_null())
            .select(
                pl.col(Cols.CITING_PAPER_ID),
                strip_openalex_prefix_expr("_ref").alias(Cols.CITED_PAPER_ID),
            )
            .filter(pl.col(Cols.CITED_PAPER_ID).is_not_null())
        )

    def _project_works_paa(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        auth_inner = _list_inner_dtype(schema["authorships"])
        auth_fields = _struct_field_names(auth_inner) if auth_inner is not None else set()

        lf = (
            works.select(
                strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
                pl.col("authorships").alias("_auth"),
            )
            .with_columns(
                pl.int_ranges(1, pl.col("_auth").list.len() + 1, dtype=pl.Int32).alias(
                    Cols.AUTHOR_POSITION
                )
            )
            .pipe(explode_lazy, ["_auth", Cols.AUTHOR_POSITION], empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_auth").is_not_null())
        )

        extract_exprs: list[pl.Expr] = [
            pl.col(Cols.PAPER_ID),
            pl.col(Cols.AUTHOR_POSITION),
        ]
        author_struct_dtype = (
            _struct_field_dtype(auth_inner, "author") if auth_inner is not None else None
        )
        if author_struct_dtype is not None and "id" in _struct_field_names(author_struct_dtype):
            extract_exprs.append(
                strip_openalex_prefix_expr(
                    pl.col("_auth").struct.field("author").struct.field("id")
                ).alias(Cols.AUTHOR_ID)
            )
        else:
            extract_exprs.append(pl.lit(None, dtype=pl.String).alias(Cols.AUTHOR_ID))

        if "author_position" in auth_fields:
            extract_exprs.append(
                pl.col("_auth").struct.field("author_position").alias("author_position_label")
            )
        if "is_corresponding" in auth_fields:
            extract_exprs.append(
                pl.col("_auth")
                .struct.field("is_corresponding")
                .cast(pl.Boolean)
                .alias(Cols.IS_CORRESPONDING)
            )
        if "raw_author_name" in auth_fields:
            extract_exprs.append(
                pl.col("_auth").struct.field("raw_author_name").alias("raw_author_name")
            )
        if "raw_affiliation_strings" in auth_fields:
            extract_exprs.append(
                pl.col("_auth")
                .struct.field("raw_affiliation_strings")
                .list.join("; ")
                .alias("raw_affiliation_string")
            )
        elif "raw_affiliation_string" in auth_fields:
            extract_exprs.append(
                pl.col("_auth")
                .struct.field("raw_affiliation_string")
                .alias("raw_affiliation_string")
            )

        has_institutions = "institutions" in auth_fields
        if has_institutions:
            extract_exprs.append(pl.col("_auth").struct.field("institutions").alias("_inst"))

        lf = lf.select(extract_exprs)

        if has_institutions:
            inst_inner = _list_inner_dtype(
                _struct_field_dtype(auth_inner, "institutions")  # type: ignore[arg-type]
            )
            # Preserve author row with affiliation_id=NULL when institutions is empty [].
            lf = explode_lazy(lf, "_inst", empty_as_null=True, keep_nulls=True)
            if inst_inner is not None and "id" in _struct_field_names(inst_inner):
                lf = lf.with_columns(
                    strip_openalex_prefix_expr(pl.col("_inst").struct.field("id")).alias(
                        Cols.AFFILIATION_ID
                    )
                ).drop("_inst")
            else:
                lf = lf.with_columns(
                    pl.lit(None, dtype=pl.String).alias(Cols.AFFILIATION_ID)
                ).drop("_inst")
        else:
            lf = lf.with_columns(pl.lit(None, dtype=pl.String).alias(Cols.AFFILIATION_ID))

        return lf

    def _project_works_paper_fields(self, works: pl.LazyFrame) -> pl.LazyFrame:
        # Strictly uses OpenAlex modern 4-level `topics` (never deprecated `concepts`).
        schema = works.collect_schema()
        cols = set(schema.names())
        topic_inner = _list_inner_dtype(schema["topics"])
        topic_fields = _struct_field_names(topic_inner) if topic_inner is not None else set()

        has_primary = (
            "primary_topic" in cols
            and "id" in _struct_field_names(schema["primary_topic"])
        )
        sel: list[pl.Expr] = [
            strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
            pl.col("topics").alias("_topic"),
        ]
        if has_primary:
            sel.append(
                strip_openalex_prefix_expr(
                    pl.col("primary_topic").struct.field("id")
                ).alias("_primary_topic_id")
            )

        lf = (
            works.select(sel)
            .pipe(explode_lazy, "_topic", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_topic").is_not_null())
        )

        topic_id_expr = strip_openalex_prefix_expr(pl.col("_topic").struct.field("id"))
        out_exprs: list[pl.Expr] = [
            pl.col(Cols.PAPER_ID),
            topic_id_expr.alias(Cols.FIELD_ID),
            pl.lit(3, dtype=pl.Int8).alias(Cols.FIELD_LEVEL),
        ]
        if "score" in topic_fields:
            out_exprs.append(
                pl.col("_topic").struct.field("score").cast(pl.Float64, strict=False).alias(Cols.FIELD_SCORE)
            )
        if has_primary:
            out_exprs.append(
                (topic_id_expr == pl.col("_primary_topic_id"))
                .fill_null(False)
                .alias(Cols.IS_PRIMARY)
            )
        out_exprs.append(topic_id_expr.alias(Cols.TOPIC_ID))
        if "display_name" in topic_fields:
            out_exprs.append(
                pl.col("_topic").struct.field("display_name").alias(Cols.TOPIC_NAME)
            )
        if "subfield" in topic_fields:
            sf_dtype = _struct_field_dtype(topic_inner, "subfield")  # type: ignore[arg-type]
            if sf_dtype is not None and "id" in _struct_field_names(sf_dtype):
                out_exprs.append(
                    strip_openalex_prefix_expr(
                        pl.col("_topic").struct.field("subfield").struct.field("id")
                    ).alias(Cols.SUBFIELD_ID)
                )
        if "field" in topic_fields:
            f_dtype = _struct_field_dtype(topic_inner, "field")  # type: ignore[arg-type]
            if f_dtype is not None and "id" in _struct_field_names(f_dtype):
                out_exprs.append(
                    strip_openalex_prefix_expr(
                        pl.col("_topic").struct.field("field").struct.field("id")
                    ).alias("openalex_field_id")
                )
        if "domain" in topic_fields:
            d_dtype = _struct_field_dtype(topic_inner, "domain")  # type: ignore[arg-type]
            if d_dtype is not None and "id" in _struct_field_names(d_dtype):
                out_exprs.append(
                    strip_openalex_prefix_expr(
                        pl.col("_topic").struct.field("domain").struct.field("id")
                    ).alias(Cols.DOMAIN_ID)
                )

        return lf.select(out_exprs).filter(pl.col(Cols.FIELD_ID).is_not_null())

    def _project_works_paper_sources(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        cols = set(schema.names())
        has_primary = (
            "primary_location" in cols
            and _struct_field_dtype(schema["primary_location"], "source") is not None
        )

        if "locations" in cols:
            loc_inner = _list_inner_dtype(schema["locations"])
            loc_fields = _struct_field_names(loc_inner) if loc_inner is not None else set()
            sel: list[pl.Expr] = [
                strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
                pl.col("locations").alias("_loc"),
            ]
            if has_primary:
                sel.append(
                    strip_openalex_prefix_expr(
                        pl.col("primary_location").struct.field("source").struct.field("id")
                    ).alias("_primary_source_id")
                )
            lf = (
                works.select(sel)
                .pipe(explode_lazy, "_loc", empty_as_null=False, keep_nulls=False)
                .filter(pl.col("_loc").is_not_null())
            )
            src_id_expr = strip_openalex_prefix_expr(
                pl.col("_loc").struct.field("source").struct.field("id")
            )
            out: list[pl.Expr] = [
                pl.col(Cols.PAPER_ID),
                src_id_expr.alias(Cols.SOURCE_ID),
            ]
            if has_primary:
                out.append(
                    (src_id_expr == pl.col("_primary_source_id"))
                    .fill_null(False)
                    .alias(Cols.IS_PRIMARY)
                )
            if "is_oa" in loc_fields:
                out.append(
                    pl.col("_loc").struct.field("is_oa").cast(pl.Boolean).alias(Cols.IS_OPEN_ACCESS)
                )
            for extra in ("landing_page_url", "pdf_url", "license", "version"):
                if extra in loc_fields:
                    out.append(pl.col("_loc").struct.field(extra).alias(extra))
            return lf.select(out).filter(pl.col(Cols.SOURCE_ID).is_not_null())

        # Fallback to primary_location only
        ploc_fields = _struct_field_names(schema["primary_location"])
        out = [
            strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
            strip_openalex_prefix_expr(
                pl.col("primary_location").struct.field("source").struct.field("id")
            ).alias(Cols.SOURCE_ID),
            pl.lit(True).alias(Cols.IS_PRIMARY),
        ]
        if "is_oa" in ploc_fields:
            out.append(
                pl.col("primary_location")
                .struct.field("is_oa")
                .cast(pl.Boolean)
                .alias(Cols.IS_OPEN_ACCESS)
            )
        return works.select(out).filter(pl.col(Cols.SOURCE_ID).is_not_null())

    def _project_works_details(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        bib_fields = _struct_field_names(schema["biblio"])
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID)]
        for col_name in (Cols.VOLUME, Cols.ISSUE, Cols.FIRST_PAGE, Cols.LAST_PAGE):
            if col_name in bib_fields:
                exprs.append(pl.col("biblio").struct.field(col_name).cast(pl.String).alias(col_name))
        return works.select(exprs)

    def _project_works_abstracts(self, works: pl.LazyFrame) -> pl.LazyFrame:
        cols = set(works.collect_schema().names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID)]
        if "title" in cols:
            exprs.append(pl.col("title").alias(Cols.TITLE))
        elif "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.TITLE))
        if "abstract" in cols:
            exprs.append(pl.col("abstract").cast(pl.String).alias(Cols.ABSTRACT))
        elif "abstract_inverted_index" in cols:
            exprs.append(
                reconstruct_abstract_expr("abstract_inverted_index").alias(Cols.ABSTRACT)
            )
        if "language" in cols:
            exprs.append(pl.col("language").cast(pl.String).alias(Cols.LANGUAGE))
        return works.select(exprs)

    def _project_works_external_ids(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID)]
        if "doi" in cols:
            exprs.append(normalize_doi_expr("doi").alias(Cols.DOI))
        if "ids" in cols:
            ids_dtype = schema["ids"]
            map_cls = getattr(pl, "Map", None)
            if map_cls is not None and isinstance(ids_dtype, map_cls):
                # Native 2026 OpenAlex Parquet encodes `ids` as Arrow `map<string, string>`.
                exprs.append(
                    strip_pmid_prefix_expr(pl.col("ids").map.get("pmid")).alias(Cols.PMID)
                )
                exprs.append(pl.col("ids").map.get("pmcid").cast(pl.String).alias(Cols.PMCID))
                exprs.append(pl.col("ids").map.get("mag").cast(pl.String).alias("mag_id"))
            elif isinstance(ids_dtype, pl.Struct):
                id_fields = _struct_field_names(ids_dtype)
                if "pmid" in id_fields:
                    exprs.append(
                        strip_pmid_prefix_expr(pl.col("ids").struct.field("pmid")).alias(Cols.PMID)
                    )
                if "pmcid" in id_fields:
                    exprs.append(
                        pl.col("ids").struct.field("pmcid").cast(pl.String).alias(Cols.PMCID)
                    )
                if "mag" in id_fields:
                    exprs.append(pl.col("ids").struct.field("mag").cast(pl.String).alias("mag_id"))
            elif isinstance(ids_dtype, pl.List) and isinstance(ids_dtype.inner, pl.Struct):
                # Fallback for older Polars decoding Arrow Map as List[Struct{key, value}].
                for key, alias, is_pmid in (
                    ("pmid", Cols.PMID, True),
                    ("pmcid", Cols.PMCID, False),
                    ("mag", "mag_id", False),
                ):
                    extracted = (
                        pl.col("ids")
                        .list.eval(
                            pl.when(pl.element().struct.field("key") == key)
                            .then(pl.element().struct.field("value"))
                            .otherwise(None)
                        )
                        .list.drop_nulls()
                        .list.first()
                    )
                    exprs.append(
                        (strip_pmid_prefix_expr(extracted) if is_pmid else extracted.cast(pl.String)).alias(
                            alias
                        )
                    )
        return works.select(exprs)

    def _project_works_grants(self, works: pl.LazyFrame) -> pl.LazyFrame:
        schema = works.collect_schema()
        cols = set(schema.names())
        if "awards" in cols:
            award_inner = _list_inner_dtype(schema["awards"])
            afields = _struct_field_names(award_inner) if award_inner is not None else set()
            lf = (
                works.select(
                    strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
                    pl.col("awards").alias("_award"),
                )
                .pipe(explode_lazy, "_award", empty_as_null=False, keep_nulls=False)
                .filter(pl.col("_award").is_not_null())
            )
            out: list[pl.Expr] = [pl.col(Cols.PAPER_ID)]
            if "funder_id" in afields:
                out.append(
                    strip_openalex_prefix_expr(pl.col("_award").struct.field("funder_id")).alias(
                        Cols.FUNDER_ID
                    )
                )
            if "funder_award_id" in afields:
                out.append(pl.col("_award").struct.field("funder_award_id").alias(Cols.GRANT_ID))
            elif "id" in afields:
                out.append(
                    strip_openalex_prefix_expr(pl.col("_award").struct.field("id")).alias(
                        Cols.GRANT_ID
                    )
                )
            if "funder_display_name" in afields:
                out.append(
                    pl.col("_award").struct.field("funder_display_name").alias(Cols.FUNDER_NAME)
                )
            return lf.select(out)

        # Fallback legacy `grants` list
        grant_inner = _list_inner_dtype(schema["grants"])
        gfields = _struct_field_names(grant_inner) if grant_inner is not None else set()
        lf = (
            works.select(
                strip_openalex_prefix_expr("id").alias(Cols.PAPER_ID),
                pl.col("grants").alias("_grant"),
            )
            .pipe(explode_lazy, "_grant", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_grant").is_not_null())
        )
        out = [pl.col(Cols.PAPER_ID)]
        if "funder" in gfields:
            out.append(
                strip_openalex_prefix_expr(pl.col("_grant").struct.field("funder")).alias(
                    Cols.FUNDER_ID
                )
            )
        if "award_id" in gfields:
            out.append(pl.col("_grant").struct.field("award_id").alias(Cols.GRANT_ID))
        return lf.select(out)

    def _project_authors(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.AUTHOR_ID)]
        if "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.AUTHOR_NAME))
        if "orcid" in cols:
            exprs.append(strip_orcid_prefix_expr("orcid").alias(Cols.ORCID))
        if "works_count" in cols:
            exprs.append(pl.col("works_count").cast(pl.Int32, strict=False).alias(Cols.PRODUCTIVITY))
        if "cited_by_count" in cols:
            exprs.append(pl.col("cited_by_count").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT))
        if "summary_stats" in cols and "h_index" in _struct_field_names(schema["summary_stats"]):
            exprs.append(
                pl.col("summary_stats")
                .struct.field("h_index")
                .cast(pl.Int32, strict=False)
                .alias(Cols.H_INDEX)
            )
        if "last_known_institutions" in cols:
            lki_inner = _list_inner_dtype(schema["last_known_institutions"])
            if lki_inner is not None and "id" in _struct_field_names(lki_inner):
                exprs.append(
                    strip_openalex_prefix_expr(
                        pl.col("last_known_institutions").list.first().struct.field("id")
                    ).alias("last_known_institution_id")
                )
        elif "last_known_institution" in cols and "id" in _struct_field_names(
            schema["last_known_institution"]
        ):
            exprs.append(
                strip_openalex_prefix_expr(
                    pl.col("last_known_institution").struct.field("id")
                ).alias("last_known_institution_id")
            )
        return lf.select(exprs)

    def _project_sources(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.SOURCE_ID)]
        if "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.SOURCE_NAME))
        if "type" in cols:
            exprs.append(pl.col("type").alias(Cols.SOURCE_TYPE))
        if "issn_l" in cols:
            exprs.append(pl.col("issn_l").cast(pl.String).alias(Cols.ISSN_L))
        if "issn" in cols:
            if isinstance(schema["issn"], pl.List):
                exprs.append(pl.col("issn").list.join(";").alias(Cols.ISSN))
            else:
                exprs.append(pl.col("issn").cast(pl.String).alias(Cols.ISSN))
        if "host_organization_name" in cols:
            exprs.append(pl.col("host_organization_name").alias(Cols.PUBLISHER))
        if "country_code" in cols:
            exprs.append(pl.col("country_code").alias(Cols.COUNTRY_CODE))
        if "is_oa" in cols:
            exprs.append(pl.col("is_oa").cast(pl.Boolean).alias(Cols.IS_OPEN_ACCESS))
        if "homepage_url" in cols:
            exprs.append(pl.col("homepage_url").alias("homepage_url"))
        return lf.select(exprs)

    def _project_institutions(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.AFFILIATION_ID)]
        if "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.AFFILIATION_NAME))
        if "type" in cols:
            exprs.append(pl.col("type").alias(Cols.AFFILIATION_TYPE))
        if "ror" in cols:
            exprs.append(strip_ror_prefix_expr("ror").alias(Cols.ROR))
        if "country_code" in cols:
            exprs.append(pl.col("country_code").alias(Cols.COUNTRY_CODE))
        if "homepage_url" in cols:
            exprs.append(pl.col("homepage_url").alias("homepage_url"))
        if "works_count" in cols:
            exprs.append(pl.col("works_count").cast(pl.Int32, strict=False).alias(Cols.PRODUCTIVITY))
        if "cited_by_count" in cols:
            exprs.append(pl.col("cited_by_count").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT))
        if "geo" in cols and isinstance(schema["geo"], pl.Struct):
            geo_fields = _struct_field_names(schema["geo"])
            if "latitude" in geo_fields:
                exprs.append(
                    pl.col("geo").struct.field("latitude").cast(pl.Float64, strict=False).alias("latitude")
                )
            if "longitude" in geo_fields:
                exprs.append(
                    pl.col("geo").struct.field("longitude").cast(pl.Float64, strict=False).alias("longitude")
                )
        return lf.select(exprs)

    def _project_institution_associations(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        assoc_inner = _list_inner_dtype(schema["associated_institutions"])
        assoc_fields = _struct_field_names(assoc_inner) if assoc_inner is not None else set()
        out = (
            lf.select(
                strip_openalex_prefix_expr("id").alias(Cols.AFFILIATION_ID),
                pl.col("associated_institutions").alias("_assoc"),
            )
            .pipe(explode_lazy, "_assoc", empty_as_null=False, keep_nulls=False)
            .filter(pl.col("_assoc").is_not_null())
        )
        exprs: list[pl.Expr] = [
            pl.col(Cols.AFFILIATION_ID),
            strip_openalex_prefix_expr(pl.col("_assoc").struct.field("id")).alias(
                Cols.ASSOCIATED_AFFILIATION_ID
            ),
        ]
        if "relationship" in assoc_fields:
            exprs.append(pl.col("_assoc").struct.field("relationship").alias(Cols.RELATIONSHIP))
        return out.select(exprs).filter(pl.col(Cols.ASSOCIATED_AFFILIATION_ID).is_not_null())

    def _project_topic_level(self, entity: str, level: int) -> pl.LazyFrame | None:
        if not self._entity_files(entity):
            return None
        lf = self._scan_entity(entity)
        schema = lf.collect_schema()
        cols = set(schema.names())

        fid = strip_openalex_prefix_expr("id")
        exprs: list[pl.Expr] = [
            fid.alias(Cols.FIELD_ID),
            pl.col("display_name").cast(pl.String).alias(Cols.FIELD_NAME),
            pl.lit(level, dtype=pl.Int8).alias(Cols.FIELD_LEVEL),
        ]

        if level == 0:  # domains
            exprs.extend(
                [
                    pl.lit(None, dtype=pl.String).alias(Cols.PARENT_FIELD_ID),
                    fid.alias(Cols.DOMAIN_ID),
                    pl.col("display_name").cast(pl.String).alias(Cols.DOMAIN_NAME),
                ]
            )
        elif level == 1:  # fields (parent = domain)
            if "domain" in cols and "id" in _struct_field_names(schema["domain"]):
                dom_id = strip_openalex_prefix_expr(pl.col("domain").struct.field("id"))
                exprs.append(dom_id.alias(Cols.PARENT_FIELD_ID))
                exprs.append(dom_id.alias(Cols.DOMAIN_ID))
                if "display_name" in _struct_field_names(schema["domain"]):
                    exprs.append(
                        pl.col("domain").struct.field("display_name").alias(Cols.DOMAIN_NAME)
                    )
        elif level == 2:  # subfields (parent = field)
            if "field" in cols and "id" in _struct_field_names(schema["field"]):
                exprs.append(
                    strip_openalex_prefix_expr(pl.col("field").struct.field("id")).alias(
                        Cols.PARENT_FIELD_ID
                    )
                )
            if "domain" in cols and "id" in _struct_field_names(schema["domain"]):
                exprs.append(
                    strip_openalex_prefix_expr(pl.col("domain").struct.field("id")).alias(
                        Cols.DOMAIN_ID
                    )
                )
                if "display_name" in _struct_field_names(schema["domain"]):
                    exprs.append(
                        pl.col("domain").struct.field("display_name").alias(Cols.DOMAIN_NAME)
                    )
            exprs.append(fid.alias(Cols.SUBFIELD_ID))
            exprs.append(pl.col("display_name").cast(pl.String).alias(Cols.SUBFIELD_NAME))
        else:  # level == 3: topics (parent = subfield)
            if "subfield" in cols and "id" in _struct_field_names(schema["subfield"]):
                sf_id = strip_openalex_prefix_expr(pl.col("subfield").struct.field("id"))
                exprs.append(sf_id.alias(Cols.PARENT_FIELD_ID))
                exprs.append(sf_id.alias(Cols.SUBFIELD_ID))
                if "display_name" in _struct_field_names(schema["subfield"]):
                    exprs.append(
                        pl.col("subfield").struct.field("display_name").alias(Cols.SUBFIELD_NAME)
                    )
            if "domain" in cols and "id" in _struct_field_names(schema["domain"]):
                exprs.append(
                    strip_openalex_prefix_expr(pl.col("domain").struct.field("id")).alias(
                        Cols.DOMAIN_ID
                    )
                )
                if "display_name" in _struct_field_names(schema["domain"]):
                    exprs.append(
                        pl.col("domain").struct.field("display_name").alias(Cols.DOMAIN_NAME)
                    )
            exprs.append(fid.alias(Cols.TOPIC_ID))
            exprs.append(pl.col("display_name").cast(pl.String).alias(Cols.TOPIC_NAME))

        if "works_count" in cols:
            exprs.append(pl.col("works_count").cast(pl.Int64, strict=False).alias("works_count"))
        if "cited_by_count" in cols:
            exprs.append(
                pl.col("cited_by_count").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT)
            )
        return lf.select(exprs)

    def _project_fields_taxonomy(self) -> pl.LazyFrame:
        frames: list[pl.LazyFrame] = []
        for entity, level in (
            ("domains", 0),
            ("fields", 1),
            ("subfields", 2),
            ("topics", 3),
        ):
            frame = self._project_topic_level(entity, level)
            if frame is not None:
                frames.append(frame)
        if not frames:
            raise FileNotFoundError(
                f"No OpenAlex topic taxonomy entities (domains/fields/subfields/topics) found "
                f"under '{self._parquet_root}'"
            )
        if len(frames) == 1:
            return frames[0]
        return pl.concat(frames, how="diagonal_relaxed")

    def _project_funders(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())
        exprs: list[pl.Expr] = [strip_openalex_prefix_expr("id").alias(Cols.FUNDER_ID)]
        if "display_name" in cols:
            exprs.append(pl.col("display_name").alias(Cols.FUNDER_NAME))
        if "country_code" in cols:
            exprs.append(pl.col("country_code").alias(Cols.COUNTRY_CODE))
        if "ids" in cols and isinstance(schema["ids"], pl.Struct) and "ror" in _struct_field_names(
            schema["ids"]
        ):
            exprs.append(
                strip_ror_prefix_expr(pl.col("ids").struct.field("ror")).alias(Cols.ROR)
            )
        if "homepage_url" in cols:
            exprs.append(pl.col("homepage_url").alias("homepage_url"))
        if "works_count" in cols:
            exprs.append(pl.col("works_count").cast(pl.Int64, strict=False).alias("works_count"))
        if "cited_by_count" in cols:
            exprs.append(
                pl.col("cited_by_count").cast(pl.Int64, strict=False).alias(Cols.CITED_BY_COUNT)
            )
        if "awards_count" in cols:
            exprs.append(pl.col("awards_count").cast(pl.Int64, strict=False).alias("awards_count"))
        elif "grants_count" in cols:
            exprs.append(pl.col("grants_count").cast(pl.Int64, strict=False).alias("awards_count"))
        return lf.select(exprs)

    def _scan_table(self, name: str) -> pl.LazyFrame:
        if self._mode == "normalized":
            files = self._find_normalized_files(name)
            if not files:
                raise FileNotFoundError(
                    f"Normalized OpenAlex table '{name}' not found under '{self.path}'"
                )
            return scan_parquet_source(files)

        # Native OpenAlex 2026 Parquet mode
        if not self.canonical:
            raw_entity_map = {
                str(TableName.PAPERS): "works",
                str(TableName.AUTHORS): "authors",
                str(TableName.SOURCES): "sources",
                str(TableName.AFFILIATIONS): "institutions",
                str(TableName.FIELDS): "topics",
                str(TableName.FUNDERS): "funders",
            }
            if name in raw_entity_map:
                return self._scan_entity(raw_entity_map[name])

        if name == str(TableName.PAPERS):
            return self._project_works_papers(self._scan_entity("works"))
        if name == str(TableName.PAPER_REFS):
            return self._project_works_refs(self._scan_entity("works"))
        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            return self._project_works_paa(self._scan_entity("works"))
        if name == str(TableName.PAPER_FIELDS):
            return self._project_works_paper_fields(self._scan_entity("works"))
        if name == str(TableName.PAPER_SOURCES):
            return self._project_works_paper_sources(self._scan_entity("works"))
        if name == str(TableName.PAPER_DETAILS):
            return self._project_works_details(self._scan_entity("works"))
        if name == str(TableName.PAPER_ABSTRACTS):
            return self._project_works_abstracts(self._scan_entity("works"))
        if name == str(TableName.PAPER_EXTERNAL_IDS):
            return self._project_works_external_ids(self._scan_entity("works"))
        if name == "paper_grants":
            return self._project_works_grants(self._scan_entity("works"))
        if name == str(TableName.AUTHORS):
            return self._project_authors(self._scan_entity("authors"))
        if name == str(TableName.SOURCES):
            return self._project_sources(self._scan_entity("sources"))
        if name == str(TableName.AFFILIATIONS):
            return self._project_institutions(self._scan_entity("institutions"))
        if name == str(TableName.AFFILIATION_ASSOCIATIONS):
            return self._project_institution_associations(self._scan_entity("institutions"))
        if name == str(TableName.FIELDS):
            return self._project_fields_taxonomy()
        if name == str(TableName.FUNDERS):
            return self._project_funders(self._scan_entity("funders"))

        raise FileNotFoundError(
            f"OpenAlex table '{name}' is not available under '{self._parquet_root}'"
        )

    @property
    def paper_grants(self) -> pl.LazyFrame:
        """Paper-to-funder/award grants table (`works.awards` or legacy `works.grants`)."""
        return self.table("paper_grants")

    @classmethod
    def ingest_jsonl(
        cls,
        source_dir: PathLikeStr,
        output_dir: PathLikeStr,
        *,
        entities: Sequence[str] | None = None,
        include_text: bool = True,
        batch_size: int = 65_536,
        zstd_level: int = 3,
    ) -> dict[str, Any]:
        """Convert an OpenAlex JSONL.gz snapshot into normalized ZSTD Parquet tables.

        Dispatches to the streaming Rust parser in ``scisci._core`` (Wave 2B) when
        installed. For zero-ETL workflows on modern snapshots, prefer pointing
        :class:`OpenAlex` directly at a 2026 native Parquet snapshot.
        """
        core = get_rust_core()
        rust_fn = getattr(core, "parse_openalex_jsonl", None) if core is not None else None
        if rust_fn is not None:
            return dict(
                rust_fn(
                    str(source_dir),
                    str(output_dir),
                    list(entities) if entities is not None else None,
                    include_text=include_text,
                    batch_size=batch_size,
                    zstd_level=zstd_level,
                )
            )
        raise NotImplementedError(
            "OpenAlex.ingest_jsonl requires the Rust streaming parser binding "
            "`scisci._core.parse_openalex_jsonl` (Wave 2B). Point OpenAlex directly at "
            "a 2026 native Parquet snapshot (`data/parquet/`) or normalized Parquet directory."
        )


__all__ = ["OpenAlex"]
