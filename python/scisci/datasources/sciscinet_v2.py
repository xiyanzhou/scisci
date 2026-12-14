"""Zero-ETL lazy Parquet adapter for SciSciNet-v2 (`gs://sciscinet-neo/v2/`).

Implements exact live-verified SciSciNet-v2 Parquet filenames, schema quirks
(e.g., ``institutionid`` vs ``institution_id``, ``P(gf)`` vs ``P_gf``, unprefixed
``funders.parquet``, ``normalized_citations_level{0,1}.parquet``, and
``hit_papers_level{0,1}.parquet``), precomputed metrics, and all external linkage
and metadata tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Literal

import polars as pl

from scisci.datasources.base import (
    BibDatabase,
    PathLikeStr,
    RefFilterMode,
    parse_date_expr,
    scan_parquet_source,
)
from scisci.filters import Filter
from scisci.io.text import (
    normalize_doi_expr,
    reconstruct_abstract_expr,
    strip_openalex_prefix_expr,
    strip_orcid_prefix_expr,
    strip_ror_prefix_expr,
)
from scisci.schema import Cols, ColumnMapping, TableName

# Exact live-verified SciSciNet-v2 file candidates (with sharded-dir / variant fallbacks).
_TABLE_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    str(TableName.PAPERS): (
        "sciscinet_papers.parquet",
        "sciscinet_papers",
        "papers_raw.parquet",
    ),
    str(TableName.PAPER_REFS): (
        "sciscinet_paperrefs.parquet",
        "sciscinet_paperrefs",
    ),
    str(TableName.PAPER_AUTHOR_AFFILIATION): (
        "sciscinet_paper_author_affiliation.parquet",
        "sciscinet_paper_author_affiliation",
    ),
    str(TableName.AUTHORS): (
        "sciscinet_authors.parquet",
        "sciscinet_authors_bq.parquet",
        "sciscinet_authors",
        "sciscinet_authors_bq",
    ),
    "author_details": (
        "sciscinet_author_details.parquet",
        "sciscinet_author_details",
    ),
    "authors_paperid": (
        "sciscinet_authors_paperid.parquet",
        "sciscinet_authors_paperid",
    ),
    str(TableName.AFFILIATIONS): (
        "sciscinet_affiliations.parquet",
        "sciscinet_affiliations",
    ),
    str(TableName.AFFILIATION_ASSOCIATIONS): (
        "sciscinet_affl_assoc_affl.parquet",
        "sciscinet_affl_assoc_affl",
    ),
    str(TableName.FIELDS): (
        "sciscinet_fields.parquet",
        "sciscinet_fields",
    ),
    str(TableName.PAPER_FIELDS): (
        "sciscinet_paperfields.parquet",
        "sciscinet_paperfields",
    ),
    str(TableName.SOURCES): (
        "sciscinet_sources.parquet",
        "sciscinet_sources",
    ),
    str(TableName.PAPER_SOURCES): (
        "sciscinet_papersources.parquet",
        "sciscinet_papersources",
    ),
    str(TableName.FUNDERS): (
        "funders.parquet",
        "sciscinet_funders.parquet",
        "funders",
        "sciscinet_funders",
    ),
    str(TableName.PAPER_DETAILS): (
        "sciscinet_paperdetails.parquet",
        "sciscinet_paperdetails",
    ),
    str(TableName.PAPER_ABSTRACTS): (
        "sciscinet_papertitleabstract.parquet",
        "sciscinet_papertitleabstract",
        "sciscinet_paperdetails.parquet",
    ),
    str(TableName.PAPER_EXTERNAL_IDS): (
        "sciscinet_papers_pmid_pmcid.parquet",
        "sciscinet_papers_pmid_pmcid",
    ),
    "normalized_citations_level0": (
        "normalized_citations_level0.parquet",
        "sciscinet_normalized_citations_level0.parquet",
        "normalized_citations_level0",
    ),
    "normalized_citations_level1": (
        "normalized_citations_level1.parquet",
        "sciscinet_normalized_citations_level1.parquet",
        "normalized_citations_level1",
    ),
    "hit_papers_level0": (
        "hit_papers_level0.parquet",
        "sciscinet_hit_papers_level0.parquet",
        "hit_papers_level0",
    ),
    "hit_papers_level1": (
        "hit_papers_level1.parquet",
        "sciscinet_hit_papers_level1.parquet",
        "hit_papers_level1",
    ),
    str(TableName.LINK_NIH): (
        "sciscinet_link_nih.parquet",
        "sciscinet_link_nih",
    ),
    str(TableName.NIH_METADATA): (
        "sciscinet_nih_metadata.parquet",
        "sciscinet_nih_metadata",
    ),
    str(TableName.LINK_NSF): (
        "sciscinet_link_nsf.parquet",
        "sciscinet_link_nsf",
    ),
    str(TableName.NSF_METADATA): (
        "sciscinet_nsf_metadata.parquet",
        "sciscinet_nsf_metadata",
    ),
    str(TableName.LINK_PATENTS): (
        "sciscinet_link_patents.parquet",
        "sciscinet_link_patents",
    ),
    str(TableName.LINK_CLINICALTRIALS): (
        "sciscinet_link_clinicaltrials.parquet",
        "sciscinet_link_clinicaltrials",
    ),
    str(TableName.CLINICALTRIALS_METADATA): (
        "sciscinet_clinicaltrials_metadata.parquet",
        "sciscinet_clinicaltrials_metadata",
    ),
    str(TableName.LINK_NEWSFEED): (
        "sciscinet_link_newsfeed.parquet",
        "sciscinet_link_newsfeed",
    ),
    str(TableName.NEWSFEED_METADATA): (
        "sciscinet_newsfeed_metadata.parquet",
        "sciscinet_newsfeed_metadata",
    ),
    str(TableName.LINK_TWITTER): (
        "sciscinet_link_twitter.parquet",
        "sciscinet_link_twitter",
    ),
    str(TableName.TWITTER_METADATA): (
        "sciscinet_twitter_metadata.parquet",
        "sciscinet_twitter_metadata",
    ),
    str(TableName.LINK_NOBELLAUREATES): (
        "sciscinet_link_nobellaureates.parquet",
        "sciscinet_link_nobellaureates",
    ),
}

_RAW_COLUMN_MAPPINGS: dict[str, ColumnMapping] = {
    str(TableName.PAPERS): ColumnMapping(
        rename={
            "paperid": Cols.PAPER_ID,
            "date": Cols.PUBLICATION_DATE,
            "doctype": Cols.DOC_TYPE,
            "C3": Cols.C3,
            "C5": Cols.C5,
            "C10": Cols.C10,
            "Atyp_Median_Z": Cols.ATYPICALITY_MEDIAN,
            "Atyp_10pct_Z": Cols.ATYPICALITY_10PCT,
            "WSB_mu": Cols.WSB_MU,
            "WSB_sigma": Cols.WSB_SIGMA,
            "WSB_Cinf": Cols.WSB_CINF,
            "SB_B": Cols.SB_B,
            "SB_T": Cols.SB_T,
        }
    ),
    str(TableName.PAPER_REFS): ColumnMapping(
        rename={
            "citing_paperid": Cols.CITING_PAPER_ID,
            "cited_paperid": Cols.CITED_PAPER_ID,
            "year": Cols.CITING_YEAR,
            "ref_year": Cols.CITED_YEAR,
        }
    ),
    str(TableName.PAPER_AUTHOR_AFFILIATION): ColumnMapping(
        rename={
            "paperid": Cols.PAPER_ID,
            "authorid": Cols.AUTHOR_ID,
            "institutionid": Cols.AFFILIATION_ID,
        }
    ),
    str(TableName.AUTHORS): ColumnMapping(
        rename={
            "authorid": Cols.AUTHOR_ID,
            "display_name": Cols.AUTHOR_NAME,
            "avg_c10": Cols.AVERAGE_C10,
            "avg_logc10": Cols.AVERAGE_LOGC10,
        }
    ),
    str(TableName.AFFILIATIONS): ColumnMapping(
        rename={
            "institution_id": Cols.AFFILIATION_ID,
            "display_name": Cols.AFFILIATION_NAME,
            "type": Cols.AFFILIATION_TYPE,
        }
    ),
    str(TableName.FIELDS): ColumnMapping(
        rename={
            "fieldid": Cols.FIELD_ID,
            "display_name": Cols.FIELD_NAME,
            "level": Cols.FIELD_LEVEL,
        }
    ),
    str(TableName.PAPER_FIELDS): ColumnMapping(
        rename={
            "paperid": Cols.PAPER_ID,
            "fieldid": Cols.FIELD_ID,
            "score_openalex": Cols.FIELD_SCORE,
        }
    ),
    str(TableName.SOURCES): ColumnMapping(
        rename={
            "sourceid": Cols.SOURCE_ID,
            "display_name": Cols.SOURCE_NAME,
            "is_oa": Cols.IS_OPEN_ACCESS,
        }
    ),
    str(TableName.PAPER_SOURCES): ColumnMapping(
        rename={
            "paperid": Cols.PAPER_ID,
            "sourceid": Cols.SOURCE_ID,
            "is_oa": Cols.IS_OPEN_ACCESS,
        }
    ),
    str(TableName.PAPER_DETAILS): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "doctype": Cols.DOC_TYPE}
    ),
    str(TableName.PAPER_ABSTRACTS): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
    str(TableName.PAPER_EXTERNAL_IDS): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
    "normalized_citations_level0": ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "fieldid": Cols.FIELD_ID, "level": Cols.FIELD_LEVEL}
    ),
    "normalized_citations_level1": ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "fieldid": Cols.FIELD_ID, "level": Cols.FIELD_LEVEL}
    ),
    "hit_papers_level0": ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "fieldid": Cols.FIELD_ID}
    ),
    "hit_papers_level1": ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "fieldid": Cols.FIELD_ID}
    ),
    "authors_paperid": ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "authorid": Cols.AUTHOR_ID}
    ),
    str(TableName.LINK_NIH): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "award_id": Cols.GRANT_ID}
    ),
    str(TableName.NIH_METADATA): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "award_id": Cols.GRANT_ID}
    ),
    str(TableName.LINK_NSF): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "award_id": Cols.GRANT_ID}
    ),
    str(TableName.NSF_METADATA): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "award_id": Cols.GRANT_ID}
    ),
    str(TableName.LINK_PATENTS): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "patent": Cols.PATENT_ID}
    ),
    str(TableName.LINK_CLINICALTRIALS): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
    str(TableName.CLINICALTRIALS_METADATA): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
    str(TableName.LINK_NEWSFEED): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "newsfeed_id": Cols.NEWS_ID}
    ),
    str(TableName.NEWSFEED_METADATA): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID, "newsfeed_id": Cols.NEWS_ID}
    ),
    str(TableName.LINK_TWITTER): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
    str(TableName.LINK_NOBELLAUREATES): ColumnMapping(
        rename={"paperid": Cols.PAPER_ID}
    ),
}

_PRECOMPUTED_CANONICAL_COLS: tuple[str, ...] = (
    Cols.PAPER_ID,
    Cols.YEAR,
    "citation_count",
    Cols.CITED_BY_COUNT,
    Cols.C3,
    Cols.C5,
    Cols.C10,
    Cols.DISRUPTION,
    Cols.ATYPICALITY_MEDIAN,
    Cols.ATYPICALITY_10PCT,
    "atypicality_pairs",
    Cols.WSB_MU,
    Cols.WSB_SIGMA,
    Cols.WSB_CINF,
    Cols.SB_B,
    Cols.SB_T,
    Cols.TEAM_SIZE,
    Cols.INSTITUTION_COUNT,
)

_PRECOMPUTED_RAW_COLS: tuple[str, ...] = (
    "paperid",
    "year",
    "citation_count",
    "cited_by_count",
    "C3",
    "C5",
    "C10",
    "disruption",
    "Atyp_Median_Z",
    "Atyp_10pct_Z",
    "Atyp_Pairs",
    "WSB_mu",
    "WSB_sigma",
    "WSB_Cinf",
    "SB_B",
    "SB_T",
    "team_size",
    "institution_count",
)


def _rename_present(lf: pl.LazyFrame, mapping: dict[str, str]) -> pl.LazyFrame:
    existing = set(lf.collect_schema().names())
    renames = {
        src: dst
        for src, dst in mapping.items()
        if src in existing and src != dst and dst not in existing
    }
    return lf.rename(renames) if renames else lf


class SciSciNetV2(BibDatabase):
    """Zero-ETL Polars `LazyFrame` adapter for SciSciNet-v2 Parquet repositories.

    Parameters
    ----------
    path:
        Directory containing SciSciNet-v2 ``*.parquet`` files (e.g., mirrored from
        ``gs://sciscinet-neo/v2/`` or Hugging Face).
    filters:
        Optional global :class:`scisci.filters.Filter` pushed down onto ``papers``
        and lazily semi-joined onto relational and linkage tables.
    canonical:
        When ``True`` (default), projects tables into canonical `scisci.schema`
        column names and types (stripping ``https://doi.org/``, normalizing
        ``P(gf)``/``P_gf`` to ``p_gf``, unifying ``institutionid``/``institution_id``
        to ``affiliation_id``). When ``False``, exposes raw native column names.
    ref_filter_mode:
        How global ``filters`` restrict ``paper_refs`` (``"both"``, ``"citing"``,
        ``"cited"``, or ``"either"``).
    embeddings_dir:
        Optional directory pointer for SciSciNet-v2 JSONL embedding chunks
        (auto-detected at ``<path>/embeddings`` if present).
    prefer_bq_authors:
        If ``True`` and ``sciscinet_authors_bq.parquet`` exists, prefer it over
        ``sciscinet_authors.parquet`` when loading ``authors``.
    decode_abstracts:
        If ``True``, add a lazy decoded ``abstract`` column to ``paper_details``
        (``paper_abstracts`` always provides a lazy ``abstract`` column in canonical mode).
    """

    datasource_name: ClassVar[str] = "sciscinet_v2"

    def __init__(
        self,
        path: PathLikeStr,
        *,
        filters: Filter | None = None,
        canonical: bool = True,
        ref_filter_mode: RefFilterMode = "both",
        embeddings_dir: PathLikeStr | None = None,
        prefer_bq_authors: bool = False,
        decode_abstracts: bool = False,
    ) -> None:
        super().__init__(
            path=path,
            filters=filters,
            canonical=canonical,
            ref_filter_mode=ref_filter_mode,
        )
        assert self.path is not None
        if embeddings_dir is not None:
            self.embeddings_dir: Path | None = Path(embeddings_dir)
        else:
            default_emb = self.path / "embeddings"
            self.embeddings_dir = default_emb if default_emb.is_dir() else None
        self.prefer_bq_authors: bool = prefer_bq_authors
        self.decode_abstracts: bool = decode_abstracts

    def _candidates_for(self, name: str) -> Sequence[str]:
        if name == str(TableName.AUTHORS) and self.prefer_bq_authors:
            return (
                "sciscinet_authors_bq.parquet",
                "sciscinet_authors.parquet",
                "sciscinet_authors_bq",
                "sciscinet_authors",
            )
        if name == str(TableName.NORMALIZED_CITATIONS):
            return _TABLE_FILE_CANDIDATES["normalized_citations_level0"]
        if name == str(TableName.HIT_PAPERS):
            return _TABLE_FILE_CANDIDATES["hit_papers_level0"]
        return _TABLE_FILE_CANDIDATES.get(name, (f"{name}.parquet",))

    def _resolve_table_files(self, name: str) -> list[Path]:
        assert self.path is not None
        for candidate in self._candidates_for(name):
            target = self.path / candidate
            if target.is_file():
                return [target]
            if target.is_dir():
                shards = sorted(target.glob("*.parquet"))
                if shards:
                    return shards
        return []

    def _table_files(self, name: str) -> list[Path]:
        return self._resolve_table_files(name)

    def _table_column_mapping(self, name: str) -> ColumnMapping | None:
        if self.canonical:
            return None
        return _RAW_COLUMN_MAPPINGS.get(name)

    def _paper_scoped_tables(self) -> frozenset[str]:
        return super()._paper_scoped_tables() | frozenset(
            {
                "normalized_citations_level0",
                "normalized_citations_level1",
                "hit_papers_level0",
                "hit_papers_level1",
            }
        )

    def available_tables(self) -> list[str]:
        found: list[str] = []
        for name in _TABLE_FILE_CANDIDATES:
            if self._resolve_table_files(name):
                found.append(name)
        return sorted(found)

    def embedding_files(self) -> list[Path]:
        """Return sorted embedding chunk files under :attr:`embeddings_dir`, if present."""
        if self.embeddings_dir is None or not self.embeddings_dir.is_dir():
            return []
        return sorted(
            p
            for p in self.embeddings_dir.iterdir()
            if p.is_file() and p.name.endswith((".jsonl", ".jsonl.gz", ".parquet"))
        )

    # ------------------------------------------------------------------
    # Canonical projection logic per table
    # ------------------------------------------------------------------

    def _project_canonical(self, name: str, lf: pl.LazyFrame) -> pl.LazyFrame:
        schema = lf.collect_schema()
        cols = set(schema.names())

        if name == str(TableName.PAPERS):
            # Support both sciscinet_papers.parquet and raw mirror papers_raw.parquet.
            had_raw_url_id = "id" in cols and "paperid" not in cols
            lf = _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "id": Cols.PAPER_ID,
                    "publication_year": Cols.YEAR,
                    "date": Cols.PUBLICATION_DATE,
                    "publication_date": Cols.PUBLICATION_DATE,
                    "doctype": Cols.DOC_TYPE,
                    "type": Cols.DOC_TYPE,
                    "C3": Cols.C3,
                    "C5": Cols.C5,
                    "C10": Cols.C10,
                    "Atyp_Median_Z": Cols.ATYPICALITY_MEDIAN,
                    "Atyp_10pct_Z": Cols.ATYPICALITY_10PCT,
                    "Atyp_Pairs": "atypicality_pairs",
                    "WSB_mu": Cols.WSB_MU,
                    "WSB_sigma": Cols.WSB_SIGMA,
                    "WSB_Cinf": Cols.WSB_CINF,
                    "SB_B": Cols.SB_B,
                    "SB_T": Cols.SB_T,
                },
            )
            schema = lf.collect_schema()
            cols = set(schema.names())
            exprs: list[pl.Expr] = []
            # Only strip URL prefix for raw OpenAlex mirror (`id`); native `paperid` is already short.
            if had_raw_url_id and Cols.PAPER_ID in cols:
                exprs.append(strip_openalex_prefix_expr(Cols.PAPER_ID).alias(Cols.PAPER_ID))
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
            if Cols.CITED_BY_COUNT in cols:
                exprs.append(pl.col(Cols.CITED_BY_COUNT).cast(pl.Int64, strict=False))
            if Cols.REFERENCE_COUNT in cols:
                exprs.append(pl.col(Cols.REFERENCE_COUNT).cast(pl.Int64, strict=False))
            if Cols.TEAM_SIZE in cols:
                exprs.append(pl.col(Cols.TEAM_SIZE).cast(pl.Int32, strict=False))
            if Cols.INSTITUTION_COUNT in cols:
                exprs.append(pl.col(Cols.INSTITUTION_COUNT).cast(pl.Int32, strict=False))
            for col_i32 in (Cols.C3, Cols.C5, Cols.C10):
                if col_i32 in cols:
                    exprs.append(pl.col(col_i32).cast(pl.Int32, strict=False))
            if Cols.SB_T in cols:
                exprs.append(pl.col(Cols.SB_T).cast(pl.Int16, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.PAPER_REFS):
            lf = _rename_present(
                lf,
                {
                    "citing_paperid": Cols.CITING_PAPER_ID,
                    "cited_paperid": Cols.CITED_PAPER_ID,
                    "year": Cols.CITING_YEAR,
                    "ref_year": Cols.CITED_YEAR,
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.CITING_YEAR in cols:
                exprs.append(pl.col(Cols.CITING_YEAR).cast(pl.Int16, strict=False))
            if Cols.CITED_YEAR in cols:
                exprs.append(pl.col(Cols.CITED_YEAR).cast(pl.Int16, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.PAPER_AUTHOR_AFFILIATION):
            # Note live schema quirk: `institutionid` has NO underscore here!
            # Also rename string `author_position` ("first|middle|last") to
            # `author_position_label` so canonical `author_position: Int32` contract stays valid.
            renames = {
                "paperid": Cols.PAPER_ID,
                "authorid": Cols.AUTHOR_ID,
                "institutionid": Cols.AFFILIATION_ID,
                "institution_id": Cols.AFFILIATION_ID,
            }
            if "author_position" in cols and schema["author_position"] == pl.String:
                renames["author_position"] = "author_position_label"
            return _rename_present(lf, renames)

        if name == str(TableName.AUTHORS):
            # Handle both `sciscinet_authors.parquet` (`P(gf)`) and
            # `sciscinet_authors_bq.parquet` (`P_gf`).
            lf = _rename_present(
                lf,
                {
                    "authorid": Cols.AUTHOR_ID,
                    "display_name": Cols.AUTHOR_NAME,
                    "avg_c10": Cols.AVERAGE_C10,
                    "avg_logc10": Cols.AVERAGE_LOGC10,
                    "P(gf)": "p_gf",
                    "P_gf": "p_gf",
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.PRODUCTIVITY in cols:
                exprs.append(pl.col(Cols.PRODUCTIVITY).cast(pl.Int32, strict=False))
            if Cols.H_INDEX in cols:
                exprs.append(pl.col(Cols.H_INDEX).cast(pl.Int32, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name == "author_details":
            lf = _rename_present(
                lf,
                {
                    "authorid": Cols.AUTHOR_ID,
                    "display_name": Cols.AUTHOR_NAME,
                    "last_known_institution": "last_known_institution_id",
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.ORCID in cols:
                exprs.append(strip_orcid_prefix_expr(Cols.ORCID).alias(Cols.ORCID))
            if "last_known_institution_id" in cols:
                exprs.append(
                    strip_openalex_prefix_expr("last_known_institution_id").alias(
                        "last_known_institution_id"
                    )
                )
            return lf.with_columns(exprs) if exprs else lf

        if name == "authors_paperid":
            return _rename_present(
                lf,
                {
                    "authorid": Cols.AUTHOR_ID,
                    "display_name": Cols.AUTHOR_NAME,
                    "paperid": Cols.PAPER_ID,
                },
            )

        if name == str(TableName.AFFILIATIONS):
            # Note live schema quirk: `institution_id` HAS an underscore here!
            lf = _rename_present(
                lf,
                {
                    "institution_id": Cols.AFFILIATION_ID,
                    "institutionid": Cols.AFFILIATION_ID,
                    "display_name": Cols.AFFILIATION_NAME,
                    "type": Cols.AFFILIATION_TYPE,
                    "avg_c10": Cols.AVERAGE_C10,
                    "avg_logc10": Cols.AVERAGE_LOGC10,
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.ROR in cols:
                exprs.append(strip_ror_prefix_expr(Cols.ROR).alias(Cols.ROR))
            if Cols.PRODUCTIVITY in cols:
                exprs.append(pl.col(Cols.PRODUCTIVITY).cast(pl.Int32, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.AFFILIATION_ASSOCIATIONS):
            return _rename_present(
                lf,
                {
                    "institution_id": Cols.AFFILIATION_ID,
                    "associated_institution_id": Cols.ASSOCIATED_AFFILIATION_ID,
                },
            )

        if name == str(TableName.FIELDS):
            lf = _rename_present(
                lf,
                {
                    "fieldid": Cols.FIELD_ID,
                    "display_name": Cols.FIELD_NAME,
                    "level": Cols.FIELD_LEVEL,
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.FIELD_ID not in cols and "id" in cols:
                exprs.append(strip_openalex_prefix_expr("id").alias(Cols.FIELD_ID))
            if Cols.FIELD_LEVEL in cols:
                exprs.append(pl.col(Cols.FIELD_LEVEL).cast(pl.Int8, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.PAPER_FIELDS):
            return _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "fieldid": Cols.FIELD_ID,
                    "score_openalex": Cols.FIELD_SCORE,
                },
            )

        if name == str(TableName.SOURCES):
            return _rename_present(
                lf,
                {
                    "sourceid": Cols.SOURCE_ID,
                    "display_name": Cols.SOURCE_NAME,
                    "is_oa": Cols.IS_OPEN_ACCESS,
                },
            )

        if name == str(TableName.PAPER_SOURCES):
            return _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "sourceid": Cols.SOURCE_ID,
                    "is_oa": Cols.IS_OPEN_ACCESS,
                },
            )

        if name == str(TableName.FUNDERS):
            # Ignore deprecated `x_concepts` column if present.
            if "x_concepts" in cols:
                lf = lf.drop("x_concepts")
                schema = lf.collect_schema()
                cols = set(schema.names())
            exprs = []
            if "id" in cols and Cols.FUNDER_ID not in cols:
                exprs.append(strip_openalex_prefix_expr("id").alias(Cols.FUNDER_ID))
            if "ids" in cols and isinstance(schema["ids"], pl.Struct):
                id_fields = {f.name for f in schema["ids"].fields}
                if "ror" in id_fields and Cols.ROR not in cols:
                    exprs.append(
                        strip_ror_prefix_expr(pl.col("ids").struct.field("ror")).alias(Cols.ROR)
                    )
            if exprs:
                lf = lf.with_columns(exprs)
            lf = _rename_present(lf, {"display_name": Cols.FUNDER_NAME})
            if "id" in set(lf.collect_schema().names()) and Cols.FUNDER_ID in set(
                lf.collect_schema().names()
            ):
                lf = lf.drop("id")
            return lf

        if name == str(TableName.PAPER_DETAILS):
            lf = _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "date": Cols.PUBLICATION_DATE,
                    "doctype": Cols.DOC_TYPE,
                },
            )
            schema = lf.collect_schema()
            cols = set(schema.names())
            exprs = []
            if Cols.DOI in cols:
                exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            if Cols.PUBLICATION_DATE in cols:
                exprs.append(
                    parse_date_expr(Cols.PUBLICATION_DATE, schema[Cols.PUBLICATION_DATE]).alias(
                        Cols.PUBLICATION_DATE
                    )
                )
            if self.decode_abstracts and "abstract_inverted_index" in cols and Cols.ABSTRACT not in cols:
                exprs.append(
                    reconstruct_abstract_expr("abstract_inverted_index").alias(Cols.ABSTRACT)
                )
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.PAPER_ABSTRACTS):
            lf = _rename_present(lf, {"paperid": Cols.PAPER_ID})
            cols = set(lf.collect_schema().names())
            select_cols = [c for c in (Cols.PAPER_ID, Cols.TITLE, "abstract_inverted_index", Cols.LANGUAGE, Cols.ABSTRACT) if c in cols]
            lf = lf.select(select_cols)
            if "abstract_inverted_index" in cols and Cols.ABSTRACT not in cols:
                lf = lf.with_columns(
                    reconstruct_abstract_expr("abstract_inverted_index").alias(Cols.ABSTRACT)
                )
            return lf

        if name == str(TableName.PAPER_EXTERNAL_IDS):
            lf = _rename_present(lf, {"paperid": Cols.PAPER_ID})
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.DOI in cols:
                exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            if Cols.PMID in cols:
                exprs.append(pl.col(Cols.PMID).cast(pl.String))
            if Cols.PMCID in cols:
                exprs.append(pl.col(Cols.PMCID).cast(pl.String))
            return lf.with_columns(exprs) if exprs else lf

        if name in (
            "normalized_citations_level0",
            "normalized_citations_level1",
            str(TableName.NORMALIZED_CITATIONS),
        ):
            lf = _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "fieldid": Cols.FIELD_ID,
                    "level": Cols.FIELD_LEVEL,
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.YEAR in cols:
                exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
            if Cols.FIELD_LEVEL in cols:
                exprs.append(pl.col(Cols.FIELD_LEVEL).cast(pl.Int8, strict=False))
            return lf.with_columns(exprs) if exprs else lf

        if name in (
            "hit_papers_level0",
            "hit_papers_level1",
            str(TableName.HIT_PAPERS),
        ):
            level_val = 1 if name.endswith("level1") else 0
            lf = _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "fieldid": Cols.FIELD_ID,
                    "Hit_1pct": Cols.HIT_1PCT,
                    "Hit_5pct": Cols.HIT_5PCT,
                    "Hit_10pct": Cols.HIT_10PCT,
                },
            )
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.YEAR in cols:
                exprs.append(pl.col(Cols.YEAR).cast(pl.Int16, strict=False))
            for hcol in (Cols.HIT_1PCT, Cols.HIT_5PCT, Cols.HIT_10PCT):
                if hcol in cols:
                    exprs.append((pl.col(hcol).cast(pl.Int32, strict=False) != 0).alias(hcol))
            if Cols.FIELD_LEVEL not in cols:
                exprs.append(pl.lit(level_val, dtype=pl.Int8).alias(Cols.FIELD_LEVEL))
            return lf.with_columns(exprs) if exprs else lf

        if name in (str(TableName.LINK_NIH), str(TableName.LINK_NSF)):
            return _rename_present(
                lf, {"paperid": Cols.PAPER_ID, "award_id": Cols.GRANT_ID}
            )

        if name in (str(TableName.NIH_METADATA), str(TableName.NSF_METADATA)):
            lf = _rename_present(
                lf,
                {
                    "paperid": Cols.PAPER_ID,
                    "award_id": Cols.GRANT_ID,
                    "funderid": Cols.FUNDER_ID,
                    "funder_display_name": Cols.FUNDER_NAME,
                },
            )
            if Cols.DOI in set(lf.collect_schema().names()):
                lf = lf.with_columns(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            return lf

        if name == str(TableName.LINK_PATENTS):
            return _rename_present(
                lf, {"paperid": Cols.PAPER_ID, "patent": Cols.PATENT_ID}
            )

        if name == str(TableName.LINK_CLINICALTRIALS):
            return _rename_present(lf, {"paperid": Cols.PAPER_ID})

        if name == str(TableName.CLINICALTRIALS_METADATA):
            lf = _rename_present(lf, {"paperid": Cols.PAPER_ID})
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.DOI in cols:
                exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            if Cols.PMID in cols:
                exprs.append(pl.col(Cols.PMID).cast(pl.String))
            if Cols.PMCID in cols:
                exprs.append(pl.col(Cols.PMCID).cast(pl.String))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.LINK_NEWSFEED):
            return _rename_present(
                lf, {"paperid": Cols.PAPER_ID, "newsfeed_id": Cols.NEWS_ID}
            )

        if name == str(TableName.NEWSFEED_METADATA):
            lf = _rename_present(
                lf, {"paperid": Cols.PAPER_ID, "newsfeed_id": Cols.NEWS_ID}
            )
            if Cols.DOI in set(lf.collect_schema().names()):
                lf = lf.with_columns(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            return lf

        if name == str(TableName.LINK_TWITTER):
            lf = _rename_present(lf, {"paperid": Cols.PAPER_ID})
            if Cols.TWEET_ID in set(lf.collect_schema().names()):
                lf = lf.with_columns(pl.col(Cols.TWEET_ID).cast(pl.String))
            return lf

        if name == str(TableName.TWITTER_METADATA):
            cols = set(lf.collect_schema().names())
            exprs = []
            if Cols.TWEET_ID in cols:
                exprs.append(pl.col(Cols.TWEET_ID).cast(pl.String))
            if Cols.DOI in cols:
                exprs.append(normalize_doi_expr(Cols.DOI).alias(Cols.DOI))
            return lf.with_columns(exprs) if exprs else lf

        if name == str(TableName.LINK_NOBELLAUREATES):
            lf = _rename_present(lf, {"paperid": Cols.PAPER_ID})
            if Cols.LAUREATE_ID in set(lf.collect_schema().names()):
                lf = lf.with_columns(pl.col(Cols.LAUREATE_ID).cast(pl.String))
            return lf

        return lf

    def _scan_table(self, name: str) -> pl.LazyFrame:
        files = self._resolve_table_files(name)
        if not files:
            raise FileNotFoundError(
                f"SciSciNetV2 table '{name}' not found under '{self.path}' "
                f"(checked: {list(self._candidates_for(name))})"
            )
        lf = scan_parquet_source(files)
        if self.canonical:
            return self._project_canonical(name, lf)
        return lf

    # ------------------------------------------------------------------
    # SciSciNet-v2 extended entity, precomputed, and linkage accessors
    # ------------------------------------------------------------------

    @property
    def author_details(self) -> pl.LazyFrame:
        """Extended OpenAlex author metadata (`sciscinet_author_details.parquet`)."""
        return self.table("author_details")

    @property
    def authors_paperid(self) -> pl.LazyFrame:
        """Author-to-paper bridge (`sciscinet_authors_paperid.parquet`)."""
        return self.table("authors_paperid")

    def normalized_citations(self, level: Literal[0, 1] = 0) -> pl.LazyFrame:
        """Load precomputed field-year normalized citations at field ``level`` (0 or 1)."""
        if level not in (0, 1):
            raise ValueError(f"SciSciNetV2 normalized_citations level must be 0 or 1, got {level}")
        return self.table(f"normalized_citations_level{level}")

    def hit_papers(self, level: Literal[0, 1] = 0) -> pl.LazyFrame:
        """Load precomputed top-1%/5%/10% hit-paper indicators at field ``level`` (0 or 1)."""
        if level not in (0, 1):
            raise ValueError(f"SciSciNetV2 hit_papers level must be 0 or 1, got {level}")
        return self.table(f"hit_papers_level{level}")

    def precomputed_metrics(self) -> pl.LazyFrame:
        """Lazily project SciSciNet-v2 precomputed paper impact/novelty metrics from ``papers``.

        Exposes ``C3/C5/C10``, ``disruption``, ``Atyp_Median_Z``/``Atyp_10pct_Z``,
        ``WSB_mu/sigma/Cinf``, ``SB_B/SB_T``, ``team_size``, etc. (canonicalized when
        ``canonical=True``), honoring global :attr:`filters`.
        """
        lf = self.papers
        existing = set(lf.collect_schema().names())
        wanted = _PRECOMPUTED_CANONICAL_COLS if self.canonical else _PRECOMPUTED_RAW_COLS
        selected = [col for col in wanted if col in existing]
        return lf.select(selected)

    @property
    def link_nih(self) -> pl.LazyFrame:
        """Paper-to-NIH grant linkage (`sciscinet_link_nih.parquet`)."""
        return self.table(TableName.LINK_NIH)

    @property
    def nih_metadata(self) -> pl.LazyFrame:
        """NIH award metadata (`sciscinet_nih_metadata.parquet`)."""
        return self.table(TableName.NIH_METADATA)

    @property
    def link_nsf(self) -> pl.LazyFrame:
        """Paper-to-NSF grant linkage (`sciscinet_link_nsf.parquet`)."""
        return self.table(TableName.LINK_NSF)

    @property
    def nsf_metadata(self) -> pl.LazyFrame:
        """NSF award metadata (`sciscinet_nsf_metadata.parquet`)."""
        return self.table(TableName.NSF_METADATA)

    @property
    def link_patents(self) -> pl.LazyFrame:
        """Paper-to-patent citation linkage (`sciscinet_link_patents.parquet`)."""
        return self.table(TableName.LINK_PATENTS)

    @property
    def link_clinicaltrials(self) -> pl.LazyFrame:
        """Paper-to-ClinicalTrials.gov linkage (`sciscinet_link_clinicaltrials.parquet`)."""
        return self.table(TableName.LINK_CLINICALTRIALS)

    @property
    def clinicaltrials_metadata(self) -> pl.LazyFrame:
        """ClinicalTrials.gov citation metadata (`sciscinet_clinicaltrials_metadata.parquet`)."""
        return self.table(TableName.CLINICALTRIALS_METADATA)

    @property
    def link_newsfeed(self) -> pl.LazyFrame:
        """Paper-to-news mention linkage (`sciscinet_link_newsfeed.parquet`)."""
        return self.table(TableName.LINK_NEWSFEED)

    @property
    def newsfeed_metadata(self) -> pl.LazyFrame:
        """News mention metadata (`sciscinet_newsfeed_metadata.parquet`)."""
        return self.table(TableName.NEWSFEED_METADATA)

    @property
    def link_twitter(self) -> pl.LazyFrame:
        """Paper-to-Twitter/X mention linkage (`sciscinet_link_twitter.parquet`)."""
        return self.table(TableName.LINK_TWITTER)

    @property
    def twitter_metadata(self) -> pl.LazyFrame:
        """Twitter/X mention metadata (`sciscinet_twitter_metadata.parquet`)."""
        return self.table(TableName.TWITTER_METADATA)

    @property
    def link_nobellaureates(self) -> pl.LazyFrame:
        """Paper-to-Nobel laureate linkage (`sciscinet_link_nobellaureates.parquet`)."""
        return self.table(TableName.LINK_NOBELLAUREATES)


__all__ = ["SciSciNetV2"]
