"""End-to-end integration tests for the high-level ``scisci.metrics`` Polars-native API.

Exercises every function exported by ``scisci.metrics`` across:
- Both eager ``pl.DataFrame`` and lazy ``pl.LazyFrame`` inputs (verifying parity)
- Both string (Polars ``Utf8View``) and integer (``Int64``) IDs
- Custom keyword-only column overrides and null-row filtering
- Full ``Dataset`` + ``ColumnMapping`` + ``Filter`` multi-table scientometrics workflow
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import polars as pl

import scisci
from scisci import (
    Cols,
    ColumnMapping,
    Dataset,
    Filter,
    TableName,
    TableSpec,
    doc_type,
    metrics,
    networks,
    year,
)


def _assert_no_nans(df: pl.DataFrame) -> None:
    """Assert every floating-point column represents undefined values as Arrow null, not NaN."""
    for name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            n_nan = int(df[name].is_nan().fill_null(False).sum())
            if n_nan != 0:
                raise AssertionError(f"Column {name!r} leaked {n_nan} NaN value(s)")


def _sorted_dicts(df: pl.DataFrame, by: list[str]) -> list[dict[str, Any]]:
    return df.sort(by).to_dicts()


class TestTopLevelExports(unittest.TestCase):
    """Verify clean 2026 top-level and metrics package exports."""

    def test_top_level_and_metrics_all(self) -> None:
        for sym in (
            "__version__",
            "Dataset",
            "TableSpec",
            "Filter",
            "Cols",
            "ColumnMapping",
            "TableName",
            "schema",
            "filters",
            "io",
            "metrics",
            "networks",
        ):
            self.assertTrue(hasattr(scisci, sym), f"scisci missing {sym}")
            self.assertIn(sym, scisci.__all__)

        expected_metrics = {
            # publication.py
            "disruption_index",
            "disruption_nok",
            "multidimensional_impact",
            "sleeping_beauty",
            "longterm_impact",
            "netnormcite_index",
            "rao_stirling_interdisciplinarity",
            "field_citation_share",
            "field_citation_strength",
            "field_citation_distance",
            "field_citation_rate",
            "article_citation_rate",
            "relative_citation_ratio",
            # novelty.py
            "novelty_conventionality",
            "analytical_commonness",
            "recombination_novelty",
            # embedding.py
            "embedding_novelty",
            "semantic_reference_distance",
            "semantic_disruption",
            "semantic_career_pivot",
            # credit.py
            "credit_share",
            "credit_share_temporal",
            "diffusion_of_scientific_credit",
            # author.py
            "author_productivity",
            "author_yearly_productivity",
            "author_career_span",
            "author_top_field",
            "h_index",
            "g_index",
            "c_index",
            "p_index",
            "q_factor",
            "career_hotstreak",
            "yearly_productivity_trajectory",
            "pivot_score",
            "career_cociting_network_topics",
            # team.py
            "team_career_age",
            "collaboration_scope",
            "chaperone_status",
            "team_freshness",
            "geo_dispersion",
            "chaperone_venue_index",
            # journal.py
            "journal_productivity",
            "journal_yearly_productivity",
            "journal_impact_factor",
            "compute_rcr_from_fcr",
            "journal_h_index",
            # hit.py
            "normalized_citations",
            "citation_percentile",
            "hit_papers",
            "group_impact_summary",
            "career_hit_timing",
            "career_hit_events",
            "citation_rank",
            # reference_age.py
            "reference_age_stats",
            # reach.py
            "field_diversity",
        }
        self.assertTrue(expected_metrics.issubset(set(metrics.__all__)))
        for name in expected_metrics:
            self.assertTrue(callable(getattr(metrics, name)), f"{name} is not callable")


class TestPublicationMetricsE2E(unittest.TestCase):
    """End-to-end tests for all 13 functions in ``scisci.metrics.publication``."""

    def test_disruption_nok_and_multidimensional_impact(self) -> None:
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [
                    "P0",
                    "P0",
                    "C1",
                    "C2",
                    "C2",
                    "C3",
                    "C3",
                    "C3",
                    "C3",
                    "K1",
                    None,
                ],
                Cols.CITED_PAPER_ID: [
                    "R1",
                    "R2",
                    "P0",
                    "P0",
                    "R1",
                    "P0",
                    "R1",
                    "R2",
                    "C1",
                    "R1",
                    "R1",
                ],
                "extra_unused_col": list(range(11)),
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["R1", "R2", "P0", "C1", "C2", "C3", "K1", "P_UNCITED"],
                Cols.YEAR: [2010, 2010, 2015, 2016, 2017, 2022, 2016, 2015],
                "unused_title": [f"Title {i}" for i in range(8)],
            }
        )

        # DataFrame vs LazyFrame parity
        df_eager = metrics.disruption_index(refs, papers, focus_paper_ids=["P0", "P_UNCITED"])
        df_lazy = metrics.disruption_index(
            refs.lazy(),
            papers.lazy(),
            focus_paper_ids=pl.DataFrame({Cols.PAPER_ID: ["P0", "P_UNCITED"]}).lazy(),
        )
        _assert_no_nans(df_eager)
        self.assertEqual(df_eager.to_dicts(), df_lazy.to_dicts())
        rows = {r[Cols.PAPER_ID]: r for r in df_eager.to_dicts()}
        self.assertEqual((rows["P0"]["ni"], rows["P0"]["nj"], rows["P0"]["nk"]), (1, 2, 1))
        self.assertAlmostEqual(rows["P0"]["disruption"], -0.25, places=12)
        self.assertAlmostEqual(rows["P0"]["di_nok"], -1.0 / 3.0, places=12)
        self.assertIsNone(rows["P_UNCITED"]["disruption"])

        # Park 2023 CD_5 (cite_window=(0, 5)) excludes C3 (2022)
        cd5 = metrics.disruption_index(
            refs.lazy(), papers.lazy(), focus_paper_ids=["P0"], cite_window=(0, 5)
        )
        self.assertEqual((cd5["ni"][0], cd5["nj"][0], cd5["nk"][0]), (1, 1, 1))

        # disruption_nok (eager & lazy)
        nok_e = metrics.disruption_nok(refs, focus_paper_ids=["P0"])
        nok_l = metrics.disruption_nok(refs.lazy(), papers.lazy(), focus_paper_ids=["P0"])
        self.assertEqual(nok_e.to_dicts(), nok_l.to_dicts())
        self.assertAlmostEqual(nok_e["di_nok"][0], -1.0 / 3.0, places=12)

        # multidimensional_impact (Bu 2021)
        mi_e = metrics.multidimensional_impact(refs, papers, focus_paper_ids=["P0"])
        mi_l = metrics.multidimensional_impact(refs.lazy(), papers.lazy(), focus_paper_ids=["P0"])
        _assert_no_nans(mi_e)
        self.assertEqual(mi_e.to_dicts(), mi_l.to_dicts())
        self.assertEqual(mi_e["citing_count"][0], 3)
        self.assertEqual(mi_e["tr_citing"][0], 1)
        self.assertAlmostEqual(mi_e["citation_depth"][0], 1.0 / 3.0, places=12)
        self.assertEqual(mi_e["citing_components"][0], 2)

        # Int64 IDs + custom column names
        refs_i = pl.DataFrame({"src": [10, 10, 20, 20], "dst": [1, 2, 1, 2]})
        d_i = metrics.disruption_index(
            refs_i.lazy(),
            focus_paper_ids=[10],
            zero_if_uncited=True,
            nk_threshold=2,
            citing_col="src",
            cited_col="dst",
            paper_col="work_id",
        )
        self.assertEqual(d_i.columns[0], "work_id")
        self.assertEqual(d_i["work_id"].dtype, pl.Int64)
        self.assertAlmostEqual(d_i["disruption"][0], 0.0, places=12)

    def test_sleeping_beauty_longterm_impact_and_netnormcite(self) -> None:
        # Sleeping Beauty: both joined-from-papers and pre-joined citing_year paths
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3"] + [f"C{i}" for i in range(10)],
                Cols.YEAR: [2000, 2000, None] + [2005] * 10,
            }
        )
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [f"C{i}" for i in range(10)],
                Cols.CITED_PAPER_ID: ["P1"] * 10,
            }
        )
        refs_with_yr = refs.with_columns(pl.lit(2005, dtype=pl.Int16).alias(Cols.CITING_YEAR))

        sb_joined = metrics.sleeping_beauty(papers.lazy(), refs.lazy())
        sb_direct = metrics.sleeping_beauty(papers, refs_with_yr)
        _assert_no_nans(sb_joined)
        self.assertEqual(sb_joined.to_dicts(), sb_direct.to_dicts())
        sb_rows = {r[Cols.PAPER_ID]: r for r in sb_joined.to_dicts()}
        self.assertGreater(sb_rows["P1"]["beauty_coefficient"], 10.0)
        self.assertEqual(sb_rows["P1"]["awakening_time"], 4)
        self.assertEqual(sb_rows["P1"]["awakening_year"], 2004)
        self.assertIsNone(sb_rows["P2"]["beauty_coefficient"])
        self.assertIsNone(sb_rows["P3"]["beauty_coefficient"])

        # Long-term impact (WSB) on Int64 IDs (eager & lazy)
        annual_counts = [1, 3, 6, 8, 7, 5, 4, 3, 2, 2, 1, 1]
        citing_ids: list[int] = []
        citing_yrs: list[int] = []
        cid = 1000
        for dt, cnt in enumerate(annual_counts):
            for _ in range(cnt):
                citing_ids.append(cid)
                citing_yrs.append(2000 + dt)
                cid += 1
        wsb_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: pl.Series([100, 200, *citing_ids], dtype=pl.Int64),
                Cols.YEAR: pl.Series([2000, 2000, *citing_yrs], dtype=pl.Int16),
            }
        )
        wsb_refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: pl.Series(citing_ids, dtype=pl.Int64),
                Cols.CITED_PAPER_ID: pl.Series([100] * len(citing_ids), dtype=pl.Int64),
            }
        )
        wsb_e = metrics.longterm_impact(wsb_papers, wsb_refs, min_citations=5)
        wsb_l = metrics.longterm_impact(wsb_papers.lazy(), wsb_refs.lazy(), min_citations=5)
        _assert_no_nans(wsb_e)
        self.assertEqual(wsb_e.to_dicts(), wsb_l.to_dicts())
        self.assertEqual(wsb_e[Cols.PAPER_ID].dtype, pl.Int64)
        wsb_rows = {r[Cols.PAPER_ID]: r for r in wsb_e.to_dicts()}
        self.assertTrue(wsb_rows[100]["converged"])
        self.assertGreater(wsb_rows[100]["wsb_cinf"], 30.0)
        self.assertFalse(wsb_rows[200]["converged"])

        # NetNormCite (Ke et al. 2023)
        nnc_refs = pl.DataFrame(
            {Cols.CITING_PAPER_ID: ["U1", "U1", "U2"], Cols.CITED_PAPER_ID: ["P0", "Q", "Q"]}
        )
        nnc_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "Q", "U1", "U2", "P_NA"],
                Cols.YEAR: pl.Series([2010, 2010, 2011, 2011, None], dtype=pl.Int16),
            }
        )
        nnc_e = metrics.netnormcite_index(
            nnc_refs, nnc_papers, focus_paper_ids=["P0", "P_NA"], horizon_years=5
        )
        nnc_l = metrics.netnormcite_index(
            nnc_refs.lazy(), nnc_papers.lazy(), focus_paper_ids=["P0", "P_NA"], horizon_years=5
        )
        _assert_no_nans(nnc_e)
        self.assertEqual(nnc_e.to_dicts(), nnc_l.to_dicts())
        nnc_rows = {r[Cols.PAPER_ID]: r for r in nnc_e.to_dicts()}
        self.assertAlmostEqual(nnc_rows["P0"]["cnorm"], 0.5, places=12)
        self.assertIsNone(nnc_rows["P_NA"]["cnorm"])

    def test_field_citation_geometry_and_rao_stirling(self) -> None:
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                Cols.FIELD_ID: ["F_A", "F_B", "F_A", "F_B"],
            }
        )
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P3", "P3", "P4"],
                Cols.CITED_PAPER_ID: ["P1", "P2", "P2"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                Cols.YEAR: pl.Series([2020, 2020, 2021, 2021], dtype=pl.Int16),
            }
        )

        # field_citation_share (static + temporal, eager + lazy)
        fcs_e = metrics.field_citation_share(pf, refs)
        fcs_l = metrics.field_citation_share(pf.lazy(), refs.lazy())
        self.assertEqual(fcs_e.to_dicts(), fcs_l.to_dicts())
        fcs_map = {(r["source_field_id"], r["target_field_id"]): r["share"] for r in fcs_e.to_dicts()}
        self.assertAlmostEqual(fcs_map[("F_A", "F_A")], 0.5, places=12)
        self.assertAlmostEqual(fcs_map[("F_A", "F_B")], 0.5, places=12)

        fcs_t = metrics.field_citation_share(pf.lazy(), refs.lazy(), papers=papers.lazy())
        self.assertEqual(fcs_t[Cols.YEAR].unique().to_list(), [2021])

        # field_citation_strength (static + temporal)
        fcst_e = metrics.field_citation_strength(pf, refs, papers)
        fcst_l = metrics.field_citation_strength(pf.lazy(), refs.lazy(), papers.lazy())
        self.assertEqual(fcst_e.to_dicts(), fcst_l.to_dicts())
        fcst_t = metrics.field_citation_strength(
            pf.lazy(), refs.lazy(), papers.lazy(), temporal=True
        )
        self.assertEqual(fcst_t.columns, [Cols.YEAR, "source_field_id", "target_field_id", "strength"])

        # field_citation_distance (static + temporal)
        fcd_e = metrics.field_citation_distance(pf, refs, metric="cosine")
        fcd_l = metrics.field_citation_distance(pf.lazy(), refs.lazy(), metric="cosine")
        self.assertEqual(fcd_e.to_dicts(), fcd_l.to_dicts())
        expected_d = 1.0 - 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(fcd_e["distance"][0], expected_d, places=12)

        fcd_t = metrics.field_citation_distance(pf.lazy(), refs.lazy(), papers=papers.lazy())
        self.assertEqual(fcd_t[Cols.YEAR].to_list(), [2021])

        # rao_stirling_interdisciplinarity (auto distance, custom precomputed distance, temporal)
        rs_e = metrics.rao_stirling_interdisciplinarity(
            pf, refs, focus_paper_ids=["P3", "P4", "P1"]
        )
        rs_l = metrics.rao_stirling_interdisciplinarity(
            pf.lazy(), refs.lazy(), focus_paper_ids=["P3", "P4", "P1"]
        )
        _assert_no_nans(rs_e)
        self.assertEqual(rs_e.to_dicts(), rs_l.to_dicts())
        rs_map = dict(zip(rs_e[Cols.PAPER_ID].to_list(), rs_e["rao_stirling"].to_list(), strict=True))
        self.assertAlmostEqual(rs_map["P3"], expected_d * 0.25, places=12)
        self.assertAlmostEqual(rs_map["P4"], 0.0, places=12)
        self.assertIsNone(rs_map["P1"])

        custom_dist = pl.DataFrame(
            {"i_field_id": ["F_A"], "j_field_id": ["F_B"], "distance": [0.8]}
        )
        rs_cite = metrics.rao_stirling_interdisciplinarity(
            pf.lazy(),
            refs.lazy(),
            focus_paper_ids=["P2"],
            direction="citations",
            field_distances=custom_dist.lazy(),
        )
        self.assertAlmostEqual(rs_cite["rao_stirling"][0], 0.2, places=12)

    def test_fcr_acr_and_rcr(self) -> None:
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["C1", "C1", "C2", "C2", "C2"],
                Cols.CITED_PAPER_ID: ["P0", "Q1", "P0", "Q1", "Q2"],
            }
        )
        paper_jcr = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "Q1", "Q2", "C1", "C2"],
                "jcr2": [2.0, 4.0, 8.0, None, None],
            }
        )
        fcr_e = metrics.field_citation_rate(refs, paper_jcr, focus_paper_ids=["P0"])
        fcr_l = metrics.field_citation_rate(
            refs.lazy(), paper_jcr.lazy(), focus_paper_ids=["P0"]
        )
        _assert_no_nans(fcr_e)
        self.assertEqual(fcr_e.to_dicts(), fcr_l.to_dicts())
        self.assertAlmostEqual(fcr_e["fcr"][0], 6.0, places=12)

        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"W{i}" for i in range(10)],
                Cols.CITED_BY_COUNT: [10 * (i + 1) for i in range(10)],
                Cols.YEAR: pl.Series([2015] * 10, dtype=pl.Int16),
            }
        )
        acr_e = metrics.article_citation_rate(papers, eval_year=2025)
        acr_l = metrics.article_citation_rate(papers.lazy(), eval_year=2025)
        self.assertEqual(acr_e.to_dicts(), acr_l.to_dicts())
        self.assertAlmostEqual(acr_e["acr"][0], 1.0, places=12)

        fcr_df = pl.DataFrame(
            {Cols.PAPER_ID: [f"W{i}" for i in range(10)], "fcr": [float(i + 1) for i in range(10)]}
        )
        rcr_e = metrics.relative_citation_ratio(
            papers,
            acr=acr_e,
            fcr=fcr_df,
            benchmark_paper_ids=[f"W{i}" for i in range(0, 10, 2)],
            regression="ols",
            calibrate_median=True,
        )
        rcr_l = metrics.relative_citation_ratio(
            papers.lazy(),
            acr=acr_l.lazy(),
            fcr=fcr_df.lazy(),
            benchmark_paper_ids=[f"W{i}" for i in range(0, 10, 2)],
            regression="ols",
            calibrate_median=True,
        )
        _assert_no_nans(rcr_e)
        self.assertEqual(rcr_e.to_dicts(), rcr_l.to_dicts())
        bench_rcr = rcr_e.filter(pl.col(Cols.PAPER_ID).is_in([f"W{i}" for i in range(0, 10, 2)]))
        self.assertAlmostEqual(float(bench_rcr["rcr"].median()), 1.0, places=9)


class TestNoveltyEmbeddingCreditE2E(unittest.TestCase):
    """End-to-end tests for ``novelty.py``, ``embedding.py``, and ``credit.py``."""

    def test_novelty_conventionality_commonness_and_recombination(self) -> None:
        # Canonical 3-table setup: paper_refs + papers + paper_sources
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5", "R1", "R2", "R3", "R4"],
                Cols.YEAR: pl.Series(
                    [2020, 2020, 2020, 2020, 2020, 2018, 2018, 2018, 2018], dtype=pl.Int16
                ),
            }
        )
        paper_sources = pl.DataFrame(
            {
                Cols.PAPER_ID: ["R1", "R2", "R3", "R4"],
                Cols.SOURCE_ID: ["J1", "J2", "J3", "J4"],
            }
        )
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5"],
                Cols.CITED_PAPER_ID: ["R1", "R2", "R1", "R2", "R3", "R4", "R1", "R4", "R1"],
            }
        )

        nov_e = metrics.novelty_conventionality(
            refs,
            papers,
            paper_sources,
            focus_paper_ids=["P1", "P4", "P5"],
            n_samples=20,
            seed=7,
        )
        nov_l = metrics.novelty_conventionality(
            refs.lazy(),
            papers.lazy(),
            paper_sources.lazy(),
            focus_paper_ids=["P1", "P4", "P5"],
            n_samples=20,
            seed=7,
        )
        _assert_no_nans(nov_e)
        self.assertEqual(nov_e.to_dicts(), nov_l.to_dicts())
        self.assertEqual(nov_e[Cols.PAPER_ID].to_list(), ["P1", "P4", "P5"])
        self.assertIsNone(nov_e["atyp_10pct_z"][2])

        # Pre-enriched paper_refs path (no papers/paper_sources needed)
        enriched = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5"],
                Cols.CITING_YEAR: pl.Series([2020] * 9, dtype=pl.Int16),
                "cited_source_id": ["J1", "J2", "J1", "J2", "J3", "J4", "J1", "J4", "J1"],
                Cols.CITED_YEAR: pl.Series([2018] * 9, dtype=pl.Int16),
            }
        )
        nov_pre = metrics.novelty_conventionality(
            enriched.lazy(), focus_paper_ids=["P1", "P4", "P5"], n_samples=20, seed=7
        )
        self.assertEqual(nov_pre.to_dicts(), nov_e.to_dicts())

        # Lee 2015 analytical_commonness
        comm_e = metrics.analytical_commonness(
            refs, papers, paper_sources, baseline="paper_marginal"
        )
        comm_l = metrics.analytical_commonness(
            refs.lazy(), papers.lazy(), paper_sources.lazy(), baseline="paper_marginal"
        )
        _assert_no_nans(comm_e)
        self.assertEqual(comm_e.to_dicts(), comm_l.to_dicts())
        comm_rows = {r[Cols.PAPER_ID]: r for r in comm_e.to_dicts()}
        self.assertAlmostEqual(
            comm_rows["P1"]["novelty_median"],
            -math.log(comm_rows["P1"]["commonness_median"]),
            places=12,
        )

        # Wang 2017 / Lin 2022 recombination_novelty (2-year history -> new combo)
        rec_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "R1", "R2", "R3"],
                Cols.YEAR: pl.Series([2019, 2019, 2020, 2017, 2017, 2017], dtype=pl.Int16),
                Cols.SOURCE_ID: ["J0", "J0", "J0", "J1", "J2", "J3"],
            }
        )
        rec_refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3"],
                Cols.CITED_PAPER_ID: ["R1", "R2", "R2", "R3", "R1", "R3"],
            }
        )
        rec_e = metrics.recombination_novelty(rec_refs, rec_papers, cos_window=3, min_prior_years=1)
        rec_l = metrics.recombination_novelty(
            rec_refs.lazy(), rec_papers.lazy(), cos_window=3, min_prior_years=1
        )
        _assert_no_nans(rec_e)
        self.assertEqual(rec_e.to_dicts(), rec_l.to_dicts())
        rec_rows = {r[Cols.PAPER_ID]: r for r in rec_e.to_dicts()}
        self.assertIsNone(rec_rows["P1"]["wang_novelty"])
        self.assertEqual(rec_rows["P3"]["new_combination_count"], 1)
        self.assertAlmostEqual(rec_rows["P3"]["new_combination_share"], 1.0, places=12)

    def test_all_four_embedding_metrics(self) -> None:
        embs = pl.DataFrame(
            {
                Cols.PAPER_ID: ["R0", "R1", "R2", "F", "C", "Z"],
                Cols.EMBEDDING: pl.Series(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0, 2.0],
                        None,
                    ],
                    dtype=pl.Array(pl.Float32, 4),
                ),
            }
        )
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["F", "F", "F", "F", "C"],
                Cols.CITED_PAPER_ID: ["R0", "R1", "R2", "Z", "F"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["R0", "R1", "R2", "F", "C"],
                Cols.YEAR: pl.Series([2018, 2019, 2019, 2020, 2021], dtype=pl.Int16),
            }
        )
        pa = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A1", "A1", "A1"],
                Cols.PAPER_ID: ["R0", "R1", "F"],
            }
        )

        # 1. embedding_novelty
        en_e = metrics.embedding_novelty(refs, embs, focus_paper_ids=["F", "C"])
        en_l = metrics.embedding_novelty(refs.lazy(), embs.lazy(), focus_paper_ids=["F", "C"])
        _assert_no_nans(en_e)
        self.assertEqual(en_e.to_dicts(), en_l.to_dicts())
        en_rows = {r[Cols.PAPER_ID]: r for r in en_e.to_dicts()}
        self.assertEqual(en_rows["F"]["valid_ref_count"], 3)
        self.assertAlmostEqual(en_rows["F"]["mean"], 1.0, places=5)
        self.assertIsNone(en_rows["C"]["mean"])

        # 2. semantic_reference_distance
        srd_e = metrics.semantic_reference_distance(refs, embs, focus_paper_ids=["F"])
        srd_l = metrics.semantic_reference_distance(refs.lazy(), embs.lazy(), focus_paper_ids=["F"])
        _assert_no_nans(srd_e)
        self.assertEqual(srd_e.to_dicts(), srd_l.to_dicts())
        self.assertAlmostEqual(srd_e["ref_centroid_distance"][0], 1.0, places=5)

        # 3. semantic_disruption (with window & papers)
        sd_e = metrics.semantic_disruption(
            refs, embs, papers=papers, focus_paper_ids=["F"], cite_window=(0, 5)
        )
        sd_l = metrics.semantic_disruption(
            refs.lazy(), embs.lazy(), papers=papers.lazy(), focus_paper_ids=["F"], cite_window=(0, 5)
        )
        _assert_no_nans(sd_e)
        self.assertEqual(sd_e.to_dicts(), sd_l.to_dicts())
        self.assertAlmostEqual(sd_e["semantic_disruption"][0], 1.0, places=5)

        # 4. semantic_career_pivot
        scp_e = metrics.semantic_career_pivot(pa, papers, embs, year_window=5)
        scp_l = metrics.semantic_career_pivot(pa.lazy(), papers.lazy(), embs.lazy(), year_window=5)
        _assert_no_nans(scp_e)
        self.assertEqual(scp_e.to_dicts(), scp_l.to_dicts())
        self.assertIsNone(scp_e["pivot_distance"][0])
        self.assertAlmostEqual(scp_e["pivot_distance"][1], 1.0, places=5)
        self.assertEqual(scp_e["prior_valid_count"][2], 2)

    def test_credit_share_temporal_and_diffusion(self) -> None:
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["C1", "C1", "C2", "C2"],
                Cols.CITED_PAPER_ID: ["P0", "P1", "P0", "P1"],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P0", "P1", "C1", "C2"],
                Cols.AUTHOR_ID: ["A1", "A2", "A1", "A3", "A4"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P1", "C1", "C2"],
                Cols.YEAR: pl.Series([2019, 2018, 2020, 2021], dtype=pl.Int16),
                Cols.TEAM_SIZE: pl.Series([2, 1, 1, 1], dtype=pl.UInt32),
            }
        )

        # credit_share
        cs_e = metrics.credit_share(refs, pa, ["P0"])
        cs_l = metrics.credit_share(refs.lazy(), pa.lazy(), ["P0"])
        _assert_no_nans(cs_e)
        self.assertEqual(cs_e.to_dicts(), cs_l.to_dicts())
        cs_map = dict(zip(cs_e[Cols.AUTHOR_ID].to_list(), cs_e["credit_share"].to_list(), strict=True))
        self.assertAlmostEqual(cs_map["A1"], 0.75, places=12)
        self.assertAlmostEqual(cs_map["A2"], 0.25, places=12)

        # credit_share_temporal
        cst_e = metrics.credit_share_temporal(refs, pa, papers, ["P0"])
        cst_l = metrics.credit_share_temporal(refs.lazy(), pa.lazy(), papers.lazy(), ["P0"])
        self.assertEqual(cst_e.to_dicts(), cst_l.to_dicts())
        self.assertEqual(sorted(cst_e[Cols.YEAR].unique().to_list()), [2020, 2021])

        # diffusion_of_scientific_credit (DataFrame default + return_meta=True)
        diff_df = metrics.diffusion_of_scientific_credit(refs.lazy(), pa.lazy(), papers=papers.lazy())
        diff_df2, meta = metrics.diffusion_of_scientific_credit(
            refs, pa, papers=papers, return_meta=True
        )
        self.assertIsInstance(diff_df, pl.DataFrame)
        self.assertTrue(meta["converged"])
        self.assertEqual(diff_df.to_dicts(), diff_df2.to_dicts())
        d_map = dict(zip(diff_df[Cols.AUTHOR_ID].to_list(), diff_df["credit"].to_list(), strict=True))
        self.assertAlmostEqual(sum(d_map.values()), 1.0, places=9)
        self.assertGreater(d_map["A1"], d_map["A2"])


class TestAuthorTeamJournalMetricsE2E(unittest.TestCase):
    """End-to-end tests for Rust-backed and pure-Polars functions in author/team/journal."""

    def test_author_impact_indices_and_trajectories(self) -> None:
        # String IDs with separate paper_authors & papers tables
        pa = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A1", "A1", "A1", "A1", "A1", "A2", "A2"],
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
                Cols.CITED_BY_COUNT: [10, 8, 5, 4, 3, 0, 0],
                Cols.YEAR: [2015, 2016, 2017, 2018, 2019, 2018, 2019],
            }
        )

        h_e = metrics.h_index(pa, papers)
        h_l = metrics.h_index(pa.lazy(), papers.lazy())
        self.assertEqual(_sorted_dicts(h_e, [Cols.AUTHOR_ID]), _sorted_dicts(h_l, [Cols.AUTHOR_ID]))
        self.assertEqual(dict(zip(h_e[Cols.AUTHOR_ID], h_e["h_index"], strict=True)), {"A1": 4, "A2": 0})

        g_df = metrics.g_index(pa.lazy(), papers.lazy())
        self.assertEqual(dict(zip(g_df[Cols.AUTHOR_ID], g_df["g_index"], strict=True)), {"A1": 5, "A2": 0})

        c_df = metrics.c_index(pa.lazy(), papers.lazy())
        self.assertEqual(dict(zip(c_df[Cols.AUTHOR_ID], c_df["c_index"], strict=True)), {"A1": 10, "A2": 0})

        p_df = metrics.p_index(pa.lazy(), papers.lazy())
        self.assertEqual(dict(zip(p_df[Cols.AUTHOR_ID], p_df["p_index"], strict=True)), {"A1": 5, "A2": 0})

        q_df = metrics.q_factor(pa.lazy(), papers.lazy(), baseline="zero")
        _assert_no_nans(q_df)
        q_map = dict(zip(q_df[Cols.AUTHOR_ID], q_df["q_factor"], strict=True))
        self.assertAlmostEqual(q_map["A1"], (10 * 8 * 5 * 4 * 3) ** (1.0 / 5.0), places=10)
        self.assertIsNone(q_map["A2"])

        # Pre-joined single-table Int64 path
        joined_i = pl.DataFrame(
            {"aid": pl.Series([10, 10, 20], dtype=pl.Int64), "citation_count": [5, 3, 1]}
        )
        hi = metrics.h_index(joined_i.lazy(), author_col="aid")
        self.assertEqual(hi["aid"].dtype, pl.Int64)
        self.assertEqual(dict(zip(hi["aid"], hi["h_index"], strict=True)), {10: 2, 20: 1})

        # career_hotstreak (NamedTuple unpack + attribute access)
        n = 20
        hs_pa = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A1"] * n + ["A2"] * n,
                Cols.PAPER_ID: [f"P1_{i}" for i in range(n)] + [f"P2_{i}" for i in range(n)],
            }
        )
        hs_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"P1_{i}" for i in range(n)] + [f"P2_{i}" for i in range(n)],
                Cols.YEAR: pl.Series([2000 + i for i in range(n)] * 2, dtype=pl.Int16),
                Cols.CITED_BY_COUNT: [1.0] * 6 + [500.0] * 8 + [1.0] * 6 + [5.0] * n,
            }
        )
        hs_res = metrics.career_hotstreak(
            hs_pa.lazy(), hs_papers.lazy(), max_k=1, l1_lambda=0.5, hot_only=True
        )
        authors_df, streaks_df = hs_res
        self.assertEqual(authors_df.to_dicts(), hs_res.authors.to_dicts())
        self.assertEqual(streaks_df.to_dicts(), hs_res.streaks.to_dicts())
        a_map = {r[Cols.AUTHOR_ID]: r for r in authors_df.to_dicts()}
        self.assertEqual(a_map["A1"]["streak_count"], 1)
        self.assertEqual(a_map["A2"]["streak_count"], 0)

        # yearly_productivity_trajectory directly on author_yearly_productivity output
        ty = [2000 + i for i in range(11)]
        tc = [2.0 * i if i <= 5 else 10.0 - (i - 5) for i in range(11)]
        yearly = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A1"] * 11,
                Cols.YEAR: pl.Series(ty, dtype=pl.Int16),
                "yearly_productivity": tc,
            }
        )
        traj = metrics.yearly_productivity_trajectory(yearly.lazy())
        _assert_no_nans(traj)
        self.assertAlmostEqual(traj["t_break"][0], 2005.0, places=5)
        self.assertAlmostEqual(traj["m1"][0], 2.0, places=5)
        self.assertAlmostEqual(traj["m2"][0], -1.0, places=5)

        # pivot_score (Hill 2025)
        piv_pa = pl.DataFrame({Cols.AUTHOR_ID: ["A1", "A1", "A1"], Cols.PAPER_ID: ["P1", "P2", "P3"]})
        piv_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3"],
                Cols.YEAR: pl.Series([2019, 2020, 2021], dtype=pl.Int16),
            }
        )
        piv_items = pl.DataFrame(
            {Cols.PAPER_ID: ["P1", "P2", "P3"], Cols.SOURCE_ID: ["J1", "J1", "J2"]}
        )
        piv_e = metrics.pivot_score(
            piv_pa, piv_papers, piv_items, year_window=3, strict_prior_year=True
        )
        piv_l = metrics.pivot_score(
            piv_pa.lazy(), piv_papers.lazy(), piv_items.lazy(), year_window=3, strict_prior_year=True
        )
        _assert_no_nans(piv_e)
        self.assertEqual(piv_e.to_dicts(), piv_l.to_dicts())
        self.assertIsNone(piv_e["pivot_score"][0])
        self.assertAlmostEqual(piv_e["pivot_score"][1], 0.0, places=12)
        self.assertAlmostEqual(piv_e["pivot_score"][2], 1.0, places=12)

        # career_cociting_network_topics (Zeng 2019)
        ct_pa = pl.DataFrame(
            {Cols.AUTHOR_ID: ["A1"] * 6, Cols.PAPER_ID: [f"P{i}" for i in range(6)]}
        )
        ct_refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [
                    "P0", "P1", "P2",
                    "P0", "P1", "P2",
                    "P3", "P4", "P5",
                    "P3", "P4", "P5",
                    "P2", "P3",
                ],
                Cols.CITED_PAPER_ID: [
                    "R0", "R0", "R0",
                    "R1", "R1", "R1",
                    "R2", "R2", "R2",
                    "R3", "R3", "R3",
                    "RB", "RB",
                ],
            }
        )
        ct_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"P{i}" for i in range(6)],
                Cols.YEAR: pl.Series([2015, 2016, 2017, 2018, 2019, 2020], dtype=pl.Int16),
            }
        )
        ct_res = metrics.career_cociting_network_topics(
            ct_pa.lazy(), ct_refs.lazy(), ct_papers.lazy(), seed=42, null_shuffles=10
        )
        ct_p_df, ct_a_df = ct_res
        self.assertEqual(ct_p_df.height, 6)
        self.assertEqual(ct_a_df["num_topics"][0], 2)
        self.assertEqual(ct_a_df["switch_count"][0], 1)

    def test_team_and_journal_rust_wrappers(self) -> None:
        # team_freshness (Zeng 2021)
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3"],
                Cols.YEAR: pl.Series([2018, 2019, 2020], dtype=pl.Int16),
                Cols.SOURCE_ID: ["V1", "V1", "V1"],
                Cols.CITED_BY_COUNT: [10, 5, 1],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P2", "P2", "P3"],
                Cols.AUTHOR_ID: ["A1", "A2", "A1", "A2", "A3", "A1"],
                Cols.AUTHOR_POSITION: pl.Series([1, 2, 1, 2, 3, 1], dtype=pl.Int32),
                Cols.AFFILIATION_ID: ["I_NYC", "I_LON", "I_BOS", "I_BOS", "I_BOS", None],
            }
        )
        affs = pl.DataFrame(
            {
                Cols.AFFILIATION_ID: ["I_NYC", "I_LON", "I_BOS"],
                Cols.LATITUDE: [40.7128, 51.5074, 42.3601],
                Cols.LONGITUDE: [-74.0060, -0.1278, -71.0589],
            }
        )

        tf_e = metrics.team_freshness(pa, papers)
        tf_l = metrics.team_freshness(pa.lazy(), papers.lazy())
        _assert_no_nans(tf_e)
        self.assertEqual(tf_e.to_dicts(), tf_l.to_dicts())
        tf_rows = {r[Cols.PAPER_ID]: r for r in tf_e.to_dicts()}
        self.assertAlmostEqual(tf_rows["P1"]["freshness"], 1.0, places=12)
        self.assertAlmostEqual(tf_rows["P2"]["freshness"], 2.0 / 3.0, places=12)
        self.assertIsNone(tf_rows["P3"]["freshness"])

        # geo_dispersion: both (paper_authors, affiliations) and direct coords frame
        geo_join = metrics.geo_dispersion(pa.lazy(), affs.lazy(), remote_threshold_km=10.0)
        _assert_no_nans(geo_join)
        g_rows = {r[Cols.PAPER_ID]: r for r in geo_join.to_dicts()}
        self.assertTrue(g_rows["P1"]["is_remote"])
        self.assertGreater(g_rows["P1"]["max_distance_km"], 5500.0)
        self.assertFalse(g_rows["P2"]["is_remote"])
        self.assertIsNone(g_rows["P3"]["is_remote"])

        direct_coords = pa.join(affs, on=Cols.AFFILIATION_ID, how="left")
        geo_direct = metrics.geo_dispersion(direct_coords)
        self.assertEqual(
            _sorted_dicts(geo_join, [Cols.PAPER_ID]),
            _sorted_dicts(geo_direct, [Cols.PAPER_ID]),
        )

        # chaperone_venue_index (with separate paper_sources AND direct source_id on papers)
        chap_papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3"],
                Cols.YEAR: pl.Series([2018, 2019, 2020], dtype=pl.Int16),
                Cols.SOURCE_ID: ["V1", "V1", "V1"],
            }
        )
        chap_pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3"],
                Cols.AUTHOR_ID: ["A_pi", "A_jr", "A_jr", "A_x", "A_y", "A_pi"],
                Cols.AUTHOR_POSITION: pl.Series([2, 1, 2, 1, 1, 2], dtype=pl.Int32),
            }
        )
        ps = chap_papers.select(Cols.PAPER_ID, Cols.SOURCE_ID)
        chap_e = metrics.chaperone_venue_index(chap_pa, chap_papers, n_shuffles=20, seed=7)
        chap_l = metrics.chaperone_venue_index(
            chap_pa.lazy(),
            chap_papers.drop(Cols.SOURCE_ID).lazy(),
            paper_sources=ps.lazy(),
            n_shuffles=20,
            seed=7,
        )
        _assert_no_nans(chap_e)
        self.assertEqual(chap_e.to_dicts(), chap_l.to_dicts())
        self.assertEqual(chap_e[Cols.SOURCE_ID][0], "V1")
        self.assertEqual(
            (chap_e["n_new"][0], chap_e["n_chaperoned"][0], chap_e["n_established"][0]),
            (1, 1, 1),
        )

        # journal_h_index (direct + via paper_sources, eager + lazy)
        jh_e = metrics.journal_h_index(papers)
        jh_l = metrics.journal_h_index(
            papers.drop(Cols.SOURCE_ID).lazy(), paper_sources=ps.lazy()
        )
        self.assertEqual(jh_e.to_dicts(), jh_l.to_dicts())
        self.assertEqual(jh_e[Cols.SOURCE_ID][0], "V1")
        self.assertEqual(jh_e["h_index"][0], 2)


class TestFullDatasetWorkflow(unittest.TestCase):
    """End-to-end Dataset + Parquet + ColumnMapping + Filter + metrics + networks workflow."""

    def test_parquet_dataset_workflow_matches_readme_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_papers = pl.DataFrame(
                {
                    "paperid": ["W1", "W2", "W3", "W4", "W5", "W6", "W_OLD"],
                    "pubyear": [2015, 2015, 2016, 2017, 2018, 2019, 1995],
                    "doctype": ["article", "article", "review", "article", "article", "article", "article"],
                    "citation_count": [20, 5, 12, 8, 2, 1, 100],
                }
            )
            raw_refs = pl.DataFrame(
                {
                    "citing_paperid": ["W3", "W3", "W4", "W5", "W5", "W6", "W6", "W1"],
                    "cited_paperid": ["W1", "W2", "W1", "W3", "W1", "W3", "W4", "W_OLD"],
                }
            )
            raw_pa = pl.DataFrame(
                {
                    "paperid": ["W1", "W1", "W2", "W3", "W3", "W4", "W5", "W5", "W6"],
                    "authorid": ["A1", "A2", "A2", "A1", "A3", "A3", "A1", "A2", "A4"],
                    "author_position": [1, 2, 1, 1, 2, 1, 1, 2, 1],
                }
            )
            raw_pf = pl.DataFrame(
                {
                    "paperid": ["W1", "W2", "W3", "W4", "W5", "W6"],
                    "fieldid": ["F_CS", "F_BIO", "F_CS", "F_BIO", "F_CS", "F_CS"],
                }
            )
            raw_emb = pl.DataFrame(
                {
                    "paperid": ["W1", "W2", "W3", "W4", "W5", "W6"],
                    "embedding": pl.Series(
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.7, 0.7, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.5, 0.5, 0.5, 0.5],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        dtype=pl.Array(pl.Float32, 4),
                    ),
                }
            )
            raw_papers.write_parquet(root / "papers.parquet")
            raw_refs.write_parquet(root / "paper_refs.parquet")
            raw_pa.write_parquet(root / "paper_authors.parquet")
            raw_pf.write_parquet(root / "paper_fields.parquet")
            raw_emb.write_parquet(root / "paper_embeddings.parquet")

            ds = Dataset(
                {
                    TableName.PAPERS: TableSpec(
                        root / "papers.parquet",
                        mapping=ColumnMapping(
                            rename={
                                "paperid": "paper_id",
                                "pubyear": "year",
                                "doctype": "doc_type",
                                "citation_count": "cited_by_count",
                            },
                            casts={"year": pl.Int16},
                        ),
                    ),
                    TableName.PAPER_REFS: TableSpec(
                        root / "paper_refs.parquet",
                        mapping={"citing_paperid": "citing_paper_id", "cited_paperid": "cited_paper_id"},
                    ),
                    TableName.PAPER_AUTHORS: TableSpec(
                        root / "paper_authors.parquet",
                        mapping={"paperid": "paper_id", "authorid": "author_id"},
                    ),
                    TableName.PAPER_FIELDS: TableSpec(
                        root / "paper_fields.parquet",
                        mapping={"paperid": "paper_id", "fieldid": "field_id"},
                    ),
                    TableName.PAPER_EMBEDDINGS: TableSpec(
                        root / "paper_embeddings.parquet",
                        mapping={"paperid": "paper_id"},
                    ),
                }
            ).filter(year(2000, 2020) & doc_type(["article", "review"]))

            self.assertIsInstance(ds.filters, Filter)
            self.assertEqual(ds.papers.collect().height, 6)

            # Streaming Polars metrics on Dataset LazyFrames
            norm_lf = metrics.normalized_citations(
                ds.papers, paper_fields=ds.paper_fields, multi_field="mean"
            )
            hits_lf = metrics.hit_papers(
                ds.papers,
                paper_fields=ds.paper_fields,
                percentiles=(0.01, 0.05, 0.10),
                method="fractional",
                multi_field="mean",
            )
            author_mncs = metrics.group_impact_summary(
                norm_lf.join(
                    hits_lf.select("paper_id", "hit_1pct", "hit_5pct", "hit_10pct"),
                    on="paper_id",
                ),
                ds.paper_authors,
                group_col="author_id",
                fractional_credit=True,
            ).collect(engine="streaming")
            self.assertEqual(author_mncs.height, 4)

            timing_df = metrics.career_hit_timing(ds.paper_authors, ds.papers).collect(
                engine="streaming"
            )
            team_age_df = metrics.team_career_age(ds.paper_authors, ds.papers).collect(
                engine="streaming"
            )
            ref_age_df = metrics.reference_age_stats(
                ds.paper_refs, ds.papers, include_hotspot=True
            ).collect(engine="streaming")
            reach_df = metrics.field_diversity(
                ds.paper_refs,
                ds.paper_fields,
                direction="citations",
                papers=ds.papers,
                cite_window=(0, 5),
            ).collect(engine="streaming")
            self.assertGreater(timing_df.height, 0)
            self.assertGreater(team_age_df.height, 0)
            self.assertGreater(ref_age_df.height, 0)
            self.assertGreater(reach_df.height, 0)

            # Rust-backed metrics & networks directly on Dataset LazyFrames
            cd5 = metrics.disruption_index(ds.paper_refs, ds.papers, cite_window=(0, 5))
            freshness = metrics.team_freshness(ds.paper_authors, ds.papers)
            emb_nov = metrics.embedding_novelty(ds.paper_refs, ds.paper_embeddings)
            coauth = networks.coauthorship_network(ds.paper_authors)
            holes = networks.structural_holes(coauth)
            pr = networks.sparse_pagerank(networks.citation_network(ds.paper_refs))

            for df in (cd5, freshness, emb_nov, coauth, holes, pr):
                _assert_no_nans(df)
                self.assertGreater(df.height, 0)

            # Verify remaining pure-Polars re-exports through top-level scisci.metrics
            self.assertGreater(
                metrics.citation_percentile(ds.papers, paper_fields=ds.paper_fields).collect().height,
                0,
            )
            self.assertGreater(metrics.citation_rank(ds.papers).collect().height, 0)
            self.assertGreater(
                metrics.career_hit_events(
                    ds.paper_authors,
                    ds.papers.join(hits_lf.select("paper_id", "hit_10pct"), on="paper_id"),
                    hit_col="hit_10pct",
                )
                .collect()
                .height,
                0,
            )
            self.assertGreater(metrics.author_productivity(ds.paper_authors).collect().height, 0)
            self.assertGreater(
                metrics.author_yearly_productivity(ds.paper_authors, ds.papers).collect().height, 0
            )
            self.assertGreater(
                metrics.author_career_span(ds.paper_authors, ds.papers).collect().height, 0
            )
            self.assertGreater(
                metrics.author_top_field(ds.paper_authors, ds.paper_fields).collect().height, 0
            )
            self.assertGreater(
                metrics.collaboration_scope(
                    ds.paper_authors.with_columns(pl.lit("I1").alias(Cols.AFFILIATION_ID))
                )
                .collect()
                .height,
                0,
            )
            ps_df = pl.DataFrame(
                {Cols.PAPER_ID: ["W1", "W2", "W3", "W4", "W5", "W6"], Cols.SOURCE_ID: ["S1"] * 6}
            )
            self.assertGreater(
                metrics.chaperone_status(ds.paper_authors, ds.papers, paper_sources=ps_df.lazy())
                .collect()
                .height,
                0,
            )
            self.assertGreater(metrics.journal_productivity(ps_df.lazy()).collect().height, 0)
            self.assertGreater(
                metrics.journal_yearly_productivity(ds.papers, paper_sources=ps_df.lazy())
                .collect()
                .height,
                0,
            )
            self.assertGreater(
                metrics.journal_impact_factor(
                    ds.papers, ds.paper_refs, paper_sources=ps_df.lazy()
                )
                .collect()
                .height,
                0,
            )
            fcr_synth = pl.DataFrame(
                {Cols.PAPER_ID: ["W1", "W2", "W3", "W4", "W5", "W6"], "fcr": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
            )
            self.assertGreater(
                metrics.compute_rcr_from_fcr(ds.papers, fcr_synth.lazy(), evaluation_year=2025)
                .collect()
                .height,
                0,
            )


if __name__ == "__main__":
    unittest.main()
