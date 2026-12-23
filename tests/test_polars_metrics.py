"""Unit tests for Polars-based Science of Science metric functions."""

from __future__ import annotations

import datetime as dt
import math
import unittest
from typing import Any

import polars as pl
from polars.testing import assert_frame_equal

import scisci
from scisci.author import author_profile, career_hits
from scisci.novelty import interdisciplinarity
from scisci.paper import citation_impact, rcr, ref_age
from scisci.schema import Cols, SchemaValidationError
from scisci.team import chaperone, group_impact, journal_metrics, team_age, team_geo


def author_productivity(paper_authors: Any, **kwargs: Any) -> Any:
    return author_profile(paper_authors, **kwargs)


def author_yearly_productivity(paper_authors: Any, papers: Any = None, **kwargs: Any) -> Any:
    return author_profile(paper_authors, papers, yearly=True, **kwargs)


def author_career_span(
    paper_authors: Any, papers: Any = None, *, inclusive: bool = False, **kwargs: Any
) -> Any:
    return author_profile(paper_authors, papers, inclusive=inclusive, **kwargs)


def author_top_field(paper_authors: Any, paper_fields: Any, **kwargs: Any) -> Any:
    return author_profile(paper_authors, paper_fields=paper_fields, **kwargs)


def career_hit_timing(paper_authors: Any, papers: Any, **kwargs: Any) -> Any:
    return career_hits(paper_authors, papers, detail="summary", **kwargs)


def career_hit_events(paper_authors: Any, papers: Any, **kwargs: Any) -> Any:
    return career_hits(paper_authors, papers, detail="events", **kwargs)


def normalized_citations(papers: Any, **kwargs: Any) -> Any:
    return citation_impact(papers, **kwargs)


def citation_percentile(papers: Any, *, method: Any = "hazen", **kwargs: Any) -> Any:
    return citation_impact(papers, percentile_method=method, **kwargs)


def hit_papers(papers: Any, *, method: Any = "inclusive", **kwargs: Any) -> Any:
    return citation_impact(papers, hit_method=method, **kwargs)


def citation_rank(
    papers: Any,
    *,
    rank_col: str = "citation_count",
    ascending: bool = True,
    normalized: bool = False,
    tie_method: Any = "average",
    **kwargs: Any,
) -> Any:
    return citation_impact(
        papers,
        citation_col=rank_col,
        rank_ascending=ascending,
        rank_normalized=normalized,
        rank_tie_method=tie_method,
        **kwargs,
    )


group_impact_summary = group_impact
reference_age_stats = ref_age
team_career_age = team_age


def compute_rcr_from_fcr(
    papers: Any,
    fcr: Any = None,
    *,
    evaluation_year: int | None = None,
    n_bins: int = 20,
    jcr_col: str = "jcr2",
    **kwargs: Any,
) -> Any:
    return rcr(
        papers,
        fcr=fcr,
        eval_year=evaluation_year,
        num_bins=n_bins,
        jcr_col=jcr_col,
        **kwargs,
    )


def journal_productivity(paper_sources: Any, **kwargs: Any) -> Any:
    return journal_metrics(paper_sources, **kwargs)


def journal_yearly_productivity(papers: Any, **kwargs: Any) -> Any:
    return journal_metrics(papers, yearly=True, **kwargs)


def journal_impact_factor(papers: Any, paper_refs: Any, **kwargs: Any) -> Any:
    return journal_metrics(papers, paper_refs, yearly=True, **kwargs)


def field_diversity(paper_refs: Any, paper_fields: Any, **kwargs: Any) -> Any:
    return interdisciplinarity(paper_fields, paper_refs, method="diversity", **kwargs)


def chaperone_status(
    paper_authors: Any, papers: Any, *, level: str = "author_paper", **kwargs: Any
) -> Any:
    mapped = "author" if level == "author_paper" else level
    return chaperone(paper_authors, papers, level=mapped, **kwargs)  # type: ignore[arg-type]


def collaboration_scope(paper_authors: Any, affiliations: Any = None, **kwargs: Any) -> Any:
    return team_geo(paper_authors, affiliations, mode="scope", **kwargs)


_ = scisci


def _assert_lazy_eager_equal(
    test: unittest.TestCase,
    eager_df: pl.DataFrame,
    lazy_lf: pl.LazyFrame,
    *,
    sort_by: str | list[str],
) -> None:
    """Assert eager returns DataFrame, lazy returns LazyFrame, and streaming results match."""
    test.assertIsInstance(eager_df, pl.DataFrame)
    test.assertIsInstance(lazy_lf, pl.LazyFrame)
    collected = lazy_lf.collect(engine="streaming")
    assert_frame_equal(
        eager_df.sort(sort_by),
        collected.sort(sort_by),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


class TestHitMetrics(unittest.TestCase):
    """Tests for `scisci.paper.citation_impact`, `scisci.team.group_impact`, and `scisci.author.career_hits`."""

    def test_normalized_citations_per_field_mean_and_fallback(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5"],
                Cols.YEAR: [2020, 2020, 2020, 2020, 2021],
                Cols.CITED_BY_COUNT: [10, 2, 0, 4, 0],
            }
        )
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P3", "P1", "P4", "P5"],
                Cols.FIELD_ID: ["F1", "F1", "F1", "F1", "F2", "F2", "F1"],
            }
        )

        # Default citation_col="citation_count" falls back to cited_by_count.
        eager = normalized_citations(papers, paper_fields=pf)
        lazy = normalized_citations(papers.lazy(), paper_fields=pf.lazy())
        _assert_lazy_eager_equal(self, eager, lazy, sort_by=[Cols.PAPER_ID, Cols.FIELD_ID])

        by_pf = {(r[Cols.PAPER_ID], r[Cols.FIELD_ID]): r for r in eager.to_dicts()}
        # (F1, 2020): P1=10, P2=2, P3=0 => c0 = 4.0
        self.assertAlmostEqual(by_pf[("P1", "F1")]["c0"], 4.0)
        self.assertAlmostEqual(by_pf[("P1", "F1")][Cols.NORMALIZED_CITATIONS], 2.5)
        self.assertAlmostEqual(by_pf[("P2", "F1")][Cols.NORMALIZED_CITATIONS], 0.5)
        self.assertAlmostEqual(by_pf[("P3", "F1")][Cols.NORMALIZED_CITATIONS], 0.0)
        # (F2, 2020): P1=10, P4=4 => c0 = 7.0 => P1=10/7, P4=4/7
        self.assertAlmostEqual(by_pf[("P1", "F2")][Cols.NORMALIZED_CITATIONS], 10.0 / 7.0)
        # (F1, 2021): P5=0 => c0 = 0.0 => normalized_citations = None
        self.assertAlmostEqual(by_pf[("P5", "F1")]["c0"], 0.0)
        self.assertIsNone(by_pf[("P5", "F1")][Cols.NORMALIZED_CITATIONS])

        # Every positive-c0 cohort has exact mean c_f == 1.0
        f1_2020_vals = [by_pf[(pid, "F1")][Cols.NORMALIZED_CITATIONS] for pid in ("P1", "P2", "P3")]
        self.assertAlmostEqual(sum(f1_2020_vals) / len(f1_2020_vals), 1.0)

        # multi_field="mean" averages P1 across F1 (2.5) and F2 (10/7)
        mean_df = normalized_citations(papers, paper_fields=pf, multi_field="mean")
        mean_by_id = {r[Cols.PAPER_ID]: r for r in mean_df.to_dicts()}
        self.assertEqual(mean_by_id["P1"]["field_count"], 2)
        self.assertAlmostEqual(
            mean_by_id["P1"][Cols.NORMALIZED_CITATIONS],
            0.5 * (2.5 + 10.0 / 7.0),
        )

        # Passing paper_fields while grouping only by year avoids duplicating multi-field P1
        yr_only = normalized_citations(papers, paper_fields=pf, group_cols=(Cols.YEAR,))
        self.assertEqual(yr_only.height, 5)

        # Global cohort group_cols=()
        global_df = normalized_citations(papers, group_cols=())
        self.assertAlmostEqual(global_df["c0"][0], 16.0 / 5.0)

        # Custom column overrides
        custom = papers.rename({Cols.PAPER_ID: "pid", Cols.YEAR: "yr", Cols.CITED_BY_COUNT: "c5"})
        custom_out = normalized_citations(custom, citation_col="c5", paper_col="pid", year_col="yr")
        self.assertIn("pid", custom_out.columns)
        self.assertIn("c5", custom_out.columns)

    def test_citation_percentile_hazen_mean_50_and_strict(self) -> None:
        # Skewed distribution with heavy ties + all-tied cohort + singleton cohort
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [*(f"A{i}" for i in range(7)), *(f"B{i}" for i in range(4)), "C0"],
                Cols.YEAR: [*[2020] * 7, *[2021] * 4, 2022],
                "citation_count": [0, 0, 0, 5, 5, 10, 100, 3, 3, 3, 3, 42],
            }
        )

        hazen_df = citation_percentile(papers, method="hazen")
        hazen_lf = citation_percentile(papers.lazy(), method="hazen")
        _assert_lazy_eager_equal(self, hazen_df, hazen_lf, sort_by=Cols.PAPER_ID)

        # Exact Hazen cohort mean == 50.0 for EVERY cohort despite ties!
        cohort_means = (
            hazen_df.group_by(Cols.YEAR)
            .agg(pl.col("citation_percentile").mean().alias("mean_pct"))
            .sort(Cols.YEAR)
        )
        for row in cohort_means.to_dicts():
            self.assertAlmostEqual(row["mean_pct"], 50.0, places=10)

        by_id = {r[Cols.PAPER_ID]: r["citation_percentile"] for r in hazen_df.to_dicts()}
        # 2020 (N=7): c=0 has n_<=0, n_==3 -> 100*(0 + 1.5)/7
        self.assertAlmostEqual(by_id["A0"], 100.0 * 1.5 / 7.0)
        self.assertAlmostEqual(by_id["A2"], 100.0 * 1.5 / 7.0)
        # c=5 has n_<=3, n_==2 -> 100*(3 + 1.0)/7
        self.assertAlmostEqual(by_id["A3"], 100.0 * 4.0 / 7.0)
        # c=100 has n_<=6, n_==1 -> 100*(6 + 0.5)/7
        self.assertAlmostEqual(by_id["A6"], 100.0 * 6.5 / 7.0)
        # All-tied 2021 & singleton 2022 -> exactly 50.0
        self.assertAlmostEqual(by_id["B0"], 50.0)
        self.assertAlmostEqual(by_id["C0"], 50.0)

        # Strict percentile: 100 * n_< / N
        strict_df = citation_percentile(papers, method="strict")
        s_by_id = {r[Cols.PAPER_ID]: r["citation_percentile"] for r in strict_df.to_dicts()}
        self.assertAlmostEqual(s_by_id["A0"], 0.0)
        self.assertAlmostEqual(s_by_id["A3"], 100.0 * 3.0 / 7.0)
        self.assertAlmostEqual(s_by_id["A6"], 100.0 * 6.0 / 7.0)
        self.assertAlmostEqual(s_by_id["B0"], 0.0)

        # Multi-field mean percentile
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: ["A0", "A6", "A6", "A3"],
                Cols.FIELD_ID: ["F1", "F1", "F2", "F2"],
            }
        )
        mf_pct = citation_percentile(papers, paper_fields=pf, multi_field="mean")
        # In F1 (A0=0, A6=100): A6=75.0; in F2 (A3=5, A6=100): A6=75.0 => mean=75.0
        a6_pct = mf_pct.filter(pl.col(Cols.PAPER_ID) == "A6")["citation_percentile"][0]
        self.assertAlmostEqual(a6_pct, 75.0)

    def test_hit_papers_inclusive_fractional_waltman_schreiber_and_multi_field(self) -> None:
        # 10 papers in (F1, 2020) with boundary ties at 50, 10, and 0
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"W{i}" for i in range(10)],
                Cols.YEAR: [2020] * 10,
                "citation_count": [100, 50, 50, 10, 10, 10, 5, 1, 0, 0],
            }
        )
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: [*(f"W{i}" for i in range(10)), "W0", "W1"],
                Cols.FIELD_ID: [*["F1"] * 10, "F2", "F2"],
            }
        )

        # Inclusive (default require_positive=True)
        inc_df = hit_papers(
            papers,
            paper_fields=pf,
            percentiles=(0.025, 0.10, 0.20, 0.90),
            method="inclusive",
        )
        inc_lf = hit_papers(
            papers.lazy(),
            paper_fields=pf.lazy(),
            percentiles=(0.025, 0.10, 0.20, 0.90),
            method="inclusive",
        )
        _assert_lazy_eager_equal(self, inc_df, inc_lf, sort_by=[Cols.PAPER_ID, Cols.FIELD_ID])
        self.assertIn("hit_2.5pct", inc_df.columns)

        f1_inc = inc_df.filter(pl.col(Cols.FIELD_ID) == "F1").sort(Cols.PAPER_ID)
        self.assertEqual(f1_inc["hit_10pct"].to_list(), [True, *[False] * 9])
        self.assertEqual(f1_inc["hit_20pct"].to_list(), [True, True, True, *[False] * 7])
        # Uncited W8, W9 must NOT be inclusive hits even at 90%
        self.assertEqual(f1_inc["hit_90pct"].to_list()[-2:], [False, False])

        # require_positive=False allows uncited hits when threshold reaches 0 tie block
        inc_zero = hit_papers(
            papers, percentiles=(0.90,), method="inclusive", require_positive=False
        ).sort(Cols.PAPER_ID)
        self.assertEqual(inc_zero["hit_90pct"].to_list()[-2:], [True, True])

        # Waltman & Schreiber (2013) fractional: exact sum == q * N for ALL q (even across 0 ties!)
        frac_df = hit_papers(
            papers,
            paper_fields=pf,
            percentiles=(0.10, 0.20, 0.50, 0.90),
            method="fractional",
        )
        f1_frac = frac_df.filter(pl.col(Cols.FIELD_ID) == "F1").sort(Cols.PAPER_ID)

        # Top 20% (q*N = 2.0): W0=1.0; W1 & W2 split remaining 1.0 -> 0.5 each
        h20 = f1_frac["hit_20pct"].to_list()
        self.assertAlmostEqual(h20[0], 1.0)
        self.assertAlmostEqual(h20[1], 0.5)
        self.assertAlmostEqual(h20[2], 0.5)
        self.assertAlmostEqual(h20[3], 0.0)
        # Top 50% (q*N = 5.0): W0,W1,W2 = 1.0 (3 slots); W3,W4,W5 tie for 2 remaining -> 2/3 each
        h50 = f1_frac["hit_50pct"].to_list()
        self.assertAlmostEqual(h50[3], 2.0 / 3.0)
        self.assertAlmostEqual(h50[4], 2.0 / 3.0)
        self.assertAlmostEqual(h50[5], 2.0 / 3.0)
        # Top 90% (q*N = 9.0): W0..W7 = 1.0 (8 slots); W8,W9 tie at 0 for 1 remaining -> 0.5 each
        h90 = f1_frac["hit_90pct"].to_list()
        self.assertAlmostEqual(h90[8], 0.5)
        self.assertAlmostEqual(h90[9], 0.5)

        for q, col in (
            (0.10, "hit_10pct"),
            (0.20, "hit_20pct"),
            (0.50, "hit_50pct"),
            (0.90, "hit_90pct"),
        ):
            # Verify EXACT cohort sum == q * N and cohort mean == q for BOTH F1 (N=10) and F2 (N=2)!
            for fid, n in (("F1", 10), ("F2", 2)):
                sub = frac_df.filter(pl.col(Cols.FIELD_ID) == fid)[col].to_list()
                self.assertAlmostEqual(sum(sub), q * n, places=10)
                self.assertAlmostEqual(sum(sub) / n, q, places=10)

        # Fractional with require_positive=True zeros uncited papers
        frac_pos = hit_papers(
            papers, percentiles=(0.90,), method="fractional", require_positive=True
        ).sort(Cols.PAPER_ID)
        self.assertEqual(frac_pos["hit_90pct"].to_list()[-2:], [0.0, 0.0])

        # Multi-field aggregation: "any" vs "mean"
        any_inc = hit_papers(
            papers, paper_fields=pf, percentiles=(0.20,), method="inclusive", multi_field="any"
        )
        mean_inc = hit_papers(
            papers, paper_fields=pf, percentiles=(0.20,), method="inclusive", multi_field="mean"
        )
        any_frac = hit_papers(
            papers, paper_fields=pf, percentiles=(0.20,), method="fractional", multi_field="any"
        )
        mean_frac = hit_papers(
            papers, paper_fields=pf, percentiles=(0.20,), method="fractional", multi_field="mean"
        )

        self.assertTrue(any_inc.filter(pl.col(Cols.PAPER_ID) == "W1")["hit_20pct"][0])
        self.assertAlmostEqual(mean_inc.filter(pl.col(Cols.PAPER_ID) == "W1")["hit_20pct"][0], 0.5)
        self.assertAlmostEqual(any_frac.filter(pl.col(Cols.PAPER_ID) == "W1")["hit_20pct"][0], 0.5)
        self.assertAlmostEqual(
            mean_frac.filter(pl.col(Cols.PAPER_ID) == "W1")["hit_20pct"][0], 0.25
        )

    def test_group_impact_summary_full_and_fractional_credit(self) -> None:
        # P1 appears in 2 fields (must collapse to CWTS field mean before entity join!)
        papers_metrics = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P3"],
                Cols.FIELD_ID: ["F1", "F2", "F1", "F1"],
                Cols.NORMALIZED_CITATIONS: [2.0, 4.0, 1.0, None],
                "citation_percentile": [80.0, 90.0, 50.0, 20.0],
                "hit_10pct": [True, False, True, False],
                "hit_50pct": [1.0, 1.0, 0.5, 0.0],
            }
        )
        paper_authors = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P1", "P2", "P3", "P3"],
                Cols.AUTHOR_ID: ["A1", "A1", "A2", "A1", "A2", "A3"],
            }
        )

        full_df = group_impact_summary(papers_metrics, paper_authors)
        full_lf = group_impact_summary(papers_metrics.lazy(), paper_authors.lazy())
        _assert_lazy_eager_equal(self, full_df, full_lf, sort_by=Cols.AUTHOR_ID)

        by_a = {r[Cols.AUTHOR_ID]: r for r in full_df.to_dicts()}
        self.assertEqual(by_a["A1"]["pub_count"], 2)
        self.assertAlmostEqual(by_a["A1"]["mncs"], 2.0)
        self.assertAlmostEqual(by_a["A1"]["mean_percentile"], 67.5)
        self.assertAlmostEqual(by_a["A1"]["hit_count_10pct"], 1.5)
        self.assertAlmostEqual(by_a["A1"]["pp_top_10pct"], 0.75)
        # A2 (P1, P3): P3 has norm=None -> mncs uses ONLY valid P1 = 3.0!
        self.assertEqual(by_a["A2"]["pub_count"], 2)
        self.assertAlmostEqual(by_a["A2"]["mncs"], 3.0)
        self.assertAlmostEqual(by_a["A2"]["mean_percentile"], 52.5)
        # A3 (P3 only): norm=None -> mncs=None
        self.assertEqual(by_a["A3"]["pub_count"], 1)
        self.assertIsNone(by_a["A3"]["mncs"])

        # Fractional credit: w(A1,P1)=0.5, w(A1,P2)=1.0 => pub_count=1.5
        frac_df = group_impact_summary(papers_metrics, paper_authors, fractional_credit=True)
        f_by_a = {r[Cols.AUTHOR_ID]: r for r in frac_df.to_dicts()}
        self.assertAlmostEqual(f_by_a["A1"]["pub_count"], 1.5)
        self.assertAlmostEqual(f_by_a["A1"]["mncs"], (0.5 * 3.0 + 1.0 * 1.0) / 1.5)
        self.assertAlmostEqual(f_by_a["A1"]["hit_count_10pct"], 0.5 * 0.5 + 1.0 * 1.0)
        self.assertAlmostEqual(f_by_a["A1"]["pp_top_10pct"], 1.25 / 1.5)

        # Works for venue grouping with explicit custom hit column
        paper_sources = pl.DataFrame(
            {Cols.PAPER_ID: ["P1", "P2", "P3"], Cols.SOURCE_ID: ["V1", "V1", "V2"]}
        )
        v_df = group_impact_summary(
            papers_metrics.rename({"hit_10pct": "custom_hit"}),
            paper_sources,
            group_col=Cols.SOURCE_ID,
            hit_cols=["custom_hit"],
        )
        self.assertIn("pp_top_custom_hit", v_df.columns)
        self.assertIn("hit_count_custom_hit", v_df.columns)

    def test_career_hit_timing_sinatra_liu_and_goh_barabasi_burstiness(self) -> None:
        # Author A1: 8 papers (2010..2017), regular periodic hits at k=1,3,5,7 (gaps 2,2,2 -> B=-1.0)
        #   highest impact at k=5 (2014, c=100), 2nd highest at k=7 (2016, c=80)
        # Author A2: 14 papers (2000..2013), bursty hits at k=1,2,3,13 (gaps 1,1,10 -> B > 0)
        #   tie for max impact at k=2 (2001) and k=13 (2012) both c=50
        # Author A3: singleton paper (2020, c=10, hit=True)
        # Author A4: 2 uncited papers (2015, 2018, c=0, hit=False)
        # Author A5: 2 papers in SAME year 2020 (T=0, 2 hits -> m=2 so burstiness=None, mean gap=1.0)
        rows_p: list[dict[str, object]] = []
        rows_pa: list[dict[str, object]] = []

        a1_cites = [20, 5, 30, 2, 100, 1, 80, 4]
        a1_hits = [True, False, True, False, True, False, True, False]
        for idx, (c, h) in enumerate(zip(a1_cites, a1_hits, strict=True)):
            pid = f"A1_P{idx:02d}"
            rows_p.append(
                {
                    Cols.PAPER_ID: pid,
                    Cols.YEAR: 2010 + idx,
                    Cols.PUBLICATION_DATE: dt.date(2010 + idx, 6, 1),
                    "citation_count": c,
                    "is_hit": h,
                }
            )
            rows_pa.append({Cols.PAPER_ID: pid, Cols.AUTHOR_ID: "A1"})

        a2_cites = [10, 50, 25, 1, 1, 1, 1, 1, 1, 1, 1, 1, 50, 2]
        a2_hits = [i in (0, 1, 2, 12) for i in range(14)]
        for idx, (c, h) in enumerate(zip(a2_cites, a2_hits, strict=True)):
            pid = f"A2_P{idx:02d}"
            rows_p.append(
                {
                    Cols.PAPER_ID: pid,
                    Cols.YEAR: 2000 + idx,
                    Cols.PUBLICATION_DATE: dt.date(2000 + idx, 3, 15),
                    "citation_count": c,
                    "is_hit": h,
                }
            )
            rows_pa.append({Cols.PAPER_ID: pid, Cols.AUTHOR_ID: "A2"})

        rows_p.append(
            {
                Cols.PAPER_ID: "A3_P00",
                Cols.YEAR: 2020,
                Cols.PUBLICATION_DATE: dt.date(2020, 1, 1),
                "citation_count": 10,
                "is_hit": True,
            }
        )
        rows_pa.append({Cols.PAPER_ID: "A3_P00", Cols.AUTHOR_ID: "A3"})

        for idx, yr in enumerate((2015, 2018)):
            pid = f"A4_P{idx:02d}"
            rows_p.append(
                {
                    Cols.PAPER_ID: pid,
                    Cols.YEAR: yr,
                    Cols.PUBLICATION_DATE: dt.date(yr, 1, 1),
                    "citation_count": 0,
                    "is_hit": False,
                }
            )
            rows_pa.append({Cols.PAPER_ID: pid, Cols.AUTHOR_ID: "A4"})

        for idx, (month, c) in enumerate(((2, 15), (9, 30))):
            pid = f"A5_P{idx:02d}"
            rows_p.append(
                {
                    Cols.PAPER_ID: pid,
                    Cols.YEAR: 2020,
                    Cols.PUBLICATION_DATE: dt.date(2020, month, 1),
                    "citation_count": c,
                    "is_hit": True,
                }
            )
            rows_pa.append({Cols.PAPER_ID: pid, Cols.AUTHOR_ID: "A5"})

        papers = pl.DataFrame(rows_p)
        pa = pl.DataFrame(rows_pa)

        res_df = career_hit_timing(pa, papers, hit_col="is_hit")
        res_lf = career_hit_timing(pa.lazy(), papers.lazy(), hit_col="is_hit")
        _assert_lazy_eager_equal(self, res_df, res_lf, sort_by=Cols.AUTHOR_ID)

        by_a = {r[Cols.AUTHOR_ID]: r for r in res_df.to_dicts()}

        # A1: k*=5, N=8 -> n_star_norm=5/8=0.625; t*=4, T=7 -> t_star_norm=4/7
        self.assertAlmostEqual(by_a["A1"]["n_star"], 5.0)
        self.assertEqual(by_a["A1"]["n_total"], 8)
        self.assertAlmostEqual(by_a["A1"]["n_star_norm"], 5.0 / 8.0)
        self.assertAlmostEqual(by_a["A1"]["t_star"], 4.0)
        self.assertEqual(by_a["A1"]["career_length"], 7)
        self.assertAlmostEqual(by_a["A1"]["t_star_norm"], 4.0 / 7.0)
        self.assertEqual(by_a["A1"]["top2_index_gap"], 2)
        self.assertAlmostEqual(by_a["A1"]["top2_index_gap_norm"], 2.0 / 8.0)
        self.assertEqual(by_a["A1"]["top2_year_gap"], 2)
        self.assertAlmostEqual(by_a["A1"]["top2_year_gap_norm"], 2.0 / 7.0)
        self.assertEqual(by_a["A1"]["hit_count"], 4)
        self.assertAlmostEqual(by_a["A1"]["mean_inter_hit_index_gap"], 2.0)
        self.assertAlmostEqual(by_a["A1"]["std_inter_hit_index_gap"], 0.0)
        self.assertAlmostEqual(by_a["A1"]["burstiness"], -1.0)

        # A2: bursty hits at k=1,2,3,13 -> gaps [1, 1, 10]
        mu_expected = 4.0
        sigma_expected = math.sqrt(27.0)
        b_expected = (sigma_expected - mu_expected) / (sigma_expected + mu_expected)
        self.assertAlmostEqual(by_a["A2"]["mean_inter_hit_index_gap"], mu_expected)
        self.assertAlmostEqual(by_a["A2"]["std_inter_hit_index_gap"], sigma_expected)
        self.assertAlmostEqual(by_a["A2"]["burstiness"], b_expected)
        self.assertGreater(by_a["A2"]["burstiness"], 0.0)
        self.assertAlmostEqual(by_a["A2"]["n_star"], 2.0)

        # A5 (same-year T=0, 2 hits): t_star_norm=None, top2_year_gap_norm=None, burstiness=None
        self.assertEqual(by_a["A5"]["career_length"], 0)
        self.assertIsNone(by_a["A5"]["t_star_norm"])
        self.assertEqual(by_a["A5"]["top2_year_gap"], 0)
        self.assertIsNone(by_a["A5"]["top2_year_gap_norm"])
        self.assertEqual(by_a["A5"]["hit_count"], 2)
        self.assertAlmostEqual(by_a["A5"]["mean_inter_hit_index_gap"], 1.0)
        self.assertIsNone(by_a["A5"]["std_inter_hit_index_gap"])
        self.assertIsNone(by_a["A5"]["burstiness"])

        # Verify tie_break="last" and "mean", plus n_norm_mode="zero_one"
        res_last = career_hit_timing(pa, papers, tie_break="last", n_norm_mode="zero_one")
        a2_last = res_last.filter(pl.col(Cols.AUTHOR_ID) == "A2").to_dicts()[0]
        self.assertAlmostEqual(a2_last["n_star"], 13.0)
        self.assertAlmostEqual(a2_last["n_star_norm"], 12.0 / 13.0)
        a3_z1 = res_last.filter(pl.col(Cols.AUTHOR_ID) == "A3").to_dicts()[0]
        self.assertIsNone(a3_z1["n_star_norm"])

        res_mean = career_hit_timing(pa, papers, tie_break="mean")
        a2_mean = res_mean.filter(pl.col(Cols.AUTHOR_ID) == "A2").to_dicts()[0]
        self.assertAlmostEqual(a2_mean["n_star"], 7.5)
        self.assertAlmostEqual(a2_mean["t_star"], 6.5)

        # A3 singleton
        self.assertAlmostEqual(by_a["A3"]["n_star_norm"], 1.0)
        self.assertIsNone(by_a["A3"]["t_star_norm"])
        self.assertIsNone(by_a["A3"]["top2_index_gap"])
        self.assertIsNone(by_a["A3"]["burstiness"])

        # A4 all-zero impact with require_positive_max=True vs False
        self.assertIsNone(by_a["A4"]["n_star"])
        self.assertIsNone(by_a["A4"]["top2_index_gap"])
        self.assertEqual(by_a["A4"]["hit_count"], 0)
        res_allow_zero = career_hit_timing(pa, papers, require_positive_max=False)
        a4_zero = res_allow_zero.filter(pl.col(Cols.AUTHOR_ID) == "A4").to_dicts()[0]
        self.assertAlmostEqual(a4_zero["n_star"], 1.0)

        # min_papers=5 filters out A3, A4, A5
        filtered = career_hit_timing(pa, papers, min_papers=5)
        self.assertEqual(set(filtered[Cols.AUTHOR_ID].to_list()), {"A1", "A2"})

        # Per-hit events table
        events_df = career_hit_events(pa, papers, hit_col="is_hit")
        events_lf = career_hit_events(pa.lazy(), papers.lazy(), hit_col="is_hit")
        _assert_lazy_eager_equal(
            self, events_df, events_lf, sort_by=[Cols.AUTHOR_ID, "career_index"]
        )
        a1_ev = events_df.filter(pl.col(Cols.AUTHOR_ID) == "A1").sort("career_index")
        self.assertEqual(a1_ev["career_index"].to_list(), [1, 3, 5, 7])
        self.assertEqual(a1_ev["prev_hit_index_gap"].to_list(), [None, 2, 2, 2])
        self.assertEqual(a1_ev["prev_hit_year_gap"].to_list(), [None, 2, 2, 2])

    def test_citation_rank_normalized_dense_and_singleton_guard(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                Cols.YEAR: [2020, 2020, 2020, 2021],
                "citation_count": [10, 10, 30, 5],
            }
        )
        rk_df = citation_rank(papers, ascending=True, normalized=True)
        rk_lf = citation_rank(papers.lazy(), ascending=True, normalized=True)
        _assert_lazy_eager_equal(self, rk_df, rk_lf, sort_by=Cols.PAPER_ID)

        by_id = {r[Cols.PAPER_ID]: r["citation_rank"] for r in rk_df.to_dicts()}
        self.assertAlmostEqual(by_id["P1"], 0.25)
        self.assertAlmostEqual(by_id["P2"], 0.25)
        self.assertAlmostEqual(by_id["P3"], 1.0)
        # Singleton 2021 -> 0.0 (not NaN!)
        self.assertAlmostEqual(by_id["P4"], 0.0)

        # Descending unnormalized & dense normalized
        desc_df = citation_rank(papers, ascending=False, normalized=False, group_cols=())
        d_by_id = {r[Cols.PAPER_ID]: r["citation_rank"] for r in desc_df.to_dicts()}
        self.assertAlmostEqual(d_by_id["P3"], 0.0)
        self.assertAlmostEqual(d_by_id["P4"], 3.0)

        dense_df = citation_rank(papers, tie_method="dense", normalized=True)
        dn_by_id = {r[Cols.PAPER_ID]: r["citation_rank"] for r in dense_df.to_dicts()}
        self.assertAlmostEqual(dn_by_id["P1"], 0.0)
        self.assertAlmostEqual(dn_by_id["P3"], 1.0)
        self.assertAlmostEqual(dn_by_id["P4"], 0.0)


class TestReferenceAgeMetrics(unittest.TestCase):
    """Tests for `scisci.paper.ref_age` (Mukherjee 2017 & Price Index)."""

    def test_reference_age_stats_price_index_policies_and_hotspot(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["R0", "R1", "R2", "R3", "R4", "P1", "P2", "P3", "P4", "P_OLD"],
                Cols.YEAR: [2020, 2019, 2015, 2010, 2000, 2020, 2020, 2015, 2020, 2020],
            }
        )
        # P1 (2020): ages [0, 1, 5, 10, 20] (plus dup R2 & self-loop P1->P1) -> low mean, high CV
        # P_OLD (2020): ages [10, 20] -> higher mean (15), lower CV (sqrt(50)/15 = 0.471)
        # P2 (2020): age [5] -> m=1
        # P3 (2015): age [-5] -> negative-age only
        # P4 (2020): no refs
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [
                    "P1",
                    "P1",
                    "P1",
                    "P1",
                    "P1",
                    "P1",
                    "P1",
                    "P_OLD",
                    "P_OLD",
                    "P2",
                    "P3",
                ],
                Cols.CITED_PAPER_ID: [
                    "R0",
                    "R1",
                    "R2",
                    "R2",
                    "R3",
                    "R4",
                    "P1",
                    "R3",
                    "R4",
                    "R2",
                    "R0",
                ],
            }
        )

        df = reference_age_stats(refs, papers, price_window=5, drop_negative_ages=True)
        lf = reference_age_stats(
            refs.lazy(), papers.lazy(), price_window=5, drop_negative_ages=True
        )
        _assert_lazy_eager_equal(self, df, lf, sort_by=Cols.PAPER_ID)

        by_id = {r[Cols.PAPER_ID]: r for r in df.to_dicts()}
        self.assertEqual(set(by_id.keys()), {"P1", "P_OLD", "P2", "P3"})

        p1 = by_id["P1"]
        expected_mean = 36.0 / 5.0
        expected_std = math.sqrt(sum((a - expected_mean) ** 2 for a in (0, 1, 5, 10, 20)) / 4.0)
        self.assertEqual(p1["ref_count"], 5)
        self.assertAlmostEqual(p1["mean_ref_age"], expected_mean)
        self.assertAlmostEqual(p1["median_ref_age"], 5.0)
        self.assertAlmostEqual(p1["std_ref_age"], expected_std)
        self.assertAlmostEqual(p1["cv_ref_age"], expected_std / expected_mean)
        self.assertAlmostEqual(p1["p10_ref_age"], 0.4)
        self.assertAlmostEqual(p1["p90_ref_age"], 16.0)
        self.assertAlmostEqual(p1["iqr_ref_age"], 9.0)
        self.assertAlmostEqual(p1["price_index"], 0.6)

        # P2 (m=1)
        p2 = by_id["P2"]
        self.assertEqual(p2["ref_count"], 1)
        self.assertAlmostEqual(p2["mean_ref_age"], 5.0)
        self.assertAlmostEqual(p2["iqr_ref_age"], 0.0)
        self.assertIsNone(p2["std_ref_age"])
        self.assertIsNone(p2["cv_ref_age"])
        self.assertAlmostEqual(p2["price_index"], 1.0)

        # P2 with ddof=0: std=0.0, cv still None (m < 2)
        df_ddof0 = reference_age_stats(refs, papers, ddof=0)
        p2_d0 = df_ddof0.filter(pl.col(Cols.PAPER_ID) == "P2").to_dicts()[0]
        self.assertAlmostEqual(p2_d0["std_ref_age"], 0.0)
        self.assertIsNone(p2_d0["cv_ref_age"])

        # P3 (negative age dropped -> m=0)
        p3 = by_id["P3"]
        self.assertEqual(p3["ref_count"], 0)
        self.assertIsNone(p3["mean_ref_age"])
        self.assertIsNone(p3["price_index"])

        # Keep negative ages: P3 age=-5 does NOT count toward Price index
        df_keep = reference_age_stats(refs, papers, drop_negative_ages=False)
        p3_keep = df_keep.filter(pl.col(Cols.PAPER_ID) == "P3").to_dicts()[0]
        self.assertEqual(p3_keep["ref_count"], 1)
        self.assertAlmostEqual(p3_keep["mean_ref_age"], -5.0)
        self.assertAlmostEqual(p3_keep["price_index"], 0.0)

        # Zero negative ages
        df_zero = reference_age_stats(refs, papers, negative_policy="zero")
        p3_zero = df_zero.filter(pl.col(Cols.PAPER_ID) == "P3").to_dicts()[0]
        self.assertAlmostEqual(p3_zero["mean_ref_age"], 0.0)
        self.assertAlmostEqual(p3_zero["price_index"], 1.0)

        # include_hotspot=True: in 2020 cohort, P1 has mean 7.2 < median & CV 1.13 > median!
        df_hs = reference_age_stats(refs, papers, include_all_papers=True, include_hotspot=True)
        hs_map = {r[Cols.PAPER_ID]: r for r in df_hs.to_dicts()}
        self.assertTrue(hs_map["P1"]["is_hotspot"])
        self.assertFalse(hs_map["P_OLD"]["is_hotspot"])
        self.assertIsNone(hs_map["P4"]["is_hotspot"])
        self.assertEqual(hs_map["P4"]["ref_count"], 0)

        # Pre-joined citing_year/cited_year works without passing papers
        prejoined = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["X1", "X1"],
                Cols.CITED_PAPER_ID: ["Y1", "Y2"],
                Cols.CITING_YEAR: [2020, 2020],
                Cols.CITED_YEAR: [2018, 2012],
            }
        )
        pj_out = reference_age_stats(prejoined)
        self.assertAlmostEqual(pj_out["mean_ref_age"][0], 5.0)
        self.assertAlmostEqual(pj_out["price_index"][0], 0.5)


class TestTeamMetrics(unittest.TestCase):
    """Tests for `scisci.team` (career age, collaboration scope, chaperone status)."""

    def test_team_career_age_dedup_positions_and_solo(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                Cols.YEAR: [2010, 2015, 2020, 2020],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P3", "P3", "P3", "P4"],
                Cols.AUTHOR_ID: ["A1", "A2", "A3", "A2", "A1", "A1", "A1"],
                Cols.AUTHOR_POSITION: [1, 1, 1, 2, 3, 3, 1],
            }
        )

        df = team_career_age(pa, papers, rookie_max_age=5)
        lf = team_career_age(pa.lazy(), papers.lazy(), rookie_max_age=5)
        _assert_lazy_eager_equal(self, df, lf, sort_by=Cols.PAPER_ID)

        by_id = {r[Cols.PAPER_ID]: r for r in df.to_dicts()}
        p3 = by_id["P3"]
        self.assertEqual(p3[Cols.TEAM_SIZE], 3)
        self.assertAlmostEqual(p3["mean_career_age"], 5.0)
        self.assertAlmostEqual(p3["min_career_age"], 0.0)
        self.assertAlmostEqual(p3["max_career_age"], 10.0)
        self.assertAlmostEqual(p3["std_career_age"], 5.0)
        self.assertAlmostEqual(p3["career_age_span"], 10.0)
        self.assertAlmostEqual(p3["rookie_fraction"], 2.0 / 3.0)
        self.assertAlmostEqual(p3["first_author_age"], 0.0)
        self.assertAlmostEqual(p3["last_author_age"], 10.0)

        p4 = by_id["P4"]
        self.assertEqual(p4[Cols.TEAM_SIZE], 1)
        self.assertIsNone(p4["std_career_age"])
        self.assertAlmostEqual(p4["career_age_span"], 0.0)
        self.assertAlmostEqual(p4["first_author_age"], 10.0)
        self.assertAlmostEqual(p4["last_author_age"], 10.0)

        no_pos = team_career_age(pa.drop(Cols.AUTHOR_POSITION), papers)
        self.assertTrue(no_pos["first_author_age"].is_null().all())
        self.assertTrue(no_pos["last_author_age"].is_null().all())

    def test_collaboration_scope_institutions_countries_and_nulls(self) -> None:
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P5"],
                Cols.AUTHOR_ID: ["A1", "A2", "A1", "A2", "A1", "A2", "A1", "A1"],
                Cols.AFFILIATION_ID: ["I1", "I1", "I1", "I2", "I1", "I3", "I4", None],
            }
        )
        affs = pl.DataFrame(
            {
                Cols.AFFILIATION_ID: ["I1", "I2", "I3", "I4"],
                Cols.COUNTRY_CODE: ["US", "US", "GB", None],
            }
        )

        df = collaboration_scope(pa, affs)
        lf = collaboration_scope(pa.lazy(), affs.lazy())
        _assert_lazy_eager_equal(self, df, lf, sort_by=Cols.PAPER_ID)

        by_id = {r[Cols.PAPER_ID]: r for r in df.to_dicts()}
        self.assertEqual(by_id["P1"]["num_institutions"], 1)
        self.assertEqual(by_id["P1"]["num_countries"], 1)
        self.assertFalse(by_id["P1"]["is_cross_institution"])
        self.assertFalse(by_id["P1"]["is_international"])
        self.assertEqual(by_id["P2"]["num_institutions"], 2)
        self.assertEqual(by_id["P2"]["num_countries"], 1)
        self.assertTrue(by_id["P2"]["is_cross_institution"])
        self.assertFalse(by_id["P2"]["is_international"])
        self.assertTrue(by_id["P3"]["is_cross_institution"])
        self.assertTrue(by_id["P3"]["is_international"])
        self.assertFalse(by_id["P4"]["is_cross_institution"])
        self.assertIsNone(by_id["P4"]["is_international"])
        self.assertIsNone(by_id["P5"]["is_cross_institution"])
        self.assertIsNone(by_id["P5"]["is_international"])

        # Inline country_code without affiliations table, and no country column at all
        pa_inline = pa.join(affs, on=Cols.AFFILIATION_ID, how="left")
        inline_df = collaboration_scope(pa_inline)
        _assert_lazy_eager_equal(self, df, inline_df.lazy(), sort_by=Cols.PAPER_ID)

        no_country = collaboration_scope(pa)
        self.assertTrue(no_country["is_international"].is_null().all())
        self.assertEqual(no_country["num_countries"].sum(), 0)

    def test_chaperone_status_sekara_2018_roles_and_team_veterans(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5"],
                Cols.YEAR: [2015, 2017, 2019, 2020, 2019],
            }
        )
        paper_sources = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4", "P5"],
                Cols.SOURCE_ID: ["V1", "V1", "V1", "V1", "V2"],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5"],
                Cols.AUTHOR_ID: ["A1", "A2", "A3", "A1", "A4", "A1", "A1", "A2", "A1"],
                Cols.AUTHOR_POSITION: [1, 2, 1, 2, 1, 2, 1, 2, 1],
                Cols.IS_CORRESPONDING: [False, True, False, True, False, True, False, True, True],
            }
        )

        df = chaperone_status(pa, papers, paper_sources=paper_sources, senior_position="last")
        lf = chaperone_status(
            pa.lazy(), papers.lazy(), paper_sources=paper_sources.lazy(), senior_position="last"
        )
        _assert_lazy_eager_equal(
            self, df, lf, sort_by=[Cols.PAPER_ID, Cols.AUTHOR_ID, Cols.SOURCE_ID]
        )

        by_ap = {(r[Cols.PAPER_ID], r[Cols.AUTHOR_ID]): r for r in df.to_dicts()}
        self.assertEqual(by_ap[("P1", "A1")]["status"], "new")
        self.assertEqual(by_ap[("P1", "A2")]["pi_status"], "new")
        self.assertFalse(by_ap[("P1", "A1")]["has_venue_veteran"])
        self.assertFalse(by_ap[("P1", "A1")]["has_chaperone"])

        self.assertEqual(by_ap[("P2", "A1")]["status"], "chaperoned")
        self.assertEqual(by_ap[("P2", "A1")]["pi_status"], "chaperoned")
        self.assertTrue(by_ap[("P2", "A1")]["is_venue_veteran"])
        self.assertFalse(by_ap[("P2", "A1")]["is_team_chaperoned"])
        self.assertEqual(by_ap[("P2", "A3")]["status"], "new")
        self.assertTrue(by_ap[("P2", "A3")]["is_team_chaperoned"])
        self.assertTrue(by_ap[("P2", "A3")]["has_chaperone"])
        self.assertAlmostEqual(by_ap[("P2", "A3")]["venue_veteran_fraction"], 0.5)
        self.assertEqual(by_ap[("P2", "A3")]["team_chaperoned_newcomer_count"], 1)

        self.assertEqual(by_ap[("P3", "A1")]["status"], "established")
        self.assertEqual(by_ap[("P3", "A1")]["pi_status"], "established")
        self.assertTrue(by_ap[("P3", "A4")]["is_team_chaperoned"])

        self.assertEqual(by_ap[("P4", "A2")]["status"], "established")
        self.assertTrue(by_ap[("P4", "A2")]["has_venue_veteran"])
        self.assertFalse(by_ap[("P4", "A2")]["has_chaperone"])

        self.assertEqual(by_ap[("P5", "A1")]["status"], "new")
        self.assertTrue(by_ap[("P5", "A1")]["is_senior"])

        # senior_position="corresponding" matches identical PI flags here
        corr_df = chaperone_status(
            pa,
            papers.join(paper_sources, on=Cols.PAPER_ID),
            senior_position="corresponding",
        )
        _assert_lazy_eager_equal(
            self, df, corr_df.lazy(), sort_by=[Cols.PAPER_ID, Cols.AUTHOR_ID, Cols.SOURCE_ID]
        )

        # senior_position="first": A1 was first author on P1 (2015), so A1 is "established" by P2!
        first_df = chaperone_status(
            pa, papers, paper_sources=paper_sources, senior_position="first"
        )
        f_p2_a1 = first_df.filter(
            (pl.col(Cols.PAPER_ID) == "P2") & (pl.col(Cols.AUTHOR_ID) == "A1")
        ).to_dicts()[0]
        self.assertEqual(f_p2_a1["status"], "established")

        # include_solo=False excludes solo P5 from senior status
        no_solo = chaperone_status(
            pa, papers, paper_sources=paper_sources, include_solo=False, level="paper"
        )
        p5_row = no_solo.filter(pl.col(Cols.PAPER_ID) == "P5").to_dicts()[0]
        self.assertIsNone(p5_row["pi_status"])

        # Missing author_position or explicit position_col=None disables role lookup
        for label, tbl_in, kw_extra in (
            ("dropped", pa.drop(Cols.AUTHOR_POSITION), {}),
            ("position_col=None", pa, {"position_col": None}),
        ):
            with self.subTest(case=label):
                no_pos = chaperone_status(
                    tbl_in, papers, paper_sources=paper_sources, level="paper", **kw_extra
                )
                np_map = {r[Cols.PAPER_ID]: r for r in no_pos.to_dicts()}
                self.assertIsNone(np_map["P2"]["pi_status"])
                self.assertTrue(np_map["P2"]["has_venue_veteran"])
                self.assertTrue(np_map["P2"]["has_chaperone"])

        no_pos_author = chaperone_status(
            pa, papers, paper_sources=paper_sources, level="author", position_col=None
        )
        self.assertTrue(no_pos_author["is_senior"].is_null().all())
        self.assertTrue(no_pos_author["status"].is_null().all())

        # strict_prior_year=False allows a second same-year paper to see the first
        same_yr_p = pl.DataFrame(
            {Cols.PAPER_ID: ["S1", "S2"], Cols.YEAR: [2020, 2020], Cols.SOURCE_ID: ["V1", "V1"]}
        )
        same_yr_pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["S1", "S1", "S2"],
                Cols.AUTHOR_ID: ["A1", "A2", "A1"],
                Cols.AUTHOR_POSITION: [1, 2, 1],
            }
        )
        relaxed = chaperone_status(same_yr_pa, same_yr_p, strict_prior_year=False)
        s2_a1 = relaxed.filter(
            (pl.col(Cols.PAPER_ID) == "S2") & (pl.col(Cols.AUTHOR_ID) == "A1")
        ).to_dicts()[0]
        self.assertEqual(s2_a1["status"], "chaperoned")


class TestReachMetrics(unittest.TestCase):
    """Tests for `scisci.novelty.interdisciplinarity` (method='diversity')."""

    def test_field_diversity_references_citations_windows_and_options(self) -> None:
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: [
                    "P0",
                    "P0",
                    "P0",
                    "C1",
                    "C2",
                    "C3",
                    "C4",
                    "P_nofield",
                    "P_nofield",
                    "P_single",
                ],
                Cols.CITED_PAPER_ID: [
                    "R1",
                    "R2",
                    "R3",
                    "P0",
                    "P0",
                    "P0",
                    "P0",
                    "R1",
                    "R2",
                    "R1",
                ],
            }
        )
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "R1", "R2", "R3", "R3", "C1", "C2", "C3", "C4", "P_single"],
                Cols.FIELD_ID: ["F1", "F1", "F2", "F2", "F3", "F1", "F2", "F3", "F4", "F1"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [
                    "P0",
                    "R1",
                    "R2",
                    "R3",
                    "C1",
                    "C2",
                    "C3",
                    "C4",
                    "P_nofield",
                    "P_single",
                ],
                Cols.YEAR: [2015, 2010, 2012, 2014, 2016, 2017, 2018, 2022, 2015, 2015],
            }
        )

        # 1. Reference-side interdisciplinarity (fractional_fields=True)
        ref_df = field_diversity(refs, pf, direction="references", fractional_fields=True)
        ref_lf = field_diversity(
            refs.lazy(), pf.lazy(), direction="references", fractional_fields=True
        )
        _assert_lazy_eager_equal(self, ref_df, ref_lf, sort_by=Cols.PAPER_ID)

        by_id = {r[Cols.PAPER_ID]: r for r in ref_df.to_dicts()}
        probs = (1.0 / 3.0, 0.5, 1.0 / 6.0)
        h_nat = -sum(p * math.log(p) for p in probs)
        simpson = 1.0 - sum(p * p for p in probs)
        p0 = by_id["P0"]
        self.assertEqual(p0["neighbor_count"], 3)
        self.assertEqual(p0["num_fields"], 3)
        self.assertAlmostEqual(p0["shannon"], h_nat)
        self.assertAlmostEqual(p0["simpson"], simpson)
        self.assertAlmostEqual(p0["effective_fields"], math.exp(h_nat))
        self.assertAlmostEqual(p0["cross_field_share"], 2.0 / 3.0)

        # Single-field neighbor -> shannon=0.0 (positive zero), simpson=0.0, effective=1.0, cross=0.0
        ps = by_id["P_single"]
        self.assertEqual(ps["shannon"], 0.0)
        self.assertEqual(math.copysign(1.0, ps["shannon"]), 1.0)
        self.assertEqual(ps["simpson"], 0.0)
        self.assertAlmostEqual(ps["effective_fields"], 1.0)
        self.assertAlmostEqual(ps["cross_field_share"], 0.0)

        # Unannotated focal paper has cross_field_share = None
        self.assertIsNone(by_id["P_nofield"]["cross_field_share"])
        self.assertAlmostEqual(by_id["P_nofield"]["effective_fields"], 2.0)

        # 2. Citing-side Broad Impact / Citation Reach (Gates et al. 2019) with log_base=2
        cite_df = field_diversity(
            refs,
            pf,
            direction="citations",
            log_base=2.0,
            focus_paper_ids=["P0", "UNSEEN"],
        )
        c_by_id = {r[Cols.PAPER_ID]: r for r in cite_df.to_dicts()}
        c_p0 = c_by_id["P0"]
        self.assertEqual(c_p0["neighbor_count"], 4)
        self.assertEqual(c_p0["num_fields"], 4)
        self.assertAlmostEqual(c_p0["shannon"], 2.0)
        self.assertAlmostEqual(c_p0["simpson"], 0.75)
        self.assertAlmostEqual(c_p0["effective_fields"], 4.0)
        self.assertAlmostEqual(c_p0["cross_field_share"], 0.75)

        # Focus paper with 0 citing neighbors preserved
        unseen = c_by_id["UNSEEN"]
        self.assertEqual(unseen["neighbor_count"], 0)
        self.assertEqual(unseen["num_fields"], 0)
        self.assertIsNone(unseen["shannon"])
        self.assertIsNone(unseen["cross_field_share"])

        # Normalized Shannon over K=4 total fields -> P0 reaches exact 1.0!
        norm_c = field_diversity(
            refs, pf, direction="citations", normalized_shannon=True, focus_paper_ids=["P0"]
        )
        self.assertAlmostEqual(norm_c["shannon"][0], 1.0)

        # Finite-sample Simpson correction: N=4 distinct single-field citers -> 1 - 0/(4*3) = 1.0
        # And P_single has N=1 -> simpson=None
        fin_c = field_diversity(refs, pf, direction="citations", finite_correction=True)
        fin_p0 = fin_c.filter(pl.col(Cols.PAPER_ID) == "P0")["simpson"][0]
        self.assertAlmostEqual(fin_p0, 1.0)
        fin_r = field_diversity(refs, pf, direction="references", finite_correction=True)
        fin_ps = fin_r.filter(pl.col(Cols.PAPER_ID) == "P_single")["simpson"][0]
        self.assertIsNone(fin_ps)

        # cite_window=(0, 3) on P0 (2015) includes C1(2016), C2(2017), C3(2018) but excludes C4(2022)
        win_c = field_diversity(
            refs,
            pf,
            direction="citations",
            papers=papers,
            cite_window=(0, 3),
            focus_paper_ids=["P0"],
        )
        self.assertEqual(win_c["neighbor_count"][0], 3)
        self.assertAlmostEqual(win_c["effective_fields"][0], 3.0)

        # 3. Disjoint vs fractional cross_field_share on multi-field citing paper
        refs2 = pl.DataFrame({Cols.CITING_PAPER_ID: ["X", "Y"], Cols.CITED_PAPER_ID: ["Q", "Q"]})
        pf2 = pl.DataFrame(
            {Cols.PAPER_ID: ["Q", "X", "X", "Y"], Cols.FIELD_ID: ["F1", "F1", "F2", "F3"]}
        )
        frac_cf = field_diversity(refs2, pf2, direction="citations", cross_field_mode="fractional")
        disj_cf = field_diversity(refs2, pf2, direction="citations", cross_field_mode="disjoint")
        self.assertAlmostEqual(frac_cf["cross_field_share"][0], 0.75)
        self.assertAlmostEqual(disj_cf["cross_field_share"][0], 0.5)


class TestJournalMetrics(unittest.TestCase):
    """Tests for `scisci.team.journal_metrics` and `scisci.paper.rcr`."""

    def test_journal_productivity_and_impact_factor_windows_and_gaps(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["A1", "A2", "A3", "E1", "A4", "C1", "C2", "C3", "C4", "C5"],
                Cols.YEAR: [2017, 2017, 2019, 2019, 2020, 2020, 2020, 2020, 2020, 2020],
                Cols.SOURCE_ID: ["J1", "J1", "J1", "J1", "J1", "J2", "J2", "J2", "J2", "J2"],
                Cols.DOC_TYPE: [
                    "article",
                    "article",
                    "article",
                    "editorial",
                    "article",
                    "article",
                    "article",
                    "article",
                    "article",
                    "article",
                ],
            }
        )
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["C1", "C2", "C3", "C4", "C5"],
                Cols.CITED_PAPER_ID: ["A3", "A3", "E1", "A1", "A4"],
            }
        )

        # Productivity
        prod_df = journal_productivity(papers)
        prod_lf = journal_productivity(papers.lazy())
        assert_frame_equal(
            prod_df.sort(Cols.SOURCE_ID),
            prod_lf.sort(Cols.SOURCE_ID),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        p_map = dict(
            zip(
                prod_df[Cols.SOURCE_ID].to_list(), prod_df[Cols.PRODUCTIVITY].to_list(), strict=True
            )
        )
        self.assertEqual(p_map, {"J1": 5, "J2": 5})

        yprod_df = journal_yearly_productivity(papers)
        yprod_lf = journal_yearly_productivity(papers.lazy())
        _assert_lazy_eager_equal(self, yprod_df, yprod_lf, sort_by=[Cols.SOURCE_ID, Cols.YEAR])
        self.assertEqual(
            yprod_df.filter((pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2019))[
                "yearly_productivity"
            ][0],
            2,
        )

        # Classic 2-yr JIF (window=2, include_publication_year=False)
        jif2_df = journal_impact_factor(papers, refs, window=2, include_publication_year=False)
        jif2_lf = journal_impact_factor(
            papers.lazy(), refs.lazy(), window=2, include_publication_year=False
        )
        _assert_lazy_eager_equal(self, jif2_df, jif2_lf, sort_by=[Cols.SOURCE_ID, Cols.YEAR])

        # Also works when paper_sources is passed separately
        ps_sep = papers.select(Cols.PAPER_ID, Cols.SOURCE_ID)
        jif2_sep = journal_impact_factor(
            papers.drop(Cols.SOURCE_ID), refs, paper_sources=ps_sep, window=2
        )
        _assert_lazy_eager_equal(
            self, jif2_df, jif2_sep.lazy(), sort_by=[Cols.SOURCE_ID, Cols.YEAR]
        )

        # For J1 in 2020: window [2018, 2019] has 2 pubs (A3, E1) and 3 cites -> JIF=1.5
        j1_2020 = jif2_df.filter(
            (pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2020)
        ).to_dicts()[0]
        self.assertEqual(j1_2020["citations"], 3)
        self.assertEqual(j1_2020["publications"], 2)
        self.assertAlmostEqual(j1_2020["impact_factor"], 1.5)
        self.assertLessEqual(jif2_df[Cols.YEAR].max(), 2020)

        # citable_doc_types=["article"]: 3 cites / 1 citable item -> JIF=3.0
        jif2_cit = journal_impact_factor(papers, refs, window=2, citable_doc_types=["article"])
        j1_2020_cit = jif2_cit.filter(
            (pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2020)
        ).to_dicts()[0]
        self.assertAlmostEqual(j1_2020_cit["impact_factor"], 3.0)

        # citable_doc_types=["review"] -> 0 citable items with 3 cites -> impact_factor=None
        jif2_zero_denom = journal_impact_factor(
            papers, refs, window=2, citable_doc_types=["review"], eval_years=[2020]
        )
        j1_2020_zero = jif2_zero_denom.filter(
            (pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2020)
        ).to_dicts()[0]
        self.assertEqual(j1_2020_zero["citations"], 3)
        self.assertEqual(j1_2020_zero["publications"], 0)
        self.assertIsNone(j1_2020_zero["impact_factor"])

        # 5-yr JIF: window [2015, 2019] has 4 pubs and 4 cites -> JIF=1.0
        jif5 = journal_impact_factor(papers, refs, window=5)
        j1_2020_5 = jif5.filter(
            (pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2020)
        ).to_dicts()[0]
        self.assertEqual(j1_2020_5["citations"], 4)
        self.assertEqual(j1_2020_5["publications"], 4)
        self.assertAlmostEqual(j1_2020_5["impact_factor"], 1.0)

        # include_publication_year=True (window [2018, 2020]): 3 pubs, 4 cites
        jif2_inc = journal_impact_factor(papers, refs, window=2, include_publication_year=True)
        j1_2020_inc = jif2_inc.filter(
            (pl.col(Cols.SOURCE_ID) == "J1") & (pl.col(Cols.YEAR) == 2020)
        ).to_dicts()[0]
        self.assertEqual(j1_2020_inc["citations"], 4)
        self.assertEqual(j1_2020_inc["publications"], 3)
        self.assertAlmostEqual(j1_2020_inc["impact_factor"], 4.0 / 3.0)

    def test_compute_rcr_from_fcr_calibration_modes_and_edge_cases(self) -> None:
        fcrs_2020 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        acrs_2020 = [2.5, 4.8, 7.2, 8.5, 11.0, 13.5, 14.5, 17.2, 19.0, 30.0]
        cites_2020 = [round(a * 4) for a in acrs_2020]

        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: [
                    *(f"P{i}" for i in range(10)),
                    "P_SOLO",
                    "P_NEW",
                    "P_NOFCR",
                    "P_CONST1",
                    "P_CONST2",
                ],
                Cols.YEAR: [*[2020] * 10, 2022, 2024, 2020, 2021, 2021],
                "citation_count": [*cites_2020, 10, 5, 20, 6, 12],
                "jcr2": [*[0.0] * 10, 0.0, 0.0, 5.0, 0.0, 0.0],
            }
        )
        fcr_tbl = pl.DataFrame(
            {
                Cols.PAPER_ID: [
                    *(f"P{i}" for i in range(10)),
                    "P_SOLO",
                    "P_NEW",
                    "P_NOFCR",
                    "P_CONST1",
                    "P_CONST2",
                ],
                "fcr": [*fcrs_2020, 3.5, 4.0, None, 2.0, 2.0],
            }
        )

        for mode in ("binned_median_ols", "ols", "quantile_median"):
            df = compute_rcr_from_fcr(
                papers, fcr_tbl, evaluation_year=2024, regression=mode, n_bins=5
            )
            lf = compute_rcr_from_fcr(
                papers.lazy(), fcr_tbl.lazy(), evaluation_year=2024, regression=mode, n_bins=5
            )
            _assert_lazy_eager_equal(self, df, lf, sort_by=Cols.PAPER_ID)

            # Benchmark cohort 2020 median RCR == 1.0 EXACTLY after post-fit calibration!
            med_rcr_2020 = df.filter((pl.col(Cols.YEAR) == 2020) & pl.col("rcr").is_not_null())[
                "rcr"
            ].median()
            self.assertAlmostEqual(med_rcr_2020, 1.0, places=9, msg=f"failed for mode={mode}")

            by_id = {r[Cols.PAPER_ID]: r for r in df.to_dicts()}
            # P_SOLO (|B_y|=1, age=2, cites=10 -> ACR=5.0, ECR=5.0, RCR=1.0)
            self.assertAlmostEqual(by_id["P_SOLO"]["acr"], 5.0)
            self.assertAlmostEqual(by_id["P_SOLO"]["ecr"], 5.0)
            self.assertAlmostEqual(by_id["P_SOLO"]["rcr"], 1.0)
            # Constant FCR cohort (2021, age=3, ACRs 2.0 & 4.0 -> median ECR = 3.0)
            self.assertAlmostEqual(by_id["P_CONST1"]["ecr"], 3.0)
            self.assertAlmostEqual(by_id["P_CONST2"]["ecr"], 3.0)
            # P_NEW (age=0 < min_age_years=1) -> all null
            self.assertIsNone(by_id["P_NEW"]["acr"])
            self.assertIsNone(by_id["P_NEW"]["ecr"])
            self.assertIsNone(by_id["P_NEW"]["rcr"])
            # P_NOFCR (missing FCR) -> ACR computed (20/4 = 5.0), ECR & RCR null
            self.assertAlmostEqual(by_id["P_NOFCR"]["acr"], 5.0)
            self.assertIsNone(by_id["P_NOFCR"]["ecr"])
            self.assertIsNone(by_id["P_NOFCR"]["rcr"])

        # fallback_own_jcr=True populates P_NOFCR from jcr2=5.0
        fb = compute_rcr_from_fcr(papers, fcr_tbl, evaluation_year=2024, fallback_own_jcr=True)
        p_nofcr = fb.filter(pl.col(Cols.PAPER_ID) == "P_NOFCR").to_dicts()[0]
        self.assertAlmostEqual(p_nofcr["fcr"], 5.0)
        self.assertIsNotNone(p_nofcr["rcr"])

        # Inline fcr column without separate fcr table + custom benchmark_paper_ids subset
        subset = [f"P{i}" for i in range(5)]
        inline_papers = papers.join(fcr_tbl, on=Cols.PAPER_ID, how="left")
        sub_df = compute_rcr_from_fcr(
            inline_papers, evaluation_year=2024, benchmark_paper_ids=subset
        )
        sub_med = sub_df.filter(pl.col(Cols.PAPER_ID).is_in(subset))["rcr"].median()
        self.assertAlmostEqual(sub_med, 1.0, places=9)

        # Default jcr_col="jcr" falls back to "jcr2" when fallback_own_jcr=True
        fb_default = rcr(papers, fcr=fcr_tbl, eval_year=2024, fallback_own_jcr=True)
        p_nofcr_def = fb_default.filter(pl.col(Cols.PAPER_ID) == "P_NOFCR").to_dicts()[0]
        self.assertAlmostEqual(p_nofcr_def["fcr"], 5.0)
        self.assertIsNotNone(p_nofcr_def["rcr"])

        # benchmark_col works with precomputed fcr and computed acr (no precomputed acr column)
        papers_bm = papers.with_columns(pl.col(Cols.PAPER_ID).is_in(subset).alias("is_bench"))
        bm_df = rcr(papers_bm, fcr=fcr_tbl, eval_year=2024, benchmark_col="is_bench")
        self.assertEqual(bm_df.columns, [Cols.PAPER_ID, Cols.YEAR, "acr", "fcr", "ecr", "rcr"])
        bm_med = bm_df.filter(pl.col(Cols.PAPER_ID).is_in(subset))["rcr"].median()
        self.assertAlmostEqual(bm_med, 1.0, places=9)

    def test_rcr_unified_rust_parity_and_deduplication(self) -> None:
        # Skewed non-collinear data where exact 1D L1 differs from 2-half slope,
        # and n=10 with num_bins=20 tests k = min(num_bins, n // 2) + non-positive ECR nulling.
        p_skew = pl.DataFrame(
            {
                Cols.PAPER_ID: [f"P{i}" for i in range(10)],
                Cols.YEAR: [2020] * 10,
                "citation_count": [4, 20, 4, 24, 12, 8, 40, 12, 80, 32],
                "acr": [1.0, 5.0, 1.0, 6.0, 3.0, 2.0, 10.0, 3.0, 20.0, 8.0],
                "fcr": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            }
        )
        for reg in ("ols", "binned_median_ols", "quantile_median"):
            from_cites = rcr(
                p_skew.drop("acr"),
                eval_year=2024,
                regression=reg,  # type: ignore[arg-type]
                num_bins=20,
                calibrate_median=False,
            )
            from_acr = rcr(
                p_skew,
                eval_year=2024,
                regression=reg,  # type: ignore[arg-type]
                num_bins=20,
                calibrate_median=False,
            )
            self.assertEqual(
                from_cites.columns, [Cols.PAPER_ID, Cols.YEAR, "acr", "fcr", "ecr", "rcr"]
            )
            assert_frame_equal(
                from_cites.sort(Cols.PAPER_ID),
                from_acr.sort(Cols.PAPER_ID),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )

        # Duplicate paper_ids are deduplicated cleanly (keep="last") before Rust regression.
        dup_papers = pl.concat([p_skew, p_skew.head(2)], how="vertical")
        dedup_res = rcr(dup_papers, eval_year=2024, regression="ols")
        self.assertEqual(dedup_res.height, 10)

        # End-to-end 2-hop FCR + RCR also includes year_col in output schema.
        refs = pl.DataFrame({Cols.CITING_PAPER_ID: ["C1", "C1"], Cols.CITED_PAPER_ID: ["P0", "P1"]})
        jcr = pl.DataFrame({Cols.PAPER_ID: ["P0", "P1", "C1"], "jcr": [2.0, 4.0, 1.0]})
        e2e_p = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P1", "C1"],
                Cols.YEAR: [2018, 2018, 2020],
                "citation_count": [10, 20, 0],
            }
        )
        e2e = rcr(e2e_p, refs, jcr, eval_year=2024)
        self.assertEqual(e2e.columns, [Cols.PAPER_ID, Cols.YEAR, "acr", "fcr", "ecr", "rcr"])

    def test_colspec_uzzi_aliases_and_single_table_tuple(self) -> None:
        # novelty(method="uzzi") accepts both "paper_items" and "paper_sources" dict keys
        papers = pl.DataFrame({"id": ["P1", "P2", "R1", "R2"], Cols.YEAR: [2020, 2020, 2018, 2018]})
        ps = pl.DataFrame({"pid": ["R1", "R2"], Cols.SOURCE_ID: ["J1", "J2"]})
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P1", "P1", "P2", "P2"],
                Cols.CITED_PAPER_ID: ["R1", "R2", "R1", "R2"],
            }
        )
        res_items = scisci.novelty(
            refs,
            papers,
            ps,
            method="uzzi",
            n_samples=5,
            seed=1,
            paper_col={"papers": "id", "paper_items": "pid"},
        )
        res_sources = scisci.novelty(
            refs,
            papers,
            ps,
            method="uzzi",
            n_samples=5,
            seed=1,
            paper_col={"papers": "id", "paper_sources": "pid"},
        )
        assert_frame_equal(res_items, res_sources)

        # 1-tuple paper_col works when optional papers table is omitted
        pa = pl.DataFrame(
            {
                "pid": ["P0", "P1", "P2", "P3"],
                Cols.AUTHOR_ID: ["A1", "A1", "A1", "A2"],
                Cols.YEAR: [2018, 2019, 2020, 2020],
            }
        )
        co = scisci.coauthor_net(
            pl.DataFrame({"pid": ["P0", "P0"], Cols.AUTHOR_ID: ["A1", "A2"]}),
            paper_col=("pid",),
        )
        self.assertEqual(co.height, 2)
        ct = scisci.career_topics(
            pa,
            pl.DataFrame(
                {
                    Cols.CITING_PAPER_ID: ["P0", "P1", "P2"],
                    Cols.CITED_PAPER_ID: ["R0", "R0", "R0"],
                }
            ),
            paper_col=("pid",),
            seed=1,
        )
        self.assertEqual(ct.papers.columns[1], "pid")


class TestAuthorMetrics(unittest.TestCase):
    """Tests for `scisci.author.author_profile` (productivity, career span, top field)."""

    def test_author_basics_and_deterministic_top_field(self) -> None:
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P4"],
                Cols.YEAR: [2015, 2015, 2020, 2018],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P1", "P2", "P3", "P4"],
                Cols.AUTHOR_ID: ["A1", "A1", "A1", "A1", "A2"],
            }
        )
        pf = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P1", "P2", "P3", "P3", "P4", "P4", "P4"],
                Cols.FIELD_ID: ["F_B", "F_A", "F_A", "F_B", "F_Z", "F_C", "F_A"],
            }
        )

        # Productivity
        prod_df = author_productivity(pa)
        prod_lf = author_productivity(pa.lazy())
        _assert_lazy_eager_equal(self, prod_df, prod_lf, sort_by=Cols.AUTHOR_ID)
        self.assertEqual(
            dict(
                zip(
                    prod_df[Cols.AUTHOR_ID].to_list(),
                    prod_df[Cols.PRODUCTIVITY].to_list(),
                    strict=True,
                )
            ),
            {"A1": 3, "A2": 1},
        )

        # Yearly productivity (both joined and inline year)
        yp_df = author_yearly_productivity(pa, papers)
        yp_lf = author_yearly_productivity(pa.lazy(), papers.lazy())
        _assert_lazy_eager_equal(self, yp_df, yp_lf, sort_by=[Cols.AUTHOR_ID, Cols.YEAR])
        yp_inline = author_yearly_productivity(pa.join(papers, on=Cols.PAPER_ID))
        _assert_lazy_eager_equal(self, yp_df, yp_inline.lazy(), sort_by=[Cols.AUTHOR_ID, Cols.YEAR])
        a1_2015 = yp_df.filter((pl.col(Cols.AUTHOR_ID) == "A1") & (pl.col(Cols.YEAR) == 2015))[
            "yearly_productivity"
        ][0]
        self.assertEqual(a1_2015, 2)

        # Career span
        span_df = author_career_span(pa, papers, inclusive=False)
        span_lf = author_career_span(pa.lazy(), papers.lazy(), inclusive=False)
        _assert_lazy_eager_equal(self, span_df, span_lf, sort_by=Cols.AUTHOR_ID)
        s_map = {r[Cols.AUTHOR_ID]: r for r in span_df.to_dicts()}
        self.assertEqual(s_map["A1"]["start_year"], 2015)
        self.assertEqual(s_map["A1"]["end_year"], 2020)
        self.assertEqual(s_map["A1"]["career_length"], 5)
        self.assertEqual(s_map["A2"]["career_length"], 0)

        span_inc = author_career_span(pa, papers, inclusive=True)
        si_map = {r[Cols.AUTHOR_ID]: r for r in span_inc.to_dicts()}
        self.assertEqual(si_map["A1"]["career_length"], 6)
        self.assertEqual(si_map["A2"]["career_length"], 1)

        # Top field (full & fractional, deterministic smallest-field_id tie-break)
        tf_df = author_top_field(pa, pf, fractional_field_counts=False)
        tf_lf = author_top_field(pa.lazy(), pf.lazy(), fractional_field_counts=False)
        _assert_lazy_eager_equal(self, tf_df, tf_lf, sort_by=Cols.AUTHOR_ID)
        tf_map = {r[Cols.AUTHOR_ID]: r for r in tf_df.to_dicts()}
        self.assertEqual(tf_map["A1"][Cols.FIELD_ID], "F_A")
        self.assertAlmostEqual(tf_map["A1"]["field_weight"], 2.0)
        self.assertEqual(tf_map["A2"][Cols.FIELD_ID], "F_A")
        self.assertAlmostEqual(tf_map["A2"]["field_weight"], 1.0)

        tf_frac = author_top_field(pa, pf, fractional_field_counts=True)
        tff_map = {r[Cols.AUTHOR_ID]: r for r in tf_frac.to_dicts()}
        self.assertEqual(tff_map["A1"][Cols.FIELD_ID], "F_A")
        self.assertAlmostEqual(tff_map["A1"]["field_weight"], 1.5)
        self.assertEqual(tff_map["A2"][Cols.FIELD_ID], "F_A")
        self.assertAlmostEqual(tff_map["A2"]["field_weight"], 1.0 / 3.0)

        # Integer field_id tie-breaking picks smallest integer deterministically
        pf_int = pl.DataFrame({Cols.PAPER_ID: ["P4", "P4", "P4"], Cols.FIELD_ID: [30, 10, 20]})
        tf_int = author_top_field(pa, pf_int)
        self.assertEqual(tf_int.filter(pl.col(Cols.AUTHOR_ID) == "A2")[Cols.FIELD_ID][0], 10)


class TestEmptyFramesMixedLazinessAndValidation(unittest.TestCase):
    """Verify empty-frame safety, mixed Lazy/Eager preservation, and argument validation."""

    def test_empty_frames_across_all_modules(self) -> None:
        empty_papers = pl.DataFrame(
            schema={
                Cols.PAPER_ID: pl.String,
                Cols.YEAR: pl.Int16,
                Cols.SOURCE_ID: pl.String,
                "citation_count": pl.Int64,
                "fcr": pl.Float64,
                "is_hit": pl.Boolean,
            }
        )
        empty_refs = pl.DataFrame(
            schema={Cols.CITING_PAPER_ID: pl.String, Cols.CITED_PAPER_ID: pl.String}
        )
        empty_pa = pl.DataFrame(
            schema={
                Cols.PAPER_ID: pl.String,
                Cols.AUTHOR_ID: pl.String,
                Cols.AFFILIATION_ID: pl.String,
                Cols.AUTHOR_POSITION: pl.Int32,
            }
        )
        empty_pf = pl.DataFrame(schema={Cols.PAPER_ID: pl.String, Cols.FIELD_ID: pl.String})
        empty_aff = pl.DataFrame(
            schema={Cols.AFFILIATION_ID: pl.String, Cols.COUNTRY_CODE: pl.String}
        )
        empty_metrics = pl.DataFrame(
            schema={
                Cols.PAPER_ID: pl.String,
                Cols.NORMALIZED_CITATIONS: pl.Float64,
                "citation_percentile": pl.Float64,
                "hit_10pct": pl.Boolean,
            }
        )

        calls = [
            (
                normalized_citations(empty_papers, paper_fields=empty_pf),
                normalized_citations(empty_papers.lazy(), paper_fields=empty_pf.lazy()),
            ),
            (
                citation_percentile(empty_papers, paper_fields=empty_pf),
                citation_percentile(empty_papers.lazy(), paper_fields=empty_pf.lazy()),
            ),
            (
                hit_papers(empty_papers, paper_fields=empty_pf, method="fractional"),
                hit_papers(empty_papers.lazy(), paper_fields=empty_pf.lazy(), method="fractional"),
            ),
            (
                group_impact_summary(empty_metrics, empty_pa),
                group_impact_summary(empty_metrics.lazy(), empty_pa.lazy()),
            ),
            (
                career_hit_timing(empty_pa, empty_papers, hit_col="is_hit"),
                career_hit_timing(empty_pa.lazy(), empty_papers.lazy(), hit_col="is_hit"),
            ),
            (
                career_hit_events(empty_pa, empty_papers, hit_col="is_hit"),
                career_hit_events(empty_pa.lazy(), empty_papers.lazy(), hit_col="is_hit"),
            ),
            (
                citation_rank(empty_papers, normalized=True),
                citation_rank(empty_papers.lazy(), normalized=True),
            ),
            (
                reference_age_stats(empty_refs, empty_papers),
                reference_age_stats(empty_refs.lazy(), empty_papers.lazy()),
            ),
            (
                team_career_age(empty_pa, empty_papers),
                team_career_age(empty_pa.lazy(), empty_papers.lazy()),
            ),
            (
                collaboration_scope(empty_pa, empty_aff),
                collaboration_scope(empty_pa.lazy(), empty_aff.lazy()),
            ),
            (
                chaperone_status(empty_pa, empty_papers),
                chaperone_status(empty_pa.lazy(), empty_papers.lazy()),
            ),
            (
                field_diversity(empty_refs, empty_pf, direction="citations"),
                field_diversity(empty_refs.lazy(), empty_pf.lazy(), direction="citations"),
            ),
            (
                journal_yearly_productivity(empty_papers),
                journal_yearly_productivity(empty_papers.lazy()),
            ),
            (
                journal_impact_factor(empty_papers, empty_refs),
                journal_impact_factor(empty_papers.lazy(), empty_refs.lazy()),
            ),
            (compute_rcr_from_fcr(empty_papers), compute_rcr_from_fcr(empty_papers.lazy())),
            (author_productivity(empty_pa), author_productivity(empty_pa.lazy())),
            (
                author_yearly_productivity(empty_pa, empty_papers),
                author_yearly_productivity(empty_pa.lazy(), empty_papers.lazy()),
            ),
            (
                author_career_span(empty_pa, empty_papers),
                author_career_span(empty_pa.lazy(), empty_papers.lazy()),
            ),
            (
                author_top_field(empty_pa, empty_pf),
                author_top_field(empty_pa.lazy(), empty_pf.lazy()),
            ),
        ]
        for eager, lazy in calls:
            self.assertIsInstance(eager, pl.DataFrame)
            self.assertEqual(eager.height, 0)
            self.assertIsInstance(lazy, pl.LazyFrame)
            collected = lazy.collect(engine="streaming")
            assert_frame_equal(eager, collected)

        # Mixed LazyFrame + DataFrame preserves laziness
        self.assertIsInstance(reference_age_stats(empty_refs.lazy(), empty_papers), pl.LazyFrame)
        self.assertIsInstance(reference_age_stats(empty_refs, empty_papers.lazy()), pl.LazyFrame)

    def test_validation_errors(self) -> None:
        df = pl.DataFrame({Cols.PAPER_ID: ["P1"], Cols.YEAR: [2020], "citation_count": [5]})
        with self.assertRaises(ValueError):
            hit_papers(df, percentiles=(0.0,))
        with self.assertRaises(ValueError):
            hit_papers(df, method="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            citation_percentile(df, method="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reference_age_stats(
                pl.DataFrame({Cols.CITING_PAPER_ID: ["P1"], Cols.CITED_PAPER_ID: ["P2"]}),
                df,
                price_window=-1,
            )
        with self.assertRaises(ValueError):
            field_diversity(
                pl.DataFrame({Cols.CITING_PAPER_ID: ["P1"], Cols.CITED_PAPER_ID: ["P2"]}),
                pl.DataFrame({Cols.PAPER_ID: ["P1"], Cols.FIELD_ID: ["F1"]}),
                log_base=1.0,
            )
        with self.assertRaises(ValueError):
            journal_impact_factor(
                df.with_columns(pl.lit("J1").alias(Cols.SOURCE_ID)),
                pl.DataFrame({Cols.CITING_PAPER_ID: ["P1"], Cols.CITED_PAPER_ID: ["P2"]}),
                window=0,
            )
        with self.assertRaises(SchemaValidationError):
            normalized_citations(pl.DataFrame({Cols.PAPER_ID: ["P1"], Cols.YEAR: [2020]}))
        with self.assertRaises(SchemaValidationError):
            group_impact_summary(
                pl.DataFrame({Cols.PAPER_ID: ["P1"]}),
                pl.DataFrame({Cols.PAPER_ID: ["P1"], Cols.AUTHOR_ID: ["A1"]}),
            )


if __name__ == "__main__":
    unittest.main()
