"""End-to-end tests for the public API (38 functions across 5 namespaces)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest

import scisci
from scisci import author, networks, novelty, paper, team

# Non-canonical column names used to verify column mapping throughout.
WORK = "work_id"
SRC = "src_work"
DST = "dst_work"
YEAR = "pub_yr"
AUTHOR = "researcher_id"
VENUE = "venue_code"
FIELD = "subfield_code"
CITES = "n_cites"
VEC = "vec"
INST = "inst_code"
POS = "author_pos"

REF_COLS: dict[str, str] = {"citing_col": SRC, "cited_col": DST}


# --------------------------------------------------------------------------------------
# Test fixtures (plain Polars DataFrames)
# --------------------------------------------------------------------------------------


def _papers() -> pl.DataFrame:
    return pl.DataFrame(
        {
            WORK: [f"P{i}" for i in range(1, 9)],
            YEAR: [2010, 2011, 2012, 2012, 2014, 2015, 2016, 2017],
            CITES: [50, 30, 20, 10, 8, 5, 2, 0],
            VENUE: ["J1", "J1", "J2", "J2", "J3", "J1", "J2", "J3"],
        }
    )


def _refs() -> pl.DataFrame:
    pairs = [
        ("P3", "P1"),
        ("P3", "P2"),
        ("P4", "P1"),
        ("P4", "P3"),
        ("P5", "P3"),
        ("P5", "P4"),
        ("P5", "P2"),
        ("P6", "P4"),
        ("P6", "P5"),
        ("P6", "P1"),
        ("P7", "P5"),
        ("P7", "P6"),
        ("P7", "P3"),
        ("P8", "P6"),
        ("P8", "P7"),
        ("P8", "P2"),
    ]
    return pl.DataFrame({SRC: [a for a, _ in pairs], DST: [b for _, b in pairs]})


def _paper_authors() -> pl.DataFrame:
    rows = [
        ("P1", "A1", 1),
        ("P3", "A1", 1),
        ("P5", "A1", 1),
        ("P7", "A1", 1),
        ("P2", "A2", 1),
        ("P3", "A2", 2),
        ("P6", "A2", 1),
        ("P4", "A3", 1),
        ("P6", "A3", 2),
        ("P8", "A3", 1),
        ("P5", "A4", 2),
        ("P8", "A4", 2),
    ]
    return pl.DataFrame(
        {
            WORK: [p for p, _, _ in rows],
            AUTHOR: [a for _, a, _ in rows],
            POS: [pos for _, _, pos in rows],
        }
    )


def _paper_fields() -> pl.DataFrame:
    rows = [
        ("P1", "F1"),
        ("P2", "F2"),
        ("P3", "F1"),
        ("P3", "F2"),
        ("P4", "F3"),
        ("P5", "F1"),
        ("P6", "F2"),
        ("P7", "F3"),
        ("P8", "F1"),
    ]
    return pl.DataFrame({WORK: [p for p, _ in rows], FIELD: [f for _, f in rows]})


def _embeddings() -> pl.DataFrame:
    vecs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
        [0.25, 0.75, 0.5],
    ]
    return pl.DataFrame(
        {WORK: [f"P{i}" for i in range(1, 9)], VEC: pl.Series(vecs, dtype=pl.List(pl.Float64))}
    )


def _hotstreak_tables() -> tuple[pl.DataFrame, pl.DataFrame]:
    n = 20
    ids = [f"H1_{i}" for i in range(n)] + [f"H2_{i}" for i in range(n)]
    pa = pl.DataFrame({WORK: ids, AUTHOR: ["A1"] * n + ["A2"] * n})
    papers = pl.DataFrame(
        {
            WORK: ids,
            YEAR: [2000 + i for i in range(n)] * 2,
            CITES: [1.0] * 6 + [500.0] * 8 + [1.0] * 6 + [5.0] * n,
        }
    )
    return pa, papers


def _weighted_edges() -> pl.DataFrame:
    rows = [
        ("A", "B", 3.0),
        ("A", "C", 1.0),
        ("B", "C", 2.0),
        ("C", "D", 1.0),
        ("D", "E", 4.0),
        ("E", "F", 1.0),
        ("D", "F", 2.0),
        ("G", "H", 1.0),
    ]
    return pl.DataFrame(
        {
            "from_node": [a for a, _, _ in rows],
            "to_node": [b for _, b, _ in rows],
            "w": [w for _, _, w in rows],
        }
    )


def _events() -> pl.DataFrame:
    return pl.DataFrame(
        {
            AUTHOR: ["A1", "A1", "A1", "A2", "A2", "A2", "A3", "A3"],
            YEAR: [2010, 2012, 2015, 2011, 2013, 2016, 2010, 2014],
            INST: ["MIT", "Stanford", "MIT", "Stanford", "Oxford", "MIT", "Oxford", "MIT"],
        }
    )


# --------------------------------------------------------------------------------------
# Namespace & top-level export contract (38 functions, __version__ == "1.0.1")
# --------------------------------------------------------------------------------------


EXPECTED_BY_NAMESPACE: dict[str, tuple[Any, tuple[str, ...]]] = {
    "paper": (
        paper,
        (
            "disruption",
            "citation_impact",
            "rcr",
            "depth_breadth",
            "netnormcite",
            "sleeping_beauty",
            "wsb_impact",
            "ref_age",
        ),
    ),
    "novelty": (
        novelty,
        ("novelty", "interdisciplinarity", "field_flows", "ref_distance"),
    ),
    "author": (
        author,
        (
            "author_impact",
            "author_profile",
            "career_hits",
            "hotstreak",
            "career_pivot",
            "career_topics",
        ),
    ),
    "team": (
        team,
        (
            "team_freshness",
            "team_age",
            "chaperone",
            "team_geo",
            "credit",
            "journal_metrics",
            "group_impact",
        ),
    ),
    "networks": (
        networks,
        (
            "citation_net",
            "coauthor_net",
            "cocitation_net",
            "cociting_net",
            "bipartite_proj",
            "trajectory_net",
            "backbone",
            "centrality",
            "communities",
            "k_core",
            "components",
            "clustering",
            "structural_holes",
        ),
    ),
}


def test_version_and_38_concise_exports() -> None:
    assert scisci.__version__ == "1.0.1"
    assert not hasattr(scisci, "metrics")

    all_38: list[str] = []
    for ns_name, (mod, names) in EXPECTED_BY_NAMESPACE.items():
        assert getattr(scisci, ns_name) is mod
        assert ns_name in scisci.__all__
        for fn_name in names:
            ns_fn = getattr(mod, fn_name)
            top_fn = getattr(scisci, fn_name)
            assert callable(ns_fn)
            assert callable(top_fn)
            if fn_name == "novelty":
                assert top_fn.novelty is ns_fn
            else:
                assert top_fn is ns_fn
            assert fn_name in scisci.__all__
            assert fn_name in mod.__all__
            all_38.append(fn_name)

    assert len(all_38) == 38
    assert len(set(all_38)) == 38

    # scisci.networks exposes ONLY the 13 concise functions + 5 meta TypedDicts.
    expected_net_all = set(EXPECTED_BY_NAMESPACE["networks"][1]) | {
        "ClusteringMeta",
        "ComponentsMeta",
        "ConvergenceMeta",
        "KCoreMeta",
        "LouvainMeta",
    }
    assert set(networks.__all__) == expected_net_all

    # Old 0.1.x verbose names are removed from top-level scisci and scisci.networks.
    assert not hasattr(scisci, "h_index")
    assert not hasattr(scisci, "disruption_index")
    assert not hasattr(scisci, "sparse_pagerank")
    assert not hasattr(networks, "sparse_pagerank")
    assert not hasattr(networks, "coauthorship_network")


# --------------------------------------------------------------------------------------
# scisci.paper (8 functions)
# --------------------------------------------------------------------------------------


def test_paper_namespace_all_8_functions() -> None:
    papers = _papers()
    refs = _refs()
    embs = _embeddings()
    fields = _paper_fields()

    # 1. disruption: citation & semantic modes
    d_cit = scisci.disruption(refs, papers, **REF_COLS, paper_col=WORK, year_col=YEAR)
    assert isinstance(d_cit, pl.DataFrame)
    assert {"disruption", "di_nok", "m_index"}.issubset(set(d_cit.columns))

    d_sem = paper.disruption(
        refs,
        papers,
        mode="semantic",
        paper_embeddings=embs,
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        embedding_col=VEC,
    )
    assert isinstance(d_sem, pl.DataFrame)
    assert "semantic_disruption" in d_sem.columns

    with pytest.raises(ValueError, match="paper_embeddings"):
        scisci.disruption(refs, papers, mode="semantic", **REF_COLS, paper_col=WORK, year_col=YEAR)

    # 2. citation_impact
    ci = scisci.citation_impact(
        papers,
        paper_fields=fields,
        percentiles=(0.1, 0.25),
        citation_col=CITES,
        paper_col=WORK,
        year_col=YEAR,
        field_col=FIELD,
    )
    assert isinstance(ci, pl.DataFrame)
    assert {
        "normalized_citations",
        "citation_percentile",
        "citation_rank",
        "hit_10pct",
        "hit_25pct",
    }.issubset(set(ci.columns))

    # 3. rcr: end-to-end & precomputed FCR
    paper_jcr = pl.DataFrame({WORK: papers[WORK], "jcr": [2.0, 2.0, 3.0, 3.0, 1.5, 2.0, 3.0, 1.5]})
    rcr_e2e = scisci.rcr(
        papers,
        refs,
        paper_jcr,
        eval_year=2020,
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        citation_col=CITES,
    )
    assert isinstance(rcr_e2e, pl.DataFrame)
    assert {"acr", "fcr", "rcr"}.issubset(set(rcr_e2e.columns))

    fcr_tbl = pl.DataFrame({WORK: papers[WORK], "fcr": [2.0] * papers.height})
    acr_tbl = pl.DataFrame(
        {WORK: papers[WORK], "acr": [float(c) / 5.0 for c in papers[CITES].to_list()]}
    )
    rcr_pre = paper.rcr(papers, fcr=fcr_tbl, acr=acr_tbl, paper_col=WORK, year_col=YEAR)
    assert "rcr" in rcr_pre.columns

    # 4. depth_breadth
    db = scisci.depth_breadth(refs, papers, **REF_COLS, paper_col=WORK, year_col=YEAR)
    assert db.height > 0

    # 5. netnormcite
    nn = scisci.netnormcite(refs, papers, **REF_COLS, paper_col=WORK, year_col=YEAR)
    assert nn.height > 0

    # 6. sleeping_beauty
    sb = scisci.sleeping_beauty(papers, refs, **REF_COLS, paper_col=WORK, year_col=YEAR)
    assert sb.height == papers.height

    # 7. wsb_impact
    wsb = scisci.wsb_impact(
        papers, refs, min_citations=1, min_time_points=3, **REF_COLS, paper_col=WORK, year_col=YEAR
    )
    assert isinstance(wsb, pl.DataFrame)

    # 8. ref_age
    ra = scisci.ref_age(refs, papers, **REF_COLS, paper_col=WORK, year_col=YEAR)
    assert isinstance(ra, pl.DataFrame)
    assert ra.height > 0


# --------------------------------------------------------------------------------------
# scisci.novelty (4 functions)
# --------------------------------------------------------------------------------------


def test_novelty_namespace_all_4_functions() -> None:
    papers = _papers()
    refs = _refs()
    fields = _paper_fields()
    embs = _embeddings()
    paper_sources = papers.select(WORK, VENUE)

    # 1. novelty: all 4 methods
    n_uzzi = scisci.novelty(
        refs,
        papers,
        paper_sources,
        method="uzzi",
        n_samples=5,
        seed=1,
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        item_col=VENUE,
    )
    assert n_uzzi.height > 0

    n_comm = novelty.novelty(
        refs,
        papers,
        paper_sources,
        method="commonness",
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        item_col=VENUE,
    )
    assert n_comm.height > 0

    n_recomb = scisci.novelty(
        refs,
        papers,
        paper_sources,
        method="recombination",
        cos_window=3,
        min_prior_years=1,
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        item_col=VENUE,
    )
    assert n_recomb.height > 0

    n_emb = scisci.novelty(
        refs,
        method="embedding",
        paper_embeddings=embs,
        **REF_COLS,
        paper_col=WORK,
        embedding_col=VEC,
    )
    assert n_emb.height > 0

    with pytest.raises(ValueError, match="paper_embeddings"):
        scisci.novelty(refs, method="embedding", **REF_COLS, paper_col=WORK, embedding_col=VEC)

    # 2. interdisciplinarity: both methods
    id_rs = scisci.interdisciplinarity(
        fields, refs, method="rao_stirling", **REF_COLS, paper_col=WORK, field_col=FIELD
    )
    assert id_rs.height > 0

    id_div = novelty.interdisciplinarity(
        fields, refs, method="diversity", **REF_COLS, paper_col=WORK, field_col=FIELD
    )
    assert isinstance(id_div, pl.DataFrame)
    assert id_div.height > 0

    # 3. field_flows: all 3 modes
    for mode in ("share", "strength", "distance"):
        ff = scisci.field_flows(
            fields,
            refs,
            papers,
            mode=mode,  # type: ignore[arg-type]
            **REF_COLS,
            paper_col=WORK,
            field_col=FIELD,
            year_col=YEAR,
        )
        assert ff.height > 0, mode

    # 4. ref_distance
    rd = scisci.ref_distance(refs, embs, **REF_COLS, paper_col=WORK, embedding_col=VEC)
    assert rd.height > 0


# --------------------------------------------------------------------------------------
# scisci.author (6 functions)
# --------------------------------------------------------------------------------------


def test_author_namespace_all_6_functions() -> None:
    papers = _papers()
    pa = _paper_authors()
    refs = _refs()
    fields = _paper_fields()
    embs = _embeddings()

    # 1. author_impact: full & subset
    ai_full = scisci.author_impact(
        pa, papers, author_col=AUTHOR, paper_col=WORK, citation_col=CITES, baseline="zero"
    )
    assert {"h_index", "g_index", "c_index", "p_index", "q_factor"}.issubset(set(ai_full.columns))
    assert ai_full.height == 4

    ai_sub = author.author_impact(
        pa, papers, metrics=("h", "g"), author_col=AUTHOR, paper_col=WORK, citation_col=CITES
    )
    assert set(ai_sub.columns) == {AUTHOR, "h_index", "g_index"}

    # 2. author_profile: summary, yearly, yearly + fill_missing_years
    prof = scisci.author_profile(
        pa,
        papers,
        paper_fields=fields,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        field_col=FIELD,
    )
    assert isinstance(prof, pl.DataFrame)
    assert prof.height == 4
    assert {"productivity", "career_length"}.issubset(set(prof.columns))

    prof_yr = author.author_profile(
        pa, papers, yearly=True, author_col=AUTHOR, paper_col=WORK, year_col=YEAR
    )
    assert isinstance(prof_yr, pl.DataFrame)
    assert YEAR in prof_yr.columns

    prof_traj = scisci.author_profile(
        pa,
        papers,
        yearly=True,
        fill_missing_years=True,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
    )
    assert isinstance(prof_traj, pl.DataFrame)
    assert prof_traj.height > 0

    # 3. career_hits: summary & events
    ch_sum = scisci.career_hits(
        pa,
        papers,
        detail="summary",
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        impact_col=CITES,
    )
    papers_with_hit = papers.with_columns((pl.col(CITES) >= 20).alias("is_hit"))
    ch_evt = author.career_hits(
        pa,
        papers_with_hit,
        detail="events",
        hit_col="is_hit",
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        impact_col=CITES,
    )
    assert isinstance(ch_sum, pl.DataFrame)
    assert ch_sum.height > 0
    assert isinstance(ch_evt, pl.DataFrame)
    assert ch_evt.height > 0

    # 4. hotstreak
    hs_pa, hs_papers = _hotstreak_tables()
    hs = scisci.hotstreak(
        hs_pa,
        hs_papers,
        max_k=1,
        l1_lambda=0.5,
        hot_only=True,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        citation_col=CITES,
    )
    assert isinstance(hs, scisci.HotStreakResult)
    assert hs.authors.height == 2

    # 5. career_pivot: discrete & semantic
    cp_disc = scisci.career_pivot(
        pa,
        papers,
        papers.select(WORK, VENUE),
        method="discrete",
        year_window=5,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        item_col=VENUE,
    )
    assert cp_disc.height > 0

    cp_sem = author.career_pivot(
        pa,
        papers,
        method="semantic",
        paper_embeddings=embs,
        year_window=5,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        embedding_col=VEC,
    )
    assert cp_sem.height > 0

    # 6. career_topics
    ct = scisci.career_topics(
        pa, refs, papers, seed=1, author_col=AUTHOR, paper_col=WORK, **REF_COLS, year_col=YEAR
    )
    assert isinstance(ct, scisci.CareerTopicsResult)
    assert ct.authors.height > 0


# --------------------------------------------------------------------------------------
# scisci.team (7 functions)
# --------------------------------------------------------------------------------------


def test_team_namespace_all_7_functions() -> None:
    papers = _papers()
    pa = _paper_authors()
    refs = _refs()

    # 1. team_freshness & 2. team_age
    tf = scisci.team_freshness(pa, papers, paper_col=WORK, author_col=AUTHOR, year_col=YEAR)
    ta = scisci.team_age(
        pa, papers, paper_col=WORK, author_col=AUTHOR, year_col=YEAR, position_col=POS
    )
    assert tf.height > 0
    assert isinstance(ta, pl.DataFrame)
    assert ta.height > 0

    # 3. chaperone: author, paper, venue
    for lvl in ("author", "paper", "venue"):
        ch = scisci.chaperone(
            pa,
            papers,
            level=lvl,  # type: ignore[arg-type]
            n_shuffles=5,
            seed=1,
            paper_col=WORK,
            author_col=AUTHOR,
            year_col=YEAR,
            source_col=VENUE,
            position_col=POS,
        )
        assert isinstance(ch, pl.DataFrame), lvl
        assert ch.height > 0, lvl

    # 4. team_geo: dispersion & scope
    paper_affs = pl.DataFrame({WORK: ["P1", "P1", "P2", "P2"], "aff_id": ["I1", "I2", "I1", "I3"]})
    affs = pl.DataFrame(
        {
            "aff_id": ["I1", "I2", "I3"],
            "lat": [42.36, 37.43, 51.75],
            "lon": [-71.09, -122.17, -1.25],
            "cc": ["US", "US", "GB"],
        }
    )
    gd = scisci.team_geo(
        paper_affs,
        affs,
        mode="dispersion",
        paper_col=WORK,
        affiliation_col="aff_id",
        latitude_col="lat",
        longitude_col="lon",
    )
    gs = team.team_geo(
        paper_affs,
        affs,
        mode="scope",
        paper_col=WORK,
        affiliation_col="aff_id",
        country_col="cc",
    )
    assert isinstance(gd, pl.DataFrame)
    assert gd.height == 2
    assert isinstance(gs, pl.DataFrame)
    assert gs.height == 2

    # 5. credit: share (static & temporal) + diffusion (with return_meta=True)
    cr_s = scisci.credit(
        refs, pa, ["P3", "P4"], method="share", **REF_COLS, paper_col=WORK, author_col=AUTHOR
    )
    assert isinstance(cr_s, pl.DataFrame)
    assert cr_s.height > 0

    cr_t = team.credit(
        refs,
        pa,
        ["P3", "P4"],
        method="share",
        temporal=True,
        papers=papers,
        **REF_COLS,
        paper_col=WORK,
        author_col=AUTHOR,
        year_col=YEAR,
    )
    assert isinstance(cr_t, pl.DataFrame)
    assert YEAR in cr_t.columns

    cr_d, cr_meta = scisci.credit(
        refs,
        pa,
        method="diffusion",
        return_meta=True,
        **REF_COLS,
        paper_col=WORK,
        author_col=AUTHOR,
    )
    assert isinstance(cr_d, pl.DataFrame)
    assert cr_meta["converged"]

    # 6. journal_metrics: summary, summary + JIF, yearly
    jm_basic = scisci.journal_metrics(
        papers, source_col=VENUE, paper_col=WORK, year_col=YEAR, citation_col=CITES
    )
    assert isinstance(jm_basic, pl.DataFrame)
    assert jm_basic.height == 3

    jm_jif = team.journal_metrics(
        papers,
        refs,
        source_col=VENUE,
        paper_col=WORK,
        year_col=YEAR,
        citation_col=CITES,
        **REF_COLS,
    )
    assert isinstance(jm_jif, pl.DataFrame)
    assert jm_jif.height > 0

    jm_yr = scisci.journal_metrics(
        papers, yearly=True, source_col=VENUE, paper_col=WORK, year_col=YEAR, citation_col=CITES
    )
    assert isinstance(jm_yr, pl.DataFrame)
    assert YEAR in jm_yr.columns

    # 7. group_impact piped from citation_impact
    ci = scisci.citation_impact(
        papers, percentiles=(0.25,), citation_col=CITES, paper_col=WORK, year_col=YEAR
    )
    gi = scisci.group_impact(ci, pa, group_col=AUTHOR, paper_col=WORK)
    assert isinstance(gi, pl.DataFrame)
    assert gi.height == 4


# --------------------------------------------------------------------------------------
# scisci.networks (13 functions)
# --------------------------------------------------------------------------------------


def test_networks_namespace_all_13_functions() -> None:
    papers = _papers()
    pa = _paper_authors()
    refs = _refs()
    edges = _weighted_edges()
    events = _events()

    # 6 builders
    assert (
        scisci.citation_net(refs, papers=papers, **REF_COLS, paper_col=WORK, year_col=YEAR).height
        > 0
    )
    assert (
        scisci.coauthor_net(
            pa, papers=papers, author_col=AUTHOR, paper_col=WORK, year_col=YEAR
        ).height
        > 0
    )
    assert (
        scisci.cocitation_net(refs, papers=papers, **REF_COLS, paper_col=WORK, year_col=YEAR).height
        > 0
    )
    assert (
        scisci.cociting_net(refs, papers=papers, **REF_COLS, paper_col=WORK, year_col=YEAR).height
        > 0
    )
    assert scisci.bipartite_proj(pa, row_col=AUTHOR, col_col=WORK).height > 0
    tr = scisci.trajectory_net(
        events, entity_col=AUTHOR, time_col=YEAR, state_col=INST, aggregate=True
    )
    assert isinstance(tr, pl.DataFrame)
    assert tr.height > 0

    edge_kw: dict[str, Any] = {"source_col": "from_node", "target_col": "to_node"}
    w_kw: dict[str, Any] = {**edge_kw, "weight_col": "w"}

    # 7. backbone: disparity, threshold, schubert_glanzel
    assert scisci.backbone(edges, method="disparity", alpha=0.9, **w_kw).height > 0
    assert scisci.backbone(edges, method="threshold", threshold=1.5, **w_kw).height > 0
    assert networks.backbone(edges, method="schubert_glanzel", **w_kw).height > 0
    with pytest.raises(ValueError, match="threshold"):
        scisci.backbone(edges, method="threshold", **w_kw)

    # 8. centrality: pagerank & eigenvector, with and without return_meta
    pr_df, pr_meta = scisci.centrality(edges, method="pagerank", return_meta=True, **w_kw)
    assert pr_df.height == 8
    assert pr_meta["converged"]
    ev_df = networks.centrality(edges, method="eigenvector", **w_kw)
    assert ev_df.height == 8

    # 9. communities, 10. k_core, 12. clustering, 13. structural_holes
    assert scisci.communities(edges, seed=1, **w_kw).height == 8
    assert scisci.k_core(edges, **edge_kw).height == 8
    assert scisci.clustering(edges, **edge_kw).height == 8
    assert scisci.structural_holes(edges, **w_kw).height == 8

    # 11. components: all components + largest_only (nodes & edges)
    comp_df, comp_meta = scisci.components(edges, return_meta=True, **w_kw)
    assert comp_df.height == 8
    assert comp_meta["num_components"] == 2
    lcc_nodes = networks.components(edges, largest_only=True, **w_kw)
    assert lcc_nodes.height == 6
    lcc_edges = scisci.components(edges, largest_only=True, return_edges=True, **w_kw)
    assert lcc_edges.height == 7


# --------------------------------------------------------------------------------------
# CSV/Parquet + ColSpec + pandas round-trip + output= across all 5 namespaces
# --------------------------------------------------------------------------------------


def test_files_colspec_and_output(tmp_path: Path) -> None:
    papers_id = _papers().rename({WORK: "id"})
    pa_pid = _paper_authors().rename({WORK: "pid"})
    refs = _refs()

    papers_csv = tmp_path / "papers.csv"
    pa_pq = tmp_path / "pa.parquet"
    refs_csv = tmp_path / "refs.csv"
    papers_id.write_csv(papers_csv)
    pa_pid.write_parquet(pa_pq)
    refs.write_csv(refs_csv)

    # Direct file inputs + multi-table ColSpec + output=
    out_ai = tmp_path / "author_impact.parquet"
    ai = scisci.author_impact(
        pa_pq,
        papers_csv,
        author_col=AUTHOR,
        paper_col=("pid", "id"),
        citation_col=CITES,
        output=out_ai,
    )
    assert ai.height == 4
    assert pl.read_parquet(out_ai).height == 4

    out_co = tmp_path / "coauthor.csv"
    co = scisci.coauthor_net(
        pa_pq,
        papers=papers_csv,
        author_col=AUTHOR,
        paper_col={"paper_authors": "pid", "papers": "id"},
        year_col=YEAR,
        output=out_co,
    )
    assert co.height > 0
    assert pl.read_csv(out_co).height == co.height

    out_dis = tmp_path / "disruption.parquet"
    dis = scisci.disruption(
        refs_csv, papers_csv, **REF_COLS, paper_col={"papers": "id"}, year_col=YEAR, output=out_dis
    )
    assert dis.height > 0
    assert pl.read_parquet(out_dis).height == dis.height


def test_pandas_round_trip_and_output(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    papers_id = _papers().rename({WORK: "id"})
    pa_pid = _paper_authors().rename({WORK: "pid"})
    edges = _weighted_edges()

    # pandas.DataFrame -> pandas.DataFrame round-trip + simultaneous output=
    out_pr = tmp_path / "centrality.parquet"
    pr_pd, pr_meta = scisci.centrality(
        edges.to_pandas(),
        method="pagerank",
        source_col="from_node",
        target_col="to_node",
        weight_col="w",
        return_meta=True,
        output=out_pr,
    )
    assert isinstance(pr_pd, pd.DataFrame)
    assert pr_meta["converged"]
    assert pl.read_parquet(out_pr).height == len(pr_pd)

    ci_pd = scisci.citation_impact(
        papers_id.to_pandas(), citation_col=CITES, paper_col="id", year_col=YEAR
    )
    assert isinstance(ci_pd, pd.DataFrame)
    assert len(ci_pd) == papers_id.height

    tf_pd = scisci.team_freshness(
        pa_pid.to_pandas(),
        papers_id.to_pandas(),
        paper_col=("pid", "id"),
        author_col=AUTHOR,
        year_col=YEAR,
    )
    assert isinstance(tf_pd, pd.DataFrame)
    assert len(tf_pd) > 0
