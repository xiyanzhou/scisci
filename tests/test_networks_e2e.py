"""End-to-end integration tests for the high-level ``scisci.networks`` Polars-native API.

Exercises every function exported by ``scisci.networks`` across:
- All 6 builders (``project_bipartite``, ``citation_network``, ``coauthorship_network``,
  ``cocitation_network``, ``cociting_network``, pure-Polars lazy ``trajectory_network``)
- All 11 analyzers (``extract_multiscale_backbone``, ``schubert_glanzel_normalization``,
  ``threshold_network``, ``sparse_pagerank``, ``sparse_eigenvector_centrality``,
  ``connected_components``, ``largest_connected_component``, ``louvain_communities``,
  ``structural_holes``, ``clustering_coefficient``, ``k_core_decomposition``)
- Both eager ``pl.DataFrame`` and lazy ``pl.LazyFrame`` inputs
- Both string (Polars ``Utf8View``) and integer (``Int64``) IDs
"""

from __future__ import annotations

import unittest

import polars as pl

from scisci import Cols, networks


def _assert_no_nans(df: pl.DataFrame) -> None:
    for name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            n_nan = int(df[name].is_nan().fill_null(False).sum())
            if n_nan != 0:
                raise AssertionError(f"Column {name!r} leaked {n_nan} NaN value(s)")


class TestNetworkExports(unittest.TestCase):
    """Verify explicit ``scisci.networks.__all__`` exports."""

    def test_all_network_functions_exported(self) -> None:
        expected = {
            "project_bipartite",
            "citation_network",
            "coauthorship_network",
            "cocitation_network",
            "cociting_network",
            "trajectory_network",
            "extract_multiscale_backbone",
            "schubert_glanzel_normalization",
            "threshold_network",
            "sparse_pagerank",
            "sparse_eigenvector_centrality",
            "connected_components",
            "largest_connected_component",
            "louvain_communities",
            "structural_holes",
            "clustering_coefficient",
            "k_core_decomposition",
        }
        self.assertTrue(expected.issubset(set(networks.__all__)))
        for name in expected:
            self.assertTrue(callable(getattr(networks, name)), f"{name} is not callable")


class TestNetworkBuildersE2E(unittest.TestCase):
    """End-to-end tests for all 6 functions in ``scisci.networks.builders``."""

    def test_project_bipartite_and_coauthorship_network(self) -> None:
        pa = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A0", "A1", "A2", "A0", "A1", "A1", "A2", "A2", "A3", None],
                Cols.PAPER_ID: ["P0", "P0", "P0", "P1", "P1", "P2", "P2", "P3", "P3", "P3"],
                "unused": list(range(10)),
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P1", "P2", "P3"],
                Cols.YEAR: pl.Series([2020, 2020, 2021, 2021], dtype=pl.Int16),
            }
        )

        # Static coauthorship (eager vs lazy parity)
        co_e = networks.coauthorship_network(pa, upper_triangle=True)
        co_l = networks.coauthorship_network(pa.lazy(), upper_triangle=True)
        self.assertEqual(co_e.columns, ["source", "target", "weight"])
        self.assertEqual(co_e.to_dicts(), co_l.to_dicts())
        edges = {(r["source"], r["target"]): r["weight"] for r in co_e.to_dicts()}
        self.assertAlmostEqual(edges[("A0", "A1")], 2.0)
        self.assertAlmostEqual(edges[("A0", "A2")], 1.0)
        self.assertAlmostEqual(edges[("A1", "A2")], 2.0)
        self.assertAlmostEqual(edges[("A2", "A3")], 1.0)
        self.assertNotIn(("A0", "A3"), edges)

        # Newman fractional weighting
        co_newman = networks.coauthorship_network(
            pa.lazy(), weighting="newman_fractional", upper_triangle=True
        )
        edges_n = {(r["source"], r["target"]): r["weight"] for r in co_newman.to_dicts()}
        self.assertAlmostEqual(edges_n[("A0", "A1")], 1.5)
        self.assertAlmostEqual(edges_n[("A0", "A2")], 0.5)

        # Focus authors (auto-defaults to subset constraint!) & focus papers (bridge_subset)
        co_sub = networks.coauthorship_network(
            pa.lazy(), focus_author_ids=["A0", "A1"], upper_triangle=True
        )
        self.assertEqual(co_sub.height, 1)
        self.assertEqual((co_sub["source"][0], co_sub["target"][0]), ("A0", "A1"))

        co_p3 = networks.coauthorship_network(
            pa.lazy(), focus_paper_ids=["P3"], upper_triangle=True
        )
        self.assertEqual(co_p3.height, 1)
        self.assertEqual((co_p3["source"][0], co_p3["target"][0]), ("A2", "A3"))

        # Temporal coauthorship via separate papers table
        co_t = networks.coauthorship_network(pa.lazy(), papers=papers.lazy(), upper_triangle=True)
        self.assertEqual(co_t.columns, [Cols.YEAR, "source", "target", "weight"])
        self.assertEqual(sorted(co_t[Cols.YEAR].unique().to_list()), [2020, 2021])
        self.assertEqual(co_t.filter(pl.col(Cols.YEAR) == 2021).height, 2)

        # Generic weighted project_bipartite with edge-aligned years & Int64 IDs
        bip_i = pl.DataFrame(
            {
                "u": pl.Series([1, 2, 3], dtype=pl.Int64),
                "v": pl.Series([100, 100, 100], dtype=pl.Int64),
                "w": [2.0, 3.0, 4.0],
                "yr": pl.Series([2022, 2022, 2022], dtype=pl.Int16),
            }
        )
        proj = networks.project_bipartite(
            bip_i.lazy(),
            row_col="u",
            col_col="v",
            mode="rows",
            weight_col="w",
            year_col="yr",
            temporal_by="col",
            upper_triangle=True,
        )
        self.assertEqual(proj.columns, ["yr", "source", "target", "weight"])
        self.assertEqual(proj["source"].dtype, pl.Int64)
        p_map = {(r["source"], r["target"]): r["weight"] for r in proj.to_dicts()}
        self.assertAlmostEqual(p_map[(1, 2)], 6.0, places=12)

    def test_citation_cocitation_and_cociting_networks(self) -> None:
        # P2 cites P1, P2 (self-loop), P0; P3 cites P1, P2, P0
        refs = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: ["P2", "P2", "P2", "P3", "P3", "P3"],
                Cols.CITED_PAPER_ID: ["P1", "P2", "P0", "P1", "P2", "P0"],
            }
        )
        pa = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P1", "P2", "P3"],
                Cols.AUTHOR_ID: ["A0", "A1", "A2", "A1"],
            }
        )
        papers = pl.DataFrame(
            {
                Cols.PAPER_ID: ["P0", "P1", "P2", "P3"],
                Cols.YEAR: pl.Series([2018, 2019, 2020, 2021], dtype=pl.Int16),
            }
        )

        # citation_network removing self-loops & author self-citations (P3->P1 shares A1)
        cn_e = networks.citation_network(
            refs,
            paper_authors=pa,
            remove_self_loops=True,
            remove_author_self_citations=True,
        )
        cn_l = networks.citation_network(
            refs.lazy(),
            paper_authors=pa.lazy(),
            remove_self_loops=True,
            remove_author_self_citations=True,
        )
        self.assertEqual(cn_e.to_dicts(), cn_l.to_dicts())
        pairs = set(
            zip(
                cn_e[Cols.CITING_PAPER_ID].to_list(),
                cn_e[Cols.CITED_PAPER_ID].to_list(),
                strict=True,
            )
        )
        self.assertEqual(pairs, {("P2", "P1"), ("P2", "P0"), ("P3", "P2"), ("P3", "P0")})

        # Temporal citation_network with focus_constraint="citing"
        cn_t = networks.citation_network(
            refs.lazy(),
            papers=papers.lazy(),
            focus_paper_ids=["P3"],
            focus_constraint="citing",
        )
        self.assertEqual(cn_t.columns, [Cols.YEAR, Cols.CITING_PAPER_ID, Cols.CITED_PAPER_ID])
        self.assertEqual(cn_t[Cols.YEAR].unique().to_list(), [2021])

        # cocitation_network: P1 and P0 are co-cited by BOTH P2 and P3 (weight 2.0)
        cc_e = networks.cocitation_network(refs, upper_triangle=True)
        cc_l = networks.cocitation_network(refs.lazy(), upper_triangle=True)
        self.assertEqual(cc_e.to_dicts(), cc_l.to_dicts())
        cc_map = {tuple(sorted((r["source"], r["target"]))): r["weight"] for r in cc_e.to_dicts()}
        self.assertAlmostEqual(cc_map[("P0", "P1")], 2.0)

        cc_t = networks.cocitation_network(refs.lazy(), papers=papers.lazy(), upper_triangle=True)
        self.assertEqual(sorted(cc_t[Cols.YEAR].unique().to_list()), [2020, 2021])

        # cociting_network (bibliographic coupling): P2 and P3 share {P0, P1, P2} (weight 3.0)
        bc_e = networks.cociting_network(refs, upper_triangle=True)
        bc_l = networks.cociting_network(refs.lazy(), upper_triangle=True)
        self.assertEqual(bc_e.to_dicts(), bc_l.to_dicts())
        self.assertEqual(bc_e.height, 1)
        self.assertEqual(tuple(sorted((bc_e["source"][0], bc_e["target"][0]))), ("P2", "P3"))
        self.assertAlmostEqual(bc_e["weight"][0], 3.0)

        # Temporal cociting_network on Int64 IDs
        refs_i = pl.DataFrame(
            {
                Cols.CITING_PAPER_ID: pl.Series([10, 20, 20], dtype=pl.Int64),
                Cols.CITED_PAPER_ID: pl.Series([1, 1, 2], dtype=pl.Int64),
                Cols.CITING_YEAR: pl.Series([2020, 2020, 2020], dtype=pl.Int16),
            }
        )
        bc_i = networks.cociting_network(refs_i.lazy(), temporal=True, upper_triangle=True)
        self.assertEqual(bc_i["source"].dtype, pl.Int64)
        self.assertEqual(
            bc_i.to_dicts(),
            [{Cols.YEAR: 2020, "source": 10, "target": 20, "weight": 1.0}],
        )

    def test_trajectory_network_lazy_collapse_return_and_aggregate(self) -> None:
        # A1: MIT(2015) -> MIT(2015 dup) -> MIT(2016) -> Stanford(2017) -> MIT(2020) (return!)
        # A2: MIT(2016) -> Stanford(2018)
        # A3: Oxford(2019) only (no transition)
        # Null rows must be dropped cleanly
        events = pl.DataFrame(
            {
                Cols.AUTHOR_ID: ["A1", "A1", "A1", "A1", "A1", "A2", "A2", "A3", None, "A1"],
                Cols.YEAR: [2015, 2015, 2016, 2017, 2020, 2016, 2018, 2019, 2020, 2021],
                Cols.AFFILIATION_ID: [
                    "MIT",
                    "MIT",
                    "MIT",
                    "Stanford",
                    "MIT",
                    "MIT",
                    "Stanford",
                    "Oxford",
                    "MIT",
                    None,
                ],
            }
        )

        # LazyFrame preserves laziness; DataFrame returns DataFrame
        traj_lf = networks.trajectory_network(events.lazy())
        self.assertIsInstance(traj_lf, pl.LazyFrame)
        traj_e = networks.trajectory_network(events)
        self.assertIsInstance(traj_e, pl.DataFrame)
        self.assertEqual(traj_lf.collect(engine="streaming").to_dicts(), traj_e.to_dicts())
        self.assertEqual(
            traj_e.columns,
            [Cols.AUTHOR_ID, Cols.YEAR, Cols.AFFILIATION_ID, "next_state", "next_time"],
        )
        self.assertEqual(
            traj_e.to_dicts(),
            [
                {
                    Cols.AUTHOR_ID: "A1",
                    Cols.YEAR: 2015,
                    Cols.AFFILIATION_ID: "MIT",
                    "next_state": "Stanford",
                    "next_time": 2017,
                },
                {
                    Cols.AUTHOR_ID: "A1",
                    Cols.YEAR: 2017,
                    Cols.AFFILIATION_ID: "Stanford",
                    "next_state": "MIT",
                    "next_time": 2020,
                },
                {
                    Cols.AUTHOR_ID: "A2",
                    Cols.YEAR: 2016,
                    Cols.AFFILIATION_ID: "MIT",
                    "next_state": "Stanford",
                    "next_time": 2018,
                },
            ],
        )

        # Aggregated weighted edge list plugs directly into Rust analyzers
        agg_lf = networks.trajectory_network(events.lazy(), aggregate=True)
        self.assertIsInstance(agg_lf, pl.LazyFrame)
        agg_df = agg_lf.collect(engine="streaming")
        self.assertEqual(
            agg_df.to_dicts(),
            [
                {"source": "MIT", "target": "Stanford", "weight": 2.0},
                {"source": "Stanford", "target": "MIT", "weight": 1.0},
            ],
        )
        pr = networks.sparse_pagerank(agg_lf)
        self.assertEqual(pr.height, 2)
        self.assertAlmostEqual(float(pr["score"].sum()), 1.0, places=9)

        # Temporal aggregated transitions
        agg_t = networks.trajectory_network(events, aggregate=True, temporal=True)
        self.assertEqual(
            agg_t.to_dicts(),
            [
                {Cols.YEAR: 2017, "source": "MIT", "target": "Stanford", "weight": 1.0},
                {Cols.YEAR: 2018, "source": "MIT", "target": "Stanford", "weight": 1.0},
                {Cols.YEAR: 2020, "source": "Stanford", "target": "MIT", "weight": 1.0},
            ],
        )

        # Empty events frame handled cleanly
        empty = pl.DataFrame(
            {
                Cols.AUTHOR_ID: pl.Series([], dtype=pl.String),
                Cols.YEAR: pl.Series([], dtype=pl.Int16),
                Cols.AFFILIATION_ID: pl.Series([], dtype=pl.String),
            }
        )
        self.assertEqual(networks.trajectory_network(empty).height, 0)
        self.assertEqual(networks.trajectory_network(empty, aggregate=True).height, 0)


class TestNetworkAnalysisE2E(unittest.TestCase):
    """End-to-end tests for all 11 functions in ``scisci.networks.analysis``."""

    def test_backbone_schubert_glanzel_and_threshold(self) -> None:
        edges = pl.DataFrame(
            {
                "source": ["N0", "N0", "N0", "N1", "N1", "N2", "N2", "N3"],
                "target": ["N1", "N2", "N3", "N0", "N2", "N0", "N1", "N0"],
                "weight": [90.0, 5.0, 5.0, 90.0, 90.0, 5.0, 90.0, 5.0],
            }
        )

        bb_e = networks.extract_multiscale_backbone(edges, alpha=0.05, undirected=False)
        bb_l = networks.extract_multiscale_backbone(edges.lazy(), alpha=0.05, undirected=False)
        self.assertEqual(bb_e.to_dicts(), bb_l.to_dicts())
        self.assertEqual(bb_e.to_dicts(), [{"source": "N0", "target": "N1", "weight": 90.0}])

        bb_u = networks.extract_multiscale_backbone(
            edges.lazy(), alpha=0.05, undirected=True, keep_degree1=True
        )
        self.assertEqual(bb_u.height, 4)

        # Schubert-Glanzel normalization on Int64 IDs
        sg_in = pl.DataFrame(
            {
                "u": pl.Series([0, 0, 1, 1], dtype=pl.Int64),
                "v": pl.Series([0, 1, 0, 1], dtype=pl.Int64),
                "w": [4.0, 2.0, 1.0, 3.0],
            }
        )
        sg = networks.schubert_glanzel_normalization(
            sg_in.lazy(), source_col="u", target_col="v", weight_col="w"
        )
        self.assertEqual(sg.columns, ["u", "v", "w"])
        self.assertEqual(sg["u"].dtype, pl.Int64)
        sg_map = {(r["u"], r["v"]): r["w"] for r in sg.to_dicts()}
        self.assertAlmostEqual(sg_map[(0, 0)], 8.0 / 15.0, places=12)
        self.assertAlmostEqual(sg_map[(1, 1)], 9.0 / 10.0, places=12)

        # threshold_network
        th_strict = networks.threshold_network(edges.lazy(), threshold=5.0, inclusive=False)
        th_inc = networks.threshold_network(edges, threshold=5.0, inclusive=True)
        self.assertEqual(th_strict.height, 4)
        self.assertEqual(th_inc.height, 8)

    def test_pagerank_eigenvector_components_lcc_and_louvain(self) -> None:
        # Directed dangling chain A -> B -> C (using citing/cited fallback!)
        chain = pl.DataFrame(
            {Cols.CITING_PAPER_ID: ["A", "B"], Cols.CITED_PAPER_ID: ["B", "C"]}
        )
        pr_df = networks.sparse_pagerank(chain.lazy(), alpha=0.85, max_iter=200, tol=1e-12)
        pr_df2, pr_meta = networks.sparse_pagerank(
            chain, alpha=0.85, max_iter=200, tol=1e-12, return_meta=True
        )
        self.assertIsInstance(pr_df, pl.DataFrame)
        self.assertTrue(pr_meta["converged"])
        self.assertEqual(pr_df.to_dicts(), pr_df2.to_dicts())
        a = 0.85
        denom = 1.0 + (1.0 + a) + (1.0 + a + a * a)
        scores = dict(zip(pr_df["node_id"].to_list(), pr_df["score"].to_list(), strict=True))
        self.assertAlmostEqual(scores["A"], 1.0 / denom, places=9)
        self.assertAlmostEqual(scores["C"], (1.0 + a + a * a) / denom, places=9)

        # Personalized PageRank via Mapping
        pr_pers = networks.sparse_pagerank(
            pl.DataFrame({"source": ["A", "B"], "target": ["B", "A"], "weight": [2.0, 1.0]}).lazy(),
            personalization={"A": 0.7, "B": 0.2, "C": 0.1},
            dangling={"A": 1.0, "B": 0.0, "C": 0.0},
            max_iter=300,
            tol=1e-12,
        )
        self.assertAlmostEqual(float(pr_pers["score"].sum()), 1.0, places=9)

        # sparse_eigenvector_centrality on Int64 IDs with isolated node 3
        tri = pl.DataFrame(
            {
                "source": pl.Series([0, 1, 1, 2, 2, 0], dtype=pl.Int64),
                "target": pl.Series([1, 0, 2, 1, 0, 2], dtype=pl.Int64),
                "weight": [1.0] * 6,
            }
        )
        ev_df, ev_meta = networks.sparse_eigenvector_centrality(
            tri.lazy(), nodes=[0, 1, 2, 3], tol=1e-10, return_meta=True
        )
        self.assertTrue(ev_meta["converged"])
        self.assertEqual(ev_df["node_id"].dtype, pl.Int64)
        ev_map = dict(zip(ev_df["node_id"].to_list(), ev_df["score"].to_list(), strict=True))
        self.assertAlmostEqual(ev_map[0], ev_map[1], places=8)
        self.assertAlmostEqual(ev_map[3], 0.0, places=8)

        # connected_components & largest_connected_component (nodes + return_edges)
        cyc = pl.DataFrame(
            {"source": ["N0", "N1", "N2", "N2"], "target": ["N1", "N2", "N0", "N3"]}
        )
        cc_w, cc_w_meta = networks.connected_components(
            cyc.lazy(), nodes=["N0", "N1", "N2", "N3", "N4"], mode="weak", return_meta=True
        )
        self.assertEqual(cc_w_meta["num_components"], 2)
        self.assertEqual(cc_w.height, 5)

        cc_s, cc_s_meta = networks.connected_components(
            cyc, nodes=["N0", "N1", "N2", "N3", "N4"], mode="strong", return_meta=True
        )
        self.assertEqual(cc_s_meta["num_components"], 3)
        self.assertEqual(cc_s.height, 5)

        lcc_nodes = networks.largest_connected_component(
            cyc.lazy(), nodes=["N0", "N1", "N2", "N3", "N4"], mode="strong"
        )
        self.assertEqual(sorted(lcc_nodes["node_id"].to_list()), ["N0", "N1", "N2"])

        lcc_edges = networks.largest_connected_component(
            cyc.lazy(), nodes=["N0", "N1", "N2", "N3", "N4"], mode="strong", return_edges=True
        )
        self.assertEqual(lcc_edges.height, 3)

        # louvain_communities on two K_4 cliques linked by one weak bridge
        l_src: list[str] = []
        l_dst: list[str] = []
        l_w: list[float] = []
        for base in (0, 4):
            for i in range(4):
                for j in range(4):
                    if i != j:
                        l_src.append(f"V{base + i}")
                        l_dst.append(f"V{base + j}")
                        l_w.append(5.0)
        l_src.extend(["V0", "V4"])
        l_dst.extend(["V4", "V0"])
        l_w.extend([0.5, 0.5])
        l_edges = pl.DataFrame({"source": l_src, "target": l_dst, "weight": l_w})

        lv_df = networks.louvain_communities(l_edges.lazy(), seed=42)
        lv_df2, lv_meta = networks.louvain_communities(l_edges, seed=42, return_meta=True)
        self.assertEqual(lv_df.to_dicts(), lv_df2.to_dicts())
        self.assertEqual(lv_meta["num_communities"], 2)
        self.assertGreater(lv_meta["modularity"], 0.4)

    def test_structural_holes_clustering_and_k_core(self) -> None:
        tri = pl.DataFrame({"source": ["N0", "N1", "N2"], "target": ["N1", "N2", "N0"]})
        nodes = ["N0", "N1", "N2", "N3"]

        # structural_holes (unweighted + isolated node -> native null)
        sh_e = networks.structural_holes(tri, nodes=nodes)
        sh_l = networks.structural_holes(tri.lazy(), nodes=nodes)
        _assert_no_nans(sh_e)
        self.assertEqual(sh_e.to_dicts(), sh_l.to_dicts())
        sh_rows = {r["node_id"]: r for r in sh_e.to_dicts()}
        self.assertAlmostEqual(sh_rows["N0"]["constraint"], 1.125, places=12)
        self.assertAlmostEqual(sh_rows["N0"]["effective_size"], 1.0, places=12)
        self.assertAlmostEqual(sh_rows["N0"]["efficiency"], 0.5, places=12)
        self.assertIsNone(sh_rows["N3"]["constraint"])

        # Weighted structural_holes (and weight_col=None override)
        w_edges = pl.DataFrame(
            {
                "source": pl.Series([0, 0, 1, 1], dtype=pl.Int64),
                "target": pl.Series([1, 2, 2, 3], dtype=pl.Int64),
                "weight": [1.0, 3.0, 6.0, 12.0],
            }
        )
        wsh = networks.structural_holes(w_edges.lazy())
        wsh_rows = {r["node_id"]: r for r in wsh.to_dicts()}
        self.assertAlmostEqual(wsh_rows[0]["effective_size"], 1.375, places=12)
        ush = networks.structural_holes(w_edges, weight_col=None)
        ush_rows = {r["node_id"]: r for r in ush.to_dicts()}
        self.assertAlmostEqual(ush_rows[0]["effective_size"], 1.0, places=12)

        # clustering_coefficient
        cl_df, cl_meta = networks.clustering_coefficient(
            tri.lazy(), nodes=nodes, zero_if_lt2=False, return_meta=True
        )
        _assert_no_nans(cl_df)
        cl_rows = {r["node_id"]: r for r in cl_df.to_dicts()}
        self.assertAlmostEqual(cl_rows["N0"]["local_clustering"], 1.0, places=12)
        self.assertEqual(cl_rows["N0"]["triangles"], 1)
        self.assertIsNone(cl_rows["N3"]["local_clustering"])
        self.assertAlmostEqual(cl_meta["global_transitivity"], 1.0, places=12)

        # k_core_decomposition on Int64 IDs
        kc_edges = pl.DataFrame(
            {
                "source": pl.Series([0, 0, 0, 1, 1, 2, 0], dtype=pl.Int64),
                "target": pl.Series([1, 2, 3, 2, 3, 3, 4], dtype=pl.Int64),
            }
        )
        kc_df, kc_meta = networks.k_core_decomposition(
            kc_edges.lazy(), nodes=[0, 1, 2, 3, 4, 5], return_meta=True
        )
        self.assertEqual(kc_meta["max_core"], 3)
        kc_map = dict(zip(kc_df["node_id"].to_list(), kc_df["core_number"].to_list(), strict=True))
        self.assertEqual(kc_map, {0: 3, 1: 3, 2: 3, 3: 3, 4: 1, 5: 0})


if __name__ == "__main__":
    unittest.main()
