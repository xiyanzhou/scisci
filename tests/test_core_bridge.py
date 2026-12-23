"""Comprehensive Arrow-bridge test suite for ``scisci._core`` (graph & metrics bindings).

Exercises every exported function in ``scisci._core`` directly through Polars 2.2
``DataFrame``/``Series`` and PyArrow arrays, validating:
- Polars 2.2 ``Utf8View`` string IDs, PyArrow ``Utf8``/``LargeUtf8``, and ``Int32``/``UInt32``/``Int64``/``UInt64`` IDs
- Preservation of exact original Arrow ID types on output
- ``FixedSizeList<Float32/Float64>``, ``List<Float32/Float64>``, and ``LargeList<Float32/Float64>`` embeddings
- Native Arrow ``null`` mapping for undefined/``NaN`` outputs (zero leaked ``NaN``s)
- Analytical accuracy, configuration switches, error handling, and empty inputs
"""

from __future__ import annotations

import ast
import inspect
import math
import unittest
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa

from scisci import _core


def _assert_no_nan_floats(df: pl.DataFrame) -> None:
    """Assert that no floating-point column in ``df`` leaks ``NaN`` (must be native null)."""
    for name, dtype in df.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            n_nan = int(df[name].is_nan().fill_null(False).sum())
            if n_nan != 0:
                raise AssertionError(f"Column {name!r} leaked {n_nan} NaN value(s); expected null")


class TestArrowBridgeContract(unittest.TestCase):
    """Core Arrow C Data Interface contract, ID type roundtripping, and error handling."""

    def test_version_and_smoke_roundtrips(self) -> None:
        self.assertIsInstance(_core.version(), str)
        self.assertTrue(len(_core.version()) > 0)

        col = pl.Series("x", [1, 2, 3], dtype=pl.UInt32)
        rt_col = pl.from_arrow(_core.roundtrip_u32_column(col))
        assert isinstance(rt_col, pl.Series)
        self.assertEqual(rt_col.to_list(), [1, 2, 3])
        self.assertEqual(rt_col.dtype, pl.UInt32)

        df = pl.DataFrame({"a": [1, 2], "b": ["W1", "W2"]})
        rt_df = pl.DataFrame(_core.roundtrip_table(df))
        self.assertEqual(rt_df.to_dict(as_series=False), {"a": [1, 2], "b": ["W1", "W2"]})

    def test_all_supported_id_arrow_types_preserved(self) -> None:
        """Verify Utf8View, Utf8, LargeUtf8, Int32, UInt32, Int64, UInt64 ID preservation."""
        cases: list[tuple[str, Any, Any, pa.DataType, list[Any]]] = [
            (
                "polars_utf8view",
                pl.Series("s", ["W10", "W20"]),
                pl.Series("t", ["W20", "W30"]),
                pa.string_view(),
                ["W10", "W20", "W30"],
            ),
            (
                "pyarrow_utf8",
                pa.array(["W10", "W20"], type=pa.string()),
                pa.array(["W20", "W30"], type=pa.string()),
                pa.string(),
                ["W10", "W20", "W30"],
            ),
            (
                "pyarrow_large_utf8",
                pa.array(["W10", "W20"], type=pa.large_string()),
                pa.array(["W20", "W30"], type=pa.large_string()),
                pa.large_string(),
                ["W10", "W20", "W30"],
            ),
            (
                "int32_with_negative",
                pl.Series("s", [-5, 10], dtype=pl.Int32),
                pl.Series("t", [10, 20], dtype=pl.Int32),
                pa.int32(),
                [-5, 10, 20],
            ),
            (
                "uint32",
                pl.Series("s", [1, 2], dtype=pl.UInt32),
                pl.Series("t", [2, 3], dtype=pl.UInt32),
                pa.uint32(),
                [1, 2, 3],
            ),
            (
                "int64_with_negative",
                pl.Series("s", [-100, 200], dtype=pl.Int64),
                pl.Series("t", [200, 300], dtype=pl.Int64),
                pa.int64(),
                [-100, 200, 300],
            ),
            (
                "uint64",
                pl.Series("s", [10, 20], dtype=pl.UInt64),
                pl.Series("t", [20, 30], dtype=pl.UInt64),
                pa.uint64(),
                [10, 20, 30],
            ),
        ]

        for label, src, dst, expected_pa_type, expected_nodes in cases:
            with self.subTest(label=label):
                lcc_arr = _core.largest_connected_component(src, dst, mode="weak")
                pa_arr = pa.array(lcc_arr)
                self.assertEqual(pa_arr.type, expected_pa_type)
                self.assertEqual(sorted(pa_arr.to_pylist()), sorted(expected_nodes))

                comp_tbl, meta = _core.connected_components(src, dst, mode="weak")
                pa_tbl = pa.table(comp_tbl)
                self.assertEqual(pa_tbl.schema.field("node_id").type, expected_pa_type)
                self.assertEqual(meta["num_components"], 1)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            _core.connected_components(pl.Series(["A", "B"]), pl.Series(["B"]))
        with self.assertRaises(ValueError):
            _core.connected_components(pl.Series(["A", None]), pl.Series(["B", "C"]))
        with self.assertRaises(ValueError):
            _core.connected_components(pl.Series(["A"]), pl.Series([1], dtype=pl.Int64))
        with self.assertRaises(ValueError):
            _core.connected_components(pl.Series(["A"]), pl.Series(["B"]), mode="invalid")
        with self.assertRaises(ValueError):
            _core.sparse_pagerank(
                pl.Series(["A"]),
                pl.Series(["B"]),
                personalization=pl.Series([1.0, 0.0]),
            )

    def test_long_utf8view_strings_and_pyi_stub_parity(self) -> None:
        # Exercise out-of-line (>12 byte) Utf8View storage (DOIs, long IDs, URLs)
        long_src = pl.Series(
            [
                "https://example.org/papers/2741809807",
                "10.1038/s41586-022-05543-x",
                "WOS:000284910200004",
            ]
        )
        long_dst = pl.Series(
            [
                "10.1038/s41586-022-05543-x",
                "WOS:000284910200004",
                "https://example.org/papers/2741809807",
            ]
        )
        lcc = pl.from_arrow(_core.largest_connected_component(long_src, long_dst, mode="strong"))
        assert isinstance(lcc, pl.Series)
        self.assertEqual(
            sorted(lcc.to_list()),
            sorted(
                [
                    "https://example.org/papers/2741809807",
                    "10.1038/s41586-022-05543-x",
                    "WOS:000284910200004",
                ]
            ),
        )

        # Verify 100% 1:1 parity between python/scisci/_core.pyi and compiled scisci._core
        pyi_path = Path(__file__).resolve().parents[1] / "python" / "scisci" / "_core.pyi"
        tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
        stub_funcs: dict[str, ast.FunctionDef] = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        runtime_funcs = {
            name
            for name in dir(_core)
            if not name.startswith("_") and callable(getattr(_core, name))
        }
        self.assertEqual(set(stub_funcs.keys()), runtime_funcs)

        for name, node in stub_funcs.items():
            sig = inspect.signature(getattr(_core, name))
            stub_pos = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
            stub_kwonly = [a.arg for a in node.args.kwonlyargs]
            rt_pos = [
                p.name
                for p in sig.parameters.values()
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            rt_kwonly = [
                p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.KEYWORD_ONLY
            ]
            self.assertEqual(stub_pos, rt_pos, f"positional params mismatch for {name}")
            self.assertEqual(stub_kwonly, rt_kwonly, f"kw-only params mismatch for {name}")


class TestGraphBindings(unittest.TestCase):
    """Tests for all 13 graph bindings in ``scisci._core``."""

    def test_project_bipartite_modes_weights_focus_and_temporal(self) -> None:
        # Authors A0..A3, Papers P0..P3:
        # P0 (2020): {A0, A1, A2} (k=3)
        # P1 (2020): {A0, A1} (k=2)
        # P2 (2021): {A1, A2} (k=2)
        # P3 (2021): {A2, A3} (k=2)
        df = pl.DataFrame(
            {
                "author_id": ["A0", "A1", "A2", "A0", "A1", "A1", "A2", "A2", "A3"],
                "paper_id": ["P0", "P0", "P0", "P1", "P1", "P2", "P2", "P3", "P3"],
                "year": [2020, 2020, 2020, 2020, 2020, 2021, 2021, 2021, 2021],
            }
        )

        # Static coauthorship (count, upper_triangle=True)
        out = pl.DataFrame(
            _core.project_bipartite(
                df["author_id"],
                df["paper_id"],
                mode="coauthorship",
                weighting="count",
                upper_triangle=True,
            )
        )
        self.assertEqual(out.columns, ["source", "target", "weight"])
        self.assertEqual(out["source"].dtype, pl.String)
        edges = {(r["source"], r["target"]): r["weight"] for r in out.to_dicts()}
        self.assertAlmostEqual(edges[("A0", "A1")], 2.0)
        self.assertAlmostEqual(edges[("A0", "A2")], 1.0)
        self.assertAlmostEqual(edges[("A1", "A2")], 2.0)
        self.assertAlmostEqual(edges[("A2", "A3")], 1.0)
        self.assertNotIn(("A0", "A3"), edges)

        # Newman fractional weighting: P0 contributes 1/(3-1)=0.5, P1..P3 contribute 1.0
        out_newman = pl.DataFrame(
            _core.project_bipartite(
                df["author_id"],
                df["paper_id"],
                mode="coauthorship",
                weighting="newman_fractional",
                upper_triangle=True,
            )
        )
        edges_n = {(r["source"], r["target"]): r["weight"] for r in out_newman.to_dicts()}
        self.assertAlmostEqual(edges_n[("A0", "A1")], 1.5)
        self.assertAlmostEqual(edges_n[("A0", "A2")], 0.5)
        self.assertAlmostEqual(edges_n[("A1", "A2")], 1.5)

        # Focus constraint: subset {A0, A1}
        out_sub = pl.DataFrame(
            _core.project_bipartite(
                df["author_id"],
                df["paper_id"],
                mode="coauthorship",
                focus_ids=pl.Series(["A0", "A1"]),
                focus_constraint="subset",
                upper_triangle=True,
            )
        )
        self.assertEqual(out_sub.height, 1)
        self.assertEqual(out_sub["source"][0], "A0")
        self.assertEqual(out_sub["target"][0], "A1")

        # BridgeSubset focus constraint: restrict to paper P3 only -> {A2, A3}
        out_bs = pl.DataFrame(
            _core.project_bipartite(
                df["author_id"],
                df["paper_id"],
                mode="coauthorship",
                focus_ids=pl.Series(["P3"]),
                focus_constraint="bridge_subset",
                upper_triangle=True,
            )
        )
        self.assertEqual(out_bs.height, 1)
        self.assertEqual((out_bs["source"][0], out_bs["target"][0]), ("A2", "A3"))

        # Cociting (cols projection) on Int64 IDs
        df_int = pl.DataFrame({"cited": [1, 1, 2], "citing": [10, 20, 20]})
        cociting = pl.DataFrame(
            _core.project_bipartite(
                df_int["cited"], df_int["citing"], mode="cociting", upper_triangle=True
            )
        )
        self.assertEqual(cociting["source"].dtype, pl.Int64)
        self.assertEqual(cociting.to_dicts(), [{"source": 10, "target": 20, "weight": 1.0}])

        # Temporal coauthorship via edge-aligned years
        temp = pl.DataFrame(
            _core.project_bipartite(
                df["author_id"],
                df["paper_id"],
                mode="coauthorship",
                years=df["year"],
                upper_triangle=True,
            )
        )
        self.assertEqual(temp.columns, ["year", "source", "target", "weight"])
        self.assertEqual(sorted(temp["year"].unique().to_list()), [2020, 2021])
        y2021 = temp.filter(pl.col("year") == 2021)
        self.assertEqual(y2021.height, 2)  # (A1,A2) and (A2,A3)

        # Empty input
        empty = pl.DataFrame(
            _core.project_bipartite(
                pl.Series([], dtype=pl.String),
                pl.Series([], dtype=pl.String),
                mode="coauthorship",
            )
        )
        self.assertEqual(empty.height, 0)
        self.assertEqual(empty.columns, ["source", "target", "weight"])

    def test_citation_subgraph_static_temporal_and_self_cites(self) -> None:
        citing = pl.Series(["P2", "P2", "P3", "P3"])
        cited = pl.Series(["P1", "P2", "P1", "P2"])
        # Author A1 wrote P1 and P3 -> P3->P1 is an author self-citation
        pa_p = pl.Series(["P1", "P2", "P3"])
        pa_a = pl.Series(["A1", "A2", "A1"])

        sub = pl.DataFrame(
            _core.citation_subgraph(
                citing,
                cited,
                remove_self_loops=True,
                remove_author_self_citations=True,
                pa_paper_ids=pa_p,
                pa_author_ids=pa_a,
            )
        )
        pairs = set(
            zip(sub["citing_paper_id"].to_list(), sub["cited_paper_id"].to_list(), strict=True)
        )
        self.assertEqual(pairs, {("P2", "P1"), ("P3", "P2")})

        # Temporal citation subgraph with focus_constraint="citing"
        p_ids = pl.Series(["P1", "P2", "P3"])
        p_yrs = pl.Series([2019, 2020, 2021], dtype=pl.Int16)
        sub_t = pl.DataFrame(
            _core.citation_subgraph(
                citing,
                cited,
                focus_paper_ids=pl.Series(["P3"]),
                focus_constraint="citing",
                paper_ids=p_ids,
                pub_years=p_yrs,
            )
        )
        self.assertEqual(sub_t.columns, ["year", "citing_paper_id", "cited_paper_id"])
        self.assertEqual(sub_t["year"].to_list(), [2021, 2021])

        # Empty input
        empty = pl.DataFrame(
            _core.citation_subgraph(pl.Series([], dtype=pl.Int64), pl.Series([], dtype=pl.Int64))
        )
        self.assertEqual(empty.height, 0)

    def test_backbone_schubert_glanzel_and_threshold(self) -> None:
        # Backbone test graph matching scisci-core unit test
        src = pl.Series(["N0", "N0", "N0", "N1", "N1", "N2", "N2", "N3"])
        dst = pl.Series(["N1", "N2", "N3", "N0", "N2", "N0", "N1", "N0"])
        w = pl.Series([90.0, 5.0, 5.0, 90.0, 90.0, 5.0, 90.0, 5.0])

        bb_dir = pl.DataFrame(
            _core.extract_multiscale_backbone(src, dst, w, alpha=0.05, undirected=False)
        )
        self.assertEqual(bb_dir.to_dicts(), [{"source": "N0", "target": "N1", "weight": 90.0}])

        bb_undir = pl.DataFrame(
            _core.extract_multiscale_backbone(
                src, dst, w, alpha=0.05, undirected=True, keep_degree1=True
            )
        )
        self.assertEqual(bb_undir.height, 4)

        # Schubert-Glanzel exact analytical test: A = [[4, 2], [1, 3]]
        sg = pl.DataFrame(
            _core.schubert_glanzel_normalization(
                pl.Series([0, 0, 1, 1], dtype=pl.Int64),
                pl.Series([0, 1, 0, 1], dtype=pl.Int64),
                pl.Series([4.0, 2.0, 1.0, 3.0]),
            )
        )
        sg_map = {(r["source"], r["target"]): r["weight"] for r in sg.to_dicts()}
        self.assertAlmostEqual(sg_map[(0, 0)], 8.0 / 15.0, places=12)
        self.assertAlmostEqual(sg_map[(0, 1)], 4.0 / 15.0, places=12)
        self.assertAlmostEqual(sg_map[(1, 0)], 3.0 / 10.0, places=12)
        self.assertAlmostEqual(sg_map[(1, 1)], 9.0 / 10.0, places=12)

        # Threshold network (strict vs inclusive)
        th_strict = pl.DataFrame(
            _core.threshold_network(src, dst, w, threshold=5.0, inclusive=False)
        )
        self.assertEqual(th_strict.height, 4)
        th_inc = pl.DataFrame(_core.threshold_network(src, dst, w, threshold=5.0, inclusive=True))
        self.assertEqual(th_inc.height, 8)

    def test_pagerank_eigenvector_components_and_louvain(self) -> None:
        # Analytical 3-node dangling chain: A -> B -> C
        src = pl.Series(["A", "B"])
        dst = pl.Series(["B", "C"])
        pr_tbl, pr_meta = _core.sparse_pagerank(src, dst, alpha=0.85, max_iter=200, tol=1e-12)
        pr_df = pl.DataFrame(pr_tbl)
        self.assertTrue(pr_meta["converged"])
        self.assertGreater(pr_meta["iterations"], 0)
        a = 0.85
        denom = 1.0 + (1.0 + a) + (1.0 + a + a * a)
        scores = dict(zip(pr_df["node_id"].to_list(), pr_df["score"].to_list(), strict=True))
        self.assertAlmostEqual(scores["A"], 1.0 / denom, places=9)
        self.assertAlmostEqual(scores["B"], (1.0 + a) / denom, places=9)
        self.assertAlmostEqual(scores["C"], (1.0 + a + a * a) / denom, places=9)

        # Eigenvector centrality on symmetric triangle + leaf (with weights and explicit node_ids)
        ev_tbl, ev_meta = _core.sparse_eigenvector_centrality(
            pl.Series([0, 1, 1, 2, 2, 0], dtype=pl.Int64),
            pl.Series([1, 0, 2, 1, 0, 2], dtype=pl.Int64),
            weights=pl.Series([1.0] * 6),
            node_ids=pl.Series([0, 1, 2, 3], dtype=pl.Int64),
            shift=True,
            tol=1e-10,
        )
        ev_df = pl.DataFrame(ev_tbl)
        self.assertTrue(ev_meta["converged"])
        ev_map = dict(zip(ev_df["node_id"].to_list(), ev_df["score"].to_list(), strict=True))
        self.assertAlmostEqual(ev_map[0], ev_map[1], places=8)
        self.assertAlmostEqual(ev_map[3], 0.0, places=8)

        # Connected components & LCC (weak vs strong)
        # Directed cycle 0->1->2->0 + directed tail 2->3 + isolated 4
        c_src = pl.Series(["N0", "N1", "N2", "N2"])
        c_dst = pl.Series(["N1", "N2", "N0", "N3"])
        c_nodes = pl.Series(["N0", "N1", "N2", "N3", "N4"])
        cc_w_tbl, cc_w_meta = _core.connected_components(
            c_src, c_dst, node_ids=c_nodes, mode="weak"
        )
        self.assertEqual(cc_w_meta["num_components"], 2)
        self.assertEqual(pl.DataFrame(cc_w_tbl).height, 5)

        cc_s_tbl, cc_s_meta = _core.connected_components(
            c_src, c_dst, node_ids=c_nodes, mode="strong"
        )
        self.assertEqual(cc_s_meta["num_components"], 3)
        self.assertEqual(pl.DataFrame(cc_s_tbl).height, 5)
        lcc_s = pl.from_arrow(
            _core.largest_connected_component(c_src, c_dst, node_ids=c_nodes, mode="strong")
        )
        assert isinstance(lcc_s, pl.Series)
        self.assertEqual(sorted(lcc_s.to_list()), ["N0", "N1", "N2"])

        # Louvain communities on two K_4 cliques linked by one weak bridge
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

        lv_tbl, lv_meta = _core.louvain_communities(
            pl.Series(l_src), pl.Series(l_dst), weights=pl.Series(l_w), seed=42
        )
        lv_df = pl.DataFrame(lv_tbl)
        self.assertEqual(lv_meta["num_communities"], 2)
        self.assertGreater(lv_meta["modularity"], 0.4)
        comm_map = dict(
            zip(lv_df["node_id"].to_list(), lv_df["community_id"].to_list(), strict=True)
        )
        self.assertEqual(len({comm_map[f"V{i}"] for i in range(4)}), 1)
        self.assertEqual(len({comm_map[f"V{i}"] for i in range(4, 8)}), 1)
        self.assertNotEqual(comm_map["V0"], comm_map["V4"])

    def test_structural_holes_clustering_and_k_core(self) -> None:
        # K_3 triangle (N0, N1, N2) + isolated node N3
        src = pl.Series(["N0", "N1", "N2"])
        dst = pl.Series(["N1", "N2", "N0"])
        nodes = pl.Series(["N0", "N1", "N2", "N3"])

        sh_df = pl.DataFrame(_core.structural_holes(src, dst, node_ids=nodes))
        _assert_no_nan_floats(sh_df)
        sh_rows = {r["node_id"]: r for r in sh_df.to_dicts()}
        self.assertAlmostEqual(sh_rows["N0"]["constraint"], 1.125, places=12)
        self.assertAlmostEqual(sh_rows["N0"]["effective_size"], 1.0, places=12)
        self.assertAlmostEqual(sh_rows["N0"]["efficiency"], 0.5, places=12)
        # Isolated node must be native null, not NaN
        self.assertIsNone(sh_rows["N3"]["constraint"])
        self.assertIsNone(sh_rows["N3"]["effective_size"])
        self.assertIsNone(sh_rows["N3"]["efficiency"])

        # Clustering coefficient (zero_if_lt2=False gives null for isolated node N3)
        cl_tbl, cl_meta = _core.clustering_coefficient(src, dst, node_ids=nodes, zero_if_lt2=False)
        cl_df = pl.DataFrame(cl_tbl)
        _assert_no_nan_floats(cl_df)
        cl_rows = {r["node_id"]: r for r in cl_df.to_dicts()}
        self.assertAlmostEqual(cl_rows["N0"]["local_clustering"], 1.0, places=12)
        self.assertEqual(cl_rows["N0"]["triangles"], 1)
        self.assertIsNone(cl_rows["N3"]["local_clustering"])
        self.assertAlmostEqual(cl_meta["global_transitivity"], 1.0, places=12)
        self.assertAlmostEqual(cl_meta["average_clustering"], 1.0, places=12)
        self.assertAlmostEqual(cl_meta["average_clustering_deg_ge2"], 1.0, places=12)

        # k-core decomposition: K_4 (0..3) + pendant 4 attached to 0 + isolated 5
        kc_src = pl.Series([0, 0, 0, 1, 1, 2, 0], dtype=pl.Int64)
        kc_dst = pl.Series([1, 2, 3, 2, 3, 3, 4], dtype=pl.Int64)
        kc_nodes = pl.Series([0, 1, 2, 3, 4, 5], dtype=pl.Int64)
        kc_tbl, kc_meta = _core.k_core_decomposition(kc_src, kc_dst, node_ids=kc_nodes)
        kc_df = pl.DataFrame(kc_tbl)
        kc_map = dict(zip(kc_df["node_id"].to_list(), kc_df["core_number"].to_list(), strict=True))
        self.assertEqual(kc_meta["max_core"], 3)
        self.assertEqual(kc_map, {0: 3, 1: 3, 2: 3, 3: 3, 4: 1, 5: 0})

    def test_graph_weighted_variants_and_empty_inputs(self) -> None:
        # Weighted project_bipartite with explicit year_ids and temporal_by="row"
        w_bp = pl.DataFrame(
            _core.project_bipartite(
                pl.Series(["A0", "A1", "A2"]),
                pl.Series(["P0", "P0", "P0"]),
                mode="coauthorship",
                weights=pl.Series([2.0, 3.0, 4.0]),
                year_ids=pl.Series(["A0", "A1", "A2"]),
                years=pl.Series([2020, 2020, 2020], dtype=pl.Int16),
                temporal_by="row",
                upper_triangle=True,
            )
        )
        self.assertEqual(w_bp.columns, ["year", "source", "target", "weight"])
        w_map = {(r["source"], r["target"]): r["weight"] for r in w_bp.to_dicts()}
        self.assertAlmostEqual(w_map[("A0", "A1")], 6.0, places=12)

        # Personalized weighted PageRank & weighted structural holes
        p_tbl, p_meta = _core.sparse_pagerank(
            pl.Series(["A", "B"]),
            pl.Series(["B", "A"]),
            weights=pl.Series([2.0, 1.0]),
            node_ids=pl.Series(["A", "B", "C"]),
            personalization=pl.Series([0.7, 0.2, 0.1]),
            initialization=pl.Series([0.5, 0.3, 0.2]),
            dangling=pl.Series([1.0, 0.0, 0.0]),
            max_iter=300,
            tol=1e-12,
        )
        self.assertTrue(p_meta["converged"])
        self.assertAlmostEqual(float(pl.DataFrame(p_tbl)["score"].sum()), 1.0, places=10)

        wsh = pl.DataFrame(
            _core.structural_holes(
                pl.Series([0, 0, 1, 1], dtype=pl.Int64),
                pl.Series([1, 2, 2, 3], dtype=pl.Int64),
                weights=pl.Series([1.0, 3.0, 6.0, 12.0]),
            )
        )
        _assert_no_nan_floats(wsh)
        wsh_rows = {r["node_id"]: r for r in wsh.to_dicts()}
        self.assertAlmostEqual(wsh_rows[0]["effective_size"], 1.375, places=12)
        self.assertAlmostEqual(wsh_rows[0]["efficiency"], 0.6875, places=12)

        # Empty inputs across all remaining graph functions (String, Int64, and PyArrow Null)
        for es in (
            pl.Series([], dtype=pl.String),
            pl.Series([], dtype=pl.Int64),
            pa.array([], type=pa.null()),
        ):
            ef = pl.Series([], dtype=pl.Float64)
            self.assertEqual(pl.DataFrame(_core.extract_multiscale_backbone(es, es, ef)).height, 0)
            self.assertEqual(
                pl.DataFrame(_core.schubert_glanzel_normalization(es, es, ef)).height, 0
            )
            self.assertEqual(
                pl.DataFrame(_core.threshold_network(es, es, ef, threshold=0.0)).height, 0
            )
            pr_e, pr_m = _core.sparse_pagerank(es, es)
            self.assertEqual(pl.DataFrame(pr_e).height, 0)
            self.assertTrue(pr_m["converged"])
            ev_e, ev_m = _core.sparse_eigenvector_centrality(es, es)
            self.assertEqual(pl.DataFrame(ev_e).height, 0)
            self.assertTrue(ev_m["converged"])
            cc_e, cc_m = _core.connected_components(es, es)
            self.assertEqual(pl.DataFrame(cc_e).height, 0)
            self.assertEqual(cc_m["num_components"], 0)
            self.assertEqual(len(pl.from_arrow(_core.largest_connected_component(es, es))), 0)
            lv_e, lv_m = _core.louvain_communities(es, es)
            self.assertEqual(pl.DataFrame(lv_e).height, 0)
            self.assertEqual(lv_m["num_communities"], 0)
            self.assertEqual(pl.DataFrame(_core.structural_holes(es, es)).height, 0)
            cl_e, cl_m = _core.clustering_coefficient(es, es, zero_if_lt2=False)
            self.assertEqual(pl.DataFrame(cl_e).height, 0)
            self.assertIsNone(cl_m["average_clustering_deg_ge2"])
            kc_e, kc_m = _core.k_core_decomposition(es, es)
            self.assertEqual(pl.DataFrame(kc_e).height, 0)
            self.assertEqual(kc_m["max_core"], 0)


class TestMetricsBindings(unittest.TestCase):
    """Tests for all 35 metric bindings in ``scisci._core``."""

    def test_disruption_disruption_nok_and_multidimensional_impact(self) -> None:
        # Focal paper P0 cites refs R1, R2.
        # C1 cites P0 only -> ni
        # C2 cites P0 and R1 (1 shared ref) -> nj for l=1, excluded for l=2
        # C3 cites P0, R1, R2 (2 shared refs) -> nj for l=1 and l=2
        # C3 also cites C1 (internal citing edge for Bu 2021 depth/breadth!)
        # K1 cites R1 only (does not cite P0) -> nk
        citing = pl.Series(["P0", "P0", "C1", "C2", "C2", "C3", "C3", "C3", "C3", "K1"])
        cited = pl.Series(["R1", "R2", "P0", "P0", "R1", "P0", "R1", "R2", "C1", "R1"])
        p_ids = pl.Series(["R1", "R2", "P0", "C1", "C2", "C3", "K1", "P_UNCITED"])
        p_yrs = pl.Series([2010, 2010, 2015, 2016, 2017, 2022, 2016, 2015], dtype=pl.Int16)

        # Classic l=1 full window: ni=1 (C1), nj=2 (C2,C3), nk=1 (K1) -> CD = (1-2)/4 = -0.25
        df = pl.DataFrame(
            _core.disruption_index(
                citing,
                cited,
                paper_ids=p_ids,
                pub_years=p_yrs,
                focus_paper_ids=pl.Series(["P0", "P_UNCITED"]),
            )
        )
        _assert_no_nan_floats(df)
        rows = {r["paper_id"]: r for r in df.to_dicts()}
        self.assertEqual((rows["P0"]["ni"], rows["P0"]["nj"], rows["P0"]["nk"]), (1, 2, 1))
        self.assertAlmostEqual(rows["P0"]["disruption"], -0.25, places=12)
        self.assertAlmostEqual(rows["P0"]["di_nok"], -1.0 / 3.0, places=12)
        self.assertAlmostEqual(rows["P0"]["d_disrupt"], 0.25, places=12)
        self.assertAlmostEqual(rows["P0"]["d_consolidate"], 0.50, places=12)
        self.assertAlmostEqual(rows["P0"]["m_index"], -0.25 * 3.0, places=12)
        self.assertIsNone(rows["P_UNCITED"]["disruption"])

        # Bornmann l=2: C2 has 1 shared ref (< 2) -> excluded -> ni=1, nj=1, nk=1 -> DI_2 = 0.0
        df_l2 = pl.DataFrame(
            _core.disruption_index(
                citing,
                cited,
                focus_paper_ids=pl.Series(["P0"]),
                threshold_l=2,
            )
        )
        self.assertEqual((df_l2["ni"][0], df_l2["nj"][0], df_l2["nk"][0]), (1, 1, 1))
        self.assertAlmostEqual(df_l2["disruption"][0], 0.0, places=12)

        # Park 2023 CD_5 (cite_window=(0, 5)): C3 (2022, lag=7) excluded -> ni=1, nj=1, nk=1
        df_cd5 = pl.DataFrame(
            _core.disruption_index(
                citing,
                cited,
                paper_ids=p_ids,
                pub_years=p_yrs,
                focus_paper_ids=pl.Series(["P0"]),
                cite_window=(0, 5),
            )
        )
        self.assertEqual((df_cd5["ni"][0], df_cd5["nj"][0], df_cd5["nk"][0]), (1, 1, 1))

        # Standalone disruption_nok parity
        nok = pl.DataFrame(_core.disruption_nok(citing, cited, focus_paper_ids=pl.Series(["P0"])))
        self.assertAlmostEqual(nok["di_nok"][0], rows["P0"]["di_nok"], places=12)
        self.assertEqual((nok["ni"][0], nok["nj"][0]), (1, 2))

        # Bu et al. (2021) multidimensional impact on P0:
        # C(P0) = {C1, C2, C3} (CP=3); internal citing edge C3->C1 -> tr_citing=1, components=2 ({C1,C3},{C2})
        # tr_cited = 0 + 1 + 2 = 3 -> mean_shared_refs = 1.0
        mi = pl.DataFrame(
            _core.multidimensional_impact(citing, cited, focus_paper_ids=pl.Series(["P0"]))
        )
        _assert_no_nan_floats(mi)
        self.assertEqual(mi["citing_count"][0], 3)
        self.assertEqual(mi["tr_citing"][0], 1)
        self.assertAlmostEqual(mi["citation_depth"][0], 1.0 / 3.0, places=12)
        self.assertEqual(mi["citing_components"][0], 2)
        self.assertEqual(mi["tr_cited"][0], 3)
        self.assertAlmostEqual(mi["mean_shared_refs"][0], 1.0, places=12)
        self.assertAlmostEqual(mi["citation_dependence"][0], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(mi["citation_independence"][0], 1.0 / 3.0, places=12)

    def test_novelty_commonness_and_recombination(self) -> None:
        # Uzzi 2013 novelty_conventionality
        cp = pl.Series(["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4", "P5"])
        cy = pl.Series([2020] * 9, dtype=pl.Int16)
        cj = pl.Series(["J1", "J2", "J1", "J2", "J3", "J4", "J1", "J4", "J1"])
        ry = pl.Series([2018, 2018, 2018, 2018, 2018, 2018, 2018, 2018, 2018], dtype=pl.Int16)

        nov1 = pl.DataFrame(
            _core.novelty_conventionality(
                cp, cy, cj, ry, focus_paper_ids=pl.Series(["P1", "P4", "P5"]), n_samples=25, seed=7
            )
        )
        nov2 = pl.DataFrame(
            _core.novelty_conventionality(
                cp, cy, cj, ry, focus_paper_ids=pl.Series(["P1", "P4", "P5"]), n_samples=25, seed=7
            )
        )
        _assert_no_nan_floats(nov1)
        self.assertEqual(nov1.to_dicts(), nov2.to_dicts())
        self.assertEqual(nov1["paper_id"].to_list(), ["P1", "P4", "P5"])
        self.assertIsNone(nov1["atyp_10pct_z"][2])  # P5 has only 1 reference

        # Lee 2015 analytical_commonness
        comm = pl.DataFrame(_core.analytical_commonness(cp, cy, cj, baseline="paper_marginal"))
        _assert_no_nan_floats(comm)
        comm_rows = {r["paper_id"]: r for r in comm.to_dicts()}
        self.assertIsNotNone(comm_rows["P1"]["commonness_median"])
        self.assertAlmostEqual(
            comm_rows["P1"]["novelty_median"],
            -math.log(comm_rows["P1"]["commonness_median"]),
            places=12,
        )
        self.assertIsNone(comm_rows["P5"]["commonness_p10"])

        # Wang 2017 / Lin 2022 recombination_novelty across 2 years (2019 history -> 2020 new combo)
        r_cp = pl.Series(["P1", "P1", "P2", "P2", "P3", "P3"])
        r_cy = pl.Series([2019, 2019, 2019, 2019, 2020, 2020], dtype=pl.Int16)
        r_ci = pl.Series(["J1", "J2", "J2", "J3", "J1", "J3"])
        rec = pl.DataFrame(
            _core.recombination_novelty(r_cp, r_cy, r_ci, cos_window=3, min_prior_years=1)
        )
        _assert_no_nan_floats(rec)
        rec_rows = {r["paper_id"]: r for r in rec.to_dicts()}
        # 2019 is burn-in year -> None
        self.assertIsNone(rec_rows["P1"]["wang_novelty"])
        # 2020 P3 introduces new pair (J1, J3); in 2019 J1 co-occurred with {J2} and J3 with {J2}
        # so cosine(J1, J3) = 1.0 -> distance = 0.0, new_combination_share = 1.0
        self.assertEqual(rec_rows["P3"]["new_combination_count"], 1)
        self.assertAlmostEqual(rec_rows["P3"]["new_combination_share"], 1.0, places=12)

    def test_sleeping_beauty_longterm_impact_and_netnormcite(self) -> None:
        # Sleeping beauty: P1 published 2000, cited 0 in 2000..2004, 10 times in 2005 -> high B
        sb_df = pl.DataFrame(
            _core.sleeping_beauty(
                pl.Series(["P1", "P2", "P3"]),
                pl.Series([2000, 2000, None], dtype=pl.Int16),
                pl.Series(["P1"] * 10),
                pl.Series([2005] * 10, dtype=pl.Int16),
                null_if_uncited=True,
            )
        )
        _assert_no_nan_floats(sb_df)
        sb_rows = {r["paper_id"]: r for r in sb_df.to_dicts()}
        self.assertGreater(sb_rows["P1"]["beauty_coefficient"], 10.0)
        self.assertEqual(sb_rows["P1"]["awakening_time"], 4)
        self.assertEqual(sb_rows["P1"]["awakening_year"], 2004)
        self.assertIsNone(sb_rows["P2"]["beauty_coefficient"])
        self.assertIsNone(sb_rows["P3"]["beauty_coefficient"])

        # Long-term impact WSB fit on a realistic cumulative trajectory
        citing_yrs: list[int] = []
        annual_counts = [1, 3, 6, 8, 7, 5, 4, 3, 2, 2, 1, 1]
        for dt, cnt in enumerate(annual_counts):
            citing_yrs.extend([2000 + dt] * cnt)
        wsb_df = pl.DataFrame(
            _core.longterm_impact(
                pl.Series([100, 200], dtype=pl.Int64),
                pl.Series([2000, 2000], dtype=pl.Int16),
                pl.Series([100] * len(citing_yrs), dtype=pl.Int64),
                pl.Series(citing_yrs, dtype=pl.Int16),
                min_citations=5,
            )
        )
        _assert_no_nan_floats(wsb_df)
        wsb_rows = {r["paper_id"]: r for r in wsb_df.to_dicts()}
        self.assertTrue(wsb_rows[100]["converged"])
        self.assertIsNotNone(wsb_rows[100]["wsb_cinf"])
        self.assertGreater(wsb_rows[100]["wsb_cinf"], 30.0)
        self.assertFalse(wsb_rows[200]["converged"])
        self.assertIsNone(wsb_rows[200]["wsb_lambda"])

        # NetNormCite: P0 (2010) and Q (2010) co-cited by U1 (2011); Q also cited by U2 (2011)
        # In 2011 (t=1): c(P0)=1, N_1(P0)={Q}, c(Q)=2 -> C_norm^5(P0) = 1/2 = 0.5
        nnc = pl.DataFrame(
            _core.netnormcite_index(
                pl.Series(["U1", "U1", "U2"]),
                pl.Series(["P0", "Q", "Q"]),
                pl.Series(["P0", "Q", "U1", "U2", "P_NA"]),
                pl.Series([2010, 2010, 2011, 2011, None], dtype=pl.Int16),
                focus_paper_ids=pl.Series(["P0", "P_NA"]),
                horizon_years=5,
            )
        )
        _assert_no_nan_floats(nnc)
        nnc_rows = {r["paper_id"]: r for r in nnc.to_dicts()}
        self.assertAlmostEqual(nnc_rows["P0"]["cnorm"], 0.5, places=12)
        self.assertIsNone(nnc_rows["P_NA"]["year"])
        self.assertIsNone(nnc_rows["P_NA"]["cnorm"])

    def test_field_citation_geometry_and_rao_stirling_static_and_temporal(self) -> None:
        # 4 papers: P1 (F_A, 2020), P2 (F_B, 2020), P3 (F_A, 2021), P4 (F_B, 2021)
        # Citations: P3->P1, P3->P2, P4->P2
        pf_p = pl.Series(["P1", "P2", "P3", "P4"])
        pf_f = pl.Series(["F_A", "F_B", "F_A", "F_B"])
        citing = pl.Series(["P3", "P3", "P4"])
        cited = pl.Series(["P1", "P2", "P2"])
        p_ids = pl.Series(["P1", "P2", "P3", "P4"])
        p_yrs = pl.Series([2020, 2020, 2021, 2021], dtype=pl.Int16)

        # Static & temporal field_citation_share
        fcs = pl.DataFrame(
            _core.field_citation_share(pf_p, pf_f, citing, cited, direction="references")
        )
        self.assertEqual(fcs.columns, ["source_field_id", "target_field_id", "share"])
        fcs_map = {(r["source_field_id"], r["target_field_id"]): r["share"] for r in fcs.to_dicts()}
        self.assertAlmostEqual(fcs_map[("F_A", "F_A")], 0.5, places=12)
        self.assertAlmostEqual(fcs_map[("F_A", "F_B")], 0.5, places=12)
        self.assertAlmostEqual(fcs_map[("F_B", "F_B")], 1.0, places=12)

        fcs_t = pl.DataFrame(
            _core.field_citation_share(pf_p, pf_f, citing, cited, paper_ids=p_ids, pub_years=p_yrs)
        )
        self.assertEqual(fcs_t["year"].unique().to_list(), [2021])

        # Field citation strength (static & temporal)
        fcst = pl.DataFrame(_core.field_citation_strength(pf_p, pf_f, citing, cited, p_ids, p_yrs))
        self.assertEqual(fcst.columns, ["source_field_id", "target_field_id", "strength"])
        self.assertGreater(fcst.height, 0)

        fcst_t = pl.DataFrame(
            _core.field_citation_strength(pf_p, pf_f, citing, cited, p_ids, p_yrs, temporal=True)
        )
        self.assertEqual(fcst_t.columns, ["year", "source_field_id", "target_field_id", "strength"])

        # Field citation distance (static & temporal)
        fcd = pl.DataFrame(
            _core.field_citation_distance(pf_p, pf_f, citing, cited, metric="cosine")
        )
        self.assertEqual(fcd.height, 1)
        # F_A row = [1, 1], F_B row = [0, 1] -> cos = 1/sqrt(2) -> dist = 1 - 1/sqrt(2)
        self.assertAlmostEqual(fcd["distance"][0], 1.0 - 1.0 / math.sqrt(2.0), places=12)

        fcd_t = pl.DataFrame(
            _core.field_citation_distance(
                pf_p, pf_f, citing, cited, paper_ids=p_ids, pub_years=p_yrs
            )
        )
        self.assertEqual(fcd_t["year"].to_list(), [2021])

        # Rao-Stirling: static references (P3 cites F_A & F_B equally -> RS = D * 0.5 * 0.5)
        rs_ref = pl.DataFrame(
            _core.rao_stirling_interdisciplinarity(
                pf_p,
                pf_f,
                citing,
                cited,
                focus_paper_ids=pl.Series(["P3", "P4", "P1"]),
                direction="references",
            )
        )
        _assert_no_nan_floats(rs_ref)
        rs_map = dict(
            zip(rs_ref["paper_id"].to_list(), rs_ref["rao_stirling"].to_list(), strict=True)
        )
        expected_d = 1.0 - 1.0 / math.sqrt(2.0)
        self.assertAlmostEqual(rs_map["P3"], expected_d * 0.25, places=12)
        self.assertAlmostEqual(rs_map["P4"], 0.0, places=12)
        self.assertIsNone(rs_map["P1"])

        # Rao-Stirling: Gates 2019 direction="citations" (P2 cited by P3 [F_A] & P4 [F_B])
        rs_cite = pl.DataFrame(
            _core.rao_stirling_interdisciplinarity(
                pf_p,
                pf_f,
                citing,
                cited,
                focus_paper_ids=pl.Series(["P2"]),
                direction="citations",
                dist_i_field_ids=pl.Series(["F_A"]),
                dist_j_field_ids=pl.Series(["F_B"]),
                dist_values=pl.Series([0.8]),
            )
        )
        self.assertAlmostEqual(rs_cite["rao_stirling"][0], 0.8 * 0.25, places=12)

        # Temporal Rao-Stirling
        rs_temp = pl.DataFrame(
            _core.rao_stirling_interdisciplinarity(
                pf_p,
                pf_f,
                citing,
                cited,
                focus_paper_ids=pl.Series(["P3"]),
                paper_ids=p_ids,
                pub_years=p_yrs,
                temporal=True,
            )
        )
        self.assertAlmostEqual(rs_temp["rao_stirling"][0], expected_d * 0.25, places=12)

    def test_pivot_score_and_career_topics(self) -> None:
        # Hill 2025 pivot_score: A1 publishes P1(2019: J1), P2(2020: J1), P3(2021: J2)
        pa_a = pl.Series(["A1", "A1", "A1"])
        pa_p = pl.Series(["P1", "P2", "P3"])
        p_ids = pl.Series(["P1", "P2", "P3"])
        p_yrs = pl.Series([2019, 2020, 2021], dtype=pl.Int16)
        pi_p = pl.Series(["P1", "P2", "P3"])
        pi_i = pl.Series(["J1", "J1", "J2"])

        piv_cos = pl.DataFrame(
            _core.pivot_score(
                pa_a,
                pa_p,
                p_ids,
                p_yrs,
                pi_p,
                pi_i,
                metric="cosine",
                year_window=3,
                strict_prior_year=True,
            )
        )
        _assert_no_nan_floats(piv_cos)
        self.assertIsNone(piv_cos["pivot_score"][0])
        self.assertAlmostEqual(piv_cos["pivot_score"][1], 0.0, places=12)
        self.assertAlmostEqual(piv_cos["pivot_score"][2], 1.0, places=12)

        piv_jac = pl.DataFrame(
            _core.pivot_score(
                pa_a,
                pa_p,
                p_ids,
                p_yrs,
                pi_p,
                pi_i,
                metric="jaccard",
                use_idf=True,
                previous_k=2,
            )
        )
        self.assertAlmostEqual(piv_jac["pivot_score"][1], 0.0, places=12)
        self.assertAlmostEqual(piv_jac["pivot_score"][2], 1.0, places=12)
        self.assertIsNone(piv_jac["cosine_similarity"][1])

        # Zeng 2019 career_cociting_network_topics:
        # Author A1 has 2 topic clusters of 3 papers each connected via one bridge ref
        ct_pa_a = pl.Series(["A1"] * 6)
        ct_pa_p = pl.Series(["P0", "P1", "P2", "P3", "P4", "P5"])
        ct_citing = pl.Series(
            [
                "P0",
                "P1",
                "P2",  # Cluster 0 shares R0
                "P0",
                "P1",
                "P2",  # Cluster 0 shares R1
                "P3",
                "P4",
                "P5",  # Cluster 1 shares R2
                "P3",
                "P4",
                "P5",  # Cluster 1 shares R3
                "P2",
                "P3",  # Single weak bridge R_B
            ]
        )
        ct_cited = pl.Series(
            [
                "R0",
                "R0",
                "R0",
                "R1",
                "R1",
                "R1",
                "R2",
                "R2",
                "R2",
                "R3",
                "R3",
                "R3",
                "R_B",
                "R_B",
            ]
        )
        ct_pids = pl.Series(["P0", "P1", "P2", "P3", "P4", "P5"])
        ct_pyrs = pl.Series([2015, 2016, 2017, 2018, 2019, 2020], dtype=pl.Int16)

        p_tbl, a_tbl = _core.career_cociting_network_topics(
            ct_pa_a, ct_pa_p, ct_citing, ct_cited, ct_pids, ct_pyrs, seed=42, null_shuffles=20
        )
        p_df = pl.DataFrame(p_tbl)
        a_df = pl.DataFrame(a_tbl)
        _assert_no_nan_floats(p_df)
        _assert_no_nan_floats(a_df)
        self.assertEqual(p_df.height, 6)
        self.assertEqual(a_df["lcc_size"][0], 6)
        self.assertEqual(a_df["num_topics"][0], 2)
        self.assertEqual(a_df["switch_count"][0], 1)
        self.assertAlmostEqual(a_df["switch_probability"][0], 0.2, places=12)
        self.assertIsNotNone(a_df["null_switch_std"][0])

    def test_impact_indices_h_g_c_p_q(self) -> None:
        # A1: [10, 8, 5, 4, 3] -> h=4, g=5 (sum=30 >= 25), c=10, p=5
        # A2: [0, 0] -> h=0, g=0, c=0, p=0, q=None
        e_ids = pl.Series(["A1", "A1", "A1", "A1", "A1", "A2", "A2"])
        cites_i = pl.Series([10, 8, 5, 4, 3, 0, 0], dtype=pl.Int64)
        cites_f = pl.Series([10.5, 8.0, 5.0, 4.0, 3.0, 0.0, None], dtype=pl.Float64)

        h_df = pl.DataFrame(_core.compute_h_index(e_ids, cites_i))
        g_df = pl.DataFrame(_core.compute_g_index(e_ids, cites_i))
        c_df = pl.DataFrame(_core.compute_c_index(e_ids, cites_i))
        cf_df = pl.DataFrame(_core.compute_c_index(e_ids, cites_f))
        p_df = pl.DataFrame(_core.compute_p_index(e_ids, cites_i))
        q_df = pl.DataFrame(_core.compute_q_factor(e_ids, cites_i, baseline="zero"))
        q_fixed = pl.DataFrame(_core.compute_q_factor(e_ids, cites_f, baseline="fixed", mu_p=0.0))

        self.assertEqual(
            dict(zip(h_df["entity_id"], h_df["h_index"], strict=True)), {"A1": 4, "A2": 0}
        )
        self.assertEqual(
            dict(zip(g_df["entity_id"], g_df["g_index"], strict=True)), {"A1": 5, "A2": 0}
        )
        self.assertEqual(
            dict(zip(c_df["entity_id"], c_df["c_index"], strict=True)), {"A1": 10, "A2": 0}
        )
        self.assertAlmostEqual(
            dict(zip(cf_df["entity_id"], cf_df["c_index"], strict=True))["A1"], 10.5, places=12
        )
        self.assertEqual(
            dict(zip(p_df["entity_id"], p_df["p_index"], strict=True)), {"A1": 5, "A2": 0}
        )

        _assert_no_nan_floats(q_df)
        q_map = dict(zip(q_df["entity_id"], q_df["q_factor"], strict=True))
        expected_q = (10 * 8 * 5 * 4 * 3) ** (1.0 / 5.0)
        self.assertAlmostEqual(q_map["A1"], expected_q, places=10)
        self.assertIsNone(q_map["A2"])
        self.assertIsNone(dict(zip(q_fixed["entity_id"], q_fixed["q_factor"], strict=True))["A2"])

    def test_career_hotstreak_and_productivity_trajectory(self) -> None:
        # Author A1: clear elevated hot streak in middle of 20-paper career
        # Author A2: flat career (0 streaks)
        n = 20
        a_ids = ["A1"] * n + ["A2"] * n
        p_ids = [f"P1_{i}" for i in range(n)] + [f"P2_{i}" for i in range(n)]
        yrs = [2000 + i for i in range(n)] * 2
        cites = [1.0] * 6 + [500.0] * 8 + [1.0] * 6 + [5.0] * n

        auth_tbl, strk_tbl = _core.career_hotstreak(
            pl.Series(a_ids),
            pl.Series(p_ids),
            pl.Series(yrs, dtype=pl.Int16),
            pl.Series(cites),
            max_k=1,
            l1_lambda=0.5,
            hot_only=True,
        )
        auth_df = pl.DataFrame(auth_tbl)
        strk_df = pl.DataFrame(strk_tbl)
        _assert_no_nan_floats(auth_df)
        _assert_no_nan_floats(strk_df)
        a_map = {r["author_id"]: r for r in auth_df.to_dicts()}
        self.assertEqual(a_map["A1"]["streak_count"], 1)
        self.assertEqual(a_map["A2"]["streak_count"], 0)
        self.assertEqual(strk_df.height, 1)
        self.assertEqual(strk_df["author_id"][0], "A1")
        self.assertGreater(strk_df["gamma"][0], a_map["A1"]["baseline"])

        # Yearly productivity trajectory: exact piecewise linear V-peak at t=2005
        # y = 2*(x - 2000) for x<=2005, then 10 - (x - 2005) for x>2005
        ty = [2000 + i for i in range(11)]
        tc = [2.0 * i if i <= 5 else 10.0 - (i - 5) for i in range(11)]
        traj_df = pl.DataFrame(
            _core.yearly_productivity_trajectory(
                pl.Series(["A1"] * 11 + ["A_SHORT"] * 2),
                pl.Series([*ty, 2020, 2021], dtype=pl.Int16),
                pl.Series([*tc, 1.0, 2.0]),
            )
        )
        _assert_no_nan_floats(traj_df)
        t_rows = {r["author_id"]: r for r in traj_df.to_dicts()}
        self.assertAlmostEqual(t_rows["A1"]["t_break"], 2005.0, places=5)
        self.assertAlmostEqual(t_rows["A1"]["m1"], 2.0, places=5)
        self.assertAlmostEqual(t_rows["A1"]["m2"], -1.0, places=5)
        self.assertAlmostEqual(t_rows["A1"]["rss"], 0.0, places=8)
        self.assertIsNone(t_rows["A_SHORT"]["t_break"])

    def test_credit_share_and_diffusion_of_scientific_credit(self) -> None:
        # Focal paper P0 authored by {A1, A2}; prior paper P1 authored by {A1} alone.
        # C1 (2020) and C2 (2021) cite both P0 and P1.
        # Total raw credit: A1 gets 2/2 + 2/1 = 3.0, A2 gets 2/2 = 1.0 -> normalized (0.75, 0.25)
        citing = pl.Series(["C1", "C1", "C2", "C2"])
        cited = pl.Series(["P0", "P1", "P0", "P1"])
        pa_p = pl.Series(["P0", "P0", "P1", "C1", "C2"])
        pa_a = pl.Series(["A1", "A2", "A1", "A3", "A4"])
        p_ids = pl.Series(["P0", "P1", "C1", "C2"])
        p_yrs = pl.Series([2019, 2018, 2020, 2021], dtype=pl.Int16)

        cs = pl.DataFrame(
            _core.credit_share(citing, cited, pa_p, pa_a, pl.Series(["P0"]), normed=True)
        )
        _assert_no_nan_floats(cs)
        cs_map = dict(zip(cs["author_id"].to_list(), cs["credit_share"].to_list(), strict=True))
        self.assertAlmostEqual(cs_map["A1"], 0.75, places=12)
        self.assertAlmostEqual(cs_map["A2"], 0.25, places=12)

        cst = pl.DataFrame(
            _core.credit_share_temporal(
                citing, cited, pa_p, pa_a, p_ids, p_yrs, pl.Series(["P0"]), normed=True
            )
        )
        self.assertEqual(sorted(cst["year"].unique().to_list()), [2020, 2021])

        diff_tbl, diff_meta = _core.diffusion_of_scientific_credit(
            citing, cited, pa_p, pa_a, alpha=0.9, tol=1e-10
        )
        diff_df = pl.DataFrame(diff_tbl)
        self.assertTrue(diff_meta["converged"])
        d_map = dict(zip(diff_df["author_id"].to_list(), diff_df["credit"].to_list(), strict=True))
        self.assertAlmostEqual(sum(d_map.values()), 1.0, places=9)
        self.assertGreater(d_map["A1"], d_map["A2"])

    def test_fcr_acr_and_rcr(self) -> None:
        # 2-hop co-citation FCR: C1 cites P0 and Q1 (JCR=4.0), C2 cites P0, Q1, Q2 (JCR=8.0)
        # Unique FCR(P0) = (4+8)/2 = 6.0; Frequency FCR(P0) = (4+4+8)/3 = 16/3
        citing = pl.Series(["C1", "C1", "C2", "C2", "C2"])
        cited = pl.Series(["P0", "Q1", "P0", "Q1", "Q2"])
        jcr_p = pl.Series(["P0", "Q1", "Q2", "C1", "C2"])
        jcr_v = pl.Series([2.0, 4.0, 8.0, None, None], dtype=pl.Float64)

        fcr_u = pl.DataFrame(
            _core.field_citation_rate(
                citing, cited, jcr_p, jcr_v, focus_paper_ids=pl.Series(["P0"]), weighting="unique"
            )
        )
        _assert_no_nan_floats(fcr_u)
        self.assertAlmostEqual(fcr_u["fcr"][0], 6.0, places=12)
        self.assertEqual(fcr_u["cocited_count"][0], 2)

        fcr_f = pl.DataFrame(
            _core.field_citation_rate(
                citing,
                cited,
                jcr_p,
                jcr_v,
                focus_paper_ids=pl.Series(["P0"]),
                weighting="frequency",
            )
        )
        self.assertAlmostEqual(fcr_f["fcr"][0], 16.0 / 3.0, places=12)

        # ACR + RCR cohort calibration
        p_ids = pl.Series([f"W{i}" for i in range(10)])
        cites = pl.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=pl.UInt32)
        yrs = pl.Series([2015] * 10, dtype=pl.Int16)
        acr_df = pl.DataFrame(_core.article_citation_rate(p_ids, cites, yrs, eval_year=2025))
        self.assertAlmostEqual(acr_df["acr"][0], 1.0, places=12)

        fcr_vals = pl.Series([float(i + 1) for i in range(10)])
        rcr_df = pl.DataFrame(
            _core.relative_citation_ratio(
                p_ids,
                acr_df["acr"],
                fcr_vals,
                yrs,
                regression="ols",
                calibrate_median=True,
            )
        )
        _assert_no_nan_floats(rcr_df)
        self.assertAlmostEqual(rcr_df["rcr"].median(), 1.0, places=9)

    def test_chaperone_team_freshness_and_geo_dispersion(self) -> None:
        # Chaperone venue index (with unsorted pa_author_positions)
        # Venue V1:
        #   P1 (2018): pos1=A_jr, pos2=A_pi -> A_pi is NEW
        #   P2 (2019): pos1=A_x,  pos2=A_jr -> A_jr published in V1 in 2018 as non-senior -> CHAPERONED!
        #   P3 (2020): pos1=A_y,  pos2=A_pi -> A_pi was senior in 2018 -> ESTABLISHED!
        chap_df = pl.DataFrame(
            _core.chaperone_venue_index(
                pl.Series(["P1", "P2", "P3"]),
                pl.Series(["V1", "V1", "V1"]),
                pl.Series([2018, 2019, 2020], dtype=pl.Int16),
                pl.Series(["P1", "P1", "P2", "P2", "P3", "P3"]),
                # Deliberately reverse positions on P1 and P2 to verify pa_author_positions sorting!
                pl.Series(["A_pi", "A_jr", "A_jr", "A_x", "A_y", "A_pi"]),
                pa_author_positions=pl.Series([2, 1, 2, 1, 1, 2], dtype=pl.Int32),
                n_shuffles=20,
                seed=7,
                senior_role="last",
            )
        )
        _assert_no_nan_floats(chap_df)
        self.assertEqual(chap_df["venue_id"][0], "V1")
        self.assertEqual(chap_df["n_new"][0], 1)
        self.assertEqual(chap_df["n_chaperoned"][0], 1)
        self.assertEqual(chap_df["n_established"][0], 1)
        self.assertAlmostEqual(chap_df["observed_ratio"][0], 1.0, places=12)
        self.assertAlmostEqual(chap_df["chaperoned_share"][0], 0.5, places=12)

        # Team freshness (Zeng 2021)
        # P1 (2018): {A1, A2} -> fresh (freshness=1.0, newcomer_share=1.0, career_newcomer=1.0)
        # P2 (2019): {A1, A2, A3} -> 1 repeat pair (A1,A2) out of 3 -> freshness=2/3, newcomer_share=1/3
        # P3 (2020): {A1} -> solo -> freshness=None, career_newcomer=0.0
        tf_df = pl.DataFrame(
            _core.team_freshness(
                pl.Series(["P1", "P2", "P3"]),
                pl.Series([2018, 2019, 2020], dtype=pl.Int16),
                pl.Series(["P1", "P1", "P2", "P2", "P2", "P3"]),
                pl.Series(["A1", "A2", "A1", "A2", "A3", "A1"]),
            )
        )
        _assert_no_nan_floats(tf_df)
        tf_rows = {r["paper_id"]: r for r in tf_df.to_dicts()}
        self.assertAlmostEqual(tf_rows["P1"]["freshness"], 1.0, places=12)
        self.assertAlmostEqual(tf_rows["P2"]["freshness"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(tf_rows["P2"]["newcomer_share"], 1.0 / 3.0, places=12)
        self.assertEqual(tf_rows["P2"]["repeat_pair_count"], 1)
        self.assertIsNone(tf_rows["P3"]["freshness"])
        self.assertAlmostEqual(tf_rows["P3"]["career_newcomer_fraction"], 0.0, places=12)

        # Geo dispersion (Lin, Frey & Wu 2023): NYC (40.7128, -74.0060) & London (51.5074, -0.1278)
        geo_df = pl.DataFrame(
            _core.geo_dispersion(
                pl.Series(["P_REMOTE", "P_REMOTE", "P_LOCAL", "P_LOCAL", "P_SOLO"]),
                pl.Series([40.7128, 51.5074, 42.3601, 42.3601, None], dtype=pl.Float64),
                pl.Series([-74.0060, -0.1278, -71.0589, -71.0589, None], dtype=pl.Float64),
                remote_threshold_km=10.0,
            )
        )
        _assert_no_nan_floats(geo_df)
        g_rows = {r["paper_id"]: r for r in geo_df.to_dicts()}
        self.assertTrue(g_rows["P_REMOTE"]["is_remote"])
        self.assertGreater(g_rows["P_REMOTE"]["max_distance_km"], 5500.0)
        self.assertFalse(g_rows["P_LOCAL"]["is_remote"])
        self.assertAlmostEqual(g_rows["P_LOCAL"]["mean_distance_km"], 0.0, places=12)
        self.assertIsNone(g_rows["P_SOLO"]["is_remote"])
        self.assertIsNone(g_rows["P_SOLO"]["mean_distance_km"])

    def test_embedding_kernels_fixed_size_list_f32_and_list_f64(self) -> None:
        # 5 papers with 4D embeddings:
        # R0=[1,0,0,0], R1=[0,1,0,0], R2=[0,0,1,0], F=[0,0,0,1], C=[0,0,0,2], Z=null
        emb_pids = pl.Series(["R0", "R1", "R2", "F", "C", "Z"])
        vecs = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 2.0],
            None,
        ]
        emb_fsl_f32 = pl.Series("emb", vecs, dtype=pl.Array(pl.Float32, 4))
        emb_list_f64 = pl.Series("emb", vecs, dtype=pl.List(pl.Float64))
        emb_pa_list_f32 = pa.array(vecs, type=pa.list_(pa.float32()))

        # F cites R0, R1, R2, Z; C cites F
        citing = pl.Series(["F", "F", "F", "F", "C"])
        cited = pl.Series(["R0", "R1", "R2", "Z", "F"])

        for label, emb_col in [
            ("FixedSizeList<Float32>", emb_fsl_f32),
            ("LargeList<Float64>", emb_list_f64),
            ("List<Float32>", emb_pa_list_f32),
        ]:
            with self.subTest(embedding_type=label):
                # 1. embedding_novelty: R0, R1, R2 are mutually orthogonal -> all pairwise dist = 1.0
                en_df = pl.DataFrame(
                    _core.embedding_novelty(
                        citing, cited, emb_pids, emb_col, focus_paper_ids=pl.Series(["F", "C"])
                    )
                )
                _assert_no_nan_floats(en_df)
                en_rows = {r["paper_id"]: r for r in en_df.to_dicts()}
                self.assertEqual(en_rows["F"]["valid_ref_count"], 3)
                self.assertAlmostEqual(en_rows["F"]["mean"], 1.0, places=5)
                self.assertAlmostEqual(en_rows["F"]["max"], 1.0, places=5)
                self.assertAlmostEqual(en_rows["F"]["p95"], 1.0, places=5)
                self.assertAlmostEqual(en_rows["F"]["std"], 0.0, places=5)
                self.assertIsNone(en_rows["C"]["mean"])

                # mean_only=True shortcut -> mean=1.0, max=None
                en_fast = pl.DataFrame(
                    _core.embedding_novelty(
                        citing,
                        cited,
                        emb_pids,
                        emb_col,
                        focus_paper_ids=pl.Series(["F"]),
                        mean_only=True,
                    )
                )
                self.assertAlmostEqual(en_fast["mean"][0], 1.0, places=5)
                self.assertIsNone(en_fast["max"][0])

                # 2. semantic_reference_distance: F=[0,0,0,1] orthogonal to R0,R1,R2 -> dist=1.0
                srd_df = pl.DataFrame(
                    _core.semantic_reference_distance(
                        citing, cited, emb_pids, emb_col, focus_paper_ids=pl.Series(["F"])
                    )
                )
                _assert_no_nan_floats(srd_df)
                self.assertAlmostEqual(srd_df["ref_centroid_distance"][0], 1.0, places=5)
                self.assertAlmostEqual(srd_df["mean_ref_distance"][0], 1.0, places=5)

                # 3. semantic_disruption:
                # C=[0,0,0,1] identical to F (cite_centroid_distance=0), orthogonal to R centroid (1.0)
                # -> semantic_disruption = 1.0 - 0.0 = 1.0!
                sd_df = pl.DataFrame(
                    _core.semantic_disruption(
                        citing, cited, emb_pids, emb_col, focus_paper_ids=pl.Series(["F"])
                    )
                )
                _assert_no_nan_floats(sd_df)
                self.assertAlmostEqual(sd_df["cite_centroid_distance"][0], 0.0, places=5)
                self.assertAlmostEqual(sd_df["cite_ref_centroid_distance"][0], 1.0, places=5)
                self.assertAlmostEqual(sd_df["semantic_disruption"][0], 1.0, places=5)
                self.assertIsNone(sd_df["citing_semantic_dispersion"][0])  # only 1 citer

                # 4. semantic_career_pivot: A1 publishes R0(2019) -> R1(2020) -> R1-aligned / orthogonal
                scp_df = pl.DataFrame(
                    _core.semantic_career_pivot(
                        pl.Series(["A1", "A1", "A1"]),
                        pl.Series(["R0", "R1", "F"]),
                        pl.Series(["R0", "R1", "F"]),
                        pl.Series([2019, 2020, 2021], dtype=pl.Int16),
                        emb_pids,
                        emb_col,
                        year_window=5,
                    )
                )
                _assert_no_nan_floats(scp_df)
                self.assertIsNone(scp_df["pivot_distance"][0])
                self.assertAlmostEqual(scp_df["pivot_distance"][1], 1.0, places=5)
                self.assertAlmostEqual(scp_df["cosine_similarity"][1], 0.0, places=5)
                self.assertEqual(scp_df["prior_valid_count"][2], 2)

        # Verify FixedSizeList<Float64>, sliced arrays (non-zero Arrow offset), duplicate
        # emb_paper_ids fallback, zero-norm/NaN rows, max_refs, and windowed semantic_disruption
        emb_fsl_f64 = pl.Series("emb", vecs, dtype=pl.Array(pl.Float64, 4))
        for sliced_col in (
            emb_fsl_f32.slice(1, 5),
            emb_fsl_f64.slice(1, 5),
            emb_list_f64.slice(1, 5),
            emb_pa_list_f32.slice(1, 5),
        ):
            s_pids = emb_pids.slice(1, 5)  # ["R1", "R2", "F", "C", "Z"]
            s_df = pl.DataFrame(
                _core.embedding_novelty(
                    pl.Series(["F", "F"]),
                    pl.Series(["R1", "R2"]),
                    s_pids,
                    sliced_col,
                    focus_paper_ids=pl.Series(["F"]),
                )
            )
            self.assertEqual(s_df["valid_ref_count"][0], 2)
            self.assertAlmostEqual(s_df["mean"][0], 1.0, places=5)

        # Duplicate emb_paper_ids (last-wins) + zero-norm & NaN rows + max_refs + cite/ref windows
        dup_pids = pl.Series(["R0", "R0", "R1", "R2", "F", "C", "BAD_ZERO", "BAD_NAN"])
        dup_embs = pl.Series(
            [
                [0.0, 1.0, 0.0, 0.0],  # overwritten by next R0
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [float("nan"), 1.0, 0.0, 0.0],
            ],
            dtype=pl.Array(pl.Float32, 4),
        )
        en_cap = pl.DataFrame(
            _core.embedding_novelty(
                pl.Series(["F", "F", "F", "F", "F"]),
                pl.Series(["R0", "R1", "R2", "BAD_ZERO", "BAD_NAN"]),
                dup_pids,
                dup_embs,
                max_refs=2,
                seed=99,
                ddof=0,
            )
        )
        self.assertEqual(en_cap["valid_ref_count"][0], 3)
        self.assertAlmostEqual(en_cap["mean"][0], 1.0, places=5)
        self.assertAlmostEqual(en_cap["std"][0], 0.0, places=5)

        sd_win = pl.DataFrame(
            _core.semantic_disruption(
                pl.Series(["F", "F", "C"]),
                pl.Series(["R0", "R1", "F"]),
                dup_pids,
                dup_embs,
                focus_paper_ids=pl.Series(["F"]),
                paper_ids=pl.Series(["R0", "R1", "F", "C"]),
                pub_years=pl.Series([2000, 2014, 2015, 2025], dtype=pl.Int16),
                ref_window=(0, 5),
                cite_window=(0, 5),
            )
        )
        _assert_no_nan_floats(sd_win)
        self.assertEqual(sd_win["valid_ref_count"][0], 1)  # R0 (age 15) excluded
        self.assertEqual(sd_win["valid_cite_count"][0], 0)  # C (lag 10) excluded
        self.assertIsNone(sd_win["semantic_disruption"][0])

    def test_int64_ids_and_advanced_metric_options(self) -> None:
        # Disruption with Int64 IDs, zero_if_uncited=True, and nk_threshold=2
        # P10 cites {1, 2}; K20 cites {1, 2} (2 shared refs); P10 is uncited -> disruption=0.0!
        d_df = pl.DataFrame(
            _core.disruption_index(
                pl.Series([10, 10, 20, 20], dtype=pl.Int64),
                pl.Series([1, 2, 1, 2], dtype=pl.Int64),
                focus_paper_ids=pl.Series([10], dtype=pl.Int64),
                zero_if_uncited=True,
                nk_threshold=2,
            )
        )
        self.assertEqual(d_df["paper_id"].dtype, pl.Int64)
        self.assertEqual(d_df["nk"][0], 1)
        self.assertAlmostEqual(d_df["disruption"][0], 0.0, places=12)
        self.assertIsNone(d_df["di_nok"][0])

        # RCR with benchmark_mask, binned_median_ols, and quantile_median on Int64 IDs
        ids = pl.Series(list(range(1, 21)), dtype=pl.Int64)
        fcr = pl.Series([float(i) for i in range(1, 21)])
        acr = pl.Series([2.0 * i + 1.0 for i in range(1, 21)])
        yrs = pl.Series([2018] * 20, dtype=pl.Int16)
        mask = pl.Series([i % 2 == 0 for i in range(20)])
        for reg in ("binned_median_ols", "quantile_median"):
            rcr_df = pl.DataFrame(
                _core.relative_citation_ratio(
                    ids, acr, fcr, yrs, benchmark_mask=mask, regression=reg, num_bins=5
                )
            )
            _assert_no_nan_floats(rcr_df)
            self.assertEqual(rcr_df["paper_id"].dtype, pl.Int64)
            self.assertAlmostEqual(rcr_df["rcr"].filter(mask).median(), 1.0, places=6)

        # Diffusion of scientific credit with exclude_self_citations & custom team_sizes on Int64
        dc_tbl, dc_meta = _core.diffusion_of_scientific_credit(
            pl.Series([20, 30], dtype=pl.Int64),
            pl.Series([10, 10], dtype=pl.Int64),
            pl.Series([10, 20, 30], dtype=pl.Int64),
            pl.Series([100, 100, 200], dtype=pl.Int64),
            team_size_paper_ids=pl.Series([10, 20, 30], dtype=pl.Int64),
            team_sizes=pl.Series([2, 1, 1], dtype=pl.UInt32),
            exclude_self_citations=True,
        )
        dc_df = pl.DataFrame(dc_tbl)
        self.assertEqual(dc_df["author_id"].dtype, pl.Int64)
        self.assertTrue(dc_meta["converged"])

        # Pivot score with custom item_weights on Int64 IDs
        piv = pl.DataFrame(
            _core.pivot_score(
                pl.Series([100, 100], dtype=pl.Int64),
                pl.Series([1, 2], dtype=pl.Int64),
                pl.Series([1, 2], dtype=pl.Int64),
                pl.Series([2020, 2021], dtype=pl.Int16),
                pl.Series([1, 2], dtype=pl.Int64),
                pl.Series([50, 50], dtype=pl.Int64),
                weight_item_ids=pl.Series([50], dtype=pl.Int64),
                item_weights=pl.Series([2.5]),
            )
        )
        self.assertEqual(piv["author_id"].dtype, pl.Int64)
        self.assertEqual(piv["paper_id"].dtype, pl.Int64)
        self.assertAlmostEqual(piv["pivot_score"][1], 0.0, places=12)

        # Team freshness & geo dispersion & h-index on Int64 IDs
        tf_i = pl.DataFrame(
            _core.team_freshness(
                pl.Series([1, 2], dtype=pl.Int64),
                pl.Series([2020, 2021], dtype=pl.Int16),
                pl.Series([1, 1, 2, 2], dtype=pl.Int64),
                pl.Series([10, 20, 10, 20], dtype=pl.Int64),
            )
        )
        self.assertEqual(tf_i["paper_id"].dtype, pl.Int64)
        self.assertAlmostEqual(tf_i["freshness"][1], 0.0, places=12)

        geo_i = pl.DataFrame(
            _core.geo_dispersion(
                pl.Series([1, 1], dtype=pl.Int64),
                pl.Series([0.0, 0.0]),
                pl.Series([0.0, 1.0]),
                remote_mode="mean",
            )
        )
        self.assertEqual(geo_i["paper_id"].dtype, pl.Int64)
        self.assertTrue(geo_i["is_remote"][0])

        h_i = pl.DataFrame(
            _core.compute_h_index(
                pl.Series([10, 10, 20], dtype=pl.Int64),
                pl.Series([5, 3, 1], dtype=pl.Int64),
            )
        )
        self.assertEqual(h_i["entity_id"].dtype, pl.Int64)
        self.assertEqual(dict(zip(h_i["entity_id"], h_i["h_index"], strict=True)), {10: 2, 20: 1})

    def test_empty_inputs_across_metrics(self) -> None:
        es = pl.Series([], dtype=pl.String)
        ey = pl.Series([], dtype=pl.Int16)
        ef = pl.Series([], dtype=pl.Float64)
        eu = pl.Series([], dtype=pl.UInt32)
        eemb = pl.Series([], dtype=pl.Array(pl.Float32, 4))

        self.assertEqual(pl.DataFrame(_core.disruption_index(es, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.disruption_nok(es, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.multidimensional_impact(es, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.novelty_conventionality(es, ey, es, ey)).height, 0)
        self.assertEqual(pl.DataFrame(_core.analytical_commonness(es, ey, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.recombination_novelty(es, ey, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.sleeping_beauty(es, ey, es, ey)).height, 0)
        self.assertEqual(pl.DataFrame(_core.longterm_impact(es, ey, es, ey)).height, 0)
        self.assertEqual(pl.DataFrame(_core.netnormcite_index(es, es, es, ey)).height, 0)
        self.assertEqual(pl.DataFrame(_core.field_citation_share(es, es, es, es)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.field_citation_strength(es, es, es, es, es, ey)).height, 0
        )
        self.assertEqual(pl.DataFrame(_core.field_citation_distance(es, es, es, es)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.rao_stirling_interdisciplinarity(es, es, es, es)).height, 0
        )
        self.assertEqual(pl.DataFrame(_core.pivot_score(es, es, es, ey, es, es)).height, 0)
        ct_p, ct_a = _core.career_cociting_network_topics(es, es, es, es, es, ey)
        self.assertEqual((pl.DataFrame(ct_p).height, pl.DataFrame(ct_a).height), (0, 0))
        self.assertEqual(pl.DataFrame(_core.compute_h_index(es, eu)).height, 0)
        self.assertEqual(pl.DataFrame(_core.compute_g_index(es, eu)).height, 0)
        self.assertEqual(pl.DataFrame(_core.compute_c_index(es, eu)).height, 0)
        self.assertEqual(pl.DataFrame(_core.compute_p_index(es, eu)).height, 0)
        self.assertEqual(pl.DataFrame(_core.compute_q_factor(es, eu)).height, 0)
        hs_a, hs_s = _core.career_hotstreak(es, es, ey, ef)
        self.assertEqual((pl.DataFrame(hs_a).height, pl.DataFrame(hs_s).height), (0, 0))
        self.assertEqual(pl.DataFrame(_core.yearly_productivity_trajectory(es, ey, ef)).height, 0)
        self.assertEqual(pl.DataFrame(_core.credit_share(es, es, es, es, es)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.credit_share_temporal(es, es, es, es, es, ey, es)).height, 0
        )
        dc_tbl, dc_meta = _core.diffusion_of_scientific_credit(es, es, es, es)
        self.assertEqual(pl.DataFrame(dc_tbl).height, 0)
        self.assertTrue(dc_meta["converged"])
        self.assertEqual(pl.DataFrame(_core.field_citation_rate(es, es, es, ef)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.article_citation_rate(es, eu, ey, eval_year=2025)).height, 0
        )
        self.assertEqual(pl.DataFrame(_core.relative_citation_ratio(es, ef, ef, ey)).height, 0)
        self.assertEqual(pl.DataFrame(_core.chaperone_venue_index(es, es, ey, es, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.team_freshness(es, ey, es, es)).height, 0)
        self.assertEqual(pl.DataFrame(_core.geo_dispersion(es, ef, ef)).height, 0)
        self.assertEqual(pl.DataFrame(_core.embedding_novelty(es, es, es, eemb)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.semantic_reference_distance(es, es, es, eemb)).height, 0
        )
        self.assertEqual(pl.DataFrame(_core.semantic_disruption(es, es, es, eemb)).height, 0)
        self.assertEqual(
            pl.DataFrame(_core.semantic_career_pivot(es, es, es, ey, es, eemb)).height, 0
        )


if __name__ == "__main__":
    unittest.main()
