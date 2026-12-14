"""End-to-end tests for the file-centric tabular API (direct file inputs + ``output=``).

Every table is written to real ``.csv`` / ``.tsv`` / ``.parquet`` / ``.ipc`` / ``.ndjson``
files with non-canonical column names and passed straight into ``scisci.metrics`` and
``scisci.networks`` functions as paths (no ``Dataset`` wrapper). Each result is compared
against the same call on in-memory Polars frames. ``output=`` is checked by reading the
written files back.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import scisci
from scisci import metrics, networks
from scisci.schema import SchemaValidationError

FORMATS = ["csv", "tsv", "parquet", "ipc", "ndjson"]

# Non-canonical column names used throughout.
WORK = "work_id"
SRC = "src_work"
DST = "dst_work"
YEAR = "pub_yr"
AUTHOR = "researcher_id"
VENUE = "venue_code"
FIELD = "subfield_code"
CITES = "n_cites"
VEC = "vec_str"
INST = "inst_code"

REF_COLS: dict[str, str] = {"citing_col": SRC, "cited_col": DST}


# --------------------------------------------------------------------------------------
# Test data
# --------------------------------------------------------------------------------------


def _papers() -> pl.DataFrame:
    return pl.DataFrame(
        {
            WORK: [f"P{i}" for i in range(1, 9)],
            # P3 and P4 share 2012 so temporal co-citing (grouped by citing year) has a pair.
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
        ("P1", "A1"),
        ("P3", "A1"),
        ("P5", "A1"),
        ("P7", "A1"),
        ("P2", "A2"),
        ("P3", "A2"),
        ("P6", "A2"),
        ("P4", "A3"),
        ("P6", "A3"),
        ("P8", "A3"),
        ("P5", "A4"),
        ("P8", "A4"),
    ]
    return pl.DataFrame({WORK: [p for p, _ in rows], AUTHOR: [a for _, a in rows]})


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


def _events() -> pl.DataFrame:
    return pl.DataFrame(
        {
            AUTHOR: ["A1", "A1", "A1", "A2", "A2", "A2", "A3", "A3"],
            YEAR: [2010, 2012, 2015, 2011, 2013, 2016, 2010, 2014],
            INST: ["MIT", "Stanford", "MIT", "Stanford", "Oxford", "MIT", "Oxford", "MIT"],
        }
    )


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


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _is_nested(dtype: pl.DataType) -> bool:
    return isinstance(dtype, (pl.List, pl.Array, pl.Struct))


def _write(df: pl.DataFrame, path: Path) -> Path:
    """Write ``df`` in the format implied by ``path``'s suffix (CSV/TSV embed lists as text)."""
    fmt = path.suffix.lstrip(".")
    if fmt in ("csv", "tsv"):
        df = df.with_columns(
            pl.col(c).map_elements(json.dumps, return_dtype=pl.String)
            if False
            else pl.col(c)
            .list.eval(pl.element().cast(pl.String))
            .list.join(", ")
            .map_elements(lambda s: f"[{s}]", return_dtype=pl.String)
            for c, dt in df.schema.items()
            if _is_nested(dt)
        )
        df.write_csv(path, separator="\t" if fmt == "tsv" else ",")
    elif fmt == "parquet":
        df.write_parquet(path)
    elif fmt == "ipc":
        df.write_ipc(path)
    elif fmt == "ndjson":
        df.write_ndjson(path)
    else:  # pragma: no cover - guarded by FORMATS
        raise ValueError(fmt)
    return path


def _read_back(path: Path) -> pl.DataFrame:
    fmt = path.suffix.lstrip(".")
    if fmt == "csv":
        return pl.read_csv(path)
    if fmt == "tsv":
        return pl.read_csv(path, separator="\t")
    if fmt == "parquet":
        return pl.read_parquet(path)
    if fmt == "ipc":
        return pl.read_ipc(path)
    if fmt == "ndjson":
        return pl.read_ndjson(path)
    raise ValueError(fmt)  # pragma: no cover


def _flat_cols(df: pl.DataFrame) -> list[str]:
    return [c for c, dt in df.schema.items() if not _is_nested(dt)]


def _assert_same(actual: Any, expected: Any) -> None:
    """Order-insensitive frame equality, tolerant to file-roundtrip integer widths."""
    if isinstance(actual, pl.LazyFrame):
        actual = actual.collect()
    if isinstance(expected, pl.LazyFrame):
        expected = expected.collect()
    assert isinstance(actual, pl.DataFrame)
    assert isinstance(expected, pl.DataFrame)
    assert actual.columns == expected.columns
    keys = _flat_cols(expected)
    if keys:
        actual = actual.sort(keys, nulls_last=True)
        expected = expected.sort(keys, nulls_last=True)
    assert_frame_equal(actual, expected, check_dtypes=False, check_exact=False, rel_tol=1e-9)


def _assert_written(path: Path, returned: pl.DataFrame) -> None:
    """Read ``path`` back and compare against the in-memory ``returned`` frame."""
    assert path.exists(), path
    back = _read_back(path)
    assert back.columns == returned.columns
    assert back.height == returned.height
    fmt = path.suffix.lstrip(".")
    if fmt in ("parquet", "ipc"):
        assert back.schema == returned.schema
        assert_frame_equal(back, returned)
        return
    cols = _flat_cols(returned)
    if fmt == "ndjson":
        cols = list(returned.columns)
    assert_frame_equal(
        back.select(cols),
        returned.select(cols),
        check_dtypes=False,
        check_exact=False,
        rel_tol=1e-9,
    )
    if fmt in ("csv", "tsv"):
        for c, dt in returned.schema.items():
            if _is_nested(dt):
                assert back.schema[c] == pl.String


class Files:
    """Every test table written in one format with custom column names."""

    def __init__(self, root: Path, fmt: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt
        self.papers = _write(_papers(), root / f"papers.{fmt}")
        self.refs = _write(_refs(), root / f"refs.{fmt}")
        self.pa = _write(_paper_authors(), root / f"paper_authors.{fmt}")
        self.fields = _write(_paper_fields(), root / f"fields.{fmt}")
        self.embs = _write(_embeddings(), root / f"embeddings.{fmt}")
        hs_pa, hs_papers = _hotstreak_tables()
        self.hs_pa = _write(hs_pa, root / f"hs_pa.{fmt}")
        self.hs_papers = _write(hs_papers, root / f"hs_papers.{fmt}")
        self.events = _write(_events(), root / f"events.{fmt}")
        self.edges = _write(_weighted_edges(), root / f"edges.{fmt}")


@pytest.fixture(params=FORMATS)
def files(request: pytest.FixtureRequest, tmp_path: Path) -> Files:
    return Files(tmp_path / request.param, request.param)


def _both(
    fn: Callable[..., Any], file_args: tuple[Any, ...], mem_args: tuple[Any, ...], **kw: Any
) -> tuple[Any, Any]:
    return fn(*file_args, **kw), fn(*mem_args, **kw)


# --------------------------------------------------------------------------------------
# Direct file inputs with custom column names, every metric module
# --------------------------------------------------------------------------------------


def test_publication_disruption_from_files(files: Files) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    got, exp = _both(
        metrics.disruption_index, (files.refs, files.papers), (_refs(), _papers()), **kw
    )
    assert isinstance(got, pl.DataFrame)
    assert got.height > 0
    _assert_same(got, exp)
    # Path objects and plain strings behave the same.
    _assert_same(metrics.disruption_index(str(files.refs), str(files.papers), **kw), exp)


def test_novelty_conventionality_from_files(files: Files) -> None:
    kw: dict[str, Any] = {
        **REF_COLS,
        "paper_col": WORK,
        "year_col": YEAR,
        "source_col": VENUE,
        "n_samples": 5,
        "seed": 3,
    }
    got, exp = _both(
        metrics.novelty_conventionality,
        (files.refs, files.papers, files.papers),
        (_refs(), _papers(), _papers()),
        **kw,
    )
    assert got.height > 0
    _assert_same(got, exp)


def test_embedding_novelty_from_files_including_text_vectors(files: Files) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "embedding_col": VEC}
    got, exp = _both(
        metrics.embedding_novelty, (files.refs, files.embs), (_refs(), _embeddings()), **kw
    )
    assert got.height > 0
    _assert_same(got, exp)
    if files.fmt in ("csv", "tsv"):
        # The embedding column really is text on disk.
        assert (
            pl.read_csv(files.embs, separator="\t" if files.fmt == "tsv" else ",").schema[VEC]
            == pl.String
        )


def test_credit_share_from_files(files: Files) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "author_col": AUTHOR}
    got = metrics.credit_share(files.refs, files.pa, ["P3", "P4"], **kw)
    exp = metrics.credit_share(_refs(), _paper_authors(), ["P3", "P4"], **kw)
    assert got.height > 0
    _assert_same(got, exp)


def test_field_diversity_from_files(files: Files) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "field_col": FIELD}
    got, exp = _both(
        metrics.field_diversity, (files.refs, files.fields), (_refs(), _paper_fields()), **kw
    )
    assert isinstance(got, pl.DataFrame)
    assert got.height > 0
    _assert_same(got, exp)


def test_reference_age_from_files(files: Files) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    got, exp = _both(
        metrics.reference_age_stats, (files.refs, files.papers), (_refs(), _papers()), **kw
    )
    assert isinstance(got, pl.DataFrame)
    assert got.height > 0
    _assert_same(got, exp)


def test_author_h_index_from_files(files: Files) -> None:
    kw: dict[str, Any] = {"author_col": AUTHOR, "paper_col": WORK, "citation_col": CITES}
    got, exp = _both(metrics.h_index, (files.pa, files.papers), (_paper_authors(), _papers()), **kw)
    assert dict(zip(got[AUTHOR], got["h_index"], strict=True)) == dict(
        zip(exp[AUTHOR], exp["h_index"], strict=True)
    )
    assert got.height == 4


def test_hit_papers_from_files(files: Files) -> None:
    kw: dict[str, Any] = {
        "citation_col": CITES,
        "paper_col": WORK,
        "year_col": YEAR,
        "percentiles": (0.25,),
        "paper_fields": files.fields,
        "field_col": FIELD,
    }
    got = metrics.hit_papers(files.papers, **kw)
    exp = metrics.hit_papers(_papers(), **{**kw, "paper_fields": _paper_fields()})
    assert got.height > 0
    _assert_same(got, exp)


def test_team_freshness_from_files(files: Files) -> None:
    kw: dict[str, Any] = {"paper_col": WORK, "author_col": AUTHOR, "year_col": YEAR}
    got, exp = _both(
        metrics.team_freshness, (files.pa, files.papers), (_paper_authors(), _papers()), **kw
    )
    assert got.height > 0
    _assert_same(got, exp)


def test_journal_h_index_from_files(files: Files) -> None:
    kw: dict[str, Any] = {"source_col": VENUE, "paper_col": WORK, "citation_col": CITES}
    got, exp = _both(metrics.journal_h_index, (files.papers,), (_papers(),), **kw)
    assert sorted(got[VENUE].to_list()) == ["J1", "J2", "J3"]
    _assert_same(got, exp)


def test_network_builders_from_files(files: Files) -> None:
    cit_kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    got = networks.citation_network(files.refs, papers=files.papers, **cit_kw)
    exp = networks.citation_network(_refs(), papers=_papers(), **cit_kw)
    assert got.columns == [YEAR, SRC, DST]
    _assert_same(got, exp)

    co_kw: dict[str, Any] = {"author_col": AUTHOR, "paper_col": WORK}
    _assert_same(
        networks.coauthorship_network(files.pa, **co_kw),
        networks.coauthorship_network(_paper_authors(), **co_kw),
    )
    _assert_same(
        networks.coauthorship_network(files.pa, papers=files.papers, year_col=YEAR, **co_kw),
        networks.coauthorship_network(_paper_authors(), papers=_papers(), year_col=YEAR, **co_kw),
    )

    for builder in (networks.cocitation_network, networks.cociting_network):
        got_b = builder(files.refs, papers=files.papers, **cit_kw)
        exp_b = builder(_refs(), papers=_papers(), **cit_kw)
        assert got_b.height > 0
        _assert_same(got_b, exp_b)

    pb_kw: dict[str, Any] = {
        "row_col": AUTHOR,
        "col_col": WORK,
        "mode": "rows",
        "year_id_col": WORK,
        "year_col": YEAR,
    }
    _assert_same(
        networks.project_bipartite(files.pa, years=files.papers, **pb_kw),
        networks.project_bipartite(_paper_authors(), years=_papers(), **pb_kw),
    )

    tr_kw: dict[str, Any] = {
        "entity_col": AUTHOR,
        "time_col": YEAR,
        "state_col": INST,
        "aggregate": True,
    }
    tr = networks.trajectory_network(files.events, **tr_kw)
    assert isinstance(tr, pl.DataFrame)
    _assert_same(tr, networks.trajectory_network(_events(), **tr_kw))


def test_network_analysis_from_files(files: Files, tmp_path: Path) -> None:
    edge_kw: dict[str, Any] = {"source_col": "from_node", "target_col": "to_node"}
    w_kw: dict[str, Any] = {**edge_kw, "weight_col": "w"}
    mem = _weighted_edges()

    for fn, kw in (
        (networks.extract_multiscale_backbone, {**w_kw, "alpha": 0.9}),
        (networks.schubert_glanzel_normalization, w_kw),
        (networks.threshold_network, {**w_kw, "threshold": 1.5}),
        (networks.sparse_pagerank, w_kw),
        (networks.sparse_eigenvector_centrality, w_kw),
        (networks.connected_components, w_kw),
        (networks.largest_connected_component, w_kw),
        (networks.louvain_communities, {**w_kw, "seed": 1}),
        (networks.structural_holes, w_kw),
        (networks.clustering_coefficient, edge_kw),
        (networks.k_core_decomposition, edge_kw),
    ):
        got = fn(files.edges, **kw)
        exp = fn(mem, **kw)
        assert isinstance(got, pl.DataFrame), fn.__name__
        _assert_same(got, exp)

    # ``nodes`` and node-aligned vectors given as files.
    nodes_path = _write(
        pl.DataFrame({"node_id": ["A", "B", "C", "D", "E", "F", "G", "H", "Z"]}),
        tmp_path / f"nodes.{files.fmt}",
    )
    pers_path = _write(
        pl.DataFrame({"node_id": ["A", "D"], "boost": [1.0, 3.0]}),
        tmp_path / f"personalization.{files.fmt}",
    )
    pr_file = networks.sparse_pagerank(
        files.edges, nodes=nodes_path, personalization=pers_path, **w_kw
    )
    pr_mem = networks.sparse_pagerank(
        mem,
        nodes=["A", "B", "C", "D", "E", "F", "G", "H", "Z"],
        personalization={"A": 1.0, "D": 3.0},
        **w_kw,
    )
    assert pr_file.height == 9
    assert "Z" in pr_file["node_id"].to_list()
    _assert_same(pr_file, pr_mem)

    cc_file = networks.connected_components(files.edges, nodes=str(nodes_path), **w_kw)
    assert cc_file.height == 9
    _assert_same(
        cc_file,
        networks.connected_components(
            mem, nodes=pl.Series(["A", "B", "C", "D", "E", "F", "G", "H", "Z"]), **w_kw
        ),
    )


def test_pyarrow_table_inputs() -> None:
    pa = pytest.importorskip("pyarrow")
    edges = _weighted_edges()
    table = pa.table(edges.to_dict(as_series=False))
    kw: dict[str, Any] = {"source_col": "from_node", "target_col": "to_node", "weight_col": "w"}
    _assert_same(networks.sparse_pagerank(table, **kw), networks.sparse_pagerank(edges, **kw))
    co_kw: dict[str, Any] = {"author_col": AUTHOR, "paper_col": WORK}
    pa_table = pa.table(_paper_authors().to_dict(as_series=False))
    _assert_same(
        networks.coauthorship_network(pa_table, **co_kw),
        networks.coauthorship_network(_paper_authors(), **co_kw),
    )


def test_glob_inputs(tmp_path: Path) -> None:
    refs = _refs()
    _write(refs.head(8), tmp_path / "refs_part1.parquet")
    _write(refs.tail(refs.height - 8), tmp_path / "refs_part2.parquet")
    _write(_papers(), tmp_path / "papers.parquet")
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    _assert_same(
        metrics.disruption_index(
            str(tmp_path / "refs_part*.parquet"), tmp_path / "papers.parquet", **kw
        ),
        metrics.disruption_index(refs, _papers(), **kw),
    )
    _assert_same(
        networks.citation_network(str(tmp_path / "refs_part*.parquet"), **REF_COLS),
        networks.citation_network(refs, **REF_COLS),
    )


# --------------------------------------------------------------------------------------
# focus IDs: file path vs list of string IDs
# --------------------------------------------------------------------------------------


def test_focus_ids_file_vs_list(files: Files, tmp_path: Path) -> None:
    focal = _write(pl.DataFrame({WORK: ["P5", "P6"]}), tmp_path / f"focal.{files.fmt}")
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}

    by_list = metrics.disruption_index(files.refs, files.papers, focus_paper_ids=["P5", "P6"], **kw)
    by_file = metrics.disruption_index(files.refs, files.papers, focus_paper_ids=str(focal), **kw)
    by_path = metrics.disruption_index(files.refs, files.papers, focus_paper_ids=focal, **kw)
    # Multi-character IDs must not be split into characters ("P", "5", ...).
    assert sorted(by_list[WORK].to_list()) == ["P5", "P6"]
    _assert_same(by_file, by_list)
    _assert_same(by_path, by_list)

    single = metrics.disruption_index(files.refs, files.papers, focus_paper_ids=["P5"], **kw)
    assert single[WORK].to_list() == ["P5"]

    net_list = networks.citation_network(files.refs, focus_paper_ids=["P5", "P6"], **REF_COLS)
    net_file = networks.citation_network(files.refs, focus_paper_ids=str(focal), **REF_COLS)
    assert net_list.height > 0
    _assert_same(net_file, net_list)

    cs_kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "author_col": AUTHOR}
    _assert_same(
        metrics.credit_share(files.refs, files.pa, str(focal), **cs_kw),
        metrics.credit_share(files.refs, files.pa, ["P5", "P6"], **cs_kw),
    )


def test_bare_string_id_is_not_treated_as_character_sequence(tmp_path: Path) -> None:
    """A path that does not exist must raise instead of being iterated character by character."""
    with pytest.raises((FileNotFoundError, OSError, TypeError, ValueError)):
        networks.citation_network(_refs(), focus_paper_ids=str(tmp_path / "P5.csv"), **REF_COLS)


# --------------------------------------------------------------------------------------
# output= writing
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_rust_backed_metric(fmt: str, tmp_path: Path) -> None:
    out = tmp_path / "sub" / f"disruption.{fmt}"
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    res = metrics.disruption_index(_refs(), _papers(), output=out, **kw)
    _assert_written(out, res)


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_pure_polars_metrics(fmt: str, tmp_path: Path) -> None:
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK, "year_col": YEAR}
    out = tmp_path / f"refage.{fmt}"
    res = metrics.reference_age_stats(_refs(), _papers(), output=str(out), **kw)
    assert isinstance(res, pl.DataFrame)
    _assert_written(out, res)

    # LazyFrame inputs still return a LazyFrame but the file is written eagerly.
    out_lazy = tmp_path / f"fdiv.{fmt}"
    res_lazy = metrics.field_diversity(
        _refs().lazy(),
        _paper_fields().lazy(),
        **REF_COLS,
        paper_col=WORK,
        field_col=FIELD,
        output=out_lazy,
    )
    assert isinstance(res_lazy, pl.LazyFrame)
    _assert_written(out_lazy, res_lazy.collect())


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_return_meta_tuple(fmt: str, tmp_path: Path) -> None:
    kw: dict[str, Any] = {"source_col": "from_node", "target_col": "to_node", "weight_col": "w"}
    out = tmp_path / f"pagerank.{fmt}"
    res, meta = networks.sparse_pagerank(_weighted_edges(), return_meta=True, output=out, **kw)
    assert meta["converged"]
    _assert_written(out, res)

    out_lv = tmp_path / f"louvain.{fmt}"
    lv, lv_meta = networks.louvain_communities(
        _weighted_edges(), seed=1, return_meta=True, output=out_lv, **kw
    )
    assert lv_meta["num_communities"] >= 2
    _assert_written(out_lv, lv)

    out_cl = tmp_path / f"clustering.{fmt}"
    cl, _ = networks.clustering_coefficient(
        _weighted_edges(),
        source_col="from_node",
        target_col="to_node",
        return_meta=True,
        output=out_cl,
    )
    _assert_written(out_cl, cl)


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_hotstreak_and_career_topics(fmt: str, tmp_path: Path) -> None:
    hs_pa, hs_papers = _hotstreak_tables()
    out = tmp_path / f"hotstreak.{fmt}"
    hs = metrics.career_hotstreak(
        hs_pa,
        hs_papers,
        max_k=1,
        l1_lambda=0.5,
        hot_only=True,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        citation_col=CITES,
        output=out,
    )
    assert isinstance(hs, metrics.HotStreakResult)
    written = _read_back(out)
    candidates = [f for f in hs if isinstance(f, pl.DataFrame) and f.columns == written.columns]
    assert candidates, written.columns
    _assert_written(out, candidates[0])

    out_t = tmp_path / f"topics.{fmt}"
    topics = metrics.career_cociting_network_topics(
        _paper_authors(),
        _refs(),
        _papers(),
        seed=1,
        author_col=AUTHOR,
        paper_col=WORK,
        **REF_COLS,
        year_col=YEAR,
        output=out_t,
    )
    assert isinstance(topics, metrics.CareerTopicsResult)
    written_t = _read_back(out_t)
    cands_t = [f for f in topics if isinstance(f, pl.DataFrame) and f.columns == written_t.columns]
    assert cands_t, written_t.columns
    _assert_written(out_t, cands_t[0])


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_network_builders(fmt: str, tmp_path: Path) -> None:
    out = tmp_path / f"cit.{fmt}"
    res = networks.citation_network(
        _refs(), papers=_papers(), **REF_COLS, paper_col=WORK, year_col=YEAR, output=out
    )
    _assert_written(out, res)

    out_co = tmp_path / f"cocit.{fmt}"
    res_co = networks.cocitation_network(
        _refs(), papers=_papers(), **REF_COLS, paper_col=WORK, year_col=YEAR, output=out_co
    )
    _assert_written(out_co, res_co)

    out_ca = tmp_path / f"coauth.{fmt}"
    res_ca = networks.coauthorship_network(
        _paper_authors(), author_col=AUTHOR, paper_col=WORK, output=out_ca
    )
    _assert_written(out_ca, res_ca)

    out_tr = tmp_path / f"traj.{fmt}"
    res_tr = networks.trajectory_network(
        _events().lazy(), entity_col=AUTHOR, time_col=YEAR, state_col=INST, output=out_tr
    )
    assert isinstance(res_tr, pl.LazyFrame)
    _assert_written(out_tr, res_tr.collect())

    out_lcc = tmp_path / f"lcc.{fmt}"
    lcc = networks.largest_connected_component(
        _weighted_edges(),
        source_col="from_node",
        target_col="to_node",
        weight_col="w",
        return_edges=True,
        output=out_lcc,
    )
    _assert_written(out_lcc, lcc)


def test_output_empty_result_still_written(tmp_path: Path) -> None:
    out = tmp_path / "empty.parquet"
    res = networks.threshold_network(
        _weighted_edges(),
        source_col="from_node",
        target_col="to_node",
        weight_col="w",
        threshold=1e9,
        output=out,
    )
    assert res.height == 0
    _assert_written(out, res)


def test_file_in_file_out_pipeline(tmp_path: Path) -> None:
    """Chain functions purely through files: build -> analyze -> read back."""
    pa_path = _write(_paper_authors(), tmp_path / "pa.tsv")
    edges_path = tmp_path / "coauthor_edges.parquet"
    networks.coauthorship_network(pa_path, author_col=AUTHOR, paper_col=WORK, output=edges_path)
    ranks_path = tmp_path / "ranks.csv"
    ranks = networks.sparse_pagerank(edges_path, output=ranks_path)
    _assert_written(ranks_path, ranks)
    assert sorted(ranks["node_id"].to_list()) == ["A1", "A2", "A3", "A4"]
    assert abs(sum(ranks["score"].to_list()) - 1.0) < 1e-9


def test_disruption_without_year_column(tmp_path: Path) -> None:
    """A year column is only required when a citation or reference window is used."""
    refs = _write(
        pl.DataFrame({SRC: ["P2", "P3"], DST: ["P1", "P1"]}),
        tmp_path / "refs.parquet",
    )
    papers = _write(
        pl.DataFrame({WORK: ["P1", "P2", "P3"]}),
        tmp_path / "papers.parquet",
    )
    kw: dict[str, Any] = {**REF_COLS, "paper_col": WORK}

    for fn in (
        metrics.disruption_index,
        metrics.disruption_nok,
        metrics.multidimensional_impact,
    ):
        res = fn(refs, papers, **kw)
        assert set(res[WORK].to_list()) == {"P1", "P2", "P3"}

    with pytest.raises(SchemaValidationError):
        metrics.disruption_index(refs, papers, cite_window=(0, 2), **kw)


# --------------------------------------------------------------------------------------
# v0.1.1 ergonomic API: top-level exports, pandas round-trip, multi-table ColSpec
# --------------------------------------------------------------------------------------


def test_top_level_exports_all_73_functions() -> None:
    assert scisci.__version__ == "0.1.1"
    metric_fns = [
        name
        for name in metrics.__all__
        if callable(getattr(metrics, name)) and not isinstance(getattr(metrics, name), type)
    ]
    network_fns = [
        name
        for name in networks.__all__
        if callable(getattr(networks, name)) and not isinstance(getattr(networks, name), type)
    ]
    assert len(metric_fns) == 56
    assert len(network_fns) == 17
    for name in metric_fns:
        assert getattr(scisci, name) is getattr(metrics, name)
        assert name in scisci.__all__
    for name in network_fns:
        assert getattr(scisci, name) is getattr(networks, name)
        assert name in scisci.__all__

    # Smoke-call top-level aliases directly.
    assert (
        scisci.h_index(
            _paper_authors(), _papers(), author_col=AUTHOR, paper_col=WORK, citation_col=CITES
        ).height
        == 4
    )
    assert (
        scisci.disruption_index(
            _refs(), _papers(), **REF_COLS, paper_col=WORK, year_col=YEAR
        ).height
        > 0
    )
    assert (
        scisci.coauthorship_network(_paper_authors(), author_col=AUTHOR, paper_col=WORK).height > 0
    )
    assert (
        scisci.sparse_pagerank(
            _weighted_edges(), source_col="from_node", target_col="to_node", weight_col="w"
        ).height
        > 0
    )


def test_pandas_round_trip_and_output(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")

    papers_pd = _papers().to_pandas()
    refs_pd = _refs().to_pandas()
    pa_pd = _paper_authors().to_pandas()
    fields_pd = _paper_fields().to_pandas()
    edges_pd = _weighted_edges().to_pandas()
    events_pd = _events().to_pandas()

    # Rust-backed metric + simultaneous output= writing.
    dis_out = tmp_path / "disruption_pd.parquet"
    dis_pd = scisci.disruption_index(
        refs_pd, papers_pd, **REF_COLS, paper_col=WORK, year_col=YEAR, output=dis_out
    )
    assert isinstance(dis_pd, pd.DataFrame)
    _assert_same(pl.from_pandas(dis_pd), _read_back(dis_out))

    h_out = tmp_path / "h_index_pd.csv"
    h_pd = scisci.h_index(
        pa_pd, papers_pd, author_col=AUTHOR, paper_col=WORK, citation_col=CITES, output=h_out
    )
    assert isinstance(h_pd, pd.DataFrame)
    _assert_same(pl.from_pandas(h_pd), _read_back(h_out))

    # Pure-Polars metrics (eager pandas input -> pandas output + file written).
    ra_out = tmp_path / "refage_pd.parquet"
    ra_pd = scisci.reference_age_stats(
        refs_pd, papers_pd, **REF_COLS, paper_col=WORK, year_col=YEAR, output=ra_out
    )
    assert isinstance(ra_pd, pd.DataFrame)
    _assert_same(pl.from_pandas(ra_pd), _read_back(ra_out))

    fd_pd = scisci.field_diversity(refs_pd, fields_pd, **REF_COLS, paper_col=WORK, field_col=FIELD)
    assert isinstance(fd_pd, pd.DataFrame)
    assert len(fd_pd) > 0

    # (df, meta) tuple with return_meta=True + output= writing.
    pr_out = tmp_path / "pagerank_pd.parquet"
    pr_pd, pr_meta = scisci.sparse_pagerank(
        edges_pd,
        source_col="from_node",
        target_col="to_node",
        weight_col="w",
        return_meta=True,
        output=pr_out,
    )
    assert isinstance(pr_pd, pd.DataFrame)
    assert pr_meta["converged"]
    _assert_same(pl.from_pandas(pr_pd), _read_back(pr_out))

    # HotStreakResult NamedTuple fields converted to pandas.DataFrame.
    hs_pa, hs_papers = _hotstreak_tables()
    hs_pd = scisci.career_hotstreak(
        hs_pa.to_pandas(),
        hs_papers.to_pandas(),
        max_k=1,
        l1_lambda=0.5,
        hot_only=True,
        author_col=AUTHOR,
        paper_col=WORK,
        year_col=YEAR,
        citation_col=CITES,
    )
    assert isinstance(hs_pd, scisci.HotStreakResult)
    assert isinstance(hs_pd.authors, pd.DataFrame)
    assert isinstance(hs_pd.streaks, pd.DataFrame)

    # Network builders & analyzers.
    co_out = tmp_path / "coauth_pd.csv"
    co_pd = scisci.coauthorship_network(
        pa_pd, papers=papers_pd, author_col=AUTHOR, paper_col=WORK, year_col=YEAR, output=co_out
    )
    assert isinstance(co_pd, pd.DataFrame)
    _assert_same(pl.from_pandas(co_pd), _read_back(co_out))

    tr_pd = scisci.trajectory_network(
        events_pd, entity_col=AUTHOR, time_col=YEAR, state_col=INST, aggregate=True
    )
    assert isinstance(tr_pd, pd.DataFrame)
    assert len(tr_pd) > 0

    lv_pd = scisci.louvain_communities(
        edges_pd, source_col="from_node", target_col="to_node", weight_col="w", seed=1
    )
    assert isinstance(lv_pd, pd.DataFrame)
    assert len(lv_pd) == 8


def test_multitable_colspec_different_join_column_names() -> None:
    papers_id = _papers().rename({WORK: "id"})
    pa_pid = _paper_authors().rename({WORK: "pid"})
    fields_pid = _paper_fields().rename({WORK: "pid"})

    # h_index: tuple & dict ColSpec
    exp_h = scisci.h_index(
        _paper_authors(), _papers(), author_col=AUTHOR, paper_col=WORK, citation_col=CITES
    )
    _assert_same(
        scisci.h_index(
            pa_pid, papers_id, author_col=AUTHOR, paper_col=("pid", "id"), citation_col=CITES
        ),
        exp_h,
    )
    _assert_same(
        scisci.h_index(
            pa_pid,
            papers_id,
            author_col=AUTHOR,
            paper_col={"paper_authors": "pid", "papers": "id"},
            citation_col=CITES,
        ),
        exp_h,
    )

    # hit_papers: tuple & dict ColSpec
    exp_hit = scisci.hit_papers(
        _papers(),
        paper_fields=_paper_fields(),
        citation_col=CITES,
        paper_col=WORK,
        year_col=YEAR,
        field_col=FIELD,
        percentiles=(0.25,),
    )
    got_hit_tuple = scisci.hit_papers(
        papers_id,
        paper_fields=fields_pid,
        citation_col=CITES,
        paper_col=("id", "pid"),
        year_col=YEAR,
        field_col=FIELD,
        percentiles=(0.25,),
    )
    _assert_same(got_hit_tuple.rename({"id": WORK}), exp_hit)
    got_hit_dict = scisci.hit_papers(
        papers_id,
        paper_fields=fields_pid,
        citation_col=CITES,
        paper_col={"papers": "id", "paper_fields": "pid"},
        year_col=YEAR,
        field_col=FIELD,
        percentiles=(0.25,),
    )
    _assert_same(got_hit_dict.rename({"id": WORK}), exp_hit)

    # disruption_index: ColSpec on papers
    exp_dis = scisci.disruption_index(_refs(), _papers(), **REF_COLS, paper_col=WORK, year_col=YEAR)
    got_dis = scisci.disruption_index(
        _refs(), papers_id, **REF_COLS, paper_col={"papers": "id"}, year_col=YEAR
    )
    _assert_same(got_dis.rename({"id": WORK}), exp_dis)

    # team_freshness: tuple & dict ColSpec
    exp_tf = scisci.team_freshness(
        _paper_authors(), _papers(), paper_col=WORK, author_col=AUTHOR, year_col=YEAR
    )
    got_tf_tuple = scisci.team_freshness(
        pa_pid, papers_id, paper_col=("pid", "id"), author_col=AUTHOR, year_col=YEAR
    )
    _assert_same(got_tf_tuple.rename({"pid": WORK}), exp_tf)
    got_tf_dict = scisci.team_freshness(
        pa_pid,
        papers_id,
        paper_col={"paper_authors": "pid", "papers": "id"},
        author_col=AUTHOR,
        year_col=YEAR,
    )
    _assert_same(got_tf_dict.rename({"pid": WORK}), exp_tf)

    # journal_impact_factor: separate paper_sources table with different paper ID column
    ps_pid = _papers().select(pl.col(WORK).alias("pid"), pl.col(VENUE))
    papers_no_venue = papers_id.drop(VENUE)
    exp_jif = scisci.journal_impact_factor(
        _papers(),
        _refs(),
        **REF_COLS,
        paper_col=WORK,
        year_col=YEAR,
        source_col=VENUE,
    )
    got_jif_tuple = scisci.journal_impact_factor(
        papers_no_venue,
        _refs(),
        paper_sources=ps_pid,
        **REF_COLS,
        paper_col=("id", "pid"),
        year_col=YEAR,
        source_col=VENUE,
    )
    _assert_same(got_jif_tuple, exp_jif)
    got_jif_dict = scisci.journal_impact_factor(
        papers_no_venue,
        _refs(),
        paper_sources=ps_pid,
        **REF_COLS,
        paper_col={"papers": "id", "paper_sources": "pid"},
        year_col=YEAR,
        source_col=VENUE,
    )
    _assert_same(got_jif_dict, exp_jif)

    # coauthorship_network: tuple & dict ColSpec
    exp_co = scisci.coauthorship_network(
        _paper_authors(), papers=_papers(), author_col=AUTHOR, paper_col=WORK, year_col=YEAR
    )
    _assert_same(
        scisci.coauthorship_network(
            pa_pid, papers=papers_id, author_col=AUTHOR, paper_col=("pid", "id"), year_col=YEAR
        ),
        exp_co,
    )
    _assert_same(
        scisci.coauthorship_network(
            pa_pid,
            papers=papers_id,
            author_col=AUTHOR,
            paper_col={"paper_authors": "pid", "papers": "id"},
            year_col=YEAR,
        ),
        exp_co,
    )

    # citation_network: tuple & dict ColSpec across papers and paper_authors
    exp_cit = scisci.citation_network(
        _refs(),
        papers=_papers(),
        paper_authors=_paper_authors(),
        remove_author_self_citations=True,
        **REF_COLS,
        paper_col=WORK,
        author_col=AUTHOR,
        year_col=YEAR,
    )
    _assert_same(
        scisci.citation_network(
            _refs(),
            papers=papers_id,
            paper_authors=pa_pid,
            remove_author_self_citations=True,
            **REF_COLS,
            paper_col=("id", "pid"),
            author_col=AUTHOR,
            year_col=YEAR,
        ),
        exp_cit,
    )
    _assert_same(
        scisci.citation_network(
            _refs(),
            papers=papers_id,
            paper_authors=pa_pid,
            remove_author_self_citations=True,
            **REF_COLS,
            paper_col={"papers": "id", "paper_authors": "pid"},
            author_col=AUTHOR,
            year_col=YEAR,
        ),
        exp_cit,
    )
