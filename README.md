# scisci

[![CI](https://github.com/scisci/scisci/actions/workflows/ci.yml/badge.svg)](https://github.com/scisci/scisci/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**A general-purpose, zero-adapter, ultra-fast, minimal-memory Science of Science analytics engine powered by Rust, Apache Arrow, and Polars.**

`scisci` computes both classic scientometric indicators and 12 major families of modern (2016–2025) top-journal metrics—including the full Hit series, extended Disruption ($CD_5$, $DI_5$, $DI_{\text{nok}}$, $m$-index), Bu Depth/Breadth, Team Freshness, Geographic Dispersion, Embedding-Space Semantic SciSci, Research Pivot Penalty, NIH RCR/FCR, Chaperone Effect, Broad Impact, and Burt Structural Holes—directly over **any** Parquet, Arrow IPC, CSV/TSV, NDJSON, or Polars `LazyFrame`/`DataFrame` (SciSciNet-v2, OpenAlex, Semantic Scholar, Web of Science, or custom tables) without brittle dataset-specific adapters.

---

## Why `scisci`?

- **Zero-adapter, datasource-agnostic**: Point `Dataset` at any Parquet lake, Arrow dataset, or Polars `LazyFrame` and project raw column names lazily with `ColumnMapping`. Composable `Filter` expressions push predicates down to Parquet row groups before reading bytes from disk.
- **Minimal-dependency pure Rust core (`#![deny(unsafe_code)]`)**: `scisci-core` has **only 3 direct dependencies** (`rayon`, `rustc-hash`, `thiserror`)—zero external RNG, linear algebra, or parser crates. Dense `u32` `NodeId` interning (`4 bytes/edge` CSR/CSC targets, `u64` offsets for `>4B` edges, `i16` years) fits a 100M-paper / 1B-edge citation graph in ~12 GB RAM.
- **Zero-copy Arrow C Data Interface**: `scisci-py` (`PyO3 abi3-py311` + `pyo3-arrow`) borrows Polars `Series`/`DataFrame` buffers (including Polars 2.2+ `Utf8View` strings, integer IDs, and contiguous `FixedSizeList` embeddings) with zero copies and releases the Python GIL across Rayon thread pools.
- **Mathematically audited**: Fixes every major correctness and scalability bug in legacy `pyscisci` (spurious $+1$ in disruption $n_k$, wrong $CD_t$ citation window, in-place Sleeping Beauty mutation, off-by-one $g$-index, $O(J^2)$ dense novelty OOM, $O(\sum k_u k_v)$ credit diffusion blowup, PageRank `N * tol` premature stop, and unshifted eigenvector oscillation).

---

## Architecture

```mermaid
flowchart LR
    DATA["Any Parquet / Arrow / CSV / NDJSON\n(SciSciNet-v2, OpenAlex, S2AG, WoS, custom)"]
    subgraph PY["Python Layer (python/scisci)"]
        DS["Dataset & TableSpec\n(LazyFrame + ColumnMapping + Filter pushdown)"]
        POLARS["Streaming Polars Metrics\n(Hit series, MNCS, Ref Age, Team Age, JIF, RCR)"]
    end
    subgraph BRIDGE["Arrow C Data Interface (crates/scisci-py)"]
        ARROW["PyO3 abi3-py311 + pyo3-arrow\n(Zero-copy Utf8View/Int/FixedSizeList, py.detach)"]
    end
    subgraph RUST["Pure Rust Core (crates/scisci-core, 3 deps)"]
        CORE["IdInterner (u32) + CSR/CSC Graphs + SpGEMM\nDisruption, Team Freshness, Geo, 4-way SIMD Embeddings,\nNovelty, Exact DP HotStreak, WSB LM, 3-SpMV Credit"]
    end

    DATA --> DS --> POLARS
    POLARS <-->|"Zero-copy Arrow streams"| ARROW
    ARROW <-->|"Borrowed slices + Rayon"| CORE
```

Deep dives: [Architecture & Performance Engineering](docs/architecture.md) · [Mathematical Metrics Reference](docs/metrics.md) · [Networks & Graph Topology Reference](docs/networks.md)

---

## Installation

`scisci` requires **Python >= 3.11** (single `abi3-py311` wheel supporting Python 3.11–3.15).

### From PyPI

```bash
pip install scisci
```

### Build from Source (Rust >= 1.88 + `maturin`)

```bash
git clone https://github.com/scisci/scisci.git
cd scisci
pip install maturin polars pyarrow
maturin develop --release
```

### Rust Crate Only

```toml
[dependencies]
scisci-core = "0.1"
```

---

## Quickstart

### 1. Load Any Parquet Lake (e.g., SciSciNet-v2) & Run Streaming Polars Metrics

```python
import polars as pl
from scisci import ColumnMapping, Dataset, TableSpec, doc_type, year
from scisci.metrics.hit import (
    career_hit_timing,
    group_impact_summary,
    hit_papers,
    normalized_citations,
)
from scisci.metrics.reach import field_diversity
from scisci.metrics.reference_age import reference_age_stats
from scisci.metrics.team import team_career_age

# Zero-adapter loading: map any raw column names lazily with Parquet predicate pushdown
ds = Dataset(
    {
        "papers": TableSpec(
            "sciscinet_v2/papers/*.parquet",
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
        "paper_refs": TableSpec(
            "sciscinet_v2/paper_refs/*.parquet",
            mapping={"citing_paperid": "citing_paper_id", "cited_paperid": "cited_paper_id"},
        ),
        "paper_authors": TableSpec(
            "sciscinet_v2/paper_authors/*.parquet",
            mapping={"paperid": "paper_id", "authorid": "author_id"},
        ),
        "paper_fields": TableSpec(
            "sciscinet_v2/paper_fields/*.parquet",
            mapping={"paperid": "paper_id", "fieldid": "field_id"},
        ),
    }
).filter(year(2000, 2020) & doc_type(["article", "review"]))

# Complete Hit series (Radicchi 2008 c_f, Waltman-Schreiber 2013 fractional PP_top_p, Sinatra 2016)
norm_lf = normalized_citations(ds.papers(), paper_fields=ds.paper_fields(), multi_field="mean")
hits_lf = hit_papers(
    ds.papers(),
    paper_fields=ds.paper_fields(),
    percentiles=(0.01, 0.05, 0.10),
    method="fractional",
    multi_field="mean",
)
author_mncs = group_impact_summary(
    norm_lf.join(hits_lf, on="paper_id"),
    ds.paper_authors(),
    group_col="author_id",
    fractional_credit=True,
).collect(engine="streaming")

# Career hit timing (N*/N, t*/T, top-2 spacing, burstiness), Team Career Age,
# Reference Age Hotspots (Mukherjee 2017 + Price Index), and Gates 2019 Citation Reach
timing_df = career_hit_timing(ds.paper_authors(), ds.papers()).collect(engine="streaming")
team_age_df = team_career_age(ds.paper_authors(), ds.papers()).collect(engine="streaming")
ref_age_df = reference_age_stats(ds.paper_refs(), ds.papers(), include_hotspot=True).collect(
    engine="streaming"
)
reach_df = field_diversity(
    ds.paper_refs(),
    ds.paper_fields(),
    direction="citations",
    papers=ds.papers(),
    cite_window=(0, 5),
).collect(engine="streaming")
```

### 2. Zero-Copy Rust / Arrow Kernels on Polars `DataFrame`s

All native graph and scientometric kernels exchange Arrow buffers directly with Polars (`pl.DataFrame` / `pl.Series`) via `scisci._core` with GIL release:

```python
import polars as pl
from scisci import _core

papers = ds.papers().select("paper_id", "year").collect(engine="streaming")
refs = ds.paper_refs().select("citing_paper_id", "cited_paper_id").collect(engine="streaming")
pa = ds.paper_authors().select("paper_id", "author_id").collect(engine="streaming")

# Park et al. (2023) CD_5 and Bornmann et al. (2020) DI_5 disruption + m-index
cd5 = pl.DataFrame(
    _core.disruption_index(
        refs["citing_paper_id"],
        refs["cited_paper_id"],
        papers["paper_id"],
        papers["year"],
        cite_window=(0, 5),
        threshold_l=1,
    )
)

# Zeng et al. (2021) O(|PAA|)-RAM Team Freshness
freshness = pl.DataFrame(
    _core.team_freshness(
        pa["paper_id"],
        pa["author_id"],
        papers["paper_id"],
        papers["year"],
    )
)

# Shibayama et al. (2021) Embedding Novelty on zero-copy pl.Array(pl.Float32, 128)
emb_df = ds.paper_embeddings().collect(engine="streaming")
emb_nov = pl.DataFrame(
    _core.embedding_novelty(
        refs["citing_paper_id"],
        refs["cited_paper_id"],
        emb_df["paper_id"],
        emb_df["embedding"],
    )
)

# Burt's Structural Holes on a co-authorship projection
coauth = pl.DataFrame(_core.project_bipartite(pa["author_id"], pa["paper_id"]))
holes = pl.DataFrame(
    _core.structural_holes(coauth["source"], coauth["target"], coauth["weight"])
)
```

---

## Metric & Network Catalog

### Modern Top-Journal Metric Families (2016–2025)

| Family | Metrics | Key Citations | Engine |
| :--- | :--- | :--- | :--- |
| **Hit Series & Career Timing** | `normalized_citations` ($c/c_0$), `citation_percentile` (Hazen), `hit_papers` (`inclusive` & exact fractional $PP_{\text{top }p\%}$), `group_impact_summary` (`MNCS`), `career_hit_timing` ($N^*/N$, $t^*/T$, top-2 spacing, burstiness) | Radicchi et al. (2008 *PNAS*); Waltman & Schreiber (2013 *JASIST*); Sinatra et al. (2016 *Science*); Liu et al. (2018 *Nature*) | Polars streaming |
| **Extended Disruption & Depth/Breadth** | $CD$, $CD_t$, Bornmann $DI_l$ ($DI_5$), $DI_{\text{nok}}$, $D_{\text{disrupt}}$, $D_{\text{consolidate}}$, Funk/Park $m$-index, Bu Citation Depth, Breadth, Induced Components, Dependence | Funk & Owen-Smith (2017 *Mgmt Sci*); Wu et al. (2019 *Nature*); Bornmann et al. (2020 *Scientometrics*); Bu et al. (2021 *QSS*); Park et al. (2023 *Nature*) | Rust `scisci-core` |
| **Team Freshness & Age Diversity** | Node & Edge Freshness, Prior Familiarity, Career Newcomer Share, Academic Career Age Diversity, Rookie Fraction, First/Last Author Age | Zeng et al. (2021 *Nature Human Behaviour*); Wu et al. (2019 *Nature*) | Rust + Polars |
| **Remote & Geographic Dispersion** | Exact Haversine mean/min/max/median distance (km), `is_remote`, institutional & international collaboration flags | Lin, Frey & Wu (2023 *Nature*) | Rust + Polars |
| **Reference Age Hotspot** | Mean/median/std/IQR/p10/p90 reference age, `cv_ref_age`, `price_index`, cohort `is_hotspot` | Mukherjee et al. (2017 *Science Advances*); de Solla Price (1970) | Polars streaming |
| **Modern Recombination Novelty** | Analytical PMI Commonness (`analytical_commonness`), First-Time Recombination Novelty (`recombination_novelty`), New Combination Share | Lee, Walsh & Wang (2015 *Research Policy*); Wang et al. (2017 *Research Policy*); Lin, Evans & Wu (2022 *JOI*) | Rust `scisci-core` |
| **Embedding-Space Semantic SciSci** | `embedding_novelty`, `semantic_reference_distance`, `semantic_disruption` (centroid shift & net), `citing_semantic_dispersion`, `semantic_career_pivot` | Shibayama, Yin & Matsumoto (2021 *PLOS ONE*); Kozlowski et al. (2022 *PNAS*) | Rust (4-way SIMD) |
| **Research Pivot Penalty** | Cosine, Jaccard & TF-IDF sliding-window `pivot_score` (`PivotConfig::hill_2025`) | Hill, Yin, Stein, Wang, Wang & Jones (2025 *Nature*) | Rust `scisci-core` |
| **Relative Citation Ratio (RCR)** | 2-hop Co-Citation `field_citation_rate` (FCR), `article_citation_rate`, calibrated `ECR` & `RCR` | Hutchins et al. (2016 *PLOS Biology* / NIH iCite) | Rust + Polars |
| **Network-Normalized Citations** | $C_{\text{norm}}^T$ co-citation neighborhood normalized citations | Ke, Gates & Barabási (2023 *PNAS*) | Rust `scisci-core` |
| **Chaperone Effect** | Author-venue status (`new`/`chaperoned`/`established`), team veteran indicators, permutation null venue index $C(v)$ | Sekara et al. (2018 *PNAS*) | Rust + Polars |
| **Broad Impact & Citation Reach** | Forward-citation Shannon, Simpson, Effective Fields, Cross-Field Share, Rao-Stirling | Gates, Ke, Varol & Barabási (2019 *Nature*); Stirling (2007) | Rust + Polars |
| **Network Structural Topology** | Burt's Structural Holes (`constraint`, `effective_size`, `efficiency`), Chiba-Nishizeki `clustering_coefficient`, Batagelj-Zaveršnik `k_core_decomposition` | Burt (1992, 2004 *AJS*); Watts & Strogatz (1998 *Nature*); Kitsak et al. (2010 *Nature Physics*) | Rust `scisci-core` |

### Classic Scientometrics & Sparse Network Algorithms

| Category | Metrics & Algorithms | Key Citations | Engine |
| :--- | :--- | :--- | :--- |
| **Novelty & Diversity** | Stratified null-ensemble `novelty_conventionality`, `field_citation_{vectors,share,strength,distance}`, `rao_stirling_interdisciplinarity`, Simpson, Shannon, Gini | Uzzi et al. (2013 *Science*); Stirling (2007) | Rust `scisci-core` |
| **Impact & Trajectories** | `h_index`, `g_index`, `c_index`, `p_index`, `q_factor`, `sleeping_beauty`, `longterm_impact` (WSB), `career_hotstreak` (exact DP), `yearly_productivity_trajectory`, `career_cociting_network_topics` | Hirsch (2005); Egghe (2006); Wang et al. (2013 *Science*); Ke et al. (2015 *PNAS*); Way et al. (2017 *PNAS*); Liu et al. (2018 *Nature*); Zeng et al. (2019 *Nat. Commun.*) | Rust `scisci-core` |
| **Credit & Venues** | `credit_share` (static & temporal), `diffusion_of_scientific_credit` (factored 3-SpMV), `journal_impact_factor`, author/journal productivity & `author_top_field` | Radicchi et al. (2009 *Phys. Rev. E*); Shen & Barabási (2014 *PNAS*); Garfield (1972) | Rust + Polars |
| **Networks & Sparse Graph Utils** | `citation_network`, `coauthorship_network`, `cocitation_network`, `cociting_network` (static & temporal), `extract_multiscale_backbone`, `schubert_glanzel_normalization`, `threshold_network`, `sparse_pagerank`, shifted `sparse_eigenvector_centrality`, `connected_components` / LCC, `louvain` | Serrano et al. (2009 *PNAS*); Schubert & Glänzel (2006); Blondel et al. (2008) | Rust `scisci-core` |

---

## Reproducible Benchmarks

Run the zero-external-dependency Rust core benchmark suite:

```bash
# Full release benchmark (24 kernels across 100k-500k scale, ~1.1 s on 16 threads)
cargo run --release -p scisci-core --example bench_core

# Fast CI / debug smoke benchmark (~0.3 s)
cargo run -p scisci-core --example bench_core -- --quick
```

Selected results from `cargo run --release -p scisci-core --example bench_core` (16-thread Linux x86_64, total wall time **1.09 s**, peak RSS **100.2 MiB**):

| Kernel | Scale | Elapsed (ms) | Throughput | Est. Peak Mem (MB) |
| :--- | :--- | ---: | ---: | ---: |
| `IdInterner` (OpenAlex `W`-IDs intern + par lookup) | 500k IDs (2x ops) | 30.46 | 32.83M ops/s | 13.35 |
| `CsrGraph` build + transpose (CSR/CSC) | 100k nodes, 1.58M edges | 9.67 | 165.40M edges/s | 25.76 |
| `disruption_index` ($CD_5$, $l=1$) | 8k focus / 1.58M edges | 4.15 | 1.93M papers/s | 20.28 |
| `disruption_index` ($DI_5$, Bornmann $l=5$) | 8k focus / 1.58M edges | 5.51 | 1.45M papers/s | 20.28 |
| `multidimensional_impact` (Bu 2021) | 8k focus / 1.58M edges | 1.74 | 4.59M papers/s | 14.39 |
| `cocitation_network` (Gustavson SpGEMM) | 6k nodes -> 476.5k nnz | 2.20 | 216.21M nnz/s | 7.45 |
| `extract_multiscale_backbone` (Serrano 2009) | 476.5k nnz -> 6.3k kept | 3.14 | 151.76M nnz/s | 5.71 |
| `sparse_pagerank` (20 iters) | 6k nodes, 476.5k nnz | 5.24 | 1.82B edge-ops/s | 11.18 |
| `structural_holes` (Burt weighted) | 6k nodes, 476.5k nnz | 30.06 | 199.6k nodes/s | 11.23 |
| `k_core_decomposition` (max_core=50) | 6k nodes, 476.5k edges | 2.10 | 226.72M edges/s | 1.96 |
| `team_freshness` ($O(\|PAA\|)$ CSR) | 100k papers, 328.1k PAA | 6.52 | 15.34M papers/s | 10.93 |
| `geo_dispersion` (Haversine) | 100k papers, 449.6k coords | 2.40 | 41.72M papers/s | 11.53 |
| `embedding_novelty` (128-d `f32`) | 4k papers (40k emb) | 1.93 | 2.08M papers/s | 24.06 |
| `semantic_disruption` (128-d `f32`) | 8k focus / 508.8k edges | 1.93 | 4.14M papers/s | 24.06 |
| `novelty_conventionality` (Uzzi $S=10$) | 25k papers, 250k edges | 31.56 | 79.20M null-edges/s | 4.39 |
| `career_hotstreak` (exact DP, $k \le 2$) | 4k authors, 118.2k papers | 146.83 | 27.2k authors/s | 1.61 |
| `sleeping_beauty` ($B$ & $t_a$) | 100k papers, 1.45M cites | 1.32 | 75.92M papers/s | 6.01 |
| `h_index` ($O(N)$ buckets) | 50k authors, 1.07M papers | 0.58 | 86.14M authors/s | 4.67 |
| `diffusion_of_scientific_credit` (3-SpMV) | 25k authors, 541.8k edges | 4.83 | 1.61B edge-ops/s | 8.63 |

---

## Documentation

- [Architecture & Performance Engineering](docs/architecture.md)
- [Scientometric Metrics Reference](docs/metrics.md)
- [Networks & Graph Topology Reference](docs/networks.md)

## License

MIT — see [LICENSE](LICENSE).
