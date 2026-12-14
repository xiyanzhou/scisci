# scisci

[![CI](https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml/badge.svg)](https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/xiyanzhou/scisci/blob/main/LICENSE)

`scisci` computes bibliometric indicators and citation-network structure from tables you already have. Point it at Parquet, Arrow IPC, CSV, TSV, or NDJSON files, or hand it a Polars, PyArrow, or pandas frame. You name the columns that hold IDs, years, and counts. You get a DataFrame back, plus a file if you pass `output=`. The inner loops run in Rust; the column work runs in Polars.

<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/scisci/main/docs/assets/scisci-banner.png" alt="scisci: Science of Science metrics and network analysis" width="960"></p>

## Start with a file

```python
import scisci

disruption = scisci.metrics.disruption_index(
    "data/paper_refs/*.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    output="out/disruption.parquet",
)
```

You get one row per cited paper, and the same frame is written to `out/disruption.parquet`. The column names are yours to supply: `citing_col`, `cited_col`, and `paper_col` tell the function what your files actually contain, so `work_id` works as well as `paper_id`.

The rest of the library follows the same shape.

```python
hits = scisci.metrics.hit_papers(
    "data/papers.parquet",
    citation_col="n_cites",
    paper_col="work_id",
    year_col="pub_year",
    percentiles=(0.01, 0.10),
)

author_impact = scisci.metrics.group_impact_summary(
    hits,
    "data/paper_authors.parquet",
    group_col="researcher_id",
    paper_col="work_id",
)

scisci.networks.coauthorship_network(
    "data/paper_authors.parquet",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)

centrality = scisci.networks.sparse_pagerank("out/coauthor_edges.parquet")
```

`sparse_pagerank` reads `source`, `target`, and `weight` by default, which is what the network builders write, so the two calls chain without a rename.

## What you can compute

| Ask | Functions |
| :--- | :--- |
| Did this paper redirect its field? | `disruption_index`, `disruption_nok`, `multidimensional_impact`, `sleeping_beauty`, `longterm_impact`, `netnormcite_index`, `reference_age_stats` |
| How does it compare with its peers? | `normalized_citations`, `citation_percentile`, `citation_rank`, `hit_papers`, `group_impact_summary`, `article_citation_rate`, `field_citation_rate`, `relative_citation_ratio`, `compute_rcr_from_fcr` |
| How far does it reach across fields? | `field_diversity`, `rao_stirling_interdisciplinarity`, `field_citation_share`, `field_citation_strength`, `field_citation_distance` |
| How unusual is the combination? | `novelty_conventionality`, `analytical_commonness`, `recombination_novelty` |
| What does an author's career look like? | `author_productivity`, `author_yearly_productivity`, `author_career_span`, `author_top_field`, `h_index`, `g_index`, `c_index`, `p_index`, `q_factor`, `career_hit_timing`, `career_hit_events`, `career_hotstreak`, `yearly_productivity_trajectory`, `pivot_score`, `career_cociting_network_topics` |
| Who worked together, and where? | `team_freshness`, `team_career_age`, `chaperone_status`, `chaperone_venue_index`, `collaboration_scope`, `geo_dispersion` |
| What do the text vectors say? | `embedding_novelty`, `semantic_reference_distance`, `semantic_disruption`, `semantic_career_pivot` |
| Who deserves the credit? | `credit_share`, `credit_share_temporal`, `diffusion_of_scientific_credit` |
| How is a venue doing? | `journal_impact_factor`, `journal_h_index`, `journal_productivity`, `journal_yearly_productivity` |
| How do tables become graphs? | `citation_network`, `coauthorship_network`, `cocitation_network`, `cociting_network`, `project_bipartite`, `trajectory_network` |
| What shape does the graph have? | `extract_multiscale_backbone`, `schubert_glanzel_normalization`, `threshold_network`, `sparse_pagerank`, `sparse_eigenvector_centrality`, `structural_holes`, `louvain_communities`, `connected_components`, `largest_connected_component`, `k_core_decomposition`, `clustering_coefficient` |

The metric list ends at `journal_yearly_productivity`; everything after it lives in `scisci.networks`.

## Inputs and outputs

**Tables.** Each table argument accepts a path, a glob, a directory, a list of paths, `pl.DataFrame`, `pl.LazyFrame`, `pyarrow.Table`, `pyarrow.dataset.Dataset`, or a pandas table. Files can be Parquet (`.parquet`, `.pq`), Arrow IPC (`.ipc`, `.arrow`, `.feather`), CSV (`.csv`, `.txt`), TSV (`.tsv`, `.tab`), or NDJSON (`.ndjson`, `.jsonl`), with `.gz` allowed on the text formats.

**Columns.** Pass the real names from your schema. Every function names its keyword after the role, not the column: `paper_col`, `year_col`, `author_col`, `citing_col`, `cited_col`, `field_col`, `source_col`, `citation_col`, `embedding_col`.

**Output.** `output="out/result.parquet"` writes the result and still returns it. The suffix picks the format: `.csv`, `.tsv`, `.parquet`, `.ipc`, `.ndjson`. Nested list columns become JSON strings in the text formats.

**Laziness.** A `LazyFrame` in gives a `LazyFrame` out, so you can keep chaining expressions. Everything else collects.

## Installation

Python 3.11 or newer.

```bash
pip install scisci
```

From source, with Rust 1.88 or newer and `maturin`:

```bash
git clone https://github.com/xiyanzhou/scisci.git
cd scisci
pip install maturin polars pyarrow
maturin develop --release
```

The Rust crate is usable on its own:

```toml
[dependencies]
scisci-core = { git = "https://github.com/xiyanzhou/scisci" }
```

## Documentation

- [Metrics](https://github.com/xiyanzhou/scisci/blob/main/docs/metrics.md): every indicator, what it answers, and the columns it returns.
- [Networks](https://github.com/xiyanzhou/scisci/blob/main/docs/networks.md): building graphs from citation and authorship tables, then measuring them.
- [Architecture](https://github.com/xiyanzhou/scisci/blob/main/docs/architecture.md): how the pieces fit and what the I/O contract guarantees.

## License

MIT. See [LICENSE](https://github.com/xiyanzhou/scisci/blob/main/LICENSE).
