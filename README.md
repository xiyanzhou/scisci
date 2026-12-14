<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/scisci/main/docs/assets/scisci-banner.png?v=3" alt="scisci: Science of Science metrics and networks" width="960"></p>

<p align="center">
  <a href="https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="https://github.com/xiyanzhou/scisci/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`scisci` is a Python package for computing Science of Science indicators and networks directly from publication, citation, authorship, affiliation, and embedding tables. Pass Parquet, CSV, TSV, NDJSON, or in-memory DataFrames using your own column names. To save any result table, pass a file path to `output`.

## Installation

`scisci` requires Python 3.11 or newer:

```bash
pip install scisci
```

## Quickstart

Compute disruption scores directly from Parquet files with custom column names and save the result:

```python
import scisci

disruption = scisci.disruption_index(
    "data/paper_refs/*.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    output="out/disruption.parquet",
)
```

Identify top-percentile hit papers from a CSV file, aggregate them by author, build a weighted co-authorship network, and compute PageRank:

```python
hits = scisci.hit_papers(
    "data/papers.csv",
    citation_col="n_cites",
    paper_col="work_id",
    year_col="pub_year",
    percentiles=(0.01, 0.10),
)

author_impact = scisci.group_impact_summary(
    hits,
    "data/paper_authors.tsv",
    group_col="researcher_id",
    paper_col="work_id",
    output="out/author_impact.csv",
)

scisci.coauthorship_network(
    "data/paper_authors.tsv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)

centrality = scisci.sparse_pagerank("out/coauthor_edges.parquet")
```

All functions are available at the top level (`scisci.<name>`) as well as under `scisci.metrics` and `scisci.networks`.

## Metrics and networks

<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/scisci/main/docs/assets/scisci-overview.png?v=3" alt="scisci metrics and networks overview" width="880"></p>

| Research area | Functions |
| :--- | :--- |
| Publication impact and disruption | `disruption_index`, `disruption_nok`, `multidimensional_impact`, `sleeping_beauty`, `longterm_impact`, `netnormcite_index`, `reference_age_stats` |
| Citation normalization and hit papers | `normalized_citations`, `citation_percentile`, `citation_rank`, `hit_papers`, `group_impact_summary`, `article_citation_rate`, `field_citation_rate`, `relative_citation_ratio`, `compute_rcr_from_fcr` |
| Interdisciplinarity and field reach | `field_diversity`, `rao_stirling_interdisciplinarity`, `field_citation_share`, `field_citation_strength`, `field_citation_distance` |
| Novelty and recombination | `novelty_conventionality`, `analytical_commonness`, `recombination_novelty` |
| Author career and dynamics | `author_productivity`, `author_yearly_productivity`, `author_career_span`, `author_top_field`, `h_index`, `g_index`, `c_index`, `p_index`, `q_factor`, `career_hit_timing`, `career_hit_events`, `career_hotstreak`, `yearly_productivity_trajectory`, `pivot_score`, `career_cociting_network_topics` |
| Team and geography | `team_freshness`, `team_career_age`, `chaperone_status`, `chaperone_venue_index`, `collaboration_scope`, `geo_dispersion` |
| Semantic embeddings | `embedding_novelty`, `semantic_reference_distance`, `semantic_disruption`, `semantic_career_pivot` |
| Scientific credit allocation | `credit_share`, `credit_share_temporal`, `diffusion_of_scientific_credit` |
| Journal metrics | `journal_impact_factor`, `journal_h_index`, `journal_productivity`, `journal_yearly_productivity` |
| Network construction (`scisci.networks`) | `citation_network`, `coauthorship_network`, `cocitation_network`, `cociting_network`, `project_bipartite`, `trajectory_network` |
| Graph topology and centrality (`scisci.networks`) | `extract_multiscale_backbone`, `schubert_glanzel_normalization`, `threshold_network`, `sparse_pagerank`, `sparse_eigenvector_centrality`, `structural_holes`, `louvain_communities`, `connected_components`, `largest_connected_component`, `k_core_decomposition`, `clustering_coefficient` |

All indicators up to `journal_yearly_productivity` are in `scisci.metrics`; the network builders and graph analysis functions are in `scisci.networks`.

## Files, columns, and outputs

Table arguments accept a file path, glob pattern, directory, list of paths, or a Polars, pandas, or PyArrow table. Passing a `pandas.DataFrame` returns a `pandas.DataFrame`. Supported file formats are Parquet (`.parquet`, `.pq`), CSV (`.csv`, `.txt`), TSV (`.tsv`, `.tab`), Arrow IPC (`.ipc`, `.arrow`, `.feather`), and NDJSON (`.ndjson`, `.jsonl`), including `.gz` compressed text files.

Use column arguments such as `paper_col`, `year_col`, `author_col`, `citing_col`, `cited_col`, `field_col`, `source_col`, `citation_col`, and `embedding_col` to match your own schema; when two tables use different ID column names, multi-table functions accept a pair such as `paper_col=("left_col", "right_col")`. To save the result table, pass a file path to `output` (`.csv`, `.tsv`, `.parquet`, `.ipc`, or `.ndjson`); the function writes the file and still returns the DataFrame.

## Documentation

- [Metrics reference](https://github.com/xiyanzhou/scisci/blob/main/docs/metrics.md): definitions, formulas, parameters, and output columns for all 56 indicators.
- [Networks reference](https://github.com/xiyanzhou/scisci/blob/main/docs/networks.md): building citation, co-authorship, co-citation, and trajectory graphs and measuring their structure.

## Acknowledgments

Thanks to [pyscisci](https://github.com/ajgates42/pyscisci) for pioneering Python tools for Science of Science and inspiring this package.

## Development and license

To build from source (Rust 1.88+ and `maturin`):

```bash
git clone https://github.com/xiyanzhou/scisci.git
cd scisci
pip install maturin polars pyarrow
maturin develop --release
```

To use the Rust crate directly in `Cargo.toml`:

```toml
[dependencies]
scisci-core = { git = "https://github.com/xiyanzhou/scisci" }
```

Contributor notes are in [docs/architecture.md](https://github.com/xiyanzhou/scisci/blob/main/docs/architecture.md). Licensed under MIT; see [LICENSE](https://github.com/xiyanzhou/scisci/blob/main/LICENSE).
