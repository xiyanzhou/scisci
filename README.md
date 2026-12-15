<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/scisci/main/docs/assets/scisci-banner.png?v=3" alt="scisci: Science of Science metrics and networks" width="960"></p>

<p align="center">
  <a href="https://pypi.org/project/scisci/"><img src="https://img.shields.io/pypi/v/scisci.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/scisci/"><img src="https://img.shields.io/pypi/dm/scisci.svg" alt="PyPI downloads"></a>
  <a href="https://pypi.org/project/scisci/"><img src="https://img.shields.io/pypi/pyversions/scisci.svg" alt="Python versions"></a>
  <a href="https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml"><img src="https://github.com/xiyanzhou/scisci/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/xiyanzhou/scisci/actions/workflows/release.yml"><img src="https://github.com/xiyanzhou/scisci/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.88%2B-orange.svg" alt="Rust 1.88+"></a>
  <a href="https://github.com/xiyanzhou/scisci/blob/main/python/scisci/py.typed"><img src="https://img.shields.io/badge/typing-typed-blue.svg" alt="Typed"></a>
  <a href="https://raw.githubusercontent.com/xiyanzhou/scisci/main/llms.txt"><img src="https://img.shields.io/badge/llms.txt-ready-7c3aed.svg" alt="llms.txt"></a>
  <a href="https://github.com/xiyanzhou/scisci/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
</p>

`scisci` is a Python package for computing Science of Science indicators and networks directly from publication, citation, authorship, affiliation, and embedding tables. Pass Parquet, CSV, TSV, IPC, NDJSON, or in-memory Polars and pandas DataFrames using your own column names. To save any result table, pass a file path to `output`.

## Installation

`scisci` requires Python 3.11 or newer:

```bash
pip install scisci
```

## Quickstart

Compute disruption scores directly from Parquet files with custom column names and save the result:

```python
import scisci

disruption = scisci.disruption(
    "data/paper_refs/*.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    output="out/disruption.parquet",
)
```

Compute normalized citations and top-percentile hit flags from a CSV file, aggregate them by author, build a weighted co-authorship network, and compute PageRank:

```python
impact = scisci.citation_impact(
    "data/papers.csv",
    citation_col="n_cites",
    paper_col="work_id",
    year_col="pub_year",
    percentiles=(0.01, 0.10),
)

author_impact = scisci.group_impact(
    impact,
    "data/paper_authors.tsv",
    group_col="researcher_id",
    paper_col="work_id",
    output="out/author_impact.csv",
)

scisci.coauthor_net(
    "data/paper_authors.tsv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)

scores = scisci.centrality("out/coauthor_edges.parquet", method="pagerank")
```

All 38 functions are available at the top level (`scisci.<name>`) as well as under `scisci.paper`, `scisci.novelty`, `scisci.author`, `scisci.team`, and `scisci.networks`.

## Metrics and networks

<p align="center"><img src="https://raw.githubusercontent.com/xiyanzhou/scisci/main/docs/assets/scisci-overview.png?v=5" alt="scisci metrics and networks overview" width="880"></p>

### Paper (`scisci.paper`)

| Function | What it computes | Original papers |
| :--- | :--- | :--- |
| `disruption` | Citation disruption (`CD`, `DI_nok`, `m`-index) or embedding-space semantic disruption (`mode="semantic"`). | [Funk & Owen-Smith](https://doi.org/10.1287/mnsc.2015.2366), [Wu et al.](https://doi.org/10.1038/s41586-019-0941-9), [Park et al.](https://doi.org/10.1038/s41586-022-05543-x) |
| `citation_impact` | Field-and-year normalized citations, citation percentiles, ranks, and top-percentile hit flags in one table. | [Radicchi et al.](https://doi.org/10.1073/pnas.0806977105), [Waltman & Schreiber](https://doi.org/10.1002/asi.22775) |
| `rcr` | Article Citation Rate (`acr`), co-citation Field Citation Rate (`fcr`), and Relative Citation Ratio (`rcr`). | [Hutchins et al.](https://doi.org/10.1371/journal.pbio.1002541) |
| `depth_breadth` | Citation depth, breadth, citing-subgraph components, and reference dependence. | [Bu et al.](https://doi.org/10.1162/qss_a_00109) |
| `netnormcite` | Co-citation neighborhood normalized citations over a fixed horizon. | [Ke et al.](https://doi.org/10.1073/pnas.2309378120) |
| `sleeping_beauty` | Sleeping Beauty coefficient, awakening time, and awakening year. | [Ke et al.](https://doi.org/10.1073/pnas.1424329112) |
| `wsb_impact` | Long-term citation model parameters and projected asymptotic citations. | [Wang et al.](https://doi.org/10.1126/science.1237825) |
| `ref_age` | Reference age summary statistics, Price immediacy index, and cohort hotspot flag. | [Mukherjee et al.](https://doi.org/10.1126/sciadv.1601315) |

### Novelty and interdisciplinarity (`scisci.novelty`)

| Function | What it computes | Original papers |
| :--- | :--- | :--- |
| `novelty` | Atypical combination z-scores (`method="uzzi"`), PMI commonness (`"commonness"`), first-time recombination (`"recombination"`), or embedding novelty (`"embedding"`). | [Uzzi et al.](https://doi.org/10.1126/science.1240474), [Lee et al.](https://doi.org/10.1016/j.respol.2014.10.007), [Wang et al.](https://doi.org/10.1016/j.respol.2017.06.006), [Shibayama et al.](https://doi.org/10.1371/journal.pone.0254034) |
| `interdisciplinarity` | Distance-weighted Rao-Stirling index (`method="rao_stirling"`) or Shannon/Simpson field diversity and citation reach (`"diversity"`). | [Stirling](https://doi.org/10.1098/rsif.2007.0213), [Gates et al.](https://doi.org/10.1038/d41586-019-03308-7) |
| `field_flows` | Field-to-field citation shares (`mode="share"`), linkage strength (`"strength"`), or pairwise field distances (`"distance"`). | [Gates et al.](https://doi.org/10.1038/d41586-019-03308-7) |
| `ref_distance` | Cosine distance from a focal paper's embedding to its reference centroid and individual references. | [Shibayama et al.](https://doi.org/10.1371/journal.pone.0254034) |

### Author (`scisci.author`)

| Function | What it computes | Original papers |
| :--- | :--- | :--- |
| `author_impact` | Author `h`-index, `g`-index, `c`-index, `p`-index, and `Q`-factor in a single table. | [Hirsch](https://doi.org/10.1073/pnas.0507655102), [Egghe](https://doi.org/10.1007/s11192-006-0144-7), [Sinatra et al.](https://doi.org/10.1126/science.aaf5239) |
| `author_profile` | Author productivity, career span, and top field, or yearly output and piecewise trajectory (`yearly=True`). | [Way et al.](https://doi.org/10.1073/pnas.1702121114) |
| `career_hits` | Timing of an author's top hit and inter-hit burstiness (`detail="summary"`) or per-hit career events (`"events"`). | [Sinatra et al.](https://doi.org/10.1126/science.aaf5239), [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8) |
| `hotstreak` | Career impact baseline and elevated hot-streak intervals via exact dynamic programming. | [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8) |
| `career_pivot` | Topic-shift score against prior work using discrete items (`method="discrete"`) or embeddings (`"semantic"`). | [Hill et al.](https://doi.org/10.1038/s41586-025-09048-1) |
| `career_topics` | Per-author co-citing topic communities and topic-switching z-scores. | [Zeng et al.](https://doi.org/10.1038/s41467-019-11401-8) |

### Team, credit, and venues (`scisci.team`)

| Function | What it computes | Original papers |
| :--- | :--- | :--- |
| `team_freshness` | Team freshness, prior co-authorship familiarity, repeat-pair share, and newcomer fraction. | [Zeng et al.](https://doi.org/10.1038/s41562-021-01084-x) |
| `team_age` | Team size, academic career age summary, rookie fraction, and first/last author ages. | [Wu et al.](https://doi.org/10.1038/s41586-019-0941-9) |
| `chaperone` | Author-level or paper-level chaperone status (`level="author"` / `"paper"`) or venue chaperone index (`"venue"`). | [Sekara et al.](https://doi.org/10.1073/pnas.1800471115) |
| `team_geo` | Pairwise Haversine geographic dispersion and remote-team flag (`mode="dispersion"`) or institutional/international scope (`"scope"`). | [Lin et al.](https://doi.org/10.1038/s41586-023-06767-1) |
| `credit` | Collective co-citation credit share (`method="share"`, static or `temporal=True`) or iterative credit diffusion (`"diffusion"`). | [Shen & Barabási](https://doi.org/10.1073/pnas.1401992111), [Radicchi et al.](https://doi.org/10.1103/PhysRevE.80.056103) |
| `journal_metrics` | Venue productivity, `h`-index, and rolling-window impact factor (or yearly counts with `yearly=True`). | [Garfield](https://doi.org/10.1126/science.178.4060.471) |
| `group_impact` | Entity-level publication counts, `MNCS`, mean percentile, and hit shares with optional fractional credit. | [Waltman et al.](https://doi.org/10.1016/j.joi.2010.08.001) |

### Networks (`scisci.networks`)

| Function | What it computes | Original papers |
| :--- | :--- | :--- |
| `citation_net` | Static or year-sliced directed citation network with optional self-citation removal. | [Price](https://doi.org/10.1126/science.149.3683.510) |
| `coauthor_net` | Static or year-sliced weighted co-authorship network (count, Newman fractional, or inverse-degree). | [Newman](https://doi.org/10.1103/PhysRevE.64.016132) |
| `cocitation_net` | Static or year-sliced weighted co-citation network among cited papers. | [Small](https://doi.org/10.1002/asi.4630240406) |
| `cociting_net` | Static or year-sliced weighted bibliographic coupling network among citing papers. | [Kessler](https://doi.org/10.1002/asi.5090140103) |
| `bipartite_proj` | General static or temporal one-mode projection of any bipartite edge table. | [Newman](https://doi.org/10.1103/PhysRevE.64.016132) |
| `trajectory_net` | Directed career or institutional mobility transition graph over ordered entity-time-state records. | [Deville et al.](https://doi.org/10.1038/srep04770) |
| `backbone` | Multiscale disparity filter (`method="disparity"`), weight thresholding (`"threshold"`), or relative association strength normalization (`"schubert_glanzel"`). | [Serrano et al.](https://doi.org/10.1073/pnas.0808904106), [Schubert & Glänzel](https://doi.org/10.1007/s11192-006-0160-7) |
| `centrality` | Weighted or unweighted PageRank (`method="pagerank"`) or eigenvector centrality (`"eigenvector"`). | [Brin & Page](https://doi.org/10.1016/S0169-7552(98)00110-X), [Bonacich](https://doi.org/10.1080/0022250X.1972.9989806) |
| `communities` | Multi-level Louvain modularity community detection. | [Blondel et al.](https://doi.org/10.1088/1742-5468/2008/10/P10008) |
| `k_core` | Node core numbers across `k`-core shells. | [Seidman](https://doi.org/10.1016/0378-8733(83)90028-X) |
| `components` | Weakly or strongly connected component IDs, or the giant component (`largest_only=True`). | [Tarjan](https://doi.org/10.1137/0201010) |
| `clustering` | Local clustering coefficients, triangle counts, and global transitivity. | [Watts & Strogatz](https://doi.org/10.1038/30918) |
| `structural_holes` | Burt's network brokerage constraint, effective size, and efficiency. | [Burt](https://doi.org/10.1086/421787) |

## Files, columns, and outputs

Table arguments accept a file path, glob pattern, directory, list of paths, or a Polars, pandas, or PyArrow table. Passing a `pandas.DataFrame` returns a `pandas.DataFrame`. Supported file formats are Parquet (`.parquet`, `.pq`), CSV (`.csv`, `.txt`), TSV (`.tsv`, `.tab`), Arrow IPC (`.ipc`, `.arrow`, `.feather`), and NDJSON (`.ndjson`, `.jsonl`), including `.gz` compressed text files.

Use column arguments such as `paper_col`, `year_col`, `author_col`, `citing_col`, `cited_col`, `field_col`, `source_col`, `citation_col`, and `embedding_col` to match your own schema; when two tables use different ID column names, multi-table functions accept a pair such as `paper_col=("left_col", "right_col")`. To save the result table, pass a file path to `output` (`.csv`, `.tsv`, `.parquet`, `.ipc`, or `.ndjson`); the function writes the file and still returns the DataFrame.

## Documentation

- [Metrics reference](https://github.com/xiyanzhou/scisci/blob/main/docs/metrics.md): definitions, formulas, parameters, and output columns for all indicators.
- [Networks reference](https://github.com/xiyanzhou/scisci/blob/main/docs/networks.md): building citation, co-authorship, co-citation, and trajectory graphs and measuring their structure.
- [llms.txt](https://raw.githubusercontent.com/xiyanzhou/scisci/main/llms.txt): concise index and API signature map for LLMs and coding agents.
- [llms-full.txt](https://raw.githubusercontent.com/xiyanzhou/scisci/main/llms-full.txt): complete single-file Markdown reference for LLMs.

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
