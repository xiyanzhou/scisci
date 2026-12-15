# Networks

`scisci.networks` builds research networks from citation, authorship, and mobility tables and computes network indicators on them. All 13 functions are also exported directly on `scisci` (for example `scisci.coauthor_net` or `scisci.networks.coauthor_net`). Network builders return an edge table (`source`, `target`, `weight`, plus `year` when sliced by year) that can be passed straight into any analyzer. `citation_net` keeps your citing and cited column names, and analyzers also recognize `citing_paper_id` and `cited_paper_id` automatically.

## Basic usage

```python
import scisci

scisci.coauthor_net(
    "data/paper_authors.csv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)
```

All table arguments accept file paths (`.csv`, `.tsv`, `.parquet`, `.ipc`, `.ndjson`, globs, or folders) as well as Polars, pandas, or PyArrow tables. To save the result to disk as well as returning it, pass a file path to `output`.

## Building networks

| Function | What it builds | Output columns | Tables needed |
| :--- | :--- | :--- | :--- |
| `citation_net` | Directed citing-to-cited paper graph, with optional self-loop and author self-citation removal. | `citing_col`, `cited_col` (plus `year_col` when temporal) | `paper_refs`, optional `papers` and `paper_authors` |
| `coauthor_net` | Weighted author collaboration graph (`"count"`, `"newman"` / `"newman_fractional"` for `1/(k-1)` as in [Newman](https://doi.org/10.1103/PhysRevE.64.016132), or `"inverse_degree"` for `1/k`). | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_authors`, optional `papers` |
| `cocitation_net` | Weighted co-citation graph ([Small](https://doi.org/10.1002/asi.4630240406)) linking cited papers that appear together in reference lists. | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_refs`, optional `papers` |
| `cociting_net` | Weighted bibliographic coupling graph ([Kessler](https://doi.org/10.1002/asi.5090140103)) linking citing papers that share references. | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_refs`, optional `papers` |
| `bipartite_proj` | One-mode weighted projection of any two-column table (`mode="rows"`, `"cols"`, `"coauthorship"`, `"cocitation"`, or `"cociting"`). | `source`, `target`, `weight` (plus `year_col` when temporal) | any edge table, optional `years` |
| `trajectory_net` | Directed transition graph from ordered entity-time-state records, such as author affiliation or topic mobility. | `entity_col`, `time_col`, `state_col`, `next_state`, `next_time` (or `source`, `target`, `weight` when `aggregate=True`) | entity-time-state table |

Pass `papers` with `year_col` (or set `temporal=True` when the edge table already has a year column) to produce yearly network slices. `focus_paper_ids`, `focus_author_ids`, and `focus_ids` restrict a network to a focal set, with `focus_constraint` selecting the full graph, induced subset, bridge-connected nodes, ego network, or focal bridges.

`trajectory_net` collapses consecutive identical states per entity by default, so staying at the same institution across consecutive years produces one state with no self-transitions. Set `collapse_consecutive=False` (and `allow_self_transitions=True` if needed) to keep every observed step.

## Filtering, centrality, and structure

| Function | What it computes | Output columns | References |
| :--- | :--- | :--- | :--- |
| `backbone` | Prunes or rescales weighted edges via `method="disparity"` (multiscale disparity filter at level `alpha=0.05`, `undirected=True` for symmetric graphs), `method="threshold"` (`weight > threshold` or `>=` when `inclusive=True`), or `method="schubert_glanzel"` ($M_{ij} = A_{ij}(T - r_i) / (r_i c_j)$). | `source_col`, `target_col`, `weight_col` | [Serrano et al.](https://doi.org/10.1073/pnas.0808904106), [Schubert & Glänzel](https://doi.org/10.1007/s11192-006-0160-7) |
| `centrality` | Node centrality via `method="pagerank"` (directed PageRank, damping `alpha=0.85`, optional `personalization` and `dangling` vectors) or `method="eigenvector"` (principal left eigenvector centrality; `shift=True` iterates on `A + I` so bipartite and periodic graphs converge). | `node_col`, `score` | [Brin & Page](https://doi.org/10.1016/S0169-7552%2898%2900110-X), [Bonacich](https://doi.org/10.1080/0022250X.1972.9989806) |
| `communities` | Multi-level Louvain modularity communities; `resolution` sets community granularity and `seed` makes runs repeatable. | `node_col`, `community_id` | [Blondel et al.](https://doi.org/10.1088/1742-5468/2008/10/P10008) |
| `k_core` | Node $k$-shell coreness: the largest $k$ for which a node remains in the maximal subgraph of minimum degree at least $k$. | `node_col`, `core_number` | [Seidman](https://doi.org/10.1016/0378-8733%2883%2990028-X) |
| `components` | Weakly (`mode="weak"`) or strongly (`mode="strong"`) connected components; set `largest_only=True` to return only the largest component's nodes (or its induced edges when `return_edges=True`). | `node_col`, `component_id` (or `node_col` / edge columns when `largest_only=True`) | |
| `clustering` | Node local clustering coefficients and triangle counts, plus global transitivity in metadata. | `node_col`, `local_clustering`, `triangles` | [Watts & Strogatz](https://doi.org/10.1038/30918) |
| `structural_holes` | Burt's brokerage indicators per node: network constraint, effective size, and efficiency (lower constraint and higher effective size reflect brokerage across disconnected neighbors). | `node_col`, `constraint`, `effective_size`, `efficiency` | [Burt](https://doi.org/10.1086/421787) |

Passing `return_meta=True` returns `(df, meta)` on the following analyzers:

- `centrality`: `converged`, `iterations`
- `communities`: `num_communities`, `modularity`, `levels`
- `components` (when `largest_only=False`): `num_components`
- `k_core`: `max_core`
- `clustering`: `global_transitivity`, `average_clustering`, `average_clustering_deg_ge2`

## Example workflow

```python
import scisci

scisci.coauthor_net(
    "data/paper_authors.tsv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)

scisci.backbone(
    "out/coauthor_edges.parquet",
    method="disparity",
    alpha=0.05,
    undirected=True,
    output="out/backbone.parquet",
)

ranks = scisci.centrality(
    "out/backbone.parquet",
    method="pagerank",
    output="out/pagerank.csv",
)
groups = scisci.communities(
    "out/backbone.parquet",
    resolution=1.0,
    seed=42,
    output="out/communities.csv",
)
```

Because `coauthor_net` writes `source`, `target`, and `weight`, the later calls need no column-name arguments.

## Isolated nodes and node vectors

By default, analyzers return scores only for nodes that appear in the edge table. Pass `nodes="data/all_authors.parquet"` (or a list or table of IDs) to include isolated nodes with no edges. For `centrality`, `personalization`, `initialization`, and `dangling` accept a dict, sequence, two-column table, or file path.
