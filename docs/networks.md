# Networks

`scisci.networks` builds bibliometric networks from citation, authorship, and mobility tables and computes network indicators on them. Network builders return an edge table (`source`, `target`, `weight`, plus `year` when sliced by year), which can be passed straight into any analyzer. `citation_network` keeps your citing and cited column names, and analyzers also recognize `citing_paper_id` and `cited_paper_id` automatically.

## Basic usage

```python
import scisci

scisci.networks.coauthorship_network(
    "data/paper_authors.csv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)
```

All table arguments accept file paths (`.csv`, `.tsv`, `.parquet`, `.ipc`, `.ndjson`, globs, or folders) as well as Polars, pandas, or PyArrow tables. Pass `output=` with a file path to save the result to disk while also returning it.

## Building networks

| Function | What it builds | Output columns | Tables needed |
| :--- | :--- | :--- | :--- |
| `citation_network` | Directed citing-to-cited paper graph, with optional self-loop and author self-citation removal. | `citing_col`, `cited_col` (plus `year_col` when temporal) | `paper_refs`, optional `papers` and `paper_authors` |
| `coauthorship_network` | Weighted author collaboration graph (`"count"`, `"newman"` / `"newman_fractional"` for `1/(k-1)`, or `"inverse_degree"` for `1/k`). | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_authors`, optional `papers` |
| `cocitation_network` | Weighted co-citation graph linking cited papers that appear together in reference lists. | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_refs`, optional `papers` |
| `cociting_network` | Weighted bibliographic coupling graph linking citing papers that share references. | `source`, `target`, `weight` (plus `year_col` when temporal) | `paper_refs`, optional `papers` |
| `project_bipartite` | One-mode weighted projection of any two-column table (`mode="rows"`, `"cols"`, `"coauthorship"`, `"cocitation"`, or `"cociting"`). | `source`, `target`, `weight` (plus `year_col` when temporal) | any edge table, optional `years` |
| `trajectory_network` | Directed transition graph from ordered entity-time-state records, such as author affiliation or topic mobility. | `entity_col`, `time_col`, `state_col`, `next_state`, `next_time` (or `source`, `target`, `weight` with `aggregate=True`) | entity-time-state table |

Pass `papers` with `year_col` (or set `temporal=True` when the edge table already has a year column) to produce yearly network slices. `focus_paper_ids`, `focus_author_ids`, and `focus_ids` restrict a network to a focal set, with `focus_constraint` selecting the full graph, induced subset, bridge-connected nodes, ego network, or focal bridges.

`trajectory_network` collapses consecutive identical states per entity by default, so staying at the same institution across consecutive years produces one state with no self-transitions. Set `collapse_consecutive=False` (and `allow_self_transitions=True` if needed) to keep every observed step.

## Filtering and normalizing edge weights

These three functions prune edges or rescale weights on dense projected networks.

| Function | What it computes | Output columns | Inputs |
| :--- | :--- | :--- | :--- |
| `threshold_network` | Keeps edges with `weight > threshold`, or `>=` when `inclusive=True`. | `source_col`, `target_col`, `weight_col` | weighted edge table |
| `extract_multiscale_backbone` | Disparity filter keeping edges whose local weight share is significant at level `alpha` (default `0.05`). | `source_col`, `target_col`, `weight_col` | weighted edge table |
| `schubert_glanzel_normalization` | Relative association strength normalization $M_{ij} = A_{ij}(T - r_i) / (r_i c_j)$ from row sums $r_i$, column sums $c_j$, and total weight $T$. | `source_col`, `target_col`, `weight_col` | weighted edge table |

Set `undirected=True` in `extract_multiscale_backbone` for symmetric networks such as co-authorship graphs so an edge is kept when it passes the disparity test from either endpoint.

## Centrality and brokerage

| Function | What it computes | Output columns | Inputs |
| :--- | :--- | :--- | :--- |
| `sparse_pagerank` | Directed PageRank with damping `alpha` (default `0.85`), optional `personalization` and `dangling` vectors. | `node_col`, `score` | edge table, optional `nodes` |
| `sparse_eigenvector_centrality` | Principal left eigenvector centrality (`shift=True` iterates on `A + I` so bipartite and periodic graphs converge). | `node_col`, `score` | edge table, optional `nodes` |
| `structural_holes` | Burt's brokerage indicators per node: network constraint, effective size, and efficiency (lower constraint and higher effective size reflect brokerage across disconnected neighbors). | `node_col`, `constraint`, `effective_size`, `efficiency` | edge table, optional `nodes` |

`sparse_pagerank` and `sparse_eigenvector_centrality` accept `tol`, `max_iter`, and `return_meta=True` (returning `(df, {"converged": bool, "iterations": int})`).

## Communities, cores, and connectivity

| Function | What it computes | Output columns | Inputs |
| :--- | :--- | :--- | :--- |
| `louvain_communities` | Multi-level Louvain modularity communities; `resolution` sets community granularity and `seed` makes runs repeatable. | `node_col`, `community_id` | edge table, optional `nodes` |
| `connected_components` | Weakly (`mode="weak"`) or strongly (`mode="strong"`) connected component IDs. | `node_col`, `component_id` | edge table, optional `nodes` |
| `largest_connected_component` | Nodes in the largest weak or strong component, or its induced edge table when `return_edges=True`. | `node_col` (or induced edge columns) | edge table, optional `nodes` |
| `k_core_decomposition` | Node $k$-shell coreness: the largest $k$ for which a node remains in the maximal subgraph of minimum degree at least $k$. | `node_col`, `core_number` | edge table, optional `nodes` |
| `clustering_coefficient` | Node local clustering coefficients and triangle counts, plus global transitivity in metadata. | `node_col`, `local_clustering`, `triangles` | edge table, optional `nodes` |

`louvain_communities`, `connected_components`, `k_core_decomposition`, and `clustering_coefficient` accept `return_meta=True` and return `(df, meta)`:

- `louvain_communities`: `num_communities`, `modularity`, `levels`
- `connected_components`: `num_components`
- `k_core_decomposition`: `max_core`
- `clustering_coefficient`: `global_transitivity`, `average_clustering`, `average_clustering_deg_ge2`

## Example workflow

```python
import scisci

scisci.networks.coauthorship_network(
    "data/paper_authors.tsv",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)

scisci.networks.extract_multiscale_backbone(
    "out/coauthor_edges.parquet",
    alpha=0.05,
    undirected=True,
    output="out/backbone.parquet",
)

ranks = scisci.networks.sparse_pagerank(
    "out/backbone.parquet",
    output="out/pagerank.csv",
)
groups = scisci.networks.louvain_communities(
    "out/backbone.parquet",
    resolution=1.0,
    seed=42,
    output="out/communities.csv",
)
```

Because `coauthorship_network` writes `source`, `target`, and `weight`, the later calls need no column-name arguments.

## Isolated nodes and node vectors

By default, analyzers return scores only for nodes that appear in the edge table. Pass `nodes="data/all_authors.parquet"` (or a list or table of IDs) to include isolated nodes with no edges. For `sparse_pagerank` and `sparse_eigenvector_centrality`, `personalization`, `initialization`, and `dangling` accept a dict, sequence, two-column table, or file path.
