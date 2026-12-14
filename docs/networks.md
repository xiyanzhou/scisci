# Networks

A citation table and an authorship table already describe a graph; the builders just make the edges explicit. Most builders emit a tidy edge list with `source`, `target`, and `weight` (plus `year` when you ask for temporal slices), and the analyzers read those names by default, so the output drops into any analyzer without a rename. `citation_network` is the exception: it keeps your own citing and cited column names.

## How a call looks

```python
import scisci

scisci.networks.coauthorship_network(
    "data/paper_authors.parquet",
    author_col="researcher_id",
    paper_col="work_id",
    weighting="newman",
    output="out/coauthor_edges.parquet",
)
```

Table arguments take the same inputs as the metrics: a path, a glob, a directory, a list of paths, a `pl.DataFrame`, a `pl.LazyFrame`, a `pyarrow.Table`, a `pyarrow.dataset.Dataset`, or a pandas table. `output=` writes the result and returns it, with the format taken from the suffix.

## Building the graph

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `citation_network` | Directed citing-to-cited edges, with self-loops and author self-citations dropped on request. | your citing and cited columns, plus `year` when sliced | `paper_refs`, plus `papers` for slicing and `paper_authors` for self-citation removal |
| `coauthorship_network` | Author pairs weighted by shared papers. `weighting="count"` counts papers, `"newman"` weights each paper by `1/(k-1)`, `"inverse_degree"` by `1/k`. | `source`, `target`, `weight`, plus `year` | `paper_authors`, plus `papers` for slicing |
| `cocitation_network` | Links pairs of cited papers that appear in the same reference list; the weight is how many papers cite both. | `source`, `target`, `weight`, plus `year` | `paper_refs`, plus `papers` |
| `cociting_network` | Links pairs of citing papers that share references (bibliographic coupling). | `source`, `target`, `weight`, plus `year` | `paper_refs`, plus `papers` |
| `project_bipartite` | One-mode projection of any two-column table. `mode="rows"` projects across rows, `"cols"` across columns, and `"coauthorship"`, `"cocitation"`, `"cociting"` apply the matching projection. | `source`, `target`, `weight`, plus `year` | any edge table, plus a `years` table for slicing |
| `trajectory_network` | Directed transitions between states in time order: an author moving between institutions, a paper changing topic. | `entity_col`, `state_col`, `next_state`, `next_time`; with `aggregate=True`, `source`, `target`, `weight` | ordered entity-time-state events |

Pass `papers` with `year_col` and set `temporal=True` on any builder to get one edge list per year. `focus_paper_ids` and `focus_author_ids` restrict the graph to a neighbourhood; `focus_constraint` decides whether the neighbourhood is the full edge set, an induced subgraph, or an ego network.

`trajectory_network` collapses consecutive identical states by default, so a stay of ten years in one place becomes a single node rather than ten self-transitions. Set `collapse_consecutive=False` to keep every observed state change.

## Filtering and rescaling weights

Raw projections are dense. These three functions thin them out or make weights comparable before you measure anything.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `threshold_network` | Keeps edges with `weight > threshold`, or `>=` with `inclusive=True`. | `source`, `target`, `weight` | edge table |
| `extract_multiscale_backbone` | Keeps edges that are statistically surprising given each node's other edge weights, using the disparity filter. | `source`, `target`, `weight` | edge table |
| `schubert_glanzel_normalization` | Rescales weights against how often each endpoint appears, giving relative association strength. | `source`, `target`, `weight` | edge table |

`extract_multiscale_backbone` takes `alpha=0.05` by default; lower values keep fewer edges. For an undirected graph such as co-authorship, set `undirected=True`.

## Centrality and brokerage

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `sparse_pagerank` | Random-walk importance over the directed graph. `personalization` biases the walk toward nodes you name; `return_meta=True` adds convergence details. | `node_id`, `score` | edge table, optional `nodes` |
| `sparse_eigenvector_centrality` | Importance from the principal eigenvector of the adjacency matrix. `shift=True` adds the identity so acyclic graphs still converge. | `node_id`, `score` | edge table, optional `nodes` |
| `structural_holes` | Burt's brokerage indicators per node: constraint, effective size, efficiency. | `node_id`, `constraint`, `effective_size`, `efficiency` | edge table, optional `nodes` |

`sparse_pagerank` returns `(df, meta)` when `return_meta=True`, where `meta` carries `converged` and `iterations`. Pass `personalization={"A": 1.0, "D": 3.0}` to rank nodes by proximity to a chosen set.

## Groups, cores, and connectivity

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `louvain_communities` | Modularity communities found level by level. `resolution` trades fewer, larger communities against more, smaller ones; `seed` makes a run repeatable. | `node_id`, `community_id` | edge table, optional `nodes` |
| `connected_components` | Component ID per node, weak or strong. | `node_id`, `component_id` | edge table, optional `nodes` |
| `largest_connected_component` | Nodes of the biggest component, or its induced edges with `return_edges=True`. | `node_id`, or `source`, `target`, `weight` | edge table, optional `nodes` |
| `k_core_decomposition` | Core number per node: the largest k for which the node survives k-core peeling. | `node_id`, `core_number` | edge table, optional `nodes` |
| `clustering_coefficient` | Local clustering and triangle counts per node, plus global transitivity when you ask for metadata. | `node_id`, `local_clustering`, `triangles` | edge table, optional `nodes` |

Each of these accepts `return_meta=True` and returns `(frame, meta)`. For `louvain_communities` the metadata carries `num_communities`, `modularity`, and `levels`; for `connected_components` it carries `num_components`; for `clustering_coefficient` it adds `global_transitivity` and the average clustering coefficients.

## A pipeline on disk

```python
import scisci

scisci.networks.coauthorship_network(
    "data/paper_authors.parquet",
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

ranks = scisci.networks.sparse_pagerank("out/backbone.parquet")
groups = scisci.networks.louvain_communities("out/backbone.parquet", resolution=1.0, seed=42)
```

No column names appear after the first call, because `source`, `target`, and `weight` are what the builder wrote.

## Node lists and vector inputs

Analyzers rank the nodes that appear in the edges. When some nodes have no edges, pass them explicitly so they are not dropped: `nodes="data/all_authors.parquet"` also accepts a list, a `pl.Series`, or a frame. The same holds for `personalization` and `initialization`, which take a mapping, a two-column frame, or a file path.

Solvers expose `tol` and `max_iter` when you need tighter or looser convergence, and `alpha` for PageRank damping.
