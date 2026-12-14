# Networks & Graph Topology Reference

`scisci` implements all network constructors, sparse matrix normalizers, spectral centrality solvers, community detectors, and structural topology algorithms in pure Rust (`crates/scisci-core/src/graph/`, `#![deny(unsafe_code)]`) over flat `u32` CSR/CSC arrays, bridged zero-copy into Python via Arrow (`scisci._core`). Trajectory edge lists compile directly in streaming Polars.

---

## 1. Core Sparse Graph Primitives (`graph::csr`)

| Type | Layout | Key Operations |
| :--- | :--- | :--- |
| `CsrGraph` | `offsets: Vec<u64>`, `targets: Vec<NodeId>` (`4 B/edge`, sorted & deduplicated) | `from_edges`, `from_rectangular_edges`, `transpose` ($O(V+E)$), `remove_self_loops`, `symmetrize`, `induced_subgraph`, `out_degrees`, `in_degrees`, `common_neighbors_count`, `to_weighted` |
| `WeightedCsr` | `offsets: Vec<u64>`, `targets: Vec<NodeId>`, `weights: Vec<f64>` (`12 B/edge`, duplicate edges summed) | `from_edges`, `from_triplets`, `transpose`, `row_strengths`, `col_strengths`, `symmetrize_average` ($\frac{1}{2}(A+A^T)$), `threshold_network`, `eliminate_zeros`, `remove_diagonal`, `induced_subgraph` |
| `BipartiteGraph` | Dual CSR + CSC (`rows_to_cols` + `cols_to_rows`) with optional aligned edge weights | `from_unweighted_edges`, `from_weighted_edges`, `row_neighbors`, `col_neighbors`, `row_degree`, `col_degree` |

Empty filtered inputs always return a valid empty `(0, 0)` CSR graph rather than raising shape errors (fixing legacy `pyscisci` `spsparse.coo_matrix()` `TypeError` crashes).

---

## 2. Network Builders (`graph::projection`)

All bipartite projections deduplicate input incidences, sort node indices deterministically, and suppress diagonal self-loops by default (`remove_diagonal: true`).

### 2.1 Directed Citation Network (`citation_network`, `citation_subgraph`, `citation_network_temporal`)
- Builds directed CSR `citing -> cited` from `paper_refs`.
- **Self-loop & author self-citation filtering**:
  - `remove_self_loops: bool = true` drops `(u, u)`.
  - `remove_author_self_citations: bool = false` drops `(u, v)` whenever `has_intersection(authors(u), authors(v))` is true (using adaptive merge/gallop intersection on the `paper_authors` CSR).
- **Focus constraints** (`CitationFocusConstraint` with optional `focus_nodes`):
  - `Full`: retain all edges.
  - `Induced`: retain `(u, v)` iff $u \in F \land v \in F$.
  - `Citing`: retain `(u, v)` iff $u \in F$.
  - `Cited`: retain `(u, v)` iff $v \in F$.
  - `Ego`: retain `(u, v)` iff $u \in F \lor v \in F$.
- **Temporal slicing**: `citation_network_temporal` partitions edges by citing paper publication year (`i16`, skipping `MISSING_YEAR`) into `Vec<TemporalCsrGraph>` sharing the global node space.

### 2.2 Bipartite Projections (`coauthorship_network`, `cocitation_network`, `cociting_network`)
Powered by work-balanced parallel Gustavson SpGEMM (`spgemm`, `project_rows`, `project_cols`) computing $W = B D B^T$ (or $B^T D B$) with:
- **Bridge weighting (`ProjectionWeighting`)**:
  - `Count` (default): $\omega(c) = 1$ (raw shared-bridge count).
  - `NewmanFractional`: Newman (2001) fractional co-authorship $\omega(c) = 1 / (k_c - 1)$ for $k_c > 1$ (`0.0` for solo bridges).
  - `InverseDegree`: $\omega(c) = 1 / k_c$ for $k_c > 0$.
- **Hyper-bridge guard**: `max_bridge_degree: Option<usize>` skips ultra-high-degree bridges (e.g., 3,000-author consortia) to prevent dense clique blowup.
- **Focus constraints (`FocusConstraint`)**:

| `FocusConstraint` | `coauthorship_network` (`author × paper`) | `cocitation_network` (`cited × citing`) | `cociting_network` / bibliographic coupling (`cited × citing`) |
| :--- | :--- | :--- | :--- |
| `Full` | All authors | All cited papers | All citing papers |
| `Subset` | Induced subgraph on focus authors (`authors`) | Induced subgraph on focus cited papers (`cited`) | Induced subgraph on focus citing papers (`citing`) |
| `Bridge` | All authors sharing focus authors' papers (`publications`) | All references of papers citing $\ge 1$ focus paper (`egocited`) | All papers sharing references with focus papers (`egociting`) |
| `Ego` | 1-hop co-author ego network + 2nd-order ties between alters (`ego`) | 1-hop co-citation ego network + alter ties | 1-hop coupling ego network + alter ties |
| `BridgeSubset` | Restrict bridges to focus papers | Restrict bridges to focus citing papers (`citing`) | Restrict bridges to focus cited papers (`cited`) |

- **Temporal projections**: `coauthorship_network_temporal` (by paper year), `cocitation_network_temporal` (by citing year), and `cociting_network_temporal` (by citing year — fixing legacy `pyscisci` silently ignoring `temporal=True`) return `Vec<TemporalNetwork>` over the shared global node ID space.

### 2.3 Career / Institutional Trajectory Network (Polars)
Constructed lazily in Polars over `(author_id, year, affiliation_id)` (or any `(entity, time, state)` triple): drop nulls, sort by `(entity, time, state)`, collapse consecutive identical states per entity (preserving later returns to a prior institution), and emit directed transition edges `(entity, time, state, next_state, next_time)` (fixing legacy `pyscisci` `KeyError` tuple indexing).

---

## 3. Backbone Extraction, Normalization & Thresholding (`graph::backbone`)

All operations run in $O(\text{nnz})$ time and $O(\text{nnz} + N)$ memory directly on `WeightedCsr` with zero dense matrix materialization.

### 3.1 Multiscale Disparity Backbone (`extract_multiscale_backbone`)
- **Citation**: Serrano, Boguñá & Vespignani (2009 *PNAS* 106:6483).
- **Formula**: For positive weights $w_{ij} > 0$, row strength $s_i = \sum_j w_{ij}$, positive degree $k_i = |\{j : w_{ij} > 0\}|$, and normalized weight $p_{ij} = w_{ij} / s_i$:
  $$\alpha_{ij} = (1 - p_{ij})^{k_i - 1} = \exp\!\big((k_i - 1) \ln(1 - p_{ij})\big) \qquad (k_i > 1)$$
  Evaluated via `ln_1p` for numerical accuracy on high-degree hubs.
- **Modes (`BackboneConfig`)**:
  - `undirected = false` (default): keep $(i, j)$ iff $k_i > 1 \land \alpha_{ij} < \alpha$.
  - `undirected = true` (Serrano 2009 undirected networks): keep $\{i, j\}$ iff $(k_i > 1 \land \alpha_{ij} < \alpha) \lor (k_j > 1 \land \alpha_{ji} < \alpha)$.
  - `keep_degree1 = false` (optional `true` preserves pendant edges with $k = 1$).
- **Legacy fixes**: Eliminates `pyscisci`'s duplicate implementations, 1-nnz `.squeeze()` crash, and un-summed COO duplicate degree inflation.

### 3.2 Schubert-Glänzel Normalization (`schubert_glanzel_normalization`)
- **Citation**: Schubert & Glänzel (2006 *Scientometrics* 69:409).
- **Formula**: With row sums $r_i$, column sums $c_j$, and grand total $T = \sum_{i,j} A_{ij}$, each nonzero entry is scaled in place:
  $$M_{ij} = \frac{A_{ij} / r_i}{c_j / (T - r_i)} = \frac{A_{ij} (T - r_i)}{r_i c_j}$$
  Guarded cleanly to `0.0` when $r_i = 0$, $c_j = 0$, or $T = r_i$.
- **Legacy fixes**: Fixes `pyscisci`'s missing `normalize` import (`NameError`) and eliminates $O(N^2)$ dense matrix allocation.

### 3.3 Edge Weight Thresholding (`threshold_network`)
- Compacts a `WeightedCsr` in $O(\text{nnz})$ keeping entries with $w_{ij} > \tau$ (`inclusive = false`, default) or $w_{ij} \ge \tau$ (`inclusive = true`).

---

## 4. Spectral Centrality, Connectivity & Community Detection

### 4.1 Sparse PageRank (`sparse_pagerank`, `sparse_pagerank_with_csc`, `sparse_pagerank_unweighted`)
- **Formula**: Row-normalized transition matrix $Q_{ij} = A_{ij} / s_i^{\text{out}}$, dangling set $D = \{i : s_i^{\text{out}} = 0\}$, damping $\alpha = 0.85$, L1-normalized personalization $\mathbf{p}$ and dangling redistribution $\mathbf{d}$ (default uniform $1/N$):
  $$\mathbf{x}^{(t+1)} = \alpha \left((\mathbf{x}^{(t)})^T Q + \Big(\sum_{i \in D} x_i^{(t)}\Big)\mathbf{d}\right) + (1 - \alpha)\mathbf{p}$$
- **Engine**: Lock-free Rayon pull-based CSC SpMV dividing by precomputed `inv_out_strength` on the fly (zero normalized matrix copy).
- **Legacy fixes**: Fixes `pyscisci`'s catastrophic `err < N * tol` bug (which halted on iteration 1 for large graphs!) by defaulting to scale-invariant $\|\mathbf{x}^{(t+1)} - \mathbf{x}^{(t)}\|_1 < \text{tol}$ (`tol_scaled_by_n = false`). Always returns `CentralityResult { scores, converged, iterations }` instead of `None` on non-convergence.

### 4.2 Shifted Eigenvector Centrality (`sparse_eigenvector_centrality`, `*_with_csc`, `*_unweighted`)
- **Formula**: Left principal eigenvector $\mathbf{x}^T A = \lambda_1 \mathbf{x}^T$, L2-normalized per step (`x /= ||x||_2`, returning zeros if norm $= 0$).
- **Legacy fixes**: Legacy `pyscisci` commented `"iterate with (A + I)"` and then immediately overwrote `x = xlast * adjmat`, causing oscillation on bipartite and periodic graphs! `scisci` defaults to `shift = true`, iterating $\mathbf{x} \leftarrow \mathbf{x}^T (A + I)$ (identical eigenvectors, strictly positive shifted eigenvalues), with scale-invariant L1 convergence and structured `CentralityResult`.

### 4.3 Connected Components & LCC (`connected_components`, `largest_connected_component`)
- **`ConnectionMode::Weak`** (default): Iterative Union-Find with path compression + union by rank ($O((V + E)\,\alpha(V))$, zero recursion stack overflow).
- **`ConnectionMode::Strong`**: Iterative Tarjan SCC ($O(V + E)$, explicit stack, zero stack overflow on deep citation chains).
- Component labels and LCC ties are broken deterministically by smallest minimum vertex ID.

### 4.4 Deterministic Louvain Modularity Optimization (`louvain`, `louvain_unweighted`, `modularity`)
- **Citation**: Blondel, Guillaume, Lambiotte & Lefebvre (2008 *J. Stat. Mech.* P10008).
- **Formula**: Maximizes Reichardt-Bornholdt modularity with configurable resolution $\gamma \ge 0$ (default `1.0`):
  $$Q = \frac{1}{2m} \sum_{i,j} \left(A_{ij} - \gamma \frac{k_i k_j}{2m}\right) \delta(c_i, c_j)$$
- Automatically symmetrizes asymmetric inputs as $\frac{1}{2}(A + A^T)$, preserves exact modularity across hierarchical coarsening levels, uses an inline seeded SplitMix64 shuffle (`seed: Option<u64>`, ascending vertex order when `None`), and renumbers communities deterministically by each community's smallest member ID.

---

## 5. Structural Network Topology (`graph::topology`)

All topology kernels automatically remove self-loops and symmetrize directed inputs.

### 5.1 Burt's Structural Holes (`structural_holes`, `structural_holes_unweighted`)
- **Citations**: Burt (1992 *Structural Holes*); Burt (2004 *American Journal of Sociology* 110:349); Borgatti (1997).
- **Formula**: With symmetrized mutual tie weight $z_{uv} = w_{uv} + w_{vu}$ (scaled cleanly via $\frac{1}{2}(A + A^T)$, preserving exact scale-invariant ratios), neighbor set $N(i) = \{j \ne i : z_{ij} > 0\}$, degree $k_i = |N(i)|$, $Z_i = \sum_{u \in N(i)} z_{iu}$:
  $$p_{ij} = \frac{z_{ij}}{Z_i}, \qquad m_{jq} = \frac{z_{jq}}{\max_{u \in N(j)} z_{ju}}$$
  - **Network Constraint**: $C_i = \sum_{j \in N(i)} \left(p_{ij} + \sum_{q \in N(i) \cap N(j)} p_{iq}\, p_{qj}\right)^2$ *(exact Burt 1992 formula using $p_{qj}$; yields $C_i = 9/8 = 1.125$ on unweighted $K_3$ and $25/27$ on $K_4$)*.
  - **Effective Size**: $E_i = \sum_{j \in N(i)} \left(1 - \sum_{q \in N(i) \cap N(j)} p_{iq}\, m_{jq}\right)$ *(unweighted fast path uses Borgatti's exact identity $E_i = k_i - 2 t_i / k_i$)*.
  - **Efficiency**: $\text{Eff}_i = E_i / k_i \in (0, 1]$.
- **Edge Cases**: Isolated nodes ($k_i = 0$) return `NaN` (`null` in Python), matching NetworkX; pendant nodes ($k_i = 1$) return `1.0` for all three metrics. Parallelized via Rayon with adaptive merge/gallop intersection in $O(\sum_u d_u^2)$ and zero inner-loop heap allocations.

### 5.2 Local & Global Clustering Coefficient (`clustering_coefficient`, `clustering_coefficient_with_config`)
- **Citations**: Watts & Strogatz (1998 *Nature* 393:440); Newman (2003 *SIAM Review*); Chiba & Nishizeki (1985 *SIAM J. Comput.*).
- **Formula**: Let $t_u$ be exact triangles incident to vertex $u$ ($\sum_u t_u = 3 T_{\text{total}}$):
  - **Local**: $C_{\text{local}}(u) = \frac{2 t_u}{k_u (k_u - 1)}$ for $k_u \ge 2$; `0.0` for $k_u < 2$ when `zero_if_lt2 = true` (default) or `NaN` when `false`.
  - **Global Transitivity**: $C_{\text{global}} = \frac{\sum_u t_u}{\sum_u \binom{k_u}{2}}$ (`0.0` if zero wedges).
  - **Average**: Emits both `average_clustering` and `average_clustering_deg_ge2`.
- **Engine**: Degree-oriented Chiba-Nishizeki DAG $G^+$ ($u \prec v \iff (k_u, u) < (k_v, v)$) with adaptive merge/gallop intersection running in $O(E \cdot \alpha(G)) \le O(E^{3/2})$.

### 5.3 $k$-Core Decomposition (`k_core_decomposition`)
- **Citations**: Batagelj & Zaveršnik (2003); Kitsak et al. (2010 *Nature Physics* 6:888).
- **Formula**: Computes each node's $k$-shell coreness $k_s(v)$ (largest $k$ such that $v$ lies in the maximal induced subgraph of minimum degree $\ge k$) and graph degeneracy `max_core` $= \max_v k_s(v)$.
- **Engine**: Exact $O(V + E)$ Batagelj-Zaveršnik bucket-sort peeling (`deg`, `vert`, `pos`, `bin` in $16V$ bytes RAM, zero heaps, zero recursion). Isolated nodes receive core `0`.
