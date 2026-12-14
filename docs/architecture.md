# Architecture & Performance Engineering

`scisci` is a general-purpose, zero-adapter Science of Science analytics engine designed to run billion-edge bibliometric workloads (OpenAlex, SciSciNet-v2, Semantic Scholar, Web of Science, or arbitrary custom tables) on a single workstation with minimal RAM and zero brittle source-specific parsers.

---

## 1. Three-Layer Zero-Adapter Architecture

Rather than re-implementing a table engine or maintaining fragile dataset-specific adapters, `scisci` splits responsibilities cleanly across three thin layers:

```mermaid
flowchart TB
    subgraph L3["Layer 3: Python Analytics & Lazy Query Layer (python/scisci)"]
        DS["Dataset & TableSpec\n(Parquet / Arrow IPC / CSV / TSV / NDJSON / LazyFrame)"]
        FLT["Composable Filter AST\n(year, doc_type, field, source, expr -> Parquet pushdown)"]
        PM["Streaming Polars Metrics\n(Hit series, MNCS, Ref Age, Team Age, JIF, RCR regression)"]
    end

    subgraph L2["Layer 2: Zero-Copy Arrow Bridge (crates/scisci-py)"]
        BRIDGE["PyO3 abi3-py311 + pyo3-arrow\n(Arrow C Data Interface, Utf8View/Int IDs,\nFixedSizeList embeddings, py.detach GIL release)"]
    end

    subgraph L1["Layer 1: Pure Rust Core Engine (crates/scisci-core)"]
        ID["IdInterner\n(Dense u32 NodeId, 3-tier fast path)"]
        CSR["Flat CSR/CSC & Bipartite Graphs\n(4 B/edge targets, u64 offsets, SpGEMM)"]
        KERN["Parallel Scientometric Kernels\n(Disruption, Team Freshness, Geo, Embeddings,\nNovelty, Exact DP HotStreak, WSB LM, Factored 3-SpMV)"]
    end

    DS --> FLT --> PM
    PM -->|"__arrow_c_stream__ / zero-copy"| BRIDGE
    BRIDGE -->|"borrowed slices + GIL released"| ID
    ID --> CSR --> KERN
    KERN -->|"Arrow RecordBatch / PyTable"| BRIDGE
    BRIDGE -->|"pl.DataFrame(py_table)"| PM
```

### Minimal Dependency Footprint

`scisci-core` has `#![deny(unsafe_code)]` and **only three direct dependencies**:

| Dependency | Role |
| :--- | :--- |
| `rayon` | Work-stealing data parallelism across focus papers, authors, venues, and SpMV chunks |
| `rustc-hash` | Non-cryptographic `FxHashMap` / `FxHashSet` for integer-keyed sparse accumulators and co-occurrence maps |
| `thiserror` | Structured `ScisciError` diagnostics |

There are **zero** RNG crates (deterministic SplitMix64 + Xoshiro256++ with Lemire rejection sampling is implemented inline), **zero** linear-algebra/optimization crates (3x3 Cholesky/Levenberg-Marquardt and Kummer/Lentz `erf`/`erfc` are implemented inline), and **zero** XML/JSON/Parquet parser crates in `scisci-core`. Polars handles all file scanning, compression, predicate/projection pushdown, joins, group-bys, and streaming out-of-core execution.

---

## 2. Compact `u32` ID Interning (`IdInterner`)

Scientometric graphs routinely span 100M–300M papers and authors. Storing string identifiers (`"W2741809807"`, DOIs, or SHA hashes) directly inside edge lists multiplies RAM usage by 4x–10x and destroys CPU cache locality.

`scisci_core::IdInterner` maps arbitrary external identifiers to dense contiguous `NodeId = u32` (`4 bytes/node`, supporting up to `4,294,967,294` unique nodes with `INVALID_NODE_ID = u32::MAX`) via three progressive fast paths:

1. **Zero-hash lazy direct array (`0..direct_limit`)**: Default `direct_limit = 262,144` (max 1 MiB). Latches onto the first numeric or single-prefix ID stream (`0..` or `W0..`) and grows lazily only up to the largest in-range ID seen. Sparse 10-digit OpenAlex IDs incur zero direct-array allocation.
2. **Bit-packed inline `FxHashMap<u64, NodeId>` (zero `String` allocations)**: Plain integers (`<= 56` bits) and OpenAlex-style prefix+digits IDs (`W...`, `A...`, `I...`, `S...`, `C...`, `T...`, `F...`, automatically stripping `https://openalex.org/` via `strip_openalex_url`) are bit-packed as `(prefix_code << 56) | numeric_id`. Every OpenAlex paper ID occupies a single `u64` key with zero heap string allocations.
3. **Packed UTF-8 byte arena**: Arbitrary strings (DOIs, WoS UIDs, Semantic Scholar hashes, or leading-zero strings like `"00123"`) are appended to one contiguous byte buffer so roundtripping is 100% lossless while avoiding per-string allocator overhead.

Reverse lookup (`resolve`) uses a single compact 8-byte tagged `u64` per node (encoding inline numeric/prefixed values directly or `(offset, len)` into the arena). Read-only batch lookups (`get_u64_slice_par`, `get_str_slice_par`) parallelize across Rayon threads with zero locks.

---

## 3. Flat CSR/CSC Graphs & Adaptive Set Intersection

All graph primitives in `crates/scisci-core/src/graph/csr.rs` (`CsrGraph`, `WeightedCsr`, `BipartiteGraph`) use flat contiguous arrays:

- **`offsets: Vec<u64>`**: `8 * (V + 1)` bytes, supporting **more than 4 billion directed edges** while keeping node IDs compact.
- **`targets: Vec<NodeId>`**: `4 * E` bytes (`u32`), sorted strictly ascending and deduplicated per row.
- **`weights: Vec<f64>`** (in `WeightedCsr`): `8 * E` bytes.
- **Per-node publication years (`&[i16]`)**: `2 * V` bytes (`MISSING_YEAR = i16::MIN`), covering calendar years `-32767..=32767` in a fraction of an L3 cache line.

### $O(V + E)$ Counting-Sort Build & Transpose

`CsrGraph::from_edges` and `CsrGraph::transpose` execute in linear $O(V + E)$ time via two-pass counting sort (degree histogram -> prefix sum -> scatter -> parallel per-row sort + deduplication when $E \ge 65,536$). No intermediate `Vec<Vec<NodeId>>` adjacency lists are ever created.

### Adaptive Merge / Galloping Intersection

Citation networks exhibit extreme heavy tails: comparing a typical paper's 20 references against a classic paper's 50,000 citations is poorly served by a pure two-pointer merge. `intersect_count` and `has_intersection` apply:

1. **O(1) bounding-box rejection**: Immediately return `0` / `false` if `short.last() < long.first()` or `long.last() < short.first()`.
2. **Adaptive strategy switch** (`GALLOP_RATIO_THRESHOLD = 16`):
   - When `long.len() < 16 * short.len()`: branch-friendly linear two-pointer merge scan.
   - When `long.len() >= 16 * short.len()`: exponential galloping search (`1, 2, 4, 8, ...`) followed by binary `partition_point`, achieving $O(|A| \log(|B|/|A|))$.

---

## 4. Memory-Bounded Parallel Kernel Engineering

### 4.1 Generation-Stamped Disruption Scratch (`metrics::disruption`)

Computing Funk & Owen-Smith (2017) / Wu et al. (2019) / Bornmann et al. (2020) / Park et al. (2023) disruption requires tracking $C(p)$ and $U(p) = (\bigcup_{r \in R(p)} C(r)) \setminus \{p\}$ for millions of focal papers without inner-loop allocations or `O(N)` `memset` resets:

- **When $N \le 2,000,000$ (`DENSE_MARKER_MAX_NODES`)**: Each Rayon worker thread allocates a single reusable generation-stamped `Vec<u32>` (`4 * N` bytes/thread, plus a `u32` shared-reference counter array when `threshold_l > 1` or `nk_threshold > 1`). Starting the next focal paper increments a 32-bit generation counter in **$O(1)$** time—zero clearing work until wrap-around every $2^{32}$ papers.
- **When $N > 2,000,000$**: Automatically switches to a bounded thread-local `FxHashMap<NodeId, u32>` whose capacity is reset whenever it exceeds `SCRATCH_SHRINK_THRESHOLD = 262,144` (preventing a single mega-cited review from pinning gigabytes of RAM across threads).
- **Standalone `disruption_nok`**: When $n_k$ is not needed, bypasses $U(p)$ entirely and computes $s_p(c) = |R(c) \cap R(p)|$ directly via `intersect_count` for each $c \in C(p)$.

### 4.2 Work-Balanced Gustavson SpGEMM (`graph::projection`)

Bipartite projections (co-authorship $B D B^T$, co-citation, and bibliographic coupling) use parallel row-wise Gustavson SpGEMM (`spgemm`, `project_rows`, `project_cols`):

- **Work-balanced row chunking**: Instead of dividing rows equally (which causes severe tail latency on prolific authors or mega-cited papers), rows are partitioned by estimated multiply-accumulate FLOPs so every Rayon thread performs equal work.
- **Hybrid Sparse Accumulator (SPA)**: Uses a generation-stamped dense SPA when `num_cols <= 262,144` (`DENSE_SPA_MAX_COLS`) and a bounded `FxHashMap<NodeId, f64>` SPA above that threshold.
- **Hyper-bridge guard**: `max_bridge_degree` optionally skips hyper-authored consortia (e.g., 3,000-author CERN papers that would otherwise inject $4.5 \times 10^6$ clique edges into a co-authorship graph).

### 4.3 Factored 3-SpMV Diffusion of Scientific Credit (`metrics::credit`)

Radicchi et al. (2009) define an author-to-author citation matrix $W = B C B^T$, where $B_{a,p} = \mathbb{I}[a \in A(p)] / k_p$ and $C_{u,v} = \mathbb{I}[u \to v]$. Naive implementations materialize $W$ via a double join, exploding in $O(\sum_{u \to v} k_u k_v)$ memory (a single 3,000-author paper citing another 3,000-author paper produces 9 million author-pair rows!).

`diffusion_of_scientific_credit` **never materializes $W$**. Instead, it evaluates the exact PageRank power iteration via three linear-size sparse matrix-vector products per iteration:

1. Precompute author out-strengths once: $\mathbf{s}^{\text{out}} = B (C \mathbf{1}_{\text{authored}})$.
2. Each iteration $t$:
   - $\mathbf{u} = B^T (\mathbf{x}^{(t)} \oslash \mathbf{s}^{\text{out}})$ — project author mass onto citing papers ($O(|PAA|)$).
   - $\mathbf{v} = C^T \mathbf{u}$ — push mass along citation edges ($O(|E|)$).
   - $\mathbf{y} = B \mathbf{v}$ — distribute credit back to cited papers' authors ($O(|PAA|)$).

This matches materialized $W$ to IEEE-754 machine precision while keeping RAM and per-iteration runtime strictly **$O(|E| + |PAA|)$**.

### 4.4 $O(|PAA|)$-RAM Team Freshness (`metrics::team`)

Computing Zeng et al. (2021) team freshness naively builds a historical co-authorship pair table of size $O(\sum_p \binom{k_p}{2})$, which easily overflows RAM on large corpora. `team_freshness` builds a single compact author-to-papers CSR of size $|PAA|$, packing each entry into one order-preserving `u64`:

```text
packed_key = (((year as u16) ^ 0x8000) << 32) | (paper_id as u64)
```

For each focal paper $p$ (in parallel via Rayon):
1. Slice each teammate's sorted history to strictly prior papers via binary `partition_point` ($O(\log d_a)$).
2. Count prior shared papers for each pair $\{u, v\} \subset A(p)$ via adaptive merge/galloping `intersect_count_u64`.
3. Reuse per-thread scratch vectors (`prior_ranges`, `has_repeat`) for zero inner-loop heap allocations.

Total memory is strictly **$O(|PAA|)$** (`~12 bytes` per authorship record).

### 4.5 Safe 4-Way Auto-Vectorized Embedding Kernels (`metrics::embedding`)

Under `#![deny(unsafe_code)]`, `scisci-core` achieves near-peak SIMD throughput for `f32` and `f64` embedding workloads:

- **One-time parallel L2 pre-normalization**: `NormalizedEmbeddings::from_slice` normalizes all valid rows once into unit vectors, flagging zero-norm or non-finite rows in a compact validity bitmap.
- **4-way unrolled accumulation**: `EmbeddingFloat::{normalize_row, dot_f64, dot_with_f64_vec, add_into_f64, sub_from_f64}` split slices with `as_chunks::<4>()` and maintain four independent `f64` accumulators `(s0, s1, s2, s3)`. Breaking the loop-carried floating-point dependency chain allows LLVM (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`) to emit AVX2/AVX-512/NEON FMA instructions with zero `unsafe` blocks and full `f64` numerical stability.
- **$O(md)$ exact mean novelty & dispersion shortcut**: Rather than evaluating $\binom{m}{2}$ pairwise dot products when only mean pairwise cosine distance is required (Shibayama `mean_only = true`, or `citing_semantic_dispersion`), the engine uses the exact algebraic identity:
  $$1 - \frac{\|\sum_{a=1}^m \hat{\mathbf{e}}_a\|_2^2 - m}{m(m - 1)}$$
- **$O(L \cdot d)$ sliding-window semantic pivot**: Maintains a running `f64` centroid sum vector, adding entering papers and subtracting expiring papers in $O(d)$ per paper and periodically re-summing every `RESUM_INTERVAL = 64` removals to prevent floating-point cancellation drift.

### 4.6 Exact Dynamic Programming, Analytical LM, & Closed-Form Breakpoint Solvers (`metrics::trajectory`)

- **`career_hotstreak` (Liu et al. 2018)**: Replaces $O(M^4)$ brute-force search with prefix sums $P_1, P_2$ ($O(1)$ interval SSE evaluation). Solves $k = 1$ exactly in $O(M^2)$. For $k \ge 2$ with shared baseline $\gamma_0$, exploits the exact parametric decomposition
  $$\text{SSE}(\gamma_0; S_1, \dots, S_k) = \sum_{t=0}^{M-1}(y_t - \gamma_0)^2 - \sum_{j=1}^{k} n_j (\bar{y}_{S_j} - \gamma_0)^2$$
  reducing each fixed-$\gamma_0$ subproblem to an exact 1D dynamic program in $O(k M^2)$, wrapped in a coarse baseline grid + alternating refinement ($\gamma_0 \leftarrow \bar{y}_{S_0}$) + Brent polishing.
- **`longterm_impact` (Wang, Song & Barabási 2013)**: Solves WSB nonlinear least squares with a pure-Rust bounded analytical $3 \times 3$ Levenberg-Marquardt optimizer (multi-start initialization, log-parameterized $\lambda = e^{\theta_1} \in (0, 20]$ and $\sigma = e^{\theta_3} \in [10^{-3}, 20]$, closed-form analytical Jacobian using pure-Rust IEEE-754-accurate `erf`/`erfc`).
- **`yearly_productivity_trajectory` (Way et al. 2017)**: Uses prefix sums of $(1, x, x^2, y, xy, y^2)$ to solve the exact $3 \times 3$ normal equations for any candidate breakpoint $t_{\text{break}}$ in **$O(1)$**, sweeping all $n - 1$ inter-year intervals to locate the provably global minimum in $O(n)$ per author.

### 4.7 Exact Sparse Novelty & Graph Topology (`metrics::novelty`, `graph::topology`, `graph::centrality`)

- **Sparse Uzzi / Lee / Wang Novelty**: Tracks only observed unordered journal pairs `(min << 32) | max` in `FxHashMap`, cutting memory from $O(J^2)$ (over 545 GB dense on OpenAlex's 261k journals!) to $O(\text{nnz}(O_y))$. Weighted linear-interpolation quantiles score papers without materializing $\binom{r_p}{2}$ pairs.
- **Pull-Based Lock-Free CSC SpMV**: `sparse_pagerank` and `sparse_eigenvector_centrality` pull across incoming CSC rows in parallel via Rayon—each output slot `next[j]` is written by a single thread with zero atomics and zero matrix normalization copies.
- **Chiba-Nishizeki Clustering & Batagelj-Zaveršnik $k$-Core**: Degree-oriented DAG triangle counting runs in $O(E \cdot \alpha(G)) \le O(E^{3/2})$ with lock-free atomic counters; $k$-core uses exact $O(V + E)$ linear-time bucket sorting in $16V$ bytes of RAM with zero heap queues or recursion.

---

## 5. Polars Streaming & Arrow C Data Interface Zero-Copy Bridge

### Lazy `Dataset` & Predicate Pushdown (`python/scisci/dataset.py`)

`Dataset` wraps arbitrary Parquet/IPC/CSV/TSV/NDJSON paths, globs, directories, Polars `LazyFrame`/`DataFrame`, or `pyarrow.Table`/`Dataset` via `TableSpec`. Every transformation stays lazy:

- **Pre-cast Parquet predicate pushdown**: When a `Filter` AST references columns whose raw Parquet dtypes belong to the same family as the mapped canonical dtypes, `Dataset` rewrites the filter onto raw column names and pushes it *below* `ColumnMapping` casts—allowing Polars to prune Parquet row groups before reading bytes from disk.
- **Semi-join propagation**: Filtering `papers` lazily propagates via semi-joins to `paper_refs`, `paper_authors`, `paper_fields`, `paper_sources`, and `paper_embeddings` without materializing intermediate ID lists.
- **Streaming out-of-core execution**: Eager Python metrics execute via `collect(engine="streaming")`, and `Dataset.materialize(...)` streams directly to ZSTD-compressed Parquet via `sink_parquet`.

### Zero-Copy Arrow PyCapsule Contract (`crates/scisci-py`)

- **Polars 2.2+ compatibility**: Polars 2.x exposes `__arrow_c_stream__` and exports strings as Arrow `Utf8View` (`StringViewArray`). `scisci-py` consumes `pyo3_arrow::input::{AnyArray, AnyRecordBatch}`, transparently interning `Utf8View`, `Utf8`, `LargeUtf8`, `Int32`, `UInt32`, `Int64`, and `UInt64` ID columns and restoring the exact original Arrow ID type on output.
- **Zero-copy embeddings**: Polars `pl.Array(pl.Float32/Float64, d)` maps to Arrow `FixedSizeList`, whose child `PrimitiveArray` is one contiguous flat buffer—borrowed directly as `&[f32]` / `&[f64]` with zero copies. Variable `pl.List` columns are supported automatically via a verified flat packing fallback.
- **GIL release & clean nulls**: All Rayon kernels run inside `py.detach(|| ...)` so Python threads stay responsive. Internal `f64::NAN` sentinels are mapped cleanly to Arrow validity bitmaps (`null` in Polars) on export.

---

## 6. Memory Footprint Budget (100M Papers / 1B Citation Edges)

The compact `u32`/`u64`/`i16` representations allow billion-edge corpora to fit comfortably on a single high-memory research server:

| Structure | Representation | Bytes per Unit | 100M Nodes / 1B Edges |
| :--- | :--- | :--- | ---: |
| `IdInterner` (OpenAlex `W...` IDs) | Bit-packed `u64` `FxHashMap` + 8 B reverse tag | ~24 B / node | ~2.4 GB |
| `out_refs` (`CsrGraph`) | `Vec<u64>` offsets + `Vec<u32>` targets | 8 B / node + 4 B / edge | ~4.8 GB |
| `in_cites` (`CsrGraph`) | `Vec<u64>` offsets + `Vec<u32>` targets | 8 B / node + 4 B / edge | ~4.8 GB |
| Publication years (`&[i16]`) | Flat signed 16-bit slice | 2 B / node | ~0.2 GB |
| `team_freshness` CSR (`350M` PAA) | Packed `(year, paper_id)` `u64` + offsets | 8 B / PAA + 8 B / author | ~3.2 GB |
| 128-d `f32` `NormalizedEmbeddings` | Contiguous flat `Vec<f32>` + validity `Vec<bool>` | 513 B / paper | ~51.3 GB |
| **Dual citation graph + IDs + years** | **Total core citation index** | — | **~12.2 GB** |

For comparison, storing 1 billion directed citation edges as Python tuples or `pandas` 64-bit string DataFrames requires 80–160+ GB before running a single algorithm.
