//! Parallel Gustavson SpGEMM, bipartite network projections, and citation subgraph extraction.
//!
//! Covers all scientometric network constructors:
//! - General sparse matrix-matrix multiplication (`spgemm`)
//! - Bipartite projections (`project_rows`, `project_cols`) with optional fractional weighting,
//!   focus constraints (`Full`, `Subset`, `Bridge`, `Ego`, `BridgeSubset`), diagonal suppression,
//!   hyper-bridge guards, and temporal year slicing
//! - Convenience wrappers for `coauthorship_network`, `cocitation_network`, `cociting_network`,
//!   and `citation_network` (including author self-citation filtering)

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::graph::csr::{has_intersection, BipartiteGraph, CsrGraph, WeightedCsr};
use crate::{NodeId, Result, ScisciError};

/// Sentinel `i16` year value indicating a missing / unknown publication year.
///
/// Entries tagged with `MISSING_YEAR` are ignored during temporal network grouping.
pub const MISSING_YEAR: i16 = i16::MIN;

/// Maximum output column dimension for which thread-local dense generation-stamped SPAs are used.
/// Above this threshold, bounded-memory `FxHashMap` SPAs are used to avoid O(threads * N) RAM.
const DENSE_SPA_MAX_COLS: usize = 262_144;

/// Minimum estimated multiply-accumulate operations before Rayon parallelism is engaged.
const PAR_SPGEMM_FLOP_THRESHOLD: u64 = 16_384;

/// Bridge-degree weighting policy applied during bipartite projection $W = B D B^T$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProjectionWeighting {
    /// Standard unnormalized count projection ($\omega(c) = 1$).
    #[default]
    Count,
    /// Newman (2001) fractional co-authorship weighting ($\omega(c) = 1 / (k_c - 1)$ for $k_c > 1$,
    /// `0.0` otherwise).
    NewmanFractional,
    /// Inverse bridge-degree weighting ($\omega(c) = 1 / k_c$ for $k_c > 0$, `0.0` otherwise).
    InverseDegree,
}

impl ProjectionWeighting {
    /// Returns the scalar weight contributed by a bridge node of degree `deg`.
    #[inline]
    pub fn scale(self, deg: usize) -> f64 {
        match self {
            Self::Count => 1.0,
            Self::NewmanFractional => {
                if deg > 1 {
                    1.0 / ((deg - 1) as f64)
                } else {
                    0.0
                }
            }
            Self::InverseDegree => {
                if deg > 0 {
                    1.0 / (deg as f64)
                } else {
                    0.0
                }
            }
        }
    }
}

/// Focus-filtering constraint applied during bipartite projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusConstraint {
    /// Full projection over the entire bipartite graph (ignores `focus_nodes`).
    #[default]
    Full,
    /// Induced projection restricted strictly to `focus_nodes` (both endpoints in focus).
    /// Maps to `coauthorship` `'authors'`, `cocitation` `'cited'`, and `cociting` `'citing'`.
    Subset,
    /// Project through all bridge nodes incident to at least one focus node, linking all
    /// primary vertices connected to those bridges.
    /// Maps to `coauthorship` `'publications'`, `cocitation` `'egocited'`, and `cociting` `'egociting'`.
    Bridge,
    /// Induced projection on the 1-hop projected ego network of `focus_nodes`, including
    /// second-order edges between ego neighbors via non-focus bridges.
    /// Maps to `coauthorship` `'ego'`.
    Ego,
    /// Restrict projection exclusively to bridge nodes listed in `focus_nodes`.
    /// Maps to `cocitation` `'citing'` and `cociting` `'cited'`.
    BridgeSubset,
}

/// Configuration for bipartite projection (`project_rows`, `project_cols`, and wrappers).
#[derive(Debug, Clone)]
pub struct ProjectionConfig<'a> {
    /// Optional subset of focus node IDs (primary vertices for `Subset`/`Bridge`/`Ego`,
    /// or bridge vertices for `BridgeSubset`). When `None`, no focus filter is applied.
    pub focus_nodes: Option<&'a [NodeId]>,
    /// Focus constraint semantics when `focus_nodes` is `Some(_)`.
    pub focus_constraint: FocusConstraint,
    /// When `true` (default), diagonal entries `W[i, i]` are suppressed.
    pub remove_diagonal: bool,
    /// Weighting factor applied per bridging node.
    pub weighting: ProjectionWeighting,
    /// Optional maximum allowed bridge degree (e.g. `max_team_size` guard against hyper-authored
    /// papers). Bridges with degree strictly greater than this limit are skipped.
    pub max_bridge_degree: Option<usize>,
}

impl Default for ProjectionConfig<'_> {
    fn default() -> Self {
        Self {
            focus_nodes: None,
            focus_constraint: FocusConstraint::Full,
            remove_diagonal: true,
            weighting: ProjectionWeighting::Count,
            max_bridge_degree: None,
        }
    }
}

/// A single year slice of a temporal weighted projection network.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalNetwork {
    /// Calendar year of this network slice.
    pub year: i16,
    /// Projected weighted CSR graph over the shared global node ID space.
    pub graph: WeightedCsr,
}

/// A single year slice of a temporal directed citation graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemporalCsrGraph {
    /// Calendar year of this citation slice.
    pub year: i16,
    /// Directed CSR graph over the shared global paper ID space.
    pub graph: CsrGraph,
}

/// Focus-filtering constraint for directed citation network subgraph extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CitationFocusConstraint {
    /// Keep all edges (ignores `focus_nodes`).
    #[default]
    Full,
    /// Keep edge `(u, v)` iff both `u` and `v` are in `focus_nodes`.
    Induced,
    /// Keep edge `(u, v)` iff `u` (citing paper) is in `focus_nodes`.
    Citing,
    /// Keep edge `(u, v)` iff `v` (cited paper) is in `focus_nodes`.
    Cited,
    /// Keep edge `(u, v)` iff either `u` or `v` is in `focus_nodes`.
    Ego,
}

/// Configuration for directed citation network construction and subgraph filtering.
#[derive(Debug, Clone)]
pub struct CitationNetworkConfig<'a> {
    /// Optional focus paper IDs. Ignored when `focus_constraint == CitationFocusConstraint::Full`.
    pub focus_nodes: Option<&'a [NodeId]>,
    /// Focus constraint mode.
    pub focus_constraint: CitationFocusConstraint,
    /// When `true` (default), drops self-citation loops `(u, u)`.
    pub remove_self_loops: bool,
    /// Optional `paper -> authors` CSR (rows = papers, cols = authors).
    /// Required when `remove_author_self_citations == true`.
    pub paper_authors: Option<&'a CsrGraph>,
    /// When `true`, drops edge `(u, v)` whenever paper `u` and paper `v` share at least one author.
    pub remove_author_self_citations: bool,
}

impl Default for CitationNetworkConfig<'_> {
    fn default() -> Self {
        Self {
            focus_nodes: None,
            focus_constraint: CitationFocusConstraint::Full,
            remove_self_loops: true,
            paper_authors: None,
            remove_author_self_citations: false,
        }
    }
}

/// Thread-local sparse accumulator (SPA) for Gustavson SpGEMM.
enum SparseAccumulator {
    Dense {
        stamp: Vec<u32>,
        values: Vec<f64>,
        touched: Vec<NodeId>,
        generation: u32,
    },
    Hash {
        map: FxHashMap<NodeId, f64>,
        entries: Vec<(NodeId, f64)>,
    },
}

impl SparseAccumulator {
    fn new(num_cols: usize) -> Self {
        if num_cols <= DENSE_SPA_MAX_COLS {
            Self::Dense {
                stamp: vec![0u32; num_cols],
                values: vec![0.0f64; num_cols],
                touched: Vec::with_capacity(64),
                generation: 0,
            }
        } else {
            Self::Hash {
                map: FxHashMap::default(),
                entries: Vec::with_capacity(64),
            }
        }
    }

    #[inline]
    fn begin_row(&mut self) {
        match self {
            Self::Dense {
                stamp,
                touched,
                generation,
                ..
            } => {
                touched.clear();
                *generation = generation.wrapping_add(1);
                if *generation == 0 {
                    stamp.fill(0);
                    *generation = 1;
                }
            }
            Self::Hash { map, entries } => {
                if map.capacity() > 65_536 {
                    *map = FxHashMap::default();
                } else {
                    map.clear();
                }
                entries.clear();
            }
        }
    }

    #[inline]
    fn add(&mut self, col: NodeId, delta: f64) {
        match self {
            Self::Dense {
                stamp,
                values,
                touched,
                generation,
            } => {
                let idx = col as usize;
                let g = *generation;
                if stamp[idx] != g {
                    stamp[idx] = g;
                    values[idx] = delta;
                    touched.push(col);
                } else {
                    values[idx] += delta;
                }
            }
            Self::Hash { map, .. } => {
                *map.entry(col).or_insert(0.0) += delta;
            }
        }
    }

    /// Sorts accumulated nonzero entries by column ID and appends them into `out_targets` and
    /// `out_weights`, returning the number of nonzeros written for this row.
    #[inline]
    fn finish_row(
        &mut self,
        out_targets: &mut Vec<NodeId>,
        out_weights: &mut Vec<f64>,
        remap_col: Option<&[NodeId]>,
    ) -> u64 {
        match self {
            Self::Dense {
                values, touched, ..
            } => {
                touched.sort_unstable();
                let mut count = 0u64;
                for &col in touched.iter() {
                    let v = values[col as usize];
                    if v != 0.0 {
                        let mapped = match remap_col {
                            Some(table) => table[col as usize],
                            None => col,
                        };
                        out_targets.push(mapped);
                        out_weights.push(v);
                        count += 1;
                    }
                }
                count
            }
            Self::Hash { map, entries } => {
                entries.extend(map.drain().filter(|&(_, v)| v != 0.0));
                entries.sort_unstable_by_key(|&(col, _)| col);
                let mut count = 0u64;
                for &(col, v) in entries.iter() {
                    let mapped = match remap_col {
                        Some(table) => table[col as usize],
                        None => col,
                    };
                    out_targets.push(mapped);
                    out_weights.push(v);
                    count += 1;
                }
                count
            }
        }
    }
}

/// Chunk output for parallel Gustavson SpGEMM (one flat allocation per chunk, zero per-node Vecs).
struct ChunkOutput {
    row_lens: Vec<u64>,
    targets: Vec<NodeId>,
    weights: Vec<f64>,
}

/// Partitions rows `0..row_flops.len()` into work-balanced contiguous ranges.
fn build_work_chunks(row_flops: &[u64], target_chunks: usize) -> Vec<(usize, usize)> {
    let n = row_flops.len();
    if n == 0 {
        return Vec::new();
    }
    let total_flops: u64 = row_flops.iter().sum();
    let target_chunks = target_chunks.clamp(1, n);
    let flops_per_chunk = (total_flops / target_chunks as u64).max(1);

    let mut chunks = Vec::with_capacity(target_chunks + 1);
    let mut start = 0usize;
    while start < n {
        let mut acc = row_flops[start].max(1);
        let mut end = start + 1;
        while end < n && acc < flops_per_chunk {
            acc += row_flops[end].max(1);
            end += 1;
        }
        chunks.push((start, end));
        start = end;
    }
    chunks
}

/// Assembles parallel `ChunkOutput` blocks into a single flat [`WeightedCsr`].
fn assemble_chunks(num_rows: usize, num_cols: usize, chunks: Vec<ChunkOutput>) -> WeightedCsr {
    let total_nnz: usize = chunks.iter().map(|c| c.targets.len()).sum();
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0u64);
    let mut targets = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);

    let mut acc = 0u64;
    for chunk in chunks {
        for len in chunk.row_lens {
            acc += len;
            offsets.push(acc);
        }
        targets.extend_from_slice(&chunk.targets);
        weights.extend_from_slice(&chunk.weights);
    }

    WeightedCsr::from_raw_parts(num_rows, num_cols, offsets, targets, weights)
        .expect("assembled SpGEMM CSR invariants must hold")
}

/// Computes general sparse matrix-matrix product $C = A \cdot B$ using parallel Gustavson SpGEMM.
///
/// When `remove_diagonal` is `true`, entries with `row == col` are suppressed.
pub fn spgemm(a: &WeightedCsr, b: &WeightedCsr, remove_diagonal: bool) -> Result<WeightedCsr> {
    if a.num_cols() != b.num_rows() {
        return Err(ScisciError::InvalidInput(format!(
            "spgemm dimension mismatch: A is ({}, {}), B is ({}, {})",
            a.num_rows(),
            a.num_cols(),
            b.num_rows(),
            b.num_cols()
        )));
    }
    let m = a.num_rows();
    let n = b.num_cols();
    if m == 0 || n == 0 || a.nnz() == 0 || b.nnz() == 0 {
        return Ok(WeightedCsr::empty(m, n));
    }

    let mut row_flops = vec![0u64; m];
    let mut total_flops = 0u64;
    for (i, flop_slot) in row_flops.iter_mut().enumerate() {
        let mut flops = 0u64;
        for &k in a.row_targets(i as NodeId) {
            flops += b.row_degree(k) as u64;
        }
        *flop_slot = flops;
        total_flops = total_flops.saturating_add(flops);
    }

    if total_flops == 0 {
        return Ok(WeightedCsr::empty(m, n));
    }

    if total_flops < PAR_SPGEMM_FLOP_THRESHOLD || m < 32 {
        let mut spa = SparseAccumulator::new(n);
        let mut offsets = Vec::with_capacity(m + 1);
        offsets.push(0u64);
        let mut targets = Vec::new();
        let mut weights = Vec::new();

        for (i, &flops) in row_flops.iter().enumerate() {
            if flops == 0 {
                offsets.push(targets.len() as u64);
                continue;
            }
            spa.begin_row();
            let i_id = i as NodeId;
            for (k, w_ik) in a.row_entries(i_id) {
                for (j, w_kj) in b.row_entries(k) {
                    if remove_diagonal && j == i_id {
                        continue;
                    }
                    spa.add(j, w_ik * w_kj);
                }
            }
            let _ = spa.finish_row(&mut targets, &mut weights, None);
            offsets.push(targets.len() as u64);
        }

        return WeightedCsr::from_raw_parts(m, n, offsets, targets, weights);
    }

    let target_chunks = (rayon::current_num_threads() * 8).max(1);
    let ranges = build_work_chunks(&row_flops, target_chunks);

    let chunks: Vec<ChunkOutput> = ranges
        .into_par_iter()
        .map_init(
            || SparseAccumulator::new(n),
            |spa, (r_start, r_end)| {
                let mut row_lens = Vec::with_capacity(r_end - r_start);
                let mut targets = Vec::new();
                let mut weights = Vec::new();
                for (offset, &flops) in row_flops[r_start..r_end].iter().enumerate() {
                    let i = r_start + offset;
                    if flops == 0 {
                        row_lens.push(0);
                        continue;
                    }
                    spa.begin_row();
                    let i_id = i as NodeId;
                    for (k, w_ik) in a.row_entries(i_id) {
                        for (j, w_kj) in b.row_entries(k) {
                            if remove_diagonal && j == i_id {
                                continue;
                            }
                            spa.add(j, w_ik * w_kj);
                        }
                    }
                    let count = spa.finish_row(&mut targets, &mut weights, None);
                    row_lens.push(count);
                }
                ChunkOutput {
                    row_lens,
                    targets,
                    weights,
                }
            },
        )
        .collect();

    Ok(assemble_chunks(m, n, chunks))
}

/// Projects the row-side vertices of a bipartite graph via $W = B D B^T$.
///
/// - For an `author x paper` bipartite graph, produces the co-authorship network.
/// - For a `cited x citing` bipartite graph, produces the co-citation network.
pub fn project_rows(graph: &BipartiteGraph, config: &ProjectionConfig<'_>) -> Result<WeightedCsr> {
    project_bipartite_inner(
        graph.rows_to_cols(),
        graph.row_weights(),
        graph.cols_to_rows(),
        graph.col_weights(),
        config,
    )
}

/// Projects the column-side vertices of a bipartite graph via $W = B^T D B$.
///
/// - For a `cited x citing` bipartite graph, produces the co-citing (bibliographic coupling)
///   network among citing papers.
pub fn project_cols(graph: &BipartiteGraph, config: &ProjectionConfig<'_>) -> Result<WeightedCsr> {
    project_bipartite_inner(
        graph.cols_to_rows(),
        graph.col_weights(),
        graph.rows_to_cols(),
        graph.row_weights(),
        config,
    )
}

/// Projects row-side vertices grouped temporally by column (bridge) year `col_years`.
///
/// Returns one [`TemporalNetwork`] per distinct valid year (sorted ascending), all sharing the
/// global `num_rows x num_rows` node ID space.
///
/// - For `author x paper` with `paper_years`, computes temporal co-authorship networks.
/// - For `cited x citing` with `citing_years`, computes temporal co-citation networks.
pub fn project_rows_temporal_by_col_year(
    graph: &BipartiteGraph,
    col_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_temporal_by_bridge_year_inner(
        graph.rows_to_cols(),
        graph.row_weights(),
        graph.cols_to_rows(),
        graph.col_weights(),
        col_years,
        config,
    )
}

/// Projects row-side vertices grouped temporally by row (primary) year `row_years`.
///
/// Only row pairs published in the same year are projected within each year slice.
pub fn project_rows_temporal_by_row_year(
    graph: &BipartiteGraph,
    row_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_temporal_by_primary_year_inner(
        graph.rows_to_cols(),
        graph.row_weights(),
        graph.cols_to_rows(),
        graph.col_weights(),
        row_years,
        config,
    )
}

/// Projects column-side vertices grouped temporally by column (primary) year `col_years`.
///
/// - For `cited x citing` with `citing_years`, computes temporal co-citing (bibliographic
///   coupling) networks split by citing year over the shared `num_cols x num_cols` ID space.
pub fn project_cols_temporal_by_col_year(
    graph: &BipartiteGraph,
    col_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_temporal_by_primary_year_inner(
        graph.cols_to_rows(),
        graph.col_weights(),
        graph.rows_to_cols(),
        graph.row_weights(),
        col_years,
        config,
    )
}

/// Projects column-side vertices grouped temporally by row (bridge) year `row_years`.
pub fn project_cols_temporal_by_row_year(
    graph: &BipartiteGraph,
    row_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_temporal_by_bridge_year_inner(
        graph.cols_to_rows(),
        graph.col_weights(),
        graph.rows_to_cols(),
        graph.row_weights(),
        row_years,
        config,
    )
}

/// Convenience wrapper computing a static co-authorship network from an `author x paper` bipartite
/// graph ($W = B D B^T$, diagonal suppressed by default).
pub fn coauthorship_network(
    author_paper: &BipartiteGraph,
    config: &ProjectionConfig<'_>,
) -> Result<WeightedCsr> {
    project_rows(author_paper, config)
}

/// Convenience wrapper computing temporal co-authorship networks grouped by `paper_years`.
pub fn coauthorship_network_temporal(
    author_paper: &BipartiteGraph,
    paper_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_rows_temporal_by_col_year(author_paper, paper_years, config)
}

/// Convenience wrapper computing a static co-citation network from a `cited x citing` bipartite
/// graph ($W = B D B^T$, diagonal suppressed by default).
pub fn cocitation_network(
    cited_citing: &BipartiteGraph,
    config: &ProjectionConfig<'_>,
) -> Result<WeightedCsr> {
    project_rows(cited_citing, config)
}

/// Convenience wrapper computing temporal co-citation networks grouped by `citing_years`.
pub fn cocitation_network_temporal(
    cited_citing: &BipartiteGraph,
    citing_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_rows_temporal_by_col_year(cited_citing, citing_years, config)
}

/// Convenience wrapper computing a static co-citing (bibliographic coupling) network from a
/// `cited x citing` bipartite graph ($W = B^T D B$, diagonal suppressed by default).
pub fn cociting_network(
    cited_citing: &BipartiteGraph,
    config: &ProjectionConfig<'_>,
) -> Result<WeightedCsr> {
    project_cols(cited_citing, config)
}

/// Convenience wrapper computing temporal co-citing (bibliographic coupling) networks grouped by
/// `citing_years`.
pub fn cociting_network_temporal(
    cited_citing: &BipartiteGraph,
    citing_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    project_cols_temporal_by_col_year(cited_citing, citing_years, config)
}

/// Resolved focus masks for primary and bridge vertex sets.
struct FocusMasks {
    active_primary: Option<Vec<bool>>,
    active_bridge: Option<Vec<bool>>,
    empty: bool,
}

fn resolve_focus_masks(
    primary: &CsrGraph,
    bridge: &CsrGraph,
    config: &ProjectionConfig<'_>,
) -> Result<FocusMasks> {
    let n_primary = primary.num_rows();
    let n_bridge = bridge.num_rows();
    let Some(focus) = config.focus_nodes else {
        return Ok(FocusMasks {
            active_primary: None,
            active_bridge: None,
            empty: false,
        });
    };

    match config.focus_constraint {
        FocusConstraint::Full => Ok(FocusMasks {
            active_primary: None,
            active_bridge: None,
            empty: false,
        }),
        FocusConstraint::Subset => {
            let mut mask = vec![false; n_primary];
            for &node in focus {
                if (node as usize) >= n_primary {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus node {node} out of bounds for {n_primary} primary vertices"
                    )));
                }
                mask[node as usize] = true;
            }
            Ok(FocusMasks {
                active_primary: Some(mask),
                active_bridge: None,
                empty: focus.is_empty(),
            })
        }
        FocusConstraint::Bridge => {
            let mut b_mask = vec![false; n_bridge];
            let mut any_bridge = false;
            for &node in focus {
                if (node as usize) >= n_primary {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus node {node} out of bounds for {n_primary} primary vertices"
                    )));
                }
                for &b in primary.neighbors(node) {
                    if let Some(max_deg) = config.max_bridge_degree {
                        if bridge.degree(b) > max_deg {
                            continue;
                        }
                    }
                    b_mask[b as usize] = true;
                    any_bridge = true;
                }
            }
            Ok(FocusMasks {
                active_primary: None,
                active_bridge: Some(b_mask),
                empty: !any_bridge,
            })
        }
        FocusConstraint::Ego => {
            let mut p_mask = vec![false; n_primary];
            let mut seen_bridge = vec![false; n_bridge];
            for &node in focus {
                if (node as usize) >= n_primary {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus node {node} out of bounds for {n_primary} primary vertices"
                    )));
                }
                p_mask[node as usize] = true;
                for &b in primary.neighbors(node) {
                    let b_idx = b as usize;
                    if seen_bridge[b_idx] {
                        continue;
                    }
                    if let Some(max_deg) = config.max_bridge_degree {
                        if bridge.degree(b) > max_deg {
                            continue;
                        }
                    }
                    seen_bridge[b_idx] = true;
                    for &nbr in bridge.neighbors(b) {
                        p_mask[nbr as usize] = true;
                    }
                }
            }
            Ok(FocusMasks {
                active_primary: Some(p_mask),
                active_bridge: None,
                empty: focus.is_empty(),
            })
        }
        FocusConstraint::BridgeSubset => {
            let mut b_mask = vec![false; n_bridge];
            for &b in focus {
                if (b as usize) >= n_bridge {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus bridge {b} out of bounds for {n_bridge} bridge vertices"
                    )));
                }
                b_mask[b as usize] = true;
            }
            Ok(FocusMasks {
                active_primary: None,
                active_bridge: Some(b_mask),
                empty: focus.is_empty(),
            })
        }
    }
}

/// Core parallel Gustavson bipartite projection computing $W = B D B^T$.
fn project_bipartite_inner(
    primary: &CsrGraph,
    primary_weights: Option<&[f64]>,
    bridge: &CsrGraph,
    bridge_weights: Option<&[f64]>,
    config: &ProjectionConfig<'_>,
) -> Result<WeightedCsr> {
    let n_primary = primary.num_rows();
    let n_bridge = bridge.num_rows();
    if n_primary == 0 || n_bridge == 0 {
        return Ok(WeightedCsr::empty(n_primary, n_primary));
    }

    let masks = resolve_focus_masks(primary, bridge, config)?;
    if masks.empty || primary.num_edges() == 0 {
        return Ok(WeightedCsr::empty(n_primary, n_primary));
    }

    // Precompute bridge scale factors (0.0 disables a bridge).
    let mut bridge_scales = vec![0.0f64; n_bridge];
    for (b_idx, scale_slot) in bridge_scales.iter_mut().enumerate() {
        if let Some(ref b_mask) = masks.active_bridge {
            if !b_mask[b_idx] {
                continue;
            }
        }
        let deg = bridge.degree(b_idx as NodeId);
        if deg == 0 {
            continue;
        }
        if config.remove_diagonal && deg < 2 {
            continue;
        }
        if let Some(max_deg) = config.max_bridge_degree {
            if deg > max_deg {
                continue;
            }
        }
        *scale_slot = config.weighting.scale(deg);
    }

    let mut row_flops = vec![0u64; n_primary];
    let mut total_flops = 0u64;
    for (i, flop_slot) in row_flops.iter_mut().enumerate() {
        if let Some(ref p_mask) = masks.active_primary {
            if !p_mask[i] {
                continue;
            }
        }
        let mut flops = 0u64;
        for &b in primary.neighbors(i as NodeId) {
            if bridge_scales[b as usize] != 0.0 {
                flops += bridge.degree(b) as u64;
            }
        }
        *flop_slot = flops;
        total_flops = total_flops.saturating_add(flops);
    }

    if total_flops == 0 {
        return Ok(WeightedCsr::empty(n_primary, n_primary));
    }

    let active_primary_ref = masks.active_primary.as_deref();
    let remove_diagonal = config.remove_diagonal;

    let compute_row = |spa: &mut SparseAccumulator,
                       i: usize,
                       out_targets: &mut Vec<NodeId>,
                       out_weights: &mut Vec<f64>|
     -> u64 {
        if row_flops[i] == 0 {
            return 0;
        }
        spa.begin_row();
        let i_id = i as NodeId;
        let p_start = primary.offsets()[i] as usize;
        let p_end = primary.offsets()[i + 1] as usize;
        let p_targets = &primary.targets()[p_start..p_end];

        for (p_local, &b) in p_targets.iter().enumerate() {
            let b_scale = bridge_scales[b as usize];
            if b_scale == 0.0 {
                continue;
            }
            let w_ib = match primary_weights {
                Some(pw) => pw[p_start + p_local],
                None => 1.0,
            };
            let factor = w_ib * b_scale;
            if factor == 0.0 {
                continue;
            }
            let b_start = bridge.offsets()[b as usize] as usize;
            let b_end = bridge.offsets()[b as usize + 1] as usize;
            let b_targets = &bridge.targets()[b_start..b_end];

            match (bridge_weights, active_primary_ref) {
                (None, None) => {
                    for &j in b_targets {
                        if remove_diagonal && j == i_id {
                            continue;
                        }
                        spa.add(j, factor);
                    }
                }
                (None, Some(p_mask)) => {
                    for &j in b_targets {
                        if !p_mask[j as usize] || (remove_diagonal && j == i_id) {
                            continue;
                        }
                        spa.add(j, factor);
                    }
                }
                (Some(bw), None) => {
                    let b_wslice = &bw[b_start..b_end];
                    for (&j, &w_jb) in b_targets.iter().zip(b_wslice.iter()) {
                        if remove_diagonal && j == i_id {
                            continue;
                        }
                        spa.add(j, factor * w_jb);
                    }
                }
                (Some(bw), Some(p_mask)) => {
                    let b_wslice = &bw[b_start..b_end];
                    for (&j, &w_jb) in b_targets.iter().zip(b_wslice.iter()) {
                        if !p_mask[j as usize] || (remove_diagonal && j == i_id) {
                            continue;
                        }
                        spa.add(j, factor * w_jb);
                    }
                }
            }
        }
        spa.finish_row(out_targets, out_weights, None)
    };

    if total_flops < PAR_SPGEMM_FLOP_THRESHOLD || n_primary < 32 {
        let mut spa = SparseAccumulator::new(n_primary);
        let mut offsets = Vec::with_capacity(n_primary + 1);
        offsets.push(0u64);
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        for i in 0..n_primary {
            let _ = compute_row(&mut spa, i, &mut targets, &mut weights);
            offsets.push(targets.len() as u64);
        }
        return WeightedCsr::from_raw_parts(n_primary, n_primary, offsets, targets, weights);
    }

    let target_chunks = (rayon::current_num_threads() * 8).max(1);
    let ranges = build_work_chunks(&row_flops, target_chunks);

    let chunks: Vec<ChunkOutput> = ranges
        .into_par_iter()
        .map_init(
            || SparseAccumulator::new(n_primary),
            |spa, (r_start, r_end)| {
                let mut row_lens = Vec::with_capacity(r_end - r_start);
                let mut targets = Vec::new();
                let mut weights = Vec::new();
                for i in r_start..r_end {
                    let count = compute_row(spa, i, &mut targets, &mut weights);
                    row_lens.push(count);
                }
                ChunkOutput {
                    row_lens,
                    targets,
                    weights,
                }
            },
        )
        .collect();

    Ok(assemble_chunks(n_primary, n_primary, chunks))
}

/// Projects primary vertices on a compact active subset (`local_to_global` strictly increasing),
/// embedding the result back into the global `global_n x global_n` CSR space.
fn project_compact_slice_into_global(
    global_n: usize,
    local_to_global: &[NodeId],
    slice_bp: &BipartiteGraph,
    bridge_scales: &[f64],
    remove_diagonal: bool,
) -> Result<WeightedCsr> {
    let local_n = local_to_global.len();
    if local_n == 0 || slice_bp.num_edges() == 0 {
        return Ok(WeightedCsr::empty(global_n, global_n));
    }

    let primary = slice_bp.rows_to_cols();
    let primary_weights = slice_bp.row_weights();
    let bridge = slice_bp.cols_to_rows();
    let bridge_weights = slice_bp.col_weights();

    let mut spa = SparseAccumulator::new(local_n);
    let mut local_row_lens = vec![0u64; local_n];
    let mut targets = Vec::new();
    let mut weights = Vec::new();

    for (i, row_len_slot) in local_row_lens.iter_mut().enumerate() {
        let i_id = i as NodeId;
        let p_start = primary.offsets()[i] as usize;
        let p_end = primary.offsets()[i + 1] as usize;
        if p_start == p_end {
            continue;
        }
        spa.begin_row();
        let p_targets = &primary.targets()[p_start..p_end];
        for (p_local, &b) in p_targets.iter().enumerate() {
            let b_scale = bridge_scales[b as usize];
            if b_scale == 0.0 {
                continue;
            }
            let w_ib = match primary_weights {
                Some(pw) => pw[p_start + p_local],
                None => 1.0,
            };
            let factor = w_ib * b_scale;
            if factor == 0.0 {
                continue;
            }
            let b_start = bridge.offsets()[b as usize] as usize;
            let b_end = bridge.offsets()[b as usize + 1] as usize;
            let b_targets = &bridge.targets()[b_start..b_end];

            match bridge_weights {
                None => {
                    for &j in b_targets {
                        if remove_diagonal && j == i_id {
                            continue;
                        }
                        spa.add(j, factor);
                    }
                }
                Some(bw) => {
                    let b_wslice = &bw[b_start..b_end];
                    for (&j, &w_jb) in b_targets.iter().zip(b_wslice.iter()) {
                        if remove_diagonal && j == i_id {
                            continue;
                        }
                        spa.add(j, factor * w_jb);
                    }
                }
            }
        }
        *row_len_slot = spa.finish_row(&mut targets, &mut weights, Some(local_to_global));
    }

    // Expand local row lengths into global CSR offsets of length `global_n + 1`.
    let mut offsets = vec![0u64; global_n + 1];
    for (&g_row, &len) in local_to_global.iter().zip(local_row_lens.iter()) {
        offsets[g_row as usize + 1] = len;
    }
    for i in 1..=global_n {
        offsets[i] += offsets[i - 1];
    }

    WeightedCsr::from_raw_parts(global_n, global_n, offsets, targets, weights)
}

/// Temporal projection grouped by bridge vertex year (covers co-authorship and co-citation).
fn project_temporal_by_bridge_year_inner(
    primary: &CsrGraph,
    _primary_weights: Option<&[f64]>,
    bridge: &CsrGraph,
    bridge_weights: Option<&[f64]>,
    bridge_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    let n_primary = primary.num_rows();
    let n_bridge = bridge.num_rows();
    if bridge_years.len() != n_bridge {
        return Err(ScisciError::InvalidInput(format!(
            "bridge_years length ({}) must match number of bridge vertices ({n_bridge})",
            bridge_years.len()
        )));
    }
    if n_primary == 0 || n_bridge == 0 {
        return Ok(Vec::new());
    }

    let masks = resolve_focus_masks(primary, bridge, config)?;
    if masks.empty || primary.num_edges() == 0 {
        return Ok(Vec::new());
    }

    // Group active bridges by valid year.
    let mut by_year: FxHashMap<i16, Vec<NodeId>> = FxHashMap::default();
    for (b_idx, &year) in bridge_years.iter().enumerate() {
        if year == MISSING_YEAR {
            continue;
        }
        if let Some(ref b_mask) = masks.active_bridge {
            if !b_mask[b_idx] {
                continue;
            }
        }
        let deg = bridge.degree(b_idx as NodeId);
        if deg == 0 {
            continue;
        }
        if let Some(max_deg) = config.max_bridge_degree {
            if deg > max_deg {
                continue;
            }
        }
        by_year.entry(year).or_default().push(b_idx as NodeId);
    }

    let mut year_groups: Vec<(i16, Vec<NodeId>)> = by_year.into_iter().collect();
    year_groups.sort_unstable_by_key(|&(y, _)| y);

    let active_primary_ref = masks.active_primary.as_deref();
    let weighting = config.weighting;
    let remove_diagonal = config.remove_diagonal;

    let results: Result<Vec<TemporalNetwork>> = year_groups
        .into_par_iter()
        .map(|(year, bridges_y)| {
            // Collect all distinct primary nodes touched by bridges in `year`.
            let mut active_rows_y: Vec<NodeId> = Vec::new();
            for &b in &bridges_y {
                for &r in bridge.neighbors(b) {
                    if let Some(p_mask) = active_primary_ref {
                        if !p_mask[r as usize] {
                            continue;
                        }
                    }
                    active_rows_y.push(r);
                }
            }
            active_rows_y.sort_unstable();
            active_rows_y.dedup();

            if active_rows_y.is_empty() {
                return Ok(TemporalNetwork {
                    year,
                    graph: WeightedCsr::empty(n_primary, n_primary),
                });
            }

            let local_n = active_rows_y.len();
            let local_b_count = bridges_y.len();
            let mut edge_rows: Vec<NodeId> = Vec::new();
            let mut edge_cols: Vec<NodeId> = Vec::new();
            let mut edge_weights: Vec<f64> = Vec::new();
            let mut bridge_scales = vec![0.0f64; local_b_count];

            for (local_b, &orig_b) in bridges_y.iter().enumerate() {
                let orig_deg = bridge.degree(orig_b);
                if remove_diagonal && orig_deg < 2 {
                    continue;
                }
                let scale = weighting.scale(orig_deg);
                if scale == 0.0 {
                    continue;
                }
                bridge_scales[local_b] = scale;

                let b_start = bridge.offsets()[orig_b as usize] as usize;
                let b_end = bridge.offsets()[orig_b as usize + 1] as usize;
                let b_targets = &bridge.targets()[b_start..b_end];

                for (pos, &r) in b_targets.iter().enumerate() {
                    if let Some(p_mask) = active_primary_ref {
                        if !p_mask[r as usize] {
                            continue;
                        }
                    }
                    if let Ok(local_r) = active_rows_y.binary_search(&r) {
                        edge_rows.push(local_r as NodeId);
                        edge_cols.push(local_b as NodeId);
                        if let Some(bw) = bridge_weights {
                            edge_weights.push(bw[b_start + pos]);
                        }
                    }
                }
            }

            let slice_bp = if bridge_weights.is_some() {
                BipartiteGraph::from_weighted_edges(
                    local_n,
                    local_b_count,
                    &edge_rows,
                    &edge_cols,
                    &edge_weights,
                )?
            } else {
                BipartiteGraph::from_unweighted_edges(
                    local_n,
                    local_b_count,
                    &edge_rows,
                    &edge_cols,
                )?
            };

            let graph = project_compact_slice_into_global(
                n_primary,
                &active_rows_y,
                &slice_bp,
                &bridge_scales,
                remove_diagonal,
            )?;
            Ok(TemporalNetwork { year, graph })
        })
        .collect();

    results
}

/// Temporal projection grouped by primary vertex year (covers bibliographic coupling / co-citing).
fn project_temporal_by_primary_year_inner(
    primary: &CsrGraph,
    primary_weights: Option<&[f64]>,
    bridge: &CsrGraph,
    _bridge_weights: Option<&[f64]>,
    primary_years: &[i16],
    config: &ProjectionConfig<'_>,
) -> Result<Vec<TemporalNetwork>> {
    let n_primary = primary.num_rows();
    let n_bridge = bridge.num_rows();
    if primary_years.len() != n_primary {
        return Err(ScisciError::InvalidInput(format!(
            "primary_years length ({}) must match number of primary vertices ({n_primary})",
            primary_years.len()
        )));
    }
    if n_primary == 0 || n_bridge == 0 {
        return Ok(Vec::new());
    }

    let masks = resolve_focus_masks(primary, bridge, config)?;
    if masks.empty || primary.num_edges() == 0 {
        return Ok(Vec::new());
    }

    let mut by_year: FxHashMap<i16, Vec<NodeId>> = FxHashMap::default();
    for (r_idx, &year) in primary_years.iter().enumerate() {
        if year == MISSING_YEAR {
            continue;
        }
        if let Some(ref p_mask) = masks.active_primary {
            if !p_mask[r_idx] {
                continue;
            }
        }
        if primary.degree(r_idx as NodeId) == 0 {
            continue;
        }
        by_year.entry(year).or_default().push(r_idx as NodeId);
    }

    let mut year_groups: Vec<(i16, Vec<NodeId>)> = by_year.into_iter().collect();
    year_groups.sort_unstable_by_key(|&(y, _)| y);

    let active_bridge_ref = masks.active_bridge.as_deref();
    let weighting = config.weighting;
    let remove_diagonal = config.remove_diagonal;
    let max_bridge_degree = config.max_bridge_degree;

    let results: Result<Vec<TemporalNetwork>> = year_groups
        .into_par_iter()
        .map(|(year, rows_y)| {
            // Collect distinct bridges touched by `rows_y`.
            let mut active_bridges_y: Vec<NodeId> = Vec::new();
            for &r in &rows_y {
                for &b in primary.neighbors(r) {
                    if let Some(b_mask) = active_bridge_ref {
                        if !b_mask[b as usize] {
                            continue;
                        }
                    }
                    active_bridges_y.push(b);
                }
            }
            active_bridges_y.sort_unstable();
            active_bridges_y.dedup();

            if active_bridges_y.is_empty() {
                return Ok(TemporalNetwork {
                    year,
                    graph: WeightedCsr::empty(n_primary, n_primary),
                });
            }

            let local_n = rows_y.len();
            let local_b_count = active_bridges_y.len();
            let mut edge_rows: Vec<NodeId> = Vec::new();
            let mut edge_cols: Vec<NodeId> = Vec::new();
            let mut edge_weights: Vec<f64> = Vec::new();

            for (local_r, &orig_r) in rows_y.iter().enumerate() {
                let p_start = primary.offsets()[orig_r as usize] as usize;
                let p_end = primary.offsets()[orig_r as usize + 1] as usize;
                let p_targets = &primary.targets()[p_start..p_end];
                for (pos, &b) in p_targets.iter().enumerate() {
                    if let Some(b_mask) = active_bridge_ref {
                        if !b_mask[b as usize] {
                            continue;
                        }
                    }
                    if let Ok(local_b) = active_bridges_y.binary_search(&b) {
                        edge_rows.push(local_r as NodeId);
                        edge_cols.push(local_b as NodeId);
                        if let Some(pw) = primary_weights {
                            edge_weights.push(pw[p_start + pos]);
                        }
                    }
                }
            }

            let slice_bp = if primary_weights.is_some() {
                BipartiteGraph::from_weighted_edges(
                    local_n,
                    local_b_count,
                    &edge_rows,
                    &edge_cols,
                    &edge_weights,
                )?
            } else {
                BipartiteGraph::from_unweighted_edges(
                    local_n,
                    local_b_count,
                    &edge_rows,
                    &edge_cols,
                )?
            };

            let mut bridge_scales = vec![0.0f64; local_b_count];
            for (local_b, scale_slot) in bridge_scales.iter_mut().enumerate() {
                let deg = slice_bp.col_degree(local_b as NodeId);
                if deg == 0 || (remove_diagonal && deg < 2) {
                    continue;
                }
                if let Some(max_deg) = max_bridge_degree {
                    if deg > max_deg {
                        continue;
                    }
                }
                *scale_slot = weighting.scale(deg);
            }

            let graph = project_compact_slice_into_global(
                n_primary,
                &rows_y,
                &slice_bp,
                &bridge_scales,
                remove_diagonal,
            )?;
            Ok(TemporalNetwork { year, graph })
        })
        .collect();

    results
}

/// Validates citation config and returns an optional focus-membership mask.
fn prepare_citation_focus_mask(
    num_nodes: usize,
    config: &CitationNetworkConfig<'_>,
) -> Result<(Option<Vec<bool>>, bool)> {
    if config.remove_author_self_citations {
        let Some(pa) = config.paper_authors else {
            return Err(ScisciError::InvalidInput(
                "remove_author_self_citations=true requires paper_authors CSR".to_string(),
            ));
        };
        if pa.num_rows() < num_nodes {
            return Err(ScisciError::InvalidInput(format!(
                "paper_authors has {} rows, fewer than num_nodes ({num_nodes})",
                pa.num_rows()
            )));
        }
    }

    if config.focus_constraint == CitationFocusConstraint::Full {
        return Ok((None, false));
    }
    let Some(focus) = config.focus_nodes else {
        return Ok((None, false));
    };
    let mut mask = vec![false; num_nodes];
    for &node in focus {
        if (node as usize) >= num_nodes {
            return Err(ScisciError::InvalidInput(format!(
                "focus paper {node} out of bounds for num_nodes {num_nodes}"
            )));
        }
        mask[node as usize] = true;
    }
    Ok((Some(mask), focus.is_empty()))
}

#[inline]
fn keep_citation_edge(
    u: NodeId,
    v: NodeId,
    focus_mask: Option<&[bool]>,
    config: &CitationNetworkConfig<'_>,
) -> bool {
    if config.remove_self_loops && u == v {
        return false;
    }
    if let Some(mask) = focus_mask {
        let u_in = mask[u as usize];
        let v_in = mask[v as usize];
        let keep = match config.focus_constraint {
            CitationFocusConstraint::Full => true,
            CitationFocusConstraint::Induced => u_in && v_in,
            CitationFocusConstraint::Citing => u_in,
            CitationFocusConstraint::Cited => v_in,
            CitationFocusConstraint::Ego => u_in || v_in,
        };
        if !keep {
            return false;
        }
    }
    if config.remove_author_self_citations {
        if let Some(pa) = config.paper_authors {
            if has_intersection(pa.neighbors(u), pa.neighbors(v)) {
                return false;
            }
        }
    }
    true
}

/// Builds a filtered directed citation network (`citing -> cited`) from raw edge slices.
pub fn citation_network(
    num_nodes: usize,
    citing: &[NodeId],
    cited: &[NodeId],
    config: &CitationNetworkConfig<'_>,
) -> Result<CsrGraph> {
    if citing.len() != cited.len() {
        return Err(ScisciError::InvalidInput(format!(
            "citing length ({}) does not match cited length ({})",
            citing.len(),
            cited.len()
        )));
    }
    if num_nodes == 0 {
        if !citing.is_empty() {
            return Err(ScisciError::InvalidInput(
                "non-empty citation edges with num_nodes == 0".to_string(),
            ));
        }
        return Ok(CsrGraph::empty(0, 0));
    }

    let (focus_mask, empty_focus) = prepare_citation_focus_mask(num_nodes, config)?;
    if empty_focus || citing.is_empty() {
        return Ok(CsrGraph::empty(num_nodes, num_nodes));
    }

    let mask_ref = focus_mask.as_deref();
    let mut filtered_src = Vec::with_capacity(citing.len());
    let mut filtered_dst = Vec::with_capacity(cited.len());

    for (&u, &v) in citing.iter().zip(cited.iter()) {
        if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
            return Err(ScisciError::InvalidInput(format!(
                "citation edge ({u}, {v}) out of bounds for num_nodes {num_nodes}"
            )));
        }
        if keep_citation_edge(u, v, mask_ref, config) {
            filtered_src.push(u);
            filtered_dst.push(v);
        }
    }

    CsrGraph::from_edges(num_nodes, &filtered_src, &filtered_dst, false)
}

/// Extracts a filtered directed citation subgraph from an existing [`CsrGraph`].
pub fn citation_subgraph(graph: &CsrGraph, config: &CitationNetworkConfig<'_>) -> Result<CsrGraph> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "citation_subgraph requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let num_nodes = graph.num_nodes();
    if num_nodes == 0 {
        return Ok(CsrGraph::empty(0, 0));
    }

    let (focus_mask, empty_focus) = prepare_citation_focus_mask(num_nodes, config)?;
    if empty_focus || graph.num_edges() == 0 {
        return Ok(CsrGraph::empty(num_nodes, num_nodes));
    }

    let mask_ref = focus_mask.as_deref();
    let mut offsets = Vec::with_capacity(num_nodes + 1);
    offsets.push(0u64);
    let mut targets = Vec::new();

    for u in 0..num_nodes {
        let u_id = u as NodeId;
        for &v in graph.neighbors(u_id) {
            if keep_citation_edge(u_id, v, mask_ref, config) {
                targets.push(v);
            }
        }
        offsets.push(targets.len() as u64);
    }

    CsrGraph::from_raw_parts(num_nodes, num_nodes, offsets, targets)
}

/// Builds temporal directed citation networks grouped by the citing paper's publication year
/// `paper_years[citing]`.
pub fn citation_network_temporal(
    num_nodes: usize,
    citing: &[NodeId],
    cited: &[NodeId],
    paper_years: &[i16],
    config: &CitationNetworkConfig<'_>,
) -> Result<Vec<TemporalCsrGraph>> {
    if citing.len() != cited.len() {
        return Err(ScisciError::InvalidInput(format!(
            "citing length ({}) does not match cited length ({})",
            citing.len(),
            cited.len()
        )));
    }
    if paper_years.len() != num_nodes {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) must match num_nodes ({num_nodes})",
            paper_years.len()
        )));
    }
    if num_nodes == 0 {
        if !citing.is_empty() {
            return Err(ScisciError::InvalidInput(
                "non-empty citation edges with num_nodes == 0".to_string(),
            ));
        }
        return Ok(Vec::new());
    }

    let (focus_mask, empty_focus) = prepare_citation_focus_mask(num_nodes, config)?;
    if empty_focus || citing.is_empty() {
        return Ok(Vec::new());
    }

    let mask_ref = focus_mask.as_deref();
    let mut edges_by_year: FxHashMap<i16, (Vec<NodeId>, Vec<NodeId>)> = FxHashMap::default();

    for (&u, &v) in citing.iter().zip(cited.iter()) {
        if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
            return Err(ScisciError::InvalidInput(format!(
                "citation edge ({u}, {v}) out of bounds for num_nodes {num_nodes}"
            )));
        }
        let year = paper_years[u as usize];
        if year == MISSING_YEAR {
            continue;
        }
        if keep_citation_edge(u, v, mask_ref, config) {
            let entry = edges_by_year.entry(year).or_default();
            entry.0.push(u);
            entry.1.push(v);
        }
    }

    let mut groups: Vec<(i16, Vec<NodeId>, Vec<NodeId>)> = edges_by_year
        .into_iter()
        .map(|(y, (s, t))| (y, s, t))
        .collect();
    groups.sort_unstable_by_key(|&(y, _, _)| y);

    groups
        .into_par_iter()
        .map(|(year, s, t)| {
            let graph = CsrGraph::from_edges(num_nodes, &s, &t, false)?;
            Ok(TemporalCsrGraph { year, graph })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn spgemm_exact_matrix_multiplication() {
        // A (2x3) = [[1, 2, 0], [0, 3, 4]]
        // B (3x2) = [[5, 0], [6, 7], [0, 8]]
        // A * B   = [[17, 14], [18, 53]]
        let a = WeightedCsr::from_triplets(
            2,
            3,
            &[0, 0, 1, 1],
            &[0, 1, 1, 2],
            &[1.0, 2.0, 3.0, 4.0],
            false,
        )
        .unwrap();
        let b = WeightedCsr::from_triplets(
            3,
            2,
            &[0, 1, 1, 2],
            &[0, 0, 1, 1],
            &[5.0, 6.0, 7.0, 8.0],
            false,
        )
        .unwrap();

        let c = spgemm(&a, &b, false).unwrap();
        assert_eq!(c.num_rows(), 2);
        assert_eq!(c.num_cols(), 2);
        assert_close(c.edge_weight(0, 0).unwrap(), 17.0, 1e-12);
        assert_close(c.edge_weight(0, 1).unwrap(), 14.0, 1e-12);
        assert_close(c.edge_weight(1, 0).unwrap(), 18.0, 1e-12);
        assert_close(c.edge_weight(1, 1).unwrap(), 53.0, 1e-12);

        let c_nodiag = spgemm(&a, &b, true).unwrap();
        assert_eq!(c_nodiag.edge_weight(0, 0), None);
        assert_eq!(c_nodiag.edge_weight(1, 1), None);
        assert_close(c_nodiag.edge_weight(0, 1).unwrap(), 14.0, 1e-12);
        assert_close(c_nodiag.edge_weight(1, 0).unwrap(), 18.0, 1e-12);
    }

    #[test]
    fn coauthorship_count_newman_inverse_and_focus_constraints() {
        // Authors 0..4, Papers 0..3:
        // Paper 0: authors {0, 1, 2} (k = 3)
        // Paper 1: authors {0, 1}    (k = 2)
        // Paper 2: authors {1, 2}    (k = 2) -> 2nd-order edge between 1 & 2 not involving 0
        // Paper 3: authors {2, 3}    (k = 2)
        let authors = [0, 1, 2, 0, 1, 1, 2, 2, 3];
        let papers = [0, 0, 0, 1, 1, 2, 2, 3, 3];
        let bp = BipartiteGraph::from_unweighted_edges(4, 4, &authors, &papers).unwrap();

        // Full count projection (no diagonal)
        let full = coauthorship_network(&bp, &ProjectionConfig::default()).unwrap();
        assert_eq!(full.edge_weight(0, 0), None);
        assert_close(full.edge_weight(0, 1).unwrap(), 2.0, 1e-12); // papers 0, 1
        assert_close(full.edge_weight(0, 2).unwrap(), 1.0, 1e-12); // paper 0
        assert_close(full.edge_weight(1, 2).unwrap(), 2.0, 1e-12); // papers 0, 2
        assert_close(full.edge_weight(2, 3).unwrap(), 1.0, 1e-12); // paper 3
        assert_eq!(full.edge_weight(0, 3), None);

        // Newman fractional weighting: paper 0 gives 1/(3-1)=0.5; papers 1,2,3 give 1/(2-1)=1.0
        let newman = coauthorship_network(
            &bp,
            &ProjectionConfig {
                weighting: ProjectionWeighting::NewmanFractional,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(newman.edge_weight(0, 1).unwrap(), 1.5, 1e-12);
        assert_close(newman.edge_weight(0, 2).unwrap(), 0.5, 1e-12);
        assert_close(newman.edge_weight(1, 2).unwrap(), 1.5, 1e-12);
        // Check Newman invariant: author 0's total weighted degree == # multi-author papers = 2.0!
        assert_close(newman.row_strength(0), 2.0, 1e-12);

        // Inverse degree weighting: paper 0 gives 1/3; paper 1 gives 1/2
        let inv = coauthorship_network(
            &bp,
            &ProjectionConfig {
                weighting: ProjectionWeighting::InverseDegree,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(inv.edge_weight(0, 1).unwrap(), 1.0 / 3.0 + 0.5, 1e-12);

        // Focus = [0], Subset: only edges among {0} -> empty (no diagonal)
        let sub = coauthorship_network(
            &bp,
            &ProjectionConfig {
                focus_nodes: Some(&[0]),
                focus_constraint: FocusConstraint::Subset,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sub.nnz(), 0);

        // Focus = [0], Bridge ('publications'): papers of 0 are {0, 1}.
        // Edge (1, 2) gets ONLY paper 0 (weight 1.0), NOT paper 2!
        let bridge = coauthorship_network(
            &bp,
            &ProjectionConfig {
                focus_nodes: Some(&[0]),
                focus_constraint: FocusConstraint::Bridge,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(bridge.edge_weight(0, 1).unwrap(), 2.0, 1e-12);
        assert_close(bridge.edge_weight(1, 2).unwrap(), 1.0, 1e-12);
        assert_eq!(bridge.edge_weight(2, 3), None);

        // Focus = [0], Ego: ego set is {0, 1, 2}; edge (1, 2) gets BOTH paper 0 and paper 2 (weight 2.0),
        // while author 3 is excluded!
        let ego = coauthorship_network(
            &bp,
            &ProjectionConfig {
                focus_nodes: Some(&[0]),
                focus_constraint: FocusConstraint::Ego,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(ego.edge_weight(0, 1).unwrap(), 2.0, 1e-12);
        assert_close(ego.edge_weight(1, 2).unwrap(), 2.0, 1e-12);
        assert_eq!(ego.edge_weight(2, 3), None);

        // Max bridge degree guard = 2 skips paper 0 (degree 3)
        let guarded = coauthorship_network(
            &bp,
            &ProjectionConfig {
                max_bridge_degree: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(guarded.edge_weight(0, 1).unwrap(), 1.0, 1e-12);
        assert_eq!(guarded.edge_weight(0, 2), None);
    }

    #[test]
    fn cocitation_and_cociting_static_and_temporal() {
        // Cited papers: 0, 1, 2; Citing papers: 0 (year 2020), 1 (year 2020), 2 (year 2021)
        // Citing 0 cites {0, 1}
        // Citing 1 cites {0, 1, 2}
        // Citing 2 cites {1, 2}
        let cited = [0, 1, 0, 1, 2, 1, 2];
        let citing = [0, 0, 1, 1, 1, 2, 2];
        let citing_years = [2020i16, 2020, 2021];
        let bp = BipartiteGraph::from_unweighted_edges(3, 3, &cited, &citing).unwrap();

        // Co-citation (rows = cited): (0,1)=2, (0,2)=1, (1,2)=2
        let cocite = cocitation_network(&bp, &ProjectionConfig::default()).unwrap();
        assert_close(cocite.edge_weight(0, 1).unwrap(), 2.0, 1e-12);
        assert_close(cocite.edge_weight(0, 2).unwrap(), 1.0, 1e-12);
        assert_close(cocite.edge_weight(1, 2).unwrap(), 2.0, 1e-12);

        // Co-citation BridgeSubset (focus citing papers = [2]): only (1, 2) = 1
        let cocite_citing = cocitation_network(
            &bp,
            &ProjectionConfig {
                focus_nodes: Some(&[2]),
                focus_constraint: FocusConstraint::BridgeSubset,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(cocite_citing.edge_weight(0, 1), None);
        assert_close(cocite_citing.edge_weight(1, 2).unwrap(), 1.0, 1e-12);

        // Temporal co-citation by citing year: 2020 has (0,1)=2,(0,2)=1,(1,2)=1; 2021 has (1,2)=1
        let temp_cocite =
            cocitation_network_temporal(&bp, &citing_years, &ProjectionConfig::default()).unwrap();
        assert_eq!(temp_cocite.len(), 2);
        assert_eq!(temp_cocite[0].year, 2020);
        assert_close(temp_cocite[0].graph.edge_weight(0, 1).unwrap(), 2.0, 1e-12);
        assert_close(temp_cocite[0].graph.edge_weight(1, 2).unwrap(), 1.0, 1e-12);
        assert_eq!(temp_cocite[1].year, 2021);
        assert_eq!(temp_cocite[1].graph.edge_weight(0, 1), None);
        assert_close(temp_cocite[1].graph.edge_weight(1, 2).unwrap(), 1.0, 1e-12);

        // Co-citing / bibliographic coupling (cols = citing):
        // (0,1)=2 (share 0,1), (0,2)=1 (share 1), (1,2)=2 (share 1,2)
        let cociting = cociting_network(&bp, &ProjectionConfig::default()).unwrap();
        assert_close(cociting.edge_weight(0, 1).unwrap(), 2.0, 1e-12);
        assert_close(cociting.edge_weight(0, 2).unwrap(), 1.0, 1e-12);
        assert_close(cociting.edge_weight(1, 2).unwrap(), 2.0, 1e-12);

        // Temporal co-citing split by citing year:
        // 2020 has citing papers {0, 1} -> (0, 1) = 2; 2021 has only citing paper {2} -> 0 edges
        let temp_cociting =
            cociting_network_temporal(&bp, &citing_years, &ProjectionConfig::default()).unwrap();
        assert_eq!(temp_cociting.len(), 2);
        assert_eq!(temp_cociting[0].year, 2020);
        assert_close(
            temp_cociting[0].graph.edge_weight(0, 1).unwrap(),
            2.0,
            1e-12,
        );
        assert_eq!(temp_cociting[0].graph.edge_weight(1, 2), None);
        assert_eq!(temp_cociting[1].year, 2021);
        assert_eq!(temp_cociting[1].graph.nnz(), 0);
    }

    #[test]
    fn citation_network_constraints_self_citations_and_temporal() {
        // Papers 0, 1, 2, 3 with years [2019, 2020, 2021, 2021]
        // Edges: 1->0, 2->0, 2->1, 2->2 (self-loop), 3->2
        let citing = [1, 2, 2, 2, 3];
        let cited = [0, 0, 1, 2, 2];
        let years = [2019i16, 2020, 2021, 2021];

        // Paper authors: paper 0 -> {a0}, paper 1 -> {a0, a1}, paper 2 -> {a2}, paper 3 -> {a2}
        // So 1->0 (share a0) and 3->2 (share a2) are author self-citations!
        let pa = CsrGraph::from_rectangular_edges(4, 3, &[0, 1, 1, 2, 3], &[0, 0, 1, 2, 2], false)
            .unwrap();

        let full = citation_network(4, &citing, &cited, &CitationNetworkConfig::default()).unwrap();
        assert_eq!(full.num_edges(), 4); // self-loop 2->2 dropped
        assert!(!full.has_edge(2, 2));

        let no_self_auth = citation_network(
            4,
            &citing,
            &cited,
            &CitationNetworkConfig {
                paper_authors: Some(&pa),
                remove_author_self_citations: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(no_self_auth.num_edges(), 2); // only 2->0 and 2->1 remain
        assert!(no_self_auth.has_edge(2, 0));
        assert!(no_self_auth.has_edge(2, 1));
        assert!(!no_self_auth.has_edge(1, 0));
        assert!(!no_self_auth.has_edge(3, 2));

        // Focus = [0, 2]:
        // Induced: only 2->0
        let induced = citation_subgraph(
            &full,
            &CitationNetworkConfig {
                focus_nodes: Some(&[0, 2]),
                focus_constraint: CitationFocusConstraint::Induced,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(induced.num_edges(), 1);
        assert!(induced.has_edge(2, 0));

        // Ego on [1]: 1->0 and 2->1
        let ego = citation_subgraph(
            &full,
            &CitationNetworkConfig {
                focus_nodes: Some(&[1]),
                focus_constraint: CitationFocusConstraint::Ego,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ego.num_edges(), 2);
        assert!(ego.has_edge(1, 0));
        assert!(ego.has_edge(2, 1));

        // Temporal by citing year
        let temp = citation_network_temporal(
            4,
            &citing,
            &cited,
            &years,
            &CitationNetworkConfig::default(),
        )
        .unwrap();
        assert_eq!(temp.len(), 2);
        assert_eq!(temp[0].year, 2020);
        assert_eq!(temp[0].graph.num_edges(), 1); // 1->0
        assert_eq!(temp[1].year, 2021);
        assert_eq!(temp[1].graph.num_edges(), 3); // 2->0, 2->1, 3->2
    }

    #[test]
    fn projection_empty_and_parallel_equivalence() {
        let empty = BipartiteGraph::empty(0, 0);
        let p = project_rows(&empty, &ProjectionConfig::default()).unwrap();
        assert!(p.is_empty());

        // Larger graph to exercise parallel chunked Gustavson path
        let n_rows = 120usize;
        let n_cols = 80usize;
        let mut r = Vec::new();
        let mut c = Vec::new();
        for col in 0..n_cols as u32 {
            for k in 0..10u32 {
                r.push((col * 3 + k * 7) % n_rows as u32);
                c.push(col);
            }
        }
        let bp = BipartiteGraph::from_unweighted_edges(n_rows, n_cols, &r, &c).unwrap();
        let proj = project_rows(&bp, &ProjectionConfig::default()).unwrap();
        // Verify exact equivalence against general spgemm(B, B^T)
        let bw = bp.to_weighted_csr();
        let ref_proj = spgemm(&bw, &bw.transpose(), true).unwrap();
        assert_eq!(proj, ref_proj);
    }

    #[test]
    fn sparse_accumulator_dense_and_hash_exact_parity() {
        let mut dense = SparseAccumulator::Dense {
            stamp: vec![0u32; 16],
            values: vec![0.0; 16],
            touched: Vec::new(),
            generation: 0,
        };
        let mut hash = SparseAccumulator::Hash {
            map: FxHashMap::default(),
            entries: Vec::new(),
        };

        let updates = [
            (7u32, 1.5),
            (2, 3.0),
            (7, 0.5),
            (5, -2.0),
            (5, 2.0),
            (0, 4.0),
        ];
        dense.begin_row();
        hash.begin_row();
        for &(col, w) in &updates {
            dense.add(col, w);
            hash.add(col, w);
        }
        let (mut dt, mut dw) = (Vec::new(), Vec::new());
        let (mut ht, mut hw) = (Vec::new(), Vec::new());
        let dc = dense.finish_row(&mut dt, &mut dw, None);
        let hc = hash.finish_row(&mut ht, &mut hw, None);
        assert_eq!(dc, 3);
        assert_eq!(dc, hc);
        assert_eq!(dt, vec![0, 2, 7]);
        assert_eq!(dt, ht);
        assert_eq!(dw, vec![4.0, 3.0, 2.0]);
        assert_eq!(dw, hw);
    }

    #[test]
    fn weighted_bipartite_projection_and_missing_year_filtering() {
        // Weighted bipartite: row 0 -> col 0 (2.0), row 1 -> col 0 (3.0), col 1 has MISSING_YEAR
        let bp = BipartiteGraph::from_weighted_edges(
            2,
            2,
            &[0, 1, 0, 1],
            &[0, 0, 1, 1],
            &[2.0, 3.0, 5.0, 7.0],
        )
        .unwrap();
        let full = project_rows(&bp, &ProjectionConfig::default()).unwrap();
        // (0, 1) = 2*3 + 5*7 = 41
        assert_close(full.edge_weight(0, 1).unwrap(), 41.0, 1e-12);

        // Temporal with col 1 having MISSING_YEAR -> only year 2022 (col 0) survives: (0,1) = 6
        let temp = project_rows_temporal_by_col_year(
            &bp,
            &[2022, MISSING_YEAR],
            &ProjectionConfig::default(),
        )
        .unwrap();
        assert_eq!(temp.len(), 1);
        assert_eq!(temp[0].year, 2022);
        assert_close(temp[0].graph.edge_weight(0, 1).unwrap(), 6.0, 1e-12);
    }
}
