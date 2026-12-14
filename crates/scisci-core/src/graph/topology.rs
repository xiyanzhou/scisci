//! Network structural topology metrics: Burt's structural holes, local & global clustering
//! coefficients, and $k$-core decomposition.
//!
//! All algorithms operate on flat `u32` CSR graphs ([`CsrGraph`] / [`WeightedCsr`]) with
//! `#![deny(unsafe_code)]`, removing self-loops and symmetrizing directed inputs automatically:
//!
//! - [`structural_holes`] / [`structural_holes_unweighted`]: Burt (1992, 2004) network
//!   constraint $C_i$, effective size $E_i$, and efficiency $E_i / k_i$, computed in parallel
//!   via Rayon using adaptive merge/gallop sorted-slice intersection in $O(\sum_u d_u^2)$ with
//!   zero inner-loop heap allocations.
//! - [`clustering_coefficient`] / [`clustering_coefficient_with_config`]: Watts & Strogatz (1998)
//!   local clustering coefficient and Newman (2003) global transitivity via exact Chiba-Nishizeki
//!   degree-oriented triangle enumeration in $O(E \cdot \alpha(G)) \le O(E^{3/2})$.
//! - [`k_core_decomposition`]: Batagelj & Zaveršnik (2003) exact $O(V + E)$ linear-time
//!   bucket-queue coreness ($k$-shell) decomposition.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::graph::csr::{CsrGraph, WeightedCsr};
use crate::{NodeId, Result, ScisciError};

/// Minimum number of stored edges before Rayon parallelism is engaged.
const PAR_EDGE_THRESHOLD: usize = 16_384;

/// Minimum ratio `long.len() / short.len()` to switch from linear merge to galloping search.
const GALLOP_RATIO_THRESHOLD: usize = 16;

// ============================================================================
// Public Result & Configuration Types
// ============================================================================

/// Output of Burt's structural holes analysis ([`structural_holes`],
/// [`structural_holes_unweighted`]).
///
/// For isolated nodes ($k_i = 0$ or zero incident tie strength after self-loop removal),
/// `constraint`, `effective_size`, and `efficiency` are `f64::NAN` (matching NetworkX and
/// Burt 1992). For pendant nodes ($k_i = 1$), all three equal `1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuralHolesResult {
    /// Burt's network constraint $C_i = \sum_{j \in N(i)} (p_{ij} + \sum_{q \in N(i) \cap N(j)} p_{iq} p_{qj})^2$
    /// for each node `0..num_nodes` (`f64::NAN` for isolated nodes).
    ///
    /// Note that $C_i$ can exceed `1.0` on small cliques (e.g., $C_i = 9/8 = 1.125$ on $K_3$).
    pub constraint: Vec<f64>,
    /// Burt's effective size $E_i = \sum_{j \in N(i)} (1 - \sum_{q \in N(i) \cap N(j)} p_{iq} m_{jq})$
    /// for each node `0..num_nodes` (`f64::NAN` for isolated nodes).
    pub effective_size: Vec<f64>,
    /// Burt's efficiency $\mathrm{Eff}_i = E_i / k_i \in (0, 1]$ for each node `0..num_nodes`
    /// (`f64::NAN` for isolated nodes).
    pub efficiency: Vec<f64>,
}

/// Configuration for [`clustering_coefficient_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusteringConfig {
    /// Policy for vertices with undirected degree $k_u < 2$ (zero wedges):
    /// - `true` (default, Watts & Strogatz / NetworkX convention): sets `local[u] = 0.0`.
    /// - `false`: sets `local[u] = f64::NAN` and computes `average_clustering` over vertices
    ///   with $k_u \ge 2$.
    pub zero_if_lt2: bool,
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self { zero_if_lt2: true }
    }
}

/// Output of [`clustering_coefficient`] and [`clustering_coefficient_with_config`].
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringResult {
    /// Local clustering coefficient $C_{\text{local}}(u) = \frac{2 t_u}{k_u (k_u - 1)}$ for each
    /// node `0..num_nodes`.
    pub local: Vec<f64>,
    /// Exact number of triangles $t_u$ incident to each node `0..num_nodes`
    /// (satisfies $\sum_u t_u = 3 T_{\text{total}}$).
    pub triangles: Vec<u64>,
    /// Global clustering coefficient (transitivity) $C_{\text{global}} = \frac{\sum_u t_u}{\sum_u \binom{k_u}{2}}$,
    /// or `0.0` if the graph contains zero wedges.
    pub global_transitivity: f64,
    /// Mean local clustering coefficient.
    ///
    /// Under default `zero_if_lt2 = true`, equals $\frac{1}{|V|} \sum_{u} C_{\text{local}}(u)$
    /// (`0.0` on an empty graph). Under `zero_if_lt2 = false`, equals `average_clustering_deg_ge2`.
    pub average_clustering: f64,
    /// Mean local clustering coefficient restricted to nodes with undirected degree $k_u \ge 2$,
    /// or `f64::NAN` if no vertex has degree $\ge 2$.
    pub average_clustering_deg_ge2: f64,
}

/// Output of [`k_core_decomposition`] (Batagelj & Zaveršnik 2003).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KCoreResult {
    /// Core number ($k$-shell index) $k_s(v)$ for each node `0..num_nodes`.
    /// Isolated nodes have core number `0`.
    pub core_numbers: Vec<u32>,
    /// Maximum core number (graph degeneracy $\max_v k_s(v)$); `0` for empty or edgeless graphs.
    pub max_core: u32,
}

// ============================================================================
// Sorted-Slice Adaptive Intersection Helpers
// ============================================================================

/// Exponential (galloping) search returning the first index `>= start` where `slice[idx] >= target`.
#[inline]
fn gallop_lower_bound(slice: &[NodeId], start: usize, target: NodeId) -> usize {
    let len = slice.len();
    if start >= len || slice[start] >= target {
        return start;
    }
    let mut step = 1usize;
    let mut lo = start;
    let mut hi = start + 1;
    while hi < len && slice[hi] < target {
        lo = hi;
        step <<= 1;
        hi = start.saturating_add(step).min(len);
    }
    let rel = slice[lo + 1..hi].partition_point(|&v| v < target);
    lo + 1 + rel
}

/// Invokes `f(node, idx_a, idx_b)` for every common `NodeId` in strictly ascending slices `a` and `b`.
///
/// Automatically chooses between tight two-pointer merge and exponential galloping search.
#[inline]
fn intersect_indexed<F>(a: &[NodeId], b: &[NodeId], mut f: F)
where
    F: FnMut(NodeId, usize, usize),
{
    if a.is_empty() || b.is_empty() {
        return;
    }
    if a[a.len() - 1] < b[0] || b[b.len() - 1] < a[0] {
        return;
    }

    if b.len() >= a.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_b = 0usize;
        let len_b = b.len();
        for (idx_a, &target) in a.iter().enumerate() {
            pos_b = gallop_lower_bound(b, pos_b, target);
            if pos_b >= len_b {
                break;
            }
            if b[pos_b] == target {
                f(target, idx_a, pos_b);
                pos_b += 1;
            }
        }
    } else if a.len() >= b.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_a = 0usize;
        let len_a = a.len();
        for (idx_b, &target) in b.iter().enumerate() {
            pos_a = gallop_lower_bound(a, pos_a, target);
            if pos_a >= len_a {
                break;
            }
            if a[pos_a] == target {
                f(target, pos_a, idx_b);
                pos_a += 1;
            }
        }
    } else {
        let mut i = 0usize;
        let mut j = 0usize;
        while i < a.len() && j < b.len() {
            let x = a[i];
            let y = b[j];
            if x == y {
                f(x, i, j);
                i += 1;
                j += 1;
            } else if x < y {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
}

// ============================================================================
// 1. Burt's Structural Holes (Burt 1992, 2004)
// ============================================================================

/// Computes Burt's structural holes metrics (`constraint`, `effective_size`, `efficiency`)
/// on a weighted graph ([`WeightedCsr`]).
///
/// Self-loops are removed and edge weights are symmetrized into mutual tie strengths
/// $z_{uv} \propto w_{uv} + w_{vu}$ (exact `0.5 * (A + A^T)`, leaving already-symmetric
/// matrices identical and preserving the exact scale-invariant ratios $p_{ij}$ and $m_{jq}$
/// for directed graphs).
///
/// All off-diagonal edge weights must be finite and non-negative.
///
/// # Complexity
/// $O(\sum_u d_u^2)$ worst case (often much faster via adaptive galloping intersection),
/// parallelized across nodes via Rayon with zero inner-loop heap allocations.
pub fn structural_holes(graph: &WeightedCsr) -> Result<StructuralHolesResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "structural_holes requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Ok(StructuralHolesResult {
            constraint: Vec::new(),
            effective_size: Vec::new(),
            efficiency: Vec::new(),
        });
    }

    // Validate non-negative off-diagonal weights before symmetrizing.
    for u in 0..n {
        let u_id = u as NodeId;
        for (v, w) in graph.row_entries(u_id) {
            if v != u_id && (!w.is_finite() || w < 0.0) {
                return Err(ScisciError::InvalidInput(format!(
                    "structural_holes requires finite non-negative edge weights, got {w} at ({u}, {v})"
                )));
            }
        }
    }

    let sym = graph.remove_diagonal().symmetrize_average()?;

    let mut inv_z_sum = vec![0.0f64; n];
    let mut inv_z_max = vec![0.0f64; n];
    for u in 0..n {
        let weights = sym.row_weights(u as NodeId);
        if weights.is_empty() {
            continue;
        }
        let mut sum = 0.0f64;
        let mut max_w = 0.0f64;
        for &w in weights {
            sum += w;
            if w > max_w {
                max_w = w;
            }
        }
        if sum > 0.0 {
            inv_z_sum[u] = 1.0 / sum;
        }
        if max_w > 0.0 {
            inv_z_max[u] = 1.0 / max_w;
        }
    }

    let eval_node = |i: usize| -> (f64, f64, f64) {
        let i_id = i as NodeId;
        let targets_i = sym.row_targets(i_id);
        let k_i = targets_i.len();
        let inv_zi = inv_z_sum[i];
        if k_i == 0 || inv_zi == 0.0 {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if k_i == 1 {
            return (1.0, 1.0, 1.0);
        }
        let weights_i = sym.row_weights(i_id);

        let mut constraint_i = 0.0f64;
        let mut total_redundancy = 0.0f64;

        for (idx_j, &j) in targets_i.iter().enumerate() {
            let z_ij = weights_i[idx_j];
            let targets_j = sym.row_targets(j);
            let weights_j = sym.row_weights(j);

            let mut indirect_z = 0.0f64;
            let mut red_z = 0.0f64;

            intersect_indexed(targets_i, targets_j, |q, pos_i, pos_j| {
                let z_iq = weights_i[pos_i];
                let z_jq = weights_j[pos_j];
                // z is symmetric so z_qj == z_jq, hence p_qj = z_jq * inv_z_sum[q].
                indirect_z += z_iq * z_jq * inv_z_sum[q as usize];
                red_z += z_iq * z_jq;
            });

            // p_ij + sum_q p_iq * p_qj = inv_zi * (z_ij + sum_q z_iq * z_qj / Z_q)
            let dyadic_c = inv_zi * (z_ij + indirect_z);
            constraint_i += dyadic_c * dyadic_c;

            // sum_q p_iq * m_jq = inv_zi * inv_z_max[j] * sum_q z_iq * z_jq
            total_redundancy += inv_zi * inv_z_max[j as usize] * red_z;
        }

        let k_f64 = k_i as f64;
        let eff_size = (k_f64 - total_redundancy).clamp(0.0, k_f64);
        let efficiency = (eff_size / k_f64).clamp(0.0, 1.0);
        (constraint_i, eff_size, efficiency)
    };

    let mut constraint = vec![0.0f64; n];
    let mut effective_size = vec![0.0f64; n];
    let mut efficiency = vec![0.0f64; n];

    if sym.nnz() >= PAR_EDGE_THRESHOLD {
        let triples: Vec<(f64, f64, f64)> = (0..n).into_par_iter().map(eval_node).collect();
        for (i, (c, e, eff)) in triples.into_iter().enumerate() {
            constraint[i] = c;
            effective_size[i] = e;
            efficiency[i] = eff;
        }
    } else {
        for i in 0..n {
            let (c, e, eff) = eval_node(i);
            constraint[i] = c;
            effective_size[i] = e;
            efficiency[i] = eff;
        }
    }

    Ok(StructuralHolesResult {
        constraint,
        effective_size,
        efficiency,
    })
}

/// Computes Burt's structural holes metrics (`constraint`, `effective_size`, `efficiency`)
/// on an unweighted graph ([`CsrGraph`]).
///
/// Self-loops are removed and the graph is symmetrized into a simple undirected network
/// ($A \cup A^T$), where $p_{ij} = 1 / k_i$ and $m_{jq} = \mathbb{I}[q \in N(j)]$.
/// Uses the exact Borgatti (1997) identity $E_i = k_i - 2 t_i / k_i$ simultaneously with
/// constraint accumulation in a single parallel pass over neighbor intersections.
///
/// If directed mutual vs. one-way ties should receive 2:1 mutual weights $z_{uv} = a_{uv} + a_{vu}$,
/// call [`structural_holes`] on `graph.to_weighted(1.0)?`.
pub fn structural_holes_unweighted(graph: &CsrGraph) -> Result<StructuralHolesResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "structural_holes_unweighted requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Ok(StructuralHolesResult {
            constraint: Vec::new(),
            effective_size: Vec::new(),
            efficiency: Vec::new(),
        });
    }

    let sym = graph.remove_self_loops().symmetrize()?;
    let inv_deg: Vec<f64> = (0..n)
        .map(|u| {
            let d = sym.degree(u as NodeId);
            if d > 0 {
                1.0 / (d as f64)
            } else {
                0.0
            }
        })
        .collect();

    let eval_node = |i: usize| -> (f64, f64, f64) {
        let i_id = i as NodeId;
        let nbrs_i = sym.neighbors(i_id);
        let k_i = nbrs_i.len();
        if k_i == 0 {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        if k_i == 1 {
            return (1.0, 1.0, 1.0);
        }

        let inv_ki = inv_deg[i];
        let mut sum_sq = 0.0f64;
        let mut two_tri_i = 0u64;

        for &j in nbrs_i {
            let nbrs_j = sym.neighbors(j);
            let mut indirect_inv_deg = 0.0f64;
            let mut common = 0u64;
            intersect_indexed(nbrs_i, nbrs_j, |q, _, _| {
                indirect_inv_deg += inv_deg[q as usize];
                common += 1;
            });
            two_tri_i += common;
            let term = 1.0 + indirect_inv_deg;
            sum_sq += term * term;
        }

        let constraint_i = sum_sq * (inv_ki * inv_ki);
        let k_f64 = k_i as f64;
        let eff_size = (k_f64 - (two_tri_i as f64) * inv_ki).clamp(0.0, k_f64);
        let efficiency = (eff_size / k_f64).clamp(0.0, 1.0);
        (constraint_i, eff_size, efficiency)
    };

    let mut constraint = vec![0.0f64; n];
    let mut effective_size = vec![0.0f64; n];
    let mut efficiency = vec![0.0f64; n];

    if sym.num_edges() >= PAR_EDGE_THRESHOLD {
        let triples: Vec<(f64, f64, f64)> = (0..n).into_par_iter().map(eval_node).collect();
        for (i, (c, e, eff)) in triples.into_iter().enumerate() {
            constraint[i] = c;
            effective_size[i] = e;
            efficiency[i] = eff;
        }
    } else {
        for i in 0..n {
            let (c, e, eff) = eval_node(i);
            constraint[i] = c;
            effective_size[i] = e;
            efficiency[i] = eff;
        }
    }

    Ok(StructuralHolesResult {
        constraint,
        effective_size,
        efficiency,
    })
}

// ============================================================================
// 2. Local & Global Clustering Coefficient (Chiba-Nishizeki Orientation)
// ============================================================================

/// Computes exact per-node triangle counts, local clustering coefficients, average clustering,
/// and global transitivity on a [`CsrGraph`] using default configuration (`zero_if_lt2 = true`).
///
/// Self-loops are removed and directed graphs are symmetrized ($A \cup A^T$).
///
/// # Algorithm
/// Orients every undirected edge $\{u, v\}$ from lower to higher degree rank
/// $(k_u, u) < (k_v, v)$ (Chiba & Nishizeki 1985), preserving strictly sorted out-neighbor lists
/// without re-sorting, then counts triangles via adaptive sorted-slice intersection in
/// $O(E \cdot \alpha(G)) \le O(E^{3/2})$ time.
pub fn clustering_coefficient(graph: &CsrGraph) -> Result<ClusteringResult> {
    clustering_coefficient_with_config(graph, &ClusteringConfig::default())
}

/// Computes exact clustering coefficients with configurable degree-$< 2$ policy.
pub fn clustering_coefficient_with_config(
    graph: &CsrGraph,
    config: &ClusteringConfig,
) -> Result<ClusteringResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "clustering_coefficient requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Ok(ClusteringResult {
            local: Vec::new(),
            triangles: Vec::new(),
            global_transitivity: 0.0,
            average_clustering: 0.0,
            average_clustering_deg_ge2: f64::NAN,
        });
    }

    let sym = graph.remove_self_loops().symmetrize()?;
    let deg: Vec<u32> = sym.out_degrees();

    // Build degree-oriented DAG G+: edge u -> v iff (deg[u], u) < (deg[v], v).
    // Because `sym.neighbors(u)` is already strictly sorted by vertex ID, every row of G+
    // is automatically strictly sorted with zero sorting cost.
    let mut dag_offsets = Vec::with_capacity(n + 1);
    dag_offsets.push(0u64);
    let mut dag_targets = Vec::with_capacity(sym.num_edges() / 2);

    for u in 0..n {
        let u_id = u as NodeId;
        let du = deg[u];
        for &v in sym.neighbors(u_id) {
            let dv = deg[v as usize];
            if du < dv || (du == dv && u_id < v) {
                dag_targets.push(v);
            }
        }
        dag_offsets.push(dag_targets.len() as u64);
    }

    let triangles: Vec<u64> = if dag_targets.len() >= PAR_EDGE_THRESHOLD {
        let atomic_tri: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let offsets_ref = &dag_offsets;
        let targets_ref = &dag_targets;

        (0..n).into_par_iter().for_each(|u| {
            let u_start = offsets_ref[u] as usize;
            let u_end = offsets_ref[u + 1] as usize;
            if u_end - u_start < 2 {
                return;
            }
            let out_u = &targets_ref[u_start..u_end];
            let mut tri_u = 0u64;
            for &v in out_u {
                let v_idx = v as usize;
                let v_start = offsets_ref[v_idx] as usize;
                let v_end = offsets_ref[v_idx + 1] as usize;
                if v_start == v_end {
                    continue;
                }
                let out_v = &targets_ref[v_start..v_end];
                let mut tri_uv = 0u64;
                intersect_indexed(out_u, out_v, |w, _, _| {
                    atomic_tri[w as usize].fetch_add(1, Ordering::Relaxed);
                    tri_uv += 1;
                });
                if tri_uv > 0 {
                    atomic_tri[v_idx].fetch_add(tri_uv, Ordering::Relaxed);
                    tri_u += tri_uv;
                }
            }
            if tri_u > 0 {
                atomic_tri[u].fetch_add(tri_u, Ordering::Relaxed);
            }
        });

        atomic_tri.into_iter().map(AtomicU64::into_inner).collect()
    } else {
        let mut tri = vec![0u64; n];
        for u in 0..n {
            let u_start = dag_offsets[u] as usize;
            let u_end = dag_offsets[u + 1] as usize;
            if u_end - u_start < 2 {
                continue;
            }
            let out_u = &dag_targets[u_start..u_end];
            let mut tri_u = 0u64;
            for &v in out_u {
                let v_idx = v as usize;
                let v_start = dag_offsets[v_idx] as usize;
                let v_end = dag_offsets[v_idx + 1] as usize;
                if v_start == v_end {
                    continue;
                }
                let out_v = &dag_targets[v_start..v_end];
                let mut tri_uv = 0u64;
                intersect_indexed(out_u, out_v, |w, _, _| {
                    tri[w as usize] += 1;
                    tri_uv += 1;
                });
                tri[v_idx] += tri_uv;
                tri_u += tri_uv;
            }
            tri[u] += tri_u;
        }
        tri
    };

    let mut local = vec![0.0f64; n];
    let mut sum_tri_3 = 0u128;
    let mut sum_wedges = 0u128;
    let mut sum_local_ge2 = 0.0f64;
    let mut count_ge2 = 0usize;

    for u in 0..n {
        let k = u64::from(deg[u]);
        let t = triangles[u];
        sum_tri_3 += u128::from(t);
        if k >= 2 {
            let wedges = k * (k - 1) / 2;
            sum_wedges += u128::from(wedges);
            let c_u = (t as f64) / (wedges as f64);
            local[u] = c_u;
            sum_local_ge2 += c_u;
            count_ge2 += 1;
        } else if !config.zero_if_lt2 {
            local[u] = f64::NAN;
        }
    }

    let global_transitivity = if sum_wedges > 0 {
        (sum_tri_3 as f64) / (sum_wedges as f64)
    } else {
        0.0
    };
    let average_clustering_deg_ge2 = if count_ge2 > 0 {
        sum_local_ge2 / (count_ge2 as f64)
    } else {
        f64::NAN
    };
    let average_clustering = if config.zero_if_lt2 {
        sum_local_ge2 / (n as f64)
    } else {
        average_clustering_deg_ge2
    };

    Ok(ClusteringResult {
        local,
        triangles,
        global_transitivity,
        average_clustering,
        average_clustering_deg_ge2,
    })
}

// ============================================================================
// 3. k-Core Decomposition (Batagelj & Zaveršnik 2003, Exact O(V + E))
// ============================================================================

/// Computes the exact $k$-core ($k$-shell) decomposition of a [`CsrGraph`] using the
/// linear-time $O(V + E)$ Batagelj & Zaveršnik (2003) bucket-queue algorithm.
///
/// Self-loops are removed and directed graphs are symmetrized into simple undirected graphs.
/// Coreness $k_s(v)$ is the largest integer $k$ such that $v$ belongs to the maximal induced
/// subgraph in which every vertex has degree $\ge k$.
pub fn k_core_decomposition(graph: &CsrGraph) -> Result<KCoreResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "k_core_decomposition requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let n = graph.num_nodes();
    if n == 0 {
        return Ok(KCoreResult {
            core_numbers: Vec::new(),
            max_core: 0,
        });
    }

    let sym = graph.remove_self_loops().symmetrize()?;
    let mut deg: Vec<u32> = sym.out_degrees();
    let max_deg = deg.iter().copied().max().unwrap_or(0) as usize;
    if max_deg == 0 {
        return Ok(KCoreResult {
            core_numbers: deg,
            max_core: 0,
        });
    }

    // Counting-sort vertices into degree buckets.
    let mut bin = vec![0usize; max_deg + 1];
    for &d in &deg {
        bin[d as usize] += 1;
    }
    let mut start = 0usize;
    for count in &mut bin {
        let num = *count;
        *count = start;
        start += num;
    }

    let mut vert = vec![0u32; n];
    let mut pos = vec![0u32; n];
    for v in 0..n {
        let d = deg[v] as usize;
        let p = bin[d];
        pos[v] = p as u32;
        vert[p] = v as u32;
        bin[d] = p + 1;
    }

    // Restore `bin[d]` to the starting offset of degree bucket `d`.
    for d in (1..=max_deg).rev() {
        bin[d] = bin[d - 1];
    }
    bin[0] = 0;

    // Linear peeling pass.
    for i in 0..n {
        let v = vert[i];
        let dv = deg[v as usize];
        for &u in sym.neighbors(v) {
            let u_idx = u as usize;
            let du = deg[u_idx];
            if du > dv {
                let pu = pos[u_idx] as usize;
                let pw = bin[du as usize];
                let w = vert[pw];
                if u != w {
                    pos[u_idx] = pw as u32;
                    pos[w as usize] = pu as u32;
                    vert[pu] = w;
                    vert[pw] = u;
                }
                bin[du as usize] += 1;
                deg[u_idx] = du - 1;
            }
        }
    }

    let max_core = deg.iter().copied().max().unwrap_or(0);
    Ok(KCoreResult {
        core_numbers: deg,
        max_core,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    fn complete_graph(n: usize) -> CsrGraph {
        let mut edges = Vec::new();
        for u in 0..n as NodeId {
            for v in 0..n as NodeId {
                if u != v {
                    edges.push((u, v));
                }
            }
        }
        CsrGraph::from_edge_pairs(n, &edges, true).unwrap()
    }

    #[test]
    fn structural_holes_complete_star_isolated_pendant_exact() {
        // K_3: C_i = 9/8 = 1.125 (> 1!), E_i = 1.0, Eff_i = 0.5
        let k3 = complete_graph(3);
        let res_u = structural_holes_unweighted(&k3).unwrap();
        let res_w = structural_holes(&k3.to_weighted(1.0).unwrap()).unwrap();
        for i in 0..3 {
            assert_close(res_u.constraint[i], 1.125, 1e-12);
            assert_close(res_u.effective_size[i], 1.0, 1e-12);
            assert_close(res_u.efficiency[i], 0.5, 1e-12);
            assert_close(res_w.constraint[i], 1.125, 1e-12);
            assert_close(res_w.effective_size[i], 1.0, 1e-12);
            assert_close(res_w.efficiency[i], 0.5, 1e-12);
        }

        // K_4: C_i = 25/27, E_i = 1.0, Eff_i = 1/3
        let k4 = complete_graph(4);
        let res4 = structural_holes_unweighted(&k4).unwrap();
        for i in 0..4 {
            assert_close(res4.constraint[i], 25.0 / 27.0, 1e-12);
            assert_close(res4.effective_size[i], 1.0, 1e-12);
            assert_close(res4.efficiency[i], 1.0 / 3.0, 1e-12);
        }

        // K_5: C_i = (2*5-3)^2 / (5-1)^3 = 49/64, E_i = 1.0, Eff_i = 0.25
        let k5 = complete_graph(5);
        let res5 = structural_holes_unweighted(&k5).unwrap();
        for i in 0..5 {
            assert_close(res5.constraint[i], 49.0 / 64.0, 1e-12);
            assert_close(res5.effective_size[i], 1.0, 1e-12);
            assert_close(res5.efficiency[i], 0.25, 1e-12);
        }

        // Star S_4 (center 0 -> leaves 1..=4) + isolated node 5 + self-loop on node 5.
        let star =
            CsrGraph::from_edge_pairs(6, &[(0, 1), (0, 2), (0, 3), (0, 4), (5, 5)], false).unwrap();
        let res_s = structural_holes_unweighted(&star).unwrap();
        // Center 0: C=1/4, E=4, Eff=1
        assert_close(res_s.constraint[0], 0.25, 1e-12);
        assert_close(res_s.effective_size[0], 4.0, 1e-12);
        assert_close(res_s.efficiency[0], 1.0, 1e-12);
        // Leaves 1..=4: pendant => C=1, E=1, Eff=1
        for leaf in 1..=4 {
            assert_close(res_s.constraint[leaf], 1.0, 1e-12);
            assert_close(res_s.effective_size[leaf], 1.0, 1e-12);
            assert_close(res_s.efficiency[leaf], 1.0, 1e-12);
        }
        // Isolated node 5 (even with self-loop): all NaN
        assert!(res_s.constraint[5].is_nan());
        assert!(res_s.effective_size[5].is_nan());
        assert!(res_s.efficiency[5].is_nan());
    }

    #[test]
    fn structural_holes_weighted_asymmetric_triangle_and_pendant() {
        // Undirected triangle (0-1: w=1, 0-2: w=3, 1-2: w=6) plus heavy pendant (1-3: w=12).
        // Z_0 = 4, max_0 = 3
        // Z_1 = 1 + 6 + 12 = 19, max_1 = 12
        // Z_2 = 3 + 6 = 9, max_2 = 6
        // Z_3 = 12, max_3 = 12
        // For node 0:
        //   j=1, q=2: p_01=1/4, p_02=3/4, p_21=6/9=2/3, m_12=6/12=1/2
        //     c_01 = (1/4 + (3/4)*(2/3))^2 = (3/4)^2 = 9/16
        //     red_01 = p_02 * m_12 = 3/8
        //   j=2, q=1: p_02=3/4, p_01=1/4, p_12=6/19, m_21=6/6=1
        //     c_02 = (3/4 + (1/4)*(6/19))^2 = (63/76)^2
        //     red_02 = p_01 * m_21 = 1/4
        //   C_0 = 9/16 + (63/76)^2
        //   E_0 = 2 - (3/8 + 1/4) = 11/8 = 1.375
        //   Eff_0 = 11/16 = 0.6875
        let w = WeightedCsr::from_weighted_pairs(
            4,
            &[
                (0, 1, 1.0),
                (1, 0, 1.0),
                (0, 2, 3.0),
                (2, 0, 3.0),
                (1, 2, 6.0),
                (2, 1, 6.0),
                (1, 3, 12.0),
                (3, 1, 12.0),
            ],
            true,
        )
        .unwrap();
        let res = structural_holes(&w).unwrap();
        let expected_c0 = 9.0 / 16.0 + (63.0 / 76.0_f64).powi(2);
        assert_close(res.constraint[0], expected_c0, 1e-12);
        assert_close(res.effective_size[0], 1.375, 1e-12);
        assert_close(res.efficiency[0], 0.6875, 1e-12);
        assert_close(res.constraint[3], 1.0, 1e-12);
        assert_close(res.effective_size[3], 1.0, 1e-12);
        assert_close(res.efficiency[3], 1.0, 1e-12);

        // Directed input where z_uv = w_uv + w_vu (0->1 w=2, 1->0 w=1 => mutual 3; 0->2 w=3 => mutual 3):
        // Node 0 has two equal-strength ties (3 and 3) with no link between 1 and 2 => C_0 = 0.5, E_0 = 2.0.
        let dir =
            WeightedCsr::from_weighted_pairs(3, &[(0, 1, 2.0), (1, 0, 1.0), (0, 2, 3.0)], true)
                .unwrap();
        let res_dir = structural_holes(&dir).unwrap();
        assert_close(res_dir.constraint[0], 0.5, 1e-12);
        assert_close(res_dir.effective_size[0], 2.0, 1e-12);
        assert_close(res_dir.efficiency[0], 1.0, 1e-12);
    }

    #[test]
    fn structural_holes_rejects_negative_weights_and_nonsquare() {
        let neg = WeightedCsr::from_weighted_pairs(2, &[(0, 1, -1.0)], true).unwrap();
        assert!(structural_holes(&neg).is_err());

        let rect = CsrGraph::empty(2, 3);
        assert!(structural_holes_unweighted(&rect).is_err());
        assert!(clustering_coefficient(&rect).is_err());
        assert!(k_core_decomposition(&rect).is_err());
    }

    #[test]
    fn clustering_coefficient_exact_triangles_transitivity_and_config() {
        // Triangle (0-1-2) + pendant leaf 3 attached to 2 + isolated node 4.
        let g = CsrGraph::from_edge_pairs(5, &[(0, 1), (1, 2), (0, 2), (2, 3)], true).unwrap();
        let res = clustering_coefficient(&g).unwrap();

        assert_eq!(res.triangles, vec![1, 1, 1, 0, 0]);
        assert_close(res.local[0], 1.0, 1e-12);
        assert_close(res.local[1], 1.0, 1e-12);
        assert_close(res.local[2], 1.0 / 3.0, 1e-12);
        assert_close(res.local[3], 0.0, 1e-12);
        assert_close(res.local[4], 0.0, 1e-12);
        // Total wedges: 1 + 1 + 3 + 0 + 0 = 5; sum(triangles) = 3 => transitivity = 3/5 = 0.6.
        assert_close(res.global_transitivity, 0.6, 1e-12);
        assert_close(res.average_clustering, (7.0 / 3.0) / 5.0, 1e-12);
        assert_close(res.average_clustering_deg_ge2, 7.0 / 9.0, 1e-12);

        // With zero_if_lt2 = false: nodes 3 and 4 become NaN, average equals deg_ge2 average.
        let res_nan =
            clustering_coefficient_with_config(&g, &ClusteringConfig { zero_if_lt2: false })
                .unwrap();
        assert!(res_nan.local[3].is_nan());
        assert!(res_nan.local[4].is_nan());
        assert_close(res_nan.average_clustering, 7.0 / 9.0, 1e-12);

        // K_6: every node participates in C(5, 2) = 10 triangles, local = global = 1.0.
        let k6 = complete_graph(6);
        let res6 = clustering_coefficient(&k6).unwrap();
        assert_eq!(res6.triangles, vec![10; 6]);
        assert_close(res6.global_transitivity, 1.0, 1e-12);
        assert_close(res6.average_clustering, 1.0, 1e-12);

        // Empty graph & edgeless graph.
        let empty = CsrGraph::empty(0, 0);
        let re = clustering_coefficient(&empty).unwrap();
        assert!(re.local.is_empty());
        assert_close(re.global_transitivity, 0.0, 1e-12);
        assert_close(re.average_clustering, 0.0, 1e-12);
        assert!(re.average_clustering_deg_ge2.is_nan());
    }

    #[test]
    fn k_core_decomposition_layered_shells_and_edge_cases() {
        // K_4 on {0,1,2,3} (3-core),
        // Triangle extension node 4 connected to {2, 3} (2-core),
        // Path 4-5-6 (1-core for 5, 6),
        // Isolated node 7 (0-core).
        let mut edges = Vec::new();
        for u in 0..4u32 {
            for v in (u + 1)..4u32 {
                edges.push((u, v));
            }
        }
        edges.extend_from_slice(&[(4, 2), (4, 3), (4, 5), (5, 6)]);
        let g = CsrGraph::from_edge_pairs(8, &edges, true).unwrap();

        let kc = k_core_decomposition(&g).unwrap();
        assert_eq!(kc.max_core, 3);
        assert_eq!(kc.core_numbers, vec![3, 3, 3, 3, 2, 1, 1, 0]);

        // Empty and edgeless graphs.
        let empty = CsrGraph::empty(0, 0);
        let kc_empty = k_core_decomposition(&empty).unwrap();
        assert!(kc_empty.core_numbers.is_empty());
        assert_eq!(kc_empty.max_core, 0);

        let edgeless = CsrGraph::empty(4, 4);
        let kc_edgeless = k_core_decomposition(&edgeless).unwrap();
        assert_eq!(kc_edgeless.core_numbers, vec![0, 0, 0, 0]);
        assert_eq!(kc_edgeless.max_core, 0);
    }

    #[test]
    fn topology_parallel_path_parity_on_larger_graph() {
        // Construct a deterministic graph with > PAR_EDGE_THRESHOLD directed edges (after
        // symmetrization) to exercise the parallel paths of structural_holes and clustering.
        // 30 disjoint K_25 cliques => 750 nodes, 30 * 25 * 24 = 18,000 undirected directed-half edges.
        let num_cliques = 30usize;
        let clique_size = 25usize;
        let n = num_cliques * clique_size;
        let mut edges = Vec::with_capacity(num_cliques * clique_size * (clique_size - 1) / 2);
        for c in 0..num_cliques {
            let base = (c * clique_size) as NodeId;
            for i in 0..clique_size as NodeId {
                for j in (i + 1)..clique_size as NodeId {
                    edges.push((base + i, base + j));
                }
            }
        }
        let g = CsrGraph::from_edge_pairs(n, &edges, true).unwrap();

        // Expected analytical values for K_25:
        // triangles per node = C(24, 2) = 276; local = global = 1.0; k-core = 24;
        // constraint = (2*25 - 3)^2 / 24^3 = 47^2 / 13824; E = 1.0; Eff = 1/24.
        let cl = clustering_coefficient(&g).unwrap();
        assert!(cl.triangles.iter().all(|&t| t == 276));
        assert_close(cl.global_transitivity, 1.0, 1e-12);
        assert_close(cl.average_clustering, 1.0, 1e-12);

        let kc = k_core_decomposition(&g).unwrap();
        assert_eq!(kc.max_core, 24);
        assert!(kc.core_numbers.iter().all(|&k| k == 24));

        let expected_c = (47.0_f64 * 47.0) / (24.0_f64.powi(3));
        let sh_u = structural_holes_unweighted(&g).unwrap();
        let sh_w = structural_holes(&g.to_weighted(2.5).unwrap()).unwrap();
        for i in 0..n {
            assert_close(sh_u.constraint[i], expected_c, 1e-11);
            assert_close(sh_u.effective_size[i], 1.0, 1e-11);
            assert_close(sh_u.efficiency[i], 1.0 / 24.0, 1e-11);
            assert_close(sh_w.constraint[i], expected_c, 1e-11);
            assert_close(sh_w.effective_size[i], 1.0, 1e-11);
            assert_close(sh_w.efficiency[i], 1.0 / 24.0, 1e-11);
        }
    }

    #[test]
    fn topology_matches_bruteforce_reference_on_skewed_hub_graph() {
        // Skewed graph: hub 0 connected to 1..=40 (degree 40), plus deterministic sparse
        // chords among low-degree nodes (degree 1..=3) so gallop ratio >= 16 is exercised!
        let n = 45usize;
        let mut w_edges = Vec::new();
        let mut u_edges = Vec::new();
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };

        for v in 1..=40u32 {
            let wt = ((next_u64() % 9) + 1) as f64;
            w_edges.push((0, v, wt));
            w_edges.push((v, 0, wt));
            u_edges.push((0, v));
            u_edges.push((v, 0));
        }
        // Add 60 deterministic extra edges among 1..45.
        for _ in 0..60 {
            let a = (next_u64() % (n as u64)) as u32;
            let b = (next_u64() % (n as u64)) as u32;
            if a != b {
                let wt = ((next_u64() % 5) + 1) as f64;
                w_edges.push((a, b, wt));
                w_edges.push((b, a, wt));
                u_edges.push((a, b));
                u_edges.push((b, a));
            }
        }

        let wg = WeightedCsr::from_weighted_pairs(n, &w_edges, true).unwrap();
        let ug = CsrGraph::from_edge_pairs(n, &u_edges, true).unwrap();

        // Build dense adjacency matrix for brute-force O(N^3) verification.
        let mut adj = vec![vec![0.0f64; n]; n];
        for (u, row) in adj.iter_mut().enumerate() {
            for (v, w) in wg.row_entries(u as NodeId) {
                row[v as usize] = w;
            }
        }

        // 1. Brute-force Burt's structural holes (weighted).
        let sh = structural_holes(&wg).unwrap();
        let z_sum: Vec<f64> = (0..n).map(|i| adj[i].iter().sum()).collect();
        let z_max: Vec<f64> = (0..n)
            .map(|i| adj[i].iter().copied().fold(0.0f64, f64::max))
            .collect();
        for i in 0..n {
            let nbrs_i: Vec<usize> = (0..n).filter(|&j| adj[i][j] > 0.0).collect();
            if nbrs_i.is_empty() {
                assert!(sh.constraint[i].is_nan());
                assert!(sh.effective_size[i].is_nan());
                assert!(sh.efficiency[i].is_nan());
                continue;
            }
            let mut c_ref = 0.0;
            let mut e_ref = 0.0;
            for &j in &nbrs_i {
                let p_ij = adj[i][j] / z_sum[i];
                let mut indirect = 0.0;
                let mut red = 0.0;
                for &q in &nbrs_i {
                    if adj[j][q] > 0.0 {
                        let p_iq = adj[i][q] / z_sum[i];
                        let p_qj = adj[q][j] / z_sum[q];
                        let m_jq = adj[j][q] / z_max[j];
                        indirect += p_iq * p_qj;
                        red += p_iq * m_jq;
                    }
                }
                c_ref += (p_ij + indirect).powi(2);
                e_ref += 1.0 - red;
            }
            assert_close(sh.constraint[i], c_ref, 1e-11);
            assert_close(sh.effective_size[i], e_ref, 1e-11);
            assert_close(sh.efficiency[i], e_ref / (nbrs_i.len() as f64), 1e-11);
        }

        // 2. Brute-force triangle counts.
        let cl = clustering_coefficient(&ug).unwrap();
        let mut tri_ref = vec![0u64; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if adj[i][j] == 0.0 {
                    continue;
                }
                for k in (j + 1)..n {
                    if adj[i][k] > 0.0 && adj[j][k] > 0.0 {
                        tri_ref[i] += 1;
                        tri_ref[j] += 1;
                        tri_ref[k] += 1;
                    }
                }
            }
        }
        assert_eq!(cl.triangles, tri_ref);

        // 3. Exact k-core mathematical invariant verification.
        let kc = k_core_decomposition(&ug).unwrap();
        for k in 1..=kc.max_core {
            let in_core: Vec<bool> = kc.core_numbers.iter().map(|&c| c >= k).collect();
            for v in 0..n {
                if in_core[v] {
                    let deg_in_core = ug
                        .neighbors(v as NodeId)
                        .iter()
                        .filter(|&&u| in_core[u as usize])
                        .count();
                    assert!(
                        deg_in_core >= k as usize,
                        "node {v} has core {} >= {k} but induced degree {deg_in_core}",
                        kc.core_numbers[v]
                    );
                }
            }
            // Verify maximality via iterative peeling to k-core.
            let mut alive = vec![true; n];
            loop {
                let mut changed = false;
                for v in 0..n {
                    if !alive[v] {
                        continue;
                    }
                    let d = ug
                        .neighbors(v as NodeId)
                        .iter()
                        .filter(|&&u| alive[u as usize])
                        .count();
                    if d < k as usize {
                        alive[v] = false;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            assert_eq!(in_core, alive);
        }
    }
}
