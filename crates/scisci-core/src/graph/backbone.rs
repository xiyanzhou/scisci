//! Multiscale disparity backbone extraction, Schubert-Glanzel normalization, and thresholding.
//!
//! All filters operate directly on flat [`WeightedCsr`] matrices in $O(\text{nnz})$ time and
//! $O(\text{nnz} + N)$ memory, never materializing dense $N \times N$ arrays.

use rayon::prelude::*;

use crate::graph::csr::WeightedCsr;
use crate::{NodeId, Result, ScisciError};

/// Minimum nonzero count before Rayon parallelism is engaged in CSR filtering passes.
const PAR_FILTER_NNZ_THRESHOLD: usize = 65_536;

/// Configuration for Serrano, Boguna & Vespignani (2009) multiscale backbone extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackboneConfig {
    /// Significance level `alpha` in `[0.0, 1.0]` (default: `0.05`).
    /// Edges with disparity p-value `alpha_ij < alpha` are retained.
    pub alpha: f64,
    /// When `false` (default, `pyscisci` parity), evaluates each directed edge `(i, j)` using
    /// source node `i`'s strength and out-degree alone.
    /// When `true` (Serrano et al. 2009 undirected networks), retains `{i, j}` if it is
    /// statistically significant from *either* endpoint `i` or `j` (expects a symmetric matrix).
    pub undirected: bool,
    /// When `true`, preserves edges incident to degree-1 nodes (`k_i == 1`, or `k_i == 1 || k_j == 1`
    /// when `undirected == true`). Defaults to `false` (strict Serrano criterion `k > 1`).
    pub keep_degree1: bool,
}

impl Default for BackboneConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            undirected: false,
            keep_degree1: false,
        }
    }
}

/// Evaluates Serrano et al. (2009) disparity p-value $\alpha_{ij} = (1 - p_{ij})^{k_i - 1}$
/// with full `f64` accuracy using `ln_1p` for high-degree hubs.
#[inline]
fn disparity_alpha(weight: f64, strength: f64, degree: usize) -> f64 {
    if degree <= 1 || strength <= 0.0 {
        return 1.0;
    }
    let p = (weight / strength).clamp(0.0, 1.0);
    if p >= 1.0 {
        return 0.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    (((degree - 1) as f64) * (-p).ln_1p()).exp()
}

#[inline]
fn passes_endpoint(
    weight: f64,
    strength: f64,
    degree: usize,
    alpha: f64,
    keep_degree1: bool,
) -> bool {
    if degree > 1 {
        disparity_alpha(weight, strength, degree) < alpha
    } else {
        keep_degree1 && degree == 1
    }
}

/// Extracts the multiscale disparity backbone of a positive-weighted CSR network
/// (Serrano, Boguna & Vespignani 2009, *PNAS*).
///
/// For each positive edge weight $w_{ij} > 0$, row strength $s_i = \sum_j w_{ij}$, positive
/// degree $k_i = |\{j: w_{ij} > 0\}|$, and normalized weight $p_{ij} = w_{ij} / s_i$:
/// $$\alpha_{ij} = (1 - p_{ij})^{k_i - 1} \quad (k_i > 1)$$
///
/// - `undirected = false`: keeps `(i, j)` iff `(k_i > 1 && alpha_ij < alpha)` (or `keep_degree1 && k_i == 1`).
/// - `undirected = true`: keeps `(i, j)` iff endpoint `i` OR endpoint `j` passes the threshold.
///
/// Returns an error if `alpha` is outside `[0.0, 1.0]`, if `undirected == true` on a non-square
/// matrix, or if any edge weight is negative or non-finite.
pub fn extract_multiscale_backbone(
    graph: &WeightedCsr,
    config: &BackboneConfig,
) -> Result<WeightedCsr> {
    if !config.alpha.is_finite() || config.alpha < 0.0 || config.alpha > 1.0 {
        return Err(ScisciError::InvalidInput(format!(
            "backbone alpha must be finite and in [0.0, 1.0], got {}",
            config.alpha
        )));
    }
    if config.undirected && graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "undirected backbone requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }

    let num_rows = graph.num_rows();
    let num_cols = graph.num_cols();
    if num_rows == 0 || num_cols == 0 || graph.nnz() == 0 {
        return Ok(WeightedCsr::empty(num_rows, num_cols));
    }

    // Validate positive/non-negative weights and compute exact positive degrees & strengths.
    let mut row_degrees = vec![0usize; num_rows];
    let mut row_strengths = vec![0.0f64; num_rows];
    for u in 0..num_rows {
        let mut deg = 0usize;
        let mut strength = 0.0f64;
        for &w in graph.row_weights(u as NodeId) {
            if !w.is_finite() || w < 0.0 {
                return Err(ScisciError::InvalidInput(format!(
                    "disparity backbone requires non-negative finite weights, found {w} in row {u}"
                )));
            }
            if w > 0.0 {
                deg += 1;
                strength += w;
            }
        }
        row_degrees[u] = deg;
        row_strengths[u] = strength;
    }

    let alpha = config.alpha;
    let undirected = config.undirected;
    let keep_deg1 = config.keep_degree1;

    let filter_row = |u: usize, out_t: &mut Vec<NodeId>, out_w: &mut Vec<f64>| -> u64 {
        let k_u = row_degrees[u];
        if k_u == 0 {
            return 0;
        }
        let s_u = row_strengths[u];
        let mut kept = 0u64;
        for (v, w) in graph.row_entries(u as NodeId) {
            if w <= 0.0 {
                continue;
            }
            let keep = if undirected {
                passes_endpoint(w, s_u, k_u, alpha, keep_deg1)
                    || passes_endpoint(
                        w,
                        row_strengths[v as usize],
                        row_degrees[v as usize],
                        alpha,
                        keep_deg1,
                    )
            } else {
                passes_endpoint(w, s_u, k_u, alpha, keep_deg1)
            };
            if keep {
                out_t.push(v);
                out_w.push(w);
                kept += 1;
            }
        }
        kept
    };

    if graph.nnz() < PAR_FILTER_NNZ_THRESHOLD {
        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.push(0u64);
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        for u in 0..num_rows {
            let _ = filter_row(u, &mut targets, &mut weights);
            offsets.push(targets.len() as u64);
        }
        return WeightedCsr::from_raw_parts(num_rows, num_cols, offsets, targets, weights);
    }

    let num_chunks = (rayon::current_num_threads() * 4).clamp(1, num_rows);
    let rows_per_chunk = num_rows.div_ceil(num_chunks);
    let chunks: Vec<(Vec<u64>, Vec<NodeId>, Vec<f64>)> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * rows_per_chunk;
            let end = ((chunk_idx + 1) * rows_per_chunk).min(num_rows);
            let mut row_lens = Vec::with_capacity(end.saturating_sub(start));
            let mut t = Vec::new();
            let mut w = Vec::new();
            for u in start..end {
                row_lens.push(filter_row(u, &mut t, &mut w));
            }
            (row_lens, t, w)
        })
        .collect();

    let total_nnz: usize = chunks.iter().map(|c| c.1.len()).sum();
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0u64);
    let mut targets = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);
    let mut acc = 0u64;
    for (lens, t, w) in chunks {
        for len in lens {
            acc += len;
            offsets.push(acc);
        }
        targets.extend_from_slice(&t);
        weights.extend_from_slice(&w);
    }

    WeightedCsr::from_raw_parts(num_rows, num_cols, offsets, targets, weights)
}

/// Applies Schubert & Glanzel (2006, *Scientometrics* 69:409) sparse matrix normalization.
///
/// With row sums $r_i = \sum_j A_{ij}$, column sums $c_j = \sum_i A_{ij}$, and grand total
/// $T = \sum_{i,j} A_{ij}$, each nonzero entry $(i, j)$ is scaled in $O(\text{nnz})$ time and
/// $O(\text{nnz} + N)$ memory as:
/// $$M_{ij} = \frac{A_{ij} / r_i}{c_j / (T - r_i)} = \frac{A_{ij}(T - r_i)}{r_i c_j}$$
///
/// Entries where $r_i = 0$, $c_j = 0$, or $T = r_i$ (as well as non-finite or zero results)
/// evaluate to `0.0` and are omitted to preserve sparse CSR invariants.
pub fn schubert_glanzel_normalization(graph: &WeightedCsr) -> WeightedCsr {
    let num_rows = graph.num_rows();
    let num_cols = graph.num_cols();
    if num_rows == 0 || num_cols == 0 || graph.nnz() == 0 {
        return WeightedCsr::empty(num_rows, num_cols);
    }

    let row_sums = graph.row_strengths();
    let col_sums = graph.col_strengths();
    let total: f64 = row_sums.iter().sum();

    let scale_row = |u: usize, out_t: &mut Vec<NodeId>, out_w: &mut Vec<f64>| -> u64 {
        let r_i = row_sums[u];
        let rem = total - r_i;
        if r_i == 0.0 || rem == 0.0 || !r_i.is_finite() || !rem.is_finite() {
            return 0;
        }
        let row_factor = rem / r_i;
        let mut kept = 0u64;
        for (v, w) in graph.row_entries(u as NodeId) {
            let c_j = col_sums[v as usize];
            if c_j == 0.0 || !c_j.is_finite() {
                continue;
            }
            let val = (w * row_factor) / c_j;
            if val != 0.0 && val.is_finite() {
                out_t.push(v);
                out_w.push(val);
                kept += 1;
            }
        }
        kept
    };

    if graph.nnz() < PAR_FILTER_NNZ_THRESHOLD {
        let mut offsets = Vec::with_capacity(num_rows + 1);
        offsets.push(0u64);
        let mut targets = Vec::with_capacity(graph.nnz());
        let mut weights = Vec::with_capacity(graph.nnz());
        for u in 0..num_rows {
            let _ = scale_row(u, &mut targets, &mut weights);
            offsets.push(targets.len() as u64);
        }
        return WeightedCsr::from_raw_parts(num_rows, num_cols, offsets, targets, weights)
            .expect("Schubert-Glanzel CSR invariants must hold");
    }

    let num_chunks = (rayon::current_num_threads() * 4).clamp(1, num_rows);
    let rows_per_chunk = num_rows.div_ceil(num_chunks);
    let chunks: Vec<(Vec<u64>, Vec<NodeId>, Vec<f64>)> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let start = chunk_idx * rows_per_chunk;
            let end = ((chunk_idx + 1) * rows_per_chunk).min(num_rows);
            let mut row_lens = Vec::with_capacity(end.saturating_sub(start));
            let mut t = Vec::new();
            let mut w = Vec::new();
            for u in start..end {
                row_lens.push(scale_row(u, &mut t, &mut w));
            }
            (row_lens, t, w)
        })
        .collect();

    let total_nnz: usize = chunks.iter().map(|c| c.1.len()).sum();
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0u64);
    let mut targets = Vec::with_capacity(total_nnz);
    let mut weights = Vec::with_capacity(total_nnz);
    let mut acc = 0u64;
    for (lens, t, w) in chunks {
        for len in lens {
            acc += len;
            offsets.push(acc);
        }
        targets.extend_from_slice(&t);
        weights.extend_from_slice(&w);
    }

    WeightedCsr::from_raw_parts(num_rows, num_cols, offsets, targets, weights)
        .expect("Schubert-Glanzel CSR invariants must hold")
}

/// Filters a weighted CSR network by edge weight threshold `tau`.
///
/// Convenience free-function wrapper around [`WeightedCsr::threshold_network`].
pub fn threshold_network(graph: &WeightedCsr, tau: f64, inclusive: bool) -> WeightedCsr {
    graph.threshold_network(tau, inclusive)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn backbone_directed_vs_undirected_and_degree1() {
        // Symmetric 4-node graph:
        // Node 0: edges to 1 (w=90), 2 (w=5), 3 (w=5) -> s0=100, k0=3
        //   p01=0.9 -> alpha01 = (0.1)^2 = 0.01 < 0.05 (PASS)
        //   p02=0.05 -> alpha02 = (0.95)^2 = 0.9025 >= 0.05 (FAIL)
        // Node 1: edges to 0 (w=90), 2 (w=90) -> s1=180, k1=2
        //   p10=0.5 -> alpha10 = (0.5)^1 = 0.5 >= 0.05 (FAIL from 1!)
        //   p12=0.5 -> alpha12 = 0.5 >= 0.05 (FAIL)
        // Node 2: edges to 0 (w=5), 1 (w=90) -> s2=95, k2=2
        //   p21=90/95 -> alpha21 = 5/95 = 0.05263 >= 0.05 (FAIL)
        // Node 3: edge to 0 (w=5) -> s3=5, k3=1 (degree-1 leaf!)
        let edges = vec![
            (0, 1, 90.0),
            (0, 2, 5.0),
            (0, 3, 5.0),
            (1, 0, 90.0),
            (1, 2, 90.0),
            (2, 0, 5.0),
            (2, 1, 90.0),
            (3, 0, 5.0),
        ];
        let g = WeightedCsr::from_weighted_pairs(4, &edges, false).unwrap();

        // Directed (pyscisci parity): ONLY (0, 1) passes!
        let dir = extract_multiscale_backbone(&g, &BackboneConfig::default()).unwrap();
        assert_eq!(dir.nnz(), 1);
        assert_eq!(dir.edge_weight(0, 1), Some(90.0));
        assert_eq!(dir.edge_weight(1, 0), None);

        // Undirected (Serrano 2009): BOTH (0, 1) and (1, 0) pass!
        let undir = extract_multiscale_backbone(
            &g,
            &BackboneConfig {
                alpha: 0.05,
                undirected: true,
                keep_degree1: false,
            },
        )
        .unwrap();
        assert_eq!(undir.nnz(), 2);
        assert_eq!(undir.edge_weight(0, 1), Some(90.0));
        assert_eq!(undir.edge_weight(1, 0), Some(90.0));
        assert_eq!(undir.edge_weight(3, 0), None);

        // Undirected + keep_degree1=true: keeps {0, 1} AND leaf edge {0, 3} symmetrically!
        let undir_deg1 = extract_multiscale_backbone(
            &g,
            &BackboneConfig {
                alpha: 0.05,
                undirected: true,
                keep_degree1: true,
            },
        )
        .unwrap();
        assert_eq!(undir_deg1.nnz(), 4);
        assert_eq!(undir_deg1.edge_weight(0, 3), Some(5.0));
        assert_eq!(undir_deg1.edge_weight(3, 0), Some(5.0));
    }

    #[test]
    fn backbone_single_edge_and_validation() {
        // 1-nnz graph (triggers pyscisci .squeeze() crash!)
        let single = WeightedCsr::from_weighted_pairs(2, &[(0, 1, 10.0)], false).unwrap();
        let dropped = extract_multiscale_backbone(&single, &BackboneConfig::default()).unwrap();
        assert_eq!(dropped.nnz(), 0);

        let kept = extract_multiscale_backbone(
            &single,
            &BackboneConfig {
                alpha: 0.05,
                undirected: false,
                keep_degree1: true,
            },
        )
        .unwrap();
        assert_eq!(kept.nnz(), 1);
        assert_eq!(kept.edge_weight(0, 1), Some(10.0));

        // Negative weights & invalid alpha rejected
        let neg = WeightedCsr::from_weighted_pairs(2, &[(0, 1, -1.0)], false).unwrap();
        assert!(extract_multiscale_backbone(&neg, &BackboneConfig::default()).is_err());
        assert!(extract_multiscale_backbone(
            &single,
            &BackboneConfig {
                alpha: -0.1,
                ..Default::default()
            }
        )
        .is_err());
        assert!(extract_multiscale_backbone(
            &single,
            &BackboneConfig {
                alpha: f64::NAN,
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn schubert_glanzel_exact_and_edge_cases() {
        // A = [[4, 2], [1, 3]]
        // r0=6, r1=4, c0=5, c1=5, T=10
        // M00 = 4*(10-6)/(6*5) = 16/30 = 8/15
        // M01 = 2*(10-6)/(6*5) = 8/30  = 4/15
        // M10 = 1*(10-4)/(4*5) = 6/20  = 3/10
        // M11 = 3*(10-4)/(4*5) = 18/20 = 9/10
        let g = WeightedCsr::from_weighted_pairs(
            2,
            &[(0, 0, 4.0), (0, 1, 2.0), (1, 0, 1.0), (1, 1, 3.0)],
            false,
        )
        .unwrap();
        let m = schubert_glanzel_normalization(&g);
        assert_close(m.edge_weight(0, 0).unwrap(), 8.0 / 15.0, 1e-12);
        assert_close(m.edge_weight(0, 1).unwrap(), 4.0 / 15.0, 1e-12);
        assert_close(m.edge_weight(1, 0).unwrap(), 3.0 / 10.0, 1e-12);
        assert_close(m.edge_weight(1, 1).unwrap(), 9.0 / 10.0, 1e-12);

        // Single non-empty row: T == r_0 -> T - r_0 == 0 -> safely omitted (no NaN/inf!)
        let single_row = WeightedCsr::from_weighted_pairs(2, &[(0, 1, 5.0)], false).unwrap();
        let m_single = schubert_glanzel_normalization(&single_row);
        assert_eq!(m_single.nnz(), 0);

        // Empty graph
        let empty = WeightedCsr::empty(0, 0);
        assert!(schubert_glanzel_normalization(&empty).is_empty());
    }

    #[test]
    fn backbone_and_schubert_glanzel_parallel_paths() {
        // 1,000 nodes, each with 1 strong edge (w=100) and 69 weak edges (w=1) -> 70,000 nnz > PAR_FILTER_NNZ_THRESHOLD
        let n = 1_000usize;
        let deg = 70usize;
        let mut rows = Vec::with_capacity(n * deg);
        let mut cols = Vec::with_capacity(n * deg);
        let mut weights = Vec::with_capacity(n * deg);
        for u in 0..n as u32 {
            for k in 0..deg as u32 {
                rows.push(u);
                cols.push((u + k + 1) % n as u32);
                weights.push(if k == 0 { 100.0 } else { 1.0 });
            }
        }
        let g = WeightedCsr::from_edges(n, &rows, &cols, &weights, false).unwrap();

        // Strong edge: p = 100/169 ~= 0.5917, alpha = (69/169)^69 << 1e-20 (PASS)
        // Weak edge:   p = 1/169, alpha = (168/169)^69 ~= 0.664 >= 0.05 (FAIL)
        let bb = extract_multiscale_backbone(&g, &BackboneConfig::default()).unwrap();
        assert_eq!(bb.nnz(), n);
        for u in 0..n as u32 {
            assert_eq!(bb.row_targets(u), &[(u + 1) % n as u32]);
            assert_close(bb.row_weights(u)[0], 100.0, 1e-12);
        }

        // Schubert-Glanzel on regular row/col sum graph: r_i = c_j = 169, T = 169_000
        // M_ij = w_ij * (T - r_i) / (r_i * c_j) = w_ij * 999 / 169
        let sg = schubert_glanzel_normalization(&g);
        assert_eq!(sg.nnz(), n * deg);
        let expected_strong = 100.0 * 999.0 / 169.0;
        let expected_weak = 1.0 * 999.0 / 169.0;
        assert_close(sg.edge_weight(0, 1).unwrap(), expected_strong, 1e-9);
        assert_close(sg.edge_weight(0, 2).unwrap(), expected_weak, 1e-9);
    }
}
