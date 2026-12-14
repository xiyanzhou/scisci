//! Sparse PageRank, eigenvector centrality, and iterative connected components.
//!
//! - [`sparse_pagerank`]: lock-free Rayon pull-based CSC SpMV with dangling-node redistribution,
//!   optional personalization/initialization/dangling vectors, and scale-invariant L1 convergence.
//! - [`sparse_eigenvector_centrality`]: lock-free Rayon pull-based CSC SpMV defaulting to the
//!   shifted `(A + I)` operator to prevent periodic/bipartite oscillation.
//! - [`largest_connected_component`] and [`connected_components`]: iterative Union-Find (weak)
//!   and iterative Tarjan SCC (strong) with zero recursion stack overflow and deterministic
//!   minimum-vertex tie-breaking.

use rayon::prelude::*;

use crate::graph::csr::{AdjacencyView, CsrGraph, WeightedCsr};
use crate::{NodeId, Result, ScisciError};

/// Minimum edge/node workload before Rayon parallel SpMV is engaged per power iteration.
const PAR_SPMV_EDGE_THRESHOLD: usize = 32_768;

/// Convergence result returned by iterative spectral centrality algorithms.
#[derive(Debug, Clone, PartialEq)]
pub struct CentralityResult {
    /// Centrality score for each dense node ID `0..num_nodes`.
    pub scores: Vec<f64>,
    /// `true` if the L1 iteration delta dropped strictly below the convergence tolerance
    /// within `max_iter` iterations.
    pub converged: bool,
    /// Number of power iterations executed.
    pub iterations: usize,
}

/// Configuration for [`sparse_pagerank`] and its unweighted / pre-transposed variants.
#[derive(Debug, Clone)]
pub struct PageRankConfig<'a> {
    /// Damping factor in `[0.0, 1.0]` (default: `0.85`).
    pub alpha: f64,
    /// Maximum number of power iterations (default: `100`).
    pub max_iter: usize,
    /// Convergence tolerance on L1 norm `||x^(t+1) - x^(t)||_1` (default: `1e-6`).
    pub tol: f64,
    /// When `false` (default), uses scale-invariant `L1 < tol`. When `true`, multiplies
    /// tolerance by `N` (`L1 < N * tol`, legacy `pyscisci` behavior).
    pub tol_scaled_by_n: bool,
    /// Optional non-negative personalization vector (L1-normalized internally; default: uniform).
    pub personalization: Option<&'a [f64]>,
    /// Optional non-negative initial distribution (L1-normalized internally; default: uniform).
    pub initialization: Option<&'a [f64]>,
    /// Optional non-negative dangling redistribution vector (L1-normalized internally;
    /// defaults to `personalization` when `None`).
    pub dangling: Option<&'a [f64]>,
}

impl Default for PageRankConfig<'_> {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            max_iter: 100,
            tol: 1e-6,
            tol_scaled_by_n: false,
            personalization: None,
            initialization: None,
            dangling: None,
        }
    }
}

/// Configuration for [`sparse_eigenvector_centrality`] and its variants.
#[derive(Debug, Clone)]
pub struct EigenvectorConfig<'a> {
    /// Maximum number of power iterations (default: `100`).
    pub max_iter: usize,
    /// Convergence tolerance on L1 norm `||x^(t+1) - x^(t)||_1` (default: `1e-6`).
    pub tol: f64,
    /// When `false` (default), uses scale-invariant `L1 < tol`. When `true`, multiplies
    /// tolerance by `N` (`L1 < N * tol`).
    pub tol_scaled_by_n: bool,
    /// When `true` (default), iterates `x <- x^T (A + I)` so periodic/bipartite graphs converge
    /// smoothly to the principal eigenvector instead of oscillating.
    pub shift: bool,
    /// Optional non-negative initial vector (L2-normalized internally; default: uniform).
    pub initialization: Option<&'a [f64]>,
}

impl Default for EigenvectorConfig<'_> {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-6,
            tol_scaled_by_n: false,
            shift: true,
            initialization: None,
        }
    }
}

/// Connectivity semantics for directed graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConnectionMode {
    /// Treat directed edges as undirected (weakly connected components).
    #[default]
    Weak,
    /// Mutual directed reachability (strongly connected components).
    Strong,
}

/// Connected-component assignment for all vertices in a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentsResult {
    /// Component label in `0..num_components` for each vertex `0..num_nodes`,
    /// deterministically numbered in order of each component's smallest vertex ID.
    pub labels: Vec<u32>,
    /// Total number of connected components.
    pub num_components: usize,
}

fn validate_and_l1_normalize(vec: &[f64], expected_len: usize, name: &str) -> Result<Vec<f64>> {
    if vec.len() != expected_len {
        return Err(ScisciError::InvalidInput(format!(
            "{name} length ({}) must equal num_nodes ({expected_len})",
            vec.len()
        )));
    }
    let mut sum = 0.0f64;
    for (idx, &v) in vec.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "{name}[{idx}] must be finite and non-negative, got {v}"
            )));
        }
        sum += v;
    }
    if sum <= 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "{name} must have strictly positive sum"
        )));
    }
    let inv = 1.0 / sum;
    Ok(vec.iter().map(|&v| v * inv).collect())
}

fn validate_and_l2_normalize(vec: &[f64], expected_len: usize, name: &str) -> Result<Vec<f64>> {
    if vec.len() != expected_len {
        return Err(ScisciError::InvalidInput(format!(
            "{name} length ({}) must equal num_nodes ({expected_len})",
            vec.len()
        )));
    }
    let mut norm_sq = 0.0f64;
    for (idx, &v) in vec.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "{name}[{idx}] must be finite and non-negative, got {v}"
            )));
        }
        norm_sq += v * v;
    }
    let norm = norm_sq.sqrt();
    if norm <= 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "{name} must have strictly positive L2 norm"
        )));
    }
    let inv = 1.0 / norm;
    Ok(vec.iter().map(|&v| v * inv).collect())
}

fn validate_pagerank_params(config: &PageRankConfig<'_>) -> Result<()> {
    if !config.alpha.is_finite() || config.alpha < 0.0 || config.alpha > 1.0 {
        return Err(ScisciError::InvalidInput(format!(
            "PageRank alpha must be finite and in [0.0, 1.0], got {}",
            config.alpha
        )));
    }
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "PageRank tol must be finite and non-negative, got {}",
            config.tol
        )));
    }
    Ok(())
}

/// Computes PageRank on a square weighted CSR graph $A$.
///
/// Internally transposes $A$ into CSC view once to perform lock-free Rayon pull-based SpMV
/// without copying or mutating normalized edge weights. If you already hold $A^T$ (CSC), call
/// [`sparse_pagerank_with_csc`] directly to skip the transpose.
pub fn sparse_pagerank(
    graph: &WeightedCsr,
    config: &PageRankConfig<'_>,
) -> Result<CentralityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_pagerank requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_pagerank_params(config)?;
    if graph.num_nodes() == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }
    let csc = graph.transpose();
    sparse_pagerank_with_csc(&csc, config)
}

/// Computes PageRank directly from a precomputed weighted CSC matrix `csc` ($A^T$), where row
/// `j` of `csc` lists all incoming edges `(src, A[src, j])` into node `j`.
pub fn sparse_pagerank_with_csc(
    csc: &WeightedCsr,
    config: &PageRankConfig<'_>,
) -> Result<CentralityResult> {
    if csc.num_rows() != csc.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_pagerank_with_csc requires a square matrix, got ({}, {})",
            csc.num_rows(),
            csc.num_cols()
        )));
    }
    validate_pagerank_params(config)?;

    let n = csc.num_nodes();
    if n == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }

    // Validate non-negative weights and compute out-strength of every source node in A
    // (which equals column strengths of CSC A^T).
    let mut out_strengths = vec![0.0f64; n];
    for (&src, &w) in csc.targets().iter().zip(csc.weights().iter()) {
        if !w.is_finite() || w < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "PageRank requires finite non-negative edge weights, found {w}"
            )));
        }
        out_strengths[src as usize] += w;
    }

    let uniform = 1.0 / (n as f64);
    let pers = match config.personalization {
        Some(p) => Some(validate_and_l1_normalize(p, n, "personalization")?),
        None => None,
    };
    let dang_vec = match config.dangling {
        Some(d) => Some(validate_and_l1_normalize(d, n, "dangling")?),
        None => pers.clone(),
    };
    let mut x = match config.initialization {
        Some(init) => validate_and_l1_normalize(init, n, "initialization")?,
        None => vec![uniform; n],
    };

    if config.max_iter == 0 {
        return Ok(CentralityResult {
            scores: x,
            converged: false,
            iterations: 0,
        });
    }

    let mut inv_out_strength = vec![0.0f64; n];
    let mut dangling_nodes = Vec::new();
    for (i, &s) in out_strengths.iter().enumerate() {
        if s > 0.0 {
            inv_out_strength[i] = 1.0 / s;
        } else {
            dangling_nodes.push(i as NodeId);
        }
    }

    let alpha = config.alpha;
    let one_minus_alpha = 1.0 - alpha;
    let threshold = if config.tol_scaled_by_n {
        config.tol * (n as f64)
    } else {
        config.tol
    };
    let use_par = csc.nnz() >= PAR_SPMV_EDGE_THRESHOLD || n >= PAR_SPMV_EDGE_THRESHOLD;

    let mut scaled_x = vec![0.0f64; n];
    let mut x_next = vec![0.0f64; n];
    let pers_ref = pers.as_deref();
    let dang_ref = dang_vec.as_deref();

    for iter in 0..config.max_iter {
        let dangling_mass: f64 = dangling_nodes.iter().map(|&i| x[i as usize]).sum();
        let alpha_dangling = alpha * dangling_mass;

        for i in 0..n {
            scaled_x[i] = x[i] * inv_out_strength[i];
        }

        if use_par {
            x_next.par_iter_mut().enumerate().for_each(|(j, slot)| {
                let incoming: f64 = csc
                    .row_targets(j as NodeId)
                    .iter()
                    .zip(csc.row_weights(j as NodeId).iter())
                    .map(|(&src, &w)| scaled_x[src as usize] * w)
                    .sum();
                let d_j = dang_ref.map_or(uniform, |d| d[j]);
                let p_j = pers_ref.map_or(uniform, |p| p[j]);
                *slot = alpha * incoming + alpha_dangling * d_j + one_minus_alpha * p_j;
            });
        } else {
            for (j, slot) in x_next.iter_mut().enumerate() {
                let incoming: f64 = csc
                    .row_targets(j as NodeId)
                    .iter()
                    .zip(csc.row_weights(j as NodeId).iter())
                    .map(|(&src, &w)| scaled_x[src as usize] * w)
                    .sum();
                let d_j = dang_ref.map_or(uniform, |d| d[j]);
                let p_j = pers_ref.map_or(uniform, |p| p[j]);
                *slot = alpha * incoming + alpha_dangling * d_j + one_minus_alpha * p_j;
            }
        }

        // Guard against cumulative floating-point L1 drift over long runs.
        let sum: f64 = x_next.iter().sum();
        if sum > 0.0 && (sum - 1.0).abs() > 1e-12 {
            let inv_sum = 1.0 / sum;
            for v in &mut x_next {
                *v *= inv_sum;
            }
        }

        let err: f64 = if use_par {
            x_next
                .par_iter()
                .zip(x.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        } else {
            x_next
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        };

        std::mem::swap(&mut x, &mut x_next);
        if err < threshold {
            return Ok(CentralityResult {
                scores: x,
                converged: true,
                iterations: iter + 1,
            });
        }
    }

    Ok(CentralityResult {
        scores: x,
        converged: false,
        iterations: config.max_iter,
    })
}

/// Computes PageRank on an unweighted square [`CsrGraph`] using zero weight storage (`4 bytes/edge`).
pub fn sparse_pagerank_unweighted(
    graph: &CsrGraph,
    config: &PageRankConfig<'_>,
) -> Result<CentralityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_pagerank_unweighted requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_pagerank_params(config)?;

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }

    let csc = graph.transpose();
    let uniform = 1.0 / (n as f64);
    let pers = match config.personalization {
        Some(p) => Some(validate_and_l1_normalize(p, n, "personalization")?),
        None => None,
    };
    let dang_vec = match config.dangling {
        Some(d) => Some(validate_and_l1_normalize(d, n, "dangling")?),
        None => pers.clone(),
    };
    let mut x = match config.initialization {
        Some(init) => validate_and_l1_normalize(init, n, "initialization")?,
        None => vec![uniform; n],
    };

    if config.max_iter == 0 {
        return Ok(CentralityResult {
            scores: x,
            converged: false,
            iterations: 0,
        });
    }

    let mut inv_out_deg = vec![0.0f64; n];
    let mut dangling_nodes = Vec::new();
    for (i, inv_slot) in inv_out_deg.iter_mut().enumerate() {
        let deg = graph.degree(i as NodeId);
        if deg > 0 {
            *inv_slot = 1.0 / (deg as f64);
        } else {
            dangling_nodes.push(i as NodeId);
        }
    }

    let alpha = config.alpha;
    let one_minus_alpha = 1.0 - alpha;
    let threshold = if config.tol_scaled_by_n {
        config.tol * (n as f64)
    } else {
        config.tol
    };
    let use_par = csc.num_edges() >= PAR_SPMV_EDGE_THRESHOLD || n >= PAR_SPMV_EDGE_THRESHOLD;

    let mut scaled_x = vec![0.0f64; n];
    let mut x_next = vec![0.0f64; n];
    let pers_ref = pers.as_deref();
    let dang_ref = dang_vec.as_deref();

    for iter in 0..config.max_iter {
        let dangling_mass: f64 = dangling_nodes.iter().map(|&i| x[i as usize]).sum();
        let alpha_dangling = alpha * dangling_mass;

        for i in 0..n {
            scaled_x[i] = x[i] * inv_out_deg[i];
        }

        if use_par {
            x_next.par_iter_mut().enumerate().for_each(|(j, slot)| {
                let incoming: f64 = csc
                    .neighbors(j as NodeId)
                    .iter()
                    .map(|&src| scaled_x[src as usize])
                    .sum();
                let d_j = dang_ref.map_or(uniform, |d| d[j]);
                let p_j = pers_ref.map_or(uniform, |p| p[j]);
                *slot = alpha * incoming + alpha_dangling * d_j + one_minus_alpha * p_j;
            });
        } else {
            for (j, slot) in x_next.iter_mut().enumerate() {
                let incoming: f64 = csc
                    .neighbors(j as NodeId)
                    .iter()
                    .map(|&src| scaled_x[src as usize])
                    .sum();
                let d_j = dang_ref.map_or(uniform, |d| d[j]);
                let p_j = pers_ref.map_or(uniform, |p| p[j]);
                *slot = alpha * incoming + alpha_dangling * d_j + one_minus_alpha * p_j;
            }
        }

        let sum: f64 = x_next.iter().sum();
        if sum > 0.0 && (sum - 1.0).abs() > 1e-12 {
            let inv_sum = 1.0 / sum;
            for v in &mut x_next {
                *v *= inv_sum;
            }
        }

        let err: f64 = if use_par {
            x_next
                .par_iter()
                .zip(x.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        } else {
            x_next
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        };

        std::mem::swap(&mut x, &mut x_next);
        if err < threshold {
            return Ok(CentralityResult {
                scores: x,
                converged: true,
                iterations: iter + 1,
            });
        }
    }

    Ok(CentralityResult {
        scores: x,
        converged: false,
        iterations: config.max_iter,
    })
}

fn validate_eigenvector_params(config: &EigenvectorConfig<'_>) -> Result<()> {
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "eigenvector tol must be finite and non-negative, got {}",
            config.tol
        )));
    }
    Ok(())
}

/// Computes left principal eigenvector centrality $\mathbf{x}^T A = \lambda_1 \mathbf{x}^T$
/// on a square weighted CSR matrix $A$, L2-normalized per iteration with L1 convergence test.
///
/// Defaults to `shift = true` (iterating $\mathbf{x} \leftarrow \mathbf{x}^T (A + I)$) so
/// periodic and bipartite graphs converge cleanly instead of oscillating.
pub fn sparse_eigenvector_centrality(
    graph: &WeightedCsr,
    config: &EigenvectorConfig<'_>,
) -> Result<CentralityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_eigenvector_centrality requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_eigenvector_params(config)?;
    if graph.num_nodes() == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }
    let csc = graph.transpose();
    sparse_eigenvector_centrality_with_csc(&csc, config)
}

/// Computes left principal eigenvector centrality directly from a precomputed weighted CSC
/// matrix `csc` ($A^T$).
pub fn sparse_eigenvector_centrality_with_csc(
    csc: &WeightedCsr,
    config: &EigenvectorConfig<'_>,
) -> Result<CentralityResult> {
    if csc.num_rows() != csc.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_eigenvector_centrality_with_csc requires a square matrix, got ({}, {})",
            csc.num_rows(),
            csc.num_cols()
        )));
    }
    validate_eigenvector_params(config)?;

    let n = csc.num_nodes();
    if n == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }

    for &w in csc.weights() {
        if !w.is_finite() || w < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "eigenvector centrality requires finite non-negative edge weights, found {w}"
            )));
        }
    }

    if csc.nnz() == 0 {
        return Ok(CentralityResult {
            scores: vec![0.0; n],
            converged: true,
            iterations: 0,
        });
    }

    let mut x = match config.initialization {
        Some(init) => validate_and_l2_normalize(init, n, "initialization")?,
        None => vec![1.0 / (n as f64).sqrt(); n],
    };

    if config.max_iter == 0 {
        return Ok(CentralityResult {
            scores: x,
            converged: false,
            iterations: 0,
        });
    }

    let shift = config.shift;
    let threshold = if config.tol_scaled_by_n {
        config.tol * (n as f64)
    } else {
        config.tol
    };
    let use_par = csc.nnz() >= PAR_SPMV_EDGE_THRESHOLD || n >= PAR_SPMV_EDGE_THRESHOLD;
    let mut x_next = vec![0.0f64; n];

    for iter in 0..config.max_iter {
        if use_par {
            x_next.par_iter_mut().enumerate().for_each(|(j, slot)| {
                let mut val: f64 = csc
                    .row_targets(j as NodeId)
                    .iter()
                    .zip(csc.row_weights(j as NodeId).iter())
                    .map(|(&src, &w)| x[src as usize] * w)
                    .sum();
                if shift {
                    val += x[j];
                }
                *slot = val;
            });
        } else {
            for (j, slot) in x_next.iter_mut().enumerate() {
                let mut val: f64 = csc
                    .row_targets(j as NodeId)
                    .iter()
                    .zip(csc.row_weights(j as NodeId).iter())
                    .map(|(&src, &w)| x[src as usize] * w)
                    .sum();
                if shift {
                    val += x[j];
                }
                *slot = val;
            }
        }

        let norm_sq: f64 = if use_par {
            x_next.par_iter().map(|&v| v * v).sum()
        } else {
            x_next.iter().map(|&v| v * v).sum()
        };
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            x_next.fill(0.0);
            return Ok(CentralityResult {
                scores: x_next,
                converged: true,
                iterations: iter + 1,
            });
        }

        let inv_norm = 1.0 / norm;
        let err: f64 = if use_par {
            x_next
                .par_iter_mut()
                .zip(x.par_iter())
                .map(|(next_v, &prev_v)| {
                    *next_v *= inv_norm;
                    (*next_v - prev_v).abs()
                })
                .sum()
        } else {
            let mut acc = 0.0f64;
            for (next_v, &prev_v) in x_next.iter_mut().zip(x.iter()) {
                *next_v *= inv_norm;
                acc += (*next_v - prev_v).abs();
            }
            acc
        };

        std::mem::swap(&mut x, &mut x_next);
        if err < threshold {
            return Ok(CentralityResult {
                scores: x,
                converged: true,
                iterations: iter + 1,
            });
        }
    }

    Ok(CentralityResult {
        scores: x,
        converged: false,
        iterations: config.max_iter,
    })
}

/// Computes left principal eigenvector centrality on an unweighted square [`CsrGraph`].
pub fn sparse_eigenvector_centrality_unweighted(
    graph: &CsrGraph,
    config: &EigenvectorConfig<'_>,
) -> Result<CentralityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "sparse_eigenvector_centrality_unweighted requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_eigenvector_params(config)?;

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }
    if graph.num_edges() == 0 {
        return Ok(CentralityResult {
            scores: vec![0.0; n],
            converged: true,
            iterations: 0,
        });
    }

    let csc = graph.transpose();
    let mut x = match config.initialization {
        Some(init) => validate_and_l2_normalize(init, n, "initialization")?,
        None => vec![1.0 / (n as f64).sqrt(); n],
    };
    if config.max_iter == 0 {
        return Ok(CentralityResult {
            scores: x,
            converged: false,
            iterations: 0,
        });
    }

    let shift = config.shift;
    let threshold = if config.tol_scaled_by_n {
        config.tol * (n as f64)
    } else {
        config.tol
    };
    let use_par = csc.num_edges() >= PAR_SPMV_EDGE_THRESHOLD || n >= PAR_SPMV_EDGE_THRESHOLD;
    let mut x_next = vec![0.0f64; n];

    for iter in 0..config.max_iter {
        if use_par {
            x_next.par_iter_mut().enumerate().for_each(|(j, slot)| {
                let mut val: f64 = csc
                    .neighbors(j as NodeId)
                    .iter()
                    .map(|&src| x[src as usize])
                    .sum();
                if shift {
                    val += x[j];
                }
                *slot = val;
            });
        } else {
            for (j, slot) in x_next.iter_mut().enumerate() {
                let mut val: f64 = csc
                    .neighbors(j as NodeId)
                    .iter()
                    .map(|&src| x[src as usize])
                    .sum();
                if shift {
                    val += x[j];
                }
                *slot = val;
            }
        }

        let norm_sq: f64 = if use_par {
            x_next.par_iter().map(|&v| v * v).sum()
        } else {
            x_next.iter().map(|&v| v * v).sum()
        };
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            x_next.fill(0.0);
            return Ok(CentralityResult {
                scores: x_next,
                converged: true,
                iterations: iter + 1,
            });
        }

        let inv_norm = 1.0 / norm;
        let err: f64 = if use_par {
            x_next
                .par_iter_mut()
                .zip(x.par_iter())
                .map(|(next_v, &prev_v)| {
                    *next_v *= inv_norm;
                    (*next_v - prev_v).abs()
                })
                .sum()
        } else {
            let mut acc = 0.0f64;
            for (next_v, &prev_v) in x_next.iter_mut().zip(x.iter()) {
                *next_v *= inv_norm;
                acc += (*next_v - prev_v).abs();
            }
            acc
        };

        std::mem::swap(&mut x, &mut x_next);
        if err < threshold {
            return Ok(CentralityResult {
                scores: x,
                converged: true,
                iterations: iter + 1,
            });
        }
    }

    Ok(CentralityResult {
        scores: x,
        converged: false,
        iterations: config.max_iter,
    })
}

/// Computes weakly or strongly connected components of a square unweighted [`CsrGraph`].
pub fn connected_components(graph: &CsrGraph, mode: ConnectionMode) -> Result<ComponentsResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "connected_components requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    Ok(connected_components_view(graph, mode))
}

/// Computes weakly or strongly connected components of a square [`WeightedCsr`].
pub fn connected_components_weighted(
    graph: &WeightedCsr,
    mode: ConnectionMode,
) -> Result<ComponentsResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "connected_components_weighted requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    Ok(connected_components_view(graph, mode))
}

/// Returns the sorted vertex IDs belonging to the largest connected component of a square
/// unweighted [`CsrGraph`].
///
/// Breaks size ties deterministically by selecting the component containing the smallest vertex
/// ID. Returns an empty `Vec` if `num_nodes == 0`.
pub fn largest_connected_component(graph: &CsrGraph, mode: ConnectionMode) -> Result<Vec<NodeId>> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "largest_connected_component requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    Ok(largest_component_from_result(&connected_components_view(
        graph, mode,
    )))
}

/// Returns the sorted vertex IDs belonging to the largest connected component of a square
/// [`WeightedCsr`].
pub fn largest_connected_component_weighted(
    graph: &WeightedCsr,
    mode: ConnectionMode,
) -> Result<Vec<NodeId>> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "largest_connected_component_weighted requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    Ok(largest_component_from_result(&connected_components_view(
        graph, mode,
    )))
}

fn connected_components_view<G: AdjacencyView>(
    graph: &G,
    mode: ConnectionMode,
) -> ComponentsResult {
    match mode {
        ConnectionMode::Weak => weak_components_union_find(graph),
        ConnectionMode::Strong => strong_components_tarjan_iterative(graph),
    }
}

/// Selects the largest component from a deterministically numbered [`ComponentsResult`].
///
/// Because `labels` are numbered in ascending order of each component's minimum vertex ID,
/// keeping the first component that strictly maximizes size automatically enforces the
/// smallest-min-vertex tie-break.
fn largest_component_from_result(res: &ComponentsResult) -> Vec<NodeId> {
    if res.labels.is_empty() || res.num_components == 0 {
        return Vec::new();
    }
    let mut sizes = vec![0usize; res.num_components];
    for &label in &res.labels {
        sizes[label as usize] += 1;
    }

    let mut best_label = 0u32;
    let mut best_size = 0usize;
    for (label, &sz) in sizes.iter().enumerate() {
        if sz > best_size {
            best_size = sz;
            best_label = label as u32;
        }
    }

    let mut nodes = Vec::with_capacity(best_size);
    for (u, &label) in res.labels.iter().enumerate() {
        if label == best_label {
            nodes.push(u as NodeId);
        }
    }
    nodes
}

/// Iterative Union-Find with path halving & union-by-size for weakly connected components.
///
/// Uses $8N$ bytes of RAM, zero recursion, and no graph transposition.
fn weak_components_union_find<G: AdjacencyView>(graph: &G) -> ComponentsResult {
    let n = graph.num_nodes();
    if n == 0 {
        return ComponentsResult {
            labels: Vec::new(),
            num_components: 0,
        };
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut comp_size = vec![1u32; n];

    #[inline]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = parent[x as usize];
        }
        x
    }

    for u in 0..n {
        let u_id = u as NodeId;
        let nbrs = graph.neighbors(u_id);
        if nbrs.is_empty() {
            continue;
        }
        let mut ru = find(&mut parent, u_id);
        for &v in nbrs {
            let rv = find(&mut parent, v);
            if ru != rv {
                if comp_size[ru as usize] < comp_size[rv as usize] {
                    parent[ru as usize] = rv;
                    comp_size[rv as usize] += comp_size[ru as usize];
                    ru = rv;
                } else {
                    parent[rv as usize] = ru;
                    comp_size[ru as usize] += comp_size[rv as usize];
                }
            }
        }
    }

    // Renumber deterministically in ascending order of minimum vertex ID.
    const UNSET: u32 = u32::MAX;
    let mut root_to_label = vec![UNSET; n];
    let mut labels = vec![0u32; n];
    let mut next_label = 0u32;

    for (u, label_slot) in labels.iter_mut().enumerate() {
        let root = find(&mut parent, u as u32) as usize;
        let label = if root_to_label[root] == UNSET {
            let id = next_label;
            next_label += 1;
            root_to_label[root] = id;
            id
        } else {
            root_to_label[root]
        };
        *label_slot = label;
    }

    ComponentsResult {
        labels,
        num_components: next_label as usize,
    }
}

#[inline]
fn bit_get(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn bit_set(bits: &mut [u64], idx: usize, value: bool) {
    let word = idx >> 6;
    let mask = 1u64 << (idx & 63);
    if value {
        bits[word] |= mask;
    } else {
        bits[word] &= !mask;
    }
}

/// Iterative Tarjan's Strongly Connected Components algorithm (zero recursion stack overflow).
fn strong_components_tarjan_iterative<G: AdjacencyView>(graph: &G) -> ComponentsResult {
    let n = graph.num_nodes();
    if n == 0 {
        return ComponentsResult {
            labels: Vec::new(),
            num_components: 0,
        };
    }

    const UNVISITED: u32 = u32::MAX;
    let mut index = vec![UNVISITED; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![0u64; n.div_ceil(64)];
    let mut tarjan_stack: Vec<NodeId> = Vec::new();
    let mut call_stack: Vec<(NodeId, usize)> = Vec::new();
    let mut raw_labels = vec![0u32; n];

    let mut current_index = 0u32;
    let mut raw_comp_count = 0u32;

    for start in 0..n {
        if index[start] != UNVISITED {
            continue;
        }
        let start_id = start as NodeId;
        index[start] = current_index;
        lowlink[start] = current_index;
        current_index += 1;
        tarjan_stack.push(start_id);
        bit_set(&mut on_stack, start, true);
        call_stack.push((start_id, 0));

        while let Some((v, next_edge)) = call_stack.last_mut() {
            let v_id = *v;
            let v_idx = v_id as usize;
            let nbrs = graph.neighbors(v_id);
            if *next_edge < nbrs.len() {
                let w = nbrs[*next_edge];
                *next_edge += 1;
                let w_idx = w as usize;
                if index[w_idx] == UNVISITED {
                    index[w_idx] = current_index;
                    lowlink[w_idx] = current_index;
                    current_index += 1;
                    tarjan_stack.push(w);
                    bit_set(&mut on_stack, w_idx, true);
                    call_stack.push((w, 0));
                } else if bit_get(&on_stack, w_idx) && index[w_idx] < lowlink[v_idx] {
                    lowlink[v_idx] = index[w_idx];
                }
            } else {
                let finished_low = lowlink[v_idx];
                let finished_idx = index[v_idx];
                call_stack.pop();

                if let Some(&(parent, _)) = call_stack.last() {
                    let p_idx = parent as usize;
                    if finished_low < lowlink[p_idx] {
                        lowlink[p_idx] = finished_low;
                    }
                }

                if finished_low == finished_idx {
                    let comp_id = raw_comp_count;
                    raw_comp_count += 1;
                    while let Some(member) = tarjan_stack.pop() {
                        bit_set(&mut on_stack, member as usize, false);
                        raw_labels[member as usize] = comp_id;
                        if member == v_id {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Deterministically renumber SCCs by ascending minimum vertex ID.
    const UNSET: u32 = u32::MAX;
    let mut remap = vec![UNSET; raw_comp_count as usize];
    let mut labels = vec![0u32; n];
    let mut next_label = 0u32;
    for u in 0..n {
        let raw = raw_labels[u] as usize;
        let label = if remap[raw] == UNSET {
            let id = next_label;
            next_label += 1;
            remap[raw] = id;
            id
        } else {
            remap[raw]
        };
        labels[u] = label;
    }

    ComponentsResult {
        labels,
        num_components: next_label as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn pagerank_analytical_dangling_and_personalization() {
        // 3-node graph: 0 -> 1, 1 -> 2, 2 is dangling!
        // With alpha = 0.85, uniform p = d = [1/3, 1/3, 1/3]:
        // Stationary distribution satisfies:
        //   x0 = (1-a)/3 + a * x2 / 3
        //   x1 = (1-a)/3 + a * x2 / 3 + a * x0 = x0 + a * x0 = (1 + a) * x0
        //   x2 = (1-a)/3 + a * x2 / 3 + a * x1 = x0 + a * (1 + a) * x0 = (1 + a + a^2) * x0
        // Sum: x0 * (1 + (1 + a) + (1 + a + a^2)) = 1
        let g = WeightedCsr::from_weighted_pairs(3, &[(0, 1, 1.0), (1, 2, 1.0)], false).unwrap();
        let cfg = PageRankConfig {
            alpha: 0.85,
            max_iter: 200,
            tol: 1e-12,
            ..Default::default()
        };
        let res = sparse_pagerank(&g, &cfg).unwrap();
        assert!(res.converged);
        let a = 0.85f64;
        let denom = 1.0 + (1.0 + a) + (1.0 + a + a * a);
        let x0 = 1.0 / denom;
        let x1 = (1.0 + a) * x0;
        let x2 = (1.0 + a + a * a) * x0;
        assert_close(res.scores[0], x0, 1e-10);
        assert_close(res.scores[1], x1, 1e-10);
        assert_close(res.scores[2], x2, 1e-10);
        assert_close(res.scores.iter().sum(), 1.0, 1e-12);

        // Unweighted variant must match bit-for-bit within tolerance
        let ug = g.to_unweighted();
        let ures = sparse_pagerank_unweighted(&ug, &cfg).unwrap();
        assert!(ures.converged);
        for i in 0..3 {
            assert_close(ures.scores[i], res.scores[i], 1e-12);
        }

        // Personalized PageRank concentrated on node 0 with alpha = 0.5:
        // x0 = 0.5 + 0.5*x2, x1 = 0.5*x0, x2 = 0.5*x1 => x2 = 0.25*x0 => x0*(1 - 0.125)=0.5 => x0=4/7
        let p_cfg = PageRankConfig {
            alpha: 0.5,
            max_iter: 200,
            tol: 1e-12,
            personalization: Some(&[10.0, 0.0, 0.0]),
            ..Default::default()
        };
        let pres = sparse_pagerank(&g, &p_cfg).unwrap();
        assert!(pres.converged);
        assert_close(pres.scores[0], 4.0 / 7.0, 1e-10);
        assert_close(pres.scores[1], 2.0 / 7.0, 1e-10);
        assert_close(pres.scores[2], 1.0 / 7.0, 1e-10);
    }

    #[test]
    fn pagerank_scale_invariant_tol_and_non_convergence() {
        // Star + tail graph with N = 1000: pyscisci's `err < N * tol` would stop on iteration 1!
        let n = 1000usize;
        let mut edges = Vec::with_capacity(n);
        for i in 0..(n - 1) as u32 {
            edges.push((i, i + 1, 1.0));
        }
        let g = WeightedCsr::from_weighted_pairs(n, &edges, false).unwrap();
        let res = sparse_pagerank(
            &g,
            &PageRankConfig {
                tol: 1e-4,
                max_iter: 200,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.converged);
        assert!(
            res.iterations > 5,
            "scale-invariant tol must not stop prematurely at iter 1, stopped at {}",
            res.iterations
        );

        // Non-convergence returns structured result instead of error/None
        let short = sparse_pagerank(
            &g,
            &PageRankConfig {
                tol: 1e-12,
                max_iter: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!short.converged);
        assert_eq!(short.iterations, 2);
        assert_eq!(short.scores.len(), n);
    }

    #[test]
    fn eigenvector_bipartite_oscillation_fixed_by_shift() {
        // Complete bipartite graph K_{1, 3}: node 0 <-> {1, 2, 3}
        // Principal eigenvector: x0 = 1/sqrt(2), x1 = x2 = x3 = 1/sqrt(6)
        let edges = vec![
            (0, 1, 1.0),
            (0, 2, 1.0),
            (0, 3, 1.0),
            (1, 0, 1.0),
            (2, 0, 1.0),
            (3, 0, 1.0),
        ];
        let g = WeightedCsr::from_weighted_pairs(4, &edges, false).unwrap();
        let init = [0.9, 0.1, 0.1, 0.1];

        // Without shift: oscillates forever on bipartite K_{1,3}!
        let unshifted = sparse_eigenvector_centrality(
            &g,
            &EigenvectorConfig {
                max_iter: 50,
                tol: 1e-8,
                shift: false,
                initialization: Some(&init),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!unshifted.converged);

        // With shift=true (default): converges accurately to exact principal eigenvector!
        let shifted = sparse_eigenvector_centrality(
            &g,
            &EigenvectorConfig {
                max_iter: 100,
                tol: 1e-10,
                shift: true,
                initialization: Some(&init),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(shifted.converged);
        assert_close(shifted.scores[0], (0.5f64).sqrt(), 1e-9);
        for &score in &shifted.scores[1..4] {
            assert_close(score, (1.0f64 / 6.0).sqrt(), 1e-9);
        }

        // Unweighted variant matches
        let ushifted = sparse_eigenvector_centrality_unweighted(
            &g.to_unweighted(),
            &EigenvectorConfig {
                max_iter: 100,
                tol: 1e-10,
                shift: true,
                initialization: Some(&init),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(ushifted.converged);
        for i in 0..4 {
            assert_close(ushifted.scores[i], shifted.scores[i], 1e-12);
        }

        // Edgeless graph returns zeros
        let edgeless = WeightedCsr::empty(4, 4);
        let z = sparse_eigenvector_centrality(&edgeless, &EigenvectorConfig::default()).unwrap();
        assert!(z.converged);
        assert_eq!(z.scores, vec![0.0; 4]);
    }

    #[test]
    fn connected_components_weak_strong_tiebreak_and_deep_chain() {
        // Two equal-sized weak components of size 3: {1, 3, 5} and {0, 2, 4} -> tie-break picks {0, 2, 4}!
        // Directed edges: 0->2->4 (DAG, 3 SCCs of size 1), 1->3->5->1 (1 SCC of size 3)
        let g =
            CsrGraph::from_edge_pairs(6, &[(0, 2), (2, 4), (1, 3), (3, 5), (5, 1)], true).unwrap();

        let weak_lcc = largest_connected_component(&g, ConnectionMode::Weak).unwrap();
        assert_eq!(weak_lcc, vec![0, 2, 4]);

        let strong_lcc = largest_connected_component(&g, ConnectionMode::Strong).unwrap();
        assert_eq!(strong_lcc, vec![1, 3, 5]);

        let strong_cc = connected_components(&g, ConnectionMode::Strong).unwrap();
        assert_eq!(strong_cc.num_components, 4); // {0}, {1,3,5}, {2}, {4}
        assert_eq!(strong_cc.labels[1], strong_cc.labels[3]);
        assert_eq!(strong_cc.labels[3], strong_cc.labels[5]);
        assert_eq!(strong_cc.labels[0], 0); // smallest min-vertex gets label 0
        assert_eq!(strong_cc.labels[1], 1);

        // Deep directed cycle of 50,000 nodes: must NOT overflow the call stack!
        let deep_n = 50_000usize;
        let src: Vec<NodeId> = (0..deep_n as u32).collect();
        let mut dst: Vec<NodeId> = (1..deep_n as u32).collect();
        dst.push(0);
        let deep = CsrGraph::from_edges(deep_n, &src, &dst, false).unwrap();
        let deep_scc = largest_connected_component(&deep, ConnectionMode::Strong).unwrap();
        assert_eq!(deep_scc.len(), deep_n);
        let deep_wcc = largest_connected_component(&deep, ConnectionMode::Weak).unwrap();
        assert_eq!(deep_wcc.len(), deep_n);

        // Empty graph
        let empty = CsrGraph::empty(0, 0);
        assert!(largest_connected_component(&empty, ConnectionMode::Weak)
            .unwrap()
            .is_empty());
        assert!(largest_connected_component(&empty, ConnectionMode::Strong)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn eigenvector_left_asymmetric_directed_and_parallel_spmv() {
        // Asymmetric strongly connected weighted graph:
        // A = [[0, 2], [1, 1]]
        // Left eigenvector x^T A = lambda * x^T:
        //   x1 = lambda * x0  and  2*x0 + x1 = lambda * x1
        //   => lambda^2 - lambda - 2 = 0 => lambda_1 = 2, x1 = 2 * x0
        //   Normalized: x = [1/sqrt(5), 2/sqrt(5)] (whereas RIGHT eigenvector has x0 = x1!)
        let a =
            WeightedCsr::from_weighted_pairs(2, &[(0, 1, 2.0), (1, 0, 1.0), (1, 1, 1.0)], false)
                .unwrap();
        let res = sparse_eigenvector_centrality(
            &a,
            &EigenvectorConfig {
                tol: 1e-12,
                max_iter: 200,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res.converged);
        assert_close(res.scores[0], 1.0 / (5.0f64).sqrt(), 1e-10);
        assert_close(res.scores[1], 2.0 / (5.0f64).sqrt(), 1e-10);

        // Large regular directed ring/circulant graph (>= 32,768 edges) exercising parallel SpMV
        // In a k-regular directed graph, uniform distribution is the exact stationary PageRank
        // and exact principal eigenvector!
        let n = 4_096usize;
        let k = 10usize; // 40,960 edges > PAR_SPMV_EDGE_THRESHOLD
        let mut src = Vec::with_capacity(n * k);
        let mut dst = Vec::with_capacity(n * k);
        let mut w = Vec::with_capacity(n * k);
        for u in 0..n as u32 {
            for step in 1..=k as u32 {
                src.push(u);
                dst.push((u + step) % n as u32);
                w.push(1.0);
            }
        }
        let reg = WeightedCsr::from_edges(n, &src, &dst, &w, false).unwrap();
        let pr = sparse_pagerank(&reg, &PageRankConfig::default()).unwrap();
        assert!(pr.converged);
        let expected_pr = 1.0 / (n as f64);
        assert_close(pr.scores[0], expected_pr, 1e-10);
        assert_close(pr.scores[n - 1], expected_pr, 1e-10);

        let ev = sparse_eigenvector_centrality(&reg, &EigenvectorConfig::default()).unwrap();
        assert!(ev.converged);
        let expected_ev = 1.0 / (n as f64).sqrt();
        assert_close(ev.scores[0], expected_ev, 1e-10);
        assert_close(ev.scores[n - 1], expected_ev, 1e-10);
    }
}
