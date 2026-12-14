//! Deterministic iterative Louvain modularity optimization (Blondel et al. 2008).
//!
//! Supports unweighted ([`CsrGraph`]) and weighted ([`WeightedCsr`]) undirected networks,
//! configurable Reichardt-Bornholdt resolution $\gamma$, zero external PRNG crates, and exact
//! modularity invariant preservation across hierarchical coarsening levels.

use rustc_hash::FxHashMap;

use crate::graph::csr::{CsrGraph, WeightedCsr};
use crate::{NodeId, Result, ScisciError};

/// Configuration for Louvain modularity optimization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LouvainConfig {
    /// Modularity resolution parameter $\gamma \ge 0$ (default: `1.0`).
    /// Higher values favor smaller, denser communities; lower values favor coarser communities.
    pub resolution: f64,
    /// Minimum modularity gain required to accept a local move or continue sweeps
    /// (default: `1e-7`).
    pub min_gain: f64,
    /// Maximum local-moving passes per hierarchical aggregation level (default: `100`).
    pub max_iter_per_level: usize,
    /// Maximum hierarchical aggregation levels (default: `50`).
    pub max_levels: usize,
    /// Optional deterministic seed controlling node visitation order via an inline SplitMix64 PRNG.
    /// When `None` (default), nodes are visited in deterministic ascending vertex order `0..n`.
    pub seed: Option<u64>,
}

impl Default for LouvainConfig {
    fn default() -> Self {
        Self {
            resolution: 1.0,
            min_gain: 1e-7,
            max_iter_per_level: 100,
            max_levels: 50,
            seed: None,
        }
    }
}

/// Output of Louvain community detection.
#[derive(Debug, Clone, PartialEq)]
pub struct CommunityResult {
    /// Deterministic community label in `0..num_communities` for each node `0..num_nodes`,
    /// numbered in ascending order of each community's smallest member vertex ID.
    pub labels: Vec<u32>,
    /// Number of distinct communities detected.
    pub num_communities: usize,
    /// Newman-Girvan / Reichardt-Bornholdt modularity $Q$ evaluated on the original graph.
    pub modularity: f64,
    /// Number of hierarchical aggregation levels executed.
    pub levels: usize,
}

/// Minimal deterministic SplitMix64 PRNG (zero external dependencies).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle_u32(&mut self, slice: &mut [u32]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn validate_louvain_config(config: &LouvainConfig) -> Result<()> {
    if !config.resolution.is_finite() || config.resolution < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "Louvain resolution must be finite and non-negative, got {}",
            config.resolution
        )));
    }
    if !config.min_gain.is_finite() || config.min_gain < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "Louvain min_gain must be finite and non-negative, got {}",
            config.min_gain
        )));
    }
    Ok(())
}

/// Evaluates Newman-Girvan / Reichardt-Bornholdt modularity $Q$ of a partition `labels`
/// on a square weighted graph `graph`:
/// $$Q = \frac{1}{2m} \sum_{i,j} \left( A_{ij} - \gamma \frac{k_i k_j}{2m} \right) \delta(c_i, c_j)$$
///
/// Automatically symmetrizes asymmetric inputs as `0.5 * (A + A^T)` so symmetric, upper-triangular,
/// and directed inputs are handled consistently.
pub fn modularity(graph: &WeightedCsr, labels: &[u32], resolution: f64) -> Result<f64> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "modularity requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    if !resolution.is_finite() || resolution < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "modularity resolution must be finite and non-negative, got {resolution}"
        )));
    }
    let n = graph.num_nodes();
    if labels.len() != n {
        return Err(ScisciError::InvalidInput(format!(
            "labels length ({}) must equal num_nodes ({n})",
            labels.len()
        )));
    }
    for &w in graph.weights() {
        if !w.is_finite() || w < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "modularity requires finite non-negative weights, found {w}"
            )));
        }
    }
    if n == 0 || graph.nnz() == 0 {
        return Ok(0.0);
    }

    let sym = graph.symmetrize_average()?;
    Ok(modularity_on_symmetric(&sym, labels, resolution))
}

/// Evaluates modularity $Q$ on an unweighted square [`CsrGraph`].
pub fn modularity_unweighted(graph: &CsrGraph, labels: &[u32], resolution: f64) -> Result<f64> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "modularity_unweighted requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    let sym = graph.symmetrize()?.to_weighted(1.0)?;
    modularity(&sym, labels, resolution)
}

fn modularity_on_symmetric(sym: &WeightedCsr, labels: &[u32], resolution: f64) -> f64 {
    let n = sym.num_nodes();
    let two_m = sym.total_weight();
    if n == 0 || two_m <= 0.0 {
        return 0.0;
    }

    let max_label = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut intra_weight = 0.0f64;

    if max_label < n.max(64) {
        let mut sigma_tot = vec![0.0f64; max_label + 1];
        for u in 0..n {
            let cu = labels[u];
            let mut k_u = 0.0f64;
            for (v, w) in sym.row_entries(u as NodeId) {
                k_u += w;
                if labels[v as usize] == cu {
                    intra_weight += w;
                }
            }
            sigma_tot[cu as usize] += k_u;
        }
        let inv_two_m = 1.0 / two_m;
        let expected: f64 = sigma_tot
            .iter()
            .map(|&s| {
                let frac = s * inv_two_m;
                frac * frac
            })
            .sum();
        intra_weight * inv_two_m - resolution * expected
    } else {
        let mut sigma_tot: FxHashMap<u32, f64> = FxHashMap::default();
        for u in 0..n {
            let cu = labels[u];
            let mut k_u = 0.0f64;
            for (v, w) in sym.row_entries(u as NodeId) {
                k_u += w;
                if labels[v as usize] == cu {
                    intra_weight += w;
                }
            }
            *sigma_tot.entry(cu).or_insert(0.0) += k_u;
        }
        let inv_two_m = 1.0 / two_m;
        let expected: f64 = sigma_tot
            .values()
            .map(|&s| {
                let frac = s * inv_two_m;
                frac * frac
            })
            .sum();
        intra_weight * inv_two_m - resolution * expected
    }
}

/// Runs deterministic iterative Louvain modularity optimization on a square weighted graph.
///
/// Asymmetric inputs are symmetrized via `0.5 * (A + A^T)`. Returns deterministically numbered
/// community labels and exact final modularity $Q$ on the symmetrized original graph.
pub fn louvain(graph: &WeightedCsr, config: &LouvainConfig) -> Result<CommunityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "louvain requires a square matrix, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_louvain_config(config)?;

    for &w in graph.weights() {
        if !w.is_finite() || w < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "louvain requires finite non-negative edge weights, found {w}"
            )));
        }
    }

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(CommunityResult {
            labels: Vec::new(),
            num_communities: 0,
            modularity: 0.0,
            levels: 0,
        });
    }

    let orig_sym = graph.symmetrize_average()?;
    louvain_on_symmetric(orig_sym, config)
}

/// Runs deterministic iterative Louvain modularity optimization on an unweighted square
/// [`CsrGraph`] (symmetrized to undirected unit-weight edges).
pub fn louvain_unweighted(graph: &CsrGraph, config: &LouvainConfig) -> Result<CommunityResult> {
    if graph.num_rows() != graph.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "louvain_unweighted requires a square graph, got ({}, {})",
            graph.num_rows(),
            graph.num_cols()
        )));
    }
    validate_louvain_config(config)?;

    let n = graph.num_nodes();
    if n == 0 {
        return Ok(CommunityResult {
            labels: Vec::new(),
            num_communities: 0,
            modularity: 0.0,
            levels: 0,
        });
    }

    let orig_sym = graph.symmetrize()?.to_weighted(1.0)?;
    louvain_on_symmetric(orig_sym, config)
}

/// Deterministically renumbers `labels` into `0..num_communities` in ascending order of each
/// community's smallest member vertex index.
fn renumber_deterministic(labels: &mut [u32]) -> usize {
    if labels.is_empty() {
        return 0;
    }
    let max_id = labels.iter().copied().max().unwrap_or(0) as usize;
    const UNSET: u32 = u32::MAX;
    let mut remap = vec![UNSET; max_id + 1];
    let mut next_id = 0u32;
    for label in labels.iter_mut() {
        let old = *label as usize;
        let mapped = if remap[old] == UNSET {
            let id = next_id;
            next_id += 1;
            remap[old] = id;
            id
        } else {
            remap[old]
        };
        *label = mapped;
    }
    next_id as usize
}

/// Core hierarchical Louvain loop operating on a symmetric non-negative [`WeightedCsr`].
fn louvain_on_symmetric(orig_sym: WeightedCsr, config: &LouvainConfig) -> Result<CommunityResult> {
    let orig_n = orig_sym.num_nodes();
    let two_m = orig_sym.total_weight();
    if two_m <= 0.0 || config.max_levels == 0 || config.max_iter_per_level == 0 {
        let labels: Vec<u32> = (0..orig_n as u32).collect();
        let q = modularity_on_symmetric(&orig_sym, &labels, config.resolution);
        return Ok(CommunityResult {
            labels,
            num_communities: orig_n,
            modularity: q,
            levels: 0,
        });
    }

    let mut global_labels: Vec<u32> = (0..orig_n as u32).collect();
    let mut rng = config.seed.map(SplitMix64::new);
    let mut current_graph = orig_sym.clone();
    let mut levels_executed = 0usize;

    let inv_two_m = 1.0 / two_m;
    let scale_gain = 2.0 * inv_two_m;

    for _level in 0..config.max_levels {
        let n = current_graph.num_nodes();
        if n <= 1 {
            break;
        }

        let node_strength = current_graph.row_strengths();
        let mut comm: Vec<u32> = (0..n as u32).collect();
        let mut sigma_tot = node_strength.clone();
        let mut comm_size = vec![1u32; n];
        let mut empty_comms: Vec<u32> = Vec::new();

        // Reusable per-level scratch buffers (zero per-node heap allocations).
        let mut comm_weights = vec![0.0f64; n];
        let mut comm_stamp = vec![0u32; n];
        let mut stamp_gen = 0u32;
        let mut neighbor_comms: Vec<u32> = Vec::with_capacity(32);
        let mut order: Vec<u32> = (0..n as u32).collect();

        let mut level_improved = false;

        for _pass in 0..config.max_iter_per_level {
            if let Some(ref mut prng) = rng {
                prng.shuffle_u32(&mut order);
            }

            let mut pass_moved = false;
            let mut pass_gain = 0.0f64;

            for &u_id in &order {
                let u = u_id as usize;
                let k_u = node_strength[u];
                if k_u == 0.0 {
                    continue;
                }

                let old_c = comm[u];
                let old_c_idx = old_c as usize;

                // Remove node `u` from its current community.
                sigma_tot[old_c_idx] -= k_u;
                comm_size[old_c_idx] -= 1;
                if comm_size[old_c_idx] == 0 {
                    sigma_tot[old_c_idx] = 0.0;
                }

                // Advance generation stamp for O(deg(u)) neighbor-community accumulation.
                stamp_gen = stamp_gen.wrapping_add(1);
                if stamp_gen == 0 {
                    comm_stamp.fill(0);
                    stamp_gen = 1;
                }
                neighbor_comms.clear();

                // Always register `old_c` so its weight `k_{u, old_c}` is known.
                comm_stamp[old_c_idx] = stamp_gen;
                comm_weights[old_c_idx] = 0.0;
                neighbor_comms.push(old_c);

                for (v, w) in current_graph.row_entries(u_id) {
                    if v == u_id {
                        continue; // Self-loop cancels in delta-Q between communities.
                    }
                    let c = comm[v as usize];
                    let c_idx = c as usize;
                    if comm_stamp[c_idx] != stamp_gen {
                        comm_stamp[c_idx] = stamp_gen;
                        comm_weights[c_idx] = w;
                        neighbor_comms.push(c);
                    } else {
                        comm_weights[c_idx] += w;
                    }
                }

                let res_ku_inv = config.resolution * k_u * inv_two_m;
                let old_score = comm_weights[old_c_idx] - res_ku_inv * sigma_tot[old_c_idx];

                let mut best_c = old_c;
                let mut best_gain = 0.0f64;
                let mut move_to_empty = false;

                for &c in &neighbor_comms {
                    if c == old_c {
                        continue;
                    }
                    let c_idx = c as usize;
                    let score = comm_weights[c_idx] - res_ku_inv * sigma_tot[c_idx];
                    let gain = scale_gain * (score - old_score);
                    if gain > best_gain + 1e-15
                        || ((gain - best_gain).abs() <= 1e-15
                            && best_gain > 0.0
                            && !move_to_empty
                            && c < best_c)
                    {
                        best_gain = gain;
                        best_c = c;
                        move_to_empty = false;
                    }
                }

                // Under high resolution (gamma > 1), leaving a multi-node community to become an
                // isolated singleton community can strictly improve modularity (score = 0.0).
                if comm_size[old_c_idx] > 0 && !empty_comms.is_empty() {
                    let empty_gain = scale_gain * (0.0 - old_score);
                    if empty_gain > best_gain + 1e-15 {
                        best_gain = empty_gain;
                        move_to_empty = true;
                    }
                }

                let chosen_c = if best_gain > config.min_gain {
                    if move_to_empty {
                        empty_comms
                            .pop()
                            .expect("non-empty free list guaranteed above")
                    } else {
                        best_c
                    }
                } else {
                    old_c
                };

                let chosen_idx = chosen_c as usize;
                comm[u] = chosen_c;
                sigma_tot[chosen_idx] += k_u;
                comm_size[chosen_idx] += 1;

                if chosen_c != old_c {
                    if comm_size[old_c_idx] == 0 {
                        empty_comms.push(old_c);
                    }
                    pass_moved = true;
                    pass_gain += best_gain;
                }
            }

            if pass_moved {
                level_improved = true;
            }
            if !pass_moved || pass_gain <= config.min_gain {
                break;
            }
        }

        if !level_improved {
            break;
        }

        let num_new_comms = renumber_deterministic(&mut comm);
        levels_executed += 1;

        for label in &mut global_labels {
            *label = comm[*label as usize];
        }

        if num_new_comms >= n || num_new_comms <= 1 {
            break;
        }

        // Phase 2: Coarsen graph into `num_new_comms` super-nodes while keeping self-loops.
        let nnz = current_graph.nnz();
        let mut coarse_rows = Vec::with_capacity(nnz);
        let mut coarse_cols = Vec::with_capacity(nnz);
        let mut coarse_weights = Vec::with_capacity(nnz);

        for u in 0..n {
            let cu = comm[u];
            for (v, w) in current_graph.row_entries(u as NodeId) {
                coarse_rows.push(cu);
                coarse_cols.push(comm[v as usize]);
                coarse_weights.push(w);
            }
        }

        current_graph = WeightedCsr::from_triplets(
            num_new_comms,
            num_new_comms,
            &coarse_rows,
            &coarse_cols,
            &coarse_weights,
            false, // MUST retain super-node self-loops for exact modularity invariance!
        )?;
    }

    let num_communities = renumber_deterministic(&mut global_labels);
    let final_q = modularity_on_symmetric(&orig_sym, &global_labels, config.resolution);

    Ok(CommunityResult {
        labels: global_labels,
        num_communities,
        modularity: final_q,
        levels: levels_executed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    fn build_two_cliques_with_bridge(clique_size: usize, bridge_weight: f64) -> WeightedCsr {
        let n = 2 * clique_size;
        let mut edges = Vec::new();
        for c in 0..2 {
            let base = (c * clique_size) as u32;
            for i in 0..clique_size as u32 {
                for j in 0..clique_size as u32 {
                    if i != j {
                        edges.push((base + i, base + j, 1.0));
                    }
                }
            }
        }
        // Single bridge between clique 0 (node 0) and clique 1 (node clique_size)
        if bridge_weight > 0.0 {
            edges.push((0, clique_size as u32, bridge_weight));
            edges.push((clique_size as u32, 0, bridge_weight));
        }
        WeightedCsr::from_weighted_pairs(n, &edges, false).unwrap()
    }

    #[test]
    fn louvain_recovers_two_cliques_and_exact_modularity() {
        // Two K_5 cliques (10 undirected edges each -> 20 directed entries each) + 1 bridge (weight 1)
        // Total 2m = 20 + 20 + 2 = 42.
        // For the exact 2-clique partition:
        //   intra_weight = 20 + 20 = 40
        //   sigma_0 = sigma_1 = 21
        //   Q = 40/42 - 2*(21/42)^2 = 20/21 - 0.5 = 19/42 ~= 0.4523809523809524
        let g = build_two_cliques_with_bridge(5, 1.0);
        let res = louvain(&g, &LouvainConfig::default()).unwrap();
        assert_eq!(res.num_communities, 2);
        assert_eq!(&res.labels[0..5], &[0, 0, 0, 0, 0]);
        assert_eq!(&res.labels[5..10], &[1, 1, 1, 1, 1]);
        assert_close(res.modularity, 19.0 / 42.0, 1e-12);

        // Verify unweighted variant produces identical partition & modularity
        let ures = louvain_unweighted(&g.to_unweighted(), &LouvainConfig::default()).unwrap();
        assert_eq!(ures.labels, res.labels);
        assert_close(ures.modularity, res.modularity, 1e-12);

        // Verify standalone modularity() matches
        let q_check = modularity(&g, &res.labels, 1.0).unwrap();
        assert_close(q_check, 19.0 / 42.0, 1e-12);
    }

    #[test]
    fn louvain_determinism_resolution_and_hierarchical_coarsening() {
        // Ring of 6 K_4 cliques linked weakly into a ring -> exercises multi-level coarsening
        let num_cliques = 6usize;
        let k = 4usize;
        let n = num_cliques * k;
        let mut edges = Vec::new();
        for c in 0..num_cliques {
            let base = (c * k) as u32;
            for i in 0..k as u32 {
                for j in 0..k as u32 {
                    if i != j {
                        edges.push((base + i, base + j, 5.0));
                    }
                }
            }
            let next_base = (((c + 1) % num_cliques) * k) as u32;
            edges.push((base, next_base, 0.5));
            edges.push((next_base, base, 0.5));
        }
        let g = WeightedCsr::from_weighted_pairs(n, &edges, false).unwrap();

        // Standard resolution = 1.0 finds the 6 cliques deterministically
        let r1 = louvain(&g, &LouvainConfig::default()).unwrap();
        let r2 = louvain(&g, &LouvainConfig::default()).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.num_communities, 6);
        assert!(r1.modularity > 0.75);

        // Seeded order is also 100% deterministic
        let s1 = louvain(
            &g,
            &LouvainConfig {
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        let s2 = louvain(
            &g,
            &LouvainConfig {
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(s1.num_communities, 6);

        // Very low resolution merges communities coarsely
        let coarse = louvain(
            &g,
            &LouvainConfig {
                resolution: 0.01,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(coarse.num_communities < 6);

        // Very high resolution splits into finer communities (singletons at extreme gamma)
        let fine = louvain(
            &g,
            &LouvainConfig {
                resolution: 50.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fine.num_communities, n);
    }

    #[test]
    fn louvain_edge_cases_empty_singleton_disconnected_and_complete() {
        // Empty graph
        let empty = WeightedCsr::empty(0, 0);
        let re = louvain(&empty, &LouvainConfig::default()).unwrap();
        assert_eq!(re.num_communities, 0);
        assert!(re.labels.is_empty());
        assert_close(re.modularity, 0.0, 1e-12);

        // Edgeless graph of 3 isolated vertices
        let isolated = WeightedCsr::empty(3, 3);
        let ri = louvain(&isolated, &LouvainConfig::default()).unwrap();
        assert_eq!(ri.num_communities, 3);
        assert_eq!(ri.labels, vec![0, 1, 2]);
        assert_close(ri.modularity, 0.0, 1e-12);

        // Disconnected two cliques (no bridge)
        let disc = build_two_cliques_with_bridge(4, 0.0);
        let rd = louvain(&disc, &LouvainConfig::default()).unwrap();
        assert_eq!(rd.num_communities, 2);
        assert_eq!(&rd.labels[0..4], &[0, 0, 0, 0]);
        assert_eq!(&rd.labels[4..8], &[1, 1, 1, 1]);
        assert_close(rd.modularity, 0.5, 1e-12);

        // Complete graph K_5 -> single community with modularity 0.0
        let mut k5_edges = Vec::new();
        for i in 0..5u32 {
            for j in 0..5u32 {
                if i != j {
                    k5_edges.push((i, j, 1.0));
                }
            }
        }
        let k5 = WeightedCsr::from_weighted_pairs(5, &k5_edges, false).unwrap();
        let rk = louvain(&k5, &LouvainConfig::default()).unwrap();
        assert_eq!(rk.num_communities, 1);
        assert_eq!(rk.labels, vec![0; 5]);
        assert_close(rk.modularity, 0.0, 1e-12);

        // Single vertex with self-loop
        let self_loop = WeightedCsr::from_weighted_pairs(1, &[(0, 0, 2.0)], false).unwrap();
        let rs = louvain(&self_loop, &LouvainConfig::default()).unwrap();
        assert_eq!(rs.num_communities, 1);
        assert_eq!(rs.labels, vec![0]);
        assert_close(rs.modularity, 0.0, 1e-12);
    }
}
