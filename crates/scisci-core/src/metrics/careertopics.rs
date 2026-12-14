//! Career co-citing topic detection and topic switching analysis (Zeng et al. 2019,
//! *Nat. Commun.* 10:3439).
//!
//! For each author, builds the unweighted loop-free bibliographic coupling (co-citing) graph
//! among their publications, extracts the Largest Connected Component (LCC), runs deterministic
//! Louvain community detection ([`crate::graph::louvain_unweighted`]), and computes chronological
//! topic-switching statistics alongside exact analytical and optional Monte Carlo randomized
//! permutation null models.

use rayon::prelude::*;

use crate::graph::{
    largest_connected_component, louvain_unweighted, ConnectionMode, CsrGraph, LouvainConfig,
    WeightedCsr,
};
use crate::{NodeId, Result, ScisciError};

/// Minimum number of focus authors before Rayon parallelism is engaged.
const PAR_AUTHOR_THRESHOLD: usize = 16;

/// Configuration for [`career_cociting_network_topics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CareerTopicsConfig {
    /// Minimum number of shared references required to connect two of an author's papers in
    /// their co-citing graph (default: `1`).
    pub min_shared_refs: usize,
    /// When `true` (default), ignores papers with zero outgoing references before building
    /// the co-citing graph (matching Zeng et al. 2019).
    pub drop_unreferenced_papers: bool,
    /// Louvain modularity resolution parameter $\gamma \ge 0$ (default: `1.0`).
    pub resolution: f64,
    /// Optional deterministic seed for Louvain visitation order and null-model permutations.
    pub seed: Option<u64>,
    /// Number of Monte Carlo permutations of each author's chronological topic sequence for the
    /// randomized null model (default: `0`).
    ///
    /// - When `0`: `author_null_switch_means` stores the exact analytical expected switching
    ///   probability under uniform random permutation, while `author_null_switch_stds` and
    ///   `author_switch_z_scores` are `f64::NAN`.
    /// - When `> 0`: computes empirical permutation mean, standard deviation (`ddof = 0`), and
    ///   z-score via deterministic per-author seeded Fisher-Yates shuffles.
    pub null_shuffles: usize,
}

impl Default for CareerTopicsConfig {
    fn default() -> Self {
        Self {
            min_shared_refs: 1,
            drop_unreferenced_papers: true,
            resolution: 1.0,
            seed: None,
            null_shuffles: 0,
        }
    }
}

/// Flat columnar output of [`career_cociting_network_topics`].
///
/// Provides two Arrow/Polars-friendly tables:
/// 1. Paper-level topic assignments (`paper_*` columns, ordered by author order then `(year, paper_id)`).
/// 2. Author-level topic and switching summaries (`author_*` columns, one entry per processed author).
#[derive(Debug, Clone, PartialEq)]
pub struct CareerTopicsResult {
    /// Author dense ID for each LCC paper row.
    pub paper_author_ids: Vec<NodeId>,
    /// Paper dense ID for each LCC paper row.
    pub paper_ids: Vec<NodeId>,
    /// Publication year of each LCC paper row.
    pub paper_years: Vec<i16>,
    /// Detected Louvain topic community label (`0..num_topics`) for each LCC paper row.
    pub paper_topic_communities: Vec<u32>,
    /// Unweighted degree of each paper inside its author's binarized LCC co-citing network.
    pub paper_degrees: Vec<u32>,

    /// Author dense ID for each author-level summary row.
    pub author_ids: Vec<NodeId>,
    /// Number of papers in the author's Largest Connected Component.
    pub author_lcc_sizes: Vec<u32>,
    /// Number of distinct topics detected by Louvain on the LCC.
    pub author_num_topics: Vec<u32>,
    /// Louvain modularity $Q$ on the author's binarized LCC.
    pub author_modularity: Vec<f64>,
    /// Observed count of adjacent topic transitions $c_{t+1} \ne c_t$ in chronological order.
    pub author_switch_counts: Vec<u32>,
    /// Observed switching probability $P = S_{\text{obs}} / (m - 1)$ (`f64::NAN` if $m < 2$).
    pub author_switch_probabilities: Vec<f64>,
    /// Expected null switching probability (analytical when `null_shuffles == 0`, empirical
    /// permutation mean when `null_shuffles > 0`; `f64::NAN` if $m < 2$).
    pub author_null_switch_means: Vec<f64>,
    /// Empirical permutation null standard deviation (`f64::NAN` if `null_shuffles < 2` or $m < 2$).
    pub author_null_switch_stds: Vec<f64>,
    /// Switching z-score $(P - \mu_{\text{null}}) / \sigma_{\text{null}}$ (`f64::NAN` if undefined).
    pub author_switch_z_scores: Vec<f64>,
    /// Zeng et al. (2019) relative switching ratio $P / \mu_{\text{null}}$ (`f64::NAN` if undefined).
    pub author_relative_switching: Vec<f64>,
}

/// Minimal inline SplitMix64 PRNG (zero external crates).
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

    #[inline]
    fn shuffle_u32(&mut self, slice: &mut [u32]) {
        let n = slice.len();
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Per-author intermediate result produced by worker threads before flat assembly.
struct AuthorTopicOutput {
    author_id: NodeId,
    papers: Vec<(NodeId, i16, u32, u32)>, // (paper_id, year, community, degree)
    lcc_size: u32,
    num_topics: u32,
    modularity: f64,
    switch_count: u32,
    switch_prob: f64,
    null_mean: f64,
    null_std: f64,
    z_score: f64,
    relative_switching: f64,
}

/// Reusable per-thread scratch vectors avoiding inner heap churn across authors.
#[derive(Default)]
struct AuthorScratch {
    active_papers: Vec<NodeId>,
    ref_pairs: Vec<(NodeId, u32)>,
    edge_src: Vec<NodeId>,
    edge_dst: Vec<NodeId>,
    edge_w: Vec<f64>,
    shuffled_seq: Vec<u32>,
}

impl AuthorScratch {
    fn process_author(
        &mut self,
        author_id: NodeId,
        author_papers: &CsrGraph,
        out_refs: &CsrGraph,
        pub_years: &[i16],
        config: &CareerTopicsConfig,
    ) -> Result<AuthorTopicOutput> {
        self.active_papers.clear();
        for &p in author_papers.neighbors(author_id) {
            if config.drop_unreferenced_papers {
                let has_ref = out_refs.neighbors(p).iter().any(|&r| r != p);
                if !has_ref {
                    continue;
                }
            }
            self.active_papers.push(p);
        }

        let num_active = self.active_papers.len();
        if num_active == 0 {
            return Ok(AuthorTopicOutput {
                author_id,
                papers: Vec::new(),
                lcc_size: 0,
                num_topics: 0,
                modularity: 0.0,
                switch_count: 0,
                switch_prob: f64::NAN,
                null_mean: f64::NAN,
                null_std: f64::NAN,
                z_score: f64::NAN,
                relative_switching: f64::NAN,
            });
        }

        // Single-paper shortcut: 1-node LCC, 1 topic, degree 0.
        if num_active == 1 {
            let p = self.active_papers[0];
            return Ok(AuthorTopicOutput {
                author_id,
                papers: vec![(p, pub_years[p as usize], 0, 0)],
                lcc_size: 1,
                num_topics: 1,
                modularity: 0.0,
                switch_count: 0,
                switch_prob: f64::NAN,
                null_mean: f64::NAN,
                null_std: f64::NAN,
                z_score: f64::NAN,
                relative_switching: f64::NAN,
            });
        }

        // Build local unweighted, loop-free bibliographic coupling graph over `0..num_active`.
        // Because `author_papers.neighbors(author_id)` is strictly ascending, local index order
        // preserves ascending `paper_id` order (ensuring deterministic min-paper-ID LCC tie-break).
        self.ref_pairs.clear();
        for (local_idx, &p) in self.active_papers.iter().enumerate() {
            for &r in out_refs.neighbors(p) {
                if r != p {
                    self.ref_pairs.push((r, local_idx as u32));
                }
            }
        }
        self.ref_pairs.sort_unstable();

        self.edge_src.clear();
        self.edge_dst.clear();
        let mut start = 0usize;
        while start < self.ref_pairs.len() {
            let ref_id = self.ref_pairs[start].0;
            let mut end = start + 1;
            while end < self.ref_pairs.len() && self.ref_pairs[end].0 == ref_id {
                end += 1;
            }
            if end - start >= 2 {
                for i in start..end {
                    let u = self.ref_pairs[i].1;
                    for j in (i + 1)..end {
                        let v = self.ref_pairs[j].1;
                        if u != v {
                            self.edge_src.push(u);
                            self.edge_dst.push(v);
                            self.edge_src.push(v);
                            self.edge_dst.push(u);
                        }
                    }
                }
            }
            start = end;
        }

        let coupling_graph = if config.min_shared_refs <= 1 {
            CsrGraph::from_edges(num_active, &self.edge_src, &self.edge_dst, true)?
        } else {
            self.edge_w.clear();
            self.edge_w.resize(self.edge_src.len(), 1.0);
            let weighted = WeightedCsr::from_edges(
                num_active,
                &self.edge_src,
                &self.edge_dst,
                &self.edge_w,
                true,
            )?;
            weighted
                .threshold_network(config.min_shared_refs as f64, true)
                .to_unweighted()
        };

        let lcc_local = largest_connected_component(&coupling_graph, ConnectionMode::Weak)?;
        let lcc_graph = coupling_graph.induced_subgraph(&lcc_local)?;
        let lcc_size = lcc_local.len();

        let louvain_res = louvain_unweighted(
            &lcc_graph,
            &LouvainConfig {
                resolution: config.resolution,
                seed: config.seed,
                ..Default::default()
            },
        )?;

        // Collect LCC papers with their (year, paper_id, topic, degree) and sort chronologically.
        let mut papers: Vec<(NodeId, i16, u32, u32)> = Vec::with_capacity(lcc_size);
        for (sub_idx, &local_idx) in lcc_local.iter().enumerate() {
            let orig_p = self.active_papers[local_idx as usize];
            let year = pub_years[orig_p as usize];
            let comm = louvain_res.labels[sub_idx];
            let deg = lcc_graph.degree(sub_idx as NodeId) as u32;
            papers.push((orig_p, year, comm, deg));
        }
        papers.sort_unstable_by_key(|&(pid, year, _, _)| (year, pid));

        let (switch_count, switch_prob, null_mean, null_std, z_score, relative_switching) =
            if lcc_size < 2 {
                (0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
            } else {
                let transitions = (lcc_size - 1) as f64;
                let mut switches = 0u32;
                for w in papers.windows(2) {
                    if w[0].2 != w[1].2 {
                        switches += 1;
                    }
                }
                let p_obs = (switches as f64) / transitions;

                if config.null_shuffles == 0 {
                    // Exact analytical expected switching rate under uniform random permutation:
                    // E[P_rand] = 1 - sum_k n_k(n_k - 1) / (m(m - 1))
                    let mut counts = vec![0u64; louvain_res.num_communities];
                    for &(_, _, c, _) in &papers {
                        counts[c as usize] += 1;
                    }
                    let same_pairs: u64 =
                        counts.iter().map(|&n_k| n_k * n_k.saturating_sub(1)).sum();
                    let total_pairs = (lcc_size as u64) * ((lcc_size - 1) as u64);
                    let mu_exact = 1.0 - (same_pairs as f64) / (total_pairs as f64);
                    let rel = if mu_exact > 0.0 {
                        p_obs / mu_exact
                    } else {
                        f64::NAN
                    };
                    (switches, p_obs, mu_exact, f64::NAN, f64::NAN, rel)
                } else {
                    self.shuffled_seq.clear();
                    self.shuffled_seq
                        .extend(papers.iter().map(|&(_, _, c, _)| c));
                    let base_seed = config.seed.unwrap_or(0);
                    let author_seed = base_seed
                        .wrapping_add((author_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    let mut prng = SplitMix64::new(author_seed);

                    let mut mean = 0.0f64;
                    let mut m2 = 0.0f64;
                    for s_idx in 1..=config.null_shuffles {
                        prng.shuffle_u32(&mut self.shuffled_seq);
                        let mut shuf_sw = 0u32;
                        for w in self.shuffled_seq.windows(2) {
                            if w[0] != w[1] {
                                shuf_sw += 1;
                            }
                        }
                        let rate = (shuf_sw as f64) / transitions;
                        let delta = rate - mean;
                        mean += delta / (s_idx as f64);
                        let delta2 = rate - mean;
                        m2 += delta * delta2;
                    }
                    let std = if config.null_shuffles >= 2 {
                        (m2 / (config.null_shuffles as f64)).sqrt()
                    } else {
                        f64::NAN
                    };
                    let z = if std.is_finite() && std > 0.0 {
                        (p_obs - mean) / std
                    } else {
                        f64::NAN
                    };
                    let rel = if mean > 0.0 { p_obs / mean } else { f64::NAN };
                    (switches, p_obs, mean, std, z, rel)
                }
            };

        Ok(AuthorTopicOutput {
            author_id,
            papers,
            lcc_size: lcc_size as u32,
            num_topics: louvain_res.num_communities as u32,
            modularity: louvain_res.modularity,
            switch_count,
            switch_prob,
            null_mean,
            null_std,
            z_score,
            relative_switching,
        })
    }
}

/// Computes Zeng et al. (2019) career co-citing network topic communities and topic-switching
/// statistics in parallel across authors.
///
/// - `author_papers`: `author -> papers` CSR matrix (`num_authors x num_papers`).
/// - `out_refs`: `paper -> references` CSR matrix (`num_papers x num_refs`).
/// - `pub_years`: publication year slice of length `num_papers`.
/// - `focus_authors`: optional subset of author IDs to process (defaults to all `0..num_authors`).
pub fn career_cociting_network_topics(
    author_papers: &CsrGraph,
    out_refs: &CsrGraph,
    pub_years: &[i16],
    focus_authors: Option<&[NodeId]>,
    config: &CareerTopicsConfig,
) -> Result<CareerTopicsResult> {
    let n_authors = author_papers.num_rows();
    let n_papers = author_papers.num_cols();
    if out_refs.num_rows() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "out_refs rows ({}) must equal author_papers cols ({n_papers})",
            out_refs.num_rows()
        )));
    }
    if pub_years.len() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "pub_years length ({}) must equal num_papers ({n_papers})",
            pub_years.len()
        )));
    }
    if config.min_shared_refs == 0 {
        return Err(ScisciError::InvalidInput(
            "min_shared_refs must be >= 1".to_string(),
        ));
    }
    if !config.resolution.is_finite() || config.resolution < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "resolution must be finite and non-negative, got {}",
            config.resolution
        )));
    }

    let targets: Vec<NodeId> = match focus_authors {
        Some(ids) => {
            for &id in ids {
                if (id as usize) >= n_authors {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus author {id} out of bounds for {n_authors} authors"
                    )));
                }
            }
            ids.to_vec()
        }
        None => (0..n_authors as NodeId).collect(),
    };

    if targets.is_empty() {
        return Ok(CareerTopicsResult {
            paper_author_ids: Vec::new(),
            paper_ids: Vec::new(),
            paper_years: Vec::new(),
            paper_topic_communities: Vec::new(),
            paper_degrees: Vec::new(),
            author_ids: Vec::new(),
            author_lcc_sizes: Vec::new(),
            author_num_topics: Vec::new(),
            author_modularity: Vec::new(),
            author_switch_counts: Vec::new(),
            author_switch_probabilities: Vec::new(),
            author_null_switch_means: Vec::new(),
            author_null_switch_stds: Vec::new(),
            author_switch_z_scores: Vec::new(),
            author_relative_switching: Vec::new(),
        });
    }

    let outputs: Vec<AuthorTopicOutput> = if targets.len() < PAR_AUTHOR_THRESHOLD {
        let mut scratch = AuthorScratch::default();
        targets
            .iter()
            .map(|&a| scratch.process_author(a, author_papers, out_refs, pub_years, config))
            .collect::<Result<Vec<_>>>()?
    } else {
        targets
            .par_iter()
            .map_init(AuthorScratch::default, |scratch, &a| {
                scratch.process_author(a, author_papers, out_refs, pub_years, config)
            })
            .collect::<Result<Vec<_>>>()?
    };

    let total_papers: usize = outputs.iter().map(|o| o.papers.len()).sum();
    let num_out_authors = outputs.len();

    let mut paper_author_ids = Vec::with_capacity(total_papers);
    let mut paper_ids = Vec::with_capacity(total_papers);
    let mut paper_years = Vec::with_capacity(total_papers);
    let mut paper_topic_communities = Vec::with_capacity(total_papers);
    let mut paper_degrees = Vec::with_capacity(total_papers);

    let mut author_ids = Vec::with_capacity(num_out_authors);
    let mut author_lcc_sizes = Vec::with_capacity(num_out_authors);
    let mut author_num_topics = Vec::with_capacity(num_out_authors);
    let mut author_modularity = Vec::with_capacity(num_out_authors);
    let mut author_switch_counts = Vec::with_capacity(num_out_authors);
    let mut author_switch_probabilities = Vec::with_capacity(num_out_authors);
    let mut author_null_switch_means = Vec::with_capacity(num_out_authors);
    let mut author_null_switch_stds = Vec::with_capacity(num_out_authors);
    let mut author_switch_z_scores = Vec::with_capacity(num_out_authors);
    let mut author_relative_switching = Vec::with_capacity(num_out_authors);

    for out in outputs {
        author_ids.push(out.author_id);
        author_lcc_sizes.push(out.lcc_size);
        author_num_topics.push(out.num_topics);
        author_modularity.push(out.modularity);
        author_switch_counts.push(out.switch_count);
        author_switch_probabilities.push(out.switch_prob);
        author_null_switch_means.push(out.null_mean);
        author_null_switch_stds.push(out.null_std);
        author_switch_z_scores.push(out.z_score);
        author_relative_switching.push(out.relative_switching);

        for (pid, year, comm, deg) in out.papers {
            paper_author_ids.push(out.author_id);
            paper_ids.push(pid);
            paper_years.push(year);
            paper_topic_communities.push(comm);
            paper_degrees.push(deg);
        }
    }

    Ok(CareerTopicsResult {
        paper_author_ids,
        paper_ids,
        paper_years,
        paper_topic_communities,
        paper_degrees,
        author_ids,
        author_lcc_sizes,
        author_num_topics,
        author_modularity,
        author_switch_counts,
        author_switch_probabilities,
        author_null_switch_means,
        author_null_switch_stds,
        author_switch_z_scores,
        author_relative_switching,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn career_topics_detects_two_topic_clusters_and_exact_switching_stats() {
        // Author 0 publishes 8 papers across 2 clear topics bridged by 1 shared reference:
        //   Topic A (years 2000..2003): papers 0, 1, 2, 3 all cite shared core refs {10, 11}
        //   Topic B (years 2004..2007): papers 4, 5, 6, 7 all cite shared core refs {12, 13}
        //   Bridge: paper 3 also cites ref 14, paper 4 also cites ref 14 (single weak bridge so LCC = all 8!)
        //   Isolated paper 8 (year 2008): cites only ref 15 (not in LCC!)
        //   Unreferenced paper 9 (year 2009): 0 refs (dropped!)
        //
        // Chronological sequence on LCC [0,1,2,3,4,5,6,7]: [0, 0, 0, 0, 1, 1, 1, 1]
        //   - Observed switches = 1 out of 7 transitions => P_obs = 1/7
        //   - Exact analytical null switching rate:
        //     1 - (4*3 + 4*3) / (8*7) = 1 - 24/56 = 32/56 = 4/7
        //   - Relative switching = (1/7) / (4/7) = 0.25 (strong temporal clustering!)
        let num_papers = 16usize; // 0..10 author papers, 10..16 cited reference papers
        let mut pub_years = vec![1990i16; num_papers];
        for (i, y) in pub_years.iter_mut().enumerate().take(10) {
            *y = 2000 + i as i16;
        }

        let mut ref_edges = Vec::new();
        for p in 0..4u32 {
            ref_edges.push((p, 10));
            ref_edges.push((p, 11));
        }
        for p in 4..8u32 {
            ref_edges.push((p, 12));
            ref_edges.push((p, 13));
        }
        // Weak bridge between paper 3 and paper 4 via ref 14
        ref_edges.push((3, 14));
        ref_edges.push((4, 14));
        // Isolated paper 8
        ref_edges.push((8, 15));

        let out_refs = CsrGraph::from_edge_pairs(num_papers, &ref_edges, true).unwrap();
        let author_papers = CsrGraph::from_rectangular_edges(
            1,
            num_papers,
            &[0; 10],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            false,
        )
        .unwrap();

        // Analytical null (null_shuffles = 0)
        let res = career_cociting_network_topics(
            &author_papers,
            &out_refs,
            &pub_years,
            None,
            &CareerTopicsConfig::default(),
        )
        .unwrap();

        assert_eq!(res.author_ids, vec![0]);
        assert_eq!(res.author_lcc_sizes, vec![8]);
        assert_eq!(res.author_num_topics, vec![2]);
        assert!(res.author_modularity[0] > 0.4);
        assert_eq!(res.paper_ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(res.paper_topic_communities, vec![0, 0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(res.paper_degrees, vec![3, 3, 3, 4, 4, 3, 3, 3]);
        assert_eq!(res.author_switch_counts, vec![1]);
        assert_close(res.author_switch_probabilities[0], 1.0 / 7.0, 1e-12);
        assert_close(res.author_null_switch_means[0], 4.0 / 7.0, 1e-12);
        assert!(res.author_null_switch_stds[0].is_nan());
        assert!(res.author_switch_z_scores[0].is_nan());
        assert_close(res.author_relative_switching[0], 0.25, 1e-12);

        // Monte Carlo permutation null model (deterministic seeded)
        let mc_cfg = CareerTopicsConfig {
            seed: Some(12345),
            null_shuffles: 500,
            ..Default::default()
        };
        let mc1 =
            career_cociting_network_topics(&author_papers, &out_refs, &pub_years, None, &mc_cfg)
                .unwrap();
        let mc2 =
            career_cociting_network_topics(&author_papers, &out_refs, &pub_years, None, &mc_cfg)
                .unwrap();
        assert_eq!(mc1, mc2);
        // Empirical mean should closely match analytical 4/7 ~= 0.5714
        assert_close(mc1.author_null_switch_means[0], 4.0 / 7.0, 0.03);
        assert!(mc1.author_null_switch_stds[0] > 0.05);
        // Strongly negative z-score (far fewer switches than random!)
        assert!(mc1.author_switch_z_scores[0] < -1.5);

        // min_shared_refs = 2 drops the 1-ref bridge (3, 4) -> two 4-paper cliques;
        // deterministic min-paper-ID tie-break picks {0, 1, 2, 3}
        let strict_res = career_cociting_network_topics(
            &author_papers,
            &out_refs,
            &pub_years,
            None,
            &CareerTopicsConfig {
                min_shared_refs: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(strict_res.author_lcc_sizes, vec![4]);
        assert_eq!(strict_res.paper_ids, vec![0, 1, 2, 3]);
        assert_eq!(strict_res.author_num_topics, vec![1]);
    }

    #[test]
    fn career_topics_edge_cases_and_parallel_authors() {
        // 20 authors (triggers Rayon parallel path >= 16):
        //   Author 0: 0 papers
        //   Author 1: 1 paper with no refs -> empty when drop_unreferenced_papers=true
        //   Author 2: 1 paper with 1 ref -> single-node LCC (degree 0, topic 0)
        //   Authors 3..20: 2 coupled papers each (same topic, 0 switches)
        let n_authors = 20usize;
        let n_papers = 40usize;
        let pub_years: Vec<i16> = (0..n_papers).map(|i| 2000 + (i as i16)).collect();

        let mut ap_rows = Vec::new();
        let mut ap_cols = Vec::new();
        let mut ref_edges = Vec::new();

        // Author 1 -> paper 0 (no refs)
        ap_rows.push(1);
        ap_cols.push(0);

        // Author 2 -> paper 1 -> ref 39
        ap_rows.push(2);
        ap_cols.push(1);
        ref_edges.push((1, 39));

        // Authors 3..20 -> two papers each sharing ref 39
        for a in 3..n_authors as u32 {
            let p1 = 2 + (a - 3) * 2;
            let p2 = p1 + 1;
            ap_rows.push(a);
            ap_cols.push(p1);
            ap_rows.push(a);
            ap_cols.push(p2);
            ref_edges.push((p1, 39));
            ref_edges.push((p2, 39));
        }

        let author_papers =
            CsrGraph::from_rectangular_edges(n_authors, n_papers, &ap_rows, &ap_cols, false)
                .unwrap();
        let out_refs = CsrGraph::from_edge_pairs(n_papers, &ref_edges, true).unwrap();

        let res = career_cociting_network_topics(
            &author_papers,
            &out_refs,
            &pub_years,
            None,
            &CareerTopicsConfig::default(),
        )
        .unwrap();

        assert_eq!(res.author_ids.len(), n_authors);
        assert_eq!(res.author_lcc_sizes[0], 0); // 0 papers
        assert_eq!(res.author_lcc_sizes[1], 0); // 1 unreferenced paper dropped
        assert_eq!(res.author_lcc_sizes[2], 1); // 1 referenced paper -> singleton LCC
        assert_eq!(res.author_num_topics[2], 1);
        assert!(res.author_switch_probabilities[2].is_nan());

        for a in 3..n_authors {
            assert_eq!(res.author_lcc_sizes[a], 2);
            assert_eq!(res.author_num_topics[a], 1);
            assert_eq!(res.author_switch_counts[a], 0);
            assert_close(res.author_switch_probabilities[a], 0.0, 1e-12);
        }

        // With drop_unreferenced_papers = false, Author 1 retains singleton paper 0
        let keep_unref = career_cociting_network_topics(
            &author_papers,
            &out_refs,
            &pub_years,
            Some(&[1]),
            &CareerTopicsConfig {
                drop_unreferenced_papers: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(keep_unref.author_lcc_sizes, vec![1]);
        assert_eq!(keep_unref.paper_ids, vec![0]);
        assert_eq!(keep_unref.paper_degrees, vec![0]);
    }
}
