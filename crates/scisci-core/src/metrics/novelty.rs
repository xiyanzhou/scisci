//! Novelty and conventionality metrics:
//! - [`novelty_conventionality`] (Uzzi, Mukherjee, Stringer & Jones 2013, *Science*): sparse
//!   co-occurrence and stratified null-ensemble z-scores.
//! - [`analytical_commonness`] (Lee, Walsh & Wang 2015, *Research Policy* 44:684–697): exact
//!   $O(1)$-per-pair analytical PMI commonness and log-novelty with zero MCMC overhead.
//! - [`recombination_novelty`] (Wang, Veugelers & Stephan 2017, *Research Policy* 46:1416–1436;
//!   Lin, Evans & Wu 2022, *PNAS*/*JOI*): first-time combination share and difficulty-weighted
//!   cosine recombination novelty from sparse historical co-occurrence vectors.
//!
//! Key algorithmic properties:
//! - **Sparse upper-triangular co-occurrence maps** keyed by `(min(i, j) << 32) | max(i, j)` only
//!   for observed item pairs, cutting memory from $O(J^2)$ to $O(\text{nnz}(O_y))$.
//! - **Exact diagonal multiplicity formula** $O_{ii} = \sum_p \binom{m_{p,i}}{2}$ matching
//!   $\binom{r_p}{2}$ reference combinations per paper.
//! - **Stratified random permutation** of `cited_journal` within each `cited_year` stratum using
//!   an inline deterministic SplitMix64 + Xoshiro256++ PRNG (zero external RNG dependencies).
//! - **Online Welford mean/variance** with strict $\sigma_{ij} = 0$ guards and **weighted
//!   linear-interpolation quantiles** avoiding expanding $\binom{r_p}{2}$ reference pairs.

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{Result, ScisciError};

// ============================================================================
// Inline Deterministic PRNG: SplitMix64 + Xoshiro256++ (Blackman & Vigna 2018)
// ============================================================================

#[derive(Debug, Clone)]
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
}

#[derive(Debug, Clone)]
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    #[inline]
    fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // Ensure state is never all zeros.
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Derive an independent deterministic stream per `(base_seed, citing_year, sample_idx)`.
    #[inline]
    fn from_stream(base_seed: u64, citing_year: i16, sample_idx: u32) -> Self {
        let mixed = base_seed
            ^ (u64::from(citing_year as u16).wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ (u64::from(sample_idx).wrapping_mul(0x94d0_49bb_1331_11eb));
        Self::seed_from_u64(mixed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Unbiased random integer in `0..bound` via Lemire's rejection sampling.
    #[inline]
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let x = self.next_u64();
            let prod = u128::from(x) * u128::from(b);
            let low = prod as u64;
            if low >= threshold {
                return (prod >> 64) as usize;
            }
        }
    }

    /// In-place Fisher-Yates shuffle.
    #[inline]
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Configuration for [`novelty_conventionality`] (Uzzi et al. 2013 *Science*).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoveltyConfig {
    /// Number of null-model stratified permutations per `citing_year` (default: `10`).
    pub n_samples: u32,
    /// Deterministic PRNG seed (default: `42`).
    pub seed: u64,
    /// Delta degrees of freedom for null standard deviation: `0` (population std)
    /// or `1` (Bessel-corrected sample std). Default: `0`.
    pub ddof: u8,
}

impl Default for NoveltyConfig {
    fn default() -> Self {
        Self {
            n_samples: 10,
            seed: 42,
            ddof: 0,
        }
    }
}

impl NoveltyConfig {
    fn validate(&self) -> Result<()> {
        if self.ddof > 1 {
            return Err(ScisciError::InvalidInput(format!(
                "novelty ddof must be 0 or 1, got {}",
                self.ddof
            )));
        }
        Ok(())
    }
}

/// Paper-level novelty and conventionality scores (Uzzi et al. 2013).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoveltyResult {
    /// Dense paper identifier (`citing_paper_id`).
    pub paper_id: u32,
    /// 10th percentile of finite reference-journal pair z-scores (`None` if `atyp_pairs == 0`).
    /// Lower (especially negative) values indicate higher atypicality / novelty.
    pub atyp_10pct_z: Option<f64>,
    /// Median (50th percentile) of finite reference-journal pair z-scores (`None` if `atyp_pairs == 0`).
    /// Higher values indicate higher conventionality.
    pub atyp_median_z: Option<f64>,
    /// Number of valid reference journal pairs with finite z-score ($\sigma_{ij} > 0$).
    pub atyp_pairs: u32,
}

// ============================================================================
// Core Sparse Co-Occurrence & Stratified Null Computation
// ============================================================================

/// Pack an unordered journal pair into an upper-triangular `u64` key `(min << 32) | max`.
#[inline]
pub(crate) fn pack_journal_pair(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

/// Run-length encode a sorted slice of journal IDs into `(journal_id, multiplicity)` pairs.
#[inline]
fn rle_sorted(sorted: &[u32], out: &mut Vec<(u32, u32)>) {
    out.clear();
    let mut i = 0;
    let n = sorted.len();
    while i < n {
        let j_id = sorted[i];
        let mut end = i + 1;
        while end < n && sorted[end] == j_id {
            end += 1;
        }
        out.push((j_id, (end - i) as u32));
        i = end;
    }
}

/// Evaluate exact linear-interpolation quantile (`numpy.percentile(..., method="linear")`)
/// from sorted `(value, multiplicity)` pairs with total multiplicity `total_count >= 1`.
#[inline]
fn weighted_linear_quantile(sorted_pairs: &[(f64, u64)], total_count: u64, q: f64) -> f64 {
    debug_assert!(total_count >= 1);
    if total_count == 1 {
        return sorted_pairs[0].0;
    }
    let pos = q * ((total_count - 1) as f64);
    let lo_rank = pos.floor() as u64;
    let hi_rank = pos.ceil() as u64;
    let frac = pos - (lo_rank as f64);

    let mut cum: u64 = 0;
    let mut v_lo = sorted_pairs[0].0;
    let mut v_hi = sorted_pairs[sorted_pairs.len() - 1].0;
    let mut found_lo = false;

    for &(val, mult) in sorted_pairs {
        let next_cum = cum + mult;
        if !found_lo && lo_rank < next_cum {
            v_lo = val;
            found_lo = true;
        }
        if hi_rank < next_cum {
            v_hi = val;
            break;
        }
        cum = next_cum;
    }

    v_lo + frac * (v_hi - v_lo)
}

/// Sparse observed journal-pair co-occurrence counts for one citing year (using exact diagonal
/// multiplicity $\binom{m_{p,i}}{2}$ and off-diagonal $m_{p,i} m_{p,j}$).
fn build_observed_pairs(
    paper_offsets: &[usize],
    orig_journals: &[u32],
) -> (FxHashMap<u64, u32>, Vec<u64>) {
    let mut obs_index: FxHashMap<u64, u32> = FxHashMap::default();
    let mut obs_counts: Vec<u64> = Vec::new();
    let mut paper_buf: Vec<u32> = Vec::new();
    let mut rle_buf: Vec<(u32, u32)> = Vec::new();

    for p in 0..paper_offsets.len().saturating_sub(1) {
        let start = paper_offsets[p];
        let end = paper_offsets[p + 1];
        if end - start < 2 {
            continue;
        }
        paper_buf.clear();
        paper_buf.extend_from_slice(&orig_journals[start..end]);
        paper_buf.sort_unstable();
        rle_sorted(&paper_buf, &mut rle_buf);

        let d = rle_buf.len();
        for a in 0..d {
            let (ja, ma) = rle_buf[a];
            if ma >= 2 {
                let diag_count = u64::from(ma) * u64::from(ma - 1) / 2;
                let key = pack_journal_pair(ja, ja);
                if let Some(&idx) = obs_index.get(&key) {
                    obs_counts[idx as usize] += diag_count;
                } else {
                    let idx = obs_counts.len() as u32;
                    obs_index.insert(key, idx);
                    obs_counts.push(diag_count);
                }
            }
            for &(jb, mb) in rle_buf.iter().skip(a + 1) {
                let pair_count = u64::from(ma) * u64::from(mb);
                let key = pack_journal_pair(ja, jb);
                if let Some(&idx) = obs_index.get(&key) {
                    obs_counts[idx as usize] += pair_count;
                } else {
                    let idx = obs_counts.len() as u32;
                    obs_index.insert(key, idx);
                    obs_counts.push(pair_count);
                }
            }
        }
    }

    (obs_index, obs_counts)
}

/// Accumulate Welford `(count, mean, m2)` across a deterministic range of sample indices
/// `sample_start..sample_end`.
#[allow(clippy::too_many_arguments)]
fn run_sample_range(
    citing_year: i16,
    seed: u64,
    sample_start: u32,
    sample_end: u32,
    paper_offsets: &[usize],
    stratum_offsets: &[usize],
    stratum_slots: &[usize],
    stratum_orig_journals: &[u32],
    obs_index: &FxHashMap<u64, u32>,
    n_obs: usize,
) -> (u64, Vec<f64>, Vec<f64>) {
    let n_edges_y = stratum_orig_journals.len();
    let n_papers = paper_offsets.len().saturating_sub(1);
    let mut shuffled_journals = vec![0_u32; n_edges_y];
    let mut edge_journals = vec![0_u32; n_edges_y];
    let mut sample_counts = vec![0_u64; n_obs];
    let mut mean = vec![0.0_f64; n_obs];
    let mut m2 = vec![0.0_f64; n_obs];
    let mut paper_buf: Vec<u32> = Vec::new();
    let mut rle_buf: Vec<(u32, u32)> = Vec::new();

    let mut step_count: u64 = 0;
    for s in sample_start..sample_end {
        let mut rng = Xoshiro256PlusPlus::from_stream(seed, citing_year, s);
        shuffled_journals.copy_from_slice(stratum_orig_journals);
        for st in 0..stratum_offsets.len().saturating_sub(1) {
            let a = stratum_offsets[st];
            let b = stratum_offsets[st + 1];
            if b - a > 1 {
                rng.shuffle(&mut shuffled_journals[a..b]);
            }
        }
        for (k, &slot) in stratum_slots.iter().enumerate() {
            edge_journals[slot] = shuffled_journals[k];
        }

        // Accumulate observed-key co-occurrences for this null sample.
        for p in 0..n_papers {
            let start = paper_offsets[p];
            let end = paper_offsets[p + 1];
            if end - start < 2 {
                continue;
            }
            paper_buf.clear();
            paper_buf.extend_from_slice(&edge_journals[start..end]);
            paper_buf.sort_unstable();
            rle_sorted(&paper_buf, &mut rle_buf);

            let d = rle_buf.len();
            for a in 0..d {
                let (ja, ma) = rle_buf[a];
                if ma >= 2 {
                    let key = pack_journal_pair(ja, ja);
                    if let Some(&idx) = obs_index.get(&key) {
                        sample_counts[idx as usize] += u64::from(ma) * u64::from(ma - 1) / 2;
                    }
                }
                for &(jb, mb) in rle_buf.iter().skip(a + 1) {
                    let key = pack_journal_pair(ja, jb);
                    if let Some(&idx) = obs_index.get(&key) {
                        sample_counts[idx as usize] += u64::from(ma) * u64::from(mb);
                    }
                }
            }
        }

        // Online Welford update across all observed pairs (including zeros) and reset counts.
        step_count += 1;
        let inv_step = 1.0 / (step_count as f64);
        for idx in 0..n_obs {
            let x = sample_counts[idx] as f64;
            sample_counts[idx] = 0;
            let delta = x - mean[idx];
            mean[idx] += delta * inv_step;
            let delta2 = x - mean[idx];
            m2[idx] += delta * delta2;
        }
    }

    (step_count, mean, m2)
}

/// Merge two Welford states using Chan's parallel variance formula.
fn merge_welford(
    n_a: u64,
    mean_a: &mut [f64],
    m2_a: &mut [f64],
    n_b: u64,
    mean_b: &[f64],
    m2_b: &[f64],
) -> u64 {
    if n_b == 0 {
        return n_a;
    }
    if n_a == 0 {
        mean_a.copy_from_slice(mean_b);
        m2_a.copy_from_slice(m2_b);
        return n_b;
    }
    let n = n_a + n_b;
    let n_a_f = n_a as f64;
    let n_b_f = n_b as f64;
    let inv_n = 1.0 / (n as f64);
    let factor = n_a_f * n_b_f * inv_n;
    for i in 0..mean_a.len() {
        let delta = mean_b[i] - mean_a[i];
        mean_a[i] += delta * n_b_f * inv_n;
        m2_a[i] += m2_b[i] + delta * delta * factor;
    }
    n
}

#[derive(Clone, Copy)]
struct CitationEdgeRefs<'a> {
    citing_papers: &'a [u32],
    cited_journals: &'a [u32],
    cited_years: &'a [i16],
}

fn process_citing_year(
    citing_year: i16,
    mut year_edge_indices: Vec<usize>,
    edges: CitationEdgeRefs<'_>,
    focus_set: Option<&FxHashSet<u32>>,
    config: &NoveltyConfig,
    parallel_samples: bool,
) -> Vec<NoveltyResult> {
    let CitationEdgeRefs {
        citing_papers,
        cited_journals,
        cited_years,
    } = edges;
    // Sort edges deterministically by (citing_paper, cited_year, cited_journal).
    year_edge_indices
        .sort_unstable_by_key(|&e| (citing_papers[e], cited_years[e], cited_journals[e]));

    let n_edges_y = year_edge_indices.len();
    let mut paper_ids: Vec<u32> = Vec::new();
    let mut paper_offsets: Vec<usize> = Vec::new();
    let mut orig_journals: Vec<u32> = Vec::with_capacity(n_edges_y);
    let mut edge_cited_years: Vec<i16> = Vec::with_capacity(n_edges_y);

    paper_offsets.push(0);
    let mut idx = 0;
    while idx < n_edges_y {
        let pid = citing_papers[year_edge_indices[idx]];
        paper_ids.push(pid);
        while idx < n_edges_y && citing_papers[year_edge_indices[idx]] == pid {
            let e = year_edge_indices[idx];
            orig_journals.push(cited_journals[e]);
            edge_cited_years.push(cited_years[e]);
            idx += 1;
        }
        paper_offsets.push(idx);
    }

    let (obs_index, obs_counts) = build_observed_pairs(&paper_offsets, &orig_journals);
    let n_obs = obs_counts.len();

    if n_obs == 0 || config.n_samples <= u32::from(config.ddof) {
        return paper_ids
            .into_iter()
            .filter(|pid| focus_set.is_none_or(|fs| fs.contains(pid)))
            .map(|paper_id| NoveltyResult {
                paper_id,
                atyp_10pct_z: None,
                atyp_median_z: None,
                atyp_pairs: 0,
            })
            .collect();
    }

    // Group edge slots by cited_year into contiguous strata (sorted by cited_year).
    let mut cy_slot_pairs: Vec<(i16, usize)> = edge_cited_years
        .iter()
        .enumerate()
        .map(|(slot, &cy)| (cy, slot))
        .collect();
    cy_slot_pairs.sort_unstable();

    let mut stratum_offsets: Vec<usize> = Vec::new();
    let mut stratum_slots: Vec<usize> = Vec::with_capacity(n_edges_y);
    let mut stratum_orig_journals: Vec<u32> = Vec::with_capacity(n_edges_y);
    stratum_offsets.push(0);
    let mut pos = 0;
    while pos < n_edges_y {
        let cy = cy_slot_pairs[pos].0;
        while pos < n_edges_y && cy_slot_pairs[pos].0 == cy {
            let slot = cy_slot_pairs[pos].1;
            stratum_slots.push(slot);
            stratum_orig_journals.push(orig_journals[slot]);
            pos += 1;
        }
        stratum_offsets.push(pos);
    }

    // Run null ensemble permutations.
    let (mean, m2) = if parallel_samples && config.n_samples >= 4 && n_edges_y >= 4_096 {
        let n_chunks = rayon::current_num_threads().min(config.n_samples as usize);
        let chunk_ranges: Vec<(u32, u32)> = (0..n_chunks)
            .map(|c| {
                let start = ((c as u64) * u64::from(config.n_samples) / (n_chunks as u64)) as u32;
                let end =
                    (((c + 1) as u64) * u64::from(config.n_samples) / (n_chunks as u64)) as u32;
                (start, end)
            })
            .filter(|&(s, e)| s < e)
            .collect();

        let partials: Vec<(u64, Vec<f64>, Vec<f64>)> = chunk_ranges
            .into_par_iter()
            .map(|(s_start, s_end)| {
                run_sample_range(
                    citing_year,
                    config.seed,
                    s_start,
                    s_end,
                    &paper_offsets,
                    &stratum_offsets,
                    &stratum_slots,
                    &stratum_orig_journals,
                    &obs_index,
                    n_obs,
                )
            })
            .collect();

        let mut iter = partials.into_iter();
        let (mut acc_n, mut acc_mean, mut acc_m2) = iter.next().expect("non-empty chunk ranges");
        for (nb, mb, m2b) in iter {
            acc_n = merge_welford(acc_n, &mut acc_mean, &mut acc_m2, nb, &mb, &m2b);
        }
        (acc_mean, acc_m2)
    } else {
        let (_, m, v) = run_sample_range(
            citing_year,
            config.seed,
            0,
            config.n_samples,
            &paper_offsets,
            &stratum_offsets,
            &stratum_slots,
            &stratum_orig_journals,
            &obs_index,
            n_obs,
        );
        (m, v)
    };

    // Compute pair z-scores while guarding sigma == 0.
    let denom = f64::from(config.n_samples - u32::from(config.ddof));
    let mut z_scores = vec![f64::NAN; n_obs];
    for idx in 0..n_obs {
        let var = (m2[idx] / denom).max(0.0);
        let sigma = var.sqrt();
        if sigma.is_finite() && sigma > 0.0 {
            let z = (obs_counts[idx] as f64 - mean[idx]) / sigma;
            if z.is_finite() {
                z_scores[idx] = z;
            }
        }
    }

    // Score each target paper via weighted linear-interpolation quantiles.
    let mut paper_buf: Vec<u32> = Vec::new();
    let mut rle_buf: Vec<(u32, u32)> = Vec::new();
    let mut z_pairs: Vec<(f64, u64)> = Vec::new();
    let mut results = Vec::new();

    for (p, &pid) in paper_ids.iter().enumerate() {
        if let Some(fs) = focus_set {
            if !fs.contains(&pid) {
                continue;
            }
        }
        let start = paper_offsets[p];
        let end = paper_offsets[p + 1];
        if end - start < 2 {
            results.push(NoveltyResult {
                paper_id: pid,
                atyp_10pct_z: None,
                atyp_median_z: None,
                atyp_pairs: 0,
            });
            continue;
        }

        paper_buf.clear();
        paper_buf.extend_from_slice(&orig_journals[start..end]);
        paper_buf.sort_unstable();
        rle_sorted(&paper_buf, &mut rle_buf);

        z_pairs.clear();
        let mut total_pairs: u64 = 0;
        let d = rle_buf.len();
        for a in 0..d {
            let (ja, ma) = rle_buf[a];
            if ma >= 2 {
                let key = pack_journal_pair(ja, ja);
                if let Some(&pair_idx) = obs_index.get(&key) {
                    let z = z_scores[pair_idx as usize];
                    if z.is_finite() {
                        let mult = u64::from(ma) * u64::from(ma - 1) / 2;
                        z_pairs.push((z, mult));
                        total_pairs += mult;
                    }
                }
            }
            for &(jb, mb) in rle_buf.iter().skip(a + 1) {
                let key = pack_journal_pair(ja, jb);
                if let Some(&pair_idx) = obs_index.get(&key) {
                    let z = z_scores[pair_idx as usize];
                    if z.is_finite() {
                        let mult = u64::from(ma) * u64::from(mb);
                        z_pairs.push((z, mult));
                        total_pairs += mult;
                    }
                }
            }
        }

        if total_pairs == 0 {
            results.push(NoveltyResult {
                paper_id: pid,
                atyp_10pct_z: None,
                atyp_median_z: None,
                atyp_pairs: 0,
            });
            continue;
        }

        z_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let p10 = weighted_linear_quantile(&z_pairs, total_pairs, 0.10);
        let p50 = weighted_linear_quantile(&z_pairs, total_pairs, 0.50);

        results.push(NoveltyResult {
            paper_id: pid,
            atyp_10pct_z: Some(p10),
            atyp_median_z: Some(p50),
            atyp_pairs: u32::try_from(total_pairs).unwrap_or(u32::MAX),
        });
    }

    results
}

/// Compute Uzzi et al. (2013 *Science*) novelty (`atyp_10pct_z`) and conventionality
/// (`atyp_median_z`) scores from flat citation edge arrays.
///
/// Each index `e` across the four edge slices represents one citation edge from paper
/// `citing_papers[e]` (published in `citing_years[e]`) to a cited paper published in journal
/// `cited_journals[e]` in year `cited_years[e]`. Edges with missing years or missing journals
/// should be filtered out prior to calling this function.
///
/// - When `focus_papers` is `None`, returns one [`NoveltyResult`] per unique paper present in
///   `citing_papers`, sorted by `paper_id` ascending.
/// - When `focus_papers` is `Some(focus)`, returns one [`NoveltyResult`] per element of `focus`
///   in the exact order of `focus` (including `None` scores for focus papers with `< 2` edges).
///   Note that observed counts and null ensembles still include ALL papers in each active
///   `citing_year`.
pub fn novelty_conventionality(
    citing_papers: &[u32],
    citing_years: &[i16],
    cited_journals: &[u32],
    cited_years: &[i16],
    focus_papers: Option<&[u32]>,
    config: &NoveltyConfig,
) -> Result<Vec<NoveltyResult>> {
    config.validate()?;
    let n_edges = citing_papers.len();
    if citing_years.len() != n_edges
        || cited_journals.len() != n_edges
        || cited_years.len() != n_edges
    {
        return Err(ScisciError::InvalidInput(
            "citing_papers, citing_years, cited_journals, and cited_years must have identical lengths"
                .to_string(),
        ));
    }

    if n_edges == 0 {
        return Ok(match focus_papers {
            None => Vec::new(),
            Some(focus) => focus
                .iter()
                .map(|&paper_id| NoveltyResult {
                    paper_id,
                    atyp_10pct_z: None,
                    atyp_median_z: None,
                    atyp_pairs: 0,
                })
                .collect(),
        });
    }

    let focus_set: Option<FxHashSet<u32>> =
        focus_papers.map(|fp| fp.iter().copied().collect::<FxHashSet<u32>>());

    // Group edge indices by citing_year.
    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for (e, &cy) in citing_years.iter().enumerate() {
        by_year.entry(cy).or_default().push(e);
    }

    // If focus_papers is specified, retain only citing_years containing at least one focus paper.
    let mut active_years: Vec<(i16, Vec<usize>)> = by_year
        .into_iter()
        .filter(|(_, edges)| {
            focus_set
                .as_ref()
                .is_none_or(|fs| edges.iter().any(|&e| fs.contains(&citing_papers[e])))
        })
        .collect();
    active_years.sort_unstable_by_key(|&(year, _)| year);

    let edge_refs = CitationEdgeRefs {
        citing_papers,
        cited_journals,
        cited_years,
    };
    let parallel_samples = active_years.len() == 1;
    let year_results: Vec<Vec<NoveltyResult>> = if active_years.len() > 1 {
        active_years
            .into_par_iter()
            .map(|(year, edges)| {
                process_citing_year(year, edges, edge_refs, focus_set.as_ref(), config, false)
            })
            .collect()
    } else {
        active_years
            .into_iter()
            .map(|(year, edges)| {
                process_citing_year(
                    year,
                    edges,
                    edge_refs,
                    focus_set.as_ref(),
                    config,
                    parallel_samples,
                )
            })
            .collect()
    };

    if let Some(focus) = focus_papers {
        let mut by_pid: FxHashMap<u32, NoveltyResult> = FxHashMap::default();
        for batch in year_results {
            for res in batch {
                by_pid.insert(res.paper_id, res);
            }
        }
        Ok(focus
            .iter()
            .map(|&pid| {
                by_pid.get(&pid).copied().unwrap_or(NoveltyResult {
                    paper_id: pid,
                    atyp_10pct_z: None,
                    atyp_median_z: None,
                    atyp_pairs: 0,
                })
            })
            .collect())
    } else {
        let total: usize = year_results.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut batch in year_results {
            all.append(&mut batch);
        }
        all.sort_unstable_by_key(|r| r.paper_id);
        Ok(all)
    }
}

// ============================================================================
// 2. Analytical Commonness / PMI Novelty (Lee, Walsh & Wang 2015 Research Policy)
// ============================================================================

/// Marginal baseline for [`analytical_commonness`] (Lee, Walsh & Wang 2015 *Research Policy*).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommonnessBaseline {
    /// Exact pair-configuration PMI baseline:
    /// $C_{ij,t} = 2 N_t N_{ij,t} / (d_{i,t} d_{j,t})$ for $i < j$ and
    /// $C_{ii,t} = 4 N_t N_{ii,t} / d_{i,t}^2$ for $i = j$ (when `include_self_pairs` is true),
    /// where $N_t = \sum_{a \le b} N_{ab,t}$ and $d_{i,t} = 2 N_{ii,t} + \sum_{j \ne i} N_{ij,t}$.
    #[default]
    Endpoint,
    /// Binary paper-marginal PMI baseline (Lee et al. 2015 Eq. 1):
    /// $C_{ij,t} = N_{ij,t} N_t / (N_{i,t} N_{j,t})$ over distinct cited item sets $S(p)$ ($i < j$),
    /// where $N_t = |P_t|$ is the number of papers in year $t$ and $N_{i,t}$ is the number of
    /// papers in year $t$ citing item $i$.
    PaperMarginal,
}

/// Configuration for [`analytical_commonness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommonnessConfig {
    /// Marginal baseline formula (default: [`CommonnessBaseline::Endpoint`]).
    pub baseline: CommonnessBaseline,
    /// When `false` (default, Lee et al. 2015), deduplicates each paper's cited items into a
    /// distinct set $S(p)$ and evaluates only distinct pairs $i < j$. When `true` (supported only
    /// with [`CommonnessBaseline::Endpoint`]), retains item multiplicities $m_{p,i}$ and includes
    /// diagonal self-pairs $(i, i)$ with multiplicity $\binom{m_{p,i}}{2}$.
    pub include_self_pairs: bool,
}

impl CommonnessConfig {
    fn validate(&self) -> Result<()> {
        if self.baseline == CommonnessBaseline::PaperMarginal && self.include_self_pairs {
            return Err(ScisciError::InvalidInput(
                "include_self_pairs=true is only supported with CommonnessBaseline::Endpoint"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Paper-level analytical commonness and log-novelty scores (Lee, Walsh & Wang 2015).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommonnessResult {
    /// Dense paper identifier (`citing_paper_id`).
    pub paper_id: u32,
    /// 10th percentile of reference-pair commonness scores (`None` if `valid_pairs == 0`).
    pub commonness_p10: Option<f64>,
    /// Median (50th percentile) of reference-pair commonness scores (`None` if `valid_pairs == 0`).
    pub commonness_median: Option<f64>,
    /// Minimum reference-pair commonness score (`None` if `valid_pairs == 0`).
    pub commonness_min: Option<f64>,
    /// Negative natural log of 10th-percentile commonness: $-\ln(\text{commonness\_p10})$.
    pub novelty_p10: Option<f64>,
    /// Negative natural log of median commonness: $-\ln(\text{commonness\_median})$.
    pub novelty_median: Option<f64>,
    /// Number of valid reference item pairs scored for this paper.
    pub valid_pairs: u32,
}

#[inline]
fn unpack_pair(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
}

fn process_commonness_year(
    mut year_edge_indices: Vec<usize>,
    citing_papers: &[u32],
    cited_items: &[u32],
    focus_set: Option<&FxHashSet<u32>>,
    config: &CommonnessConfig,
) -> Vec<CommonnessResult> {
    year_edge_indices.sort_unstable_by_key(|&e| (citing_papers[e], cited_items[e]));

    let n_edges_y = year_edge_indices.len();
    let mut paper_ids: Vec<u32> = Vec::new();
    let mut paper_offsets: Vec<usize> = Vec::new();
    let mut items_flat: Vec<u32> = Vec::with_capacity(n_edges_y);

    paper_offsets.push(0);
    let mut idx = 0;
    while idx < n_edges_y {
        let pid = citing_papers[year_edge_indices[idx]];
        paper_ids.push(pid);
        while idx < n_edges_y && citing_papers[year_edge_indices[idx]] == pid {
            items_flat.push(cited_items[year_edge_indices[idx]]);
            idx += 1;
        }
        paper_offsets.push(idx);
    }

    let n_papers_y = paper_ids.len();
    let mut pair_counts: FxHashMap<u64, u64> = FxHashMap::default();
    let mut item_marginals: FxHashMap<u32, u64> = FxHashMap::default();
    let mut total_unordered_pairs: u64 = 0;
    let mut rle_buf: Vec<(u32, u32)> = Vec::new();

    for p in 0..n_papers_y {
        let s = paper_offsets[p];
        let e = paper_offsets[p + 1];
        // Slice items_flat[s..e] is already sorted by cited_item.
        rle_sorted(&items_flat[s..e], &mut rle_buf);

        if config.baseline == CommonnessBaseline::PaperMarginal {
            for &(it, _) in &rle_buf {
                *item_marginals.entry(it).or_insert(0) += 1;
            }
            let d = rle_buf.len();
            for a in 0..d {
                let ia = rle_buf[a].0;
                for &(ib, _) in rle_buf.iter().skip(a + 1) {
                    let key = pack_journal_pair(ia, ib);
                    *pair_counts.entry(key).or_insert(0) += 1;
                }
            }
        } else if config.include_self_pairs {
            let d = rle_buf.len();
            for a in 0..d {
                let (ia, ma) = rle_buf[a];
                if ma >= 2 {
                    let diag = u64::from(ma) * u64::from(ma - 1) / 2;
                    *pair_counts.entry(pack_journal_pair(ia, ia)).or_insert(0) += diag;
                    *item_marginals.entry(ia).or_insert(0) += 2 * diag;
                    total_unordered_pairs += diag;
                }
                for &(ib, mb) in rle_buf.iter().skip(a + 1) {
                    let mult = u64::from(ma) * u64::from(mb);
                    *pair_counts.entry(pack_journal_pair(ia, ib)).or_insert(0) += mult;
                    *item_marginals.entry(ia).or_insert(0) += mult;
                    *item_marginals.entry(ib).or_insert(0) += mult;
                    total_unordered_pairs += mult;
                }
            }
        } else {
            let d = rle_buf.len();
            for a in 0..d {
                let ia = rle_buf[a].0;
                for &(ib, _) in rle_buf.iter().skip(a + 1) {
                    *pair_counts.entry(pack_journal_pair(ia, ib)).or_insert(0) += 1;
                    *item_marginals.entry(ia).or_insert(0) += 1;
                    *item_marginals.entry(ib).or_insert(0) += 1;
                    total_unordered_pairs += 1;
                }
            }
        }
    }

    // Score each target paper in O(1) per pair using weighted linear-interpolation quantiles.
    let mut c_pairs: Vec<(f64, u64)> = Vec::new();
    let mut results = Vec::new();
    let n_papers_f = n_papers_y as f64;
    let total_pairs_f = total_unordered_pairs as f64;

    let eval_pair = |ia: u32, ib: u32| -> Option<f64> {
        let key = pack_journal_pair(ia, ib);
        let &n_ab = pair_counts.get(&key)?;
        let &da = item_marginals.get(&ia)?;
        let &db = item_marginals.get(&ib)?;
        if n_ab == 0 || da == 0 || db == 0 {
            return None;
        }
        let denom = (da as f64) * (db as f64);
        let c = match config.baseline {
            CommonnessBaseline::PaperMarginal => (n_ab as f64) * n_papers_f / denom,
            CommonnessBaseline::Endpoint => {
                let factor = if ia == ib { 4.0 } else { 2.0 };
                factor * total_pairs_f * (n_ab as f64) / denom
            }
        };
        (c.is_finite() && c > 0.0).then_some(c)
    };

    for (p, &pid) in paper_ids.iter().enumerate() {
        if let Some(fs) = focus_set {
            if !fs.contains(&pid) {
                continue;
            }
        }
        let s = paper_offsets[p];
        let e = paper_offsets[p + 1];
        rle_sorted(&items_flat[s..e], &mut rle_buf);

        c_pairs.clear();
        let mut total_valid: u64 = 0;
        let d = rle_buf.len();

        if config.include_self_pairs {
            for a in 0..d {
                let (ia, ma) = rle_buf[a];
                if ma >= 2 {
                    if let Some(c) = eval_pair(ia, ia) {
                        let mult = u64::from(ma) * u64::from(ma - 1) / 2;
                        c_pairs.push((c, mult));
                        total_valid += mult;
                    }
                }
                for &(ib, mb) in rle_buf.iter().skip(a + 1) {
                    if let Some(c) = eval_pair(ia, ib) {
                        let mult = u64::from(ma) * u64::from(mb);
                        c_pairs.push((c, mult));
                        total_valid += mult;
                    }
                }
            }
        } else {
            for a in 0..d {
                let ia = rle_buf[a].0;
                for &(ib, _) in rle_buf.iter().skip(a + 1) {
                    if let Some(c) = eval_pair(ia, ib) {
                        c_pairs.push((c, 1));
                        total_valid += 1;
                    }
                }
            }
        }

        if total_valid == 0 {
            results.push(CommonnessResult {
                paper_id: pid,
                commonness_p10: None,
                commonness_median: None,
                commonness_min: None,
                novelty_p10: None,
                novelty_median: None,
                valid_pairs: 0,
            });
            continue;
        }

        c_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let p10 = weighted_linear_quantile(&c_pairs, total_valid, 0.10);
        let p50 = weighted_linear_quantile(&c_pairs, total_valid, 0.50);
        let c_min = c_pairs[0].0;

        results.push(CommonnessResult {
            paper_id: pid,
            commonness_p10: Some(p10),
            commonness_median: Some(p50),
            commonness_min: Some(c_min),
            novelty_p10: Some(-p10.ln()),
            novelty_median: Some(-p50.ln()),
            valid_pairs: u32::try_from(total_valid).unwrap_or(u32::MAX),
        });
    }

    results
}

/// Compute Lee, Walsh & Wang (2015 *Research Policy*) exact analytical PMI commonness and
/// log-novelty scores per `citing_year` in parallel via Rayon (zero MCMC overhead).
///
/// Each index `e` represents a reference from paper `citing_papers[e]` (published in
/// `citing_years[e]`) to cited item `cited_items[e]` (typically a journal/source ID or field ID).
///
/// - When `focus_papers` is `None`, returns one [`CommonnessResult`] per unique paper sorted by
///   `paper_id` ascending.
/// - When `focus_papers` is `Some(focus)`, returns one [`CommonnessResult`] per element of
///   `focus` in the exact order of `focus`, while ALL papers in active citing years still
///   contribute to the cohort marginals and co-occurrence counts.
pub fn analytical_commonness(
    citing_papers: &[u32],
    citing_years: &[i16],
    cited_items: &[u32],
    focus_papers: Option<&[u32]>,
    config: &CommonnessConfig,
) -> Result<Vec<CommonnessResult>> {
    config.validate()?;
    let n_edges = citing_papers.len();
    if citing_years.len() != n_edges || cited_items.len() != n_edges {
        return Err(ScisciError::InvalidInput(
            "citing_papers, citing_years, and cited_items must have identical lengths".to_string(),
        ));
    }

    if n_edges == 0 {
        return Ok(match focus_papers {
            None => Vec::new(),
            Some(focus) => focus
                .iter()
                .map(|&paper_id| CommonnessResult {
                    paper_id,
                    commonness_p10: None,
                    commonness_median: None,
                    commonness_min: None,
                    novelty_p10: None,
                    novelty_median: None,
                    valid_pairs: 0,
                })
                .collect(),
        });
    }

    let focus_set: Option<FxHashSet<u32>> =
        focus_papers.map(|fp| fp.iter().copied().collect::<FxHashSet<u32>>());

    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for (e, &cy) in citing_years.iter().enumerate() {
        by_year.entry(cy).or_default().push(e);
    }

    let mut active_years: Vec<(i16, Vec<usize>)> = by_year
        .into_iter()
        .filter(|(_, edges)| {
            focus_set
                .as_ref()
                .is_none_or(|fs| edges.iter().any(|&e| fs.contains(&citing_papers[e])))
        })
        .collect();
    active_years.sort_unstable_by_key(|&(y, _)| y);

    let year_results: Vec<Vec<CommonnessResult>> = if active_years.len() > 1 {
        active_years
            .into_par_iter()
            .map(|(_, edges)| {
                process_commonness_year(
                    edges,
                    citing_papers,
                    cited_items,
                    focus_set.as_ref(),
                    config,
                )
            })
            .collect()
    } else {
        active_years
            .into_iter()
            .map(|(_, edges)| {
                process_commonness_year(
                    edges,
                    citing_papers,
                    cited_items,
                    focus_set.as_ref(),
                    config,
                )
            })
            .collect()
    };

    if let Some(focus) = focus_papers {
        let mut by_pid: FxHashMap<u32, CommonnessResult> = FxHashMap::default();
        for batch in year_results {
            for res in batch {
                by_pid.insert(res.paper_id, res);
            }
        }
        Ok(focus
            .iter()
            .map(|&pid| {
                by_pid.get(&pid).copied().unwrap_or(CommonnessResult {
                    paper_id: pid,
                    commonness_p10: None,
                    commonness_median: None,
                    commonness_min: None,
                    novelty_p10: None,
                    novelty_median: None,
                    valid_pairs: 0,
                })
            })
            .collect())
    } else {
        let total: usize = year_results.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut batch in year_results {
            all.append(&mut batch);
        }
        all.sort_unstable_by_key(|r| r.paper_id);
        Ok(all)
    }
}

// ============================================================================
// 3. First-Time Recombination Novelty (Wang et al. 2017; Lin et al. 2022)
// ============================================================================

/// Configuration for [`recombination_novelty`] (Wang, Veugelers & Stephan 2017 *Research Policy*;
/// Lin, Evans & Wu 2022 *PNAS*/*JOI*).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecombinationConfig {
    /// Preceding-year window $W$ used to construct the historical co-citation matrix $M^{(t)}$
    /// from years $[t - W, t - 1]$ (default: `Some(3)` per Wang et al. 2017). Set `None` to use
    /// all strictly prior years ($y < t$). Must be `> 0` when `Some`.
    pub cos_window: Option<i16>,
    /// When `true` (default), a pair $(i, j)$ counts as a first-time recombination at year $t$
    /// only if BOTH items $i$ and $j$ appeared in at least one paper strictly before year $t$,
    /// preventing newly founded journals from artificially inflating novelty.
    pub require_known_items: bool,
    /// Minimum number of strictly earlier distinct corpus years required before scoring a year
    /// (default: `1`, avoiding artificial 100% novelty in the initial corpus year). Papers in
    /// burn-in years receive `None` for novelty scores.
    pub min_prior_years: u16,
}

impl Default for RecombinationConfig {
    fn default() -> Self {
        Self {
            cos_window: Some(3),
            require_known_items: true,
            min_prior_years: 1,
        }
    }
}

impl RecombinationConfig {
    fn validate(&self) -> Result<()> {
        if let Some(w) = self.cos_window {
            if w <= 0 {
                return Err(ScisciError::InvalidInput(format!(
                    "recombination cos_window must be > 0 when specified, got {w}"
                )));
            }
        }
        Ok(())
    }
}

/// Paper-level first-time recombination novelty scores (Wang et al. 2017; Lin et al. 2022).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecombinationResult {
    /// Dense paper identifier (`citing_paper_id`).
    pub paper_id: u32,
    /// Wang et al. (2017) difficulty-weighted recombination novelty
    /// $\sum_{(i, j)\text{ new at }t} (1 - \cos_t(i, j))$ (`None` if `total_combination_count == 0`
    /// or year is inside the `min_prior_years` burn-in).
    pub wang_novelty: Option<f64>,
    /// Lin et al. (2022) share of first-time combinations
    /// `new_combination_count / total_combination_count` in `[0, 1]` (`None` if undefined).
    pub new_combination_share: Option<f64>,
    /// Mean cosine distance $1 - \cos_t(i, j)$ across new combinations (`None` if
    /// `new_combination_count == 0` or burn-in).
    pub mean_new_combination_distance: Option<f64>,
    /// Maximum cosine distance $1 - \cos_t(i, j)$ across new combinations (`None` if
    /// `new_combination_count == 0` or burn-in).
    pub max_new_combination_distance: Option<f64>,
    /// Number of first-time combinations introduced by this paper at year $t$.
    pub new_combination_count: u32,
    /// Total distinct cited item pairs $M_p = \binom{|S(p)|}{2}$.
    pub total_combination_count: u32,
}

struct RecombYearSlice {
    year: i16,
    paper_ids: Vec<u32>,
    paper_offsets: Vec<usize>,
    dedup_items: Vec<u32>,
    unique_items: Vec<u32>,
    /// Sparse upper-triangular pair counts `(packed(i, j), paper_count)` for $i < j$ in this year.
    pair_counts: Vec<(u64, u32)>,
}

fn build_recomb_year_slice(
    year: i16,
    mut edge_indices: Vec<usize>,
    citing_papers: &[u32],
    cited_items: &[u32],
) -> RecombYearSlice {
    edge_indices.sort_unstable_by_key(|&e| (citing_papers[e], cited_items[e]));

    let n_edges = edge_indices.len();
    let mut paper_ids: Vec<u32> = Vec::new();
    let mut paper_offsets: Vec<usize> = Vec::new();
    let mut dedup_items: Vec<u32> = Vec::with_capacity(n_edges);
    let mut item_set: FxHashSet<u32> = FxHashSet::default();
    let mut pair_map: FxHashMap<u64, u32> = FxHashMap::default();

    paper_offsets.push(0);
    let mut idx = 0;
    while idx < n_edges {
        let pid = citing_papers[edge_indices[idx]];
        paper_ids.push(pid);
        let p_start = dedup_items.len();
        let mut prev_item: Option<u32> = None;
        while idx < n_edges && citing_papers[edge_indices[idx]] == pid {
            let it = cited_items[edge_indices[idx]];
            if prev_item != Some(it) {
                dedup_items.push(it);
                item_set.insert(it);
                prev_item = Some(it);
            }
            idx += 1;
        }
        let p_end = dedup_items.len();
        paper_offsets.push(p_end);

        let slice = &dedup_items[p_start..p_end];
        for a in 0..slice.len() {
            let ia = slice[a];
            for &ib in slice.iter().skip(a + 1) {
                *pair_map.entry(pack_journal_pair(ia, ib)).or_insert(0) += 1;
            }
        }
    }

    let unique_items: Vec<u32> = item_set.into_iter().collect();
    let pair_counts: Vec<(u64, u32)> = pair_map.into_iter().collect();

    RecombYearSlice {
        year,
        paper_ids,
        paper_offsets,
        dedup_items,
        unique_items,
        pair_counts,
    }
}

/// Sparse sorted two-pointer inner product of two `(col_id, weight)` slices.
#[inline]
fn sparse_dot_sorted(a: &[(u32, u64)], b: &[(u32, u64)]) -> f64 {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut sum = 0.0_f64;
    while i < a.len() && j < b.len() {
        let (ka, va) = a[i];
        let (kb, vb) = b[j];
        if ka == kb {
            sum += (va as f64) * (vb as f64);
            i += 1;
            j += 1;
        } else if ka < kb {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

/// Compute Wang, Veugelers & Stephan (2017 *Research Policy*) difficulty-weighted recombination
/// novelty and Lin, Evans & Wu (2022 *PNAS*/*JOI*) new-combination share from citation edges.
///
/// Tracks the earliest corpus year every cited item and distinct unordered item pair $(i, j)$
/// appeared, then evaluates historical co-citation cosine distances $1 - \cos_{<t}(i, j)$
/// strictly on newly introduced pairs using sparse co-occurrence vectors in parallel via Rayon.
///
/// - When `focus_papers` is `None`, returns one [`RecombinationResult`] per unique paper sorted
///   by `paper_id` ascending.
/// - When `focus_papers` is `Some(focus)`, returns one [`RecombinationResult`] per element of
///   `focus` in the exact order of `focus`, while ALL corpus papers still build full prior
///   history and historical co-citation matrices $M^{(t)}$.
pub fn recombination_novelty(
    citing_papers: &[u32],
    citing_years: &[i16],
    cited_items: &[u32],
    focus_papers: Option<&[u32]>,
    config: &RecombinationConfig,
) -> Result<Vec<RecombinationResult>> {
    config.validate()?;
    let n_edges = citing_papers.len();
    if citing_years.len() != n_edges || cited_items.len() != n_edges {
        return Err(ScisciError::InvalidInput(
            "citing_papers, citing_years, and cited_items must have identical lengths".to_string(),
        ));
    }

    if n_edges == 0 {
        return Ok(match focus_papers {
            None => Vec::new(),
            Some(focus) => focus
                .iter()
                .map(|&paper_id| RecombinationResult {
                    paper_id,
                    wang_novelty: None,
                    new_combination_share: None,
                    mean_new_combination_distance: None,
                    max_new_combination_distance: None,
                    new_combination_count: 0,
                    total_combination_count: 0,
                })
                .collect(),
        });
    }

    let focus_set: Option<FxHashSet<u32>> =
        focus_papers.map(|fp| fp.iter().copied().collect::<FxHashSet<u32>>());

    // 1. Group edge indices by citing_year in ascending chronological order.
    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for (e, &cy) in citing_years.iter().enumerate() {
        by_year.entry(cy).or_default().push(e);
    }
    let mut year_buckets: Vec<(i16, Vec<usize>)> = by_year.into_iter().collect();
    year_buckets.sort_unstable_by_key(|&(y, _)| y);

    // 2. Build per-year deduplicated paper CSRs and sparse pair counts in parallel.
    let year_slices: Vec<RecombYearSlice> = if year_buckets.len() > 1 {
        year_buckets
            .into_par_iter()
            .map(|(yr, edges)| build_recomb_year_slice(yr, edges, citing_papers, cited_items))
            .collect()
    } else {
        year_buckets
            .into_iter()
            .map(|(yr, edges)| build_recomb_year_slice(yr, edges, citing_papers, cited_items))
            .collect()
    };

    // 3. Record earliest appearance year for every item and unordered pair across full corpus.
    let mut first_item_year: FxHashMap<u32, i16> = FxHashMap::default();
    let mut first_pair_year: FxHashMap<u64, i16> = FxHashMap::default();
    for slice in &year_slices {
        let yr = slice.year;
        for &it in &slice.unique_items {
            first_item_year.entry(it).or_insert(yr);
        }
        for &(pair_key, _) in &slice.pair_counts {
            first_pair_year.entry(pair_key).or_insert(yr);
        }
    }

    // 4. Identify target year indices containing at least one target paper.
    let target_year_indices: Vec<usize> = (0..year_slices.len())
        .filter(|&y_idx| {
            focus_set.as_ref().is_none_or(|fs| {
                year_slices[y_idx]
                    .paper_ids
                    .iter()
                    .any(|pid| fs.contains(pid))
            })
        })
        .collect();

    let score_year = |y_idx: usize| -> Vec<RecombinationResult> {
        let slice = &year_slices[y_idx];
        let t = slice.year;

        // Burn-in guard for initial corpus years.
        if y_idx < usize::from(config.min_prior_years) {
            return slice
                .paper_ids
                .iter()
                .enumerate()
                .filter(|(_, pid)| focus_set.as_ref().is_none_or(|fs| fs.contains(pid)))
                .map(|(p, &pid)| {
                    let k = slice.paper_offsets[p + 1] - slice.paper_offsets[p];
                    let total_pairs = (k as u64).saturating_mul((k as u64).saturating_sub(1)) / 2;
                    RecombinationResult {
                        paper_id: pid,
                        wang_novelty: None,
                        new_combination_share: None,
                        mean_new_combination_distance: None,
                        max_new_combination_distance: None,
                        new_combination_count: 0,
                        total_combination_count: u32::try_from(total_pairs).unwrap_or(u32::MAX),
                    }
                })
                .collect();
        }

        // Helper: is (ia, ib) a valid first-time combination at year t?
        let is_new_pair = |ia: u32, ib: u32, key: u64| -> bool {
            if first_pair_year.get(&key).copied() != Some(t) {
                return false;
            }
            if config.require_known_items {
                let fa = first_item_year.get(&ia).copied().unwrap_or(t);
                let fb = first_item_year.get(&ib).copied().unwrap_or(t);
                fa < t && fb < t
            } else {
                true
            }
        };

        // Discover unique new pairs & participating items across target papers in year t.
        let mut new_pairs: FxHashSet<u64> = FxHashSet::default();
        let mut needed_items: FxHashSet<u32> = FxHashSet::default();
        for (p, &pid) in slice.paper_ids.iter().enumerate() {
            if let Some(fs) = focus_set.as_ref() {
                if !fs.contains(&pid) {
                    continue;
                }
            }
            let items = &slice.dedup_items[slice.paper_offsets[p]..slice.paper_offsets[p + 1]];
            for a in 0..items.len() {
                let ia = items[a];
                for &ib in items.iter().skip(a + 1) {
                    let key = pack_journal_pair(ia, ib);
                    if is_new_pair(ia, ib, key) && new_pairs.insert(key) {
                        needed_items.insert(ia);
                        needed_items.insert(ib);
                    }
                }
            }
        }

        // Build sparse historical co-citation rows M^(t) ONLY for needed_items in [t-W, t-1].
        let mut pair_dist: FxHashMap<u64, f64> = FxHashMap::default();
        if !new_pairs.is_empty() {
            let mut row_maps: FxHashMap<u32, FxHashMap<u32, u64>> = FxHashMap::default();
            for prior_slice in &year_slices[..y_idx] {
                if let Some(w) = config.cos_window {
                    if i32::from(t) - i32::from(prior_slice.year) > i32::from(w) {
                        continue;
                    }
                }
                for &(p_key, cnt) in &prior_slice.pair_counts {
                    let (u, v) = unpack_pair(p_key);
                    let w_cnt = u64::from(cnt);
                    if needed_items.contains(&u) {
                        *row_maps.entry(u).or_default().entry(v).or_insert(0) += w_cnt;
                    }
                    if needed_items.contains(&v) {
                        *row_maps.entry(v).or_default().entry(u).or_insert(0) += w_cnt;
                    }
                }
            }

            // Materialize sorted sparse rows & L2 norms once per needed item.
            let mut rows: FxHashMap<u32, (Vec<(u32, u64)>, f64)> = FxHashMap::default();
            for (item, map) in row_maps {
                let mut entries: Vec<(u32, u64)> = map.into_iter().collect();
                entries.sort_unstable_by_key(|&(col, _)| col);
                let norm = entries
                    .iter()
                    .map(|&(_, w)| {
                        let wf = w as f64;
                        wf * wf
                    })
                    .sum::<f64>()
                    .sqrt();
                rows.insert(item, (entries, norm));
            }

            pair_dist.reserve(new_pairs.len());
            for key in new_pairs {
                let (ia, ib) = unpack_pair(key);
                let cos = match (rows.get(&ia), rows.get(&ib)) {
                    (Some((ra, na)), Some((rb, nb))) if *na > 0.0 && *nb > 0.0 => {
                        (sparse_dot_sorted(ra, rb) / (na * nb)).clamp(0.0, 1.0)
                    }
                    _ => 0.0,
                };
                pair_dist.insert(key, (1.0 - cos).clamp(0.0, 1.0));
            }
        }

        // Score every target paper in year t.
        let mut results = Vec::new();
        for (p, &pid) in slice.paper_ids.iter().enumerate() {
            if let Some(fs) = focus_set.as_ref() {
                if !fs.contains(&pid) {
                    continue;
                }
            }
            let items = &slice.dedup_items[slice.paper_offsets[p]..slice.paper_offsets[p + 1]];
            let k = items.len();
            let total_pairs = (k as u64).saturating_mul((k as u64).saturating_sub(1)) / 2;
            if total_pairs == 0 {
                results.push(RecombinationResult {
                    paper_id: pid,
                    wang_novelty: None,
                    new_combination_share: None,
                    mean_new_combination_distance: None,
                    max_new_combination_distance: None,
                    new_combination_count: 0,
                    total_combination_count: 0,
                });
                continue;
            }

            let mut new_cnt: u64 = 0;
            let mut sum_dist = 0.0_f64;
            let mut max_dist = 0.0_f64;
            for a in 0..k {
                let ia = items[a];
                for &ib in items.iter().skip(a + 1) {
                    let key = pack_journal_pair(ia, ib);
                    if let Some(&dist) = pair_dist.get(&key) {
                        new_cnt += 1;
                        sum_dist += dist;
                        if dist > max_dist {
                            max_dist = dist;
                        }
                    }
                }
            }

            let share = (new_cnt as f64) / (total_pairs as f64);
            let (mean_d, max_d) = if new_cnt > 0 {
                (Some(sum_dist / (new_cnt as f64)), Some(max_dist))
            } else {
                (None, None)
            };

            results.push(RecombinationResult {
                paper_id: pid,
                wang_novelty: Some(sum_dist),
                new_combination_share: Some(share),
                mean_new_combination_distance: mean_d,
                max_new_combination_distance: max_d,
                new_combination_count: u32::try_from(new_cnt).unwrap_or(u32::MAX),
                total_combination_count: u32::try_from(total_pairs).unwrap_or(u32::MAX),
            });
        }
        results
    };

    let year_results: Vec<Vec<RecombinationResult>> = if target_year_indices.len() > 1 {
        target_year_indices
            .into_par_iter()
            .map(score_year)
            .collect()
    } else {
        target_year_indices.into_iter().map(score_year).collect()
    };

    if let Some(focus) = focus_papers {
        let mut by_pid: FxHashMap<u32, RecombinationResult> = FxHashMap::default();
        for batch in year_results {
            for res in batch {
                by_pid.insert(res.paper_id, res);
            }
        }
        Ok(focus
            .iter()
            .map(|&pid| {
                by_pid.get(&pid).copied().unwrap_or(RecombinationResult {
                    paper_id: pid,
                    wang_novelty: None,
                    new_combination_share: None,
                    mean_new_combination_distance: None,
                    max_new_combination_distance: None,
                    new_combination_count: 0,
                    total_combination_count: 0,
                })
            })
            .collect())
    } else {
        let total: usize = year_results.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for mut batch in year_results {
            all.append(&mut batch);
        }
        all.sort_unstable_by_key(|r| r.paper_id);
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_observed_cooccurrence_diagonal_binom_fix() {
        // Paper 0 cites journal 1 three times and journal 2 twice -> total refs = 5 -> C(5,2) = 10 pairs:
        // (1,1): C(3,2) = 3 (NOT 3^2 = 9 as in pyscisci B@B.T bug!)
        // (2,2): C(2,2) = 1 (NOT 2^2 = 4!)
        // (1,2): 3 * 2 = 6
        // Total = 3 + 1 + 6 = 10 = C(5, 2).
        let offsets = [0_usize, 5];
        let journals = [1_u32, 1, 1, 2, 2];
        let (idx_map, counts) = build_observed_pairs(&offsets, &journals);

        assert_eq!(counts[idx_map[&pack_journal_pair(1, 1)] as usize], 3);
        assert_eq!(counts[idx_map[&pack_journal_pair(2, 2)] as usize], 1);
        assert_eq!(counts[idx_map[&pack_journal_pair(1, 2)] as usize], 6);
        assert_eq!(counts.iter().sum::<u64>(), 10);
    }

    #[test]
    fn test_weighted_linear_quantile_matches_expanded() {
        // Expanded sorted array: [1.0, 1.0, 2.0, 5.0, 10.0, 10.0, 10.0] (K = 7)
        let pairs = [(1.0, 2_u64), (2.0, 1), (5.0, 1), (10.0, 3)];
        let expanded = [1.0, 1.0, 2.0, 5.0, 10.0, 10.0, 10.0];
        let k = expanded.len() as u64;
        for &q in &[0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0] {
            let pos = q * ((k - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let expected = expanded[lo] + (pos - lo as f64) * (expanded[hi] - expanded[lo]);
            let actual = weighted_linear_quantile(&pairs, k, q);
            assert!(
                approx_eq(actual, expected, 1e-12),
                "q={q}: expected={expected} actual={actual}"
            );
        }
    }

    #[test]
    fn test_novelty_conventional_vs_atypical_and_determinism() {
        // Construct a single citing_year (2020) with 2 communities of journals:
        // Community A: journals {0, 1, 2}, Community B: journals {10, 11, 12}.
        // 30 conventional papers cite purely inside A or purely inside B across multiple cited_years.
        // 1 atypical paper (pid = 999) bridges A and B (cites 0, 1, 10, 11).
        let mut citing_papers = Vec::new();
        let mut citing_years = Vec::new();
        let mut cited_journals = Vec::new();
        let mut cited_years = Vec::new();

        for p in 0..15_u32 {
            for (k, &j) in [0_u32, 1, 2, 0].iter().enumerate() {
                citing_papers.push(p);
                citing_years.push(2020);
                cited_journals.push(j);
                cited_years.push(2015 + (k as i16 % 2));
            }
        }
        for p in 15..30_u32 {
            for (k, &j) in [10_u32, 11, 12, 10].iter().enumerate() {
                citing_papers.push(p);
                citing_years.push(2020);
                cited_journals.push(j);
                cited_years.push(2015 + (k as i16 % 2));
            }
        }
        // Atypical bridging paper
        for (k, &j) in [0_u32, 1, 10, 11].iter().enumerate() {
            citing_papers.push(999);
            citing_years.push(2020);
            cited_journals.push(j);
            cited_years.push(2015 + (k as i16 % 2));
        }

        let cfg = NoveltyConfig {
            n_samples: 40,
            seed: 12345,
            ddof: 0,
        };
        let res1 = novelty_conventionality(
            &citing_papers,
            &citing_years,
            &cited_journals,
            &cited_years,
            None,
            &cfg,
        )
        .unwrap();
        let res2 = novelty_conventionality(
            &citing_papers,
            &citing_years,
            &cited_journals,
            &cited_years,
            None,
            &cfg,
        )
        .unwrap();
        // Bit-for-bit determinism across repeated runs
        assert_eq!(res1, res2);
        assert_eq!(res1.len(), 31);

        let conv = res1.iter().find(|r| r.paper_id == 0).unwrap();
        let atyp = res1.iter().find(|r| r.paper_id == 999).unwrap();

        assert!(conv.atyp_median_z.unwrap() > 0.0);
        // Bridging paper has strongly negative 10th percentile z-score (rare cross-community pairs)
        assert!(atyp.atyp_10pct_z.unwrap() < conv.atyp_10pct_z.unwrap());
        assert!(atyp.atyp_10pct_z.unwrap() < 0.0);

        // ddof = 1 scales std by sqrt(S / (S - 1)), so z-scores scale by sqrt((S - 1) / S)
        let cfg_ddof1 = NoveltyConfig { ddof: 1, ..cfg };
        let res_ddof1 = novelty_conventionality(
            &citing_papers,
            &citing_years,
            &cited_journals,
            &cited_years,
            Some(&[0, 999, 7777]),
            &cfg_ddof1,
        )
        .unwrap();
        assert_eq!(res_ddof1.len(), 3);
        let scale = (39.0_f64 / 40.0_f64).sqrt();
        assert!(approx_eq(
            res_ddof1[0].atyp_median_z.unwrap(),
            conv.atyp_median_z.unwrap() * scale,
            1e-12
        ));
        // Unseen focus paper 7777 returns None scores and 0 pairs
        assert_eq!(res_ddof1[2].paper_id, 7777);
        assert_eq!(res_ddof1[2].atyp_10pct_z, None);
        assert_eq!(res_ddof1[2].atyp_median_z, None);
        assert_eq!(res_ddof1[2].atyp_pairs, 0);
    }

    #[test]
    fn test_novelty_zero_sigma_guard_and_singleton_edges() {
        // Every paper cites ONLY journal 5 in cited_year 2018 -> every permutation is identical
        // -> sigma_{5,5} == 0 -> must NEVER produce NaN or Inf; returns None and 0 pairs!
        let citing_papers = [1_u32, 1, 2, 2, 3];
        let citing_years = [2020_i16, 2020, 2020, 2020, 2020];
        let cited_journals = [5_u32, 5, 5, 5, 5];
        let cited_years = [2018_i16, 2018, 2018, 2018, 2018];

        let cfg = NoveltyConfig::default();
        let res = novelty_conventionality(
            &citing_papers,
            &citing_years,
            &cited_journals,
            &cited_years,
            None,
            &cfg,
        )
        .unwrap();
        assert_eq!(res.len(), 3);
        for r in &res {
            assert_eq!(r.atyp_10pct_z, None);
            assert_eq!(r.atyp_median_z, None);
            assert_eq!(r.atyp_pairs, 0);
        }

        // Empty input
        let empty = novelty_conventionality(&[], &[], &[], &[], None, &cfg).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn test_novelty_multi_year_independence_and_parallel_welford_parity() {
        // Year 2019 and year 2020 combined must produce identical scores to running each year solo.
        let mut cp = Vec::new();
        let mut cy = Vec::new();
        let mut cj = Vec::new();
        let mut cdy = Vec::new();

        for (year_idx, &year) in [2019_i16, 2020_i16].iter().enumerate() {
            let base_pid = (year_idx as u32) * 100;
            for p in 0..12_u32 {
                let journals = if p < 6 { [1_u32, 2, 3] } else { [4_u32, 5, 6] };
                for (k, &j) in journals.iter().enumerate() {
                    cp.push(base_pid + p);
                    cy.push(year);
                    cj.push(j);
                    cdy.push(year - 2 - (k as i16 % 2));
                }
            }
            // Bridging paper in each year
            for (k, &j) in [1_u32, 4, 2, 5].iter().enumerate() {
                cp.push(base_pid + 50);
                cy.push(year);
                cj.push(j);
                cdy.push(year - 2 - (k as i16 % 2));
            }
        }

        let cfg = NoveltyConfig {
            n_samples: 20,
            seed: 99,
            ddof: 0,
        };
        let combined = novelty_conventionality(&cp, &cy, &cj, &cdy, None, &cfg).unwrap();

        // Run year 2019 alone
        let mask_2019: Vec<usize> = cy
            .iter()
            .enumerate()
            .filter(|&(_, &y)| y == 2019)
            .map(|(i, _)| i)
            .collect();
        let cp19: Vec<u32> = mask_2019.iter().map(|&i| cp[i]).collect();
        let cy19: Vec<i16> = mask_2019.iter().map(|&i| cy[i]).collect();
        let cj19: Vec<u32> = mask_2019.iter().map(|&i| cj[i]).collect();
        let cdy19: Vec<i16> = mask_2019.iter().map(|&i| cdy[i]).collect();
        let solo_2019 = novelty_conventionality(&cp19, &cy19, &cj19, &cdy19, None, &cfg).unwrap();

        for r in &solo_2019 {
            let c = combined.iter().find(|x| x.paper_id == r.paper_id).unwrap();
            assert_eq!(c, r);
        }

        // Verify Chan parallel Welford merge matches sequential Welford to machine precision
        let (n1, mut m1, mut v1) = (3_u64, vec![2.0, 5.0], vec![2.0, 8.0]);
        let (n2, m2, v2) = (2_u64, vec![6.0, 1.0], vec![0.5, 4.5]);
        let merged_n = merge_welford(n1, &mut m1, &mut v1, n2, &m2, &v2);
        assert_eq!(merged_n, 5);
        assert!(approx_eq(m1[0], (3.0 * 2.0 + 2.0 * 6.0) / 5.0, 1e-12));
        // Validation errors
        assert!(novelty_conventionality(
            &cp,
            &cy,
            &cj,
            &cdy,
            None,
            &NoveltyConfig { ddof: 2, ..cfg }
        )
        .is_err());
        assert!(
            novelty_conventionality(&[1, 2], &[2020], &[1, 2], &[2019, 2019], None, &cfg).is_err()
        );
    }

    #[test]
    fn test_analytical_commonness_exact_ratios_both_baselines() {
        // Year 2020 with 5 papers:
        // p0: {1, 2} (with duplicate item 1 to verify deduplication when include_self_pairs=false)
        // p1: {1, 2}
        // p2: {1, 3}
        // p3: {4, 5}
        // p4: {1, 4} (rare bridge between 1 and 4)
        // p5: {9}    (singleton -> 0 valid pairs -> None)
        let citing_papers = [0_u32, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5];
        let citing_years = [2020_i16; 12];
        let cited_items = [1_u32, 2, 1, 1, 2, 1, 3, 4, 5, 1, 4, 9];

        // 1. PaperMarginal baseline:
        // N_t = 6 papers (p0..p5)
        // N_1 = 4, N_2 = 2, N_3 = 1, N_4 = 2, N_5 = 1, N_9 = 1
        // N_12 = 2 -> C_12 = 2 * 6 / (4 * 2) = 1.5
        // N_13 = 1 -> C_13 = 1 * 6 / (4 * 1) = 1.5
        // N_45 = 1 -> C_45 = 1 * 6 / (2 * 1) = 3.0
        // N_14 = 1 -> C_14 = 1 * 6 / (4 * 2) = 0.75 (novel bridge! -ln(0.75) > 0)
        let cfg_pm = CommonnessConfig {
            baseline: CommonnessBaseline::PaperMarginal,
            include_self_pairs: false,
        };
        let res_pm =
            analytical_commonness(&citing_papers, &citing_years, &cited_items, None, &cfg_pm)
                .unwrap();
        assert_eq!(res_pm.len(), 6);
        assert!(approx_eq(res_pm[0].commonness_median.unwrap(), 1.5, 1e-12));
        assert!(approx_eq(res_pm[0].commonness_p10.unwrap(), 1.5, 1e-12));
        assert!(approx_eq(res_pm[0].commonness_min.unwrap(), 1.5, 1e-12));
        assert!(approx_eq(
            res_pm[0].novelty_p10.unwrap(),
            -(1.5_f64.ln()),
            1e-12
        ));
        assert_eq!(res_pm[0].valid_pairs, 1);
        assert!(approx_eq(res_pm[3].commonness_min.unwrap(), 3.0, 1e-12));
        assert!(approx_eq(res_pm[4].commonness_min.unwrap(), 0.75, 1e-12));
        assert!(res_pm[4].novelty_p10.unwrap() > 0.0);
        assert_eq!(res_pm[5].commonness_p10, None);
        assert_eq!(res_pm[5].valid_pairs, 0);

        // 2. Endpoint baseline (include_self_pairs = false):
        // Distinct pairs across papers: (1,2):2, (1,3):1, (4,5):1, (1,4):1 -> N_t = 5 pairs.
        // Degrees: d_1 = 4, d_2 = 2, d_3 = 1, d_4 = 2, d_5 = 1 (sum = 10 = 2 * N_t).
        // C_12 = 2 * 5 * 2 / (4 * 2) = 2.5
        // C_14 = 2 * 5 * 1 / (4 * 2) = 1.25
        // C_45 = 2 * 5 * 1 / (2 * 1) = 5.0
        let res_ep = analytical_commonness(
            &citing_papers,
            &citing_years,
            &cited_items,
            None,
            &CommonnessConfig::default(),
        )
        .unwrap();
        assert!(approx_eq(res_ep[0].commonness_median.unwrap(), 2.5, 1e-12));
        assert!(approx_eq(res_ep[3].commonness_median.unwrap(), 5.0, 1e-12));
        assert!(approx_eq(res_ep[4].commonness_median.unwrap(), 1.25, 1e-12));

        // 3. Endpoint baseline with include_self_pairs = true on p0 = [1, 1, 2] alone:
        // N_11 = C(2,2) = 1, N_12 = 2*1 = 2, N_t = 3; d_1 = 4, d_2 = 2.
        // C_11 = 4 * 3 * 1 / 16 = 0.75 (mult 1), C_12 = 2 * 3 * 2 / 8 = 1.5 (mult 2).
        // Sorted values: [0.75, 1.5, 1.5] -> min=0.75, median=1.5, p10=0.75 + 0.2*(1.5-0.75)=0.9
        let cfg_self = CommonnessConfig {
            baseline: CommonnessBaseline::Endpoint,
            include_self_pairs: true,
        };
        let res_self =
            analytical_commonness(&[0, 0, 0], &[2020, 2020, 2020], &[1, 1, 2], None, &cfg_self)
                .unwrap();
        assert_eq!(res_self[0].valid_pairs, 3);
        assert!(approx_eq(res_self[0].commonness_min.unwrap(), 0.75, 1e-12));
        assert!(approx_eq(
            res_self[0].commonness_median.unwrap(),
            1.5,
            1e-12
        ));
        assert!(approx_eq(res_self[0].commonness_p10.unwrap(), 0.9, 1e-12));

        // Invalid config: PaperMarginal + include_self_pairs=true
        assert!(analytical_commonness(
            &citing_papers,
            &citing_years,
            &cited_items,
            None,
            &CommonnessConfig {
                baseline: CommonnessBaseline::PaperMarginal,
                include_self_pairs: true,
            }
        )
        .is_err());
    }

    #[test]
    fn test_recombination_novelty_wang_2017_and_lin_2022_analytical() {
        // Year 2019 (burn-in year):
        // p0: {1, 3}
        // p1: {1, 4}
        // p2: {2, 3}
        // p3: {5, 6}
        // Historical M^(2020) rows (zero diagonal):
        //   row 1 = {3: 1, 4: 1}  (||row 1|| = sqrt(2))
        //   row 2 = {3: 1}        (||row 2|| = 1)
        //   row 5 = {6: 1}        (||row 5|| = 1)
        //
        // Year 2020:
        // p10: {1, 2, 3} -> pairs:
        //      (1, 3): seen in 2019 (NOT new)
        //      (2, 3): seen in 2019 (NOT new)
        //      (1, 2): NEW! Both 1 and 2 known in 2019.
        //              cos(row 1, row 2) = 1 / (sqrt(2) * 1) = 1/sqrt(2)
        //              dist = 1 - 1/sqrt(2)
        //      -> new_combination_count = 1, total = 3, share = 1/3, wang = 1 - 1/sqrt(2)
        // p11: {1, 5} -> pair (1, 5) NEW! row 1={3:1,4:1}, row 5={6:1} -> dot = 0 -> dist = 1.0
        //      -> new_combination_count = 1, total = 1, share = 1.0, wang = 1.0
        // p12: {1, 3} -> repeat pair -> new_combination_count = 0, total = 1, share = 0.0, wang = 0.0
        // p13: {1, 99} -> item 99 is brand-new in 2020:
        //      require_known_items = true  -> 0 new combos, share = 0.0, wang = 0.0
        //      require_known_items = false -> 1 new combo with cos = 0.0 -> wang = 1.0, share = 1.0
        let cp = [
            0_u32, 0, 1, 1, 2, 2, 3, 3, // 2019
            10, 10, 10, 11, 11, 12, 12, 13, 13, // 2020
        ];
        let cy = [
            2019_i16, 2019, 2019, 2019, 2019, 2019, 2019, 2019, // 2019
            2020, 2020, 2020, 2020, 2020, 2020, 2020, 2020, 2020, // 2020
        ];
        let ci = [
            1_u32, 3, 1, 4, 2, 3, 5, 6, // 2019
            1, 2, 3, 1, 5, 1, 3, 1, 99, // 2020
        ];

        let res =
            recombination_novelty(&cp, &cy, &ci, None, &RecombinationConfig::default()).unwrap();

        // Burn-in year 2019 papers get None for novelty scores
        let r0 = res.iter().find(|r| r.paper_id == 0).unwrap();
        assert_eq!(r0.wang_novelty, None);
        assert_eq!(r0.new_combination_share, None);
        assert_eq!(r0.total_combination_count, 1);

        // p10: (1, 2) new with dist = 1 - 1/sqrt(2)
        let r10 = res.iter().find(|r| r.paper_id == 10).unwrap();
        let expected_d12 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(r10.new_combination_count, 1);
        assert_eq!(r10.total_combination_count, 3);
        assert!(approx_eq(
            r10.new_combination_share.unwrap(),
            1.0 / 3.0,
            1e-12
        ));
        assert!(approx_eq(r10.wang_novelty.unwrap(), expected_d12, 1e-12));
        assert!(approx_eq(
            r10.mean_new_combination_distance.unwrap(),
            expected_d12,
            1e-12
        ));
        assert!(approx_eq(
            r10.max_new_combination_distance.unwrap(),
            expected_d12,
            1e-12
        ));

        // p11: disjoint co-citation profiles -> dist = 1.0
        let r11 = res.iter().find(|r| r.paper_id == 11).unwrap();
        assert_eq!(r11.new_combination_count, 1);
        assert!(approx_eq(r11.wang_novelty.unwrap(), 1.0, 1e-12));
        assert!(approx_eq(r11.new_combination_share.unwrap(), 1.0, 1e-12));

        // p12: zero new combinations -> wang = 0.0, share = 0.0, mean/max = None
        let r12 = res.iter().find(|r| r.paper_id == 12).unwrap();
        assert_eq!(r12.new_combination_count, 0);
        assert!(approx_eq(r12.wang_novelty.unwrap(), 0.0, 1e-12));
        assert!(approx_eq(r12.new_combination_share.unwrap(), 0.0, 1e-12));
        assert_eq!(r12.mean_new_combination_distance, None);
        assert_eq!(r12.max_new_combination_distance, None);

        // p13: brand-new journal 99 blocked by require_known_items = true
        let r13 = res.iter().find(|r| r.paper_id == 13).unwrap();
        assert_eq!(r13.new_combination_count, 0);
        assert!(approx_eq(r13.wang_novelty.unwrap(), 0.0, 1e-12));

        // With require_known_items = false, p13 scores wang = 1.0, share = 1.0
        let res_unknown = recombination_novelty(
            &cp,
            &cy,
            &ci,
            Some(&[13, 10]),
            &RecombinationConfig {
                require_known_items: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res_unknown.len(), 2);
        assert_eq!(res_unknown[0].paper_id, 13);
        assert_eq!(res_unknown[0].new_combination_count, 1);
        assert!(approx_eq(res_unknown[0].wang_novelty.unwrap(), 1.0, 1e-12));
        assert!(approx_eq(
            res_unknown[0].new_combination_share.unwrap(),
            1.0,
            1e-12
        ));
        assert!(approx_eq(
            res_unknown[1].wang_novelty.unwrap(),
            expected_d12,
            1e-12
        ));

        // Verify cos_window excludes older years outside [t - W, t - 1]
        // Add a 2025 paper citing {1, 2}: under cos_window = Some(3), 2019 is outside [2022, 2024],
        // and pair (1, 2) was already seen in 2020 -> NOT new!
        // Instead test pair (2, 4) in 2025: never seen before; 2019 is outside [2022, 2024] so
        // M^(2025) has zero rows for 2 & 4 -> dist = 1.0, whereas cos_window = None sees 2019!
        let mut cp2 = cp.to_vec();
        let mut cy2 = cy.to_vec();
        let mut ci2 = ci.to_vec();
        cp2.extend_from_slice(&[20, 20]);
        cy2.extend_from_slice(&[2025, 2025]);
        ci2.extend_from_slice(&[2, 4]);
        let res_win3 = recombination_novelty(
            &cp2,
            &cy2,
            &ci2,
            Some(&[20]),
            &RecombinationConfig {
                cos_window: Some(3),
                ..Default::default()
            },
        )
        .unwrap();
        // Neither 2 nor 4 appeared in [2022..=2024] -> cos = 0.0 -> dist = 1.0
        assert!(approx_eq(res_win3[0].wang_novelty.unwrap(), 1.0, 1e-12));

        let res_all = recombination_novelty(
            &cp2,
            &cy2,
            &ci2,
            Some(&[20]),
            &RecombinationConfig {
                cos_window: None,
                ..Default::default()
            },
        )
        .unwrap();
        // With full history (2019 + 2020):
        // row 2 = {3: 2, 1: 1} (from p2={2,3} in 2019 and p10={1,2,3} in 2020) -> norm = sqrt(5)
        // row 4 = {1: 1} (from p1={1,4} in 2019) -> norm = 1
        // dot(row 2, row 4) = 1 -> cos = 1/sqrt(5) -> dist = 1 - 1/sqrt(5)
        assert!(approx_eq(
            res_all[0].wang_novelty.unwrap(),
            1.0 - 1.0 / 5.0_f64.sqrt(),
            1e-12
        ));

        // Two papers in the same year introducing the exact same new pair (1, 5) both receive
        // identical scores (order-independent strict-prior-year semantics)
        let mut cp3 = cp.to_vec();
        let mut cy3 = cy.to_vec();
        let mut ci3 = ci.to_vec();
        cp3.extend_from_slice(&[14, 14]);
        cy3.extend_from_slice(&[2020, 2020]);
        ci3.extend_from_slice(&[1, 5]);
        let res_tie = recombination_novelty(
            &cp3,
            &cy3,
            &ci3,
            Some(&[11, 14, 9999]),
            &RecombinationConfig::default(),
        )
        .unwrap();
        assert_eq!(res_tie.len(), 3);
        assert!(approx_eq(res_tie[0].wang_novelty.unwrap(), 1.0, 1e-12));
        assert!(approx_eq(res_tie[1].wang_novelty.unwrap(), 1.0, 1e-12));
        assert_eq!(res_tie[2].wang_novelty, None);

        // Multi-year analytical_commonness focus_papers ordering + empty input guard
        let ac_multi = analytical_commonness(
            &cp,
            &cy,
            &ci,
            Some(&[10, 0, 9999]),
            &CommonnessConfig::default(),
        )
        .unwrap();
        assert_eq!(ac_multi.len(), 3);
        assert_eq!(ac_multi[0].paper_id, 10);
        assert_eq!(ac_multi[0].valid_pairs, 3);
        assert_eq!(ac_multi[1].paper_id, 0);
        assert_eq!(ac_multi[1].valid_pairs, 1);
        assert_eq!(ac_multi[2].paper_id, 9999);
        assert_eq!(ac_multi[2].commonness_p10, None);
        assert!(
            analytical_commonness(&[], &[], &[], None, &CommonnessConfig::default())
                .unwrap()
                .is_empty()
        );
        assert!(
            recombination_novelty(&[], &[], &[], None, &RecombinationConfig::default())
                .unwrap()
                .is_empty()
        );
        assert!(recombination_novelty(
            &cp,
            &cy,
            &ci,
            None,
            &RecombinationConfig {
                cos_window: Some(0),
                ..Default::default()
            }
        )
        .is_err());
    }
}
