//! Novelty and conventionality metrics (Uzzi, Mukherjee, Stringer & Jones 2013, *Science*).
//!
//! Key algorithmic improvements over naive dense implementations:
//! - **Sparse upper-triangular co-occurrence map** keyed by `(min(i, j) << 32) | max(i, j)` only
//!   for observed journal pairs ($O_{ij} > 0$), cutting memory from $O(J^2)$ to $O(\text{nnz}(O_y))$.
//! - **Exact diagonal multiplicity formula** $O_{ii} = \sum_p \binom{m_{p,i}}{2}$ matching
//!   $\binom{r_p}{2}$ reference combinations per paper.
//! - **Stratified random permutation** of `cited_journal` within each `cited_year` stratum using
//!   an inline deterministic SplitMix64 + Xoshiro256++ PRNG (zero external RNG dependencies).
//! - **Online Welford mean/variance** with strict $\sigma_{ij} = 0$ guards so `NaN`/`±inf` never
//!   corrupt paper quantiles, and **weighted linear-interpolation quantiles** avoiding expanding
//!   $\binom{r_p}{2}$ reference pairs in memory.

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
}
