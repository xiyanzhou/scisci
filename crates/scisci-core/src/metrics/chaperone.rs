//! Venue-level chaperone effect null-model index (Sekara, Deville, Ahnert, Barabási,
//! Sinatra & Lehmann 2018 *PNAS* 115(50):12603–12607).
//!
//! Computes the observed senior-author transition counts (`new`, `chaperoned`, `established`),
//! observed chaperone ratio $c(v) = N_{\text{chaperoned}}(v) / N_{\text{new}}(v)$, and
//! null-normalized venue chaperone index $C(v) = c(v) / c_{\text{rand}}(v)$ against a
//! deterministic seeded author-position permutation null model using an inline
//! SplitMix64 + Xoshiro256++ PRNG (zero external RNG dependencies) parallelized across venues
//! via Rayon.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::graph::MISSING_YEAR;
use crate::metrics::validate_offsets;
use crate::{Result, ScisciError};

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
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Derives an independent deterministic PRNG stream for `(base_seed, venue_id)`.
    #[inline]
    fn from_venue(base_seed: u64, venue_id: u32) -> Self {
        let mixed = base_seed
            ^ u64::from(venue_id).wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ 0x94d0_49bb_1331_11eb;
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
}

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Author-position slot identifying the senior (PI) author on each paper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeniorRole {
    /// Last author in each paper's author-position-ordered slice (default, Sekara et al. 2018).
    #[default]
    Last,
    /// First author in each paper's author-position-ordered slice.
    First,
}

/// Configuration for [`chaperone_venue_index`] (Sekara et al. 2018 *PNAS*).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChaperoneConfig {
    /// Number of author-position permutation null shuffles per venue (default: `100`).
    pub n_shuffles: u32,
    /// Deterministic base PRNG seed (default: `42`). Independent venue streams are derived
    /// from `(seed, venue_id)` so output is thread-count invariant.
    pub seed: u64,
    /// Senior (PI) slot within each paper's author list (default: [`SeniorRole::Last`]).
    pub senior_role: SeniorRole,
    /// Whether solo-author papers ($n = 1$) count as senior-author publications
    /// (default: `true`). When `false`, solo papers still record venue appearance ($y_{\text{any}}$)
    /// but are excluded from senior-author counts and $y_{\text{sen}}$.
    pub include_solo: bool,
    /// Strictly-prior-year career transition rule ($y_q < y_p$, default: `true`).
    /// When `false`, earlier papers in the same publication year (ordered by input paper index)
    /// also count as prior venue experience.
    pub strict_prior_year: bool,
    /// Optional inclusive evaluation start year (burn-in cutoff): full venue history is used
    /// to determine author status, while only papers with $y_p \ge \text{eval\_start\_year}$
    /// are tallied into $N_{\text{new}}, N_{\text{chaperoned}}, N_{\text{established}}, c(v), C(v)$.
    pub eval_start_year: Option<i16>,
}

impl Default for ChaperoneConfig {
    fn default() -> Self {
        Self {
            n_shuffles: 100,
            seed: 42,
            senior_role: SeniorRole::Last,
            include_solo: true,
            strict_prior_year: true,
            eval_start_year: None,
        }
    }
}

/// Flat columnar output of [`chaperone_venue_index`] (Sekara et al. 2018 *PNAS*).
///
/// Rows are deterministically ordered by ascending `venue_id`. Undefined ratios
/// (e.g., $N_{\text{new}}(v) = 0$ or $c_{\text{rand}}(v) = 0$) are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChaperoneVenueResult {
    /// Dense venue (`source_id`) identifiers in ascending order.
    pub venue_ids: Vec<u32>,
    /// Observed count of `new` senior-author publications $N_{\text{new}}(v)$.
    pub n_new: Vec<u32>,
    /// Observed count of `chaperoned` senior-author publications $N_{\text{chaperoned}}(v)$.
    pub n_chaperoned: Vec<u32>,
    /// Observed count of `established` senior-author publications $N_{\text{established}}(v)$.
    pub n_established: Vec<u32>,
    /// Observed chaperone ratio $c(v) = N_{\text{chaperoned}}(v) / N_{\text{new}}(v)$,
    /// or `f64::NAN` if $N_{\text{new}}(v) = 0$.
    pub observed_ratio: Vec<f64>,
    /// Mean null chaperone ratio $c_{\text{rand}}(v)$ across valid author-position shuffles,
    /// or `f64::NAN` if no shuffle yielded $N_{\text{new}}^{\text{rand}}(v) > 0$.
    pub null_mean_ratio: Vec<f64>,
    /// Population standard deviation of $c_{\text{rand}}(v)$ across valid shuffles,
    /// or `f64::NAN` if `valid_shuffles == 0`.
    pub null_std_ratio: Vec<f64>,
    /// Normalized venue chaperone index $C(v) = c(v) / c_{\text{rand}}(v)$,
    /// or `f64::NAN` if $c(v)$ is undefined or $c_{\text{rand}}(v) \le 0$.
    pub chaperone_index: Vec<f64>,
    /// Share of chaperoned transitions among first-time senior publications:
    /// $N_{\text{chaperoned}}(v) / (N_{\text{chaperoned}}(v) + N_{\text{new}}(v))$, or `f64::NAN`.
    pub chaperoned_share: Vec<f64>,
    /// Number of null shuffles yielding $N_{\text{new}}^{\text{rand}}(v) > 0$.
    pub valid_shuffles: Vec<u32>,
}

// ============================================================================
// Venue Evaluation Kernel
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct CompactPaper {
    year: i16,
    author_start: u32,
    author_len: u32,
    obs_senior: u32,
    counts_as_senior: bool,
    in_eval: bool,
}

#[derive(Debug, Clone, Copy)]
struct VenueEvalRow {
    venue_id: u32,
    n_new: u32,
    n_chaperoned: u32,
    n_established: u32,
    observed_ratio: f64,
    null_mean_ratio: f64,
    null_std_ratio: f64,
    chaperone_index: f64,
    chaperoned_share: f64,
    valid_shuffles: u32,
}

fn evaluate_venue(
    venue_id: u32,
    paper_indices: &[usize],
    paper_years: &[i16],
    paper_author_offsets: &[u64],
    paper_authors: &[u32],
    config: &ChaperoneConfig,
) -> VenueEvalRow {
    // Remap authors appearing in this venue to dense local IDs `0..num_local_authors`
    // and pack compact per-paper records (sorted by `(year, paper_idx)` for deterministic
    // same-year ordering when `strict_prior_year == false`).
    let mut ordered: Vec<(i16, usize)> = Vec::with_capacity(paper_indices.len());
    for &p in paper_indices {
        let y = paper_years[p];
        if y == MISSING_YEAR {
            continue;
        }
        let start = paper_author_offsets[p] as usize;
        let end = paper_author_offsets[p + 1] as usize;
        if start < end {
            ordered.push((y, p));
        }
    }
    ordered.sort_unstable();

    let mut local_author_map: FxHashMap<u32, u32> = FxHashMap::default();
    let mut flat_authors: Vec<u32> = Vec::new();
    let mut papers: Vec<CompactPaper> = Vec::with_capacity(ordered.len());
    let mut dedup_buf: Vec<u32> = Vec::new();

    for (year, p) in ordered {
        let start = paper_author_offsets[p] as usize;
        let end = paper_author_offsets[p + 1] as usize;
        let raw = &paper_authors[start..end];

        let raw_senior = match config.senior_role {
            SeniorRole::Last => raw[raw.len() - 1],
            SeniorRole::First => raw[0],
        };

        // Deduplicate authors within paper `p` while preserving exact membership.
        dedup_buf.clear();
        if raw.len() <= 16 {
            for &a in raw {
                if !dedup_buf.contains(&a) {
                    dedup_buf.push(a);
                }
            }
        } else {
            dedup_buf.extend_from_slice(raw);
            dedup_buf.sort_unstable();
            dedup_buf.dedup();
        }

        let author_start = flat_authors.len() as u32;
        let mut obs_senior = 0u32;
        for &a in &dedup_buf {
            let next_id = local_author_map.len() as u32;
            let local_id = *local_author_map.entry(a).or_insert(next_id);
            flat_authors.push(local_id);
            if a == raw_senior {
                obs_senior = local_id;
            }
        }
        let author_len = dedup_buf.len() as u32;
        let counts_as_senior = config.include_solo || author_len > 1;
        let in_eval = config.eval_start_year.is_none_or(|min_y| year >= min_y);

        papers.push(CompactPaper {
            year,
            author_start,
            author_len,
            obs_senior,
            counts_as_senior,
            in_eval,
        });
    }

    let num_local_authors = local_author_map.len();
    if papers.is_empty() || num_local_authors == 0 {
        return VenueEvalRow {
            venue_id,
            n_new: 0,
            n_chaperoned: 0,
            n_established: 0,
            observed_ratio: f64::NAN,
            null_mean_ratio: f64::NAN,
            null_std_ratio: f64::NAN,
            chaperone_index: f64::NAN,
            chaperoned_share: f64::NAN,
            valid_shuffles: 0,
        };
    }

    let mut rng = Xoshiro256PlusPlus::from_venue(config.seed, venue_id);
    let mut n_new = 0u32;
    let mut n_chaperoned = 0u32;
    let mut n_established = 0u32;

    let mut valid_shuffles = 0u32;
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;

    if config.strict_prior_year {
        // Precompute y_any(a, v) ONCE: invariant across all author-position shuffles!
        let mut y_any = vec![i32::MAX; num_local_authors];
        for paper in &papers {
            let yr = i32::from(paper.year);
            let s = paper.author_start as usize;
            let e = s + paper.author_len as usize;
            for &a in &flat_authors[s..e] {
                let slot = &mut y_any[a as usize];
                if yr < *slot {
                    *slot = yr;
                }
            }
        }

        // Observed pass.
        let mut y_sen = vec![i32::MAX; num_local_authors];
        for paper in &papers {
            if paper.counts_as_senior {
                let yr = i32::from(paper.year);
                let slot = &mut y_sen[paper.obs_senior as usize];
                if yr < *slot {
                    *slot = yr;
                }
            }
        }
        for paper in &papers {
            if !paper.counts_as_senior || !paper.in_eval {
                continue;
            }
            let yr = i32::from(paper.year);
            let a = paper.obs_senior as usize;
            if y_sen[a] < yr {
                n_established += 1;
            } else if y_any[a] < yr {
                n_chaperoned += 1;
            } else {
                n_new += 1;
            }
        }

        // Null permutation shuffles: in a uniform random permutation of paper authors,
        // the senior slot receives a uniformly random member of that paper's author set.
        if config.n_shuffles > 0 {
            let mut picked_sen = vec![0u32; papers.len()];
            for _ in 0..config.n_shuffles {
                y_sen.fill(i32::MAX);
                for (idx, paper) in papers.iter().enumerate() {
                    if !paper.counts_as_senior {
                        continue;
                    }
                    let s = paper.author_start as usize;
                    let len = paper.author_len as usize;
                    let sen = if len == 1 {
                        flat_authors[s]
                    } else {
                        flat_authors[s + rng.gen_range_usize(len)]
                    };
                    picked_sen[idx] = sen;
                    let yr = i32::from(paper.year);
                    let slot = &mut y_sen[sen as usize];
                    if yr < *slot {
                        *slot = yr;
                    }
                }

                let mut shuf_new = 0u32;
                let mut shuf_chap = 0u32;
                for (idx, paper) in papers.iter().enumerate() {
                    if !paper.counts_as_senior || !paper.in_eval {
                        continue;
                    }
                    let yr = i32::from(paper.year);
                    let a = picked_sen[idx] as usize;
                    if y_sen[a] < yr {
                        // established
                    } else if y_any[a] < yr {
                        shuf_chap += 1;
                    } else {
                        shuf_new += 1;
                    }
                }

                if shuf_new > 0 {
                    let ratio = (shuf_chap as f64) / (shuf_new as f64);
                    valid_shuffles += 1;
                    let delta = ratio - mean;
                    mean += delta / (valid_shuffles as f64);
                    m2 += delta * (ratio - mean);
                }
            }
        }
    } else {
        // Non-strict chronological mode: papers ordered by `(year, paper_idx)`.
        let mut seen_any = vec![0u32; num_local_authors];
        let mut seen_sen = vec![0u32; num_local_authors];

        // Observed pass (gen = 1).
        let obs_gen = 1u32;
        for paper in &papers {
            if paper.counts_as_senior {
                let a = paper.obs_senior as usize;
                if paper.in_eval {
                    if seen_sen[a] == obs_gen {
                        n_established += 1;
                    } else if seen_any[a] == obs_gen {
                        n_chaperoned += 1;
                    } else {
                        n_new += 1;
                    }
                }
                seen_sen[a] = obs_gen;
            }
            let s = paper.author_start as usize;
            let e = s + paper.author_len as usize;
            for &a in &flat_authors[s..e] {
                seen_any[a as usize] = obs_gen;
            }
        }

        // Null permutation shuffles.
        let mut gen = obs_gen;
        for _ in 0..config.n_shuffles {
            let next_gen = gen.wrapping_add(1);
            if next_gen == 0 {
                seen_any.fill(0);
                seen_sen.fill(0);
                gen = 1;
            } else {
                gen = next_gen;
            }

            let mut shuf_new = 0u32;
            let mut shuf_chap = 0u32;
            for paper in &papers {
                let s = paper.author_start as usize;
                let len = paper.author_len as usize;
                if paper.counts_as_senior {
                    let sen = if len == 1 {
                        flat_authors[s]
                    } else {
                        flat_authors[s + rng.gen_range_usize(len)]
                    } as usize;
                    if paper.in_eval {
                        if seen_sen[sen] == gen {
                            // established
                        } else if seen_any[sen] == gen {
                            shuf_chap += 1;
                        } else {
                            shuf_new += 1;
                        }
                    }
                    seen_sen[sen] = gen;
                }
                for &a in &flat_authors[s..s + len] {
                    seen_any[a as usize] = gen;
                }
            }

            if shuf_new > 0 {
                let ratio = (shuf_chap as f64) / (shuf_new as f64);
                valid_shuffles += 1;
                let delta = ratio - mean;
                mean += delta / (valid_shuffles as f64);
                m2 += delta * (ratio - mean);
            }
        }
    }

    let observed_ratio = if n_new > 0 {
        (n_chaperoned as f64) / (n_new as f64)
    } else {
        f64::NAN
    };
    let first_time_senior = u64::from(n_chaperoned) + u64::from(n_new);
    let chaperoned_share = if first_time_senior > 0 {
        (n_chaperoned as f64) / (first_time_senior as f64)
    } else {
        f64::NAN
    };
    let (null_mean_ratio, null_std_ratio) = if valid_shuffles > 0 {
        (mean, (m2 / (valid_shuffles as f64)).max(0.0).sqrt())
    } else {
        (f64::NAN, f64::NAN)
    };
    let chaperone_index =
        if observed_ratio.is_finite() && null_mean_ratio.is_finite() && null_mean_ratio > 0.0 {
            observed_ratio / null_mean_ratio
        } else {
            f64::NAN
        };

    VenueEvalRow {
        venue_id,
        n_new,
        n_chaperoned,
        n_established,
        observed_ratio,
        null_mean_ratio,
        null_std_ratio,
        chaperone_index,
        chaperoned_share,
        valid_shuffles,
    }
}

/// Computes the Sekara et al. (2018 *PNAS*) venue-level chaperone ratio $c(v)$ and
/// null-normalized chaperone index $C(v) = c(v) / c_{\text{rand}}(v)$ across venues.
///
/// # Arguments
/// - `paper_venues`: dense venue (`source_id`) per paper (length $P$).
/// - `paper_years`: publication year per paper (length $P$; [`MISSING_YEAR`] entries skipped).
/// - `paper_author_offsets`: monotonic CSR offsets into `paper_authors` (length $P + 1$, or
///   empty / `[0]` when $P = 0$).
/// - `paper_authors`: flat dense `author_id` array ordered by `author_position` within each
///   paper's slice `paper_author_offsets[p]..paper_author_offsets[p + 1]`.
/// - `config`: permutation count, seed, senior-role slot, solo-paper policy, and burn-in start year.
pub fn chaperone_venue_index(
    paper_venues: &[u32],
    paper_years: &[i16],
    paper_author_offsets: &[u64],
    paper_authors: &[u32],
    config: &ChaperoneConfig,
) -> Result<ChaperoneVenueResult> {
    if paper_venues.len() != paper_years.len() {
        return Err(ScisciError::InvalidInput(format!(
            "paper_venues length ({}) must match paper_years length ({})",
            paper_venues.len(),
            paper_years.len()
        )));
    }
    let num_papers = validate_offsets(paper_author_offsets, paper_authors.len())?;
    if num_papers != paper_venues.len() {
        return Err(ScisciError::InvalidInput(format!(
            "paper_author_offsets defines {num_papers} papers, but paper_venues has {}",
            paper_venues.len()
        )));
    }
    if num_papers == 0 {
        return Ok(ChaperoneVenueResult {
            venue_ids: Vec::new(),
            n_new: Vec::new(),
            n_chaperoned: Vec::new(),
            n_established: Vec::new(),
            observed_ratio: Vec::new(),
            null_mean_ratio: Vec::new(),
            null_std_ratio: Vec::new(),
            chaperone_index: Vec::new(),
            chaperoned_share: Vec::new(),
            valid_shuffles: Vec::new(),
        });
    }

    // Group paper indices by venue_id.
    let mut by_venue: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
    for (p, &v) in paper_venues.iter().enumerate() {
        by_venue.entry(v).or_default().push(p);
    }
    let mut venue_groups: Vec<(u32, Vec<usize>)> = by_venue.into_iter().collect();
    venue_groups.sort_unstable_by_key(|&(v, _)| v);

    let rows: Vec<VenueEvalRow> = if venue_groups.len() >= 2 && config.n_shuffles > 0 {
        venue_groups
            .par_iter()
            .map(|(venue_id, p_indices)| {
                evaluate_venue(
                    *venue_id,
                    p_indices,
                    paper_years,
                    paper_author_offsets,
                    paper_authors,
                    config,
                )
            })
            .collect()
    } else {
        venue_groups
            .iter()
            .map(|(venue_id, p_indices)| {
                evaluate_venue(
                    *venue_id,
                    p_indices,
                    paper_years,
                    paper_author_offsets,
                    paper_authors,
                    config,
                )
            })
            .collect()
    };

    let m = rows.len();
    let mut venue_ids = Vec::with_capacity(m);
    let mut n_new = Vec::with_capacity(m);
    let mut n_chaperoned = Vec::with_capacity(m);
    let mut n_established = Vec::with_capacity(m);
    let mut observed_ratio = Vec::with_capacity(m);
    let mut null_mean_ratio = Vec::with_capacity(m);
    let mut null_std_ratio = Vec::with_capacity(m);
    let mut chaperone_index = Vec::with_capacity(m);
    let mut chaperoned_share = Vec::with_capacity(m);
    let mut valid_shuffles = Vec::with_capacity(m);

    for r in rows {
        venue_ids.push(r.venue_id);
        n_new.push(r.n_new);
        n_chaperoned.push(r.n_chaperoned);
        n_established.push(r.n_established);
        observed_ratio.push(r.observed_ratio);
        null_mean_ratio.push(r.null_mean_ratio);
        null_std_ratio.push(r.null_std_ratio);
        chaperone_index.push(r.chaperone_index);
        chaperoned_share.push(r.chaperoned_share);
        valid_shuffles.push(r.valid_shuffles);
    }

    Ok(ChaperoneVenueResult {
        venue_ids,
        n_new,
        n_chaperoned,
        n_established,
        observed_ratio,
        null_mean_ratio,
        null_std_ratio,
        chaperone_index,
        chaperoned_share,
        valid_shuffles,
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

    #[test]
    fn chaperone_venue_index_exact_analytical_null_expectation() {
        // Venue 0:
        //   Paper 0 (2010): authors [10, 20] -> Last senior = 20 (new)
        //   Paper 1 (2011): authors [30, 10] -> Last senior = 10 (chaperoned, since y_any[10]=2010 < 2011)
        // Observed: n_new = 1, n_chaperoned = 1, n_established = 0 => c(0) = 1.0, share = 0.5.
        //
        // Exact analytical author-position null distribution (4 equally likely outcomes):
        //   (sen0=10, sen1=30): new, new         => c = 0/2 = 0.0
        //   (sen0=10, sen1=10): new, established => c = 0/1 = 0.0
        //   (sen0=20, sen1=30): new, new         => c = 0/2 = 0.0
        //   (sen0=20, sen1=10): new, chaperoned  => c = 1/1 = 1.0
        // Exact E[c_rand] = 0.25, Std[c_rand] = sqrt(3)/4 ~= 0.43301, C(0) = 1.0 / 0.25 = 4.0!
        let venues = [0u32, 0];
        let years = [2010i16, 2011];
        let offsets = [0u64, 2, 4];
        let authors = [10u32, 20, 30, 10];

        let cfg = ChaperoneConfig {
            n_shuffles: 20_000,
            seed: 12345,
            ..Default::default()
        };
        let res = chaperone_venue_index(&venues, &years, &offsets, &authors, &cfg).unwrap();

        assert_eq!(res.venue_ids, vec![0]);
        assert_eq!(res.n_new, vec![1]);
        assert_eq!(res.n_chaperoned, vec![1]);
        assert_eq!(res.n_established, vec![0]);
        assert_eq!(res.valid_shuffles, vec![20_000]);
        assert_close(res.observed_ratio[0], 1.0, 1e-12);
        assert_close(res.chaperoned_share[0], 0.5, 1e-12);
        assert_close(res.null_mean_ratio[0], 0.25, 0.015);
        assert_close(res.null_std_ratio[0], 3.0_f64.sqrt() / 4.0, 0.015);
        assert_close(res.chaperone_index[0], 4.0, 0.25);

        // Determinism check: identical seed produces bit-for-bit identical output.
        let res2 = chaperone_venue_index(&venues, &years, &offsets, &authors, &cfg).unwrap();
        assert_eq!(res, res2);
    }

    #[test]
    fn chaperone_transitions_burn_in_senior_role_and_edge_cases() {
        // Venue 10:
        //   Paper 0 (2010): [1, 2]  -> sen=2 (new)
        //   Paper 1 (2011): [3, 1]  -> sen=1 (chaperoned: y_any[1]=2010 < 2011)
        //   Paper 2 (2012): [4, 1]  -> sen=1 (established: y_sen[1]=2011 < 2012)
        //   Paper 3 (2012): [5, 6]  -> sen=6 (new)
        //   Paper 4 (2012): [7]     -> solo author 7 (new when include_solo=true)
        // Venue 2 (lower venue_id, tests sorting & Rayon multi-venue path):
        //   Paper 5 (2010): [10, 11] -> sen=11 (new)
        //   Paper 6 (2010): [12, 10] -> same-year: under strict_prior_year=true sen=10 is `new`,
        //                               under strict_prior_year=false sen=10 is `chaperoned`!
        let venues = [10u32, 10, 10, 10, 10, 2, 2];
        let years = [2010i16, 2011, 2012, 2012, 2012, 2010, 2010];
        let offsets = [0u64, 2, 4, 6, 8, 9, 11, 13];
        let authors = [1u32, 2, 3, 1, 4, 1, 5, 6, 7, 10, 11, 12, 10];

        // Full history, strict_prior_year=true, include_solo=true.
        let res = chaperone_venue_index(
            &venues,
            &years,
            &offsets,
            &authors,
            &ChaperoneConfig {
                n_shuffles: 200,
                seed: 7,
                ..Default::default()
            },
        )
        .unwrap();
        // Sorted by ascending venue_id: [2, 10].
        assert_eq!(res.venue_ids, vec![2, 10]);
        // Venue 2: both papers in 2010 => n_new=2, n_chap=0, n_est=0 => observed_ratio=0.0, null_mean=0.0 => C=NaN
        assert_eq!(
            (res.n_new[0], res.n_chaperoned[0], res.n_established[0]),
            (2, 0, 0)
        );
        assert_close(res.observed_ratio[0], 0.0, 1e-12);
        assert_close(res.null_mean_ratio[0], 0.0, 1e-12);
        assert!(res.chaperone_index[0].is_nan());
        // Venue 10: n_new=3 (p0, p3, p4), n_chap=1 (p1), n_est=1 (p2).
        assert_eq!(
            (res.n_new[1], res.n_chaperoned[1], res.n_established[1]),
            (3, 1, 1)
        );
        assert_close(res.observed_ratio[1], 1.0 / 3.0, 1e-12);

        // Burn-in eval_start_year = Some(2011) and include_solo = false:
        // Venue 10 evaluates p1(chap), p2(est), p3(new) => n_new=1, n_chap=1, n_est=1!
        let res_burn = chaperone_venue_index(
            &venues,
            &years,
            &offsets,
            &authors,
            &ChaperoneConfig {
                n_shuffles: 50,
                seed: 7,
                include_solo: false,
                eval_start_year: Some(2011),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (
                res_burn.n_new[1],
                res_burn.n_chaperoned[1],
                res_burn.n_established[1]
            ),
            (1, 1, 1)
        );
        assert_close(res_burn.observed_ratio[1], 1.0, 1e-12);

        // Non-strict same-year ordering (`strict_prior_year = false`):
        // Venue 2: p5(2010, [10,11], sen=11) -> new; p6(2010, [12,10], sen=10) -> chaperoned!
        let res_nonstrict = chaperone_venue_index(
            &venues,
            &years,
            &offsets,
            &authors,
            &ChaperoneConfig {
                n_shuffles: 500,
                seed: 7,
                strict_prior_year: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (
                res_nonstrict.n_new[0],
                res_nonstrict.n_chaperoned[0],
                res_nonstrict.n_established[0]
            ),
            (1, 1, 0)
        );
        assert_close(res_nonstrict.observed_ratio[0], 1.0, 1e-12);
        assert!(res_nonstrict.chaperone_index[0] > 2.0);

        // SeniorRole::First on Venue 10: p0->1(new), p1->3(new), p2->4(new), p3->5(new), p4->7(new).
        let res_first = chaperone_venue_index(
            &venues,
            &years,
            &offsets,
            &authors,
            &ChaperoneConfig {
                n_shuffles: 0,
                senior_role: SeniorRole::First,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (
                res_first.n_new[1],
                res_first.n_chaperoned[1],
                res_first.n_established[1]
            ),
            (5, 0, 0)
        );
        assert_eq!(res_first.valid_shuffles[1], 0);
        assert!(res_first.null_mean_ratio[1].is_nan());
        assert!(res_first.chaperone_index[1].is_nan());
    }

    #[test]
    fn chaperone_empty_and_validation() {
        let empty =
            chaperone_venue_index(&[], &[], &[0], &[], &ChaperoneConfig::default()).unwrap();
        assert!(empty.venue_ids.is_empty());

        // Mismatched lengths rejected.
        assert!(chaperone_venue_index(
            &[0],
            &[2020, 2021],
            &[0, 1],
            &[1],
            &ChaperoneConfig::default()
        )
        .is_err());
        assert!(chaperone_venue_index(
            &[0, 1],
            &[2020, 2021],
            &[0, 1],
            &[1],
            &ChaperoneConfig::default()
        )
        .is_err());

        // Multi-venue Rayon parallel output for venue 42 must match isolated single-venue run
        // bit-for-bit (independent per-venue PRNG streams).
        let cfg = ChaperoneConfig {
            n_shuffles: 200,
            seed: 99,
            ..Default::default()
        };
        let single = chaperone_venue_index(
            &[42, 42],
            &[2010, 2011],
            &[0, 2, 4],
            &[10, 20, 30, 10],
            &cfg,
        )
        .unwrap();
        let multi = chaperone_venue_index(
            &[7, 42, 7, 42, 99, 99],
            &[2005, 2010, 2006, 2011, 2015, 2016],
            &[0, 2, 4, 6, 8, 10, 12],
            &[1, 2, 10, 20, 3, 1, 30, 10, 50, 51, 52, 50],
            &cfg,
        )
        .unwrap();
        let idx_42 = multi.venue_ids.iter().position(|&v| v == 42).unwrap();
        assert_eq!(multi.n_new[idx_42], single.n_new[0]);
        assert_eq!(multi.n_chaperoned[idx_42], single.n_chaperoned[0]);
        assert_eq!(multi.n_established[idx_42], single.n_established[0]);
        assert_eq!(
            multi.null_mean_ratio[idx_42].to_bits(),
            single.null_mean_ratio[0].to_bits()
        );
        assert_eq!(
            multi.chaperone_index[idx_42].to_bits(),
            single.chaperone_index[0].to_bits()
        );
    }
}
