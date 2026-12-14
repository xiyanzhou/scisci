//! Team freshness and prior familiarity metrics (Zeng, Fan, Di, Wang & Havlin 2021
//! *Nature Human Behaviour* 5:1429–1435).
//!
//! Uses an $O(|PAA|)$-RAM author-to-sorted-papers CSR (packing `(year, paper_id)` into a single
//! order-preserving `u64`) and adaptive merge/galloping sorted-slice intersection across teammates
//! in parallel via Rayon — avoiding any $O(\sum k^2)$ historical pair table in memory and
//! allocating zero heap memory inside per-paper evaluation loops.

use rayon::prelude::*;

use crate::error::{Result, ScisciError};
use crate::graph::MISSING_YEAR;
use crate::metrics::validate_offsets;
use crate::{NodeId, INVALID_NODE_ID};

/// Minimum number of focus papers before Rayon parallelism is engaged.
const PAR_FOCUS_THRESHOLD: usize = 64;

/// Minimum ratio `long.len() / short.len()` to switch from linear merge to galloping search.
const GALLOP_RATIO_THRESHOLD: usize = 16;

/// Configuration for [`team_freshness`] (Zeng et al. 2021 *Nature Human Behaviour*).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeamFreshnessConfig {
    /// When `true` (default, Zeng et al. 2021), only papers published strictly before the focal
    /// paper's publication year (`y_q < y_p`) count as prior co-authorship. When `false`, papers
    /// published earlier in lexicographical `(year, paper_id)` order (`(y_q, q) < (y_p, p)`) also
    /// count as prior co-authorship.
    pub strict_prior_year: bool,
    /// Optional cap on team size `|A(p)|` to protect against mega-consortia with thousands of
    /// authors (which require $\binom{n}{2}$ pairwise intersections). Papers with
    /// `team_size > cap` record `team_size`, `total_pairs`, and `career_newcomer_fraction`, while
    /// pairwise and node freshness metrics are set to `f64::NAN`. Default: `None` (no cap).
    pub max_team_size: Option<usize>,
}

impl Default for TeamFreshnessConfig {
    fn default() -> Self {
        Self {
            strict_prior_year: true,
            max_team_size: None,
        }
    }
}

/// Flat columnar output of [`team_freshness`].
///
/// Undefined floating-point values (e.g. pairwise/node freshness on solo papers $n < 2$,
/// missing focal publication year, or teams exceeding `max_team_size`) are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamFreshnessResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Edge freshness $F_{\text{edge}}(p) \in [0, 1]$: fraction of distinct author pairs on paper
    /// $p$ with zero prior co-authorship (`f64::NAN` if `team_size < 2`).
    pub freshness: Vec<f64>,
    /// Mean number of prior shared papers per author pair:
    /// $\frac{1}{\binom{n}{2}} \sum_{\{u, v\} \subset A(p)} w_{\text{prior}}(u, v)$
    /// (`f64::NAN` if `team_size < 2`).
    pub prior_familiarity: Vec<f64>,
    /// Binary repeat-pair share $1 - F_{\text{edge}}(p) = \text{repeat\_pair\_count} / \text{total\_pairs} \in [0, 1]$
    /// (`f64::NAN` if `team_size < 2`).
    pub repeat_pair_share: Vec<f64>,
    /// Node freshness $F_{\text{node}}(p) \in [0, 1]$ (Zeng et al. 2021 primary measure): fraction
    /// of team authors having zero prior co-authorship with any other teammate on paper $p$
    /// (`f64::NAN` if `team_size < 2`).
    pub newcomer_share: Vec<f64>,
    /// Career newcomer fraction $\in [0, 1]$: fraction of team authors making their corpus career
    /// debut in paper $p$'s publication year ($y_{\text{first}}(u) == y_p$). Defined even for
    /// solo papers ($n = 1 \Rightarrow 0.0$ or $1.0$); `f64::NAN` if `team_size == 0` or missing
    /// year.
    pub career_newcomer_fraction: Vec<f64>,
    /// Number of author pairs $\{u, v\} \subset A(p)$ with at least one prior shared paper.
    pub repeat_pair_count: Vec<u64>,
    /// Total distinct author pairs $\binom{n}{2} = n(n - 1) / 2$.
    pub total_pairs: Vec<u64>,
    /// Deduplicated team size $n = |A(p)|$.
    pub team_size: Vec<u32>,
}

/// Pack `(year, paper_id)` into an unsigned `u64` whose natural ordering matches
/// lexicographical `(year, paper_id)` ordering across the full `i16` range.
#[inline]
fn pack_year_paper(year: i16, paper_id: NodeId) -> u64 {
    let year_ord = (year as u16) ^ 0x8000;
    (u64::from(year_ord) << 32) | u64::from(paper_id)
}

/// Extract the original signed publication year from a packed `(year, paper_id)` key.
#[inline]
fn unpack_year(packed: u64) -> i16 {
    (((packed >> 32) as u16) ^ 0x8000) as i16
}

/// Exponential galloping lower-bound search on a strictly ascending `u64` slice.
#[inline]
fn gallop_lower_bound_u64(slice: &[u64], mut pos: usize, target: u64) -> usize {
    let len = slice.len();
    if pos >= len || slice[pos] >= target {
        return pos;
    }
    let mut step = 1usize;
    let mut hi = pos + step;
    while hi < len && slice[hi] < target {
        pos = hi;
        step <<= 1;
        hi = pos.saturating_add(step);
    }
    let right = hi.min(len);
    let offset = slice[pos..right].partition_point(|&x| x < target);
    pos + offset
}

/// Count common elements between two strictly ascending `u64` slices using adaptive
/// linear-merge or galloping intersection with bounding-box rejection.
#[inline]
fn intersect_count_u64(a: &[u64], b: &[u64]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };

    if short[short.len() - 1] < long[0] || long[long.len() - 1] < short[0] {
        return 0;
    }

    if long.len() >= short.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut count = 0usize;
        let mut pos = 0usize;
        let long_len = long.len();
        for &target in short {
            pos = gallop_lower_bound_u64(long, pos, target);
            if pos >= long_len {
                break;
            }
            if long[pos] == target {
                count += 1;
                pos += 1;
            }
        }
        count
    } else {
        let mut count = 0usize;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < short.len() && j < long.len() {
            let x = short[i];
            let y = long[j];
            if x == y {
                count += 1;
                i += 1;
                j += 1;
            } else if x < y {
                i += 1;
            } else {
                j += 1;
            }
        }
        count
    }
}

/// Per-thread scratch buffers for evaluating papers without inner-loop heap allocations.
#[derive(Default)]
struct TeamEvalScratch {
    prior_ranges: Vec<(usize, usize)>,
    has_repeat: Vec<bool>,
}

/// Single-paper evaluation output tuple.
struct PaperFreshnessRow {
    freshness: f64,
    prior_familiarity: f64,
    repeat_pair_share: f64,
    newcomer_share: f64,
    career_newcomer_fraction: f64,
    repeat_pair_count: u64,
    total_pairs: u64,
    team_size: u32,
}

/// Compute Zeng et al. (2021 *Nature Human Behaviour*) team freshness, prior familiarity, and
/// newcomer metrics from paper-to-author CSR membership and publication years.
///
/// - `paper_author_offsets` / `paper_authors`: CSR mapping each dense `paper_id` (`0..n_papers`)
///   to its author dense IDs (duplicates within a paper are automatically deduplicated).
/// - `paper_years`: publication year per paper (length `n_papers`); papers with [`MISSING_YEAR`]
///   do not contribute to prior co-authorship history and yield `f64::NAN` for freshness metrics.
/// - `focus_papers`: optional slice of focal paper IDs to evaluate. When `None`, evaluates every
///   paper `0..n_papers` in ascending ID order. Note that ALL valid corpus papers still contribute
///   to historical prior co-authorships regardless of `focus_papers`.
/// - `config`: [`TeamFreshnessConfig`] controlling strict-prior-year tie handling and optional
///   mega-consortium `max_team_size` caps.
///
/// Memory complexity is $O(|PAA| + N_p + N_a)$: no quadratic pair table is ever materialized.
pub fn team_freshness(
    paper_author_offsets: &[u64],
    paper_authors: &[NodeId],
    paper_years: &[i16],
    focus_papers: Option<&[NodeId]>,
    config: &TeamFreshnessConfig,
) -> Result<TeamFreshnessResult> {
    let n_papers = validate_offsets(paper_author_offsets, paper_authors.len())?;
    if paper_years.len() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper count ({n_papers})",
            paper_years.len()
        )));
    }
    if let Some(focus) = focus_papers {
        for &pid in focus {
            if (pid as usize) >= n_papers {
                return Err(ScisciError::InvalidInput(format!(
                    "focus paper_id {pid} out of range for n_papers={n_papers}"
                )));
            }
        }
    }

    let target_ids: Vec<NodeId> = match focus_papers {
        Some(focus) => focus.to_vec(),
        None => (0..n_papers as u32).collect(),
    };

    if target_ids.is_empty() {
        return Ok(TeamFreshnessResult {
            paper_ids: Vec::new(),
            freshness: Vec::new(),
            prior_familiarity: Vec::new(),
            repeat_pair_share: Vec::new(),
            newcomer_share: Vec::new(),
            career_newcomer_fraction: Vec::new(),
            repeat_pair_count: Vec::new(),
            total_pairs: Vec::new(),
            team_size: Vec::new(),
        });
    }

    // 1. Build deduplicated paper -> authors CSR and infer dense author domain size.
    let mut dedup_p_offsets: Vec<u64> = Vec::with_capacity(n_papers + 1);
    let mut dedup_p_authors: Vec<NodeId> = Vec::with_capacity(paper_authors.len());
    let mut scratch: Vec<NodeId> = Vec::new();
    let mut max_author: Option<u32> = None;
    dedup_p_offsets.push(0);

    for p in 0..n_papers {
        let start = paper_author_offsets[p] as usize;
        let end = paper_author_offsets[p + 1] as usize;
        scratch.clear();
        for &aid in &paper_authors[start..end] {
            if aid == INVALID_NODE_ID {
                return Err(ScisciError::InvalidInput(
                    "paper_authors contains INVALID_NODE_ID (u32::MAX)".to_string(),
                ));
            }
            max_author = Some(max_author.map_or(aid, |m| m.max(aid)));
            scratch.push(aid);
        }
        scratch.sort_unstable();
        scratch.dedup();
        dedup_p_authors.extend_from_slice(&scratch);
        dedup_p_offsets.push(dedup_p_authors.len() as u64);
    }

    let num_authors = max_author.map_or(0usize, |m| (m as usize) + 1);

    // 2. Count valid historical papers per author and collect valid paper keys sorted by
    //    `(year, paper_id)` so author CSR rows are strictly ascending by construction.
    let mut author_deg: Vec<u64> = vec![0; num_authors];
    let mut valid_paper_keys: Vec<u64> = Vec::with_capacity(n_papers);
    let mut total_valid_paa: usize = 0;

    for (p, &yr) in paper_years.iter().enumerate() {
        if yr == MISSING_YEAR {
            continue;
        }
        let s = dedup_p_offsets[p] as usize;
        let e = dedup_p_offsets[p + 1] as usize;
        if s == e {
            continue;
        }
        valid_paper_keys.push(pack_year_paper(yr, p as u32));
        for &aid in &dedup_p_authors[s..e] {
            author_deg[aid as usize] += 1;
        }
        total_valid_paa += e - s;
    }

    if valid_paper_keys.len() >= 16_384 {
        valid_paper_keys.par_sort_unstable();
    } else {
        valid_paper_keys.sort_unstable();
    }

    // 3. Build author -> sorted packed `(year, paper_id)` CSR in O(|PAA|) RAM.
    let mut author_offsets: Vec<u64> = Vec::with_capacity(num_authors + 1);
    let mut acc = 0u64;
    author_offsets.push(0);
    for &deg in &author_deg {
        acc += deg;
        author_offsets.push(acc);
    }
    let mut write_pos: Vec<usize> = author_offsets[..num_authors]
        .iter()
        .map(|&o| o as usize)
        .collect();
    let mut author_papers: Vec<u64> = vec![0u64; total_valid_paa];

    for &packed_key in &valid_paper_keys {
        let p = (packed_key & 0xFFFF_FFFF) as usize;
        let s = dedup_p_offsets[p] as usize;
        let e = dedup_p_offsets[p + 1] as usize;
        for &aid in &dedup_p_authors[s..e] {
            let idx = aid as usize;
            let pos = write_pos[idx];
            author_papers[pos] = packed_key;
            write_pos[idx] = pos + 1;
        }
    }
    drop(author_deg);
    drop(write_pos);
    drop(valid_paper_keys);

    // 4. Evaluate focal papers in parallel via Rayon with zero inner-loop heap allocations.
    let eval_paper = |p: NodeId, ev: &mut TeamEvalScratch| -> PaperFreshnessRow {
        let pu = p as usize;
        let s = dedup_p_offsets[pu] as usize;
        let e = dedup_p_offsets[pu + 1] as usize;
        let team = &dedup_p_authors[s..e];
        let n = team.len();
        let team_size = n as u32;
        let total_pairs = (n as u64).saturating_mul((n as u64).saturating_sub(1)) / 2;
        let y_p = paper_years[pu];

        if n == 0 || y_p == MISSING_YEAR {
            return PaperFreshnessRow {
                freshness: f64::NAN,
                prior_familiarity: f64::NAN,
                repeat_pair_share: f64::NAN,
                newcomer_share: f64::NAN,
                career_newcomer_fraction: f64::NAN,
                repeat_pair_count: 0,
                total_pairs,
                team_size,
            };
        }

        // Career debut count: author's earliest paper sits at author_offsets[aid] because rows
        // are sorted strictly ascending by (year, paper_id).
        let mut career_newcomers = 0usize;
        for &aid in team {
            let a_start = author_offsets[aid as usize] as usize;
            let a_end = author_offsets[aid as usize + 1] as usize;
            if a_start < a_end && unpack_year(author_papers[a_start]) == y_p {
                career_newcomers += 1;
            }
        }
        let career_newcomer_fraction = (career_newcomers as f64) / (n as f64);

        if n < 2 || config.max_team_size.is_some_and(|cap| n > cap) {
            return PaperFreshnessRow {
                freshness: f64::NAN,
                prior_familiarity: f64::NAN,
                repeat_pair_share: f64::NAN,
                newcomer_share: f64::NAN,
                career_newcomer_fraction,
                repeat_pair_count: 0,
                total_pairs,
                team_size,
            };
        }

        let cutoff = if config.strict_prior_year {
            pack_year_paper(y_p, 0)
        } else {
            pack_year_paper(y_p, p)
        };

        ev.prior_ranges.clear();
        ev.has_repeat.clear();
        ev.has_repeat.resize(n, false);

        for &aid in team {
            let a_start = author_offsets[aid as usize] as usize;
            let a_end = author_offsets[aid as usize + 1] as usize;
            let full = &author_papers[a_start..a_end];
            let cut = full.partition_point(|&k| k < cutoff);
            ev.prior_ranges.push((a_start, a_start + cut));
        }

        let mut repeat_pairs: u64 = 0;
        let mut total_shared: u64 = 0;

        for i in 0..n {
            let (si, ei) = ev.prior_ranges[i];
            if si == ei {
                continue;
            }
            let slice_i = &author_papers[si..ei];
            for j in (i + 1)..n {
                let (sj, ej) = ev.prior_ranges[j];
                if sj == ej {
                    continue;
                }
                let slice_j = &author_papers[sj..ej];
                let shared = intersect_count_u64(slice_i, slice_j) as u64;
                if shared > 0 {
                    repeat_pairs += 1;
                    total_shared += shared;
                    ev.has_repeat[i] = true;
                    ev.has_repeat[j] = true;
                }
            }
        }

        let fresh_nodes = ev.has_repeat.iter().filter(|&&rep| !rep).count();
        let total_pairs_f = total_pairs as f64;
        let freshness = ((total_pairs - repeat_pairs) as f64) / total_pairs_f;
        let repeat_pair_share = (repeat_pairs as f64) / total_pairs_f;
        let prior_familiarity = (total_shared as f64) / total_pairs_f;
        let newcomer_share = (fresh_nodes as f64) / (n as f64);

        PaperFreshnessRow {
            freshness,
            prior_familiarity,
            repeat_pair_share,
            newcomer_share,
            career_newcomer_fraction,
            repeat_pair_count: repeat_pairs,
            total_pairs,
            team_size,
        }
    };

    let rows: Vec<PaperFreshnessRow> = if target_ids.len() >= PAR_FOCUS_THRESHOLD {
        target_ids
            .par_iter()
            .map_init(TeamEvalScratch::default, |ev, &pid| eval_paper(pid, ev))
            .collect()
    } else {
        let mut ev = TeamEvalScratch::default();
        target_ids
            .iter()
            .map(|&pid| eval_paper(pid, &mut ev))
            .collect()
    };

    let m = rows.len();
    let mut freshness = Vec::with_capacity(m);
    let mut prior_familiarity = Vec::with_capacity(m);
    let mut repeat_pair_share = Vec::with_capacity(m);
    let mut newcomer_share = Vec::with_capacity(m);
    let mut career_newcomer_fraction = Vec::with_capacity(m);
    let mut repeat_pair_count = Vec::with_capacity(m);
    let mut total_pairs = Vec::with_capacity(m);
    let mut team_size = Vec::with_capacity(m);

    for row in rows {
        freshness.push(row.freshness);
        prior_familiarity.push(row.prior_familiarity);
        repeat_pair_share.push(row.repeat_pair_share);
        newcomer_share.push(row.newcomer_share);
        career_newcomer_fraction.push(row.career_newcomer_fraction);
        repeat_pair_count.push(row.repeat_pair_count);
        total_pairs.push(row.total_pairs);
        team_size.push(row.team_size);
    }

    Ok(TeamFreshnessResult {
        paper_ids: target_ids,
        freshness,
        prior_familiarity,
        repeat_pair_share,
        newcomer_share,
        career_newcomer_fraction,
        repeat_pair_count,
        total_pairs,
        team_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_team_freshness_repeat_vs_fresh_and_same_year_guard() {
        // Papers:
        // p0 (2018): authors [0, 1]              -> debut fresh pair
        // p1 (2019): authors [0, 1]              -> repeat pair (1 prior shared paper)
        // p2 (2020): authors [0, 1, 2]           -> pairs: (0,1) has 2 priors, (0,2)=0, (1,2)=0
        //                                           freshness = 2/3, prior_familiarity = 2/3,
        //                                           repeat_pair_share = 1/3, newcomer_share = 1/3 (author 2),
        //                                           career_newcomer_fraction = 1/3 (author 2 debuts in 2020)
        // p3 (2020): authors [2, 3, 2]           -> duplicate author 2 deduplicated!
        //                                           author 2 debuted in 2020 (p2), author 3 debuts in 2020.
        //                                           Under strict_prior_year=true: (2,3) has 0 priors -> fresh=1.0
        // p4 (2020): authors [0, 2]              -> same year as p2!
        //                                           strict_prior_year=true  -> (0,2) NOT counted as prior -> fresh=1.0
        //                                           strict_prior_year=false -> p2 < p4 in 2020 -> (0,2) has 1 prior -> fresh=0.0
        // p5 (2021): authors [0]                 -> solo paper: pairwise/node metrics NaN,
        //                                           career_newcomer_fraction = 0.0 (author 0 debuted 2018)
        // p6 (2021): authors [4]                 -> solo debut paper: career_newcomer_fraction = 1.0
        let offsets = [0_u64, 2, 4, 7, 10, 12, 13, 14];
        let authors = [0_u32, 1, 0, 1, 0, 1, 2, 2, 3, 2, 0, 2, 0, 4];
        let years = [2018_i16, 2019, 2020, 2020, 2020, 2021, 2021];

        let res = team_freshness(
            &offsets,
            &authors,
            &years,
            None,
            &TeamFreshnessConfig::default(),
        )
        .unwrap();

        assert_eq!(res.paper_ids, vec![0, 1, 2, 3, 4, 5, 6]);
        // p0: completely fresh debut team
        assert_eq!(res.team_size[0], 2);
        assert_eq!(res.total_pairs[0], 1);
        assert_eq!(res.repeat_pair_count[0], 0);
        assert!(approx_eq(res.freshness[0], 1.0, 1e-12));
        assert!(approx_eq(res.prior_familiarity[0], 0.0, 1e-12));
        assert!(approx_eq(res.repeat_pair_share[0], 0.0, 1e-12));
        assert!(approx_eq(res.newcomer_share[0], 1.0, 1e-12));
        assert!(approx_eq(res.career_newcomer_fraction[0], 1.0, 1e-12));

        // p1: fully repeat pair
        assert_eq!(res.repeat_pair_count[1], 1);
        assert!(approx_eq(res.freshness[1], 0.0, 1e-12));
        assert!(approx_eq(res.prior_familiarity[1], 1.0, 1e-12));
        assert!(approx_eq(res.repeat_pair_share[1], 1.0, 1e-12));
        assert!(approx_eq(res.newcomer_share[1], 0.0, 1e-12));
        assert!(approx_eq(res.career_newcomer_fraction[1], 0.0, 1e-12));

        // p2: mixed team [0, 1, 2]
        assert_eq!(res.team_size[2], 3);
        assert_eq!(res.total_pairs[2], 3);
        assert_eq!(res.repeat_pair_count[2], 1);
        assert!(approx_eq(res.freshness[2], 2.0 / 3.0, 1e-12));
        assert!(approx_eq(res.prior_familiarity[2], 2.0 / 3.0, 1e-12));
        assert!(approx_eq(res.repeat_pair_share[2], 1.0 / 3.0, 1e-12));
        assert!(approx_eq(res.newcomer_share[2], 1.0 / 3.0, 1e-12));
        assert!(approx_eq(res.career_newcomer_fraction[2], 1.0 / 3.0, 1e-12));

        // p3: duplicate author deduplicated
        assert_eq!(res.team_size[3], 2);
        assert_eq!(res.total_pairs[3], 1);
        assert!(approx_eq(res.freshness[3], 1.0, 1e-12));
        assert!(approx_eq(res.career_newcomer_fraction[3], 1.0, 1e-12));

        // p4: strict_prior_year = true ignores same-year co-authorship p2
        assert_eq!(res.repeat_pair_count[4], 0);
        assert!(approx_eq(res.freshness[4], 1.0, 1e-12));
        assert!(approx_eq(res.newcomer_share[4], 1.0, 1e-12));

        // p5 & p6: solo paper edge cases
        assert_eq!(res.team_size[5], 1);
        assert_eq!(res.total_pairs[5], 0);
        assert!(res.freshness[5].is_nan());
        assert!(res.prior_familiarity[5].is_nan());
        assert!(res.repeat_pair_share[5].is_nan());
        assert!(res.newcomer_share[5].is_nan());
        assert!(approx_eq(res.career_newcomer_fraction[5], 0.0, 1e-12));

        assert!(res.freshness[6].is_nan());
        assert!(approx_eq(res.career_newcomer_fraction[6], 1.0, 1e-12));

        // Now verify strict_prior_year = false counts same-year p2 < p4 for (0, 2)
        let res_non_strict = team_freshness(
            &offsets,
            &authors,
            &years,
            Some(&[4, 2]),
            &TeamFreshnessConfig {
                strict_prior_year: false,
                max_team_size: None,
            },
        )
        .unwrap();
        assert_eq!(res_non_strict.paper_ids, vec![4, 2]);
        assert_eq!(res_non_strict.repeat_pair_count[0], 1);
        assert!(approx_eq(res_non_strict.freshness[0], 0.0, 1e-12));
        assert!(approx_eq(res_non_strict.prior_familiarity[0], 1.0, 1e-12));
        assert!(approx_eq(res_non_strict.newcomer_share[0], 0.0, 1e-12));
        // p2 still unaffected by p4 (p4 > p2)
        assert!(approx_eq(res_non_strict.freshness[1], 2.0 / 3.0, 1e-12));
    }

    #[test]
    fn test_team_freshness_edge_cases_missing_year_and_max_team_cap() {
        // p0: empty authors
        // p1: missing year with 2 authors (does NOT count toward p2 history!)
        // p2: valid year with 2 authors (same as p1 -> still fresh!)
        // p3: team of 4 exceeding max_team_size = Some(3)
        let offsets = [0_u64, 0, 2, 4, 8];
        let authors = [10_u32, 11, 10, 11, 10, 11, 12, 13];
        let years = [2020_i16, MISSING_YEAR, 2021, 2022];

        let cfg = TeamFreshnessConfig {
            strict_prior_year: true,
            max_team_size: Some(3),
        };
        let res = team_freshness(&offsets, &authors, &years, None, &cfg).unwrap();

        // p0: empty team
        assert_eq!(res.team_size[0], 0);
        assert!(res.freshness[0].is_nan());
        assert!(res.career_newcomer_fraction[0].is_nan());

        // p1: MISSING_YEAR
        assert_eq!(res.team_size[1], 2);
        assert!(res.freshness[1].is_nan());
        assert!(res.career_newcomer_fraction[1].is_nan());

        // p2: p1 had MISSING_YEAR, so p2 is completely fresh
        assert_eq!(res.repeat_pair_count[2], 0);
        assert!(approx_eq(res.freshness[2], 1.0, 1e-12));
        assert!(approx_eq(res.career_newcomer_fraction[2], 1.0, 1e-12));

        // p3: capped at max_team_size = 3
        assert_eq!(res.team_size[3], 4);
        assert_eq!(res.total_pairs[3], 6);
        assert!(res.freshness[3].is_nan());
        assert!(res.prior_familiarity[3].is_nan());
        assert!(res.newcomer_share[3].is_nan());
        // Authors 12, 13 debut in 2022 while 10, 11 debuted in 2021 -> 2/4 = 0.5
        assert!(approx_eq(res.career_newcomer_fraction[3], 0.5, 1e-12));

        // Validation errors
        assert!(team_freshness(&offsets, &authors, &[2020], None, &cfg).is_err());
        assert!(team_freshness(&offsets, &authors, &years, Some(&[99]), &cfg).is_err());
        assert!(team_freshness(&[0, 1], &[INVALID_NODE_ID], &[2020], None, &cfg).is_err());
    }

    #[test]
    fn test_team_freshness_galloping_and_parallel_parity() {
        // Author 0 has 100 papers across 2000..2019; author 1 joins on only 2 of them (2005, 2015)
        // triggering the galloping intersection path (ratio >= 16) and Rayon parallel path (>= 64).
        let mut offsets = vec![0_u64];
        let mut authors = Vec::new();
        let mut years = Vec::new();

        for i in 0..100_u32 {
            let yr = 2000 + (i / 5) as i16;
            years.push(yr);
            authors.push(0);
            if i == 25 || i == 75 {
                // years 2005 and 2015
                authors.push(1);
            } else {
                authors.push(2 + i);
            }
            offsets.push(authors.len() as u64);
        }
        // Final focal paper 100 in 2020 with authors [0, 1, 500]
        years.push(2020);
        authors.extend_from_slice(&[0, 1, 500]);
        offsets.push(authors.len() as u64);

        let res = team_freshness(
            &offsets,
            &authors,
            &years,
            None,
            &TeamFreshnessConfig::default(),
        )
        .unwrap();

        let last = 100;
        assert_eq!(res.team_size[last], 3);
        assert_eq!(res.total_pairs[last], 3);
        assert_eq!(res.repeat_pair_count[last], 1); // only (0, 1)
        assert!(approx_eq(res.freshness[last], 2.0 / 3.0, 1e-12));
        // (0, 1) shared 2 prior papers (2005, 2015), other 2 pairs shared 0 -> mean = 2/3
        assert!(approx_eq(res.prior_familiarity[last], 2.0 / 3.0, 1e-12));
        assert!(approx_eq(res.newcomer_share[last], 1.0 / 3.0, 1e-12)); // author 500
    }
}
