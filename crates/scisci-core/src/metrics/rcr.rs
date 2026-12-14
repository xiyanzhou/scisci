//! Relative Citation Ratio (RCR) and Field Citation Rate (FCR)
//! (Hutchins, Yuan, Anderson & Santangelo 2016 *PLOS Biology* 14(9):e1002541; NIH iCite).
//!
//! Provides:
//! - [`field_citation_rate`]: parallel 2-hop co-citation neighborhood benchmark (`FCR`) over
//!   flat CSR `out_refs` + CSC `in_cites` graphs with zero per-paper heap churn.
//! - [`article_citation_rate`]: annualized citation rate $\text{ACR}(p) = C(p) / (Y_{\text{cur}} - y_p)$.
//! - [`relative_citation_ratio`]: cohort-year Expected Citation Rate (`ECR`) regression
//!   (OLS, Hutchins 2016 binned-median OLS, or exact 1D L1/median regression) with optional
//!   median-`1.0` benchmark calibration and $\text{RCR}(p) = \text{ACR}(p) / \text{ECR}(p)$.

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::graph::{CsrGraph, MISSING_YEAR};
use crate::{NodeId, Result, ScisciError};

/// Maximum graph node count for which per-thread dense generation-stamped marker arrays
/// (`4 * N` bytes/thread) are allocated. Above this threshold, reusable `FxHashSet` buffers
/// are used instead.
const DENSE_MARKER_MAX_NODES: usize = 2_000_000;

/// Minimum number of focus papers before Rayon parallelism is engaged.
const PAR_FOCUS_THRESHOLD: usize = 64;

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Co-citation weighting mode for [`field_citation_rate`] (Hutchins et al. 2016).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CocitationWeighting {
    /// Each unique co-cited article $q \in N_{\text{co}}(p)$ receives equal weight `1.0`
    /// (Hutchins et al. 2016 Eq. 1 default).
    #[default]
    Unique,
    /// Each co-cited article $q$ is weighted by its co-citation multiplicity
    /// $|\{u \in C(p) : q \in R(u)\}|$.
    Frequency,
}

/// Configuration for [`field_citation_rate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FcrConfig {
    /// Weighting mode over the 2-hop co-citation network (default: [`CocitationWeighting::Unique`]).
    pub weighting: CocitationWeighting,
    /// Optional inclusive upper evaluation year $Y_{\text{cur}}$: retains citing papers $u \in C(p)$
    /// with $y_u \le Y_{\text{cur}}$ (requires `pub_years` when `Some`).
    pub max_citing_year: Option<i16>,
    /// When `true` and $N_{\text{co}}(p)$ contains no articles with finite `paper_jcr`, falls back
    /// to the focal paper's own `paper_jcr[p]` if finite (default: `false`, returning `f64::NAN`).
    pub fallback_own_jcr: bool,
    /// Whether to include the focal paper $p$ itself in its co-citation neighborhood
    /// (default: `false`, matching Hutchins et al. 2016
    /// $N_{\text{co}}(p) = (\bigcup_{u \in C(p)} R(u)) \setminus \{p\}$).
    pub include_focal_paper: bool,
}

/// Flat columnar output of [`field_citation_rate`].
///
/// Undefined / null FCR values are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct FcrResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Field Citation Rate $\text{FCR}(p)$, or `f64::NAN` when undefined.
    pub fcr: Vec<f64>,
    /// Number of valid citing papers $|C(p)|$ forming the co-citation neighborhood.
    pub citing_count: Vec<u32>,
    /// Number of unique co-cited papers in $N_{\text{co}}(p)$ with valid (finite) `paper_jcr`.
    pub cocited_count: Vec<u32>,
    /// Total valid co-citation incidences $\sum_{u \in C(p)} |\{q \in R(u) \setminus \{p\} : \text{valid}(q)\}|$.
    pub cocitation_incidences: Vec<u64>,
}

/// Regression estimator for fitting $\widehat{\text{ECR}}_0(p) = \alpha_y + \beta_y \text{FCR}(p)$
/// per publication-year benchmark cohort $B_y$ (Hutchins et al. 2016).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RcrRegression {
    /// Ordinary least squares fitted to quantile-bin medians `(median_fcr, median_acr)`
    /// (Hutchins et al. 2016 Methods default).
    #[default]
    BinnedMedianOls,
    /// Ordinary least squares fitted directly to benchmark `(fcr, acr)` observations.
    Ols,
    /// Exact 1D L1 / median regression minimizing $\sum_i |\text{ACR}_i - (\alpha_y + \beta_y \text{FCR}_i)|$.
    QuantileMedian,
}

/// Configuration for [`relative_citation_ratio`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RcrConfig {
    /// Per-year regression estimator for $\widehat{\text{ECR}}_0$ (default:
    /// [`RcrRegression::BinnedMedianOls`]).
    pub regression: RcrRegression,
    /// Target number of quantile bins for [`RcrRegression::BinnedMedianOls`] (default: `20`).
    /// Automatically capped when a publication-year cohort is small.
    pub num_bins: usize,
    /// When `true` (default, Hutchins et al. 2016 Methods), rescales $\widehat{\text{ECR}}_0$
    /// by $s_y = \text{median}_{q \in B_y}(\text{ACR}(q) / \widehat{\text{ECR}}_0(q))$ so the
    /// benchmark cohort's median RCR equals `1.0` exactly.
    pub calibrate_median: bool,
}

impl Default for RcrConfig {
    fn default() -> Self {
        Self {
            regression: RcrRegression::BinnedMedianOls,
            num_bins: 20,
            calibrate_median: true,
        }
    }
}

/// Output of [`relative_citation_ratio`].
///
/// Undefined / null values (e.g., missing inputs or non-positive $\text{ECR}$) are encoded as
/// `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct RcrResult {
    /// Expected Citation Rate $\text{ECR}(p)$ calibrated per publication year, or `f64::NAN`.
    pub ecr: Vec<f64>,
    /// Relative Citation Ratio $\text{RCR}(p) = \text{ACR}(p) / \text{ECR}(p)$, or `f64::NAN`.
    pub rcr: Vec<f64>,
}

// ============================================================================
// Stage 3: 2-Hop Co-Citation Field Citation Rate (FCR)
// ============================================================================

/// Neumaier compensated floating-point addition preventing drift over large co-citation sets.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Thread-local reusable 2-hop deduplication tracker avoiding per-paper allocations.
enum CociteTracker {
    Dense { stamp: Vec<u32>, gen: u32 },
    Hash { seen: FxHashSet<NodeId> },
}

impl CociteTracker {
    fn new(num_nodes: usize) -> Self {
        if num_nodes <= DENSE_MARKER_MAX_NODES {
            Self::Dense {
                stamp: vec![0u32; num_nodes],
                gen: 0,
            }
        } else {
            Self::Hash {
                seen: FxHashSet::default(),
            }
        }
    }

    #[inline]
    fn evaluate_paper(
        &mut self,
        p: NodeId,
        out_refs: &CsrGraph,
        in_cites: &CsrGraph,
        paper_jcr: &[f64],
        pub_years: Option<&[i16]>,
        config: &FcrConfig,
    ) -> (f64, u32, u32, u64) {
        let mut citing_count = 0u32;
        let mut cocited_count = 0u32;
        let mut incidences = 0u64;
        let mut sum = 0.0f64;
        let mut comp = 0.0f64;

        let max_year = config.max_citing_year;
        let weighted_freq = config.weighting == CocitationWeighting::Frequency;
        let include_focal = config.include_focal_paper;

        match self {
            Self::Dense { stamp, gen } => {
                let next_gen = gen.wrapping_add(1);
                if next_gen == 0 {
                    stamp.fill(0);
                    *gen = 1;
                } else {
                    *gen = next_gen;
                }
                let g = *gen;

                for &u in in_cites.neighbors(p) {
                    if u == p {
                        continue;
                    }
                    if let (Some(max_y), Some(years)) = (max_year, pub_years) {
                        let yu = years[u as usize];
                        if yu == MISSING_YEAR || yu > max_y {
                            continue;
                        }
                    }
                    citing_count += 1;
                    for &q in out_refs.neighbors(u) {
                        if q == u || (!include_focal && q == p) {
                            continue;
                        }
                        let rate = paper_jcr[q as usize];
                        if rate.is_nan() {
                            continue;
                        }
                        incidences += 1;
                        let slot = &mut stamp[q as usize];
                        if *slot != g {
                            *slot = g;
                            cocited_count += 1;
                            neumaier_add(&mut sum, &mut comp, rate);
                        } else if weighted_freq {
                            neumaier_add(&mut sum, &mut comp, rate);
                        }
                    }
                }
            }
            Self::Hash { seen } => {
                if seen.capacity() > 65_536 {
                    *seen = FxHashSet::default();
                } else {
                    seen.clear();
                }

                for &u in in_cites.neighbors(p) {
                    if u == p {
                        continue;
                    }
                    if let (Some(max_y), Some(years)) = (max_year, pub_years) {
                        let yu = years[u as usize];
                        if yu == MISSING_YEAR || yu > max_y {
                            continue;
                        }
                    }
                    citing_count += 1;
                    for &q in out_refs.neighbors(u) {
                        if q == u || (!include_focal && q == p) {
                            continue;
                        }
                        let rate = paper_jcr[q as usize];
                        if rate.is_nan() {
                            continue;
                        }
                        incidences += 1;
                        if seen.insert(q) {
                            cocited_count += 1;
                            neumaier_add(&mut sum, &mut comp, rate);
                        } else if weighted_freq {
                            neumaier_add(&mut sum, &mut comp, rate);
                        }
                    }
                }
            }
        }

        let total = sum + comp;
        let fcr = if cocited_count > 0 {
            if weighted_freq {
                total / (incidences as f64)
            } else {
                total / (cocited_count as f64)
            }
        } else if config.fallback_own_jcr {
            let own = paper_jcr[p as usize];
            if own.is_nan() {
                f64::NAN
            } else {
                own
            }
        } else {
            f64::NAN
        };

        (fcr, citing_count, cocited_count, incidences)
    }
}

/// Computes the 2-hop co-citation Field Citation Rate (`FCR`) for focal papers
/// (Hutchins et al. 2016 *PLOS Biology*; NIH iCite).
///
/// - `out_refs`: square CSR `citing -> cited` graph (`N x N`).
/// - `in_cites`: square CSC `cited -> citing` transpose (`N x N`).
/// - `paper_jcr`: per-paper journal citation rate $\text{JCR}_2(\text{source}(q), y_q)$ slice
///   of length `N`. Entries equal to `f64::NAN` denote missing journal rates and are skipped;
///   negative or infinite values return an error.
/// - `pub_years`: optional publication years slice of length `N` (required when
///   `config.max_citing_year` is `Some`).
/// - `focus_papers`: optional subset of dense paper IDs to evaluate (preserves exact order).
///   When `None`, evaluates all papers `0..N`.
pub fn field_citation_rate(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_jcr: &[f64],
    pub_years: Option<&[i16]>,
    focus_papers: Option<&[NodeId]>,
    config: &FcrConfig,
) -> Result<FcrResult> {
    if out_refs.num_rows() != out_refs.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "out_refs must be square, got ({}, {})",
            out_refs.num_rows(),
            out_refs.num_cols()
        )));
    }
    let n = out_refs.num_nodes();
    if in_cites.num_rows() != n || in_cites.num_cols() != n {
        return Err(ScisciError::InvalidInput(format!(
            "in_cites shape ({}, {}) must match out_refs ({n}, {n})",
            in_cites.num_rows(),
            in_cites.num_cols()
        )));
    }
    if paper_jcr.len() != n {
        return Err(ScisciError::InvalidInput(format!(
            "paper_jcr length ({}) must equal num_nodes ({n})",
            paper_jcr.len()
        )));
    }
    for (i, &v) in paper_jcr.iter().enumerate() {
        if v.is_infinite() || v < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "paper_jcr[{i}] must be non-negative and finite (or NaN for missing), got {v}"
            )));
        }
    }
    match pub_years {
        Some(years) => {
            if years.len() != n {
                return Err(ScisciError::InvalidInput(format!(
                    "pub_years length ({}) must equal num_nodes ({n})",
                    years.len()
                )));
            }
        }
        None if config.max_citing_year.is_some() => {
            return Err(ScisciError::InvalidInput(
                "pub_years is required when max_citing_year is configured".to_string(),
            ));
        }
        None => {}
    }

    let paper_ids: Vec<NodeId> = match focus_papers {
        Some(ids) => {
            for &id in ids {
                if (id as usize) >= n {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus paper {id} out of bounds for {n} papers"
                    )));
                }
            }
            ids.to_vec()
        }
        None => (0..n as NodeId).collect(),
    };

    let m = paper_ids.len();
    if m == 0 {
        return Ok(FcrResult {
            paper_ids,
            fcr: Vec::new(),
            citing_count: Vec::new(),
            cocited_count: Vec::new(),
            cocitation_incidences: Vec::new(),
        });
    }

    let mut fcr = vec![0.0f64; m];
    let mut citing_count = vec![0u32; m];
    let mut cocited_count = vec![0u32; m];
    let mut cocitation_incidences = vec![0u64; m];

    if m < PAR_FOCUS_THRESHOLD {
        let mut tracker = CociteTracker::new(n);
        for idx in 0..m {
            let (rate, cc, co, inc) = tracker.evaluate_paper(
                paper_ids[idx],
                out_refs,
                in_cites,
                paper_jcr,
                pub_years,
                config,
            );
            fcr[idx] = rate;
            citing_count[idx] = cc;
            cocited_count[idx] = co;
            cocitation_incidences[idx] = inc;
        }
    } else {
        let tuples: Vec<(f64, u32, u32, u64)> = paper_ids
            .par_iter()
            .map_init(
                || CociteTracker::new(n),
                |tracker, &p| {
                    tracker.evaluate_paper(p, out_refs, in_cites, paper_jcr, pub_years, config)
                },
            )
            .collect();
        for (idx, (rate, cc, co, inc)) in tuples.into_iter().enumerate() {
            fcr[idx] = rate;
            citing_count[idx] = cc;
            cocited_count[idx] = co;
            cocitation_incidences[idx] = inc;
        }
    }

    Ok(FcrResult {
        paper_ids,
        fcr,
        citing_count,
        cocited_count,
        cocitation_incidences,
    })
}

// ============================================================================
// Stages 1 & 4: Pure-Rust ACR & RCR Benchmark Calibration Helpers
// ============================================================================

/// Computes Article Citation Rate $\text{ACR}(p) = C(p) / (Y_{\text{cur}} - y_p)$
/// (Hutchins et al. 2016 Stage 1).
///
/// Papers with missing publication year ([`MISSING_YEAR`]) or age
/// $Y_{\text{cur}} - y_p < \text{min\_age\_years}$ receive `f64::NAN`.
pub fn article_citation_rate(
    citation_counts: &[u32],
    pub_years: &[i16],
    eval_year: i16,
    min_age_years: i16,
) -> Result<Vec<f64>> {
    if citation_counts.len() != pub_years.len() {
        return Err(ScisciError::InvalidInput(format!(
            "citation_counts length ({}) must match pub_years length ({})",
            citation_counts.len(),
            pub_years.len()
        )));
    }
    if min_age_years < 1 {
        return Err(ScisciError::InvalidInput(format!(
            "min_age_years must be >= 1, got {min_age_years}"
        )));
    }
    let eval_y = i32::from(eval_year);
    let min_age = i32::from(min_age_years);
    Ok(citation_counts
        .iter()
        .zip(pub_years.iter())
        .map(|(&c, &y)| {
            if y == MISSING_YEAR {
                return f64::NAN;
            }
            let age = eval_y - i32::from(y);
            if age < min_age {
                f64::NAN
            } else {
                (c as f64) / (age as f64)
            }
        })
        .collect())
}

/// Computes the exact median of a non-empty finite slice (mutating order in-place).
fn median_in_place(vals: &mut [f64]) -> f64 {
    debug_assert!(!vals.is_empty());
    let n = vals.len();
    let mid = n / 2;
    vals.select_nth_unstable_by(mid, f64::total_cmp);
    let hi = vals[mid];
    if n % 2 == 1 {
        hi
    } else {
        let lo = vals[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

/// Fits ordinary least squares `y = alpha + beta * x`. Returns `None` if `Var(x) == 0`.
fn fit_ols(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    let inv_n = 1.0 / (n as f64);
    let mean_x = points.iter().map(|&(x, _)| x).sum::<f64>() * inv_n;
    let mean_y = points.iter().map(|&(_, y)| y).sum::<f64>() * inv_n;

    let mut sxx = 0.0f64;
    let mut sxy = 0.0f64;
    for &(x, y) in points {
        let dx = x - mean_x;
        sxx += dx * dx;
        sxy += dx * (y - mean_y);
    }
    if sxx <= 1e-15 {
        return None;
    }
    let beta = sxy / sxx;
    let alpha = mean_y - beta * mean_x;
    Some((alpha, beta))
}

/// Fits Hutchins et al. (2016) binned-median OLS across quantile bins of `x` (`FCR`).
fn fit_binned_median_ols(points: &[(f64, f64)], num_bins: usize) -> Option<(f64, f64)> {
    let n = points.len();
    if n < 4 || num_bins < 2 {
        return fit_ols(points);
    }
    let mut sorted = points.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let k = num_bins.min(n / 2);
    let mut bin_medians = Vec::with_capacity(k);
    let mut x_buf = Vec::new();
    let mut y_buf = Vec::new();
    for b in 0..k {
        let start = b * n / k;
        let end = (b + 1) * n / k;
        if start >= end {
            continue;
        }
        x_buf.clear();
        y_buf.clear();
        for &(x, y) in &sorted[start..end] {
            x_buf.push(x);
            y_buf.push(y);
        }
        let mx = median_in_place(&mut x_buf);
        let my = median_in_place(&mut y_buf);
        bin_medians.push((mx, my));
    }

    fit_ols(&bin_medians).or_else(|| fit_ols(points))
}

/// Evaluates `g(beta) = min_alpha sum_i |y_i - alpha - beta * x_i|` and returns `(loss, alpha)`.
fn l1_loss_for_slope(points: &[(f64, f64)], beta: f64, res_buf: &mut Vec<f64>) -> (f64, f64) {
    res_buf.clear();
    for &(x, y) in points {
        res_buf.push(y - beta * x);
    }
    let alpha = median_in_place(res_buf);
    let loss: f64 = res_buf.iter().map(|&r| (r - alpha).abs()).sum();
    (loss, alpha)
}

/// Fits exact 1D L1 / median regression (`tau = 0.5`) via convex golden-section minimization
/// over the slope `beta` (using exact optimal intercept `alpha(beta) = median(y - beta * x)`).
fn fit_quantile_median(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let (_, beta_ols) = fit_ols(points)?;

    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(x, y) in points {
        x_min = x_min.min(x);
        x_max = x_max.max(x);
        y_min = y_min.min(y);
        y_max = y_max.max(y);
    }
    let dx = (x_max - x_min).max(1e-12);
    let dy = (y_max - y_min).max(1e-12);
    let base_step = (dy / dx).max(1.0);

    let mut res_buf = Vec::with_capacity(points.len());
    let (f_mid, _) = l1_loss_for_slope(points, beta_ols, &mut res_buf);

    let mut step = base_step;
    let mut lo = beta_ols - step;
    for _ in 0..30 {
        let (f_lo, _) = l1_loss_for_slope(points, lo, &mut res_buf);
        if f_lo > f_mid {
            break;
        }
        step *= 2.0;
        lo = beta_ols - step;
    }

    step = base_step;
    let mut hi = beta_ols + step;
    for _ in 0..30 {
        let (f_hi, _) = l1_loss_for_slope(points, hi, &mut res_buf);
        if f_hi > f_mid {
            break;
        }
        step *= 2.0;
        hi = beta_ols + step;
    }

    // Golden-section search on convex 1D function g(beta).
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const INV_PHI2: f64 = 0.381_966_011_250_105_1;

    let mut c = lo + INV_PHI2 * (hi - lo);
    let mut d = lo + INV_PHI * (hi - lo);
    let (mut fc, _) = l1_loss_for_slope(points, c, &mut res_buf);
    let (mut fd, _) = l1_loss_for_slope(points, d, &mut res_buf);

    for _ in 0..70 {
        if fc <= fd {
            hi = d;
            d = c;
            fd = fc;
            c = lo + INV_PHI2 * (hi - lo);
            fc = l1_loss_for_slope(points, c, &mut res_buf).0;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + INV_PHI * (hi - lo);
            fd = l1_loss_for_slope(points, d, &mut res_buf).0;
        }
        if (hi - lo).abs() <= 1e-13 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
    }

    let beta = 0.5 * (lo + hi);
    let (_, alpha) = l1_loss_for_slope(points, beta, &mut res_buf);
    Some((alpha, beta))
}

/// Computes publication-year calibrated Expected Citation Rates (`ECR`) and Relative Citation
/// Ratios (`RCR = ACR / ECR`) following Hutchins et al. (2016 *PLOS Biology*).
///
/// - `acr`: per-paper Article Citation Rates (from [`article_citation_rate`] or Polars);
///   `NaN` denotes missing/ineligible papers.
/// - `fcr`: per-paper Field Citation Rates (from [`field_citation_rate`]); `NaN` denotes missing.
/// - `pub_years`: per-paper publication years (`MISSING_YEAR` entries yield `NaN`).
/// - `benchmark_mask`: optional boolean mask identifying the benchmark cohort $B$ (e.g.,
///   NIH-funded papers). When `None`, all papers with valid `(acr, fcr)` form the benchmark.
/// - `config`: regression estimator and median-`1.0` calibration settings.
pub fn relative_citation_ratio(
    acr: &[f64],
    fcr: &[f64],
    pub_years: &[i16],
    benchmark_mask: Option<&[bool]>,
    config: &RcrConfig,
) -> Result<RcrResult> {
    let n = acr.len();
    if fcr.len() != n || pub_years.len() != n {
        return Err(ScisciError::InvalidInput(format!(
            "slice lengths must match: acr={}, fcr={}, pub_years={}",
            acr.len(),
            fcr.len(),
            pub_years.len()
        )));
    }
    if let Some(mask) = benchmark_mask {
        if mask.len() != n {
            return Err(ScisciError::InvalidInput(format!(
                "benchmark_mask length ({}) must equal acr length ({n})",
                mask.len()
            )));
        }
    }
    if config.regression == RcrRegression::BinnedMedianOls && config.num_bins == 0 {
        return Err(ScisciError::InvalidInput(
            "RcrConfig::num_bins must be >= 1".to_string(),
        ));
    }
    for (i, &a) in acr.iter().enumerate() {
        if a.is_infinite() || a < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "acr[{i}] must be non-negative and finite (or NaN for missing), got {a}"
            )));
        }
    }
    for (i, &f) in fcr.iter().enumerate() {
        if f.is_infinite() || f < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "fcr[{i}] must be non-negative and finite (or NaN for missing), got {f}"
            )));
        }
    }

    let mut ecr = vec![f64::NAN; n];
    let mut rcr = vec![f64::NAN; n];
    if n == 0 {
        return Ok(RcrResult { ecr, rcr });
    }

    // Group paper indices by publication year.
    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for (idx, &y) in pub_years.iter().enumerate() {
        if y == MISSING_YEAR {
            continue;
        }
        by_year.entry(y).or_default().push(idx);
    }

    let mut years_sorted: Vec<i16> = by_year.keys().copied().collect();
    years_sorted.sort_unstable();

    for y in years_sorted {
        let indices = &by_year[&y];
        let mut bench: Vec<(f64, f64)> = Vec::new();
        for &idx in indices {
            if benchmark_mask.is_some_and(|m| !m[idx]) {
                continue;
            }
            let a = acr[idx];
            let f = fcr[idx];
            if a.is_finite() && a >= 0.0 && f.is_finite() && f >= 0.0 {
                bench.push((f, a));
            }
        }
        if bench.is_empty() {
            continue;
        }

        // Fit ECR_0(p) = alpha + beta * FCR(p), falling back to median(ACR) when |B_y| < 2 or Var(FCR) == 0.
        let fitted = match config.regression {
            RcrRegression::Ols => fit_ols(&bench),
            RcrRegression::BinnedMedianOls => fit_binned_median_ols(&bench, config.num_bins),
            RcrRegression::QuantileMedian => fit_quantile_median(&bench),
        };

        let (mut alpha, mut beta) = match fitted {
            Some((a, b)) if a.is_finite() && b.is_finite() => (a, b),
            _ => {
                let mut acrs: Vec<f64> = bench.iter().map(|&(_, a)| a).collect();
                (median_in_place(&mut acrs), 0.0)
            }
        };

        // Post-fit calibration so median_{q in B_y}(ACR(q) / ECR(q)) == 1.0.
        if config.calibrate_median {
            let mut ratios: Vec<f64> = bench
                .iter()
                .filter_map(|&(f, a)| {
                    let pred = alpha + beta * f;
                    if pred.is_finite() && pred > 0.0 {
                        Some(a / pred)
                    } else {
                        None
                    }
                })
                .collect();
            if ratios.is_empty() {
                let mut acrs: Vec<f64> = bench.iter().map(|&(_, a)| a).collect();
                alpha = median_in_place(&mut acrs);
                beta = 0.0;
            } else {
                let scale = median_in_place(&mut ratios);
                if scale.is_finite() && scale > 0.0 {
                    alpha *= scale;
                    beta *= scale;
                }
            }
        }

        for &idx in indices {
            let a = acr[idx];
            let f = fcr[idx];
            if !a.is_finite() || a < 0.0 || !f.is_finite() || f < 0.0 {
                continue;
            }
            let e = alpha + beta * f;
            if e.is_finite() && e > 0.0 {
                ecr[idx] = e;
                rcr[idx] = a / e;
            }
        }
    }

    Ok(RcrResult { ecr, rcr })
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
    fn field_citation_rate_exact_2hop_unique_and_frequency_weighting() {
        // Papers 0 (focal), 1, 2, 3, 4 (co-cited articles), 5, 6, 7 (citing papers):
        //   - Paper 5 (2015) cites {0, 1, 2}
        //   - Paper 6 (2016) cites {0, 1, 3, 4} (where paper 4 has NaN JCR)
        //   - Paper 7 (2020) cites {0, 2, 3} (excluded when max_citing_year = Some(2018))
        // paper_jcr = [10.0, 2.0, 5.0, 8.0, NaN, 1.0, 1.0, 1.0]
        let out_refs = CsrGraph::from_edge_pairs(
            8,
            &[
                (5, 0),
                (5, 1),
                (5, 2),
                (6, 0),
                (6, 1),
                (6, 3),
                (6, 4),
                (7, 0),
                (7, 2),
                (7, 3),
            ],
            true,
        )
        .unwrap();
        let in_cites = out_refs.transpose();
        let jcr = [10.0, 2.0, 5.0, 8.0, f64::NAN, 1.0, 1.0, 1.0];
        let years = [2010i16, 2009, 2011, 2012, 2012, 2015, 2016, 2020];

        // Unique weighting (all years):
        //   N_co(0) = {1, 2, 3} (4 skipped because NaN, 0 excluded by default)
        //   FCR(0) = (2 + 5 + 8) / 3 = 5.0
        //   Incidences: 1(x2), 2(x2), 3(x2) => 6
        let res_u = field_citation_rate(
            &out_refs,
            &in_cites,
            &jcr,
            Some(&years),
            Some(&[0, 5]),
            &FcrConfig::default(),
        )
        .unwrap();
        assert_eq!(res_u.citing_count[0], 3);
        assert_eq!(res_u.cocited_count[0], 3);
        assert_eq!(res_u.cocitation_incidences[0], 6);
        assert_close(res_u.fcr[0], 5.0, 1e-12);
        // Uncited paper 5: NaN by default.
        assert_eq!(res_u.citing_count[1], 0);
        assert!(res_u.fcr[1].is_nan());

        // With max_citing_year = Some(2018): paper 7 is excluded!
        //   C(0) = {5, 6}: 5 cites {1, 2}, 6 cites {1, 3, 4(NaN)}
        //   Unique FCR = (2 + 5 + 8) / 3 = 5.0
        //   Frequency FCR = (2*2 + 5 + 8) / 4 = 17 / 4 = 4.25!
        let res_freq = field_citation_rate(
            &out_refs,
            &in_cites,
            &jcr,
            Some(&years),
            Some(&[0, 5]),
            &FcrConfig {
                weighting: CocitationWeighting::Frequency,
                max_citing_year: Some(2018),
                fallback_own_jcr: true,
                include_focal_paper: false,
            },
        )
        .unwrap();
        assert_eq!(res_freq.citing_count[0], 2);
        assert_eq!(res_freq.cocited_count[0], 3);
        assert_eq!(res_freq.cocitation_incidences[0], 4);
        assert_close(res_freq.fcr[0], 4.25, 1e-12);
        // Uncited paper 5 falls back to own JCR = 1.0.
        assert_close(res_freq.fcr[1], 1.0, 1e-12);

        // Dense vs Hash tracker exact parity on a 100-paper graph (exercises Rayon path).
        let n = 100usize;
        let mut edges = Vec::new();
        for u in 1..n as u32 {
            for v in u.saturating_sub(4)..u {
                edges.push((u, v));
            }
        }
        let g = CsrGraph::from_edge_pairs(n, &edges, true).unwrap();
        let gt = g.transpose();
        let rates: Vec<f64> = (0..n).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let par_fcr =
            field_citation_rate(&g, &gt, &rates, None, None, &FcrConfig::default()).unwrap();

        let mut hash_tracker = CociteTracker::Hash {
            seen: FxHashSet::default(),
        };
        for p in 0..n {
            let (hf, hcc, hco, hinc) = hash_tracker.evaluate_paper(
                p as NodeId,
                &g,
                &gt,
                &rates,
                None,
                &FcrConfig::default(),
            );
            assert_eq!(
                (
                    par_fcr.citing_count[p],
                    par_fcr.cocited_count[p],
                    par_fcr.cocitation_incidences[p]
                ),
                (hcc, hco, hinc)
            );
            if hf.is_nan() {
                assert!(par_fcr.fcr[p].is_nan());
            } else {
                assert_close(par_fcr.fcr[p], hf, 1e-12);
            }
        }
    }

    #[test]
    fn rcr_acr_calibration_and_regression_modes() {
        // Year 2015 cohort: 10 papers with exact linear ACR = 0.5 + 2.0 * FCR, except paper 9
        // is an extreme outlier (not affecting median calibration or QuantileMedian slope!).
        let fcr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut acr = [2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5, 18.5, 20.5];
        let years = [2015i16; 10];

        // Exact noiseless linear case: OLS, BinnedMedianOls, and QuantileMedian all give RCR == 1.0!
        for reg in [
            RcrRegression::Ols,
            RcrRegression::BinnedMedianOls,
            RcrRegression::QuantileMedian,
        ] {
            let res = relative_citation_ratio(
                &acr,
                &fcr,
                &years,
                None,
                &RcrConfig {
                    regression: reg,
                    num_bins: 5,
                    calibrate_median: true,
                },
            )
            .unwrap();
            for i in 0..10 {
                assert_close(res.ecr[i], acr[i], 1e-9);
                assert_close(res.rcr[i], 1.0, 1e-9);
            }
        }

        // Introduce extreme outlier on paper 9 (ACR = 200.5):
        // QuantileMedian recovers the exact line y = 0.5 + 2.0 * x, so papers 0..9 stay RCR = 1.0!
        acr[9] = 200.5;
        let res_l1 = relative_citation_ratio(
            &acr,
            &fcr,
            &years,
            None,
            &RcrConfig {
                regression: RcrRegression::QuantileMedian,
                num_bins: 5,
                calibrate_median: true,
            },
        )
        .unwrap();
        for &val in &res_l1.rcr[..9] {
            assert_close(val, 1.0, 1e-6);
        }
        assert_close(res_l1.rcr[9], 200.5 / 20.5, 1e-5);

        // Verify post-fit median calibration guarantees exact benchmark median RCR == 1.0 under OLS too.
        let res_ols = relative_citation_ratio(
            &acr,
            &fcr,
            &years,
            None,
            &RcrConfig {
                regression: RcrRegression::Ols,
                num_bins: 5,
                calibrate_median: true,
            },
        )
        .unwrap();
        let mut finite_rcr: Vec<f64> = res_ols
            .rcr
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .collect();
        assert_close(median_in_place(&mut finite_rcr), 1.0, 1e-12);

        // Article Citation Rate helper + min_age_years guard.
        let cites = [10u32, 6, 4, 8];
        let py = [2015i16, 2019, 2020, MISSING_YEAR];
        let acr_out = article_citation_rate(&cites, &py, 2020, 1).unwrap();
        assert_close(acr_out[0], 2.0, 1e-12); // 10 / 5
        assert_close(acr_out[1], 6.0, 1e-12); // 6 / 1
        assert!(acr_out[2].is_nan()); // age 0 < 1
        assert!(acr_out[3].is_nan()); // missing year

        // Edge case: Var(FCR) == 0 falls back to constant median ACR.
        let flat_fcr = [3.0, 3.0, 3.0];
        let flat_acr = [1.0, 4.0, 10.0];
        let flat_y = [2018i16; 3];
        let res_flat =
            relative_citation_ratio(&flat_acr, &flat_fcr, &flat_y, None, &RcrConfig::default())
                .unwrap();
        for i in 0..3 {
            assert_close(res_flat.ecr[i], 4.0, 1e-12);
            assert_close(res_flat.rcr[i], flat_acr[i] / 4.0, 1e-12);
        }
    }

    #[test]
    fn rcr_validation_errors() {
        let g = CsrGraph::empty(2, 2);
        assert!(
            field_citation_rate(&g, &g, &[-1.0, 1.0], None, None, &FcrConfig::default()).is_err()
        );
        assert!(field_citation_rate(
            &g,
            &g,
            &[f64::INFINITY, 1.0],
            None,
            None,
            &FcrConfig::default()
        )
        .is_err());
        assert!(field_citation_rate(
            &g,
            &g,
            &[1.0, 1.0],
            None,
            None,
            &FcrConfig {
                max_citing_year: Some(2020),
                ..Default::default()
            }
        )
        .is_err());
        assert!(article_citation_rate(&[1], &[2020], 2021, 0).is_err());
        assert!(
            relative_citation_ratio(&[-1.0], &[1.0], &[2020], None, &RcrConfig::default()).is_err()
        );
    }

    #[test]
    fn rcr_benchmark_mask_multiyear_and_include_focal_paper() {
        // Test include_focal_paper = true on paper 0 (jcr=10.0) cited by paper 2 which cites {0, 1(jcr=2.0)}.
        let out_refs = CsrGraph::from_edge_pairs(3, &[(2, 0), (2, 1)], true).unwrap();
        let in_cites = out_refs.transpose();
        let jcr = [10.0, 2.0, 1.0];
        let fcr_inc = field_citation_rate(
            &out_refs,
            &in_cites,
            &jcr,
            None,
            Some(&[0]),
            &FcrConfig {
                include_focal_paper: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fcr_inc.cocited_count[0], 2);
        assert_close(fcr_inc.fcr[0], 6.0, 1e-12);

        // Multi-year benchmark_mask test:
        // Year 2016: benchmark papers 0..4 follow exact ACR = 2 * FCR; non-benchmark paper 4 has
        // ACR = 20.0 at FCR = 5.0 (so ECR = 10.0, RCR = 2.0 without biasing the benchmark fit!).
        // Year 2017: benchmark papers 5..9 follow exact ACR = 1 + FCR.
        let fcr = [1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 4.0];
        let acr = [2.0, 4.0, 6.0, 8.0, 20.0, 2.0, 3.0, 4.0, 5.0];
        let years = [2016i16, 2016, 2016, 2016, 2016, 2017, 2017, 2017, 2017];
        let mask = [true, true, true, true, false, true, true, true, true];

        let res = relative_citation_ratio(
            &acr,
            &fcr,
            &years,
            Some(&mask),
            &RcrConfig {
                regression: RcrRegression::Ols,
                num_bins: 4,
                calibrate_median: true,
            },
        )
        .unwrap();
        for &val in &res.rcr[..4] {
            assert_close(val, 1.0, 1e-12);
        }
        assert_close(res.ecr[4], 10.0, 1e-12);
        assert_close(res.rcr[4], 2.0, 1e-12);
        for &val in &res.rcr[5..9] {
            assert_close(val, 1.0, 1e-12);
        }
    }
}
