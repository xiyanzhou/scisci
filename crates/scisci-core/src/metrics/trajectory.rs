//! Career and impact trajectory models:
//! - [`career_hotstreak`]: Exact 1D piecewise-step dynamic programming for hot-streak detection
//!   (Liu et al. 2018 *Nature*, 2021 *Nat. Commun.*).
//! - [`longterm_impact`]: Wang, Song & Barabasi (2013 *Science*) WSB citation-dynamics model
//!   solved via an analytical 3x3 Levenberg-Marquardt optimizer with multi-start initialization.
//! - [`yearly_productivity_trajectory`]: Continuous 2-segment piecewise-linear breakpoint fitting
//!   (Way, Morgan, Clauset & Larremore 2017 *PNAS*) via $O(1)$ prefix-sum closed-form least squares.

use std::f64::consts::FRAC_1_SQRT_2;

use rayon::prelude::*;

use crate::error::{Result, ScisciError};
use crate::metrics::validate_offsets;

// ============================================================================
// High-precision special functions (backed by libm)
// ============================================================================

/// Compile-time $1 / \sqrt{2\pi}$.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard error function $\operatorname{erf}(x)$ accurate to IEEE-754 `f64` precision.
#[cfg(test)]
#[inline]
pub(crate) fn erf_f64(x: f64) -> f64 {
    libm::erf(x)
}

/// Standard normal cumulative distribution function $\Phi(z) = \frac{1}{2}\operatorname{erfc}(-z / \sqrt{2})$.
///
/// Evaluates `libm::erfc` directly so the left tail preserves full relative accuracy without
/// catastrophic cancellation.
#[inline]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    0.5 * libm::erfc(-z * FRAC_1_SQRT_2)
}

/// Standard normal probability density function $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2 / 2}$.
#[inline]
fn norm_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

// ============================================================================
// 1. Career Hot Streak (Liu et al. 2018 Nature, 2021 Nat. Commun.)
// ============================================================================

/// Parameter count penalty $p(k)$ in the hot-streak L1-penalized objective
/// $J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PenaltyMode {
    /// Full parameter count (Liu et al. 2018): $p(k) = 1 + 3k$ (`1, 4, 7, ...`).
    #[default]
    Full,
    /// Streak-only count for $k \ge 1$: $p(0) = 1$, $p(k) = 3k$ (`1, 3, 6, ...`).
    StreakOnly,
}

impl PenaltyMode {
    #[inline]
    fn penalty(self, k: u8) -> f64 {
        match self {
            Self::Full => f64::from(1 + 3 * u32::from(k)),
            Self::StreakOnly => {
                if k == 0 {
                    1.0
                } else {
                    f64::from(3 * u32::from(k))
                }
            }
        }
    }
}

/// Configuration for [`career_hotstreak`] and [`compute_career_hotstreak`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotStreakConfig {
    /// Maximum number of disjoint streaks to consider ($k \in \{0, \dots, k_{\max}\}$). Default: `1`.
    pub max_k: u8,
    /// L1 regularization weight $\lambda \ge 0$ in $J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$.
    /// Default: `1.0`.
    pub l1_lambda: f64,
    /// Offset added before taking $\log_{10}(c_t + \text{log\_offset})$. Default: `1.0`.
    pub log_offset: f64,
    /// When `true`, enforce $\bar{y}_{S_j} > \bar{y}_{S_0}$ so cold valleys are not reported as
    /// hot streaks. Default: `false`.
    pub hot_only: bool,
    /// Penalty schedule $p(k)$. Default: [`PenaltyMode::Full`].
    pub penalty_mode: PenaltyMode,
    /// Whether a streak may start at smoothed index `0` (while still enforcing $|S_0| \ge 1$).
    /// Set to `false` to require $s_1 \ge 1$ so index `0` always stays in the baseline.
    /// Default: `true`.
    pub allow_start_at_zero: bool,
    /// Minimum moving-average window width $W_{\min}$ (Liu et al. 2018 uses `5`). Default: `5`.
    pub min_window: usize,
    /// Fraction of career length $N$ for window width $W = \max(W_{\min}, \lfloor f N \rfloor)$.
    /// Default: `0.1`.
    pub window_fraction: f64,
    /// Number of uniform baseline grid points evaluated for $k \ge 2$ parametric DP. Default: `33`.
    pub grid_points: usize,
}

impl Default for HotStreakConfig {
    fn default() -> Self {
        Self {
            max_k: 1,
            l1_lambda: 1.0,
            log_offset: 1.0,
            hot_only: false,
            penalty_mode: PenaltyMode::Full,
            allow_start_at_zero: true,
            min_window: 5,
            window_fraction: 0.1,
            grid_points: 33,
        }
    }
}

impl HotStreakConfig {
    fn validate(&self) -> Result<()> {
        if !self.l1_lambda.is_finite() || self.l1_lambda < 0.0 {
            return Err(ScisciError::InvalidInput(
                "l1_lambda must be finite and non-negative".to_string(),
            ));
        }
        if !self.log_offset.is_finite() || self.log_offset < 0.0 {
            return Err(ScisciError::InvalidInput(
                "log_offset must be finite and non-negative".to_string(),
            ));
        }
        if self.min_window == 0 {
            return Err(ScisciError::InvalidInput(
                "min_window must be >= 1".to_string(),
            ));
        }
        if !self.window_fraction.is_finite()
            || self.window_fraction < 0.0
            || self.window_fraction > 1.0
        {
            return Err(ScisciError::InvalidInput(
                "window_fraction must be in [0.0, 1.0]".to_string(),
            ));
        }
        if self.grid_points < 2 {
            return Err(ScisciError::InvalidInput(
                "grid_points must be >= 2".to_string(),
            ));
        }
        Ok(())
    }
}

/// A single detected hot streak segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotStreakSegment {
    /// Mean smoothed log-impact within the streak ($\gamma_j$).
    pub gamma: f64,
    /// Inclusive start index in the author's sorted career ($s_j + \lfloor W / 2 \rfloor$).
    pub start: u32,
    /// Inclusive end index in the author's sorted career ($e_j + \lfloor W / 2 \rfloor$).
    pub end: u32,
    /// Inclusive start index in the smoothed moving-average series ($s_j$).
    pub smoothed_start: u32,
    /// Inclusive end index in the smoothed moving-average series ($e_j$).
    pub smoothed_end: u32,
}

/// Result of hot-streak detection for one author.
#[derive(Debug, Clone, PartialEq)]
pub struct HotStreakResult {
    /// Selected optimal number of streaks $k \in [0, k_{\max}]$.
    pub streak_count: u8,
    /// Shared baseline impact $\gamma_0$ outside all streaks (`NaN` if the author has no papers).
    pub baseline: f64,
    /// Chronologically ordered disjoint streaks (length == `streak_count`).
    pub streaks: Vec<HotStreakSegment>,
    /// Residual root-SSE $\sqrt{\text{SSE}_k^*}$ at the selected $k$.
    pub error: f64,
    /// Penalized objective $J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$ at the selected $k$.
    pub objective: f64,
    /// Moving-average smoothing window width $W$ (`0` if $N < W_{\min}$).
    pub window_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DpChoice {
    None,
    Skip(u8),
    Take { s: u32, prev_g: u8 },
}

#[derive(Debug, Clone)]
struct PartitionFit {
    sse: f64,
    baseline: f64,
    segments: Vec<(usize, usize)>,
}

#[derive(Default)]
struct DpScratch {
    dp: Vec<f64>,
    choice: Vec<DpChoice>,
    best1_any_w: Vec<f64>,
    best1_any_seg: Vec<(u32, u32)>,
    best1_gap_w: Vec<f64>,
    best1_gap_seg: Vec<(u32, u32)>,
}

/// Reusable DP buffers avoiding per-author allocations in batch mode.
#[derive(Default)]
struct HotStreakWorkspace {
    sorted_idx: Vec<usize>,
    log_series: Vec<f64>,
    smoothed: Vec<f64>,
    p1: Vec<f64>,
    inv_len: Vec<f64>,
    dp_scratch: DpScratch,
    sorted_z: Vec<f64>,
    candidates: Vec<f64>,
    seen_bases: Vec<f64>,
}

/// Ensure `inv_len[l] == 1.0 / (l as f64)` for all `1 <= l <= m`.
#[inline]
fn ensure_inv_len(inv_len: &mut Vec<f64>, m: usize) {
    if inv_len.len() <= m {
        let old = inv_len.len();
        inv_len.reserve(m + 1 - old);
        if old == 0 {
            inv_len.push(0.0);
        }
        for l in inv_len.len()..=m {
            inv_len.push(1.0 / (l as f64));
        }
    }
}

/// Evaluate exact SSE for a candidate set of sorted disjoint inclusive intervals `segs`
/// on a centered series (`p1`, `total_sq`, length `m`).
///
/// Returns `Some((sse, shifted_baseline))` if feasible (honoring `hot_only` and $|S_0| \ge 1$).
#[inline]
fn eval_partition_exact(
    m: usize,
    p1: &[f64],
    inv_len: &[f64],
    total_sq: f64,
    segs: &[(usize, usize)],
    hot_only: bool,
) -> Option<(f64, f64)> {
    let mut cov_n: usize = 0;
    let mut cov_sum = 0.0_f64;
    let mut seg_sq_reduction = 0.0_f64;
    for &(s, e) in segs {
        let len = e - s + 1;
        cov_n += len;
        let seg_sum = p1[e + 1] - p1[s];
        cov_sum += seg_sum;
        seg_sq_reduction += (seg_sum * seg_sum) * inv_len[len];
    }
    if cov_n >= m {
        return None;
    }
    let n0 = m - cov_n;
    let sum0 = p1[m] - cov_sum;
    let mean0 = sum0 * inv_len[n0];
    if hot_only {
        for &(s, e) in segs {
            let len = e - s + 1;
            let mean_j = (p1[e + 1] - p1[s]) * inv_len[len];
            if mean_j <= mean0 {
                return None;
            }
        }
    }
    let sse = (total_sq - (sum0 * sum0) * inv_len[n0] - seg_sq_reduction).max(0.0);
    Some((sse, mean0))
}

/// Exact $O(M^2)$ solver for $k = 1$ streak.
fn solve_k1_exact(
    m: usize,
    p1: &[f64],
    inv_len: &[f64],
    total_sq: f64,
    min_s: usize,
    hot_only: bool,
) -> Option<(f64, f64, (usize, usize))> {
    if m < 3 {
        return None;
    }
    let total_sum = p1[m];
    let mut best_sse = f64::INFINITY;
    let mut best_base = 0.0_f64;
    let mut best_seg = (0_usize, 0_usize);
    let mut found = false;

    for s in min_s..m.saturating_sub(1) {
        let p1_s = p1[s];
        for e in (s + 1)..m {
            let len = e - s + 1;
            if len >= m {
                continue; // must leave |S_0| >= 1
            }
            let sum_seg = p1[e + 1] - p1_s;
            let n0 = m - len;
            let sum0 = total_sum - sum_seg;
            let inv_l = inv_len[len];
            let inv_n0 = inv_len[n0];
            let mean_seg = sum_seg * inv_l;
            let mean0 = sum0 * inv_n0;
            if hot_only && mean_seg <= mean0 {
                continue;
            }
            let sse = (total_sq - (sum0 * sum0) * inv_n0 - (sum_seg * sum_seg) * inv_l).max(0.0);
            if sse < best_sse {
                best_sse = sse;
                best_base = mean0;
                best_seg = (s, e);
                found = true;
            }
        }
    }

    if found {
        Some((best_sse, best_base, best_seg))
    } else {
        None
    }
}

/// Exact specialized $O(M^2)$ solver for $k = 2$ disjoint streaks at fixed shifted baseline `g0`.
///
/// Equivalent to [`solve_dp_fixed_gamma0`] with `k == 2`, avoiding `DpChoice` table writes and
/// backtracking by maintaining prefix maxima `best1_any[t]` (any valid first streak in `0..=t`)
/// and `best1_gap[t]` (any valid first streak in `0..=t` leaving at least one uncovered element
/// in `0..=t`).
fn solve_k2_fixed_gamma0(
    m: usize,
    p1: &[f64],
    inv_len: &[f64],
    g0: f64,
    config: &HotStreakConfig,
    scratch: &mut DpScratch,
    out_segs: &mut Vec<(usize, usize)>,
) -> bool {
    out_segs.clear();
    let min_s = usize::from(!config.allow_start_at_zero);
    let hot_only = config.hot_only;
    if m < min_s + 4 + usize::from(config.allow_start_at_zero) {
        return false;
    }

    // First streak always ends at t <= m - 3 (since s2 <= m - 2 requires e1 <= s2 - 1 <= m - 3).
    let max_e1 = m - 3;
    let prefix_len = max_e1 + 1;
    scratch.best1_any_w.clear();
    scratch.best1_any_w.resize(prefix_len, f64::NEG_INFINITY);
    scratch.best1_any_seg.clear();
    scratch.best1_any_seg.resize(prefix_len, (0, 0));
    scratch.best1_gap_w.clear();
    scratch.best1_gap_w.resize(prefix_len, f64::NEG_INFINITY);
    scratch.best1_gap_seg.clear();
    scratch.best1_gap_seg.resize(prefix_len, (0, 0));

    let any_w = &mut scratch.best1_any_w;
    let any_seg = &mut scratch.best1_any_seg;
    let gap_w = &mut scratch.best1_gap_w;
    let gap_seg = &mut scratch.best1_gap_seg;

    let mut cur_any_w = f64::NEG_INFINITY;
    let mut cur_any_seg = (0_u32, 0_u32);
    let mut cur_gap_w = f64::NEG_INFINITY;
    let mut cur_gap_seg = (0_u32, 0_u32);

    for t in (min_s + 1)..=max_e1 {
        // Skipping position t turns any valid streak in 0..=(t - 1) into a gapped prefix for 0..=t.
        if cur_any_w > cur_gap_w {
            cur_gap_w = cur_any_w;
            cur_gap_seg = cur_any_seg;
        }

        let p1_t1 = p1[t + 1];
        let t_u32 = t as u32;
        for (s1, &p1_s1) in p1.iter().enumerate().take(t).skip(min_s) {
            let len = t + 1 - s1;
            let mean = (p1_t1 - p1_s1) * inv_len[len];
            if hot_only && mean <= g0 {
                continue;
            }
            let diff = mean - g0;
            let w = (len as f64) * diff * diff;
            if w > cur_any_w {
                cur_any_w = w;
                cur_any_seg = (s1 as u32, t_u32);
            }
            if s1 > 0 && w > cur_gap_w {
                cur_gap_w = w;
                cur_gap_seg = (s1 as u32, t_u32);
            }
        }
        any_w[t] = cur_any_w;
        any_seg[t] = cur_any_seg;
        gap_w[t] = cur_gap_w;
        gap_seg[t] = cur_gap_seg;
    }

    let mut best_total = f64::NEG_INFINITY;
    let mut best_pair = ((0_u32, 0_u32), (0_u32, 0_u32));

    let last_idx = m - 1;
    let p1_m = p1[m];
    for s2 in (min_s + 2)..last_idx {
        let w1_any = any_w[s2 - 1];
        if !w1_any.is_finite() {
            continue;
        }
        let p1_s2 = p1[s2];
        let s2_u32 = s2 as u32;

        // Interior endings e2 < m - 1 automatically leave index m - 1 uncovered.
        let mut best_w2_int = f64::NEG_INFINITY;
        let mut best_e2_int = 0_u32;
        for e2 in (s2 + 1)..last_idx {
            let len = e2 + 1 - s2;
            let mean = (p1[e2 + 1] - p1_s2) * inv_len[len];
            if hot_only && mean <= g0 {
                continue;
            }
            let diff = mean - g0;
            let w2 = (len as f64) * diff * diff;
            if w2 > best_w2_int {
                best_w2_int = w2;
                best_e2_int = e2 as u32;
            }
        }
        if best_w2_int.is_finite() {
            let cand = w1_any + best_w2_int;
            if cand > best_total {
                best_total = cand;
                best_pair = (any_seg[s2 - 1], (s2_u32, best_e2_int));
            }
        }

        // Terminal ending e2 == m - 1 requires an uncovered element inside 0..=(s2 - 1).
        let w1_gap = gap_w[s2 - 1];
        if w1_gap.is_finite() {
            let len = m - s2;
            let mean = (p1_m - p1_s2) * inv_len[len];
            if !hot_only || mean > g0 {
                let diff = mean - g0;
                let w2 = (len as f64) * diff * diff;
                let cand = w1_gap + w2;
                if cand > best_total {
                    best_total = cand;
                    best_pair = (gap_seg[s2 - 1], (s2_u32, last_idx as u32));
                }
            }
        }
    }

    if !best_total.is_finite() {
        return false;
    }
    out_segs.push((best_pair.0 .0 as usize, best_pair.0 .1 as usize));
    out_segs.push((best_pair.1 .0 as usize, best_pair.1 .1 as usize));
    true
}

/// Run exact $O(k M^2)$ 1D DP for fixed shifted baseline `g0`, tracking $|S_0| \ge 1$ via a 1-bit
/// gap flag (`g = 0`: prefix `0..=t` completely covered; `g = 1`: at least one uncovered element).
#[allow(clippy::too_many_arguments)]
fn solve_dp_fixed_gamma0(
    m: usize,
    k: usize,
    p1: &[f64],
    inv_len: &[f64],
    g0: f64,
    config: &HotStreakConfig,
    scratch: &mut DpScratch,
    out_segs: &mut Vec<(usize, usize)>,
) -> bool {
    let min_s = usize::from(!config.allow_start_at_zero);
    let hot_only = config.hot_only;
    let dp = &mut scratch.dp;
    let choice = &mut scratch.choice;
    out_segs.clear();
    let stride_j = m * 2;
    let total_states = (k + 1) * stride_j;
    dp.clear();
    dp.resize(total_states, f64::NEG_INFINITY);
    choice.clear();
    choice.resize(total_states, DpChoice::None);

    // Base case j = 0: every prefix 0..=t has t+1 >= 1 uncovered elements (g = 1).
    for t in 0..m {
        dp[t * 2 + 1] = 0.0;
        choice[t * 2 + 1] = DpChoice::Skip(1);
    }

    for j in 1..=k {
        let cur_row = j * stride_j;
        let prev_row = (j - 1) * stride_j;
        for t in 0..m {
            let cur_idx = cur_row + t * 2;

            // Transition 1: skip position t (uncovered -> g = 1).
            if t > 0 {
                let prev_t_idx = cur_row + (t - 1) * 2;
                let v0 = dp[prev_t_idx];
                let v1 = dp[prev_t_idx + 1];
                if v1 >= v0 && v1.is_finite() {
                    dp[cur_idx + 1] = v1;
                    choice[cur_idx + 1] = DpChoice::Skip(1);
                } else if v0.is_finite() {
                    dp[cur_idx + 1] = v0;
                    choice[cur_idx + 1] = DpChoice::Skip(0);
                }
            }

            // Transition 2: end j-th streak at t starting at s (length >= 2).
            let s_start = if j == 1 {
                min_s
            } else {
                min_s.max(2 * (j - 1))
            };
            if t <= s_start {
                continue;
            }
            let p1_t1 = p1[t + 1];
            for (s, &p1_s) in p1.iter().enumerate().take(t).skip(s_start) {
                let len_us = t + 1 - s;
                let mean_se = (p1_t1 - p1_s) * inv_len[len_us];
                if hot_only && mean_se <= g0 {
                    continue;
                }
                let diff = mean_se - g0;
                let w = (len_us as f64) * diff * diff;

                if s == 0 {
                    if j == 1 && w > dp[cur_idx] {
                        dp[cur_idx] = w;
                        choice[cur_idx] = DpChoice::Take { s: 0, prev_g: 0 };
                    }
                } else {
                    let prev_idx = prev_row + (s - 1) * 2;
                    let p0 = dp[prev_idx];
                    if p0.is_finite() {
                        let cand0 = p0 + w;
                        if cand0 > dp[cur_idx] {
                            dp[cur_idx] = cand0;
                            choice[cur_idx] = DpChoice::Take {
                                s: s as u32,
                                prev_g: 0,
                            };
                        }
                    }
                    let p1_val = dp[prev_idx + 1];
                    if p1_val.is_finite() {
                        let cand1 = p1_val + w;
                        if cand1 > dp[cur_idx + 1] {
                            dp[cur_idx + 1] = cand1;
                            choice[cur_idx + 1] = DpChoice::Take {
                                s: s as u32,
                                prev_g: 1,
                            };
                        }
                    }
                }
            }
        }
    }

    let final_idx = k * stride_j + (m - 1) * 2 + 1;
    if !dp[final_idx].is_finite() {
        return false;
    }

    let mut cur_j = k;
    let mut cur_t = m - 1;
    let mut cur_g: usize = 1;
    while cur_j > 0 {
        let ch = choice[cur_j * stride_j + cur_t * 2 + cur_g];
        match ch {
            DpChoice::Skip(pg) => {
                if cur_t == 0 {
                    return false;
                }
                cur_t -= 1;
                cur_g = pg as usize;
            }
            DpChoice::Take { s, prev_g } => {
                let s_us = s as usize;
                out_segs.push((s_us, cur_t));
                cur_j -= 1;
                cur_g = prev_g as usize;
                if s_us == 0 {
                    break;
                }
                cur_t = s_us - 1;
            }
            DpChoice::None => return false,
        }
    }
    out_segs.reverse();
    out_segs.len() == k
}

/// Dispatch fixed-baseline DP to the specialized `k == 2` solver or general `k >= 3` DP.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_fixed_gamma0(
    m: usize,
    k: usize,
    p1: &[f64],
    inv_len: &[f64],
    g0: f64,
    config: &HotStreakConfig,
    scratch: &mut DpScratch,
    out_segs: &mut Vec<(usize, usize)>,
) -> bool {
    if k == 2 {
        solve_k2_fixed_gamma0(m, p1, inv_len, g0, config, scratch, out_segs)
    } else {
        solve_dp_fixed_gamma0(m, k, p1, inv_len, g0, config, scratch, out_segs)
    }
}

/// Solve optimal $k \ge 2$ disjoint streaks with shared baseline $\gamma_0$ via parametric DP
/// over a combined uniform + quantile grid with adaptive breakpoint subdivision and fixed-point
/// alternating refinement ($\gamma_0 \leftarrow \bar{y}_{S_0}$).
fn solve_k_general(
    m: usize,
    k: usize,
    total_sq: f64,
    prev_baseline_hint: Option<f64>,
    config: &HotStreakConfig,
    ws: &mut HotStreakWorkspace,
) -> Option<PartitionFit> {
    let min_s = usize::from(!config.allow_start_at_zero);
    let min_required = min_s + 2 * k + usize::from(config.allow_start_at_zero);
    if m < min_required {
        return None;
    }

    ensure_inv_len(&mut ws.inv_len, m);

    // Build sorted centered values to determine [z_min, z_max] and quantile seeds.
    ws.sorted_z.clear();
    ws.sorted_z.reserve(m);
    for t in 0..m {
        ws.sorted_z.push(ws.p1[t + 1] - ws.p1[t]);
    }
    ws.sorted_z.sort_unstable_by(f64::total_cmp);
    let z_min = ws.sorted_z[0];
    let z_max = ws.sorted_z[m - 1];

    ws.candidates.clear();
    if (z_max - z_min).abs() <= 1e-15 {
        ws.candidates.push(0.0);
    } else {
        let g_pts = config.grid_points;
        for i in 0..g_pts {
            let frac = (i as f64) / ((g_pts - 1) as f64);
            ws.candidates.push(z_min + frac * (z_max - z_min));
        }
        // Include individual data values (if small) or 16 quantiles + overall mean + hint.
        if m <= 32 {
            ws.candidates.extend_from_slice(&ws.sorted_z);
        } else {
            for q in 1..16 {
                let idx = (q * (m - 1)) / 16;
                ws.candidates.push(ws.sorted_z[idx]);
            }
        }
        ws.candidates.push(0.0);
        if let Some(hint) = prev_baseline_hint {
            ws.candidates.push(hint);
        }
        ws.candidates.sort_unstable_by(f64::total_cmp);
        ws.candidates.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
    }

    let mut best_sse = f64::INFINITY;
    let mut best_base = 0.0_f64;
    let mut best_segs: Vec<(usize, usize)> = Vec::new();

    let mut seg_buf: Vec<(usize, usize)> = Vec::with_capacity(k);
    let mut prev_grid_segs: Vec<(usize, usize)> = Vec::new();
    let mut prev_g0 = f64::NAN;
    let mut midpoints: Vec<f64> = Vec::new();
    ws.seen_bases.clear();

    let p1 = &ws.p1;
    let inv_len = &ws.inv_len;
    let dp_scratch = &mut ws.dp_scratch;
    let seen_bases = &mut ws.seen_bases;

    let mut eval_and_refine = |start_g0: f64,
                               skip_if_same_as: Option<&[(usize, usize)]>,
                               seg_buf: &mut Vec<(usize, usize)>,
                               best_sse: &mut f64,
                               best_base: &mut f64,
                               best_segs: &mut Vec<(usize, usize)>|
     -> Option<Vec<(usize, usize)>> {
        let mut g0 = start_g0;
        let mut initial_partition: Option<Vec<(usize, usize)>> = None;
        for iter in 0..8 {
            if !solve_fixed_gamma0(m, k, p1, inv_len, g0, config, dp_scratch, seg_buf) {
                break;
            }
            if iter == 0 {
                if let Some(prev_p) = skip_if_same_as {
                    if seg_buf.as_slice() == prev_p {
                        return Some(prev_p.to_vec());
                    }
                }
                initial_partition = Some(seg_buf.clone());
            }
            let next_g0 = if let Some((sse, true_base)) =
                eval_partition_exact(m, p1, inv_len, total_sq, seg_buf, config.hot_only)
            {
                if sse < *best_sse {
                    *best_sse = sse;
                    *best_base = true_base;
                    best_segs.clear();
                    best_segs.extend_from_slice(seg_buf);
                }
                if (true_base - g0).abs() <= 1e-12 {
                    break;
                }
                true_base
            } else {
                // When hot_only filtered out an off-target trial partition, still try its baseline once.
                let mut cov_n = 0_usize;
                let mut cov_sum = 0.0_f64;
                for &(s, e) in seg_buf.iter() {
                    cov_n += e - s + 1;
                    cov_sum += p1[e + 1] - p1[s];
                }
                if cov_n < m {
                    let cand_g0 = (p1[m] - cov_sum) * inv_len[m - cov_n];
                    if (cand_g0 - g0).abs() <= 1e-12 {
                        break;
                    }
                    cand_g0
                } else {
                    break;
                }
            };
            // Deduplicate fixed-point refinement chains: a baseline already solved in this
            // call produces the exact same DP partition and fixed-point trajectory.
            if seen_bases.iter().any(|&b| (b - next_g0).abs() <= 1e-12) {
                break;
            }
            seen_bases.push(next_g0);
            g0 = next_g0;
        }
        initial_partition
    };

    for &g0 in &ws.candidates {
        let prev_ref = (!prev_grid_segs.is_empty()).then_some(prev_grid_segs.as_slice());
        let part = eval_and_refine(
            g0,
            prev_ref,
            &mut seg_buf,
            &mut best_sse,
            &mut best_base,
            &mut best_segs,
        );
        if let Some(p) = part {
            if prev_g0.is_finite() && p != prev_grid_segs {
                midpoints.push(0.5 * (prev_g0 + g0));
            }
            prev_grid_segs = p;
            prev_g0 = g0;
        }
    }

    // One adaptive subdivision pass at intervals where the DP partition changed.
    for &mid in &midpoints {
        let _ = eval_and_refine(
            mid,
            None,
            &mut seg_buf,
            &mut best_sse,
            &mut best_base,
            &mut best_segs,
        );
    }

    if best_segs.len() == k {
        Some(PartitionFit {
            sse: best_sse,
            baseline: best_base,
            segments: best_segs,
        })
    } else {
        None
    }
}

fn solve_hotstreak_from_log_series(
    config: &HotStreakConfig,
    ws: &mut HotStreakWorkspace,
) -> HotStreakResult {
    let n = ws.log_series.len();
    if n == 0 {
        return HotStreakResult {
            streak_count: 0,
            baseline: f64::NAN,
            streaks: Vec::new(),
            error: 0.0,
            objective: config.penalty_mode.penalty(0) * config.l1_lambda,
            window_size: 0,
        };
    }

    let w = config
        .min_window
        .max(((n as f64) * config.window_fraction).floor() as usize);
    if n < w {
        let mean_x = ws.log_series.iter().sum::<f64>() / (n as f64);
        let sse_x: f64 = ws.log_series.iter().map(|&v| (v - mean_x).powi(2)).sum();
        let err = sse_x.sqrt();
        return HotStreakResult {
            streak_count: 0,
            baseline: mean_x,
            streaks: Vec::new(),
            error: err,
            objective: err + config.penalty_mode.penalty(0) * config.l1_lambda,
            window_size: 0,
        };
    }

    // Valid centered moving average of length M = N - W + 1.
    let m = n - w + 1;
    ws.smoothed.clear();
    ws.smoothed.reserve(m);
    let mut win_sum: f64 = ws.log_series[..w].iter().sum();
    let inv_w = 1.0 / (w as f64);
    ws.smoothed.push(win_sum * inv_w);
    for i in w..n {
        win_sum += ws.log_series[i] - ws.log_series[i - w];
        ws.smoothed.push(win_sum * inv_w);
    }

    // Center smoothed series around its mean to eliminate catastrophic cancellation in prefix sums.
    ensure_inv_len(&mut ws.inv_len, m);
    let mean_y = ws.smoothed.iter().sum::<f64>() * ws.inv_len[m];
    ws.p1.clear();
    ws.p1.reserve(m + 1);
    ws.p1.push(0.0);
    let mut s1 = 0.0_f64;
    let mut total_sq = 0.0_f64;
    for &y in &ws.smoothed {
        let z = y - mean_y;
        s1 += z;
        total_sq += z * z;
        ws.p1.push(s1);
    }

    // k = 0 solution (constant baseline over all M points).
    let sse0 = total_sq.max(0.0);
    let err0 = sse0.sqrt();
    let mut best_k: u8 = 0;
    let mut best_err = err0;
    let mut best_obj = err0 + config.penalty_mode.penalty(0) * config.l1_lambda;
    let mut best_base_shifted = 0.0_f64;
    let mut best_segs: Vec<(usize, usize)> = Vec::new();
    let mut prev_base_hint = Some(0.0_f64);

    let min_s = usize::from(!config.allow_start_at_zero);

    for k in 1..=config.max_k {
        let cand = if k == 1 {
            solve_k1_exact(m, &ws.p1, &ws.inv_len, total_sq, min_s, config.hot_only).map(
                |(sse, base, seg)| PartitionFit {
                    sse,
                    baseline: base,
                    segments: vec![seg],
                },
            )
        } else {
            solve_k_general(m, k as usize, total_sq, prev_base_hint, config, ws)
        };

        if let Some(fit_k) = cand {
            prev_base_hint = Some(fit_k.baseline);
            let err_k = fit_k.sse.sqrt();
            let obj_k = err_k + config.penalty_mode.penalty(k) * config.l1_lambda;
            // Prefer smaller k on tie (<=).
            if obj_k + 1e-12 < best_obj {
                best_k = k;
                best_err = err_k;
                best_obj = obj_k;
                best_base_shifted = fit_k.baseline;
                best_segs = fit_k.segments;
            }
        }
    }

    let half_w = (w / 2) as u32;
    let streaks = best_segs
        .into_iter()
        .map(|(s, e)| {
            let gamma = mean_y + (ws.p1[e + 1] - ws.p1[s]) * ws.inv_len[e - s + 1];
            HotStreakSegment {
                gamma,
                start: (s as u32) + half_w,
                end: (e as u32) + half_w,
                smoothed_start: s as u32,
                smoothed_end: e as u32,
            }
        })
        .collect();

    HotStreakResult {
        streak_count: best_k,
        baseline: mean_y + best_base_shifted,
        streaks,
        error: best_err,
        objective: best_obj,
        window_size: w as u32,
    }
}

/// Detect career hot streaks on an already chronologically ordered citation series.
pub fn career_hotstreak_from_series(
    citations_ordered: &[f64],
    config: &HotStreakConfig,
) -> Result<HotStreakResult> {
    config.validate()?;
    let mut ws = HotStreakWorkspace::default();
    ws.log_series.reserve(citations_ordered.len());
    for &c in citations_ordered {
        let shifted = c + config.log_offset;
        if !shifted.is_finite() || shifted <= 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "citation + log_offset must be strictly positive and finite, got {shifted}"
            )));
        }
        ws.log_series.push(shifted.log10());
    }
    Ok(solve_hotstreak_from_log_series(config, &mut ws))
}

/// Detect career hot streaks for a single author after sorting papers deterministically
/// by `(year, paper_id)`.
pub fn career_hotstreak(
    years: &[i16],
    paper_ids: &[u32],
    citations: &[f64],
    config: &HotStreakConfig,
) -> Result<HotStreakResult> {
    config.validate()?;
    let n = years.len();
    if paper_ids.len() != n || citations.len() != n {
        return Err(ScisciError::InvalidInput(
            "years, paper_ids, and citations must have identical lengths".to_string(),
        ));
    }
    let mut ws = HotStreakWorkspace::default();
    career_hotstreak_with_ws(years, paper_ids, citations, config, &mut ws)
}

fn career_hotstreak_with_ws(
    years: &[i16],
    paper_ids: &[u32],
    citations: &[f64],
    config: &HotStreakConfig,
    ws: &mut HotStreakWorkspace,
) -> Result<HotStreakResult> {
    let n = years.len();
    ws.sorted_idx.clear();
    ws.sorted_idx.extend(0..n);
    ws.sorted_idx
        .sort_unstable_by_key(|&i| (years[i], paper_ids[i]));

    ws.log_series.clear();
    ws.log_series.reserve(n);
    for &idx in &ws.sorted_idx {
        let shifted = citations[idx] + config.log_offset;
        if !shifted.is_finite() || shifted <= 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "citation + log_offset must be strictly positive and finite, got {shifted}"
            )));
        }
        ws.log_series.push(shifted.log10());
    }
    Ok(solve_hotstreak_from_log_series(config, ws))
}

/// Batch compute career hot streaks across CSR-grouped authors in parallel via Rayon.
///
/// Author `a` owns papers `offsets[a]..offsets[a + 1]` in `years`, `paper_ids`, and `citations`.
pub fn compute_career_hotstreak(
    offsets: &[u64],
    years: &[i16],
    paper_ids: &[u32],
    citations: &[f64],
    config: &HotStreakConfig,
) -> Result<Vec<HotStreakResult>> {
    config.validate()?;
    let n_rows = years.len();
    if paper_ids.len() != n_rows || citations.len() != n_rows {
        return Err(ScisciError::InvalidInput(
            "years, paper_ids, and citations must have identical lengths".to_string(),
        ));
    }
    let n_authors = validate_offsets(offsets, n_rows)?;
    if n_authors == 0 {
        return Ok(Vec::new());
    }

    (0..n_authors)
        .into_par_iter()
        .map_init(HotStreakWorkspace::default, |ws, a| {
            let start = offsets[a] as usize;
            let end = offsets[a + 1] as usize;
            career_hotstreak_with_ws(
                &years[start..end],
                &paper_ids[start..end],
                &citations[start..end],
                config,
                ws,
            )
        })
        .collect()
}

// ============================================================================
// 2. WSB Long-Term Impact Model (Wang, Song & Barabasi 2013 Science)
// ============================================================================

/// Configuration for fitting the Wang, Song & Barabasi (2013 *Science*) WSB citation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WsbConfig {
    /// Global average number of references parameter $m$ (default: `30.0`).
    pub m: f64,
    /// Minimum total citations required to attempt a fit (default: `10`).
    pub min_citations: u32,
    /// Minimum distinct positive time points required to attempt a fit (default: `3`).
    pub min_time_points: usize,
    /// Offset added to integer year differences $t = (y_{\text{cite}} - y_{\text{pub}}) + \text{offset}$
    /// so same-year citations have strictly positive elapsed time (default: `0.5`).
    pub time_offset: f64,
    /// Maximum Levenberg-Marquardt iterations per start (default: `200`).
    pub max_iter: usize,
    /// Relative SSE tolerance for convergence (default: `1e-10`).
    pub ftol: f64,
    /// Parameter step infinity-norm tolerance for convergence (default: `1e-10`).
    pub xtol: f64,
    /// Upper bound on $\lambda$ to prevent overflow in $e^\lambda$ (default: `20.0`).
    pub max_lambda: f64,
    /// Lower bound on $\sigma$ (default: `1e-3`).
    pub min_sigma: f64,
    /// Upper bound on $\sigma$ (default: `20.0`).
    pub max_sigma: f64,
}

impl Default for WsbConfig {
    fn default() -> Self {
        Self {
            m: 30.0,
            min_citations: 10,
            min_time_points: 3,
            time_offset: 0.5,
            max_iter: 200,
            ftol: 1e-10,
            xtol: 1e-10,
            max_lambda: 20.0,
            min_sigma: 1e-3,
            max_sigma: 20.0,
        }
    }
}

impl WsbConfig {
    fn validate(&self) -> Result<()> {
        if !self.m.is_finite() || self.m <= 0.0 {
            return Err(ScisciError::InvalidInput(
                "WSB parameter m must be strictly positive and finite".to_string(),
            ));
        }
        if self.min_time_points < 3 {
            return Err(ScisciError::InvalidInput(
                "WSB min_time_points must be >= 3".to_string(),
            ));
        }
        if !self.time_offset.is_finite() || self.time_offset < 0.0 {
            return Err(ScisciError::InvalidInput(
                "WSB time_offset must be finite and non-negative".to_string(),
            ));
        }
        if !self.max_lambda.is_finite() || self.max_lambda <= 0.0 {
            return Err(ScisciError::InvalidInput(
                "WSB max_lambda must be strictly positive and finite".to_string(),
            ));
        }
        if !self.min_sigma.is_finite()
            || !self.max_sigma.is_finite()
            || self.min_sigma <= 0.0
            || self.min_sigma >= self.max_sigma
        {
            return Err(ScisciError::InvalidInput(
                "WSB sigma bounds must satisfy 0 < min_sigma < max_sigma".to_string(),
            ));
        }
        Ok(())
    }
}

/// Fitted WSB model parameters for a single publication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WsbResult {
    /// Relative fitness $\lambda > 0$.
    pub lambda: Option<f64>,
    /// Immediacy parameter $\mu \in \mathbb{R}$.
    pub mu: Option<f64>,
    /// Longevity parameter $\sigma > 0$.
    pub sigma: Option<f64>,
    /// Ultimate impact $c_\infty = m (e^\lambda - 1)$.
    pub c_inf: Option<f64>,
    /// Residual sum of squares at the fitted parameters.
    pub sse: Option<f64>,
    /// Whether Levenberg-Marquardt met convergence tolerances.
    pub converged: bool,
}

impl WsbResult {
    #[inline]
    fn empty() -> Self {
        Self {
            lambda: None,
            mu: None,
            sigma: None,
            c_inf: None,
            sse: None,
            converged: false,
        }
    }
}

/// Evaluate WSB cumulative citation count $c(t; \lambda, \mu, \sigma) = m(\exp(\lambda \Phi((\ln t - \mu)/\sigma)) - 1)$.
#[inline]
pub fn wsb_predict(t: f64, lambda: f64, mu: f64, sigma: f64, m: f64) -> f64 {
    if t <= 0.0 || !t.is_finite() {
        return 0.0;
    }
    let z = (t.ln() - mu) / sigma;
    m * ((lambda * norm_cdf(z)).exp() - 1.0)
}

/// Solve a 3x3 linear system $A x = b$ via Gaussian elimination with partial pivoting.
#[inline]
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs < 1e-18 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..3 {
            let factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for c in (col + 1)..3 {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = [0.0_f64; 3];
    for r in (0..3).rev() {
        let mut sum = b[r];
        for c in (r + 1)..3 {
            sum -= a[r][c] * x[c];
        }
        let val = sum / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

#[derive(Default)]
struct WsbLmBufs {
    z: Vec<f64>,
    phi: Vec<f64>,
    ek: Vec<f64>,
    cand_z: Vec<f64>,
    cand_phi: Vec<f64>,
    cand_ek: Vec<f64>,
}

/// Evaluate WSB SSE at `theta` while caching `(z, phi, ek = m * exp(lambda * phi))` into
/// reusable buffers so accepted LM iterations avoid recomputing `norm_cdf` and `exp`.
#[inline]
fn wsb_eval_cached(
    ln_t: &[f64],
    cum_c: &[f64],
    theta: [f64; 3],
    m: f64,
    z_out: &mut Vec<f64>,
    phi_out: &mut Vec<f64>,
    ek_out: &mut Vec<f64>,
) -> f64 {
    let lambda = theta[0].exp();
    let mu = theta[1];
    let inv_sigma = (-theta[2]).exp();
    z_out.clear();
    phi_out.clear();
    ek_out.clear();
    let mut sse = 0.0_f64;
    for (&lt, &obs) in ln_t.iter().zip(cum_c.iter()) {
        let z = (lt - mu) * inv_sigma;
        let phi = norm_cdf(z);
        let ek = m * (lambda * phi).exp();
        let r = (ek - m) - obs;
        sse += r * r;
        z_out.push(z);
        phi_out.push(phi);
        ek_out.push(ek);
    }
    sse
}

/// Run analytical 3x3 Levenberg-Marquardt in log-parameterized space
/// $\theta = (\ln \lambda, \mu, \ln \sigma)$.
fn lm_wsb_single_start(
    ln_t: &[f64],
    cum_c: &[f64],
    init: [f64; 3],
    bounds_lo: [f64; 3],
    bounds_hi: [f64; 3],
    config: &WsbConfig,
    bufs: &mut WsbLmBufs,
) -> ([f64; 3], f64, bool) {
    let mut theta = [
        init[0].clamp(bounds_lo[0], bounds_hi[0]),
        init[1].clamp(bounds_lo[1], bounds_hi[1]),
        init[2].clamp(bounds_lo[2], bounds_hi[2]),
    ];
    let mut sse = wsb_eval_cached(
        ln_t,
        cum_c,
        theta,
        config.m,
        &mut bufs.z,
        &mut bufs.phi,
        &mut bufs.ek,
    );
    if !sse.is_finite() {
        return (theta, f64::INFINITY, false);
    }
    let mut damping = 1e-3_f64;
    let mut nu = 2.0_f64;
    let mut converged = false;

    for _ in 0..config.max_iter {
        let lambda = theta[0].exp();
        let inv_sigma = (-theta[2]).exp();

        let mut h = [[0.0_f64; 3]; 3];
        let mut g = [0.0_f64; 3];
        for i in 0..ln_t.len() {
            let z = bufs.z[i];
            let phi = bufs.phi[i];
            let ek = bufs.ek[i];
            let pdf = norm_pdf(z);
            let r = (ek - config.m) - cum_c[i];

            let j0 = ek * lambda * phi;
            let common = -ek * lambda * pdf;
            let j1 = common * inv_sigma;
            let j2 = common * z;
            let j = [j0, j1, j2];

            for r_i in 0..3 {
                g[r_i] += j[r_i] * r;
                for c_i in r_i..3 {
                    h[r_i][c_i] += j[r_i] * j[c_i];
                }
            }
        }
        h[1][0] = h[0][1];
        h[2][0] = h[0][2];
        h[2][1] = h[1][2];

        // Check projected gradient convergence.
        let mut grad_inf = 0.0_f64;
        for i in 0..3 {
            let at_lo = theta[i] <= bounds_lo[i] + 1e-15 && g[i] > 0.0;
            let at_hi = theta[i] >= bounds_hi[i] - 1e-15 && g[i] < 0.0;
            if !at_lo && !at_hi {
                grad_inf = grad_inf.max(g[i].abs());
            }
        }
        if grad_inf < 1e-11 || sse <= 1e-24 {
            converged = true;
            break;
        }

        let mut accepted = false;
        let diag_scales = [h[0][0].max(1e-6), h[1][1].max(1e-6), h[2][2].max(1e-6)];
        for _ in 0..20 {
            let mut h_damped = h;
            for (i, row) in h_damped.iter_mut().enumerate() {
                row[i] += damping * diag_scales[i];
            }
            let rhs = [-g[0], -g[1], -g[2]];
            let Some(step) = solve_3x3(h_damped, rhs) else {
                damping = (damping * 10.0).min(1e12);
                if damping >= 1e12 {
                    break;
                }
                continue;
            };

            let cand = [
                (theta[0] + step[0]).clamp(bounds_lo[0], bounds_hi[0]),
                (theta[1] + step[1]).clamp(bounds_lo[1], bounds_hi[1]),
                (theta[2] + step[2]).clamp(bounds_lo[2], bounds_hi[2]),
            ];
            let step_inf = (cand[0] - theta[0])
                .abs()
                .max((cand[1] - theta[1]).abs())
                .max((cand[2] - theta[2]).abs());
            if step_inf <= 1e-15 {
                if damping < 1e6 {
                    converged = true;
                }
                break;
            }

            let cand_sse = wsb_eval_cached(
                ln_t,
                cum_c,
                cand,
                config.m,
                &mut bufs.cand_z,
                &mut bufs.cand_phi,
                &mut bufs.cand_ek,
            );
            let improves = cand_sse.is_finite() && cand_sse < sse;
            let plateau_converged =
                cand_sse.is_finite() && cand_sse == sse && step_inf < config.xtol.max(1e-6);
            if improves || plateau_converged {
                let actual_red = sse - cand_sse;
                let rel_improv = actual_red / sse.max(1e-12);
                // Nielsen gain-ratio damping update avoids reject-accept ping-pong along curved ridges.
                let pred_red = (0..3)
                    .map(|i| step[i] * (damping * diag_scales[i] * step[i] - g[i]))
                    .sum::<f64>();
                let rho = if pred_red > 1e-30 {
                    actual_red / pred_red
                } else {
                    1.0
                };
                let scale = (1.0 - (2.0 * rho - 1.0).powi(3)).clamp(1.0 / 3.0, 2.0);
                damping = (damping * scale).clamp(1e-12, 1e12);
                nu = 2.0;

                theta = cand;
                sse = cand_sse;
                std::mem::swap(&mut bufs.z, &mut bufs.cand_z);
                std::mem::swap(&mut bufs.phi, &mut bufs.cand_phi);
                std::mem::swap(&mut bufs.ek, &mut bufs.cand_ek);
                accepted = true;
                if plateau_converged || rel_improv < config.ftol || step_inf < config.xtol {
                    converged = true;
                }
                break;
            }
            damping = (damping * nu).min(1e12);
            nu = (nu * 2.0).min(64.0);
            if damping >= 1e12 {
                break;
            }
        }

        if converged || !accepted {
            break;
        }
    }

    (theta, sse, converged)
}

fn fit_wsb_from_log_t(
    ln_t: &[f64],
    cum_c: &[f64],
    config: &WsbConfig,
    bufs: &mut WsbLmBufs,
) -> WsbResult {
    let n = ln_t.len();
    if n < config.min_time_points {
        return WsbResult::empty();
    }
    let c_max = cum_c.iter().copied().fold(0.0_f64, f64::max);
    if c_max < f64::from(config.min_citations) {
        return WsbResult::empty();
    }

    let mean_lt = ln_t.iter().sum::<f64>() / (n as f64);
    let var_lt = ln_t.iter().map(|&v| (v - mean_lt).powi(2)).sum::<f64>() / (n as f64);
    let std_lt = var_lt.sqrt().max(0.5);
    let lt_min = ln_t.iter().copied().fold(f64::INFINITY, f64::min);
    let lt_max = ln_t.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let lam_obs = (1.0 + c_max / config.m).ln().clamp(1e-4, config.max_lambda);
    // Estimate inflection time where ln(1 + C(t)/m) crosses 0.5 * lam_obs.
    let half_target = 0.5 * lam_obs;
    let mut mu_half = mean_lt;
    for (&lt, &c) in ln_t.iter().zip(cum_c.iter()) {
        if (1.0 + c / config.m).ln() >= half_target {
            mu_half = lt;
            break;
        }
    }

    let bounds_lo = [
        1e-6_f64.ln(),
        (lt_min - 10.0).min(-10.0),
        config.min_sigma.ln(),
    ];
    let bounds_hi = [
        config.max_lambda.ln(),
        (lt_max + 10.0).max(20.0),
        config.max_sigma.ln(),
    ];

    let starts: [[f64; 3]; 5] = [
        // 1. Spec data-driven seed
        [lam_obs.ln(), mean_lt, std_lt.ln()],
        // 2. Inflection / half-max seed
        [(lam_obs * 1.1).ln(), mu_half, 0.8_f64.ln()],
        // 3. Still-growing / late-peak seed
        [
            (lam_obs * 1.5).min(config.max_lambda * 0.9).ln(),
            lt_max,
            1.2_f64.ln(),
        ],
        // 4. Early-peak / sharp rise seed
        [
            lam_obs.ln(),
            lt_min + 0.25 * (lt_max - lt_min),
            0.5_f64.ln(),
        ],
        // 5. Literature prior seed
        [lam_obs.max(0.5).ln(), 1.5, 0.0],
    ];

    let mut best_theta = starts[0];
    let mut best_sse = f64::INFINITY;
    let mut best_conv = false;

    for &init in &starts {
        let (theta, sse, conv) =
            lm_wsb_single_start(ln_t, cum_c, init, bounds_lo, bounds_hi, config, bufs);
        let same_basin = best_conv
            && conv
            && (sse - best_sse).abs() <= 1e-6 * best_sse.max(1.0)
            && (theta[0] - best_theta[0])
                .abs()
                .max((theta[1] - best_theta[1]).abs())
                .max((theta[2] - best_theta[2]).abs())
                <= 1e-3;
        if sse < best_sse {
            best_theta = theta;
            best_sse = sse;
            best_conv = conv;
            if best_sse <= 1e-18 && best_conv {
                break;
            }
        }
        if same_basin {
            break;
        }
    }

    if !best_sse.is_finite() {
        return WsbResult::empty();
    }

    let lambda = best_theta[0].exp();
    let mu = best_theta[1];
    let sigma = best_theta[2].exp();
    let c_inf = config.m * (lambda.exp() - 1.0);
    WsbResult {
        lambda: Some(lambda),
        mu: Some(mu),
        sigma: Some(sigma),
        c_inf: Some(c_inf),
        sse: Some(best_sse),
        converged: best_conv,
    }
}

/// Fit the WSB model directly to sorted positive elapsed times `times` ($t_k > 0$)
/// and corresponding cumulative citation counts `cum_citations` ($C(t_k) \ge 0$).
pub fn fit_wsb_curve(
    times: &[f64],
    cum_citations: &[f64],
    config: &WsbConfig,
) -> Result<WsbResult> {
    config.validate()?;
    if times.len() != cum_citations.len() {
        return Err(ScisciError::InvalidInput(
            "times and cum_citations must have identical lengths".to_string(),
        ));
    }
    let mut ln_t = Vec::with_capacity(times.len());
    let mut cum_c = Vec::with_capacity(cum_citations.len());
    for (&t, &c) in times.iter().zip(cum_citations.iter()) {
        if !t.is_finite() || !c.is_finite() || c < 0.0 {
            return Err(ScisciError::InvalidInput(
                "times and cum_citations must be finite with non-negative counts".to_string(),
            ));
        }
        if t > 0.0 {
            ln_t.push(t.ln());
            cum_c.push(c);
        }
    }
    let mut bufs = WsbLmBufs::default();
    Ok(fit_wsb_from_log_t(&ln_t, &cum_c, config, &mut bufs))
}

#[derive(Default)]
struct WsbScratch {
    sorted_years: Vec<i16>,
    ln_t: Vec<f64>,
    cum_c: Vec<f64>,
    lm_bufs: WsbLmBufs,
}

fn longterm_impact_with_scratch(
    pub_year: i16,
    citing_years: &[i16],
    config: &WsbConfig,
    scratch: &mut WsbScratch,
) -> WsbResult {
    scratch.sorted_years.clear();
    for &cy in citing_years {
        if cy >= pub_year {
            scratch.sorted_years.push(cy);
        }
    }
    if scratch.sorted_years.len() < config.min_citations as usize {
        return WsbResult::empty();
    }
    scratch.sorted_years.sort_unstable();

    scratch.ln_t.clear();
    scratch.cum_c.clear();
    let mut cum: u64 = 0;
    let mut i = 0;
    let total = scratch.sorted_years.len();
    while i < total {
        let y = scratch.sorted_years[i];
        let mut j = i + 1;
        while j < total && scratch.sorted_years[j] == y {
            j += 1;
        }
        cum += (j - i) as u64;
        let t = (f64::from(i32::from(y) - i32::from(pub_year))) + config.time_offset;
        if t > 0.0 {
            scratch.ln_t.push(t.ln());
            scratch.cum_c.push(cum as f64);
        }
        i = j;
    }

    fit_wsb_from_log_t(&scratch.ln_t, &scratch.cum_c, config, &mut scratch.lm_bufs)
}

/// Fit the WSB long-term impact model for a single publication given its `pub_year`
/// and raw `citing_years`.
pub fn longterm_impact_single(
    pub_year: i16,
    citing_years: &[i16],
    config: &WsbConfig,
) -> Result<WsbResult> {
    config.validate()?;
    let mut scratch = WsbScratch::default();
    Ok(longterm_impact_with_scratch(
        pub_year,
        citing_years,
        config,
        &mut scratch,
    ))
}

/// Batch fit the WSB long-term impact model across publications in parallel via Rayon.
///
/// Publication `i` has publication year `pub_years[i]` and citing years
/// `citing_years[offsets[i]..offsets[i + 1]]`.
pub fn longterm_impact(
    pub_years: &[i16],
    offsets: &[u64],
    citing_years: &[i16],
    config: &WsbConfig,
) -> Result<Vec<WsbResult>> {
    config.validate()?;
    let n_papers = validate_offsets(offsets, citing_years.len())?;
    if pub_years.len() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "pub_years length ({}) does not match offsets entity count ({})",
            pub_years.len(),
            n_papers
        )));
    }
    if n_papers == 0 {
        return Ok(Vec::new());
    }

    let results = (0..n_papers)
        .into_par_iter()
        .map_init(WsbScratch::default, |scratch, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            longterm_impact_with_scratch(pub_years[i], &citing_years[start..end], config, scratch)
        })
        .collect();
    Ok(results)
}

// ============================================================================
// 3. Yearly Productivity Trajectory (Way, Morgan, Clauset & Larremore 2017 PNAS)
// ============================================================================

/// Fitted continuous 2-segment piecewise-linear model:
/// $$\hat{y}(x) = \begin{cases} b + m_1(x - t_{\text{break}}) & x \le t_{\text{break}} \\ b + m_2(x - t_{\text{break}}) & x > t_{\text{break}} \end{cases}$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiecewiseLinearResult {
    /// Breakpoint location $t_{\text{break}}$ (in original x / year coordinates).
    pub t_break: f64,
    /// Predicted value at the breakpoint $b = \hat{y}(t_{\text{break}})$.
    pub b: f64,
    /// Left-segment slope $m_1$ ($x \le t_{\text{break}}$).
    pub m1: f64,
    /// Right-segment slope $m_2$ ($x > t_{\text{break}}$).
    pub m2: f64,
    /// Residual sum of squares $\sum_i (y_i - \hat{y}(x_i))^2$.
    pub rss: f64,
}

impl PiecewiseLinearResult {
    /// Predict $\hat{y}(x)$ at any coordinate `x`.
    #[inline]
    pub fn predict(&self, x: f64) -> f64 {
        let dx = x - self.t_break;
        if dx <= 0.0 {
            self.b + self.m1 * dx
        } else {
            self.b + self.m2 * dx
        }
    }
}

#[derive(Default)]
struct TrajectoryPrefix {
    x: Vec<f64>,
    y: Vec<f64>,
    px: Vec<f64>,
    px2: Vec<f64>,
    py: Vec<f64>,
    pxy: Vec<f64>,
    py2: Vec<f64>,
    pairs: Vec<(f64, f64)>,
}

/// Evaluate exact $O(1)$ optimal `(b_shifted, m1, m2, rss)` for fixed shifted breakpoint `t`
/// with left partition `0..=k` and right partition `k+1..n`.
#[inline]
fn eval_piecewise_at_t(
    k: usize,
    t: f64,
    n: usize,
    pref: &TrajectoryPrefix,
) -> Option<(f64, f64, f64, f64)> {
    let split = k + 1;
    let n_l = split as f64;
    let n_r = (n - split) as f64;
    let n_f = n as f64;

    let x_l = pref.px[split];
    let x2_l = pref.px2[split];
    let y_l = pref.py[split];
    let xy_l = pref.pxy[split];

    let x_r = pref.px[n] - x_l;
    let x2_r = pref.px2[n] - x2_l;
    let y_r = pref.py[n] - y_l;
    let xy_r = pref.pxy[n] - xy_l;

    let su_l = x_l - n_l * t;
    let suu_l = (x2_l - 2.0 * t * x_l + n_l * t * t).max(0.0);
    let suy_l = xy_l - t * y_l;

    let su_r = x_r - n_r * t;
    let suu_r = (x2_r - 2.0 * t * x_r + n_r * t * t).max(0.0);
    let suy_r = xy_r - t * y_r;

    let sy = pref.py[n];
    let sy2 = pref.py2[n];

    if suu_l <= 1e-15 || suu_r <= 1e-15 {
        return None;
    }

    let denom = n_f - (su_l * su_l) / suu_l - (su_r * su_r) / suu_r;
    if denom <= 1e-14 {
        return None;
    }
    let rhs_b = sy - (su_l * suy_l) / suu_l - (su_r * suy_r) / suu_r;
    let b = rhs_b / denom;
    let m1 = (suy_l - su_l * b) / suu_l;
    let m2 = (suy_r - su_r * b) / suu_r;
    let rss = (sy2 - (b * sy + m1 * suy_l + m2 * suy_r)).max(0.0);
    if !rss.is_finite() {
        return None;
    }
    Some((b, m1, m2, rss))
}

/// 1D Brent's minimization of `f` on `[a, b]` (parabolic interpolation with golden-section fallback).
fn brent_minimize<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, f: F) -> (f64, f64) {
    const GOLDEN: f64 = 0.381_966_011_250_105_1; // (3 - sqrt(5)) / 2
    const TOL: f64 = 1e-11;
    let mut x = a + GOLDEN * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..64 {
        let xm = 0.5 * (a + b);
        let tol1 = TOL * x.abs() + 1e-12;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = GOLDEN * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

fn fit_piecewise_linear_with_buf(
    years: &[i16],
    counts: &[f64],
    fill_missing_years: bool,
    pref: &mut TrajectoryPrefix,
) -> Option<PiecewiseLinearResult> {
    if years.is_empty() {
        return None;
    }

    pref.pairs.clear();
    if fill_missing_years {
        // Aggregate counts per unique year, then dense-fill [min_year..=max_year] with 0.0.
        let mut tmp: Vec<(i16, f64)> = years
            .iter()
            .zip(counts.iter())
            .filter(|(_, &y)| y.is_finite())
            .map(|(&yr, &c)| (yr, c))
            .collect();
        if tmp.is_empty() {
            return None;
        }
        tmp.sort_unstable_by_key(|&(yr, _)| yr);
        let min_y = tmp[0].0;
        let max_y = tmp[tmp.len() - 1].0;
        let span = (i32::from(max_y) - i32::from(min_y) + 1) as usize;
        if span < 4 {
            return None;
        }
        pref.pairs.reserve(span);
        let mut idx = 0;
        for yr_i32 in i32::from(min_y)..=i32::from(max_y) {
            let yr = yr_i32 as i16;
            let mut sum = 0.0_f64;
            while idx < tmp.len() && tmp[idx].0 == yr {
                sum += tmp[idx].1;
                idx += 1;
            }
            pref.pairs.push((f64::from(yr), sum));
        }
    } else {
        pref.pairs.reserve(years.len());
        for (&yr, &c) in years.iter().zip(counts.iter()) {
            if c.is_finite() {
                pref.pairs.push((f64::from(yr), c));
            }
        }
        pref.pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }

    let n = pref.pairs.len();
    if n < 4 {
        return None;
    }
    let x0 = pref.pairs[0].0;
    let x_last = pref.pairs[n - 1].0;
    if (x_last - x0).abs() <= 1e-15 {
        return None;
    }

    let mean_y = pref.pairs.iter().map(|p| p.1).sum::<f64>() / (n as f64);

    pref.x.clear();
    pref.y.clear();
    pref.px.clear();
    pref.px2.clear();
    pref.py.clear();
    pref.pxy.clear();
    pref.py2.clear();

    pref.x.reserve(n);
    pref.y.reserve(n);
    pref.px.reserve(n + 1);
    pref.px2.reserve(n + 1);
    pref.py.reserve(n + 1);
    pref.pxy.reserve(n + 1);
    pref.py2.reserve(n + 1);

    pref.px.push(0.0);
    pref.px2.push(0.0);
    pref.py.push(0.0);
    pref.pxy.push(0.0);
    pref.py2.push(0.0);

    let (mut sx, mut sx2, mut sy, mut sxy, mut sy2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(xv, yv) in &pref.pairs {
        let xs = xv - x0;
        let ys = yv - mean_y;
        pref.x.push(xs);
        pref.y.push(ys);
        sx += xs;
        sx2 += xs * xs;
        sy += ys;
        sxy += xs * ys;
        sy2 += ys * ys;
        pref.px.push(sx);
        pref.px2.push(sx2);
        pref.py.push(sy);
        pref.pxy.push(sxy);
        pref.py2.push(sy2);
    }

    let mut best_rss = f64::INFINITY;
    let mut best_t = 0.0_f64;
    let mut best_b = 0.0_f64;
    let mut best_m1 = 0.0_f64;
    let mut best_m2 = 0.0_f64;

    let mut consider = |k: usize, t: f64| {
        if let Some((b, m1, m2, rss)) = eval_piecewise_at_t(k, t, n, pref) {
            if rss < best_rss {
                best_rss = rss;
                best_t = t;
                best_b = b;
                best_m1 = m1;
                best_m2 = m2;
            }
        }
    };

    // Sweep all interior intervals [x_k, x_{k+1}] for k in 1..=(n - 3),
    // leaving at least 2 points on each side so m1 and m2 are identifiable.
    for k in 1..=(n - 3) {
        let a = pref.x[k];
        let b_end = pref.x[k + 1];
        consider(k, a);
        consider(k, b_end);

        if b_end - a <= 1e-15 {
            continue;
        }

        // Check if unconstrained 2-line OLS intersection lies inside [a, b_end].
        let split = k + 1;
        let nl = split as f64;
        let nr = (n - split) as f64;
        let xl = pref.px[split];
        let x2l = pref.px2[split];
        let yl = pref.py[split];
        let xyl = pref.pxy[split];

        let xr = pref.px[n] - xl;
        let x2r = pref.px2[n] - x2l;
        let yr = pref.py[n] - yl;
        let xyr = pref.pxy[n] - xyl;

        let var_xl = nl * x2l - xl * xl;
        let var_xr = nr * x2r - xr * xr;
        let mut intersection_hit = false;
        if var_xl > 1e-14 && var_xr > 1e-14 {
            let m1_u = (nl * xyl - xl * yl) / var_xl;
            let a1_u = (yl - m1_u * xl) / nl;
            let m2_u = (nr * xyr - xr * yr) / var_xr;
            let a2_u = (yr - m2_u * xr) / nr;
            let dm = m1_u - m2_u;
            if dm.abs() > 1e-14 {
                let x_star = (a2_u - a1_u) / dm;
                if x_star >= a && x_star <= b_end {
                    consider(k, x_star);
                    intersection_hit = true;
                }
            }
        }

        if !intersection_hit {
            let (t_opt, _) = brent_minimize(a, b_end, |t| {
                eval_piecewise_at_t(k, t, n, pref)
                    .map(|(_, _, _, r)| r)
                    .unwrap_or(f64::INFINITY)
            });
            consider(k, t_opt);
        }
    }

    if !best_rss.is_finite() {
        // Fallback: single OLS line across all points (e.g., degenerate repeated x's).
        let n_f = n as f64;
        let denom = n_f * pref.px2[n] - pref.px[n] * pref.px[n];
        if denom <= 1e-15 {
            return None;
        }
        let m = (n_f * pref.pxy[n] - pref.px[n] * pref.py[n]) / denom;
        let t_mid = 0.5 * (pref.x[0] + pref.x[n - 1]);
        let b_mid = (pref.py[n] - m * pref.px[n]) / n_f + m * t_mid;
        best_t = t_mid;
        best_b = b_mid;
        best_m1 = m;
        best_m2 = m;
    }

    let result_t = x0 + best_t;
    let result_b = mean_y + best_b;
    // Recompute exact RSS directly in original coordinates for guaranteed non-negativity.
    let mut exact_rss = 0.0_f64;
    for &(xv, yv) in &pref.pairs {
        let dx = xv - result_t;
        let pred = if dx <= 0.0 {
            result_b + best_m1 * dx
        } else {
            result_b + best_m2 * dx
        };
        let r = yv - pred;
        exact_rss += r * r;
    }

    Some(PiecewiseLinearResult {
        t_break: result_t,
        b: result_b,
        m1: best_m1,
        m2: best_m2,
        rss: exact_rss,
    })
}

/// Fit a continuous 2-segment piecewise-linear productivity trajectory for a single author.
///
/// Returns `None` if fewer than 4 points are available or if all years are identical.
pub fn yearly_productivity_trajectory_single(
    years: &[i16],
    counts: &[f64],
    fill_missing_years: bool,
) -> Result<Option<PiecewiseLinearResult>> {
    if years.len() != counts.len() {
        return Err(ScisciError::InvalidInput(
            "years and counts must have identical lengths".to_string(),
        ));
    }
    let mut pref = TrajectoryPrefix::default();
    Ok(fit_piecewise_linear_with_buf(
        years,
        counts,
        fill_missing_years,
        &mut pref,
    ))
}

/// Batch fit continuous 2-segment piecewise-linear trajectories across CSR-grouped authors
/// in parallel via Rayon.
///
/// Author `a` owns `(years[offsets[a]..offsets[a+1]], counts[offsets[a]..offsets[a+1]])`.
pub fn yearly_productivity_trajectory(
    offsets: &[u64],
    years: &[i16],
    counts: &[f64],
    fill_missing_years: bool,
) -> Result<Vec<Option<PiecewiseLinearResult>>> {
    if years.len() != counts.len() {
        return Err(ScisciError::InvalidInput(
            "years and counts must have identical lengths".to_string(),
        ));
    }
    let n_authors = validate_offsets(offsets, years.len())?;
    if n_authors == 0 {
        return Ok(Vec::new());
    }

    let results = (0..n_authors)
        .into_par_iter()
        .map_init(TrajectoryPrefix::default, |pref, a| {
            let start = offsets[a] as usize;
            let end = offsets[a + 1] as usize;
            fit_piecewise_linear_with_buf(
                &years[start..end],
                &counts[start..end],
                fill_missing_years,
                pref,
            )
        })
        .collect();
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    /// Reference O(M^4) brute-force solver for k = 2 streaks used exclusively to verify
    /// exact mathematical equivalence of our O(k M^2) dynamic programming solver.
    fn brute_force_k2_sse(
        smoothed: &[f64],
        allow_start_at_zero: bool,
        hot_only: bool,
    ) -> Option<(f64, Vec<(usize, usize)>)> {
        let m = smoothed.len();
        let min_s = usize::from(!allow_start_at_zero);
        let mut best_sse = f64::INFINITY;
        let mut best_segs = Vec::new();
        for s1 in min_s..m {
            for e1 in (s1 + 1)..m {
                for s2 in (e1 + 1)..m {
                    for e2 in (s2 + 1)..m {
                        let len1 = e1 - s1 + 1;
                        let len2 = e2 - s2 + 1;
                        if len1 + len2 >= m {
                            continue;
                        }
                        let mut sum1 = 0.0;
                        let mut sum2 = 0.0;
                        let mut sum0 = 0.0;
                        for (t, &v) in smoothed.iter().enumerate() {
                            if t >= s1 && t <= e1 {
                                sum1 += v;
                            } else if t >= s2 && t <= e2 {
                                sum2 += v;
                            } else {
                                sum0 += v;
                            }
                        }
                        let n0 = (m - len1 - len2) as f64;
                        let m0 = sum0 / n0;
                        let m1 = sum1 / (len1 as f64);
                        let m2 = sum2 / (len2 as f64);
                        if hot_only && (m1 <= m0 || m2 <= m0) {
                            continue;
                        }
                        let mut sse = 0.0;
                        for (t, &v) in smoothed.iter().enumerate() {
                            let target = if t >= s1 && t <= e1 {
                                m1
                            } else if t >= s2 && t <= e2 {
                                m2
                            } else {
                                m0
                            };
                            sse += (v - target).powi(2);
                        }
                        if sse < best_sse {
                            best_sse = sse;
                            best_segs = vec![(s1, e1), (s2, e2)];
                        }
                    }
                }
            }
        }
        if best_segs.is_empty() {
            None
        } else {
            Some((best_sse, best_segs))
        }
    }

    #[test]
    fn test_erf_and_norm_cdf_precision() {
        // Known high-precision reference values
        assert!(approx_eq(erf_f64(0.0), 0.0, 1e-15));
        assert!(approx_eq(erf_f64(0.5), 0.520_499_877_813_046_5, 1e-14));
        assert!(approx_eq(erf_f64(1.0), 0.842_700_792_949_714_9, 1e-14));
        assert!(approx_eq(erf_f64(2.0), 0.995_322_265_018_952_7, 1e-14));
        assert!(approx_eq(erf_f64(2.5), 0.999_593_047_982_555, 1e-14));
        assert!(approx_eq(erf_f64(-1.0), -0.842_700_792_949_714_9, 1e-14));

        assert!(approx_eq(norm_cdf(0.0), 0.5, 1e-15));
        assert!(approx_eq(norm_cdf(1.959_963_984_540_054), 0.975, 1e-14));
        assert!(approx_eq(norm_cdf(-1.959_963_984_540_054), 0.025, 1e-14));
        // Tail accuracy check: Phi(-6) ~= 9.86587645037694e-10
        let tail = norm_cdf(-6.0);
        assert!((tail - 9.865_876_450_376_94e-10).abs() / 9.865_876_450_376_94e-10 < 1e-12);
    }

    #[test]
    fn test_hotstreak_single_and_double_detection() {
        // Single strong hot streak in the middle of a 30-paper career.
        let mut cites = vec![2.0_f64; 30];
        for c in &mut cites[10..18] {
            *c = 500.0;
        }
        let cfg = HotStreakConfig {
            max_k: 2,
            l1_lambda: 0.5,
            ..Default::default()
        };
        let res = career_hotstreak_from_series(&cites, &cfg).unwrap();
        assert_eq!(res.streak_count, 1);
        assert_eq!(res.streaks.len(), 1);
        assert!(res.streaks[0].gamma > res.baseline + 1.5);

        // Two well-separated hot streaks in a 40-paper career.
        let mut cites2 = vec![1.0_f64; 40];
        for c in &mut cites2[6..13] {
            *c = 400.0;
        }
        for c in &mut cites2[26..33] {
            *c = 600.0;
        }
        let cfg2 = HotStreakConfig {
            max_k: 2,
            l1_lambda: 0.2,
            ..Default::default()
        };
        let res2 = career_hotstreak_from_series(&cites2, &cfg2).unwrap();
        assert_eq!(res2.streak_count, 2);
        assert_eq!(res2.streaks.len(), 2);
        assert!(res2.streaks[0].end < res2.streaks[1].start);
    }

    #[test]
    fn test_hotstreak_dp_exact_equivalence_to_bruteforce() {
        // Deterministic pseudo-random series tested across both boundary modes and hot_only modes.
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_f64 = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64) / ((1_u64 << 53) as f64)
        };

        for case in 0..24 {
            let m = 9 + (case % 10); // lengths 9..18
            let mut smoothed = Vec::with_capacity(m);
            for t in 0..m {
                let mut v = next_f64() * 2.0;
                if case % 3 == 0 && (t == 2 || t == 3 || t == 7 || t == 8) {
                    v += 3.5;
                }
                smoothed.push(v);
            }

            let mean_y = smoothed.iter().sum::<f64>() / (m as f64);
            let mut ws = HotStreakWorkspace::default();
            ws.p1.push(0.0);
            let mut s1 = 0.0;
            let mut total_sq = 0.0;
            for &y in &smoothed {
                let z = y - mean_y;
                s1 += z;
                total_sq += z * z;
                ws.p1.push(s1);
            }

            for &allow_zero in &[true, false] {
                for &hot_only in &[false, true] {
                    let cfg = HotStreakConfig {
                        max_k: 2,
                        l1_lambda: 0.0,
                        allow_start_at_zero: allow_zero,
                        hot_only,
                        grid_points: 33,
                        ..Default::default()
                    };
                    let bf = brute_force_k2_sse(&smoothed, allow_zero, hot_only);
                    let dp = solve_k_general(m, 2, total_sq, Some(0.0), &cfg, &mut ws);
                    match (bf, dp) {
                        (None, None) => {}
                        (Some((bf_sse, _)), Some(dp_fit)) => {
                            let dp_sse = dp_fit.sse;
                            assert!(
                                (bf_sse - dp_sse).abs() <= 1e-9,
                                "mismatch on case={case} m={m} allow_zero={allow_zero} hot_only={hot_only}: bf={bf_sse} dp={dp_sse}"
                            );
                        }
                        (bf_res, dp_res) => {
                            panic!("feasibility mismatch case={case}: bf={bf_res:?} dp={dp_res:?}")
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_hotstreak_edge_cases_and_batch() {
        let cfg = HotStreakConfig::default();
        // Empty career
        let empty = career_hotstreak_from_series(&[], &cfg).unwrap();
        assert_eq!(empty.streak_count, 0);
        assert!(empty.baseline.is_nan());

        // Short career (< min_window = 5)
        let short = career_hotstreak_from_series(&[1.0, 2.0, 3.0], &cfg).unwrap();
        assert_eq!(short.streak_count, 0);
        assert_eq!(short.window_size, 0);

        // Constant series -> k = 0 even with lambda = 0 (prefer smaller k on tie)
        let cfg_zero = HotStreakConfig {
            max_k: 2,
            l1_lambda: 0.0,
            ..Default::default()
        };
        let constant = career_hotstreak_from_series(&[10.0; 20], &cfg_zero).unwrap();
        assert_eq!(constant.streak_count, 0);
        assert!(approx_eq(constant.error, 0.0, 1e-12));

        // Batch Rayon check with unsorted years and same-year tie-break by paper_id
        let cfg_batch = HotStreakConfig {
            max_k: 1,
            l1_lambda: 0.3,
            ..Default::default()
        };
        let offsets = [0_u64, 15, 18];
        let mut years: Vec<i16> = (2000..2015).rev().collect();
        years.extend_from_slice(&[2020, 2021, 2022]);
        let pids: Vec<u32> = (0..18).collect();
        let mut cites = vec![1.0; 18];
        for c in &mut cites[4..9] {
            *c = 300.0;
        }
        let batch = compute_career_hotstreak(&offsets, &years, &pids, &cites, &cfg_batch).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].streak_count, 1);
        assert_eq!(batch[1].streak_count, 0);
    }

    #[test]
    fn test_hotstreak_hot_only_k3_and_penalty_modes() {
        // Cold valley surrounded by high citations: hot_only=true must NOT report cold valley.
        let mut valley = vec![200.0_f64; 30];
        for c in &mut valley[11..19] {
            *c = 0.0;
        }
        let cfg_any = HotStreakConfig {
            max_k: 1,
            l1_lambda: 0.2,
            hot_only: false,
            ..Default::default()
        };
        let cfg_hot = HotStreakConfig {
            hot_only: true,
            ..cfg_any
        };
        let res_any = career_hotstreak_from_series(&valley, &cfg_any).unwrap();
        let res_hot = career_hotstreak_from_series(&valley, &cfg_hot).unwrap();
        assert_eq!(res_any.streak_count, 1);
        assert!(res_any.streaks[0].gamma < res_any.baseline);
        // With hot_only=true, any reported streak must strictly exceed baseline.
        for s in &res_hot.streaks {
            assert!(s.gamma > res_hot.baseline);
        }

        // k = 3 well-separated hot streaks
        let mut tri = vec![1.0_f64; 60];
        for c in &mut tri[4..11] {
            *c = 300.0;
        }
        for c in &mut tri[24..31] {
            *c = 500.0;
        }
        for c in &mut tri[44..51] {
            *c = 400.0;
        }
        let cfg_k3 = HotStreakConfig {
            max_k: 3,
            l1_lambda: 0.15,
            penalty_mode: PenaltyMode::StreakOnly,
            hot_only: true,
            ..Default::default()
        };
        let res_k3 = career_hotstreak_from_series(&tri, &cfg_k3).unwrap();
        assert_eq!(res_k3.streak_count, 3);
        assert_eq!(res_k3.streaks.len(), 3);
        assert!(res_k3.streaks[0].end < res_k3.streaks[1].start);
        assert!(res_k3.streaks[1].end < res_k3.streaks[2].start);
    }

    #[test]
    fn test_wsb_multiple_regimes_and_validation() {
        let cfg = WsbConfig {
            m: 30.0,
            min_citations: 5,
            ..Default::default()
        };
        let times: Vec<f64> = (1..=30).map(|t| (t as f64) * 0.5).collect();
        // Regime 1: fast peak; Regime 2: delayed sleeping-beauty peak; Regime 3: high impact
        let regimes = [(1.2, 0.6, 0.5), (2.4, 2.2, 0.65), (3.2, 1.4, 1.1)];
        for &(lam, mu, sig) in &regimes {
            let cum_c: Vec<f64> = times
                .iter()
                .map(|&t| wsb_predict(t, lam, mu, sig, cfg.m))
                .collect();
            let fit = fit_wsb_curve(&times, &cum_c, &cfg).unwrap();
            assert!(fit.converged, "failed to converge for ({lam}, {mu}, {sig})");
            assert!(approx_eq(fit.lambda.unwrap(), lam, 1e-3));
            assert!(approx_eq(fit.mu.unwrap(), mu, 1e-3));
            assert!(approx_eq(fit.sigma.unwrap(), sig, 1e-3));
        }

        // Pre-publication citations must be filtered out in longterm_impact_single
        let pre_only = longterm_impact_single(2010, &[2005, 2006, 2007, 2008, 2009], &cfg).unwrap();
        assert!(!pre_only.converged);
        assert_eq!(pre_only.lambda, None);

        // Invalid config validation
        let bad_cfg = WsbConfig { m: -1.0, ..cfg };
        assert!(fit_wsb_curve(&times, &times, &bad_cfg).is_err());
    }

    #[test]
    fn test_piecewise_linear_global_optimality_vs_grid_search() {
        // Noisy career trajectory: verify analytical solver beats or matches fine grid search.
        let years: Vec<i16> = (1995..=2014).collect();
        let counts: Vec<f64> = vec![
            1.0, 2.2, 2.8, 4.5, 5.1, 7.0, 8.2, 9.5, 8.9, 8.1, 7.8, 6.5, 6.9, 5.4, 5.0, 4.2, 3.8,
            3.5, 2.9, 2.1,
        ];
        let fit = yearly_productivity_trajectory_single(&years, &counts, false)
            .unwrap()
            .unwrap();

        // Fine brute-force grid over [1996.0, 2013.0] with step 0.05
        let mut grid_best_rss = f64::INFINITY;
        for step in 0..=340 {
            let t = 1996.0 + 0.05 * (step as f64);
            // Solve 3x3 normal equations at fixed t directly
            let mut a = [[0.0_f64; 3]; 3];
            let mut rhs = [0.0_f64; 3];
            for (&yr, &y) in years.iter().zip(counts.iter()) {
                let x = f64::from(yr);
                let phi = if x <= t {
                    [1.0, x - t, 0.0]
                } else {
                    [1.0, 0.0, x - t]
                };
                for r in 0..3 {
                    rhs[r] += phi[r] * y;
                    for c in 0..3 {
                        a[r][c] += phi[r] * phi[c];
                    }
                }
            }
            if let Some(beta) = solve_3x3(a, rhs) {
                let mut rss = 0.0;
                for (&yr, &y) in years.iter().zip(counts.iter()) {
                    let x = f64::from(yr);
                    let pred = if x <= t {
                        beta[0] + beta[1] * (x - t)
                    } else {
                        beta[0] + beta[2] * (x - t)
                    };
                    rss += (y - pred).powi(2);
                }
                if rss < grid_best_rss {
                    grid_best_rss = rss;
                }
            }
        }
        assert!(
            fit.rss <= grid_best_rss + 1e-9,
            "solver rss={} exceeded grid best rss={}",
            fit.rss,
            grid_best_rss
        );

        // Straight line input -> rss ~= 0 and m1 == m2
        let line_y: Vec<f64> = years
            .iter()
            .map(|&y| 3.0 + 0.5 * f64::from(y - 1995))
            .collect();
        let line_fit = yearly_productivity_trajectory_single(&years, &line_y, false)
            .unwrap()
            .unwrap();
        assert!(line_fit.rss < 1e-18);
        assert!(approx_eq(line_fit.m1, 0.5, 1e-9));
        assert!(approx_eq(line_fit.m2, 0.5, 1e-9));
    }

    #[test]
    fn test_wsb_synthetic_recovery_and_batch() {
        let cfg = WsbConfig {
            m: 30.0,
            min_citations: 5,
            ..Default::default()
        };
        let true_lambda = 2.1;
        let true_mu = 1.6;
        let true_sigma = 0.85;
        let times: Vec<f64> = (1..=25).map(|t| (t as f64) * 0.75).collect();
        let cum_c: Vec<f64> = times
            .iter()
            .map(|&t| wsb_predict(t, true_lambda, true_mu, true_sigma, cfg.m))
            .collect();

        let fit = fit_wsb_curve(&times, &cum_c, &cfg).unwrap();
        assert!(fit.converged);
        assert!(approx_eq(fit.lambda.unwrap(), true_lambda, 1e-4));
        assert!(approx_eq(fit.mu.unwrap(), true_mu, 1e-4));
        assert!(approx_eq(fit.sigma.unwrap(), true_sigma, 1e-4));
        let expected_c_inf = cfg.m * (true_lambda.exp() - 1.0);
        assert!(approx_eq(fit.c_inf.unwrap(), expected_c_inf, 1e-2));
        assert!(fit.sse.unwrap() < 1e-6);

        // Batch from raw citing years: paper 0 synthetic WSB curve, paper 1 too few citations.
        let mut cy0 = Vec::new();
        let mut prev_c = 0_u32;
        for dt in 0..15_i16 {
            let t = f64::from(dt) + cfg.time_offset;
            let c_tot = wsb_predict(t, 1.5, 1.2, 0.7, cfg.m).round() as u32;
            let delta = c_tot.saturating_sub(prev_c);
            cy0.extend(std::iter::repeat_n(2000_i16 + dt, delta as usize));
            prev_c = c_tot;
        }
        let n0 = cy0.len() as u64;
        // Paper 1 has only 3 citations (< min_citations=5)
        cy0.extend_from_slice(&[2010, 2011, 2012]);
        let offsets = [0_u64, n0, cy0.len() as u64];
        let pub_years = [2000_i16, 2010];

        let batch = longterm_impact(&pub_years, &offsets, &cy0, &cfg).unwrap();
        assert!(batch[0].converged);
        assert!(approx_eq(batch[0].lambda.unwrap(), 1.5, 0.05));
        assert!(approx_eq(batch[0].mu.unwrap(), 1.2, 0.05));
        assert!(approx_eq(batch[0].sigma.unwrap(), 0.7, 0.05));
        assert!(!batch[1].converged);
        assert_eq!(batch[1].lambda, None);
    }

    #[test]
    fn test_piecewise_linear_exact_recovery_and_edge_cases() {
        // Exact kink at an integer knot x = 2005: b = 10, m1 = 2.0, m2 = -0.5
        let years: Vec<i16> = (2000..=2012).collect();
        let counts: Vec<f64> = years
            .iter()
            .map(|&y| {
                let dx = f64::from(y) - 2005.0;
                if dx <= 0.0 {
                    10.0 + 2.0 * dx
                } else {
                    10.0 - 0.5 * dx
                }
            })
            .collect();

        let fit = yearly_productivity_trajectory_single(&years, &counts, false)
            .unwrap()
            .unwrap();
        assert!(approx_eq(fit.t_break, 2005.0, 1e-9));
        assert!(approx_eq(fit.b, 10.0, 1e-9));
        assert!(approx_eq(fit.m1, 2.0, 1e-9));
        assert!(approx_eq(fit.m2, -0.5, 1e-9));
        assert!(fit.rss < 1e-18);

        // Exact kink BETWEEN knots at x = 2004.35: b = 8.0, m1 = 1.5, m2 = -1.2
        let counts_frac: Vec<f64> = years
            .iter()
            .map(|&y| {
                let dx = f64::from(y) - 2004.35;
                if dx <= 0.0 {
                    8.0 + 1.5 * dx
                } else {
                    8.0 - 1.2 * dx
                }
            })
            .collect();
        let fit_frac = yearly_productivity_trajectory_single(&years, &counts_frac, false)
            .unwrap()
            .unwrap();
        assert!(approx_eq(fit_frac.t_break, 2004.35, 1e-8));
        assert!(approx_eq(fit_frac.b, 8.0, 1e-8));
        assert!(approx_eq(fit_frac.m1, 1.5, 1e-8));
        assert!(approx_eq(fit_frac.m2, -1.2, 1e-8));
        assert!(fit_frac.rss < 1e-16);

        // Edge cases: < 4 points or identical years -> None
        assert_eq!(
            yearly_productivity_trajectory_single(&[2000, 2001, 2002], &[1.0, 2.0, 3.0], false)
                .unwrap(),
            None
        );
        assert_eq!(
            yearly_productivity_trajectory_single(
                &[2000, 2000, 2000, 2000],
                &[1.0, 2.0, 3.0, 4.0],
                false
            )
            .unwrap(),
            None
        );

        // fill_missing_years = true fills gaps with 0.0 so a 2-point sparse span of 5 years fits
        let filled =
            yearly_productivity_trajectory_single(&[2000, 2004], &[2.0, 4.0], true).unwrap();
        assert!(filled.is_some());

        // Batch check
        let offsets = [0_u64, years.len() as u64, (years.len() + 2) as u64];
        let mut all_years = years.clone();
        all_years.extend_from_slice(&[2010, 2011]);
        let mut all_counts = counts.clone();
        all_counts.extend_from_slice(&[1.0, 2.0]);
        let batch =
            yearly_productivity_trajectory(&offsets, &all_years, &all_counts, false).unwrap();
        assert!(batch[0].is_some());
        assert!(batch[1].is_none());
    }

    #[test]
    fn test_hotstreak_k2_fast_solver_parity_with_general_dp() {
        let mut rng = crate::internal::rng::SplitMix64::new(0x5eed_cafe_1234_5678);
        let mut inv_len = Vec::new();
        let mut scratch_fast = DpScratch::default();
        let mut scratch_gen = DpScratch::default();
        let mut segs_fast = Vec::new();
        let mut segs_gen = Vec::new();

        for case in 0..20 {
            let m = 5 + case; // lengths 5..24 covering exact boundary m == 5
            let mut vals = Vec::with_capacity(m);
            for _ in 0..m {
                vals.push(((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64) * 4.0 - 2.0);
            }
            let mean = vals.iter().sum::<f64>() / (m as f64);
            let mut p1 = Vec::with_capacity(m + 1);
            p1.push(0.0);
            let mut acc = 0.0;
            for &v in &vals {
                acc += v - mean;
                p1.push(acc);
            }
            ensure_inv_len(&mut inv_len, m);

            for &allow_zero in &[true, false] {
                for &hot_only in &[false, true] {
                    let cfg = HotStreakConfig {
                        max_k: 2,
                        allow_start_at_zero: allow_zero,
                        hot_only,
                        ..Default::default()
                    };
                    for &g0 in &[-1.0, -0.25, 0.0, 0.35, 1.0] {
                        let ok_fast = solve_k2_fixed_gamma0(
                            m,
                            &p1,
                            &inv_len,
                            g0,
                            &cfg,
                            &mut scratch_fast,
                            &mut segs_fast,
                        );
                        let ok_gen = solve_dp_fixed_gamma0(
                            m,
                            2,
                            &p1,
                            &inv_len,
                            g0,
                            &cfg,
                            &mut scratch_gen,
                            &mut segs_gen,
                        );
                        assert_eq!(
                            ok_fast, ok_gen,
                            "feasibility mismatch case={case} m={m} g0={g0}"
                        );
                        if ok_fast {
                            let score = |segs: &[(usize, usize)]| -> f64 {
                                segs.iter()
                                    .map(|&(s, e)| {
                                        let len = (e - s + 1) as f64;
                                        let mean_se = (p1[e + 1] - p1[s]) / len;
                                        len * (mean_se - g0).powi(2)
                                    })
                                    .sum()
                            };
                            assert!(
                                approx_eq(score(&segs_fast), score(&segs_gen), 1e-12),
                                "objective mismatch case={case} m={m} g0={g0}: fast={segs_fast:?} gen={segs_gen:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_wsb_noisy_and_delayed_convergence() {
        let cfg = WsbConfig {
            m: 30.0,
            min_citations: 5,
            ..Default::default()
        };
        let times: Vec<f64> = (1..=35).map(|t| (t as f64) * 0.5).collect();
        // Noisy sleeping-beauty curve + noisy early-peak curve (non-zero residual SSE tests
        // damping-plateau handling and converged-basin multi-start early exit).
        let cases: [(f64, f64, f64); 3] = [
            (2.3, 2.1, 0.6),  // delayed sleeping beauty
            (1.6, 0.7, 0.9),  // early peak
            (3.0, 1.8, 1.25), // high-impact broad longevity
        ];
        for &(lam, mu, sig) in &cases {
            let mut rng = crate::internal::rng::SplitMix64::new(
                lam.to_bits() ^ mu.to_bits().rotate_left(17) ^ sig.to_bits().rotate_left(33),
            );
            let mut cum_c = Vec::with_capacity(times.len());
            let mut prev = 0.0_f64;
            for &t in &times {
                let u = ((rng.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5;
                let exact = wsb_predict(t, lam, mu, sig, cfg.m);
                let noisy = (exact * (1.0 + 0.04 * u)).max(prev);
                cum_c.push(noisy);
                prev = noisy;
            }
            let fit = fit_wsb_curve(&times, &cum_c, &cfg).unwrap();
            assert!(
                fit.converged,
                "noisy WSB failed to converge for ({lam}, {mu}, {sig})"
            );
            assert!(approx_eq(fit.lambda.unwrap(), lam, 0.12));
            assert!(approx_eq(fit.mu.unwrap(), mu, 0.15));
            assert!(approx_eq(fit.sigma.unwrap(), sig, 0.15));
            assert!(fit.sse.unwrap().is_finite());
        }
    }
}
