//! Publication and author impact metrics: h-index, g-index, c-index, p-index, Q-factor,
//! and Sleeping Beauty (beauty coefficient and awakening time).
//!
//! All batch APIs operate on contiguous flat slices grouped by CSR-style `offsets: &[u64]`
//! (`offsets.len() == n_entities + 1`, with entity `i` spanning `offsets[i]..offsets[i + 1]`)
//! and parallelize across entities via `rayon` with thread-local reusable scratch buffers for
//! zero inner-loop heap allocations.

use rayon::prelude::*;

use crate::error::{Result, ScisciError};
use crate::metrics::validate_offsets;

/// Baseline log-citation mean $\mu_p$ subtracted when computing Sinatra et al. (2016) Q-factor.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum QFactorBaseline {
    /// No global shift ($\mu_p = 0.0$): returns raw geometric mean of positive citations.
    #[default]
    Zero,
    /// Subtract a caller-specified finite constant $\mu_p$.
    Fixed(f64),
    /// Subtract the empirical mean $\mu_p = \text{mean}_{c > 0}(\ln c)$ across all positive
    /// citations in the batch (Sinatra et al. 2016 Eq. 2).
    GlobalMean,
}

/// Beauty coefficient and relative awakening time for a dense annual citation series
/// (Ke, Ferrara, Radicchi & Flammini 2015, *PNAS*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeautyResult {
    /// Sleeping Beauty coefficient $B$.
    pub beauty_coefficient: f64,
    /// Awakening time $t_a \ge 0$ relative to publication year ($t = 0$).
    pub awakening_time: u32,
}

/// Sleeping Beauty result including absolute calendar awakening year
/// (Ke, Ferrara, Radicchi & Flammini 2015, *PNAS*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SleepingBeautyResult {
    /// Sleeping Beauty coefficient $B$.
    pub beauty_coefficient: f64,
    /// Awakening time $t_a \ge 0$ relative to publication year.
    pub awakening_time: u32,
    /// Calendar awakening year $y_0 + t_a$.
    pub awakening_year: i16,
}

/// Compute Hirsch's h-index (2005 *PNAS*) in $O(N)$ time using counting buckets.
///
/// Returns $h = \max \{ k \in \{0, \dots, N\} : \text{at least } k \text{ papers have } c_i \ge k \}$.
/// Returns `0` for an empty slice.
#[inline]
pub fn h_index(citations: &[u32]) -> u32 {
    let mut buckets = Vec::new();
    h_index_with_buf(citations, &mut buckets)
}

#[inline]
fn h_index_with_buf(citations: &[u32], buckets: &mut Vec<u32>) -> u32 {
    let n = citations.len();
    if n == 0 {
        return 0;
    }
    buckets.clear();
    buckets.resize(n + 1, 0);
    for &c in citations {
        let idx = (c as usize).min(n);
        buckets[idx] += 1;
    }
    let mut cumulative: usize = 0;
    for k in (1..=n).rev() {
        cumulative += buckets[k] as usize;
        if cumulative >= k {
            return k as u32;
        }
    }
    0
}

/// Compute Hirsch's h-index for floating-point (e.g. fractional) citations in $O(N)$ time.
///
/// Non-positive and `NaN` values contribute `0`. Positive infinities are clamped to bucket `N`.
#[inline]
pub fn h_index_f64(citations: &[f64]) -> u32 {
    let mut buckets = Vec::new();
    h_index_f64_with_buf(citations, &mut buckets)
}

#[inline]
fn h_index_f64_with_buf(citations: &[f64], buckets: &mut Vec<u32>) -> u32 {
    let n = citations.len();
    if n == 0 {
        return 0;
    }
    let n_f64 = n as f64;
    buckets.clear();
    buckets.resize(n + 1, 0);
    for &c in citations {
        let idx = if !c.is_finite() {
            if c.is_infinite() && c.is_sign_positive() {
                n
            } else {
                0
            }
        } else if c <= 0.0 {
            0
        } else if c >= n_f64 {
            n
        } else {
            c.floor() as usize
        };
        buckets[idx] += 1;
    }
    let mut cumulative: usize = 0;
    for k in (1..=n).rev() {
        cumulative += buckets[k] as usize;
        if cumulative >= k {
            return k as u32;
        }
    }
    0
}

/// Batch compute h-index across CSR-grouped entities in parallel via Rayon.
///
/// Entity `i` owns `citations[offsets[i]..offsets[i + 1]]`.
pub fn compute_h_index(offsets: &[u64], citations: &[u32]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map_init(Vec::<u32>::new, |buckets, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            h_index_with_buf(&citations[start..end], buckets)
        })
        .collect();
    Ok(result)
}

/// Batch compute h-index for floating-point citation counts across CSR-grouped entities.
pub fn compute_h_index_f64(offsets: &[u64], citations: &[f64]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map_init(Vec::<u32>::new, |buckets, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            h_index_f64_with_buf(&citations[start..end], buckets)
        })
        .collect();
    Ok(result)
}

/// Compute Egghe's g-index (2006 *Scientometrics*):
/// $g = \max \{ k \in \{0, \dots, N\} : \sum_{i=1}^k c_{(i)} \ge k^2 \}$,
/// where $c_{(1)} \ge c_{(2)} \ge \dots \ge c_{(N)}$.
///
/// Returns `0` for an empty slice.
#[inline]
pub fn g_index(citations: &[u32]) -> u32 {
    let mut scratch = Vec::new();
    g_index_with_buf(citations, &mut scratch)
}

#[inline]
fn g_index_with_buf(citations: &[u32], scratch: &mut Vec<u32>) -> u32 {
    let n = citations.len();
    if n == 0 {
        return 0;
    }
    // O(N) fast path: if total citations >= n^2, g = n without sorting.
    let total: u128 = citations.iter().map(|&c| u128::from(c)).sum();
    let n_u128 = n as u128;
    if total >= n_u128 * n_u128 {
        return n as u32;
    }
    if total == 0 {
        return 0;
    }

    scratch.clear();
    scratch.extend_from_slice(citations);
    scratch.sort_unstable_by(|a, b| b.cmp(a));

    let mut cum: u128 = 0;
    let mut g: u32 = 0;
    for (idx, &c) in scratch.iter().enumerate() {
        cum += u128::from(c);
        let k = (idx + 1) as u128;
        if cum >= k * k {
            g = k as u32;
        } else {
            // By concavity of sum_{i<=k} c_i - k^2, once below k^2 it never recovers.
            break;
        }
    }
    g
}

/// Compute Egghe's g-index for floating-point citation counts.
///
/// Non-positive and non-finite values are treated as `0.0`.
#[inline]
pub fn g_index_f64(citations: &[f64]) -> u32 {
    let mut scratch = Vec::new();
    g_index_f64_with_buf(citations, &mut scratch)
}

#[inline]
fn g_index_f64_with_buf(citations: &[f64], scratch: &mut Vec<f64>) -> u32 {
    let n = citations.len();
    if n == 0 {
        return 0;
    }
    scratch.clear();
    scratch.reserve(n);
    let mut total = 0.0_f64;
    for &c in citations {
        let v = if c.is_finite() && c > 0.0 { c } else { 0.0 };
        total += v;
        scratch.push(v);
    }
    let n_f = n as f64;
    if total >= n_f * n_f {
        return n as u32;
    }
    if total <= 0.0 {
        return 0;
    }
    scratch.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut cum = 0.0_f64;
    let mut g: u32 = 0;
    for (idx, &c) in scratch.iter().enumerate() {
        cum += c;
        let k = (idx + 1) as f64;
        if cum >= k * k {
            g = (idx + 1) as u32;
        } else {
            break;
        }
    }
    g
}

/// Batch compute g-index across CSR-grouped entities in parallel via Rayon.
pub fn compute_g_index(offsets: &[u64], citations: &[u32]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map_init(Vec::<u32>::new, |scratch, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            g_index_with_buf(&citations[start..end], scratch)
        })
        .collect();
    Ok(result)
}

/// Batch compute g-index for floating-point citation counts across CSR-grouped entities.
pub fn compute_g_index_f64(offsets: &[u64], citations: &[f64]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map_init(Vec::<f64>::new, |scratch, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            g_index_f64_with_buf(&citations[start..end], scratch)
        })
        .collect();
    Ok(result)
}

/// Compute c-index (Waltman & van Eck 2008): maximum citation count $\max_i c_i$.
///
/// Returns `0` for an empty slice.
#[inline]
pub fn c_index(citations: &[u32]) -> u32 {
    citations.iter().copied().max().unwrap_or(0)
}

/// Compute c-index for floating-point citation counts.
///
/// Non-finite values are ignored; returns `0.0` if empty or no finite positive values exist.
#[inline]
pub fn c_index_f64(citations: &[f64]) -> f64 {
    let mut best = 0.0_f64;
    for &c in citations {
        if c.is_finite() && c > best {
            best = c;
        }
    }
    best
}

/// Batch compute c-index across CSR-grouped entities in parallel via Rayon.
pub fn compute_c_index(offsets: &[u64], citations: &[u32]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            c_index(&citations[start..end])
        })
        .collect();
    Ok(result)
}

/// Batch compute floating-point c-index across CSR-grouped entities in parallel via Rayon.
pub fn compute_c_index_f64(offsets: &[u64], citations: &[f64]) -> Result<Vec<f64>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            c_index_f64(&citations[start..end])
        })
        .collect();
    Ok(result)
}

/// Compute p-index: count of cited publications (`sum_i I(c_i > 0)`).
#[inline]
pub fn p_index(citations: &[u32]) -> u32 {
    citations.iter().filter(|&&c| c > 0).count() as u32
}

/// Compute p-index for floating-point citation counts (counts finite values strictly $> 0.0$).
#[inline]
pub fn p_index_f64(citations: &[f64]) -> u32 {
    citations
        .iter()
        .filter(|&&c| c.is_finite() && c > 0.0)
        .count() as u32
}

/// Batch compute p-index across CSR-grouped entities in parallel via Rayon.
pub fn compute_p_index(offsets: &[u64], citations: &[u32]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            p_index(&citations[start..end])
        })
        .collect();
    Ok(result)
}

/// Batch compute floating-point p-index across CSR-grouped entities in parallel via Rayon.
pub fn compute_p_index_f64(offsets: &[u64], citations: &[f64]) -> Result<Vec<u32>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            p_index_f64(&citations[start..end])
        })
        .collect();
    Ok(result)
}

/// Compute Q-factor (Sinatra et al. 2016 *Science*):
/// $$Q_a = \exp\!\left(\frac{1}{|P_a^+|} \sum_{p : c_p > 0} \ln(c_p) - \mu_p\right)$$
///
/// Returns `None` if there are no strictly positive finite citations or if `mu_p` is non-finite.
#[inline]
pub fn q_factor(citations: &[f64], mu_p: f64) -> Option<f64> {
    if !mu_p.is_finite() {
        return None;
    }
    let mut sum_ln = 0.0_f64;
    let mut count: u64 = 0;
    for &c in citations {
        if c.is_finite() && c > 0.0 {
            sum_ln += c.ln();
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum_ln / (count as f64) - mu_p).exp())
    }
}

/// Compute Q-factor for integer citation counts.
///
/// Returns `None` if there are no strictly positive citations or if `mu_p` is non-finite.
#[inline]
pub fn q_factor_u32(citations: &[u32], mu_p: f64) -> Option<f64> {
    if !mu_p.is_finite() {
        return None;
    }
    let mut sum_ln = 0.0_f64;
    let mut count: u64 = 0;
    for &c in citations {
        if c > 0 {
            sum_ln += f64::from(c).ln();
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((sum_ln / (count as f64) - mu_p).exp())
    }
}

/// Batch compute Q-factor across CSR-grouped entities in parallel via Rayon.
///
/// When `baseline` is [`QFactorBaseline::GlobalMean`], $\mu_p$ is computed as the mean of
/// $\ln(c)$ over all strictly positive finite citations inside the active offset range.
pub fn compute_q_factor(
    offsets: &[u64],
    citations: &[f64],
    baseline: QFactorBaseline,
) -> Result<Vec<Option<f64>>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let mu_p = match baseline {
        QFactorBaseline::Zero => 0.0,
        QFactorBaseline::Fixed(v) => {
            if !v.is_finite() {
                return Err(ScisciError::InvalidInput(
                    "Q-factor baseline mu_p must be finite".to_string(),
                ));
            }
            v
        }
        QFactorBaseline::GlobalMean => {
            let start = offsets[0] as usize;
            let end = offsets[n_entities] as usize;
            let (sum_ln, count) = citations[start..end]
                .par_iter()
                .fold(
                    || (0.0_f64, 0_u64),
                    |(acc, cnt), &c| {
                        if c.is_finite() && c > 0.0 {
                            (acc + c.ln(), cnt + 1)
                        } else {
                            (acc, cnt)
                        }
                    },
                )
                .reduce(|| (0.0_f64, 0_u64), |(s1, c1), (s2, c2)| (s1 + s2, c1 + c2));
            if count == 0 {
                return Ok(vec![None; n_entities]);
            }
            sum_ln / (count as f64)
        }
    };

    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            q_factor(&citations[start..end], mu_p)
        })
        .collect();
    Ok(result)
}

/// Batch compute Q-factor for integer citation counts across CSR-grouped entities.
pub fn compute_q_factor_u32(
    offsets: &[u64],
    citations: &[u32],
    baseline: QFactorBaseline,
) -> Result<Vec<Option<f64>>> {
    let n_entities = validate_offsets(offsets, citations.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let mu_p = match baseline {
        QFactorBaseline::Zero => 0.0,
        QFactorBaseline::Fixed(v) => {
            if !v.is_finite() {
                return Err(ScisciError::InvalidInput(
                    "Q-factor baseline mu_p must be finite".to_string(),
                ));
            }
            v
        }
        QFactorBaseline::GlobalMean => {
            let start = offsets[0] as usize;
            let end = offsets[n_entities] as usize;
            let (sum_ln, count) = citations[start..end]
                .par_iter()
                .fold(
                    || (0.0_f64, 0_u64),
                    |(acc, cnt), &c| {
                        if c > 0 {
                            (acc + f64::from(c).ln(), cnt + 1)
                        } else {
                            (acc, cnt)
                        }
                    },
                )
                .reduce(|| (0.0_f64, 0_u64), |(s1, c1), (s2, c2)| (s1 + s2, c1 + c2));
            if count == 0 {
                return Ok(vec![None; n_entities]);
            }
            sum_ln / (count as f64)
        }
    };

    let result = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            q_factor_u32(&citations[start..end], mu_p)
        })
        .collect();
    Ok(result)
}

/// Compute the Sleeping Beauty coefficient $B$ and relative awakening time $t_a$
/// (Ke, Ferrara, Radicchi & Flammini 2015, *PNAS*) from a dense zero-filled annual citation
/// count series $c_0, c_1, \dots, c_T$ starting at publication year ($t = 0$).
///
/// - If total citations equal `0`, returns `None` when `null_if_uncited` is `true`
///   (SciSciNet convention), or `Some(BeautyResult { beauty_coefficient: 0.0, awakening_time: 0 })`
///   when `false`.
/// - If peak time $t_m = \arg\max_t c_t$ (first index on tie) is `0`, returns $B = 0.0, t_a = 0$.
/// - Uses exact `i128` numerator comparisons for $d_t$ to guarantee tie-breaking determinism.
pub fn beauty_coefficient(annual_counts: &[u32], null_if_uncited: bool) -> Option<BeautyResult> {
    let mut total: u64 = 0;
    let mut c_max: u32 = 0;
    let mut t_m: usize = 0;
    for (t, &c) in annual_counts.iter().enumerate() {
        total += u64::from(c);
        if c > c_max {
            c_max = c;
            t_m = t;
        }
    }

    if total == 0 {
        return if null_if_uncited {
            None
        } else {
            Some(BeautyResult {
                beauty_coefficient: 0.0,
                awakening_time: 0,
            })
        };
    }

    if t_m == 0 {
        return Some(BeautyResult {
            beauty_coefficient: 0.0,
            awakening_time: 0,
        });
    }

    let c0_u32 = annual_counts[0];
    let c0 = f64::from(c0_u32);
    let cm = f64::from(c_max);
    let dc_f = cm - c0;
    let tm_f = t_m as f64;
    let slope = dc_f / tm_f;

    let c0_i = i128::from(c0_u32);
    let dc_i = i128::from(c_max) - c0_i;
    let tm_i = t_m as i128;

    let mut beauty = 0.0_f64;
    let mut best_dist_num: i128 = -1;
    let mut t_a: usize = 0;

    for (t, &c_u32) in annual_counts.iter().enumerate().take(t_m + 1) {
        let ct = f64::from(c_u32);
        let lt = slope * (t as f64) + c0;
        let denom = if c_u32 == 0 { 1.0 } else { ct };
        beauty += (lt - ct) / denom;

        // Numerator of d_t = |(c_{t_m} - c_0)*t - t_m*c_t + t_m*c_0|; denominator is constant in t.
        let dist_num = (dc_i * (t as i128) - tm_i * i128::from(c_u32) + tm_i * c0_i).abs();
        if dist_num > best_dist_num {
            best_dist_num = dist_num;
            t_a = t;
        }
    }

    Some(BeautyResult {
        beauty_coefficient: beauty,
        awakening_time: t_a as u32,
    })
}

/// Compute Sleeping Beauty metrics for a single paper given its `pub_year` and raw `citing_years`.
///
/// Citations with `citing_year < pub_year` are ignored. Missing intermediate years between
/// `pub_year` and `max(citing_year)` are zero-filled before computing $B$ and $t_a$.
pub fn sleeping_beauty_single(
    pub_year: i16,
    citing_years: &[i16],
    null_if_uncited: bool,
) -> Option<SleepingBeautyResult> {
    let mut hist = Vec::new();
    sleeping_beauty_with_buf(pub_year, citing_years, null_if_uncited, &mut hist)
}

fn sleeping_beauty_with_buf(
    pub_year: i16,
    citing_years: &[i16],
    null_if_uncited: bool,
    hist: &mut Vec<u32>,
) -> Option<SleepingBeautyResult> {
    let mut max_dt: i32 = -1;
    for &cy in citing_years {
        if cy >= pub_year {
            let dt = i32::from(cy) - i32::from(pub_year);
            if dt > max_dt {
                max_dt = dt;
            }
        }
    }

    if max_dt < 0 {
        return if null_if_uncited {
            None
        } else {
            Some(SleepingBeautyResult {
                beauty_coefficient: 0.0,
                awakening_time: 0,
                awakening_year: pub_year,
            })
        };
    }

    let len = (max_dt as usize) + 1;
    hist.clear();
    hist.resize(len, 0);
    for &cy in citing_years {
        if cy >= pub_year {
            let dt = (i32::from(cy) - i32::from(pub_year)) as usize;
            hist[dt] += 1;
        }
    }

    beauty_coefficient(hist, null_if_uncited).map(|res| {
        let ta_i16 = i16::try_from(res.awakening_time).unwrap_or(i16::MAX);
        SleepingBeautyResult {
            beauty_coefficient: res.beauty_coefficient,
            awakening_time: res.awakening_time,
            awakening_year: pub_year.saturating_add(ta_i16),
        }
    })
}

/// Batch compute Sleeping Beauty metrics ($B$, $t_a$, awakening year) across papers in parallel.
///
/// - `pub_years`: publication year for each focal paper (`len == n_papers`).
/// - `offsets`: CSR offsets into `citing_years` (`len == n_papers + 1`).
/// - `citing_years`: flat slice of citing paper publication years grouped by focal paper.
/// - `null_if_uncited`: if `true`, papers with 0 valid post-publication citations return `None`.
pub fn sleeping_beauty(
    pub_years: &[i16],
    offsets: &[u64],
    citing_years: &[i16],
    null_if_uncited: bool,
) -> Result<Vec<Option<SleepingBeautyResult>>> {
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
        .map_init(Vec::<u32>::new, |hist, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            sleeping_beauty_with_buf(
                pub_years[i],
                &citing_years[start..end],
                null_if_uncited,
                hist,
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

    #[test]
    fn test_h_index_basic_and_edge_cases() {
        assert_eq!(h_index(&[]), 0);
        assert_eq!(h_index(&[0, 0, 0]), 0);
        assert_eq!(h_index(&[1]), 1);
        assert_eq!(h_index(&[100]), 1);
        assert_eq!(h_index(&[3, 0, 6, 1, 5]), 3);
        assert_eq!(h_index(&[10, 8, 5, 4, 3]), 4);
        assert_eq!(h_index(&[25, 8, 5, 3, 3]), 3);
        assert_eq!(h_index(&[10, 10, 10, 10]), 4);
    }

    #[test]
    fn test_h_index_f64_fractional_bug_fix() {
        // pyscisci bug: [0.5] gave h=1 because 0.5 > 0. Correct Hirsch h-index is 0.
        assert_eq!(h_index_f64(&[0.5]), 0);
        assert_eq!(h_index_f64(&[0.99, 0.5, 0.1]), 0);
        assert_eq!(h_index_f64(&[1.0, 0.9]), 1);
        assert_eq!(h_index_f64(&[2.5, 2.0, 1.9, f64::NAN, -5.0]), 2);
        assert_eq!(h_index_f64(&[f64::INFINITY, 2.0]), 2);
    }

    #[test]
    fn test_g_index_exact_and_pyscisci_off_by_one_fix() {
        assert_eq!(g_index(&[]), 0);
        assert_eq!(g_index(&[0, 0, 0]), 0);
        // pyscisci off-by-one bug: [2, 0] returned g=2 instead of g=1 (2 >= 1^2, 2 < 2^2).
        assert_eq!(g_index(&[2, 0]), 1);
        assert_eq!(g_index(&[4, 0]), 2);
        assert_eq!(g_index(&[10, 0, 0, 0]), 3); // 10 >= 9, 10 < 16
        assert_eq!(g_index(&[10, 8, 5, 4, 3]), 5); // sum = 30 >= 25
        assert_eq!(g_index(&[1, 1, 1, 1]), 1);
        assert_eq!(g_index_f64(&[3.5, 0.5, 0.0]), 2); // 3.5 >= 1, 4.0 >= 4, 4.0 < 9
    }

    #[test]
    fn test_c_index_p_index_and_q_factor() {
        assert_eq!(c_index(&[]), 0);
        assert_eq!(c_index(&[0, 7, 2, 19, 3]), 19);
        assert_eq!(p_index(&[]), 0);
        assert_eq!(p_index(&[0, 0, 1, 5, 0]), 2);

        // Q-factor: geometric mean of strictly positive citations
        assert_eq!(q_factor(&[], 0.0), None);
        assert_eq!(q_factor(&[0.0, 0.0], 0.0), None);
        let q = q_factor(&[0.0, 2.0, 8.0], 0.0).unwrap();
        assert!(approx_eq(q, 4.0, 1e-12)); // sqrt(2 * 8) = 4

        let q_shifted = q_factor_u32(&[0, 2, 8], 4.0_f64.ln()).unwrap();
        assert!(approx_eq(q_shifted, 1.0, 1e-12));
    }

    #[test]
    fn test_batch_impact_metrics() {
        let offsets = [0_u64, 0, 3, 7, 9];
        let cites = [
            // entity 0: []
            // entity 1: [0, 0, 0]
            0_u32, 0, 0, // entity 2: [10, 4, 2, 0] -> h=2, g=4 (sum=16>=16), c=10, p=3
            10, 4, 2, 0, // entity 3: [2, 0] -> h=1, g=1, c=2, p=1
            2, 0,
        ];
        assert_eq!(compute_h_index(&offsets, &cites).unwrap(), vec![0, 0, 2, 1]);
        assert_eq!(compute_g_index(&offsets, &cites).unwrap(), vec![0, 0, 4, 1]);
        assert_eq!(
            compute_c_index(&offsets, &cites).unwrap(),
            vec![0, 0, 10, 2]
        );
        assert_eq!(compute_p_index(&offsets, &cites).unwrap(), vec![0, 0, 3, 1]);

        let q_global = compute_q_factor_u32(&offsets, &cites, QFactorBaseline::GlobalMean).unwrap();
        assert_eq!(q_global[0], None);
        assert_eq!(q_global[1], None);
        // Global positive citations: [10, 4, 2, 2], mean ln = (ln 10 + ln 4 + ln 2 + ln 2) / 4
        let mu = (10.0_f64.ln() + 4.0_f64.ln() + 2.0 * 2.0_f64.ln()) / 4.0;
        let expected_e2 = ((10.0_f64.ln() + 4.0_f64.ln() + 2.0_f64.ln()) / 3.0 - mu).exp();
        let expected_e3 = (2.0_f64.ln() - mu).exp();
        assert!(approx_eq(q_global[2].unwrap(), expected_e2, 1e-12));
        assert!(approx_eq(q_global[3].unwrap(), expected_e3, 1e-12));
    }

    #[test]
    fn test_sleeping_beauty_known_curves_and_edge_cases() {
        // Pure sleeping beauty: [0, 0, 0, 0, 10] -> l_t = 2.5*t
        // B = 0 + 2.5 + 5.0 + 7.5 + 0 = 15.0; t_a = 3
        let res = beauty_coefficient(&[0, 0, 0, 0, 10], true).unwrap();
        assert!(approx_eq(res.beauty_coefficient, 15.0, 1e-12));
        assert_eq!(res.awakening_time, 3);

        // Verify pyscisci mutation bug is fixed: c_0 = 0 must stay 0 in l_t and numerators.
        // Series [0, 1, 10]: t_m = 2, c_0 = 0, c_2 = 10 -> l_0=0, l_1=5, l_2=10
        // B = (0-0)/1 + (5-1)/1 + (10-10)/10 = 4.0; d_1 = |10*1 - 2*1 + 0|/sqrt(104) > 0 -> t_a=1
        let res2 = beauty_coefficient(&[0, 1, 10], true).unwrap();
        assert!(approx_eq(res2.beauty_coefficient, 4.0, 1e-12));
        assert_eq!(res2.awakening_time, 1);

        // Peak at publication year (t_m == 0) -> B = 0, t_a = 0 (no div by zero)
        let peak0 = beauty_coefficient(&[10, 5, 2], true).unwrap();
        assert!(approx_eq(peak0.beauty_coefficient, 0.0, 1e-12));
        assert_eq!(peak0.awakening_time, 0);

        // Constant positive series -> first max is t_m = 0 -> B = 0, t_a = 0
        let constant = beauty_coefficient(&[3, 3, 3], true).unwrap();
        assert!(approx_eq(constant.beauty_coefficient, 0.0, 1e-12));
        assert_eq!(constant.awakening_time, 0);

        // Uncited paper
        assert_eq!(beauty_coefficient(&[], true), None);
        assert_eq!(beauty_coefficient(&[0, 0, 0], true), None);
        let uncited_zero = beauty_coefficient(&[0, 0], false).unwrap();
        assert!(approx_eq(uncited_zero.beauty_coefficient, 0.0, 1e-12));
        assert_eq!(uncited_zero.awakening_time, 0);

        // Batch from raw citing years (verifies zero-filling from pub_year & pre-pub filtering)
        // Paper 0 (pub 2000): pre-pub 1999 (ignored), 10 cites in 2004 -> [0,0,0,0,10], B=15, t_a=3, year=2003
        // Paper 1 (pub 2010): only pre-pub 2009 -> uncited -> None
        let pub_years = [2000_i16, 2010];
        let offsets = [0_u64, 11, 12];
        let mut citing_years = vec![1999_i16];
        citing_years.extend(std::iter::repeat_n(2004_i16, 10));
        citing_years.push(2009_i16);

        let batch = sleeping_beauty(&pub_years, &offsets, &citing_years, true).unwrap();
        let p0 = batch[0].unwrap();
        assert!(approx_eq(p0.beauty_coefficient, 15.0, 1e-12));
        assert_eq!(p0.awakening_time, 3);
        assert_eq!(p0.awakening_year, 2003);
        assert_eq!(batch[1], None);
    }

    #[test]
    fn test_h_index_bucket_matches_sort_reference_randomized() {
        let mut seed: u64 = 0xfeed_face_cafe_beef;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };

        for case in 0..100 {
            let n = (next_u32() as usize) % 60;
            let max_c = if case % 3 == 0 { 5 } else { 200 };
            let cites: Vec<u32> = (0..n).map(|_| next_u32() % max_c).collect();

            // O(N log N) reference
            let mut sorted = cites.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            let expected = sorted
                .iter()
                .enumerate()
                .take_while(|&(i, &c)| c >= (i + 1) as u32)
                .count() as u32;
            assert_eq!(h_index(&cites), expected);
        }
    }

    #[test]
    fn test_sleeping_beauty_linear_concave_and_error_guards() {
        // Exact linear ramp [0, 2, 4, 6]: l_t == c_t for all t -> B == 0.0, d_t == 0 -> t_a == 0
        let linear = beauty_coefficient(&[0, 2, 4, 6], true).unwrap();
        assert!(approx_eq(linear.beauty_coefficient, 0.0, 1e-12));
        assert_eq!(linear.awakening_time, 0);

        // Concave fast-rising curve [0, 9, 10]: l_1 = 5 < c_1 = 9 -> negative beauty B = (5-9)/9
        let concave = beauty_coefficient(&[0, 9, 10], true).unwrap();
        assert!(approx_eq(concave.beauty_coefficient, -4.0 / 9.0, 1e-12));
        assert_eq!(concave.awakening_time, 1);

        // Error validation: non-monotonic offsets and mismatched pub_years
        assert!(compute_h_index(&[0, 3, 2], &[1, 2, 3]).is_err());
        assert!(compute_q_factor(&[0, 1], &[5.0], QFactorBaseline::Fixed(f64::NAN)).is_err());
        assert!(sleeping_beauty(&[2000], &[0, 1, 2], &[2001, 2002], true).is_err());
    }
}
