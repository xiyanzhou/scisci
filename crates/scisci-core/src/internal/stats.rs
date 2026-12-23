//! Shared exact quantile and median helpers (NumPy linear-interpolation convention).

/// Exact linear-interpolation quantile (`numpy.percentile(..., method="linear")`)
/// from sorted `(value, multiplicity)` pairs with `total_count >= 1`.
#[inline]
pub(crate) fn weighted_linear_quantile(
    sorted_pairs: &[(f64, u64)],
    total_count: u64,
    q: f64,
) -> f64 {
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

/// Exact linear-interpolation median (`q = 0.50`) over sorted `(value, multiplicity)` pairs.
#[inline]
pub(crate) fn weighted_median(sorted_pairs: &[(f64, u64)], total_count: u64) -> f64 {
    weighted_linear_quantile(sorted_pairs, total_count, 0.50)
}

/// Exact linear-interpolation quantile on a non-empty sorted slice.
#[inline]
pub(crate) fn linear_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Exact $O(N)$ median of a non-empty finite slice (mutates slice ordering in place).
#[inline]
pub(crate) fn median_in_place(vals: &mut [f64]) -> f64 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_and_median_exact() {
        let expanded = [1.0, 1.0, 2.0, 5.0, 10.0, 10.0, 10.0];
        let pairs = [(1.0, 2u64), (2.0, 1), (5.0, 1), (10.0, 3)];
        for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let a = linear_quantile_sorted(&expanded, q);
            let b = weighted_linear_quantile(&pairs, 7, q);
            assert!((a - b).abs() <= 1e-12);
        }
        assert!((weighted_median(&pairs, 7) - 5.0).abs() <= 1e-12);

        let mut odd = [9.0, 1.0, 5.0, 2.0, 8.0];
        assert!((median_in_place(&mut odd) - 5.0).abs() <= 1e-12);

        let mut even = [10.0, 1.0, 4.0, 2.0];
        assert!((median_in_place(&mut even) - 3.0).abs() <= 1e-12);

        let mut single = [7.5];
        assert!((median_in_place(&mut single) - 7.5).abs() <= 1e-12);
    }
}
