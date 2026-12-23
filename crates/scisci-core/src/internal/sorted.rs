//! Generic sorted-slice intersection (adaptive merge/galloping), run-length encoding,
//! and deterministic label renumbering.

/// Minimum ratio `long.len() / short.len()` to switch from linear merge to galloping search.
pub(crate) const GALLOP_RATIO_THRESHOLD: usize = 16;

/// Exponential (galloping) search finding the first index `>= start` where `slice[idx] >= target`.
#[inline]
pub(crate) fn gallop_lower_bound<T: Ord>(slice: &[T], start: usize, target: &T) -> usize {
    let len = slice.len();
    if start >= len || &slice[start] >= target {
        return start;
    }
    let mut step = 1usize;
    let mut lo = start;
    let mut hi = start + 1;
    while hi < len && &slice[hi] < target {
        lo = hi;
        step <<= 1;
        hi = start.saturating_add(step).min(len);
    }
    // Binary search in `(lo, hi]` where `slice[lo] < target`.
    let rel = slice[lo + 1..hi].partition_point(|v| v < target);
    lo + 1 + rel
}

/// Counts common elements in two strictly ascending slices using adaptive merge/gallop.
#[inline]
pub(crate) fn intersect_count_ord<T: Ord + Copy>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };

    if short[short.len() - 1] < long[0] || long[long.len() - 1] < short[0] {
        return 0;
    }

    if long.len() >= short.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        intersect_count_gallop_ord(short, long)
    } else {
        intersect_count_merge_ord(short, long)
    }
}

#[inline]
pub(crate) fn intersect_count_merge_ord<T: Ord + Copy>(a: &[T], b: &[T]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() && j < b.len() {
        let x = a[i];
        let y = b[j];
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

#[inline]
pub(crate) fn intersect_count_gallop_ord<T: Ord + Copy>(short: &[T], long: &[T]) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    let long_len = long.len();
    for target in short {
        pos = gallop_lower_bound(long, pos, target);
        if pos >= long_len {
            break;
        }
        if long[pos] == *target {
            count += 1;
            pos += 1;
        }
    }
    count
}

/// Returns `true` if two strictly ascending slices share at least one element.
#[inline]
pub(crate) fn has_intersection_ord<T: Ord + Copy>(a: &[T], b: &[T]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };

    if short[short.len() - 1] < long[0] || long[long.len() - 1] < short[0] {
        return false;
    }

    if long.len() >= short.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos = 0usize;
        let long_len = long.len();
        for target in short {
            pos = gallop_lower_bound(long, pos, target);
            if pos >= long_len {
                return false;
            }
            if long[pos] == *target {
                return true;
            }
        }
        false
    } else {
        let mut i = 0usize;
        let mut j = 0usize;
        while i < short.len() && j < long.len() {
            let x = short[i];
            let y = long[j];
            if x == y {
                return true;
            }
            if x < y {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

/// Invokes `f(value, idx_a, idx_b)` for every common element in strictly ascending slices `a` and `b`.
#[inline]
pub(crate) fn intersect_indexed_ord<T: Ord + Copy, F>(a: &[T], b: &[T], mut f: F)
where
    F: FnMut(T, usize, usize),
{
    if a.is_empty() || b.is_empty() {
        return;
    }
    if a[a.len() - 1] < b[0] || b[b.len() - 1] < a[0] {
        return;
    }

    if b.len() >= a.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_b = 0usize;
        let len_b = b.len();
        for (idx_a, target) in a.iter().enumerate() {
            pos_b = gallop_lower_bound(b, pos_b, target);
            if pos_b >= len_b {
                break;
            }
            if b[pos_b] == *target {
                f(*target, idx_a, pos_b);
                pos_b += 1;
            }
        }
    } else if a.len() >= b.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_a = 0usize;
        let len_a = a.len();
        for (idx_b, target) in b.iter().enumerate() {
            pos_a = gallop_lower_bound(a, pos_a, target);
            if pos_a >= len_a {
                break;
            }
            if a[pos_a] == *target {
                f(*target, pos_a, idx_b);
                pos_a += 1;
            }
        }
    } else {
        let mut i = 0usize;
        let mut j = 0usize;
        while i < a.len() && j < b.len() {
            let x = a[i];
            let y = b[j];
            if x == y {
                f(x, i, j);
                i += 1;
                j += 1;
            } else if x < y {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
}

/// Run-length encodes a sorted slice into `(value, multiplicity)` pairs, reusing `out`.
#[inline]
pub(crate) fn rle_sorted<T: Copy + Eq>(sorted: &[T], out: &mut Vec<(T, u32)>) {
    out.clear();
    let mut i = 0;
    let n = sorted.len();
    while i < n {
        let item = sorted[i];
        let mut end = i + 1;
        while end < n && sorted[end] == item {
            end += 1;
        }
        out.push((item, (end - i) as u32));
        i = end;
    }
}

/// Deterministically renumbers `labels` in-place into `0..num_groups` in ascending order of
/// each group's smallest member index.
pub(crate) fn renumber_deterministic(labels: &mut [u32]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gallop_and_intersect_ord_parity_u32_and_u64() {
        let short32: Vec<u32> = vec![1, 5, 19, 100, 499];
        let long32: Vec<u32> = (0..600).collect();
        assert_eq!(intersect_count_ord(&short32, &long32), 5);
        assert_eq!(
            intersect_count_merge_ord(&short32, &long32),
            intersect_count_gallop_ord(&short32, &long32)
        );
        assert!(has_intersection_ord(&short32, &long32));
        assert!(!has_intersection_ord(&[1000u32, 2000], &long32));

        let mut hits = Vec::new();
        intersect_indexed_ord(&short32, &long32, |v, ia, ib| hits.push((v, ia, ib)));
        assert_eq!(
            hits,
            vec![
                (1, 0, 1),
                (5, 1, 5),
                (19, 2, 19),
                (100, 3, 100),
                (499, 4, 499)
            ]
        );

        let mut hits_rev = Vec::new();
        intersect_indexed_ord(&long32, &short32, |v, ia, ib| hits_rev.push((v, ia, ib)));
        assert_eq!(
            hits_rev,
            vec![
                (1, 1, 0),
                (5, 5, 1),
                (19, 19, 2),
                (100, 100, 3),
                (499, 499, 4)
            ]
        );

        let short64: Vec<u64> = vec![10, 50, 999];
        let long64: Vec<u64> = (0..1000).filter(|x| x % 2 == 0).collect();
        assert_eq!(intersect_count_ord(&short64, &long64), 2);
        assert_eq!(intersect_count_ord(&long64, &short64), 2);
    }

    #[test]
    fn rle_and_renumber_deterministic_exact() {
        let mut out = Vec::new();
        rle_sorted(&[2u32, 2, 2, 5, 9, 9], &mut out);
        assert_eq!(out, vec![(2, 3), (5, 1), (9, 2)]);
        rle_sorted::<u32>(&[], &mut out);
        assert!(out.is_empty());

        let mut labels = vec![7u32, 3, 7, 1, 3, 9];
        let k = renumber_deterministic(&mut labels);
        assert_eq!(k, 4);
        assert_eq!(labels, vec![0, 1, 0, 2, 1, 3]);
    }
}
