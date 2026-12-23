//! Shared scratch-buffer lifecycle, generation-stamp tracking, and citation-graph validation.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::graph::{CsrGraph, MISSING_YEAR};
use crate::{NodeId, Result, ScisciError};

/// Default hash-table capacity cap above which reusable scratch maps/sets are dropped and
/// recreated instead of pinning mega-paper memory across threads.
pub(crate) const HASH_SHRINK_THRESHOLD: usize = 65_536;

/// Clear `map`, or reallocate it empty if its capacity exceeds [`HASH_SHRINK_THRESHOLD`].
#[inline]
pub(crate) fn reset_map<K, V>(map: &mut FxHashMap<K, V>) {
    if map.capacity() > HASH_SHRINK_THRESHOLD {
        *map = FxHashMap::default();
    } else {
        map.clear();
    }
}

/// Clear `set`, or reallocate it empty if its capacity exceeds [`HASH_SHRINK_THRESHOLD`].
#[inline]
pub(crate) fn reset_set<K>(set: &mut FxHashSet<K>) {
    if set.capacity() > HASH_SHRINK_THRESHOLD {
        *set = FxHashSet::default();
    } else {
        set.clear();
    }
}

/// Clear `vec`, or reallocate it empty if its capacity exceeds `cap_limit`.
#[inline]
pub(crate) fn reset_vec<T>(vec: &mut Vec<T>, cap_limit: usize) {
    if vec.capacity() > cap_limit {
        *vec = Vec::new();
    } else {
        vec.clear();
    }
}

/// Advance a single generation stamp, zeroing `stamp` on wraparound to `0`.
#[inline]
pub(crate) fn next_gen(stamp: &mut [u32], gen: &mut u32) -> u32 {
    let next = gen.wrapping_add(1);
    if next == 0 {
        stamp.fill(0);
        *gen = 1;
    } else {
        *gen = next;
    }
    *gen
}

/// Advance a two-state generation stamp pair `(g_c, g_u = g_c + 1)`, zeroing `stamp` on wraparound.
#[inline]
pub(crate) fn next_gen_pair(stamp: &mut [u32], gen: &mut u32) -> (u32, u32) {
    let next = gen.wrapping_add(2);
    if next == 0 || next == u32::MAX || *gen == 0 {
        if *gen != 0 {
            stamp.fill(0);
        }
        *gen = 1;
    } else {
        *gen = next;
    }
    (*gen, *gen + 1)
}

/// Validate that `out_refs` is square and `in_cites` has identical dimensions, returning `num_nodes`.
pub(crate) fn validate_square_citation_graphs(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
) -> Result<usize> {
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
    Ok(n)
}

/// Validate optional `focus_nodes` bounds against `n`, returning owned target IDs (all `0..n` if `None`).
pub(crate) fn resolve_focus_nodes(
    focus_nodes: Option<&[NodeId]>,
    n: usize,
    entity_label: &str,
) -> Result<Vec<NodeId>> {
    match focus_nodes {
        Some(ids) => {
            for &id in ids {
                if (id as usize) >= n {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus {entity_label} {id} out of bounds for {n} {entity_label}s"
                    )));
                }
            }
            Ok(ids.to_vec())
        }
        None => Ok((0..n as NodeId).collect()),
    }
}

/// Validate that an optional inclusive `(lo, hi)` year window satisfies `lo <= hi`.
pub(crate) fn validate_year_window(window: Option<(i16, i16)>, name: &str) -> Result<()> {
    if let Some((lo, hi)) = window {
        if lo > hi {
            return Err(ScisciError::InvalidInput(format!(
                "{name} lower bound ({lo}) exceeds upper bound ({hi})"
            )));
        }
    }
    Ok(())
}

/// Validate optional `pub_years` length against `n`, requiring `Some` when `required == true`.
pub(crate) fn validate_pub_years_opt(
    pub_years: Option<&[i16]>,
    n: usize,
    required: bool,
    required_msg: &str,
) -> Result<()> {
    match pub_years {
        Some(years) => {
            if years.len() != n {
                return Err(ScisciError::InvalidInput(format!(
                    "pub_years length ({}) must equal num_nodes ({n})",
                    years.len()
                )));
            }
            Ok(())
        }
        None if required => Err(ScisciError::InvalidInput(required_msg.to_string())),
        None => Ok(()),
    }
}

/// Returns `true` if citing paper `u` satisfies optional citation window `lo <= y_u - y_p <= hi`.
#[inline]
pub(crate) fn passes_cite_window(
    u: NodeId,
    y_p: i32,
    cite_bounds: Option<(i32, i32)>,
    pub_years: Option<&[i16]>,
) -> bool {
    if let (Some((lc, uc)), Some(years)) = (cite_bounds, pub_years) {
        let yu = years[u as usize];
        if yu == MISSING_YEAR {
            return false;
        }
        let delta = i32::from(yu) - y_p;
        if delta < lc || delta > uc {
            return false;
        }
    }
    true
}

/// Returns `true` if reference paper `r` satisfies optional reference age window `lo <= y_p - y_r <= hi`.
#[inline]
pub(crate) fn passes_ref_window(
    r: NodeId,
    y_p: i32,
    ref_bounds: Option<(i32, i32)>,
    pub_years: Option<&[i16]>,
) -> bool {
    if let (Some((lr, ur)), Some(years)) = (ref_bounds, pub_years) {
        let yr = years[r as usize];
        if yr == MISSING_YEAR {
            return false;
        }
        let age = y_p - i32::from(yr);
        if age < lr || age > ur {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_stamp_wraparound_resets_buffer() {
        let mut stamp = vec![u32::MAX; 4];
        let mut g = u32::MAX;
        assert_eq!(next_gen(&mut stamp, &mut g), 1);
        assert_eq!(stamp, vec![0; 4]);

        let mut stamp2 = vec![5u32; 4];
        let mut g2 = u32::MAX - 1;
        assert_eq!(next_gen_pair(&mut stamp2, &mut g2), (1, 2));
        assert_eq!(stamp2, vec![0; 4]);
    }

    #[test]
    fn reset_helpers_shrink_when_oversized() {
        let mut v: Vec<u32> = Vec::with_capacity(128);
        v.push(1);
        reset_vec(&mut v, 64);
        assert!(v.is_empty());
        assert_eq!(v.capacity(), 0);

        let mut m: FxHashMap<u32, u32> = FxHashMap::default();
        m.insert(1, 2);
        reset_map(&mut m);
        assert!(m.is_empty());

        let mut s: FxHashSet<u32> = FxHashSet::default();
        s.insert(1);
        reset_set(&mut s);
        assert!(s.is_empty());
    }

    #[test]
    fn year_window_predicates_honor_missing_year() {
        let years = [2000i16, 2005, 2006, 1995, MISSING_YEAR];
        assert!(passes_cite_window(1, 2000, Some((0, 5)), Some(&years)));
        assert!(!passes_cite_window(2, 2000, Some((0, 5)), Some(&years)));
        assert!(!passes_cite_window(4, 2000, Some((0, 5)), Some(&years)));

        assert!(passes_ref_window(3, 2000, Some((0, 5)), Some(&years)));
        assert!(!passes_ref_window(3, 2000, Some((0, 4)), Some(&years)));
        assert!(!passes_ref_window(4, 2000, Some((0, 10)), Some(&years)));
    }
}
