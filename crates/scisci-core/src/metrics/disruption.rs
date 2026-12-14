//! Disruption index ($CD$ / $CD_t$) calculation (Funk & Owen-Smith 2017; Wu et al. 2019;
//! Park, Leahey & Funk 2023).
//!
//! Computes exact $n_i$, $n_j$, $n_k$, and $CD = (n_i - n_j) / (n_i + n_j + n_k)$ in parallel
//! across focus papers using dual CSR (`out_refs`) + CSC (`in_cites`) views and zero-allocation
//! thread-local 2-state markers.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::graph::{CsrGraph, MISSING_YEAR};
use crate::{NodeId, Result, ScisciError};

/// Maximum graph node count for which per-thread dense generation-stamped marker arrays
/// (`4 * N` bytes/thread) are allocated. Above this threshold, bounded-memory reusable
/// `FxHashMap` scratch buffers are used instead.
const DENSE_MARKER_MAX_NODES: usize = 2_000_000;

/// Minimum number of focus papers before Rayon parallelism is engaged.
const PAR_FOCUS_THRESHOLD: usize = 64;

/// Configuration for [`disruption_index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DisruptionConfig {
    /// Optional inclusive citation window `(lower, upper)` relative to the focal paper's
    /// publication year $y_p$: retains citing paper $c$ iff $l_c \le y_c - y_p \le u_c$
    /// (for example, `Some((0, 5))` for Park et al. 2023 $CD_5$).
    pub cite_window: Option<(i16, i16)>,
    /// Optional inclusive reference age window `(lower, upper)` relative to the focal paper's
    /// publication year $y_p$: retains reference $r$ iff $l_r \le y_p - y_r \le u_r$.
    pub ref_window: Option<(i16, i16)>,
    /// Policy when a paper has valid references (`|R(p)| > 0`) but zero citations (`|C(p)| == 0`)
    /// within the configured windows:
    /// - `false` (default, Wu 2019 / SciSciNet convention): returns `f64::NAN`.
    /// - `true` (strict Funk & Owen-Smith 2017 convention): returns `0.0` whenever `nk > 0`
    ///   (`f64::NAN` only if `|R(p)| == 0` or `ni + nj + nk == 0`).
    pub zero_if_uncited: bool,
}

/// Flat columnar output of [`disruption_index`].
///
/// Undefined / null disruption values are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct DisruptionResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Disruption index $CD(p) \in [-1, 1]$, or `f64::NAN` when undefined.
    pub disruption: Vec<f64>,
    /// Count $n_i = |C(p) \setminus U(p)|$: papers citing $p$ without citing any reference of $p$.
    pub ni: Vec<u32>,
    /// Count $n_j = |C(p) \cap U(p)|$: papers citing both $p$ and at least one reference of $p$.
    pub nj: Vec<u32>,
    /// Count $n_k = |U(p) \setminus C(p)|$: papers (excluding $p$) citing a reference of $p$
    /// without citing $p$.
    pub nk: Vec<u32>,
}

/// Thread-local reusable 2-state set tracker avoiding per-paper heap allocations.
enum PaperMarker {
    Dense {
        stamp: Vec<u32>,
        gen_cite: u32,
    },
    Hash {
        /// `1` = member of `C(p)` (unmatched so far); `2` = already counted in `U(p)`.
        states: FxHashMap<NodeId, u8>,
    },
}

impl PaperMarker {
    fn new(num_nodes: usize) -> Self {
        if num_nodes <= DENSE_MARKER_MAX_NODES {
            Self::Dense {
                stamp: vec![0u32; num_nodes],
                gen_cite: 0,
            }
        } else {
            Self::Hash {
                states: FxHashMap::default(),
            }
        }
    }

    #[inline]
    fn evaluate_paper(
        &mut self,
        p: NodeId,
        out_refs: &CsrGraph,
        in_cites: &CsrGraph,
        pub_years: Option<&[i16]>,
        config: &DisruptionConfig,
    ) -> (f64, u32, u32, u32) {
        let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
        let y_p: i32 = if needs_year {
            let years = pub_years.expect("validated pub_years presence");
            let yp = years[p as usize];
            if yp == MISSING_YEAR {
                return (f64::NAN, 0, 0, 0);
            }
            yp as i32
        } else {
            0
        };

        let ref_bounds = config.ref_window.map(|(lo, hi)| (lo as i32, hi as i32));
        let cite_bounds = config.cite_window.map(|(lo, hi)| (lo as i32, hi as i32));

        let (c_count, r_count, nj, nk) = match self {
            Self::Dense { stamp, gen_cite } => {
                // Reserve two consecutive non-zero generation tags: `g_c` and `g_u = g_c + 1`.
                let next_gen = gen_cite.wrapping_add(2);
                if next_gen == 0 || next_gen == u32::MAX || *gen_cite == 0 {
                    if *gen_cite != 0 {
                        stamp.fill(0);
                    }
                    *gen_cite = 1;
                } else {
                    *gen_cite = next_gen;
                }
                let g_c = *gen_cite;
                let g_u = g_c + 1;

                // Mark valid citing papers C(p).
                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p {
                        continue;
                    }
                    if let (Some((lc, uc)), Some(years)) = (cite_bounds, pub_years) {
                        let yc = years[c as usize];
                        if yc == MISSING_YEAR {
                            continue;
                        }
                        let delta = yc as i32 - y_p;
                        if delta < lc || delta > uc {
                            continue;
                        }
                    }
                    stamp[c as usize] = g_c;
                    c_count += 1;
                }

                // Scan U(p) = (Union_{r in R(p)} C(r)) \ {p}, windowed around focal year y_p.
                let mut r_count = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p {
                        continue;
                    }
                    if let (Some((lr, ur)), Some(years)) = (ref_bounds, pub_years) {
                        let yr = years[r as usize];
                        if yr == MISSING_YEAR {
                            continue;
                        }
                        let age = y_p - yr as i32;
                        if age < lr || age > ur {
                            continue;
                        }
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        // Explicitly exclude focal paper p from C(r) (fixes pyscisci bug #1)
                        // and guard against self-citations on reference r.
                        if u == p || u == r {
                            continue;
                        }
                        if let (Some((lc, uc)), Some(years)) = (cite_bounds, pub_years) {
                            let yu = years[u as usize];
                            if yu == MISSING_YEAR {
                                continue;
                            }
                            let delta = yu as i32 - y_p;
                            if delta < lc || delta > uc {
                                continue;
                            }
                        }
                        let slot = &mut stamp[u as usize];
                        if *slot == g_c {
                            *slot = g_u;
                            nj += 1;
                        } else if *slot != g_u {
                            *slot = g_u;
                            nk += 1;
                        }
                    }
                }
                (c_count, r_count, nj, nk)
            }
            Self::Hash { states } => {
                if states.capacity() > 65_536 {
                    *states = FxHashMap::default();
                } else {
                    states.clear();
                }

                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p {
                        continue;
                    }
                    if let (Some((lc, uc)), Some(years)) = (cite_bounds, pub_years) {
                        let yc = years[c as usize];
                        if yc == MISSING_YEAR {
                            continue;
                        }
                        let delta = yc as i32 - y_p;
                        if delta < lc || delta > uc {
                            continue;
                        }
                    }
                    states.insert(c, 1);
                    c_count += 1;
                }

                let mut r_count = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p {
                        continue;
                    }
                    if let (Some((lr, ur)), Some(years)) = (ref_bounds, pub_years) {
                        let yr = years[r as usize];
                        if yr == MISSING_YEAR {
                            continue;
                        }
                        let age = y_p - yr as i32;
                        if age < lr || age > ur {
                            continue;
                        }
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        if u == p || u == r {
                            continue;
                        }
                        if let (Some((lc, uc)), Some(years)) = (cite_bounds, pub_years) {
                            let yu = years[u as usize];
                            if yu == MISSING_YEAR {
                                continue;
                            }
                            let delta = yu as i32 - y_p;
                            if delta < lc || delta > uc {
                                continue;
                            }
                        }
                        match states.get_mut(&u) {
                            Some(state) => {
                                if *state == 1 {
                                    *state = 2;
                                    nj += 1;
                                }
                            }
                            None => {
                                states.insert(u, 2);
                                nk += 1;
                            }
                        }
                    }
                }
                (c_count, r_count, nj, nk)
            }
        };

        let ni = c_count - nj;
        let score = if r_count == 0 {
            f64::NAN
        } else if c_count == 0 {
            if config.zero_if_uncited && nk > 0 {
                0.0
            } else {
                f64::NAN
            }
        } else {
            let denom = (ni as u64) + (nj as u64) + (nk as u64);
            if denom > 0 {
                (ni as f64 - nj as f64) / (denom as f64)
            } else {
                f64::NAN
            }
        };

        (score, ni, nj, nk)
    }
}

/// Computes the disruption index $CD(p)$ and exact counts $(n_i, n_j, n_k)$ for focal papers.
///
/// - `out_refs`: square CSR `citing -> cited` graph (`N x N`).
/// - `in_cites`: square CSC `cited -> citing` transpose (`N x N`).
/// - `pub_years`: optional publication years slice of length `N` (required when `cite_window`
///   or `ref_window` is `Some`). Entries equal to [`MISSING_YEAR`] are treated as missing.
/// - `focus_papers`: optional subset of dense paper IDs to evaluate (preserves exact order and
///   retains zero-citation papers). When `None`, evaluates all papers `0..N`.
pub fn disruption_index(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    focus_papers: Option<&[NodeId]>,
    config: &DisruptionConfig,
) -> Result<DisruptionResult> {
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
    if let Some((lo, hi)) = config.cite_window {
        if lo > hi {
            return Err(ScisciError::InvalidInput(format!(
                "cite_window lower bound ({lo}) exceeds upper bound ({hi})"
            )));
        }
    }
    if let Some((lo, hi)) = config.ref_window {
        if lo > hi {
            return Err(ScisciError::InvalidInput(format!(
                "ref_window lower bound ({lo}) exceeds upper bound ({hi})"
            )));
        }
    }
    let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
    match pub_years {
        Some(years) => {
            if years.len() != n {
                return Err(ScisciError::InvalidInput(format!(
                    "pub_years length ({}) must equal num_nodes ({n})",
                    years.len()
                )));
            }
        }
        None if needs_year => {
            return Err(ScisciError::InvalidInput(
                "pub_years is required when cite_window or ref_window is configured".to_string(),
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
        return Ok(DisruptionResult {
            paper_ids,
            disruption: Vec::new(),
            ni: Vec::new(),
            nj: Vec::new(),
            nk: Vec::new(),
        });
    }

    let mut disruption = vec![0.0f64; m];
    let mut ni = vec![0u32; m];
    let mut nj = vec![0u32; m];
    let mut nk = vec![0u32; m];

    if m < PAR_FOCUS_THRESHOLD {
        let mut marker = PaperMarker::new(n);
        for idx in 0..m {
            let (d, i, j, k) =
                marker.evaluate_paper(paper_ids[idx], out_refs, in_cites, pub_years, config);
            disruption[idx] = d;
            ni[idx] = i;
            nj[idx] = j;
            nk[idx] = k;
        }
    } else {
        let tuples: Vec<(f64, u32, u32, u32)> = paper_ids
            .par_iter()
            .map_init(
                || PaperMarker::new(n),
                |marker, &p| marker.evaluate_paper(p, out_refs, in_cites, pub_years, config),
            )
            .collect();
        for (idx, (d, i, j, k)) in tuples.into_iter().enumerate() {
            disruption[idx] = d;
            ni[idx] = i;
            nj[idx] = j;
            nk[idx] = k;
        }
    }

    Ok(DisruptionResult {
        paper_ids,
        disruption,
        ni,
        nj,
        nk,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn disruption_maximally_disruptive_and_consolidating_papers() {
        // Paper 0 (ref) <- Paper 1 (focal disruptive) <- Paper 2 (cites ONLY 1)
        // Paper 0 (ref) <- Paper 3 (focal consolidating) <- Paper 4 (cites BOTH 3 and 0)
        // Wait: keep the two focal systems disjoint so Paper 4 doesn't affect Paper 1's U(1):
        // System A (disruptive): 1 -> 0, 2 -> 1
        // System B (consolidating): 4 -> 3, 5 -> 4, 5 -> 3
        let out_refs =
            CsrGraph::from_edge_pairs(6, &[(1, 0), (2, 1), (4, 3), (5, 4), (5, 3)], true).unwrap();
        let in_cites = out_refs.transpose();

        let res = disruption_index(
            &out_refs,
            &in_cites,
            None,
            Some(&[1, 4, 0, 2]),
            &DisruptionConfig::default(),
        )
        .unwrap();

        assert_eq!(res.paper_ids, vec![1, 4, 0, 2]);

        // Paper 1: R(1)={0}, C(1)={2}, U(1)=C(0)\{1}=empty => ni=1, nj=0, nk=0 => CD=1.0!
        // (Fixes pyscisci bug that failed to exclude focal paper 1 from C(0), yielding 0.5!)
        assert_eq!((res.ni[0], res.nj[0], res.nk[0]), (1, 0, 0));
        assert_close(res.disruption[0], 1.0, 1e-12);

        // Paper 4: R(4)={3}, C(4)={5}, U(4)=C(3)\{4}={5} => ni=0, nj=1, nk=0 => CD=-1.0!
        assert_eq!((res.ni[1], res.nj[1], res.nk[1]), (0, 1, 0));
        assert_close(res.disruption[1], -1.0, 1e-12);

        // Paper 0: R(0)=empty => NaN even though C(0)={1}
        assert_eq!((res.ni[2], res.nj[2], res.nk[2]), (1, 0, 0));
        assert!(res.disruption[2].is_nan());

        // Paper 2: C(2)=empty, R(2)={1}, U(2)=C(1)\{2}=empty => preserved in focus_papers as NaN!
        assert_eq!((res.ni[3], res.nj[3], res.nk[3]), (0, 0, 0));
        assert!(res.disruption[3].is_nan());
    }

    #[test]
    fn disruption_park2023_cd5_window_relative_to_focal_year() {
        // Paper 0 (ref, year 1990)
        // Paper 1 (focal, year 2000) cites Paper 0
        // Paper 2 (year 2002, delta = +2 <= 5): cites ONLY 1 -> contributes to ni
        // Paper 3 (year 2004, delta = +4 <= 5): cites BOTH 1 and 0 -> contributes to nj
        // Paper 4 (year 2005, delta = +5 <= 5): cites ONLY 0 -> contributes to nk
        //   NOTE: Paper 4 has y_4 - y_0 = 15 > 5, so pyscisci's buggy `CitingYear - CitedYear <= 5`
        //   WRONGFULLY excluded Paper 4! Under Park 2023 CD_5 (windowed around focal y_1=2000),
        //   Paper 4 has y_4 - y_1 = 5 <= 5, so it MUST be included in nk!
        // Paper 5 (year 2006, delta = +6 > 5): cites ONLY 1 -> OUTSIDE CD_5!
        // Paper 6 (year 1995, delta = -5 < 0): cites ONLY 0 -> OUTSIDE CD_5 (0..=5)!
        let years = [1990i16, 2000, 2002, 2004, 2005, 2006, 1995];
        let out_refs = CsrGraph::from_edge_pairs(
            7,
            &[(1, 0), (2, 1), (3, 1), (3, 0), (4, 0), (5, 1), (6, 0)],
            true,
        )
        .unwrap();
        let in_cites = out_refs.transpose();

        let cd5 = disruption_index(
            &out_refs,
            &in_cites,
            Some(&years),
            Some(&[1]),
            &DisruptionConfig {
                cite_window: Some((0, 5)),
                ref_window: None,
                zero_if_uncited: false,
            },
        )
        .unwrap();

        // Within [2000, 2005]: ni=1 (paper 2), nj=1 (paper 3), nk=1 (paper 4) => CD_5 = 0.0
        assert_eq!((cd5.ni[0], cd5.nj[0], cd5.nk[0]), (1, 1, 1));
        assert_close(cd5.disruption[0], 0.0, 1e-12);

        // Unwindowed: ni=2 (papers 2, 5), nj=1 (paper 3), nk=2 (papers 4, 6) => CD = (2-1)/5 = 0.2
        let full = disruption_index(
            &out_refs,
            &in_cites,
            None,
            Some(&[1]),
            &DisruptionConfig::default(),
        )
        .unwrap();
        assert_eq!((full.ni[0], full.nj[0], full.nk[0]), (2, 1, 2));
        assert_close(full.disruption[0], 0.2, 1e-12);

        // ref_window = (0, 5): reference 0 has age 2000 - 1990 = 10 > 5 -> R(1) empty -> NaN
        let ref_win = disruption_index(
            &out_refs,
            &in_cites,
            Some(&years),
            Some(&[1]),
            &DisruptionConfig {
                cite_window: None,
                ref_window: Some((0, 5)),
                zero_if_uncited: false,
            },
        )
        .unwrap();
        assert!(ref_win.disruption[0].is_nan());
    }

    #[test]
    fn disruption_zero_if_uncited_and_dense_vs_hash_marker_parity() {
        // Paper 0 (ref) <- Paper 1 (uncited focal), Paper 2 cites 0 (nk = 1)
        let out_refs = CsrGraph::from_edge_pairs(3, &[(1, 0), (2, 0)], true).unwrap();
        let in_cites = out_refs.transpose();

        let wu = disruption_index(
            &out_refs,
            &in_cites,
            None,
            Some(&[1]),
            &DisruptionConfig {
                zero_if_uncited: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(wu.disruption[0].is_nan());
        assert_eq!((wu.ni[0], wu.nj[0], wu.nk[0]), (0, 0, 1));

        let funk = disruption_index(
            &out_refs,
            &in_cites,
            None,
            Some(&[1]),
            &DisruptionConfig {
                zero_if_uncited: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_close(funk.disruption[0], 0.0, 1e-12);

        // Dense vs Hash marker exact parity on a 100-paper DAG (also tests Rayon path)
        let n = 100usize;
        let mut edges = Vec::new();
        for p in 1..n as u32 {
            for r in p.saturating_sub(5)..p {
                edges.push((p, r));
            }
        }
        let dag = CsrGraph::from_edge_pairs(n, &edges, true).unwrap();
        let dag_t = dag.transpose();
        let par_res =
            disruption_index(&dag, &dag_t, None, None, &DisruptionConfig::default()).unwrap();

        let mut hash_marker = PaperMarker::Hash {
            states: FxHashMap::default(),
        };
        for p in 0..n {
            let (hd, hi, hj, hk) = hash_marker.evaluate_paper(
                p as NodeId,
                &dag,
                &dag_t,
                None,
                &DisruptionConfig::default(),
            );
            assert_eq!((par_res.ni[p], par_res.nj[p], par_res.nk[p]), (hi, hj, hk));
            if hd.is_nan() {
                assert!(par_res.disruption[p].is_nan());
            } else {
                assert_close(par_res.disruption[p], hd, 1e-12);
            }
        }
    }
}
