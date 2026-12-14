//! Disruption index ($CD$ / $CD_t$ / $DI_l$ / $DI_{\text{nok}}$ / $m$-index) and
//! multi-dimensional citation impact (Funk & Owen-Smith 2017; Wu, Wang & Evans 2019;
//! Wu & Yan 2019; Bornmann et al. 2020; Bu, Waltman & Huang 2021; Park, Leahey & Funk 2023).
//!
//! Computes exact $n_i$, $n_{j,l}$, $n_k$, $DI_l$, $DI_l^{\text{nok}}$, decomposed disruption
//! ($D_{\text{disrupt},l}$) and consolidation ($D_{\text{consolidate},l}$), Park/Funk $m$-index
//! ($DI_l \cdot (n_i + n_{j,l})$), standalone fast $DI_l^{\text{nok}}$ (skipping $n_k$), and
//! Bu et al. (2021 *QSS*) citation depth, breadth, induced-subgraph component count, and
//! bibliographic-coupling dependence in parallel via Rayon using flat CSR/CSC views and
//! reusable thread-local scratch buffers.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::graph::{has_intersection, intersect_count, CsrGraph, MISSING_YEAR};
use crate::{NodeId, Result, ScisciError};

/// Maximum graph node count for which per-thread dense generation-stamped marker arrays
/// are allocated. Above this threshold, bounded-memory reusable `FxHashMap` scratch buffers
/// are used instead.
const DENSE_MARKER_MAX_NODES: usize = 2_000_000;

/// Minimum number of focus papers before Rayon parallelism is engaged.
const PAR_FOCUS_THRESHOLD: usize = 64;

/// Minimum ratio `long.len() / short.len()` to switch from merge scan to galloping search.
const GALLOP_RATIO_THRESHOLD: usize = 16;

/// Capacity cap above which reusable thread-local scratch buffers are reallocated to avoid
/// pinning excessive memory after processing a mega-cited paper.
const SCRATCH_SHRINK_THRESHOLD: usize = 262_144;

/// Configuration for [`disruption_index`] and [`disruption_nok`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    /// - `true` (strict Funk & Owen-Smith 2017 convention): returns `0.0` for `disruption`,
    ///   `d_disrupt`, and `d_consolidate` whenever `nk > 0` (`f64::NAN` only if `|R(p)| == 0`
    ///   or `ni + nj + nk == 0`). `di_nok` and `m_index` remain `f64::NAN` when uncited.
    pub zero_if_uncited: bool,
    /// Shared-reference consolidation threshold $l \ge 1$ (Bornmann, Devarakonda, Tekles &
    /// Chacko 2020 *Scientometrics* 122:1825).
    ///
    /// - `1` (default): classic $CD$ ($n_j = |\{c \in C(p) : s_p(c) \ge 1\}|$).
    /// - `5`: Bornmann et al. (2020) $DI_5$ ($n_{j,5} = |\{c \in C(p) : s_p(c) \ge 5\}|$).
    ///
    /// **Important**: Citing papers with $1 \le s_p(c) < l$ are excluded from **both** $n_i$
    /// ($s_p(c) = 0$) and $n_{j,l}$ ($s_p(c) \ge l$).
    pub threshold_l: u32,
    /// Shared-reference threshold $l_k \ge 1$ for $n_k$ (default `1`, matching Bornmann et al.
    /// 2020). When $> 1$, a non-citing paper $u \in U(p) \setminus C(p)$ is counted in $n_k$
    /// only if $|R(u) \cap R(p)| \ge \text{nk\_threshold}$.
    pub nk_threshold: u32,
}

impl Default for DisruptionConfig {
    fn default() -> Self {
        Self {
            cite_window: None,
            ref_window: None,
            zero_if_uncited: false,
            threshold_l: 1,
            nk_threshold: 1,
        }
    }
}

/// Flat columnar output of [`disruption_index`].
///
/// Undefined / null values are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct DisruptionResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Disruption index $DI_l(p) = (n_i - n_{j,l}) / (n_i + n_{j,l} + n_k) \in [-1, 1]$,
    /// or `f64::NAN` when undefined. Recovers classic $CD$ when `threshold_l == 1`.
    pub disruption: Vec<f64>,
    /// Count $n_i = |\{c \in C(p) : s_p(c) = 0\}|$: papers citing $p$ without citing any
    /// reference of $p$.
    pub ni: Vec<u32>,
    /// Count $n_{j,l} = |\{c \in C(p) : s_p(c) \ge l\}|$: papers citing $p$ and at least $l$
    /// references of $p$.
    pub nj: Vec<u32>,
    /// Count $n_k$: papers (excluding $p$) citing at least `nk_threshold` references of $p$
    /// without citing $p$.
    pub nk: Vec<u32>,
    /// No-$n_k$ disruption index $DI_l^{\text{nok}}(p) = (n_i - n_{j,l}) / (n_i + n_{j,l}) \in [-1, 1]$
    /// (Wu & Yan 2019; Bornmann et al. 2020), or `f64::NAN` if $|R(p)| = 0$ or $n_i + n_{j,l} = 0$.
    pub di_nok: Vec<f64>,
    /// Decomposed disruption component $D_{\text{disrupt},l} = n_i / (n_i + n_{j,l} + n_k) \in [0, 1]$
    /// (Wu et al. 2019; Bornmann & Tekles 2021).
    pub d_disrupt: Vec<f64>,
    /// Decomposed consolidation component $D_{\text{consolidate},l} = n_{j,l} / (n_i + n_{j,l} + n_k) \in [0, 1]$
    /// (satisfies $DI_l = D_{\text{disrupt},l} - D_{\text{consolidate},l}$).
    pub d_consolidate: Vec<f64>,
    /// Funk & Owen-Smith (2017 Eq. 2) / Park, Leahey & Funk (2023 *Nature*) $m$-index
    /// $m_t(p) = DI_l(p) \cdot (n_i + n_{j,l})$ (equals $CD_t \cdot C_t$ for $l = 1$),
    /// or `f64::NAN` when undefined. Distinct from Hirsch's author $m$-quotient ($h / \text{career\_years}$).
    pub m_index: Vec<f64>,
}

/// Flat columnar output of standalone [`disruption_nok`] (Wu & Yan 2019; Bornmann et al. 2020).
///
/// Omits $n_k$ completely by intersecting $R(c)$ and $R(p)$ directly for each citing paper
/// $c \in C(p)$.
#[derive(Debug, Clone, PartialEq)]
pub struct DisruptionNokResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// $DI_l^{\text{nok}}(p) = (n_i - n_{j,l}) / (n_i + n_{j,l}) \in [-1, 1]$, or `f64::NAN`.
    pub di_nok: Vec<f64>,
    /// Count $n_i = |\{c \in C(p) : s_p(c) = 0\}|$.
    pub ni: Vec<u32>,
    /// Count $n_{j,l} = |\{c \in C(p) : s_p(c) \ge l\}|$.
    pub nj: Vec<u32>,
}

/// Configuration for [`multidimensional_impact`] (Bu, Waltman & Huang 2021 *QSS*).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MultidimensionalImpactConfig {
    /// Optional inclusive citation window `(lower, upper)` relative to focal paper year $y_p$.
    pub cite_window: Option<(i16, i16)>,
    /// Optional inclusive reference age window `(lower, upper)` relative to focal paper year $y_p$.
    pub ref_window: Option<(i16, i16)>,
}

/// Flat columnar output of [`multidimensional_impact`] (Bu, Waltman & Huang 2021
/// *Quantitative Science Studies* 2(1):155–183).
///
/// Undefined / null ratios (e.g., when $CP = |C(p)| = 0$, or $|R(p)| = 0$ for `*_cited` /
/// dependence metrics) are encoded as `f64::NAN`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultidimensionalImpactResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Number of valid citing papers $CP = |C(p)|$.
    pub citing_count: Vec<u32>,
    /// Total internal citation links among citing papers
    /// $TR_{\text{citing}} = \sum_{c \in C(p)} |R(c) \cap C(p)|$ (excluding self-loops).
    pub tr_citing: Vec<u64>,
    /// Citation depth ($MR_{\text{citing}} = TR_{\text{citing}} / CP$), or `f64::NAN` if $CP = 0$.
    pub citation_depth: Vec<f64>,
    /// Share of citing papers that cite at least one other citing paper
    /// ($PCP_{\text{citing} > 0}$), or `f64::NAN` if $CP = 0$.
    pub pcp_citing_gt0: Vec<f64>,
    /// Citation breadth ($PCP_{\text{citing} = 0} = 1 - PCP_{\text{citing} > 0}$),
    /// or `f64::NAN` if $CP = 0$.
    pub citation_breadth: Vec<f64>,
    /// Number of weakly connected components of the induced citation subgraph $G_C(p)$
    /// (`0` if $CP = 0$, `1` if $CP = 1$).
    pub citing_components: Vec<u32>,
    /// Normalized component breadth $\text{citing\_components} / CP \in (0, 1]$,
    /// or `f64::NAN` if $CP = 0$.
    pub normalized_citing_components: Vec<f64>,
    /// Total shared references between citing papers and focal paper references:
    /// $TR_{\text{cited}} = \sum_{c \in C(p)} |R(c) \cap R(p)|$.
    pub tr_cited: Vec<u64>,
    /// Focal-citer bibliographic coupling depth ($MR_{\text{cited}} = TR_{\text{cited}} / CP$),
    /// or `f64::NAN` if $CP = 0$ or $|R(p)| = 0$.
    pub mean_shared_refs: Vec<f64>,
    /// Citation dependence ($PCP_{\text{cited} > 0} = n_j / CP$),
    /// or `f64::NAN` if $CP = 0$ or $|R(p)| = 0$.
    pub citation_dependence: Vec<f64>,
    /// Citation independence ($PCP_{\text{cited} = 0} = n_i / CP = (1 + DI_{\text{nok}}) / 2$),
    /// or `f64::NAN` if $CP = 0$ or $|R(p)| = 0$.
    pub citation_independence: Vec<f64>,
}

// ============================================================================
// Validation & Derived Score Helpers
// ============================================================================

fn validate_citation_inputs(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    focus_papers: Option<&[NodeId]>,
    cite_window: Option<(i16, i16)>,
    ref_window: Option<(i16, i16)>,
) -> Result<Vec<NodeId>> {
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
    if let Some((lo, hi)) = cite_window {
        if lo > hi {
            return Err(ScisciError::InvalidInput(format!(
                "cite_window lower bound ({lo}) exceeds upper bound ({hi})"
            )));
        }
    }
    if let Some((lo, hi)) = ref_window {
        if lo > hi {
            return Err(ScisciError::InvalidInput(format!(
                "ref_window lower bound ({lo}) exceeds upper bound ({hi})"
            )));
        }
    }
    let needs_year = cite_window.is_some() || ref_window.is_some();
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

    match focus_papers {
        Some(ids) => {
            for &id in ids {
                if (id as usize) >= n {
                    return Err(ScisciError::InvalidInput(format!(
                        "focus paper {id} out of bounds for {n} papers"
                    )));
                }
            }
            Ok(ids.to_vec())
        }
        None => Ok((0..n as NodeId).collect()),
    }
}

fn validate_disruption_config(config: &DisruptionConfig) -> Result<()> {
    if config.threshold_l == 0 {
        return Err(ScisciError::InvalidInput(
            "threshold_l must be >= 1".to_string(),
        ));
    }
    if config.nk_threshold == 0 {
        return Err(ScisciError::InvalidInput(
            "nk_threshold must be >= 1".to_string(),
        ));
    }
    Ok(())
}

/// Tuple of computed disruption metrics for a single focal paper.
#[derive(Debug, Clone, Copy)]
struct PaperDisruptionEval {
    disruption: f64,
    ni: u32,
    nj: u32,
    nk: u32,
    di_nok: f64,
    d_disrupt: f64,
    d_consolidate: f64,
    m_index: f64,
}

impl PaperDisruptionEval {
    #[inline]
    fn nan_zeros() -> Self {
        Self {
            disruption: f64::NAN,
            ni: 0,
            nj: 0,
            nk: 0,
            di_nok: f64::NAN,
            d_disrupt: f64::NAN,
            d_consolidate: f64::NAN,
            m_index: f64::NAN,
        }
    }

    #[inline]
    fn from_counts(
        r_count: u32,
        c_count: u32,
        ni: u32,
        nj: u32,
        nk: u32,
        zero_if_uncited: bool,
    ) -> Self {
        if r_count == 0 {
            return Self {
                disruption: f64::NAN,
                ni,
                nj,
                nk,
                di_nok: f64::NAN,
                d_disrupt: f64::NAN,
                d_consolidate: f64::NAN,
                m_index: f64::NAN,
            };
        }
        if c_count == 0 {
            let (disruption, d_disrupt, d_consolidate) = if zero_if_uncited && nk > 0 {
                (0.0, 0.0, 0.0)
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            };
            return Self {
                disruption,
                ni,
                nj,
                nk,
                di_nok: f64::NAN,
                d_disrupt,
                d_consolidate,
                m_index: f64::NAN,
            };
        }

        let ni_u64 = u64::from(ni);
        let nj_u64 = u64::from(nj);
        let nk_u64 = u64::from(nk);
        let denom_nok = ni_u64 + nj_u64;
        let denom = denom_nok + nk_u64;

        let (disruption, d_disrupt, d_consolidate, m_index) = if denom > 0 {
            let denom_f = denom as f64;
            let d = (ni as f64 - nj as f64) / denom_f;
            let dd = (ni as f64) / denom_f;
            let dc = (nj as f64) / denom_f;
            let m = d * (denom_nok as f64);
            (d, dd, dc, m)
        } else {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        };

        let di_nok = if denom_nok > 0 {
            (ni as f64 - nj as f64) / (denom_nok as f64)
        } else {
            f64::NAN
        };

        Self {
            disruption,
            ni,
            nj,
            nk,
            di_nok,
            d_disrupt,
            d_consolidate,
            m_index,
        }
    }
}

// ============================================================================
// Thread-Local Markers for disruption_index
// ============================================================================

/// Thread-local reusable set tracker avoiding per-paper heap allocations.
enum PaperMarker {
    /// Fast 2-state dense marker (`4 * N` bytes) used when `threshold_l == 1 && nk_threshold == 1`.
    DenseBinary { stamp: Vec<u32>, gen_cite: u32 },
    /// Fast 2-state sparse marker used for large graphs when `threshold_l == 1 && nk_threshold == 1`.
    HashBinary {
        /// `1` = member of `C(p)` (unmatched so far); `2` = already counted in `U(p)`.
        states: FxHashMap<NodeId, u8>,
    },
    /// Exact counting dense marker (`8 * N` bytes) used when `threshold_l > 1 || nk_threshold > 1`.
    DenseCount {
        stamp: Vec<u32>,
        counts: Vec<u32>,
        gen_cite: u32,
    },
    /// Exact counting sparse marker used for large graphs when `threshold_l > 1 || nk_threshold > 1`.
    HashCount {
        /// `(is_citer, shared_ref_count)`.
        states: FxHashMap<NodeId, (bool, u32)>,
    },
}

#[inline]
fn next_gen_pair(stamp: &mut [u32], gen_cite: &mut u32) -> (u32, u32) {
    let next_gen = gen_cite.wrapping_add(2);
    if next_gen == 0 || next_gen == u32::MAX || *gen_cite == 0 {
        if *gen_cite != 0 {
            stamp.fill(0);
        }
        *gen_cite = 1;
    } else {
        *gen_cite = next_gen;
    }
    (*gen_cite, *gen_cite + 1)
}

#[inline]
fn passes_cite_window(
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
        let delta = yu as i32 - y_p;
        if delta < lc || delta > uc {
            return false;
        }
    }
    true
}

#[inline]
fn passes_ref_window(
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
        let age = y_p - yr as i32;
        if age < lr || age > ur {
            return false;
        }
    }
    true
}

impl PaperMarker {
    fn new(num_nodes: usize, needs_counts: bool) -> Self {
        match (num_nodes <= DENSE_MARKER_MAX_NODES, needs_counts) {
            (true, false) => Self::DenseBinary {
                stamp: vec![0u32; num_nodes],
                gen_cite: 0,
            },
            (false, false) => Self::HashBinary {
                states: FxHashMap::default(),
            },
            (true, true) => Self::DenseCount {
                stamp: vec![0u32; num_nodes],
                counts: vec![0u32; num_nodes],
                gen_cite: 0,
            },
            (false, true) => Self::HashCount {
                states: FxHashMap::default(),
            },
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
    ) -> PaperDisruptionEval {
        let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
        let y_p: i32 = if needs_year {
            let years = pub_years.expect("validated pub_years presence");
            let yp = years[p as usize];
            if yp == MISSING_YEAR {
                return PaperDisruptionEval::nan_zeros();
            }
            yp as i32
        } else {
            0
        };

        let ref_bounds = config.ref_window.map(|(lo, hi)| (lo as i32, hi as i32));
        let cite_bounds = config.cite_window.map(|(lo, hi)| (lo as i32, hi as i32));
        let l = config.threshold_l;
        let lk = config.nk_threshold;

        let (c_count, r_count, ni, nj, nk) = match self {
            Self::DenseBinary { stamp, gen_cite } => {
                let (g_c, g_u) = next_gen_pair(stamp, gen_cite);

                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                        continue;
                    }
                    stamp[c as usize] = g_c;
                    c_count += 1;
                }

                let mut r_count = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p || !passes_ref_window(r, y_p, ref_bounds, pub_years) {
                        continue;
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        if u == p || u == r || !passes_cite_window(u, y_p, cite_bounds, pub_years) {
                            continue;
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
                (c_count, r_count, c_count - nj, nj, nk)
            }
            Self::HashBinary { states } => {
                if states.capacity() > 65_536 {
                    *states = FxHashMap::default();
                } else {
                    states.clear();
                }

                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                        continue;
                    }
                    states.insert(c, 1);
                    c_count += 1;
                }

                let mut r_count = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p || !passes_ref_window(r, y_p, ref_bounds, pub_years) {
                        continue;
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        if u == p || u == r || !passes_cite_window(u, y_p, cite_bounds, pub_years) {
                            continue;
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
                (c_count, r_count, c_count - nj, nj, nk)
            }
            Self::DenseCount {
                stamp,
                counts,
                gen_cite,
            } => {
                let (g_c, g_u) = next_gen_pair(stamp, gen_cite);

                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                        continue;
                    }
                    let idx = c as usize;
                    stamp[idx] = g_c;
                    counts[idx] = 0;
                    c_count += 1;
                }

                let mut r_count = 0u32;
                let mut c_seen_any = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p || !passes_ref_window(r, y_p, ref_bounds, pub_years) {
                        continue;
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        if u == p || u == r || !passes_cite_window(u, y_p, cite_bounds, pub_years) {
                            continue;
                        }
                        let idx = u as usize;
                        let st = stamp[idx];
                        if st == g_c {
                            let cnt = counts[idx] + 1;
                            counts[idx] = cnt;
                            if cnt == 1 {
                                c_seen_any += 1;
                            }
                            if cnt == l {
                                nj += 1;
                            }
                        } else if st == g_u {
                            let cnt = counts[idx] + 1;
                            counts[idx] = cnt;
                            if cnt == lk {
                                nk += 1;
                            }
                        } else {
                            stamp[idx] = g_u;
                            counts[idx] = 1;
                            if lk == 1 {
                                nk += 1;
                            }
                        }
                    }
                }
                (c_count, r_count, c_count - c_seen_any, nj, nk)
            }
            Self::HashCount { states } => {
                if states.capacity() > 65_536 {
                    *states = FxHashMap::default();
                } else {
                    states.clear();
                }

                let mut c_count = 0u32;
                for &c in in_cites.neighbors(p) {
                    if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                        continue;
                    }
                    states.insert(c, (true, 0));
                    c_count += 1;
                }

                let mut r_count = 0u32;
                let mut c_seen_any = 0u32;
                let mut nj = 0u32;
                let mut nk = 0u32;
                for &r in out_refs.neighbors(p) {
                    if r == p || !passes_ref_window(r, y_p, ref_bounds, pub_years) {
                        continue;
                    }
                    r_count += 1;
                    for &u in in_cites.neighbors(r) {
                        if u == p || u == r || !passes_cite_window(u, y_p, cite_bounds, pub_years) {
                            continue;
                        }
                        match states.get_mut(&u) {
                            Some((is_citer, cnt)) => {
                                *cnt += 1;
                                if *is_citer {
                                    if *cnt == 1 {
                                        c_seen_any += 1;
                                    }
                                    if *cnt == l {
                                        nj += 1;
                                    }
                                } else if *cnt == lk {
                                    nk += 1;
                                }
                            }
                            None => {
                                states.insert(u, (false, 1));
                                if lk == 1 {
                                    nk += 1;
                                }
                            }
                        }
                    }
                }
                (c_count, r_count, c_count - c_seen_any, nj, nk)
            }
        };

        PaperDisruptionEval::from_counts(r_count, c_count, ni, nj, nk, config.zero_if_uncited)
    }
}

/// Computes the disruption index $DI_l(p)$ (classic $CD$ for `threshold_l == 1`, Bornmann 2020
/// $DI_5$ for `threshold_l == 5`), counts $(n_i, n_{j,l}, n_k)$, and derived disruption metrics
/// ($DI_l^{\text{nok}}$, $D_{\text{disrupt},l}$, $D_{\text{consolidate},l}$, and Park/Funk $m$-index)
/// for focal papers.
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
    validate_disruption_config(config)?;
    let paper_ids = validate_citation_inputs(
        out_refs,
        in_cites,
        pub_years,
        focus_papers,
        config.cite_window,
        config.ref_window,
    )?;

    let n = out_refs.num_nodes();
    let m = paper_ids.len();
    if m == 0 {
        return Ok(DisruptionResult {
            paper_ids,
            disruption: Vec::new(),
            ni: Vec::new(),
            nj: Vec::new(),
            nk: Vec::new(),
            di_nok: Vec::new(),
            d_disrupt: Vec::new(),
            d_consolidate: Vec::new(),
            m_index: Vec::new(),
        });
    }

    let needs_counts = config.threshold_l > 1 || config.nk_threshold > 1;
    let mut disruption = vec![0.0f64; m];
    let mut ni = vec![0u32; m];
    let mut nj = vec![0u32; m];
    let mut nk = vec![0u32; m];
    let mut di_nok = vec![0.0f64; m];
    let mut d_disrupt = vec![0.0f64; m];
    let mut d_consolidate = vec![0.0f64; m];
    let mut m_index = vec![0.0f64; m];

    if m < PAR_FOCUS_THRESHOLD {
        let mut marker = PaperMarker::new(n, needs_counts);
        for idx in 0..m {
            let ev = marker.evaluate_paper(paper_ids[idx], out_refs, in_cites, pub_years, config);
            disruption[idx] = ev.disruption;
            ni[idx] = ev.ni;
            nj[idx] = ev.nj;
            nk[idx] = ev.nk;
            di_nok[idx] = ev.di_nok;
            d_disrupt[idx] = ev.d_disrupt;
            d_consolidate[idx] = ev.d_consolidate;
            m_index[idx] = ev.m_index;
        }
    } else {
        let evals: Vec<PaperDisruptionEval> = paper_ids
            .par_iter()
            .map_init(
                || PaperMarker::new(n, needs_counts),
                |marker, &p| marker.evaluate_paper(p, out_refs, in_cites, pub_years, config),
            )
            .collect();
        for (idx, ev) in evals.into_iter().enumerate() {
            disruption[idx] = ev.disruption;
            ni[idx] = ev.ni;
            nj[idx] = ev.nj;
            nk[idx] = ev.nk;
            di_nok[idx] = ev.di_nok;
            d_disrupt[idx] = ev.d_disrupt;
            d_consolidate[idx] = ev.d_consolidate;
            m_index[idx] = ev.m_index;
        }
    }

    Ok(DisruptionResult {
        paper_ids,
        disruption,
        ni,
        nj,
        nk,
        di_nok,
        d_disrupt,
        d_consolidate,
        m_index,
    })
}

// ============================================================================
// Standalone Fast DI_nok (Skips n_k Completely via intersect_count)
// ============================================================================

/// Returns `|R(c) ∩ R(p)|` excluding any self-citation `c -> c` from `R(c)`.
#[inline]
fn shared_refs_excluding_self(rc: &[NodeId], rp: &[NodeId], c: NodeId) -> usize {
    let mut count = intersect_count(rc, rp);
    if count > 0
        && c >= rp[0]
        && c <= rp[rp.len() - 1]
        && rp.binary_search(&c).is_ok()
        && rc.binary_search(&c).is_ok()
    {
        count -= 1;
    }
    count
}

/// Returns `true` if `|(R(c) \ {c}) ∩ R(p)| >= 1`, using short-circuit `has_intersection`
/// on the fast path.
#[inline]
fn has_shared_ref_excluding_self(rc: &[NodeId], rp: &[NodeId], c: NodeId) -> bool {
    if rc.is_empty() || rp.is_empty() {
        return false;
    }
    if c >= rp[0] && c <= rp[rp.len() - 1] && rp.binary_search(&c).is_ok() {
        return shared_refs_excluding_self(rc, rp, c) > 0;
    }
    has_intersection(rc, rp)
}

/// Populates a filtered sorted slice of valid references $R(p)$ (excluding self-loop `p`
/// and applying `ref_window` if configured). Borrows `out_refs.neighbors(p)` directly when
/// no filtering is needed.
#[inline]
fn collect_valid_refs<'a>(
    p: NodeId,
    out_refs: &'a CsrGraph,
    y_p: i32,
    ref_bounds: Option<(i32, i32)>,
    pub_years: Option<&[i16]>,
    scratch: &'a mut Vec<NodeId>,
) -> &'a [NodeId] {
    let raw = out_refs.neighbors(p);
    if ref_bounds.is_none()
        && (raw.is_empty()
            || p < raw[0]
            || p > raw[raw.len() - 1]
            || raw.binary_search(&p).is_err())
    {
        return raw;
    }
    if scratch.capacity() > SCRATCH_SHRINK_THRESHOLD {
        *scratch = Vec::new();
    } else {
        scratch.clear();
    }
    for &r in raw {
        if r == p || !passes_ref_window(r, y_p, ref_bounds, pub_years) {
            continue;
        }
        scratch.push(r);
    }
    scratch.as_slice()
}

/// Populates a filtered sorted slice of valid citing papers $C(p)$ (excluding self-loop `p`
/// and applying `cite_window` if configured). Borrows `in_cites.neighbors(p)` directly when
/// no filtering is needed.
#[inline]
fn collect_valid_citers<'a>(
    p: NodeId,
    in_cites: &'a CsrGraph,
    y_p: i32,
    cite_bounds: Option<(i32, i32)>,
    pub_years: Option<&[i16]>,
    scratch: &'a mut Vec<NodeId>,
) -> &'a [NodeId] {
    let raw = in_cites.neighbors(p);
    if cite_bounds.is_none()
        && (raw.is_empty()
            || p < raw[0]
            || p > raw[raw.len() - 1]
            || raw.binary_search(&p).is_err())
    {
        return raw;
    }
    if scratch.capacity() > SCRATCH_SHRINK_THRESHOLD {
        *scratch = Vec::new();
    } else {
        scratch.clear();
    }
    for &c in raw {
        if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
            continue;
        }
        scratch.push(c);
    }
    scratch.as_slice()
}

#[inline]
fn evaluate_nok_paper(
    p: NodeId,
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    config: &DisruptionConfig,
    rp_buf: &mut Vec<NodeId>,
) -> (f64, u32, u32) {
    let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
    let y_p: i32 = if needs_year {
        let years = pub_years.expect("validated pub_years presence");
        let yp = years[p as usize];
        if yp == MISSING_YEAR {
            return (f64::NAN, 0, 0);
        }
        yp as i32
    } else {
        0
    };

    let ref_bounds = config.ref_window.map(|(lo, hi)| (lo as i32, hi as i32));
    let cite_bounds = config.cite_window.map(|(lo, hi)| (lo as i32, hi as i32));
    let rp = collect_valid_refs(p, out_refs, y_p, ref_bounds, pub_years, rp_buf);

    if rp.is_empty() {
        let mut c_count = 0u32;
        for &c in in_cites.neighbors(p) {
            if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                continue;
            }
            c_count += 1;
        }
        return (f64::NAN, c_count, 0);
    }

    let l = config.threshold_l as usize;
    let mut ni = 0u32;
    let mut nj = 0u32;

    if l == 1 {
        for &c in in_cites.neighbors(p) {
            if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                continue;
            }
            if has_shared_ref_excluding_self(out_refs.neighbors(c), rp, c) {
                nj += 1;
            } else {
                ni += 1;
            }
        }
    } else {
        for &c in in_cites.neighbors(p) {
            if c == p || !passes_cite_window(c, y_p, cite_bounds, pub_years) {
                continue;
            }
            let shared = shared_refs_excluding_self(out_refs.neighbors(c), rp, c);
            if shared == 0 {
                ni += 1;
            } else if shared >= l {
                nj += 1;
            }
        }
    }

    let denom = u64::from(ni) + u64::from(nj);
    let score = if denom > 0 {
        (ni as f64 - nj as f64) / (denom as f64)
    } else {
        f64::NAN
    };
    (score, ni, nj)
}

/// Standalone fast computation of $DI_l^{\text{nok}}(p) = (n_i - n_{j,l}) / (n_i + n_{j,l})$
/// (Wu & Yan 2019; Bornmann et al. 2020) skipping the $n_k$ neighborhood scan completely.
///
/// Uses adaptive merge/gallop sorted-slice intersection ([`intersect_count`] /
/// [`has_intersection`]) directly over $c \in C(p)$ and $R(p)$, producing bit-for-bit identical
/// `(di_nok, ni, nj)` to [`disruption_index`] at a fraction of the work when $n_k$ is not needed.
pub fn disruption_nok(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    focus_papers: Option<&[NodeId]>,
    config: &DisruptionConfig,
) -> Result<DisruptionNokResult> {
    validate_disruption_config(config)?;
    let paper_ids = validate_citation_inputs(
        out_refs,
        in_cites,
        pub_years,
        focus_papers,
        config.cite_window,
        config.ref_window,
    )?;

    let m = paper_ids.len();
    if m == 0 {
        return Ok(DisruptionNokResult {
            paper_ids,
            di_nok: Vec::new(),
            ni: Vec::new(),
            nj: Vec::new(),
        });
    }

    let mut di_nok = vec![0.0f64; m];
    let mut ni = vec![0u32; m];
    let mut nj = vec![0u32; m];

    if m < PAR_FOCUS_THRESHOLD {
        let mut rp_buf = Vec::new();
        for idx in 0..m {
            let (d, i, j) = evaluate_nok_paper(
                paper_ids[idx],
                out_refs,
                in_cites,
                pub_years,
                config,
                &mut rp_buf,
            );
            di_nok[idx] = d;
            ni[idx] = i;
            nj[idx] = j;
        }
    } else {
        let tuples: Vec<(f64, u32, u32)> = paper_ids
            .par_iter()
            .map_init(Vec::new, |rp_buf, &p| {
                evaluate_nok_paper(p, out_refs, in_cites, pub_years, config, rp_buf)
            })
            .collect();
        for (idx, (d, i, j)) in tuples.into_iter().enumerate() {
            di_nok[idx] = d;
            ni[idx] = i;
            nj[idx] = j;
        }
    }

    Ok(DisruptionNokResult {
        paper_ids,
        di_nok,
        ni,
        nj,
    })
}

// ============================================================================
// Multi-Dimensional Citation Impact (Bu, Waltman & Huang 2021 QSS)
// ============================================================================

#[inline]
fn gallop_lower_bound(slice: &[NodeId], start: usize, target: NodeId) -> usize {
    let len = slice.len();
    if start >= len || slice[start] >= target {
        return start;
    }
    let mut step = 1usize;
    let mut lo = start;
    let mut hi = start + 1;
    while hi < len && slice[hi] < target {
        lo = hi;
        step <<= 1;
        hi = start.saturating_add(step).min(len);
    }
    let rel = slice[lo + 1..hi].partition_point(|&v| v < target);
    lo + 1 + rel
}

/// Calls `on_match(idx_in_cp)` for each element of `rc` that appears in sorted slice `cp`,
/// excluding `skip_idx` (self-loop guard).
#[inline]
fn intersect_rc_with_cp<F>(rc: &[NodeId], cp: &[NodeId], skip_idx: usize, mut on_match: F)
where
    F: FnMut(usize),
{
    if rc.is_empty() || cp.is_empty() {
        return;
    }
    if rc[rc.len() - 1] < cp[0] || cp[cp.len() - 1] < rc[0] {
        return;
    }

    if cp.len() >= rc.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_cp = 0usize;
        let len_cp = cp.len();
        for &target in rc {
            pos_cp = gallop_lower_bound(cp, pos_cp, target);
            if pos_cp >= len_cp {
                break;
            }
            if cp[pos_cp] == target {
                if pos_cp != skip_idx {
                    on_match(pos_cp);
                }
                pos_cp += 1;
            }
        }
    } else if rc.len() >= cp.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        let mut pos_rc = 0usize;
        let len_rc = rc.len();
        for (idx_cp, &target) in cp.iter().enumerate() {
            if idx_cp == skip_idx {
                continue;
            }
            pos_rc = gallop_lower_bound(rc, pos_rc, target);
            if pos_rc >= len_rc {
                break;
            }
            if rc[pos_rc] == target {
                on_match(idx_cp);
                pos_rc += 1;
            }
        }
    } else {
        let mut i = 0usize;
        let mut j = 0usize;
        while i < rc.len() && j < cp.len() {
            let x = rc[i];
            let y = cp[j];
            if x == y {
                if j != skip_idx {
                    on_match(j);
                }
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

/// Reusable thread-local buffers for [`multidimensional_impact`].
#[derive(Default)]
struct MultiImpactScratch {
    cp_buf: Vec<NodeId>,
    rp_buf: Vec<NodeId>,
    edges: Vec<(u32, u32)>,
    deg: Vec<u32>,
    adj_offsets: Vec<usize>,
    adj_targets: Vec<u32>,
    write_pos: Vec<usize>,
    visited: Vec<u8>,
    queue: Vec<u32>,
}

impl MultiImpactScratch {
    #[inline]
    fn reset_vec<T>(v: &mut Vec<T>) {
        if v.capacity() > SCRATCH_SHRINK_THRESHOLD {
            *v = Vec::new();
        } else {
            v.clear();
        }
    }

    /// Computes weakly connected components of undirected graph on `0..k` with edge list `self.edges`
    /// using flat CSR construction + iterative BFS (zero recursion, zero per-vertex Vecs).
    fn count_weak_components_bfs(&mut self, k: usize) -> u32 {
        if self.edges.is_empty() {
            return k as u32;
        }

        Self::reset_vec(&mut self.deg);
        self.deg.resize(k, 0);
        for &(a, b) in &self.edges {
            self.deg[a as usize] += 1;
            self.deg[b as usize] += 1;
        }

        Self::reset_vec(&mut self.adj_offsets);
        self.adj_offsets.reserve(k + 1);
        self.adj_offsets.push(0);
        let mut total = 0usize;
        for &d in &self.deg {
            total += d as usize;
            self.adj_offsets.push(total);
        }

        Self::reset_vec(&mut self.adj_targets);
        self.adj_targets.resize(total, 0);
        Self::reset_vec(&mut self.write_pos);
        self.write_pos.extend_from_slice(&self.adj_offsets[..k]);

        for &(a, b) in &self.edges {
            let pa = self.write_pos[a as usize];
            self.adj_targets[pa] = b;
            self.write_pos[a as usize] = pa + 1;

            let pb = self.write_pos[b as usize];
            self.adj_targets[pb] = a;
            self.write_pos[b as usize] = pb + 1;
        }

        Self::reset_vec(&mut self.visited);
        self.visited.resize(k, 0);
        Self::reset_vec(&mut self.queue);

        let mut components = 0u32;
        for start in 0..k {
            if self.visited[start] != 0 {
                continue;
            }
            components += 1;
            self.visited[start] = 1;
            self.queue.clear();
            self.queue.push(start as u32);
            let mut head = 0usize;
            while head < self.queue.len() {
                let u = self.queue[head] as usize;
                head += 1;
                let row_start = self.adj_offsets[u];
                let row_end = self.adj_offsets[u + 1];
                for &v in &self.adj_targets[row_start..row_end] {
                    let v_idx = v as usize;
                    if self.visited[v_idx] == 0 {
                        self.visited[v_idx] = 1;
                        self.queue.push(v);
                    }
                }
            }
        }
        components
    }
}

#[derive(Debug, Clone, Copy)]
struct PaperMultiImpactEval {
    citing_count: u32,
    tr_citing: u64,
    citation_depth: f64,
    pcp_citing_gt0: f64,
    citation_breadth: f64,
    citing_components: u32,
    normalized_citing_components: f64,
    tr_cited: u64,
    mean_shared_refs: f64,
    citation_dependence: f64,
    citation_independence: f64,
}

impl PaperMultiImpactEval {
    #[inline]
    fn empty() -> Self {
        Self {
            citing_count: 0,
            tr_citing: 0,
            citation_depth: f64::NAN,
            pcp_citing_gt0: f64::NAN,
            citation_breadth: f64::NAN,
            citing_components: 0,
            normalized_citing_components: f64::NAN,
            tr_cited: 0,
            mean_shared_refs: f64::NAN,
            citation_dependence: f64::NAN,
            citation_independence: f64::NAN,
        }
    }
}

fn evaluate_multidimensional_paper(
    p: NodeId,
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    config: &MultidimensionalImpactConfig,
    scratch: &mut MultiImpactScratch,
) -> PaperMultiImpactEval {
    let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
    let y_p: i32 = if needs_year {
        let years = pub_years.expect("validated pub_years presence");
        let yp = years[p as usize];
        if yp == MISSING_YEAR {
            return PaperMultiImpactEval::empty();
        }
        yp as i32
    } else {
        0
    };

    let ref_bounds = config.ref_window.map(|(lo, hi)| (lo as i32, hi as i32));
    let cite_bounds = config.cite_window.map(|(lo, hi)| (lo as i32, hi as i32));

    let cp = collect_valid_citers(
        p,
        in_cites,
        y_p,
        cite_bounds,
        pub_years,
        &mut scratch.cp_buf,
    );
    let k = cp.len();
    if k == 0 {
        return PaperMultiImpactEval::empty();
    }

    let rp = collect_valid_refs(p, out_refs, y_p, ref_bounds, pub_years, &mut scratch.rp_buf);
    let has_refs = !rp.is_empty();

    // Axis B: Dependence / Independence & Bibliographic Coupling Depth.
    let (tr_cited, mean_shared_refs, citation_dependence, citation_independence) = if has_refs {
        let mut tr_c = 0u64;
        let mut dep_cnt = 0u32;
        for &c in cp {
            let shared = shared_refs_excluding_self(out_refs.neighbors(c), rp, c);
            if shared > 0 {
                tr_c += shared as u64;
                dep_cnt += 1;
            }
        }
        let k_f = k as f64;
        let dep = (dep_cnt as f64) / k_f;
        let indep = ((k as u32 - dep_cnt) as f64) / k_f;
        (tr_c, (tr_c as f64) / k_f, dep, indep)
    } else {
        (0, f64::NAN, f64::NAN, f64::NAN)
    };

    // Axis A: Citation Depth, Breadth & Weakly Connected Components of G_C(p).
    if k == 1 {
        return PaperMultiImpactEval {
            citing_count: 1,
            tr_citing: 0,
            citation_depth: 0.0,
            pcp_citing_gt0: 0.0,
            citation_breadth: 1.0,
            citing_components: 1,
            normalized_citing_components: 1.0,
            tr_cited,
            mean_shared_refs,
            citation_dependence,
            citation_independence,
        };
    }

    MultiImpactScratch::reset_vec(&mut scratch.edges);
    let mut tr_citing = 0u64;
    let mut citing_gt0_cnt = 0u32;

    for (a, &c) in cp.iter().enumerate() {
        let rc = out_refs.neighbors(c);
        let mut r_citing_c = 0u64;
        let a_u32 = a as u32;
        intersect_rc_with_cp(rc, cp, a, |b| {
            r_citing_c += 1;
            scratch.edges.push((a_u32, b as u32));
        });
        if r_citing_c > 0 {
            tr_citing += r_citing_c;
            citing_gt0_cnt += 1;
        }
    }

    // `cp` is no longer borrowed after this point; run iterative BFS using `scratch`.
    let citing_components = scratch.count_weak_components_bfs(k);
    let k_f = k as f64;
    let citation_depth = (tr_citing as f64) / k_f;
    let pcp_citing_gt0 = (citing_gt0_cnt as f64) / k_f;
    let citation_breadth = ((k as u32 - citing_gt0_cnt) as f64) / k_f;
    let normalized_citing_components = (citing_components as f64) / k_f;

    PaperMultiImpactEval {
        citing_count: k as u32,
        tr_citing,
        citation_depth,
        pcp_citing_gt0,
        citation_breadth,
        citing_components,
        normalized_citing_components,
        tr_cited,
        mean_shared_refs,
        citation_dependence,
        citation_independence,
    }
}

/// Computes multi-dimensional citation impact metrics (Bu, Waltman & Huang 2021
/// *Quantitative Science Studies* 2(1):155–183):
///
/// - **Axis A — Citation Depth & Breadth**: internal citation connectivity inside the induced
///   citing subgraph $G_C(p)$ (`tr_citing`, `citation_depth`, `pcp_citing_gt0`,
///   `citation_breadth`, `citing_components` via iterative BFS, and `normalized_citing_components`).
/// - **Axis B — Citation Dependence & Bibliographic Coupling Depth**: shared references between
///   citing papers $C(p)$ and focal references $R(p)$ (`tr_cited`, `mean_shared_refs`,
///   `citation_dependence`, `citation_independence`).
///
/// Parallelized across focal papers via Rayon with zero per-paper heap churn.
pub fn multidimensional_impact(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: Option<&[i16]>,
    focus_papers: Option<&[NodeId]>,
    config: &MultidimensionalImpactConfig,
) -> Result<MultidimensionalImpactResult> {
    let paper_ids = validate_citation_inputs(
        out_refs,
        in_cites,
        pub_years,
        focus_papers,
        config.cite_window,
        config.ref_window,
    )?;

    let m = paper_ids.len();
    if m == 0 {
        return Ok(MultidimensionalImpactResult {
            paper_ids,
            citing_count: Vec::new(),
            tr_citing: Vec::new(),
            citation_depth: Vec::new(),
            pcp_citing_gt0: Vec::new(),
            citation_breadth: Vec::new(),
            citing_components: Vec::new(),
            normalized_citing_components: Vec::new(),
            tr_cited: Vec::new(),
            mean_shared_refs: Vec::new(),
            citation_dependence: Vec::new(),
            citation_independence: Vec::new(),
        });
    }

    let evals: Vec<PaperMultiImpactEval> = if m < PAR_FOCUS_THRESHOLD {
        let mut scratch = MultiImpactScratch::default();
        paper_ids
            .iter()
            .map(|&p| {
                evaluate_multidimensional_paper(
                    p,
                    out_refs,
                    in_cites,
                    pub_years,
                    config,
                    &mut scratch,
                )
            })
            .collect()
    } else {
        paper_ids
            .par_iter()
            .map_init(MultiImpactScratch::default, |scratch, &p| {
                evaluate_multidimensional_paper(p, out_refs, in_cites, pub_years, config, scratch)
            })
            .collect()
    };

    let mut citing_count = Vec::with_capacity(m);
    let mut tr_citing = Vec::with_capacity(m);
    let mut citation_depth = Vec::with_capacity(m);
    let mut pcp_citing_gt0 = Vec::with_capacity(m);
    let mut citation_breadth = Vec::with_capacity(m);
    let mut citing_components = Vec::with_capacity(m);
    let mut normalized_citing_components = Vec::with_capacity(m);
    let mut tr_cited = Vec::with_capacity(m);
    let mut mean_shared_refs = Vec::with_capacity(m);
    let mut citation_dependence = Vec::with_capacity(m);
    let mut citation_independence = Vec::with_capacity(m);

    for ev in evals {
        citing_count.push(ev.citing_count);
        tr_citing.push(ev.tr_citing);
        citation_depth.push(ev.citation_depth);
        pcp_citing_gt0.push(ev.pcp_citing_gt0);
        citation_breadth.push(ev.citation_breadth);
        citing_components.push(ev.citing_components);
        normalized_citing_components.push(ev.normalized_citing_components);
        tr_cited.push(ev.tr_cited);
        mean_shared_refs.push(ev.mean_shared_refs);
        citation_dependence.push(ev.citation_dependence);
        citation_independence.push(ev.citation_independence);
    }

    Ok(MultidimensionalImpactResult {
        paper_ids,
        citing_count,
        tr_citing,
        citation_depth,
        pcp_citing_gt0,
        citation_breadth,
        citing_components,
        normalized_citing_components,
        tr_cited,
        mean_shared_refs,
        citation_dependence,
        citation_independence,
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

        // Paper 1: R(1)={0}, C(1)={2}, U(1)=empty => ni=1, nj=0, nk=0 => CD=1.0
        assert_eq!((res.ni[0], res.nj[0], res.nk[0]), (1, 0, 0));
        assert_close(res.disruption[0], 1.0, 1e-12);
        assert_close(res.di_nok[0], 1.0, 1e-12);
        assert_close(res.d_disrupt[0], 1.0, 1e-12);
        assert_close(res.d_consolidate[0], 0.0, 1e-12);
        assert_close(res.m_index[0], 1.0, 1e-12);

        // Paper 4: R(4)={3}, C(4)={5}, U(4)={5} => ni=0, nj=1, nk=0 => CD=-1.0
        assert_eq!((res.ni[1], res.nj[1], res.nk[1]), (0, 1, 0));
        assert_close(res.disruption[1], -1.0, 1e-12);
        assert_close(res.di_nok[1], -1.0, 1e-12);
        assert_close(res.d_disrupt[1], 0.0, 1e-12);
        assert_close(res.d_consolidate[1], 1.0, 1e-12);
        assert_close(res.m_index[1], -1.0, 1e-12);

        // Paper 0: R(0)=empty => NaN for all disruption scores even though C(0)={1}
        assert_eq!((res.ni[2], res.nj[2], res.nk[2]), (1, 0, 0));
        assert!(res.disruption[2].is_nan());
        assert!(res.di_nok[2].is_nan());
        assert!(res.d_disrupt[2].is_nan());
        assert!(res.d_consolidate[2].is_nan());
        assert!(res.m_index[2].is_nan());

        // Paper 2: C(2)=empty => preserved in focus_papers as NaN
        assert_eq!((res.ni[3], res.nj[3], res.nk[3]), (0, 0, 0));
        assert!(res.disruption[3].is_nan());
        assert!(res.di_nok[3].is_nan());
        assert!(res.m_index[3].is_nan());
    }

    #[test]
    fn disruption_bornmann2020_di5_exclusion_rule_and_nk_threshold() {
        // References of focal paper p = 10: R(10) = {0, 1, 2, 3, 4, 5} (6 refs).
        // Citing papers C(10):
        //   - Paper 11: cites 10 + 0 refs of 10 (s = 0)  -> counted in ni
        //   - Paper 12: cites 10 + {0, 1} (s = 2 < 5)    -> EXCLUDED from BOTH ni and nj_5!
        //   - Paper 13: cites 10 + {0, 1, 2, 3} (s = 4 < 5) -> EXCLUDED from BOTH ni and nj_5!
        //   - Paper 14: cites 10 + {0, 1, 2, 3, 4} (s = 5 >= 5) -> counted in nj_5
        //   - Paper 15: cites 10 + {0..=5} (s = 6 >= 5)  -> counted in nj_5
        // Non-citing papers in U(10) \ C(10):
        //   - Paper 16: cites {0} (s = 1) -> counted in nk under nk_threshold=1, excluded under nk_threshold=5
        //   - Paper 17: cites {0, 1, 2, 3, 4} (s = 5) -> counted in nk under both 1 and 5
        let mut edges = Vec::new();
        for r in 0..=5u32 {
            edges.push((10, r));
        }
        edges.push((11, 10));
        edges.extend_from_slice(&[(12, 10), (12, 0), (12, 1)]);
        edges.extend_from_slice(&[(13, 10), (13, 0), (13, 1), (13, 2), (13, 3)]);
        edges.extend_from_slice(&[(14, 10), (14, 0), (14, 1), (14, 2), (14, 3), (14, 4)]);
        edges.extend_from_slice(&[
            (15, 10),
            (15, 0),
            (15, 1),
            (15, 2),
            (15, 3),
            (15, 4),
            (15, 5),
        ]);
        edges.push((16, 0));
        edges.extend_from_slice(&[(17, 0), (17, 1), (17, 2), (17, 3), (17, 4)]);

        let out_refs = CsrGraph::from_edge_pairs(18, &edges, true).unwrap();
        let in_cites = out_refs.transpose();

        // Classic CD (l=1, lk=1): ni=1 (11), nj=4 (12,13,14,15), nk=2 (16,17)
        let cd = disruption_index(
            &out_refs,
            &in_cites,
            None,
            Some(&[10]),
            &DisruptionConfig::default(),
        )
        .unwrap();
        assert_eq!((cd.ni[0], cd.nj[0], cd.nk[0]), (1, 4, 2));
        assert_close(cd.disruption[0], -3.0 / 7.0, 1e-12);
        assert_close(cd.di_nok[0], -3.0 / 5.0, 1e-12);
        assert_close(cd.d_disrupt[0], 1.0 / 7.0, 1e-12);
        assert_close(cd.d_consolidate[0], 4.0 / 7.0, 1e-12);
        assert_close(cd.m_index[0], (-3.0 / 7.0) * 5.0, 1e-12);

        // Bornmann 2020 DI_5 (l=5, lk=1):
        // ni = 1 (paper 11), nj_5 = 2 (papers 14, 15), papers 12 & 13 EXCLUDED from both!
        // nk = 2 (papers 16, 17).
        let cfg_di5 = DisruptionConfig {
            threshold_l: 5,
            nk_threshold: 1,
            ..Default::default()
        };
        let di5 = disruption_index(&out_refs, &in_cites, None, Some(&[10]), &cfg_di5).unwrap();
        assert_eq!((di5.ni[0], di5.nj[0], di5.nk[0]), (1, 2, 2));
        assert_close(di5.disruption[0], (1.0 - 2.0) / 5.0, 1e-12);
        assert_close(di5.di_nok[0], (1.0 - 2.0) / 3.0, 1e-12);
        assert_close(di5.d_disrupt[0], 1.0 / 5.0, 1e-12);
        assert_close(di5.d_consolidate[0], 2.0 / 5.0, 1e-12);
        assert_close(
            di5.disruption[0],
            di5.d_disrupt[0] - di5.d_consolidate[0],
            1e-12,
        );
        assert_close(di5.m_index[0], (-1.0 / 5.0) * 3.0, 1e-12);

        // Symmetric threshold (l=5, lk=5): nk drops paper 16 => nk = 1 (paper 17).
        let cfg_sym5 = DisruptionConfig {
            threshold_l: 5,
            nk_threshold: 5,
            ..Default::default()
        };
        let sym5 = disruption_index(&out_refs, &in_cites, None, Some(&[10]), &cfg_sym5).unwrap();
        assert_eq!((sym5.ni[0], sym5.nj[0], sym5.nk[0]), (1, 2, 1));
        assert_close(sym5.disruption[0], -1.0 / 4.0, 1e-12);

        // Standalone disruption_nok matches disruption_index bit-for-bit on both l=1 and l=5!
        let nok1 = disruption_nok(
            &out_refs,
            &in_cites,
            None,
            Some(&[10]),
            &DisruptionConfig::default(),
        )
        .unwrap();
        assert_eq!((nok1.ni[0], nok1.nj[0]), (cd.ni[0], cd.nj[0]));
        assert_close(nok1.di_nok[0], cd.di_nok[0], 1e-12);

        let nok5 = disruption_nok(&out_refs, &in_cites, None, Some(&[10]), &cfg_di5).unwrap();
        assert_eq!((nok5.ni[0], nok5.nj[0]), (di5.ni[0], di5.nj[0]));
        assert_close(nok5.di_nok[0], di5.di_nok[0], 1e-12);

        // DenseCount vs HashCount marker exact parity on DI_5 & sym5.
        let mut hc = PaperMarker::HashCount {
            states: FxHashMap::default(),
        };
        let ev5 = hc.evaluate_paper(10, &out_refs, &in_cites, None, &cfg_di5);
        assert_eq!((ev5.ni, ev5.nj, ev5.nk), (di5.ni[0], di5.nj[0], di5.nk[0]));
        assert_close(ev5.disruption, di5.disruption[0], 1e-12);
        let ev_sym = hc.evaluate_paper(10, &out_refs, &in_cites, None, &cfg_sym5);
        assert_eq!(
            (ev_sym.ni, ev_sym.nj, ev_sym.nk),
            (sym5.ni[0], sym5.nj[0], sym5.nk[0])
        );
        assert_close(ev_sym.disruption, sym5.disruption[0], 1e-12);

        // Invalid thresholds rejected cleanly.
        assert!(disruption_index(
            &out_refs,
            &in_cites,
            None,
            None,
            &DisruptionConfig {
                threshold_l: 0,
                ..Default::default()
            }
        )
        .is_err());
        assert!(disruption_index(
            &out_refs,
            &in_cites,
            None,
            None,
            &DisruptionConfig {
                nk_threshold: 0,
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn disruption_park2023_cd5_window_relative_to_focal_year() {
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
                ..Default::default()
            },
        )
        .unwrap();

        // Within [2000, 2005]: ni=1 (paper 2), nj=1 (paper 3), nk=1 (paper 4) => CD_5 = 0.0
        assert_eq!((cd5.ni[0], cd5.nj[0], cd5.nk[0]), (1, 1, 1));
        assert_close(cd5.disruption[0], 0.0, 1e-12);
        assert_close(cd5.di_nok[0], 0.0, 1e-12);
        assert_close(cd5.d_disrupt[0], 1.0 / 3.0, 1e-12);
        assert_close(cd5.d_consolidate[0], 1.0 / 3.0, 1e-12);
        assert_close(cd5.m_index[0], 0.0, 1e-12);

        // Unwindowed: ni=2 (papers 2, 5), nj=1 (paper 3), nk=2 (papers 4, 6) => CD = (2-1)/5 = 0.2
        // m_index = 0.2 * (2 + 1) = 0.6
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
        assert_close(full.m_index[0], 0.6, 1e-12);

        // ref_window = (0, 5): reference 0 has age 2000 - 1990 = 10 > 5 -> R(1) empty -> NaN
        let ref_win = disruption_index(
            &out_refs,
            &in_cites,
            Some(&years),
            Some(&[1]),
            &DisruptionConfig {
                ref_window: Some((0, 5)),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(ref_win.disruption[0].is_nan());
    }

    #[test]
    fn disruption_zero_if_uncited_and_dense_vs_hash_marker_parity() {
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
        assert!(wu.di_nok[0].is_nan());
        assert!(wu.m_index[0].is_nan());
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
        assert_close(funk.d_disrupt[0], 0.0, 1e-12);
        assert_close(funk.d_consolidate[0], 0.0, 1e-12);
        assert!(funk.di_nok[0].is_nan());
        assert!(funk.m_index[0].is_nan());

        // Dense vs Hash vs disruption_nok exact parity on a 100-paper DAG (exercises Rayon path).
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
        let nok_res =
            disruption_nok(&dag, &dag_t, None, None, &DisruptionConfig::default()).unwrap();

        let mut hash_marker = PaperMarker::HashBinary {
            states: FxHashMap::default(),
        };
        for p in 0..n {
            let ev = hash_marker.evaluate_paper(
                p as NodeId,
                &dag,
                &dag_t,
                None,
                &DisruptionConfig::default(),
            );
            assert_eq!(
                (par_res.ni[p], par_res.nj[p], par_res.nk[p]),
                (ev.ni, ev.nj, ev.nk)
            );
            assert_eq!((nok_res.ni[p], nok_res.nj[p]), (ev.ni, ev.nj));
            if ev.disruption.is_nan() {
                assert!(par_res.disruption[p].is_nan());
            } else {
                assert_close(par_res.disruption[p], ev.disruption, 1e-12);
            }
            if ev.di_nok.is_nan() {
                assert!(nok_res.di_nok[p].is_nan());
            } else {
                assert_close(nok_res.di_nok[p], ev.di_nok, 1e-12);
            }
        }
    }

    #[test]
    fn multidimensional_impact_bu2021_exact_depth_breadth_components_and_dependence() {
        // Focal paper p = 2 has references R(2) = {0, 1}.
        // Citing papers C(2) = {3, 4, 5, 6} (CP = 4):
        //   - Internal citations in G_C(2):
        //       4 -> 3
        //       5 -> 4
        //       5 -> 3
        //       6 has NO links with {3, 4, 5}
        //     => r_citing: 3->0, 4->1, 5->2, 6->0
        //     => tr_citing = 3, citation_depth = 3/4 = 0.75
        //     => pcp_citing_gt0 = 2/4 = 0.5, citation_breadth = 2/4 = 0.5
        //     => weakly connected components of G_C(2): {3, 4, 5} and {6} => citing_components = 2
        //     => normalized_citing_components = 2/4 = 0.5
        //   - Shared references with R(2) = {0, 1}:
        //       3 cites {0, 1} => s = 2
        //       4 cites {0}    => s = 1
        //       5 cites {}     => s = 0
        //       6 cites {}     => s = 0
        //     => tr_cited = 3, mean_shared_refs = 3/4 = 0.75
        //     => citation_dependence = 2/4 = 0.5, citation_independence = 2/4 = 0.5
        // Also add self-loop (3, 3) to verify self-loops are excluded from G_C(2)!
        let edges = [
            (2, 0),
            (2, 1),
            (3, 2),
            (3, 0),
            (3, 1),
            (3, 3), // self-loop on citer 3
            (4, 2),
            (4, 3),
            (4, 0),
            (5, 2),
            (5, 4),
            (5, 3),
            (6, 2),
        ];
        let out_refs = CsrGraph::from_edge_pairs(7, &edges, false).unwrap();
        let in_cites = out_refs.transpose();

        let res = multidimensional_impact(
            &out_refs,
            &in_cites,
            None,
            Some(&[2, 0, 4, 6]),
            &MultidimensionalImpactConfig::default(),
        )
        .unwrap();

        // Focal paper 2:
        assert_eq!(res.citing_count[0], 4);
        assert_eq!(res.tr_citing[0], 3);
        assert_close(res.citation_depth[0], 0.75, 1e-12);
        assert_close(res.pcp_citing_gt0[0], 0.5, 1e-12);
        assert_close(res.citation_breadth[0], 0.5, 1e-12);
        assert_eq!(res.citing_components[0], 2);
        assert_close(res.normalized_citing_components[0], 0.5, 1e-12);
        assert_eq!(res.tr_cited[0], 3);
        assert_close(res.mean_shared_refs[0], 0.75, 1e-12);
        assert_close(res.citation_dependence[0], 0.5, 1e-12);
        assert_close(res.citation_independence[0], 0.5, 1e-12);

        // Verify identity: citation_independence == (1 + DI_nok) / 2.
        let nok = disruption_nok(
            &out_refs,
            &in_cites,
            None,
            Some(&[2]),
            &DisruptionConfig::default(),
        )
        .unwrap();
        assert_close(
            res.citation_independence[0],
            0.5 * (1.0 + nok.di_nok[0]),
            1e-12,
        );

        // Paper 0 has R(0)=empty, C(0)={2, 3, 4} (3 -> 2, 4 -> 2, 4 -> 3):
        // Axis A is valid (tr_citing=3, depth=1.0, pcp_gt0=2/3, breadth=1/3, components=1),
        // Axis B is NaN because |R(0)| == 0!
        assert_eq!(res.citing_count[1], 3);
        assert_eq!(res.tr_citing[1], 3);
        assert_close(res.citation_depth[1], 1.0, 1e-12);
        assert_close(res.pcp_citing_gt0[1], 2.0 / 3.0, 1e-12);
        assert_close(res.citation_breadth[1], 1.0 / 3.0, 1e-12);
        assert_eq!(res.citing_components[1], 1);
        assert!(res.mean_shared_refs[1].is_nan());
        assert!(res.citation_dependence[1].is_nan());
        assert!(res.citation_independence[1].is_nan());

        // Paper 4 has CP = 1 ({5}): depth=0.0, breadth=1.0, citing_components=1.
        assert_eq!(res.citing_count[2], 1);
        assert_eq!(res.tr_citing[2], 0);
        assert_close(res.citation_depth[2], 0.0, 1e-12);
        assert_close(res.pcp_citing_gt0[2], 0.0, 1e-12);
        assert_close(res.citation_breadth[2], 1.0, 1e-12);
        assert_eq!(res.citing_components[2], 1);
        assert_close(res.normalized_citing_components[2], 1.0, 1e-12);

        // Paper 6 has CP = 0: all ratios NaN, components = 0.
        assert_eq!(res.citing_count[3], 0);
        assert_eq!(res.citing_components[3], 0);
        assert!(res.citation_depth[3].is_nan());
        assert!(res.citation_breadth[3].is_nan());
        assert!(res.normalized_citing_components[3].is_nan());
        assert!(res.mean_shared_refs[3].is_nan());
    }

    #[test]
    fn multidimensional_impact_windowed_gallop_and_parallel_paths() {
        // Focal paper 0 (year 2000) cites ref 1 (year 1995) and ref 2 (year 1980).
        // 70 citing papers (papers 3..73) cite paper 0:
        //   - Papers 3..=42 (40 papers, year 2003, inside cite_window=(0, 5)):
        //     - Paper 4 cites paper 3 (1 internal edge -> 39 components among 40 papers!)
        //     - Paper 3 cites ref 1 (s = 1)
        //     - Paper 5 cites ref 2 (excluded when ref_window=(0, 10)!)
        //   - Papers 43..73 (30 papers, year 2010, outside cite_window=(0, 5))
        // Also tests galloping (`cp.len() = 40 >= 16 * rc.len() = 16`) and Rayon parallel path
        // (`focus_papers = None` over 73 >= 64 papers).
        let n = 73usize;
        let mut years = vec![2003i16; n];
        years[0] = 2000;
        years[1] = 1995;
        years[2] = 1980;
        for y in &mut years[43..n] {
            *y = 2010;
        }
        let mut edges = vec![(0u32, 1u32), (0, 2), (4, 3), (3, 1), (5, 2)];
        for c in 3..n as u32 {
            edges.push((c, 0));
        }
        let out_refs = CsrGraph::from_edge_pairs(n, &edges, true).unwrap();
        let in_cites = out_refs.transpose();

        let res = multidimensional_impact(
            &out_refs,
            &in_cites,
            Some(&years),
            None,
            &MultidimensionalImpactConfig {
                cite_window: Some((0, 5)),
                ref_window: Some((0, 10)),
            },
        )
        .unwrap();

        assert_eq!(res.citing_count[0], 40);
        assert_eq!(res.tr_citing[0], 1);
        assert_close(res.citation_depth[0], 1.0 / 40.0, 1e-12);
        assert_close(res.pcp_citing_gt0[0], 1.0 / 40.0, 1e-12);
        assert_close(res.citation_breadth[0], 39.0 / 40.0, 1e-12);
        assert_eq!(res.citing_components[0], 39);
        assert_close(res.normalized_citing_components[0], 39.0 / 40.0, 1e-12);
        // Only ref 1 passes ref_window (age 5 <= 10); only paper 3 cites ref 1 => tr_cited=1, dep=1/40.
        assert_eq!(res.tr_cited[0], 1);
        assert_close(res.mean_shared_refs[0], 1.0 / 40.0, 1e-12);
        assert_close(res.citation_dependence[0], 1.0 / 40.0, 1e-12);
        assert_close(res.citation_independence[0], 39.0 / 40.0, 1e-12);
    }
}
