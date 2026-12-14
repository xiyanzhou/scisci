//! Network-normalized citation index ($C_{\text{norm}}^T$) (Ke, Gates & Barabasi 2023,
//! *PNAS* 120:e2309378120).
//!
//! Precomputes a compact CSR `(year, count)` yearly citation lookup table and evaluates
//! co-citation neighborhood mean citations in parallel via Rayon with zero per-paper heap churn.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::graph::{CsrGraph, MISSING_YEAR};
use crate::{NodeId, Result, ScisciError};

/// Minimum number of nodes/focus papers before Rayon parallelism is engaged.
const PAR_THRESHOLD: usize = 64;

/// Configuration for [`netnormcite_index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetNormCiteConfig {
    /// Inclusive citation horizon $T \ge 0$ in years after publication (default: `5`,
    /// summing over $t \in \{0, 1, \dots, T\}$).
    pub horizon_years: i16,
}

impl Default for NetNormCiteConfig {
    fn default() -> Self {
        Self { horizon_years: 5 }
    }
}

/// Flat columnar output of [`netnormcite_index`].
#[derive(Debug, Clone, PartialEq)]
pub struct NetNormCiteResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Publication year of each focal paper (`MISSING_YEAR` if unknown).
    pub years: Vec<i16>,
    /// Network-normalized citation score $C_{\text{norm}}^T(p)$ (`0.0` for uncited papers with a
    /// known publication year; `f64::NAN` if the focal publication year is [`MISSING_YEAR`]).
    pub cnorm: Vec<f64>,
}

/// Compact CSR table mapping each paper `q` to sorted `(year, citation_count)` pairs.
struct YearlyCitationTable {
    offsets: Vec<u64>,
    years: Vec<i16>,
    counts: Vec<u32>,
}

impl YearlyCitationTable {
    fn build(in_cites: &CsrGraph, pub_years: &[i16]) -> Self {
        let n = in_cites.num_nodes();
        if n == 0 || in_cites.num_edges() == 0 {
            return Self {
                offsets: vec![0u64; n + 1],
                years: Vec::new(),
                counts: Vec::new(),
            };
        }

        if n < PAR_THRESHOLD {
            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0u64);
            let mut years = Vec::new();
            let mut counts = Vec::new();
            let mut scratch: Vec<i16> = Vec::with_capacity(32);

            for q in 0..n {
                encode_paper_years(
                    q as NodeId,
                    in_cites,
                    pub_years,
                    &mut scratch,
                    &mut years,
                    &mut counts,
                );
                offsets.push(years.len() as u64);
            }
            return Self {
                offsets,
                years,
                counts,
            };
        }

        let num_chunks = (rayon::current_num_threads() * 4).clamp(1, n);
        let rows_per_chunk = n.div_ceil(num_chunks);
        let chunks: Vec<(Vec<u64>, Vec<i16>, Vec<u32>)> = (0..num_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * rows_per_chunk;
                let end = ((chunk_idx + 1) * rows_per_chunk).min(n);
                let mut lens = Vec::with_capacity(end.saturating_sub(start));
                let mut y_buf = Vec::new();
                let mut c_buf = Vec::new();
                let mut scratch: Vec<i16> = Vec::with_capacity(32);
                for q in start..end {
                    let before = y_buf.len();
                    encode_paper_years(
                        q as NodeId,
                        in_cites,
                        pub_years,
                        &mut scratch,
                        &mut y_buf,
                        &mut c_buf,
                    );
                    lens.push((y_buf.len() - before) as u64);
                }
                (lens, y_buf, c_buf)
            })
            .collect();

        let total_entries: usize = chunks.iter().map(|c| c.1.len()).sum();
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u64);
        let mut years = Vec::with_capacity(total_entries);
        let mut counts = Vec::with_capacity(total_entries);
        let mut acc = 0u64;
        for (lens, y_buf, c_buf) in chunks {
            for len in lens {
                acc += len;
                offsets.push(acc);
            }
            years.extend_from_slice(&y_buf);
            counts.extend_from_slice(&c_buf);
        }

        Self {
            offsets,
            years,
            counts,
        }
    }

    #[inline]
    fn count_in_year(&self, paper: NodeId, year: i16) -> u32 {
        let idx = paper as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        let y_slice = &self.years[start..end];
        match y_slice.binary_search(&year) {
            Ok(pos) => self.counts[start + pos],
            Err(_) => 0,
        }
    }
}

#[inline]
fn encode_paper_years(
    q: NodeId,
    in_cites: &CsrGraph,
    pub_years: &[i16],
    scratch: &mut Vec<i16>,
    out_years: &mut Vec<i16>,
    out_counts: &mut Vec<u32>,
) {
    scratch.clear();
    for &u in in_cites.neighbors(q) {
        if u == q {
            continue;
        }
        let y = pub_years[u as usize];
        if y != MISSING_YEAR {
            scratch.push(y);
        }
    }
    if scratch.is_empty() {
        return;
    }
    scratch.sort_unstable();
    let mut cur_y = scratch[0];
    let mut cur_c = 1u32;
    for &y in &scratch[1..] {
        if y == cur_y {
            cur_c += 1;
        } else {
            out_years.push(cur_y);
            out_counts.push(cur_c);
            cur_y = y;
            cur_c = 1;
        }
    }
    out_years.push(cur_y);
    out_counts.push(cur_c);
}

/// Reusable per-thread scratch state for [`netnormcite_index`].
struct NetNormScratch {
    citers_by_t: Vec<Vec<NodeId>>,
    seen: FxHashSet<NodeId>,
}

impl NetNormScratch {
    fn new(horizon_len: usize) -> Self {
        Self {
            citers_by_t: (0..horizon_len).map(|_| Vec::new()).collect(),
            seen: FxHashSet::default(),
        }
    }

    fn compute_paper(
        &mut self,
        p: NodeId,
        out_refs: &CsrGraph,
        in_cites: &CsrGraph,
        pub_years: &[i16],
        yearly_table: &YearlyCitationTable,
        horizon: i32,
    ) -> f64 {
        let y_p = pub_years[p as usize];
        if y_p == MISSING_YEAR {
            return f64::NAN;
        }
        let y_p32 = y_p as i32;

        for bucket in &mut self.citers_by_t {
            bucket.clear();
        }

        for &u in in_cites.neighbors(p) {
            if u == p {
                continue;
            }
            let y_u = pub_years[u as usize];
            if y_u == MISSING_YEAR {
                continue;
            }
            let delta = y_u as i32 - y_p32;
            if (0..=horizon).contains(&delta) {
                self.citers_by_t[delta as usize].push(u);
            }
        }

        let mut score = 0.0f64;
        for (t, citers) in self.citers_by_t.iter().enumerate() {
            if citers.is_empty() {
                continue;
            }
            let target_y32 = y_p32 + t as i32;
            if target_y32 <= i16::MIN as i32 || target_y32 > i16::MAX as i32 {
                continue;
            }
            let target_year = target_y32 as i16;

            if self.seen.capacity() > 65_536 {
                self.seen = FxHashSet::default();
            } else {
                self.seen.clear();
            }

            let mut neighbor_count = 0u64;
            let mut neighbor_cite_sum = 0u64;
            for &u in citers {
                for &q in out_refs.neighbors(u) {
                    if q == p || q == u {
                        continue;
                    }
                    if self.seen.insert(q) {
                        neighbor_count += 1;
                        neighbor_cite_sum += yearly_table.count_in_year(q, target_year) as u64;
                    }
                }
            }

            if neighbor_count > 0 && neighbor_cite_sum > 0 {
                let c_pt = citers.len() as f64;
                let mean_c = (neighbor_cite_sum as f64) / (neighbor_count as f64);
                score += c_pt / mean_c;
            }
        }

        score
    }
}

/// Computes the network-normalized citation index $C_{\text{norm}}^T(p)$ (Ke, Gates & Barabasi
/// 2023) for focal papers.
///
/// For each focal paper $p$ (published in year $y_p$) and each offset $t \in \{0, \dots, T\}$:
/// - $C(p, y_p + t)$ is the set of distinct papers published in year $y_p + t$ citing $p$.
/// - $N_t(p) = \left(\bigcup_{u \in C(p, y_p + t)} R(u)\right) \setminus \{p\}$ is the co-citation
///   neighborhood of $p$ in year $y_p + t$.
/// - $\bar{c}_t(p) = \frac{1}{|N_t(p)|} \sum_{q \in N_t(p)} c(q, y_p + t)$.
/// - $C_{\text{norm}}^T(p) = \sum_{t=0}^T \mathbb{I}[|N_t(p)| \ge 1 \land \bar{c}_t(p) > 0] \cdot c(p, y_p + t) / \bar{c}_t(p)$.
pub fn netnormcite_index(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    pub_years: &[i16],
    focus_papers: Option<&[NodeId]>,
    config: &NetNormCiteConfig,
) -> Result<NetNormCiteResult> {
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
    if pub_years.len() != n {
        return Err(ScisciError::InvalidInput(format!(
            "pub_years length ({}) must equal num_nodes ({n})",
            pub_years.len()
        )));
    }
    if config.horizon_years < 0 {
        return Err(ScisciError::InvalidInput(format!(
            "horizon_years must be non-negative, got {}",
            config.horizon_years
        )));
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
        return Ok(NetNormCiteResult {
            paper_ids,
            years: Vec::new(),
            cnorm: Vec::new(),
        });
    }

    let yearly_table = YearlyCitationTable::build(in_cites, pub_years);
    let horizon = config.horizon_years as i32;
    let horizon_len = (horizon + 1) as usize;
    let years: Vec<i16> = paper_ids.iter().map(|&p| pub_years[p as usize]).collect();

    let cnorm: Vec<f64> = if m < PAR_THRESHOLD {
        let mut scratch = NetNormScratch::new(horizon_len);
        paper_ids
            .iter()
            .map(|&p| {
                scratch.compute_paper(p, out_refs, in_cites, pub_years, &yearly_table, horizon)
            })
            .collect()
    } else {
        paper_ids
            .par_iter()
            .map_init(
                || NetNormScratch::new(horizon_len),
                |scratch, &p| {
                    scratch.compute_paper(p, out_refs, in_cites, pub_years, &yearly_table, horizon)
                },
            )
            .collect()
    };

    Ok(NetNormCiteResult {
        paper_ids,
        years,
        cnorm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn netnormcite_exact_analytical_multiyear_calculation() {
        // Focal paper 0 (year 2000), co-cited peers 1 (1998) and 2 (1999).
        // Year 2001 (t = 1):
        //   - Paper 3 (2001) cites {0, 1}
        //   - Paper 4 (2001) cites {0, 2}
        //   - Paper 5 (2001) cites {1} (extra citation to peer 1 in 2001)
        //   => C(0, 2001) = {3, 4} (c = 2)
        //   => N_1(0) = ({0, 1} U {0, 2}) \ {0} = {1, 2}
        //   => c(1, 2001) = 2 (from 3, 5), c(2, 2001) = 1 (from 4)
        //   => mean_c_1 = (2 + 1) / 2 = 1.5
        //   => contribution(t=1) = 2 / 1.5 = 4/3
        // Year 2003 (t = 3):
        //   - Paper 6 (2003) cites {0, 1}
        //   - Paper 7 (2003) cites {1}
        //   - Paper 8 (2003) cites {1}
        //   => C(0, 2003) = {6} (c = 1)
        //   => N_3(0) = {1}, c(1, 2003) = 3 (from 6, 7, 8)
        //   => contribution(t=3) = 1 / 3
        // Year 2006 (t = 6, OUTSIDE T = 5):
        //   - Paper 9 (2006) cites {0, 2}
        // Total C_norm^5(0) = 4/3 + 1/3 = 5/3!
        let years = [
            2000i16, 1998, 1999, 2001, 2001, 2001, 2003, 2003, 2003, 2006,
        ];
        let edges = vec![
            (3, 0),
            (3, 1),
            (4, 0),
            (4, 2),
            (5, 1),
            (6, 0),
            (6, 1),
            (7, 1),
            (8, 1),
            (9, 0),
            (9, 2),
        ];
        let out_refs = CsrGraph::from_edge_pairs(10, &edges, true).unwrap();
        let in_cites = out_refs.transpose();

        let res5 = netnormcite_index(
            &out_refs,
            &in_cites,
            &years,
            Some(&[0, 9]),
            &NetNormCiteConfig { horizon_years: 5 },
        )
        .unwrap();
        assert_eq!(res5.paper_ids, vec![0, 9]);
        assert_eq!(res5.years, vec![2000, 2006]);
        assert_close(res5.cnorm[0], 5.0 / 3.0, 1e-12);
        // Uncited focus paper 9 yields 0.0
        assert_close(res5.cnorm[1], 0.0, 1e-12);

        // Extending horizon to T = 6 includes Paper 9 (2006): c(0,2006)=1, N_6(0)={2}, c(2,2006)=1 -> +1.0
        let res6 = netnormcite_index(
            &out_refs,
            &in_cites,
            &years,
            Some(&[0]),
            &NetNormCiteConfig { horizon_years: 6 },
        )
        .unwrap();
        assert_close(res6.cnorm[0], 5.0 / 3.0 + 1.0, 1e-12);
    }

    #[test]
    fn netnormcite_edge_cases_empty_solo_citer_missing_year_and_parallel() {
        // Paper 0 (2000) cited by Paper 1 (2001) which cites ONLY Paper 0 -> N_1(0) is empty -> 0.0
        // Paper 2 has MISSING_YEAR -> NaN
        let years = [2000i16, 2001, MISSING_YEAR];
        let out_refs = CsrGraph::from_edge_pairs(3, &[(1, 0), (1, 2)], true).unwrap();
        let in_cites = out_refs.transpose();

        let res = netnormcite_index(
            &out_refs,
            &in_cites,
            &years,
            None,
            &NetNormCiteConfig::default(),
        )
        .unwrap();
        // Paper 0: Paper 1 cites {0, 2}, N_1(0)={2}, c(2,2001)=1 -> 1/1 = 1.0
        assert_close(res.cnorm[0], 1.0, 1e-12);
        // Paper 1: uncited -> 0.0
        assert_close(res.cnorm[1], 0.0, 1e-12);
        // Paper 2: MISSING_YEAR -> NaN
        assert!(res.cnorm[2].is_nan());

        // Solo citer citing ONLY paper 0: N_t(0) empty => 0.0
        let solo = CsrGraph::from_edge_pairs(2, &[(1, 0)], true).unwrap();
        let solo_t = solo.transpose();
        let r_solo = netnormcite_index(
            &solo,
            &solo_t,
            &[2000, 2001],
            Some(&[0]),
            &NetNormCiteConfig::default(),
        )
        .unwrap();
        assert_close(r_solo.cnorm[0], 0.0, 1e-12);

        // Parallel batch path (>= 64 papers): symmetric clique-cohort where every focal paper
        // has identical co-citation count -> cnorm == 1.0 per active year
        let n = 80usize;
        let mut y = vec![2000i16; n];
        let mut edges = Vec::new();
        // Papers 0..40 (year 2000); papers 40..80 (year 2001) each cite 2 papers (i, (i+1)%40)
        for i in 0..40u32 {
            y[40 + i as usize] = 2001;
            edges.push((40 + i, i));
            edges.push((40 + i, (i + 1) % 40));
        }
        let g = CsrGraph::from_edge_pairs(n, &edges, true).unwrap();
        let gt = g.transpose();
        let par_res = netnormcite_index(&g, &gt, &y, None, &NetNormCiteConfig::default()).unwrap();
        for &score in &par_res.cnorm[0..40] {
            // Every focal paper receives 2 citations in 2001; its 2 co-cited peers each receive 2 citations -> 2/2 = 1.0
            assert_close(score, 1.0, 1e-12);
        }
    }
}
