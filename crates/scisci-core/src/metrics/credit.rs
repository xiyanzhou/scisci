//! Scientific credit allocation algorithms:
//! - [`credit_share`] & [`credit_share_temporal`]: Shen & Barabasi (2014, *PNAS*) collective
//!   credit allocation via focal-row co-citation accumulation (eliminating quadratic co-citation
//!   matrix materialization).
//! - [`diffusion_of_scientific_credit`]: Radicchi, Fortunato, Markines & Vespignani (2009,
//!   *Phys. Rev. E* 80:056103) scientific credit diffusion computed via exact factored 3-SpMV
//!   $W = B C B^T$ in $O(|E| + |PAA|)$ RAM and time (zero $O(\sum k_u k_v)$ edge blowup).

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::graph::{
    citation_subgraph, spgemm, BipartiteGraph, CentralityResult, CitationFocusConstraint,
    CitationNetworkConfig, CsrGraph, WeightedCsr, MISSING_YEAR,
};
use crate::{NodeId, Result, ScisciError};

/// Minimum number of focal papers before Rayon batch parallelism is engaged in `credit_share`.
const PAR_FOCUS_THRESHOLD: usize = 32;

/// Minimum edge/node workload before Rayon parallel SpMV is engaged in `diffusion_of_scientific_credit`.
const PAR_SPMV_THRESHOLD: usize = 32_768;

/// Configuration for [`credit_share`] and [`credit_share_temporal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CreditShareConfig {
    /// When `true` (default), normalizes each focal paper's author credits to sum to `1.0`.
    /// When `false`, returns raw unnormalized credit values $c_i$.
    pub normed: bool,
}

impl Default for CreditShareConfig {
    fn default() -> Self {
        Self { normed: true }
    }
}

/// Flat columnar output of static [`credit_share`].
///
/// Ordered deterministically by `focus_papers` order, then ascending `author_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct CreditShareResult {
    /// Focal paper dense node ID for each row.
    pub paper_ids: Vec<NodeId>,
    /// Co-author dense node ID for each row.
    pub author_ids: Vec<NodeId>,
    /// Credit share (normalized or raw), or `f64::NAN` when uncited / zero total credit.
    pub credit_share: Vec<f64>,
}

/// Flat columnar output of [`credit_share_temporal`].
///
/// Ordered deterministically by `focus_papers` order, then ascending citing `year`, then ascending
/// `author_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalCreditShareResult {
    /// Focal paper dense node ID for each row.
    pub paper_ids: Vec<NodeId>,
    /// Co-author dense node ID for each row.
    pub author_ids: Vec<NodeId>,
    /// Cumulative citing year for each row.
    pub years: Vec<i16>,
    /// Cumulative credit share up through `year`, or `f64::NAN` when total credit is zero.
    pub credit_share: Vec<f64>,
}

/// Configuration for [`diffusion_of_scientific_credit`] (Radicchi et al. 2009).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffusionCreditConfig {
    /// PageRank damping factor $\alpha \in [0, 1]$ (default: `0.9`, matching Radicchi 2009
    /// reset probability $q = 1 - \alpha = 0.1$).
    pub alpha: f64,
    /// Maximum number of power iterations (default: `100`).
    pub max_iter: usize,
    /// Scale-invariant L1 convergence tolerance `||x^(t+1) - x^(t)||_1 < tol` (default: `1e-10`).
    pub tol: f64,
    /// When `true`, excludes author self-citations ($A(u) \cap A(v) \ne \emptyset$) before
    /// diffusing credit (default: `false`).
    pub exclude_self_citations: bool,
}

impl Default for DiffusionCreditConfig {
    fn default() -> Self {
        Self {
            alpha: 0.9,
            max_iter: 100,
            tol: 1e-10,
            exclude_self_citations: false,
        }
    }
}

/// Adds fractional credit `s_q / |A(q)|` to every author in sorted `focal_authors` who also
/// appears in sorted `paper_authors_q`, using a linear two-pointer scan.
#[inline]
fn accumulate_paper_credit(
    focal_authors: &[NodeId],
    paper_authors_q: &[NodeId],
    cocite_count: u32,
    credits: &mut [f64],
) {
    let k_q = paper_authors_q.len();
    if k_q == 0 || cocite_count == 0 {
        return;
    }
    let share = (cocite_count as f64) / (k_q as f64);
    let mut i = 0usize;
    let mut j = 0usize;
    while i < focal_authors.len() && j < paper_authors_q.len() {
        let a = focal_authors[i];
        let b = paper_authors_q[j];
        if a == b {
            credits[i] += share;
            i += 1;
            j += 1;
        } else if a < b {
            i += 1;
        } else {
            j += 1;
        }
    }
}

fn validate_credit_share_inputs(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_authors: &CsrGraph,
    focus_papers: &[NodeId],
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
    if paper_authors.num_rows() != n {
        return Err(ScisciError::InvalidInput(format!(
            "paper_authors rows ({}) must equal num_papers ({n})",
            paper_authors.num_rows()
        )));
    }
    for &p in focus_papers {
        if (p as usize) >= n {
            return Err(ScisciError::InvalidInput(format!(
                "focus paper {p} out of bounds for {n} papers"
            )));
        }
    }
    Ok(n)
}

fn compute_single_credit_share_static(
    p: NodeId,
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_authors: &CsrGraph,
    config: &CreditShareConfig,
    cocite_counts: &mut FxHashMap<NodeId, u32>,
) -> Vec<(NodeId, NodeId, f64)> {
    let focal_authors = paper_authors.neighbors(p);
    let m = focal_authors.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 && config.normed {
        return vec![(p, focal_authors[0], 1.0)];
    }

    if cocite_counts.capacity() > 65_536 {
        *cocite_counts = FxHashMap::default();
    } else {
        cocite_counts.clear();
    }

    let mut cite_total = 0u32;
    for &u in in_cites.neighbors(p) {
        if u == p {
            continue;
        }
        cite_total += 1;
        for &q in out_refs.neighbors(u) {
            if q == p || q == u {
                continue;
            }
            *cocite_counts.entry(q).or_insert(0) += 1;
        }
    }

    if cite_total == 0 {
        return focal_authors.iter().map(|&a| (p, a, f64::NAN)).collect();
    }

    let mut credits = vec![0.0f64; m];
    // Focal paper p itself has s_p = |C(p)| and all m focal authors share 1/m equally.
    let focal_share = (cite_total as f64) / (m as f64);
    credits.fill(focal_share);

    for (&q, &sq) in cocite_counts.iter() {
        accumulate_paper_credit(focal_authors, paper_authors.neighbors(q), sq, &mut credits);
    }

    let total: f64 = credits.iter().sum();
    let mut rows = Vec::with_capacity(m);
    for (&a, &raw_c) in focal_authors.iter().zip(credits.iter()) {
        let val = if config.normed {
            if total > 0.0 {
                raw_c / total
            } else {
                f64::NAN
            }
        } else {
            raw_c
        };
        rows.push((p, a, val));
    }
    rows
}

/// Computes static Shen & Barabasi (2014, *PNAS*) collective credit share for each paper in
/// `focus_papers`.
///
/// Accumulates only row $p^*$ of the co-citation vector directly from `in_cites` and `out_refs`,
/// running in $O(\sum_{u \in C(p^*)} |R(u)|)$ time instead of constructing the quadratic
/// co-citation matrix.
pub fn credit_share(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_authors: &CsrGraph,
    focus_papers: &[NodeId],
    config: &CreditShareConfig,
) -> Result<CreditShareResult> {
    let _ = validate_credit_share_inputs(out_refs, in_cites, paper_authors, focus_papers)?;
    if focus_papers.is_empty() {
        return Ok(CreditShareResult {
            paper_ids: Vec::new(),
            author_ids: Vec::new(),
            credit_share: Vec::new(),
        });
    }

    let per_paper: Vec<Vec<(NodeId, NodeId, f64)>> = if focus_papers.len() < PAR_FOCUS_THRESHOLD {
        let mut scratch = FxHashMap::default();
        focus_papers
            .iter()
            .map(|&p| {
                compute_single_credit_share_static(
                    p,
                    out_refs,
                    in_cites,
                    paper_authors,
                    config,
                    &mut scratch,
                )
            })
            .collect()
    } else {
        focus_papers
            .par_iter()
            .map_init(FxHashMap::default, |scratch, &p| {
                compute_single_credit_share_static(
                    p,
                    out_refs,
                    in_cites,
                    paper_authors,
                    config,
                    scratch,
                )
            })
            .collect()
    };

    let total_rows: usize = per_paper.iter().map(Vec::len).sum();
    let mut paper_ids = Vec::with_capacity(total_rows);
    let mut author_ids = Vec::with_capacity(total_rows);
    let mut scores = Vec::with_capacity(total_rows);
    for rows in per_paper {
        for (p, a, s) in rows {
            paper_ids.push(p);
            author_ids.push(a);
            scores.push(s);
        }
    }

    Ok(CreditShareResult {
        paper_ids,
        author_ids,
        credit_share: scores,
    })
}

fn compute_single_credit_share_temporal(
    p: NodeId,
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_authors: &CsrGraph,
    pub_years: &[i16],
    config: &CreditShareConfig,
    cocite_counts: &mut FxHashMap<NodeId, u32>,
) -> Vec<(NodeId, NodeId, i16, f64)> {
    let focal_authors = paper_authors.neighbors(p);
    let m = focal_authors.len();
    if m == 0 {
        return Vec::new();
    }

    let mut citers_by_year: FxHashMap<i16, Vec<NodeId>> = FxHashMap::default();
    for &u in in_cites.neighbors(p) {
        if u == p {
            continue;
        }
        let y = pub_years[u as usize];
        if y != MISSING_YEAR {
            citers_by_year.entry(y).or_default().push(u);
        }
    }
    if citers_by_year.is_empty() {
        return Vec::new();
    }

    let mut year_groups: Vec<(i16, Vec<NodeId>)> = citers_by_year.into_iter().collect();
    year_groups.sort_unstable_by_key(|&(y, _)| y);

    if m == 1 && config.normed {
        let sole_author = focal_authors[0];
        return year_groups
            .into_iter()
            .map(|(y, _)| (p, sole_author, y, 1.0))
            .collect();
    }

    let mut cumulative_credits = vec![0.0f64; m];
    let mut out = Vec::with_capacity(year_groups.len() * m);

    for (year, citers) in year_groups {
        if cocite_counts.capacity() > 65_536 {
            *cocite_counts = FxHashMap::default();
        } else {
            cocite_counts.clear();
        }

        let year_cites = citers.len() as u32;
        let focal_delta = (year_cites as f64) / (m as f64);
        for c in &mut cumulative_credits {
            *c += focal_delta;
        }

        for &u in &citers {
            for &q in out_refs.neighbors(u) {
                if q == p || q == u {
                    continue;
                }
                *cocite_counts.entry(q).or_insert(0) += 1;
            }
        }

        for (&q, &sq) in cocite_counts.iter() {
            accumulate_paper_credit(
                focal_authors,
                paper_authors.neighbors(q),
                sq,
                &mut cumulative_credits,
            );
        }

        let total: f64 = cumulative_credits.iter().sum();
        for (&a, &raw_c) in focal_authors.iter().zip(cumulative_credits.iter()) {
            let val = if config.normed {
                if total > 0.0 {
                    raw_c / total
                } else {
                    f64::NAN
                }
            } else {
                raw_c
            };
            out.push((p, a, year, val));
        }
    }

    out
}

/// Computes temporal cumulative Shen & Barabasi (2014) credit share by citing year for each paper
/// in `focus_papers`.
pub fn credit_share_temporal(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    paper_authors: &CsrGraph,
    pub_years: &[i16],
    focus_papers: &[NodeId],
    config: &CreditShareConfig,
) -> Result<TemporalCreditShareResult> {
    let n = validate_credit_share_inputs(out_refs, in_cites, paper_authors, focus_papers)?;
    if pub_years.len() != n {
        return Err(ScisciError::InvalidInput(format!(
            "pub_years length ({}) must equal num_papers ({n})",
            pub_years.len()
        )));
    }
    if focus_papers.is_empty() {
        return Ok(TemporalCreditShareResult {
            paper_ids: Vec::new(),
            author_ids: Vec::new(),
            years: Vec::new(),
            credit_share: Vec::new(),
        });
    }

    let per_paper: Vec<Vec<(NodeId, NodeId, i16, f64)>> =
        if focus_papers.len() < PAR_FOCUS_THRESHOLD {
            let mut scratch = FxHashMap::default();
            focus_papers
                .iter()
                .map(|&p| {
                    compute_single_credit_share_temporal(
                        p,
                        out_refs,
                        in_cites,
                        paper_authors,
                        pub_years,
                        config,
                        &mut scratch,
                    )
                })
                .collect()
        } else {
            focus_papers
                .par_iter()
                .map_init(FxHashMap::default, |scratch, &p| {
                    compute_single_credit_share_temporal(
                        p,
                        out_refs,
                        in_cites,
                        paper_authors,
                        pub_years,
                        config,
                        scratch,
                    )
                })
                .collect()
        };

    let total_rows: usize = per_paper.iter().map(Vec::len).sum();
    let mut paper_ids = Vec::with_capacity(total_rows);
    let mut author_ids = Vec::with_capacity(total_rows);
    let mut years = Vec::with_capacity(total_rows);
    let mut scores = Vec::with_capacity(total_rows);
    for rows in per_paper {
        for (p, a, y, s) in rows {
            paper_ids.push(p);
            author_ids.push(a);
            years.push(y);
            scores.push(s);
        }
    }

    Ok(TemporalCreditShareResult {
        paper_ids,
        author_ids,
        years,
        credit_share: scores,
    })
}

/// Explicitly materializes the Radicchi et al. (2009) weighted author citation matrix
/// $W = B C B^T$, where $B_{a, p} = \mathbb{I}[a \in A(p)] / k_p$.
///
/// Prefer [`diffusion_of_scientific_credit`] when only author credit scores are needed, as it
/// avoids materializing $W$ and prevents $O(\sum k_u k_v)$ memory blowup on large collaborations.
pub fn author_citation_network(
    out_refs: &CsrGraph,
    author_paper: &BipartiteGraph,
    team_sizes: Option<&[u32]>,
    exclude_self_citations: bool,
) -> Result<WeightedCsr> {
    if out_refs.num_rows() != out_refs.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "out_refs must be square, got ({}, {})",
            out_refs.num_rows(),
            out_refs.num_cols()
        )));
    }
    let n_papers = out_refs.num_nodes();
    if author_paper.num_cols() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "author_paper cols ({}) must equal num_papers ({n_papers})",
            author_paper.num_cols()
        )));
    }
    if let Some(ts) = team_sizes {
        if ts.len() != n_papers {
            return Err(ScisciError::InvalidInput(format!(
                "team_sizes length ({}) must equal num_papers ({n_papers})",
                ts.len()
            )));
        }
    }
    let n_authors = author_paper.num_rows();
    if n_authors == 0 || n_papers == 0 {
        return Ok(WeightedCsr::empty(n_authors, n_authors));
    }

    let c_filtered = if exclude_self_citations {
        citation_subgraph(
            out_refs,
            &CitationNetworkConfig {
                focus_nodes: None,
                focus_constraint: CitationFocusConstraint::Full,
                remove_self_loops: true,
                paper_authors: Some(author_paper.cols_to_rows()),
                remove_author_self_citations: true,
            },
        )?
    } else {
        out_refs.remove_self_loops()
    };

    let c_w = c_filtered.to_weighted(1.0)?;

    // Build weighted B (author x paper) with entry 1 / k_p.
    let mut b_rows = Vec::with_capacity(author_paper.num_edges());
    let mut b_cols = Vec::with_capacity(author_paper.num_edges());
    let mut b_weights = Vec::with_capacity(author_paper.num_edges());
    for a in 0..n_authors {
        for &p in author_paper.row_neighbors(a as NodeId) {
            let k_p = match team_sizes {
                Some(ts) => ts[p as usize] as usize,
                None => author_paper.col_degree(p),
            };
            if k_p > 0 {
                b_rows.push(a as NodeId);
                b_cols.push(p);
                b_weights.push(1.0 / (k_p as f64));
            }
        }
    }
    let b = WeightedCsr::from_triplets(n_authors, n_papers, &b_rows, &b_cols, &b_weights, false)?;
    let bc = spgemm(&b, &c_w, false)?;
    spgemm(&bc, &b.transpose(), false)
}

/// Computes Radicchi, Fortunato, Markines & Vespignani (2009, *Phys. Rev. E* 80:056103)
/// diffusion of scientific credit for all authors in `author_paper`.
///
/// Executes personalized PageRank (`alpha = 0.9`, `tol = 1e-10` by default) over the weighted
/// author citation matrix $W = B C B^T$ using an exact **factored 3-SpMV** formulation:
/// 1. $\mathbf{u} = B^T (\mathbf{x} \oslash \mathbf{s}^{\text{out}})$
/// 2. $\mathbf{v} = C^T \mathbf{u}$
/// 3. $\mathbf{y} = B \mathbf{v}$
///
/// This reproduces `sparse_pagerank(W)` to machine precision while staying strictly
/// $O(|E| + |PAA|)$ in memory and time even for multi-thousand-author collaborations.
pub fn diffusion_of_scientific_credit(
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    author_paper: &BipartiteGraph,
    team_sizes: Option<&[u32]>,
    config: &DiffusionCreditConfig,
) -> Result<CentralityResult> {
    if out_refs.num_rows() != out_refs.num_cols() {
        return Err(ScisciError::InvalidInput(format!(
            "out_refs must be square, got ({}, {})",
            out_refs.num_rows(),
            out_refs.num_cols()
        )));
    }
    let n_papers = out_refs.num_nodes();
    if in_cites.num_rows() != n_papers || in_cites.num_cols() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "in_cites shape ({}, {}) must match out_refs ({n_papers}, {n_papers})",
            in_cites.num_rows(),
            in_cites.num_cols()
        )));
    }
    if author_paper.num_cols() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "author_paper cols ({}) must equal num_papers ({n_papers})",
            author_paper.num_cols()
        )));
    }
    if let Some(ts) = team_sizes {
        if ts.len() != n_papers {
            return Err(ScisciError::InvalidInput(format!(
                "team_sizes length ({}) must equal num_papers ({n_papers})",
                ts.len()
            )));
        }
    }
    if !config.alpha.is_finite() || config.alpha < 0.0 || config.alpha > 1.0 {
        return Err(ScisciError::InvalidInput(format!(
            "alpha must be finite and in [0.0, 1.0], got {}",
            config.alpha
        )));
    }
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(ScisciError::InvalidInput(format!(
            "tol must be finite and non-negative, got {}",
            config.tol
        )));
    }

    let n_authors = author_paper.num_rows();
    if n_authors == 0 {
        return Ok(CentralityResult {
            scores: Vec::new(),
            converged: true,
            iterations: 0,
        });
    }

    let paper_authors = author_paper.cols_to_rows();
    let author_papers = author_paper.rows_to_cols();

    // Per-paper inverse team size `1 / k_p` and `authored_fraction = |A(p)| / k_p = (B^T 1)_p`.
    let mut inv_k = vec![0.0f64; n_papers];
    let mut authored_frac = vec![0.0f64; n_papers];
    for p in 0..n_papers {
        let deg = paper_authors.degree(p as NodeId);
        let k_p = match team_sizes {
            Some(ts) => ts[p] as usize,
            None => deg,
        };
        if k_p > 0 && deg > 0 {
            let inv = 1.0 / (k_p as f64);
            inv_k[p] = inv;
            authored_frac[p] = (deg as f64) * inv;
        }
    }

    // Fractional productivity personalization vector p_a = z_a / sum(z), z_a = sum_{p in P(a)} 1/k_p.
    let mut z = vec![0.0f64; n_authors];
    let mut z_sum = 0.0f64;
    for (a, z_slot) in z.iter_mut().enumerate() {
        let val: f64 = author_papers
            .neighbors(a as NodeId)
            .iter()
            .map(|&p| inv_k[p as usize])
            .sum();
        *z_slot = val;
        z_sum += val;
    }

    if z_sum <= 0.0 {
        return Ok(CentralityResult {
            scores: vec![0.0; n_authors],
            converged: true,
            iterations: 0,
        });
    }

    let inv_z_sum = 1.0 / z_sum;
    let pers: Vec<f64> = z.iter().map(|&v| v * inv_z_sum).collect();
    let mut x = pers.clone();

    if config.max_iter == 0 {
        return Ok(CentralityResult {
            scores: x,
            converged: false,
            iterations: 0,
        });
    }

    // Optionally filter author self-citations (and always exclude paper self-loops u == v).
    let filtered_storage: Option<(CsrGraph, CsrGraph)> = if config.exclude_self_citations {
        let c_out = citation_subgraph(
            out_refs,
            &CitationNetworkConfig {
                focus_nodes: None,
                focus_constraint: CitationFocusConstraint::Full,
                remove_self_loops: true,
                paper_authors: Some(paper_authors),
                remove_author_self_citations: true,
            },
        )?;
        let c_in = c_out.transpose();
        Some((c_out, c_in))
    } else {
        None
    };

    let (c_out_ref, c_in_ref) = match &filtered_storage {
        Some((co, ci)) => (co, ci),
        None => (out_refs, in_cites),
    };

    // Precompute exact author out-strengths: s_out = B (C * authored_frac).
    let paper_out_weight: Vec<f64> = (0..n_papers)
        .map(|u| {
            let u_id = u as NodeId;
            if inv_k[u] == 0.0 {
                return 0.0;
            }
            c_out_ref
                .neighbors(u_id)
                .iter()
                .filter(|&&v| v != u_id)
                .map(|&v| authored_frac[v as usize])
                .sum()
        })
        .collect();

    let mut inv_out_strength = vec![0.0f64; n_authors];
    let mut dangling_authors = Vec::new();
    for (a, inv_slot) in inv_out_strength.iter_mut().enumerate() {
        let s_a: f64 = author_papers
            .neighbors(a as NodeId)
            .iter()
            .map(|&u| inv_k[u as usize] * paper_out_weight[u as usize])
            .sum();
        if s_a > 0.0 {
            *inv_slot = 1.0 / s_a;
        } else {
            dangling_authors.push(a as NodeId);
        }
    }

    let alpha = config.alpha;
    let one_minus_alpha = 1.0 - alpha;
    let tol = config.tol;
    let total_work = c_out_ref.num_edges() + author_paper.num_edges();
    let use_par = total_work >= PAR_SPMV_THRESHOLD || n_authors >= PAR_SPMV_THRESHOLD;

    let mut scaled_x = vec![0.0f64; n_authors];
    let mut u_paper = vec![0.0f64; n_papers];
    let mut v_paper = vec![0.0f64; n_papers];
    let mut x_next = vec![0.0f64; n_authors];

    for iter in 0..config.max_iter {
        let dangling_mass: f64 = dangling_authors.iter().map(|&a| x[a as usize]).sum();
        let restart_coeff = alpha * dangling_mass + one_minus_alpha;

        for a in 0..n_authors {
            scaled_x[a] = x[a] * inv_out_strength[a];
        }

        if use_par {
            // SpMV 1: u = B^T * scaled_x
            u_paper.par_iter_mut().enumerate().for_each(|(p, slot)| {
                let ik = inv_k[p];
                if ik == 0.0 {
                    *slot = 0.0;
                } else {
                    let s: f64 = paper_authors
                        .neighbors(p as NodeId)
                        .iter()
                        .map(|&a| scaled_x[a as usize])
                        .sum();
                    *slot = s * ik;
                }
            });

            // SpMV 2: v = C^T * u (excluding paper self-loops)
            v_paper.par_iter_mut().enumerate().for_each(|(p, slot)| {
                if inv_k[p] == 0.0 {
                    *slot = 0.0;
                } else {
                    let p_id = p as NodeId;
                    *slot = c_in_ref
                        .neighbors(p_id)
                        .iter()
                        .filter(|&&src| src != p_id)
                        .map(|&src| u_paper[src as usize])
                        .sum();
                }
            });

            // SpMV 3: y = B * v, plus restart + dangling redistribution
            x_next.par_iter_mut().enumerate().for_each(|(b, slot)| {
                let incoming: f64 = author_papers
                    .neighbors(b as NodeId)
                    .iter()
                    .map(|&p| v_paper[p as usize] * inv_k[p as usize])
                    .sum();
                *slot = alpha * incoming + restart_coeff * pers[b];
            });
        } else {
            for (p, slot) in u_paper.iter_mut().enumerate() {
                let ik = inv_k[p];
                if ik == 0.0 {
                    *slot = 0.0;
                } else {
                    let s: f64 = paper_authors
                        .neighbors(p as NodeId)
                        .iter()
                        .map(|&a| scaled_x[a as usize])
                        .sum();
                    *slot = s * ik;
                }
            }

            for (p, slot) in v_paper.iter_mut().enumerate() {
                if inv_k[p] == 0.0 {
                    *slot = 0.0;
                } else {
                    let p_id = p as NodeId;
                    *slot = c_in_ref
                        .neighbors(p_id)
                        .iter()
                        .filter(|&&src| src != p_id)
                        .map(|&src| u_paper[src as usize])
                        .sum();
                }
            }

            for (b, slot) in x_next.iter_mut().enumerate() {
                let incoming: f64 = author_papers
                    .neighbors(b as NodeId)
                    .iter()
                    .map(|&p| v_paper[p as usize] * inv_k[p as usize])
                    .sum();
                *slot = alpha * incoming + restart_coeff * pers[b];
            }
        }

        let sum: f64 = x_next.iter().sum();
        if sum > 0.0 && (sum - 1.0).abs() > 1e-12 {
            let inv_sum = 1.0 / sum;
            for v in &mut x_next {
                *v *= inv_sum;
            }
        }

        let err: f64 = if use_par {
            x_next
                .par_iter()
                .zip(x.par_iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        } else {
            x_next
                .iter()
                .zip(x.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum()
        };

        std::mem::swap(&mut x, &mut x_next);
        if err < tol {
            return Ok(CentralityResult {
                scores: x,
                converged: true,
                iterations: iter + 1,
            });
        }
    }

    Ok(CentralityResult {
        scores: x,
        converged: false,
        iterations: config.max_iter,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{sparse_pagerank, PageRankConfig};

    fn assert_close(a: f64, b: f64, eps: f64) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps={eps})");
    }

    #[test]
    fn credit_share_shen_barabasi_2_author_static_and_temporal() {
        // Papers:
        //   0 = focal paper p* (year 2005), authors {0, 1}
        //   1 = prior solo paper by author 0 (year 2000), authors {0}
        //   2 = prior co-authored paper by author 1 & 2 (year 2001), authors {1, 2}
        //   3 = citing paper 1 (year 2006) cites {0, 1}
        //   4 = citing paper 2 (year 2007) cites {0, 1, 2}
        //   5 = citing paper 3 (year 2007) cites {0}
        //   6 = sole-author paper by author 2 (year 2004), uncited
        //   7 = uncited 2-author paper by {0, 1} (year 2004)
        let years = [2005i16, 2000, 2001, 2006, 2007, 2007, 2004, 2004];
        let out_refs =
            CsrGraph::from_edge_pairs(8, &[(3, 0), (3, 1), (4, 0), (4, 1), (4, 2), (5, 0)], true)
                .unwrap();
        let in_cites = out_refs.transpose();

        // paper -> authors (8 papers, 3 authors)
        let paper_authors = CsrGraph::from_rectangular_edges(
            8,
            3,
            &[0, 0, 1, 2, 2, 6, 7, 7],
            &[0, 1, 0, 1, 2, 2, 0, 1],
            false,
        )
        .unwrap();

        // Static normalized credit share for focal papers [0, 6, 7]:
        // Paper 0:
        //   s_0 = 3 -> a0: 1.5, a1: 1.5
        //   s_1 = 2 (solo a0) -> a0: +2.0
        //   s_2 = 1 (pair a1,a2) -> a1: +0.5
        //   raw: a0=3.5, a1=2.0 -> normed: a0=7/11, a1=4/11!
        // Paper 6 (sole author): a2 -> 1.0
        // Paper 7 (uncited 2-author): a0 -> NaN, a1 -> NaN
        let res = credit_share(
            &out_refs,
            &in_cites,
            &paper_authors,
            &[0, 6, 7],
            &CreditShareConfig { normed: true },
        )
        .unwrap();
        assert_eq!(res.paper_ids, vec![0, 0, 6, 7, 7]);
        assert_eq!(res.author_ids, vec![0, 1, 2, 0, 1]);
        assert_close(res.credit_share[0], 7.0 / 11.0, 1e-12);
        assert_close(res.credit_share[1], 4.0 / 11.0, 1e-12);
        assert_close(res.credit_share[2], 1.0, 1e-12);
        assert!(res.credit_share[3].is_nan());
        assert!(res.credit_share[4].is_nan());

        // Raw unnormalized check for paper 0
        let raw = credit_share(
            &out_refs,
            &in_cites,
            &paper_authors,
            &[0],
            &CreditShareConfig { normed: false },
        )
        .unwrap();
        assert_close(raw.credit_share[0], 3.5, 1e-12);
        assert_close(raw.credit_share[1], 2.0, 1e-12);

        // Temporal cumulative check for paper 0:
        // Year 2006 (citer 3 cites {0, 1}): c0 = 0.5 + 1.0 = 1.5, c1 = 0.5 -> normed: 0.75, 0.25
        // Year 2007 (cumulative with citers 4, 5): matches static 7/11, 4/11!
        let temp = credit_share_temporal(
            &out_refs,
            &in_cites,
            &paper_authors,
            &years,
            &[0],
            &CreditShareConfig { normed: true },
        )
        .unwrap();
        assert_eq!(temp.years, vec![2006, 2006, 2007, 2007]);
        assert_eq!(temp.author_ids, vec![0, 1, 0, 1]);
        assert_close(temp.credit_share[0], 0.75, 1e-12);
        assert_close(temp.credit_share[1], 0.25, 1e-12);
        assert_close(temp.credit_share[2], 7.0 / 11.0, 1e-12);
        assert_close(temp.credit_share[3], 4.0 / 11.0, 1e-12);
    }

    #[test]
    fn diffusion_credit_factored_matches_materialized_pagerank_to_machine_precision() {
        // 5 papers, 4 authors (including multi-author teams, dangling author, unauthored paper 4):
        //   Paper 0: authors {0, 1}
        //   Paper 1: authors {1, 2}
        //   Paper 2: authors {2}
        //   Paper 3: authors {3} (dangling: cites nothing)
        //   Paper 4: 0 authors (tests unauthored-paper guard!)
        // Citations: 0->1, 0->2, 0->4, 1->2, 1->3, 2->0 (cycle!), 2->3
        let out_refs = CsrGraph::from_edge_pairs(
            5,
            &[(0, 1), (0, 2), (0, 4), (1, 2), (1, 3), (2, 0), (2, 3)],
            true,
        )
        .unwrap();
        let in_cites = out_refs.transpose();

        // author x paper bipartite graph (4 authors, 5 papers)
        let author_paper =
            BipartiteGraph::from_unweighted_edges(4, 5, &[0, 1, 1, 2, 2, 3], &[0, 0, 1, 1, 2, 3])
                .unwrap();

        for exclude_self in [false, true] {
            let cfg = DiffusionCreditConfig {
                alpha: 0.9,
                max_iter: 300,
                tol: 1e-12,
                exclude_self_citations: exclude_self,
            };
            let factored =
                diffusion_of_scientific_credit(&out_refs, &in_cites, &author_paper, None, &cfg)
                    .unwrap();
            assert!(factored.converged);
            assert_close(factored.scores.iter().sum(), 1.0, 1e-12);

            // Ground truth: explicitly materialize W = B C B^T and run crate::graph::sparse_pagerank
            let w = author_citation_network(&out_refs, &author_paper, None, exclude_self).unwrap();
            let z: Vec<f64> = (0..4)
                .map(|a| {
                    author_paper
                        .row_neighbors(a)
                        .iter()
                        .map(|&p| 1.0 / (author_paper.col_degree(p) as f64))
                        .sum()
                })
                .collect();
            let pr_ref = sparse_pagerank(
                &w,
                &PageRankConfig {
                    alpha: 0.9,
                    max_iter: 300,
                    tol: 1e-12,
                    personalization: Some(&z),
                    initialization: Some(&z),
                    dangling: Some(&z),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(pr_ref.converged);

            for a in 0..4 {
                assert_close(factored.scores[a], pr_ref.scores[a], 1e-10);
            }
        }

        // Also verify custom `team_sizes` override matches materialized W = B C B^T
        let custom_teams = [4u32, 3, 2, 1, 5];
        let cfg = DiffusionCreditConfig {
            alpha: 0.9,
            max_iter: 300,
            tol: 1e-12,
            exclude_self_citations: false,
        };
        let factored_ts = diffusion_of_scientific_credit(
            &out_refs,
            &in_cites,
            &author_paper,
            Some(&custom_teams),
            &cfg,
        )
        .unwrap();
        let w_ts =
            author_citation_network(&out_refs, &author_paper, Some(&custom_teams), false).unwrap();
        let z_ts: Vec<f64> = (0..4)
            .map(|a| {
                author_paper
                    .row_neighbors(a)
                    .iter()
                    .map(|&p| 1.0 / (custom_teams[p as usize] as f64))
                    .sum()
            })
            .collect();
        let pr_ts = sparse_pagerank(
            &w_ts,
            &PageRankConfig {
                alpha: 0.9,
                max_iter: 300,
                tol: 1e-12,
                personalization: Some(&z_ts),
                initialization: Some(&z_ts),
                dangling: Some(&z_ts),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(factored_ts.converged && pr_ts.converged);
        for a in 0..4 {
            assert_close(factored_ts.scores[a], pr_ts.scores[a], 1e-10);
        }
    }

    #[test]
    fn diffusion_credit_empty_and_zero_papers() {
        let empty_c = CsrGraph::empty(0, 0);
        let empty_ap = BipartiteGraph::empty(0, 0);
        let res = diffusion_of_scientific_credit(
            &empty_c,
            &empty_c,
            &empty_ap,
            None,
            &DiffusionCreditConfig::default(),
        )
        .unwrap();
        assert!(res.converged);
        assert!(res.scores.is_empty());

        // Authors exist, but zero authored papers -> all zeros, no NaN
        let ap_empty_edges = BipartiteGraph::empty(3, 2);
        let c2 = CsrGraph::empty(2, 2);
        let res2 = diffusion_of_scientific_credit(
            &c2,
            &c2,
            &ap_empty_edges,
            None,
            &DiffusionCreditConfig::default(),
        )
        .unwrap();
        assert!(res2.converged);
        assert_eq!(res2.scores, vec![0.0; 3]);
    }
}
