//! Diversity, interdisciplinarity, field citation geometry, and research pivot metrics:
//! - [`simpson_index`], [`shannon_entropy`], [`gini`] (scalar & CSR-grouped Rayon batch APIs).
//! - [`field_citation_vectors`], [`field_citation_share`], [`field_citation_strength`],
//!   [`field_citation_distance`], and [`rao_stirling_interdisciplinarity`]
//!   (Stirling 2007; Gates, Ke, Varol & Barabasi 2019 *Nature*).
//! - [`pivot_score`] (Hill, Yin, Stein, Wang, Wang & Jones 2022/2025 *Nature*) using an exact
//!   $O(L)$ sliding-window integer-norm tracker per author parallelized via Rayon.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::error::{Result, ScisciError};
use crate::metrics::validate_offsets;

// ============================================================================
// 1. Scalar & Batch Diversity Indices: Simpson, Shannon, Gini
// ============================================================================

/// Compute Simpson's diversity index (Stirling 2007) for a slice of non-negative counts/weights.
///
/// - `finite_correction = false`: $1 - \sum_f p_f^2$, where $p_f = n_f / \sum_{f'} n_{f'}$.
/// - `finite_correction = true`: $1 - \frac{\sum_f n_f(n_f - 1)}{N(N - 1)}$ (returns `None` if $N \le 1$).
///
/// Returns `None` if the slice is empty, contains any negative/non-finite value, or has total $\le 0$.
#[inline]
pub fn simpson_index(counts: &[f64], finite_correction: bool) -> Option<f64> {
    if counts.is_empty() {
        return None;
    }
    let mut total = 0.0_f64;
    for &c in counts {
        if !c.is_finite() || c < 0.0 {
            return None;
        }
        total += c;
    }
    if total <= 0.0 {
        return None;
    }
    if finite_correction {
        if total <= 1.0 {
            return None;
        }
        let num: f64 = counts.iter().map(|&c| c * (c - 1.0)).sum();
        let val = 1.0 - num / (total * (total - 1.0));
        Some(val.clamp(0.0, 1.0))
    } else {
        let inv_total = 1.0 / total;
        let sum_sq: f64 = counts
            .iter()
            .map(|&c| {
                let p = c * inv_total;
                p * p
            })
            .sum();
        Some((1.0 - sum_sq).clamp(0.0, 1.0))
    }
}

/// Batch compute Simpson's diversity index across CSR-grouped entities in parallel via Rayon.
pub fn compute_simpson_index(
    offsets: &[u64],
    values: &[f64],
    finite_correction: bool,
) -> Result<Vec<Option<f64>>> {
    let n_entities = validate_offsets(offsets, values.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let results = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            simpson_index(&values[start..end], finite_correction)
        })
        .collect();
    Ok(results)
}

/// Compute Shannon entropy $H = -\sum_{p_f > 0} p_f \log_b p_f$ with configurable log base
/// and optional normalization by $\log_b K$.
///
/// - `log_base`: `None` uses the natural logarithm ($\ln$); `Some(b)` uses base `b`
///   (must satisfy $b > 0, b \ne 1$, finite).
/// - `normalize_k`: when `Some(k)`, returns $H / \log_b k = H_{\text{nat}} / \ln k$
///   (`Some(0.0)` if `k <= 1`).
///
/// Returns `None` if `counts` is empty, has total $\le 0$, contains any negative/non-finite
/// entry, or if `log_base` is invalid.
#[inline]
pub fn shannon_entropy(
    counts: &[f64],
    log_base: Option<f64>,
    normalize_k: Option<usize>,
) -> Option<f64> {
    if counts.is_empty() {
        return None;
    }
    let inv_ln_base = match log_base {
        None => 1.0,
        Some(b) => {
            if !b.is_finite() || b <= 0.0 || (b - 1.0).abs() <= 1e-15 {
                return None;
            }
            1.0 / b.ln()
        }
    };

    let mut total = 0.0_f64;
    for &c in counts {
        if !c.is_finite() || c < 0.0 {
            return None;
        }
        total += c;
    }
    if total <= 0.0 {
        return None;
    }

    let inv_total = 1.0 / total;
    let mut h_nat = 0.0_f64;
    for &c in counts {
        if c > 0.0 {
            let p = c * inv_total;
            h_nat -= p * p.ln();
        }
    }
    let h_nat = h_nat.max(0.0);

    if let Some(k) = normalize_k {
        if k <= 1 {
            return Some(0.0);
        }
        Some(h_nat / (k as f64).ln())
    } else {
        Some(h_nat * inv_ln_base)
    }
}

/// Batch compute Shannon entropy across CSR-grouped entities in parallel via Rayon.
pub fn compute_shannon_entropy(
    offsets: &[u64],
    values: &[f64],
    log_base: Option<f64>,
    normalize_k: Option<usize>,
) -> Result<Vec<Option<f64>>> {
    if let Some(b) = log_base {
        if !b.is_finite() || b <= 0.0 || (b - 1.0).abs() <= 1e-15 {
            return Err(ScisciError::InvalidInput(format!(
                "shannon_entropy log_base must be finite, > 0, and != 1, got {b}"
            )));
        }
    }
    let n_entities = validate_offsets(offsets, values.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let results = (0..n_entities)
        .into_par_iter()
        .map(|i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            shannon_entropy(&values[start..end], log_base, normalize_k)
        })
        .collect();
    Ok(results)
}

/// Compute the Gini inequality coefficient for non-negative values:
/// $$G = \frac{\sum_{i=1}^n (2i - n - 1)\, x_{(i)}}{n \sum_{i=1}^n x_{(i)}} \in [0, 1)$$
///
/// Returns `None` if empty or if any entry is negative or non-finite. Returns `Some(0.0)` for
/// all-zero or singleton slices.
#[inline]
pub fn gini(values: &[f64]) -> Option<f64> {
    let mut scratch = Vec::new();
    gini_with_buf(values, &mut scratch)
}

#[inline]
fn gini_with_buf(values: &[f64], scratch: &mut Vec<f64>) -> Option<f64> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    scratch.clear();
    scratch.reserve(n);
    let mut total = 0.0_f64;
    for &v in values {
        if !v.is_finite() || v < 0.0 {
            return None;
        }
        total += v;
        scratch.push(v);
    }
    if total == 0.0 || n == 1 {
        return Some(0.0);
    }
    scratch.sort_unstable_by(f64::total_cmp);
    let n_f = n as f64;
    let mut weighted_sum = 0.0_f64;
    for (idx, &x) in scratch.iter().enumerate() {
        let coeff = 2.0 * ((idx + 1) as f64) - n_f - 1.0;
        weighted_sum += coeff * x;
    }
    Some((weighted_sum / (n_f * total)).clamp(0.0, 1.0))
}

/// Batch compute Gini coefficient across CSR-grouped entities in parallel via Rayon.
pub fn compute_gini(offsets: &[u64], values: &[f64]) -> Result<Vec<Option<f64>>> {
    let n_entities = validate_offsets(offsets, values.len())?;
    if n_entities == 0 {
        return Ok(Vec::new());
    }
    let results = (0..n_entities)
        .into_par_iter()
        .map_init(Vec::<f64>::new, |scratch, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            gini_with_buf(&values[start..end], scratch)
        })
        .collect();
    Ok(results)
}

// ============================================================================
// 2. Field Citation Matrices, Shares, Strengths, Distances & Rao-Stirling
// ============================================================================

/// Citation orientation for field-level matrices and interdisciplinarity metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CitationDirection {
    /// Outgoing references: `(source, target) = (citing_paper, cited_paper)`, year = `citing_year`.
    #[default]
    References,
    /// Incoming citations: `(source, target) = (cited_paper, citing_paper)`, year = `cited_year`.
    Citations,
}

/// Normalization applied to a [`FieldCitationMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldNormMode {
    /// Raw accumulated citation weights $M_{ij}$.
    #[default]
    None,
    /// Row L1 normalization: $M_{ij} / \sum_k M_{ik}$ (zero-sum rows remain `0.0`).
    Row,
    /// Column L1 normalization: $M_{ij} / \sum_k M_{kj}$ (zero-sum columns remain `0.0`).
    Col,
}

/// Pairwise row distance metric for [`field_citation_distance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    /// Cosine distance $1 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$ (`0.0` on diagonal, `1.0` off-diagonal if either norm is 0).
    #[default]
    Cosine,
    /// Euclidean / L2 distance $\sqrt{\sum_k (u_k - v_k)^2}$.
    Euclidean,
    /// Manhattan / L1 distance $\sum_k |u_k - v_k|$.
    L1,
    /// Alias for [`DistanceMetric::Euclidean`].
    L2,
}

/// Dense row-major $F \times F$ field-to-field citation matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldCitationMatrix {
    /// Number of fields $F$.
    pub n_fields: usize,
    /// Row-major entries of length $F \times F$: entry `(i, j)` sits at `data[i * n_fields + j]`.
    pub data: Vec<f64>,
}

impl FieldCitationMatrix {
    /// Create a zero-initialized $F \times F$ matrix.
    pub fn zeros(n_fields: usize) -> Result<Self> {
        let len = n_fields
            .checked_mul(n_fields)
            .ok_or_else(|| ScisciError::InvalidInput("n_fields * n_fields overflow".to_string()))?;
        Ok(Self {
            n_fields,
            data: vec![0.0; len],
        })
    }

    /// Borrow row `i` (`0..n_fields`).
    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        let start = i * self.n_fields;
        &self.data[start..start + self.n_fields]
    }

    /// Read entry `(i, j)`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.n_fields + j]
    }

    /// Apply row or column L1 normalization in place (zero-sum slices stay `0.0`).
    pub fn normalize_in_place(&mut self, mode: FieldNormMode) {
        let f = self.n_fields;
        match mode {
            FieldNormMode::None => {}
            FieldNormMode::Row => {
                for i in 0..f {
                    let row = &mut self.data[i * f..(i + 1) * f];
                    let sum: f64 = row.iter().sum();
                    if sum > 0.0 {
                        let inv = 1.0 / sum;
                        for v in row {
                            *v *= inv;
                        }
                    }
                }
            }
            FieldNormMode::Col => {
                let mut col_sums = vec![0.0_f64; f];
                for i in 0..f {
                    let row = &self.data[i * f..(i + 1) * f];
                    for (j, &v) in row.iter().enumerate() {
                        col_sums[j] += v;
                    }
                }
                for i in 0..f {
                    let row = &mut self.data[i * f..(i + 1) * f];
                    for (j, v) in row.iter_mut().enumerate() {
                        if col_sums[j] > 0.0 {
                            *v /= col_sums[j];
                        }
                    }
                }
            }
        }
    }

    /// Extract all strictly positive `(source_field, target_field, value)` entries.
    ///
    /// Emits ALL nonzero entries across the full directed $F \times F$ matrix (including diagonal
    /// and both triangles $i < j$ and $i > j$).
    pub fn nonzero_entries(&self) -> Vec<FieldShareEntry> {
        let f = self.n_fields;
        let mut out = Vec::new();
        for i in 0..f {
            let row = self.row(i);
            for (j, &val) in row.iter().enumerate() {
                if val > 0.0 {
                    out.push(FieldShareEntry {
                        source_field: i as u32,
                        target_field: j as u32,
                        value: val,
                    });
                }
            }
        }
        out
    }
}

/// Sparse directed entry for [`field_citation_share`] and [`field_citation_strength`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldShareEntry {
    /// Row field ID.
    pub source_field: u32,
    /// Column field ID.
    pub target_field: u32,
    /// Share or strength value.
    pub value: f64,
}

/// Sparse directed temporal entry for temporal shares and strengths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalFieldShareEntry {
    /// Year of the slice.
    pub year: i16,
    /// Row field ID.
    pub source_field: u32,
    /// Column field ID.
    pub target_field: u32,
    /// Share or strength value.
    pub value: f64,
}

/// Upper-triangular pairwise field distance entry (`i_field < j_field`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldDistanceEntry {
    /// Smaller field ID (`i_field < j_field`).
    pub i_field: u32,
    /// Larger field ID.
    pub j_field: u32,
    /// Pairwise distance $D_{ij}$.
    pub distance: f64,
}

/// Symmetric $F \times F$ field distance matrix ($D_{ii} = 0$, $D_{ij} = D_{ji}$).
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDistanceMatrix {
    /// Number of fields $F$.
    pub n_fields: usize,
    /// Row-major entries of length $F \times F$.
    pub data: Vec<f64>,
}

impl FieldDistanceMatrix {
    /// Construct from a validated dense row-major slice of length `n_fields * n_fields`.
    pub fn from_dense(n_fields: usize, data: Vec<f64>) -> Result<Self> {
        let expected = n_fields
            .checked_mul(n_fields)
            .ok_or_else(|| ScisciError::InvalidInput("n_fields * n_fields overflow".to_string()))?;
        if data.len() != expected {
            return Err(ScisciError::InvalidInput(format!(
                "distance matrix data length ({}) does not match {}x{}",
                data.len(),
                n_fields,
                n_fields
            )));
        }
        Ok(Self { n_fields, data })
    }

    /// Read distance $D_{ij}$.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.n_fields + j]
    }

    /// Emit all strictly upper-triangular pairs `i < j` as [`FieldDistanceEntry`].
    pub fn upper_triangle_entries(&self) -> Vec<FieldDistanceEntry> {
        let f = self.n_fields;
        let mut out = Vec::with_capacity(f.saturating_mul(f.saturating_sub(1)) / 2);
        for i in 0..f {
            let base = i * f;
            for j in (i + 1)..f {
                out.push(FieldDistanceEntry {
                    i_field: i as u32,
                    j_field: j as u32,
                    distance: self.data[base + j],
                });
            }
        }
        out
    }
}

/// Deduplicated per-paper field CSR with precomputed paper weight $w(p) = 1/m_p$ (if normalized)
/// or $1.0$.
struct DeduplicatedPaperFields {
    offsets: Vec<usize>,
    fields: Vec<u32>,
    paper_weights: Vec<f64>,
}

impl DeduplicatedPaperFields {
    fn build(
        n_fields: usize,
        paper_field_offsets: &[u64],
        paper_fields: &[u32],
        fractional_fields: bool,
    ) -> Result<Self> {
        let n_papers = validate_offsets(paper_field_offsets, paper_fields.len())?;
        let mut offsets = Vec::with_capacity(n_papers + 1);
        let mut fields = Vec::with_capacity(paper_fields.len());
        let mut paper_weights = Vec::with_capacity(n_papers);
        let mut scratch: Vec<u32> = Vec::new();
        offsets.push(0);

        for p in 0..n_papers {
            let start = paper_field_offsets[p] as usize;
            let end = paper_field_offsets[p + 1] as usize;
            scratch.clear();
            for &fid in &paper_fields[start..end] {
                if (fid as usize) >= n_fields {
                    return Err(ScisciError::InvalidInput(format!(
                        "field ID {fid} out of range for n_fields={n_fields}"
                    )));
                }
                scratch.push(fid);
            }
            scratch.sort_unstable();
            scratch.dedup();
            let m_p = scratch.len();
            fields.extend_from_slice(&scratch);
            offsets.push(fields.len());
            let w = if m_p == 0 {
                0.0
            } else if fractional_fields {
                1.0 / (m_p as f64)
            } else {
                1.0
            };
            paper_weights.push(w);
        }

        Ok(Self {
            offsets,
            fields,
            paper_weights,
        })
    }

    #[inline]
    fn n_papers(&self) -> usize {
        self.paper_weights.len()
    }

    #[inline]
    fn fields_of(&self, p: usize) -> &[u32] {
        &self.fields[self.offsets[p]..self.offsets[p + 1]]
    }

    #[inline]
    fn weight_of(&self, p: usize) -> f64 {
        self.paper_weights[p]
    }
}

/// Accumulate $M_{ij} = \sum_{(u,v) \in E} w(u, i) w(v, j)$ over a list of edge indices
/// in parallel via Rayon without materializing a relational join.
fn accumulate_field_matrix(
    n_fields: usize,
    pf: &DeduplicatedPaperFields,
    citing_papers: &[u32],
    cited_papers: &[u32],
    edge_indices: Option<&[usize]>,
    direction: CitationDirection,
    norm_mode: FieldNormMode,
) -> Result<FieldCitationMatrix> {
    let mat_len = n_fields
        .checked_mul(n_fields)
        .ok_or_else(|| ScisciError::InvalidInput("n_fields * n_fields overflow".to_string()))?;
    let n_papers = pf.n_papers();

    let accumulate_edge = |buf: &mut [f64], e: usize| {
        let (src, dst) = match direction {
            CitationDirection::References => (citing_papers[e] as usize, cited_papers[e] as usize),
            CitationDirection::Citations => (cited_papers[e] as usize, citing_papers[e] as usize),
        };
        if src >= n_papers || dst >= n_papers {
            return;
        }
        let fs = pf.fields_of(src);
        let ft = pf.fields_of(dst);
        if fs.is_empty() || ft.is_empty() {
            return;
        }
        let w = pf.weight_of(src) * pf.weight_of(dst);
        for &i_f in fs {
            let row_off = (i_f as usize) * n_fields;
            for &j_f in ft {
                buf[row_off + (j_f as usize)] += w;
            }
        }
    };

    let data = if let Some(indices) = edge_indices {
        if indices.len() >= 16_384 {
            indices
                .par_chunks(8_192)
                .fold(
                    || vec![0.0_f64; mat_len],
                    |mut acc, chunk| {
                        for &e in chunk {
                            accumulate_edge(&mut acc, e);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0_f64; mat_len],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut acc = vec![0.0_f64; mat_len];
            for &e in indices {
                accumulate_edge(&mut acc, e);
            }
            acc
        }
    } else {
        let n_edges = citing_papers.len();
        if n_edges >= 16_384 {
            let chunk_size = 8_192_usize;
            let n_chunks = n_edges.div_ceil(chunk_size);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || vec![0.0_f64; mat_len],
                    |mut acc, c| {
                        let start = c * chunk_size;
                        let end = (start + chunk_size).min(n_edges);
                        for e in start..end {
                            accumulate_edge(&mut acc, e);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0_f64; mat_len],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                )
        } else {
            let mut acc = vec![0.0_f64; mat_len];
            for e in 0..n_edges {
                accumulate_edge(&mut acc, e);
            }
            acc
        }
    };

    let mut mat = FieldCitationMatrix { n_fields, data };
    mat.normalize_in_place(norm_mode);
    Ok(mat)
}

/// Compute the static $F \times F$ field-to-field citation matrix
/// $M_{ij} = \sum_{(u,v) \in E} w(u, i)\,w(v, j)$.
///
/// Automatically deduplicates `(paper_id, field_id)` pairs per paper. When `fractional_fields` is
/// `true`, each paper's field weight is $1 / |F(p)|$; otherwise $1.0$.
#[allow(clippy::too_many_arguments)]
pub fn field_citation_vectors(
    n_fields: usize,
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    norm_mode: FieldNormMode,
) -> Result<FieldCitationMatrix> {
    if citing_papers.len() != cited_papers.len() {
        return Err(ScisciError::InvalidInput(
            "citing_papers and cited_papers must have identical lengths".to_string(),
        ));
    }
    let pf = DeduplicatedPaperFields::build(
        n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    accumulate_field_matrix(
        n_fields,
        &pf,
        citing_papers,
        cited_papers,
        None,
        direction,
        norm_mode,
    )
}

/// Compute temporal $F \times F$ field-to-field citation matrices grouped by source publication year
/// (`citing_year` for [`CitationDirection::References`], `cited_year` for
/// [`CitationDirection::Citations`]), sorted ascending by year.
#[allow(clippy::too_many_arguments)]
pub fn field_citation_vectors_temporal(
    n_fields: usize,
    paper_years: &[i16],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    norm_mode: FieldNormMode,
) -> Result<Vec<(i16, FieldCitationMatrix)>> {
    if citing_papers.len() != cited_papers.len() {
        return Err(ScisciError::InvalidInput(
            "citing_papers and cited_papers must have identical lengths".to_string(),
        ));
    }
    let pf = DeduplicatedPaperFields::build(
        n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    if paper_years.len() != pf.n_papers() {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper count ({})",
            paper_years.len(),
            pf.n_papers()
        )));
    }

    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for e in 0..citing_papers.len() {
        let src = match direction {
            CitationDirection::References => citing_papers[e] as usize,
            CitationDirection::Citations => cited_papers[e] as usize,
        };
        if src < paper_years.len() {
            by_year.entry(paper_years[src]).or_default().push(e);
        }
    }
    let mut year_groups: Vec<(i16, Vec<usize>)> = by_year.into_iter().collect();
    year_groups.sort_unstable_by_key(|&(y, _)| y);

    year_groups
        .into_par_iter()
        .map(|(year, edges)| {
            let mat = accumulate_field_matrix(
                n_fields,
                &pf,
                citing_papers,
                cited_papers,
                Some(&edges),
                direction,
                norm_mode,
            )?;
            Ok((year, mat))
        })
        .collect()
}

/// Extract all nonzero `(source_field, target_field, share)` entries from a static
/// field citation matrix.
#[allow(clippy::too_many_arguments)]
pub fn field_citation_share(
    n_fields: usize,
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    norm_mode: FieldNormMode,
) -> Result<Vec<FieldShareEntry>> {
    let mat = field_citation_vectors(
        n_fields,
        paper_field_offsets,
        paper_fields,
        citing_papers,
        cited_papers,
        direction,
        fractional_fields,
        norm_mode,
    )?;
    Ok(mat.nonzero_entries())
}

/// Extract all nonzero `(year, source_field, target_field, share)` entries across all years.
///
/// Emits all nonzero directed pairs $(i, j)$ across the full asymmetric $F \times F$ matrix.
#[allow(clippy::too_many_arguments)]
pub fn field_citation_share_temporal(
    n_fields: usize,
    paper_years: &[i16],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    norm_mode: FieldNormMode,
) -> Result<Vec<TemporalFieldShareEntry>> {
    let mats = field_citation_vectors_temporal(
        n_fields,
        paper_years,
        paper_field_offsets,
        paper_fields,
        citing_papers,
        cited_papers,
        direction,
        fractional_fields,
        norm_mode,
    )?;
    let mut out = Vec::new();
    for (year, mat) in mats {
        for entry in mat.nonzero_entries() {
            out.push(TemporalFieldShareEntry {
                year,
                source_field: entry.source_field,
                target_field: entry.target_field,
                value: entry.value,
            });
        }
    }
    Ok(out)
}

/// Compute field citation strength from a precomputed share matrix $S$ and field size shares $\pi$:
/// - [`CitationDirection::References`]: $\text{Strength}_{ij} = S_{ij} / \pi_j$
/// - [`CitationDirection::Citations`]: $\text{Strength}_{ij} = S_{ij} / \pi_i$
///
/// Entries whose baseline share $\pi_k \le 0$ are safely skipped (no division by zero).
pub fn field_citation_strength_from_matrix(
    share_matrix: &FieldCitationMatrix,
    field_shares: &[f64],
    direction: CitationDirection,
) -> Result<Vec<FieldShareEntry>> {
    if field_shares.len() != share_matrix.n_fields {
        return Err(ScisciError::InvalidInput(format!(
            "field_shares length ({}) does not match matrix n_fields ({})",
            field_shares.len(),
            share_matrix.n_fields
        )));
    }
    let f = share_matrix.n_fields;
    let mut out = Vec::new();
    for i in 0..f {
        let row = share_matrix.row(i);
        for (j, &s_ij) in row.iter().enumerate() {
            if s_ij <= 0.0 {
                continue;
            }
            let denom = match direction {
                CitationDirection::References => field_shares[j],
                CitationDirection::Citations => field_shares[i],
            };
            if denom.is_finite() && denom > 0.0 {
                out.push(FieldShareEntry {
                    source_field: i as u32,
                    target_field: j as u32,
                    value: s_ij / denom,
                });
            }
        }
    }
    Ok(out)
}

/// Compute static field citation strength $\text{Strength}_{ij} = S_{ij} / \pi_k$ where $\pi$ is
/// computed from all papers with `paper_year >= baseline_year` (honoring `fractional_fields`).
///
/// When `norm_mode` is `None`, defaults to [`FieldNormMode::Row`] for `References` and
/// [`FieldNormMode::Col`] for `Citations`.
#[allow(clippy::too_many_arguments)]
pub fn field_citation_strength(
    n_fields: usize,
    paper_years: &[i16],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    baseline_year: i16,
    norm_mode: Option<FieldNormMode>,
) -> Result<Vec<FieldShareEntry>> {
    if citing_papers.len() != cited_papers.len() {
        return Err(ScisciError::InvalidInput(
            "citing_papers and cited_papers must have identical lengths".to_string(),
        ));
    }
    let pf = DeduplicatedPaperFields::build(
        n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    if paper_years.len() != pf.n_papers() {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper count ({})",
            paper_years.len(),
            pf.n_papers()
        )));
    }

    let mode = norm_mode.unwrap_or(match direction {
        CitationDirection::References => FieldNormMode::Row,
        CitationDirection::Citations => FieldNormMode::Col,
    });
    let mat = accumulate_field_matrix(
        n_fields,
        &pf,
        citing_papers,
        cited_papers,
        None,
        direction,
        mode,
    )?;

    let mut field_sizes = vec![0.0_f64; n_fields];
    let mut total_size = 0.0_f64;
    for (p, &yr) in paper_years.iter().enumerate() {
        if yr < baseline_year {
            continue;
        }
        let w = pf.weight_of(p);
        for &fid in pf.fields_of(p) {
            field_sizes[fid as usize] += w;
            total_size += w;
        }
    }
    if total_size > 0.0 {
        let inv = 1.0 / total_size;
        for s in &mut field_sizes {
            *s *= inv;
        }
    }

    field_citation_strength_from_matrix(&mat, &field_sizes, direction)
}

/// Compute temporal field citation strength $\text{Strength}_{ij}(y) = S_{ij}(y) / \pi_k(y)$
/// where $\pi(y)$ accumulates all papers with `baseline_year <= paper_year <= y` (honoring
/// `fractional_fields`).
#[allow(clippy::too_many_arguments)]
pub fn field_citation_strength_temporal(
    n_fields: usize,
    paper_years: &[i16],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    citing_papers: &[u32],
    cited_papers: &[u32],
    direction: CitationDirection,
    fractional_fields: bool,
    baseline_year: i16,
    norm_mode: Option<FieldNormMode>,
) -> Result<Vec<TemporalFieldShareEntry>> {
    if citing_papers.len() != cited_papers.len() {
        return Err(ScisciError::InvalidInput(
            "citing_papers and cited_papers must have identical lengths".to_string(),
        ));
    }
    let pf = DeduplicatedPaperFields::build(
        n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    if paper_years.len() != pf.n_papers() {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper count ({})",
            paper_years.len(),
            pf.n_papers()
        )));
    }

    let mode = norm_mode.unwrap_or(match direction {
        CitationDirection::References => FieldNormMode::Row,
        CitationDirection::Citations => FieldNormMode::Col,
    });

    let mut by_year: FxHashMap<i16, Vec<usize>> = FxHashMap::default();
    for e in 0..citing_papers.len() {
        let src = match direction {
            CitationDirection::References => citing_papers[e] as usize,
            CitationDirection::Citations => cited_papers[e] as usize,
        };
        if src < paper_years.len() {
            by_year.entry(paper_years[src]).or_default().push(e);
        }
    }
    let mut year_groups: Vec<(i16, Vec<usize>)> = by_year.into_iter().collect();
    year_groups.sort_unstable_by_key(|&(y, _)| y);

    let mats: Vec<(i16, FieldCitationMatrix)> = year_groups
        .into_par_iter()
        .map(|(year, edges)| {
            let mat = accumulate_field_matrix(
                n_fields,
                &pf,
                citing_papers,
                cited_papers,
                Some(&edges),
                direction,
                mode,
            )?;
            Ok((year, mat))
        })
        .collect::<Result<_>>()?;

    // Sort eligible papers (paper_year >= baseline_year) once to compute cumulative pi(y) in O(N + Y*F).
    let mut eligible_papers: Vec<(i16, usize)> = paper_years
        .iter()
        .enumerate()
        .filter(|(_, &yr)| yr >= baseline_year)
        .map(|(p, &yr)| (yr, p))
        .collect();
    eligible_papers.sort_unstable_by_key(|&(yr, _)| yr);

    let mut cum_sizes = vec![0.0_f64; n_fields];
    let mut cum_total = 0.0_f64;
    let mut p_cursor = 0_usize;
    let mut field_shares = vec![0.0_f64; n_fields];
    let mut out = Vec::new();

    for (year, mat) in mats {
        while p_cursor < eligible_papers.len() && eligible_papers[p_cursor].0 <= year {
            let p = eligible_papers[p_cursor].1;
            let w = pf.weight_of(p);
            for &fid in pf.fields_of(p) {
                cum_sizes[fid as usize] += w;
                cum_total += w;
            }
            p_cursor += 1;
        }
        if cum_total <= 0.0 {
            continue;
        }
        let inv = 1.0 / cum_total;
        for (dst, &sz) in field_shares.iter_mut().zip(cum_sizes.iter()) {
            *dst = sz * inv;
        }
        for entry in field_citation_strength_from_matrix(&mat, &field_shares, direction)? {
            out.push(TemporalFieldShareEntry {
                year,
                source_field: entry.source_field,
                target_field: entry.target_field,
                value: entry.value,
            });
        }
    }

    Ok(out)
}

/// Compute pairwise row distance matrix $D_{ij} = \text{dist}(M_{i,\cdot}, M_{j,\cdot})$
/// from a field citation matrix $M$ (typically raw, `FieldNormMode::None`).
pub fn field_citation_distance(
    matrix: &FieldCitationMatrix,
    metric: DistanceMetric,
) -> FieldDistanceMatrix {
    let f = matrix.n_fields;
    let mut dist = vec![0.0_f64; f * f];

    // Precompute row L2 norms for Cosine distance.
    let norms: Vec<f64> = if matches!(metric, DistanceMetric::Cosine) {
        (0..f)
            .map(|i| matrix.row(i).iter().map(|&v| v * v).sum::<f64>().sqrt())
            .collect()
    } else {
        Vec::new()
    };

    for i in 0..f {
        let row_i = matrix.row(i);
        for j in (i + 1)..f {
            let row_j = matrix.row(j);
            let d = match metric {
                DistanceMetric::Cosine => {
                    let denom = norms[i] * norms[j];
                    if denom <= 0.0 {
                        1.0
                    } else {
                        let dot: f64 = row_i.iter().zip(row_j.iter()).map(|(&a, &b)| a * b).sum();
                        (1.0 - (dot / denom).clamp(-1.0, 1.0)).max(0.0)
                    }
                }
                DistanceMetric::Euclidean | DistanceMetric::L2 => row_i
                    .iter()
                    .zip(row_j.iter())
                    .map(|(&a, &b)| {
                        let diff = a - b;
                        diff * diff
                    })
                    .sum::<f64>()
                    .sqrt(),
                DistanceMetric::L1 => row_i
                    .iter()
                    .zip(row_j.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .sum::<f64>(),
            };
            dist[i * f + j] = d;
            dist[j * f + i] = d;
        }
    }

    FieldDistanceMatrix {
        n_fields: f,
        data: dist,
    }
}

/// Compute temporal pairwise field distance matrices from temporal field citation matrices.
pub fn field_citation_distance_temporal(
    matrices: &[(i16, FieldCitationMatrix)],
    metric: DistanceMetric,
) -> Vec<(i16, FieldDistanceMatrix)> {
    matrices
        .par_iter()
        .map(|(year, mat)| (*year, field_citation_distance(mat, metric)))
        .collect()
}

/// Evaluate sparse Rao-Stirling quadratic form $RS = \sum_{a < b} D_{f_a, f_b} p_{f_a} p_{f_b}$
/// over a paper's deduplicated `(field_id, raw_weight)` entries.
#[inline]
fn eval_rao_stirling_sparse(
    pairs: &mut Vec<(u32, f64)>,
    distance: &FieldDistanceMatrix,
) -> Option<f64> {
    if pairs.is_empty() {
        return None;
    }
    // Sort by field_id and merge duplicates in place.
    pairs.sort_unstable_by_key(|&(fid, _)| fid);
    let mut write = 0_usize;
    for read in 0..pairs.len() {
        let (fid, w) = pairs[read];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        if write > 0 && pairs[write - 1].0 == fid {
            pairs[write - 1].1 += w;
        } else {
            pairs[write] = (fid, w);
            write += 1;
        }
    }
    pairs.truncate(write);

    let total: f64 = pairs.iter().map(|&(_, w)| w).sum();
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    if pairs.len() == 1 {
        return Some(0.0);
    }

    let inv_total = 1.0 / total;
    for &mut (_, ref mut w) in pairs.iter_mut() {
        *w *= inv_total;
    }

    let mut rs = 0.0_f64;
    let k = pairs.len();
    for a in 0..k {
        let (fa, pa) = pairs[a];
        let row_off = (fa as usize) * distance.n_fields;
        for &(fb, pb) in pairs.iter().skip(a + 1) {
            rs += distance.data[row_off + (fb as usize)] * pa * pb;
        }
    }
    Some(rs)
}

/// Compute Rao-Stirling interdisciplinarity
/// $RS(p) = \frac{1}{2} \mathbf{p}^T D \mathbf{p} = \sum_{i < j} D_{ij} p_i p_j$
/// directly from CSR-grouped sparse `(field_id, weight)` distributions per focal paper.
///
/// Runs in $O(k_p^2)$ per paper in parallel via Rayon without materializing any $N \times F$ matrix.
pub fn rao_stirling_from_distributions(
    offsets: &[u64],
    field_ids: &[u32],
    weights: &[f64],
    distance: &FieldDistanceMatrix,
) -> Result<Vec<Option<f64>>> {
    if field_ids.len() != weights.len() {
        return Err(ScisciError::InvalidInput(
            "field_ids and weights must have identical lengths".to_string(),
        ));
    }
    let n_papers = validate_offsets(offsets, field_ids.len())?;
    let f = distance.n_fields;
    for &fid in field_ids {
        if (fid as usize) >= f {
            return Err(ScisciError::InvalidInput(format!(
                "field_id {fid} out of range for distance matrix n_fields={f}"
            )));
        }
    }
    if n_papers == 0 {
        return Ok(Vec::new());
    }

    let results = (0..n_papers)
        .into_par_iter()
        .map_init(Vec::<(u32, f64)>::new, |buf, i| {
            let start = offsets[i] as usize;
            let end = offsets[i + 1] as usize;
            buf.clear();
            buf.reserve(end - start);
            for idx in start..end {
                buf.push((field_ids[idx], weights[idx]));
            }
            eval_rao_stirling_sparse(buf, distance)
        })
        .collect();
    Ok(results)
}

/// Compute Rao-Stirling interdisciplinarity end-to-end from each focal paper's cited/citing
/// target paper list and paper-to-field CSR membership.
///
/// - `focus_target_offsets` / `focus_targets`: CSR list of target papers (`references` or
///   `citations`) for each focal paper.
/// - `paper_field_offsets` / `paper_fields`: CSR mapping every paper ID to its field IDs
///   (automatically deduplicated per paper).
/// - `fractional_fields`: if `true`, each target paper contributes weight $1 / |F(v)|$ to each of
///   its fields; otherwise `1.0`.
/// - `distance`: symmetric $F \times F$ [`FieldDistanceMatrix`].
pub fn rao_stirling_interdisciplinarity(
    focus_target_offsets: &[u64],
    focus_targets: &[u32],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    fractional_fields: bool,
    distance: &FieldDistanceMatrix,
) -> Result<Vec<Option<f64>>> {
    let n_focus = validate_offsets(focus_target_offsets, focus_targets.len())?;
    let pf = DeduplicatedPaperFields::build(
        distance.n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    if n_focus == 0 {
        return Ok(Vec::new());
    }
    let n_papers = pf.n_papers();

    let results = (0..n_focus)
        .into_par_iter()
        .map_init(Vec::<(u32, f64)>::new, |buf, i| {
            let start = focus_target_offsets[i] as usize;
            let end = focus_target_offsets[i + 1] as usize;
            buf.clear();
            for &target in &focus_targets[start..end] {
                let t = target as usize;
                if t >= n_papers {
                    continue;
                }
                let w = pf.weight_of(t);
                for &fid in pf.fields_of(t) {
                    buf.push((fid, w));
                }
            }
            eval_rao_stirling_sparse(buf, distance)
        })
        .collect();
    Ok(results)
}

/// Temporal Rao-Stirling interdisciplinarity using year-specific distance matrices.
///
/// Focal papers whose year has no matching entry in `distance_by_year` return `None`.
#[allow(clippy::too_many_arguments)]
pub fn rao_stirling_interdisciplinarity_temporal(
    focus_years: &[i16],
    focus_target_offsets: &[u64],
    focus_targets: &[u32],
    paper_field_offsets: &[u64],
    paper_fields: &[u32],
    fractional_fields: bool,
    distance_by_year: &[(i16, FieldDistanceMatrix)],
) -> Result<Vec<Option<f64>>> {
    let n_focus = validate_offsets(focus_target_offsets, focus_targets.len())?;
    if focus_years.len() != n_focus {
        return Err(ScisciError::InvalidInput(format!(
            "focus_years length ({}) does not match focus paper count ({})",
            focus_years.len(),
            n_focus
        )));
    }
    let Some((_, first_mat)) = distance_by_year.first() else {
        return Ok(vec![None; n_focus]);
    };
    let n_fields = first_mat.n_fields;
    let mut year_map: FxHashMap<i16, &FieldDistanceMatrix> = FxHashMap::default();
    for (yr, mat) in distance_by_year {
        if mat.n_fields != n_fields {
            return Err(ScisciError::InvalidInput(
                "all temporal distance matrices must have identical n_fields".to_string(),
            ));
        }
        year_map.insert(*yr, mat);
    }

    let pf = DeduplicatedPaperFields::build(
        n_fields,
        paper_field_offsets,
        paper_fields,
        fractional_fields,
    )?;
    if n_focus == 0 {
        return Ok(Vec::new());
    }
    let n_papers = pf.n_papers();

    let results = (0..n_focus)
        .into_par_iter()
        .map_init(Vec::<(u32, f64)>::new, |buf, i| {
            let &dist = year_map.get(&focus_years[i])?;
            let start = focus_target_offsets[i] as usize;
            let end = focus_target_offsets[i + 1] as usize;
            buf.clear();
            for &target in &focus_targets[start..end] {
                let t = target as usize;
                if t >= n_papers {
                    continue;
                }
                let w = pf.weight_of(t);
                for &fid in pf.fields_of(t) {
                    buf.push((fid, w));
                }
            }
            eval_rao_stirling_sparse(buf, dist)
        })
        .collect();
    Ok(results)
}

// ============================================================================
// 3. Pivot Score (Hill, Yin, Stein, Wang, Wang & Jones 2022/2025 Nature)
// ============================================================================

/// Distance / similarity metric for [`pivot_score`] and [`pivot_score_weighted`]
/// (Hill, Yin, Stein, Wang, Wang & Jones 2025 *Nature*, "The pivot penalty in research").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PivotMetric {
    /// Cosine pivot size $1 - \frac{\mathbf{v}_{p_i} \cdot \mathbf{R}_i}{\|\mathbf{v}_{p_i}\|_2 \|\mathbf{R}_i\|_2} \in [0, 1]$
    /// (Hill et al. 2025 primary measure; supports optional TF-IDF item weights).
    #[default]
    Cosine,
    /// Jaccard set pivot size $1 - \frac{|S(p_i) \cap S(H_i)|}{|S(p_i) \cup S(H_i)|} \in [0, 1]$
    /// (weighted set Jaccard when optional item weights are supplied).
    Jaccard,
}

/// Configuration for [`pivot_score`], [`pivot_score_single`], [`pivot_score_weighted`], and
/// [`pivot_score_single_weighted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PivotConfig {
    /// Optional cap on the number of most recent prior papers included in history $H_i$.
    /// `None` includes all eligible prior papers.
    pub previous_k: Option<usize>,
    /// Optional inclusive maximum year lag `y_i - year <= year_window` (must be `>= 0`).
    /// `None` places no temporal horizon limit.
    pub year_window: Option<i16>,
    /// When `false` (default), earlier same-year papers in `(year, paper_id)` order are included
    /// in $H_i$. When `true`, only strictly earlier years (`year < y_i`) are included.
    pub strict_prior_year: bool,
    /// Distance metric comparing focal paper items against prior history $H_i$
    /// (default: [`PivotMetric::Cosine`]).
    pub metric: PivotMetric,
}

impl PivotConfig {
    /// Default configuration matching Hill, Yin, Stein, Wang, Wang & Jones (2025 *Nature*):
    /// 3-year strictly prior window (`year_window = Some(3)`, `strict_prior_year = true`) and
    /// [`PivotMetric::Cosine`].
    #[must_use]
    pub const fn hill_2025() -> Self {
        Self {
            previous_k: None,
            year_window: Some(3),
            strict_prior_year: true,
            metric: PivotMetric::Cosine,
        }
    }

    fn validate(&self) -> Result<()> {
        if let Some(w) = self.year_window {
            if w < 0 {
                return Err(ScisciError::InvalidInput(format!(
                    "pivot year_window must be >= 0, got {w}"
                )));
            }
        }
        Ok(())
    }
}

/// Per-paper research pivot score for an author.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotScoreEntry {
    /// Dense paper ID.
    pub paper_id: u32,
    /// Publication year of this paper.
    pub year: i16,
    /// Pivot distance $1 - \text{similarity} \in [0, 1]$ under [`PivotConfig::metric`]
    /// (`None` if $H_i$ is empty or either vector/set has zero weight).
    pub pivot_score: Option<f64>,
    /// Similarity score in `[0, 1]` under the configured [`PivotMetric`] (`Cosine` or `Jaccard`).
    pub similarity: Option<f64>,
    /// Cosine similarity $\cos(\mathbf{v}_{p_i}, \mathbf{R}_i) \in [0, 1]$ when
    /// `config.metric == PivotMetric::Cosine`, or `None` when `config.metric == PivotMetric::Jaccard`.
    pub cosine_similarity: Option<f64>,
}

/// Number of weighted sliding-window removals before re-summing cached history norms/weights to
/// prevent floating-point cancellation drift.
const WEIGHTED_PIVOT_RESUM_INTERVAL: usize = 64;

/// Compute per-item inverse document frequency (IDF) weights from CSR-grouped paper items
/// (references, cited journals, or fields) for use with [`pivot_score_weighted`].
///
/// Duplicate items within a paper are automatically deduplicated when computing document
/// frequencies $\text{df}_j = |\{p : j \in S(p)\}|$ across $N$ papers:
/// - `smooth = true`: $\text{idf}(j) = \ln\!\left(\frac{1 + N}{1 + \text{df}_j}\right) + 1.0 \ge 1.0$.
/// - `smooth = false`: $\text{idf}(j) = \ln(N / \text{df}_j)$ when $\text{df}_j > 0$, else `0.0`.
pub fn compute_item_idf_weights(
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    num_items: usize,
    smooth: bool,
) -> Result<Vec<f64>> {
    let n_papers = validate_offsets(paper_item_offsets, paper_items.len())?;
    let mut df = vec![0_u64; num_items];
    let mut scratch: Vec<u32> = Vec::new();

    for p in 0..n_papers {
        let s = paper_item_offsets[p] as usize;
        let e = paper_item_offsets[p + 1] as usize;
        scratch.clear();
        for &item in &paper_items[s..e] {
            if (item as usize) >= num_items {
                return Err(ScisciError::InvalidInput(format!(
                    "item ID {item} out of range for num_items={num_items}"
                )));
            }
            scratch.push(item);
        }
        scratch.sort_unstable();
        scratch.dedup();
        for &item in &scratch {
            df[item as usize] += 1;
        }
    }

    let n_f = n_papers as f64;
    let weights = df
        .into_iter()
        .map(|d| {
            if smooth {
                ((1.0 + n_f) / (1.0 + (d as f64))).ln() + 1.0
            } else if d > 0 && n_papers > 0 {
                (n_f / (d as f64)).ln().max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    Ok(weights)
}

#[derive(Default)]
struct PivotScratch {
    sorted_papers: Vec<(i16, u32)>,
    hist_counts: FxHashMap<u32, u32>,
    paper_items_buf: Vec<u32>,
}

#[inline]
fn hist_add_items(hist: &mut FxHashMap<u32, u32>, norm_sq: &mut u128, items: &[u32]) {
    for &item in items {
        let entry = hist.entry(item).or_insert(0);
        let old = u128::from(*entry);
        *norm_sq += 2 * old + 1;
        *entry += 1;
    }
}

#[inline]
fn hist_remove_items(hist: &mut FxHashMap<u32, u32>, norm_sq: &mut u128, items: &[u32]) {
    for &item in items {
        if let Some(entry) = hist.get_mut(&item) {
            let old = u128::from(*entry);
            *norm_sq -= 2 * old - 1;
            if *entry <= 1 {
                hist.remove(&item);
            } else {
                *entry -= 1;
            }
        }
    }
}

#[inline]
fn hist_add_items_weighted(
    hist: &mut FxHashMap<u32, u32>,
    norm_sq: &mut f64,
    weight_sum: &mut f64,
    items: &[u32],
    weights: &[f64],
) {
    for &item in items {
        let w = weights[item as usize];
        if w <= 0.0 {
            continue;
        }
        let entry = hist.entry(item).or_insert(0);
        let old = f64::from(*entry);
        if *entry == 0 {
            *weight_sum += w;
        }
        *norm_sq += (w * w) * (2.0 * old + 1.0);
        *entry += 1;
    }
}

#[inline]
fn hist_remove_items_weighted(
    hist: &mut FxHashMap<u32, u32>,
    norm_sq: &mut f64,
    weight_sum: &mut f64,
    pops_since_resum: &mut usize,
    items: &[u32],
    weights: &[f64],
) {
    for &item in items {
        let w = weights[item as usize];
        if w <= 0.0 {
            continue;
        }
        if let Some(entry) = hist.get_mut(&item) {
            let old = f64::from(*entry);
            *norm_sq -= (w * w) * (2.0 * old - 1.0);
            if *entry <= 1 {
                hist.remove(&item);
                *weight_sum -= w;
            } else {
                *entry -= 1;
            }
            *pops_since_resum += 1;
        }
    }
}

fn validate_item_weights(paper_items: &[u32], item_weights: Option<&[f64]>) -> Result<()> {
    let Some(weights) = item_weights else {
        return Ok(());
    };
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "item_weights[{idx}] must be finite and >= 0, got {w}"
            )));
        }
    }
    let max_len = weights.len();
    for &item in paper_items {
        if (item as usize) >= max_len {
            return Err(ScisciError::InvalidInput(format!(
                "paper item ID {item} out of range for item_weights length {max_len}"
            )));
        }
    }
    Ok(())
}

fn compute_author_pivot_with_scratch(
    author_papers: &[u32],
    paper_years: &[i16],
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    item_weights: Option<&[f64]>,
    config: &PivotConfig,
    scratch: &mut PivotScratch,
) -> Vec<PivotScoreEntry> {
    scratch.sorted_papers.clear();
    scratch.sorted_papers.reserve(author_papers.len());
    for &pid in author_papers {
        let p = pid as usize;
        if p < paper_years.len() {
            scratch.sorted_papers.push((paper_years[p], pid));
        }
    }
    scratch.sorted_papers.sort_unstable();
    scratch.sorted_papers.dedup();

    let n_author_papers = scratch.sorted_papers.len();
    if n_author_papers == 0 {
        return Vec::new();
    }

    scratch.hist_counts.clear();
    let mut r_norm_sq_u128: u128 = 0;
    let mut r_norm_sq_f64: f64 = 0.0;
    let mut r_weight_sum: f64 = 0.0;
    let mut pops_since_resum: usize = 0;
    let mut left: usize = 0;
    let mut right: usize = 0;
    let mut out = Vec::with_capacity(n_author_papers);

    for i in 0..n_author_papers {
        let (y_i, pid_i) = scratch.sorted_papers[i];

        // Target exclusive upper bound for prior papers eligible for paper i.
        let target_right = if config.strict_prior_year {
            let mut r = right;
            while r < i && scratch.sorted_papers[r].0 < y_i {
                r += 1;
            }
            r
        } else {
            i
        };

        // Advance right pointer (add newly entering prior papers to R).
        while right < target_right {
            let p_enter = scratch.sorted_papers[right].1 as usize;
            let s = paper_item_offsets[p_enter] as usize;
            let e = paper_item_offsets[p_enter + 1] as usize;
            if let Some(weights) = item_weights {
                hist_add_items_weighted(
                    &mut scratch.hist_counts,
                    &mut r_norm_sq_f64,
                    &mut r_weight_sum,
                    &paper_items[s..e],
                    weights,
                );
            } else {
                hist_add_items(
                    &mut scratch.hist_counts,
                    &mut r_norm_sq_u128,
                    &paper_items[s..e],
                );
            }
            right += 1;
        }

        // Advance left pointer to enforce previous_k and year_window.
        while left < right {
            let exceed_k = config.previous_k.is_some_and(|k| (right - left) > k);
            let exceed_year = config.year_window.is_some_and(|w| {
                i32::from(y_i) - i32::from(scratch.sorted_papers[left].0) > i32::from(w)
            });
            if exceed_k || exceed_year {
                let p_exit = scratch.sorted_papers[left].1 as usize;
                let s = paper_item_offsets[p_exit] as usize;
                let e = paper_item_offsets[p_exit + 1] as usize;
                if let Some(weights) = item_weights {
                    hist_remove_items_weighted(
                        &mut scratch.hist_counts,
                        &mut r_norm_sq_f64,
                        &mut r_weight_sum,
                        &mut pops_since_resum,
                        &paper_items[s..e],
                        weights,
                    );
                } else {
                    hist_remove_items(
                        &mut scratch.hist_counts,
                        &mut r_norm_sq_u128,
                        &paper_items[s..e],
                    );
                }
                left += 1;
            } else {
                break;
            }
        }

        // Periodic exact re-summation for weighted mode to prevent FP cancellation drift.
        if let Some(weights) = item_weights {
            if scratch.hist_counts.is_empty() {
                r_norm_sq_f64 = 0.0;
                r_weight_sum = 0.0;
                pops_since_resum = 0;
            } else if pops_since_resum >= WEIGHTED_PIVOT_RESUM_INTERVAL {
                let mut exact_norm_sq = 0.0_f64;
                let mut exact_w_sum = 0.0_f64;
                for (&it, &cnt) in &scratch.hist_counts {
                    let w = weights[it as usize];
                    let wc = w * f64::from(cnt);
                    exact_norm_sq += wc * wc;
                    exact_w_sum += w;
                }
                r_norm_sq_f64 = exact_norm_sq;
                r_weight_sum = exact_w_sum;
                pops_since_resum = 0;
            }
        }

        let p_cur = pid_i as usize;
        let s = paper_item_offsets[p_cur] as usize;
        let e = paper_item_offsets[p_cur + 1] as usize;
        if s == e || scratch.hist_counts.is_empty() {
            out.push(PivotScoreEntry {
                paper_id: pid_i,
                year: y_i,
                pivot_score: None,
                similarity: None,
                cosine_similarity: None,
            });
            continue;
        }

        // Sort current paper's items to get exact RLE counts and set membership.
        scratch.paper_items_buf.clear();
        scratch
            .paper_items_buf
            .extend_from_slice(&paper_items[s..e]);
        scratch.paper_items_buf.sort_unstable();

        let sim_opt = match (config.metric, item_weights) {
            (PivotMetric::Cosine, None) => {
                if r_norm_sq_u128 == 0 {
                    None
                } else {
                    let mut v_norm_sq: u128 = 0;
                    let mut dot: u128 = 0;
                    let mut idx = 0;
                    let m = scratch.paper_items_buf.len();
                    while idx < m {
                        let item = scratch.paper_items_buf[idx];
                        let mut end_run = idx + 1;
                        while end_run < m && scratch.paper_items_buf[end_run] == item {
                            end_run += 1;
                        }
                        let cnt = (end_run - idx) as u128;
                        v_norm_sq += cnt * cnt;
                        if let Some(&r_cnt) = scratch.hist_counts.get(&item) {
                            dot += cnt * u128::from(r_cnt);
                        }
                        idx = end_run;
                    }
                    if v_norm_sq == 0 {
                        None
                    } else {
                        Some(
                            ((dot as f64)
                                / ((v_norm_sq as f64).sqrt() * (r_norm_sq_u128 as f64).sqrt()))
                            .clamp(0.0, 1.0),
                        )
                    }
                }
            }
            (PivotMetric::Cosine, Some(weights)) => {
                if r_norm_sq_f64 <= 0.0 {
                    None
                } else {
                    let mut v_norm_sq = 0.0_f64;
                    let mut dot = 0.0_f64;
                    let mut idx = 0;
                    let m = scratch.paper_items_buf.len();
                    while idx < m {
                        let item = scratch.paper_items_buf[idx];
                        let mut end_run = idx + 1;
                        while end_run < m && scratch.paper_items_buf[end_run] == item {
                            end_run += 1;
                        }
                        let w = weights[item as usize];
                        if w > 0.0 {
                            let cnt = (end_run - idx) as f64;
                            let wc = w * cnt;
                            v_norm_sq += wc * wc;
                            if let Some(&r_cnt) = scratch.hist_counts.get(&item) {
                                dot += (w * w) * cnt * f64::from(r_cnt);
                            }
                        }
                        idx = end_run;
                    }
                    if v_norm_sq <= 0.0 {
                        None
                    } else {
                        Some((dot / (v_norm_sq.sqrt() * r_norm_sq_f64.sqrt())).clamp(0.0, 1.0))
                    }
                }
            }
            (PivotMetric::Jaccard, None) => {
                let mut v_distinct: usize = 0;
                let mut inter: usize = 0;
                let mut idx = 0;
                let m = scratch.paper_items_buf.len();
                while idx < m {
                    let item = scratch.paper_items_buf[idx];
                    let mut end_run = idx + 1;
                    while end_run < m && scratch.paper_items_buf[end_run] == item {
                        end_run += 1;
                    }
                    v_distinct += 1;
                    if scratch.hist_counts.contains_key(&item) {
                        inter += 1;
                    }
                    idx = end_run;
                }
                let union = v_distinct + scratch.hist_counts.len() - inter;
                if union == 0 {
                    None
                } else {
                    Some(((inter as f64) / (union as f64)).clamp(0.0, 1.0))
                }
            }
            (PivotMetric::Jaccard, Some(weights)) => {
                if r_weight_sum <= 0.0 {
                    None
                } else {
                    let mut v_w_sum = 0.0_f64;
                    let mut inter_w = 0.0_f64;
                    let mut idx = 0;
                    let m = scratch.paper_items_buf.len();
                    while idx < m {
                        let item = scratch.paper_items_buf[idx];
                        let mut end_run = idx + 1;
                        while end_run < m && scratch.paper_items_buf[end_run] == item {
                            end_run += 1;
                        }
                        let w = weights[item as usize];
                        if w > 0.0 {
                            v_w_sum += w;
                            if scratch.hist_counts.contains_key(&item) {
                                inter_w += w;
                            }
                        }
                        idx = end_run;
                    }
                    if v_w_sum <= 0.0 {
                        None
                    } else {
                        let union_w = (v_w_sum + r_weight_sum - inter_w).max(inter_w);
                        Some((inter_w / union_w).clamp(0.0, 1.0))
                    }
                }
            }
        };

        if let Some(sim) = sim_opt {
            let pivot = (1.0 - sim).clamp(0.0, 1.0);
            let cos_sim = match config.metric {
                PivotMetric::Cosine => Some(sim),
                PivotMetric::Jaccard => None,
            };
            out.push(PivotScoreEntry {
                paper_id: pid_i,
                year: y_i,
                pivot_score: Some(pivot),
                similarity: Some(sim),
                cosine_similarity: cos_sim,
            });
        } else {
            out.push(PivotScoreEntry {
                paper_id: pid_i,
                year: y_i,
                pivot_score: None,
                similarity: None,
                cosine_similarity: None,
            });
        }
    }

    out
}

/// Compute research pivot scores for a single author with optional per-item (e.g. IDF) weights.
///
/// Supports reference-set, cited-journal-set, or field-set career profiles via `paper_items` and
/// both [`PivotMetric::Cosine`] and [`PivotMetric::Jaccard`] via `config.metric`.
pub fn pivot_score_single_weighted(
    author_papers: &[u32],
    paper_years: &[i16],
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    item_weights: Option<&[f64]>,
    config: &PivotConfig,
) -> Result<Vec<PivotScoreEntry>> {
    config.validate()?;
    let n_papers = validate_offsets(paper_item_offsets, paper_items.len())?;
    if paper_years.len() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper_item_offsets count ({})",
            paper_years.len(),
            n_papers
        )));
    }
    validate_item_weights(paper_items, item_weights)?;
    let mut scratch = PivotScratch::default();
    Ok(compute_author_pivot_with_scratch(
        author_papers,
        paper_years,
        paper_item_offsets,
        paper_items,
        item_weights,
        config,
        &mut scratch,
    ))
}

/// Compute research pivot scores for a single author (unweighted convenience wrapper).
///
/// - `author_papers`: paper IDs authored by this researcher (deduplicated & sorted by `(year, paper_id)`).
/// - `paper_years`: publication year indexed by dense `paper_id`.
/// - `paper_item_offsets` / `paper_items`: CSR list of cited journal/reference/field IDs per paper
///   (repeated entries represent multiple occurrences of the same item).
pub fn pivot_score_single(
    author_papers: &[u32],
    paper_years: &[i16],
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    config: &PivotConfig,
) -> Result<Vec<PivotScoreEntry>> {
    pivot_score_single_weighted(
        author_papers,
        paper_years,
        paper_item_offsets,
        paper_items,
        None,
        config,
    )
}

/// Batch compute research pivot scores across CSR-grouped authors in parallel via Rayon with
/// optional per-item (e.g. IDF / TF-IDF) weights.
///
/// Returns one `Vec<PivotScoreEntry>` per author in chronological `(year, paper_id)` order.
pub fn pivot_score_weighted(
    author_paper_offsets: &[u64],
    author_papers: &[u32],
    paper_years: &[i16],
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    item_weights: Option<&[f64]>,
    config: &PivotConfig,
) -> Result<Vec<Vec<PivotScoreEntry>>> {
    config.validate()?;
    let n_authors = validate_offsets(author_paper_offsets, author_papers.len())?;
    let n_papers = validate_offsets(paper_item_offsets, paper_items.len())?;
    if paper_years.len() != n_papers {
        return Err(ScisciError::InvalidInput(format!(
            "paper_years length ({}) does not match paper_item_offsets count ({})",
            paper_years.len(),
            n_papers
        )));
    }
    validate_item_weights(paper_items, item_weights)?;
    if n_authors == 0 {
        return Ok(Vec::new());
    }

    let results = (0..n_authors)
        .into_par_iter()
        .map_init(PivotScratch::default, |scratch, a| {
            let start = author_paper_offsets[a] as usize;
            let end = author_paper_offsets[a + 1] as usize;
            compute_author_pivot_with_scratch(
                &author_papers[start..end],
                paper_years,
                paper_item_offsets,
                paper_items,
                item_weights,
                config,
                scratch,
            )
        })
        .collect();
    Ok(results)
}

/// Batch compute research pivot scores across CSR-grouped authors in parallel via Rayon
/// (unweighted convenience wrapper).
///
/// - `author_paper_offsets` / `author_papers`: CSR list of dense `paper_id`s per author.
/// - `paper_years`: publication year indexed by dense `paper_id`.
/// - `paper_item_offsets` / `paper_items`: CSR list of cited journal/reference/field IDs per paper.
///
/// Returns one `Vec<PivotScoreEntry>` per author in chronological `(year, paper_id)` order.
pub fn pivot_score(
    author_paper_offsets: &[u64],
    author_papers: &[u32],
    paper_years: &[i16],
    paper_item_offsets: &[u64],
    paper_items: &[u32],
    config: &PivotConfig,
) -> Result<Vec<Vec<PivotScoreEntry>>> {
    pivot_score_weighted(
        author_paper_offsets,
        author_papers,
        paper_years,
        paper_item_offsets,
        paper_items,
        None,
        config,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_simpson_shannon_and_gini_analytical() {
        // Simpson: uniform 4 categories -> 1 - 4*(0.25^2) = 0.75
        assert!(approx_eq(
            simpson_index(&[1.0, 1.0, 1.0, 1.0], false).unwrap(),
            0.75,
            1e-12
        ));
        // Finite-sample correction: [1, 1, 1, 1] -> N=4, sum n(n-1)=0 -> 1.0
        assert!(approx_eq(
            simpson_index(&[1.0, 1.0, 1.0, 1.0], true).unwrap(),
            1.0,
            1e-12
        ));
        // N = 1 edge cases
        assert!(approx_eq(simpson_index(&[1.0], false).unwrap(), 0.0, 1e-12));
        assert_eq!(simpson_index(&[1.0], true), None);
        assert_eq!(simpson_index(&[], false), None);

        // Shannon: uniform 4 categories
        assert!(approx_eq(
            shannon_entropy(&[2.0, 2.0, 2.0, 2.0], None, None).unwrap(),
            4.0_f64.ln(),
            1e-12
        ));
        // Base 2 -> 2.0 bits
        assert!(approx_eq(
            shannon_entropy(&[2.0, 2.0, 2.0, 2.0], Some(2.0), None).unwrap(),
            2.0,
            1e-12
        ));
        // Normalized by K = 4 -> 1.0; K = 1 -> 0.0
        assert!(approx_eq(
            shannon_entropy(&[2.0, 2.0, 2.0, 2.0], None, Some(4)).unwrap(),
            1.0,
            1e-12
        ));
        assert!(approx_eq(
            shannon_entropy(&[5.0], None, Some(1)).unwrap(),
            0.0,
            1e-12
        ));

        // Gini
        assert!(approx_eq(gini(&[1.0, 1.0, 1.0]).unwrap(), 0.0, 1e-12));
        assert!(approx_eq(gini(&[0.0, 0.0, 0.0, 1.0]).unwrap(), 0.75, 1e-12));
        assert!(approx_eq(gini(&[1.0, 3.0]).unwrap(), 0.25, 1e-12));
        assert!(approx_eq(gini(&[0.0, 0.0]).unwrap(), 0.0, 1e-12));
        assert_eq!(gini(&[]), None);
        assert_eq!(gini(&[-1.0, 2.0]), None);

        // Batch CSR checks
        let offsets = [0_u64, 2, 5];
        let vals = [1.0, 3.0, 2.0, 2.0, 2.0];
        let g = compute_gini(&offsets, &vals).unwrap();
        assert!(approx_eq(g[0].unwrap(), 0.25, 1e-12));
        assert!(approx_eq(g[1].unwrap(), 0.0, 1e-12));
    }

    #[test]
    fn test_field_matrices_distance_strength_and_rao_stirling() {
        // 3 fields (0, 1, 2), 4 papers:
        // p0 (2000): field 0
        // p1 (2001): field 1
        // p2 (2002): fields [0, 1] (multi-field paper; includes duplicate 0 to verify dedup)
        // p3 (2003): field 2
        let paper_years = [2000_i16, 2001, 2002, 2003];
        let pf_offsets = [0_u64, 1, 2, 5, 6];
        let pf_fields = [0_u32, 1, 0, 1, 0, 2];

        // Citation edges: p2 -> p0, p2 -> p1, p3 -> p0, p1 -> p0
        let citing = [2_u32, 2, 3, 1];
        let cited = [0_u32, 1, 0, 0];

        // Raw matrix with pub2field_norm = true (w(p2)=0.5 for fields 0 and 1):
        // p2->p0 adds 0.5 to (0,0) and (1,0)
        // p2->p1 adds 0.5 to (0,1) and (1,1)
        // p3->p0 adds 1.0 to (2,0)
        // p1->p0 adds 1.0 to (1,0)
        // So M = [[0.5, 0.5, 0], [1.5, 0.5, 0], [1.0, 0.0, 0]]
        let m_raw = field_citation_vectors(
            3,
            &pf_offsets,
            &pf_fields,
            &citing,
            &cited,
            CitationDirection::References,
            true,
            FieldNormMode::None,
        )
        .unwrap();
        assert!(approx_eq(m_raw.get(0, 0), 0.5, 1e-12));
        assert!(approx_eq(m_raw.get(0, 1), 0.5, 1e-12));
        assert!(approx_eq(m_raw.get(1, 0), 1.5, 1e-12));
        assert!(approx_eq(m_raw.get(1, 1), 0.5, 1e-12));
        assert!(approx_eq(m_raw.get(2, 0), 1.0, 1e-12));

        // Temporal shares must retain i > j asymmetric entries (fixing pyscisci bug!)
        let t_shares = field_citation_share_temporal(
            3,
            &paper_years,
            &pf_offsets,
            &pf_fields,
            &citing,
            &cited,
            CitationDirection::References,
            true,
            FieldNormMode::Row,
        )
        .unwrap();
        assert!(t_shares
            .iter()
            .any(|e| e.year == 2003 && e.source_field == 2 && e.target_field == 0));

        // Field citation strength (static, baseline_year = 1950):
        // Field weights across 4 papers (pub2field_norm=true):
        // f0: 1 + 0.5 = 1.5, f1: 1 + 0.5 = 1.5, f2: 1.0 -> total = 4.0 -> pi = [0.375, 0.375, 0.25]
        // Row-normalized S(2, 0) = 1.0 -> Strength(2, 0) = 1.0 / 0.375 = 8/3
        let strengths = field_citation_strength(
            3,
            &paper_years,
            &pf_offsets,
            &pf_fields,
            &citing,
            &cited,
            CitationDirection::References,
            true,
            1950,
            None,
        )
        .unwrap();
        let s20 = strengths
            .iter()
            .find(|e| e.source_field == 2 && e.target_field == 0)
            .unwrap();
        assert!(approx_eq(s20.value, 1.0 / 0.375, 1e-12));

        // Cosine distance on m_raw:
        // row 0 = [0.5, 0.5, 0], row 2 = [1.0, 0, 0] -> cos = 0.5 / sqrt(0.5) = 1/sqrt(2)
        // d(0, 2) = 1 - 1/sqrt(2)
        let dist = field_citation_distance(&m_raw, DistanceMetric::Cosine);
        assert!(approx_eq(dist.get(0, 0), 0.0, 1e-12));
        assert!(approx_eq(
            dist.get(0, 2),
            1.0 - std::f64::consts::FRAC_1_SQRT_2,
            1e-12
        ));
        assert_eq!(dist.upper_triangle_entries().len(), 3);

        // Analytical Rao-Stirling check:
        // D with off-diagonal d01 = 0.4, d02 = 0.8, d12 = 0.6; p = [0.5, 0.3, 0.2]
        // RS = 0.5*0.3*0.4 + 0.5*0.2*0.8 + 0.3*0.2*0.6 = 0.06 + 0.08 + 0.036 = 0.176
        let d_custom =
            FieldDistanceMatrix::from_dense(3, vec![0.0, 0.4, 0.8, 0.4, 0.0, 0.6, 0.8, 0.6, 0.0])
                .unwrap();
        let rs_batch = rao_stirling_from_distributions(
            &[0, 3, 4, 4],
            &[0, 1, 2, 1],
            &[5.0, 3.0, 2.0, 4.0],
            &d_custom,
        )
        .unwrap();
        assert!(approx_eq(rs_batch[0].unwrap(), 0.176, 1e-12));
        assert!(approx_eq(rs_batch[1].unwrap(), 0.0, 1e-12)); // single field
        assert_eq!(rs_batch[2], None); // no fields

        // End-to-end target-list Rao-Stirling: focal paper citing p0 (f0) and p1 (f1)
        // -> p = [0.5, 0.5, 0] -> RS = 0.5 * 0.5 * 0.4 = 0.1
        let rs_e2e = rao_stirling_interdisciplinarity(
            &[0, 2],
            &[0, 1],
            &pf_offsets,
            &pf_fields,
            true,
            &d_custom,
        )
        .unwrap();
        assert!(approx_eq(rs_e2e[0].unwrap(), 0.1, 1e-12));
    }

    #[test]
    fn test_pivot_score_sliding_window_and_options() {
        // 5 papers for 1 author:
        // p0 (2000): journals [1, 1]  -> v = {1: 2}
        // p1 (2001): journals [1, 2]  -> v = {1: 1, 2: 1}
        // p2 (2002): journals [2, 2]  -> v = {2: 2}
        // p3 (2002): journals [3]     -> v = {3: 1} (same year as p2!)
        // p4 (2010): journals [1]     -> v = {1: 1} (outside year_window = 3!)
        let paper_years = [2000_i16, 2001, 2002, 2002, 2010];
        let item_offsets = [0_u64, 2, 4, 6, 7, 8];
        let items = [1_u32, 1, 1, 2, 2, 2, 3, 1];
        let author_papers = [4_u32, 2, 0, 3, 1]; // intentionally unsorted

        // 1. Unbounded history, strict_prior_year = false:
        let res = pivot_score_single(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            &PivotConfig::default(),
        )
        .unwrap();
        assert_eq!(res.len(), 5);
        // p0: first paper -> None
        assert_eq!(res[0].paper_id, 0);
        assert_eq!(res[0].pivot_score, None);
        // p1 vs R={1:2}: v={1:1, 2:1}, dot=2, ||v||=sqrt(2), ||R||=2 -> cos=1/sqrt(2), pivot=1-1/sqrt(2)
        assert!(approx_eq(
            res[1].cosine_similarity.unwrap(),
            std::f64::consts::FRAC_1_SQRT_2,
            1e-12
        ));
        assert!(approx_eq(
            res[1].pivot_score.unwrap(),
            1.0 - std::f64::consts::FRAC_1_SQRT_2,
            1e-12
        ));
        // p3 (2002) has disjoint journal {3} -> cos = 0.0, pivot = 1.0 (full pivot!)
        assert!(approx_eq(res[3].cosine_similarity.unwrap(), 0.0, 1e-12));
        assert!(approx_eq(res[3].pivot_score.unwrap(), 1.0, 1e-12));

        // 2. previous_k = 1 and year_window = 3:
        let cfg_win = PivotConfig {
            previous_k: Some(1),
            year_window: Some(3),
            strict_prior_year: false,
            metric: PivotMetric::Cosine,
        };
        let res_win = pivot_score_single(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            &cfg_win,
        )
        .unwrap();
        // p2 (2002) sees only p1 (2001): R={1:1, 2:1}, v={2:2} -> cos = 2/(2*sqrt(2)) = 1/sqrt(2)
        assert!(approx_eq(
            res_win[2].cosine_similarity.unwrap(),
            std::f64::consts::FRAC_1_SQRT_2,
            1e-12
        ));
        // p4 (2010) has lag 2010 - 2002 = 8 > year_window(3) -> empty window -> None!
        assert_eq!(res_win[4].pivot_score, None);

        // 3. strict_prior_year = true: p3 (2002) must NOT include p2 (2002) in history!
        // Make p3 cite journal 2 (which p2 cites twice, p1 cites once, p0 doesn't cite)
        let items_strict = [1_u32, 1, 1, 2, 2, 2, 2, 1];
        let res_strict = pivot_score_single(
            &[0, 1, 2, 3],
            &paper_years,
            &item_offsets,
            &items_strict,
            &PivotConfig {
                strict_prior_year: true,
                ..Default::default()
            },
        )
        .unwrap();
        // For p3 (2002), strict history is {p0, p1} -> R = {1: 3, 2: 1}, v = {2: 1}
        // cos = 1 / sqrt(10)
        assert!(approx_eq(
            res_strict[3].cosine_similarity.unwrap(),
            1.0 / 10.0_f64.sqrt(),
            1e-12
        ));
    }

    #[test]
    fn test_pivot_score_sliding_window_matches_naive_reference() {
        // Verify O(L) sliding-window integer-norm tracker against O(L^2) brute-force across
        // randomized careers and all combinations of previous_k, year_window, strict_prior_year.
        let mut seed: u64 = 0xabcd_1234_5678_90ef;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };

        let n_papers = 40_usize;
        let mut paper_years = Vec::with_capacity(n_papers);
        let mut item_offsets = vec![0_u64];
        let mut items = Vec::new();
        for _ in 0..n_papers {
            paper_years.push(2000 + (next_u32() % 12) as i16);
            let deg = (next_u32() % 6) as usize;
            for _ in 0..deg {
                items.push(next_u32() % 8);
            }
            item_offsets.push(items.len() as u64);
        }

        let author_offsets = [0_u64, 20, 40];
        let author_papers: Vec<u32> = (0..40).collect();

        let configs = [
            PivotConfig {
                previous_k: None,
                year_window: None,
                strict_prior_year: false,
                metric: PivotMetric::Cosine,
            },
            PivotConfig {
                previous_k: Some(3),
                year_window: None,
                strict_prior_year: false,
                metric: PivotMetric::Cosine,
            },
            PivotConfig {
                previous_k: Some(4),
                year_window: Some(3),
                strict_prior_year: false,
                metric: PivotMetric::Cosine,
            },
            PivotConfig {
                previous_k: Some(4),
                year_window: Some(3),
                strict_prior_year: true,
                metric: PivotMetric::Cosine,
            },
            PivotConfig {
                previous_k: Some(0),
                year_window: None,
                strict_prior_year: false,
                metric: PivotMetric::Cosine,
            },
        ];

        for cfg in &configs {
            let fast = pivot_score(
                &author_offsets,
                &author_papers,
                &paper_years,
                &item_offsets,
                &items,
                cfg,
            )
            .unwrap();

            for (a, author_res) in fast.iter().enumerate() {
                let start = author_offsets[a] as usize;
                let end = author_offsets[a + 1] as usize;
                let mut sorted: Vec<(i16, u32)> = author_papers[start..end]
                    .iter()
                    .map(|&pid| (paper_years[pid as usize], pid))
                    .collect();
                sorted.sort_unstable();
                sorted.dedup();
                assert_eq!(author_res.len(), sorted.len());

                for (i, &(y_i, pid_i)) in sorted.iter().enumerate() {
                    let mut hist_idxs: Vec<usize> = (0..i)
                        .filter(|&j| {
                            let y_j = sorted[j].0;
                            if cfg.strict_prior_year && y_j >= y_i {
                                return false;
                            }
                            if let Some(w) = cfg.year_window {
                                if i32::from(y_i) - i32::from(y_j) > i32::from(w) {
                                    return false;
                                }
                            }
                            true
                        })
                        .collect();
                    if let Some(k) = cfg.previous_k {
                        if hist_idxs.len() > k {
                            let drop_n = hist_idxs.len() - k;
                            hist_idxs.drain(0..drop_n);
                        }
                    }

                    let mut r_map: FxHashMap<u32, f64> = FxHashMap::default();
                    for &j in &hist_idxs {
                        let pj = sorted[j].1 as usize;
                        for &it in &items[item_offsets[pj] as usize..item_offsets[pj + 1] as usize]
                        {
                            *r_map.entry(it).or_insert(0.0) += 1.0;
                        }
                    }
                    let mut v_map: FxHashMap<u32, f64> = FxHashMap::default();
                    let pi = pid_i as usize;
                    for &it in &items[item_offsets[pi] as usize..item_offsets[pi + 1] as usize] {
                        *v_map.entry(it).or_insert(0.0) += 1.0;
                    }

                    let r_norm = r_map.values().map(|v| v * v).sum::<f64>().sqrt();
                    let v_norm = v_map.values().map(|v| v * v).sum::<f64>().sqrt();
                    let expected = if r_norm == 0.0 || v_norm == 0.0 {
                        None
                    } else {
                        let dot: f64 = v_map
                            .iter()
                            .map(|(k, &vc)| vc * r_map.get(k).copied().unwrap_or(0.0))
                            .sum();
                        let sim = (dot / (r_norm * v_norm)).clamp(0.0, 1.0);
                        Some((1.0 - sim).clamp(0.0, 1.0))
                    };

                    match (author_res[i].pivot_score, expected) {
                        (None, None) => {}
                        (Some(got), Some(exp)) => assert!(
                            approx_eq(got, exp, 1e-12),
                            "mismatch author={a} i={i} cfg={cfg:?}: got={got} exp={exp}"
                        ),
                        (got, exp) => panic!("option mismatch: got={got:?} exp={exp:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn test_temporal_strength_citations_direction_and_distances() {
        // Verify Citations direction uses cited_year (not citing_year!) and temporal strength
        // accumulates baseline_year <= paper_year <= y cleanly.
        let paper_years = [2000_i16, 2001, 2005];
        let pf_offsets = [0_u64, 1, 2, 3];
        let pf_fields = [0_u32, 1, 2];
        // p2 (2005, f2) cites p0 (2000, f0) and p1 (2001, f1)
        let citing = [2_u32, 2];
        let cited = [0_u32, 1];

        let mats_cite = field_citation_vectors_temporal(
            3,
            &paper_years,
            &pf_offsets,
            &pf_fields,
            &citing,
            &cited,
            CitationDirection::Citations,
            false,
            FieldNormMode::None,
        )
        .unwrap();
        // Citations direction groups by cited_year: 2000 and 2001 (NOT 2005!)
        assert_eq!(mats_cite.len(), 2);
        assert_eq!(mats_cite[0].0, 2000);
        assert_eq!(mats_cite[1].0, 2001);
        assert!(approx_eq(mats_cite[0].1.get(0, 2), 1.0, 1e-12));
        assert!(approx_eq(mats_cite[1].1.get(1, 2), 1.0, 1e-12));

        // Temporal strength with baseline_year = 2000:
        // At y=2000: only p0 exists (f0 -> pi_0 = 1.0), S_col(0, 2) = 1.0 -> Strength = 1.0
        // At y=2001: p0, p1 exist (pi_0 = 0.5, pi_1 = 0.5), S_col(1, 2) = 1.0 -> Strength = 2.0
        let t_str = field_citation_strength_temporal(
            3,
            &paper_years,
            &pf_offsets,
            &pf_fields,
            &citing,
            &cited,
            CitationDirection::Citations,
            false,
            2000,
            None,
        )
        .unwrap();
        assert_eq!(t_str.len(), 2);
        assert!(approx_eq(t_str[0].value, 1.0, 1e-12));
        assert!(approx_eq(t_str[1].value, 2.0, 1e-12));

        // Distance metrics L1, L2/Euclidean, and zero-row cosine guard
        let dist_l1 = field_citation_distance(&mats_cite[0].1, DistanceMetric::L1);
        let dist_l2 = field_citation_distance(&mats_cite[0].1, DistanceMetric::Euclidean);
        let dist_cos = field_citation_distance(&mats_cite[0].1, DistanceMetric::Cosine);
        assert!(approx_eq(dist_l1.get(0, 1), 1.0, 1e-12));
        assert!(approx_eq(dist_l2.get(0, 1), 1.0, 1e-12));
        // Row 1 is all zeros -> cosine distance to row 0 is 1.0, diagonal is 0.0
        assert!(approx_eq(dist_cos.get(0, 1), 1.0, 1e-12));
        assert!(approx_eq(dist_cos.get(1, 1), 0.0, 1e-12));

        // Temporal Rao-Stirling (year 2000 present, year 2099 missing -> None)
        let d_temp = field_citation_distance_temporal(&mats_cite, DistanceMetric::Cosine);
        let rs_temp = rao_stirling_interdisciplinarity_temporal(
            &[2000, 2099],
            &[0, 2, 4],
            &[0, 1, 0, 1],
            &pf_offsets,
            &pf_fields,
            false,
            &d_temp,
        )
        .unwrap();
        assert!(approx_eq(rs_temp[0].unwrap(), 0.25, 1e-12)); // 0.5 * 0.5 * 1.0
        assert_eq!(rs_temp[1], None);
    }

    #[test]
    fn test_pivot_hill_2025_jaccard_and_tfidf_weights_parity() {
        // 1. Exact analytical Jaccard and TF-IDF Cosine checks:
        // p0 (2018): items [0, 0, 1] -> S(p0) = {0, 1}, counts = {0: 2, 1: 1}
        // p1 (2020): items [1, 2, 2] -> S(p1) = {1, 2}, counts = {1: 1, 2: 2}
        // p2 (2024): items [0, 1]    -> lag from p1 is 4 > 3 (Hill 2025 3-year window -> empty!)
        let paper_years = [2018_i16, 2020, 2024];
        let item_offsets = [0_u64, 3, 6, 8];
        let items = [0_u32, 0, 1, 1, 2, 2, 0, 1];
        let author_papers = [0_u32, 1, 2];

        // Hill 2025 default (Cosine, year_window=3, strict_prior_year=true):
        let cfg_hill = PivotConfig::hill_2025();
        let res_hill = pivot_score_single(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            &cfg_hill,
        )
        .unwrap();
        // p1 vs p0: dot = 1*1 = 1, ||v||=sqrt(5), ||R||=sqrt(5) -> cos = 1/5 = 0.2, pivot = 0.8
        assert!(approx_eq(res_hill[1].similarity.unwrap(), 0.2, 1e-12));
        assert!(approx_eq(
            res_hill[1].cosine_similarity.unwrap(),
            0.2,
            1e-12
        ));
        assert!(approx_eq(res_hill[1].pivot_score.unwrap(), 0.8, 1e-12));
        // p2 is 4 years after p1 (> 3) -> None
        assert_eq!(res_hill[2].pivot_score, None);

        // Jaccard unweighted:
        // p1 vs p0: S(p1)={1,2}, S(p0)={0,1} -> |inter|=1, |union|=3 -> sim=1/3, pivot=2/3
        let cfg_jacc = PivotConfig {
            metric: PivotMetric::Jaccard,
            ..PivotConfig::hill_2025()
        };
        let res_jacc = pivot_score_single(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            &cfg_jacc,
        )
        .unwrap();
        assert!(approx_eq(res_jacc[1].similarity.unwrap(), 1.0 / 3.0, 1e-12));
        assert!(approx_eq(
            res_jacc[1].pivot_score.unwrap(),
            2.0 / 3.0,
            1e-12
        ));
        assert_eq!(res_jacc[1].cosine_similarity, None);

        // IDF weights (smooth=true): N=3, df=[2, 3, 1]
        // w_0 = ln(4/3)+1, w_1 = ln(4/4)+1 = 1.0, w_2 = ln(4/2)+1 = ln(2)+1
        let idf = compute_item_idf_weights(&item_offsets, &items, 3, true).unwrap();
        assert!(approx_eq(idf[0], (4.0_f64 / 3.0).ln() + 1.0, 1e-12));
        assert!(approx_eq(idf[1], 1.0, 1e-12));
        assert!(approx_eq(idf[2], 2.0_f64.ln() + 1.0, 1e-12));

        // TF-IDF weighted Cosine on p1 vs p0 with custom weights [2.0, 1.0, 3.0]:
        // weighted R = [2*2, 1*1, 0] = [4, 1, 0] -> ||R|| = sqrt(17)
        // weighted v = [0, 1*1, 3*2] = [0, 1, 6] -> ||v|| = sqrt(37)
        // dot = 1 -> cos = 1 / sqrt(17 * 37)
        let custom_w = [2.0, 1.0, 3.0];
        let res_wcos = pivot_score_single_weighted(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            Some(&custom_w),
            &cfg_hill,
        )
        .unwrap();
        let exp_wcos = 1.0 / (17.0_f64 * 37.0).sqrt();
        assert!(approx_eq(res_wcos[1].similarity.unwrap(), exp_wcos, 1e-12));
        assert!(approx_eq(
            res_wcos[1].pivot_score.unwrap(),
            1.0 - exp_wcos,
            1e-12
        ));

        // Weighted Jaccard on p1 vs p0 with weights [2.0, 1.0, 3.0]:
        // inter = {1} -> 1.0; union = {0, 1, 2} -> 2.0 + 1.0 + 3.0 = 6.0 -> sim = 1/6, pivot = 5/6
        let res_wjacc = pivot_score_single_weighted(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            Some(&custom_w),
            &cfg_jacc,
        )
        .unwrap();
        assert!(approx_eq(
            res_wjacc[1].similarity.unwrap(),
            1.0 / 6.0,
            1e-12
        ));
        assert!(approx_eq(
            res_wjacc[1].pivot_score.unwrap(),
            5.0 / 6.0,
            1e-12
        ));

        // 2. Randomized brute-force parity over long career (> 80 papers to exercise weighted re-sum)
        let mut seed: u64 = 0xfeed_face_cafe_babe;
        let mut next_u32 = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        let n_papers = 85usize;
        let n_items = 10usize;
        let mut py = Vec::with_capacity(n_papers);
        let mut po = vec![0_u64];
        let mut pi = Vec::new();
        for _ in 0..n_papers {
            py.push(2000 + (next_u32() % 20) as i16);
            let deg = (next_u32() % 5) as usize;
            for _ in 0..deg {
                pi.push(next_u32() % (n_items as u32));
            }
            po.push(pi.len() as u64);
        }
        // Include a zero-weight item (item 0) to test zero-weight filtering!
        let mut weights = compute_item_idf_weights(&po, &pi, n_items, true).unwrap();
        weights[0] = 0.0;

        let ao = [0_u64, n_papers as u64];
        let ap: Vec<u32> = (0..n_papers as u32).collect();

        for &metric in &[PivotMetric::Cosine, PivotMetric::Jaccard] {
            for &use_weights in &[false, true] {
                let cfg = PivotConfig {
                    previous_k: Some(5),
                    year_window: Some(4),
                    strict_prior_year: true,
                    metric,
                };
                let w_opt = use_weights.then_some(weights.as_slice());
                let fast = pivot_score_weighted(&ao, &ap, &py, &po, &pi, w_opt, &cfg).unwrap();
                let mut sorted: Vec<(i16, u32)> =
                    (0..n_papers as u32).map(|p| (py[p as usize], p)).collect();
                sorted.sort_unstable();

                for (i, &(y_i, pid_i)) in sorted.iter().enumerate() {
                    let mut hist: Vec<usize> = (0..i)
                        .filter(|&j| {
                            let y_j = sorted[j].0;
                            y_j < y_i && (i32::from(y_i) - i32::from(y_j) <= 4)
                        })
                        .collect();
                    if hist.len() > 5 {
                        hist.drain(0..(hist.len() - 5));
                    }
                    let mut r_map: FxHashMap<u32, f64> = FxHashMap::default();
                    for &j in &hist {
                        let pj = sorted[j].1 as usize;
                        for &it in &pi[po[pj] as usize..po[pj + 1] as usize] {
                            let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                            if w > 0.0 {
                                *r_map.entry(it).or_insert(0.0) += 1.0;
                            }
                        }
                    }
                    let mut v_map: FxHashMap<u32, f64> = FxHashMap::default();
                    let p_cur = pid_i as usize;
                    for &it in &pi[po[p_cur] as usize..po[p_cur + 1] as usize] {
                        let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                        if w > 0.0 {
                            *v_map.entry(it).or_insert(0.0) += 1.0;
                        }
                    }

                    let expected = if r_map.is_empty() || v_map.is_empty() {
                        None
                    } else {
                        let sim = match metric {
                            PivotMetric::Cosine => {
                                let r_norm = r_map
                                    .iter()
                                    .map(|(&it, &c)| {
                                        let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                                        (w * c) * (w * c)
                                    })
                                    .sum::<f64>()
                                    .sqrt();
                                let v_norm = v_map
                                    .iter()
                                    .map(|(&it, &c)| {
                                        let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                                        (w * c) * (w * c)
                                    })
                                    .sum::<f64>()
                                    .sqrt();
                                let dot = v_map
                                    .iter()
                                    .map(|(&it, &vc)| {
                                        let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                                        w * w * vc * r_map.get(&it).copied().unwrap_or(0.0)
                                    })
                                    .sum::<f64>();
                                (dot / (r_norm * v_norm)).clamp(0.0, 1.0)
                            }
                            PivotMetric::Jaccard => {
                                let mut inter = 0.0;
                                let mut vw = 0.0;
                                for &it in v_map.keys() {
                                    let w = w_opt.map_or(1.0, |ws| ws[it as usize]);
                                    vw += w;
                                    if r_map.contains_key(&it) {
                                        inter += w;
                                    }
                                }
                                let rw: f64 = r_map
                                    .keys()
                                    .map(|&it| w_opt.map_or(1.0, |ws| ws[it as usize]))
                                    .sum();
                                (inter / (vw + rw - inter)).clamp(0.0, 1.0)
                            }
                        };
                        Some((1.0 - sim).clamp(0.0, 1.0))
                    };

                    match (fast[0][i].pivot_score, expected) {
                        (None, None) => {}
                        (Some(g), Some(e)) => assert!(
                            approx_eq(g, e, 1e-12),
                            "mismatch metric={metric:?} w={use_weights} i={i}: got={g} exp={e}"
                        ),
                        (g, e) => panic!(
                            "option mismatch metric={metric:?} w={use_weights} i={i}: got={g:?} exp={e:?}"
                        ),
                    }
                }
            }
        }

        // Validation errors on weights
        assert!(pivot_score_single_weighted(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            Some(&[-1.0, 1.0, 1.0]),
            &cfg_hill
        )
        .is_err());
        assert!(pivot_score_single_weighted(
            &author_papers,
            &paper_years,
            &item_offsets,
            &items,
            Some(&[1.0]), // too short for item ID 2
            &cfg_hill
        )
        .is_err());
    }
}
