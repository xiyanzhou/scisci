//! Embedding-space scientometric kernels (Shibayama, Yin & Matsumoto 2021 *PLOS ONE*;
//! Kozlowski et al. 2022 *PNAS*; modern 2024–2026 semantic SciSci).
//!
//! Pre-normalizes contiguous row-major `f32` or `f64` embedding matrices into unit-L2 vectors
//! once via Rayon (marking zero-norm, non-finite, or masked rows invalid), then evaluates safe
//! (`#![deny(unsafe_code)]`) 4-way unrolled auto-vectorizable dot products in parallel:
//! - [`embedding_novelty`]: pairwise cosine distances among a paper's referenced embeddings
//!   (Shibayama et al. 2021), including an exact $O(md)$ mean-only shortcut and deterministic
//!   subsampling cap for mega-review papers.
//! - [`semantic_reference_distance`] and [`semantic_disruption`]: focal-to-reference centroid
//!   distance, reference-to-citation centroid shift, net semantic disruption, and $O(|C| d)$
//!   citing semantic dispersion.
//! - [`semantic_career_pivot`]: $O(L \cdot d)$ sliding-window career semantic drift with
//!   periodic re-summation to prevent floating-point cancellation drift.

use rayon::prelude::*;

use crate::error::{Result, ScisciError};
use crate::graph::{CsrGraph, MISSING_YEAR};
use crate::metrics::validate_offsets;
use crate::NodeId;

/// Minimum norm threshold below which a summed centroid vector is treated as zero/degenerate.
const CENTROID_NORM_EPS: f64 = 1e-12;

/// Number of sliding-window removals before re-summing the running centroid vector in
/// [`semantic_career_pivot`] to eliminate floating-point cancellation drift.
const RESUM_INTERVAL: usize = 64;

/// Minimum number of items before Rayon parallelism is engaged.
const PAR_ITEM_THRESHOLD: usize = 64;

// ============================================================================
// Sealed Scalar Trait & Safe Auto-Vectorizable Unrolled Vector Operations
// ============================================================================

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Scalar type supported by embedding kernels (`f32` and `f64`).
///
/// This trait is sealed and implemented only for `f32` and `f64`.
pub trait EmbeddingFloat: sealed::Sealed + Copy + Send + Sync + 'static {
    /// Additive identity (`0.0`).
    const ZERO: Self;

    /// Normalize `src` into `dst` (same length) to unit L2 norm.
    ///
    /// Returns `true` iff every coordinate in `src` is finite and `||src||_2 > 0`.
    /// When `false`, `dst` is filled with zeros.
    fn normalize_row(src: &[Self], dst: &mut [Self]) -> bool;

    /// Compute the inner product of two equal-length slices using a 4-way unrolled loop
    /// accumulated in `f64` for both SIMD auto-vectorization and numerical stability.
    fn dot_f64(a: &[Self], b: &[Self]) -> f64;

    /// Compute the inner product of an embedding slice `a` with an `f64` accumulator vector `b`.
    fn dot_with_f64_vec(a: &[Self], b: &[f64]) -> f64;

    /// Add `src` element-wise into `acc` (`acc[i] += src[i]`).
    fn add_into_f64(acc: &mut [f64], src: &[Self]);

    /// Subtract `src` element-wise from `acc` (`acc[i] -= src[i]`).
    fn sub_from_f64(acc: &mut [f64], src: &[Self]);
}

impl EmbeddingFloat for f32 {
    const ZERO: Self = 0.0;

    #[inline]
    fn normalize_row(src: &[f32], dst: &mut [f32]) -> bool {
        debug_assert_eq!(src.len(), dst.len());
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (chunks, rem) = src.as_chunks::<4>();
        for c in chunks {
            let x0 = f64::from(c[0]);
            let x1 = f64::from(c[1]);
            let x2 = f64::from(c[2]);
            let x3 = f64::from(c[3]);
            s0 += x0 * x0;
            s1 += x1 * x1;
            s2 += x2 * x2;
            s3 += x3 * x3;
        }
        let mut tail = 0.0_f64;
        for &v in rem {
            let x = f64::from(v);
            tail += x * x;
        }
        let norm_sq = (s0 + s1) + (s2 + s3) + tail;
        if !norm_sq.is_finite() || norm_sq <= 0.0 {
            dst.fill(0.0);
            return false;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        if !inv_norm.is_finite() {
            dst.fill(0.0);
            return false;
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = (f64::from(s) * inv_norm) as f32;
        }
        true
    }

    #[inline]
    fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (ca, ra) = a.as_chunks::<4>();
        let (cb, rb) = b.as_chunks::<4>();
        for (xa, xb) in ca.iter().zip(cb.iter()) {
            s0 += f64::from(xa[0]) * f64::from(xb[0]);
            s1 += f64::from(xa[1]) * f64::from(xb[1]);
            s2 += f64::from(xa[2]) * f64::from(xb[2]);
            s3 += f64::from(xa[3]) * f64::from(xb[3]);
        }
        let mut tail = 0.0_f64;
        for (&xa, &xb) in ra.iter().zip(rb.iter()) {
            tail += f64::from(xa) * f64::from(xb);
        }
        (s0 + s1) + (s2 + s3) + tail
    }

    #[inline]
    fn dot_with_f64_vec(a: &[f32], b: &[f64]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (ca, ra) = a.as_chunks::<4>();
        let (cb, rb) = b.as_chunks::<4>();
        for (xa, xb) in ca.iter().zip(cb.iter()) {
            s0 += f64::from(xa[0]) * xb[0];
            s1 += f64::from(xa[1]) * xb[1];
            s2 += f64::from(xa[2]) * xb[2];
            s3 += f64::from(xa[3]) * xb[3];
        }
        let mut tail = 0.0_f64;
        for (&xa, &xb) in ra.iter().zip(rb.iter()) {
            tail += f64::from(xa) * xb;
        }
        (s0 + s1) + (s2 + s3) + tail
    }

    #[inline]
    fn add_into_f64(acc: &mut [f64], src: &[f32]) {
        debug_assert_eq!(acc.len(), src.len());
        let (ca, ra) = acc.as_chunks_mut::<4>();
        let (cs, rs) = src.as_chunks::<4>();
        for (a, s) in ca.iter_mut().zip(cs.iter()) {
            a[0] += f64::from(s[0]);
            a[1] += f64::from(s[1]);
            a[2] += f64::from(s[2]);
            a[3] += f64::from(s[3]);
        }
        for (a, &s) in ra.iter_mut().zip(rs.iter()) {
            *a += f64::from(s);
        }
    }

    #[inline]
    fn sub_from_f64(acc: &mut [f64], src: &[f32]) {
        debug_assert_eq!(acc.len(), src.len());
        let (ca, ra) = acc.as_chunks_mut::<4>();
        let (cs, rs) = src.as_chunks::<4>();
        for (a, s) in ca.iter_mut().zip(cs.iter()) {
            a[0] -= f64::from(s[0]);
            a[1] -= f64::from(s[1]);
            a[2] -= f64::from(s[2]);
            a[3] -= f64::from(s[3]);
        }
        for (a, &s) in ra.iter_mut().zip(rs.iter()) {
            *a -= f64::from(s);
        }
    }
}

impl EmbeddingFloat for f64 {
    const ZERO: Self = 0.0;

    #[inline]
    fn normalize_row(src: &[f64], dst: &mut [f64]) -> bool {
        debug_assert_eq!(src.len(), dst.len());
        let norm_sq = dot_f64_slice(src, src);
        if !norm_sq.is_finite() || norm_sq <= 0.0 {
            dst.fill(0.0);
            return false;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        if !inv_norm.is_finite() {
            dst.fill(0.0);
            return false;
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv_norm;
        }
        true
    }

    #[inline]
    fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        dot_f64_slice(a, b)
    }

    #[inline]
    fn dot_with_f64_vec(a: &[f64], b: &[f64]) -> f64 {
        dot_f64_slice(a, b)
    }

    #[inline]
    fn add_into_f64(acc: &mut [f64], src: &[f64]) {
        debug_assert_eq!(acc.len(), src.len());
        let (ca, ra) = acc.as_chunks_mut::<4>();
        let (cs, rs) = src.as_chunks::<4>();
        for (a, s) in ca.iter_mut().zip(cs.iter()) {
            a[0] += s[0];
            a[1] += s[1];
            a[2] += s[2];
            a[3] += s[3];
        }
        for (a, &s) in ra.iter_mut().zip(rs.iter()) {
            *a += s;
        }
    }

    #[inline]
    fn sub_from_f64(acc: &mut [f64], src: &[f64]) {
        debug_assert_eq!(acc.len(), src.len());
        let (ca, ra) = acc.as_chunks_mut::<4>();
        let (cs, rs) = src.as_chunks::<4>();
        for (a, s) in ca.iter_mut().zip(cs.iter()) {
            a[0] -= s[0];
            a[1] -= s[1];
            a[2] -= s[2];
            a[3] -= s[3];
        }
        for (a, &s) in ra.iter_mut().zip(rs.iter()) {
            *a -= s;
        }
    }
}

#[inline]
fn dot_f64_slice(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
    }
    let mut tail = 0.0_f64;
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        tail += xa * xb;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Exact linear-interpolation quantile (`numpy.percentile(..., method="linear")`) on a non-empty
/// sorted slice.
#[inline]
fn linear_quantile_sorted(sorted: &[f64], q: f64) -> f64 {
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

// ============================================================================
// Inline Deterministic PRNG for Subsampling Mega-Review Reference Lists
// ============================================================================

struct SampleRng {
    s: [u64; 4],
}

impl SampleRng {
    #[inline]
    fn from_paper_seed(base_seed: u64, paper_idx: u64) -> Self {
        let mut z = base_seed ^ paper_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut next_sm = || -> u64 {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let mut s = [next_sm(), next_sm(), next_sm(), next_sm()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let x = self.next_u64();
            let prod = u128::from(x) * u128::from(b);
            if (prod as u64) >= threshold {
                return (prod >> 64) as usize;
            }
        }
    }

    /// Partial Fisher-Yates shuffle placing `k` uniformly sampled elements into `slice[..k]`.
    #[inline]
    fn partial_shuffle<U>(&mut self, slice: &mut [U], k: usize) {
        let n = slice.len();
        for i in 0..k.min(n) {
            let j = i + self.gen_range_usize(n - i);
            slice.swap(i, j);
        }
    }
}

// ============================================================================
// Pre-Normalized Unit Embedding Table
// ============================================================================

/// Pre-normalized contiguous row-major unit-L2 embedding matrix (`f32` or `f64`).
///
/// Construct once via [`NormalizedEmbeddings::from_slice`] and reuse across
/// [`embedding_novelty_normalized`], [`semantic_reference_distance_normalized`],
/// [`semantic_disruption_normalized`], and [`semantic_career_pivot_normalized`] to avoid
/// redundant normalization passes.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedEmbeddings<T: EmbeddingFloat> {
    data: Vec<T>,
    valid: Vec<bool>,
    dim: usize,
    n_items: usize,
}

impl<T: EmbeddingFloat> NormalizedEmbeddings<T> {
    /// Normalize a flat row-major embedding slice (`flat.len() == n_items * dim`) in parallel
    /// via Rayon.
    ///
    /// Any row with `valid_mask[i] == false`, any non-finite coordinate, or zero L2 norm is
    /// marked invalid and zero-filled.
    pub fn from_slice(flat: &[T], dim: usize, valid_mask: Option<&[bool]>) -> Result<Self> {
        if dim == 0 {
            return Err(ScisciError::InvalidInput(
                "embedding dim must be > 0".to_string(),
            ));
        }
        if !flat.len().is_multiple_of(dim) {
            return Err(ScisciError::InvalidInput(format!(
                "flat embedding length ({}) is not a multiple of dim ({dim})",
                flat.len()
            )));
        }
        let n_items = flat.len() / dim;
        if let Some(mask) = valid_mask {
            if mask.len() != n_items {
                return Err(ScisciError::InvalidInput(format!(
                    "valid_mask length ({}) does not match item count ({n_items})",
                    mask.len()
                )));
            }
        }
        if n_items == 0 {
            return Ok(Self {
                data: Vec::new(),
                valid: Vec::new(),
                dim,
                n_items: 0,
            });
        }

        let mut data = vec![T::ZERO; flat.len()];
        let mut valid = vec![false; n_items];

        if n_items >= PAR_ITEM_THRESHOLD {
            data.par_chunks_exact_mut(dim)
                .zip(valid.par_iter_mut())
                .enumerate()
                .for_each(|(i, (dst, v_flag))| {
                    if valid_mask.is_some_and(|mask| !mask[i]) {
                        return;
                    }
                    let src = &flat[i * dim..(i + 1) * dim];
                    *v_flag = T::normalize_row(src, dst);
                });
        } else {
            for i in 0..n_items {
                if valid_mask.is_some_and(|mask| !mask[i]) {
                    continue;
                }
                let src = &flat[i * dim..(i + 1) * dim];
                let dst = &mut data[i * dim..(i + 1) * dim];
                valid[i] = T::normalize_row(src, dst);
            }
        }

        Ok(Self {
            data,
            valid,
            dim,
            n_items,
        })
    }

    /// Number of embedding rows (papers).
    #[inline]
    pub fn num_items(&self) -> usize {
        self.n_items
    }

    /// Embedding dimensionality $d$.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns `true` iff row `idx` is in bounds and has a finite unit-L2 embedding.
    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        idx < self.n_items && self.valid[idx]
    }

    /// Count of valid unit-L2 embedding rows.
    #[inline]
    pub fn valid_count(&self) -> usize {
        self.valid.iter().filter(|&&v| v).count()
    }

    /// Borrow the unit-normalized row slice for `idx`, or `None` if out of bounds or invalid.
    #[inline]
    pub fn row(&self, idx: usize) -> Option<&[T]> {
        if self.is_valid(idx) {
            let start = idx * self.dim;
            Some(&self.data[start..start + self.dim])
        } else {
            None
        }
    }

    #[inline]
    fn row_unchecked_valid(&self, idx: usize) -> &[T] {
        let start = idx * self.dim;
        &self.data[start..start + self.dim]
    }

    /// Cosine distance $1 - \hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j \in [0, 2]$ between
    /// two rows (`None` if either row is invalid or out of bounds).
    #[inline]
    pub fn cosine_distance(&self, i: usize, j: usize) -> Option<f64> {
        let a = self.row(i)?;
        let b = self.row(j)?;
        let cos = T::dot_f64(a, b).clamp(-1.0, 1.0);
        Some((1.0 - cos).clamp(0.0, 2.0))
    }
}

// ============================================================================
// 1. Embedding Novelty (Shibayama, Yin & Matsumoto 2021 PLOS ONE)
// ============================================================================

/// Configuration for [`embedding_novelty`] and [`embedding_novelty_normalized`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingNoveltyConfig {
    /// If `true`, compute only the exact $O(md)$ mean pairwise cosine distance
    /// $1 - (\|\sum \hat{\mathbf{e}}_a\|_2^2 - m) / (m(m - 1))$, leaving `max`, `p90`, `p95`,
    /// `median`, and `std` as `f64::NAN`. Default: `false`.
    pub mean_only: bool,
    /// Optional sampling cap for papers with many valid references when `mean_only == false`.
    /// When `valid_ref_count > cap`, deterministically subsamples `cap` distinct valid references
    /// via Fisher-Yates partial shuffle (must be `>= 2` if `Some`). Default: `None`.
    pub max_refs: Option<usize>,
    /// Deterministic PRNG seed used when `max_refs` subsampling triggers (default: `42`).
    pub seed: u64,
    /// Delta degrees of freedom for pairwise distance standard deviation: `1` (sample std,
    /// default per Shibayama et al. 2021; yields `f64::NAN` for $m < 3$) or `0` (population std).
    pub ddof: u8,
}

impl Default for EmbeddingNoveltyConfig {
    fn default() -> Self {
        Self {
            mean_only: false,
            max_refs: None,
            seed: 42,
            ddof: 1,
        }
    }
}

impl EmbeddingNoveltyConfig {
    fn validate(&self) -> Result<()> {
        if self.ddof > 1 {
            return Err(ScisciError::InvalidInput(format!(
                "embedding_novelty ddof must be 0 or 1, got {}",
                self.ddof
            )));
        }
        if let Some(cap) = self.max_refs {
            if cap < 2 {
                return Err(ScisciError::InvalidInput(format!(
                    "embedding_novelty max_refs must be >= 2 when specified, got {cap}"
                )));
            }
        }
        Ok(())
    }
}

/// Flat columnar output of [`embedding_novelty`] and [`embedding_novelty_normalized`].
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingNoveltyResult {
    /// Mean pairwise cosine distance among valid referenced embeddings (`f64::NAN` if `< 2`).
    pub mean: Vec<f64>,
    /// Maximum pairwise cosine distance ($\text{Novel}_{100}$, `f64::NAN` if `< 2` or `mean_only`).
    pub max: Vec<f64>,
    /// 90th percentile pairwise cosine distance (`f64::NAN` if `< 2` or `mean_only`).
    pub p90: Vec<f64>,
    /// 95th percentile pairwise cosine distance (`f64::NAN` if `< 2` or `mean_only`).
    pub p95: Vec<f64>,
    /// Median (50th percentile) pairwise cosine distance (`f64::NAN` if `< 2` or `mean_only`).
    pub median: Vec<f64>,
    /// Standard deviation of pairwise cosine distances (`f64::NAN` if `< 2`, `mean_only`, or
    /// `ddof == 1` with `< 3` valid references).
    pub std: Vec<f64>,
    /// Number of distinct valid referenced embeddings $m = |R_e(p)|$.
    pub valid_ref_count: Vec<u32>,
}

struct EmbNoveltyScratch {
    valid_refs: Vec<NodeId>,
    dists: Vec<f64>,
    sum_vec: Vec<f64>,
}

impl EmbNoveltyScratch {
    fn new(dim: usize) -> Self {
        Self {
            valid_refs: Vec::new(),
            dists: Vec::new(),
            sum_vec: vec![0.0; dim],
        }
    }
}

struct EmbNoveltyRow {
    mean: f64,
    max: f64,
    p90: f64,
    p95: f64,
    median: f64,
    std: f64,
    valid_ref_count: u32,
}

fn eval_embedding_novelty_row<T: EmbeddingFloat>(
    paper_idx: usize,
    refs: &[NodeId],
    emb: &NormalizedEmbeddings<T>,
    config: &EmbeddingNoveltyConfig,
    scratch: &mut EmbNoveltyScratch,
) -> EmbNoveltyRow {
    scratch.valid_refs.clear();
    for &r in refs {
        if emb.is_valid(r as usize) {
            scratch.valid_refs.push(r);
        }
    }
    scratch.valid_refs.sort_unstable();
    scratch.valid_refs.dedup();

    let m = scratch.valid_refs.len();
    let valid_ref_count = m as u32;
    if m < 2 {
        return EmbNoveltyRow {
            mean: f64::NAN,
            max: f64::NAN,
            p90: f64::NAN,
            p95: f64::NAN,
            median: f64::NAN,
            std: f64::NAN,
            valid_ref_count,
        };
    }

    if config.mean_only {
        scratch.sum_vec.fill(0.0);
        for &r in &scratch.valid_refs {
            T::add_into_f64(&mut scratch.sum_vec, emb.row_unchecked_valid(r as usize));
        }
        let sum_norm_sq = dot_f64_slice(&scratch.sum_vec, &scratch.sum_vec);
        let mf = m as f64;
        let mean = (1.0 - (sum_norm_sq - mf) / (mf * (mf - 1.0))).clamp(0.0, 2.0);
        return EmbNoveltyRow {
            mean,
            max: f64::NAN,
            p90: f64::NAN,
            p95: f64::NAN,
            median: f64::NAN,
            std: f64::NAN,
            valid_ref_count,
        };
    }

    // Optional deterministic subsampling cap for mega-review papers.
    let k = if let Some(cap) = config.max_refs {
        if m > cap {
            let mut rng = SampleRng::from_paper_seed(config.seed, paper_idx as u64);
            rng.partial_shuffle(&mut scratch.valid_refs, cap);
            cap
        } else {
            m
        }
    } else {
        m
    };

    let n_pairs = k * (k - 1) / 2;
    scratch.dists.clear();
    scratch.dists.reserve(n_pairs);

    let mut sum = 0.0_f64;
    for a in 0..k {
        let va = emb.row_unchecked_valid(scratch.valid_refs[a] as usize);
        for b in (a + 1)..k {
            let vb = emb.row_unchecked_valid(scratch.valid_refs[b] as usize);
            let cos = T::dot_f64(va, vb).clamp(-1.0, 1.0);
            let d = (1.0 - cos).clamp(0.0, 2.0);
            sum += d;
            scratch.dists.push(d);
        }
    }

    let mean = sum / (n_pairs as f64);
    let std = if n_pairs > usize::from(config.ddof) {
        let mut sq_diff = 0.0_f64;
        for &d in &scratch.dists {
            let diff = d - mean;
            sq_diff += diff * diff;
        }
        let denom = (n_pairs - usize::from(config.ddof)) as f64;
        (sq_diff / denom).max(0.0).sqrt()
    } else {
        f64::NAN
    };

    scratch.dists.sort_unstable_by(f64::total_cmp);
    let max = scratch.dists[n_pairs - 1];
    let median = linear_quantile_sorted(&scratch.dists, 0.50);
    let p90 = linear_quantile_sorted(&scratch.dists, 0.90);
    let p95 = linear_quantile_sorted(&scratch.dists, 0.95);

    EmbNoveltyRow {
        mean,
        max,
        p90,
        p95,
        median,
        std,
        valid_ref_count,
    }
}

/// Compute Shibayama et al. (2021) embedding novelty from pre-normalized unit embeddings.
pub fn embedding_novelty_normalized<T: EmbeddingFloat>(
    ref_offsets: &[u64],
    ref_ids: &[NodeId],
    embeddings: &NormalizedEmbeddings<T>,
    config: &EmbeddingNoveltyConfig,
) -> Result<EmbeddingNoveltyResult> {
    config.validate()?;
    let n_focus = validate_offsets(ref_offsets, ref_ids.len())?;
    if n_focus == 0 {
        return Ok(EmbeddingNoveltyResult {
            mean: Vec::new(),
            max: Vec::new(),
            p90: Vec::new(),
            p95: Vec::new(),
            median: Vec::new(),
            std: Vec::new(),
            valid_ref_count: Vec::new(),
        });
    }

    let dim = embeddings.dim();
    let rows: Vec<EmbNoveltyRow> = if n_focus >= PAR_ITEM_THRESHOLD {
        (0..n_focus)
            .into_par_iter()
            .map_init(
                || EmbNoveltyScratch::new(dim),
                |scratch, i| {
                    let s = ref_offsets[i] as usize;
                    let e = ref_offsets[i + 1] as usize;
                    eval_embedding_novelty_row(i, &ref_ids[s..e], embeddings, config, scratch)
                },
            )
            .collect()
    } else {
        let mut scratch = EmbNoveltyScratch::new(dim);
        (0..n_focus)
            .map(|i| {
                let s = ref_offsets[i] as usize;
                let e = ref_offsets[i + 1] as usize;
                eval_embedding_novelty_row(i, &ref_ids[s..e], embeddings, config, &mut scratch)
            })
            .collect()
    };

    let mut mean = Vec::with_capacity(n_focus);
    let mut max = Vec::with_capacity(n_focus);
    let mut p90 = Vec::with_capacity(n_focus);
    let mut p95 = Vec::with_capacity(n_focus);
    let mut median = Vec::with_capacity(n_focus);
    let mut std = Vec::with_capacity(n_focus);
    let mut valid_ref_count = Vec::with_capacity(n_focus);

    for row in rows {
        mean.push(row.mean);
        max.push(row.max);
        p90.push(row.p90);
        p95.push(row.p95);
        median.push(row.median);
        std.push(row.std);
        valid_ref_count.push(row.valid_ref_count);
    }

    Ok(EmbeddingNoveltyResult {
        mean,
        max,
        p90,
        p95,
        median,
        std,
        valid_ref_count,
    })
}

/// Compute Shibayama et al. (2021) embedding novelty directly from a raw contiguous row-major
/// `f32` or `f64` embedding slice (`embeddings.len() == n_items * dim`).
pub fn embedding_novelty<T: EmbeddingFloat>(
    ref_offsets: &[u64],
    ref_ids: &[NodeId],
    embeddings: &[T],
    dim: usize,
    valid_mask: Option<&[bool]>,
    config: &EmbeddingNoveltyConfig,
) -> Result<EmbeddingNoveltyResult> {
    config.validate()?;
    let norm = NormalizedEmbeddings::from_slice(embeddings, dim, valid_mask)?;
    embedding_novelty_normalized(ref_offsets, ref_ids, &norm, config)
}

// ============================================================================
// 2. Semantic Reference Distance & Semantic Disruption
// ============================================================================

/// Configuration for [`semantic_disruption`] and [`semantic_disruption_normalized`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SemanticDisruptionConfig {
    /// Optional inclusive citation window `(lower, upper)` relative to the focal paper's year
    /// $y_p$: retains citing paper $c$ iff $l_c \le y_c - y_p \le u_c$.
    pub cite_window: Option<(i16, i16)>,
    /// Optional inclusive reference age window `(lower, upper)` relative to the focal paper's year
    /// $y_p$: retains reference $r$ iff $l_r \le y_p - y_r \le u_r$.
    pub ref_window: Option<(i16, i16)>,
}

impl SemanticDisruptionConfig {
    fn validate(&self) -> Result<()> {
        if let Some((lo, hi)) = self.cite_window {
            if lo > hi {
                return Err(ScisciError::InvalidInput(format!(
                    "cite_window lower ({lo}) > upper ({hi})"
                )));
            }
        }
        if let Some((lo, hi)) = self.ref_window {
            if lo > hi {
                return Err(ScisciError::InvalidInput(format!(
                    "ref_window lower ({lo}) > upper ({hi})"
                )));
            }
        }
        Ok(())
    }
}

/// Flat columnar output of [`semantic_reference_distance`] and
/// [`semantic_reference_distance_normalized`].
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticReferenceDistanceResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Cosine distance $d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_R(p)) \in [0, 2]$ between
    /// the focal paper and the spherical centroid of its valid references (`f64::NAN` if focal
    /// embedding invalid, no valid refs, or zero-norm centroid).
    pub ref_centroid_distance: Vec<f64>,
    /// Mean pairwise cosine distance $\frac{1}{|R_e(p)|}\sum_{r \in R_e(p)} (1 - \hat{\mathbf{e}}_p \cdot \hat{\mathbf{e}}_r) \in [0, 2]$
    /// (`f64::NAN` if focal invalid or no valid refs).
    pub mean_ref_distance: Vec<f64>,
    /// Number of distinct valid referenced embeddings $|R_e(p)|$.
    pub valid_ref_count: Vec<u32>,
}

/// Flat columnar output of [`semantic_disruption`] and [`semantic_disruption_normalized`].
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticDisruptionResult {
    /// Focal paper dense node IDs in the requested order.
    pub paper_ids: Vec<NodeId>,
    /// Cosine distance $d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_R(p)) \in [0, 2]$ from focal
    /// paper to the centroid of its references.
    pub ref_centroid_distance: Vec<f64>,
    /// Mean pairwise cosine distance $1 - \hat{\mathbf{e}}_p \cdot \boldsymbol{\mu}_R(p) \in [0, 2]$.
    pub mean_ref_distance: Vec<f64>,
    /// Cosine distance $d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_C(p)) \in [0, 2]$ from focal
    /// paper to the centroid of its citing papers.
    pub cite_centroid_distance: Vec<f64>,
    /// Centroid shift $d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p)) \in [0, 2]$ between
    /// citing papers and references.
    pub cite_ref_centroid_distance: Vec<f64>,
    /// Net semantic disruption
    /// $d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p)) - d_{\cos}(\boldsymbol{\mu}_C(p), \hat{\mathbf{e}}_p) \in [-2, 2]$.
    /// Positive values indicate citing papers are semantically closer to the focal paper than to
    /// its references.
    pub semantic_disruption: Vec<f64>,
    /// Mean pairwise cosine distance among citing papers ($O(|C_e(p)| d)$ semantic citation
    /// breadth, `f64::NAN` if `valid_cite_count < 2`).
    pub citing_semantic_dispersion: Vec<f64>,
    /// Number of valid references $|R_e(p)|$ used.
    pub valid_ref_count: Vec<u32>,
    /// Number of valid citing papers $|C_e(p)|$ used.
    pub valid_cite_count: Vec<u32>,
}

struct SemRefScratch {
    dedup_refs: Vec<NodeId>,
    sum_r: Vec<f64>,
}

impl SemRefScratch {
    fn new(dim: usize) -> Self {
        Self {
            dedup_refs: Vec::new(),
            sum_r: vec![0.0; dim],
        }
    }
}

/// Compute focal-to-reference semantic centroid distance and mean distance from pre-normalized
/// unit embeddings.
pub fn semantic_reference_distance_normalized<T: EmbeddingFloat>(
    focus_papers: &[NodeId],
    ref_offsets: &[u64],
    ref_ids: &[NodeId],
    embeddings: &NormalizedEmbeddings<T>,
) -> Result<SemanticReferenceDistanceResult> {
    let n_focus = validate_offsets(ref_offsets, ref_ids.len())?;
    if focus_papers.len() != n_focus {
        return Err(ScisciError::InvalidInput(format!(
            "focus_papers length ({}) does not match ref_offsets count ({n_focus})",
            focus_papers.len()
        )));
    }
    if n_focus == 0 {
        return Ok(SemanticReferenceDistanceResult {
            paper_ids: Vec::new(),
            ref_centroid_distance: Vec::new(),
            mean_ref_distance: Vec::new(),
            valid_ref_count: Vec::new(),
        });
    }

    let dim = embeddings.dim();
    let eval_one = |i: usize, scratch: &mut SemRefScratch| -> (f64, f64, u32) {
        let p = focus_papers[i];
        let s = ref_offsets[i] as usize;
        let e = ref_offsets[i + 1] as usize;
        scratch.dedup_refs.clear();
        for &r in &ref_ids[s..e] {
            if r != p && embeddings.is_valid(r as usize) {
                scratch.dedup_refs.push(r);
            }
        }
        scratch.dedup_refs.sort_unstable();
        scratch.dedup_refs.dedup();
        let m_r = scratch.dedup_refs.len();
        if m_r == 0 {
            return (f64::NAN, f64::NAN, 0);
        }
        let Some(e_p) = embeddings.row(p as usize) else {
            return (f64::NAN, f64::NAN, m_r as u32);
        };
        scratch.sum_r.fill(0.0);
        for &r in &scratch.dedup_refs {
            T::add_into_f64(
                &mut scratch.sum_r,
                embeddings.row_unchecked_valid(r as usize),
            );
        }
        let dot_pr = T::dot_with_f64_vec(e_p, &scratch.sum_r);
        let mean_dist = (1.0 - (dot_pr / (m_r as f64)).clamp(-1.0, 1.0)).clamp(0.0, 2.0);
        let norm_r = dot_f64_slice(&scratch.sum_r, &scratch.sum_r).sqrt();
        let centroid_dist = if norm_r > CENTROID_NORM_EPS {
            (1.0 - (dot_pr / norm_r).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
        } else {
            f64::NAN
        };
        (centroid_dist, mean_dist, m_r as u32)
    };

    let rows: Vec<(f64, f64, u32)> = if n_focus >= PAR_ITEM_THRESHOLD {
        (0..n_focus)
            .into_par_iter()
            .map_init(
                || SemRefScratch::new(dim),
                |scratch, i| eval_one(i, scratch),
            )
            .collect()
    } else {
        let mut scratch = SemRefScratch::new(dim);
        (0..n_focus).map(|i| eval_one(i, &mut scratch)).collect()
    };

    let mut ref_centroid_distance = Vec::with_capacity(n_focus);
    let mut mean_ref_distance = Vec::with_capacity(n_focus);
    let mut valid_ref_count = Vec::with_capacity(n_focus);
    for (c_dist, m_dist, cnt) in rows {
        ref_centroid_distance.push(c_dist);
        mean_ref_distance.push(m_dist);
        valid_ref_count.push(cnt);
    }

    Ok(SemanticReferenceDistanceResult {
        paper_ids: focus_papers.to_vec(),
        ref_centroid_distance,
        mean_ref_distance,
        valid_ref_count,
    })
}

/// Compute focal-to-reference semantic centroid distance directly from raw flat embeddings.
pub fn semantic_reference_distance<T: EmbeddingFloat>(
    focus_papers: &[NodeId],
    ref_offsets: &[u64],
    ref_ids: &[NodeId],
    embeddings: &[T],
    dim: usize,
    valid_mask: Option<&[bool]>,
) -> Result<SemanticReferenceDistanceResult> {
    let norm = NormalizedEmbeddings::from_slice(embeddings, dim, valid_mask)?;
    semantic_reference_distance_normalized(focus_papers, ref_offsets, ref_ids, &norm)
}

struct SemDisruptScratch {
    sum_r: Vec<f64>,
    sum_c: Vec<f64>,
}

impl SemDisruptScratch {
    fn new(dim: usize) -> Self {
        Self {
            sum_r: vec![0.0; dim],
            sum_c: vec![0.0; dim],
        }
    }
}

struct SemDisruptRow {
    ref_centroid_distance: f64,
    mean_ref_distance: f64,
    cite_centroid_distance: f64,
    cite_ref_centroid_distance: f64,
    semantic_disruption: f64,
    citing_semantic_dispersion: f64,
    valid_ref_count: u32,
    valid_cite_count: u32,
}

/// Compute semantic reference distance, reference-to-citation centroid shift, net semantic
/// disruption, and citing semantic dispersion from dual CSR/CSC citation graphs and
/// pre-normalized unit embeddings.
#[allow(clippy::too_many_arguments)]
pub fn semantic_disruption_normalized<T: EmbeddingFloat>(
    focus_papers: &[NodeId],
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    embeddings: &NormalizedEmbeddings<T>,
    pub_years: Option<&[i16]>,
    config: &SemanticDisruptionConfig,
) -> Result<SemanticDisruptionResult> {
    config.validate()?;
    let n_graph = out_refs.num_rows();
    if in_cites.num_rows() != n_graph {
        return Err(ScisciError::InvalidInput(format!(
            "out_refs num_rows ({n_graph}) does not match in_cites num_rows ({})",
            in_cites.num_rows()
        )));
    }
    let needs_year = config.cite_window.is_some() || config.ref_window.is_some();
    if needs_year {
        let Some(years) = pub_years else {
            return Err(ScisciError::InvalidInput(
                "pub_years is required when cite_window or ref_window is configured".to_string(),
            ));
        };
        if years.len() < n_graph {
            return Err(ScisciError::InvalidInput(format!(
                "pub_years length ({}) is smaller than graph node count ({n_graph})",
                years.len()
            )));
        }
    }
    for &p in focus_papers {
        if (p as usize) >= n_graph {
            return Err(ScisciError::InvalidInput(format!(
                "focus paper_id {p} out of range for graph num_rows={n_graph}"
            )));
        }
    }

    if focus_papers.is_empty() {
        return Ok(SemanticDisruptionResult {
            paper_ids: Vec::new(),
            ref_centroid_distance: Vec::new(),
            mean_ref_distance: Vec::new(),
            cite_centroid_distance: Vec::new(),
            cite_ref_centroid_distance: Vec::new(),
            semantic_disruption: Vec::new(),
            citing_semantic_dispersion: Vec::new(),
            valid_ref_count: Vec::new(),
            valid_cite_count: Vec::new(),
        });
    }

    let dim = embeddings.dim();
    let ref_bounds = config
        .ref_window
        .map(|(lo, hi)| (i32::from(lo), i32::from(hi)));
    let cite_bounds = config
        .cite_window
        .map(|(lo, hi)| (i32::from(lo), i32::from(hi)));

    let eval_one = |p: NodeId, scratch: &mut SemDisruptScratch| -> SemDisruptRow {
        let y_p: i32 = if needs_year {
            let years = pub_years.expect("validated pub_years presence");
            let yp = years[p as usize];
            if yp == MISSING_YEAR {
                return SemDisruptRow {
                    ref_centroid_distance: f64::NAN,
                    mean_ref_distance: f64::NAN,
                    cite_centroid_distance: f64::NAN,
                    cite_ref_centroid_distance: f64::NAN,
                    semantic_disruption: f64::NAN,
                    citing_semantic_dispersion: f64::NAN,
                    valid_ref_count: 0,
                    valid_cite_count: 0,
                };
            }
            i32::from(yp)
        } else {
            0
        };

        scratch.sum_r.fill(0.0);
        let mut m_r: usize = 0;
        for &r in out_refs.neighbors(p) {
            if r == p || !embeddings.is_valid(r as usize) {
                continue;
            }
            if let Some((lo, hi)) = ref_bounds {
                let years = pub_years.expect("validated pub_years presence");
                let yr = years[r as usize];
                if yr == MISSING_YEAR {
                    continue;
                }
                let age = y_p - i32::from(yr);
                if age < lo || age > hi {
                    continue;
                }
            }
            T::add_into_f64(
                &mut scratch.sum_r,
                embeddings.row_unchecked_valid(r as usize),
            );
            m_r += 1;
        }

        scratch.sum_c.fill(0.0);
        let mut m_c: usize = 0;
        for &c in in_cites.neighbors(p) {
            if c == p || !embeddings.is_valid(c as usize) {
                continue;
            }
            if let Some((lo, hi)) = cite_bounds {
                let years = pub_years.expect("validated pub_years presence");
                let yc = years[c as usize];
                if yc == MISSING_YEAR {
                    continue;
                }
                let lag = i32::from(yc) - y_p;
                if lag < lo || lag > hi {
                    continue;
                }
            }
            T::add_into_f64(
                &mut scratch.sum_c,
                embeddings.row_unchecked_valid(c as usize),
            );
            m_c += 1;
        }

        let norm_r_sq = if m_r > 0 {
            dot_f64_slice(&scratch.sum_r, &scratch.sum_r)
        } else {
            0.0
        };
        let norm_c_sq = if m_c > 0 {
            dot_f64_slice(&scratch.sum_c, &scratch.sum_c)
        } else {
            0.0
        };
        let norm_r = norm_r_sq.sqrt();
        let norm_c = norm_c_sq.sqrt();

        let e_p = embeddings.row(p as usize);

        let (ref_centroid_distance, mean_ref_distance) = if let (Some(vp), true) = (e_p, m_r > 0) {
            let dot_pr = T::dot_with_f64_vec(vp, &scratch.sum_r);
            let mean_d = (1.0 - (dot_pr / (m_r as f64)).clamp(-1.0, 1.0)).clamp(0.0, 2.0);
            let cent_d = if norm_r > CENTROID_NORM_EPS {
                (1.0 - (dot_pr / norm_r).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
            } else {
                f64::NAN
            };
            (cent_d, mean_d)
        } else {
            (f64::NAN, f64::NAN)
        };

        let cite_centroid_distance =
            if let (Some(vp), true) = (e_p, m_c > 0 && norm_c > CENTROID_NORM_EPS) {
                let dot_pc = T::dot_with_f64_vec(vp, &scratch.sum_c);
                (1.0 - (dot_pc / norm_c).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
            } else {
                f64::NAN
            };

        let cite_ref_centroid_distance =
            if m_r > 0 && m_c > 0 && norm_r > CENTROID_NORM_EPS && norm_c > CENTROID_NORM_EPS {
                let dot_cr = dot_f64_slice(&scratch.sum_c, &scratch.sum_r);
                (1.0 - (dot_cr / (norm_c * norm_r)).clamp(-1.0, 1.0)).clamp(0.0, 2.0)
            } else {
                f64::NAN
            };

        let semantic_disruption =
            if cite_ref_centroid_distance.is_finite() && cite_centroid_distance.is_finite() {
                cite_ref_centroid_distance - cite_centroid_distance
            } else {
                f64::NAN
            };

        let citing_semantic_dispersion = if m_c >= 2 {
            let mf = m_c as f64;
            (1.0 - (norm_c_sq - mf) / (mf * (mf - 1.0))).clamp(0.0, 2.0)
        } else {
            f64::NAN
        };

        SemDisruptRow {
            ref_centroid_distance,
            mean_ref_distance,
            cite_centroid_distance,
            cite_ref_centroid_distance,
            semantic_disruption,
            citing_semantic_dispersion,
            valid_ref_count: m_r as u32,
            valid_cite_count: m_c as u32,
        }
    };

    let rows: Vec<SemDisruptRow> = if focus_papers.len() >= PAR_ITEM_THRESHOLD {
        focus_papers
            .par_iter()
            .map_init(
                || SemDisruptScratch::new(dim),
                |scratch, &p| eval_one(p, scratch),
            )
            .collect()
    } else {
        let mut scratch = SemDisruptScratch::new(dim);
        focus_papers
            .iter()
            .map(|&p| eval_one(p, &mut scratch))
            .collect()
    };

    let n = rows.len();
    let mut ref_centroid_distance = Vec::with_capacity(n);
    let mut mean_ref_distance = Vec::with_capacity(n);
    let mut cite_centroid_distance = Vec::with_capacity(n);
    let mut cite_ref_centroid_distance = Vec::with_capacity(n);
    let mut semantic_disruption = Vec::with_capacity(n);
    let mut citing_semantic_dispersion = Vec::with_capacity(n);
    let mut valid_ref_count = Vec::with_capacity(n);
    let mut valid_cite_count = Vec::with_capacity(n);

    for row in rows {
        ref_centroid_distance.push(row.ref_centroid_distance);
        mean_ref_distance.push(row.mean_ref_distance);
        cite_centroid_distance.push(row.cite_centroid_distance);
        cite_ref_centroid_distance.push(row.cite_ref_centroid_distance);
        semantic_disruption.push(row.semantic_disruption);
        citing_semantic_dispersion.push(row.citing_semantic_dispersion);
        valid_ref_count.push(row.valid_ref_count);
        valid_cite_count.push(row.valid_cite_count);
    }

    Ok(SemanticDisruptionResult {
        paper_ids: focus_papers.to_vec(),
        ref_centroid_distance,
        mean_ref_distance,
        cite_centroid_distance,
        cite_ref_centroid_distance,
        semantic_disruption,
        citing_semantic_dispersion,
        valid_ref_count,
        valid_cite_count,
    })
}

/// Compute semantic disruption metrics directly from raw flat embeddings (`f32` or `f64`).
#[allow(clippy::too_many_arguments)]
pub fn semantic_disruption<T: EmbeddingFloat>(
    focus_papers: &[NodeId],
    out_refs: &CsrGraph,
    in_cites: &CsrGraph,
    embeddings: &[T],
    dim: usize,
    valid_mask: Option<&[bool]>,
    pub_years: Option<&[i16]>,
    config: &SemanticDisruptionConfig,
) -> Result<SemanticDisruptionResult> {
    config.validate()?;
    let norm = NormalizedEmbeddings::from_slice(embeddings, dim, valid_mask)?;
    semantic_disruption_normalized(focus_papers, out_refs, in_cites, &norm, pub_years, config)
}

// ============================================================================
// 3. Semantic Career Pivot (Incremental O(L * d) Running Centroid)
// ============================================================================

/// Configuration for [`semantic_career_pivot`] and [`semantic_career_pivot_normalized`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticPivotConfig {
    /// Optional cap on the number of most recent prior papers included in history $H_i$.
    /// `None` includes all eligible prior papers.
    pub previous_k: Option<usize>,
    /// Optional inclusive maximum year lag `y_i - year <= year_window` (must be `>= 0`).
    /// `None` places no temporal horizon limit.
    pub year_window: Option<i16>,
    /// When `true` (default), only strictly earlier years (`year < y_i`) enter $H_i$.
    /// When `false`, earlier same-year papers in `(year, paper_id)` order also enter $H_i$.
    pub strict_prior_year: bool,
}

impl Default for SemanticPivotConfig {
    fn default() -> Self {
        Self {
            previous_k: None,
            year_window: None,
            strict_prior_year: true,
        }
    }
}

impl SemanticPivotConfig {
    fn validate(&self) -> Result<()> {
        if let Some(w) = self.year_window {
            if w < 0 {
                return Err(ScisciError::InvalidInput(format!(
                    "semantic_career_pivot year_window must be >= 0, got {w}"
                )));
            }
        }
        Ok(())
    }
}

/// Per-paper semantic career pivot score for a single author.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemanticPivotEntry {
    /// Dense paper ID.
    pub paper_id: NodeId,
    /// Publication year of this paper.
    pub year: i16,
    /// Cosine distance $d_{\cos}(\hat{\mathbf{e}}_{p_i}, \mathbf{S}_i) \in [0, 2]$ between the
    /// focal paper and the author's prior embedding centroid (`None` if no valid prior papers,
    /// focal embedding invalid, or zero-norm prior centroid).
    pub pivot_distance: Option<f64>,
    /// Cosine similarity $\cos(\hat{\mathbf{e}}_{p_i}, \mathbf{S}_i) \in [-1, 1]$.
    pub cosine_similarity: Option<f64>,
    /// Number of valid-embedding prior papers contributing to $\mathbf{S}_i$.
    pub prior_valid_count: u32,
}

struct SemPivotScratch {
    sorted_papers: Vec<(i16, NodeId)>,
    running_sum: Vec<f64>,
}

impl SemPivotScratch {
    fn new(dim: usize) -> Self {
        Self {
            sorted_papers: Vec::new(),
            running_sum: vec![0.0; dim],
        }
    }
}

fn eval_author_semantic_pivot<T: EmbeddingFloat>(
    author_papers: &[NodeId],
    paper_years: &[i16],
    emb: &NormalizedEmbeddings<T>,
    config: &SemanticPivotConfig,
    scratch: &mut SemPivotScratch,
) -> Vec<SemanticPivotEntry> {
    scratch.sorted_papers.clear();
    scratch.sorted_papers.reserve(author_papers.len());
    for &pid in author_papers {
        let pu = pid as usize;
        if pu < paper_years.len() {
            let yr = paper_years[pu];
            if yr != MISSING_YEAR {
                scratch.sorted_papers.push((yr, pid));
            }
        }
    }
    scratch.sorted_papers.sort_unstable();
    scratch.sorted_papers.dedup();

    let n = scratch.sorted_papers.len();
    if n == 0 {
        return Vec::new();
    }

    scratch.running_sum.fill(0.0);
    let mut valid_in_window: usize = 0;
    let mut pops_since_resum: usize = 0;
    let mut left: usize = 0;
    let mut right: usize = 0;
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let (y_i, pid_i) = scratch.sorted_papers[i];

        let target_right = if config.strict_prior_year {
            let mut r = right;
            while r < i && scratch.sorted_papers[r].0 < y_i {
                r += 1;
            }
            r
        } else {
            i
        };

        while right < target_right {
            let p_enter = scratch.sorted_papers[right].1 as usize;
            if let Some(vec_enter) = emb.row(p_enter) {
                T::add_into_f64(&mut scratch.running_sum, vec_enter);
                valid_in_window += 1;
            }
            right += 1;
        }

        while left < right {
            let exceed_k = config.previous_k.is_some_and(|k| (right - left) > k);
            let exceed_year = config.year_window.is_some_and(|w| {
                i32::from(y_i) - i32::from(scratch.sorted_papers[left].0) > i32::from(w)
            });
            if exceed_k || exceed_year {
                let p_exit = scratch.sorted_papers[left].1 as usize;
                if let Some(vec_exit) = emb.row(p_exit) {
                    T::sub_from_f64(&mut scratch.running_sum, vec_exit);
                    valid_in_window -= 1;
                    pops_since_resum += 1;
                }
                left += 1;
            } else {
                break;
            }
        }

        // Prevent floating-point cancellation drift over long sliding windows.
        if valid_in_window == 0 {
            if pops_since_resum > 0 {
                scratch.running_sum.fill(0.0);
                pops_since_resum = 0;
            }
        } else if pops_since_resum >= RESUM_INTERVAL {
            scratch.running_sum.fill(0.0);
            for &(_, p_win) in &scratch.sorted_papers[left..right] {
                if let Some(v) = emb.row(p_win as usize) {
                    T::add_into_f64(&mut scratch.running_sum, v);
                }
            }
            pops_since_resum = 0;
        }

        let (pivot_distance, cosine_similarity) = if valid_in_window > 0 {
            if let Some(v_cur) = emb.row(pid_i as usize) {
                let sum_norm = dot_f64_slice(&scratch.running_sum, &scratch.running_sum).sqrt();
                if sum_norm > CENTROID_NORM_EPS {
                    let cos = (T::dot_with_f64_vec(v_cur, &scratch.running_sum) / sum_norm)
                        .clamp(-1.0, 1.0);
                    let dist = (1.0 - cos).clamp(0.0, 2.0);
                    (Some(dist), Some(cos))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        out.push(SemanticPivotEntry {
            paper_id: pid_i,
            year: y_i,
            pivot_distance,
            cosine_similarity,
            prior_valid_count: valid_in_window as u32,
        });
    }

    out
}

/// Compute per-author semantic career pivot trajectories in $O(L \cdot d)$ per author using
/// pre-normalized unit embeddings, parallelized across authors via Rayon.
///
/// Returns one `Vec<SemanticPivotEntry>` per author in chronological `(year, paper_id)` order
/// (papers with `paper_years[p] == MISSING_YEAR` are excluded).
pub fn semantic_career_pivot_normalized<T: EmbeddingFloat>(
    author_paper_offsets: &[u64],
    author_papers: &[NodeId],
    paper_years: &[i16],
    embeddings: &NormalizedEmbeddings<T>,
    config: &SemanticPivotConfig,
) -> Result<Vec<Vec<SemanticPivotEntry>>> {
    config.validate()?;
    let n_authors = validate_offsets(author_paper_offsets, author_papers.len())?;
    if n_authors == 0 {
        return Ok(Vec::new());
    }

    let dim = embeddings.dim();
    let results = if n_authors >= PAR_ITEM_THRESHOLD {
        (0..n_authors)
            .into_par_iter()
            .map_init(
                || SemPivotScratch::new(dim),
                |scratch, a| {
                    let s = author_paper_offsets[a] as usize;
                    let e = author_paper_offsets[a + 1] as usize;
                    eval_author_semantic_pivot(
                        &author_papers[s..e],
                        paper_years,
                        embeddings,
                        config,
                        scratch,
                    )
                },
            )
            .collect()
    } else {
        let mut scratch = SemPivotScratch::new(dim);
        (0..n_authors)
            .map(|a| {
                let s = author_paper_offsets[a] as usize;
                let e = author_paper_offsets[a + 1] as usize;
                eval_author_semantic_pivot(
                    &author_papers[s..e],
                    paper_years,
                    embeddings,
                    config,
                    &mut scratch,
                )
            })
            .collect()
    };

    Ok(results)
}

/// Compute per-author semantic career pivot trajectories directly from raw flat `f32` or `f64`
/// embeddings.
#[allow(clippy::too_many_arguments)]
pub fn semantic_career_pivot<T: EmbeddingFloat>(
    author_paper_offsets: &[u64],
    author_papers: &[NodeId],
    paper_years: &[i16],
    embeddings: &[T],
    dim: usize,
    valid_mask: Option<&[bool]>,
    config: &SemanticPivotConfig,
) -> Result<Vec<Vec<SemanticPivotEntry>>> {
    config.validate()?;
    let norm = NormalizedEmbeddings::from_slice(embeddings, dim, valid_mask)?;
    semantic_career_pivot_normalized(
        author_paper_offsets,
        author_papers,
        paper_years,
        &norm,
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
    fn test_embedding_novelty_orthogonal_identical_and_mean_only_parity() {
        // 5 embeddings in R^4:
        // e0 = [2, 0, 0, 0]   -> unit [1, 0, 0, 0]
        // e1 = [0, 3, 0, 0]   -> unit [0, 1, 0, 0]
        // e2 = [0, 0, 4, 0]   -> unit [0, 0, 1, 0]
        // e3 = [5, 0, 0, 0]   -> unit [1, 0, 0, 0] (identical direction to e0)
        // e4 = [0, 0, 0, 0]   -> zero-norm (invalid!)
        // e5 = [-1, 0, 0, 0]  -> unit [-1, 0, 0, 0] (opposite to e0 -> dist = 2.0)
        let embs_f64: Vec<f64> = vec![
            2.0, 0.0, 0.0, 0.0, // 0
            0.0, 3.0, 0.0, 0.0, // 1
            0.0, 0.0, 4.0, 0.0, // 2
            5.0, 0.0, 0.0, 0.0, // 3
            0.0, 0.0, 0.0, 0.0, // 4 (invalid)
            -1.0, 0.0, 0.0, 0.0, // 5
        ];
        let embs_f32: Vec<f32> = embs_f64.iter().map(|&x| x as f32).collect();

        // Focal papers:
        // p0: refs [0, 1, 2]       -> 3 mutually orthogonal pairs, all d = 1.0 -> mean=1, max=1, p90=1, p95=1, std=0
        // p1: refs [0, 3]          -> 1 identical pair d = 0.0 -> mean=0, max=0, std=NaN (ddof=1)
        // p2: refs [0, 1, 5, 4, 0] -> dedup & drop invalid 4 -> {0, 1, 5}:
        //                             d(0,1)=1.0, d(0,5)=2.0, d(1,5)=1.0 -> sorted [1.0, 1.0, 2.0]
        //                             mean=4/3, max=2.0, median=1.0, p90=1.8, p95=1.9
        // p3: refs [0, 4]          -> only 1 valid ref -> all NaN, valid_ref_count = 1
        let offsets = [0_u64, 3, 5, 10, 12];
        let refs = [0_u32, 1, 2, 0, 3, 0, 1, 5, 4, 0, 0, 4];

        let cfg = EmbeddingNoveltyConfig::default();
        let res64 = embedding_novelty(&offsets, &refs, &embs_f64, 4, None, &cfg).unwrap();
        let res32 = embedding_novelty(&offsets, &refs, &embs_f32, 4, None, &cfg).unwrap();

        for res in [&res64, &res32] {
            // p0: orthogonal unit vectors
            assert_eq!(res.valid_ref_count[0], 3);
            assert!(approx_eq(res.mean[0], 1.0, 1e-6));
            assert!(approx_eq(res.max[0], 1.0, 1e-6));
            assert!(approx_eq(res.p90[0], 1.0, 1e-6));
            assert!(approx_eq(res.p95[0], 1.0, 1e-6));
            assert!(approx_eq(res.median[0], 1.0, 1e-6));
            assert!(approx_eq(res.std[0], 0.0, 1e-6));

            // p1: identical vectors (m=2 -> 1 pair -> std is NaN under ddof=1)
            assert_eq!(res.valid_ref_count[1], 2);
            assert!(approx_eq(res.mean[1], 0.0, 1e-6));
            assert!(approx_eq(res.max[1], 0.0, 1e-6));
            assert!(res.std[1].is_nan());

            // p2: [1.0, 1.0, 2.0]
            assert_eq!(res.valid_ref_count[2], 3);
            assert!(approx_eq(res.mean[2], 4.0 / 3.0, 1e-6));
            assert!(approx_eq(res.max[2], 2.0, 1e-6));
            assert!(approx_eq(res.median[2], 1.0, 1e-6));
            assert!(approx_eq(res.p90[2], 1.8, 1e-6));
            assert!(approx_eq(res.p95[2], 1.9, 1e-6));
            let exp_std = ((2.0 * (1.0 - 4.0 / 3.0_f64).powi(2) + (2.0 - 4.0 / 3.0_f64).powi(2))
                / 2.0)
                .sqrt();
            assert!(approx_eq(res.std[2], exp_std, 1e-6));

            // p3: only 1 valid ref
            assert_eq!(res.valid_ref_count[3], 1);
            assert!(res.mean[3].is_nan());
            assert!(res.max[3].is_nan());
        }

        // Verify O(md) mean_only shortcut matches full pairwise mean to machine precision!
        let cfg_mean = EmbeddingNoveltyConfig {
            mean_only: true,
            ..Default::default()
        };
        let res_mean = embedding_novelty(&offsets, &refs, &embs_f64, 4, None, &cfg_mean).unwrap();
        assert!(approx_eq(res_mean.mean[0], res64.mean[0], 1e-12));
        assert!(approx_eq(res_mean.mean[1], res64.mean[1], 1e-12));
        assert!(approx_eq(res_mean.mean[2], res64.mean[2], 1e-12));
        assert!(res_mean.max[0].is_nan());
        assert!(res_mean.p95[2].is_nan());

        // Verify deterministic max_refs subsampling cap
        let cfg_cap = EmbeddingNoveltyConfig {
            max_refs: Some(2),
            seed: 7,
            ..Default::default()
        };
        let cap1 = embedding_novelty(&offsets, &refs, &embs_f64, 4, None, &cfg_cap).unwrap();
        let cap2 = embedding_novelty(&offsets, &refs, &embs_f64, 4, None, &cfg_cap).unwrap();
        assert_eq!(cap1.mean[0], cap2.mean[0]);
        assert!(approx_eq(cap1.mean[0], 1.0, 1e-12)); // any 2 orthogonal refs still have dist 1.0
        assert_eq!(cap1.valid_ref_count[0], 3); // true valid ref count preserved
    }

    #[test]
    fn test_semantic_disruption_and_reference_distance_analytical() {
        // 5 papers in R^3:
        // p0 (2015): [1, 0, 0] (reference)
        // p1 (2016): [0, 1, 0] (reference)
        // p2 (2020): [0, 0, 1] (focal paper, orthogonal to both refs -> dist to ref centroid = 1.0!)
        // p3 (2021): [0, 0, 1] (citing p2, identical to p2)
        // p4 (2022): [0, 0, 1] (citing p2, identical to p2)
        // Citation edges: p2 -> p0, p2 -> p1, p3 -> p2, p4 -> p2.
        let embs: Vec<f64> = vec![
            1.0, 0.0, 0.0, // p0
            0.0, 1.0, 0.0, // p1
            0.0, 0.0, 1.0, // p2
            0.0, 0.0, 1.0, // p3
            0.0, 0.0, 1.0, // p4
        ];
        let years = [2015_i16, 2016, 2020, 2021, 2022];
        let edges = [(2_u32, 0_u32), (2, 1), (3, 2), (4, 2)];
        let out_refs = CsrGraph::from_edge_pairs(5, &edges, true).unwrap();
        let in_cites = out_refs.transpose();

        let res = semantic_disruption(
            &[2, 0],
            &out_refs,
            &in_cites,
            &embs,
            3,
            None,
            Some(&years),
            &SemanticDisruptionConfig::default(),
        )
        .unwrap();

        // For p2:
        // mu_R = [0.5, 0.5, 0] (unit [1/sqrt(2), 1/sqrt(2), 0])
        // mu_C = [0, 0, 1]
        // d(p2, mu_R) = 1.0, mean_ref_distance = 1.0
        // d(p2, mu_C) = 0.0
        // d(mu_C, mu_R) = 1.0
        // semantic_disruption = 1.0 - 0.0 = +1.0 (strongly disruptive: citers align with p2, not R(p2)!)
        // citing_semantic_dispersion = 0.0 (p3 and p4 are identical)
        assert_eq!(res.valid_ref_count[0], 2);
        assert_eq!(res.valid_cite_count[0], 2);
        assert!(approx_eq(res.ref_centroid_distance[0], 1.0, 1e-12));
        assert!(approx_eq(res.mean_ref_distance[0], 1.0, 1e-12));
        assert!(approx_eq(res.cite_centroid_distance[0], 0.0, 1e-12));
        assert!(approx_eq(res.cite_ref_centroid_distance[0], 1.0, 1e-12));
        assert!(approx_eq(res.semantic_disruption[0], 1.0, 1e-12));
        assert!(approx_eq(res.citing_semantic_dispersion[0], 0.0, 1e-12));

        // p0 has no references -> ref metrics NaN, citing_semantic_dispersion NaN (only 1 citer)
        assert_eq!(res.valid_ref_count[1], 0);
        assert_eq!(res.valid_cite_count[1], 1);
        assert!(res.ref_centroid_distance[1].is_nan());
        assert!(res.semantic_disruption[1].is_nan());
        assert!(res.citing_semantic_dispersion[1].is_nan());

        // Standalone semantic_reference_distance matches ref_centroid_distance & mean_ref_distance
        let ref_res = semantic_reference_distance(&[2], &[0, 2], &[0, 1], &embs, 3, None).unwrap();
        assert!(approx_eq(ref_res.ref_centroid_distance[0], 1.0, 1e-12));
        assert!(approx_eq(ref_res.mean_ref_distance[0], 1.0, 1e-12));

        // Verify cite_window filtering (cite_window = (0, 1) retains p3 (lag 1) and excludes p4 (lag 2))
        let res_win = semantic_disruption(
            &[2],
            &out_refs,
            &in_cites,
            &embs,
            3,
            None,
            Some(&years),
            &SemanticDisruptionConfig {
                cite_window: Some((0, 1)),
                ref_window: Some((0, 4)), // keeps p1 (age 4), excludes p0 (age 5)
            },
        )
        .unwrap();
        assert_eq!(res_win.valid_ref_count[0], 1);
        assert_eq!(res_win.valid_cite_count[0], 1);
        assert!(res_win.citing_semantic_dispersion[0].is_nan());
    }

    #[test]
    fn test_semantic_career_pivot_matches_naive_and_resum_stability() {
        // Long career (> 80 papers) to exercise periodic RESUM_INTERVAL=64 re-summation
        // alongside randomized embeddings, zero-norm rows, previous_k, year_window, and strict_prior_year.
        let n_papers = 90usize;
        let dim = 7usize; // non-multiple of 4 to test remainder loops!
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        let mut embs = vec![0.0_f64; n_papers * dim];
        let mut years = Vec::with_capacity(n_papers);
        for p in 0..n_papers {
            years.push(2000 + (p / 3) as i16);
            if p % 17 == 0 {
                // Deliberate zero-norm invalid embedding
                continue;
            }
            for d in 0..dim {
                let u = ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                embs[p * dim + d] = u * 2.0 - 1.0;
            }
        }

        let norm = NormalizedEmbeddings::from_slice(&embs, dim, None).unwrap();
        let author_offsets = [0_u64, n_papers as u64];
        let author_papers: Vec<u32> = (0..n_papers as u32).rev().collect(); // intentionally unsorted

        let configs = [
            SemanticPivotConfig {
                previous_k: None,
                year_window: None,
                strict_prior_year: true,
            },
            SemanticPivotConfig {
                previous_k: Some(5),
                year_window: None,
                strict_prior_year: false,
            },
            SemanticPivotConfig {
                previous_k: Some(8),
                year_window: Some(4),
                strict_prior_year: true,
            },
            SemanticPivotConfig {
                previous_k: Some(0),
                year_window: None,
                strict_prior_year: true,
            },
        ];

        for cfg in &configs {
            let fast = semantic_career_pivot_normalized(
                &author_offsets,
                &author_papers,
                &years,
                &norm,
                cfg,
            )
            .unwrap();
            let got_author = &fast[0];
            assert_eq!(got_author.len(), n_papers);

            let mut sorted: Vec<(i16, u32)> = (0..n_papers as u32)
                .map(|p| (years[p as usize], p))
                .collect();
            sorted.sort_unstable();

            for (i, &(y_i, pid_i)) in sorted.iter().enumerate() {
                let mut hist: Vec<usize> = (0..i)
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
                    if hist.len() > k {
                        let drop_n = hist.len() - k;
                        hist.drain(0..drop_n);
                    }
                }

                let mut sum = vec![0.0_f64; dim];
                let mut valid_cnt = 0u32;
                for &j in &hist {
                    let pj = sorted[j].1 as usize;
                    if let Some(v) = norm.row(pj) {
                        for d in 0..dim {
                            sum[d] += v[d];
                        }
                        valid_cnt += 1;
                    }
                }
                let expected = if valid_cnt == 0 {
                    None
                } else if let Some(cur) = norm.row(pid_i as usize) {
                    let sn = dot_f64_slice(&sum, &sum).sqrt();
                    if sn > CENTROID_NORM_EPS {
                        let cos = (dot_f64_slice(cur, &sum) / sn).clamp(-1.0, 1.0);
                        Some((1.0 - cos).clamp(0.0, 2.0))
                    } else {
                        None
                    }
                } else {
                    None
                };

                assert_eq!(got_author[i].prior_valid_count, valid_cnt);
                match (got_author[i].pivot_distance, expected) {
                    (None, None) => {}
                    (Some(g), Some(e)) => assert!(
                        approx_eq(g, e, 1e-12),
                        "mismatch i={i} cfg={cfg:?}: got={g} exp={e}"
                    ),
                    (g, e) => panic!("option mismatch i={i}: got={g:?} exp={e:?}"),
                }
            }
        }
    }

    #[test]
    fn test_embedding_valid_mask_cancellation_and_parallel_paths() {
        let cancel_embs: Vec<f64> = vec![
            1.0,
            0.0, // p0
            -1.0,
            0.0, // p1 (exact opposite of p0 -> centroid = [0, 0]!)
            0.0,
            1.0, // p2 (focal paper)
            f64::NAN,
            1.0, // p3 (non-finite -> invalid)
            1.0,
            0.0, // p4 (masked out by valid_mask -> invalid)
        ];
        let mask = [true, true, true, true, false];
        let norm_cancel = NormalizedEmbeddings::from_slice(&cancel_embs, 2, Some(&mask)).unwrap();
        assert_eq!(norm_cancel.valid_count(), 3);
        assert!(norm_cancel.is_valid(0));
        assert!(norm_cancel.is_valid(1));
        assert!(norm_cancel.is_valid(2));
        assert!(!norm_cancel.is_valid(3));
        assert!(!norm_cancel.is_valid(4));

        // p2 references p0 and p1 -> sum_r = [0, 0], so ref_centroid_distance = NaN,
        // while mean_ref_distance = (1.0 + 1.0) / 2 = 1.0!
        let ref_cancel =
            semantic_reference_distance_normalized(&[2], &[0, 4], &[0, 1, 3, 4], &norm_cancel)
                .unwrap();
        assert_eq!(ref_cancel.valid_ref_count[0], 2);
        assert!(ref_cancel.ref_centroid_distance[0].is_nan());
        assert!(approx_eq(ref_cancel.mean_ref_distance[0], 1.0, 1e-12));

        // Career pivot with p0 (2018), p1 (2019), p2 (2020) -> prior centroid for p2 is [0, 0] -> None
        let piv_cancel = semantic_career_pivot_normalized(
            &[0, 3],
            &[0, 1, 2],
            &[2018, 2019, 2020],
            &norm_cancel,
            &SemanticPivotConfig::default(),
        )
        .unwrap();
        assert_eq!(piv_cancel[0][2].prior_valid_count, 2);
        assert_eq!(piv_cancel[0][2].pivot_distance, None);

        // Exercise parallel normalization + novelty + pivot paths (>= 64 items)
        let n_par = 72usize;
        let par_embs: Vec<f32> = (0..n_par)
            .flat_map(|i| {
                let angle = (i as f32) * 0.1;
                [angle.cos(), angle.sin(), 0.0, 0.0]
            })
            .collect();
        let par_offsets: Vec<u64> = (0..=n_par).map(|i| (i * 2) as u64).collect();
        let par_refs: Vec<u32> = (0..n_par)
            .flat_map(|i| [(i % n_par) as u32, ((i + 1) % n_par) as u32])
            .collect();
        let par_nov = embedding_novelty(
            &par_offsets,
            &par_refs,
            &par_embs,
            4,
            None,
            &EmbeddingNoveltyConfig::default(),
        )
        .unwrap();
        assert_eq!(par_nov.mean.len(), n_par);
        for i in 0..n_par {
            assert_eq!(par_nov.valid_ref_count[i], 2);
            assert!(par_nov.mean[i].is_finite());
        }
    }
}
