//! Flat, cache-friendly CSR/CSC graph structures (`CsrGraph`, `WeightedCsr`, `BipartiteGraph`).
//!
//! All structures store dense `u32` ([`NodeId`]) vertices with `u64` row offsets (supporting
//! graphs with more than 4 billion edges) and contiguous sorted, deduplicated adjacency arrays.

use rayon::prelude::*;

use crate::{NodeId, Result, ScisciError};

/// Minimum number of edges before parallel row sorting/deduplication is engaged.
const PAR_SORT_EDGE_THRESHOLD: usize = 65_536;

/// Minimum ratio `long.len() / short.len()` to prefer galloping search over linear merge.
const GALLOP_RATIO_THRESHOLD: usize = 16;

/// Computes the number of common elements in two strictly ascending `NodeId` slices.
///
/// Automatically selects between a tight two-pointer merge scan (when slice sizes are comparable)
/// and exponential galloping search (when one slice is much larger than the other, common in
/// heavy-tailed citation networks).
#[inline]
pub fn intersect_count(a: &[NodeId], b: &[NodeId]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };

    // Fast bounding-box rejection.
    if short[short.len() - 1] < long[0] || long[long.len() - 1] < short[0] {
        return 0;
    }

    if long.len() >= short.len().saturating_mul(GALLOP_RATIO_THRESHOLD) {
        intersect_count_gallop(short, long)
    } else {
        intersect_count_merge(short, long)
    }
}

/// Returns `true` if two strictly ascending `NodeId` slices share at least one element.
///
/// Short-circuits immediately on the first common element.
#[inline]
pub fn has_intersection(a: &[NodeId], b: &[NodeId]) -> bool {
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
        for &target in short {
            pos = gallop_lower_bound(long, pos, target);
            if pos >= long_len {
                return false;
            }
            if long[pos] == target {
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

#[inline]
fn intersect_count_merge(a: &[NodeId], b: &[NodeId]) -> usize {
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
fn intersect_count_gallop(short: &[NodeId], long: &[NodeId]) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    let long_len = long.len();
    for &target in short {
        pos = gallop_lower_bound(long, pos, target);
        if pos >= long_len {
            break;
        }
        if long[pos] == target {
            count += 1;
            pos += 1;
        }
    }
    count
}

/// Exponential (galloping) search finding the first index `>= start` where `slice[idx] >= target`.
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
    // Binary search in `(lo, hi]` where `slice[lo] < target`.
    let rel = slice[lo + 1..hi].partition_point(|&v| v < target);
    lo + 1 + rel
}

/// Internal read-only adjacency view shared across graph algorithms.
pub(crate) trait AdjacencyView {
    fn num_nodes(&self) -> usize;
    fn neighbors(&self, u: NodeId) -> &[NodeId];
}

/// Validates that a graph dimension fits in dense `NodeId` (`u32`) space.
#[inline]
fn validate_dim(dim: usize, label: &str) -> Result<()> {
    if dim > u32::MAX as usize {
        return Err(ScisciError::InvalidInput(format!(
            "{label} ({dim}) exceeds maximum supported NodeId capacity ({})",
            u32::MAX
        )));
    }
    Ok(())
}

/// Computes balanced row-range chunks targeting `target_chunks` chunks based on edge counts.
fn build_row_chunks(offsets: &[u64], target_chunks: usize) -> Vec<(usize, usize)> {
    let num_rows = offsets.len().saturating_sub(1);
    if num_rows == 0 {
        return Vec::new();
    }
    let total_edges = offsets[num_rows];
    let target_chunks = target_chunks.clamp(1, num_rows);
    let edges_per_chunk = (total_edges / target_chunks as u64).max(1);

    let mut chunks = Vec::with_capacity(target_chunks + 1);
    let mut start = 0usize;
    while start < num_rows {
        let start_edge = offsets[start];
        let mut end = start + 1;
        while end < num_rows && (offsets[end] - start_edge) < edges_per_chunk {
            end += 1;
        }
        chunks.push((start, end));
        start = end;
    }
    chunks
}

/// Unweighted Compressed Sparse Row (CSR) graph.
///
/// Stores `num_rows` adjacency lists in flat contiguous arrays:
/// - `offsets`: length `num_rows + 1`, monotonically non-decreasing `u64` offsets.
/// - `targets`: length `num_edges`, sorted and deduplicated `u32` column indices per row.
///
/// Supports both square graphs (citation, undirected networks) and rectangular bipartite
/// incidence matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrGraph {
    num_rows: usize,
    num_cols: usize,
    offsets: Vec<u64>,
    targets: Vec<NodeId>,
}

impl AdjacencyView for CsrGraph {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.num_rows
    }

    #[inline]
    fn neighbors(&self, u: NodeId) -> &[NodeId] {
        self.neighbors(u)
    }
}

impl CsrGraph {
    /// Creates an empty CSR graph with the given dimensions and zero edges.
    pub fn empty(num_rows: usize, num_cols: usize) -> Self {
        Self {
            num_rows,
            num_cols,
            offsets: vec![0u64; num_rows + 1],
            targets: Vec::new(),
        }
    }

    /// Constructs a validated `CsrGraph` from raw `offsets` and `targets` buffers.
    ///
    /// Verifies offset length, monotonicity, target bounds, and strict per-row ordering.
    pub fn from_raw_parts(
        num_rows: usize,
        num_cols: usize,
        offsets: Vec<u64>,
        targets: Vec<NodeId>,
    ) -> Result<Self> {
        validate_dim(num_rows, "num_rows")?;
        validate_dim(num_cols, "num_cols")?;

        if offsets.len() != num_rows + 1 {
            return Err(ScisciError::InvalidInput(format!(
                "offsets length ({}) must equal num_rows + 1 ({})",
                offsets.len(),
                num_rows + 1
            )));
        }
        if offsets[0] != 0 {
            return Err(ScisciError::InvalidInput(format!(
                "offsets[0] must be 0, got {}",
                offsets[0]
            )));
        }
        if offsets[num_rows] as usize != targets.len() {
            return Err(ScisciError::InvalidInput(format!(
                "offsets[num_rows] ({}) must equal targets.len() ({})",
                offsets[num_rows],
                targets.len()
            )));
        }

        for row in 0..num_rows {
            let start = offsets[row];
            let end = offsets[row + 1];
            if start > end {
                return Err(ScisciError::InvalidInput(format!(
                    "offsets not monotonic at row {row}: {start} > {end}"
                )));
            }
            let slice = &targets[start as usize..end as usize];
            let mut prev: Option<NodeId> = None;
            for &t in slice {
                if (t as usize) >= num_cols {
                    return Err(ScisciError::InvalidInput(format!(
                        "target node {t} out of bounds for num_cols {num_cols} in row {row}"
                    )));
                }
                if let Some(p) = prev {
                    if t <= p {
                        return Err(ScisciError::InvalidInput(format!(
                            "targets in row {row} must be strictly increasing (found {p} then {t})"
                        )));
                    }
                }
                prev = Some(t);
            }
        }

        Ok(Self {
            num_rows,
            num_cols,
            offsets,
            targets,
        })
    }

    /// Constructs a square `CsrGraph` from parallel source and target slices using an
    /// $O(V + E)$ counting-sort pass followed by in-place per-row sort and deduplication.
    pub fn from_edges(
        num_nodes: usize,
        sources: &[NodeId],
        targets: &[NodeId],
        drop_self_loops: bool,
    ) -> Result<Self> {
        Self::from_rectangular_edges(num_nodes, num_nodes, sources, targets, drop_self_loops)
    }

    /// Constructs a square `CsrGraph` from `(source, target)` edge pairs.
    pub fn from_edge_pairs(
        num_nodes: usize,
        edges: &[(NodeId, NodeId)],
        drop_self_loops: bool,
    ) -> Result<Self> {
        validate_dim(num_nodes, "num_nodes")?;
        if num_nodes == 0 {
            if !edges.is_empty() {
                return Err(ScisciError::InvalidInput(
                    "non-empty edge list with num_nodes == 0".to_string(),
                ));
            }
            return Ok(Self::empty(0, 0));
        }

        let mut offsets = vec![0u64; num_nodes + 1];
        for &(u, v) in edges {
            if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
                return Err(ScisciError::InvalidInput(format!(
                    "edge ({u}, {v}) out of bounds for num_nodes {num_nodes}"
                )));
            }
            if drop_self_loops && u == v {
                continue;
            }
            offsets[u as usize + 1] += 1;
        }

        for i in 1..=num_nodes {
            offsets[i] += offsets[i - 1];
        }

        let total = offsets[num_nodes] as usize;
        let mut flat_targets = vec![0u32; total];
        let mut write_pos = offsets[..num_nodes].to_vec();

        for &(u, v) in edges {
            if drop_self_loops && u == v {
                continue;
            }
            let pos = write_pos[u as usize] as usize;
            flat_targets[pos] = v;
            write_pos[u as usize] += 1;
        }

        sort_and_dedup_csr_rows(&mut offsets, &mut flat_targets);

        Ok(Self {
            num_rows: num_nodes,
            num_cols: num_nodes,
            offsets,
            targets: flat_targets,
        })
    }

    /// Constructs a rectangular `CsrGraph` from parallel row and column index slices.
    pub fn from_rectangular_edges(
        num_rows: usize,
        num_cols: usize,
        rows: &[NodeId],
        cols: &[NodeId],
        drop_self_loops: bool,
    ) -> Result<Self> {
        validate_dim(num_rows, "num_rows")?;
        validate_dim(num_cols, "num_cols")?;

        if rows.len() != cols.len() {
            return Err(ScisciError::InvalidInput(format!(
                "rows length ({}) does not match cols length ({})",
                rows.len(),
                cols.len()
            )));
        }
        if num_rows == 0 || num_cols == 0 {
            if !rows.is_empty() {
                return Err(ScisciError::InvalidInput(format!(
                    "non-empty edges ({}) for zero-dimension graph ({num_rows}x{num_cols})",
                    rows.len()
                )));
            }
            return Ok(Self::empty(num_rows, num_cols));
        }

        let mut offsets = vec![0u64; num_rows + 1];
        for (&r, &c) in rows.iter().zip(cols.iter()) {
            if (r as usize) >= num_rows || (c as usize) >= num_cols {
                return Err(ScisciError::InvalidInput(format!(
                    "edge ({r}, {c}) out of bounds for shape ({num_rows}, {num_cols})"
                )));
            }
            if drop_self_loops && r == c {
                continue;
            }
            offsets[r as usize + 1] += 1;
        }

        for i in 1..=num_rows {
            offsets[i] += offsets[i - 1];
        }

        let total = offsets[num_rows] as usize;
        let mut flat_targets = vec![0u32; total];
        let mut write_pos = offsets[..num_rows].to_vec();

        for (&r, &c) in rows.iter().zip(cols.iter()) {
            if drop_self_loops && r == c {
                continue;
            }
            let pos = write_pos[r as usize] as usize;
            flat_targets[pos] = c;
            write_pos[r as usize] += 1;
        }

        sort_and_dedup_csr_rows(&mut offsets, &mut flat_targets);

        Ok(Self {
            num_rows,
            num_cols,
            offsets,
            targets: flat_targets,
        })
    }

    /// Number of rows in the CSR matrix.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of columns in the CSR matrix.
    #[inline]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Convenience alias for `num_rows()` on square graphs.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_rows
    }

    /// Total number of stored directed edges (nonzeros).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` if the graph has zero rows and zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_rows == 0 && self.num_cols == 0
    }

    /// Returns the flat row-offset array of length `num_rows + 1`.
    #[inline]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Returns the flat target array of length `num_edges`.
    #[inline]
    pub fn targets(&self) -> &[NodeId] {
        &self.targets
    }

    /// Consumes the graph and returns `(num_rows, num_cols, offsets, targets)`.
    pub fn into_raw_parts(self) -> (usize, usize, Vec<u64>, Vec<NodeId>) {
        (self.num_rows, self.num_cols, self.offsets, self.targets)
    }

    /// Returns the sorted, deduplicated slice of neighbors for row `u`.
    #[inline]
    pub fn neighbors(&self, u: NodeId) -> &[NodeId] {
        let idx = u as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.targets[start..end]
    }

    /// Returns the out-degree (row length) of row `u`.
    #[inline]
    pub fn degree(&self, u: NodeId) -> usize {
        let idx = u as usize;
        (self.offsets[idx + 1] - self.offsets[idx]) as usize
    }

    /// Returns `true` if edge `(u, v)` exists in the graph ($O(\log \deg(u))$).
    #[inline]
    pub fn has_edge(&self, u: NodeId, v: NodeId) -> bool {
        if (u as usize) >= self.num_rows || (v as usize) >= self.num_cols {
            return false;
        }
        self.neighbors(u).binary_search(&v).is_ok()
    }

    /// Returns the number of common neighbors between rows `u` and `v`.
    #[inline]
    pub fn common_neighbors_count(&self, u: NodeId, v: NodeId) -> usize {
        intersect_count(self.neighbors(u), self.neighbors(v))
    }

    /// Convenience alias for [`intersect_count`].
    #[inline]
    pub fn intersect_count(a: &[NodeId], b: &[NodeId]) -> usize {
        intersect_count(a, b)
    }

    /// Returns the out-degree of every row as a dense `Vec<u32>`.
    pub fn out_degrees(&self) -> Vec<u32> {
        (0..self.num_rows)
            .map(|r| (self.offsets[r + 1] - self.offsets[r]) as u32)
            .collect()
    }

    /// Returns the in-degree of every column as a dense `Vec<u32>`.
    pub fn in_degrees(&self) -> Vec<u32> {
        let mut deg = vec![0u32; self.num_cols];
        for &t in &self.targets {
            deg[t as usize] += 1;
        }
        deg
    }

    /// Computes the transpose (CSC view) in $O(V + E)$ time with zero sorting.
    ///
    /// Because rows `u` are scanned in strictly ascending order and each row of `self` is
    /// deduplicated, every row of the transposed graph is automatically strictly sorted and unique.
    pub fn transpose(&self) -> CsrGraph {
        let mut new_offsets = vec![0u64; self.num_cols + 1];
        for &t in &self.targets {
            new_offsets[t as usize + 1] += 1;
        }
        for i in 1..=self.num_cols {
            new_offsets[i] += new_offsets[i - 1];
        }

        let mut new_targets = vec![0u32; self.targets.len()];
        let mut write_pos = new_offsets[..self.num_cols].to_vec();

        for u in 0..self.num_rows {
            let start = self.offsets[u] as usize;
            let end = self.offsets[u + 1] as usize;
            let u_id = u as NodeId;
            for &t in &self.targets[start..end] {
                let pos = write_pos[t as usize] as usize;
                new_targets[pos] = u_id;
                write_pos[t as usize] += 1;
            }
        }

        CsrGraph {
            num_rows: self.num_cols,
            num_cols: self.num_rows,
            offsets: new_offsets,
            targets: new_targets,
        }
    }

    /// Returns a copy of this graph with all diagonal self-loop edges `(u, u)` removed.
    pub fn remove_self_loops(&self) -> CsrGraph {
        let mut new_offsets = Vec::with_capacity(self.num_rows + 1);
        new_offsets.push(0u64);
        let mut new_targets = Vec::with_capacity(self.targets.len());

        for u in 0..self.num_rows {
            let u_id = u as NodeId;
            for &v in self.neighbors(u_id) {
                if v != u_id {
                    new_targets.push(v);
                }
            }
            new_offsets.push(new_targets.len() as u64);
        }

        CsrGraph {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: new_offsets,
            targets: new_targets,
        }
    }

    /// Converts this unweighted CSR graph into a [`WeightedCsr`] assigning `default_weight`
    /// to every edge. If `default_weight == 0.0`, returns an empty graph of the same shape.
    pub fn to_weighted(&self, default_weight: f64) -> Result<WeightedCsr> {
        if !default_weight.is_finite() {
            return Err(ScisciError::InvalidInput(
                "default_weight must be finite".to_string(),
            ));
        }
        if default_weight == 0.0 {
            return Ok(WeightedCsr::empty(self.num_rows, self.num_cols));
        }
        Ok(WeightedCsr {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: self.offsets.clone(),
            targets: self.targets.clone(),
            weights: vec![default_weight; self.targets.len()],
        })
    }

    /// Returns the undirected symmetrization $A \cup A^T$ of a square graph.
    pub fn symmetrize(&self) -> Result<CsrGraph> {
        if self.num_rows != self.num_cols {
            return Err(ScisciError::InvalidInput(format!(
                "symmetrize requires a square graph, got ({}, {})",
                self.num_rows, self.num_cols
            )));
        }
        let n = self.num_rows;
        let transposed = self.transpose();

        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u64);
        let mut targets = Vec::with_capacity(self.targets.len());

        // Merge sorted rows of `self` and `transposed`.
        for u in 0..n {
            let a = self.neighbors(u as NodeId);
            let b = transposed.neighbors(u as NodeId);
            let mut i = 0usize;
            let mut j = 0usize;
            while i < a.len() && j < b.len() {
                let x = a[i];
                let y = b[j];
                if x < y {
                    targets.push(x);
                    i += 1;
                } else if y < x {
                    targets.push(y);
                    j += 1;
                } else {
                    targets.push(x);
                    i += 1;
                    j += 1;
                }
            }
            targets.extend_from_slice(&a[i..]);
            targets.extend_from_slice(&b[j..]);
            offsets.push(targets.len() as u64);
        }

        Ok(CsrGraph {
            num_rows: n,
            num_cols: n,
            offsets,
            targets,
        })
    }

    /// Extracts the induced subgraph on `nodes`, remapping `nodes[i]` to dense ID `i`.
    ///
    /// Returns an error if the graph is non-square, any node is out of bounds, or `nodes`
    /// contains duplicate IDs.
    pub fn induced_subgraph(&self, nodes: &[NodeId]) -> Result<CsrGraph> {
        if self.num_rows != self.num_cols {
            return Err(ScisciError::InvalidInput(format!(
                "induced_subgraph requires a square graph, got ({}, {})",
                self.num_rows, self.num_cols
            )));
        }
        let n = self.num_rows;
        let sub_n = nodes.len();
        if sub_n == 0 {
            return Ok(CsrGraph::empty(0, 0));
        }

        const ABSENT: u32 = u32::MAX;
        let mut remap = vec![ABSENT; n];
        for (new_id, &old_id) in nodes.iter().enumerate() {
            if (old_id as usize) >= n {
                return Err(ScisciError::InvalidInput(format!(
                    "node {old_id} out of bounds for graph with {n} nodes"
                )));
            }
            if remap[old_id as usize] != ABSENT {
                return Err(ScisciError::InvalidInput(format!(
                    "duplicate node {old_id} in induced_subgraph"
                )));
            }
            remap[old_id as usize] = new_id as u32;
        }

        let is_monotonic = nodes.windows(2).all(|w| w[0] < w[1]);
        let mut offsets = Vec::with_capacity(sub_n + 1);
        offsets.push(0u64);
        let mut targets = Vec::new();

        for &old_u in nodes {
            let row_start = targets.len();
            for &old_v in self.neighbors(old_u) {
                let mapped = remap[old_v as usize];
                if mapped != ABSENT {
                    targets.push(mapped);
                }
            }
            if !is_monotonic {
                targets[row_start..].sort_unstable();
            }
            offsets.push(targets.len() as u64);
        }

        Ok(CsrGraph {
            num_rows: sub_n,
            num_cols: sub_n,
            offsets,
            targets,
        })
    }

    /// Expands the CSR structure into parallel `(sources, targets)` edge arrays.
    pub fn to_edge_lists(&self) -> (Vec<NodeId>, Vec<NodeId>) {
        let nnz = self.targets.len();
        let mut sources = Vec::with_capacity(nnz);
        for u in 0..self.num_rows {
            let deg = self.degree(u as NodeId);
            sources.resize(sources.len() + deg, u as NodeId);
        }
        (sources, self.targets.clone())
    }
}

/// Disjoint mutable chunk slice descriptor used for safe parallel CSR compaction.
type UnweightedChunkWork<'a> = (usize, usize, u64, &'a mut [NodeId], &'a mut [u32]);

/// Disjoint mutable chunk slice descriptor used for safe parallel weighted CSR compaction.
type WeightedChunkWork<'a> = (usize, usize, u64, &'a mut [(NodeId, f64)], &'a mut [u32]);

/// Sorts and deduplicates every CSR row in-place, parallelizing across chunks for large graphs.
fn sort_and_dedup_csr_rows(offsets: &mut [u64], targets: &mut Vec<NodeId>) {
    let num_rows = offsets.len().saturating_sub(1);
    let total_edges = targets.len();
    if num_rows == 0 || total_edges == 0 {
        return;
    }

    if total_edges < PAR_SORT_EDGE_THRESHOLD {
        let mut write_idx = 0usize;
        let mut prev_start = 0usize;
        for r in 0..num_rows {
            let end = offsets[r + 1] as usize;
            let dedup_len = sort_dedup_and_shift_u32(targets, prev_start, end, write_idx);
            write_idx += dedup_len;
            offsets[r + 1] = write_idx as u64;
            prev_start = end;
        }
        targets.truncate(write_idx);
        return;
    }

    let num_chunks = (rayon::current_num_threads() * 4).max(1);
    let row_chunks = build_row_chunks(offsets, num_chunks);
    let mut new_lens = vec![0u32; num_rows];

    // Partition `targets` and `new_lens` into disjoint mutable slices per chunk (zero unsafe).
    let mut target_rest = targets.as_mut_slice();
    let mut len_rest = new_lens.as_mut_slice();
    let mut work: Vec<UnweightedChunkWork<'_>> = Vec::with_capacity(row_chunks.len());

    let mut consumed_edges = 0usize;
    let mut consumed_rows = 0usize;
    for &(r_start, r_end) in &row_chunks {
        let edge_start = offsets[r_start] as usize;
        let edge_end = offsets[r_end] as usize;
        let chunk_edges = edge_end - consumed_edges;
        let (t_slice, t_next) = target_rest.split_at_mut(chunk_edges);
        target_rest = t_next;
        consumed_edges = edge_end;

        let chunk_rows = r_end - consumed_rows;
        let (l_slice, l_next) = len_rest.split_at_mut(chunk_rows);
        len_rest = l_next;
        consumed_rows = r_end;

        work.push((r_start, r_end, edge_start as u64, t_slice, l_slice));
    }

    let offsets_ref: &[u64] = offsets;
    let chunk_summaries: Vec<(usize, usize, usize)> = work
        .into_par_iter()
        .map(|(r_start, r_end, base_edge, t_slice, l_slice)| {
            let raw_len = t_slice.len();
            let mut write_idx = 0usize;
            for local_r in 0..(r_end - r_start) {
                let row_start = (offsets_ref[r_start + local_r] - base_edge) as usize;
                let row_end = (offsets_ref[r_start + local_r + 1] - base_edge) as usize;
                let dedup_len = sort_dedup_and_shift_u32(t_slice, row_start, row_end, write_idx);
                l_slice[local_r] = dedup_len as u32;
                write_idx += dedup_len;
            }
            (base_edge as usize, raw_len, write_idx)
        })
        .collect();

    // Compact chunks in-place only if duplicates were actually eliminated.
    let had_dups = chunk_summaries
        .iter()
        .any(|&(_, raw_len, unique_len)| unique_len < raw_len);
    if had_dups {
        let mut global_write = 0usize;
        for &(raw_start, _, unique_len) in &chunk_summaries {
            if unique_len > 0 && global_write != raw_start {
                targets.copy_within(raw_start..raw_start + unique_len, global_write);
            }
            global_write += unique_len;
        }
        targets.truncate(global_write);
        let mut acc = 0u64;
        for (r, &len) in new_lens.iter().enumerate() {
            acc += len as u64;
            offsets[r + 1] = acc;
        }
    }
}

/// Sorts `buf[start..end]`, deduplicates it, and compacts the unique items into `buf[write_idx..]`.
/// Requires `write_idx <= start`.
#[inline]
fn sort_dedup_and_shift_u32(
    buf: &mut [NodeId],
    start: usize,
    end: usize,
    write_idx: usize,
) -> usize {
    let len = end - start;
    if len == 0 {
        return 0;
    }
    if len == 1 {
        buf[write_idx] = buf[start];
        return 1;
    }
    if len == 2 {
        let mut a = buf[start];
        let mut b = buf[start + 1];
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        buf[write_idx] = a;
        if a == b {
            return 1;
        }
        buf[write_idx + 1] = b;
        return 2;
    }

    buf[start..end].sort_unstable();
    let mut out = write_idx;
    let mut prev = buf[start];
    buf[out] = prev;
    out += 1;
    for idx in (start + 1)..end {
        let cur = buf[idx];
        if cur != prev {
            buf[out] = cur;
            out += 1;
            prev = cur;
        }
    }
    out - write_idx
}

/// Weighted Compressed Sparse Row (CSR) graph.
///
/// Stores flat `offsets: Vec<u64>`, strictly sorted per-row `targets: Vec<u32>`, and aligned
/// finite non-zero `weights: Vec<f64>`. Parallel duplicate edges are summed on construction and
/// explicit zeros are eliminated.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedCsr {
    num_rows: usize,
    num_cols: usize,
    offsets: Vec<u64>,
    targets: Vec<NodeId>,
    weights: Vec<f64>,
}

impl AdjacencyView for WeightedCsr {
    #[inline]
    fn num_nodes(&self) -> usize {
        self.num_rows
    }

    #[inline]
    fn neighbors(&self, u: NodeId) -> &[NodeId] {
        self.row_targets(u)
    }
}

impl WeightedCsr {
    /// Creates an empty weighted CSR matrix with the given dimensions and zero nonzeros.
    pub fn empty(num_rows: usize, num_cols: usize) -> Self {
        Self {
            num_rows,
            num_cols,
            offsets: vec![0u64; num_rows + 1],
            targets: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Constructs a validated `WeightedCsr` from raw buffers.
    ///
    /// Verifies lengths, offset monotonicity, target bounds, strict per-row target ordering, and
    /// finite weights.
    pub fn from_raw_parts(
        num_rows: usize,
        num_cols: usize,
        offsets: Vec<u64>,
        targets: Vec<NodeId>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        validate_dim(num_rows, "num_rows")?;
        validate_dim(num_cols, "num_cols")?;

        if offsets.len() != num_rows + 1 {
            return Err(ScisciError::InvalidInput(format!(
                "offsets length ({}) must equal num_rows + 1 ({})",
                offsets.len(),
                num_rows + 1
            )));
        }
        if targets.len() != weights.len() {
            return Err(ScisciError::InvalidInput(format!(
                "targets length ({}) must equal weights length ({})",
                targets.len(),
                weights.len()
            )));
        }
        if offsets[0] != 0 {
            return Err(ScisciError::InvalidInput(format!(
                "offsets[0] must be 0, got {}",
                offsets[0]
            )));
        }
        if offsets[num_rows] as usize != targets.len() {
            return Err(ScisciError::InvalidInput(format!(
                "offsets[num_rows] ({}) must equal targets.len() ({})",
                offsets[num_rows],
                targets.len()
            )));
        }

        for row in 0..num_rows {
            let start = offsets[row];
            let end = offsets[row + 1];
            if start > end {
                return Err(ScisciError::InvalidInput(format!(
                    "offsets not monotonic at row {row}: {start} > {end}"
                )));
            }
            let t_slice = &targets[start as usize..end as usize];
            let w_slice = &weights[start as usize..end as usize];
            let mut prev: Option<NodeId> = None;
            for (&t, &w) in t_slice.iter().zip(w_slice.iter()) {
                if (t as usize) >= num_cols {
                    return Err(ScisciError::InvalidInput(format!(
                        "target node {t} out of bounds for num_cols {num_cols} in row {row}"
                    )));
                }
                if !w.is_finite() {
                    return Err(ScisciError::InvalidInput(format!(
                        "non-finite edge weight ({w}) at ({row}, {t})"
                    )));
                }
                if let Some(p) = prev {
                    if t <= p {
                        return Err(ScisciError::InvalidInput(format!(
                            "targets in row {row} must be strictly increasing (found {p} then {t})"
                        )));
                    }
                }
                prev = Some(t);
            }
        }

        Ok(Self {
            num_rows,
            num_cols,
            offsets,
            targets,
            weights,
        })
    }

    /// Constructs a square `WeightedCsr` from parallel `(sources, targets, weights)` slices.
    pub fn from_edges(
        num_nodes: usize,
        sources: &[NodeId],
        targets: &[NodeId],
        weights: &[f64],
        drop_self_loops: bool,
    ) -> Result<Self> {
        Self::from_triplets(
            num_nodes,
            num_nodes,
            sources,
            targets,
            weights,
            drop_self_loops,
        )
    }

    /// Constructs a square `WeightedCsr` from `(source, target, weight)` tuples.
    pub fn from_weighted_pairs(
        num_nodes: usize,
        edges: &[(NodeId, NodeId, f64)],
        drop_self_loops: bool,
    ) -> Result<Self> {
        validate_dim(num_nodes, "num_nodes")?;
        if num_nodes == 0 {
            if !edges.is_empty() {
                return Err(ScisciError::InvalidInput(
                    "non-empty weighted edge list with num_nodes == 0".to_string(),
                ));
            }
            return Ok(Self::empty(0, 0));
        }

        let mut offsets = vec![0u64; num_nodes + 1];
        for &(u, v, w) in edges {
            if (u as usize) >= num_nodes || (v as usize) >= num_nodes {
                return Err(ScisciError::InvalidInput(format!(
                    "edge ({u}, {v}) out of bounds for num_nodes {num_nodes}"
                )));
            }
            if !w.is_finite() {
                return Err(ScisciError::InvalidInput(format!(
                    "non-finite edge weight ({w}) at ({u}, {v})"
                )));
            }
            if (drop_self_loops && u == v) || w == 0.0 {
                continue;
            }
            offsets[u as usize + 1] += 1;
        }

        for i in 1..=num_nodes {
            offsets[i] += offsets[i - 1];
        }

        let total = offsets[num_nodes] as usize;
        let mut pairs = vec![(0u32, 0.0f64); total];
        let mut write_pos = offsets[..num_nodes].to_vec();

        for &(u, v, w) in edges {
            if (drop_self_loops && u == v) || w == 0.0 {
                continue;
            }
            let pos = write_pos[u as usize] as usize;
            pairs[pos] = (v, w);
            write_pos[u as usize] += 1;
        }

        let (flat_targets, flat_weights) = sort_and_sum_weighted_rows(&mut offsets, &mut pairs);
        Ok(Self {
            num_rows: num_nodes,
            num_cols: num_nodes,
            offsets,
            targets: flat_targets,
            weights: flat_weights,
        })
    }

    /// Constructs a rectangular `WeightedCsr` from parallel `(rows, cols, weights)` slices.
    ///
    /// Duplicate `(row, col)` entries are summed and entries whose summed weight equals `0.0`
    /// are eliminated.
    pub fn from_triplets(
        num_rows: usize,
        num_cols: usize,
        rows: &[NodeId],
        cols: &[NodeId],
        weights: &[f64],
        drop_self_loops: bool,
    ) -> Result<Self> {
        validate_dim(num_rows, "num_rows")?;
        validate_dim(num_cols, "num_cols")?;

        if rows.len() != cols.len() || rows.len() != weights.len() {
            return Err(ScisciError::InvalidInput(format!(
                "triplet slice lengths must match: rows={}, cols={}, weights={}",
                rows.len(),
                cols.len(),
                weights.len()
            )));
        }
        if num_rows == 0 || num_cols == 0 {
            if !rows.is_empty() {
                return Err(ScisciError::InvalidInput(format!(
                    "non-empty triplets ({}) for zero-dimension matrix ({num_rows}x{num_cols})",
                    rows.len()
                )));
            }
            return Ok(Self::empty(num_rows, num_cols));
        }

        let mut offsets = vec![0u64; num_rows + 1];
        for i in 0..rows.len() {
            let r = rows[i];
            let c = cols[i];
            let w = weights[i];
            if (r as usize) >= num_rows || (c as usize) >= num_cols {
                return Err(ScisciError::InvalidInput(format!(
                    "triplet ({r}, {c}) out of bounds for shape ({num_rows}, {num_cols})"
                )));
            }
            if !w.is_finite() {
                return Err(ScisciError::InvalidInput(format!(
                    "non-finite edge weight ({w}) at ({r}, {c})"
                )));
            }
            if (drop_self_loops && r == c) || w == 0.0 {
                continue;
            }
            offsets[r as usize + 1] += 1;
        }

        for i in 1..=num_rows {
            offsets[i] += offsets[i - 1];
        }

        let total = offsets[num_rows] as usize;
        let mut pairs = vec![(0u32, 0.0f64); total];
        let mut write_pos = offsets[..num_rows].to_vec();

        for i in 0..rows.len() {
            let r = rows[i];
            let c = cols[i];
            let w = weights[i];
            if (drop_self_loops && r == c) || w == 0.0 {
                continue;
            }
            let pos = write_pos[r as usize] as usize;
            pairs[pos] = (c, w);
            write_pos[r as usize] += 1;
        }

        let (flat_targets, flat_weights) = sort_and_sum_weighted_rows(&mut offsets, &mut pairs);
        Ok(Self {
            num_rows,
            num_cols,
            offsets,
            targets: flat_targets,
            weights: flat_weights,
        })
    }

    /// Number of rows.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of columns.
    #[inline]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Convenience alias for `num_rows()` on square matrices.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_rows
    }

    /// Total number of stored nonzero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` if both dimensions are zero.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_rows == 0 && self.num_cols == 0
    }

    /// Returns row offsets of length `num_rows + 1`.
    #[inline]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Returns flat target indices of length `nnz`.
    #[inline]
    pub fn targets(&self) -> &[NodeId] {
        &self.targets
    }

    /// Returns flat edge weights of length `nnz`.
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Consumes the matrix and returns `(num_rows, num_cols, offsets, targets, weights)`.
    pub fn into_raw_parts(self) -> (usize, usize, Vec<u64>, Vec<NodeId>, Vec<f64>) {
        (
            self.num_rows,
            self.num_cols,
            self.offsets,
            self.targets,
            self.weights,
        )
    }

    /// Returns sorted column indices for row `u`.
    #[inline]
    pub fn row_targets(&self, u: NodeId) -> &[NodeId] {
        let idx = u as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.targets[start..end]
    }

    /// Returns edge weights aligned with `row_targets(u)`.
    #[inline]
    pub fn row_weights(&self, u: NodeId) -> &[f64] {
        let idx = u as usize;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.weights[start..end]
    }

    /// Iterates over `(target, weight)` entries in row `u`.
    #[inline]
    pub fn row_entries(&self, u: NodeId) -> impl Iterator<Item = (NodeId, f64)> + '_ {
        self.row_targets(u)
            .iter()
            .copied()
            .zip(self.row_weights(u).iter().copied())
    }

    /// Returns the number of stored nonzero entries in row `u`.
    #[inline]
    pub fn row_degree(&self, u: NodeId) -> usize {
        let idx = u as usize;
        (self.offsets[idx + 1] - self.offsets[idx]) as usize
    }

    /// Returns the weight of entry `(u, v)` if present ($O(\log \deg(u))$).
    #[inline]
    pub fn edge_weight(&self, u: NodeId, v: NodeId) -> Option<f64> {
        if (u as usize) >= self.num_rows || (v as usize) >= self.num_cols {
            return None;
        }
        let targets = self.row_targets(u);
        targets
            .binary_search(&v)
            .ok()
            .map(|idx| self.row_weights(u)[idx])
    }

    /// Returns the sum of weights in row `u`.
    #[inline]
    pub fn row_strength(&self, u: NodeId) -> f64 {
        self.row_weights(u).iter().sum()
    }

    /// Computes the strength (sum of weights) of every row.
    pub fn row_strengths(&self) -> Vec<f64> {
        if self.nnz() >= PAR_SORT_EDGE_THRESHOLD {
            (0..self.num_rows)
                .into_par_iter()
                .map(|r| {
                    let start = self.offsets[r] as usize;
                    let end = self.offsets[r + 1] as usize;
                    self.weights[start..end].iter().sum()
                })
                .collect()
        } else {
            (0..self.num_rows)
                .map(|r| {
                    let start = self.offsets[r] as usize;
                    let end = self.offsets[r + 1] as usize;
                    self.weights[start..end].iter().sum()
                })
                .collect()
        }
    }

    /// Computes the strength (sum of weights) of every column in a single $O(\text{nnz})$ pass.
    pub fn col_strengths(&self) -> Vec<f64> {
        let mut sums = vec![0.0f64; self.num_cols];
        for (&t, &w) in self.targets.iter().zip(self.weights.iter()) {
            sums[t as usize] += w;
        }
        sums
    }

    /// Returns the sum of all stored weights.
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().sum()
    }

    /// Computes the transpose (CSC view) in $O(V + E)$ time with zero sorting.
    pub fn transpose(&self) -> WeightedCsr {
        let mut new_offsets = vec![0u64; self.num_cols + 1];
        for &t in &self.targets {
            new_offsets[t as usize + 1] += 1;
        }
        for i in 1..=self.num_cols {
            new_offsets[i] += new_offsets[i - 1];
        }

        let nnz = self.targets.len();
        let mut new_targets = vec![0u32; nnz];
        let mut new_weights = vec![0.0f64; nnz];
        let mut write_pos = new_offsets[..self.num_cols].to_vec();

        for u in 0..self.num_rows {
            let start = self.offsets[u] as usize;
            let end = self.offsets[u + 1] as usize;
            let u_id = u as NodeId;
            for idx in start..end {
                let t = self.targets[idx] as usize;
                let pos = write_pos[t] as usize;
                new_targets[pos] = u_id;
                new_weights[pos] = self.weights[idx];
                write_pos[t] += 1;
            }
        }

        WeightedCsr {
            num_rows: self.num_cols,
            num_cols: self.num_rows,
            offsets: new_offsets,
            targets: new_targets,
            weights: new_weights,
        }
    }

    /// Filters edges by weight threshold `tau` in a single $O(\text{nnz})$ compaction pass.
    ///
    /// - When `inclusive == false`: retains entries strictly satisfying `w > tau` (matching
    ///   `pyscisci` `threshold_network` where `data <= threshold` is dropped).
    /// - When `inclusive == true`: retains entries satisfying `w >= tau`.
    pub fn threshold_network(&self, tau: f64, inclusive: bool) -> WeightedCsr {
        let mut new_offsets = Vec::with_capacity(self.num_rows + 1);
        new_offsets.push(0u64);
        let mut new_targets = Vec::new();
        let mut new_weights = Vec::new();

        for u in 0..self.num_rows {
            let start = self.offsets[u] as usize;
            let end = self.offsets[u + 1] as usize;
            for idx in start..end {
                let w = self.weights[idx];
                let keep = if inclusive { w >= tau } else { w > tau };
                if keep {
                    new_targets.push(self.targets[idx]);
                    new_weights.push(w);
                }
            }
            new_offsets.push(new_targets.len() as u64);
        }

        WeightedCsr {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: new_offsets,
            targets: new_targets,
            weights: new_weights,
        }
    }

    /// Removes any explicitly stored zero-weight entries.
    pub fn eliminate_zeros(&self) -> WeightedCsr {
        let mut new_offsets = Vec::with_capacity(self.num_rows + 1);
        new_offsets.push(0u64);
        let mut new_targets = Vec::with_capacity(self.targets.len());
        let mut new_weights = Vec::with_capacity(self.weights.len());

        for u in 0..self.num_rows {
            let start = self.offsets[u] as usize;
            let end = self.offsets[u + 1] as usize;
            for idx in start..end {
                let w = self.weights[idx];
                if w != 0.0 {
                    new_targets.push(self.targets[idx]);
                    new_weights.push(w);
                }
            }
            new_offsets.push(new_targets.len() as u64);
        }

        WeightedCsr {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: new_offsets,
            targets: new_targets,
            weights: new_weights,
        }
    }

    /// Returns a copy with all diagonal self-loop entries `(u, u)` removed.
    pub fn remove_diagonal(&self) -> WeightedCsr {
        let mut new_offsets = Vec::with_capacity(self.num_rows + 1);
        new_offsets.push(0u64);
        let mut new_targets = Vec::with_capacity(self.targets.len());
        let mut new_weights = Vec::with_capacity(self.weights.len());

        for u in 0..self.num_rows {
            let u_id = u as NodeId;
            let start = self.offsets[u] as usize;
            let end = self.offsets[u + 1] as usize;
            for idx in start..end {
                let t = self.targets[idx];
                if t != u_id {
                    new_targets.push(t);
                    new_weights.push(self.weights[idx]);
                }
            }
            new_offsets.push(new_targets.len() as u64);
        }

        WeightedCsr {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: new_offsets,
            targets: new_targets,
            weights: new_weights,
        }
    }

    /// Returns the unweighted topological structure as a [`CsrGraph`], discarding weights.
    pub fn to_unweighted(&self) -> CsrGraph {
        CsrGraph {
            num_rows: self.num_rows,
            num_cols: self.num_cols,
            offsets: self.offsets.clone(),
            targets: self.targets.clone(),
        }
    }

    /// Symmetrizes a square weighted matrix as `0.5 * (A + A^T)`.
    ///
    /// Leaves already-symmetric matrices bit-for-bit identical in weight values while converting
    /// directed or triangular inputs into an undirected symmetric representation.
    pub fn symmetrize_average(&self) -> Result<WeightedCsr> {
        if self.num_rows != self.num_cols {
            return Err(ScisciError::InvalidInput(format!(
                "symmetrize_average requires a square matrix, got ({}, {})",
                self.num_rows, self.num_cols
            )));
        }
        let n = self.num_rows;
        let transposed = self.transpose();

        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u64);
        let mut targets = Vec::with_capacity(self.targets.len());
        let mut weights = Vec::with_capacity(self.weights.len());

        for u in 0..n {
            let a_t = self.row_targets(u as NodeId);
            let a_w = self.row_weights(u as NodeId);
            let b_t = transposed.row_targets(u as NodeId);
            let b_w = transposed.row_weights(u as NodeId);
            let mut i = 0usize;
            let mut j = 0usize;
            while i < a_t.len() && j < b_t.len() {
                let x = a_t[i];
                let y = b_t[j];
                if x < y {
                    let w = 0.5 * a_w[i];
                    if w != 0.0 {
                        targets.push(x);
                        weights.push(w);
                    }
                    i += 1;
                } else if y < x {
                    let w = 0.5 * b_w[j];
                    if w != 0.0 {
                        targets.push(y);
                        weights.push(w);
                    }
                    j += 1;
                } else {
                    let w = if a_w[i] == b_w[j] {
                        a_w[i]
                    } else {
                        0.5 * (a_w[i] + b_w[j])
                    };
                    if w != 0.0 {
                        targets.push(x);
                        weights.push(w);
                    }
                    i += 1;
                    j += 1;
                }
            }
            while i < a_t.len() {
                let w = 0.5 * a_w[i];
                if w != 0.0 {
                    targets.push(a_t[i]);
                    weights.push(w);
                }
                i += 1;
            }
            while j < b_t.len() {
                let w = 0.5 * b_w[j];
                if w != 0.0 {
                    targets.push(b_t[j]);
                    weights.push(w);
                }
                j += 1;
            }
            offsets.push(targets.len() as u64);
        }

        Ok(WeightedCsr {
            num_rows: n,
            num_cols: n,
            offsets,
            targets,
            weights,
        })
    }

    /// Extracts the weighted induced subgraph on `nodes`, remapping `nodes[i]` to dense ID `i`.
    pub fn induced_subgraph(&self, nodes: &[NodeId]) -> Result<WeightedCsr> {
        if self.num_rows != self.num_cols {
            return Err(ScisciError::InvalidInput(format!(
                "induced_subgraph requires a square graph, got ({}, {})",
                self.num_rows, self.num_cols
            )));
        }
        let n = self.num_rows;
        let sub_n = nodes.len();
        if sub_n == 0 {
            return Ok(WeightedCsr::empty(0, 0));
        }

        const ABSENT: u32 = u32::MAX;
        let mut remap = vec![ABSENT; n];
        for (new_id, &old_id) in nodes.iter().enumerate() {
            if (old_id as usize) >= n {
                return Err(ScisciError::InvalidInput(format!(
                    "node {old_id} out of bounds for graph with {n} nodes"
                )));
            }
            if remap[old_id as usize] != ABSENT {
                return Err(ScisciError::InvalidInput(format!(
                    "duplicate node {old_id} in induced_subgraph"
                )));
            }
            remap[old_id as usize] = new_id as u32;
        }

        let is_monotonic = nodes.windows(2).all(|w| w[0] < w[1]);
        let mut offsets = Vec::with_capacity(sub_n + 1);
        offsets.push(0u64);
        let mut targets = Vec::new();
        let mut weights = Vec::new();
        let mut row_scratch: Vec<(NodeId, f64)> = Vec::new();

        for &old_u in nodes {
            if is_monotonic {
                for (old_v, w) in self.row_entries(old_u) {
                    let mapped = remap[old_v as usize];
                    if mapped != ABSENT {
                        targets.push(mapped);
                        weights.push(w);
                    }
                }
            } else {
                row_scratch.clear();
                for (old_v, w) in self.row_entries(old_u) {
                    let mapped = remap[old_v as usize];
                    if mapped != ABSENT {
                        row_scratch.push((mapped, w));
                    }
                }
                row_scratch.sort_unstable_by_key(|&(t, _)| t);
                for &(t, w) in &row_scratch {
                    targets.push(t);
                    weights.push(w);
                }
            }
            offsets.push(targets.len() as u64);
        }

        Ok(WeightedCsr {
            num_rows: sub_n,
            num_cols: sub_n,
            offsets,
            targets,
            weights,
        })
    }

    /// Expands the matrix into parallel `(rows, cols, weights)` triplet arrays.
    pub fn to_triplets(&self) -> (Vec<NodeId>, Vec<NodeId>, Vec<f64>) {
        let nnz = self.targets.len();
        let mut rows = Vec::with_capacity(nnz);
        for u in 0..self.num_rows {
            let deg = self.row_degree(u as NodeId);
            rows.resize(rows.len() + deg, u as NodeId);
        }
        (rows, self.targets.clone(), self.weights.clone())
    }
}

/// Sorts each row of `(target, weight)` pairs, sums duplicates, drops zero sums, and returns
/// separate contiguous `targets` and `weights` vectors.
fn sort_and_sum_weighted_rows(
    offsets: &mut [u64],
    pairs: &mut [(NodeId, f64)],
) -> (Vec<NodeId>, Vec<f64>) {
    let num_rows = offsets.len().saturating_sub(1);
    let total = pairs.len();
    if num_rows == 0 || total == 0 {
        return (Vec::new(), Vec::new());
    }

    if total < PAR_SORT_EDGE_THRESHOLD {
        let mut write_idx = 0usize;
        let mut prev_start = 0usize;
        for r in 0..num_rows {
            let end = offsets[r + 1] as usize;
            let unique_len = sort_sum_and_shift_pairs(pairs, prev_start, end, write_idx);
            write_idx += unique_len;
            offsets[r + 1] = write_idx as u64;
            prev_start = end;
        }
        let mut targets = Vec::with_capacity(write_idx);
        let mut weights = Vec::with_capacity(write_idx);
        for &(t, w) in &pairs[..write_idx] {
            targets.push(t);
            weights.push(w);
        }
        return (targets, weights);
    }

    let num_chunks = (rayon::current_num_threads() * 4).max(1);
    let row_chunks = build_row_chunks(offsets, num_chunks);
    let mut new_lens = vec![0u32; num_rows];

    let mut pair_rest = &mut *pairs;
    let mut len_rest = new_lens.as_mut_slice();
    let mut work: Vec<WeightedChunkWork<'_>> = Vec::with_capacity(row_chunks.len());

    let mut consumed_edges = 0usize;
    let mut consumed_rows = 0usize;
    for &(r_start, r_end) in &row_chunks {
        let edge_start = offsets[r_start] as usize;
        let edge_end = offsets[r_end] as usize;
        let chunk_edges = edge_end - consumed_edges;
        let (p_slice, p_next) = pair_rest.split_at_mut(chunk_edges);
        pair_rest = p_next;
        consumed_edges = edge_end;

        let chunk_rows = r_end - consumed_rows;
        let (l_slice, l_next) = len_rest.split_at_mut(chunk_rows);
        len_rest = l_next;
        consumed_rows = r_end;

        work.push((r_start, r_end, edge_start as u64, p_slice, l_slice));
    }

    let offsets_ref: &[u64] = offsets;
    let chunk_unique_lens: Vec<usize> = work
        .into_par_iter()
        .map(|(r_start, r_end, base_edge, p_slice, l_slice)| {
            let mut write_idx = 0usize;
            for local_r in 0..(r_end - r_start) {
                let row_start = (offsets_ref[r_start + local_r] - base_edge) as usize;
                let row_end = (offsets_ref[r_start + local_r + 1] - base_edge) as usize;
                let unique_len = sort_sum_and_shift_pairs(p_slice, row_start, row_end, write_idx);
                l_slice[local_r] = unique_len as u32;
                write_idx += unique_len;
            }
            write_idx
        })
        .collect();

    let total_unique: usize = chunk_unique_lens.iter().sum();
    let mut targets = Vec::with_capacity(total_unique);
    let mut weights = Vec::with_capacity(total_unique);

    for (&(r_start, _), &unique_len) in row_chunks.iter().zip(chunk_unique_lens.iter()) {
        let raw_start = offsets[r_start] as usize;
        for &(t, w) in &pairs[raw_start..raw_start + unique_len] {
            targets.push(t);
            weights.push(w);
        }
    }

    let mut acc = 0u64;
    for (r, &len) in new_lens.iter().enumerate() {
        acc += len as u64;
        offsets[r + 1] = acc;
    }

    (targets, weights)
}

#[inline]
fn sort_sum_and_shift_pairs(
    buf: &mut [(NodeId, f64)],
    start: usize,
    end: usize,
    write_idx: usize,
) -> usize {
    let len = end - start;
    if len == 0 {
        return 0;
    }
    if len == 1 {
        let pair = buf[start];
        if pair.1 == 0.0 {
            return 0;
        }
        buf[write_idx] = pair;
        return 1;
    }

    buf[start..end].sort_unstable_by_key(|&(t, _)| t);
    let mut out = write_idx;
    let mut cur_t = buf[start].0;
    let mut cur_w = buf[start].1;

    for idx in (start + 1)..end {
        let (t, w) = buf[idx];
        if t == cur_t {
            cur_w += w;
        } else {
            if cur_w != 0.0 {
                buf[out] = (cur_t, cur_w);
                out += 1;
            }
            cur_t = t;
            cur_w = w;
        }
    }
    if cur_w != 0.0 {
        buf[out] = (cur_t, cur_w);
        out += 1;
    }
    out - write_idx
}

/// Compact bipartite graph storing both CSR (`rows -> cols`) and CSC (`cols -> rows`) views,
/// with optional aligned `f64` edge weights.
///
/// Unweighted instances allocate zero weight memory (`4 bytes/edge` per direction).
#[derive(Debug, Clone, PartialEq)]
pub struct BipartiteGraph {
    rows_to_cols: CsrGraph,
    cols_to_rows: CsrGraph,
    row_weights: Option<Vec<f64>>,
    col_weights: Option<Vec<f64>>,
}

impl BipartiteGraph {
    /// Creates an empty unweighted bipartite graph with the given dimensions.
    pub fn empty(num_rows: usize, num_cols: usize) -> Self {
        Self {
            rows_to_cols: CsrGraph::empty(num_rows, num_cols),
            cols_to_rows: CsrGraph::empty(num_cols, num_rows),
            row_weights: None,
            col_weights: None,
        }
    }

    /// Builds an unweighted `BipartiteGraph` from parallel `(rows, cols)` incidence slices.
    ///
    /// Duplicate `(row, col)` edges are deduplicated. Row and column IDs occupy separate namespaces,
    /// so `row == col` pairs are retained.
    pub fn from_unweighted_edges(
        num_rows: usize,
        num_cols: usize,
        rows: &[NodeId],
        cols: &[NodeId],
    ) -> Result<Self> {
        let rows_to_cols = CsrGraph::from_rectangular_edges(num_rows, num_cols, rows, cols, false)?;
        let cols_to_rows = rows_to_cols.transpose();
        Ok(Self {
            rows_to_cols,
            cols_to_rows,
            row_weights: None,
            col_weights: None,
        })
    }

    /// Builds a weighted `BipartiteGraph` from parallel `(rows, cols, weights)` slices.
    ///
    /// Duplicate `(row, col)` weights are summed and zero-weight entries are eliminated.
    pub fn from_weighted_edges(
        num_rows: usize,
        num_cols: usize,
        rows: &[NodeId],
        cols: &[NodeId],
        weights: &[f64],
    ) -> Result<Self> {
        let weighted_csr =
            WeightedCsr::from_triplets(num_rows, num_cols, rows, cols, weights, false)?;
        Ok(Self::from_weighted_csr(weighted_csr))
    }

    /// Wraps an existing unweighted CSR matrix (`rows -> cols`) and builds its CSC transpose.
    pub fn from_csr(rows_to_cols: CsrGraph) -> Self {
        let cols_to_rows = rows_to_cols.transpose();
        Self {
            rows_to_cols,
            cols_to_rows,
            row_weights: None,
            col_weights: None,
        }
    }

    /// Wraps an existing [`WeightedCsr`] matrix (`rows -> cols`) and builds its weighted CSC view.
    pub fn from_weighted_csr(rows_to_cols: WeightedCsr) -> Self {
        let cols_to_rows_w = rows_to_cols.transpose();
        let (nr, nc, r_off, r_tgt, r_w) = rows_to_cols.into_raw_parts();
        let (cr, cc, c_off, c_tgt, c_w) = cols_to_rows_w.into_raw_parts();
        Self {
            rows_to_cols: CsrGraph {
                num_rows: nr,
                num_cols: nc,
                offsets: r_off,
                targets: r_tgt,
            },
            cols_to_rows: CsrGraph {
                num_rows: cr,
                num_cols: cc,
                offsets: c_off,
                targets: c_tgt,
            },
            row_weights: Some(r_w),
            col_weights: Some(c_w),
        }
    }

    /// Returns the transposed bipartite graph with rows and columns swapped.
    pub fn transpose(&self) -> Self {
        Self {
            rows_to_cols: self.cols_to_rows.clone(),
            cols_to_rows: self.rows_to_cols.clone(),
            row_weights: self.col_weights.clone(),
            col_weights: self.row_weights.clone(),
        }
    }

    /// Number of row-side vertices.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.rows_to_cols.num_rows()
    }

    /// Number of column-side vertices.
    #[inline]
    pub fn num_cols(&self) -> usize {
        self.rows_to_cols.num_cols()
    }

    /// Total number of stored bipartite edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.rows_to_cols.num_edges()
    }

    /// Returns `true` if edge weights are present.
    #[inline]
    pub fn is_weighted(&self) -> bool {
        self.row_weights.is_some()
    }

    /// Returns the CSR (`rows -> cols`) adjacency structure.
    #[inline]
    pub fn rows_to_cols(&self) -> &CsrGraph {
        &self.rows_to_cols
    }

    /// Returns the CSC (`cols -> rows`) adjacency structure.
    #[inline]
    pub fn cols_to_rows(&self) -> &CsrGraph {
        &self.cols_to_rows
    }

    /// Returns flat CSR edge weights aligned with `rows_to_cols().targets()`, if weighted.
    #[inline]
    pub fn row_weights(&self) -> Option<&[f64]> {
        self.row_weights.as_deref()
    }

    /// Returns flat CSC edge weights aligned with `cols_to_rows().targets()`, if weighted.
    #[inline]
    pub fn col_weights(&self) -> Option<&[f64]> {
        self.col_weights.as_deref()
    }

    /// Returns sorted column neighbors of row vertex `r`.
    #[inline]
    pub fn row_neighbors(&self, r: NodeId) -> &[NodeId] {
        self.rows_to_cols.neighbors(r)
    }

    /// Returns sorted row neighbors of column vertex `c`.
    #[inline]
    pub fn col_neighbors(&self, c: NodeId) -> &[NodeId] {
        self.cols_to_rows.neighbors(c)
    }

    /// Returns edge weights aligned with `row_neighbors(r)`, if weighted.
    #[inline]
    pub fn row_edge_weights(&self, r: NodeId) -> Option<&[f64]> {
        let weights = self.row_weights.as_deref()?;
        let idx = r as usize;
        let start = self.rows_to_cols.offsets[idx] as usize;
        let end = self.rows_to_cols.offsets[idx + 1] as usize;
        Some(&weights[start..end])
    }

    /// Returns edge weights aligned with `col_neighbors(c)`, if weighted.
    #[inline]
    pub fn col_edge_weights(&self, c: NodeId) -> Option<&[f64]> {
        let weights = self.col_weights.as_deref()?;
        let idx = c as usize;
        let start = self.cols_to_rows.offsets[idx] as usize;
        let end = self.cols_to_rows.offsets[idx + 1] as usize;
        Some(&weights[start..end])
    }

    /// Degree of row vertex `r`.
    #[inline]
    pub fn row_degree(&self, r: NodeId) -> usize {
        self.rows_to_cols.degree(r)
    }

    /// Degree of column vertex `c`.
    #[inline]
    pub fn col_degree(&self, c: NodeId) -> usize {
        self.cols_to_rows.degree(c)
    }

    /// Materializes the `rows -> cols` view as a [`WeightedCsr`] (using `1.0` if unweighted).
    pub fn to_weighted_csr(&self) -> WeightedCsr {
        let weights = match &self.row_weights {
            Some(w) => w.clone(),
            None => vec![1.0; self.rows_to_cols.num_edges()],
        };
        WeightedCsr {
            num_rows: self.num_rows(),
            num_cols: self.num_cols(),
            offsets: self.rows_to_cols.offsets.clone(),
            targets: self.rows_to_cols.targets.clone(),
            weights,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_construction_dedup_self_loops_and_transpose() {
        let edges = vec![
            (2, 0),
            (0, 2),
            (0, 1),
            (0, 2), // duplicate
            (1, 1), // self-loop
            (2, 2), // self-loop
        ];
        let g = CsrGraph::from_edge_pairs(3, &edges, true).unwrap();
        assert_eq!(g.num_nodes(), 3);
        assert_eq!(g.num_edges(), 3);
        assert_eq!(g.neighbors(0), &[1, 2]);
        assert!(g.neighbors(1).is_empty());
        assert_eq!(g.neighbors(2), &[0]);
        assert_eq!(g.degree(0), 2);
        assert_eq!(g.degree(1), 0);
        assert!(g.has_edge(0, 2));
        assert!(!g.has_edge(1, 1));

        let gt = g.transpose();
        assert_eq!(gt.neighbors(0), &[2]);
        assert_eq!(gt.neighbors(1), &[0]);
        assert_eq!(gt.neighbors(2), &[0]);
        assert_eq!(gt.transpose(), g);

        // Keep self-loops
        let g_loops = CsrGraph::from_edge_pairs(3, &edges, false).unwrap();
        assert_eq!(g_loops.neighbors(1), &[1]);
        assert_eq!(g_loops.neighbors(2), &[0, 2]);
        assert_eq!(g_loops.remove_self_loops(), g);
    }

    #[test]
    fn csr_empty_and_validation_errors() {
        let empty = CsrGraph::from_edges(0, &[], &[], true).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.num_edges(), 0);
        assert_eq!(empty.transpose().num_edges(), 0);

        assert!(CsrGraph::from_edges(2, &[0, 1], &[1], false).is_err());
        assert!(CsrGraph::from_edges(2, &[0], &[2], false).is_err());
        assert!(CsrGraph::from_raw_parts(2, 2, vec![0, 1], vec![0]).is_err());
        assert!(CsrGraph::from_raw_parts(1, 2, vec![0, 2], vec![1, 0]).is_err());
    }

    #[test]
    fn intersect_count_merge_and_gallop_parity() {
        let a: Vec<NodeId> = vec![1, 3, 5, 10, 50, 99, 100];
        let b: Vec<NodeId> = (0..500).filter(|x| x % 5 == 0).collect(); // len 100, ratio > 14
        let c: Vec<NodeId> = (0..1000).collect(); // ratio > 140 -> triggers gallop

        assert_eq!(intersect_count(&a, &b), 4); // 5, 10, 50, 100
        assert_eq!(intersect_count(&a, &c), 7);
        assert_eq!(intersect_count(&c, &a), 7);
        assert_eq!(
            intersect_count_merge(&a, &c),
            intersect_count_gallop(&a, &c)
        );
        assert!(has_intersection(&a, &b));
        assert!(has_intersection(&a, &c));
        assert!(!has_intersection(&[1, 2, 3], &[4, 5, 6]));
        assert!(!has_intersection(&[], &[1, 2]));
        assert_eq!(intersect_count(&[], &[1, 2]), 0);
    }

    #[test]
    fn csr_parallel_dedup_large_edge_count() {
        let n = 500usize;
        let mut src = Vec::with_capacity(80_000);
        let mut dst = Vec::with_capacity(80_000);
        for i in 0..n as u32 {
            for k in (0..80u32).rev() {
                let t = (i + k * 3) % n as u32;
                // Push each edge twice to force parallel dedup & compaction.
                src.push(i);
                dst.push(t);
                src.push(i);
                dst.push(t);
            }
        }
        let g = CsrGraph::from_edges(n, &src, &dst, false).unwrap();
        assert_eq!(g.num_edges(), n * 80);
        for i in 0..n as u32 {
            let nbrs = g.neighbors(i);
            assert_eq!(nbrs.len(), 80);
            assert!(nbrs.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn weighted_csr_duplicate_sum_zero_elim_threshold_and_transpose() {
        let rows = [0, 0, 0, 1, 1, 2];
        let cols = [2, 1, 2, 0, 0, 2];
        let weights = [1.5, 2.0, 0.5, 3.0, -3.0, 4.0];
        let w = WeightedCsr::from_triplets(3, 3, &rows, &cols, &weights, true).unwrap();

        // Row 0: (1, 2.0), (2, 2.0). Row 1: (0, 0.0) eliminated. Row 2: self-loop dropped.
        assert_eq!(w.row_targets(0), &[1, 2]);
        assert_eq!(w.row_weights(0), &[2.0, 2.0]);
        assert!(w.row_targets(1).is_empty());
        assert!(w.row_targets(2).is_empty());
        assert_eq!(w.row_strengths(), vec![4.0, 0.0, 0.0]);
        assert_eq!(w.col_strengths(), vec![0.0, 2.0, 2.0]);

        let wt = w.transpose();
        assert_eq!(wt.row_targets(1), &[0]);
        assert_eq!(wt.row_weights(1), &[2.0]);
        assert_eq!(wt.row_targets(2), &[0]);
        assert_eq!(wt.row_weights(2), &[2.0]);
        assert_eq!(wt.transpose(), w);

        // Threshold strict vs inclusive
        let strict = w.threshold_network(2.0, false);
        assert_eq!(strict.nnz(), 0);
        let inc = w.threshold_network(2.0, true);
        assert_eq!(inc.nnz(), 2);
    }

    #[test]
    fn weighted_csr_parallel_sum_and_induced_subgraph() {
        let n = 400usize;
        let mut r = Vec::with_capacity(80_000);
        let mut c = Vec::with_capacity(80_000);
        let mut w = Vec::with_capacity(80_000);
        for u in 0..n as u32 {
            for k in 0..100u32 {
                let v = (u + k) % n as u32;
                r.push(u);
                c.push(v);
                w.push(1.25);
                r.push(u);
                c.push(v);
                w.push(0.75);
            }
        }
        let g = WeightedCsr::from_triplets(n, n, &r, &c, &w, false).unwrap();
        assert_eq!(g.nnz(), n * 100);
        for &val in g.weights() {
            assert!((val - 2.0).abs() < 1e-12);
        }

        let sub = g.induced_subgraph(&[5, 0, 2]).unwrap();
        assert_eq!(sub.num_nodes(), 3);
        assert_eq!(sub.edge_weight(1, 2), Some(2.0)); // 0 -> 2
        assert_eq!(sub.edge_weight(1, 0), Some(2.0)); // 0 -> 5
    }

    #[test]
    fn bipartite_unweighted_and_weighted_roundtrip() {
        // 3 authors, 2 papers (author 0 on paper 0 & 1; author 1 on paper 0; author 2 on paper 1)
        let bp = BipartiteGraph::from_unweighted_edges(3, 2, &[0, 0, 1, 2, 0], &[0, 1, 0, 1, 0])
            .unwrap();
        assert!(!bp.is_weighted());
        assert_eq!(bp.num_rows(), 3);
        assert_eq!(bp.num_cols(), 2);
        assert_eq!(bp.num_edges(), 4);
        assert_eq!(bp.row_neighbors(0), &[0, 1]);
        assert_eq!(bp.col_neighbors(0), &[0, 1]);
        assert_eq!(bp.col_neighbors(1), &[0, 2]);
        assert!(bp.row_edge_weights(0).is_none());

        let wbp = BipartiteGraph::from_weighted_edges(
            3,
            2,
            &[0, 0, 1, 2, 0],
            &[0, 1, 0, 1, 0],
            &[1.0, 2.0, 3.0, 4.0, 0.5],
        )
        .unwrap();
        assert!(wbp.is_weighted());
        assert_eq!(wbp.row_edge_weights(0), Some(&[1.5, 2.0][..]));
        assert_eq!(wbp.col_edge_weights(0), Some(&[1.5, 3.0][..]));
        let t = wbp.transpose();
        assert_eq!(t.num_rows(), 2);
        assert_eq!(t.num_cols(), 3);
        assert_eq!(t.row_edge_weights(0), Some(&[1.5, 3.0][..]));
    }
}
