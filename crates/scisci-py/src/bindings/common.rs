//! Shared binding helpers, enum parsers, dense year/weight alignment, and embedding dispatch.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_arrow::input::AnyArray;
use scisci_core::graph::MISSING_YEAR;
use scisci_core::NodeId;

use crate::arrow_bridge::{
    extract_array, extract_embedding_matrix, extract_f64_vec, extract_i16_nullable_as_missing,
    group_by_node, ExtractedEmbeddings, IdColumnInterner,
};

/// Generate a string-to-enum parser returning `PyValueError` with consistent diagnostics.
macro_rules! parse_enum {
    (
        $fn_name:ident,
        $enum_ty:ty,
        $param_label:expr,
        $expected_msg:expr,
        { $($pat:pat => $val:expr),+ $(,)? }
    ) => {
        pub(crate) fn $fn_name(s: &str) -> pyo3::PyResult<$enum_ty> {
            match s {
                $($pat => Ok($val),)+
                other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "invalid {} '{other}'; expected {}",
                    $param_label, $expected_msg
                ))),
            }
        }
    };
}
pub(crate) use parse_enum;

/// Dispatch a kernel expression over both `f32` and `f64` variants of [`ExtractedEmbeddings`].
macro_rules! with_extracted_embeddings {
    ($emb:expr, |$data:ident, $dim:ident, $mask:ident| $body:expr) => {
        match $emb {
            $crate::arrow_bridge::ExtractedEmbeddings::F32 {
                data: $data,
                dim: $dim,
                valid_mask: $mask,
            } => {
                let $data = $data.as_slice();
                let $dim = *$dim;
                let $mask = $mask.as_deref();
                $body
            }
            $crate::arrow_bridge::ExtractedEmbeddings::F64 {
                data: $data,
                dim: $dim,
                valid_mask: $mask,
            } => {
                let $data = $data.as_slice();
                let $dim = *$dim;
                let $mask = $mask.as_deref();
                $body
            }
        }
    };
}
pub(crate) use with_extracted_embeddings;

/// Ensure two parallel columns share identical lengths.
#[inline]
pub(crate) fn check_same_len(
    lhs_name: &str,
    lhs_len: usize,
    rhs_name: &str,
    rhs_len: usize,
) -> PyResult<()> {
    if lhs_len != rhs_len {
        return Err(PyValueError::new_err(format!(
            "{lhs_name} length ({lhs_len}) does not match {rhs_name} length ({rhs_len})"
        )));
    }
    Ok(())
}

/// Extract and validate an edge-aligned required `weights` column.
pub(crate) fn extract_required_weights(
    weights: AnyArray,
    expected_len: usize,
) -> PyResult<Vec<f64>> {
    let w_arr = extract_array(weights)?;
    let vals = extract_f64_vec(w_arr.as_ref(), "weights")?;
    if vals.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "weights length ({}) does not match edge count ({expected_len})",
            vals.len()
        )));
    }
    Ok(vals)
}

/// Extract and validate an optional edge-aligned `weights` column.
pub(crate) fn extract_optional_weights(
    weights: Option<AnyArray>,
    expected_len: usize,
) -> PyResult<Option<Vec<f64>>> {
    weights
        .map(|w| extract_required_weights(w, expected_len))
        .transpose()
}

/// Intern an optional focus-ID column into `interner`.
pub(crate) fn intern_optional_ids(
    ids: Option<AnyArray>,
    interner: &mut IdColumnInterner,
    col_name: &str,
) -> PyResult<Option<Vec<NodeId>>> {
    match ids {
        Some(raw) => {
            let arr = extract_array(raw)?;
            Ok(Some(interner.intern_array(arr.as_ref(), col_name)?))
        }
        None => Ok(None),
    }
}

/// Intern parallel `(ids, years)` columns into `(dense_nodes, i16_years)`.
pub(crate) fn intern_id_year_pairs(
    ids: AnyArray,
    years: AnyArray,
    interner: &mut IdColumnInterner,
    id_name: &str,
    year_name: &str,
) -> PyResult<(Vec<NodeId>, Vec<i16>)> {
    let id_arr = extract_array(ids)?;
    let yr_arr = extract_array(years)?;
    let y_vals = extract_i16_nullable_as_missing(yr_arr.as_ref(), year_name)?;
    check_same_len(id_name, id_arr.len(), year_name, y_vals.len())?;
    let nodes = interner.intern_array(id_arr.as_ref(), id_name)?;
    Ok((nodes, y_vals))
}

/// Scatter `(nodes, years)` into a dense `num_nodes`-length `i16` slice initialized to
/// [`MISSING_YEAR`].
pub(crate) fn fill_dense_years(num_nodes: usize, nodes: &[NodeId], years: &[i16]) -> Vec<i16> {
    let mut dense = vec![MISSING_YEAR; num_nodes];
    for (&node, &yr) in nodes.iter().zip(years.iter()) {
        if yr != MISSING_YEAR {
            dense[node as usize] = yr;
        }
    }
    dense
}

/// Extract optional node-aligned or edge-aligned dense years into a `Vec<i16>` indexed by dense
/// `NodeId` (`0..interner.len()`).
///
/// - `(Some(ids), Some(yrs))`: interns `ids` and scatters `yrs` onto those nodes.
/// - `(None, Some(yrs))`: aligns `yrs` against `edge_fallback_nodes` (returns `PyValueError` if
///   lengths differ or `edge_fallback_nodes` is `None`).
/// - `(Some(_), None)`: returns `PyValueError`.
/// - `(None, None)`: returns `Ok(None)`.
pub(crate) fn extract_dense_years(
    year_ids: Option<AnyArray>,
    years: Option<AnyArray>,
    edge_fallback_nodes: Option<&[NodeId]>,
    interner: &mut IdColumnInterner,
    id_name: &str,
    year_name: &str,
) -> PyResult<Option<Vec<i16>>> {
    match (year_ids, years) {
        (None, None) => Ok(None),
        (Some(_), None) => Err(PyValueError::new_err(format!(
            "{id_name} provided without {year_name}"
        ))),
        (Some(ids), Some(yrs)) => {
            let (nodes, y_vals) = intern_id_year_pairs(ids, yrs, interner, id_name, year_name)?;
            Ok(Some(fill_dense_years(interner.len(), &nodes, &y_vals)))
        }
        (None, Some(yrs)) => {
            let Some(fallback_nodes) = edge_fallback_nodes else {
                return Err(PyValueError::new_err(format!(
                    "{year_name} provided without {id_name}"
                )));
            };
            let yr_arr = extract_array(yrs)?;
            let y_vals = extract_i16_nullable_as_missing(yr_arr.as_ref(), year_name)?;
            if y_vals.len() != fallback_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "{year_name} length ({}) does not match edge count ({}); pass {id_name} for node-level years",
                    y_vals.len(),
                    fallback_nodes.len()
                )));
            }
            Ok(Some(fill_dense_years(
                interner.len(),
                fallback_nodes,
                &y_vals,
            )))
        }
    }
}

/// Build the standard `{"converged": bool, "iterations": int}` Python metadata dict.
pub(crate) fn convergence_meta(
    py: Python<'_>,
    converged: bool,
    iterations: usize,
) -> PyResult<Py<PyDict>> {
    let meta = PyDict::new(py);
    meta.set_item("converged", converged)?;
    meta.set_item("iterations", iterations)?;
    Ok(meta.unbind())
}

/// Interned citation graph edges with optional paper publication years and focus paper IDs.
pub(crate) struct CitationGraphInputs {
    pub paper_interner: IdColumnInterner,
    pub citing_nodes: Vec<NodeId>,
    pub cited_nodes: Vec<NodeId>,
    pub pub_years: Option<Vec<i16>>,
    pub focus_nodes: Option<Vec<NodeId>>,
}

/// Intern directed citation edges, optional `(paper_ids, pub_years)`, and optional `focus_paper_ids`.
pub(crate) fn intern_citation_graph_inputs(
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
) -> PyResult<CitationGraphInputs> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let mut paper_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let year_pairs = match (paper_ids, pub_years) {
        (None, None) => None,
        (Some(p_ids), Some(p_yrs)) => Some(intern_id_year_pairs(
            p_ids,
            p_yrs,
            &mut paper_interner,
            "paper_ids",
            "pub_years",
        )?),
        (Some(p_ids), None) => {
            // Years are optional unless a citation or reference window is used. Intern the IDs
            // so output rows keep the caller's identifiers; the core validates window requirements.
            let p_arr = extract_array(p_ids)?;
            paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
            None
        }
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "pub_years provided without paper_ids",
            ));
        }
    };

    let focus_nodes = intern_optional_ids(focus_paper_ids, &mut paper_interner, "focus_paper_ids")?;
    let dense_years = year_pairs
        .map(|(p_nodes, y_vals)| fill_dense_years(paper_interner.len(), &p_nodes, &y_vals));

    Ok(CitationGraphInputs {
        paper_interner,
        citing_nodes,
        cited_nodes,
        pub_years: dense_years,
        focus_nodes,
    })
}

/// Interned and valid-year-filtered novelty reference edges shared by Uzzi, Lee, and Wang/Lin.
pub(crate) struct NoveltyEdgeInputs {
    pub paper_interner: IdColumnInterner,
    pub citing_papers: Vec<NodeId>,
    pub citing_years: Vec<i16>,
    pub cited_items: Vec<NodeId>,
    pub cited_years: Option<Vec<i16>>,
    pub focus_nodes: Option<Vec<NodeId>>,
}

/// Extract, intern, and filter novelty citation edges, dropping rows with missing years.
pub(crate) fn intern_novelty_edges(
    citing_paper_ids: AnyArray,
    citing_years: AnyArray,
    cited_item_ids: AnyArray,
    cited_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
    cited_item_name: &str,
) -> PyResult<NoveltyEdgeInputs> {
    let cp_arr = extract_array(citing_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    let ci_arr = extract_array(cited_item_ids)?;
    let n_edges = cp_arr.len();
    let ry_arr = match cited_years {
        Some(ry) => Some(extract_array(ry)?),
        None => None,
    };

    if cy_arr.len() != n_edges
        || ci_arr.len() != n_edges
        || ry_arr.as_ref().is_some_and(|a| a.len() != n_edges)
    {
        return Err(PyValueError::new_err(if ry_arr.is_some() {
            format!(
                "citing_paper_ids, citing_years, {cited_item_name}, and cited_years must have identical lengths"
            )
        } else {
            format!(
                "citing_paper_ids, citing_years, and {cited_item_name} must have identical lengths"
            )
        }));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut item_interner = IdColumnInterner::new();
    let raw_cp = paper_interner.intern_array(cp_arr.as_ref(), "citing_paper_ids")?;
    let raw_cy = extract_i16_nullable_as_missing(cy_arr.as_ref(), "citing_years")?;
    let raw_ci = item_interner.intern_array(ci_arr.as_ref(), cited_item_name)?;
    let raw_ry = ry_arr
        .as_ref()
        .map(|a| extract_i16_nullable_as_missing(a.as_ref(), "cited_years"))
        .transpose()?;
    let focus_nodes = intern_optional_ids(focus_paper_ids, &mut paper_interner, "focus_paper_ids")?;

    let mut cp = Vec::with_capacity(n_edges);
    let mut cy = Vec::with_capacity(n_edges);
    let mut ci = Vec::with_capacity(n_edges);
    let mut ry = raw_ry.as_ref().map(|_| Vec::with_capacity(n_edges));

    for i in 0..n_edges {
        if raw_cy[i] == MISSING_YEAR {
            continue;
        }
        if let Some(ref src_ry) = raw_ry {
            if src_ry[i] == MISSING_YEAR {
                continue;
            }
            ry.as_mut().expect("ry initialized").push(src_ry[i]);
        }
        cp.push(raw_cp[i]);
        cy.push(raw_cy[i]);
        ci.push(raw_ci[i]);
    }

    Ok(NoveltyEdgeInputs {
        paper_interner,
        citing_papers: cp,
        citing_years: cy,
        cited_items: ci,
        cited_years: ry,
        focus_nodes,
    })
}

/// Intern embedding paper IDs first so unique IDs map 1:1 onto zero-copy `FixedSizeList` rows.
pub(crate) fn intern_embeddings_first(
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
) -> PyResult<(IdColumnInterner, ExtractedEmbeddings)> {
    let id_arr = extract_array(emb_paper_ids)?;
    let emb_arr = extract_array(embeddings)?;
    check_same_len("emb_paper_ids", id_arr.len(), "embeddings", emb_arr.len())?;
    let mut paper_interner = IdColumnInterner::with_capacity(id_arr.len());
    let emb_nodes = paper_interner.intern_array(id_arr.as_ref(), "emb_paper_ids")?;
    let extracted = extract_embedding_matrix(&emb_arr, "embeddings")?;
    if emb_nodes.len() == paper_interner.len() {
        Ok((paper_interner, extracted))
    } else {
        let unique_len = paper_interner.len();
        Ok((
            paper_interner,
            extracted.remap_to_nodes(&emb_nodes, unique_len),
        ))
    }
}

/// Return unique `NodeId`s in first-appearance order.
pub(crate) fn unique_nodes_in_order(nodes: &[NodeId], max_nodes: usize) -> Vec<NodeId> {
    let mut seen = vec![false; max_nodes];
    let mut out = Vec::new();
    for &u in nodes {
        let idx = u as usize;
        if !seen[idx] {
            seen[idx] = true;
            out.push(u);
        }
    }
    out
}

/// Group `(src_nodes, dst_nodes)` by `src_nodes` and slice rows for `focus_nodes` into a CSR.
pub(crate) fn extract_focus_csr(
    num_papers: usize,
    src_nodes: &[NodeId],
    dst_nodes: &[NodeId],
    focus_nodes: &[NodeId],
) -> (Vec<u64>, Vec<NodeId>) {
    let (all_offsets, all_targets) = group_by_node(num_papers, src_nodes, dst_nodes);
    let mut offsets = Vec::with_capacity(focus_nodes.len() + 1);
    offsets.push(0_u64);
    let mut targets = Vec::new();
    for &p in focus_nodes {
        let s = all_offsets[p as usize] as usize;
        let e = all_offsets[p as usize + 1] as usize;
        targets.extend_from_slice(&all_targets[s..e]);
        offsets.push(targets.len() as u64);
    }
    (offsets, targets)
}
