//! Python Arrow bindings for embedding-space semantic Science of Science kernels
//! (Shibayama et al. 2021; Kozlowski et al. 2022).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::graph::CsrGraph;
use scisci_core::metrics::{
    embedding_novelty as core_embedding_novelty,
    semantic_career_pivot as core_semantic_career_pivot,
    semantic_disruption as core_semantic_disruption,
    semantic_reference_distance as core_semantic_reference_distance, EmbeddingNoveltyConfig,
    SemanticDisruptionConfig, SemanticPivotConfig,
};
use scisci_core::NodeId;

use crate::arrow_bridge::{
    build_py_table, extract_array, f64_vec_nan_to_null_array, group_by_node, i16_vec_to_array,
    opt_f64_vec_to_array, to_py_err, u32_vec_to_array, IdColumnInterner,
};
use crate::bindings::common::{
    check_same_len, extract_focus_csr, fill_dense_years, intern_embeddings_first,
    intern_id_year_pairs, unique_nodes_in_order, with_extracted_embeddings,
};

/// Compute Shibayama et al. (2021) embedding novelty (pairwise reference cosine distances).
///
/// Supports zero-copy `FixedSizeList<Float32/Float64>` as well as `List`/`LargeList`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    emb_paper_ids,
    embeddings,
    *,
    focus_paper_ids = None,
    mean_only = false,
    max_refs = None,
    seed = 42,
    ddof = 1,
))]
pub fn embedding_novelty(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    mean_only: bool,
    max_refs: Option<usize>,
    seed: u64,
    ddof: u8,
) -> PyResult<PyTable> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let focus_nodes: Vec<NodeId> = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?
        }
        None => unique_nodes_in_order(&citing_nodes, paper_interner.len()),
    };

    let n_papers = paper_interner.len();
    let cfg = EmbeddingNoveltyConfig {
        mean_only,
        max_refs,
        seed,
        ddof,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let (ref_off, ref_ids) =
                extract_focus_csr(n_papers, &citing_nodes, &cited_nodes, &focus_nodes);
            with_extracted_embeddings!(&extracted_emb, |data, dim, mask| {
                core_embedding_novelty(&ref_off, &ref_ids, data, dim, mask, &cfg)
            })
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("paper_id", paper_interner.materialize(&focus_nodes)?, false),
        ("mean", f64_vec_nan_to_null_array(res.mean), true),
        ("max", f64_vec_nan_to_null_array(res.max), true),
        ("p90", f64_vec_nan_to_null_array(res.p90), true),
        ("p95", f64_vec_nan_to_null_array(res.p95), true),
        ("median", f64_vec_nan_to_null_array(res.median), true),
        ("std", f64_vec_nan_to_null_array(res.std), true),
        (
            "valid_ref_count",
            u32_vec_to_array(res.valid_ref_count),
            false,
        ),
    ])
}

/// Compute focal-to-reference semantic centroid distance and mean pairwise reference distance.
#[pyfunction]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    emb_paper_ids,
    embeddings,
    *,
    focus_paper_ids = None,
))]
pub fn semantic_reference_distance(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
    focus_paper_ids: Option<AnyArray>,
) -> PyResult<PyTable> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let focus_nodes: Vec<NodeId> = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?
        }
        None => unique_nodes_in_order(&citing_nodes, paper_interner.len()),
    };

    let n_papers = paper_interner.len();

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let (ref_off, ref_ids) =
                extract_focus_csr(n_papers, &citing_nodes, &cited_nodes, &focus_nodes);
            with_extracted_embeddings!(&extracted_emb, |data, dim, mask| {
                core_semantic_reference_distance(&focus_nodes, &ref_off, &ref_ids, data, dim, mask)
            })
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "ref_centroid_distance",
            f64_vec_nan_to_null_array(res.ref_centroid_distance),
            true,
        ),
        (
            "mean_ref_distance",
            f64_vec_nan_to_null_array(res.mean_ref_distance),
            true,
        ),
        (
            "valid_ref_count",
            u32_vec_to_array(res.valid_ref_count),
            false,
        ),
    ])
}

/// Compute semantic disruption, reference/citation centroid shifts, and citing semantic dispersion.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    emb_paper_ids,
    embeddings,
    *,
    focus_paper_ids = None,
    paper_ids = None,
    pub_years = None,
    cite_window = None,
    ref_window = None,
))]
pub fn semantic_disruption(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    cite_window: Option<(i16, i16)>,
    ref_window: Option<(i16, i16)>,
) -> PyResult<PyTable> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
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
        (Some(_), None) => {
            return Err(PyValueError::new_err(
                "paper_ids provided without pub_years",
            ));
        }
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "pub_years provided without paper_ids",
            ));
        }
    };

    let focus_nodes: Vec<NodeId> = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?
        }
        None => (0..paper_interner.len() as NodeId).collect(),
    };

    let n_papers = paper_interner.len();
    let dense_years =
        year_pairs.map(|(p_nodes, y_vals)| fill_dense_years(n_papers, &p_nodes, &y_vals));

    let cfg = SemanticDisruptionConfig {
        cite_window,
        ref_window,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            with_extracted_embeddings!(&extracted_emb, |data, dim, mask| {
                core_semantic_disruption(
                    &focus_nodes,
                    &out_refs,
                    &in_cites,
                    data,
                    dim,
                    mask,
                    dense_years.as_deref(),
                    &cfg,
                )
            })
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "ref_centroid_distance",
            f64_vec_nan_to_null_array(res.ref_centroid_distance),
            true,
        ),
        (
            "mean_ref_distance",
            f64_vec_nan_to_null_array(res.mean_ref_distance),
            true,
        ),
        (
            "cite_centroid_distance",
            f64_vec_nan_to_null_array(res.cite_centroid_distance),
            true,
        ),
        (
            "cite_ref_centroid_distance",
            f64_vec_nan_to_null_array(res.cite_ref_centroid_distance),
            true,
        ),
        (
            "semantic_disruption",
            f64_vec_nan_to_null_array(res.semantic_disruption),
            true,
        ),
        (
            "citing_semantic_dispersion",
            f64_vec_nan_to_null_array(res.citing_semantic_dispersion),
            true,
        ),
        (
            "valid_ref_count",
            u32_vec_to_array(res.valid_ref_count),
            false,
        ),
        (
            "valid_cite_count",
            u32_vec_to_array(res.valid_cite_count),
            false,
        ),
    ])
}

/// Compute $O(L \cdot d)$ sliding-window semantic career pivot trajectories across authors.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pa_author_ids,
    pa_paper_ids,
    paper_ids,
    pub_years,
    emb_paper_ids,
    embeddings,
    *,
    previous_k = None,
    year_window = None,
    strict_prior_year = true,
))]
pub fn semantic_career_pivot(
    py: Python<'_>,
    pa_author_ids: AnyArray,
    pa_paper_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
    previous_k: Option<usize>,
    year_window: Option<i16>,
    strict_prior_year: bool,
) -> PyResult<PyTable> {
    let pa_a_arr = extract_array(pa_author_ids)?;
    let pa_p_arr = extract_array(pa_paper_ids)?;
    check_same_len(
        "pa_author_ids",
        pa_a_arr.len(),
        "pa_paper_ids",
        pa_p_arr.len(),
    )?;

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
    let mut author_interner = IdColumnInterner::new();

    let (p_nodes, y_vals) = intern_id_year_pairs(
        paper_ids,
        pub_years,
        &mut paper_interner,
        "paper_ids",
        "pub_years",
    )?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;

    let n_authors = author_interner.len();
    let n_papers = paper_interner.len();
    let dense_years = fill_dense_years(n_papers, &p_nodes, &y_vals);

    let cfg = SemanticPivotConfig {
        previous_k,
        year_window,
        strict_prior_year,
    };

    let per_author = py
        .detach(|| -> scisci_core::Result<_> {
            let (ap_off, ap_papers) = group_by_node(n_authors, &pa_a_nodes, &pa_p_nodes);
            with_extracted_embeddings!(&extracted_emb, |data, dim, mask| {
                core_semantic_career_pivot(&ap_off, &ap_papers, &dense_years, data, dim, mask, &cfg)
            })
        })
        .map_err(to_py_err)?;

    let total_rows: usize = per_author.iter().map(Vec::len).sum();
    let mut out_a = Vec::with_capacity(total_rows);
    let mut out_p = Vec::with_capacity(total_rows);
    let mut out_y = Vec::with_capacity(total_rows);
    let mut out_dist = Vec::with_capacity(total_rows);
    let mut out_cos = Vec::with_capacity(total_rows);
    let mut out_cnt = Vec::with_capacity(total_rows);
    for (a_idx, entries) in per_author.into_iter().enumerate() {
        let a_id = a_idx as NodeId;
        for e in entries {
            out_a.push(a_id);
            out_p.push(e.paper_id);
            out_y.push(e.year);
            out_dist.push(e.pivot_distance);
            out_cos.push(e.cosine_similarity);
            out_cnt.push(e.prior_valid_count);
        }
    }

    build_py_table(vec![
        ("author_id", author_interner.materialize(&out_a)?, false),
        ("paper_id", paper_interner.materialize(&out_p)?, false),
        ("year", i16_vec_to_array(out_y), false),
        ("pivot_distance", opt_f64_vec_to_array(out_dist), true),
        ("cosine_similarity", opt_f64_vec_to_array(out_cos), true),
        ("prior_valid_count", u32_vec_to_array(out_cnt), false),
    ])
}

/// Register embedding-space semantic metric bindings onto the `_core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(embedding_novelty, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_reference_distance, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_disruption, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_career_pivot, m)?)?;
    Ok(())
}
