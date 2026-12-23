//! Python Arrow bindings for field citation geometry, Rao-Stirling interdisciplinarity
//! (Gates et al. 2019), and research pivot scores (Hill et al. 2025).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::graph::MISSING_YEAR;
use scisci_core::metrics::{
    compute_item_idf_weights, field_citation_distance as core_field_citation_distance,
    field_citation_distance_temporal as core_field_citation_distance_temporal,
    field_citation_share as core_field_citation_share,
    field_citation_share_temporal as core_field_citation_share_temporal,
    field_citation_strength as core_field_citation_strength,
    field_citation_strength_temporal as core_field_citation_strength_temporal,
    field_citation_vectors, field_citation_vectors_temporal,
    pivot_score_weighted as core_pivot_score_weighted,
    rao_stirling_interdisciplinarity as core_rao_stirling_interdisciplinarity,
    rao_stirling_interdisciplinarity_temporal as core_rao_stirling_interdisciplinarity_temporal,
    CitationDirection, DistanceMetric, FieldDistanceMatrix, FieldNormMode, PivotConfig,
    PivotMetric,
};
use scisci_core::NodeId;

use crate::arrow_bridge::{
    build_py_table, extract_array, extract_f64_vec, f64_vec_to_array, group_by_node,
    i16_vec_to_array, opt_f64_vec_to_array, to_py_err, IdColumnInterner,
};
use crate::bindings::common::{
    check_same_len, extract_dense_years, extract_focus_csr, fill_dense_years, intern_id_year_pairs,
    parse_enum,
};

parse_enum!(
    parse_direction,
    CitationDirection,
    "direction",
    "'references' or 'citations'",
    {
        "references" => CitationDirection::References,
        "citations" => CitationDirection::Citations,
    }
);

parse_enum!(
    parse_field_norm_mode,
    FieldNormMode,
    "norm_mode",
    "'none', 'row', or 'col'",
    {
        "none" => FieldNormMode::None,
        "row" => FieldNormMode::Row,
        "col" => FieldNormMode::Col,
    }
);

parse_enum!(
    parse_distance_metric,
    DistanceMetric,
    "metric",
    "'cosine', 'euclidean', 'l1', or 'l2'",
    {
        "cosine" => DistanceMetric::Cosine,
        "euclidean" => DistanceMetric::Euclidean,
        "l1" => DistanceMetric::L1,
        "l2" => DistanceMetric::L2,
    }
);

parse_enum!(
    parse_pivot_metric,
    PivotMetric,
    "metric",
    "'cosine' or 'jaccard'",
    {
        "cosine" => PivotMetric::Cosine,
        "jaccard" => PivotMetric::Jaccard,
    }
);

struct FieldCitationInputs {
    paper_interner: IdColumnInterner,
    field_interner: IdColumnInterner,
    pf_p_nodes: Vec<NodeId>,
    pf_f_nodes: Vec<NodeId>,
    citing_nodes: Vec<NodeId>,
    cited_nodes: Vec<NodeId>,
    paper_years: Option<Vec<i16>>,
}

fn intern_field_citation_inputs(
    pf_paper_ids: AnyArray,
    pf_field_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
) -> PyResult<FieldCitationInputs> {
    let pf_p_arr = extract_array(pf_paper_ids)?;
    let pf_f_arr = extract_array(pf_field_ids)?;
    check_same_len(
        "pf_paper_ids",
        pf_p_arr.len(),
        "pf_field_ids",
        pf_f_arr.len(),
    )?;
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let mut paper_interner = IdColumnInterner::new();
    let mut field_interner = IdColumnInterner::new();
    let pf_p_nodes = paper_interner.intern_array(pf_p_arr.as_ref(), "pf_paper_ids")?;
    let pf_f_nodes = field_interner.intern_array(pf_f_arr.as_ref(), "pf_field_ids")?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let paper_years = extract_dense_years(
        paper_ids,
        pub_years,
        None,
        &mut paper_interner,
        "paper_ids",
        "pub_years",
    )?;

    Ok(FieldCitationInputs {
        paper_interner,
        field_interner,
        pf_p_nodes,
        pf_f_nodes,
        citing_nodes,
        cited_nodes,
        paper_years,
    })
}

fn filter_edges_with_valid_source_year(
    citing: &[NodeId],
    cited: &[NodeId],
    paper_years: &[i16],
    direction: CitationDirection,
) -> (Vec<NodeId>, Vec<NodeId>) {
    let mut out_citing = Vec::with_capacity(citing.len());
    let mut out_cited = Vec::with_capacity(cited.len());
    for (&u, &v) in citing.iter().zip(cited.iter()) {
        let src = match direction {
            CitationDirection::References => u as usize,
            CitationDirection::Citations => v as usize,
        };
        if src < paper_years.len() && paper_years[src] != MISSING_YEAR {
            out_citing.push(u);
            out_cited.push(v);
        }
    }
    (out_citing, out_cited)
}

fn build_field_pair_table(
    field_interner: &IdColumnInterner,
    years: Option<Vec<i16>>,
    src_fields: &[NodeId],
    dst_fields: &[NodeId],
    values: Vec<f64>,
    val_col_name: &str,
) -> PyResult<PyTable> {
    let s_arr = field_interner.materialize(src_fields)?;
    let t_arr = field_interner.materialize(dst_fields)?;
    let mut cols = Vec::with_capacity(4);
    if let Some(y) = years {
        cols.push(("year", i16_vec_to_array(y), false));
    }
    cols.push(("source_field_id", s_arr, false));
    cols.push(("target_field_id", t_arr, false));
    cols.push((val_col_name, f64_vec_to_array(values), false));
    build_py_table(cols)
}

/// Compute static or temporal directed field-to-field citation shares.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pf_paper_ids,
    pf_field_ids,
    citing_paper_ids,
    cited_paper_ids,
    *,
    direction = "references",
    fractional_fields = true,
    norm_mode = "row",
    paper_ids = None,
    pub_years = None,
))]
pub fn field_citation_share(
    py: Python<'_>,
    pf_paper_ids: AnyArray,
    pf_field_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    direction: &str,
    fractional_fields: bool,
    norm_mode: &str,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
) -> PyResult<PyTable> {
    let dir = parse_direction(direction)?;
    let norm = parse_field_norm_mode(norm_mode)?;
    let inputs = intern_field_citation_inputs(
        pf_paper_ids,
        pf_field_ids,
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
    )?;
    let n_papers = inputs.paper_interner.len();
    let n_fields = inputs.field_interner.len();

    if let Some(years) = inputs.paper_years {
        let entries = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                let (f_citing, f_cited) = filter_edges_with_valid_source_year(
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    &years,
                    dir,
                );
                core_field_citation_share_temporal(
                    n_fields,
                    &years,
                    &pf_off,
                    &pf_fields,
                    &f_citing,
                    &f_cited,
                    dir,
                    fractional_fields,
                    norm,
                )
            })
            .map_err(to_py_err)?;

        let mut out_y = Vec::with_capacity(entries.len());
        let mut out_s = Vec::with_capacity(entries.len());
        let mut out_t = Vec::with_capacity(entries.len());
        let mut out_v = Vec::with_capacity(entries.len());
        for e in entries {
            out_y.push(e.year);
            out_s.push(e.source_field);
            out_t.push(e.target_field);
            out_v.push(e.value);
        }
        build_field_pair_table(
            &inputs.field_interner,
            Some(out_y),
            &out_s,
            &out_t,
            out_v,
            "share",
        )
    } else {
        let entries = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                core_field_citation_share(
                    n_fields,
                    &pf_off,
                    &pf_fields,
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    dir,
                    fractional_fields,
                    norm,
                )
            })
            .map_err(to_py_err)?;

        let mut out_s = Vec::with_capacity(entries.len());
        let mut out_t = Vec::with_capacity(entries.len());
        let mut out_v = Vec::with_capacity(entries.len());
        for e in entries {
            out_s.push(e.source_field);
            out_t.push(e.target_field);
            out_v.push(e.value);
        }
        build_field_pair_table(&inputs.field_interner, None, &out_s, &out_t, out_v, "share")
    }
}

/// Compute static or temporal field-to-field citation strength normalized by baseline field sizes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pf_paper_ids,
    pf_field_ids,
    citing_paper_ids,
    cited_paper_ids,
    paper_ids,
    pub_years,
    *,
    direction = "references",
    fractional_fields = true,
    baseline_year = None,
    norm_mode = None,
    temporal = false,
))]
pub fn field_citation_strength(
    py: Python<'_>,
    pf_paper_ids: AnyArray,
    pf_field_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    direction: &str,
    fractional_fields: bool,
    baseline_year: Option<i16>,
    norm_mode: Option<&str>,
    temporal: bool,
) -> PyResult<PyTable> {
    let dir = parse_direction(direction)?;
    let norm = norm_mode.map(parse_field_norm_mode).transpose()?;
    let min_year = baseline_year.map_or(MISSING_YEAR + 1, |y| y.max(MISSING_YEAR + 1));
    let inputs = intern_field_citation_inputs(
        pf_paper_ids,
        pf_field_ids,
        citing_paper_ids,
        cited_paper_ids,
        Some(paper_ids),
        Some(pub_years),
    )?;
    let n_papers = inputs.paper_interner.len();
    let n_fields = inputs.field_interner.len();
    let years = inputs.paper_years.expect("pub_years provided");

    if temporal {
        let entries = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                let (f_citing, f_cited) = filter_edges_with_valid_source_year(
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    &years,
                    dir,
                );
                core_field_citation_strength_temporal(
                    n_fields,
                    &years,
                    &pf_off,
                    &pf_fields,
                    &f_citing,
                    &f_cited,
                    dir,
                    fractional_fields,
                    min_year,
                    norm,
                )
            })
            .map_err(to_py_err)?;

        let mut out_y = Vec::with_capacity(entries.len());
        let mut out_s = Vec::with_capacity(entries.len());
        let mut out_t = Vec::with_capacity(entries.len());
        let mut out_v = Vec::with_capacity(entries.len());
        for e in entries {
            out_y.push(e.year);
            out_s.push(e.source_field);
            out_t.push(e.target_field);
            out_v.push(e.value);
        }
        build_field_pair_table(
            &inputs.field_interner,
            Some(out_y),
            &out_s,
            &out_t,
            out_v,
            "strength",
        )
    } else {
        let entries = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                core_field_citation_strength(
                    n_fields,
                    &years,
                    &pf_off,
                    &pf_fields,
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    dir,
                    fractional_fields,
                    min_year,
                    norm,
                )
            })
            .map_err(to_py_err)?;

        let mut out_s = Vec::with_capacity(entries.len());
        let mut out_t = Vec::with_capacity(entries.len());
        let mut out_v = Vec::with_capacity(entries.len());
        for e in entries {
            out_s.push(e.source_field);
            out_t.push(e.target_field);
            out_v.push(e.value);
        }
        build_field_pair_table(
            &inputs.field_interner,
            None,
            &out_s,
            &out_t,
            out_v,
            "strength",
        )
    }
}

/// Compute static or temporal pairwise field citation distances (upper triangle `i < j`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pf_paper_ids,
    pf_field_ids,
    citing_paper_ids,
    cited_paper_ids,
    *,
    direction = "references",
    fractional_fields = true,
    norm_mode = "none",
    metric = "cosine",
    paper_ids = None,
    pub_years = None,
))]
pub fn field_citation_distance(
    py: Python<'_>,
    pf_paper_ids: AnyArray,
    pf_field_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    direction: &str,
    fractional_fields: bool,
    norm_mode: &str,
    metric: &str,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
) -> PyResult<PyTable> {
    let dir = parse_direction(direction)?;
    let norm = parse_field_norm_mode(norm_mode)?;
    let dist_metric = parse_distance_metric(metric)?;
    let inputs = intern_field_citation_inputs(
        pf_paper_ids,
        pf_field_ids,
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
    )?;
    let n_papers = inputs.paper_interner.len();
    let n_fields = inputs.field_interner.len();

    if let Some(years) = inputs.paper_years {
        let (out_y, out_i, out_j, out_d) = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                let (f_citing, f_cited) = filter_edges_with_valid_source_year(
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    &years,
                    dir,
                );
                let mats = field_citation_vectors_temporal(
                    n_fields,
                    &years,
                    &pf_off,
                    &pf_fields,
                    &f_citing,
                    &f_cited,
                    dir,
                    fractional_fields,
                    norm,
                )?;
                let dmats = core_field_citation_distance_temporal(&mats, dist_metric);
                let mut y_vec = Vec::new();
                let mut i_vec = Vec::new();
                let mut j_vec = Vec::new();
                let mut d_vec = Vec::new();
                for (yr, dmat) in dmats {
                    for entry in dmat.upper_triangle_entries() {
                        y_vec.push(yr);
                        i_vec.push(entry.i_field);
                        j_vec.push(entry.j_field);
                        d_vec.push(entry.distance);
                    }
                }
                Ok((y_vec, i_vec, j_vec, d_vec))
            })
            .map_err(to_py_err)?;

        let i_arr = inputs.field_interner.materialize(&out_i)?;
        let j_arr = inputs.field_interner.materialize(&out_j)?;
        build_py_table(vec![
            ("year", i16_vec_to_array(out_y), false),
            ("i_field_id", i_arr, false),
            ("j_field_id", j_arr, false),
            ("distance", f64_vec_to_array(out_d), false),
        ])
    } else {
        let (out_i, out_j, out_d) = py
            .detach(|| -> scisci_core::Result<_> {
                let (pf_off, pf_fields) =
                    group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
                let mat = field_citation_vectors(
                    n_fields,
                    &pf_off,
                    &pf_fields,
                    &inputs.citing_nodes,
                    &inputs.cited_nodes,
                    dir,
                    fractional_fields,
                    norm,
                )?;
                let dmat = core_field_citation_distance(&mat, dist_metric);
                let entries = dmat.upper_triangle_entries();
                let mut i_vec = Vec::with_capacity(entries.len());
                let mut j_vec = Vec::with_capacity(entries.len());
                let mut d_vec = Vec::with_capacity(entries.len());
                for entry in entries {
                    i_vec.push(entry.i_field);
                    j_vec.push(entry.j_field);
                    d_vec.push(entry.distance);
                }
                Ok((i_vec, j_vec, d_vec))
            })
            .map_err(to_py_err)?;

        let i_arr = inputs.field_interner.materialize(&out_i)?;
        let j_arr = inputs.field_interner.materialize(&out_j)?;
        build_py_table(vec![
            ("i_field_id", i_arr, false),
            ("j_field_id", j_arr, false),
            ("distance", f64_vec_to_array(out_d), false),
        ])
    }
}

/// Compute static or temporal Rao-Stirling interdisciplinarity for focal papers,
/// supporting both `direction="references"` and `direction="citations"` (Gates et al. 2019).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pf_paper_ids,
    pf_field_ids,
    citing_paper_ids,
    cited_paper_ids,
    *,
    focus_paper_ids = None,
    direction = "references",
    fractional_fields = true,
    norm_mode = "none",
    metric = "cosine",
    paper_ids = None,
    pub_years = None,
    temporal = false,
    dist_i_field_ids = None,
    dist_j_field_ids = None,
    dist_values = None,
))]
pub fn rao_stirling_interdisciplinarity(
    py: Python<'_>,
    pf_paper_ids: AnyArray,
    pf_field_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    direction: &str,
    fractional_fields: bool,
    norm_mode: &str,
    metric: &str,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    temporal: bool,
    dist_i_field_ids: Option<AnyArray>,
    dist_j_field_ids: Option<AnyArray>,
    dist_values: Option<AnyArray>,
) -> PyResult<PyTable> {
    let dir = parse_direction(direction)?;
    let norm = parse_field_norm_mode(norm_mode)?;
    let dist_metric = parse_distance_metric(metric)?;

    let mut inputs = intern_field_citation_inputs(
        pf_paper_ids,
        pf_field_ids,
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
    )?;

    let focus_nodes: Vec<NodeId> = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            inputs
                .paper_interner
                .intern_array(f_arr.as_ref(), "focus_paper_ids")?
        }
        None => (0..inputs.paper_interner.len() as NodeId).collect(),
    };

    let custom_dist: Option<FieldDistanceMatrix> = match (
        dist_i_field_ids,
        dist_j_field_ids,
        dist_values,
    ) {
        (None, None, None) => None,
        (Some(di), Some(dj), Some(dv)) => {
            if temporal {
                return Err(PyValueError::new_err(
                    "custom static distance arrays cannot be combined with temporal=True",
                ));
            }
            let di_arr = extract_array(di)?;
            let dj_arr = extract_array(dj)?;
            let dv_arr = extract_array(dv)?;
            let dvals = extract_f64_vec(dv_arr.as_ref(), "dist_values")?;
            if di_arr.len() != dj_arr.len() || di_arr.len() != dvals.len() {
                return Err(PyValueError::new_err(
                    "dist_i_field_ids, dist_j_field_ids, and dist_values must have identical lengths",
                ));
            }
            let i_nodes = inputs
                .field_interner
                .intern_array(di_arr.as_ref(), "dist_i_field_ids")?;
            let j_nodes = inputs
                .field_interner
                .intern_array(dj_arr.as_ref(), "dist_j_field_ids")?;
            let f = inputs.field_interner.len();
            let mut dense = vec![0.0_f64; f * f];
            for ((&a, &b), &d) in i_nodes.iter().zip(j_nodes.iter()).zip(dvals.iter()) {
                let au = a as usize;
                let bu = b as usize;
                dense[au * f + bu] = d;
                dense[bu * f + au] = d;
            }
            Some(FieldDistanceMatrix::from_dense(f, dense).map_err(to_py_err)?)
        }
        _ => {
            return Err(PyValueError::new_err(
                "dist_i_field_ids, dist_j_field_ids, and dist_values must all be provided together",
            ));
        }
    };

    let n_papers = inputs.paper_interner.len();
    let n_fields = inputs.field_interner.len();

    let scores = if temporal {
        let mut years = inputs.paper_years.ok_or_else(|| {
            PyValueError::new_err("paper_ids and pub_years are required when temporal=True")
        })?;
        if years.len() < n_papers {
            years.resize(n_papers, MISSING_YEAR);
        }
        let focus_years: Vec<i16> = focus_nodes.iter().map(|&p| years[p as usize]).collect();

        py.detach(|| -> scisci_core::Result<_> {
            let (pf_off, pf_fields) =
                group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
            let (f_citing, f_cited) = filter_edges_with_valid_source_year(
                &inputs.citing_nodes,
                &inputs.cited_nodes,
                &years,
                dir,
            );
            let mats = field_citation_vectors_temporal(
                n_fields,
                &years,
                &pf_off,
                &pf_fields,
                &f_citing,
                &f_cited,
                dir,
                fractional_fields,
                norm,
            )?;
            let dmats = core_field_citation_distance_temporal(&mats, dist_metric);
            let (src_side, dst_side) = match dir {
                CitationDirection::References => (&inputs.citing_nodes, &inputs.cited_nodes),
                CitationDirection::Citations => (&inputs.cited_nodes, &inputs.citing_nodes),
            };
            let (ft_off, ft_targets) =
                extract_focus_csr(n_papers, src_side, dst_side, &focus_nodes);
            core_rao_stirling_interdisciplinarity_temporal(
                &focus_years,
                &ft_off,
                &ft_targets,
                &pf_off,
                &pf_fields,
                fractional_fields,
                &dmats,
            )
        })
        .map_err(to_py_err)?
    } else {
        py.detach(|| -> scisci_core::Result<_> {
            let (pf_off, pf_fields) =
                group_by_node(n_papers, &inputs.pf_p_nodes, &inputs.pf_f_nodes);
            let dmat = match custom_dist {
                Some(d) => d,
                None => {
                    let mat = field_citation_vectors(
                        n_fields,
                        &pf_off,
                        &pf_fields,
                        &inputs.citing_nodes,
                        &inputs.cited_nodes,
                        dir,
                        fractional_fields,
                        norm,
                    )?;
                    core_field_citation_distance(&mat, dist_metric)
                }
            };
            let (src_side, dst_side) = match dir {
                CitationDirection::References => (&inputs.citing_nodes, &inputs.cited_nodes),
                CitationDirection::Citations => (&inputs.cited_nodes, &inputs.citing_nodes),
            };
            let (ft_off, ft_targets) =
                extract_focus_csr(n_papers, src_side, dst_side, &focus_nodes);
            core_rao_stirling_interdisciplinarity(
                &ft_off,
                &ft_targets,
                &pf_off,
                &pf_fields,
                fractional_fields,
                &dmat,
            )
        })
        .map_err(to_py_err)?
    };

    let pids_arr = inputs.paper_interner.materialize(&focus_nodes)?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("rao_stirling", opt_f64_vec_to_array(scores), true),
    ])
}

/// Compute Hill et al. (2025 *Nature*) research pivot scores (`cosine` or `jaccard`, optional
/// corpus IDF weights or custom per-item weights, `previous_k`, `year_window`, `strict_prior_year`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pa_author_ids,
    pa_paper_ids,
    paper_ids,
    pub_years,
    pi_paper_ids,
    pi_item_ids,
    *,
    metric = "cosine",
    previous_k = None,
    year_window = None,
    strict_prior_year = false,
    use_idf = false,
    idf_smooth = true,
    weight_item_ids = None,
    item_weights = None,
))]
pub fn pivot_score(
    py: Python<'_>,
    pa_author_ids: AnyArray,
    pa_paper_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    pi_paper_ids: AnyArray,
    pi_item_ids: AnyArray,
    metric: &str,
    previous_k: Option<usize>,
    year_window: Option<i16>,
    strict_prior_year: bool,
    use_idf: bool,
    idf_smooth: bool,
    weight_item_ids: Option<AnyArray>,
    item_weights: Option<AnyArray>,
) -> PyResult<PyTable> {
    let pivot_metric = parse_pivot_metric(metric)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    let pa_p_arr = extract_array(pa_paper_ids)?;
    check_same_len(
        "pa_author_ids",
        pa_a_arr.len(),
        "pa_paper_ids",
        pa_p_arr.len(),
    )?;
    let pi_p_arr = extract_array(pi_paper_ids)?;
    let pi_i_arr = extract_array(pi_item_ids)?;
    check_same_len(
        "pi_paper_ids",
        pi_p_arr.len(),
        "pi_item_ids",
        pi_i_arr.len(),
    )?;

    let mut author_interner = IdColumnInterner::new();
    let mut paper_interner = IdColumnInterner::new();
    let mut item_interner = IdColumnInterner::new();

    let (p_nodes, y_vals) = intern_id_year_pairs(
        paper_ids,
        pub_years,
        &mut paper_interner,
        "paper_ids",
        "pub_years",
    )?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pi_p_nodes = paper_interner.intern_array(pi_p_arr.as_ref(), "pi_paper_ids")?;
    let pi_i_nodes = item_interner.intern_array(pi_i_arr.as_ref(), "pi_item_ids")?;

    let custom_weights: Option<Vec<f64>> = match (weight_item_ids, item_weights) {
        (None, None) => None,
        (Some(wi), Some(wv)) => {
            let wi_arr = extract_array(wi)?;
            let wv_arr = extract_array(wv)?;
            let vals = extract_f64_vec(wv_arr.as_ref(), "item_weights")?;
            check_same_len("weight_item_ids", wi_arr.len(), "item_weights", vals.len())?;
            let w_nodes = item_interner.intern_array(wi_arr.as_ref(), "weight_item_ids")?;
            let mut dense = vec![0.0_f64; item_interner.len()];
            for (&item, &w) in w_nodes.iter().zip(vals.iter()) {
                dense[item as usize] = w;
            }
            Some(dense)
        }
        _ => {
            return Err(PyValueError::new_err(
                "weight_item_ids and item_weights must both be provided together",
            ));
        }
    };

    let n_authors = author_interner.len();
    let n_papers = paper_interner.len();
    let n_items = item_interner.len();
    let dense_years = fill_dense_years(n_papers, &p_nodes, &y_vals);

    let mut valid_pa_a = Vec::with_capacity(pa_a_nodes.len());
    let mut valid_pa_p = Vec::with_capacity(pa_p_nodes.len());
    for (&a, &p) in pa_a_nodes.iter().zip(pa_p_nodes.iter()) {
        if dense_years[p as usize] != MISSING_YEAR {
            valid_pa_a.push(a);
            valid_pa_p.push(p);
        }
    }

    let cfg = PivotConfig {
        previous_k,
        year_window,
        strict_prior_year,
        metric: pivot_metric,
    };

    let per_author = py
        .detach(|| -> scisci_core::Result<_> {
            let (ap_off, ap_papers) = group_by_node(n_authors, &valid_pa_a, &valid_pa_p);
            let (pi_off, pi_items) = group_by_node(n_papers, &pi_p_nodes, &pi_i_nodes);
            let weights_vec = match custom_weights {
                Some(w) => Some(w),
                None if use_idf => Some(compute_item_idf_weights(
                    &pi_off, &pi_items, n_items, idf_smooth,
                )?),
                None => None,
            };
            core_pivot_score_weighted(
                &ap_off,
                &ap_papers,
                &dense_years,
                &pi_off,
                &pi_items,
                weights_vec.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let total_rows: usize = per_author.iter().map(Vec::len).sum();
    let mut out_a = Vec::with_capacity(total_rows);
    let mut out_p = Vec::with_capacity(total_rows);
    let mut out_y = Vec::with_capacity(total_rows);
    let mut out_piv = Vec::with_capacity(total_rows);
    let mut out_sim = Vec::with_capacity(total_rows);
    let mut out_cos = Vec::with_capacity(total_rows);
    for (a_idx, entries) in per_author.into_iter().enumerate() {
        let a_id = a_idx as NodeId;
        for e in entries {
            out_a.push(a_id);
            out_p.push(e.paper_id);
            out_y.push(e.year);
            out_piv.push(e.pivot_score);
            out_sim.push(e.similarity);
            out_cos.push(e.cosine_similarity);
        }
    }

    let a_arr = author_interner.materialize(&out_a)?;
    let p_arr = paper_interner.materialize(&out_p)?;
    build_py_table(vec![
        ("author_id", a_arr, false),
        ("paper_id", p_arr, false),
        ("year", i16_vec_to_array(out_y), false),
        ("pivot_score", opt_f64_vec_to_array(out_piv), true),
        ("similarity", opt_f64_vec_to_array(out_sim), true),
        ("cosine_similarity", opt_f64_vec_to_array(out_cos), true),
    ])
}

/// Register diversity, field geometry, Rao-Stirling, and pivot metric bindings.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(field_citation_share, m)?)?;
    m.add_function(wrap_pyfunction!(field_citation_strength, m)?)?;
    m.add_function(wrap_pyfunction!(field_citation_distance, m)?)?;
    m.add_function(wrap_pyfunction!(rao_stirling_interdisciplinarity, m)?)?;
    m.add_function(wrap_pyfunction!(pivot_score, m)?)?;
    Ok(())
}
