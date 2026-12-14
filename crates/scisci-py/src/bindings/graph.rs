//! Python Arrow bindings for `scisci_core::graph` network construction and analysis kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::{PyArray, PyTable};
use scisci_core::graph::{
    citation_network, citation_network_temporal, clustering_coefficient_with_config,
    connected_components as core_connected_components,
    connected_components_weighted as core_connected_components_weighted,
    extract_multiscale_backbone as core_extract_multiscale_backbone,
    k_core_decomposition as core_k_core_decomposition,
    largest_connected_component as core_largest_connected_component,
    largest_connected_component_weighted as core_largest_connected_component_weighted, louvain,
    louvain_unweighted, project_cols, project_cols_temporal_by_col_year,
    project_cols_temporal_by_row_year, project_rows, project_rows_temporal_by_col_year,
    project_rows_temporal_by_row_year,
    schubert_glanzel_normalization as core_schubert_glanzel_normalization,
    sparse_eigenvector_centrality as core_sparse_eigenvector_centrality,
    sparse_eigenvector_centrality_unweighted, sparse_pagerank as core_sparse_pagerank,
    sparse_pagerank_unweighted, structural_holes as core_structural_holes,
    structural_holes_unweighted, threshold_network as core_threshold_network, BackboneConfig,
    BipartiteGraph, CitationFocusConstraint, CitationNetworkConfig, ClusteringConfig,
    ConnectionMode, CsrGraph, EigenvectorConfig, FocusConstraint, LouvainConfig, PageRankConfig,
    ProjectionConfig, ProjectionWeighting, WeightedCsr, MISSING_YEAR,
};
use scisci_core::NodeId;

use crate::arrow_bridge::{
    build_py_table, extract_array, extract_f64_vec, extract_i16_nullable_as_missing,
    f64_vec_nan_to_null_array, f64_vec_to_array, i16_vec_to_array, to_py_err, u32_vec_to_array,
    u64_vec_to_array, IdColumnInterner,
};

fn parse_focus_constraint(s: &str) -> PyResult<FocusConstraint> {
    match s {
        "full" => Ok(FocusConstraint::Full),
        "subset" => Ok(FocusConstraint::Subset),
        "bridge" => Ok(FocusConstraint::Bridge),
        "ego" => Ok(FocusConstraint::Ego),
        "bridge_subset" => Ok(FocusConstraint::BridgeSubset),
        other => Err(PyValueError::new_err(format!(
            "invalid focus_constraint '{other}'; expected 'full', 'subset', 'bridge', 'ego', or 'bridge_subset'"
        ))),
    }
}

fn parse_projection_weighting(s: &str) -> PyResult<ProjectionWeighting> {
    match s {
        "count" => Ok(ProjectionWeighting::Count),
        "newman" | "newman_fractional" => Ok(ProjectionWeighting::NewmanFractional),
        "inverse_degree" => Ok(ProjectionWeighting::InverseDegree),
        other => Err(PyValueError::new_err(format!(
            "invalid weighting '{other}'; expected 'count', 'newman', 'newman_fractional', or 'inverse_degree'"
        ))),
    }
}

fn parse_citation_focus_constraint(s: &str) -> PyResult<CitationFocusConstraint> {
    match s {
        "full" => Ok(CitationFocusConstraint::Full),
        "induced" => Ok(CitationFocusConstraint::Induced),
        "citing" => Ok(CitationFocusConstraint::Citing),
        "cited" => Ok(CitationFocusConstraint::Cited),
        "ego" => Ok(CitationFocusConstraint::Ego),
        other => Err(PyValueError::new_err(format!(
            "invalid focus_constraint '{other}'; expected 'full', 'induced', 'citing', 'cited', or 'ego'"
        ))),
    }
}

fn parse_connection_mode(s: &str) -> PyResult<ConnectionMode> {
    match s {
        "weak" => Ok(ConnectionMode::Weak),
        "strong" => Ok(ConnectionMode::Strong),
        other => Err(PyValueError::new_err(format!(
            "invalid connection mode '{other}'; expected 'weak' or 'strong'"
        ))),
    }
}

fn extract_triplets_filtered(
    graph: &WeightedCsr,
    upper_triangle: bool,
) -> (Vec<NodeId>, Vec<NodeId>, Vec<f64>) {
    if !upper_triangle {
        return graph.to_triplets();
    }
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut weights = Vec::new();
    for u in 0..graph.num_rows() {
        let u_id = u as NodeId;
        for (v, w) in graph.row_entries(u_id) {
            if u_id <= v {
                rows.push(u_id);
                cols.push(v);
                weights.push(w);
            }
        }
    }
    (rows, cols, weights)
}

struct InternedEdgePair {
    interner: IdColumnInterner,
    explicit_nodes: Option<Vec<NodeId>>,
    src_nodes: Vec<NodeId>,
    dst_nodes: Vec<NodeId>,
}

fn intern_edge_pair(
    sources: AnyArray,
    targets: AnyArray,
    node_ids: Option<AnyArray>,
) -> PyResult<InternedEdgePair> {
    let mut interner = IdColumnInterner::new();
    let explicit_nodes = match node_ids {
        Some(n_arr) => {
            let arr = extract_array(n_arr)?;
            Some(interner.intern_array(arr.as_ref(), "node_ids")?)
        }
        None => None,
    };
    let src_arr = extract_array(sources)?;
    let dst_arr = extract_array(targets)?;
    if src_arr.len() != dst_arr.len() {
        return Err(PyValueError::new_err(format!(
            "sources length ({}) does not match targets length ({})",
            src_arr.len(),
            dst_arr.len()
        )));
    }
    let src_nodes = interner.intern_array(src_arr.as_ref(), "sources")?;
    let dst_nodes = interner.intern_array(dst_arr.as_ref(), "targets")?;
    Ok(InternedEdgePair {
        interner,
        explicit_nodes,
        src_nodes,
        dst_nodes,
    })
}

fn align_optional_node_vector(
    vec_input: Option<AnyArray>,
    explicit_nodes: Option<&[NodeId]>,
    num_nodes: usize,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let Some(raw) = vec_input else {
        return Ok(None);
    };
    let Some(node_map) = explicit_nodes else {
        return Err(PyValueError::new_err(format!(
            "node_ids must be provided when '{name}' vector is supplied"
        )));
    };
    let arr = extract_array(raw)?;
    let vals = extract_f64_vec(arr.as_ref(), name)?;
    if vals.len() != node_map.len() {
        return Err(PyValueError::new_err(format!(
            "'{name}' length ({}) does not match node_ids length ({})",
            vals.len(),
            node_map.len()
        )));
    }
    let mut dense = vec![0.0_f64; num_nodes];
    for (&node, &v) in node_map.iter().zip(vals.iter()) {
        dense[node as usize] = v;
    }
    Ok(Some(dense))
}

/// Project a bipartite graph (`coauthorship`, `cocitation`, `cociting`, or generic `rows`/`cols`)
/// statically or temporally by year.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    row_ids,
    col_ids,
    *,
    mode = "rows",
    weights = None,
    focus_ids = None,
    focus_constraint = "full",
    weighting = "count",
    remove_diagonal = true,
    max_bridge_degree = None,
    year_ids = None,
    years = None,
    temporal_by = "col",
    upper_triangle = false,
))]
pub fn project_bipartite(
    py: Python<'_>,
    row_ids: AnyArray,
    col_ids: AnyArray,
    mode: &str,
    weights: Option<AnyArray>,
    focus_ids: Option<AnyArray>,
    focus_constraint: &str,
    weighting: &str,
    remove_diagonal: bool,
    max_bridge_degree: Option<usize>,
    year_ids: Option<AnyArray>,
    years: Option<AnyArray>,
    temporal_by: &str,
    upper_triangle: bool,
) -> PyResult<PyTable> {
    let project_row_side = match mode {
        "rows" | "coauthorship" | "cocitation" => true,
        "cols" | "cociting" => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid mode '{other}'; expected 'rows', 'cols', 'coauthorship', 'cocitation', or 'cociting'"
            )));
        }
    };
    let constraint = parse_focus_constraint(focus_constraint)?;
    let weight_policy = parse_projection_weighting(weighting)?;
    let use_col_years = match temporal_by {
        "col" => true,
        "row" => false,
        "bridge" => project_row_side,
        "primary" => !project_row_side,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid temporal_by '{other}'; expected 'col', 'row', 'bridge', or 'primary'"
            )));
        }
    };

    let row_arr = extract_array(row_ids)?;
    let col_arr = extract_array(col_ids)?;
    if row_arr.len() != col_arr.len() {
        return Err(PyValueError::new_err(format!(
            "row_ids length ({}) does not match col_ids length ({})",
            row_arr.len(),
            col_arr.len()
        )));
    }
    let weight_vec = match weights {
        Some(w) => {
            let w_arr = extract_array(w)?;
            let vals = extract_f64_vec(w_arr.as_ref(), "weights")?;
            if vals.len() != row_arr.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    row_arr.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };

    let mut row_interner = IdColumnInterner::new();
    let mut col_interner = IdColumnInterner::new();
    let row_nodes = row_interner.intern_array(row_arr.as_ref(), "row_ids")?;
    let col_nodes = col_interner.intern_array(col_arr.as_ref(), "col_ids")?;

    let focus_nodes = match focus_ids {
        Some(f_arr) => {
            let arr = extract_array(f_arr)?;
            let focus_is_col = project_row_side == (constraint == FocusConstraint::BridgeSubset);
            let target_interner = if focus_is_col {
                &mut col_interner
            } else {
                &mut row_interner
            };
            Some(target_interner.intern_array(arr.as_ref(), "focus_ids")?)
        }
        None => None,
    };

    let dense_years: Option<Vec<i16>> = match (year_ids, years) {
        (Some(_), None) => {
            return Err(PyValueError::new_err("year_ids provided without years"));
        }
        (None, None) => None,
        (Some(y_ids), Some(y_vals_any)) => {
            let y_ids_arr = extract_array(y_ids)?;
            let y_vals_arr = extract_array(y_vals_any)?;
            let y_vals = extract_i16_nullable_as_missing(y_vals_arr.as_ref(), "years")?;
            if y_ids_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(format!(
                    "year_ids length ({}) does not match years length ({})",
                    y_ids_arr.len(),
                    y_vals.len()
                )));
            }
            let target_interner = if use_col_years {
                &mut col_interner
            } else {
                &mut row_interner
            };
            let y_nodes = target_interner.intern_array(y_ids_arr.as_ref(), "year_ids")?;
            let mut dense = vec![MISSING_YEAR; target_interner.len()];
            for (&node, &yr) in y_nodes.iter().zip(y_vals.iter()) {
                if yr != MISSING_YEAR {
                    dense[node as usize] = yr;
                }
            }
            Some(dense)
        }
        (None, Some(y_vals_any)) => {
            let y_vals_arr = extract_array(y_vals_any)?;
            let y_vals = extract_i16_nullable_as_missing(y_vals_arr.as_ref(), "years")?;
            if y_vals.len() != row_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "years length ({}) does not match edge count ({}); pass year_ids for node-level years",
                    y_vals.len(),
                    row_nodes.len()
                )));
            }
            let (target_len, edge_nodes) = if use_col_years {
                (col_interner.len(), &col_nodes)
            } else {
                (row_interner.len(), &row_nodes)
            };
            let mut dense = vec![MISSING_YEAR; target_len];
            for (&node, &yr) in edge_nodes.iter().zip(y_vals.iter()) {
                if yr != MISSING_YEAR {
                    dense[node as usize] = yr;
                }
            }
            Some(dense)
        }
    };

    let n_rows = row_interner.len();
    let n_cols = col_interner.len();
    let primary_interner = if project_row_side {
        &row_interner
    } else {
        &col_interner
    };

    if let Some(node_years) = dense_years {
        let (out_years, out_src, out_dst, out_w) = py
            .detach(|| -> scisci_core::Result<_> {
                let bp = match weight_vec.as_deref() {
                    Some(w) => BipartiteGraph::from_weighted_edges(
                        n_rows, n_cols, &row_nodes, &col_nodes, w,
                    )?,
                    None => BipartiteGraph::from_unweighted_edges(
                        n_rows, n_cols, &row_nodes, &col_nodes,
                    )?,
                };
                let cfg = ProjectionConfig {
                    focus_nodes: focus_nodes.as_deref(),
                    focus_constraint: constraint,
                    remove_diagonal,
                    weighting: weight_policy,
                    max_bridge_degree,
                };
                let slices = match (project_row_side, use_col_years) {
                    (true, true) => project_rows_temporal_by_col_year(&bp, &node_years, &cfg)?,
                    (true, false) => project_rows_temporal_by_row_year(&bp, &node_years, &cfg)?,
                    (false, true) => project_cols_temporal_by_col_year(&bp, &node_years, &cfg)?,
                    (false, false) => project_cols_temporal_by_row_year(&bp, &node_years, &cfg)?,
                };
                let mut years_out = Vec::new();
                let mut src_out = Vec::new();
                let mut dst_out = Vec::new();
                let mut w_out = Vec::new();
                for slice in slices {
                    let (r, c, w) = extract_triplets_filtered(&slice.graph, upper_triangle);
                    years_out.resize(years_out.len() + r.len(), slice.year);
                    src_out.extend(r);
                    dst_out.extend(c);
                    w_out.extend(w);
                }
                Ok((years_out, src_out, dst_out, w_out))
            })
            .map_err(to_py_err)?;

        let src_arr = primary_interner.materialize(&out_src)?;
        let dst_arr = primary_interner.materialize(&out_dst)?;
        build_py_table(vec![
            ("year", i16_vec_to_array(out_years), false),
            ("source", src_arr, false),
            ("target", dst_arr, false),
            ("weight", f64_vec_to_array(out_w), false),
        ])
    } else {
        let (out_src, out_dst, out_w) = py
            .detach(|| -> scisci_core::Result<_> {
                let bp = match weight_vec.as_deref() {
                    Some(w) => BipartiteGraph::from_weighted_edges(
                        n_rows, n_cols, &row_nodes, &col_nodes, w,
                    )?,
                    None => BipartiteGraph::from_unweighted_edges(
                        n_rows, n_cols, &row_nodes, &col_nodes,
                    )?,
                };
                let cfg = ProjectionConfig {
                    focus_nodes: focus_nodes.as_deref(),
                    focus_constraint: constraint,
                    remove_diagonal,
                    weighting: weight_policy,
                    max_bridge_degree,
                };
                let net = if project_row_side {
                    project_rows(&bp, &cfg)?
                } else {
                    project_cols(&bp, &cfg)?
                };
                Ok(extract_triplets_filtered(&net, upper_triangle))
            })
            .map_err(to_py_err)?;

        let src_arr = primary_interner.materialize(&out_src)?;
        let dst_arr = primary_interner.materialize(&out_dst)?;
        build_py_table(vec![
            ("source", src_arr, false),
            ("target", dst_arr, false),
            ("weight", f64_vec_to_array(out_w), false),
        ])
    }
}

/// Extract a filtered static or temporal directed citation subgraph (`citing -> cited`),
/// optionally filtering by focus papers or author self-citations.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    *,
    focus_paper_ids = None,
    focus_constraint = "full",
    remove_self_loops = true,
    remove_author_self_citations = false,
    pa_paper_ids = None,
    pa_author_ids = None,
    paper_ids = None,
    pub_years = None,
))]
pub fn citation_subgraph(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    focus_constraint: &str,
    remove_self_loops: bool,
    remove_author_self_citations: bool,
    pa_paper_ids: Option<AnyArray>,
    pa_author_ids: Option<AnyArray>,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
) -> PyResult<PyTable> {
    let constraint = parse_citation_focus_constraint(focus_constraint)?;
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(format!(
            "citing_paper_ids length ({}) does not match cited_paper_ids length ({})",
            citing_arr.len(),
            cited_arr.len()
        )));
    }

    let mut paper_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let arr = extract_array(f)?;
            Some(paper_interner.intern_array(arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let pa_data: Option<(Vec<NodeId>, Vec<NodeId>, usize)> = if remove_author_self_citations {
        let (Some(pa_p), Some(pa_a)) = (pa_paper_ids, pa_author_ids) else {
            return Err(PyValueError::new_err(
                "pa_paper_ids and pa_author_ids are required when remove_author_self_citations=True",
            ));
        };
        let pa_p_arr = extract_array(pa_p)?;
        let pa_a_arr = extract_array(pa_a)?;
        if pa_p_arr.len() != pa_a_arr.len() {
            return Err(PyValueError::new_err(format!(
                "pa_paper_ids length ({}) does not match pa_author_ids length ({})",
                pa_p_arr.len(),
                pa_a_arr.len()
            )));
        }
        let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
        let mut author_interner = IdColumnInterner::new();
        let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
        Some((pa_p_nodes, pa_a_nodes, author_interner.len()))
    } else {
        None
    };

    let dense_years: Option<Vec<i16>> = match (paper_ids, pub_years) {
        (Some(_), None) => {
            return Err(PyValueError::new_err(
                "paper_ids provided without pub_years",
            ));
        }
        (None, None) => None,
        (Some(p_ids), Some(p_yrs)) => {
            let p_ids_arr = extract_array(p_ids)?;
            let p_yrs_arr = extract_array(p_yrs)?;
            let y_vals = extract_i16_nullable_as_missing(p_yrs_arr.as_ref(), "pub_years")?;
            if p_ids_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(format!(
                    "paper_ids length ({}) does not match pub_years length ({})",
                    p_ids_arr.len(),
                    y_vals.len()
                )));
            }
            let p_nodes = paper_interner.intern_array(p_ids_arr.as_ref(), "paper_ids")?;
            let mut dense = vec![MISSING_YEAR; paper_interner.len()];
            for (&node, &yr) in p_nodes.iter().zip(y_vals.iter()) {
                if yr != MISSING_YEAR {
                    dense[node as usize] = yr;
                }
            }
            Some(dense)
        }
        (None, Some(p_yrs)) => {
            let p_yrs_arr = extract_array(p_yrs)?;
            let y_vals = extract_i16_nullable_as_missing(p_yrs_arr.as_ref(), "pub_years")?;
            if y_vals.len() != citing_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "pub_years length ({}) does not match edge count ({}); pass paper_ids for paper-level years",
                    y_vals.len(),
                    citing_nodes.len()
                )));
            }
            let mut dense = vec![MISSING_YEAR; paper_interner.len()];
            for (&u, &yr) in citing_nodes.iter().zip(y_vals.iter()) {
                if yr != MISSING_YEAR {
                    dense[u as usize] = yr;
                }
            }
            Some(dense)
        }
    };

    let n_papers = paper_interner.len();

    if let Some(mut paper_years) = dense_years {
        if paper_years.len() < n_papers {
            paper_years.resize(n_papers, MISSING_YEAR);
        }
        let (out_years, out_src, out_dst) = py
            .detach(|| -> scisci_core::Result<_> {
                let pa_csr = match pa_data.as_ref() {
                    Some((pp, pa, n_auth)) => Some(CsrGraph::from_rectangular_edges(
                        n_papers, *n_auth, pp, pa, false,
                    )?),
                    None => None,
                };
                let cfg = CitationNetworkConfig {
                    focus_nodes: focus_nodes.as_deref(),
                    focus_constraint: constraint,
                    remove_self_loops,
                    paper_authors: pa_csr.as_ref(),
                    remove_author_self_citations,
                };
                let slices = citation_network_temporal(
                    n_papers,
                    &citing_nodes,
                    &cited_nodes,
                    &paper_years,
                    &cfg,
                )?;
                let mut y_out = Vec::new();
                let mut s_out = Vec::new();
                let mut t_out = Vec::new();
                for slice in slices {
                    let (s, t) = slice.graph.to_edge_lists();
                    y_out.resize(y_out.len() + s.len(), slice.year);
                    s_out.extend(s);
                    t_out.extend(t);
                }
                Ok((y_out, s_out, t_out))
            })
            .map_err(to_py_err)?;

        let src_arr = paper_interner.materialize(&out_src)?;
        let dst_arr = paper_interner.materialize(&out_dst)?;
        build_py_table(vec![
            ("year", i16_vec_to_array(out_years), false),
            ("citing_paper_id", src_arr, false),
            ("cited_paper_id", dst_arr, false),
        ])
    } else {
        let (out_src, out_dst) = py
            .detach(|| -> scisci_core::Result<_> {
                let pa_csr = match pa_data.as_ref() {
                    Some((pp, pa, n_auth)) => Some(CsrGraph::from_rectangular_edges(
                        n_papers, *n_auth, pp, pa, false,
                    )?),
                    None => None,
                };
                let cfg = CitationNetworkConfig {
                    focus_nodes: focus_nodes.as_deref(),
                    focus_constraint: constraint,
                    remove_self_loops,
                    paper_authors: pa_csr.as_ref(),
                    remove_author_self_citations,
                };
                let g = citation_network(n_papers, &citing_nodes, &cited_nodes, &cfg)?;
                Ok(g.to_edge_lists())
            })
            .map_err(to_py_err)?;

        let src_arr = paper_interner.materialize(&out_src)?;
        let dst_arr = paper_interner.materialize(&out_dst)?;
        build_py_table(vec![
            ("citing_paper_id", src_arr, false),
            ("cited_paper_id", dst_arr, false),
        ])
    }
}

/// Extract the Serrano, Boguna & Vespignani (2009) multiscale disparity backbone of a weighted graph.
#[pyfunction]
#[pyo3(signature = (sources, targets, weights, *, alpha = 0.05, undirected = false, keep_degree1 = false))]
pub fn extract_multiscale_backbone(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: AnyArray,
    alpha: f64,
    undirected: bool,
    keep_degree1: bool,
) -> PyResult<PyTable> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, None)?;
    let w_arr = extract_array(weights)?;
    let w_vals = extract_f64_vec(w_arr.as_ref(), "weights")?;
    if w_vals.len() != src_nodes.len() {
        return Err(PyValueError::new_err(format!(
            "weights length ({}) does not match edge count ({})",
            w_vals.len(),
            src_nodes.len()
        )));
    }
    let n = interner.len();
    let cfg = BackboneConfig {
        alpha,
        undirected,
        keep_degree1,
    };

    let (out_src, out_dst, out_w) = py
        .detach(|| -> scisci_core::Result<_> {
            let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, &w_vals, false)?;
            let bb = core_extract_multiscale_backbone(&g, &cfg)?;
            Ok(bb.to_triplets())
        })
        .map_err(to_py_err)?;

    let src_arr = interner.materialize(&out_src)?;
    let dst_arr = interner.materialize(&out_dst)?;
    build_py_table(vec![
        ("source", src_arr, false),
        ("target", dst_arr, false),
        ("weight", f64_vec_to_array(out_w), false),
    ])
}

/// Apply Schubert & Glanzel (2006) sparse matrix normalization to a weighted network.
#[pyfunction]
#[pyo3(signature = (sources, targets, weights))]
pub fn schubert_glanzel_normalization(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: AnyArray,
) -> PyResult<PyTable> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, None)?;
    let w_arr = extract_array(weights)?;
    let w_vals = extract_f64_vec(w_arr.as_ref(), "weights")?;
    if w_vals.len() != src_nodes.len() {
        return Err(PyValueError::new_err(format!(
            "weights length ({}) does not match edge count ({})",
            w_vals.len(),
            src_nodes.len()
        )));
    }
    let n = interner.len();

    let (out_src, out_dst, out_w) = py
        .detach(|| -> scisci_core::Result<_> {
            let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, &w_vals, false)?;
            let norm = core_schubert_glanzel_normalization(&g);
            Ok(norm.to_triplets())
        })
        .map_err(to_py_err)?;

    let src_arr = interner.materialize(&out_src)?;
    let dst_arr = interner.materialize(&out_dst)?;
    build_py_table(vec![
        ("source", src_arr, false),
        ("target", dst_arr, false),
        ("weight", f64_vec_to_array(out_w), false),
    ])
}

/// Filter a weighted network by edge weight threshold (`w > threshold` or `w >= threshold`).
#[pyfunction]
#[pyo3(signature = (sources, targets, weights, *, threshold, inclusive = false))]
pub fn threshold_network(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: AnyArray,
    threshold: f64,
    inclusive: bool,
) -> PyResult<PyTable> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, None)?;
    let w_arr = extract_array(weights)?;
    let w_vals = extract_f64_vec(w_arr.as_ref(), "weights")?;
    if w_vals.len() != src_nodes.len() {
        return Err(PyValueError::new_err(format!(
            "weights length ({}) does not match edge count ({})",
            w_vals.len(),
            src_nodes.len()
        )));
    }
    let n = interner.len();

    let (out_src, out_dst, out_w) = py
        .detach(|| -> scisci_core::Result<_> {
            let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, &w_vals, false)?;
            let filt = core_threshold_network(&g, threshold, inclusive);
            Ok(filt.to_triplets())
        })
        .map_err(to_py_err)?;

    let src_arr = interner.materialize(&out_src)?;
    let dst_arr = interner.materialize(&out_dst)?;
    build_py_table(vec![
        ("source", src_arr, false),
        ("target", dst_arr, false),
        ("weight", f64_vec_to_array(out_w), false),
    ])
}

/// Compute sparse PageRank over a directed unweighted or weighted graph.
///
/// Returns `(table["node_id", "score"], {"converged": bool, "iterations": int})`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    sources,
    targets,
    *,
    weights = None,
    alpha = 0.85,
    max_iter = 100,
    tol = 1e-6,
    tol_scaled_by_n = false,
    node_ids = None,
    personalization = None,
    initialization = None,
    dangling = None,
))]
pub fn sparse_pagerank(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    tol_scaled_by_n: bool,
    node_ids: Option<AnyArray>,
    personalization: Option<AnyArray>,
    initialization: Option<AnyArray>,
    dangling: Option<AnyArray>,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let InternedEdgePair {
        interner,
        explicit_nodes,
        src_nodes,
        dst_nodes,
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();
    let pers = align_optional_node_vector(
        personalization,
        explicit_nodes.as_deref(),
        n,
        "personalization",
    )?;
    let init = align_optional_node_vector(
        initialization,
        explicit_nodes.as_deref(),
        n,
        "initialization",
    )?;
    let dang = align_optional_node_vector(dangling, explicit_nodes.as_deref(), n, "dangling")?;

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let cfg = PageRankConfig {
                alpha,
                max_iter,
                tol,
                tol_scaled_by_n,
                personalization: pers.as_deref(),
                initialization: init.as_deref(),
                dangling: dang.as_deref(),
            };
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    core_sparse_pagerank(&g, &cfg)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    sparse_pagerank_unweighted(&g, &cfg)
                }
            }
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        ("score", f64_vec_to_array(res.scores), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("converged", res.converged)?;
    meta.set_item("iterations", res.iterations)?;
    Ok((table, meta.unbind()))
}

/// Compute sparse eigenvector centrality (defaulting to shifted `(A + I)` power iteration).
///
/// Returns `(table["node_id", "score"], {"converged": bool, "iterations": int})`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    sources,
    targets,
    *,
    weights = None,
    max_iter = 100,
    tol = 1e-6,
    tol_scaled_by_n = false,
    shift = true,
    node_ids = None,
    initialization = None,
))]
pub fn sparse_eigenvector_centrality(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    max_iter: usize,
    tol: f64,
    tol_scaled_by_n: bool,
    shift: bool,
    node_ids: Option<AnyArray>,
    initialization: Option<AnyArray>,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let InternedEdgePair {
        interner,
        explicit_nodes,
        src_nodes,
        dst_nodes,
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();
    let init = align_optional_node_vector(
        initialization,
        explicit_nodes.as_deref(),
        n,
        "initialization",
    )?;

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let cfg = EigenvectorConfig {
                max_iter,
                tol,
                tol_scaled_by_n,
                shift,
                initialization: init.as_deref(),
            };
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    core_sparse_eigenvector_centrality(&g, &cfg)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    sparse_eigenvector_centrality_unweighted(&g, &cfg)
                }
            }
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        ("score", f64_vec_to_array(res.scores), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("converged", res.converged)?;
    meta.set_item("iterations", res.iterations)?;
    Ok((table, meta.unbind()))
}

/// Compute weakly or strongly connected components of a graph.
///
/// Returns `(table["node_id", "component_id"], {"num_components": int})`.
#[pyfunction]
#[pyo3(signature = (sources, targets, *, weights = None, node_ids = None, mode = "weak"))]
pub fn connected_components(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    node_ids: Option<AnyArray>,
    mode: &str,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let conn_mode = parse_connection_mode(mode)?;
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    core_connected_components_weighted(&g, conn_mode)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    core_connected_components(&g, conn_mode)
                }
            }
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        ("component_id", u32_vec_to_array(res.labels), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("num_components", res.num_components)?;
    Ok((table, meta.unbind()))
}

/// Return the node IDs belonging to the largest weakly or strongly connected component as an
/// Arrow [`PyArray`] preserving the original Arrow ID type.
#[pyfunction]
#[pyo3(signature = (sources, targets, *, weights = None, node_ids = None, mode = "weak"))]
pub fn largest_connected_component(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    node_ids: Option<AnyArray>,
    mode: &str,
) -> PyResult<PyArray> {
    let conn_mode = parse_connection_mode(mode)?;
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();

    let lcc = py
        .detach(|| -> scisci_core::Result<_> {
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    core_largest_connected_component_weighted(&g, conn_mode)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    core_largest_connected_component(&g, conn_mode)
                }
            }
        })
        .map_err(to_py_err)?;

    interner.materialize_py_array("node_id", &lcc)
}

/// Run deterministic iterative Louvain community detection.
///
/// Returns `(table["node_id", "community_id"], {"num_communities": int, "modularity": float, "levels": int})`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    sources,
    targets,
    *,
    weights = None,
    node_ids = None,
    resolution = 1.0,
    min_gain = 1e-7,
    max_iter_per_level = 100,
    max_levels = 50,
    seed = None,
))]
pub fn louvain_communities(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    node_ids: Option<AnyArray>,
    resolution: f64,
    min_gain: f64,
    max_iter_per_level: usize,
    max_levels: usize,
    seed: Option<u64>,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();
    let cfg = LouvainConfig {
        resolution,
        min_gain,
        max_iter_per_level,
        max_levels,
        seed,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    louvain(&g, &cfg)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    louvain_unweighted(&g, &cfg)
                }
            }
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        ("community_id", u32_vec_to_array(res.labels), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("num_communities", res.num_communities)?;
    meta.set_item("modularity", res.modularity)?;
    meta.set_item("levels", res.levels)?;
    Ok((table, meta.unbind()))
}

/// Compute Burt's structural holes metrics (`constraint`, `effective_size`, `efficiency`).
///
/// Isolated nodes are returned as Arrow null (`None`), not `NaN`.
#[pyfunction]
#[pyo3(signature = (sources, targets, *, weights = None, node_ids = None))]
pub fn structural_holes(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    weights: Option<AnyArray>,
    node_ids: Option<AnyArray>,
) -> PyResult<PyTable> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let w_vals = match weights {
        Some(w) => {
            let arr = extract_array(w)?;
            let vals = extract_f64_vec(arr.as_ref(), "weights")?;
            if vals.len() != src_nodes.len() {
                return Err(PyValueError::new_err(format!(
                    "weights length ({}) does not match edge count ({})",
                    vals.len(),
                    src_nodes.len()
                )));
            }
            Some(vals)
        }
        None => None,
    };
    let n = interner.len();

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            match w_vals.as_deref() {
                Some(w) => {
                    let g = WeightedCsr::from_edges(n, &src_nodes, &dst_nodes, w, false)?;
                    core_structural_holes(&g)
                }
                None => {
                    let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
                    structural_holes_unweighted(&g)
                }
            }
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    build_py_table(vec![
        ("node_id", nodes_arr, false),
        (
            "constraint",
            f64_vec_nan_to_null_array(res.constraint),
            true,
        ),
        (
            "effective_size",
            f64_vec_nan_to_null_array(res.effective_size),
            true,
        ),
        (
            "efficiency",
            f64_vec_nan_to_null_array(res.efficiency),
            true,
        ),
    ])
}

/// Compute local clustering coefficients, per-node triangle counts, global transitivity,
/// and average clustering via Chiba-Nishizeki degree-oriented enumeration.
///
/// Returns `(table["node_id", "local_clustering", "triangles"], meta_dict)`.
#[pyfunction]
#[pyo3(signature = (sources, targets, *, node_ids = None, zero_if_lt2 = true))]
pub fn clustering_coefficient(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    node_ids: Option<AnyArray>,
    zero_if_lt2: bool,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let n = interner.len();
    let cfg = ClusteringConfig { zero_if_lt2 };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
            clustering_coefficient_with_config(&g, &cfg)
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        (
            "local_clustering",
            f64_vec_nan_to_null_array(res.local),
            true,
        ),
        ("triangles", u64_vec_to_array(res.triangles), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("global_transitivity", res.global_transitivity)?;
    if res.average_clustering.is_nan() {
        meta.set_item("average_clustering", py.None())?;
    } else {
        meta.set_item("average_clustering", res.average_clustering)?;
    }
    if res.average_clustering_deg_ge2.is_nan() {
        meta.set_item("average_clustering_deg_ge2", py.None())?;
    } else {
        meta.set_item("average_clustering_deg_ge2", res.average_clustering_deg_ge2)?;
    }
    Ok((table, meta.unbind()))
}

/// Compute Batagelj & Zaveršnik (2003) exact $O(V + E)$ $k$-core decomposition.
///
/// Returns `(table["node_id", "core_number"], {"max_core": int})`.
#[pyfunction]
#[pyo3(signature = (sources, targets, *, node_ids = None))]
pub fn k_core_decomposition(
    py: Python<'_>,
    sources: AnyArray,
    targets: AnyArray,
    node_ids: Option<AnyArray>,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let InternedEdgePair {
        interner,
        src_nodes,
        dst_nodes,
        ..
    } = intern_edge_pair(sources, targets, node_ids)?;
    let n = interner.len();

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let g = CsrGraph::from_edges(n, &src_nodes, &dst_nodes, false)?;
            core_k_core_decomposition(&g)
        })
        .map_err(to_py_err)?;

    let nodes_arr = interner.materialize_all()?;
    let table = build_py_table(vec![
        ("node_id", nodes_arr, false),
        ("core_number", u32_vec_to_array(res.core_numbers), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("max_core", res.max_core)?;
    Ok((table, meta.unbind()))
}

/// Register all graph bindings onto the `_core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(project_bipartite, m)?)?;
    m.add_function(wrap_pyfunction!(citation_subgraph, m)?)?;
    m.add_function(wrap_pyfunction!(extract_multiscale_backbone, m)?)?;
    m.add_function(wrap_pyfunction!(schubert_glanzel_normalization, m)?)?;
    m.add_function(wrap_pyfunction!(threshold_network, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_pagerank, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_eigenvector_centrality, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(largest_connected_component, m)?)?;
    m.add_function(wrap_pyfunction!(louvain_communities, m)?)?;
    m.add_function(wrap_pyfunction!(structural_holes, m)?)?;
    m.add_function(wrap_pyfunction!(clustering_coefficient, m)?)?;
    m.add_function(wrap_pyfunction!(k_core_decomposition, m)?)?;
    Ok(())
}
