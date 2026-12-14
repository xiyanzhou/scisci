//! Python Arrow bindings for `scisci_core::metrics` scientometric kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::graph::{BipartiteGraph, CsrGraph, MISSING_YEAR};
use scisci_core::metrics::{
    analytical_commonness as core_analytical_commonness,
    article_citation_rate as core_article_citation_rate,
    career_cociting_network_topics as core_career_cociting_network_topics,
    chaperone_venue_index as core_chaperone_venue_index, compute_c_index as core_compute_c_index,
    compute_c_index_f64 as core_compute_c_index_f64,
    compute_career_hotstreak as core_compute_career_hotstreak,
    compute_g_index as core_compute_g_index, compute_g_index_f64 as core_compute_g_index_f64,
    compute_h_index as core_compute_h_index, compute_h_index_f64 as core_compute_h_index_f64,
    compute_item_idf_weights, compute_p_index as core_compute_p_index,
    compute_p_index_f64 as core_compute_p_index_f64, compute_q_factor as core_compute_q_factor,
    compute_q_factor_u32 as core_compute_q_factor_u32, credit_share as core_credit_share,
    credit_share_temporal as core_credit_share_temporal,
    diffusion_of_scientific_credit as core_diffusion_of_scientific_credit,
    disruption_index as core_disruption_index, disruption_nok as core_disruption_nok,
    embedding_novelty as core_embedding_novelty,
    field_citation_distance as core_field_citation_distance,
    field_citation_distance_temporal as core_field_citation_distance_temporal,
    field_citation_rate as core_field_citation_rate,
    field_citation_share as core_field_citation_share,
    field_citation_share_temporal as core_field_citation_share_temporal,
    field_citation_strength as core_field_citation_strength,
    field_citation_strength_temporal as core_field_citation_strength_temporal,
    field_citation_vectors, field_citation_vectors_temporal, geo_dispersion as core_geo_dispersion,
    longterm_impact as core_longterm_impact,
    multidimensional_impact as core_multidimensional_impact,
    netnormcite_index as core_netnormcite_index,
    novelty_conventionality as core_novelty_conventionality,
    pivot_score_weighted as core_pivot_score_weighted,
    rao_stirling_interdisciplinarity as core_rao_stirling_interdisciplinarity,
    rao_stirling_interdisciplinarity_temporal as core_rao_stirling_interdisciplinarity_temporal,
    recombination_novelty as core_recombination_novelty,
    relative_citation_ratio as core_relative_citation_ratio,
    semantic_career_pivot as core_semantic_career_pivot,
    semantic_disruption as core_semantic_disruption,
    semantic_reference_distance as core_semantic_reference_distance,
    sleeping_beauty as core_sleeping_beauty, team_freshness as core_team_freshness,
    yearly_productivity_trajectory as core_yearly_productivity_trajectory, CareerTopicsConfig,
    ChaperoneConfig, CitationDirection, CocitationWeighting, CommonnessBaseline, CommonnessConfig,
    CreditShareConfig, DiffusionCreditConfig, DisruptionConfig, DistanceMetric,
    EmbeddingNoveltyConfig, FcrConfig, FieldDistanceMatrix, FieldNormMode, GeoDispersionConfig,
    HotStreakConfig, MultidimensionalImpactConfig, NetNormCiteConfig, NoveltyConfig, PenaltyMode,
    PivotConfig, PivotMetric, QFactorBaseline, RcrConfig, RcrRegression, RecombinationConfig,
    RemoteMode, SemanticDisruptionConfig, SemanticPivotConfig, SeniorRole, TeamFreshnessConfig,
    WsbConfig, EARTH_MEAN_RADIUS_KM,
};
use scisci_core::NodeId;

use crate::arrow_bridge::{
    bool_vec_to_array, build_py_table, extract_array, extract_bool_vec, extract_embedding_matrix,
    extract_f64_nullable_as_nan, extract_f64_vec, extract_i16_nullable_as_missing, extract_i16_vec,
    extract_i32_vec, extract_u32_nullable_as_zero, extract_u32_vec, f64_vec_nan_to_null_array,
    f64_vec_to_array, group_by_node, group_indices_by_node, i16_vec_missing_to_null_array,
    i16_vec_to_array, is_float_array, opt_bool_vec_to_array, opt_f64_vec_to_array,
    opt_i16_vec_to_array, opt_u32_vec_to_array, to_py_err, u32_vec_to_array, u64_vec_to_array,
    u8_vec_to_array, ExtractedEmbeddings, IdColumnInterner,
};

// ============================================================================
// Shared Argument Parsers & Interning Helpers
// ============================================================================

fn parse_direction(s: &str) -> PyResult<CitationDirection> {
    match s {
        "references" => Ok(CitationDirection::References),
        "citations" => Ok(CitationDirection::Citations),
        other => Err(PyValueError::new_err(format!(
            "invalid direction '{other}'; expected 'references' or 'citations'"
        ))),
    }
}

fn parse_field_norm_mode(s: &str) -> PyResult<FieldNormMode> {
    match s {
        "none" => Ok(FieldNormMode::None),
        "row" => Ok(FieldNormMode::Row),
        "col" => Ok(FieldNormMode::Col),
        other => Err(PyValueError::new_err(format!(
            "invalid norm_mode '{other}'; expected 'none', 'row', or 'col'"
        ))),
    }
}

fn parse_distance_metric(s: &str) -> PyResult<DistanceMetric> {
    match s {
        "cosine" => Ok(DistanceMetric::Cosine),
        "euclidean" => Ok(DistanceMetric::Euclidean),
        "l1" => Ok(DistanceMetric::L1),
        "l2" => Ok(DistanceMetric::L2),
        other => Err(PyValueError::new_err(format!(
            "invalid metric '{other}'; expected 'cosine', 'euclidean', 'l1', or 'l2'"
        ))),
    }
}

fn parse_commonness_baseline(s: &str) -> PyResult<CommonnessBaseline> {
    match s {
        "endpoint" => Ok(CommonnessBaseline::Endpoint),
        "paper_marginal" => Ok(CommonnessBaseline::PaperMarginal),
        other => Err(PyValueError::new_err(format!(
            "invalid baseline '{other}'; expected 'endpoint' or 'paper_marginal'"
        ))),
    }
}

fn parse_pivot_metric(s: &str) -> PyResult<PivotMetric> {
    match s {
        "cosine" => Ok(PivotMetric::Cosine),
        "jaccard" => Ok(PivotMetric::Jaccard),
        other => Err(PyValueError::new_err(format!(
            "invalid metric '{other}'; expected 'cosine' or 'jaccard'"
        ))),
    }
}

fn parse_penalty_mode(s: &str) -> PyResult<PenaltyMode> {
    match s {
        "full" => Ok(PenaltyMode::Full),
        "streak_only" => Ok(PenaltyMode::StreakOnly),
        other => Err(PyValueError::new_err(format!(
            "invalid penalty_mode '{other}'; expected 'full' or 'streak_only'"
        ))),
    }
}

fn parse_q_baseline(baseline: &str, mu_p: Option<f64>) -> PyResult<QFactorBaseline> {
    match baseline {
        "zero" => {
            if mu_p.is_some() {
                return Err(PyValueError::new_err(
                    "mu_p cannot be set when baseline='zero'; use baseline='fixed'",
                ));
            }
            Ok(QFactorBaseline::Zero)
        }
        "global_mean" => {
            if mu_p.is_some() {
                return Err(PyValueError::new_err(
                    "mu_p cannot be set when baseline='global_mean'; use baseline='fixed'",
                ));
            }
            Ok(QFactorBaseline::GlobalMean)
        }
        "fixed" => {
            let v = mu_p.ok_or_else(|| {
                PyValueError::new_err("mu_p must be provided when baseline='fixed'")
            })?;
            Ok(QFactorBaseline::Fixed(v))
        }
        other => Err(PyValueError::new_err(format!(
            "invalid baseline '{other}'; expected 'zero', 'global_mean', or 'fixed'"
        ))),
    }
}

fn parse_cocitation_weighting(s: &str) -> PyResult<CocitationWeighting> {
    match s {
        "unique" => Ok(CocitationWeighting::Unique),
        "frequency" => Ok(CocitationWeighting::Frequency),
        other => Err(PyValueError::new_err(format!(
            "invalid weighting '{other}'; expected 'unique' or 'frequency'"
        ))),
    }
}

fn parse_rcr_regression(s: &str) -> PyResult<RcrRegression> {
    match s {
        "binned_median_ols" => Ok(RcrRegression::BinnedMedianOls),
        "ols" => Ok(RcrRegression::Ols),
        "quantile_median" => Ok(RcrRegression::QuantileMedian),
        other => Err(PyValueError::new_err(format!(
            "invalid regression '{other}'; expected 'binned_median_ols', 'ols', or 'quantile_median'"
        ))),
    }
}

fn parse_senior_role(s: &str) -> PyResult<SeniorRole> {
    match s {
        "last" => Ok(SeniorRole::Last),
        "first" => Ok(SeniorRole::First),
        other => Err(PyValueError::new_err(format!(
            "invalid senior_role '{other}'; expected 'last' or 'first'"
        ))),
    }
}

fn parse_remote_mode(s: &str) -> PyResult<RemoteMode> {
    match s {
        "max" => Ok(RemoteMode::Max),
        "mean" => Ok(RemoteMode::Mean),
        other => Err(PyValueError::new_err(format!(
            "invalid remote_mode '{other}'; expected 'max' or 'mean'"
        ))),
    }
}

struct CitationGraphInputs {
    paper_interner: IdColumnInterner,
    citing_nodes: Vec<NodeId>,
    cited_nodes: Vec<NodeId>,
    pub_years: Option<Vec<i16>>,
    focus_nodes: Option<Vec<NodeId>>,
}

fn intern_citation_graph_inputs(
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
) -> PyResult<CitationGraphInputs> {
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

    let year_pairs: Option<(Vec<NodeId>, Vec<i16>)> = match (paper_ids, pub_years) {
        (None, None) => None,
        (Some(p_ids), Some(p_yrs)) => {
            let p_arr = extract_array(p_ids)?;
            let y_arr = extract_array(p_yrs)?;
            let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
            if p_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(format!(
                    "paper_ids length ({}) does not match pub_years length ({})",
                    p_arr.len(),
                    y_vals.len()
                )));
            }
            let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
            Some((p_nodes, y_vals))
        }
        (Some(p_ids), None) => {
            // Years are optional unless a citation or reference window is used. Intern the
            // IDs so output rows keep the caller's identifiers; the core validates whether
            // a window needs years.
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

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let dense_years = year_pairs.map(|(p_nodes, y_vals)| {
        let mut dense = vec![MISSING_YEAR; paper_interner.len()];
        for (&node, &yr) in p_nodes.iter().zip(y_vals.iter()) {
            if yr != MISSING_YEAR {
                dense[node as usize] = yr;
            }
        }
        dense
    });

    Ok(CitationGraphInputs {
        paper_interner,
        citing_nodes,
        cited_nodes,
        pub_years: dense_years,
        focus_nodes,
    })
}

fn intern_embeddings_first(
    emb_paper_ids: AnyArray,
    embeddings: AnyArray,
) -> PyResult<(IdColumnInterner, ExtractedEmbeddings)> {
    let id_arr = extract_array(emb_paper_ids)?;
    let emb_arr = extract_array(embeddings)?;
    if id_arr.len() != emb_arr.len() {
        return Err(PyValueError::new_err(format!(
            "emb_paper_ids length ({}) does not match embeddings length ({})",
            id_arr.len(),
            emb_arr.len()
        )));
    }
    let mut paper_interner = IdColumnInterner::with_capacity(id_arr.len());
    let emb_nodes = paper_interner.intern_array(id_arr.as_ref(), "emb_paper_ids")?;
    let extracted = extract_embedding_matrix(&emb_arr, "embeddings")?;
    if emb_nodes.len() == paper_interner.len() {
        // Unique emb_paper_ids -> 1:1 alignment with zero-copy FixedSizeList rows.
        Ok((paper_interner, extracted))
    } else {
        let unique_len = paper_interner.len();
        Ok((
            paper_interner,
            extracted.remap_to_nodes(&emb_nodes, unique_len),
        ))
    }
}

fn unique_nodes_in_order(nodes: &[NodeId], max_nodes: usize) -> Vec<NodeId> {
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

fn extract_focus_csr(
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

// ============================================================================
// 1. Disruption & Multi-Dimensional Citation Impact
// ============================================================================

/// Compute disruption index (`disruption`, `di_nok`, `d_disrupt`, `d_consolidate`, `m_index`,
/// `ni`, `nj`, `nk`) supporting Bornmann `threshold_l`, `nk_threshold`, Park 2023 `cite_window`,
/// `ref_window`, and `zero_if_uncited`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    *,
    paper_ids = None,
    pub_years = None,
    focus_paper_ids = None,
    cite_window = None,
    ref_window = None,
    zero_if_uncited = false,
    threshold_l = 1,
    nk_threshold = 1,
))]
pub fn disruption_index(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
    cite_window: Option<(i16, i16)>,
    ref_window: Option<(i16, i16)>,
    zero_if_uncited: bool,
    threshold_l: u32,
    nk_threshold: u32,
) -> PyResult<PyTable> {
    let inputs = intern_citation_graph_inputs(
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
        focus_paper_ids,
    )?;
    let n = inputs.paper_interner.len();
    let cfg = DisruptionConfig {
        cite_window,
        ref_window,
        zero_if_uncited,
        threshold_l,
        nk_threshold,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n, &inputs.citing_nodes, &inputs.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            core_disruption_index(
                &out_refs,
                &in_cites,
                inputs.pub_years.as_deref(),
                inputs.focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let pids = inputs.paper_interner.materialize(&res.paper_ids)?;
    build_py_table(vec![
        ("paper_id", pids, false),
        (
            "disruption",
            f64_vec_nan_to_null_array(res.disruption),
            true,
        ),
        ("di_nok", f64_vec_nan_to_null_array(res.di_nok), true),
        ("d_disrupt", f64_vec_nan_to_null_array(res.d_disrupt), true),
        (
            "d_consolidate",
            f64_vec_nan_to_null_array(res.d_consolidate),
            true,
        ),
        ("m_index", f64_vec_nan_to_null_array(res.m_index), true),
        ("ni", u32_vec_to_array(res.ni), false),
        ("nj", u32_vec_to_array(res.nj), false),
        ("nk", u32_vec_to_array(res.nk), false),
    ])
}

/// Fast standalone computation of no-`n_k` disruption index `di_nok`, `ni`, and `nj`
/// (Wu & Yan 2019; Bornmann et al. 2020).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    *,
    paper_ids = None,
    pub_years = None,
    focus_paper_ids = None,
    cite_window = None,
    ref_window = None,
    threshold_l = 1,
))]
pub fn disruption_nok(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
    cite_window: Option<(i16, i16)>,
    ref_window: Option<(i16, i16)>,
    threshold_l: u32,
) -> PyResult<PyTable> {
    let inputs = intern_citation_graph_inputs(
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
        focus_paper_ids,
    )?;
    let n = inputs.paper_interner.len();
    let cfg = DisruptionConfig {
        cite_window,
        ref_window,
        zero_if_uncited: false,
        threshold_l,
        nk_threshold: 1,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n, &inputs.citing_nodes, &inputs.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            core_disruption_nok(
                &out_refs,
                &in_cites,
                inputs.pub_years.as_deref(),
                inputs.focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let pids = inputs.paper_interner.materialize(&res.paper_ids)?;
    build_py_table(vec![
        ("paper_id", pids, false),
        ("di_nok", f64_vec_nan_to_null_array(res.di_nok), true),
        ("ni", u32_vec_to_array(res.ni), false),
        ("nj", u32_vec_to_array(res.nj), false),
    ])
}

/// Compute Bu, Waltman & Huang (2021 *QSS*) multi-dimensional citation impact metrics
/// (depth, breadth, citing subgraph components, bibliographic coupling dependence/independence).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    *,
    paper_ids = None,
    pub_years = None,
    focus_paper_ids = None,
    cite_window = None,
    ref_window = None,
))]
pub fn multidimensional_impact(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
    cite_window: Option<(i16, i16)>,
    ref_window: Option<(i16, i16)>,
) -> PyResult<PyTable> {
    let inputs = intern_citation_graph_inputs(
        citing_paper_ids,
        cited_paper_ids,
        paper_ids,
        pub_years,
        focus_paper_ids,
    )?;
    let n = inputs.paper_interner.len();
    let cfg = MultidimensionalImpactConfig {
        cite_window,
        ref_window,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n, &inputs.citing_nodes, &inputs.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            core_multidimensional_impact(
                &out_refs,
                &in_cites,
                inputs.pub_years.as_deref(),
                inputs.focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let pids = inputs.paper_interner.materialize(&res.paper_ids)?;
    build_py_table(vec![
        ("paper_id", pids, false),
        ("citing_count", u32_vec_to_array(res.citing_count), false),
        ("tr_citing", u64_vec_to_array(res.tr_citing), false),
        (
            "citation_depth",
            f64_vec_nan_to_null_array(res.citation_depth),
            true,
        ),
        (
            "pcp_citing_gt0",
            f64_vec_nan_to_null_array(res.pcp_citing_gt0),
            true,
        ),
        (
            "citation_breadth",
            f64_vec_nan_to_null_array(res.citation_breadth),
            true,
        ),
        (
            "citing_components",
            u32_vec_to_array(res.citing_components),
            false,
        ),
        (
            "normalized_citing_components",
            f64_vec_nan_to_null_array(res.normalized_citing_components),
            true,
        ),
        ("tr_cited", u64_vec_to_array(res.tr_cited), false),
        (
            "mean_shared_refs",
            f64_vec_nan_to_null_array(res.mean_shared_refs),
            true,
        ),
        (
            "citation_dependence",
            f64_vec_nan_to_null_array(res.citation_dependence),
            true,
        ),
        (
            "citation_independence",
            f64_vec_nan_to_null_array(res.citation_independence),
            true,
        ),
    ])
}

// ============================================================================
// 2. Novelty & Recombination Metrics (Uzzi 2013, Lee 2015, Wang 2017 / Lin 2022)
// ============================================================================

/// Compute Uzzi et al. (2013 *Science*) atypicality novelty and conventionality z-scores.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    citing_years,
    cited_journal_ids,
    cited_years,
    *,
    focus_paper_ids = None,
    n_samples = 10,
    seed = 42,
    ddof = 0,
))]
pub fn novelty_conventionality(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    citing_years: AnyArray,
    cited_journal_ids: AnyArray,
    cited_years: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    n_samples: u32,
    seed: u64,
    ddof: u8,
) -> PyResult<PyTable> {
    let cp_arr = extract_array(citing_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    let cj_arr = extract_array(cited_journal_ids)?;
    let ry_arr = extract_array(cited_years)?;
    let n_edges = cp_arr.len();
    if cy_arr.len() != n_edges || cj_arr.len() != n_edges || ry_arr.len() != n_edges {
        return Err(PyValueError::new_err(
            "citing_paper_ids, citing_years, cited_journal_ids, and cited_years must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut journal_interner = IdColumnInterner::new();
    let raw_cp = paper_interner.intern_array(cp_arr.as_ref(), "citing_paper_ids")?;
    let raw_cy = extract_i16_nullable_as_missing(cy_arr.as_ref(), "citing_years")?;
    let raw_cj = journal_interner.intern_array(cj_arr.as_ref(), "cited_journal_ids")?;
    let raw_ry = extract_i16_nullable_as_missing(ry_arr.as_ref(), "cited_years")?;

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    // Drop any edge with missing citing_year or cited_year.
    let mut cp = Vec::with_capacity(n_edges);
    let mut cy = Vec::with_capacity(n_edges);
    let mut cj = Vec::with_capacity(n_edges);
    let mut ry = Vec::with_capacity(n_edges);
    for i in 0..n_edges {
        if raw_cy[i] != MISSING_YEAR && raw_ry[i] != MISSING_YEAR {
            cp.push(raw_cp[i]);
            cy.push(raw_cy[i]);
            cj.push(raw_cj[i]);
            ry.push(raw_ry[i]);
        }
    }

    let cfg = NoveltyConfig {
        n_samples,
        seed,
        ddof,
    };

    let results = py
        .detach(|| core_novelty_conventionality(&cp, &cy, &cj, &ry, focus_nodes.as_deref(), &cfg))
        .map_err(to_py_err)?;

    let mut out_pids = Vec::with_capacity(results.len());
    let mut out_p10 = Vec::with_capacity(results.len());
    let mut out_med = Vec::with_capacity(results.len());
    let mut out_pairs = Vec::with_capacity(results.len());
    for r in results {
        out_pids.push(r.paper_id);
        out_p10.push(r.atyp_10pct_z);
        out_med.push(r.atyp_median_z);
        out_pairs.push(r.atyp_pairs);
    }

    let pids_arr = paper_interner.materialize(&out_pids)?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("atyp_10pct_z", opt_f64_vec_to_array(out_p10), true),
        ("atyp_median_z", opt_f64_vec_to_array(out_med), true),
        ("atyp_pairs", u32_vec_to_array(out_pairs), false),
    ])
}

/// Compute Lee, Walsh & Wang (2015 *Research Policy*) exact analytical PMI commonness and novelty.
#[pyfunction]
#[pyo3(signature = (
    citing_paper_ids,
    citing_years,
    cited_item_ids,
    *,
    focus_paper_ids = None,
    baseline = "endpoint",
    include_self_pairs = false,
))]
pub fn analytical_commonness(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    citing_years: AnyArray,
    cited_item_ids: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    baseline: &str,
    include_self_pairs: bool,
) -> PyResult<PyTable> {
    let baseline_mode = parse_commonness_baseline(baseline)?;
    let cp_arr = extract_array(citing_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    let ci_arr = extract_array(cited_item_ids)?;
    let n_edges = cp_arr.len();
    if cy_arr.len() != n_edges || ci_arr.len() != n_edges {
        return Err(PyValueError::new_err(
            "citing_paper_ids, citing_years, and cited_item_ids must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut item_interner = IdColumnInterner::new();
    let raw_cp = paper_interner.intern_array(cp_arr.as_ref(), "citing_paper_ids")?;
    let raw_cy = extract_i16_nullable_as_missing(cy_arr.as_ref(), "citing_years")?;
    let raw_ci = item_interner.intern_array(ci_arr.as_ref(), "cited_item_ids")?;

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let mut cp = Vec::with_capacity(n_edges);
    let mut cy = Vec::with_capacity(n_edges);
    let mut ci = Vec::with_capacity(n_edges);
    for i in 0..n_edges {
        if raw_cy[i] != MISSING_YEAR {
            cp.push(raw_cp[i]);
            cy.push(raw_cy[i]);
            ci.push(raw_ci[i]);
        }
    }

    let cfg = CommonnessConfig {
        baseline: baseline_mode,
        include_self_pairs,
    };

    let results = py
        .detach(|| core_analytical_commonness(&cp, &cy, &ci, focus_nodes.as_deref(), &cfg))
        .map_err(to_py_err)?;

    let mut out_pids = Vec::with_capacity(results.len());
    let mut out_c10 = Vec::with_capacity(results.len());
    let mut out_cmed = Vec::with_capacity(results.len());
    let mut out_cmin = Vec::with_capacity(results.len());
    let mut out_n10 = Vec::with_capacity(results.len());
    let mut out_nmed = Vec::with_capacity(results.len());
    let mut out_pairs = Vec::with_capacity(results.len());
    for r in results {
        out_pids.push(r.paper_id);
        out_c10.push(r.commonness_p10);
        out_cmed.push(r.commonness_median);
        out_cmin.push(r.commonness_min);
        out_n10.push(r.novelty_p10);
        out_nmed.push(r.novelty_median);
        out_pairs.push(r.valid_pairs);
    }

    let pids_arr = paper_interner.materialize(&out_pids)?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("commonness_p10", opt_f64_vec_to_array(out_c10), true),
        ("commonness_median", opt_f64_vec_to_array(out_cmed), true),
        ("commonness_min", opt_f64_vec_to_array(out_cmin), true),
        ("novelty_p10", opt_f64_vec_to_array(out_n10), true),
        ("novelty_median", opt_f64_vec_to_array(out_nmed), true),
        ("valid_pairs", u32_vec_to_array(out_pairs), false),
    ])
}

/// Compute Wang et al. (2017) difficulty-weighted recombination novelty and Lin et al. (2022)
/// first-time combination share.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    citing_years,
    cited_item_ids,
    *,
    focus_paper_ids = None,
    cos_window = Some(3),
    require_known_items = true,
    min_prior_years = 1,
))]
pub fn recombination_novelty(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    citing_years: AnyArray,
    cited_item_ids: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    cos_window: Option<i16>,
    require_known_items: bool,
    min_prior_years: u16,
) -> PyResult<PyTable> {
    let cp_arr = extract_array(citing_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    let ci_arr = extract_array(cited_item_ids)?;
    let n_edges = cp_arr.len();
    if cy_arr.len() != n_edges || ci_arr.len() != n_edges {
        return Err(PyValueError::new_err(
            "citing_paper_ids, citing_years, and cited_item_ids must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut item_interner = IdColumnInterner::new();
    let raw_cp = paper_interner.intern_array(cp_arr.as_ref(), "citing_paper_ids")?;
    let raw_cy = extract_i16_nullable_as_missing(cy_arr.as_ref(), "citing_years")?;
    let raw_ci = item_interner.intern_array(ci_arr.as_ref(), "cited_item_ids")?;

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let mut cp = Vec::with_capacity(n_edges);
    let mut cy = Vec::with_capacity(n_edges);
    let mut ci = Vec::with_capacity(n_edges);
    for i in 0..n_edges {
        if raw_cy[i] != MISSING_YEAR {
            cp.push(raw_cp[i]);
            cy.push(raw_cy[i]);
            ci.push(raw_ci[i]);
        }
    }

    let cfg = RecombinationConfig {
        cos_window,
        require_known_items,
        min_prior_years,
    };

    let results = py
        .detach(|| core_recombination_novelty(&cp, &cy, &ci, focus_nodes.as_deref(), &cfg))
        .map_err(to_py_err)?;

    let mut out_pids = Vec::with_capacity(results.len());
    let mut out_wang = Vec::with_capacity(results.len());
    let mut out_share = Vec::with_capacity(results.len());
    let mut out_mean_d = Vec::with_capacity(results.len());
    let mut out_max_d = Vec::with_capacity(results.len());
    let mut out_new = Vec::with_capacity(results.len());
    let mut out_tot = Vec::with_capacity(results.len());
    for r in results {
        out_pids.push(r.paper_id);
        out_wang.push(r.wang_novelty);
        out_share.push(r.new_combination_share);
        out_mean_d.push(r.mean_new_combination_distance);
        out_max_d.push(r.max_new_combination_distance);
        out_new.push(r.new_combination_count);
        out_tot.push(r.total_combination_count);
    }

    let pids_arr = paper_interner.materialize(&out_pids)?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("wang_novelty", opt_f64_vec_to_array(out_wang), true),
        (
            "new_combination_share",
            opt_f64_vec_to_array(out_share),
            true,
        ),
        (
            "mean_new_combination_distance",
            opt_f64_vec_to_array(out_mean_d),
            true,
        ),
        (
            "max_new_combination_distance",
            opt_f64_vec_to_array(out_max_d),
            true,
        ),
        ("new_combination_count", u32_vec_to_array(out_new), false),
        ("total_combination_count", u32_vec_to_array(out_tot), false),
    ])
}

// ============================================================================
// 3. Sleeping Beauty, WSB Long-Term Impact, NetNormCite
// ============================================================================

struct GroupedPaperCitingYears {
    paper_interner: IdColumnInterner,
    focal_years: Vec<i16>,
    offsets: Vec<u64>,
    grouped_cy: Vec<i16>,
}

fn group_paper_citing_years(
    paper_ids: AnyArray,
    pub_years: AnyArray,
    cited_paper_ids: AnyArray,
    citing_years: AnyArray,
) -> PyResult<GroupedPaperCitingYears> {
    let p_arr = extract_array(paper_ids)?;
    let py_arr = extract_array(pub_years)?;
    if p_arr.len() != py_arr.len() {
        return Err(PyValueError::new_err(format!(
            "paper_ids length ({}) does not match pub_years length ({})",
            p_arr.len(),
            py_arr.len()
        )));
    }
    let cp_arr = extract_array(cited_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    if cp_arr.len() != cy_arr.len() {
        return Err(PyValueError::new_err(format!(
            "cited_paper_ids length ({}) does not match citing_years length ({})",
            cp_arr.len(),
            cy_arr.len()
        )));
    }

    let mut paper_interner = IdColumnInterner::with_capacity(p_arr.len());
    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    if p_nodes.len() != paper_interner.len() {
        return Err(PyValueError::new_err("paper_ids must contain unique IDs"));
    }
    let focal_years = extract_i16_nullable_as_missing(py_arr.as_ref(), "pub_years")?;
    let cited_lookup = paper_interner.lookup_array(cp_arr.as_ref(), "cited_paper_ids")?;
    let raw_cy = extract_i16_nullable_as_missing(cy_arr.as_ref(), "citing_years")?;

    let mut valid_nodes = Vec::with_capacity(cited_lookup.len());
    let mut valid_cy = Vec::with_capacity(cited_lookup.len());
    for (opt_node, &cy) in cited_lookup.into_iter().zip(raw_cy.iter()) {
        if let Some(node) = opt_node {
            if cy != MISSING_YEAR && focal_years[node as usize] != MISSING_YEAR {
                valid_nodes.push(node);
                valid_cy.push(cy);
            }
        }
    }

    let (offsets, grouped_cy) = group_by_node(paper_interner.len(), &valid_nodes, &valid_cy);
    Ok(GroupedPaperCitingYears {
        paper_interner,
        focal_years,
        offsets,
        grouped_cy,
    })
}

/// Compute Sleeping Beauty coefficient `B`, relative awakening time `t_a`, and calendar
/// awakening year (Ke, Ferrara, Radicchi & Flammini 2015 *PNAS*).
#[pyfunction]
#[pyo3(signature = (paper_ids, pub_years, cited_paper_ids, citing_years, *, null_if_uncited = true))]
pub fn sleeping_beauty(
    py: Python<'_>,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    cited_paper_ids: AnyArray,
    citing_years: AnyArray,
    null_if_uncited: bool,
) -> PyResult<PyTable> {
    let GroupedPaperCitingYears {
        paper_interner,
        focal_years,
        offsets,
        grouped_cy,
    } = group_paper_citing_years(paper_ids, pub_years, cited_paper_ids, citing_years)?;

    let results = py
        .detach(|| core_sleeping_beauty(&focal_years, &offsets, &grouped_cy, null_if_uncited))
        .map_err(to_py_err)?;

    let n = results.len();
    let mut b_vals = Vec::with_capacity(n);
    let mut ta_vals = Vec::with_capacity(n);
    let mut ay_vals = Vec::with_capacity(n);
    for (i, opt) in results.into_iter().enumerate() {
        if focal_years[i] == MISSING_YEAR {
            b_vals.push(None);
            ta_vals.push(None);
            ay_vals.push(None);
        } else if let Some(r) = opt {
            b_vals.push(Some(r.beauty_coefficient));
            ta_vals.push(Some(r.awakening_time));
            ay_vals.push(Some(r.awakening_year));
        } else {
            b_vals.push(None);
            ta_vals.push(None);
            ay_vals.push(None);
        }
    }

    let pids_arr = paper_interner.materialize_all()?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("beauty_coefficient", opt_f64_vec_to_array(b_vals), true),
        ("awakening_time", opt_u32_vec_to_array(ta_vals), true),
        ("awakening_year", opt_i16_vec_to_array(ay_vals), true),
    ])
}

/// Fit the Wang, Song & Barabasi (2013 *Science*) WSB long-term citation impact model
/// via analytical 3x3 Levenberg-Marquardt optimization.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    paper_ids,
    pub_years,
    cited_paper_ids,
    citing_years,
    *,
    m = 30.0,
    min_citations = 10,
    min_time_points = 3,
    time_offset = 0.5,
    max_iter = 200,
    ftol = 1e-10,
    xtol = 1e-10,
    max_lambda = 20.0,
    min_sigma = 1e-3,
    max_sigma = 20.0,
))]
pub fn longterm_impact(
    py: Python<'_>,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    cited_paper_ids: AnyArray,
    citing_years: AnyArray,
    m: f64,
    min_citations: u32,
    min_time_points: usize,
    time_offset: f64,
    max_iter: usize,
    ftol: f64,
    xtol: f64,
    max_lambda: f64,
    min_sigma: f64,
    max_sigma: f64,
) -> PyResult<PyTable> {
    let GroupedPaperCitingYears {
        paper_interner,
        focal_years,
        offsets,
        grouped_cy,
    } = group_paper_citing_years(paper_ids, pub_years, cited_paper_ids, citing_years)?;

    let cfg = WsbConfig {
        m,
        min_citations,
        min_time_points,
        time_offset,
        max_iter,
        ftol,
        xtol,
        max_lambda,
        min_sigma,
        max_sigma,
    };

    let results = py
        .detach(|| core_longterm_impact(&focal_years, &offsets, &grouped_cy, &cfg))
        .map_err(to_py_err)?;

    let n = results.len();
    let mut lambdas = Vec::with_capacity(n);
    let mut mus = Vec::with_capacity(n);
    let mut sigmas = Vec::with_capacity(n);
    let mut cinfs = Vec::with_capacity(n);
    let mut sses = Vec::with_capacity(n);
    let mut convs = Vec::with_capacity(n);
    for (i, r) in results.into_iter().enumerate() {
        if focal_years[i] == MISSING_YEAR {
            lambdas.push(None);
            mus.push(None);
            sigmas.push(None);
            cinfs.push(None);
            sses.push(None);
            convs.push(false);
        } else {
            lambdas.push(r.lambda);
            mus.push(r.mu);
            sigmas.push(r.sigma);
            cinfs.push(r.c_inf);
            sses.push(r.sse);
            convs.push(r.converged);
        }
    }

    let pids_arr = paper_interner.materialize_all()?;
    build_py_table(vec![
        ("paper_id", pids_arr, false),
        ("wsb_lambda", opt_f64_vec_to_array(lambdas), true),
        ("wsb_mu", opt_f64_vec_to_array(mus), true),
        ("wsb_sigma", opt_f64_vec_to_array(sigmas), true),
        ("wsb_cinf", opt_f64_vec_to_array(cinfs), true),
        ("sse", opt_f64_vec_to_array(sses), true),
        ("converged", bool_vec_to_array(convs), false),
    ])
}

/// Compute Ke, Gates & Barabasi (2023 *PNAS*) network-normalized citation index `C_norm^T`.
#[pyfunction]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    paper_ids,
    pub_years,
    *,
    focus_paper_ids = None,
    horizon_years = 5,
))]
pub fn netnormcite_index(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    horizon_years: i16,
) -> PyResult<PyTable> {
    let inputs = intern_citation_graph_inputs(
        citing_paper_ids,
        cited_paper_ids,
        Some(paper_ids),
        Some(pub_years),
        focus_paper_ids,
    )?;
    let n = inputs.paper_interner.len();
    let years = inputs.pub_years.expect("pub_years provided");
    let cfg = NetNormCiteConfig { horizon_years };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n, &inputs.citing_nodes, &inputs.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            core_netnormcite_index(
                &out_refs,
                &in_cites,
                &years,
                inputs.focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let pids = inputs.paper_interner.materialize(&res.paper_ids)?;
    build_py_table(vec![
        ("paper_id", pids, false),
        ("year", i16_vec_missing_to_null_array(res.years), true),
        ("cnorm", f64_vec_nan_to_null_array(res.cnorm), true),
    ])
}

// ============================================================================
// 4. Field Citation Shares, Strengths, Distances & Rao-Stirling (Gates 2019)
// ============================================================================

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
    if pf_p_arr.len() != pf_f_arr.len() {
        return Err(PyValueError::new_err(format!(
            "pf_paper_ids length ({}) does not match pf_field_ids length ({})",
            pf_p_arr.len(),
            pf_f_arr.len()
        )));
    }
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
    let mut field_interner = IdColumnInterner::new();
    let pf_p_nodes = paper_interner.intern_array(pf_p_arr.as_ref(), "pf_paper_ids")?;
    let pf_f_nodes = field_interner.intern_array(pf_f_arr.as_ref(), "pf_field_ids")?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let paper_years = match (paper_ids, pub_years) {
        (None, None) => None,
        (Some(p_ids), Some(p_yrs)) => {
            let p_arr = extract_array(p_ids)?;
            let y_arr = extract_array(p_yrs)?;
            let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
            if p_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(format!(
                    "paper_ids length ({}) does not match pub_years length ({})",
                    p_arr.len(),
                    y_vals.len()
                )));
            }
            let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
            let mut dense = vec![MISSING_YEAR; paper_interner.len()];
            for (&node, &yr) in p_nodes.iter().zip(y_vals.iter()) {
                if yr != MISSING_YEAR {
                    dense[node as usize] = yr;
                }
            }
            Some(dense)
        }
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
        let s_arr = inputs.field_interner.materialize(&out_s)?;
        let t_arr = inputs.field_interner.materialize(&out_t)?;
        build_py_table(vec![
            ("year", i16_vec_to_array(out_y), false),
            ("source_field_id", s_arr, false),
            ("target_field_id", t_arr, false),
            ("share", f64_vec_to_array(out_v), false),
        ])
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
        let s_arr = inputs.field_interner.materialize(&out_s)?;
        let t_arr = inputs.field_interner.materialize(&out_t)?;
        build_py_table(vec![
            ("source_field_id", s_arr, false),
            ("target_field_id", t_arr, false),
            ("share", f64_vec_to_array(out_v), false),
        ])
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
    let norm = match norm_mode {
        Some(s) => Some(parse_field_norm_mode(s)?),
        None => None,
    };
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
        let s_arr = inputs.field_interner.materialize(&out_s)?;
        let t_arr = inputs.field_interner.materialize(&out_t)?;
        build_py_table(vec![
            ("year", i16_vec_to_array(out_y), false),
            ("source_field_id", s_arr, false),
            ("target_field_id", t_arr, false),
            ("strength", f64_vec_to_array(out_v), false),
        ])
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
        let s_arr = inputs.field_interner.materialize(&out_s)?;
        let t_arr = inputs.field_interner.materialize(&out_t)?;
        build_py_table(vec![
            ("source_field_id", s_arr, false),
            ("target_field_id", t_arr, false),
            ("strength", f64_vec_to_array(out_v), false),
        ])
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

    if temporal {
        let mut years = inputs.paper_years.ok_or_else(|| {
            PyValueError::new_err("paper_ids and pub_years are required when temporal=True")
        })?;
        if years.len() < n_papers {
            years.resize(n_papers, MISSING_YEAR);
        }
        let focus_years: Vec<i16> = focus_nodes.iter().map(|&p| years[p as usize]).collect();

        let scores = py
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
            .map_err(to_py_err)?;

        let pids_arr = inputs.paper_interner.materialize(&focus_nodes)?;
        build_py_table(vec![
            ("paper_id", pids_arr, false),
            ("rao_stirling", opt_f64_vec_to_array(scores), true),
        ])
    } else {
        let scores = py
            .detach(|| -> scisci_core::Result<_> {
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
            .map_err(to_py_err)?;

        let pids_arr = inputs.paper_interner.materialize(&focus_nodes)?;
        build_py_table(vec![
            ("paper_id", pids_arr, false),
            ("rao_stirling", opt_f64_vec_to_array(scores), true),
        ])
    }
}

// ============================================================================
// 5. Career Pivot Score (Hill 2025) & Career Co-Citing Topics (Zeng 2019)
// ============================================================================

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
    if pa_a_arr.len() != pa_p_arr.len() {
        return Err(PyValueError::new_err(
            "pa_author_ids and pa_paper_ids must have identical lengths",
        ));
    }
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(pub_years)?;
    if p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids and pub_years must have identical lengths",
        ));
    }
    let pi_p_arr = extract_array(pi_paper_ids)?;
    let pi_i_arr = extract_array(pi_item_ids)?;
    if pi_p_arr.len() != pi_i_arr.len() {
        return Err(PyValueError::new_err(
            "pi_paper_ids and pi_item_ids must have identical lengths",
        ));
    }

    let mut author_interner = IdColumnInterner::new();
    let mut paper_interner = IdColumnInterner::new();
    let mut item_interner = IdColumnInterner::new();

    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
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
            if wi_arr.len() != vals.len() {
                return Err(PyValueError::new_err(
                    "weight_item_ids and item_weights must have identical lengths",
                ));
            }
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

    let mut dense_years = vec![MISSING_YEAR; n_papers];
    for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
        if yr != MISSING_YEAR {
            dense_years[p as usize] = yr;
        }
    }

    // Filter out author-paper rows whose paper has missing year.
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

/// Compute Zeng et al. (2019 *Nat. Commun.*) career co-citing topic communities and switching
/// statistics.
///
/// Returns `(papers_table, authors_table)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    pa_author_ids,
    pa_paper_ids,
    citing_paper_ids,
    cited_paper_ids,
    paper_ids,
    pub_years,
    *,
    focus_author_ids = None,
    min_shared_refs = 1,
    drop_unreferenced_papers = true,
    resolution = 1.0,
    seed = None,
    null_shuffles = 0,
))]
pub fn career_cociting_network_topics(
    py: Python<'_>,
    pa_author_ids: AnyArray,
    pa_paper_ids: AnyArray,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    focus_author_ids: Option<AnyArray>,
    min_shared_refs: usize,
    drop_unreferenced_papers: bool,
    resolution: f64,
    seed: Option<u64>,
    null_shuffles: usize,
) -> PyResult<(PyTable, PyTable)> {
    let pa_a_arr = extract_array(pa_author_ids)?;
    let pa_p_arr = extract_array(pa_paper_ids)?;
    if pa_a_arr.len() != pa_p_arr.len() {
        return Err(PyValueError::new_err(
            "pa_author_ids and pa_paper_ids must have identical lengths",
        ));
    }
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(pub_years)?;
    if p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids and pub_years must have identical lengths",
        ));
    }

    let mut author_interner = IdColumnInterner::new();
    let mut paper_interner = IdColumnInterner::new();

    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;

    let focus_authors = match focus_author_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(author_interner.intern_array(f_arr.as_ref(), "focus_author_ids")?)
        }
        None => None,
    };

    let n_authors = author_interner.len();
    let n_papers = paper_interner.len();
    let mut dense_years = vec![MISSING_YEAR; n_papers];
    for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
        if yr != MISSING_YEAR {
            dense_years[p as usize] = yr;
        }
    }

    let cfg = CareerTopicsConfig {
        min_shared_refs,
        drop_unreferenced_papers,
        resolution,
        seed,
        null_shuffles,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let author_papers = CsrGraph::from_rectangular_edges(
                n_authors,
                n_papers,
                &pa_a_nodes,
                &pa_p_nodes,
                false,
            )?;
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            core_career_cociting_network_topics(
                &author_papers,
                &out_refs,
                &dense_years,
                focus_authors.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let papers_table = build_py_table(vec![
        (
            "author_id",
            author_interner.materialize(&res.paper_author_ids)?,
            false,
        ),
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        ("year", i16_vec_missing_to_null_array(res.paper_years), true),
        (
            "topic_community",
            u32_vec_to_array(res.paper_topic_communities),
            false,
        ),
        ("degree", u32_vec_to_array(res.paper_degrees), false),
    ])?;

    let authors_table = build_py_table(vec![
        (
            "author_id",
            author_interner.materialize(&res.author_ids)?,
            false,
        ),
        ("lcc_size", u32_vec_to_array(res.author_lcc_sizes), false),
        ("num_topics", u32_vec_to_array(res.author_num_topics), false),
        (
            "modularity",
            f64_vec_nan_to_null_array(res.author_modularity),
            true,
        ),
        (
            "switch_count",
            u32_vec_to_array(res.author_switch_counts),
            false,
        ),
        (
            "switch_probability",
            f64_vec_nan_to_null_array(res.author_switch_probabilities),
            true,
        ),
        (
            "null_switch_mean",
            f64_vec_nan_to_null_array(res.author_null_switch_means),
            true,
        ),
        (
            "null_switch_std",
            f64_vec_nan_to_null_array(res.author_null_switch_stds),
            true,
        ),
        (
            "switch_z_score",
            f64_vec_nan_to_null_array(res.author_switch_z_scores),
            true,
        ),
        (
            "relative_switching",
            f64_vec_nan_to_null_array(res.author_relative_switching),
            true,
        ),
    ])?;

    Ok((papers_table, authors_table))
}

// ============================================================================
// 6. Impact Indices (h-index, g-index, c-index, p-index, Q-factor)
// ============================================================================

/// Batch compute Hirsch's h-index per entity (supports integer and floating-point citations).
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_h_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    if e_arr.len() != c_arr.len() {
        return Err(PyValueError::new_err(
            "entity_ids and citations must have identical lengths",
        ));
    }
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let n = interner.len();

    let scores = if is_float_array(c_arr.as_ref()) {
        let vals = extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_h_index_f64(&off, &grp)
        })
        .map_err(to_py_err)?
    } else {
        let vals = extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_h_index(&off, &grp)
        })
        .map_err(to_py_err)?
    };

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("h_index", u32_vec_to_array(scores), false),
    ])
}

/// Batch compute Egghe's g-index per entity (supports integer and floating-point citations).
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_g_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    if e_arr.len() != c_arr.len() {
        return Err(PyValueError::new_err(
            "entity_ids and citations must have identical lengths",
        ));
    }
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let n = interner.len();

    let scores = if is_float_array(c_arr.as_ref()) {
        let vals = extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_g_index_f64(&off, &grp)
        })
        .map_err(to_py_err)?
    } else {
        let vals = extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_g_index(&off, &grp)
        })
        .map_err(to_py_err)?
    };

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("g_index", u32_vec_to_array(scores), false),
    ])
}

/// Batch compute c-index (maximum citation count) per entity.
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_c_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    if e_arr.len() != c_arr.len() {
        return Err(PyValueError::new_err(
            "entity_ids and citations must have identical lengths",
        ));
    }
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let n = interner.len();

    if is_float_array(c_arr.as_ref()) {
        let vals = extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?;
        let scores = py
            .detach(|| {
                let (off, grp) = group_by_node(n, &e_nodes, &vals);
                core_compute_c_index_f64(&off, &grp)
            })
            .map_err(to_py_err)?;
        build_py_table(vec![
            ("entity_id", interner.materialize_all()?, false),
            ("c_index", f64_vec_to_array(scores), false),
        ])
    } else {
        let vals = extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?;
        let scores = py
            .detach(|| {
                let (off, grp) = group_by_node(n, &e_nodes, &vals);
                core_compute_c_index(&off, &grp)
            })
            .map_err(to_py_err)?;
        build_py_table(vec![
            ("entity_id", interner.materialize_all()?, false),
            ("c_index", u32_vec_to_array(scores), false),
        ])
    }
}

/// Batch compute p-index (count of cited publications with `c > 0`) per entity.
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_p_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    if e_arr.len() != c_arr.len() {
        return Err(PyValueError::new_err(
            "entity_ids and citations must have identical lengths",
        ));
    }
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let n = interner.len();

    let scores = if is_float_array(c_arr.as_ref()) {
        let vals = extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_p_index_f64(&off, &grp)
        })
        .map_err(to_py_err)?
    } else {
        let vals = extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_p_index(&off, &grp)
        })
        .map_err(to_py_err)?
    };

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("p_index", u32_vec_to_array(scores), false),
    ])
}

/// Batch compute Sinatra et al. (2016 *Science*) Q-factor per entity.
#[pyfunction]
#[pyo3(signature = (entity_ids, citations, *, baseline = "global_mean", mu_p = None))]
pub fn compute_q_factor(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
    baseline: &str,
    mu_p: Option<f64>,
) -> PyResult<PyTable> {
    let base = parse_q_baseline(baseline, mu_p)?;
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    if e_arr.len() != c_arr.len() {
        return Err(PyValueError::new_err(
            "entity_ids and citations must have identical lengths",
        ));
    }
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let n = interner.len();

    let scores = if is_float_array(c_arr.as_ref()) {
        let vals = extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_q_factor(&off, &grp, base)
        })
        .map_err(to_py_err)?
    } else {
        let vals = extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?;
        py.detach(|| {
            let (off, grp) = group_by_node(n, &e_nodes, &vals);
            core_compute_q_factor_u32(&off, &grp, base)
        })
        .map_err(to_py_err)?
    };

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("q_factor", opt_f64_vec_to_array(scores), true),
    ])
}

// ============================================================================
// 7. Career Hot-Streak DP & Yearly Productivity Trajectory
// ============================================================================

/// Detect career hot streaks via exact 1D dynamic programming (Liu et al. 2018/2021).
///
/// Returns `(authors_table, streaks_table)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    author_ids,
    paper_ids,
    years,
    citations,
    *,
    max_k = 1,
    l1_lambda = 1.0,
    log_offset = 1.0,
    hot_only = false,
    penalty_mode = "full",
    allow_start_at_zero = true,
    min_window = 5,
    window_fraction = 0.1,
    grid_points = 33,
))]
pub fn career_hotstreak(
    py: Python<'_>,
    author_ids: AnyArray,
    paper_ids: AnyArray,
    years: AnyArray,
    citations: AnyArray,
    max_k: u8,
    l1_lambda: f64,
    log_offset: f64,
    hot_only: bool,
    penalty_mode: &str,
    allow_start_at_zero: bool,
    min_window: usize,
    window_fraction: f64,
    grid_points: usize,
) -> PyResult<(PyTable, PyTable)> {
    let pmode = parse_penalty_mode(penalty_mode)?;
    let a_arr = extract_array(author_ids)?;
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(years)?;
    let c_arr = extract_array(citations)?;
    let n_rows = a_arr.len();
    if p_arr.len() != n_rows || y_arr.len() != n_rows || c_arr.len() != n_rows {
        return Err(PyValueError::new_err(
            "author_ids, paper_ids, years, and citations must have identical lengths",
        ));
    }

    let mut author_interner = IdColumnInterner::new();
    let mut paper_interner = IdColumnInterner::new();
    let a_nodes = author_interner.intern_array(a_arr.as_ref(), "author_ids")?;
    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_vec(y_arr.as_ref(), "years")?;
    let c_vals = extract_f64_vec(c_arr.as_ref(), "citations")?;
    let n_authors = author_interner.len();

    let cfg = HotStreakConfig {
        max_k,
        l1_lambda,
        log_offset,
        hot_only,
        penalty_mode: pmode,
        allow_start_at_zero,
        min_window,
        window_fraction,
        grid_points,
    };

    let results = py
        .detach(|| -> scisci_core::Result<_> {
            let (offsets, indices) = group_indices_by_node(n_authors, &a_nodes);
            let mut g_years = Vec::with_capacity(indices.len());
            let mut g_papers = Vec::with_capacity(indices.len());
            let mut g_cites = Vec::with_capacity(indices.len());
            for idx in indices {
                g_years.push(y_vals[idx]);
                g_papers.push(p_nodes[idx]);
                g_cites.push(c_vals[idx]);
            }
            core_compute_career_hotstreak(&offsets, &g_years, &g_papers, &g_cites, &cfg)
        })
        .map_err(to_py_err)?;

    let mut streak_counts = Vec::with_capacity(n_authors);
    let mut baselines = Vec::with_capacity(n_authors);
    let mut errors = Vec::with_capacity(n_authors);
    let mut objectives = Vec::with_capacity(n_authors);
    let mut window_sizes = Vec::with_capacity(n_authors);

    let mut s_author = Vec::new();
    let mut s_idx = Vec::new();
    let mut s_gamma = Vec::new();
    let mut s_start = Vec::new();
    let mut s_end = Vec::new();
    let mut s_sm_start = Vec::new();
    let mut s_sm_end = Vec::new();

    for (a_idx, res) in results.into_iter().enumerate() {
        streak_counts.push(res.streak_count);
        baselines.push(res.baseline);
        errors.push(res.error);
        objectives.push(res.objective);
        window_sizes.push(res.window_size);
        let a_id = a_idx as NodeId;
        for (k_i, seg) in res.streaks.into_iter().enumerate() {
            s_author.push(a_id);
            s_idx.push(k_i as u32);
            s_gamma.push(seg.gamma);
            s_start.push(seg.start);
            s_end.push(seg.end);
            s_sm_start.push(seg.smoothed_start);
            s_sm_end.push(seg.smoothed_end);
        }
    }

    let authors_table = build_py_table(vec![
        ("author_id", author_interner.materialize_all()?, false),
        ("streak_count", u8_vec_to_array(streak_counts), false),
        ("baseline", f64_vec_nan_to_null_array(baselines), true),
        ("error", f64_vec_nan_to_null_array(errors), true),
        ("objective", f64_vec_nan_to_null_array(objectives), true),
        ("window_size", u32_vec_to_array(window_sizes), false),
    ])?;

    let streaks_table = build_py_table(vec![
        ("author_id", author_interner.materialize(&s_author)?, false),
        ("streak_index", u32_vec_to_array(s_idx), false),
        ("gamma", f64_vec_nan_to_null_array(s_gamma), true),
        ("start", u32_vec_to_array(s_start), false),
        ("end", u32_vec_to_array(s_end), false),
        ("smoothed_start", u32_vec_to_array(s_sm_start), false),
        ("smoothed_end", u32_vec_to_array(s_sm_end), false),
    ])?;

    Ok((authors_table, streaks_table))
}

/// Fit continuous 2-segment piecewise-linear productivity trajectories (Way et al. 2017 *PNAS*).
#[pyfunction]
#[pyo3(signature = (author_ids, years, counts, *, fill_missing_years = true))]
pub fn yearly_productivity_trajectory(
    py: Python<'_>,
    author_ids: AnyArray,
    years: AnyArray,
    counts: AnyArray,
    fill_missing_years: bool,
) -> PyResult<PyTable> {
    let a_arr = extract_array(author_ids)?;
    let y_arr = extract_array(years)?;
    let c_arr = extract_array(counts)?;
    let n_rows = a_arr.len();
    if y_arr.len() != n_rows || c_arr.len() != n_rows {
        return Err(PyValueError::new_err(
            "author_ids, years, and counts must have identical lengths",
        ));
    }

    let mut author_interner = IdColumnInterner::new();
    let a_nodes = author_interner.intern_array(a_arr.as_ref(), "author_ids")?;
    let y_vals = extract_i16_vec(y_arr.as_ref(), "years")?;
    let c_vals = extract_f64_vec(c_arr.as_ref(), "counts")?;
    let n_authors = author_interner.len();

    let results = py
        .detach(|| -> scisci_core::Result<_> {
            let (offsets, indices) = group_indices_by_node(n_authors, &a_nodes);
            let mut g_years = Vec::with_capacity(indices.len());
            let mut g_counts = Vec::with_capacity(indices.len());
            for idx in indices {
                g_years.push(y_vals[idx]);
                g_counts.push(c_vals[idx]);
            }
            core_yearly_productivity_trajectory(&offsets, &g_years, &g_counts, fill_missing_years)
        })
        .map_err(to_py_err)?;

    let mut t_breaks = Vec::with_capacity(n_authors);
    let mut bs = Vec::with_capacity(n_authors);
    let mut m1s = Vec::with_capacity(n_authors);
    let mut m2s = Vec::with_capacity(n_authors);
    let mut rsss = Vec::with_capacity(n_authors);
    for opt in results {
        match opt {
            Some(r) => {
                t_breaks.push(Some(r.t_break));
                bs.push(Some(r.b));
                m1s.push(Some(r.m1));
                m2s.push(Some(r.m2));
                rsss.push(Some(r.rss));
            }
            None => {
                t_breaks.push(None);
                bs.push(None);
                m1s.push(None);
                m2s.push(None);
                rsss.push(None);
            }
        }
    }

    build_py_table(vec![
        ("author_id", author_interner.materialize_all()?, false),
        ("t_break", opt_f64_vec_to_array(t_breaks), true),
        ("b", opt_f64_vec_to_array(bs), true),
        ("m1", opt_f64_vec_to_array(m1s), true),
        ("m2", opt_f64_vec_to_array(m2s), true),
        ("rss", opt_f64_vec_to_array(rsss), true),
    ])
}

// ============================================================================
// 8. Scientific Credit Allocation (Shen & Barabasi 2014; Radicchi 2009)
// ============================================================================

/// Compute static Shen & Barabasi (2014 *PNAS*) collective credit share for focal papers.
#[pyfunction]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    pa_paper_ids,
    pa_author_ids,
    focus_paper_ids,
    *,
    normed = true,
))]
pub fn credit_share(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
    focus_paper_ids: AnyArray,
    normed: bool,
) -> PyResult<PyTable> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    if pa_p_arr.len() != pa_a_arr.len() {
        return Err(PyValueError::new_err(
            "pa_paper_ids and pa_author_ids must have identical lengths",
        ));
    }
    let focus_arr = extract_array(focus_paper_ids)?;

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let focus_nodes = paper_interner.intern_array(focus_arr.as_ref(), "focus_paper_ids")?;

    let n_papers = paper_interner.len();
    let n_authors = author_interner.len();
    let cfg = CreditShareConfig { normed };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let paper_authors = CsrGraph::from_rectangular_edges(
                n_papers,
                n_authors,
                &pa_p_nodes,
                &pa_a_nodes,
                false,
            )?;
            core_credit_share(&out_refs, &in_cites, &paper_authors, &focus_nodes, &cfg)
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "author_id",
            author_interner.materialize(&res.author_ids)?,
            false,
        ),
        (
            "credit_share",
            f64_vec_nan_to_null_array(res.credit_share),
            true,
        ),
    ])
}

/// Compute temporal cumulative Shen & Barabasi (2014 *PNAS*) credit share by citing year.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    pa_paper_ids,
    pa_author_ids,
    paper_ids,
    pub_years,
    focus_paper_ids,
    *,
    normed = true,
))]
pub fn credit_share_temporal(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
    paper_ids: AnyArray,
    pub_years: AnyArray,
    focus_paper_ids: AnyArray,
    normed: bool,
) -> PyResult<PyTable> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    if pa_p_arr.len() != pa_a_arr.len() {
        return Err(PyValueError::new_err(
            "pa_paper_ids and pa_author_ids must have identical lengths",
        ));
    }
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(pub_years)?;
    if p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids and pub_years must have identical lengths",
        ));
    }
    let focus_arr = extract_array(focus_paper_ids)?;

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
    let focus_nodes = paper_interner.intern_array(focus_arr.as_ref(), "focus_paper_ids")?;

    let n_papers = paper_interner.len();
    let n_authors = author_interner.len();
    let mut dense_years = vec![MISSING_YEAR; n_papers];
    for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
        if yr != MISSING_YEAR {
            dense_years[p as usize] = yr;
        }
    }
    let cfg = CreditShareConfig { normed };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let paper_authors = CsrGraph::from_rectangular_edges(
                n_papers,
                n_authors,
                &pa_p_nodes,
                &pa_a_nodes,
                false,
            )?;
            core_credit_share_temporal(
                &out_refs,
                &in_cites,
                &paper_authors,
                &dense_years,
                &focus_nodes,
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "author_id",
            author_interner.materialize(&res.author_ids)?,
            false,
        ),
        ("year", i16_vec_to_array(res.years), false),
        (
            "credit_share",
            f64_vec_nan_to_null_array(res.credit_share),
            true,
        ),
    ])
}

/// Compute Radicchi et al. (2009) diffusion of scientific credit via exact factored 3-SpMV.
///
/// Returns `(table["author_id", "credit"], {"converged": bool, "iterations": int})`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    pa_paper_ids,
    pa_author_ids,
    *,
    team_size_paper_ids = None,
    team_sizes = None,
    alpha = 0.9,
    max_iter = 100,
    tol = 1e-10,
    exclude_self_citations = false,
))]
pub fn diffusion_of_scientific_credit(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
    team_size_paper_ids: Option<AnyArray>,
    team_sizes: Option<AnyArray>,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    exclude_self_citations: bool,
) -> PyResult<(PyTable, Py<PyDict>)> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    if pa_p_arr.len() != pa_a_arr.len() {
        return Err(PyValueError::new_err(
            "pa_paper_ids and pa_author_ids must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;

    let ts_pairs: Option<(Vec<NodeId>, Vec<u32>)> = match (team_size_paper_ids, team_sizes) {
        (None, None) => None,
        (Some(tp), Some(ts)) => {
            let tp_arr = extract_array(tp)?;
            let ts_arr = extract_array(ts)?;
            let ts_vals = extract_u32_vec(ts_arr.as_ref(), "team_sizes")?;
            if tp_arr.len() != ts_vals.len() {
                return Err(PyValueError::new_err(
                    "team_size_paper_ids and team_sizes must have identical lengths",
                ));
            }
            let tp_nodes = paper_interner.intern_array(tp_arr.as_ref(), "team_size_paper_ids")?;
            Some((tp_nodes, ts_vals))
        }
        _ => {
            return Err(PyValueError::new_err(
                "team_size_paper_ids and team_sizes must both be provided together",
            ));
        }
    };

    let n_papers = paper_interner.len();
    let n_authors = author_interner.len();
    let cfg = DiffusionCreditConfig {
        alpha,
        max_iter,
        tol,
        exclude_self_citations,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let author_paper = BipartiteGraph::from_unweighted_edges(
                n_authors,
                n_papers,
                &pa_a_nodes,
                &pa_p_nodes,
            )?;
            let dense_ts: Option<Vec<u32>> = ts_pairs.map(|(tp_nodes, ts_vals)| {
                let mut dense: Vec<u32> = (0..n_papers)
                    .map(|p| author_paper.col_degree(p as NodeId) as u32)
                    .collect();
                for (&p, &sz) in tp_nodes.iter().zip(ts_vals.iter()) {
                    dense[p as usize] = sz;
                }
                dense
            });
            core_diffusion_of_scientific_credit(
                &out_refs,
                &in_cites,
                &author_paper,
                dense_ts.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    let table = build_py_table(vec![
        ("author_id", author_interner.materialize_all()?, false),
        ("credit", f64_vec_to_array(res.scores), false),
    ])?;
    let meta = PyDict::new(py);
    meta.set_item("converged", res.converged)?;
    meta.set_item("iterations", res.iterations)?;
    Ok((table, meta.unbind()))
}

// ============================================================================
// 9. Field Citation Rate & Relative Citation Ratio (Hutchins 2016 / NIH iCite)
// ============================================================================

/// Compute Hutchins et al. (2016 *PLOS Biology*) 2-hop co-citation Field Citation Rate (`FCR`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    citing_paper_ids,
    cited_paper_ids,
    jcr_paper_ids,
    paper_jcr,
    *,
    year_paper_ids = None,
    pub_years = None,
    focus_paper_ids = None,
    weighting = "unique",
    max_citing_year = None,
    fallback_own_jcr = false,
    include_focal_paper = false,
))]
pub fn field_citation_rate(
    py: Python<'_>,
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    jcr_paper_ids: AnyArray,
    paper_jcr: AnyArray,
    year_paper_ids: Option<AnyArray>,
    pub_years: Option<AnyArray>,
    focus_paper_ids: Option<AnyArray>,
    weighting: &str,
    max_citing_year: Option<i16>,
    fallback_own_jcr: bool,
    include_focal_paper: bool,
) -> PyResult<PyTable> {
    let w_mode = parse_cocitation_weighting(weighting)?;
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }
    let jcr_p_arr = extract_array(jcr_paper_ids)?;
    let jcr_v_arr = extract_array(paper_jcr)?;
    if jcr_p_arr.len() != jcr_v_arr.len() {
        return Err(PyValueError::new_err(
            "jcr_paper_ids and paper_jcr must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let jcr_nodes = paper_interner.intern_array(jcr_p_arr.as_ref(), "jcr_paper_ids")?;
    let jcr_vals = extract_f64_nullable_as_nan(jcr_v_arr.as_ref(), "paper_jcr")?;

    let year_pairs: Option<(Vec<NodeId>, Vec<i16>)> = match (year_paper_ids, pub_years) {
        (None, None) => None,
        (Some(_), None) => {
            return Err(PyValueError::new_err(
                "year_paper_ids provided without pub_years",
            ));
        }
        (Some(yp), Some(py_any)) => {
            let yp_arr = extract_array(yp)?;
            let py_arr = extract_array(py_any)?;
            let y_vals = extract_i16_nullable_as_missing(py_arr.as_ref(), "pub_years")?;
            if yp_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(
                    "year_paper_ids and pub_years must have identical lengths",
                ));
            }
            let yp_nodes = paper_interner.intern_array(yp_arr.as_ref(), "year_paper_ids")?;
            Some((yp_nodes, y_vals))
        }
        (None, Some(py_any)) => {
            let py_arr = extract_array(py_any)?;
            let y_vals = extract_i16_nullable_as_missing(py_arr.as_ref(), "pub_years")?;
            if y_vals.len() != jcr_nodes.len() {
                return Err(PyValueError::new_err(
                    "pub_years length must match jcr_paper_ids length when year_paper_ids is omitted",
                ));
            }
            Some((jcr_nodes.clone(), y_vals))
        }
    };

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let n_papers = paper_interner.len();
    let mut dense_jcr = vec![f64::NAN; n_papers];
    for (&p, &v) in jcr_nodes.iter().zip(jcr_vals.iter()) {
        dense_jcr[p as usize] = v;
    }
    let dense_years = year_pairs.map(|(y_nodes, y_vals)| {
        let mut dense = vec![MISSING_YEAR; n_papers];
        for (&p, &yr) in y_nodes.iter().zip(y_vals.iter()) {
            if yr != MISSING_YEAR {
                dense[p as usize] = yr;
            }
        }
        dense
    });

    let cfg = FcrConfig {
        weighting: w_mode,
        max_citing_year,
        fallback_own_jcr,
        include_focal_paper,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            core_field_citation_rate(
                &out_refs,
                &in_cites,
                &dense_jcr,
                dense_years.as_deref(),
                focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        ("fcr", f64_vec_nan_to_null_array(res.fcr), true),
        ("citing_count", u32_vec_to_array(res.citing_count), false),
        ("cocited_count", u32_vec_to_array(res.cocited_count), false),
        (
            "cocitation_incidences",
            u64_vec_to_array(res.cocitation_incidences),
            false,
        ),
    ])
}

/// Compute annualized Article Citation Rate `ACR(p) = C(p) / (eval_year - pub_year)`.
#[pyfunction]
#[pyo3(signature = (paper_ids, citation_counts, pub_years, *, eval_year, min_age_years = 1))]
pub fn article_citation_rate(
    py: Python<'_>,
    paper_ids: AnyArray,
    citation_counts: AnyArray,
    pub_years: AnyArray,
    eval_year: i16,
    min_age_years: i16,
) -> PyResult<PyTable> {
    let pid_arr = extract_array(paper_ids)?;
    let cite_arr = extract_array(citation_counts)?;
    let yr_arr = extract_array(pub_years)?;
    if pid_arr.len() != cite_arr.len() || pid_arr.len() != yr_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids, citation_counts, and pub_years must have identical lengths",
        ));
    }
    let counts = extract_u32_nullable_as_zero(cite_arr.as_ref(), "citation_counts")?;
    let years = extract_i16_nullable_as_missing(yr_arr.as_ref(), "pub_years")?;

    let acr = py
        .detach(|| core_article_citation_rate(&counts, &years, eval_year, min_age_years))
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("paper_id", pid_arr, false),
        ("acr", f64_vec_nan_to_null_array(acr), true),
    ])
}

/// Compute publication-year calibrated Expected Citation Rates (`ECR`) and Relative Citation
/// Ratios (`RCR = ACR / ECR`) following Hutchins et al. (2016 *PLOS Biology*).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    paper_ids,
    acr,
    fcr,
    pub_years,
    *,
    benchmark_mask = None,
    regression = "binned_median_ols",
    num_bins = 20,
    calibrate_median = true,
))]
pub fn relative_citation_ratio(
    py: Python<'_>,
    paper_ids: AnyArray,
    acr: AnyArray,
    fcr: AnyArray,
    pub_years: AnyArray,
    benchmark_mask: Option<AnyArray>,
    regression: &str,
    num_bins: usize,
    calibrate_median: bool,
) -> PyResult<PyTable> {
    let reg = parse_rcr_regression(regression)?;
    let pid_arr = extract_array(paper_ids)?;
    let acr_arr = extract_array(acr)?;
    let fcr_arr = extract_array(fcr)?;
    let yr_arr = extract_array(pub_years)?;
    let n = pid_arr.len();
    if acr_arr.len() != n || fcr_arr.len() != n || yr_arr.len() != n {
        return Err(PyValueError::new_err(
            "paper_ids, acr, fcr, and pub_years must have identical lengths",
        ));
    }
    let acr_vals = extract_f64_nullable_as_nan(acr_arr.as_ref(), "acr")?;
    let fcr_vals = extract_f64_nullable_as_nan(fcr_arr.as_ref(), "fcr")?;
    let yr_vals = extract_i16_nullable_as_missing(yr_arr.as_ref(), "pub_years")?;
    let mask_vals = match benchmark_mask {
        Some(m) => {
            let m_arr = extract_array(m)?;
            let vals = extract_bool_vec(m_arr.as_ref(), "benchmark_mask")?;
            if vals.len() != n {
                return Err(PyValueError::new_err(
                    "benchmark_mask length must match paper_ids length",
                ));
            }
            Some(vals)
        }
        None => None,
    };

    let cfg = RcrConfig {
        regression: reg,
        num_bins,
        calibrate_median,
    };

    let res = py
        .detach(|| {
            core_relative_citation_ratio(&acr_vals, &fcr_vals, &yr_vals, mask_vals.as_deref(), &cfg)
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("paper_id", pid_arr, false),
        ("ecr", f64_vec_nan_to_null_array(res.ecr), true),
        ("rcr", f64_vec_nan_to_null_array(res.rcr), true),
    ])
}

// ============================================================================
// 10. Chaperone Venue Index (Sekara 2018), Team Freshness (Zeng 2021), Geo (Lin 2023)
// ============================================================================

/// Compute Sekara et al. (2018 *PNAS*) venue-level chaperone effect null-model index `C(v)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    paper_ids,
    venue_ids,
    paper_years,
    pa_paper_ids,
    pa_author_ids,
    *,
    pa_author_positions = None,
    n_shuffles = 100,
    seed = 42,
    senior_role = "last",
    include_solo = true,
    strict_prior_year = true,
    eval_start_year = None,
))]
pub fn chaperone_venue_index(
    py: Python<'_>,
    paper_ids: AnyArray,
    venue_ids: AnyArray,
    paper_years: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
    pa_author_positions: Option<AnyArray>,
    n_shuffles: u32,
    seed: u64,
    senior_role: &str,
    include_solo: bool,
    strict_prior_year: bool,
    eval_start_year: Option<i16>,
) -> PyResult<PyTable> {
    let role = parse_senior_role(senior_role)?;
    let p_arr = extract_array(paper_ids)?;
    let v_arr = extract_array(venue_ids)?;
    let y_arr = extract_array(paper_years)?;
    if p_arr.len() != v_arr.len() || p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids, venue_ids, and paper_years must have identical lengths",
        ));
    }
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    if pa_p_arr.len() != pa_a_arr.len() {
        return Err(PyValueError::new_err(
            "pa_paper_ids and pa_author_ids must have identical lengths",
        ));
    }
    let pa_pos_vals = match pa_author_positions {
        Some(pos) => {
            let pos_arr = extract_array(pos)?;
            let vals = extract_i32_vec(pos_arr.as_ref(), "pa_author_positions")?;
            if vals.len() != pa_p_arr.len() {
                return Err(PyValueError::new_err(
                    "pa_author_positions length must match pa_paper_ids length",
                ));
            }
            Some(vals)
        }
        None => None,
    };

    let mut paper_interner = IdColumnInterner::with_capacity(p_arr.len());
    let mut venue_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();

    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    if p_nodes.len() != paper_interner.len() {
        return Err(PyValueError::new_err("paper_ids must contain unique IDs"));
    }
    let v_nodes = venue_interner.intern_array(v_arr.as_ref(), "venue_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "paper_years")?;

    let pa_p_lookup = paper_interner.lookup_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes_all = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;

    let mut matched_p = Vec::with_capacity(pa_p_lookup.len());
    let mut matched_a = Vec::with_capacity(pa_p_lookup.len());
    let mut matched_pos = Vec::new();
    if pa_pos_vals.is_some() {
        matched_pos.reserve(pa_p_lookup.len());
    }
    for (idx, opt_p) in pa_p_lookup.into_iter().enumerate() {
        if let Some(p) = opt_p {
            matched_p.push(p);
            matched_a.push(pa_a_nodes_all[idx]);
            if let Some(ref pos) = pa_pos_vals {
                matched_pos.push((pos[idx], idx));
            }
        }
    }

    let n_papers = paper_interner.len();
    let cfg = ChaperoneConfig {
        n_shuffles,
        seed,
        senior_role: role,
        include_solo,
        strict_prior_year,
        eval_start_year,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let (pa_offsets, pa_authors) = if pa_pos_vals.is_some() {
                let (offsets, indices) = group_indices_by_node(n_papers, &matched_p);
                let mut authors_ordered = Vec::with_capacity(indices.len());
                let mut slice_buf: Vec<(i32, usize, NodeId)> = Vec::new();
                for p in 0..n_papers {
                    let s = offsets[p] as usize;
                    let e = offsets[p + 1] as usize;
                    slice_buf.clear();
                    for &row_i in &indices[s..e] {
                        let (pos_val, orig_idx) = matched_pos[row_i];
                        slice_buf.push((pos_val, orig_idx, matched_a[row_i]));
                    }
                    slice_buf.sort_unstable_by_key(|&(pos_val, orig_idx, _)| (pos_val, orig_idx));
                    for &(_, _, a) in &slice_buf {
                        authors_ordered.push(a);
                    }
                }
                (offsets, authors_ordered)
            } else {
                group_by_node(n_papers, &matched_p, &matched_a)
            };
            core_chaperone_venue_index(&v_nodes, &y_vals, &pa_offsets, &pa_authors, &cfg)
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "venue_id",
            venue_interner.materialize(&res.venue_ids)?,
            false,
        ),
        ("n_new", u32_vec_to_array(res.n_new), false),
        ("n_chaperoned", u32_vec_to_array(res.n_chaperoned), false),
        ("n_established", u32_vec_to_array(res.n_established), false),
        (
            "observed_ratio",
            f64_vec_nan_to_null_array(res.observed_ratio),
            true,
        ),
        (
            "null_mean_ratio",
            f64_vec_nan_to_null_array(res.null_mean_ratio),
            true,
        ),
        (
            "null_std_ratio",
            f64_vec_nan_to_null_array(res.null_std_ratio),
            true,
        ),
        (
            "chaperone_index",
            f64_vec_nan_to_null_array(res.chaperone_index),
            true,
        ),
        (
            "chaperoned_share",
            f64_vec_nan_to_null_array(res.chaperoned_share),
            true,
        ),
        (
            "valid_shuffles",
            u32_vec_to_array(res.valid_shuffles),
            false,
        ),
    ])
}

/// Compute Zeng et al. (2021 *Nature Human Behaviour*) team freshness, prior familiarity,
/// newcomer share, and career newcomer fraction in $O(|PAA|)$ memory.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    paper_ids,
    paper_years,
    pa_paper_ids,
    pa_author_ids,
    *,
    focus_paper_ids = None,
    strict_prior_year = true,
    max_team_size = None,
))]
pub fn team_freshness(
    py: Python<'_>,
    paper_ids: AnyArray,
    paper_years: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
    focus_paper_ids: Option<AnyArray>,
    strict_prior_year: bool,
    max_team_size: Option<usize>,
) -> PyResult<PyTable> {
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(paper_years)?;
    if p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids and paper_years must have identical lengths",
        ));
    }
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    if pa_p_arr.len() != pa_a_arr.len() {
        return Err(PyValueError::new_err(
            "pa_paper_ids and pa_author_ids must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();

    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "paper_years")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;

    let focus_nodes = match focus_paper_ids {
        Some(f) => {
            let f_arr = extract_array(f)?;
            Some(paper_interner.intern_array(f_arr.as_ref(), "focus_paper_ids")?)
        }
        None => None,
    };

    let n_papers = paper_interner.len();
    let mut dense_years = vec![MISSING_YEAR; n_papers];
    for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
        if yr != MISSING_YEAR {
            dense_years[p as usize] = yr;
        }
    }

    let cfg = TeamFreshnessConfig {
        strict_prior_year,
        max_team_size,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let (pa_offsets, pa_authors) = group_by_node(n_papers, &pa_p_nodes, &pa_a_nodes);
            core_team_freshness(
                &pa_offsets,
                &pa_authors,
                &dense_years,
                focus_nodes.as_deref(),
                &cfg,
            )
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        ("freshness", f64_vec_nan_to_null_array(res.freshness), true),
        (
            "prior_familiarity",
            f64_vec_nan_to_null_array(res.prior_familiarity),
            true,
        ),
        (
            "repeat_pair_share",
            f64_vec_nan_to_null_array(res.repeat_pair_share),
            true,
        ),
        (
            "newcomer_share",
            f64_vec_nan_to_null_array(res.newcomer_share),
            true,
        ),
        (
            "career_newcomer_fraction",
            f64_vec_nan_to_null_array(res.career_newcomer_fraction),
            true,
        ),
        (
            "repeat_pair_count",
            u64_vec_to_array(res.repeat_pair_count),
            false,
        ),
        ("total_pairs", u64_vec_to_array(res.total_pairs), false),
        ("team_size", u32_vec_to_array(res.team_size), false),
    ])
}

/// Compute Lin, Frey & Wu (2023 *Nature*) geographic team dispersion and remote-collaboration
/// indicators from per-paper affiliation `(latitude, longitude)` coordinates.
#[pyfunction]
#[pyo3(signature = (
    paper_ids,
    latitudes,
    longitudes,
    *,
    remote_threshold_km = 10.0,
    remote_mode = "max",
    earth_radius_km = EARTH_MEAN_RADIUS_KM,
))]
pub fn geo_dispersion(
    py: Python<'_>,
    paper_ids: AnyArray,
    latitudes: AnyArray,
    longitudes: AnyArray,
    remote_threshold_km: f64,
    remote_mode: &str,
    earth_radius_km: f64,
) -> PyResult<PyTable> {
    let rmode = parse_remote_mode(remote_mode)?;
    let p_arr = extract_array(paper_ids)?;
    let lat_arr = extract_array(latitudes)?;
    let lon_arr = extract_array(longitudes)?;
    let n_rows = p_arr.len();
    if lat_arr.len() != n_rows || lon_arr.len() != n_rows {
        return Err(PyValueError::new_err(
            "paper_ids, latitudes, and longitudes must have identical lengths",
        ));
    }

    let mut paper_interner = IdColumnInterner::new();
    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let lat_vals = extract_f64_nullable_as_nan(lat_arr.as_ref(), "latitudes")?;
    let lon_vals = extract_f64_nullable_as_nan(lon_arr.as_ref(), "longitudes")?;
    let n_papers = paper_interner.len();

    let cfg = GeoDispersionConfig {
        remote_threshold_km,
        remote_mode: rmode,
        earth_radius_km,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let (offsets, indices) = group_indices_by_node(n_papers, &p_nodes);
            let mut g_lats = Vec::with_capacity(indices.len());
            let mut g_lons = Vec::with_capacity(indices.len());
            for idx in indices {
                g_lats.push(lat_vals[idx]);
                g_lons.push(lon_vals[idx]);
            }
            core_geo_dispersion(&offsets, &g_lats, &g_lons, &cfg)
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("paper_id", paper_interner.materialize_all()?, false),
        (
            "mean_distance_km",
            f64_vec_nan_to_null_array(res.mean_distance_km),
            true,
        ),
        (
            "max_distance_km",
            f64_vec_nan_to_null_array(res.max_distance_km),
            true,
        ),
        (
            "min_distance_km",
            f64_vec_nan_to_null_array(res.min_distance_km),
            true,
        ),
        (
            "median_distance_km",
            f64_vec_nan_to_null_array(res.median_distance_km),
            true,
        ),
        ("is_remote", opt_bool_vec_to_array(res.is_remote), true),
        (
            "unique_locations",
            u32_vec_to_array(res.unique_locations),
            false,
        ),
        ("valid_points", u32_vec_to_array(res.valid_points), false),
    ])
}

// ============================================================================
// 11. Embedding-Space Scientometric Kernels (Shibayama 2021; Modern Semantic SciSci)
// ============================================================================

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
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }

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
            match &extracted_emb {
                ExtractedEmbeddings::F32 {
                    data,
                    dim,
                    valid_mask,
                } => core_embedding_novelty(
                    &ref_off,
                    &ref_ids,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    &cfg,
                ),
                ExtractedEmbeddings::F64 {
                    data,
                    dim,
                    valid_mask,
                } => core_embedding_novelty(
                    &ref_off,
                    &ref_ids,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    &cfg,
                ),
            }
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
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }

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
            match &extracted_emb {
                ExtractedEmbeddings::F32 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_reference_distance(
                    &focus_nodes,
                    &ref_off,
                    &ref_ids,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                ),
                ExtractedEmbeddings::F64 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_reference_distance(
                    &focus_nodes,
                    &ref_off,
                    &ref_ids,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                ),
            }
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
    if citing_arr.len() != cited_arr.len() {
        return Err(PyValueError::new_err(
            "citing_paper_ids and cited_paper_ids must have identical lengths",
        ));
    }

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;

    let year_pairs: Option<(Vec<NodeId>, Vec<i16>)> = match (paper_ids, pub_years) {
        (None, None) => None,
        (Some(p_ids), Some(p_yrs)) => {
            let p_arr = extract_array(p_ids)?;
            let y_arr = extract_array(p_yrs)?;
            let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
            if p_arr.len() != y_vals.len() {
                return Err(PyValueError::new_err(
                    "paper_ids and pub_years must have identical lengths",
                ));
            }
            let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
            Some((p_nodes, y_vals))
        }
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
    let dense_years = year_pairs.map(|(p_nodes, y_vals)| {
        let mut dense = vec![MISSING_YEAR; n_papers];
        for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
            if yr != MISSING_YEAR {
                dense[p as usize] = yr;
            }
        }
        dense
    });

    let cfg = SemanticDisruptionConfig {
        cite_window,
        ref_window,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs = CsrGraph::from_edges(n_papers, &citing_nodes, &cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            match &extracted_emb {
                ExtractedEmbeddings::F32 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_disruption(
                    &focus_nodes,
                    &out_refs,
                    &in_cites,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    dense_years.as_deref(),
                    &cfg,
                ),
                ExtractedEmbeddings::F64 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_disruption(
                    &focus_nodes,
                    &out_refs,
                    &in_cites,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    dense_years.as_deref(),
                    &cfg,
                ),
            }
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
    if pa_a_arr.len() != pa_p_arr.len() {
        return Err(PyValueError::new_err(
            "pa_author_ids and pa_paper_ids must have identical lengths",
        ));
    }
    let p_arr = extract_array(paper_ids)?;
    let y_arr = extract_array(pub_years)?;
    if p_arr.len() != y_arr.len() {
        return Err(PyValueError::new_err(
            "paper_ids and pub_years must have identical lengths",
        ));
    }

    let (mut paper_interner, extracted_emb) = intern_embeddings_first(emb_paper_ids, embeddings)?;
    let mut author_interner = IdColumnInterner::new();

    let p_nodes = paper_interner.intern_array(p_arr.as_ref(), "paper_ids")?;
    let y_vals = extract_i16_nullable_as_missing(y_arr.as_ref(), "pub_years")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;

    let n_authors = author_interner.len();
    let n_papers = paper_interner.len();
    let mut dense_years = vec![MISSING_YEAR; n_papers];
    for (&p, &yr) in p_nodes.iter().zip(y_vals.iter()) {
        if yr != MISSING_YEAR {
            dense_years[p as usize] = yr;
        }
    }

    let cfg = SemanticPivotConfig {
        previous_k,
        year_window,
        strict_prior_year,
    };

    let per_author = py
        .detach(|| -> scisci_core::Result<_> {
            let (ap_off, ap_papers) = group_by_node(n_authors, &pa_a_nodes, &pa_p_nodes);
            match &extracted_emb {
                ExtractedEmbeddings::F32 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_career_pivot(
                    &ap_off,
                    &ap_papers,
                    &dense_years,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    &cfg,
                ),
                ExtractedEmbeddings::F64 {
                    data,
                    dim,
                    valid_mask,
                } => core_semantic_career_pivot(
                    &ap_off,
                    &ap_papers,
                    &dense_years,
                    data.as_slice(),
                    *dim,
                    valid_mask.as_deref(),
                    &cfg,
                ),
            }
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

/// Register all metric bindings onto the `_core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Disruption & multi-dimensional impact
    m.add_function(wrap_pyfunction!(disruption_index, m)?)?;
    m.add_function(wrap_pyfunction!(disruption_nok, m)?)?;
    m.add_function(wrap_pyfunction!(multidimensional_impact, m)?)?;
    // Novelty & recombination
    m.add_function(wrap_pyfunction!(novelty_conventionality, m)?)?;
    m.add_function(wrap_pyfunction!(analytical_commonness, m)?)?;
    m.add_function(wrap_pyfunction!(recombination_novelty, m)?)?;
    // Sleeping Beauty, WSB, NetNormCite
    m.add_function(wrap_pyfunction!(sleeping_beauty, m)?)?;
    m.add_function(wrap_pyfunction!(longterm_impact, m)?)?;
    m.add_function(wrap_pyfunction!(netnormcite_index, m)?)?;
    // Field citation geometry & Rao-Stirling
    m.add_function(wrap_pyfunction!(field_citation_share, m)?)?;
    m.add_function(wrap_pyfunction!(field_citation_strength, m)?)?;
    m.add_function(wrap_pyfunction!(field_citation_distance, m)?)?;
    m.add_function(wrap_pyfunction!(rao_stirling_interdisciplinarity, m)?)?;
    // Career pivot & topics
    m.add_function(wrap_pyfunction!(pivot_score, m)?)?;
    m.add_function(wrap_pyfunction!(career_cociting_network_topics, m)?)?;
    // Impact indices
    m.add_function(wrap_pyfunction!(compute_h_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_g_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_c_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_p_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_q_factor, m)?)?;
    // Trajectories
    m.add_function(wrap_pyfunction!(career_hotstreak, m)?)?;
    m.add_function(wrap_pyfunction!(yearly_productivity_trajectory, m)?)?;
    // Credit allocation
    m.add_function(wrap_pyfunction!(credit_share, m)?)?;
    m.add_function(wrap_pyfunction!(credit_share_temporal, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_of_scientific_credit, m)?)?;
    // RCR / FCR / ACR
    m.add_function(wrap_pyfunction!(field_citation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(article_citation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(relative_citation_ratio, m)?)?;
    // Chaperone, Team Freshness, Geographic Dispersion
    m.add_function(wrap_pyfunction!(chaperone_venue_index, m)?)?;
    m.add_function(wrap_pyfunction!(team_freshness, m)?)?;
    m.add_function(wrap_pyfunction!(geo_dispersion, m)?)?;
    // Embedding-space semantic SciSci
    m.add_function(wrap_pyfunction!(embedding_novelty, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_reference_distance, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_disruption, m)?)?;
    m.add_function(wrap_pyfunction!(semantic_career_pivot, m)?)?;
    Ok(())
}
