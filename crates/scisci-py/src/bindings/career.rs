//! Python Arrow bindings for author, career, credit, team, venue, and trajectory metrics:
//! impact indices (`h`, `g`, `c`, `p`, `Q`), Sleeping Beauty, WSB long-term impact, career
//! hot-streak DP, piecewise-linear productivity trajectory, career co-citing topics, credit
//! share / diffusion, chaperone venue index, team freshness, and geographic dispersion.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::graph::{BipartiteGraph, CsrGraph, MISSING_YEAR};
use scisci_core::metrics::{
    career_cociting_network_topics as core_career_cociting_network_topics,
    chaperone_venue_index as core_chaperone_venue_index, compute_c_index as core_compute_c_index,
    compute_c_index_f64 as core_compute_c_index_f64,
    compute_career_hotstreak as core_compute_career_hotstreak,
    compute_g_index as core_compute_g_index, compute_g_index_f64 as core_compute_g_index_f64,
    compute_h_index as core_compute_h_index, compute_h_index_f64 as core_compute_h_index_f64,
    compute_p_index as core_compute_p_index, compute_p_index_f64 as core_compute_p_index_f64,
    compute_q_factor as core_compute_q_factor, compute_q_factor_u32 as core_compute_q_factor_u32,
    credit_share as core_credit_share, credit_share_temporal as core_credit_share_temporal,
    diffusion_of_scientific_credit as core_diffusion_of_scientific_credit,
    geo_dispersion as core_geo_dispersion, longterm_impact as core_longterm_impact,
    sleeping_beauty as core_sleeping_beauty, team_freshness as core_team_freshness,
    yearly_productivity_trajectory as core_yearly_productivity_trajectory, CareerTopicsConfig,
    ChaperoneConfig, CreditShareConfig, DiffusionCreditConfig, GeoDispersionConfig,
    HotStreakConfig, PenaltyMode, QFactorBaseline, RemoteMode, SeniorRole, TeamFreshnessConfig,
    WsbConfig, EARTH_MEAN_RADIUS_KM,
};
use scisci_core::NodeId;

use crate::arrow_bridge::{
    bool_vec_to_array, build_py_table, extract_array, extract_f64_nullable_as_nan, extract_f64_vec,
    extract_i16_nullable_as_missing, extract_i16_vec, extract_i32_vec,
    extract_u32_nullable_as_zero, extract_u32_vec, f64_vec_nan_to_null_array, f64_vec_to_array,
    group_by_node, group_indices_by_node, i16_vec_missing_to_null_array, i16_vec_to_array,
    is_float_array, opt_bool_vec_to_array, opt_f64_vec_to_array, opt_i16_vec_to_array,
    opt_u32_vec_to_array, to_py_err, u32_vec_to_array, u64_vec_to_array, u8_vec_to_array,
    IdColumnInterner,
};
use crate::bindings::common::{
    check_same_len, convergence_meta, fill_dense_years, intern_id_year_pairs, intern_optional_ids,
    parse_enum,
};

parse_enum!(
    parse_penalty_mode,
    PenaltyMode,
    "penalty_mode",
    "'full' or 'streak_only'",
    {
        "full" => PenaltyMode::Full,
        "streak_only" => PenaltyMode::StreakOnly,
    }
);

parse_enum!(
    parse_senior_role,
    SeniorRole,
    "senior_role",
    "'last' or 'first'",
    {
        "last" => SeniorRole::Last,
        "first" => SeniorRole::First,
    }
);

parse_enum!(
    parse_remote_mode,
    RemoteMode,
    "remote_mode",
    "'max' or 'mean'",
    {
        "max" => RemoteMode::Max,
        "mean" => RemoteMode::Mean,
    }
);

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

// ============================================================================
// 1. Impact Indices (h-index, g-index, c-index, p-index, Q-factor)
// ============================================================================

enum EntityCitations {
    Int(Vec<u32>),
    Float(Vec<f64>),
}

fn intern_entity_citations(
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<(IdColumnInterner, Vec<NodeId>, EntityCitations)> {
    let e_arr = extract_array(entity_ids)?;
    let c_arr = extract_array(citations)?;
    check_same_len("entity_ids", e_arr.len(), "citations", c_arr.len())?;
    let mut interner = IdColumnInterner::new();
    let e_nodes = interner.intern_array(e_arr.as_ref(), "entity_ids")?;
    let cites = if is_float_array(c_arr.as_ref()) {
        EntityCitations::Float(extract_f64_nullable_as_nan(c_arr.as_ref(), "citations")?)
    } else {
        EntityCitations::Int(extract_u32_nullable_as_zero(c_arr.as_ref(), "citations")?)
    };
    Ok((interner, e_nodes, cites))
}

fn run_impact_index_u32<FI, FF>(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
    col_name: &str,
    int_fn: FI,
    float_fn: FF,
) -> PyResult<PyTable>
where
    FI: FnOnce(&[u64], &[u32]) -> scisci_core::Result<Vec<u32>> + Send,
    FF: FnOnce(&[u64], &[f64]) -> scisci_core::Result<Vec<u32>> + Send,
{
    let (interner, e_nodes, cites) = intern_entity_citations(entity_ids, citations)?;
    let n = interner.len();
    let scores = py
        .detach(|| match &cites {
            EntityCitations::Int(vals) => {
                let (off, grp) = group_by_node(n, &e_nodes, vals);
                int_fn(&off, &grp)
            }
            EntityCitations::Float(vals) => {
                let (off, grp) = group_by_node(n, &e_nodes, vals);
                float_fn(&off, &grp)
            }
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        (col_name, u32_vec_to_array(scores), false),
    ])
}

/// Batch compute Hirsch's h-index per entity (supports integer and floating-point citations).
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_h_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    run_impact_index_u32(
        py,
        entity_ids,
        citations,
        "h_index",
        core_compute_h_index,
        core_compute_h_index_f64,
    )
}

/// Batch compute Egghe's g-index per entity (supports integer and floating-point citations).
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_g_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    run_impact_index_u32(
        py,
        entity_ids,
        citations,
        "g_index",
        core_compute_g_index,
        core_compute_g_index_f64,
    )
}

/// Batch compute c-index (maximum citation count) per entity.
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_c_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    let (interner, e_nodes, cites) = intern_entity_citations(entity_ids, citations)?;
    let n = interner.len();
    let score_arr = match &cites {
        EntityCitations::Float(vals) => {
            let scores = py
                .detach(|| {
                    let (off, grp) = group_by_node(n, &e_nodes, vals);
                    core_compute_c_index_f64(&off, &grp)
                })
                .map_err(to_py_err)?;
            f64_vec_to_array(scores)
        }
        EntityCitations::Int(vals) => {
            let scores = py
                .detach(|| {
                    let (off, grp) = group_by_node(n, &e_nodes, vals);
                    core_compute_c_index(&off, &grp)
                })
                .map_err(to_py_err)?;
            u32_vec_to_array(scores)
        }
    };
    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("c_index", score_arr, false),
    ])
}

/// Batch compute p-index (count of cited publications with `c > 0`) per entity.
#[pyfunction]
#[pyo3(signature = (entity_ids, citations))]
pub fn compute_p_index(
    py: Python<'_>,
    entity_ids: AnyArray,
    citations: AnyArray,
) -> PyResult<PyTable> {
    run_impact_index_u32(
        py,
        entity_ids,
        citations,
        "p_index",
        core_compute_p_index,
        core_compute_p_index_f64,
    )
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
    let (interner, e_nodes, cites) = intern_entity_citations(entity_ids, citations)?;
    let n = interner.len();
    let scores = py
        .detach(|| match &cites {
            EntityCitations::Float(vals) => {
                let (off, grp) = group_by_node(n, &e_nodes, vals);
                core_compute_q_factor(&off, &grp, base)
            }
            EntityCitations::Int(vals) => {
                let (off, grp) = group_by_node(n, &e_nodes, vals);
                core_compute_q_factor_u32(&off, &grp, base)
            }
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        ("entity_id", interner.materialize_all()?, false),
        ("q_factor", opt_f64_vec_to_array(scores), true),
    ])
}

// ============================================================================
// 2. Sleeping Beauty & WSB Long-Term Impact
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
    check_same_len("paper_ids", p_arr.len(), "pub_years", py_arr.len())?;
    let cp_arr = extract_array(cited_paper_ids)?;
    let cy_arr = extract_array(citing_years)?;
    check_same_len(
        "cited_paper_ids",
        cp_arr.len(),
        "citing_years",
        cy_arr.len(),
    )?;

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

// ============================================================================
// 3. Career Hot-Streak DP, Productivity Trajectory & Co-Citing Topics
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
    check_same_len(
        "pa_author_ids",
        pa_a_arr.len(),
        "pa_paper_ids",
        pa_p_arr.len(),
    )?;
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;

    let mut author_interner = IdColumnInterner::new();
    let mut paper_interner = IdColumnInterner::new();

    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let (p_nodes, y_vals) = intern_id_year_pairs(
        paper_ids,
        pub_years,
        &mut paper_interner,
        "paper_ids",
        "pub_years",
    )?;
    let focus_authors =
        intern_optional_ids(focus_author_ids, &mut author_interner, "focus_author_ids")?;

    let n_authors = author_interner.len();
    let n_papers = paper_interner.len();
    let dense_years = fill_dense_years(n_papers, &p_nodes, &y_vals);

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
// 4. Scientific Credit Allocation (Shen & Barabasi 2014; Radicchi 2009)
// ============================================================================

struct CreditBaseInputs {
    paper_interner: IdColumnInterner,
    author_interner: IdColumnInterner,
    citing_nodes: Vec<NodeId>,
    cited_nodes: Vec<NodeId>,
    pa_p_nodes: Vec<NodeId>,
    pa_a_nodes: Vec<NodeId>,
}

fn intern_credit_base(
    citing_paper_ids: AnyArray,
    cited_paper_ids: AnyArray,
    pa_paper_ids: AnyArray,
    pa_author_ids: AnyArray,
) -> PyResult<CreditBaseInputs> {
    let citing_arr = extract_array(citing_paper_ids)?;
    let cited_arr = extract_array(cited_paper_ids)?;
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    check_same_len(
        "pa_paper_ids",
        pa_p_arr.len(),
        "pa_author_ids",
        pa_a_arr.len(),
    )?;

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;

    Ok(CreditBaseInputs {
        paper_interner,
        author_interner,
        citing_nodes,
        cited_nodes,
        pa_p_nodes,
        pa_a_nodes,
    })
}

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
    let mut base = intern_credit_base(
        citing_paper_ids,
        cited_paper_ids,
        pa_paper_ids,
        pa_author_ids,
    )?;
    let focus_arr = extract_array(focus_paper_ids)?;
    let focus_nodes = base
        .paper_interner
        .intern_array(focus_arr.as_ref(), "focus_paper_ids")?;

    let n_papers = base.paper_interner.len();
    let n_authors = base.author_interner.len();
    let cfg = CreditShareConfig { normed };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n_papers, &base.citing_nodes, &base.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let paper_authors = CsrGraph::from_rectangular_edges(
                n_papers,
                n_authors,
                &base.pa_p_nodes,
                &base.pa_a_nodes,
                false,
            )?;
            core_credit_share(&out_refs, &in_cites, &paper_authors, &focus_nodes, &cfg)
        })
        .map_err(to_py_err)?;

    build_py_table(vec![
        (
            "paper_id",
            base.paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "author_id",
            base.author_interner.materialize(&res.author_ids)?,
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
    let mut base = intern_credit_base(
        citing_paper_ids,
        cited_paper_ids,
        pa_paper_ids,
        pa_author_ids,
    )?;
    let (p_nodes, y_vals) = intern_id_year_pairs(
        paper_ids,
        pub_years,
        &mut base.paper_interner,
        "paper_ids",
        "pub_years",
    )?;
    let focus_arr = extract_array(focus_paper_ids)?;
    let focus_nodes = base
        .paper_interner
        .intern_array(focus_arr.as_ref(), "focus_paper_ids")?;

    let n_papers = base.paper_interner.len();
    let n_authors = base.author_interner.len();
    let dense_years = fill_dense_years(n_papers, &p_nodes, &y_vals);
    let cfg = CreditShareConfig { normed };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n_papers, &base.citing_nodes, &base.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let paper_authors = CsrGraph::from_rectangular_edges(
                n_papers,
                n_authors,
                &base.pa_p_nodes,
                &base.pa_a_nodes,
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
            base.paper_interner.materialize(&res.paper_ids)?,
            false,
        ),
        (
            "author_id",
            base.author_interner.materialize(&res.author_ids)?,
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
    let mut base = intern_credit_base(
        citing_paper_ids,
        cited_paper_ids,
        pa_paper_ids,
        pa_author_ids,
    )?;

    let ts_pairs: Option<(Vec<NodeId>, Vec<u32>)> = match (team_size_paper_ids, team_sizes) {
        (None, None) => None,
        (Some(tp), Some(ts)) => {
            let tp_arr = extract_array(tp)?;
            let ts_arr = extract_array(ts)?;
            let ts_vals = extract_u32_vec(ts_arr.as_ref(), "team_sizes")?;
            check_same_len(
                "team_size_paper_ids",
                tp_arr.len(),
                "team_sizes",
                ts_vals.len(),
            )?;
            let tp_nodes = base
                .paper_interner
                .intern_array(tp_arr.as_ref(), "team_size_paper_ids")?;
            Some((tp_nodes, ts_vals))
        }
        _ => {
            return Err(PyValueError::new_err(
                "team_size_paper_ids and team_sizes must both be provided together",
            ));
        }
    };

    let n_papers = base.paper_interner.len();
    let n_authors = base.author_interner.len();
    let cfg = DiffusionCreditConfig {
        alpha,
        max_iter,
        tol,
        exclude_self_citations,
    };

    let res = py
        .detach(|| -> scisci_core::Result<_> {
            let out_refs =
                CsrGraph::from_edges(n_papers, &base.citing_nodes, &base.cited_nodes, false)?;
            let in_cites = out_refs.transpose();
            let author_paper = BipartiteGraph::from_unweighted_edges(
                n_authors,
                n_papers,
                &base.pa_a_nodes,
                &base.pa_p_nodes,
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
        ("author_id", base.author_interner.materialize_all()?, false),
        ("credit", f64_vec_to_array(res.scores), false),
    ])?;
    Ok((table, convergence_meta(py, res.converged, res.iterations)?))
}

// ============================================================================
// 5. Chaperone Venue Index (Sekara 2018), Team Freshness (Zeng 2021), Geo (Lin 2023)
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
    check_same_len(
        "pa_paper_ids",
        pa_p_arr.len(),
        "pa_author_ids",
        pa_a_arr.len(),
    )?;
    let pa_pos_vals = match pa_author_positions {
        Some(pos) => {
            let pos_arr = extract_array(pos)?;
            let vals = extract_i32_vec(pos_arr.as_ref(), "pa_author_positions")?;
            check_same_len(
                "pa_author_positions",
                vals.len(),
                "pa_paper_ids",
                pa_p_arr.len(),
            )?;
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
    let pa_p_arr = extract_array(pa_paper_ids)?;
    let pa_a_arr = extract_array(pa_author_ids)?;
    check_same_len(
        "pa_paper_ids",
        pa_p_arr.len(),
        "pa_author_ids",
        pa_a_arr.len(),
    )?;

    let mut paper_interner = IdColumnInterner::new();
    let mut author_interner = IdColumnInterner::new();

    let (p_nodes, y_vals) = intern_id_year_pairs(
        paper_ids,
        paper_years,
        &mut paper_interner,
        "paper_ids",
        "paper_years",
    )?;
    let pa_p_nodes = paper_interner.intern_array(pa_p_arr.as_ref(), "pa_paper_ids")?;
    let pa_a_nodes = author_interner.intern_array(pa_a_arr.as_ref(), "pa_author_ids")?;
    let focus_nodes = intern_optional_ids(focus_paper_ids, &mut paper_interner, "focus_paper_ids")?;

    let n_papers = paper_interner.len();
    let dense_years = fill_dense_years(n_papers, &p_nodes, &y_vals);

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

/// Register author, career, credit, team, venue, and trajectory metric bindings.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Impact indices
    m.add_function(wrap_pyfunction!(compute_h_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_g_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_c_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_p_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_q_factor, m)?)?;
    // Sleeping Beauty & WSB
    m.add_function(wrap_pyfunction!(sleeping_beauty, m)?)?;
    m.add_function(wrap_pyfunction!(longterm_impact, m)?)?;
    // Career trajectories & topics
    m.add_function(wrap_pyfunction!(career_hotstreak, m)?)?;
    m.add_function(wrap_pyfunction!(yearly_productivity_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(career_cociting_network_topics, m)?)?;
    // Credit allocation
    m.add_function(wrap_pyfunction!(credit_share, m)?)?;
    m.add_function(wrap_pyfunction!(credit_share_temporal, m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_of_scientific_credit, m)?)?;
    // Chaperone, Team Freshness, Geographic Dispersion
    m.add_function(wrap_pyfunction!(chaperone_venue_index, m)?)?;
    m.add_function(wrap_pyfunction!(team_freshness, m)?)?;
    m.add_function(wrap_pyfunction!(geo_dispersion, m)?)?;
    Ok(())
}
