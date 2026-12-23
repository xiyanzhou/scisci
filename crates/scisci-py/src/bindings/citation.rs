//! Python Arrow bindings for citation-graph impact metrics: disruption (`CD`/`DI_l`/`DI_nok`),
//! multi-dimensional citation impact, `NetNormCite`, and FCR/ACR/RCR.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::graph::CsrGraph;
use scisci_core::metrics::{
    article_citation_rate as core_article_citation_rate, disruption_index as core_disruption_index,
    disruption_nok as core_disruption_nok, field_citation_rate as core_field_citation_rate,
    multidimensional_impact as core_multidimensional_impact,
    netnormcite_index as core_netnormcite_index,
    relative_citation_ratio as core_relative_citation_ratio, CocitationWeighting, DisruptionConfig,
    FcrConfig, MultidimensionalImpactConfig, NetNormCiteConfig, RcrConfig, RcrRegression,
};

use crate::arrow_bridge::{
    build_py_table, extract_array, extract_bool_vec, extract_f64_nullable_as_nan,
    extract_i16_nullable_as_missing, extract_u32_nullable_as_zero, f64_vec_nan_to_null_array,
    i16_vec_missing_to_null_array, to_py_err, u32_vec_to_array, u64_vec_to_array, IdColumnInterner,
};
use crate::bindings::common::{
    check_same_len, fill_dense_years, intern_citation_graph_inputs, intern_id_year_pairs,
    intern_optional_ids, parse_enum,
};

parse_enum!(
    parse_cocitation_weighting,
    CocitationWeighting,
    "weighting",
    "'unique' or 'frequency'",
    {
        "unique" => CocitationWeighting::Unique,
        "frequency" => CocitationWeighting::Frequency,
    }
);

parse_enum!(
    parse_rcr_regression,
    RcrRegression,
    "regression",
    "'binned_median_ols', 'ols', or 'quantile_median'",
    {
        "binned_median_ols" => RcrRegression::BinnedMedianOls,
        "ols" => RcrRegression::Ols,
        "quantile_median" => RcrRegression::QuantileMedian,
    }
);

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
    check_same_len(
        "citing_paper_ids",
        citing_arr.len(),
        "cited_paper_ids",
        cited_arr.len(),
    )?;
    let jcr_p_arr = extract_array(jcr_paper_ids)?;
    let jcr_v_arr = extract_array(paper_jcr)?;
    check_same_len(
        "jcr_paper_ids",
        jcr_p_arr.len(),
        "paper_jcr",
        jcr_v_arr.len(),
    )?;

    let mut paper_interner = IdColumnInterner::new();
    let citing_nodes = paper_interner.intern_array(citing_arr.as_ref(), "citing_paper_ids")?;
    let cited_nodes = paper_interner.intern_array(cited_arr.as_ref(), "cited_paper_ids")?;
    let jcr_nodes = paper_interner.intern_array(jcr_p_arr.as_ref(), "jcr_paper_ids")?;
    let jcr_vals = extract_f64_nullable_as_nan(jcr_v_arr.as_ref(), "paper_jcr")?;

    let year_pairs = match (year_paper_ids, pub_years) {
        (None, None) => None,
        (Some(_), None) => {
            return Err(PyValueError::new_err(
                "year_paper_ids provided without pub_years",
            ));
        }
        (Some(yp), Some(py_any)) => Some(intern_id_year_pairs(
            yp,
            py_any,
            &mut paper_interner,
            "year_paper_ids",
            "pub_years",
        )?),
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

    let focus_nodes = intern_optional_ids(focus_paper_ids, &mut paper_interner, "focus_paper_ids")?;

    let n_papers = paper_interner.len();
    let mut dense_jcr = vec![f64::NAN; n_papers];
    for (&p, &v) in jcr_nodes.iter().zip(jcr_vals.iter()) {
        dense_jcr[p as usize] = v;
    }
    let dense_years =
        year_pairs.map(|(y_nodes, y_vals)| fill_dense_years(n_papers, &y_nodes, &y_vals));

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

/// Register citation-graph metric bindings onto the `_core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(disruption_index, m)?)?;
    m.add_function(wrap_pyfunction!(disruption_nok, m)?)?;
    m.add_function(wrap_pyfunction!(multidimensional_impact, m)?)?;
    m.add_function(wrap_pyfunction!(netnormcite_index, m)?)?;
    m.add_function(wrap_pyfunction!(field_citation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(article_citation_rate, m)?)?;
    m.add_function(wrap_pyfunction!(relative_citation_ratio, m)?)?;
    Ok(())
}
