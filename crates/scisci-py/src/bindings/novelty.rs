//! Python Arrow bindings for novelty and recombination metrics
//! (Uzzi et al. 2013, Lee et al. 2015, Wang et al. 2017 / Lin et al. 2022).

use pyo3::prelude::*;
use pyo3_arrow::input::AnyArray;
use pyo3_arrow::PyTable;
use scisci_core::metrics::{
    analytical_commonness as core_analytical_commonness,
    novelty_conventionality as core_novelty_conventionality,
    recombination_novelty as core_recombination_novelty, CommonnessBaseline, CommonnessConfig,
    NoveltyConfig, RecombinationConfig,
};

use crate::arrow_bridge::{build_py_table, opt_f64_vec_to_array, to_py_err, u32_vec_to_array};
use crate::bindings::common::{intern_novelty_edges, parse_enum};

parse_enum!(
    parse_commonness_baseline,
    CommonnessBaseline,
    "baseline",
    "'endpoint' or 'paper_marginal'",
    {
        "endpoint" => CommonnessBaseline::Endpoint,
        "paper_marginal" => CommonnessBaseline::PaperMarginal,
    }
);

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
    let edges = intern_novelty_edges(
        citing_paper_ids,
        citing_years,
        cited_journal_ids,
        Some(cited_years),
        focus_paper_ids,
        "cited_journal_ids",
    )?;
    let ry = edges.cited_years.as_deref().expect("cited_years provided");
    let cfg = NoveltyConfig {
        n_samples,
        seed,
        ddof,
    };

    let results = py
        .detach(|| {
            core_novelty_conventionality(
                &edges.citing_papers,
                &edges.citing_years,
                &edges.cited_items,
                ry,
                edges.focus_nodes.as_deref(),
                &cfg,
            )
        })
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

    let pids_arr = edges.paper_interner.materialize(&out_pids)?;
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
    let edges = intern_novelty_edges(
        citing_paper_ids,
        citing_years,
        cited_item_ids,
        None,
        focus_paper_ids,
        "cited_item_ids",
    )?;
    let cfg = CommonnessConfig {
        baseline: baseline_mode,
        include_self_pairs,
    };

    let results = py
        .detach(|| {
            core_analytical_commonness(
                &edges.citing_papers,
                &edges.citing_years,
                &edges.cited_items,
                edges.focus_nodes.as_deref(),
                &cfg,
            )
        })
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

    let pids_arr = edges.paper_interner.materialize(&out_pids)?;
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
    let edges = intern_novelty_edges(
        citing_paper_ids,
        citing_years,
        cited_item_ids,
        None,
        focus_paper_ids,
        "cited_item_ids",
    )?;
    let cfg = RecombinationConfig {
        cos_window,
        require_known_items,
        min_prior_years,
    };

    let results = py
        .detach(|| {
            core_recombination_novelty(
                &edges.citing_papers,
                &edges.citing_years,
                &edges.cited_items,
                edges.focus_nodes.as_deref(),
                &cfg,
            )
        })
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

    let pids_arr = edges.paper_interner.materialize(&out_pids)?;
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

/// Register novelty metric bindings onto the `_core` Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(novelty_conventionality, m)?)?;
    m.add_function(wrap_pyfunction!(analytical_commonness, m)?)?;
    m.add_function(wrap_pyfunction!(recombination_novelty, m)?)?;
    Ok(())
}
