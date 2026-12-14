"""PEP 484 type stubs for the native Rust extension module ``scisci._core``.

All array inputs accept any object implementing the Apache Arrow PyCapsule Interface
(``__arrow_c_array__`` or ``__arrow_c_stream__``), such as ``polars.Series`` or
``pyarrow.Array`` / ``pyarrow.ChunkedArray``.

All table outputs return a ``pyo3_arrow.PyTable`` compatible with ``polars.DataFrame(tbl)``
and ``pyarrow.table(tbl)``; 1-D array outputs return a ``pyo3_arrow.PyArray`` compatible
with ``polars.from_arrow(arr)`` and ``pyarrow.array(arr)``.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

# ============================================================================
# Metadata TypedDicts
# ============================================================================

class ConvergenceMeta(TypedDict):
    converged: bool
    iterations: int

class ComponentsMeta(TypedDict):
    num_components: int

class LouvainMeta(TypedDict):
    num_communities: int
    modularity: float
    levels: int

class ClusteringMeta(TypedDict):
    global_transitivity: float
    average_clustering: float | None
    average_clustering_deg_ge2: float | None

class KCoreMeta(TypedDict):
    max_core: int

# ============================================================================
# Core Module Diagnostics & Zero-Copy Smoke Helpers
# ============================================================================

def version() -> str:
    """Return the compiled Rust ``scisci-py`` extension version string."""
    ...

def roundtrip_u32_column(values: Any) -> Any:
    """Zero-copy Arrow C Data Interface roundtrip for a ``UInt32`` column."""
    ...

def roundtrip_table(table: Any) -> Any:
    """Zero-copy Arrow C Data Interface roundtrip for a tabular record batch/stream."""
    ...

# ============================================================================
# Graph Construction & Network Analysis Bindings
# ============================================================================

def project_bipartite(
    row_ids: Any,
    col_ids: Any,
    *,
    mode: Literal["rows", "cols", "coauthorship", "cocitation", "cociting"] = "rows",
    weights: Any | None = None,
    focus_ids: Any | None = None,
    focus_constraint: Literal["full", "subset", "bridge", "ego", "bridge_subset"] = "full",
    weighting: Literal["count", "newman", "newman_fractional", "inverse_degree"] = "count",
    remove_diagonal: bool = True,
    max_bridge_degree: int | None = None,
    year_ids: Any | None = None,
    years: Any | None = None,
    temporal_by: Literal["col", "row", "bridge", "primary"] = "col",
    upper_triangle: bool = False,
) -> Any:
    """Project a bipartite graph statically or temporally into a weighted edge table.

    Returns an Arrow table with columns ``[source, target, weight]`` (static) or
    ``[year, source, target, weight]`` (temporal).
    """
    ...

def citation_subgraph(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    focus_paper_ids: Any | None = None,
    focus_constraint: Literal["full", "induced", "citing", "cited", "ego"] = "full",
    remove_self_loops: bool = True,
    remove_author_self_citations: bool = False,
    pa_paper_ids: Any | None = None,
    pa_author_ids: Any | None = None,
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
) -> Any:
    """Extract a filtered static or temporal directed citation subgraph.

    Returns an Arrow table with columns ``[citing_paper_id, cited_paper_id]`` (static) or
    ``[year, citing_paper_id, cited_paper_id]`` (temporal).
    """
    ...

def extract_multiscale_backbone(
    sources: Any,
    targets: Any,
    weights: Any,
    *,
    alpha: float = 0.05,
    undirected: bool = False,
    keep_degree1: bool = False,
) -> Any:
    """Extract the Serrano et al. (2009) multiscale disparity backbone.

    Returns an Arrow table with columns ``[source, target, weight]``.
    """
    ...

def schubert_glanzel_normalization(
    sources: Any,
    targets: Any,
    weights: Any,
) -> Any:
    """Apply Schubert & Glanzel (2006) sparse matrix normalization.

    Returns an Arrow table with columns ``[source, target, weight]``.
    """
    ...

def threshold_network(
    sources: Any,
    targets: Any,
    weights: Any,
    *,
    threshold: float,
    inclusive: bool = False,
) -> Any:
    """Filter weighted edges by weight threshold (``w > threshold`` or ``w >= threshold``).

    Returns an Arrow table with columns ``[source, target, weight]``.
    """
    ...

def sparse_pagerank(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    node_ids: Any | None = None,
    personalization: Any | None = None,
    initialization: Any | None = None,
    dangling: Any | None = None,
) -> tuple[Any, ConvergenceMeta]:
    """Compute sparse PageRank over a directed unweighted or weighted graph.

    Returns ``(table[node_id, score], {"converged": bool, "iterations": int})``.
    """
    ...

def sparse_eigenvector_centrality(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    tol_scaled_by_n: bool = False,
    shift: bool = True,
    node_ids: Any | None = None,
    initialization: Any | None = None,
) -> tuple[Any, ConvergenceMeta]:
    """Compute sparse principal eigenvector centrality (shifted ``A + I`` by default).

    Returns ``(table[node_id, score], {"converged": bool, "iterations": int})``.
    """
    ...

def connected_components(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    node_ids: Any | None = None,
    mode: Literal["weak", "strong"] = "weak",
) -> tuple[Any, ComponentsMeta]:
    """Compute weakly or strongly connected components.

    Returns ``(table[node_id, component_id], {"num_components": int})``.
    """
    ...

def largest_connected_component(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    node_ids: Any | None = None,
    mode: Literal["weak", "strong"] = "weak",
) -> Any:
    """Return node IDs belonging to the largest connected component as a 1-D Arrow array."""
    ...

def louvain_communities(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    node_ids: Any | None = None,
    resolution: float = 1.0,
    min_gain: float = 1e-7,
    max_iter_per_level: int = 100,
    max_levels: int = 50,
    seed: int | None = None,
) -> tuple[Any, LouvainMeta]:
    """Run deterministic iterative Louvain community detection.

    Returns ``(table[node_id, community_id], {"num_communities", "modularity", "levels"})``.
    """
    ...

def structural_holes(
    sources: Any,
    targets: Any,
    *,
    weights: Any | None = None,
    node_ids: Any | None = None,
) -> Any:
    """Compute Burt's structural holes metrics.

    Returns an Arrow table with columns ``[node_id, constraint, effective_size, efficiency]``.
    """
    ...

def clustering_coefficient(
    sources: Any,
    targets: Any,
    *,
    node_ids: Any | None = None,
    zero_if_lt2: bool = True,
) -> tuple[Any, ClusteringMeta]:
    """Compute local clustering coefficients, triangle counts, transitivity, and averages.

    Returns ``(table[node_id, local_clustering, triangles], ClusteringMeta)``.
    """
    ...

def k_core_decomposition(
    sources: Any,
    targets: Any,
    *,
    node_ids: Any | None = None,
) -> tuple[Any, KCoreMeta]:
    """Compute Batagelj & Zaveršnik (2003) exact $O(V + E)$ k-core decomposition.

    Returns ``(table[node_id, core_number], {"max_core": int})``.
    """
    ...

# ============================================================================
# Scientometric Metric Bindings
# ============================================================================

def disruption_index(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
    focus_paper_ids: Any | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    zero_if_uncited: bool = False,
    threshold_l: int = 1,
    nk_threshold: int = 1,
) -> Any:
    """Compute disruption index variants and citation counts.

    Returns an Arrow table with columns
    ``[paper_id, disruption, di_nok, d_disrupt, d_consolidate, m_index, ni, nj, nk]``.
    """
    ...

def disruption_nok(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
    focus_paper_ids: Any | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
    threshold_l: int = 1,
) -> Any:
    """Fast standalone computation of no-``n_k`` disruption index.

    Returns an Arrow table with columns ``[paper_id, di_nok, ni, nj]``.
    """
    ...

def multidimensional_impact(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
    focus_paper_ids: Any | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
) -> Any:
    """Compute Bu, Waltman & Huang (2021) multi-dimensional citation impact metrics.

    Returns an Arrow table with columns
    ``[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0,
    citation_breadth, citing_components, normalized_citing_components, tr_cited,
    mean_shared_refs, citation_dependence, citation_independence]``.
    """
    ...

def novelty_conventionality(
    citing_paper_ids: Any,
    citing_years: Any,
    cited_journal_ids: Any,
    cited_years: Any,
    *,
    focus_paper_ids: Any | None = None,
    n_samples: int = 10,
    seed: int = 42,
    ddof: int = 0,
) -> Any:
    """Compute Uzzi et al. (2013) atypicality novelty and conventionality z-scores.

    Returns an Arrow table with columns ``[paper_id, atyp_10pct_z, atyp_median_z, atyp_pairs]``.
    """
    ...

def analytical_commonness(
    citing_paper_ids: Any,
    citing_years: Any,
    cited_item_ids: Any,
    *,
    focus_paper_ids: Any | None = None,
    baseline: Literal["endpoint", "paper_marginal"] = "endpoint",
    include_self_pairs: bool = False,
) -> Any:
    """Compute Lee, Walsh & Wang (2015) analytical PMI commonness and novelty.

    Returns an Arrow table with columns
    ``[paper_id, commonness_p10, commonness_median, commonness_min,
    novelty_p10, novelty_median, valid_pairs]``.
    """
    ...

def recombination_novelty(
    citing_paper_ids: Any,
    citing_years: Any,
    cited_item_ids: Any,
    *,
    focus_paper_ids: Any | None = None,
    cos_window: int | None = 3,
    require_known_items: bool = True,
    min_prior_years: int = 1,
) -> Any:
    """Compute Wang et al. (2017) & Lin et al. (2022) first-time recombination novelty.

    Returns an Arrow table with columns
    ``[paper_id, wang_novelty, new_combination_share, mean_new_combination_distance,
    max_new_combination_distance, new_combination_count, total_combination_count]``.
    """
    ...

def sleeping_beauty(
    paper_ids: Any,
    pub_years: Any,
    cited_paper_ids: Any,
    citing_years: Any,
    *,
    null_if_uncited: bool = True,
) -> Any:
    """Compute Ke et al. (2015) Sleeping Beauty coefficient and awakening time/year.

    Returns an Arrow table with columns
    ``[paper_id, beauty_coefficient, awakening_time, awakening_year]``.
    """
    ...

def longterm_impact(
    paper_ids: Any,
    pub_years: Any,
    cited_paper_ids: Any,
    citing_years: Any,
    *,
    m: float = 30.0,
    min_citations: int = 10,
    min_time_points: int = 3,
    time_offset: float = 0.5,
    max_iter: int = 200,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    max_lambda: float = 20.0,
    min_sigma: float = 1e-3,
    max_sigma: float = 20.0,
) -> Any:
    """Fit Wang, Song & Barabasi (2013) WSB long-term citation impact parameters.

    Returns an Arrow table with columns
    ``[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]``.
    """
    ...

def netnormcite_index(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    *,
    focus_paper_ids: Any | None = None,
    horizon_years: int = 5,
) -> Any:
    """Compute Ke, Gates & Barabasi (2023) network-normalized citation index ``C_norm^T``.

    Returns an Arrow table with columns ``[paper_id, year, cnorm]``.
    """
    ...

def field_citation_share(
    pf_paper_ids: Any,
    pf_field_ids: Any,
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    direction: Literal["references", "citations"] = "references",
    fractional_fields: bool = True,
    norm_mode: Literal["none", "row", "col"] = "row",
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
) -> Any:
    """Compute static or temporal field-to-field citation shares.

    Returns an Arrow table with columns ``[source_field_id, target_field_id, share]``
    (static) or ``[year, source_field_id, target_field_id, share]`` (temporal).
    """
    ...

def field_citation_strength(
    pf_paper_ids: Any,
    pf_field_ids: Any,
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    *,
    direction: Literal["references", "citations"] = "references",
    fractional_fields: bool = True,
    baseline_year: int | None = None,
    norm_mode: Literal["none", "row", "col"] | None = None,
    temporal: bool = False,
) -> Any:
    """Compute static or temporal field-to-field citation strengths.

    Returns an Arrow table with columns ``[source_field_id, target_field_id, strength]``
    (static) or ``[year, source_field_id, target_field_id, strength]`` (temporal).
    """
    ...

def field_citation_distance(
    pf_paper_ids: Any,
    pf_field_ids: Any,
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    direction: Literal["references", "citations"] = "references",
    fractional_fields: bool = True,
    norm_mode: Literal["none", "row", "col"] = "none",
    metric: Literal["cosine", "euclidean", "l1", "l2"] = "cosine",
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
) -> Any:
    """Compute static or temporal upper-triangular pairwise field citation distances.

    Returns an Arrow table with columns ``[i_field_id, j_field_id, distance]`` (static)
    or ``[year, i_field_id, j_field_id, distance]`` (temporal).
    """
    ...

def rao_stirling_interdisciplinarity(
    pf_paper_ids: Any,
    pf_field_ids: Any,
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    *,
    focus_paper_ids: Any | None = None,
    direction: Literal["references", "citations"] = "references",
    fractional_fields: bool = True,
    norm_mode: Literal["none", "row", "col"] = "none",
    metric: Literal["cosine", "euclidean", "l1", "l2"] = "cosine",
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
    temporal: bool = False,
    dist_i_field_ids: Any | None = None,
    dist_j_field_ids: Any | None = None,
    dist_values: Any | None = None,
) -> Any:
    """Compute static or temporal Rao-Stirling interdisciplinarity (Gates et al. 2019).

    Returns an Arrow table with columns ``[paper_id, rao_stirling]``.
    """
    ...

def pivot_score(
    pa_author_ids: Any,
    pa_paper_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    pi_paper_ids: Any,
    pi_item_ids: Any,
    *,
    metric: Literal["cosine", "jaccard"] = "cosine",
    previous_k: int | None = None,
    year_window: int | None = None,
    strict_prior_year: bool = False,
    use_idf: bool = False,
    idf_smooth: bool = True,
    weight_item_ids: Any | None = None,
    item_weights: Any | None = None,
) -> Any:
    """Compute Hill et al. (2025) research pivot scores across author careers.

    Returns an Arrow table with columns
    ``[author_id, paper_id, year, pivot_score, similarity, cosine_similarity]``.
    """
    ...

def career_cociting_network_topics(
    pa_author_ids: Any,
    pa_paper_ids: Any,
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    *,
    focus_author_ids: Any | None = None,
    min_shared_refs: int = 1,
    drop_unreferenced_papers: bool = True,
    resolution: float = 1.0,
    seed: int | None = None,
    null_shuffles: int = 0,
) -> tuple[Any, Any]:
    """Compute Zeng et al. (2019) career co-citing topic communities and switching stats.

    Returns ``(papers_table, authors_table)`` where:
    - ``papers_table`` has ``[author_id, paper_id, year, topic_community, degree]``
    - ``authors_table`` has ``[author_id, lcc_size, num_topics, modularity, switch_count,
      switch_probability, null_switch_mean, null_switch_std, switch_z_score,
      relative_switching]``
    """
    ...

def compute_h_index(entity_ids: Any, citations: Any) -> Any:
    """Batch compute Hirsch's h-index per entity.

    Returns an Arrow table with columns ``[entity_id, h_index]``.
    """
    ...

def compute_g_index(entity_ids: Any, citations: Any) -> Any:
    """Batch compute Egghe's g-index per entity.

    Returns an Arrow table with columns ``[entity_id, g_index]``.
    """
    ...

def compute_c_index(entity_ids: Any, citations: Any) -> Any:
    """Batch compute maximum citation count (c-index) per entity.

    Returns an Arrow table with columns ``[entity_id, c_index]``.
    """
    ...

def compute_p_index(entity_ids: Any, citations: Any) -> Any:
    """Batch compute cited paper count (p-index) per entity.

    Returns an Arrow table with columns ``[entity_id, p_index]``.
    """
    ...

def compute_q_factor(
    entity_ids: Any,
    citations: Any,
    *,
    baseline: Literal["zero", "global_mean", "fixed"] = "global_mean",
    mu_p: float | None = None,
) -> Any:
    """Batch compute Sinatra et al. (2016) Q-factor per entity.

    Returns an Arrow table with columns ``[entity_id, q_factor]``.
    """
    ...

def career_hotstreak(
    author_ids: Any,
    paper_ids: Any,
    years: Any,
    citations: Any,
    *,
    max_k: int = 1,
    l1_lambda: float = 1.0,
    log_offset: float = 1.0,
    hot_only: bool = False,
    penalty_mode: Literal["full", "streak_only"] = "full",
    allow_start_at_zero: bool = True,
    min_window: int = 5,
    window_fraction: float = 0.1,
    grid_points: int = 33,
) -> tuple[Any, Any]:
    """Detect career hot streaks via exact 1D dynamic programming (Liu et al. 2018/2021).

    Returns ``(authors_table, streaks_table)`` where:
    - ``authors_table`` has ``[author_id, streak_count, baseline, error, objective, window_size]``
    - ``streaks_table`` has ``[author_id, streak_index, gamma, start, end, smoothed_start, smoothed_end]``
    """
    ...

def yearly_productivity_trajectory(
    author_ids: Any,
    years: Any,
    counts: Any,
    *,
    fill_missing_years: bool = True,
) -> Any:
    """Fit Way et al. (2017) continuous 2-segment piecewise-linear career trajectories.

    Returns an Arrow table with columns ``[author_id, t_break, b, m1, m2, rss]``.
    """
    ...

def credit_share(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    pa_paper_ids: Any,
    pa_author_ids: Any,
    focus_paper_ids: Any,
    *,
    normed: bool = True,
) -> Any:
    """Compute static Shen & Barabasi (2014) collective credit share.

    Returns an Arrow table with columns ``[paper_id, author_id, credit_share]``.
    """
    ...

def credit_share_temporal(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    pa_paper_ids: Any,
    pa_author_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    focus_paper_ids: Any,
    *,
    normed: bool = True,
) -> Any:
    """Compute temporal cumulative Shen & Barabasi (2014) collective credit share.

    Returns an Arrow table with columns ``[paper_id, author_id, year, credit_share]``.
    """
    ...

def diffusion_of_scientific_credit(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    pa_paper_ids: Any,
    pa_author_ids: Any,
    *,
    team_size_paper_ids: Any | None = None,
    team_sizes: Any | None = None,
    alpha: float = 0.9,
    max_iter: int = 100,
    tol: float = 1e-10,
    exclude_self_citations: bool = False,
) -> tuple[Any, ConvergenceMeta]:
    """Compute Radicchi et al. (2009) diffusion of scientific credit via factored 3-SpMV.

    Returns ``(table[author_id, credit], {"converged": bool, "iterations": int})``.
    """
    ...

def field_citation_rate(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    jcr_paper_ids: Any,
    paper_jcr: Any,
    *,
    year_paper_ids: Any | None = None,
    pub_years: Any | None = None,
    focus_paper_ids: Any | None = None,
    weighting: Literal["unique", "frequency"] = "unique",
    max_citing_year: int | None = None,
    fallback_own_jcr: bool = False,
    include_focal_paper: bool = False,
) -> Any:
    """Compute Hutchins et al. (2016) 2-hop co-citation Field Citation Rate (FCR).

    Returns an Arrow table with columns
    ``[paper_id, fcr, citing_count, cocited_count, cocitation_incidences]``.
    """
    ...

def article_citation_rate(
    paper_ids: Any,
    citation_counts: Any,
    pub_years: Any,
    *,
    eval_year: int,
    min_age_years: int = 1,
) -> Any:
    """Compute annualized Article Citation Rate ``ACR(p) = C(p) / (eval_year - pub_year)``.

    Returns an Arrow table with columns ``[paper_id, acr]``.
    """
    ...

def relative_citation_ratio(
    paper_ids: Any,
    acr: Any,
    fcr: Any,
    pub_years: Any,
    *,
    benchmark_mask: Any | None = None,
    regression: Literal["binned_median_ols", "ols", "quantile_median"] = "binned_median_ols",
    num_bins: int = 20,
    calibrate_median: bool = True,
) -> Any:
    """Compute Hutchins et al. (2016) calibrated ECR and Relative Citation Ratio (RCR).

    Returns an Arrow table with columns ``[paper_id, ecr, rcr]``.
    """
    ...

def chaperone_venue_index(
    paper_ids: Any,
    venue_ids: Any,
    paper_years: Any,
    pa_paper_ids: Any,
    pa_author_ids: Any,
    *,
    pa_author_positions: Any | None = None,
    n_shuffles: int = 100,
    seed: int = 42,
    senior_role: Literal["last", "first"] = "last",
    include_solo: bool = True,
    strict_prior_year: bool = True,
    eval_start_year: int | None = None,
) -> Any:
    """Compute Sekara et al. (2018) venue-level chaperone effect index ``C(v)``.

    Returns an Arrow table with columns
    ``[venue_id, n_new, n_chaperoned, n_established, observed_ratio, null_mean_ratio,
    null_std_ratio, chaperone_index, chaperoned_share, valid_shuffles]``.
    """
    ...

def team_freshness(
    paper_ids: Any,
    paper_years: Any,
    pa_paper_ids: Any,
    pa_author_ids: Any,
    *,
    focus_paper_ids: Any | None = None,
    strict_prior_year: bool = True,
    max_team_size: int | None = None,
) -> Any:
    """Compute Zeng et al. (2021) team freshness, prior familiarity, and newcomer share.

    Returns an Arrow table with columns
    ``[paper_id, freshness, prior_familiarity, repeat_pair_share, newcomer_share,
    career_newcomer_fraction, repeat_pair_count, total_pairs, team_size]``.
    """
    ...

def geo_dispersion(
    paper_ids: Any,
    latitudes: Any,
    longitudes: Any,
    *,
    remote_threshold_km: float = 10.0,
    remote_mode: Literal["max", "mean"] = "max",
    earth_radius_km: float = 6371.0088,
) -> Any:
    """Compute Lin, Frey & Wu (2023) geographic team dispersion and remote indicators.

    Returns an Arrow table with columns
    ``[paper_id, mean_distance_km, max_distance_km, min_distance_km, median_distance_km,
    is_remote, unique_locations, valid_points]``.
    """
    ...

def embedding_novelty(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    emb_paper_ids: Any,
    embeddings: Any,
    *,
    focus_paper_ids: Any | None = None,
    mean_only: bool = False,
    max_refs: int | None = None,
    seed: int = 42,
    ddof: int = 1,
) -> Any:
    """Compute Shibayama et al. (2021) embedding novelty over referenced papers.

    Accepts ``FixedSizeList<Float32/Float64>`` (zero-copy) or ``List`` / ``LargeList``.
    Returns an Arrow table with columns
    ``[paper_id, mean, max, p90, p95, median, std, valid_ref_count]``.
    """
    ...

def semantic_reference_distance(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    emb_paper_ids: Any,
    embeddings: Any,
    *,
    focus_paper_ids: Any | None = None,
) -> Any:
    """Compute focal-to-reference semantic centroid and mean pairwise cosine distance.

    Returns an Arrow table with columns
    ``[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]``.
    """
    ...

def semantic_disruption(
    citing_paper_ids: Any,
    cited_paper_ids: Any,
    emb_paper_ids: Any,
    embeddings: Any,
    *,
    focus_paper_ids: Any | None = None,
    paper_ids: Any | None = None,
    pub_years: Any | None = None,
    cite_window: tuple[int, int] | None = None,
    ref_window: tuple[int, int] | None = None,
) -> Any:
    """Compute semantic disruption, centroid shifts, and citing semantic dispersion.

    Returns an Arrow table with columns
    ``[paper_id, ref_centroid_distance, mean_ref_distance, cite_centroid_distance,
    cite_ref_centroid_distance, semantic_disruption, citing_semantic_dispersion,
    valid_ref_count, valid_cite_count]``.
    """
    ...

def semantic_career_pivot(
    pa_author_ids: Any,
    pa_paper_ids: Any,
    paper_ids: Any,
    pub_years: Any,
    emb_paper_ids: Any,
    embeddings: Any,
    *,
    previous_k: int | None = None,
    year_window: int | None = None,
    strict_prior_year: bool = True,
) -> Any:
    """Compute sliding-window semantic career pivot trajectories across authors.

    Returns an Arrow table with columns
    ``[author_id, paper_id, year, pivot_distance, cosine_similarity, prior_valid_count]``.
    """
    ...
