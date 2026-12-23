# `scisci` Reference

All 38 indicator and network functions are exported both at the top level (`scisci.<fn>`) and under five submodules matching the package layout.

| Module | Functions |
| :--- | :--- |
| [`scisci.paper`](#sciscipaper) | `disruption`, `citation_impact`, `rcr`, `depth_breadth`, `netnormcite`, `sleeping_beauty`, `wsb_impact`, `ref_age` |
| [`scisci.novelty`](#sciscinovelty) | `novelty`, `interdisciplinarity`, `field_flows`, `ref_distance` |
| [`scisci.author`](#scisciauthor) | `author_impact`, `author_profile`, `career_hits`, `hotstreak`, `career_pivot`, `career_topics` |
| [`scisci.team`](#scisciteam) | `team_freshness`, `team_age`, `chaperone`, `team_geo`, `credit`, `journal_metrics`, `group_impact` |
| [`scisci.networks`](#sciscinetworks) | `citation_net`, `coauthor_net`, `cocitation_net`, `cociting_net`, `bipartite_proj`, `trajectory_net`, `backbone`, `centrality`, `communities`, `k_core`, `components`, `clustering`, `structural_holes` |

> Note: `scisci.novelty` is callable (`scisci.novelty(...)`) and also acts as a module namespace (`scisci.novelty.interdisciplinarity(...)`).

## Inputs, columns, and outputs

- **Inputs (`TableInput`)**: Every table parameter accepts file paths (`.parquet`/`.pq`, `.csv`/`.txt`, `.tsv`/`.tab`, `.ipc`/`.arrow`/`.feather`, `.ndjson`/`.jsonl`, plus `.gz` for text formats), glob patterns, directories, sequences of paths, Polars `DataFrame`/`LazyFrame`, PyArrow `Table`/`RecordBatch`/`Dataset`, pandas `DataFrame`, and Arrow C stream or DataFrame-interchange objects. 1-D ID arguments (`focus_paper_ids`, `focus_author_ids`, `benchmark_paper_ids`, `nodes`) and node vectors (`personalization`, `initialization`, `dangling`) also accept Python sequences, `polars.Series`, `pandas.Series`/`Index`, `pyarrow.Array`/`ChunkedArray`, and single-/two-column tables or file paths.
- **Return types**: Functions return a Polars `DataFrame` by default (`LazyFrame` inputs stay lazy on Polars-only functions, as well as `rcr` with precomputed `fcr` and `journal_metrics(..., yearly=True)`; Rust-backed paths—including 2-hop `rcr` and `journal_metrics(..., yearly=False)`—return an eager `DataFrame`). Passing any `pandas.DataFrame` (without a `LazyFrame`) automatically returns a `pandas.DataFrame`. Undefined ratios and statistics return `null`.
- **Columns (`*_col`, `ColSpec`)**: Pass `*_col` keyword arguments to match your schema (defaults match `scisci.Cols`; `citation_col="citation_count"` falls back to `cited_by_count` and `jcr_col="jcr"` falls back to `jcr2` or `impact_factor` when present). Multi-table parameters accepting `ColSpec` (such as `paper_col` or `affiliation_col`) accept a single column name, a tuple ordered by table argument (`paper_col=("work_id", "doc_id")`), or a `{table_name: col_name}` mapping (`paper_col={"papers": "work_id", "paper_fields": "doc_id"}`).
- **Outputs (`output=`)**: Pass any supported file path to write the result to disk while still returning it (parent directories are created automatically; nested `List`/`Array`/`Struct` columns are JSON-encoded in CSV/TSV). Multi-table `NamedTuple` results (`HotStreakResult`, `CareerTopicsResult`) write the primary table to `output` and secondary tables beside it with `.field` inserted before the suffix (e.g., `out.parquet` and `out.streaks.parquet`).
- **I/O and schema helpers**: `scisci.scan_table(source) -> LazyFrame`, `scisci.read_table(source, *, columns=None) -> DataFrame`, `scisci.write_table(frame, output) -> DataFrame` (also in `scisci.io`), plus `scisci.Cols` and `scisci.SchemaValidationError` (in `scisci.schema`).

```python
import scisci

scisci.citation_impact(
    "data/papers.parquet",
    paper_fields="data/paper_fields.parquet",
    citation_col="n_cites",
    paper_col=("work_id", "doc_id"),
    year_col="pub_year",
    field_col="subfield_code",
    output="out/impact.parquet",
)
author_impact = scisci.group_impact(
    "out/impact.parquet",
    "data/paper_authors.parquet",
    group_col="researcher_id",
    paper_col="work_id",
    output="out/author_impact.parquet",
)
```

---

## `scisci.paper`

### `disruption`

Citation disruption (`CD`, `DI_l`, `DI_nok`, `m`-index) or embedding-space semantic disruption. References: [Funk & Owen-Smith](https://doi.org/10.1287/mnsc.2015.2366), [Wu et al.](https://doi.org/10.1038/s41586-019-0941-9), [Bornmann et al.](https://doi.org/10.1162/qss_a_00068), [Park et al.](https://doi.org/10.1038/s41586-022-05543-x).

```python
scisci.disruption(
    paper_refs, papers=None, *, mode="citation", paper_embeddings=None, focus_paper_ids=None,
    cite_window=None, ref_window=None, zero_if_uncited=False, threshold_l=1, nk_threshold=1,
    citing_col="citing_paper_id", cited_col="cited_paper_id", paper_col="paper_id",
    year_col="year", embedding_col="embedding", output=None,
)
```

- `mode="citation"`: counts citing papers citing only focal paper `p` (`ni`), both `p` and at least `threshold_l` references (`nj`), and papers citing at least `nk_threshold` references without `p` (`nk`), computing `DI_l = (ni - nj) / (ni + nj + nk)`, `DI_nok = (ni - nj) / (ni + nj)`, and `m = DI_l * (ni + nj)`. Supports `cite_window=(low, high)` and `ref_window=(low, high)` relative to focal year; uncited papers return `null` unless `zero_if_uncited=True` with `nk > 0`.
  - Output: `[paper_id, disruption, di_nok, d_disrupt, d_consolidate, m_index, ni, nj, nk]`.
- `mode="semantic"` (requires `paper_embeddings`): L2-normalizes vectors and computes `semantic_disruption = d_cos(μ_C, μ_R) - d_cos(μ_C, e_p)` in `[-2, 2]` (where `μ_C` and `μ_R` are the citing and reference centroids and `e_p` is the unit focal embedding) and citing dispersion.
  - Output: `[paper_id, ref_centroid_distance, mean_ref_distance, cite_centroid_distance, cite_ref_centroid_distance, semantic_disruption, citing_semantic_dispersion, valid_ref_count, valid_cite_count]`.

### `citation_impact`

Cohort-normalized citations, percentiles, ranks, and top-percentile hit flags in a single lazy pass. References: [Radicchi et al.](https://doi.org/10.1073/pnas.0806977105), [Waltman et al.](https://doi.org/10.1016/j.joi.2010.08.001), [Waltman & Schreiber](https://doi.org/10.1002/asi.22775).

```python
scisci.citation_impact(
    papers, *, paper_fields=None, percentiles=(0.01, 0.05, 0.10), hit_method="inclusive",
    percentile_method="hazen", rank_tie_method="average", rank_ascending=True,
    rank_normalized=False, multi_field="per_field", require_positive=None,
    citation_col="citation_count", paper_col="paper_id", year_col="year",
    field_col="field_id", group_cols=None, output=None,
)
```

- Cohorts default to `(field_id, year)` when `paper_fields` or `field_id` is present, `(year,)` otherwise, or `()` for a global cohort (override with `group_cols`).
- Options: `hit_method in {"inclusive", "fractional"}`, `percentile_method in {"hazen", "strict"}`, `rank_tie_method in {"average", "min", "max", "dense", "ordinal"}`, `multi_field in {"per_field", "any", "mean"}`.
- Output: `[paper_id, *group_cols, <citation_col>, c0, normalized_citations, citation_percentile, citation_rank, *hit_cols]` (`hit_1pct`, `hit_5pct`, `hit_10pct` by default; `field_count` replaces `field_id` and `c0` is omitted when `multi_field != "per_field"`).

### `rcr`

NIH iCite Relative Citation Ratio (RCR) with Article, Field, and Expected Citation Rates (ACR, FCR, ECR). Reference: [Hutchins et al.](https://doi.org/10.1371/journal.pbio.1002541).

```python
scisci.rcr(
    papers, paper_refs=None, paper_jcr=None, *, fcr=None, acr=None, eval_year=None,
    min_age_years=1, weighting="unique", max_citing_year=None, fallback_own_jcr=False,
    include_focal_paper=False, benchmark_paper_ids=None, benchmark_col=None,
    regression="binned_median_ols", num_bins=20, calibrate_median=True,
    paper_col="paper_id", citation_col="citation_count", year_col="year",
    citing_col="citing_paper_id", cited_col="cited_paper_id",
    jcr_col="jcr", acr_col="acr", fcr_col="fcr", output=None,
)
```

- Computes ACR (`c_p / (Y_eval - y_p)`) and co-citation FCR from `paper_refs` + `paper_jcr` (`weighting in {"unique", "frequency"}`), or accepts precomputed `fcr`/`acr` (with `jcr_col="jcr"` falling back to `jcr2` or `impact_factor` when present, both in 2-hop FCR and when `fallback_own_jcr=True`).
- All paths use the unified Rust solver for per-year benchmark ECR (`regression in {"binned_median_ols", "ols", "quantile_median"}`, exact 1D L1 for `quantile_median`, `k = min(num_bins, n // 2)` for `binned_median_ols`), optionally median-calibrating benchmark RCR to `1.0` and returning `null` for both `ecr` and `rcr` when fitted `ecr <= 0`. Precomputed-`fcr` calls preserve `LazyFrame` on `LazyFrame` input; 2-hop co-citation graph calls return an eager `DataFrame`.
- Output: `[paper_id, year, acr, fcr, ecr, rcr]` (using `<paper_col>` and `<year_col>` across all call paths).

### `depth_breadth`

Incoming citation depth, breadth, citing-subgraph components, and reference dependence. Reference: [Bu et al.](https://doi.org/10.1162/qss_a_00109).

```python
scisci.depth_breadth(
    paper_refs, papers=None, *, focus_paper_ids=None, cite_window=None, ref_window=None,
    citing_col="citing_paper_id", cited_col="cited_paper_id", paper_col="paper_id",
    year_col="year", output=None,
)
```

- Evaluates the induced citation subgraph among citing papers `C(p)` and overlap with focal references `R(p)`.
- Output: `[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0, citation_breadth, citing_components, normalized_citing_components, tr_cited, mean_shared_refs, citation_dependence, citation_independence]`.

### `netnormcite`

Co-citation neighborhood network-normalized citations (`C_norm^T`) over a fixed horizon, requiring no field taxonomy. Reference: [Ke et al.](https://doi.org/10.1073/pnas.2309378120).

```python
scisci.netnormcite(
    paper_refs, papers, *, focus_paper_ids=None, horizon_years=5,
    citing_col="citing_paper_id", cited_col="cited_paper_id", paper_col="paper_id",
    year_col="year", output=None,
)
```

- Sums annual ratios `c(p, y_p + t) / c_bar_t(p)` over lags `t = 0 .. horizon_years` against papers co-cited with `p` in year `y_p + t`.
- Output: `[paper_id, year, cnorm]`.

### `sleeping_beauty`

Sleeping Beauty coefficient (`B`), awakening time (`t_a`), and awakening year from annual citations. Reference: [Ke et al.](https://doi.org/10.1073/pnas.1424329112).

```python
scisci.sleeping_beauty(
    papers, paper_refs, *, null_if_uncited=True, paper_col="paper_id", year_col="year",
    citing_col="citing_paper_id", cited_col="cited_paper_id", citing_year_col="citing_year",
    output=None,
)
```

- Measures cumulative relative deficit below the line connecting `c_0` to peak annual citation `c_{t_m}` and locates maximum perpendicular distance `t_a`.
- Output: `[paper_id, beauty_coefficient, awakening_time, awakening_year]`.

### `wsb_impact`

Wang–Song–Barabási mechanistic cumulative citation model fit for relative fitness (λ), immediacy (μ), longevity (σ), and asymptotic citations (`c_∞`). Reference: [Wang et al.](https://doi.org/10.1126/science.1237825).

```python
scisci.wsb_impact(
    papers, paper_refs, *, m=30.0, min_citations=10, min_time_points=3, time_offset=0.5,
    max_iter=200, ftol=1e-10, xtol=1e-10, max_lambda=20.0, min_sigma=1e-3, max_sigma=20.0,
    paper_col="paper_id", year_col="year", citing_col="citing_paper_id",
    cited_col="cited_paper_id", citing_year_col="citing_year", output=None,
)
```

- Fits `c_i(t) = m * (exp(λ_i * Φ((ln(t) - μ_i) / σ_i)) - 1)` with `c_∞ = m * (exp(λ_i) - 1)`. Papers below `min_citations` or `min_time_points` return `null` parameters and `converged=False`.
- Output: `[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]`.

### `ref_age`

Reference age summary statistics (`Δt = y_p - y_r`), Price immediacy index, and optional reference-age hotspot flag. Reference: [Mukherjee et al.](https://doi.org/10.1126/sciadv.1601315).

```python
scisci.ref_age(
    paper_refs, papers=None, *, price_window=5, drop_negative_ages=True,
    negative_policy=None, ddof=1, include_all_papers=False, include_hotspot=False,
    citing_col="citing_paper_id", cited_col="cited_paper_id", citing_year_col="citing_year",
    cited_year_col="cited_year", paper_col="paper_id", year_col="year", output=None,
)
```

- `negative_policy in {"drop", "zero", "keep"}` overrides `drop_negative_ages`. `include_hotspot=True` flags papers with `mean_ref_age < cohort_median` and `cv_ref_age > cohort_median` within publication-year cohorts.
- Output: `[paper_id, ref_count, mean_ref_age, median_ref_age, std_ref_age, cv_ref_age, iqr_ref_age, p10_ref_age, p90_ref_age, price_index]` (plus `is_hotspot` when `include_hotspot=True`).

---

## `scisci.novelty`

### `novelty`

Paper-level combinatorial or embedding novelty across four methods. References: [Uzzi et al.](https://doi.org/10.1126/science.1240474), [Lee et al.](https://doi.org/10.1016/j.respol.2014.10.007), [Wang et al.](https://doi.org/10.1016/j.respol.2017.06.006), [Lin et al.](https://doi.org/10.1016/j.joi.2021.101234), [Shibayama et al.](https://doi.org/10.1371/journal.pone.0254034).

```python
scisci.novelty(
    paper_refs, papers=None, paper_items=None, *, method="uzzi", paper_embeddings=None,
    focus_paper_ids=None, n_samples=10, seed=42, ddof=None, baseline="endpoint",
    include_self_pairs=False, cos_window=3, require_known_items=True, min_prior_years=1,
    mean_only=False, max_refs=None, citing_col="citing_paper_id",
    cited_col="cited_paper_id", citing_year_col="citing_year", cited_year_col="cited_year",
    cited_source_col="cited_source_id", cited_item_col=None, paper_col="paper_id",
    year_col="year", item_col="source_id", embedding_col="embedding", output=None,
)
```

- `method="uzzi"`: stratified shuffled-null co-citation z-scores (lower/negative = more atypical; higher/positive = more conventional); `paper_col` mappings accept either `"paper_items"` or `"paper_sources"` for the `paper_items` table. Output: `[paper_id, atyp_10pct_z, atyp_median_z, atyp_pairs]`.
- `method="commonness"`: analytical PMI commonness (`baseline in {"endpoint", "paper_marginal"}`) and `-ln(C)` novelty. Output: `[paper_id, commonness_p10, commonness_median, commonness_min, novelty_p10, novelty_median, valid_pairs]`.
- `method="recombination"`: first-time item pairs weighted by prior co-citation cosine distance over `cos_window` years (`min_prior_years` burn-in returns `null`). Output: `[paper_id, wang_novelty, new_combination_share, mean_new_combination_distance, max_new_combination_distance, new_combination_count, total_combination_count]`.
- `method="embedding"` (requires `paper_embeddings`): pairwise cosine distances across cited reference embeddings (`|R_e(p)| >= 2`). Output: `[paper_id, mean, max, p90, p95, median, std, valid_ref_count]`.

### `interdisciplinarity`

Reference-side interdisciplinarity (`direction="references"`) or citing-side citation reach (`direction="citations"`). References: [Stirling](https://doi.org/10.1098/rsif.2007.0213), [Gates et al.](https://doi.org/10.1038/d41586-019-03308-7).

```python
scisci.interdisciplinarity(
    paper_fields, paper_refs, *, method="rao_stirling", direction="references",
    fractional_fields=True, norm_mode="none", metric="cosine", log_base=math.e,
    finite_correction=False, normalized_shannon=False, cross_field_mode="fractional",
    focus_paper_ids=None, papers=None, temporal=False, field_distances=None,
    cite_window=None, paper_col="paper_id", field_col="field_id",
    citing_col="citing_paper_id", cited_col="cited_paper_id",
    citing_year_col="citing_year", cited_year_col="cited_year", year_col="year",
    dist_i_col="i_field_id", dist_j_col="j_field_id", dist_col="distance", output=None,
)
```

- `method="rao_stirling"`: `RS(p) = Σ_{i < j} D_ij * p_i * p_j` using distances computed from citation flows (`norm_mode in {"none", "row", "col"}`, `metric in {"cosine", "euclidean", "l1", "l2"}`) or supplied via `field_distances`. Output: `[paper_id, rao_stirling]`.
- `method="diversity"`: Shannon entropy, Simpson index, effective fields (`exp(H_nat)`), and `cross_field_share` (`cross_field_mode in {"fractional", "disjoint"}`). Output: `[paper_id, neighbor_count, num_fields, shannon, simpson, effective_fields, cross_field_share]`.

### `field_flows`

Field-to-field citation shares, strengths, or pairwise cognitive distances. References: [Stirling](https://doi.org/10.1098/rsif.2007.0213), [Gates et al.](https://doi.org/10.1038/d41586-019-03308-7).

```python
scisci.field_flows(
    paper_fields, paper_refs, papers=None, *, mode="share", direction="references",
    fractional_fields=True, norm_mode=None, baseline_year=None, temporal=False,
    metric="cosine", paper_col="paper_id", field_col="field_id",
    citing_col="citing_paper_id", cited_col="cited_paper_id", year_col="year", output=None,
)
```

- `mode="share"`: normalized citation matrix (`norm_mode in {"row", "col", "none"}`, default `"row"`). Output: `[source_field_id, target_field_id, share]` (prefixed with `year` when `papers` is passed).
- `mode="strength"` (requires `papers`): citation share divided by baseline field publication share. Output: `[source_field_id, target_field_id, strength]` (prefixed with `year` when `temporal=True`).
- `mode="distance"`: upper-triangular pairwise row distances (`metric in {"cosine", "euclidean", "l1", "l2"}`). Output: `[i_field_id, j_field_id, distance]` (prefixed with `year` when `papers` is passed).

### `ref_distance`

Cosine distance from a focal paper's embedding to its reference centroid and individual references. Reference: [Shibayama et al.](https://doi.org/10.1371/journal.pone.0254034).

```python
scisci.ref_distance(
    paper_refs, paper_embeddings, *, focus_paper_ids=None, citing_col="citing_paper_id",
    cited_col="cited_paper_id", paper_col="paper_id", embedding_col="embedding", output=None,
)
```

- Output: `[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]`.

---

## `scisci.author`

### `author_impact`

Author `h`-index, `g`-index, `c`-index (max citations), `p`-index (cited paper count), and Sinatra `Q`-factor in one table. References: [Hirsch](https://doi.org/10.1073/pnas.0507655102), [Egghe](https://doi.org/10.1007/s11192-006-0144-7), [Sinatra et al.](https://doi.org/10.1126/science.aaf5239).

```python
scisci.author_impact(
    paper_authors, papers=None, *, metrics=("h", "g", "c", "p", "q"), baseline=None,
    mu_p=None, author_col="author_id", paper_col="paper_id", citation_col="citation_count",
    output=None,
)
```

- `metrics` accepts any subset of `("h", "g", "c", "p", "q")`. For `q_factor`, `baseline in {"global_mean", "zero", "fixed"}` controls `μ_p` in `Q_a = exp(mean(ln c_p) - μ_p)` over cited papers.
- Output: `[author_id]` plus requested columns among `h_index`, `g_index`, `c_index`, `p_index`, `q_factor`.

### `author_profile`

Author productivity, career span, primary field, yearly output, or piecewise-linear career trajectory. Reference: [Way et al.](https://doi.org/10.1073/pnas.1702121114).

```python
scisci.author_profile(
    paper_authors, papers=None, *, paper_fields=None, yearly=False,
    fill_missing_years=False, inclusive=True, fractional_field_counts=False,
    author_col="author_id", paper_col="paper_id", year_col="year", field_col="field_id",
    output=None,
)
```

- `yearly=False`: `[author_id, productivity]` plus `[start_year, end_year, career_length]` if `papers` is passed and `[field_id, field_weight]` if `paper_fields` is passed.
- `yearly=True, fill_missing_years=False`: `[author_id, year, yearly_productivity]`.
- `yearly=True, fill_missing_years=True`: zero-fills inactive interior years and fits the Way et al. two-segment piecewise-linear model: `[author_id, t_break, b, m1, m2, rss]`.

### `career_hits`

Timing of an author's highest-impact work (`N*/N`, `t*/T`) and inter-hit burstiness. References: [Sinatra et al.](https://doi.org/10.1126/science.aaf5239), [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8), [Goh & Barabási](https://doi.org/10.1209/0295-5075/81/48002).

```python
scisci.career_hits(
    paper_authors, papers, *, detail="summary", impact_col="citation_count", hit_col=None,
    n_norm_mode="sinatra", tie_break="first", min_papers=1, require_positive_max=True,
    ddof=1, paper_col="paper_id", author_col="author_id", year_col="year", date_col=None,
    output=None,
)
```

- Options: `detail in {"summary", "events"}`, `n_norm_mode in {"sinatra", "zero_one"}`, `tie_break in {"first", "last", "mean"}`.
- `detail="summary"`: `[author_id, n_star, n_total, n_star_norm, t_star, career_length, t_star_norm, max_impact, top2_index_gap, top2_index_gap_norm, top2_year_gap, top2_year_gap_norm]` (plus `[hit_count, mean_inter_hit_index_gap, std_inter_hit_index_gap, mean_inter_hit_year_gap, burstiness]` when `hit_col` is given).
- `detail="events"` (requires `hit_col`): `[author_id, paper_id, year, career_index, n_total, n_norm, t_norm, prev_hit_index_gap, prev_hit_year_gap]`.

### `hotstreak`

Exact dynamic-programming detection of elevated-impact career hot streaks. Reference: [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8).

```python
scisci.hotstreak(
    paper_authors, papers=None, *, max_k=1, l1_lambda=1.0, log_offset=1.0, hot_only=False,
    penalty_mode="full", allow_start_at_zero=True, min_window=5, window_fraction=0.1,
    grid_points=33, author_col="author_id", paper_col="paper_id", year_col="year",
    citation_col="citation_count", output=None,
)
```

- Fits up to `max_k` disjoint intervals on smoothed `log10(c_t + log_offset)` sequences minimizing `sqrt(SSE) + p(k) * λ` (`penalty_mode in {"full", "streak_only"}`).
- Returns `HotStreakResult(authors, streaks)`:
  - `authors`: `[author_id, streak_count, baseline, error, objective, window_size]`
  - `streaks`: `[author_id, streak_index, gamma, start, end, smoothed_start, smoothed_end]`

### `career_pivot`

Topic-shift score comparing each publication to an author's prior work using discrete items or embeddings. Reference: [Hill et al.](https://doi.org/10.1038/s41586-025-09048-1).

```python
scisci.career_pivot(
    paper_authors, papers, paper_items=None, *, method="discrete", paper_embeddings=None,
    metric="cosine", previous_k=None, year_window=None, strict_prior_year=None,
    use_idf=False, idf_smooth=True, item_weights=None, author_col="author_id",
    paper_col="paper_id", year_col="year", item_paper_col=None, item_col=None,
    weight_col="weight", embedding_col="embedding", output=None,
)
```

- `method="discrete"` (requires `paper_items`): cosine or Jaccard distance (`metric in {"cosine", "jaccard"}`) against prior history (optionally bounded by `previous_k` or `year_window`, with optional IDF or `item_weights`). Output: `[author_id, paper_id, year, pivot_score, similarity, cosine_similarity]`.
- `method="semantic"` (requires `paper_embeddings`): cosine distance from unit embedding `e_p` to the prior embedding sum. Output: `[author_id, paper_id, year, pivot_distance, cosine_similarity, prior_valid_count]`.

### `career_topics`

Per-author co-citing topic communities and topic-switching z-scores. Reference: [Zeng et al.](https://doi.org/10.1038/s41467-019-11401-8).

```python
scisci.career_topics(
    paper_authors, paper_refs, papers=None, *, focus_author_ids=None, min_shared_refs=1,
    drop_unreferenced_papers=True, resolution=1.0, seed=None, null_shuffles=0,
    author_col="author_id", paper_col="paper_id", citing_col="citing_paper_id",
    cited_col="cited_paper_id", year_col="year", output=None,
)
```

- Detects Louvain communities on each author's bibliographic-coupling largest connected component and compares adjacent-paper topic switching to an analytical (or shuffled when `null_shuffles > 0`) null.
- Returns `CareerTopicsResult(papers, authors)`:
  - `papers`: `[author_id, paper_id, year, topic_community, degree]`
  - `authors`: `[author_id, lcc_size, num_topics, modularity, switch_count, switch_probability, null_switch_mean, null_switch_std, switch_z_score, relative_switching]`

---

## `scisci.team`

### `team_freshness`

Prior co-authorship familiarity, repeat-pair share, and newcomer fraction among a paper's co-authors. Reference: [Zeng et al.](https://doi.org/10.1038/s41562-021-01084-x).

```python
scisci.team_freshness(
    paper_authors, papers, *, focus_paper_ids=None, strict_prior_year=True,
    max_team_size=None, paper_col="paper_id", author_col="author_id", year_col="year",
    output=None,
)
```

- Output: `[paper_id, freshness, prior_familiarity, repeat_pair_share, newcomer_share, career_newcomer_fraction, repeat_pair_count, total_pairs, team_size]`.

### `team_age`

Academic career age statistics, rookie fraction, and first/last author ages per paper. References: [Zeng et al.](https://doi.org/10.1038/s41562-021-01084-x), [Wu et al.](https://doi.org/10.1038/s41586-019-0941-9).

```python
scisci.team_age(
    paper_authors, papers, *, rookie_max_age=5, ddof=1, paper_col="paper_id",
    author_col="author_id", year_col="year", position_col="author_position", output=None,
)
```

- Output: `[paper_id, team_size, mean_career_age, min_career_age, max_career_age, std_career_age, career_age_span, rookie_fraction, first_author_age, last_author_age]`.

### `chaperone`

Senior-authorship entry status (`"new"`, `"chaperoned"`, `"established"`) at author, paper, or venue level. Reference: [Sekara et al.](https://doi.org/10.1073/pnas.1800471115).

```python
scisci.chaperone(
    paper_authors, papers, *, paper_sources=None, level="author", senior_position="last",
    include_solo=True, strict_prior_year=True, n_shuffles=100, seed=42,
    eval_start_year=None, paper_col="paper_id", author_col="author_id", year_col="year",
    source_col="source_id", position_col="author_position",
    corresponding_col="is_corresponding", output=None,
)
```

- `senior_position in {"last", "first", "corresponding"}`, `level in {"author", "paper", "venue"}`. Passing `position_col=None` disables author-position role lookup consistently across all levels.
- `level="author"`: `[paper_id, author_id, source_id, year, is_senior, status, is_venue_veteran, is_team_chaperoned, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`.
- `level="paper"`: `[paper_id, source_id, year, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`.
- `level="venue"`: null-normalized venue chaperone index over `n_shuffles` permutations: `[source_id, n_new, n_chaperoned, n_established, observed_ratio, null_mean_ratio, null_std_ratio, chaperone_index, chaperoned_share, valid_shuffles]`.

### `team_geo`

Geographic Haversine dispersion and remote-team classification, or institutional/international scope. Reference: [Lin et al.](https://doi.org/10.1038/s41586-023-06767-1).

```python
scisci.team_geo(
    paper_table, affiliations=None, *, mode="dispersion", remote_threshold_km=10.0,
    remote_mode="max", earth_radius_km=6371.0088, paper_col="paper_id",
    affiliation_col="affiliation_id", latitude_col="latitude", longitude_col="longitude",
    country_col="country_code", output=None,
)
```

- `mode="dispersion"` (`remote_mode in {"max", "mean"}`): `[paper_id, mean_distance_km, max_distance_km, min_distance_km, median_distance_km, is_remote, unique_locations, valid_points]`.
- `mode="scope"`: `[paper_id, num_institutions, num_countries, is_cross_institution, is_international]`.

### `credit`

Co-citation credit allocation on focal papers (`method="share"`) or global author-citation credit diffusion (`method="diffusion"`). References: [Shen & Barabási](https://doi.org/10.1073/pnas.1401992111), [Radicchi et al.](https://doi.org/10.1103/PhysRevE.80.056103).

```python
scisci.credit(
    paper_refs, paper_authors, focus_paper_ids=None, *, method="share", temporal=False,
    papers=None, normed=True, alpha=0.9, max_iter=100, tol=1e-10,
    exclude_self_citations=False, return_meta=False, citing_col="citing_paper_id",
    cited_col="cited_paper_id", paper_col="paper_id", author_col="author_id",
    year_col="year", team_size_col="team_size", output=None,
)
```

- `method="share"` (requires `focus_paper_ids`): `[paper_id, author_id, credit_share]`, or `[paper_id, author_id, year, credit_share]` when `temporal=True` (requires `papers`).
- `method="diffusion"`: Personalized PageRank on the weighted author citation graph; returns `[author_id, credit]`, or `(df, ConvergenceMeta)` when `return_meta=True`.

### `journal_metrics`

Venue productivity, `h`-index, annual output, and rolling-window Journal Impact Factor (JIF). References: [Garfield](https://doi.org/10.1126/science.178.4060.471), [Hirsch](https://doi.org/10.1073/pnas.0507655102).

```python
scisci.journal_metrics(
    papers, paper_refs=None, *, paper_sources=None, yearly=False, window=2,
    include_publication_year=False, citable_doc_types=None, eval_years=None,
    source_col="source_id", paper_col="paper_id", year_col="year",
    citation_col="citation_count", doc_type_col="doc_type", citing_col="citing_paper_id",
    cited_col="cited_paper_id", citing_year_col="citing_year", cited_year_col="cited_year",
    output=None,
)
```

- `yearly=False, paper_refs=None`: `[source_id, productivity]` (plus `h_index` if citation counts are present).
- `yearly=False, paper_refs` provided: `[source_id, year, impact_factor, citations, publications, productivity]` (plus `h_index` if available).
- `yearly=True`: `[source_id, year, yearly_productivity]` (joined with `impact_factor`, `citations`, `publications` when `paper_refs` is provided).
- Laziness: `yearly=True` preserves `LazyFrame` on `LazyFrame` input; `yearly=False` returns an eager `DataFrame`.

### `group_impact`

Aggregates paper-level normalized impact columns to authors, institutions, venues, or custom groups. Reference: [Waltman et al.](https://doi.org/10.1016/j.joi.2010.08.001).

```python
scisci.group_impact(
    papers_with_metrics, entity_table, *, group_col="author_id", paper_col="paper_id",
    fractional_credit=False, normalized_col="normalized_citations",
    percentile_col="citation_percentile", hit_cols=None, output=None,
)
```

- Averages multi-field paper rows before grouping; `fractional_credit=True` weights each entity by `1 / k_p`.
- Output: `[<group_col>, pub_count]` plus `mncs`, `mean_percentile`, `hit_count_<suffix>`, and `pp_top_<suffix>` for whichever impact columns are present.

---

## `scisci.networks`

Network builders return edge tables (`[source, target, weight]`, prefixed with `year` when temporal) that feed directly into any analyzer below. `citation_net` keeps `[citing_col, cited_col]`, and analyzers automatically fall back to `[citing_paper_id, cited_paper_id]` when `source`/`target` are absent.

Pass `nodes=` to any analyzer to include isolated nodes not present in the edge table (accepting sequences, `polars.Series`, `pandas.Series`/`Index`, `pyarrow.Array`/`ChunkedArray`, single-column tables, or file paths). For `centrality`, `personalization`, `initialization`, and `dangling` accept a dict, sequence, 1-D Series/Index/PyArrow array, two-column table, or file path.

### Builders

#### `citation_net`

Static or year-sliced directed citation network with optional self-loop and author self-citation removal. Reference: [Price](https://doi.org/10.1126/science.149.3683.510).

```python
scisci.citation_net(
    paper_refs, *, papers=None, paper_authors=None, focus_paper_ids=None,
    focus_constraint=None, remove_self_loops=True, remove_author_self_citations=False,
    temporal=None, citing_col="citing_paper_id", cited_col="cited_paper_id",
    paper_col="paper_id", author_col="author_id", year_col="year",
    citing_year_col="citing_year", output=None,
)
```

- `focus_constraint in {"full", "induced", "citing", "cited", "ego"}`. Output: `[<citing_col>, <cited_col>]` (prefixed with `year_col` when temporal).

#### `coauthor_net`

Static or year-sliced weighted co-authorship network. Reference: [Newman](https://doi.org/10.1103/PhysRevE.64.016132).

```python
scisci.coauthor_net(
    paper_authors, *, papers=None, focus_author_ids=None, focus_paper_ids=None,
    focus_constraint=None, weighting="count", remove_diagonal=True,
    max_bridge_degree=None, temporal=None, upper_triangle=False,
    author_col="author_id", paper_col="paper_id", year_col="year",
    weight_col=None, output=None,
)
```

- `weighting in {"count", "newman", "newman_fractional", "inverse_degree"}` (`1 / (k - 1)` for Newman, `1 / k` for inverse degree); `focus_constraint in {"full", "subset", "bridge", "ego", "bridge_subset"}`. Output: `[source, target, weight]` (prefixed with `year` when temporal).

#### `cocitation_net`

Static or year-sliced weighted co-citation network among cited papers. Reference: [Small](https://doi.org/10.1002/asi.4630240406).

```python
scisci.cocitation_net(
    paper_refs, *, papers=None, focus_paper_ids=None, focus_constraint=None,
    weighting="count", remove_diagonal=True, max_bridge_degree=None, temporal=None,
    upper_triangle=False, citing_col="citing_paper_id", cited_col="cited_paper_id",
    paper_col="paper_id", year_col="year", citing_year_col="citing_year", output=None,
)
```

- Same `weighting` and `focus_constraint` options as `coauthor_net`. Output: `[source, target, weight]` (prefixed with `year` when temporal).

#### `cociting_net`

Static or year-sliced weighted bibliographic coupling network among citing papers. Reference: [Kessler](https://doi.org/10.1002/asi.5090140103).

```python
scisci.cociting_net(
    paper_refs, *, papers=None, focus_paper_ids=None, focus_constraint=None,
    weighting="count", remove_diagonal=True, max_bridge_degree=None, temporal=None,
    upper_triangle=False, citing_col="citing_paper_id", cited_col="cited_paper_id",
    paper_col="paper_id", year_col="year", citing_year_col="citing_year", output=None,
)
```

- Same `weighting` and `focus_constraint` options as `coauthor_net`. Output: `[source, target, weight]` (prefixed with `year` when temporal).

#### `bipartite_proj`

General static or temporal one-mode projection of any bipartite edge table. Reference: [Newman](https://doi.org/10.1103/PhysRevE.64.016132).

```python
scisci.bipartite_proj(
    edges, *, row_col, col_col, mode="rows", weight_col=None, focus_ids=None,
    focus_constraint=None, weighting="count", remove_diagonal=True,
    max_bridge_degree=None, years=None, year_id_col=None, year_col=None,
    temporal_by="col", upper_triangle=False, output=None,
)
```

- `mode in {"rows", "cols", "coauthorship", "cocitation", "cociting"}`, `temporal_by in {"col", "row", "bridge", "primary"}`. Output: `[source, target, weight]` (prefixed with `year` when temporal).

#### `trajectory_net`

Directed career or institutional mobility transition graph over ordered entity–time–state records. Reference: [Deville et al.](https://doi.org/10.1038/srep04770).

```python
scisci.trajectory_net(
    events, *, entity_col="author_id", time_col="year", state_col="affiliation_id",
    collapse_consecutive=True, aggregate=False, temporal=False,
    allow_self_transitions=False, output=None,
)
```

- Collapses consecutive identical states per entity by default.
- Output: `[<entity_col>, <time_col>, <state_col>, next_state, next_time]` (`aggregate=False`), `[source, target, weight]` (`aggregate=True, temporal=False`), or `[<time_col>, source, target, weight]` (`aggregate=True, temporal=True`).

### Analyzers

#### `backbone`

Prunes or rescales weighted edges via disparity filter, threshold, or Schubert–Glänzel normalization. References: [Serrano et al.](https://doi.org/10.1073/pnas.0808904106), [Schubert & Glänzel](https://doi.org/10.1007/s11192-006-0160-7).

```python
scisci.backbone(
    edges, *, method="disparity", alpha=0.05, undirected=False, keep_degree1=False,
    threshold=None, inclusive=False, source_col="source", target_col="target",
    weight_col="weight", output=None,
)
```

- `method in {"disparity", "threshold", "schubert_glanzel"}`. Output: `[<source_col>, <target_col>, <weight_col>]`.

#### `centrality`

Weighted or unweighted PageRank or principal left eigenvector centrality. References: [Brin & Page](https://doi.org/10.1016/S0169-7552(98)00110-X), [Bonacich](https://doi.org/10.1080/0022250X.1972.9989806).

```python
scisci.centrality(
    edges, *, method="pagerank", alpha=0.85, max_iter=100, tol=1e-6,
    tol_scaled_by_n=False, shift=True, nodes=None, personalization=None,
    initialization=None, dangling=None, return_meta=False,
    source_col="source", target_col="target", weight_col="weight",
    node_col="node_id", output=None,
)
```

- `method in {"pagerank", "eigenvector"}` (`shift=True` iterates on `A + I` so bipartite/periodic graphs converge).
- Output: `[<node_col>, score]`, or `(df, ConvergenceMeta)` with `{"converged", "iterations"}` when `return_meta=True`.

#### `communities`

Multi-level Louvain modularity community detection. Reference: [Blondel et al.](https://doi.org/10.1088/1742-5468/2008/10/P10008).

```python
scisci.communities(
    edges, *, resolution=1.0, min_gain=1e-7, max_iter_per_level=100, max_levels=50,
    seed=None, nodes=None, return_meta=False, source_col="source", target_col="target",
    weight_col="weight", node_col="node_id", output=None,
)
```

- Output: `[<node_col>, community_id]`, or `(df, LouvainMeta)` with `{"num_communities", "modularity", "levels"}` when `return_meta=True`.

#### `k_core`

Batagelj–Zaveršnik `k`-core decomposition across node shells. Reference: [Seidman](https://doi.org/10.1016/0378-8733(83)90028-X).

```python
scisci.k_core(
    edges, *, nodes=None, return_meta=False, source_col="source", target_col="target",
    node_col="node_id", output=None,
)
```

- Output: `[<node_col>, core_number]`, or `(df, KCoreMeta)` with `{"max_core"}` when `return_meta=True`.

#### `components`

Weakly or strongly connected components, or largest connected component extraction. Reference: [Tarjan](https://doi.org/10.1137/0201010).

```python
scisci.components(
    edges, *, mode="weak", largest_only=False, return_edges=False, nodes=None,
    return_meta=False, source_col="source", target_col="target", weight_col="weight",
    node_col="node_id", output=None,
)
```

- `mode in {"weak", "strong"}`.
- Output: `[<node_col>, component_id]` (or `(df, ComponentsMeta)` with `{"num_components"}` when `return_meta=True`); when `largest_only=True`, returns `[<node_col>]` or induced edges if `return_edges=True`.

#### `clustering`

Local clustering coefficients, triangle counts, and global transitivity. Reference: [Watts & Strogatz](https://doi.org/10.1038/30918).

```python
scisci.clustering(
    edges, *, zero_if_lt2=True, nodes=None, return_meta=False,
    source_col="source", target_col="target", node_col="node_id", output=None,
)
```

- Output: `[<node_col>, local_clustering, triangles]`, or `(df, ClusteringMeta)` with `{"global_transitivity", "average_clustering", "average_clustering_deg_ge2"}` when `return_meta=True`.

#### `structural_holes`

Burt's network brokerage constraint, effective size, and efficiency. Reference: [Burt](https://doi.org/10.1086/421787).

```python
scisci.structural_holes(
    edges, *, nodes=None, source_col="source", target_col="target", weight_col="weight",
    node_col="node_id", output=None,
)
```

- Output: `[<node_col>, constraint, effective_size, efficiency]`.
