# Science of Science metrics reference

Every function in `scisci.metrics` accepts CSV, TSV, Parquet, IPC, NDJSON, or DataFrame tables, with keyword arguments (`paper_col`, `year_col`, `citing_col`, `cited_col`, `author_col`, `field_col`, `source_col`, `citation_col`, `embedding_col`) to match your column names. Pass `output="out.parquet"` (or `.csv`, `.tsv`, `.ipc`, `.ndjson`) to write the result to disk as well as return it; undefined ratios and statistics return `null`.

```python
import scisci

cd5 = scisci.metrics.disruption_index(
    "data/paper_refs.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    cite_window=(0, 5),
    output="out/cd5.parquet",
)
```

| Topic | Functions |
| :--- | :--- |
| [Publication impact and disruption](#publication-impact-and-disruption) | `disruption_index`, `disruption_nok`, `multidimensional_impact`, `sleeping_beauty`, `longterm_impact`, `reference_age_stats` |
| [Citation normalization and hit papers](#citation-normalization-and-hit-papers) | `normalized_citations`, `citation_percentile`, `citation_rank`, `hit_papers`, `group_impact_summary`, `article_citation_rate`, `field_citation_rate`, `relative_citation_ratio`, `compute_rcr_from_fcr`, `netnormcite_index` |
| [Interdisciplinarity and field reach](#interdisciplinarity-and-field-reach) | `field_diversity`, `field_citation_share`, `field_citation_strength`, `field_citation_distance`, `rao_stirling_interdisciplinarity` |
| [Novelty and recombination](#novelty-and-recombination) | `novelty_conventionality`, `analytical_commonness`, `recombination_novelty` |
| [Author career and dynamics](#author-career-and-dynamics) | `author_productivity`, `author_yearly_productivity`, `author_career_span`, `author_top_field`, `h_index`, `g_index`, `c_index`, `p_index`, `q_factor`, `career_hit_timing`, `career_hit_events`, `career_hotstreak`, `yearly_productivity_trajectory`, `pivot_score`, `career_cociting_network_topics` |
| [Team and geography](#team-and-geography) | `team_freshness`, `team_career_age`, `collaboration_scope`, `geo_dispersion`, `chaperone_status`, `chaperone_venue_index` |
| [Semantic embeddings](#semantic-embeddings) | `embedding_novelty`, `semantic_reference_distance`, `semantic_disruption`, `semantic_career_pivot` |
| [Scientific credit allocation](#scientific-credit-allocation) | `credit_share`, `credit_share_temporal`, `diffusion_of_scientific_credit` |
| [Journal metrics](#journal-metrics) | `journal_productivity`, `journal_yearly_productivity`, `journal_h_index`, `journal_impact_factor` |

## Publication impact and disruption

### Disruption index family

`disruption_index` and `disruption_nok` measure whether later papers cite a focal paper on its own (disrupting prior work) or alongside its references (consolidating prior work).

For focal paper $p$ published in year $y_p$, let $R(p)$ be its deduplicated outgoing references and $C(p)$ be its distinct incoming citing papers excluding self-citations. Optional lag windows restrict $R(p)$ to `ref_window = (l_r, u_r)` with $l_r \le y_p - y_r \le u_r$, and restrict citing papers to `cite_window = (l_c, u_c)` measured relative to focal year $y_p$ ($l_c \le y_c - y_p \le u_c$, such as `(0, 5)` for $CD_5$). Let $U(p) = \big(\bigcup_{r \in R(p)} C(r)\big) \setminus \{p\}$ be all distinct papers citing at least one reference of $p$ within the same `cite_window`.

For any paper $u$, define its shared-reference count with $p$ as $s_p(u) = |R(u) \cap R(p)|$. Given consolidation threshold $l = \text{threshold\_l} \ge 1$ (default `1` for $CD$, or `5` for $DI_5$) and $l_k = \text{nk\_threshold} \ge 1$ (default `1`):

- `ni` ($n_i$): citing papers that cite only focal paper $p$ and none of its references ($s_p(c) = 0$).
- `nj` ($n_{j,l}$): citing papers that cite both $p$ and at least $l$ of its references ($s_p(c) \ge l$).
- `nk` ($n_k$): papers that cite at least $l_k$ of $p$'s references without citing $p$ ($u \in U(p) \setminus C(p)$ with $s_p(u) \ge l_k$).

$$n_i = |\{c \in C(p) : s_p(c) = 0\}|, \qquad n_{j,l} = |\{c \in C(p) : s_p(c) \ge l\}|, \qquad n_k = |\{u \in U(p) \setminus C(p) : s_p(u) \ge l_k\}|$$

$$DI_l(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad DI_l^{\text{nok}}(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l}}$$

$$D_{\text{disrupt},l}(p) = \frac{n_i}{n_i + n_{j,l} + n_k}, \qquad D_{\text{consolidate},l}(p) = \frac{n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad m_t(p) = DI_l(p) \cdot (n_i + n_{j,l})$$

When $l > 1$, citing papers with $1 \le s_p(c) < l$ are excluded from both $n_i$ and $n_{j,l}$. Papers with $|R(p)| = 0$ return `null` for all disruption ratios. Uncited papers ($|C(p)| = 0$) return `null` by default (`zero_if_uncited=False`); setting `zero_if_uncited=True` returns `0.0` for `disruption`, `d_disrupt`, and `d_consolidate` whenever $n_k > 0$, while `di_nok` and `m_index` stay `null`. Here `m_index` is the impact-weighted disruption score $DI_l \cdot (n_i + n_{j,l})$, distinct from Hirsch's author $m$-quotient.

`disruption_index(paper_refs, papers=None, *, focus_paper_ids=None, cite_window=None, ref_window=None, zero_if_uncited=False, threshold_l=1, nk_threshold=1, output=None)` returns `[paper_id, disruption, di_nok, d_disrupt, d_consolidate, m_index, ni, nj, nk]`.

`disruption_nok(paper_refs, papers=None, *, focus_paper_ids=None, cite_window=None, ref_window=None, threshold_l=1, output=None)` computes $DI_l^{\text{nok}}$ without scanning $U(p) \setminus C(p)$ for $n_k$, returning `[paper_id, di_nok, ni, nj]`.

### Multi-dimensional citation impact

`multidimensional_impact(paper_refs, papers=None, *, focus_paper_ids=None, cite_window=None, ref_window=None, output=None)` decomposes a paper's citing set $C(p)$ ($CP = |C(p)|$) along two axes.

On the loop-free induced subgraph $G_C(p)$ among citing papers, let $r_{\text{citing}}(c) = |R(c) \cap C(p)|$ count how many fellow citing papers $c$ cites:

$$\text{tr\_citing} = \sum_{c \in C(p)} r_{\text{citing}}(c), \qquad \text{citation\_depth} = \frac{\text{tr\_citing}}{CP}$$

$$\text{pcp\_citing\_gt0} = \frac{|\{c \in C(p) : r_{\text{citing}}(c) > 0\}|}{CP}, \qquad \text{citation\_breadth} = 1 - \text{pcp\_citing\_gt0}$$

`citing_components` counts the weakly connected components of $G_C(p)$, with `normalized_citing_components` $= \text{citing\_components} / CP \in (0, 1]$.

Relative to $R(p)$ with shared-reference count $s_p(c) = |R(c) \cap R(p)|$:

$$\text{tr\_cited} = \sum_{c \in C(p)} s_p(c), \qquad \text{mean\_shared\_refs} = \frac{\text{tr\_cited}}{CP}$$

$$\text{citation\_dependence} = \frac{|\{c \in C(p) : s_p(c) > 0\}|}{CP}, \qquad \text{citation\_independence} = \frac{|\{c \in C(p) : s_p(c) = 0\}|}{CP}$$

When $CP = 0$, `citing_components` is `0` and all ratios are `null`. When $|R(p)| = 0$, `mean_shared_refs`, `citation_dependence`, and `citation_independence` are `null`. Output columns are `[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0, citation_breadth, citing_components, normalized_citing_components, tr_cited, mean_shared_refs, citation_dependence, citation_independence]`.

### Sleeping beauty

`sleeping_beauty(papers, paper_refs, *, null_if_uncited=True, output=None)` quantifies delayed recognition from a paper's annual citation sequence.

For paper $p$ published in year $y_0$, let $c_0, c_1, \dots, c_T$ be the zero-filled annual citation counts at lags $t = y_{\text{cite}} - y_0 \ge 0$, and let $t_m = \arg\max_t c_t$ be the earliest lag reaching the peak annual citation count. For $t_m > 0$, the reference line from $(0, c_0)$ to $(t_m, c_{t_m})$ is $l_t = \frac{c_{t_m} - c_0}{t_m} t + c_0$, giving the beauty coefficient $B$ and awakening lag $t_a$:

$$B = \sum_{t=0}^{t_m} \frac{l_t - c_t}{\max\{1, c_t\}}, \qquad t_a = \arg\max_{0 \le t \le t_m} \frac{|(c_{t_m} - c_0)t - t_m c_t + t_m c_0|}{\sqrt{(c_{t_m} - c_0)^2 + t_m^2}}$$

When $t_m = 0$, $B = 0.0$ and $t_a = 0$. Uncited papers return `null` when `null_if_uncited=True` (or `B = 0.0`, `t_a = 0` when `False`). If `citing_year` is absent from `paper_refs`, citing years are resolved from `papers`. Output columns are `[paper_id, beauty_coefficient, awakening_time, awakening_year]`, where `awakening_year` equals $y_0 + t_a$.

### Mechanistic long-term impact

`longterm_impact(papers, paper_refs, *, m=30.0, min_citations=10, min_time_points=3, time_offset=0.5, max_iter=200, ftol=1e-10, xtol=1e-10, max_lambda=20.0, min_sigma=1e-3, max_sigma=20.0, output=None)` fits the Wang-Song-Barabasi cumulative citation model by bounded nonlinear least squares on $(t_k, C(t_k))$ with $t = (y_{\text{cite}} - y_{\text{pub}}) + \text{time\_offset}$:

$$c_i(t) = m\left(\exp\!\left(\lambda_i\,\Phi\!\left(\frac{\ln t - \mu_i}{\sigma_i}\right)\right) - 1\right), \qquad c_\infty = m\left(e^{\lambda_i} - 1\right)$$

Here $\Phi$ is the standard normal cumulative distribution function, $m$ is the average reference-list length parameter, $\lambda_i > 0$ captures relative fitness, $\mu_i$ captures immediacy, and $\sigma_i > 0$ captures longevity. Papers below `min_citations` or `min_time_points` receive `null` parameter estimates and `converged = false`. Output columns are `[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]`.

### Reference age distribution and Price index

`reference_age_stats(paper_refs, papers=None, *, price_window=5, drop_negative_ages=True, negative_policy=None, ddof=1, include_all_papers=False, include_hotspot=False, output=None)` summarizes reference ages $\Delta t(p, r) = y_p - y_r$ over deduplicated, loop-free outgoing edges $(p \to r)$.

`negative_policy` controls edges with $\Delta t < 0$: `"drop"` (default when `drop_negative_ages=True`), `"zero"` (clips negative ages to `0.0`), or `"keep"`. Over the $m$ valid aged references of paper $p$:

$$\text{cv\_ref\_age}(p) = \frac{\sigma_p}{\mu_p}, \qquad \text{price\_index}(p) = \frac{|\{r : 0 \le \Delta t(p, r) \le \text{price\_window}\}|}{m}$$

`cv_ref_age` is `null` when $m < 2$ or $\mu_p \le 0$. Setting `include_all_papers=True` (requires `papers`) preserves papers without valid references as `ref_count = 0` and `null` statistics. Setting `include_hotspot=True` appends boolean `is_hotspot`, marking papers with `(mean_ref_age < cohort_median_mean_age) & (cv_ref_age > cohort_median_cv_age)` within each publication-year cohort. Output columns are `[paper_id, ref_count, mean_ref_age, median_ref_age, std_ref_age, cv_ref_age, iqr_ref_age, p10_ref_age, p90_ref_age, price_index]`, plus `is_hotspot` when requested.

## Citation normalization and hit papers

### Cohort-normalized citations

`normalized_citations(papers, *, paper_fields=None, citation_col="citation_count", group_cols=None, multi_field="per_field", output=None)` divides each paper's citations by the mean of its cohort $G$ (`(field_id, year)` when `paper_fields` is supplied or `field_id` is present in `papers`, `(year,)` otherwise, or `()` for a single global cohort):

$$c_0(G) = \frac{1}{|G|} \sum_{u \in G} c_u, \qquad c_f(p, G) = \begin{cases} c_p / c_0(G) & c_0(G) > 0 \\ \text{null} & c_0(G) = 0 \end{cases}$$

When `multi_field="per_field"`, the output has one row per `(paper, cohort)` with columns `[paper_id, *group_cols, <citation_col>, c0, normalized_citations]`. When `multi_field="mean"`, scores are averaged across each paper's assigned fields, returning `[paper_id, *(g for g in group_cols if g != field_col), <citation_col>, field_count, normalized_citations]`.

### Citation percentiles and ranks

`citation_percentile(papers, *, paper_fields=None, method="hazen", citation_col="citation_count", group_cols=None, multi_field="per_field", output=None)` maps citations to within-cohort percentiles. In cohort $G$ of size $N$, let $n_{<}(p) = |\{u \in G : c_u < c_p\}|$ and $n_{=}(p) = |\{u \in G : c_u = c_p\}|$:

$$P_{\text{hazen}}(p, G) = 100 \cdot \frac{n_{<}(p) + 0.5\,n_{=}(p)}{N} \in (0, 100), \qquad P_{\text{strict}}(p, G) = 100 \cdot \frac{n_{<}(p)}{N} \in [0, 100)$$

The `"hazen"` mid-rank estimator has an exact cohort mean of `50.0` under arbitrary citation ties. Output columns are `[paper_id, *group_cols, <citation_col>, citation_percentile]` for `multi_field="per_field"`, or `[paper_id, *keep_groups, <citation_col>, field_count, citation_percentile]` for `multi_field="mean"`.

`citation_rank(papers, *, rank_col="citation_count", group_cols=("year",), ascending=True, normalized=False, tie_method="average", output=None)` computes 0-indexed within-cohort ranks using `tie_method in {"average", "min", "max", "dense", "ordinal"}`. Setting `normalized=True` scales ranks to `[0.0, 1.0]` via `raw_rank / (N - 1)` (or `raw_rank / max_rank` for `"dense"`), returning `0.0` on singleton cohorts ($N = 1$). Output columns are `[paper_id, *group_cols, <rank_col>, citation_rank]`.

### Hit papers

`hit_papers(papers, *, paper_fields=None, percentiles=(0.01, 0.05, 0.10), method="inclusive", multi_field="per_field", require_positive=None, citation_col="citation_count", group_cols=None, output=None)` flags upper-tail papers for each threshold $q \in (0, 1]$ (defaulting to `hit_1pct`, `hit_5pct`, `hit_10pct`).

In cohort $G$ of size $N$, let $n_{>}(p) = |\{u \in G : c_u > c_p\}|$ and $n_{=}(p) = |\{u \in G : c_u = c_p\}|$.

For `method="inclusive"` (`require_positive` defaults to `True` so uncited papers are never hits):

$$\text{hit}_q(p, G) = \mathbb{I}\!\left[c_p > 0 \land n_{>}(p) < q N\right]$$

For `method="fractional"` (`require_positive` defaults to `False` so boundary ties split proportionally and the cohort mean equals $q$ exactly):

$$h_q^{\text{frac}}(p, G) = \begin{cases} 1.0 & n_{>}(p) + n_{=}(p) \le q N \\ 0.0 & n_{>}(p) \ge q N \\ \dfrac{q N - n_{>}(p)}{n_{=}(p)} & \text{otherwise} \end{cases}$$

`multi_field` accepts `"per_field"` (one row per `(paper, cohort)`), `"any"` (logical OR for `"inclusive"` or max for `"fractional"` across fields), or `"mean"` (fractional field average). Output columns are `[paper_id, *group_cols, <citation_col>, *hit_cols]` for `"per_field"`, and `[paper_id, *keep_groups, <citation_col>, field_count, *hit_cols]` for `"any"` or `"mean"`.

### Group impact summary

`group_impact_summary(papers_with_metrics, entity_table, *, group_col="author_id", paper_col="paper_id", fractional_credit=False, normalized_col="normalized_citations", percentile_col="citation_percentile", hit_cols=None, output=None)` aggregates paper-level normalized impact metrics to authors, institutions, venues, or custom groups.

Multi-field rows in `papers_with_metrics` are averaged per `paper_id` first so multi-field papers receive unit weight. When `fractional_credit=True`, entity $g$ on a paper with $k_p$ distinct entities receives weight $w_{g,p} = 1 / k_p$; otherwise $w_{g,p} = 1$. The function detects all `hit_*` columns automatically when `hit_cols=None` and returns `[<group_col>, pub_count, mncs, mean_percentile, hit_count_<suffix>, pp_top_<suffix>, ...]` for whichever metric columns appear in `papers_with_metrics`.

### Relative citation ratio and field citation rate

The NIH iCite Relative Citation Ratio (RCR) benchmarks a paper's annual citation rate against the journal citation rates of its 2-hop co-citation neighborhood $N_{\text{co}}(p) = \big(\bigcup_{u \in C(p)} R(u)\big) \setminus \{p\}$. Four functions expose each stage individually alongside a combined scoring call:

1. `article_citation_rate(papers, *, eval_year, min_age_years=1, citation_col="citation_count", output=None)` computes annualized citation rates $\text{ACR}(p) = C(p) / (\text{eval\_year} - y_p)$ for papers with $\text{eval\_year} - y_p \ge \text{min\_age\_years}$ (`null` otherwise), returning `[paper_id, acr]`.
2. `field_citation_rate(paper_refs, paper_jcr, *, papers=None, focus_paper_ids=None, weighting="unique", max_citing_year=None, fallback_own_jcr=False, include_focal_paper=False, jcr_col="jcr", output=None)` averages the 2-year journal citation rate (`jcr`, `jcr2`, or `impact_factor`, typically from `journal_impact_factor(..., window=2)`) across $N_{\text{co}}(p)$ using `"unique"` co-cited papers or co-citation `"frequency"` weights. Output columns are `[paper_id, fcr, citing_count, cocited_count, cocitation_incidences]`.
3. `relative_citation_ratio(papers, *, fcr=None, acr=None, benchmark_paper_ids=None, benchmark_col=None, regression="binned_median_ols", num_bins=20, calibrate_median=True, output=None)` fits the per-year expected citation rate $\widehat{\text{ECR}}_0(p) = \alpha_y + \beta_y\,\text{FCR}(p)$ over each publication year's benchmark cohort $B_y$ using `"binned_median_ols"`, `"ols"`, or `"quantile_median"`. When `calibrate_median=True`, $\widehat{\text{ECR}}_0$ is scaled by $s_y = \operatorname{median}_{q \in B_y}(\text{ACR}(q) / \widehat{\text{ECR}}_0(q))$ so the benchmark median RCR equals `1.0`, yielding $\text{RCR}(p) = \text{ACR}(p) / (s_y\,\widehat{\text{ECR}}_0(p))$ in `[paper_id, ecr, rcr]`.
4. `compute_rcr_from_fcr(papers, fcr=None, *, benchmark_paper_ids=None, evaluation_year=None, min_age_years=1, regression="binned_median_ols", n_bins=20, calibrate_median=True, fallback_own_jcr=False, jcr_col="jcr2", citation_col="citation_count", fcr_col="fcr", output=None)` combines ACR calculation, ECR regression, median calibration, and RCR scoring from `papers` and `fcr` in one call (also exported from `scisci.metrics.journal`), returning `[paper_id, year, acr, fcr, ecr, rcr]`.

### Network-normalized citation index

`netnormcite_index(paper_refs, papers, *, focus_paper_ids=None, horizon_years=5, output=None)` normalizes each annual citation slice directly against papers co-cited in the same year, without journal or field taxonomies.

For lags $t \in \{0, 1, \dots, T\}$ ($T = \text{horizon\_years}$), let $C(p, y_p + t)$ be papers published in year $y_p + t$ that cite $p$, let $N_t(p) = \big(\bigcup_{u \in C(p, y_p + t)} R(u)\big) \setminus \{p\}$ be the co-cited peer set at lag $t$, and let $c(q, y)$ be citations received by paper $q$ in year $y$:

$$\bar{c}_t(p) = \frac{1}{|N_t(p)|} \sum_{q \in N_t(p)} c(q, y_p + t), \qquad C_{\text{norm}}^T(p) = \sum_{t=0}^{T} \begin{cases} c(p, y_p + t) / \bar{c}_t(p) & |N_t(p)| \ge 1 \land \bar{c}_t(p) > 0 \\ 0 & \text{otherwise} \end{cases}$$

The output columns are `[paper_id, year, cnorm]`.

## Interdisciplinarity and field reach

### Reference interdisciplinarity and citation reach

`field_diversity(paper_refs, paper_fields, *, direction="references", fractional_fields=True, log_base=math.e, finite_correction=False, normalized_shannon=False, cross_field_mode="fractional", focus_paper_ids=None, papers=None, cite_window=None, output=None)` evaluates field diversity over outgoing references (`direction="references"`, knowledge integration) or incoming citations (`direction="citations"`, broad impact and citation reach).

For focal paper $p$ and its deduplicated field-annotated neighbors $N_F(p)$, each neighbor $q$ contributes weight $w(q, f) = 1 / |F(q)|$ when `fractional_fields=True` (or `1.0` when `False`). With total weight $N = \sum_{q, f} w(q, f)$, field totals $n_f = \sum_{q \in N_F(p)} w(q, f)$, and proportions $p_f = n_f / N$:

$$H(p) = -\sum_{p_f > 0} p_f \log_b p_f, \qquad \text{effective\_fields}(p) = \exp(H_{\text{nat}}(p))$$

$$\text{simpson}(p) = \begin{cases} 1 - \sum_f p_f^2 & \text{finite\_correction=False} \\ 1 - \dfrac{\sum_f n_f(n_f - 1)}{N(N - 1)} & \text{finite\_correction=True} \end{cases}$$

When `normalized_shannon=True`, `shannon` is divided by $\log_b K$, where $K$ is the number of distinct fields in `paper_fields`. Relative to $p$'s own fields $F(p)$, `cross_field_share` is $1 - \sum_{f \in F(p)} p_f$ under `cross_field_mode="fractional"`, or $|\{q \in N_F(p) : F(q) \cap F(p) = \emptyset\}| / |N_F(p)|$ under `cross_field_mode="disjoint"` (`null` if $p$ has no field assignment). Output columns are `[paper_id, neighbor_count, num_fields, shannon, simpson, effective_fields, cross_field_share]`.

### Field citation matrices, strengths, and distances

Three functions build field-to-field citation geometry from `paper_fields` and `paper_refs`, where edges $(u, v)$ follow `(citing, cited)` for `direction="references"` and `(cited, citing)` for `direction="citations"`, with paper-field weights $w(u, i) = 1 / |F(u)|$ when `fractional_fields=True` (else `1.0`):

$$M_{ij} = \sum_{(u, v) \in E} w(u, i)\,w(v, j)$$

- `field_citation_share(paper_fields, paper_refs, *, papers=None, direction="references", fractional_fields=True, norm_mode="row", output=None)` applies `norm_mode in {"none", "row", "col"}` to $M$ and emits all nonzero directed entries as `[source_field_id, target_field_id, share]` (static) or `[year, source_field_id, target_field_id, share]` when `papers` is provided.
- `field_citation_strength(paper_fields, paper_refs, papers, *, direction="references", fractional_fields=True, baseline_year=None, norm_mode=None, temporal=False, output=None)` divides normalized shares $S_{ij}$ by baseline field publication shares $\pi_k$ (over papers with `year >= baseline_year`): $\text{Strength}_{ij} = S_{ij} / \pi_j$ for `"references"` and $S_{ij} / \pi_i$ for `"citations"`. Output columns are `[source_field_id, target_field_id, strength]` or `[year, source_field_id, target_field_id, strength]` when `temporal=True`.
- `field_citation_distance(paper_fields, paper_refs, *, papers=None, direction="references", fractional_fields=True, norm_mode="none", metric="cosine", output=None)` computes upper-triangular pairwise row distances $D_{ij}$ ($i < j$) of $M$ using `metric in {"cosine", "euclidean", "l1", "l2"}`, returning `[i_field_id, j_field_id, distance]` or `[year, i_field_id, j_field_id, distance]` when `papers` is provided.

### Rao-Stirling interdisciplinarity

`rao_stirling_interdisciplinarity(paper_fields, paper_refs, *, focus_paper_ids=None, direction="references", fractional_fields=True, norm_mode="none", metric="cosine", papers=None, temporal=False, field_distances=None, output=None)` weights pairwise field diversity by inter-field cognitive distance $D_{ij}$:

$$RS(p) = \frac{1}{2} \mathbf{p}^T D \mathbf{p} = \sum_{i < j} D_{ij}\,p_i\,p_j$$

Here $p_i$ is paper $p$'s neighbor field distribution along `direction`, and $D_{ij}$ is either derived from the corpus field citation matrix (globally or per year when `temporal=True` and `papers` is supplied) or supplied directly via `field_distances` (such as the output of `field_citation_distance`). The returned frame has columns `[paper_id, rao_stirling]`.

## Novelty and recombination

### Null-ensemble atypicality and conventionality

`novelty_conventionality(paper_refs, papers=None, paper_sources=None, *, focus_paper_ids=None, n_samples=10, seed=42, ddof=0, output=None)` scores journal-pair co-citations against a citation-year-stratified null ensemble.

Independently for each citing year $y$, let paper $p$ cite venue $j$ with multiplicity $m_{p,j}$. Observed co-occurrence counts across all papers in year $y$ are:

$$O_{ij} = \sum_p m_{p,i}\,m_{p,j} \quad (i < j), \qquad O_{ii} = \sum_p \binom{m_{p,i}}{2} = \frac{1}{2}\sum_p m_{p,i}(m_{p,i} - 1)$$

Across `n_samples` random shuffles (controlled by `seed`) that permute cited venues within each cited-year stratum while keeping reference list lengths and reference age distributions fixed, let $\mu_{ij}$ and $\sigma_{ij}$ be the null mean and standard deviation:

$$Z_{ij} = \frac{O_{ij} - \mu_{ij}}{\sigma_{ij}} \quad (\sigma_{ij} > 0)$$

Because $Z_{ij}$ subtracts the null expectation $\mu_{ij}$ from the observed count $O_{ij}$, negative (lower) values indicate venue pairs that appear less often than chance expects (more atypical or novel), while positive values indicate more conventional pairings. Over all valid venue pairs referenced by paper $p$, `atyp_10pct_z` is the 10th percentile (tail atypicality) and `atyp_median_z` is the 50th percentile (conventionality).

The function accepts `(paper_refs, papers, paper_sources)`, `(paper_refs, papers)` when `source_id` is on `papers`, or pre-enriched `paper_refs` containing `citing_year`, `cited_year`, and `cited_source_id`, and returns `[paper_id, atyp_10pct_z, atyp_median_z, atyp_pairs]`.

### Analytical commonness and PMI novelty

`analytical_commonness(paper_refs, papers=None, paper_items=None, *, focus_paper_ids=None, baseline="endpoint", include_self_pairs=False, cited_item_col=None, item_col="source_id", output=None)` computes closed-form pointwise mutual information (PMI) commonness per citing year $t$ without Monte Carlo sampling.

- `baseline="endpoint"` (pair-configuration baseline): with unordered co-occurrence count $N_{ij,t}$, total pairs $N_t = \sum_{i \le j} N_{ij,t}$, and endpoint degree $d_{i,t} = 2 N_{ii,t} + \sum_{j \ne i} N_{ij,t}$:
  $$C_{ij,t} = \frac{2 N_t\,N_{ij,t}}{d_{i,t}\,d_{j,t}} \quad (i < j), \qquad C_{ii,t} = \frac{4 N_t\,N_{ii,t}}{d_{i,t}^2}$$
- `baseline="paper_marginal"`: over distinct cited items $S(p)$ per paper in year $t$ ($|P_t|$ papers, item document frequency $N_{i,t}$):
  $$C_{ij,t} = \frac{N_{ij,t}\,|P_t|}{N_{i,t}\,N_{j,t}}$$

For each paper, pairwise commonness values are summarized at the 10th percentile, median, and minimum, alongside log-novelty $-\ln(C)$: `[paper_id, commonness_p10, commonness_median, commonness_min, novelty_p10, novelty_median, valid_pairs]`.

### First-time recombination novelty

`recombination_novelty(paper_refs, papers=None, paper_items=None, *, focus_paper_ids=None, cos_window=3, require_known_items=True, min_prior_years=1, cited_item_col=None, item_col="source_id", output=None)` identifies item pairs $\{i, j\} \subset S(p)$ ($i < j$) in year $t$ that have never co-occurred in any prior year $y < t$ (requiring both $i$ and $j$ to have appeared individually before year $t$ when `require_known_items=True`).

Let $\cos_t(i, j)$ be the cosine similarity between rows $i$ and $j$ of the co-citation matrix accumulated over the prior window $[t - W, t - 1]$ (`cos_window = W`, or all prior years when `cos_window=None`):

$$\text{wang\_novelty}(p) = \sum_{\substack{\{i, j\} \subset S(p),\, i < j \\ (i, j)\text{ new at }t}} \left(1 - \cos_t(i, j)\right), \qquad \text{new\_combination\_share}(p) = \frac{\text{new\_combination\_count}(p)}{\binom{|S(p)|}{2}}$$

Papers in the initial `min_prior_years` burn-in period return `null` so corpus start boundaries do not inflate novelty; post-burn-in papers with $|S(p)| \ge 2$ and zero new pairs return `0.0`. Output columns are `[paper_id, wang_novelty, new_combination_share, mean_new_combination_distance, max_new_combination_distance, new_combination_count, total_combination_count]`.

## Author career and dynamics

### Productivity, career span, and primary field

Four functions summarize author output and field specialization:

- `author_productivity(paper_authors, *, output=None)` counts distinct publications per author, returning `[author_id, productivity]`.
- `author_yearly_productivity(paper_authors, papers=None, *, output=None)` counts distinct publications per `(author_id, year)` (reading `year` from `papers` or directly from `paper_authors` when `papers=None`), returning `[author_id, year, yearly_productivity]`.
- `author_career_span(paper_authors, papers=None, *, inclusive=False, output=None)` computes earliest and latest publication years and `career_length = end_year - start_year` (or `end_year - start_year + 1` when `inclusive=True`), returning `[author_id, start_year, end_year, career_length]`.
- `author_top_field(paper_authors, paper_fields, *, fractional_field_counts=False, output=None)` aggregates field assignments across an author's papers (weighting each paper-field link by $1 / |F(p)|$ when `fractional_field_counts=True`, else `1.0`) and breaks ties deterministically by smallest `field_id`, returning `[author_id, field_id, field_weight]`.

### Cumulative citation indices and Q-factor

All five impact indices accept either `(paper_authors, papers)` or a single pre-joined table with `papers=None`:

- `h_index(paper_authors, papers=None, *, citation_col="citation_count", output=None)`: largest integer $h$ such that the author has at least $h$ papers with $\ge h$ citations, returning `[author_id, h_index]`.
- `g_index(paper_authors, papers=None, *, citation_col="citation_count", output=None)`: largest integer $g$ such that the author's top $g$ papers sum to at least $g^2$ citations ($\sum_{k=1}^g c_{(k)} \ge g^2$), returning `[author_id, g_index]`.
- `c_index(paper_authors, papers=None, *, citation_col="citation_count", output=None)`: maximum single-paper citation count $\max_k c_k$ per author, returning `[author_id, c_index]`.
- `p_index(paper_authors, papers=None, *, citation_col="citation_count", output=None)`: number of cited papers $|\{k : c_k > 0\}|$ per author, returning `[author_id, p_index]`.
- `q_factor(paper_authors, papers=None, *, baseline="global_mean", mu_p=None, citation_col="citation_count", output=None)`: multiplicative impact ability parameter under the Random Impact Rule,
  $$Q_a = \exp\!\left(\frac{1}{|P_+(a)|}\sum_{p \in P_+(a)} \ln c_p - \mu_p\right)$$
  over cited papers $P_+(a) = \{p \in P(a) : c_p > 0\}$, where `baseline="global_mean"` sets $\mu_p$ to the global mean of $\ln c$ across cited author-paper pairs, `"zero"` sets $\mu_p = 0$, and `"fixed"` uses the explicit `mu_p` argument (`null` for authors with no cited papers). Output columns are `[author_id, q_factor]`.

### Career hit timing and inter-hit spacing

`career_hit_timing` and `career_hit_events` order each author's deduplicated publications chronologically by `(year, [publication_date,] paper_id)` as $p_1, \dots, p_N$ ($1$-indexed) with career span $T = y_N - y_1$, testing the Random Impact Rule ($N^*/N \sim \text{Uniform}(0, 1]$) and measuring inter-hit clustering.

`career_hit_timing(paper_authors, papers, *, impact_col="citation_count", hit_col=None, n_norm_mode="sinatra", tie_break="first", min_papers=1, require_positive_max=True, ddof=1, date_col=None, output=None)` locates the highest-impact paper $p_{k^*}$ (`tie_break in {"first", "last", "mean"}`):

$$N^*/N = \begin{cases} k^* / N & \text{n\_norm\_mode="sinatra"} \\ (k^* - 1) / (N - 1) & \text{n\_norm\_mode="zero\_one"} \end{cases}, \qquad t^*/T = \frac{y^* - y_1}{T}$$

For $N \ge 2$, it measures sequence and year gaps between the top two papers (`top2_index_gap` $= |k_1 - k_2|$, `top2_index_gap_norm` $= |k_1 - k_2| / N$, `top2_year_gap` $= |y_1 - y_2|$, `top2_year_gap_norm` $= |y_1 - y_2| / T$). When `hit_col` is supplied, inter-hit sequence gaps $\tau_r = h_{r+1} - h_r$ over ordered hit positions $h_1 < \dots < h_m$ add `hit_count`, `mean_inter_hit_index_gap`, `std_inter_hit_index_gap`, `mean_inter_hit_year_gap`, and Goh-Barabasi burstiness (`hit_count >= 3`):

$$B = \frac{\sigma_\tau - \mu_\tau}{\sigma_\tau + \mu_\tau} \in [-1, 1]$$

Base output columns are `[author_id, n_star, n_total, n_star_norm, t_star, career_length, t_star_norm, max_impact, top2_index_gap, top2_index_gap_norm, top2_year_gap, top2_year_gap_norm]`, plus `[hit_count, mean_inter_hit_index_gap, std_inter_hit_index_gap, mean_inter_hit_year_gap, burstiness]` when `hit_col` is set.

`career_hit_events(paper_authors, papers, *, hit_col, n_norm_mode="sinatra", min_papers=1, date_col=None, output=None)` emits one row per `(author_id, paper_id)` where `hit_col > 0`, returning `[author_id, paper_id, year, career_index, n_total, n_norm, t_norm, prev_hit_index_gap, prev_hit_year_gap]`.

### Career hot streaks

`career_hotstreak(paper_authors, papers=None, *, max_k=1, l1_lambda=1.0, log_offset=1.0, hot_only=False, penalty_mode="full", allow_start_at_zero=True, min_window=5, window_fraction=0.1, grid_points=33, citation_col="citation_count", output=None)` fits piecewise-constant elevated-impact segments on each author's chronological citation sequence.

Papers are sorted by `(year, paper_id)`, transformed as $x_t = \log_{10}(c_t + \text{log\_offset})$, and smoothed with a centered moving average of width $W = \max(\text{min\_window}, \lfloor \text{window\_fraction} \cdot N \rfloor)$ producing $M = N - W + 1$ points $y_0, \dots, y_{M-1}$. Over $k \in \{0, \dots, \text{max\_k}\}$ disjoint streak intervals $S_1, \dots, S_k$ ($|S_j| \ge 2$) sharing a background baseline $S_0$ ($|S_0| \ge 1$), the fit minimizes:

$$J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$$

where $p(k) = 1 + 3k$ for `penalty_mode="full"` (or $1$ for $k=0$ and $3k$ for $k \ge 1$ under `penalty_mode="streak_only"`). Setting `hot_only=True` restricts detected segments to elevated streaks ($\gamma_j > \gamma_0$).

`career_hotstreak` returns a `HotStreakResult` holding two tables, `(authors, streaks)`:

- `authors`: `[author_id, streak_count, baseline, error, objective, window_size]`
- `streaks`: `[author_id, streak_index, gamma, start, end, smoothed_start, smoothed_end]`

### Piecewise-linear productivity trajectories

`yearly_productivity_trajectory(yearly_counts, *, fill_missing_years=True, count_col="yearly_productivity", output=None)` fits a continuous two-segment piecewise-linear model to each author's annual publication counts (accepting the output of `author_yearly_productivity` directly):

$$\hat{y}(t) = \begin{cases} b + m_1(t - t_{\text{break}}) & t \le t_{\text{break}} \\ b + m_2(t - t_{\text{break}}) & t > t_{\text{break}} \end{cases}$$

When `fill_missing_years=True`, unobserved calendar years between an author's first and last active years are filled with zero publications before fitting. Output columns are `[author_id, t_break, b, m1, m2, rss]`, where `t_break` is the optimal change-point year, `b` is the fitted output at `t_break`, `m1` and `m2` are pre- and post-break slopes, and `rss` is the residual sum of squares.

### Research pivot score

`pivot_score(paper_authors, papers, paper_items, *, metric="cosine", previous_k=None, year_window=None, strict_prior_year=False, use_idf=False, idf_smooth=True, item_weights=None, item_paper_col=None, item_col=None, weight_col="weight", output=None)` measures how far each paper departs from an author's prior research history.

`paper_items` maps papers to fields, venues, or cited papers (reading `paper_id` or `citing_paper_id` alongside `field_id`, `source_id`, or `cited_paper_id`). For author $a$'s chronologically ordered paper $p_i$ with sparse item vector $\mathbf{v}_{p_i}$ (optionally weighted by corpus inverse document frequency when `use_idf=True` or custom `item_weights`) and prior history window $H_i$ (controlled by `previous_k`, `year_window`, and `strict_prior_year`, with history sum $\mathbf{R}_{a,i} = \sum_{q \in H_i} \mathbf{v}_q$):

$$\Phi_{\cos}(a, p_i) = 1 - \frac{\mathbf{v}_{p_i} \cdot \mathbf{R}_{a,i}}{\|\mathbf{v}_{p_i}\|_2\,\|\mathbf{R}_{a,i}\|_2}, \qquad \Phi_{\text{jaccard}}(a, p_i) = 1 - \frac{|S(p_i) \cap S(H_i)|}{|S(p_i) \cup S(H_i)|}$$

Empty prior windows ($H_i = \emptyset$) or zero vectors return `null`. Output columns are `[author_id, paper_id, year, pivot_score, similarity, cosine_similarity]`.

### Co-citing network career topics

`career_cociting_network_topics(paper_authors, paper_refs, papers, *, focus_author_ids=None, min_shared_refs=1, drop_unreferenced_papers=True, resolution=1.0, seed=None, null_shuffles=0, output=None)` extracts an author's endogenous research topics and topic-switching rate.

For each author, an unweighted bibliographic coupling graph links pairs of the author's papers sharing at least `min_shared_refs` references. Communities are detected on the largest connected component (LCC) via Louvain modularity optimization at `resolution`. Ordering LCC papers chronologically, the function compares the observed adjacent-paper topic-switching probability $P_{\text{switch}}$ against the analytical permutation null mean and standard deviation (or `null_shuffles` Monte Carlo permutations when `null_shuffles > 0`).

`career_cociting_network_topics` returns a `CareerTopicsResult` holding two tables, `(papers, authors)`:

- `papers`: `[author_id, paper_id, year, topic_community, degree]`
- `authors`: `[author_id, lcc_size, num_topics, modularity, switch_count, switch_probability, null_switch_mean, null_switch_std, switch_z_score, relative_switching]`

## Team and geography

### Team freshness and prior familiarity

`team_freshness(paper_authors, papers, *, focus_paper_ids=None, strict_prior_year=True, max_team_size=None, output=None)` quantifies prior collaboration history among the $n = |A(p)|$ deduplicated co-authors of paper $p$ (year $y_p$).

Let $w_{\text{prior}}(u, v)$ be the number of earlier co-authored papers between $u$ and $v$ ($y_q < y_p$ when `strict_prior_year=True`, or earlier in `(year, paper_id)` order when `False`), and let $y_{\text{first}}(u)$ be author $u$'s first observed publication year:

$$\text{newcomer\_share}(p) = \frac{|\{u \in A(p) : \forall v \in A(p) \setminus \{u\},\; w_{\text{prior}}(u, v) = 0\}|}{n}$$

$$\text{freshness}(p) = \frac{|\{\{u, v\} \subset A(p) : w_{\text{prior}}(u, v) = 0\}|}{\binom{n}{2}}, \qquad \text{prior\_familiarity}(p) = \frac{1}{\binom{n}{2}} \sum_{\{u, v\} \subset A(p)} w_{\text{prior}}(u, v)$$

`repeat_pair_share` equals $1 - \text{freshness}(p)$, and `career_newcomer_fraction` equals $\frac{1}{n}|\{u \in A(p) : y_{\text{first}}(u) = y_p\}|$. Solo papers ($n = 1$) return `null` for pairwise and team-newcomer ratios while preserving `career_newcomer_fraction`, `repeat_pair_count = 0`, `total_pairs = 0`, and `team_size = 1`. Papers exceeding `max_team_size` return `null` pairwise scores. Output columns are `[paper_id, freshness, prior_familiarity, repeat_pair_share, newcomer_share, career_newcomer_fraction, repeat_pair_count, total_pairs, team_size]`.

### Team academic career age and collaboration scope

`team_career_age(paper_authors, papers, *, rookie_max_age=5, ddof=1, position_col="author_position", output=None)` defines each author's academic age on paper $p$ as $\text{age}(a, p) = y_p - y_{\text{first}}(a) \ge 0$ and summarizes the team distribution: `[paper_id, team_size, mean_career_age, min_career_age, max_career_age, std_career_age, career_age_span, rookie_fraction, first_author_age, last_author_age]`, where `rookie_fraction` is the share of authors with $\text{age} \le \text{rookie\_max\_age}$, and `first_author_age` / `last_author_age` use `position_col` when present (`null` otherwise).

`collaboration_scope(paper_authors, affiliations=None, *, affiliation_col="affiliation_id", country_col="country_code", output=None)` counts distinct non-null institutions and countries per paper (joining `country_code` from `affiliations` when supplied, or reading directly from `paper_authors`). Output columns are `[paper_id, num_institutions, num_countries, is_cross_institution, is_international]`, where boolean flags are `true` when the respective count exceeds `1` and `null` when `0`.

### Geographic dispersion and remote collaboration

`geo_dispersion(paper_locations, affiliations=None, *, remote_threshold_km=10.0, remote_mode="max", earth_radius_km=6371.0088, output=None)` computes great-circle Haversine distances across all valid coordinate pairs $(\phi_1, \lambda_1), (\phi_2, \lambda_2)$ on each paper:

$$a = \sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right), \qquad d = 2 R \arcsin\!\left(\min(1, \sqrt{a})\right)$$

It accepts `(paper_authors, affiliations)` (joining `latitude` and `longitude` via `affiliation_id`) or a single `paper_locations` table with `affiliations=None`. Out-of-range (`|lat| > 90`, `|lon| > 180`) and non-finite coordinates are ignored. Papers with fewer than two valid points return `null` distances and `is_remote = null`; co-located teams ($\ge 2$ identical points) return `0.0` km and `is_remote = false`. `is_remote` compares `max_distance_km` (`remote_mode="max"`) or `mean_distance_km` (`remote_mode="mean"`) against `remote_threshold_km`. Output columns are `[paper_id, mean_distance_km, max_distance_km, min_distance_km, median_distance_km, is_remote, unique_locations, valid_points]`.

### Chaperone effect

`chaperone_status` and `chaperone_venue_index` measure how scientists transition into senior authorship within publication venues.

For author $a$ on paper $p$ in venue $v$ at year $y_p$, let $y_{\text{any}}(a, v)$ be $a$'s earliest appearance in venue $v$ in any role and $y_{\text{sen}}(a, v)$ be $a$'s earliest appearance as senior author in venue $v$:

- `"established"`: $y_{\text{sen}}(a, v) < y_p$
- `"chaperoned"`: $y_{\text{any}}(a, v) < y_p$ without prior senior authorship in $v$
- `"new"`: no prior publication in $v$ ($y_{\text{any}}(a, v) = y_p$)

`chaperone_status(paper_authors, papers, *, paper_sources=None, senior_position="last", include_solo=True, strict_prior_year=True, level="author_paper", output=None)` classifies both individual roles (`senior_position in {"last", "first", "corresponding"}`) and co-author mentoring indicators. At `level="author_paper"`, it returns `[paper_id, author_id, source_id, year, is_senior, status, is_venue_veteran, is_team_chaperoned, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`. At `level="paper"`, it aggregates to one row per `(paper_id, source_id, year)` with `[paper_id, source_id, year, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`.

`chaperone_venue_index(paper_authors, papers, *, paper_sources=None, n_shuffles=100, seed=42, senior_role="last", include_solo=True, strict_prior_year=True, eval_start_year=None, output=None)` computes the venue-level chaperone ratio $c(v) = N_{\text{chaperoned}}(v) / N_{\text{new}}(v)$ over senior authors and normalizes it by the random-position null mean $c_{\text{rand}}(v)$ across `n_shuffles` within-paper author-order permutations (controlled by `seed`, giving $C(v) = c(v) / c_{\text{rand}}(v)$), returning `[source_id, n_new, n_chaperoned, n_established, observed_ratio, null_mean_ratio, null_std_ratio, chaperone_index, chaperoned_share, valid_shuffles]`.

## Semantic embeddings

All four embedding functions take `paper_embeddings` containing `(paper_id, embedding)`, where `embedding` holds numeric vectors (list or array columns, or bracketed text vectors in CSV and TSV files). Non-zero vectors are L2-normalized to unit length $\hat{\mathbf{e}}_p = \mathbf{e}_p / \|\mathbf{e}_p\|_2$, and cosine distance is defined as $d_{\cos}(\mathbf{u}, \mathbf{v}) = 1 - \operatorname{clamp}\!\left(\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2\,\|\mathbf{v}\|_2}, -1, 1\right) \in [0, 2]$.

### Pairwise reference embedding novelty

`embedding_novelty(paper_refs, paper_embeddings, *, focus_paper_ids=None, mean_only=False, max_refs=None, seed=42, ddof=1, output=None)` evaluates pairwise cosine distances $d_{ab} = 1 - \hat{\mathbf{e}}_{r_a} \cdot \hat{\mathbf{e}}_{r_b}$ across a focal paper's embedded references $R_e(p)$ (requiring $|R_e(p)| \ge 2$).

Setting `mean_only=True` computes only the exact pairwise mean while returning `null` for `max`, `p90`, `p95`, `median`, and `std`. Setting `max_refs` deterministically subsamples large reference lists using `seed`. Output columns are `[paper_id, mean, max, p90, p95, median, std, valid_ref_count]`.

### Semantic reference distance and disruption

Let $\boldsymbol{\mu}_R(p) = \frac{1}{|R_e(p)|} \sum_{r \in R_e(p)} \hat{\mathbf{e}}_r$ and $\boldsymbol{\mu}_C(p) = \frac{1}{|C_e(p)|} \sum_{c \in C_e(p)} \hat{\mathbf{e}}_c$ be the mean unit vectors of a paper's embedded references and citing papers.

`semantic_reference_distance(paper_refs, paper_embeddings, *, focus_paper_ids=None, output=None)` measures both the cosine distance to the L2-normalized reference centroid and the mean pairwise cosine distance to individual references:

$$\text{ref\_centroid\_distance}(p) = d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_R(p)), \qquad \text{mean\_ref\_distance}(p) = \frac{1}{|R_e(p)|}\sum_{r \in R_e(p)} (1 - \hat{\mathbf{e}}_p \cdot \hat{\mathbf{e}}_r) = 1 - \hat{\mathbf{e}}_p \cdot \boldsymbol{\mu}_R(p)$$

Output columns are `[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]`.

`semantic_disruption(paper_refs, paper_embeddings, *, papers=None, focus_paper_ids=None, cite_window=None, ref_window=None, output=None)` compares whether subsequent citing papers align closer to $p$ than to $p$'s references, alongside pairwise dispersion among citing vectors ($|C_e(p)| \ge 2$):

$$\text{semantic\_disruption}(p) = d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p)) - d_{\cos}(\boldsymbol{\mu}_C(p), \hat{\mathbf{e}}_p) \in [-2, 2]$$

$$\text{citing\_semantic\_dispersion}(p) = 1 - \frac{\left\|\sum_{c \in C_e(p)} \hat{\mathbf{e}}_c\right\|_2^2 - |C_e(p)|}{|C_e(p)|(|C_e(p)| - 1)}$$

Positive `semantic_disruption` indicates that citing papers shift away from the reference centroid toward the focal paper. Output columns are `[paper_id, ref_centroid_distance, mean_ref_distance, cite_centroid_distance, cite_ref_centroid_distance, semantic_disruption, citing_semantic_dispersion, valid_ref_count, valid_cite_count]`.

### Semantic career pivot

`semantic_career_pivot(paper_authors, papers, paper_embeddings, *, previous_k=None, year_window=None, strict_prior_year=True, output=None)` tracks embedding-space shifts across each author's chronological publication sequence. For paper $p_i$ and prior embedded window $H_i$ (filtered by `previous_k`, `year_window`, and `strict_prior_year`), let $\mathbf{S}_i = \sum_{q \in H_i} \hat{\mathbf{e}}_q$; the function reports `pivot_distance` $= d_{\cos}(\hat{\mathbf{e}}_{p_i}, \mathbf{S}_i) \in [0, 2]$, `cosine_similarity` $= 1 - \text{pivot\_distance}$, and `prior_valid_count` $= |H_i|$ in `[author_id, paper_id, year, pivot_distance, cosine_similarity, prior_valid_count]`.

## Scientific credit allocation

### Collective credit share

`credit_share` and `credit_share_temporal` allocate co-author credit on a focal paper $p^*$ according to how the scientific community co-cites $p^*$ alongside each co-author's broader body of work.

For focal paper $p^*$ with co-author set $A(p^*)$ and citing papers $C(p^*)$, let $s_q = |\{u \in C(p^*) : q \in R(u)\}|$ be the co-citation strength of paper $q$ with $p^*$ (including $s_{p^*} = |C(p^*)|$). Co-author $a_i \in A(p^*)$ receives raw credit:

$$c_i = \sum_{q : a_i \in A(q)} \frac{s_q}{|A(q)|}$$

When `normed=True` (default), scores are normalized across $A(p^*)$ so $\sum_{a_i \in A(p^*)} c_i = 1$. `focus_paper_ids` accepts a list, a Series, a table, or a file path to an ID table.

- `credit_share(paper_refs, paper_authors, focus_paper_ids, *, normed=True, output=None)` computes static credit allocation over all citations, returning `[paper_id, author_id, credit_share]`.
- `credit_share_temporal(paper_refs, paper_authors, papers, focus_paper_ids, *, normed=True, output=None)` accumulates co-citations year by year over citing years, returning `[paper_id, author_id, year, credit_share]`.

### Diffusion of scientific credit

`diffusion_of_scientific_credit(paper_refs, paper_authors, *, papers=None, alpha=0.9, max_iter=100, tol=1e-10, exclude_self_citations=False, return_meta=False, output=None)` computes global author credit scores via Personalized PageRank on the weighted author-to-author citation network.

Let $B_{a,p} = \mathbb{I}[a \in A(p)] / k_p$ (where $k_p$ is inferred from `paper_authors` or read from `papers[team_size_col]` when `papers` is supplied) and let $C$ be the paper citation adjacency matrix. On the weighted author graph $W = B C B^T$ (excluding author self-loops when `exclude_self_citations=True`), stationary credit $\mathbf{x}$ solves the teleportation system with damping `alpha` and fractional-productivity personalization $p_a \propto \sum_{p \in P(a)} 1 / k_p$ until $\|\mathbf{x}^{(t)} - \mathbf{x}^{(t-1)}\|_1 < \text{tol}$.

The function returns `[author_id, credit]`, or `(df, {"converged": bool, "iterations": int})` when `return_meta=True`.

## Journal metrics

### Venue productivity and h-index

Three functions summarize publication volume and cumulative impact per venue (`source_id`), accepting either a `papers` table containing `source_id` or a separate `paper_sources` mapping table:

- `journal_productivity(paper_sources, *, output=None)` counts distinct papers per venue, returning `[source_id, productivity]`.
- `journal_yearly_productivity(papers, *, paper_sources=None, output=None)` counts distinct papers per `(source_id, year)`, returning `[source_id, year, yearly_productivity]`.
- `journal_h_index(papers, *, paper_sources=None, citation_col="citation_count", output=None)` computes the venue's Hirsch $h$-index across all papers published in `source_id`, returning `[source_id, h_index]`.

`scisci.metrics.journal` also exports `compute_rcr_from_fcr` (see [Relative citation ratio and field citation rate](#relative-citation-ratio-and-field-citation-rate)).

### Journal impact factor

`journal_impact_factor(papers, paper_refs, *, paper_sources=None, window=2, include_publication_year=False, citable_doc_types=None, eval_years=None, doc_type_col="doc_type", output=None)` computes the rolling-window Journal Impact Factor for venue $j$ in evaluation year $Y$.

Let $l_{\min} = 0$ when `include_publication_year=True` and $l_{\min} = 1$ by default (`include_publication_year=False`, matching the two-year or five-year lag window $[Y - W, Y - 1]$ for `window = W`). Self-citations ($p \to p$) are excluded. The numerator counts all citations from papers published in year $Y$ to items published in venue $j$ during $[Y - W, Y - l_{\min}]$; the denominator counts distinct items published in venue $j$ during $[Y - W, Y - l_{\min}]$ (restricted to `doc_type in citable_doc_types` when `citable_doc_types` is specified):

$$\text{JIF}_W(j, Y) = \frac{\left|\left\{(u \to v) \in E : y_u = Y \land v \in P(j) \land Y - W \le y_v \le Y - l_{\min}\right\}\right|}{\left|\left\{v \in P_{\text{citable}}(j) : Y - W \le y_v \le Y - l_{\min}\right\}\right|}$$

Venues with zero denominator items in the window receive `impact_factor = null`. Output columns are `[source_id, year, impact_factor, citations, publications]`.

## Chaining calls through files

Functions read and write files directly, so multi-step analyses can pass file paths between calls:

```python
import scisci

scisci.metrics.normalized_citations(
    "data/papers.parquet",
    paper_fields="data/paper_fields.parquet",
    citation_col="n_cites",
    paper_col="work_id",
    year_col="pub_year",
    field_col="subfield_code",
    output="out/normalized.parquet",
)

scisci.metrics.hit_papers(
    "out/normalized.parquet",
    paper_col="work_id",
    year_col="pub_year",
    field_col="subfield_code",
    citation_col="n_cites",
    percentiles=(0.01,),
    output="out/hits.parquet",
)

author_impact = scisci.metrics.group_impact_summary(
    "out/normalized.parquet",
    "data/paper_authors.parquet",
    group_col="researcher_id",
    paper_col="work_id",
    output="out/author_impact.parquet",
)
```
