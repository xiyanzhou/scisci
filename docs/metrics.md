# Science of Science metrics reference

Every function below is exported at the top level of `scisci` and grouped into four namespaces: `scisci.paper`, `scisci.novelty`, `scisci.author`, and `scisci.team`. Table arguments accept CSV, TSV, Parquet, IPC, NDJSON, or DataFrame inputs, with keyword arguments (`paper_col`, `year_col`, `citing_col`, `cited_col`, `author_col`, `field_col`, `source_col`, `citation_col`, `embedding_col`) to match your column names. When input tables use different ID column names, pass a `ColSpec` tuple or dict (such as `paper_col=("work_id", "paper_id")` or `paper_col={"papers": "work_id", "paper_fields": "doc_id"}`). Pass `output="out.parquet"` (or `.csv`, `.tsv`, `.ipc`, `.ndjson`) to save the result table as well as return it; undefined ratios and statistics return `null`.

```python
import scisci

cd5 = scisci.disruption(
    "data/paper_refs.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    cite_window=(0, 5),
    output="out/cd5.parquet",
)
```

| Namespace | Functions |
| :--- | :--- |
| [`scisci.paper`](#sciscipaper) | `disruption`, `citation_impact`, `rcr`, `depth_breadth`, `netnormcite`, `sleeping_beauty`, `wsb_impact`, `ref_age` |
| [`scisci.novelty`](#sciscinovelty) | `novelty`, `interdisciplinarity`, `field_flows`, `ref_distance` |
| [`scisci.author`](#scisciauthor) | `author_impact`, `author_profile`, `career_hits`, `hotstreak`, `career_pivot`, `career_topics` |
| [`scisci.team`](#scisciteam) | `team_freshness`, `team_age`, `chaperone`, `team_geo`, `credit`, `journal_metrics`, `group_impact` |

## `scisci.paper`

### `disruption`

Measures whether later work cites a focal paper on its own (disrupting prior literature) or alongside its references (consolidating prior literature), using either citation links or semantic embeddings.

References: [Funk & Owen-Smith](https://doi.org/10.1287/mnsc.2015.2366), [Wu, Wang & Evans](https://doi.org/10.1038/s41586-019-0941-9), [Bornmann et al.](https://doi.org/10.1162/qss_a_00068), [Park, Leahey & Funk](https://doi.org/10.1038/s41586-022-05543-x).

```python
scisci.disruption(
    paper_refs,
    papers=None,
    *,
    mode="citation",
    paper_embeddings=None,
    focus_paper_ids=None,
    cite_window=None,
    ref_window=None,
    zero_if_uncited=False,
    threshold_l=1,
    nk_threshold=1,
    output=None,
)
```

In `mode="citation"` (default), let $R(p)$ be focal paper $p$'s deduplicated outgoing references (optionally filtered by `ref_window = (l_r, u_r)` on $y_p - y_r$) and $C(p)$ be its distinct incoming citing papers excluding self-citations (optionally filtered by `cite_window = (l_c, u_c)` relative to focal year $y_p$, such as `(0, 5)` for $CD_5$). Let $U(p) = \big(\bigcup_{r \in R(p)} C(r)\big) \setminus \{p\}$ within the same `cite_window`, and let $s_p(u) = |R(u) \cap R(p)|$. With consolidation threshold $l = \text{threshold\_l} \ge 1$ (`1` for $CD$, `5` for $DI_5$) and $l_k = \text{nk\_threshold} \ge 1$:

- `ni` ($n_i$): citing papers that cite only focal paper $p$ and none of its references ($s_p(c) = 0$).
- `nj` ($n_{j,l}$): citing papers that cite both $p$ and at least $l$ of its references ($s_p(c) \ge l$).
- `nk` ($n_k$): papers that cite at least $l_k$ of $p$'s references without citing $p$ ($u \in U(p) \setminus C(p)$ with $s_p(u) \ge l_k$).

$$n_i = |\{c \in C(p) : s_p(c) = 0\}|, \qquad n_{j,l} = |\{c \in C(p) : s_p(c) \ge l\}|, \qquad n_k = |\{u \in U(p) \setminus C(p) : s_p(u) \ge l_k\}|$$

$$DI_l(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad DI_l^{\text{nok}}(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l}}$$

$$D_{\text{disrupt},l}(p) = \frac{n_i}{n_i + n_{j,l} + n_k}, \qquad D_{\text{consolidate},l}(p) = \frac{n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad m_t(p) = DI_l(p) \cdot (n_i + n_{j,l})$$

When $l > 1$, citing papers with $1 \le s_p(c) < l$ are excluded from both $n_i$ and $n_{j,l}$. Papers with $|R(p)| = 0$ return `null` for all ratios. Uncited papers ($|C(p)| = 0$) return `null` by default (`zero_if_uncited=False`), or `0.0` for `disruption`, `d_disrupt`, and `d_consolidate` when `zero_if_uncited=True` and $n_k > 0$. Output columns are `[paper_id, disruption, di_nok, d_disrupt, d_consolidate, m_index, ni, nj, nk]`.

In `mode="semantic"` (requires `paper_embeddings`), vectors are L2-normalized to $\hat{\mathbf{e}}_p = \mathbf{e}_p / \|\mathbf{e}_p\|_2$ with cosine distance $d_{\cos}(\mathbf{u}, \mathbf{v}) = 1 - \operatorname{clamp}\!\left(\frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2\,\|\mathbf{v}\|_2}, -1, 1\right) \in [0, 2]$. Let $\boldsymbol{\mu}_R(p) = \frac{1}{|R_e(p)|}\sum_{r \in R_e(p)} \hat{\mathbf{e}}_r$ and $\boldsymbol{\mu}_C(p) = \frac{1}{|C_e(p)|}\sum_{c \in C_e(p)} \hat{\mathbf{e}}_c$:

$$\text{semantic\_disruption}(p) = d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p)) - d_{\cos}(\boldsymbol{\mu}_C(p), \hat{\mathbf{e}}_p) \in [-2, 2]$$

$$\text{citing\_semantic\_dispersion}(p) = 1 - \frac{\left\|\sum_{c \in C_e(p)} \hat{\mathbf{e}}_c\right\|_2^2 - |C_e(p)|}{|C_e(p)|(|C_e(p)| - 1)}$$

Positive `semantic_disruption` indicates that citing papers shift away from the reference centroid toward the focal paper. Output columns are `[paper_id, ref_centroid_distance, mean_ref_distance, cite_centroid_distance, cite_ref_centroid_distance, semantic_disruption, citing_semantic_dispersion, valid_ref_count, valid_cite_count]`.

### `citation_impact`

Computes cohort-normalized citations, percentiles, ranks, and top-percentile hit indicators in a single table.

References: [Radicchi, Fortunato & Castellano](https://doi.org/10.1073/pnas.0806977105), [Waltman et al.](https://doi.org/10.1016/j.joi.2010.08.001), [Waltman & Schreiber](https://doi.org/10.1002/asi.22775).

```python
scisci.citation_impact(
    papers,
    *,
    paper_fields=None,
    percentiles=(0.01, 0.05, 0.10),
    hit_method="inclusive",
    percentile_method="hazen",
    rank_tie_method="average",
    rank_ascending=True,
    rank_normalized=False,
    multi_field="per_field",
    require_positive=None,
    citation_col="citation_count",
    group_cols=None,
    output=None,
)
```

Within each cohort $G$ of size $N$ (defaulting to `(field_id, year)` when `paper_fields` is passed or `field_id` is in `papers`, `(year,)` otherwise, or `()` for a global cohort), let $n_{<}(p)$, $n_{=}(p)$, and $n_{>}(p)$ be the counts of cohort papers with citations strictly below, equal to, and strictly above $c_p$:

$$c_0(G) = \frac{1}{N} \sum_{u \in G} c_u, \qquad c_f(p, G) = \begin{cases} c_p / c_0(G) & c_0(G) > 0 \\ \text{null} & c_0(G) = 0 \end{cases}$$

$$P_{\text{hazen}}(p, G) = 100 \cdot \frac{n_{<}(p) + 0.5\,n_{=}(p)}{N}, \qquad P_{\text{strict}}(p, G) = 100 \cdot \frac{n_{<}(p)}{N}$$

For each upper-tail cutoff $q \in (0, 1]$ (`hit_1pct`, `hit_5pct`, `hit_10pct` by default):

$$\text{hit}_q^{\text{inclusive}}(p, G) = \mathbb{I}\!\left[c_p > 0 \land n_{>}(p) < q N\right], \qquad h_q^{\text{fractional}}(p, G) = \begin{cases} 1.0 & n_{>}(p) + n_{=}(p) \le q N \\ 0.0 & n_{>}(p) \ge q N \\ \dfrac{q N - n_{>}(p)}{n_{=}(p)} & \text{otherwise} \end{cases}$$

`multi_field` accepts `"per_field"` (one row per `(paper, cohort)`), `"any"` (logical OR or max across fields for hits), or `"mean"` (fractional average across a paper's fields). Output columns include `[paper_id, *group_cols, <citation_col>, c0, normalized_citations, citation_percentile, citation_rank, *hit_cols]` (with `field_count` replacing `field_id` and `c0` omitted when `multi_field != "per_field"`).

### `rcr`

Computes the NIH iCite Relative Citation Ratio (RCR) together with Article Citation Rate (ACR), Field Citation Rate (FCR), and Expected Citation Rate (ECR).

Reference: [Hutchins et al.](https://doi.org/10.1371/journal.pbio.1002541).

```python
scisci.rcr(
    papers,
    paper_refs=None,
    paper_jcr=None,
    *,
    fcr=None,
    acr=None,
    eval_year=None,
    min_age_years=1,
    weighting="unique",
    max_citing_year=None,
    fallback_own_jcr=False,
    include_focal_paper=False,
    benchmark_paper_ids=None,
    benchmark_col=None,
    regression="binned_median_ols",
    num_bins=20,
    calibrate_median=True,
    output=None,
)
```

For paper $p$ published in year $y_p$ with evaluation year $Y_{\text{eval}}$ and 2-hop co-citation neighborhood $N_{\text{co}}(p) = \big(\bigcup_{u \in C(p)} R(u)\big) \setminus \{p\}$:

$$\text{ACR}(p) = \frac{C(p)}{Y_{\text{eval}} - y_p} \quad (Y_{\text{eval}} - y_p \ge \text{min\_age\_years}), \qquad \text{FCR}(p) = \operatorname{mean}_{q \in N_{\text{co}}(p)} \text{JCR}_2(q)$$

Per publication year $y$ over benchmark cohort $B_y$, the function fits $\widehat{\text{ECR}}_0(p) = \alpha_y + \beta_y\,\text{FCR}(p)$ (`regression in {"binned_median_ols", "ols", "quantile_median"}`), optionally scales by $s_y = \operatorname{median}_{q \in B_y}(\text{ACR}(q) / \widehat{\text{ECR}}_0(q))$ when `calibrate_median=True` so benchmark median RCR equals `1.0`, and returns $\text{RCR}(p) = \text{ACR}(p) / (s_y\,\widehat{\text{ECR}}_0(p))$. When `paper_refs` and `paper_jcr` are passed, FCR is computed automatically; precomputed `fcr` (and optionally `acr`) tables can also be passed directly. Output columns are `[paper_id, acr, fcr, ecr, rcr]` (plus `year` when `fcr` is passed without `acr`).

### `depth_breadth`

Decomposes a paper's incoming citation network $C(p)$ ($CP = |C(p)|$) into depth, breadth, and dependence on prior references.

Reference: [Bu, Waltman & Huang](https://doi.org/10.1162/qss_a_00109).

```python
scisci.depth_breadth(paper_refs, papers=None, *, focus_paper_ids=None, cite_window=None, ref_window=None, output=None)
```

On the induced citation subgraph $G_C(p)$ among citing papers, let $r_{\text{citing}}(c) = |R(c) \cap C(p)|$ and $s_p(c) = |R(c) \cap R(p)|$:

$$\text{citation\_depth} = \frac{1}{CP}\sum_{c \in C(p)} r_{\text{citing}}(c), \qquad \text{citation\_breadth} = 1 - \frac{|\{c \in C(p) : r_{\text{citing}}(c) > 0\}|}{CP}$$

$$\text{mean\_shared\_refs} = \frac{1}{CP}\sum_{c \in C(p)} s_p(c), \qquad \text{citation\_dependence} = \frac{|\{c \in C(p) : s_p(c) > 0\}|}{CP}, \qquad \text{citation\_independence} = \frac{|\{c \in C(p) : s_p(c) = 0\}|}{CP}$$

Output columns are `[paper_id, citing_count, tr_citing, citation_depth, pcp_citing_gt0, citation_breadth, citing_components, normalized_citing_components, tr_cited, mean_shared_refs, citation_dependence, citation_independence]`.

### `netnormcite`

Normalizes each annual citation slice directly against papers co-cited in the same year, without journal or field classifications.

Reference: [Ke, Gates & Barabasi](https://doi.org/10.1073/pnas.2309378120).

```python
scisci.netnormcite(paper_refs, papers, *, focus_paper_ids=None, horizon_years=5, output=None)
```

For lags $t \in \{0, 1, \dots, T\}$ ($T = \text{horizon\_years}$), let $N_t(p) = \big(\bigcup_{u \in C(p, y_p + t)} R(u)\big) \setminus \{p\}$ be the co-cited peer set at lag $t$ and $c(q, y)$ be citations received by $q$ in year $y$:

$$\bar{c}_t(p) = \frac{1}{|N_t(p)|} \sum_{q \in N_t(p)} c(q, y_p + t), \qquad C_{\text{norm}}^T(p) = \sum_{t=0}^{T} \begin{cases} c(p, y_p + t) / \bar{c}_t(p) & |N_t(p)| \ge 1 \land \bar{c}_t(p) > 0 \\ 0 & \text{otherwise} \end{cases}$$

Output columns are `[paper_id, year, cnorm]`.

### `sleeping_beauty`

Quantifies delayed recognition from a paper's annual citation trajectory.

Reference: [Ke, Ferrara, Radicchi & Flammini](https://doi.org/10.1073/pnas.1424329112).

```python
scisci.sleeping_beauty(papers, paper_refs, *, null_if_uncited=True, output=None)
```

For paper $p$ published in year $y_0$, let $c_0, c_1, \dots, c_T$ be the zero-filled annual citation counts at lags $t = y_{\text{cite}} - y_0 \ge 0$, with earliest peak lag $t_m = \arg\max_t c_t$. For $t_m > 0$, define $l_t = \frac{c_{t_m} - c_0}{t_m} t + c_0$:

$$B = \sum_{t=0}^{t_m} \frac{l_t - c_t}{\max\{1, c_t\}}, \qquad t_a = \arg\max_{0 \le t \le t_m} \frac{|(c_{t_m} - c_0)t - t_m c_t + t_m c_0|}{\sqrt{(c_{t_m} - c_0)^2 + t_m^2}}$$

When $t_m = 0$, $B = 0.0$ and $t_a = 0$. Uncited papers return `null` when `null_if_uncited=True`. Output columns are `[paper_id, beauty_coefficient, awakening_time, awakening_year]`, where `awakening_year` equals $y_0 + t_a$.

### `wsb_impact`

Fits the Wang-Song-Barabasi mechanistic cumulative citation model to estimate relative fitness, immediacy, longevity, and asymptotic impact.

Reference: [Wang, Song & Barabasi](https://doi.org/10.1126/science.1237825).

```python
scisci.wsb_impact(
    papers,
    paper_refs,
    *,
    m=30.0,
    min_citations=10,
    min_time_points=3,
    time_offset=0.5,
    max_iter=200,
    ftol=1e-10,
    xtol=1e-10,
    max_lambda=20.0,
    min_sigma=1e-3,
    max_sigma=20.0,
    output=None,
)
```

On cumulative citation observations $(t_k, C(t_k))$ with $t = (y_{\text{cite}} - y_{\text{pub}}) + \text{time\_offset}$ and standard normal CDF $\Phi$:

$$c_i(t) = m\left(\exp\!\left(\lambda_i\,\Phi\!\left(\frac{\ln t - \mu_i}{\sigma_i}\right)\right) - 1\right), \qquad c_\infty = m\left(e^{\lambda_i} - 1\right)$$

Papers below `min_citations` or `min_time_points` receive `null` parameters and `converged = false`. Output columns are `[paper_id, wsb_lambda, wsb_mu, wsb_sigma, wsb_cinf, sse, converged]`.

### `ref_age`

Summarizes reference ages $\Delta t(p, r) = y_p - y_r$, the Price index of recent citations, and reference-age hotspots.

Reference: [Mukherjee et al.](https://doi.org/10.1126/sciadv.1601315).

```python
scisci.ref_age(
    paper_refs,
    papers=None,
    *,
    price_window=5,
    drop_negative_ages=True,
    negative_policy=None,
    ddof=1,
    include_all_papers=False,
    include_hotspot=False,
    output=None,
)
```

`negative_policy` controls edges with $\Delta t < 0$: `"drop"` (default when `drop_negative_ages=True`), `"zero"` (clips to `0.0`), or `"keep"`. Over the $m$ valid aged references of paper $p$:

$$\text{cv\_ref\_age}(p) = \frac{\sigma_p}{\mu_p}, \qquad \text{price\_index}(p) = \frac{|\{r : 0 \le \Delta t(p, r) \le \text{price\_window}\}|}{m}$$

Setting `include_hotspot=True` appends `is_hotspot`, marking papers with `(mean_ref_age < cohort_median_mean_age) & (cv_ref_age > cohort_median_cv_age)` within each publication-year cohort. Output columns are `[paper_id, ref_count, mean_ref_age, median_ref_age, std_ref_age, cv_ref_age, iqr_ref_age, p10_ref_age, p90_ref_age, price_index]`, plus `is_hotspot` when requested.

## `scisci.novelty`

### `novelty`

Computes combinatorial or embedding-based novelty via `method in {"uzzi", "commonness", "recombination", "embedding"}`.

References: [Uzzi et al.](https://doi.org/10.1126/science.1240474), [Lee, Walsh & Wang](https://doi.org/10.1016/j.respol.2014.10.007), [Wang, Veugelers & Stephan](https://doi.org/10.1016/j.respol.2017.06.006), [Lin, Evans & Wu](https://doi.org/10.1016/j.joi.2021.101234), [Shibayama, Yin & Matsumoto](https://doi.org/10.1371/journal.pone.0254034).

```python
scisci.novelty(
    paper_refs,
    papers=None,
    paper_items=None,
    *,
    method="uzzi",
    paper_embeddings=None,
    focus_paper_ids=None,
    n_samples=10,
    seed=42,
    ddof=None,
    baseline="endpoint",
    include_self_pairs=False,
    cos_window=3,
    require_known_items=True,
    min_prior_years=1,
    mean_only=False,
    max_refs=None,
    output=None,
)
```

- `method="uzzi"` (Uzzi et al.): within each citing year $y$, let paper $p$ cite venue $j$ with multiplicity $m_{p,j}$, giving observed co-occurrences $O_{ij} = \sum_p m_{p,i} m_{p,j}$ ($i < j$) and $O_{ii} = \sum_p \binom{m_{p,i}}{2}$. Across `n_samples` random shuffles (controlled by `seed`) permuting cited venues within each cited-year stratum, let $\mu_{ij}$ and $\sigma_{ij}$ be the null mean and standard deviation:
  $$Z_{ij} = \frac{O_{ij} - \mu_{ij}}{\sigma_{ij}} \quad (\sigma_{ij} > 0)$$
  Because $Z_{ij}$ subtracts the null expectation $\mu_{ij}$ from $O_{ij}$, negative (lower) values indicate rarer, more atypical pairings, while positive values indicate more conventional pairings. Output columns are `[paper_id, atyp_10pct_z, atyp_median_z, atyp_pairs]`.
- `method="commonness"` (Lee, Walsh & Wang): closed-form PMI commonness per citing year $t$. With `baseline="endpoint"` (total pairs $N_t$, endpoint degree $d_{i,t} = 2 N_{ii,t} + \sum_{j \ne i} N_{ij,t}$):
  $$C_{ij,t} = \frac{2 N_t\,N_{ij,t}}{d_{i,t}\,d_{j,t}} \quad (i < j), \qquad C_{ii,t} = \frac{4 N_t\,N_{ii,t}}{d_{i,t}^2}$$
  With `baseline="paper_marginal"`, $C_{ij,t} = (N_{ij,t} |P_t|) / (N_{i,t} N_{j,t})$. Output columns are `[paper_id, commonness_p10, commonness_median, commonness_min, novelty_p10, novelty_median, valid_pairs]`, where `novelty_*` $= -\ln(C)$.
- `method="recombination"` (Wang, Veugelers & Stephan; Lin, Evans & Wu): identifies item pairs $\{i, j\} \subset S(p)$ in year $t$ that never co-occurred in any year $y < t$ (requiring both items to have appeared previously when `require_known_items=True`), weighted by prior co-citation cosine distance over $[t - \text{cos\_window}, t - 1]$:
  $$\text{wang\_novelty}(p) = \sum_{\substack{\{i, j\} \subset S(p),\, i < j \\ (i, j)\text{ new at }t}} \left(1 - \cos_t(i, j)\right), \qquad \text{new\_combination\_share}(p) = \frac{\text{new\_combination\_count}(p)}{\binom{|S(p)|}{2}}$$
  Papers in the initial `min_prior_years` burn-in window return `null`. Output columns are `[paper_id, wang_novelty, new_combination_share, mean_new_combination_distance, max_new_combination_distance, new_combination_count, total_combination_count]`.
- `method="embedding"` (Shibayama, Yin & Matsumoto; requires `paper_embeddings`): evaluates pairwise cosine distances $d_{ab} = 1 - \hat{\mathbf{e}}_{r_a} \cdot \hat{\mathbf{e}}_{r_b}$ across a paper's embedded references ($|R_e(p)| \ge 2$). Output columns are `[paper_id, mean, max, p90, p95, median, std, valid_ref_count]`.

### `interdisciplinarity`

Evaluates reference-side interdisciplinarity (`direction="references"`) or citing-side citation reach (`direction="citations"`).

References: [Stirling](https://doi.org/10.1098/rsif.2007.0213), [Gates, Ke, Varol & Barabasi](https://doi.org/10.1038/d41586-019-03308-7).

```python
scisci.interdisciplinarity(
    paper_fields,
    paper_refs,
    *,
    method="rao_stirling",
    direction="references",
    fractional_fields=True,
    norm_mode="none",
    metric="cosine",
    log_base=math.e,
    finite_correction=False,
    normalized_shannon=False,
    cross_field_mode="fractional",
    focus_paper_ids=None,
    papers=None,
    temporal=False,
    field_distances=None,
    cite_window=None,
    output=None,
)
```

- `method="rao_stirling"` weights neighbor field proportions $p_i$ by inter-field cognitive distance $D_{ij}$ (computed from the field citation matrix or passed via `field_distances` from `field_flows(..., mode="distance")`):
  $$RS(p) = \frac{1}{2}\mathbf{p}^T D \mathbf{p} = \sum_{i < j} D_{ij}\,p_i\,p_j$$
  Output columns are `[paper_id, rao_stirling]`.
- `method="diversity"` computes unweighted field diversity over field-annotated neighbors $N_F(p)$ with weights $w(q, f) = 1 / |F(q)|$ (`fractional_fields=True`) or `1.0`:
  $$H(p) = -\sum_{p_f > 0} p_f \log_b p_f, \qquad \text{effective\_fields}(p) = \exp(H_{\text{nat}}(p)), \qquad \text{simpson}(p) = 1 - \sum_f p_f^2$$
  When `finite_correction=True`, Simpson uses $1 - \frac{\sum_f n_f(n_f - 1)}{N(N - 1)}$. Relative to $p$'s own fields $F(p)$, `cross_field_share` is $1 - \sum_{f \in F(p)} p_f$ (`"fractional"`) or $|\{q \in N_F(p) : F(q) \cap F(p) = \emptyset\}| / |N_F(p)|$ (`"disjoint"`). Output columns are `[paper_id, neighbor_count, num_fields, shannon, simpson, effective_fields, cross_field_share]`.

### `field_flows`

Constructs field-to-field citation shares, strengths, or pairwise distances from `paper_fields` and `paper_refs`.

References: [Stirling](https://doi.org/10.1098/rsif.2007.0213), [Gates, Ke, Varol & Barabasi](https://doi.org/10.1038/d41586-019-03308-7).

```python
scisci.field_flows(
    paper_fields,
    paper_refs,
    papers=None,
    *,
    mode="share",
    direction="references",
    fractional_fields=True,
    norm_mode=None,
    baseline_year=None,
    temporal=False,
    metric="cosine",
    output=None,
)
```

With directed edges $(u, v)$ following `(citing, cited)` for `"references"` and `(cited, citing)` for `"citations"`, let $M_{ij} = \sum_{(u,v) \in E} w(u, i)\,w(v, j)$:

- `mode="share"`: normalizes $M$ by `norm_mode` (`"row"` default, `"col"`, or `"none"`) and returns `[source_field_id, target_field_id, share]` (or `[year, ...]` when `papers` is passed).
- `mode="strength"` (requires `papers`): divides normalized shares $S_{ij}$ by baseline field publication shares $\pi_k$ ($\text{Strength}_{ij} = S_{ij} / \pi_j$ for `"references"`, $S_{ij} / \pi_i$ for `"citations"`), returning `[source_field_id, target_field_id, strength]` (or `[year, ...]` when `temporal=True`).
- `mode="distance"`: computes upper-triangular pairwise row distances $D_{ij}$ ($i < j$) using `metric in {"cosine", "euclidean", "l1", "l2"}`, returning `[i_field_id, j_field_id, distance]` (or `[year, ...]` when `papers` is passed).

### `ref_distance`

Measures how far a focal paper sits from its cited references in embedding space.

Reference: [Shibayama, Yin & Matsumoto](https://doi.org/10.1371/journal.pone.0254034).

```python
scisci.ref_distance(paper_refs, paper_embeddings, *, focus_paper_ids=None, output=None)
```

With mean reference unit vector $\boldsymbol{\mu}_R(p) = \frac{1}{|R_e(p)|}\sum_{r \in R_e(p)} \hat{\mathbf{e}}_r$:

$$\text{ref\_centroid\_distance}(p) = d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_R(p)), \qquad \text{mean\_ref\_distance}(p) = \frac{1}{|R_e(p)|}\sum_{r \in R_e(p)} (1 - \hat{\mathbf{e}}_p \cdot \hat{\mathbf{e}}_r) = 1 - \hat{\mathbf{e}}_p \cdot \boldsymbol{\mu}_R(p)$$

Output columns are `[paper_id, ref_centroid_distance, mean_ref_distance, valid_ref_count]`.

## `scisci.author`

### `author_impact`

Computes any requested subset of author citation impact indices (`"h"`, `"g"`, `"c"`, `"p"`, `"q"`) in one table.

References: [Hirsch](https://doi.org/10.1073/pnas.0507655102), [Egghe](https://doi.org/10.1007/s11192-006-0144-7), [Sinatra et al.](https://doi.org/10.1126/science.aaf5239).

```python
scisci.author_impact(
    paper_authors,
    papers=None,
    *,
    metrics=("h", "g", "c", "p", "q"),
    baseline=None,
    mu_p=None,
    citation_col="citation_count",
    output=None,
)
```

- `h_index`: largest integer $h$ with at least $h$ papers having $\ge h$ citations.
- `g_index`: largest integer $g$ whose top $g$ papers sum to at least $g^2$ citations ($\sum_{k=1}^g c_{(k)} \ge g^2$).
- `c_index`: maximum single-paper citation count $\max_k c_k$.
- `p_index`: number of cited papers $|\{k : c_k > 0\}|$.
- `q_factor`: multiplicative impact ability parameter over cited papers $P_+(a) = \{p \in P(a) : c_p > 0\}$,
  $$Q_a = \exp\!\left(\frac{1}{|P_+(a)|}\sum_{p \in P_+(a)} \ln c_p - \mu_p\right)$$
  where `baseline="global_mean"` (default) sets $\mu_p$ to the corpus mean of $\ln c$, `"zero"` sets $\mu_p = 0$, and `"fixed"` uses the explicit `mu_p` value.

Output columns are `[author_id]` plus the requested index columns (`h_index`, `g_index`, `c_index`, `p_index`, `q_factor`).

### `author_profile`

Summarizes author publication volume, career span, primary field, or annual productivity trajectories.

Reference: [Way et al.](https://doi.org/10.1073/pnas.1702121114).

```python
scisci.author_profile(
    paper_authors,
    papers=None,
    *,
    paper_fields=None,
    yearly=False,
    fill_missing_years=False,
    inclusive=True,
    fractional_field_counts=False,
    output=None,
)
```

- When `yearly=False`: returns `[author_id, productivity]`, joined with `[start_year, end_year, career_length]` when `papers` is passed (`end_year - start_year + 1` if `inclusive=True`, else `end_year - start_year`) and `[field_id, field_weight]` (primary field, smallest-ID tie-break) when `paper_fields` is passed.
- When `yearly=True` and `fill_missing_years=False`: returns annual counts `[author_id, year, yearly_productivity]`.
- When `yearly=True` and `fill_missing_years=True`: zero-fills inactive interior years and fits the Way et al. continuous two-segment piecewise-linear model:
  $$\hat{y}(t) = \begin{cases} b + m_1(t - t_{\text{break}}) & t \le t_{\text{break}} \\ b + m_2(t - t_{\text{break}}) & t > t_{\text{break}} \end{cases}$$
  Output columns are `[author_id, t_break, b, m1, m2, rss]`.

### `career_hits`

Measures when an author's highest-impact work occurs in their career and how closely hit papers cluster in time.

References: [Sinatra et al.](https://doi.org/10.1126/science.aaf5239), [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8), [Goh & Barabasi](https://doi.org/10.1209/0295-5075/81/48002).

```python
scisci.career_hits(
    paper_authors,
    papers,
    *,
    detail="summary",
    impact_col="citation_count",
    hit_col=None,
    n_norm_mode="sinatra",
    tie_break="first",
    min_papers=1,
    require_positive_max=True,
    ddof=1,
    date_col=None,
    output=None,
)
```

Ordering each author's deduplicated publications chronologically as $p_1, \dots, p_N$ with career span $T = y_N - y_1$:

$$N^*/N = \begin{cases} k^* / N & \text{n\_norm\_mode="sinatra"} \\ (k^* - 1) / (N - 1) & \text{n\_norm\_mode="zero\_one"} \end{cases}, \qquad t^*/T = \frac{y^* - y_1}{T}$$

When `hit_col` is supplied, inter-hit sequence gaps $\tau_r = h_{r+1} - h_r$ yield Goh-Barabasi burstiness ($m \ge 3$ hits):

$$B = \frac{\sigma_\tau - \mu_\tau}{\sigma_\tau + \mu_\tau} \in [-1, 1]$$

- `detail="summary"` returns `[author_id, n_star, n_total, n_star_norm, t_star, career_length, t_star_norm, max_impact, top2_index_gap, top2_index_gap_norm, top2_year_gap, top2_year_gap_norm]`, plus `[hit_count, mean_inter_hit_index_gap, std_inter_hit_index_gap, mean_inter_hit_year_gap, burstiness]` when `hit_col` is given.
- `detail="events"` (requires `hit_col`) emits one row per hit paper with `[author_id, paper_id, year, career_index, n_total, n_norm, t_norm, prev_hit_index_gap, prev_hit_year_gap]`.

### `hotstreak`

Detects elevated-impact hot streaks along each author's chronological citation sequence.

Reference: [Liu et al.](https://doi.org/10.1038/s41586-018-0315-8).

```python
scisci.hotstreak(
    paper_authors,
    papers=None,
    *,
    max_k=1,
    l1_lambda=1.0,
    log_offset=1.0,
    hot_only=False,
    penalty_mode="full",
    allow_start_at_zero=True,
    min_window=5,
    window_fraction=0.1,
    grid_points=33,
    citation_col="citation_count",
    output=None,
)
```

Citations are transformed as $x_t = \log_{10}(c_t + \text{log\_offset})$ and smoothed with a centered moving average of width $W = \max(\text{min\_window}, \lfloor \text{window\_fraction} \cdot N \rfloor)$. Over $k \in \{0, \dots, \text{max\_k}\}$ disjoint streak intervals $S_1, \dots, S_k$ ($|S_j| \ge 2$) sharing background baseline $S_0$:

$$J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$$

where $p(k) = 1 + 3k$ (`penalty_mode="full"`) or $1$ for $k = 0$ and $3k$ for $k \ge 1$ (`penalty_mode="streak_only"`). Setting `hot_only=True` keeps only elevated streaks ($\gamma_j > \gamma_0$). Returns a `HotStreakResult` holding two tables, `(authors, streaks)`:

- `authors`: `[author_id, streak_count, baseline, error, objective, window_size]`
- `streaks`: `[author_id, streak_index, gamma, start, end, smoothed_start, smoothed_end]`

### `career_pivot`

Measures how far each publication departs from an author's prior research history using discrete items (fields, venues, or cited papers) or semantic embeddings.

Reference: [Hill et al.](https://doi.org/10.1038/s41586-025-09048-1).

```python
scisci.career_pivot(
    paper_authors,
    papers,
    paper_items=None,
    *,
    method="discrete",
    paper_embeddings=None,
    metric="cosine",
    previous_k=None,
    year_window=None,
    strict_prior_year=None,
    use_idf=False,
    idf_smooth=True,
    item_weights=None,
    output=None,
)
```

For author $a$'s chronologically ordered paper $p_i$ and prior history window $H_i$ (controlled by `previous_k`, `year_window`, and `strict_prior_year`):

- `method="discrete"` (requires `paper_items`): with item vector $\mathbf{v}_{p_i}$ (optionally IDF-weighted when `use_idf=True` or weighted by `item_weights`) and history sum $\mathbf{R}_{a,i} = \sum_{q \in H_i} \mathbf{v}_q$:
  $$\Phi_{\cos}(a, p_i) = 1 - \frac{\mathbf{v}_{p_i} \cdot \mathbf{R}_{a,i}}{\|\mathbf{v}_{p_i}\|_2\,\|\mathbf{R}_{a,i}\|_2}, \qquad \Phi_{\text{jaccard}}(a, p_i) = 1 - \frac{|S(p_i) \cap S(H_i)|}{|S(p_i) \cup S(H_i)|}$$
  Output columns are `[author_id, paper_id, year, pivot_score, similarity, cosine_similarity]`.
- `method="semantic"` (requires `paper_embeddings`): with running embedding sum $\mathbf{S}_i = \sum_{q \in H_i} \hat{\mathbf{e}}_q$, reports `pivot_distance` $= d_{\cos}(\hat{\mathbf{e}}_{p_i}, \mathbf{S}_i) \in [0, 2]$ in `[author_id, paper_id, year, pivot_distance, cosine_similarity, prior_valid_count]`.

### `career_topics`

Extracts each author's endogenous research topics from bibliographic coupling and measures topic switching against a null model.

Reference: [Zeng et al.](https://doi.org/10.1038/s41467-019-11401-8).

```python
scisci.career_topics(
    paper_authors,
    paper_refs,
    papers=None,
    *,
    focus_author_ids=None,
    min_shared_refs=1,
    drop_unreferenced_papers=True,
    resolution=1.0,
    seed=None,
    null_shuffles=0,
    output=None,
)
```

Links pairs of an author's papers sharing at least `min_shared_refs` references, detects Louvain communities on the largest connected component (LCC) at `resolution`, and compares adjacent-paper topic-switching probability $P_{\text{switch}}$ against the analytical permutation null (or `null_shuffles` shuffles when `null_shuffles > 0`). Returns a `CareerTopicsResult` holding two tables, `(papers, authors)`:

- `papers`: `[author_id, paper_id, year, topic_community, degree]`
- `authors`: `[author_id, lcc_size, num_topics, modularity, switch_count, switch_probability, null_switch_mean, null_switch_std, switch_z_score, relative_switching]`

## `scisci.team`

### `team_freshness`

Quantifies prior collaboration history and newcomer composition among a paper's $n = |A(p)|$ deduplicated co-authors.

Reference: [Zeng et al.](https://doi.org/10.1038/s41562-021-01084-x).

```python
scisci.team_freshness(
    paper_authors,
    papers,
    *,
    focus_paper_ids=None,
    strict_prior_year=True,
    max_team_size=None,
    output=None,
)
```

Let $w_{\text{prior}}(u, v)$ count earlier co-authored papers between $u$ and $v$ ($y_q < y_p$ when `strict_prior_year=True`):

$$\text{newcomer\_share}(p) = \frac{|\{u \in A(p) : \forall v \in A(p) \setminus \{u\},\; w_{\text{prior}}(u, v) = 0\}|}{n}$$

$$\text{freshness}(p) = \frac{|\{\{u, v\} \subset A(p) : w_{\text{prior}}(u, v) = 0\}|}{\binom{n}{2}}, \qquad \text{prior\_familiarity}(p) = \frac{1}{\binom{n}{2}} \sum_{\{u, v\} \subset A(p)} w_{\text{prior}}(u, v)$$

`repeat_pair_share` $= 1 - \text{freshness}(p)$ and `career_newcomer_fraction` $= \frac{1}{n}|\{u \in A(p) : y_{\text{first}}(u) = y_p\}|$. Output columns are `[paper_id, freshness, prior_familiarity, repeat_pair_share, newcomer_share, career_newcomer_fraction, repeat_pair_count, total_pairs, team_size]`.

### `team_age`

Summarizes academic career age $\text{age}(a, p) = y_p - y_{\text{first}}(a) \ge 0$ across a paper's co-authors.

References: [Zeng et al.](https://doi.org/10.1038/s41562-021-01084-x), [Wu, Wang & Evans](https://doi.org/10.1038/s41586-019-0941-9).

```python
scisci.team_age(paper_authors, papers, *, rookie_max_age=5, ddof=1, position_col="author_position", output=None)
```

Output columns are `[paper_id, team_size, mean_career_age, min_career_age, max_career_age, std_career_age, career_age_span, rookie_fraction, first_author_age, last_author_age]`, where `rookie_fraction` is the share of co-authors with $\text{age} \le \text{rookie\_max\_age}$.

### `chaperone`

Measures how scientists enter senior authorship within publication venues, at the author-paper, paper, or venue level.

Reference: [Sekara et al.](https://doi.org/10.1073/pnas.1800471115).

```python
scisci.chaperone(
    paper_authors,
    papers,
    *,
    paper_sources=None,
    level="author",
    senior_position="last",
    include_solo=True,
    strict_prior_year=True,
    n_shuffles=100,
    seed=42,
    eval_start_year=None,
    output=None,
)
```

For author $a$ in venue $v$ at year $y_p$, let $y_{\text{any}}(a, v)$ be earliest appearance in $v$ in any role and $y_{\text{sen}}(a, v)$ be earliest appearance as senior author: `"established"` ($y_{\text{sen}} < y_p$), `"chaperoned"` ($y_{\text{any}} < y_p$ without prior senior authorship), or `"new"` ($y_{\text{any}} = y_p$).

- `level="author"` returns `[paper_id, author_id, source_id, year, is_senior, status, is_venue_veteran, is_team_chaperoned, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`.
- `level="paper"` returns `[paper_id, source_id, year, pi_status, has_venue_veteran, has_chaperone, venue_veteran_fraction, team_chaperoned_newcomer_count]`.
- `level="venue"` computes the venue chaperone ratio $c(v) = N_{\text{chaperoned}}(v) / N_{\text{new}}(v)$ normalized by the random-position null mean $c_{\text{rand}}(v)$ across `n_shuffles` permutations ($C(v) = c(v) / c_{\text{rand}}(v)$), returning `[source_id, n_new, n_chaperoned, n_established, observed_ratio, null_mean_ratio, null_std_ratio, chaperone_index, chaperoned_share, valid_shuffles]`.

### `team_geo`

Computes geographic team dispersion and remote collaboration (`mode="dispersion"`) or institutional and international scope (`mode="scope"`).

Reference: [Lin, Frey & Wu](https://doi.org/10.1038/s41586-023-06767-1).

```python
scisci.team_geo(
    paper_table,
    affiliations=None,
    *,
    mode="dispersion",
    remote_threshold_km=10.0,
    remote_mode="max",
    earth_radius_km=6371.0088,
    output=None,
)
```

- `mode="dispersion"` computes pairwise great-circle Haversine distances across valid `(latitude, longitude)` points per paper:
  $$a = \sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right), \qquad d = 2 R \arcsin\!\left(\min(1, \sqrt{a})\right)$$
  `is_remote` compares `max_distance_km` (`remote_mode="max"`) or `mean_distance_km` (`remote_mode="mean"`) against `remote_threshold_km`. Output columns are `[paper_id, mean_distance_km, max_distance_km, min_distance_km, median_distance_km, is_remote, unique_locations, valid_points]`.
- `mode="scope"` counts distinct institutions and countries per paper, returning `[paper_id, num_institutions, num_countries, is_cross_institution, is_international]`.

### `credit`

Allocates co-author credit on focal papers (`method="share"`) or across the full author-citation network (`method="diffusion"`).

References: [Shen & Barabasi](https://doi.org/10.1073/pnas.1401992111), [Radicchi et al.](https://doi.org/10.1103/PhysRevE.80.056103).

```python
scisci.credit(
    paper_refs,
    paper_authors,
    focus_paper_ids=None,
    *,
    method="share",
    temporal=False,
    papers=None,
    normed=True,
    alpha=0.9,
    max_iter=100,
    tol=1e-10,
    exclude_self_citations=False,
    return_meta=False,
    output=None,
)
```

- `method="share"` (Shen & Barabasi; requires `focus_paper_ids`): for focal paper $p^*$ with co-citation counts $s_q = |\{u \in C(p^*) : q \in R(u)\}|$ ($s_{p^*} = |C(p^*)|$), co-author $a_i \in A(p^*)$ receives:
  $$c_i = \sum_{q : a_i \in A(q)} \frac{s_q}{|A(q)|}$$
  normalized across $A(p^*)$ when `normed=True`. Output columns are `[paper_id, author_id, credit_share]`, or `[paper_id, author_id, year, credit_share]` when `temporal=True` (requires `papers`).
- `method="diffusion"` (Radicchi et al.): computes Personalized PageRank on the weighted author citation graph $W = B C B^T$ ($B_{a,p} = \mathbb{I}[a \in A(p)] / k_p$) with damping `alpha` and fractional-productivity personalization $p_a \propto \sum_{p \in P(a)} 1 / k_p$ until $\|\mathbf{x}^{(t)} - \mathbf{x}^{(t-1)}\|_1 < \text{tol}$. Returns `[author_id, credit]`, or `(df, {"converged": bool, "iterations": int})` when `return_meta=True`.

### `journal_metrics`

Computes venue productivity, venue $h$-index, annual output, and rolling-window Journal Impact Factor (JIF).

References: [Garfield](https://doi.org/10.1126/science.178.4060.471), [Hirsch](https://doi.org/10.1073/pnas.0507655102).

```python
scisci.journal_metrics(
    papers,
    paper_refs=None,
    *,
    paper_sources=None,
    yearly=False,
    window=2,
    include_publication_year=False,
    citable_doc_types=None,
    eval_years=None,
    output=None,
)
```

For venue $j$ in evaluation year $Y$ with lag window $[Y - W, Y - l_{\min}]$ ($l_{\min} = 1$ by default, or `0` when `include_publication_year=True`) and self-citations excluded:

$$\text{JIF}_W(j, Y) = \frac{\left|\left\{(u \to v) \in E : y_u = Y \land v \in P(j) \land Y - W \le y_v \le Y - l_{\min}\right\}\right|}{\left|\left\{v \in P_{\text{citable}}(j) : Y - W \le y_v \le Y - l_{\min}\right\}\right|}$$

- `yearly=False, paper_refs=None`: `[source_id, productivity]` (plus `h_index` if citation counts are present).
- `yearly=False, paper_refs` provided: `[source_id, year, impact_factor, citations, publications, productivity]` (plus `h_index` if available).
- `yearly=True`: `[source_id, year, yearly_productivity]` (joined with `impact_factor`, `citations`, `publications` when `paper_refs` is provided).

### `group_impact`

Aggregates paper-level normalized impact metrics (`normalized_citations`, `citation_percentile`, `hit_*`) to authors, institutions, venues, or custom groups.

Reference: [Waltman et al.](https://doi.org/10.1016/j.joi.2010.08.001).

```python
scisci.group_impact(
    papers_with_metrics,
    entity_table,
    *,
    group_col="author_id",
    paper_col="paper_id",
    fractional_credit=False,
    normalized_col="normalized_citations",
    percentile_col="citation_percentile",
    hit_cols=None,
    output=None,
)
```

Multi-field rows in `papers_with_metrics` are averaged per paper first so each paper has unit weight. When `fractional_credit=True`, entity $g$ on a paper with $k_p$ distinct entities receives weight $1 / k_p$. Output columns include `[<group_col>, pub_count, mncs, mean_percentile, hit_count_<suffix>, pp_top_<suffix>, ...]` for whichever impact columns are present.

## Chaining calls through files

Functions read and write files directly, so multi-step analyses can pass file paths between calls:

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
