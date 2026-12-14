# Scientometric Metrics Reference

This document specifies the exact mathematical definitions, execution layers (Rust `scisci-core` vs. streaming Polars `LazyFrame`), edge-case policies, and legacy `pyscisci` bug fixes for every metric implemented in `scisci`.

All metrics follow canonical table and column names (`papers`, `paper_refs`, `paper_authors`, `authors`, `affiliations`, `sources`, `fields`, `paper_fields`, `paper_sources`, `paper_embeddings`). Inside `scisci-core`, undefined floating-point metrics are represented as `f64::NAN` (or `Option::None`) and converted cleanly to native Arrow/Polars `null` across `scisci._core`.

---

## 1. Hit Series, Field-Normalized Impact & Career Hit Dynamics

**Execution layer**: 100% Polars (`LazyFrame` streaming) — `python/scisci/metrics/hit.py` (plus `Dataset.normalized_citations` / `Dataset.hit_papers`).

### 1.1 Field-Normalized Citations ($c_f = c / c_0$)
- **Citations**: Radicchi, Fortunato & Castellano (2008 *PNAS* 105:17268); Lin et al. (2023 *Scientific Data* SciSciNet).
- **API**: `scisci.metrics.hit.normalized_citations`
- **Formula**: For each `(field_id, year)` cohort $G_{f,y}$ of size $N$:
  $$c_0(f, y) = \frac{1}{N} \sum_{u \in G_{f,y}} c_u, \qquad c_f(p, f) = \begin{cases} c_p / c_0(f, y) & c_0(f, y) > 0 \\ \text{null} & c_0(f, y) = 0 \end{cases}$$
- **Options & Edge Cases**: Supports any citation horizon column (`cited_by_count`, `c3`, `c5`, `c10`) and multi-field handling `multi_field in {"per_field", "mean"}`. Zero-mean cohorts yield `null` rather than `inf`/`NaN`.

### 1.2 Citation Percentiles & Ranks
- **Citations**: Bornmann, Leydesdorff & Mutz (2013); Waltman & Schreiber (2013).
- **APIs**: `scisci.metrics.hit.citation_percentile`, `scisci.metrics.hit.citation_rank`
- **Formula**: Within cohort $G_{f,y}$ of size $N$, let $n_{<}(p) = |\{u \in G_{f,y} : c_u < c_p\}|$ and $n_{=}(p) = |\{u \in G_{f,y} : c_u = c_p\}|$:
  - `method="hazen"` (default mid-rank): $P(p, f) = 100 \cdot \frac{n_{<}(p) + 0.5\, n_{=}(p)}{N} \in (0, 100)$ — guarantees exact cohort mean $= 50.0$ under arbitrary integer citation ties.
  - `method="strict"`: $P(p, f) = 100 \cdot \frac{n_{<}(p)}{N} \in [0, 100)$.
  - `citation_rank`: Group-wise rank normalized to `[0, 1]` via `rank / (N - 1)` with `0.0` when $N = 1$ (fixing legacy `pyscisci` `0/0 = NaN` and nondeterministic ordinal tie-breaking by defaulting to `tie_method="average"`).

### 1.3 Hit Papers ($PP_{\text{top }p\%}$)
- **Citations**: Uzzi et al. (2013 *Science*); Waltman & Schreiber (2013 *JASIST* 64:829); Wu et al. (2019 *Nature*); SciSciNet.
- **API**: `scisci.metrics.hit.hit_papers`
- **Formula**: For each threshold $q \in (0, 1)$ (default `(0.01, 0.05, 0.10)` producing `hit_1pct`, `hit_5pct`, `hit_10pct`), let $n_{>}(p) = |\{u \in G_{f,y} : c_u > c_p\}|$ and $n_{=}(p) = |\{u \in G_{f,y} : c_u = c_p\}|$:
  - **`method="inclusive"`** (SciSciNet / Uzzi 2013 / Wu 2019 binary indicator):
    $$\text{hit}_q(p, f) = \mathbb{I}\!\left[c_p > 0 \land n_{>}(p) < q N\right] \in \{0, 1\}$$
    Deterministic on ties; `require_positive=True` prevents zero-cited papers from being classified as hits even when $>90\%$ of a cohort is uncited.
  - **`method="fractional"`** (Waltman & Schreiber 2013 exact $PP_{\text{top }p}$):
    $$h_q^{\text{frac}}(p, f) = \begin{cases} 1.0 & n_{>}(p) + n_{=}(p) \le q N \\ 0.0 & n_{>}(p) \ge q N \\ \dfrac{q N - n_{>}(p)}{n_{=}(p)} & \text{otherwise} \end{cases}$$
    Guarantees the exact cohort mean $\frac{1}{N}\sum_{p \in G_{f,y}} h_q^{\text{frac}}(p, f) \equiv q$ under arbitrary integer ties.
- **Multi-field modes**: `"per_field"` (one row per `(paper_id, field_id)`), `"any"` (paper-level logical OR / max), or `"mean"` (CWTS fractional field average across $F(p)$).

### 1.4 Group Impact Summary (`MNCS` & Hit Rates)
- **Citations**: Waltman et al. (2011 *JOI* 5:37).
- **API**: `scisci.metrics.hit.group_impact_summary`
- **Outputs**: Aggregates paper-level `normalized_citations`, `citation_percentile`, and `hit_*` columns over any entity table (`author_id`, `affiliation_id`, `source_id`), with optional `fractional_credit=True` ($w_{g,p} = 1 / k_p$), emitting `pub_count`, `mncs`, `mean_percentile`, `hit_count_*`, and `pp_top_*`.

### 1.5 Career Hit Timing & Inter-Hit Spacing (Random Impact Rule)
- **Citations**: Sinatra, Wang, Deville, Song & Barabási (2016 *Science* 354:aaf5239); Liu et al. (2018 *Nature* 559:396); Goh & Barabási (2008 *EPL*).
- **APIs**: `scisci.metrics.hit.career_hit_timing`, `scisci.metrics.hit.career_hit_events`
- **Formula**: Sort each author's deduplicated publications chronologically by `(year, [publication_date,] paper_id)` as $p_1, \dots, p_N$ ($1$-indexed), with career span $T = y_N - y_1$:
  - Highest-impact paper $p^*$ ($c^* = \max_k c_k$, configurable `tie_break in {"first", "last", "mean"}`, `require_positive_max=True`):
    $$N^*/N = \frac{k^*}{N} \in (0, 1] \;\; (\text{or } \frac{k^* - 1}{N - 1}\text{ in }\texttt{"zero\_one"}\text{ mode}), \qquad t^*/T = \frac{y^* - y_1}{T} \in [0, 1]$$
  - Top-2 hit spacing ($N \ge 2$): `top2_index_gap` $= |k^* - k^{**}|$, `top2_index_gap_norm` $= |k^* - k^{**}| / N$, `top2_year_gap` $= |y^* - y^{**}|$, `top2_year_gap_norm` $= |y^* - y^{**}| / T$.
  - All-hit inter-hit gaps $\tau_r = h_{r+1} - h_r$ over ordered hit indices $h_1 < \dots < h_m$: `hit_count`, `mean_inter_hit_index_gap`, `std_inter_hit_index_gap`, `mean_inter_hit_year_gap`, and Goh-Barabási burstiness $B = (\sigma_\tau - \mu_\tau) / (\sigma_\tau + \mu_\tau)$ for $m \ge 3$.
- **Edge Cases**: $N = 1 \Rightarrow$ `n_star_norm = 1.0`, `t_star_norm = null`, `top2_* = null`; $T = 0 \Rightarrow$ year-normalized fields `null`.

---

## 2. Extended Disruption Index & Multi-Dimensional Citation Impact

**Execution layer**: Rust `scisci-core` (`metrics::disruption`) + `scisci._core`.

### 2.1 Disruption Family ($CD$, $CD_t$, $DI_l$, $DI_{\text{nok}}$, Decomposed $D$, $m$-index)
- **Citations**: Funk & Owen-Smith (2017 *Management Science* 63:791); Wu, Wang & Evans (2019 *Nature* 566:378); Wu & Yan (2019); Bornmann, Devarakonda, Tekles & Chacko (2020 *Scientometrics* 122:1825, *JASIST* 71:1214); Bornmann & Tekles (2021); Park, Leahey & Funk (2023 *Nature* 613:138).
- **APIs**: `disruption_index`, `disruption_nok`
- **Formula**: For focal paper $p$ (year $y_p$), let $R(p)$ be its deduplicated references (optional `ref_window` $[l_r, u_r]$: $l_r \le y_p - y_r \le u_r$), $C(p)$ distinct citing papers excluding self-loop $p$ (optional `cite_window` $[l_c, u_c]$ applied relative to **focal year $y_p$**: $l_c \le y_c - y_p \le u_c$, e.g. Park 2023 $CD_5$ uses `(0, 5)`), and $U(p) = \big(\bigcup_{r \in R(p)} C(r)\big) \setminus \{p\}$ (under the same `cite_window`). For each $c \in C(p)$, define shared-reference count $s_p(c) = |R(c) \cap R(p)|$. With consolidation threshold $l \ge 1$ (`threshold_l = 1` for classic $CD$; `threshold_l = 5` for Bornmann $DI_5$):
  $$n_i = |\{c \in C(p) : s_p(c) = 0\}|, \qquad n_{j,l} = |\{c \in C(p) : s_p(c) \ge l\}|, \qquad n_k = |\{u \in U(p) \setminus C(p) : s_p(u) \ge l_k\}|$$
  $$DI_l(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad DI_l^{\text{nok}}(p) = \frac{n_i - n_{j,l}}{n_i + n_{j,l}}$$
  $$D_{\text{disrupt},l} = \frac{n_i}{n_i + n_{j,l} + n_k}, \qquad D_{\text{consolidate},l} = \frac{n_{j,l}}{n_i + n_{j,l} + n_k}, \qquad m_t(p) = DI_l(p) \cdot (n_i + n_{j,l})$$
- **Subtlety & Edge Cases**:
  - When $l > 1$, citing papers with $1 \le s_p(c) < l$ are excluded from **both** $n_i$ and $n_{j,l}$ (never merged into $n_i$).
  - $|R(p)| = 0 \Rightarrow$ all disruption ratios `null`. $|C(p)| = 0 \Rightarrow$ `null` under default `zero_if_uncited=false` (Wu 2019 / SciSciNet), or `0.0` for $DI_l, D_{\text{disrupt}}, D_{\text{consolidate}}$ when `zero_if_uncited=true` and $n_k > 0$ (strict Funk 2017); `di_nok` and `m_index` remain `null`.
  - `m_index` is the Funk & Owen-Smith / Park et al. impact-weighted disruption ($CD_t \cdot C_t$), distinct from Hirsch's author $m$-quotient ($h / \text{career\_years}$).

### 2.2 Multi-Dimensional Citation Impact (Depth, Breadth & Dependence)
- **Citation**: Bu, Waltman & Huang (2021 *Quantitative Science Studies* 2(1):155–183).
- **API**: `multidimensional_impact`
- **Formula**: Let $CP = |C(p)|$ and $G_C(p)$ be the loop-free induced citation subgraph on $C(p)$:
  - **Axis A (Depth vs. Breadth)**: With $r_{\text{citing}}(c) = |R(c) \cap C(p)|$:
    - `tr_citing` $= \sum_{c \in C(p)} r_{\text{citing}}(c)$, **`citation_depth`** ($MR_{\text{citing}}$) $= TR_{\text{citing}} / CP$
    - `pcp_citing_gt0` $= |\{c \in C(p) : r_{\text{citing}}(c) > 0\}| / CP$, **`citation_breadth`** ($PCP_{\text{citing}=0}$) $= 1 - \text{pcp\_citing\_gt0}$
    - **`citing_components`**: weakly connected component count of $G_C(p)$ (iterative BFS), `normalized_citing_components` $= \text{citing\_components} / CP \in (0, 1]$.
  - **Axis B (Dependence vs. Independence)**: With $s_p(c) = |R(c) \cap R(p)|$:
    - `tr_cited` $= \sum_{c \in C(p)} s_p(c)$, **`mean_shared_refs`** ($MR_{\text{cited}}$) $= TR_{\text{cited}} / CP$
    - **`citation_dependence`** ($PCP_{\text{cited}>0}$) $= n_j / CP$, **`citation_independence`** ($PCP_{\text{cited}=0}$) $= n_i / CP = (1 + DI_{\text{nok}}) / 2$.
- **Edge Cases**: $CP = 0 \Rightarrow$ all ratios `null`, `citing_components = 0`; $CP = 1 \Rightarrow$ `citation_depth = 0.0`, `citation_breadth = 1.0`, `citing_components = 1`; $|R(p)| = 0 \Rightarrow$ Axis B ratios `null`.

---

## 3. Team Freshness, Career Age & Geographic Dispersion

### 3.1 Team Freshness & Prior Familiarity
- **Citation**: Zeng, Fan, Di, Wang & Havlin (2021 *Nature Human Behaviour* 5:1429–1435).
- **Execution layer**: Rust `scisci-core` (`metrics::team::team_freshness`).
- **Formula**: For paper $p$ (year $y_p$, deduplicated author set $A(p)$, $n = |A(p)|$), let $w_{\text{prior}}(u, v) = |\{q : y_q < y_p \land \{u, v\} \subseteq A(q)\}|$ (`strict_prior_year = true` default; `false` orders same-year papers by `(year, paper_id)`):
  - **Node freshness** (`newcomer_share`, Zeng 2021 primary predictor):
    $$F_{\text{node}}(p) = \frac{|\{u \in A(p) : \forall v \in A(p) \setminus \{u\},\; w_{\text{prior}}(u, v) = 0\}|}{n} \in [0, 1]$$
  - **Edge freshness** (`freshness`):
    $$F_{\text{edge}}(p) = \frac{|\{\{u, v\} \subset A(p) : w_{\text{prior}}(u, v) = 0\}|}{\binom{n}{2}} \in [0, 1]$$
  - **Repeat-pair share**: `repeat_pair_share` $= 1 - F_{\text{edge}}(p)$.
  - **Prior familiarity**: `prior_familiarity` $= \frac{1}{\binom{n}{2}} \sum_{\{u, v\} \subset A(p)} w_{\text{prior}}(u, v)$.
  - **Career newcomer fraction**: $\frac{1}{n}|\{u \in A(p) : y_{\text{first}}(u) = y_p\}|$ (defined even for solo papers $n = 1$).
- **Edge Cases**: Solo papers ($n = 1$) return `null` for pairwise/node freshness and `0.0` or `1.0` for `career_newcomer_fraction`. Optional `max_team_size` guards against mega-consortia.

### 3.2 Team Academic Age Diversity & Institutional Scope
- **Citations**: Zeng et al. (2021 *NHB*); Wu et al. (2019 *Nature*).
- **Execution layer**: Polars (`LazyFrame` streaming) — `python/scisci/metrics/team.py`.
- **APIs**: `team_career_age`, `collaboration_scope`
- **Formula**: With author debut year $y_{\text{first}}(a) = \min_{q \in P(a)} y_q$ and academic age $\text{age}(a, p) = y_p - y_{\text{first}}(a)$:
  - `team_career_age` emits `team_size`, `mean_career_age`, `min_career_age`, `max_career_age`, `std_career_age` (`ddof=1` default, `null` for $n < 2$), `career_age_span`, `rookie_fraction` ($\text{age} \le \text{rookie\_max\_age}$, default `5`), `first_author_age`, `last_author_age`.
  - `collaboration_scope` emits `num_institutions`, `num_countries`, `is_cross_institution` (`num_institutions > 1`), `is_international` (`num_countries > 1`).

### 3.3 Remote Collaboration & Geographic Team Dispersion
- **Citation**: Lin, Frey & Wu (2023 *Nature* 623:987–991).
- **Execution layer**: Rust `scisci-core` (`metrics::geo::geo_dispersion`, `haversine_km`).
- **Formula**: Exact Haversine great-circle distance in kilometers ($R = 6371.0088\text{ km}$, IUGG/WGS-84 mean radius):
  $$a = \sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right), \qquad d = 2 R \arcsin\!\left(\min(1, \sqrt{a})\right)$$
  Over $m$ valid geo-located coordinates per paper, emits `mean_distance_km`, `max_distance_km`, `min_distance_km`, exact linear-interpolation `median_distance_km`, `is_remote` (`max_distance_km > remote_threshold_km`, default `10.0` km; configurable `RemoteMode::{Max, Mean}`), `unique_locations`, and `valid_points`.
- **Edge Cases**: Invalid coordinates (`|lat| > 90`, `|lon| > 180`, non-finite) are filtered out. $m < 2 \Rightarrow$ distances `null`, `is_remote = null`. Co-located teams ($m \ge 2$, identical coordinates) yield `0.0` km and `is_remote = false`.

---

## 4. Reference Age Hotspot & Price Index

- **Citations**: Mukherjee, Romero, Jones & Uzzi (2017 *Science Advances* 3:e1601315); de Solla Price (1970); Wu et al. (2019 *Nature*).
- **Execution layer**: Polars (`LazyFrame` streaming) — `python/scisci/metrics/reference_age.py::reference_age_stats`.
- **Formula**: Over deduplicated, loop-free reference edges $(p \to r)$ with age $\Delta t = y_p - y_r$ (`negative_policy in {"drop", "zero", "keep"}`, default `"drop"`):
  - `ref_count` ($m$), `mean_ref_age` ($\mu_p$), `median_ref_age`, `std_ref_age` ($\sigma_p$, `ddof=1`), **`cv_ref_age`** $= \sigma_p / \mu_p$ (Mukherjee 2017 Hotspot dispersion; `null` if $m < 2$ or $\mu_p \le 0$), `p10_ref_age`, `p90_ref_age`, `iqr_ref_age` ($Q_{75} - Q_{25}$).
  - **`price_index`**: $\frac{1}{m}|\{r : 0 \le \Delta t(p, r) \le k\}| \in [0, 1]$ (default `price_window = 5`).
  - Optional `is_hotspot`: `(mean_ref_age < cohort_median_mean_age) & (cv_ref_age > cohort_median_cv_age)`.

---

## 5. Novelty & Conventionality Family (Uzzi, Lee, Wang & Lin)

**Execution layer**: Rust `scisci-core` (`metrics::novelty`) + `scisci._core`.

### 5.1 Stratified Null-Ensemble Novelty & Conventionality
- **Citation**: Uzzi, Mukherjee, Stringer & Jones (2013 *Science* 342:468).
- **API**: `novelty_conventionality`
- **Formula**: Independently per `citing_year` $y$, let paper $p$ cite journal $j$ with multiplicity $m_{p,j}$. Observed co-occurrence counts:
  $$O_{ij} = \sum_p m_{p,i} m_{p,j} \;\; (i < j), \qquad O_{ii} = \sum_p \binom{m_{p,i}}{2} = \frac{1}{2}\sum_p m_{p,i}(m_{p,i} - 1)$$
  Across $S$ stratified null shuffles (`n_samples=10`, seeded SplitMix64 + Xoshiro256++ permuting `cited_journal` within each `cited_year` stratum), accumulate online Welford mean $\mu_{ij}$ and std $\sigma_{ij}$ (`ddof=0|1`) solely for observed pairs, computing $Z_{ij} = (O_{ij} - \mu_{ij}) / \sigma_{ij}$. For each paper $p$, over its reference pairs with finite $Z_{ij}$ ($\sigma_{ij} > 0$):
  - `atyp_10pct_z`: 10th percentile (lower / negative = more atypical/novel)
  - `atyp_median_z`: 50th percentile (higher = more conventional)
  - `atyp_pairs`: count of valid pairs.

### 5.2 Analytical Commonness / PMI Novelty
- **Citation**: Lee, Walsh & Wang (2015 *Research Policy* 44:684–697).
- **API**: `analytical_commonness`
- **Formula**: Zero-MCMC closed-form baseline per publication year $t$:
  - `CommonnessBaseline::Endpoint` (default exact pair-configuration PMI): With unordered co-occurrence $N_{ij,t}$, total pairs $N_t = \sum_{i \le j} N_{ij,t}$, and endpoint marginal $d_{i,t} = 2 N_{ii,t} + \sum_{j \ne i} N_{ij,t}$:
    $$C_{ij,t} = \frac{2 N_t N_{ij,t}}{d_{i,t} d_{j,t}} \;\; (i < j), \qquad C_{ii,t} = \frac{4 N_t N_{ii,t}}{d_{i,t}^2}$$
  - `CommonnessBaseline::PaperMarginal`: $C_{ij,t} = (N_{ij,t} |P_t|) / (N_{i,t} N_{j,t})$ over distinct cited items $S(p)$.
  - Paper outputs: `commonness_p10`, `commonness_median`, `commonness_min`, `novelty_p10` $= -\ln(\text{commonness\_p10})$, `novelty_median` $= -\ln(\text{commonness\_median})$, `valid_pairs`.

### 5.3 First-Time Recombination Novelty & New Combination Share
- **Citations**: Wang, Veugelers & Stephan (2017 *Research Policy* 46:1416–1436); Lin, Evans & Wu (2022 *JOI*).
- **API**: `recombination_novelty`
- **Formula**: Pair $(i, j)$ ($i < j$) in $S(p)$ at year $t$ is **new** iff it never co-occurred in any year $y < t$ (and both $i, j$ appeared in $y < t$ when `require_known_items = true`). Using co-citation matrix $M^{(t)}$ from prior window $[t - W, t - 1]$ (`cos_window = Some(3)`):
  $$\text{wang\_novelty}(p) = \sum_{\substack{\{i, j\} \subset S(p),\, i < j \\ (i, j)\text{ new at }t}} \left(1 - \cos_t(i, j)\right), \qquad \text{new\_combination\_share}(p) = \frac{\text{new\_combination\_count}(p)}{\binom{|S(p)|}{2}}$$
- **Edge Cases**: Burn-in years (`min_prior_years = 1` default) receive `None` to avoid artificial 100% novelty at corpus start. Papers with $M_p > 0$ and zero new pairs yield `0.0`.

---

## 6. Embedding-Space Semantic SciSci Metrics

- **Citations**: Shibayama, Yin & Matsumoto (2021 *PLOS ONE* 16:e0251487); Kozlowski et al. (2022 *PNAS*).
- **Execution layer**: Rust `scisci-core` (`metrics::embedding`) + zero-copy `FixedSizeList`/`List` Arrow bridge.
- Let unit-normalized valid embeddings be $\hat{\mathbf{e}}_p = \mathbf{e}_p / \|\mathbf{e}_p\|_2 \in \mathbb{R}^d$ and cosine distance $d_{\cos}(\mathbf{u}, \mathbf{v}) = 1 - \operatorname{clamp}(\frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|_2\|\mathbf{v}\|_2}, -1, 1) \in [0, 2]$.
- **`embedding_novelty`**: Over embedded references $R_e(p)$ ($m = |R_e(p)| \ge 2$), computes pairwise distances $d_{ab} = 1 - \hat{\mathbf{e}}_{r_a} \cdot \hat{\mathbf{e}}_{r_b}$ emitting `mean`, `max` ($\text{Novel}_{100}$), `p90`, `p95`, `median`, `std` (`ddof=1`), and `valid_ref_count`. Supports $O(md)$ `mean_only=true` shortcut and deterministic `max_refs` subsampling.
- **`semantic_reference_distance` & `semantic_disruption`**: Using spherical centroids $\boldsymbol{\mu}_R(p) = \frac{1}{|R_e|}\sum_{r \in R_e} \hat{\mathbf{e}}_r$ and $\boldsymbol{\mu}_C(p) = \frac{1}{|C_e|}\sum_{c \in C_e} \hat{\mathbf{e}}_c$ (optional `cite_window`/`ref_window`):
  - `ref_centroid_distance` $= d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_R(p))$, `mean_ref_distance` $= 1 - \hat{\mathbf{e}}_p \cdot \boldsymbol{\mu}_R(p)$
  - `cite_centroid_distance` $= d_{\cos}(\hat{\mathbf{e}}_p, \boldsymbol{\mu}_C(p))$, `cite_ref_centroid_distance` $= d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p))$
  - `semantic_disruption` $= d_{\cos}(\boldsymbol{\mu}_C(p), \boldsymbol{\mu}_R(p)) - d_{\cos}(\boldsymbol{\mu}_C(p), \hat{\mathbf{e}}_p) \in [-2, 2]$
  - `citing_semantic_dispersion` $= 1 - \frac{\|\sum_{c \in C_e} \hat{\mathbf{e}}_c\|_2^2 - |C_e|}{|C_e|(|C_e| - 1)}$.
- **`semantic_career_pivot`**: Sliding chronological window $H_i$ per author (`previous_k`, `year_window`, `strict_prior_year=true`), maintaining running centroid sum $\mathbf{S}_i = \sum_{q \in H_i} \hat{\mathbf{e}}_q$ in $O(d)$ per paper and reporting $d_{\cos}(\hat{\mathbf{e}}_{p_i}, \mathbf{S}_i) \in [0, 2]$.

---

## 7. Research Pivot Penalty (Hill et al. 2025)

- **Citation**: Hill, Yin, Stein, Wang, Wang & Jones (2025 *Nature* 642:999–1006).
- **Execution layer**: Rust `scisci-core` (`metrics::diversity::{pivot_score, pivot_score_weighted, compute_item_idf_weights}`).
- **Formula**: For author $a$'s chronologically ordered paper $p_i$ (year $y_i$) with sparse cited-item vector $\mathbf{v}_{p_i}$ (`source_id`, `field_id`, or `cited_paper_id`) and prior history vector $\mathbf{R}_{a,i} = \sum_{q \in H_i} \mathbf{v}_q$ (`PivotConfig::hill_2025()` sets `year_window = Some(3)`, `strict_prior_year = true`):
  - **`PivotMetric::Cosine`**: $\Phi_{\cos}(a, p_i) = 1 - \frac{\mathbf{v}_{p_i} \cdot \mathbf{R}_{a,i}}{\|\mathbf{v}_{p_i}\|_2 \|\mathbf{R}_{a,i}\|_2} \in [0, 1]$ (supports optional TF-IDF item weights via `pivot_score_weighted`).
  - **`PivotMetric::Jaccard`**: $\Phi_{\text{jaccard}}(a, p_i) = 1 - \frac{|S(p_i) \cap S(H_i)|}{|S(p_i) \cup S(H_i)|} \in [0, 1]$.
- **Edge Cases**: Empty prior window $H_i = \emptyset$, zero focal vector, or zero history vector yields `None` (`null`).

---

## 8. Relative Citation Ratio (RCR), FCR & Network-Normalized Citations

### 8.1 NIH iCite Relative Citation Ratio (RCR) & Field Citation Rate (FCR)
- **Citation**: Hutchins, Yuan, Anderson & Santangelo (2016 *PLOS Biology* 14(9):e1002541).
- **Execution layer**: Hybrid — Rust `scisci-core` (`metrics::rcr::{field_citation_rate, article_citation_rate, relative_citation_ratio}`) + Polars (`metrics/journal.py::compute_rcr_from_fcr`).
- **4-Stage Pipeline**:
  1. **Article Citation Rate**: $\text{ACR}(p) = C(p) / (Y_{\text{cur}} - y_p)$ for $Y_{\text{cur}} - y_p \ge \text{min\_age\_years}$.
  2. **2-Year Journal Citation Rate**: $\text{JCR}_2(j, y)$ via `journal_impact_factor(..., window=2)`.
  3. **2-Hop Co-Citation FCR** (Rust): Over $N_{\text{co}}(p) = \big(\bigcup_{u \in C(p)} R(u)\big) \setminus \{p\}$ (unique or frequency weighted), $\text{FCR}(p) = \text{mean}_{q \in N_{\text{co}}(p)} \text{JCR}_2(q)$.
  4. **Calibrated Expected Citation Rate & RCR**: Per publication year $y$ over benchmark cohort $B_y$, fit $\widehat{\text{ECR}}_0(p) = \alpha_y + \beta_y \text{FCR}(p)$ via `BinnedMedianOls` (Hutchins 2016 default), `Ols`, or exact 1D L1 `QuantileMedian`, rescale by $s_y = \text{median}_{q \in B_y}(\text{ACR}(q) / \widehat{\text{ECR}}_0(q))$ so benchmark median $\text{RCR} = 1.0$, and return $\text{RCR}(p) = \text{ACR}(p) / (s_y \widehat{\text{ECR}}_0(p))$.

### 8.2 Network-Normalized Citation Index ($C_{\text{norm}}^T$)
- **Citation**: Ke, Gates & Barabási (2023 *PNAS* 120:e2309378120).
- **Execution layer**: Rust `scisci-core` (`metrics::netnormcite::netnormcite_index`).
- **Formula**: Over inclusive horizon $t \in \{0, \dots, T\}$ (`horizon_years = 5`), with co-citation set $N_t(p) = \big(\bigcup_{u \in C(p, y_p + t)} R(u)\big) \setminus \{p\}$ and yearly citation counts $c(q, y)$:
  $$\bar{c}_t(p) = \frac{1}{|N_t(p)|} \sum_{q \in N_t(p)} c(q, y_p + t), \qquad C_{\text{norm}}^T(p) = \sum_{t=0}^{T} \begin{cases} c(p, y_p + t) / \bar{c}_t(p) & |N_t(p)| \ge 1 \land \bar{c}_t(p) > 0 \\ 0 & \text{otherwise} \end{cases}$$

---

## 9. Chaperone Effect (Sekara et al. 2018)

- **Citation**: Sekara, Deville, Ahnert, Barabási, Sinatra & Lehmann (2018 *PNAS* 115:12603–12607).
- **Execution layer**: Polars (`metrics/team.py::chaperone_status`) + Rust (`metrics::chaperone::chaperone_venue_index`).
- **Formula**: For senior (last or first) author $a$ on paper $p$ in venue $v$ at year $y_p$, let $y_{\text{any}}(a, v)$ and $y_{\text{sen}}(a, v)$ be earliest appearances as any author or senior author in venue $v$:
  - **`established`**: $y_{\text{sen}}(a, v) < y_p$
  - **`chaperoned`**: $(y_{\text{sen}}(a, v) \ge y_p \lor \text{null}) \land y_{\text{any}}(a, v) < y_p$
  - **`new`**: $y_{\text{any}}(a, v) = y_p$
  - **Venue-level chaperone index**: $c(v) = N_{\text{chaperoned}}(v) / N_{\text{new}}(v)$ and null-normalized $C(v) = c(v) / c_{\text{rand}}(v)$, where $c_{\text{rand}}(v)$ averages $c(v)$ across `n_shuffles` (default `100`) seeded permutations of author positions within each multi-author paper in venue $v$.
  - **Team co-author chaperone indicators** (Polars): `has_venue_veteran`, `has_chaperone`, `venue_veteran_fraction`, `team_chaperoned_newcomer_count`.

---

## 10. Interdisciplinarity & Broad Impact / Citation Reach

- **Citations**: Stirling (2007 *J. R. Soc. Interface*); Gates, Ke, Varol & Barabási (2019 *Nature* 575:32–34).
- **Execution layer**: Polars (`metrics/reach.py::field_diversity`) + Rust (`metrics::diversity::{simpson_index, shannon_entropy, gini, field_citation_vectors, field_citation_share, field_citation_strength, field_citation_distance, rao_stirling_interdisciplinarity}`).
- **Formula**: Configurable `direction in {"references", "citations"}` (forward `"citations"` implements Gates et al. 2019 Broad Impact / Citation Reach, with optional `cite_window`). Over target field weights $p_f = n_f / N$:
  - **Simpson**: $1 - \sum_f p_f^2$ (or finite-sample $1 - \frac{\sum n_f(n_f-1)}{N(N-1)}$)
  - **Shannon**: $H = -\sum_{p_f > 0} p_f \log_b p_f$ (optional normalization $H / \log_b K$, effective fields $e^{H_{\text{nat}}}$)
  - **Rao-Stirling**: $RS(p) = \frac{1}{2}\mathbf{p}^T D \mathbf{p} = \sum_{i < j} D_{ij} p_i p_j$, where $D_{ij}$ is the pairwise row distance (`cosine`, `euclidean`, `l1`, `l2`) of the field citation matrix $M_{ij} = \sum_{(u,v) \in E} w(u,i) w(v,j)$
  - **Cross-field share**: `fractional` ($1 - \sum_{f \in F(p)} p_f$) or `disjoint` (share of targets with $F(c) \cap F(p) = \emptyset$).

---

## 11. Career Trajectories, WSB Long-Term Impact, Sleeping Beauty & Author/Journal Impact

### 11.1 Career Hot Streak (Liu et al. 2018 *Nature*, 2021 *Nat. Commun.*)
- **API**: Rust `metrics::trajectory::{career_hotstreak, compute_career_hotstreak}`
- **Formula**: Sort papers by `(year, paper_id)`, transform $x_t = \log_{10}(c_t + \text{log\_offset})$ (`log_offset = 1.0`), smooth via valid centered moving average of width $W = \max(5, \lfloor 0.1 N \rfloor)$ ($M = N - W + 1$). Minimize
  $$J(k) = \sqrt{\text{SSE}_k^*} + p(k)\,\lambda$$
  over $k \in \{0, \dots, k_{\max}\}$ disjoint streaks $|S_j| \ge 2$ sharing baseline $S_0$ ($|S_0| \ge 1$), supporting `PenaltyMode::Full` ($1 + 3k$) and `PenaltyMode::StreakOnly` ($1, 3k$), plus `hot_only=true` ($\bar{y}_{S_j} > \bar{y}_{S_0}$).

### 11.2 WSB Long-Term Impact (Wang, Song & Barabási 2013 *Science*)
- **API**: Rust `metrics::trajectory::{longterm_impact, fit_wsb_curve}`
- **Formula**: Fit $(\lambda_i > 0, \mu_i \in \mathbb{R}, \sigma_i > 0)$ by bounded nonlinear least squares on cumulative citations $(t_k, C(t_k))$ ($t = (y_{\text{cite}} - y_{\text{pub}}) + 0.5$):
  $$c_i(t) = m \left(\exp\!\left(\lambda_i\,\Phi\!\left(\frac{\ln t - \mu_i}{\sigma_i}\right)\right) - 1\right), \qquad c_\infty = m\left(e^{\lambda_i} - 1\right)$$

### 11.3 Sleeping Beauty (Ke, Ferrara, Radicchi & Flammini 2015 *PNAS*)
- **API**: Rust `metrics::impact::{sleeping_beauty, beauty_coefficient}`
- **Formula**: Build zero-filled annual citation series $c_0, \dots, c_T$ for $t = y_{\text{cite}} - y_0 \ge 0$ with peak $t_m = \arg\max_t c_t$ (first max). If $t_m > 0$:
  $$l_t = \frac{c_{t_m} - c_0}{t_m}\, t + c_0, \qquad B = \sum_{t=0}^{t_m} \frac{l_t - c_t}{\max\{1, c_t\}}, \qquad t_a = \arg\max_{0 \le t \le t_m} \frac{|(c_{t_m} - c_0) t - t_m c_t + t_m c_0|}{\sqrt{(c_{t_m} - c_0)^2 + t_m^2}}$$
  Emits `beauty_coefficient`, `awakening_time` ($t_a$), and `awakening_year` ($y_0 + t_a$). If $t_m = 0$: $B = 0.0, t_a = 0$.

### 11.4 Piecewise-Linear Productivity Trajectory & Career Co-Citing Topics
- **`yearly_productivity_trajectory`** (Way, Morgan, Clauset & Larremore 2017 *PNAS*): Continuous 2-segment piecewise linear fit $\hat{y}(x) = b + m_1(x - t_{\text{break}})$ ($x \le t_{\text{break}}$) / $b + m_2(x - t_{\text{break}})$ ($x > t_{\text{break}}$), solved to the global optimum in $O(n)$ via prefix sums.
- **`career_cociting_network_topics`** (Zeng et al. 2019 *Nat. Commun.*): Per-author binarized LCC bibliographic coupling graph + seeded Louvain communities + chronological switching probability $P$, analytical/Monte Carlo null switching mean, z-score, and relative switching ratio.

### 11.5 Classic Author & Journal Indices
- **Rust (`metrics::impact`)**: `h_index` (Hirsch 2005, $O(N)$ buckets), `g_index` (Egghe 2006, $O(N)$ shortcut + sorted scan), `c_index` ($\max c_i$), `p_index` (count of cited papers), `q_factor` (Sinatra 2016, $Q_a = \exp(\text{mean}_{c>0} \ln c - \mu_p)$).
- **Polars (`metrics/author.py`, `metrics/journal.py`)**: `author_productivity`, `author_yearly_productivity`, `author_career_span`, `author_top_field` (deterministic smallest-`field_id` tie-break), `journal_productivity`, `journal_yearly_productivity`, and `journal_impact_factor` (Garfield 1972 / JCR exact lag-window $\text{JIF}_W(j, Y)$ with optional `citable_doc_types`).

---

## 12. Scientific Credit Allocation

### 12.1 Collective Credit Share (Shen & Barabási 2014 *PNAS*)
- **API**: Rust `metrics::credit::{credit_share, credit_share_temporal}`
- **Formula**: For focus paper $p^*$ with co-author set $A(p^*)$, accumulate only row $p^*$ of the co-citation vector $s_q = |\{u \in C(p^*) : q \in R(u)\}|$ ($s_{p^*} = |C(p^*)|$). Author $a_i$'s credit is $c_i = \sum_{q : a_i \in A(q)} s_q / |A(q)|$, normalized by $\sum_k c_k$ when `normed = true`. Temporal mode accumulates cumulative co-citation counts by citing year.

### 12.2 Diffusion of Scientific Credit (Radicchi et al. 2009 *Phys. Rev. E* 80:056103)
- **API**: Rust `metrics::credit::diffusion_of_scientific_credit`
- **Formula**: Personalized PageRank (`alpha = 0.9`, `tol = 1e-10`) on the weighted author citation matrix $W = B C B^T$ ($B_{a,p} = \mathbb{I}[a \in A(p)] / k_p$) with fractional productivity personalization $p_a \propto \sum_{p \in P(a)} 1 / k_p$, computed via exact factored 3-SpMV without materializing $W$. Supports `exclude_self_citations = true`.

---

## 13. Mathematical & Implementation Bugs Fixed vs. Legacy `pyscisci`

`scisci` was audited against `SciSciCollective/pyscisci` and fixes every critical correctness and scalability bug found in legacy code:

| Metric / Component | Legacy `pyscisci` Bug | `scisci` Fix |
| :--- | :--- | :--- |
| `disruption_index` | Fails to exclude focal paper $p$ from $C(r)$ (spurious `+1` to $n_k$ for *every* paper—a 1-citation maximally disruptive paper gets `0.5` instead of `1.0`); applies `cite_window` to `CitingYear - CitedYear` instead of focal $y_p$; drops uncited focus papers | Excludes $p$ from $U(p)$; applies `cite_window` relative to $y_p$ (exact Park 2023 $CD_t$); preserves all focus papers and adds Bornmann $DI_l$, $DI_{\text{nok}}$, $m$-index |
| `novelty_conventionality` | `B @ B.T` diagonal computes $\sum m_{p,i}^2$ instead of $\sum \binom{m_{p,i}}{2}$; allocates 3 dense $J \times J$ arrays (545+ GB OOM on OpenAlex); $\sigma_{ij}=0$ poisons percentiles with `±inf`/`NaN` | Exact diagonal $\binom{m_{p,i}}{2}$; sparse observed-pair `FxHashMap` ($O(\text{nnz})$ RAM); guards $\sigma_{ij} = 0$ and uses weighted quantiles |
| `sleeping_beauty` | `B_denom = c; B_denom[c==0] = 1` mutates `c` **in place**, corrupting $l_t$, $B$, and $d_t$; divides by zero when $t_m = 0$; starts at `min(citing_year)` instead of `pub_year`, erasing the sleeping period | Zero-fills from `pub_year`; never mutates counts; returns `(0.0, 0)` at $t_m = 0$ and `null` on uncited papers |
| `longterm_impact` | Uses `CitingYear - min(CitingYear)` instead of `CitingYear - PubYear`; unconstrained `leastsq` allows $\sigma \le 0, \lambda \le 0$; column-rename mismatch omitting $c_\infty$ | Uses `(CitingYear - PubYear) + time_offset`; log-bounded analytical 3x3 LM with multi-start; returns `wsb_lambda`, `wsb_mu`, `wsb_sigma`, `wsb_c_inf`, `converged` |
| `g_index` & `h_index` | `g_index` subtracts `0^2, 1^2, ...` instead of `1^2, 2^2, ...` (off-by-one); `h_index` fails on fractional citations; `author_cindex` calls `compute_qfactor`; `compute_cindex`/`pindex` raise `NameError`/`AttributeError` | Exact 1-indexed $k^2$ check with $O(N)$ shortcut; exact `f64` bucket handling; every index independently tested |
| `career_hotstreak` | `log10(0) = -inf`; rolling slice drops 2 windows for even $W$; overlapping streaks (`loc3 = loc2`) double-count; `maxk=2` crashes with `IndexError`; $O(M^4)$ Python loop | `log_offset = 1.0`; exact valid centered window; strictly disjoint streaks via exact $O(M^2)$ / $O(G \cdot k M^2)$ Rust DP |
| `pivot_score` | Returns cosine similarity instead of distance $1 - \cos$; broken unimported helpers, undefined `paa`, global index bug breaking every author after the first | Exact distance $1 - \cos$ & Jaccard (Hill 2025) in $O(L)$ sliding-window Rust |
| `field_citation_share` / `rao_stirling` | `if isource < itarget:` drops half of an asymmetric directed temporal matrix; `.loc` chunking double-counts boundaries; `type(...) == np.array` bug; hardcodes `CitingYear` on `citations` direction | Emits all nonzero directed $(i, j)$ entries; exact streaming accumulation; symmetric `references` & `citations` directions |
| `journal_impact_factor` | Empty stub (`pass`) | Full streaming Polars $\text{JIF}_W(j, Y)$ supporting arbitrary windows and `citable_doc_types` |
| `credit_share` & `diffusion_of_scientific_credit` | Materializes full $|P_{\text{co}}|^2$ matrix then discards all rows except $p^*$; double-joins `pub2ref x pub2author` exploding in $O(\sum k_u k_v)$ RAM; `err < N * tol` stops on iteration 1 | Focal-row accumulation for `credit_share`; exact factored 3-SpMV $W = B C B^T$ in $O(|E| + |PAA|)$ RAM; scale-invariant `L1 < tol` |
| `netnormcite_index` | Boolean precedence bug `not ('CitingYear' in cols or 'CitedYear' in cols)` | Validated CSR/CSC yearly citation lookup table |
| `author_top_field` | `KeyError` (`PublicationIdCount` vs `FieldIdCount`) and random tie-breaking via `np.random.choice` | Exact fractional/full aggregation with deterministic smallest-`field_id` tie-breaking |
| `citation_rank` | `0/0 = NaN` on singleton groups | Returns `0.0` on singleton groups with deterministic `average` tie handling |
