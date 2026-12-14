# Metrics

The work in bibliometrics comes down to a few questions you can act on: did this paper overturn what came before, who did the work, how unusual was it, and where did it land. Every function on this page answers one of them, takes one or more tables, and returns a Polars frame keyed by your own identifiers.

## How a call looks

```python
import scisci

disruption = scisci.metrics.disruption_index(
    "data/paper_refs/*.parquet",
    "data/papers.parquet",
    citing_col="citing_work_id",
    cited_col="cited_work_id",
    paper_col="work_id",
    output="out/disruption.parquet",
)
```

The positional arguments are tables. Each one takes a path, a glob, a directory, a list of paths, a `pl.DataFrame`, a `pl.LazyFrame`, a `pyarrow.Table`, a `pyarrow.dataset.Dataset`, or a pandas table. Column names come from you through the keyword named after the column's role; nothing is inferred from position. `output=` writes the result to disk and still returns it, with the format read from the suffix (`.csv`, `.tsv`, `.parquet`, `.ipc`, `.ndjson`).

Identifier columns in the output keep the names you supplied. Undefined statistics come back as null rather than as a substituted number, so a cohort with zero citations or a single-paper standard deviation is visible instead of silently wrong.

### Table names used below

| Name | What it holds |
| :--- | :--- |
| `papers` | One row per paper: ID, year, citation count, and often venue. |
| `paper_refs` | Citation edges, one row per citing-to-cited pair. |
| `paper_authors` | Paper-to-author pairs, optionally with author position. |
| `paper_fields` | Paper-to-field pairs. |
| `paper_sources` | Paper-to-venue pairs. |
| `paper_items` | Paper-to-anything pairs: fields, venues, or cited papers. |
| `paper_embeddings` | Paper ID plus a vector column. |
| `affiliations` | Affiliation ID to country and coordinates. |
| `paper_jcr` | Paper ID to a venue citation rate. |

## Impact and disruption

Disruption separates work that later research builds on from work that later research routes around. Around that sits the slower question of how citations accumulate at all.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `disruption_index` | Sorts citing papers into those that also cite the paper's references (`ni`), those that do not (`nj`), and those that cite both sides (`nk`), then scores disruption and consolidation. | `disruption`, `di_nok`, `d_disrupt`, `d_consolidate`, `m_index`, `ni`, `nj`, `nk` | `paper_refs`, `papers` |
| `disruption_nok` | The same ratio with the `nk` term dropped, for corpora where counting papers that cite both sides is too expensive. | `di_nok`, `ni`, `nj` | `paper_refs`, `papers` |
| `multidimensional_impact` | Depth, breadth, and dependence of a citation record: how many citing papers, how many separate citing components, and how much of the reference list travels into later work. | `citing_count`, `tr_citing`, `citation_depth`, `pcp_citing_gt0`, `citation_breadth`, `citing_components`, `normalized_citing_components`, `tr_cited`, `mean_shared_refs`, `citation_dependence`, `citation_independence` | `paper_refs`, `papers` |
| `sleeping_beauty` | Finds papers whose citations arrive late and then all at once, with the delay and the year attention broke. | `beauty_coefficient`, `awakening_time`, `awakening_year` | `papers`, `paper_refs` |
| `longterm_impact` | Fits the Wang-Song-Barabási growth model and reports its parameters plus the projected lifetime total. | `wsb_lambda`, `wsb_mu`, `wsb_sigma`, `wsb_cinf`, `sse`, `converged` | `papers`, `paper_refs` |
| `netnormcite_index` | Citations normalized by the paper's co-citation neighbourhood over a fixed horizon, so fields that cite heavily stop dominating. | `cnorm` | `paper_refs`, `papers` |
| `reference_age_stats` | Age profile of what a paper cites, including the Price index: the share of references to very recent work. | `ref_count`, `mean_ref_age`, `median_ref_age`, `std_ref_age`, `cv_ref_age`, `iqr_ref_age`, `p10_ref_age`, `p90_ref_age`, `price_index` | `paper_refs`, `papers` |

For `disruption_index`, `disruption = (ni - nj) / (ni + nj)`. `cite_window` and `ref_window` fix which citations count; `threshold_l` and `nk_threshold` set the minimum counts before a score is emitted.

## Normalized citations and hit papers

A citation count means little on its own, because age and field set the scale. These functions put a paper next to its cohort, then roll the comparison back up to people and organisations.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `normalized_citations` | Citations divided by the cohort mean (field and year by default), so papers from different fields can sit in one column. | `normalized_citations`, `c0`, `field_count` | `papers`, `paper_fields` |
| `citation_percentile` | Position in the cohort's citation distribution on a 0-100 scale. | `citation_percentile` | `papers`, `paper_fields` |
| `citation_rank` | Ordinal position inside a cohort, zero-indexed, optionally rescaled to `[0, 1]`. | `citation_rank` | `papers` |
| `hit_papers` | Flags the top 1%, 5%, and 10% of each cohort, or any cutoffs you pass. | `hit_1pct`, `hit_5pct`, `hit_10pct` | `papers`, `paper_fields` |
| `group_impact_summary` | Rolls paper-level impact up to authors, institutions, or venues. | `pub_count`, `mncs`, `mean_percentile`, `hit_count_*`, `pp_top_*` | papers with metrics, `paper_authors` or `paper_sources` |
| `article_citation_rate` | Citations per year since publication, up to an evaluation year you choose. | `acr` | `papers` |
| `field_citation_rate` | Expected citations implied by the venues a paper cites, averaged over the co-citation neighbourhood. | `fcr`, `citing_count`, `cocited_count`, `cocitation_incidences` | `paper_refs`, `paper_jcr` |
| `relative_citation_ratio` | Observed rate over the rate expected for that field and age. | `ecr`, `rcr` | `papers`, plus `acr` and `fcr` frames |
| `compute_rcr_from_fcr` | The whole RCR pipeline in one call, from papers plus venue rates. | `acr`, `fcr`, `ecr`, `rcr` | `papers`, `paper_jcr` |

`hit_papers` defaults to `method="inclusive"`, which reproduces the boolean hit flags used in most published work. `method="fractional"` splits boundary ties so a cohort's hit rate lands exactly on the cutoff. `multi_field="mean"` collapses multi-field papers to one row instead of one row per field.

## Fields, interdisciplinarity, and reach

Field spread can be counted or weighted. The first version asks how many fields a paper touches; the second asks how far apart they are.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `field_diversity` | Spread across the fields a paper cites (`direction="references"`) or the fields of papers citing it (`direction="citations"`). | `neighbor_count`, `num_fields`, `shannon`, `simpson`, `effective_fields`, `cross_field_share` | `paper_refs`, `paper_fields` |
| `rao_stirling_interdisciplinarity` | Diversity weighted by distance between fields, using a field-distance matrix. | `rao_stirling` | `paper_fields`, `paper_refs` |
| `field_citation_share` | Fraction of one field's citations that go to another. | `source_field_id`, `target_field_id`, `share`, and `year` when `papers` is passed | `paper_fields`, `paper_refs` |
| `field_citation_strength` | The same flows, adjusted for how heavily each field is cited overall. | `source_field_id`, `target_field_id`, `strength`, and `year` when `papers` is passed | `paper_fields`, `paper_refs`, `papers` |
| `field_citation_distance` | Distance between fields computed from their citation profiles: `cosine`, `euclidean`, `l1`, or `l2`. | `i_field_id`, `j_field_id`, `distance`, and `year` when `papers` is passed | `paper_fields`, `paper_refs` |

Pass `papers` to any of the field-flow functions to get one row per year instead of a single pooled table. `field_citation_distance` output feeds straight into `rao_stirling_interdisciplinarity(field_distances=...)` when you want your own distances rather than citation-derived ones.

## Novelty and recombination

Novelty here means an unusual combination of prior work, not unusual wording. All three functions compare a paper's reference set against what the surrounding literature usually does.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `novelty_conventionality` | Scores each reference pair against a shuffled null, then reports tail atypicality and median typicality. | `atyp_10pct_z`, `atyp_median_z`, `atyp_pairs` | `paper_refs`, `papers`, `paper_sources` |
| `analytical_commonness` | Pointwise mutual information between cited items: how rare the pairing is. | `commonness_p10`, `commonness_median`, `commonness_min`, `novelty_p10`, `novelty_median`, `valid_pairs` | `paper_refs`, `papers`, `paper_items` |
| `recombination_novelty` | Share of a paper's item pairs appearing together for the first time, and how far apart those items sit. | `wang_novelty`, `new_combination_share`, `mean_new_combination_distance`, `max_new_combination_distance`, `new_combination_count`, `total_combination_count` | `paper_refs`, `papers` |

The z-scores in `novelty_conventionality` are signed: a positive `atyp_10pct_z` means the paper's rarest pair is rarer than the null expects.

## Author careers

A career is a sequence: papers in some order, topics over time, hits at particular positions. These functions read that sequence and return one row per author, or one row per author-paper for the event-level views.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `author_productivity` | Distinct papers per author. | `productivity` | `paper_authors` |
| `author_yearly_productivity` | Distinct papers per author per year. | `yearly_productivity` | `paper_authors`, `papers` |
| `author_career_span` | First year, last year, and the length between them. | `start_year`, `end_year`, `career_length` | `paper_authors`, `papers` |
| `author_top_field` | The field an author publishes in most, with smallest-ID tie-breaking. | `field_id`, `field_weight` | `paper_authors`, `paper_fields` |
| `h_index` | h papers with at least h citations each. | `h_index` | `paper_authors`, `papers` |
| `g_index` | Size of the top-cited set whose citations sum to at least its squared size. | `g_index` | `paper_authors`, `papers` |
| `c_index` | Citations of the author's most-cited paper. | `c_index` | `paper_authors`, `papers` |
| `p_index` | Number of the author's papers with at least one citation. | `p_index` | `paper_authors`, `papers` |
| `q_factor` | Splits an author's impact into the ability to land highly cited work and the volume published. | `q_factor` | `paper_authors`, `papers` |
| `career_hit_timing` | Where the biggest hit falls in the publication sequence, and how far apart hits sit. | `n_star`, `n_star_norm`, `t_star`, `t_star_norm`, `n_total`, `career_length`, `max_impact`, `top2_index_gap`, `top2_year_gap`, `burstiness` | `paper_authors`, `papers` |
| `career_hit_events` | One row per hit paper with its career position and the gap since the previous hit. | `career_index`, `n_norm`, `t_norm`, `prev_hit_index_gap`, `prev_hit_year_gap` | `paper_authors`, `papers` |
| `career_hotstreak` | Finds the stretch where output ran above the author's own baseline. | `streak_count`, `baseline`, `error`, `objective`, `window_size`; per streak `streak_index`, `gamma`, `start`, `end`, `smoothed_start`, `smoothed_end` | `paper_authors`, `papers` |
| `yearly_productivity_trajectory` | Two-segment piecewise-linear fit of annual output: when the rate changed and the two slopes. | `t_break`, `b`, `m1`, `m2`, `rss` | output of `author_yearly_productivity` |
| `pivot_score` | Distance from each paper to the author's earlier work over fields, venues, or cited items. | `pivot_score`, `similarity`, `cosine_similarity` | `paper_authors`, `papers`, `paper_items` |
| `career_cociting_network_topics` | Clusters an author's papers by shared references, then counts topic switches against a shuffle null. | papers: `topic_community`, `degree`; authors: `lcc_size`, `num_topics`, `modularity`, `switch_count`, `switch_probability`, `null_switch_mean`, `null_switch_std`, `switch_z_score`, `relative_switching` | `paper_authors`, `paper_refs`, `papers` |

`career_hotstreak` returns a `HotStreakResult` holding two frames: one row per author and one row per streak. Unpack it as `authors, streaks = career_hotstreak(...)`. `career_cociting_network_topics` returns a `CareerTopicsResult` the same way, with a per-paper frame and a per-author frame.

`q_factor` uses a log-citation model. `baseline="global_mean"` compares every author against the corpus mean; pass `mu_p` when you already know the baseline you want.

## Teams, mentorship, and geography

Who is on a paper, how senior they are, and where they sit.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `team_freshness` | How many co-authors are new to each other, and how many are new to collaboration altogether. | `freshness`, `prior_familiarity`, `repeat_pair_share`, `newcomer_share`, `career_newcomer_fraction`, `repeat_pair_count`, `total_pairs`, `team_size` | `paper_authors`, `papers` |
| `team_career_age` | Team size and the career-age mix at publication. | `team_size`, `mean_career_age`, `min_career_age`, `max_career_age`, `career_age_span`, `rookie_fraction`, `first_author_age`, `last_author_age` | `paper_authors`, `papers` |
| `chaperone_status` | Tags each author-venue pair as `new`, `chaperoned`, or `established` at publication time, and flags papers whose newcomer had a veteran co-author. | `status`, `is_senior`, `is_venue_veteran`, `is_team_chaperoned`, `pi_status`, `has_venue_veteran`, `has_chaperone`, `venue_veteran_fraction`, `team_chaperoned_newcomer_count` | `paper_authors`, `papers`, `paper_sources` |
| `chaperone_venue_index` | Whether newcomers at a venue do better than chance when a veteran is on the paper, tested against a permutation null. | `chaperone_index`, `observed_ratio`, `null_mean_ratio`, `null_std_ratio`, `chaperoned_share`, `n_new`, `n_chaperoned`, `n_established` | `paper_authors`, `papers`, `paper_sources` |
| `collaboration_scope` | Institution and country counts per paper, with cross-institution and international flags. | `num_institutions`, `num_countries`, `is_cross_institution`, `is_international` | `paper_authors`, `affiliations` |
| `geo_dispersion` | Pairwise great-circle distances across a team's affiliations, and whether the team worked remotely. | `mean_distance_km`, `max_distance_km`, `min_distance_km`, `median_distance_km`, `is_remote`, `unique_locations`, `valid_points` | `paper_authors` plus `affiliations`, or a `paper_locations` table |

`geo_dispersion` also accepts a single table that already carries `(paper_id, latitude, longitude)`, which saves the join when your source has coordinates per paper.

## Semantic embeddings

If your corpus carries paper vectors, distance in that space gives a second view of novelty and movement that does not depend on citation counts.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `embedding_novelty` | Distances between a paper's reference vectors: how unrelated its sources are to each other. | `mean`, `max`, `median`, `std`, `p90`, `p95`, `valid_ref_count` | `paper_refs`, `paper_embeddings` |
| `semantic_reference_distance` | Distance from the paper's own vector to its references' centroid. | `ref_centroid_distance`, `mean_ref_distance`, `valid_ref_count` | `paper_refs`, `paper_embeddings` |
| `semantic_disruption` | Whether citing papers move toward the paper's position or stay near its references. | `semantic_disruption`, `ref_centroid_distance`, `mean_ref_distance`, `cite_centroid_distance`, `cite_ref_centroid_distance`, `citing_semantic_dispersion`, `valid_ref_count`, `valid_cite_count` | `paper_refs`, `paper_embeddings`, `papers` |
| `semantic_career_pivot` | Distance from each paper to the author's earlier output in vector space. | `pivot_distance`, `cosine_similarity`, `prior_valid_count` | `paper_authors`, `papers`, `paper_embeddings` |

Vectors can be a `List` column, an `Array` column, or text in JSON or comma-separated form, which is what a CSV round-trip leaves behind. `embedding_col` names whichever you have.

## Credit allocation

Credit allocation asks how much of a paper belongs to each co-author, judged by what later work cites.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `credit_share` | Splits a paper's credit across co-authors by the citation patterns of papers that cite it. | `credit_share` | `paper_refs`, `paper_authors` |
| `credit_share_temporal` | The same split, accumulated year by year as citations arrive. | `year`, `credit_share` | `paper_refs`, `paper_authors`, `papers` |
| `diffusion_of_scientific_credit` | Credit flowing through the whole author-citation network until it settles. | `credit`, plus `converged` and `iterations` with `return_meta=True` | `paper_refs`, `paper_authors` |

`credit_share` and `credit_share_temporal` take the papers you want credit for as `focus_paper_ids`: a list, a `pl.Series`, a frame, or a path to an ID table. The rest of the graph is still read as context.

## Venues

Venue counts and impact factors, computed from the same papers and reference tables.

| Function | What it computes | Key outputs | Tables you need |
| :--- | :--- | :--- | :--- |
| `journal_impact_factor` | Citations a venue drew to recent output, divided by what it published in the same window. | `impact_factor`, `citations`, `publications` | `papers`, `paper_refs`, `paper_sources` |
| `journal_h_index` | h-index of a venue's papers. | `h_index` | `papers`, `paper_sources` |
| `journal_productivity` | Distinct papers per venue. | `productivity` | `paper_sources` |
| `journal_yearly_productivity` | Distinct papers per venue per year. | `yearly_productivity` | `papers`, `paper_sources` |

`journal_impact_factor` takes `window=2` by default; `window=5` gives the five-year variant. `include_publication_year=True` shifts the citation window to include the evaluation year itself.

## Chaining calls through files

Because every function reads tables and can write one, a pipeline can live entirely on disk.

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

`group_impact_summary` reads whichever impact columns it finds. Give it a frame with `normalized_citations` and you get `pub_count` and `mncs`; give it one with `hit_*` columns and you also get `hit_count_*` and `pp_top_*`.
