//! Scientometric publication, author, career, trajectory, novelty, diversity, and credit algorithms.
//!
//! Graph-independent scientometric kernels:
//! - [`impact`]: h-index ($O(N)$ counting buckets), g-index, c-index, p-index, Q-factor,
//!   and Sleeping Beauty ($B$ and awakening time $t_a$).
//! - [`trajectory`]: Career hot-streak exact 1D DP (`career_hotstreak`), WSB long-term impact
//!   analytical 3x3 Levenberg-Marquardt (`longterm_impact`), and continuous 2-segment
//!   piecewise-linear trajectory fitting (`yearly_productivity_trajectory`).
//! - [`novelty`]: Uzzi et al. (2013) sparse co-occurrence and stratified null-ensemble
//!   novelty/conventionality (`novelty_conventionality`), Lee et al. (2015) exact analytical
//!   PMI commonness (`analytical_commonness`), and Wang et al. (2017) / Lin et al. (2022)
//!   first-time recombination novelty (`recombination_novelty`).
//! - [`diversity`]: Simpson, Shannon, Gini, field citation matrices/shares/strengths/distances,
//!   Rao-Stirling interdisciplinarity, and Hill et al. (2025) Cosine/Jaccard/TF-IDF research
//!   pivot scores (`pivot_score`, `pivot_score_weighted`).
//! - [`team`]: Zeng et al. (2021) $O(|PAA|)$-RAM team freshness, prior familiarity, and
//!   newcomer share (`team_freshness`).
//! - [`geo`]: Lin, Frey & Wu (2023) geographic team dispersion and remote collaboration
//!   Haversine distance statistics (`geo_dispersion`).
//! - [`embedding`]: Shibayama et al. (2021) / Kozlowski et al. (2022) embedding novelty,
//!   semantic reference distance, semantic disruption, and $O(L \cdot d)$ semantic career pivot.
//!
//! Graph-dependent scientometric kernels built directly on [`crate::graph`]:
//! - [`disruption`]: Funk & Owen-Smith (2017) / Wu et al. (2019) / Bornmann et al. (2020) /
//!   Bu, Waltman & Huang (2021) / Park et al. (2023) disruption index ($CD$, $DI_l$, $DI_{\text{nok}}$,
//!   $m$-index) and multi-dimensional citation impact.
//! - [`rcr`]: Hutchins et al. (2016) / NIH iCite 2-hop co-citation Field Citation Rate (`FCR`)
//!   and Relative Citation Ratio (`RCR`).
//! - [`chaperone`]: Sekara et al. (2018) venue-level chaperone effect null-model index $C(v)$.
//! - [`netnormcite`]: Ke, Gates & Barabasi (2023) network-normalized citation index
//!   ($C_{\text{norm}}^T$).
//! - [`credit`]: Shen & Barabasi (2014) collective credit share and Radicchi et al. (2009)
//!   factored 3-SpMV diffusion of scientific credit.
//! - [`careertopics`]: Zeng et al. (2019) career co-citing topic detection and switching analysis.

pub mod careertopics;
pub mod chaperone;
pub mod credit;
pub mod disruption;
pub mod diversity;
pub mod embedding;
pub mod geo;
pub mod impact;
pub mod netnormcite;
pub mod novelty;
pub mod rcr;
pub mod team;
pub mod trajectory;

use crate::error::{Result, ScisciError};

pub use careertopics::{career_cociting_network_topics, CareerTopicsConfig, CareerTopicsResult};
pub use chaperone::{chaperone_venue_index, ChaperoneConfig, ChaperoneVenueResult, SeniorRole};
pub use credit::{
    author_citation_network, credit_share, credit_share_temporal, diffusion_of_scientific_credit,
    CreditShareConfig, CreditShareResult, DiffusionCreditConfig, TemporalCreditShareResult,
};
pub use disruption::{
    disruption_index, disruption_nok, multidimensional_impact, DisruptionConfig,
    DisruptionNokResult, DisruptionResult, MultidimensionalImpactConfig,
    MultidimensionalImpactResult,
};
pub use diversity::{
    compute_gini, compute_item_idf_weights, compute_shannon_entropy, compute_simpson_index,
    field_citation_distance, field_citation_distance_temporal, field_citation_share,
    field_citation_share_temporal, field_citation_strength, field_citation_strength_from_matrix,
    field_citation_strength_temporal, field_citation_vectors, field_citation_vectors_temporal,
    gini, pivot_score, pivot_score_single, pivot_score_single_weighted, pivot_score_weighted,
    rao_stirling_from_distributions, rao_stirling_interdisciplinarity,
    rao_stirling_interdisciplinarity_temporal, shannon_entropy, simpson_index, CitationDirection,
    DistanceMetric, FieldCitationMatrix, FieldDistanceEntry, FieldDistanceMatrix, FieldNormMode,
    FieldShareEntry, PivotConfig, PivotMetric, PivotScoreEntry, TemporalFieldShareEntry,
};
pub use embedding::{
    embedding_novelty, embedding_novelty_normalized, semantic_career_pivot,
    semantic_career_pivot_normalized, semantic_disruption, semantic_disruption_normalized,
    semantic_reference_distance, semantic_reference_distance_normalized, EmbeddingFloat,
    EmbeddingNoveltyConfig, EmbeddingNoveltyResult, NormalizedEmbeddings, SemanticDisruptionConfig,
    SemanticDisruptionResult, SemanticPivotConfig, SemanticPivotEntry,
    SemanticReferenceDistanceResult,
};
pub use geo::{
    geo_dispersion, haversine_km, haversine_km_with_radius, GeoDispersionConfig,
    GeoDispersionResult, RemoteMode, EARTH_MEAN_RADIUS_KM,
};
pub use impact::{
    beauty_coefficient, c_index, c_index_f64, compute_c_index, compute_c_index_f64,
    compute_g_index, compute_g_index_f64, compute_h_index, compute_h_index_f64, compute_p_index,
    compute_p_index_f64, compute_q_factor, compute_q_factor_u32, g_index, g_index_f64, h_index,
    h_index_f64, p_index, p_index_f64, q_factor, q_factor_u32, sleeping_beauty,
    sleeping_beauty_single, BeautyResult, QFactorBaseline, SleepingBeautyResult,
};
pub use netnormcite::{netnormcite_index, NetNormCiteConfig, NetNormCiteResult};
pub use novelty::{
    analytical_commonness, novelty_conventionality, recombination_novelty, CommonnessBaseline,
    CommonnessConfig, CommonnessResult, NoveltyConfig, NoveltyResult, RecombinationConfig,
    RecombinationResult,
};
pub use rcr::{
    article_citation_rate, field_citation_rate, relative_citation_ratio, CocitationWeighting,
    FcrConfig, FcrResult, RcrConfig, RcrRegression, RcrResult,
};
pub use team::{team_freshness, TeamFreshnessConfig, TeamFreshnessResult};
pub use trajectory::{
    career_hotstreak, career_hotstreak_from_series, compute_career_hotstreak, fit_wsb_curve,
    longterm_impact, longterm_impact_single, wsb_predict, yearly_productivity_trajectory,
    yearly_productivity_trajectory_single, HotStreakConfig, HotStreakResult, HotStreakSegment,
    PenaltyMode, PiecewiseLinearResult, WsbConfig, WsbResult,
};

/// Validate CSR-style monotonic `offsets: &[u64]` against a flat data slice of length `data_len`.
///
/// Returns the number of entities (`offsets.len() - 1`, or `0` if `offsets.len() <= 1`).
pub(crate) fn validate_offsets(offsets: &[u64], data_len: usize) -> Result<usize> {
    if offsets.len() <= 1 {
        if let Some(&first) = offsets.first() {
            if (first as usize) > data_len {
                return Err(ScisciError::InvalidInput(format!(
                    "offset {first} exceeds data length {data_len}"
                )));
            }
        }
        return Ok(0);
    }
    let data_len_u64 = data_len as u64;
    let mut prev = offsets[0];
    if prev > data_len_u64 {
        return Err(ScisciError::InvalidInput(format!(
            "initial offset {prev} exceeds data length {data_len}"
        )));
    }
    for (i, &cur) in offsets.iter().enumerate().skip(1) {
        if cur < prev {
            return Err(ScisciError::InvalidInput(format!(
                "offsets must be non-decreasing: offsets[{}]={prev} > offsets[{i}]={cur}",
                i - 1
            )));
        }
        if cur > data_len_u64 {
            return Err(ScisciError::InvalidInput(format!(
                "offsets[{i}]={cur} exceeds data length {data_len}"
            )));
        }
        prev = cur;
    }
    Ok(offsets.len() - 1)
}
