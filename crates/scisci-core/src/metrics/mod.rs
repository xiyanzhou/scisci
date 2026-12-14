//! Scientometric publication, author, career, journal, and credit algorithms.
//!
//! Graph-dependent scientometric kernels built directly on [`crate::graph`]:
//! - [`disruption`]: Funk & Owen-Smith (2017) / Wu et al. (2019) / Park et al. (2023)
//!   disruption index ($CD$ / $CD_t$).
//! - [`netnormcite`]: Ke, Gates & Barabasi (2023) network-normalized citation index ($C_{\text{norm}}^T$).
//! - [`credit`]: Shen & Barabasi (2014) collective credit share and Radicchi et al. (2009)
//!   factored 3-SpMV diffusion of scientific credit.
//! - [`careertopics`]: Zeng et al. (2019) career co-citing topic detection and switching analysis.

pub mod careertopics;
pub mod credit;
pub mod disruption;
pub mod netnormcite;

pub use careertopics::{career_cociting_network_topics, CareerTopicsConfig, CareerTopicsResult};
pub use credit::{
    author_citation_network, credit_share, credit_share_temporal, diffusion_of_scientific_credit,
    CreditShareConfig, CreditShareResult, DiffusionCreditConfig, TemporalCreditShareResult,
};
pub use disruption::{disruption_index, DisruptionConfig, DisruptionResult};
pub use netnormcite::{netnormcite_index, NetNormCiteConfig, NetNormCiteResult};
