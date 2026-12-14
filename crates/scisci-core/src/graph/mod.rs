//! Flat CSR/CSC citation and bipartite graph structures and scientometric graph algorithms.
//!
//! This module provides compact, parallel, `#![deny(unsafe_code)]` graph primitives engineered
//! for billion-edge bibliometric datasets (OpenAlex, SciSciNet-v2, Semantic Scholar, WoS):
//!
//! - [`csr`]: Flat [`CsrGraph`], [`WeightedCsr`], and dual-view [`BipartiteGraph`] using `u32`
//!   [`crate::NodeId`] targets (`4 bytes/edge`), `u64` row offsets (`>4B` edges), $O(V+E)$
//!   counting-sort construction/transposition, and adaptive merge/galloping sorted-slice
//!   intersection ([`intersect_count`], [`has_intersection`]).
//! - [`projection`]: Work-balanced parallel Gustavson SpGEMM ([`spgemm`]), bipartite projections
//!   ([`project_rows`], [`project_cols`] with focus constraints, fractional weighting, hyper-bridge
//!   guards, and temporal year slicing), plus wrappers for [`coauthorship_network`],
//!   [`cocitation_network`], [`cociting_network`], and [`citation_network`].
//! - [`backbone`]: $O(\text{nnz})$ Serrano et al. (2009) multiscale disparity backbone
//!   ([`extract_multiscale_backbone`]), Schubert & Glanzel (2006) sparse normalization
//!   ([`schubert_glanzel_normalization`]), and [`threshold_network`].
//! - [`centrality`]: Lock-free pull-based Rayon CSC [`sparse_pagerank`] and shifted `(A + I)`
//!   [`sparse_eigenvector_centrality`], plus iterative zero-stack-overflow Union-Find / Tarjan
//!   connected components ([`largest_connected_component`], [`connected_components`]).
//! - [`community`]: Deterministic iterative unweighted/weighted [`louvain`] modularity optimization
//!   and [`modularity`] evaluation.
//! - [`topology`]: Burt's structural holes ([`structural_holes`], [`structural_holes_unweighted`]),
//!   Chiba-Nishizeki [`clustering_coefficient`], and Batagelj-Zaveršnik $O(V+E)$
//!   [`k_core_decomposition`].

pub mod backbone;
pub mod centrality;
pub mod community;
pub mod csr;
pub mod projection;
pub mod topology;

pub use backbone::{
    extract_multiscale_backbone, schubert_glanzel_normalization, threshold_network, BackboneConfig,
};
pub use centrality::{
    connected_components, connected_components_weighted, largest_connected_component,
    largest_connected_component_weighted, sparse_eigenvector_centrality,
    sparse_eigenvector_centrality_unweighted, sparse_eigenvector_centrality_with_csc,
    sparse_pagerank, sparse_pagerank_unweighted, sparse_pagerank_with_csc, CentralityResult,
    ComponentsResult, ConnectionMode, EigenvectorConfig, PageRankConfig,
};
pub use community::{
    louvain, louvain_unweighted, modularity, modularity_unweighted, CommunityResult, LouvainConfig,
};
pub use csr::{has_intersection, intersect_count, BipartiteGraph, CsrGraph, WeightedCsr};
pub use projection::{
    citation_network, citation_network_temporal, citation_subgraph, coauthorship_network,
    coauthorship_network_temporal, cocitation_network, cocitation_network_temporal,
    cociting_network, cociting_network_temporal, project_cols, project_cols_temporal_by_col_year,
    project_cols_temporal_by_row_year, project_rows, project_rows_temporal_by_col_year,
    project_rows_temporal_by_row_year, spgemm, CitationFocusConstraint, CitationNetworkConfig,
    FocusConstraint, ProjectionConfig, ProjectionWeighting, TemporalCsrGraph, TemporalNetwork,
    MISSING_YEAR,
};
pub use topology::{
    clustering_coefficient, clustering_coefficient_with_config, k_core_decomposition,
    structural_holes, structural_holes_unweighted, ClusteringConfig, ClusteringResult, KCoreResult,
    StructuralHolesResult,
};
