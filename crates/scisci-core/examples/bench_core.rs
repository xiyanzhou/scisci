//! Reproducible zero-external-dependency benchmark suite for `scisci-core`.
//!
//! Usage:
//! - Full release benchmark:
//!   `cargo run --release -p scisci-core --example bench_core`
//! - Fast CI / debug smoke benchmark:
//!   `cargo run -p scisci-core --example bench_core -- --quick`
//!
//! Generates deterministic synthetic citation, authorship, geographic, journal, and 128-d `f32`
//! embedding workloads, runs all core Rust graph and scientometric kernels, and prints a clean
//! Markdown table reporting scale, elapsed time (ms), throughput, and estimated working memory.

#![deny(unsafe_code)]

use std::env;
use std::hint::black_box;
use std::mem::{size_of, size_of_val};
use std::time::{Duration, Instant};

use scisci_core::graph::{
    clustering_coefficient, cocitation_network, extract_multiscale_backbone, k_core_decomposition,
    louvain, sparse_pagerank, structural_holes, BackboneConfig, BipartiteGraph, CsrGraph,
    LouvainConfig, PageRankConfig, ProjectionConfig, WeightedCsr,
};
use scisci_core::metrics::{
    analytical_commonness, compute_career_hotstreak, compute_h_index,
    diffusion_of_scientific_credit, disruption_index, embedding_novelty_normalized, geo_dispersion,
    longterm_impact, multidimensional_impact, novelty_conventionality, recombination_novelty,
    semantic_disruption_normalized, sleeping_beauty, team_freshness, CommonnessConfig,
    DiffusionCreditConfig, DisruptionConfig, EmbeddingNoveltyConfig, GeoDispersionConfig,
    HotStreakConfig, MultidimensionalImpactConfig, NormalizedEmbeddings, NoveltyConfig,
    RecombinationConfig, SemanticDisruptionConfig, TeamFreshnessConfig, WsbConfig,
};
use scisci_core::{IdInterner, NodeId};

const MIB: f64 = 1024.0 * 1024.0;

/// Minimal deterministic SplitMix64 PRNG (zero external crates).
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }
}

/// Workload sizing parameters for default (`--release`) and `--quick` (CI / debug) modes.
#[derive(Debug, Clone, Copy)]
struct BenchScale {
    mode_label: &'static str,
    interner_ids: usize,
    cite_papers: usize,
    cite_years: usize,
    cite_refs_per_paper: usize,
    disruption_focus: usize,
    multi_impact_focus: usize,
    proj_cited: usize,
    proj_citing: usize,
    proj_refs_per_citing: usize,
    proj_communities: usize,
    team_papers: usize,
    team_authors: usize,
    geo_papers: usize,
    emb_papers: usize,
    emb_dim: usize,
    emb_novelty_focus: usize,
    emb_disruption_focus: usize,
    novelty_papers: usize,
    novelty_years: usize,
    novelty_journals: usize,
    novelty_refs_per_paper: usize,
    uzzi_samples: u32,
    hotstreak_authors: usize,
    wsb_papers: usize,
    sb_papers: usize,
    hindex_authors: usize,
    credit_papers: usize,
    credit_authors: usize,
}

impl BenchScale {
    fn full() -> Self {
        Self {
            mode_label: "full",
            interner_ids: 500_000,
            cite_papers: 100_000,
            cite_years: 25,
            cite_refs_per_paper: 15,
            disruption_focus: 8_000,
            multi_impact_focus: 8_000,
            proj_cited: 6_000,
            proj_citing: 12_000,
            proj_refs_per_citing: 8,
            proj_communities: 40,
            team_papers: 100_000,
            team_authors: 40_000,
            geo_papers: 100_000,
            emb_papers: 40_000,
            emb_dim: 128,
            emb_novelty_focus: 4_000,
            emb_disruption_focus: 8_000,
            novelty_papers: 25_000,
            novelty_years: 10,
            novelty_journals: 400,
            novelty_refs_per_paper: 10,
            uzzi_samples: 10,
            hotstreak_authors: 4_000,
            wsb_papers: 8_000,
            sb_papers: 100_000,
            hindex_authors: 50_000,
            credit_papers: 50_000,
            credit_authors: 25_000,
        }
    }

    fn quick() -> Self {
        Self {
            mode_label: "quick",
            interner_ids: 25_000,
            cite_papers: 4_000,
            cite_years: 15,
            cite_refs_per_paper: 10,
            disruption_focus: 400,
            multi_impact_focus: 400,
            proj_cited: 500,
            proj_citing: 1_000,
            proj_refs_per_citing: 6,
            proj_communities: 12,
            team_papers: 4_000,
            team_authors: 2_000,
            geo_papers: 4_000,
            emb_papers: 2_000,
            emb_dim: 128,
            emb_novelty_focus: 250,
            emb_disruption_focus: 400,
            novelty_papers: 1_500,
            novelty_years: 6,
            novelty_journals: 80,
            novelty_refs_per_paper: 8,
            uzzi_samples: 4,
            hotstreak_authors: 250,
            wsb_papers: 300,
            sb_papers: 4_000,
            hindex_authors: 3_000,
            credit_papers: 2_500,
            credit_authors: 1_200,
        }
    }
}

#[derive(Debug, Clone)]
struct BenchRow {
    kernel: String,
    scale: String,
    elapsed_ms: f64,
    throughput: String,
    est_mem_mb: f64,
}

fn format_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", (n as f64) / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_rate(items: usize, elapsed: Duration, unit: &str) -> String {
    let secs = elapsed.as_secs_f64().max(1e-9);
    let rate = (items as f64) / secs;
    if rate >= 1_000_000_000.0 {
        format!("{:.2}B {unit}/s", rate / 1_000_000_000.0)
    } else if rate >= 1_000_000.0 {
        format!("{:.2}M {unit}/s", rate / 1_000_000.0)
    } else if rate >= 1_000.0 {
        format!("{:.1}k {unit}/s", rate / 1_000.0)
    } else {
        format!("{rate:.1} {unit}/s")
    }
}

fn csr_bytes(g: &CsrGraph) -> usize {
    size_of_val(g.offsets()) + size_of_val(g.targets())
}

fn wcsr_bytes(g: &WeightedCsr) -> usize {
    size_of_val(g.offsets()) + size_of_val(g.targets()) + size_of_val(g.weights())
}

/// Best-effort Linux peak resident set size (VmHWM) in MiB without external dependencies.
fn read_linux_vm_hwm_mib() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb_str = rest.split_whitespace().next()?;
            let kb: f64 = kb_str.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

/// Generate a temporally ordered synthetic DAG citation edge list with local field/topic bias.
fn generate_citation_edges(
    n_papers: usize,
    n_years: usize,
    refs_per_paper: usize,
    seed: u64,
) -> (Vec<i16>, Vec<NodeId>, Vec<NodeId>) {
    let mut rng = SplitMix64::new(seed);
    let base_year: i16 = 2000;
    let papers_per_year = (n_papers / n_years).max(1);
    let mut pub_years = Vec::with_capacity(n_papers);
    for p in 0..n_papers {
        let y_off = (p / papers_per_year).min(n_years - 1) as i16;
        pub_years.push(base_year + y_off);
    }

    let n_topics = 64usize;
    let mut sources = Vec::with_capacity(n_papers * refs_per_paper);
    let mut targets = Vec::with_capacity(n_papers * refs_per_paper);

    for p in 0..n_papers {
        if p < 16 {
            continue;
        }
        let topic = p % n_topics;
        let window_start = p.saturating_sub(papers_per_year * 8);
        let span = p - window_start;
        for r in 0..refs_per_paper {
            // Mix topic-local recent citations (70%), preferential hub citations (20%),
            // and broad cross-topic older citations (10%).
            let draw = rng.next_usize(100);
            let cited = if draw < 70 && span > n_topics {
                let offset = rng.next_usize(span);
                let raw = window_start + offset;
                let aligned = raw - (raw % n_topics) + topic;
                if aligned < p {
                    aligned
                } else {
                    raw.min(p - 1)
                }
            } else if draw < 90 {
                // Heavy-tailed older hubs near the start of each topic cohort.
                let hub_bucket = rng.next_usize(32.min(p));
                let cohort = rng.next_usize((p / 32).clamp(1, 64));
                (cohort * 32 + hub_bucket).min(p - 1)
            } else {
                rng.next_usize(p)
            };
            if cited < p {
                sources.push(p as NodeId);
                targets.push(cited as NodeId);
            }
            if r == 0 && p >= 2 {
                // Ensure every non-initial paper has at least one deterministic local link.
                sources.push(p as NodeId);
                targets.push((p - 1) as NodeId);
            }
        }
    }

    (pub_years, sources, targets)
}

/// Generate a community-structured bipartite (cited_paper, citing_paper) graph for SpGEMM,
/// backbone extraction, PageRank, Louvain, structural holes, clustering, and k-core.
fn generate_community_cocitation_bipartite(
    n_cited: usize,
    n_citing: usize,
    refs_per_citing: usize,
    n_communities: usize,
    seed: u64,
) -> BipartiteGraph {
    let mut rng = SplitMix64::new(seed);
    let comm_size = (n_cited / n_communities).max(4);
    let mut rows = Vec::with_capacity(n_citing * refs_per_citing);
    let mut cols = Vec::with_capacity(n_citing * refs_per_citing);

    for citing in 0..n_citing {
        let comm = citing % n_communities;
        let comm_start = (comm * comm_size).min(n_cited.saturating_sub(comm_size));
        let comm_end = (comm_start + comm_size).min(n_cited);
        let comm_span = (comm_end - comm_start).max(1);
        for _ in 0..refs_per_citing {
            let cited = if rng.next_usize(100) < 88 {
                // Bias slightly toward lower indices inside the community to create hub disparity
                // for Serrano multiscale backbone filtering.
                if rng.next_usize(100) < 35 {
                    comm_start + rng.next_usize((comm_span / 4).max(1))
                } else {
                    comm_start + rng.next_usize(comm_span)
                }
            } else {
                rng.next_usize(n_cited)
            };
            rows.push(cited as NodeId);
            cols.push(citing as NodeId);
        }
    }

    BipartiteGraph::from_unweighted_edges(n_cited, n_citing, &rows, &cols)
        .expect("valid synthetic bipartite graph")
}

/// Generate a synthetic CSR paper -> authors list with realistic repeat lab collaborations.
fn generate_paper_authors_csr(
    n_papers: usize,
    n_authors: usize,
    seed: u64,
) -> (Vec<u64>, Vec<NodeId>) {
    let mut rng = SplitMix64::new(seed);
    let n_labs = (n_authors / 16).max(1);
    let lab_size = (n_authors / n_labs).max(4);

    let mut offsets = Vec::with_capacity(n_papers + 1);
    offsets.push(0u64);
    let mut authors = Vec::with_capacity(n_papers * 4);

    for p in 0..n_papers {
        let team_len = 1 + rng.next_usize(6); // 1..=6 authors (avg 3.5)
        let lab = (p + rng.next_usize(3)) % n_labs;
        let lab_start = (lab * lab_size).min(n_authors.saturating_sub(lab_size));
        let lab_span = (n_authors - lab_start).min(lab_size).max(1);
        let start = authors.len();
        for slot in 0..team_len {
            let a = if slot == 0 || rng.next_usize(100) < 75 {
                lab_start + rng.next_usize(lab_span)
            } else {
                rng.next_usize(n_authors)
            };
            authors.push(a as NodeId);
        }
        authors[start..].sort_unstable();
        let mut write = start;
        for read in start..authors.len() {
            if write == start || authors[read] != authors[write - 1] {
                authors[write] = authors[read];
                write += 1;
            }
        }
        authors.truncate(write);
        offsets.push(authors.len() as u64);
    }

    (offsets, authors)
}

fn bench_id_interner(scale: &BenchScale) -> BenchRow {
    let n = scale.interner_ids;
    let raw_ids: Vec<String> = (0..n)
        .map(|i| format!("W{}", 2_000_000_000u64 + i as u64))
        .collect();
    let str_refs: Vec<&str> = raw_ids.iter().map(String::as_str).collect();

    let t0 = Instant::now();
    let mut interner = IdInterner::with_capacity(n);
    for &id in &str_refs {
        let _ = interner.intern_openalex(id);
    }
    let resolved = interner.get_str_slice_par(&str_refs);
    let elapsed = t0.elapsed();

    black_box(resolved.len());
    assert_eq!(interner.len(), n);

    // Interner uses packed u64 keys in FxHashMap (~16 bytes/entry load-adjusted) + 8-byte reverse tag
    // + output Vec<NodeId>.
    let est_bytes = n * (16 + size_of::<u64>() + size_of::<NodeId>());
    BenchRow {
        kernel: "IdInterner (OpenAlex W-IDs intern + par lookup)".to_string(),
        scale: format!("{} IDs (2x ops)", format_count(n)),
        elapsed_ms: elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(n * 2, elapsed, "ops"),
        est_mem_mb: (est_bytes as f64) / MIB,
    }
}

fn bench_citation_and_disruption(scale: &BenchScale) -> Vec<BenchRow> {
    let (pub_years, sources, targets) = generate_citation_edges(
        scale.cite_papers,
        scale.cite_years,
        scale.cite_refs_per_paper,
        0x1111_2222_3333_4444,
    );
    let raw_edges = sources.len();

    let t0 = Instant::now();
    let out_refs = CsrGraph::from_edges(scale.cite_papers, &sources, &targets, true)
        .expect("citation CSR build");
    let in_cites = out_refs.transpose();
    let csr_elapsed = t0.elapsed();

    let dedup_edges = out_refs.num_edges();
    let dual_csr_bytes = csr_bytes(&out_refs) + csr_bytes(&in_cites);
    let input_edge_bytes = raw_edges * 2 * size_of::<NodeId>();

    let mut rows = Vec::new();
    rows.push(BenchRow {
        kernel: "CsrGraph build + transpose (CSR/CSC)".to_string(),
        scale: format!(
            "{} nodes, {} edges",
            format_count(scale.cite_papers),
            format_count(dedup_edges)
        ),
        elapsed_ms: csr_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(raw_edges, csr_elapsed, "edges"),
        est_mem_mb: ((dual_csr_bytes + input_edge_bytes) as f64) / MIB,
    });

    // Focus on middle-cohort papers that have both references and 5-year citation windows.
    let focus_start = scale.cite_papers / 4;
    let focus_end = (focus_start + scale.disruption_focus).min(scale.cite_papers * 3 / 4);
    let focus_disrupt: Vec<NodeId> = (focus_start..focus_end).map(|i| i as NodeId).collect();

    let cd_cfg = DisruptionConfig {
        cite_window: Some((0, 5)),
        ..DisruptionConfig::default()
    };
    let t1 = Instant::now();
    let cd_res = disruption_index(
        &out_refs,
        &in_cites,
        Some(&pub_years),
        Some(&focus_disrupt),
        &cd_cfg,
    )
    .expect("CD_5 disruption");
    let cd_elapsed = t1.elapsed();
    black_box(cd_res.disruption.len());

    let n_threads = rayon::current_num_threads();
    let scratch_bytes = n_threads * scale.cite_papers * size_of::<u32>();
    let disrupt_out_bytes = focus_disrupt.len() * (4 * size_of::<u32>() + 5 * size_of::<f64>());
    rows.push(BenchRow {
        kernel: "disruption_index (CD_5, l=1)".to_string(),
        scale: format!(
            "{} focus / {} edges",
            format_count(focus_disrupt.len()),
            format_count(dedup_edges)
        ),
        elapsed_ms: cd_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(focus_disrupt.len(), cd_elapsed, "papers"),
        est_mem_mb: ((dual_csr_bytes
            + pub_years.len() * size_of::<i16>()
            + scratch_bytes
            + disrupt_out_bytes) as f64)
            / MIB,
    });

    let di5_cfg = DisruptionConfig {
        cite_window: Some((0, 5)),
        threshold_l: 5,
        ..DisruptionConfig::default()
    };
    let t2 = Instant::now();
    let di5_res = disruption_index(
        &out_refs,
        &in_cites,
        Some(&pub_years),
        Some(&focus_disrupt),
        &di5_cfg,
    )
    .expect("DI_5 disruption");
    let di5_elapsed = t2.elapsed();
    black_box(di5_res.disruption.len());

    rows.push(BenchRow {
        kernel: "disruption_index (DI_5, Bornmann l=5)".to_string(),
        scale: format!(
            "{} focus / {} edges",
            format_count(focus_disrupt.len()),
            format_count(dedup_edges)
        ),
        elapsed_ms: di5_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(focus_disrupt.len(), di5_elapsed, "papers"),
        est_mem_mb: ((dual_csr_bytes
            + pub_years.len() * size_of::<i16>()
            + scratch_bytes
            + disrupt_out_bytes) as f64)
            / MIB,
    });

    let multi_end = (focus_start + scale.multi_impact_focus).min(scale.cite_papers * 3 / 4);
    let focus_multi: Vec<NodeId> = (focus_start..multi_end).map(|i| i as NodeId).collect();
    let multi_cfg = MultidimensionalImpactConfig {
        cite_window: Some((0, 5)),
        ref_window: None,
    };
    let t3 = Instant::now();
    let multi_res = multidimensional_impact(
        &out_refs,
        &in_cites,
        Some(&pub_years),
        Some(&focus_multi),
        &multi_cfg,
    )
    .expect("multidimensional_impact");
    let multi_elapsed = t3.elapsed();
    black_box(multi_res.citation_depth.len());

    let multi_out_bytes =
        focus_multi.len() * (3 * size_of::<u32>() + 2 * size_of::<u64>() + 7 * size_of::<f64>());
    rows.push(BenchRow {
        kernel: "multidimensional_impact (Bu 2021 Depth/Breadth)".to_string(),
        scale: format!(
            "{} focus / {} edges",
            format_count(focus_multi.len()),
            format_count(dedup_edges)
        ),
        elapsed_ms: multi_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(focus_multi.len(), multi_elapsed, "papers"),
        est_mem_mb: ((dual_csr_bytes + pub_years.len() * size_of::<i16>() + multi_out_bytes)
            as f64)
            / MIB,
    });

    rows
}

fn bench_networks_and_topology(scale: &BenchScale) -> Vec<BenchRow> {
    let bip = generate_community_cocitation_bipartite(
        scale.proj_cited,
        scale.proj_citing,
        scale.proj_refs_per_citing,
        scale.proj_communities,
        0x2222_3333_4444_5555,
    );
    let bip_bytes = csr_bytes(bip.rows_to_cols()) + csr_bytes(bip.cols_to_rows());
    let n_threads = rayon::current_num_threads();

    let mut rows = Vec::new();

    // 1. Co-citation SpGEMM
    let proj_cfg = ProjectionConfig::default();
    let t0 = Instant::now();
    let cocite = cocitation_network(&bip, &proj_cfg).expect("cocitation_network");
    let spgemm_elapsed = t0.elapsed();
    let cocite_nnz = cocite.nnz();
    let cocite_bytes = wcsr_bytes(&cocite);
    let spa_bytes = n_threads * scale.proj_cited * (size_of::<u32>() + size_of::<f64>());

    rows.push(BenchRow {
        kernel: "cocitation_network (Gustavson SpGEMM)".to_string(),
        scale: format!(
            "{} nodes -> {} nnz",
            format_count(scale.proj_cited),
            format_count(cocite_nnz)
        ),
        elapsed_ms: spgemm_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(cocite_nnz, spgemm_elapsed, "nnz"),
        est_mem_mb: ((bip_bytes + cocite_bytes + spa_bytes) as f64) / MIB,
    });

    // 2. Serrano Multiscale Backbone
    let bb_cfg = BackboneConfig {
        alpha: 0.05,
        undirected: true,
        keep_degree1: false,
    };
    let t1 = Instant::now();
    let backbone = extract_multiscale_backbone(&cocite, &bb_cfg).expect("multiscale backbone");
    let bb_elapsed = t1.elapsed();
    let bb_bytes = wcsr_bytes(&backbone);
    black_box(backbone.nnz());

    rows.push(BenchRow {
        kernel: "extract_multiscale_backbone (Serrano 2009)".to_string(),
        scale: format!(
            "{} nnz -> {} kept",
            format_count(cocite_nnz),
            format_count(backbone.nnz())
        ),
        elapsed_ms: bb_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(cocite_nnz, bb_elapsed, "nnz"),
        est_mem_mb: ((cocite_bytes + bb_bytes + scale.proj_cited * 16) as f64) / MIB,
    });

    // 3. Sparse PageRank
    let pr_cfg = PageRankConfig::default();
    let t2 = Instant::now();
    let pr = sparse_pagerank(&cocite, &pr_cfg).expect("sparse_pagerank");
    let pr_elapsed = t2.elapsed();
    black_box(pr.scores.len());

    rows.push(BenchRow {
        kernel: format!("sparse_pagerank ({} iters)", pr.iterations),
        scale: format!(
            "{} nodes, {} nnz",
            format_count(scale.proj_cited),
            format_count(cocite_nnz)
        ),
        elapsed_ms: pr_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(cocite_nnz * pr.iterations.max(1), pr_elapsed, "edge-ops"),
        est_mem_mb: ((cocite_bytes * 2 + scale.proj_cited * 4 * size_of::<f64>()) as f64) / MIB,
    });

    // 4. Louvain community detection
    let lv_cfg = LouvainConfig {
        seed: Some(42),
        ..LouvainConfig::default()
    };
    let t3 = Instant::now();
    let lv = louvain(&cocite, &lv_cfg).expect("louvain");
    let lv_elapsed = t3.elapsed();
    black_box((lv.num_communities, lv.modularity));

    rows.push(BenchRow {
        kernel: format!(
            "louvain ({} communities, Q={:.2})",
            lv.num_communities, lv.modularity
        ),
        scale: format!(
            "{} nodes, {} nnz",
            format_count(scale.proj_cited),
            format_count(cocite_nnz)
        ),
        elapsed_ms: lv_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(cocite_nnz, lv_elapsed, "nnz"),
        est_mem_mb: ((cocite_bytes * 2 + scale.proj_cited * 6 * size_of::<f64>()) as f64) / MIB,
    });

    // 5. Burt's Structural Holes (weighted)
    let t4 = Instant::now();
    let holes = structural_holes(&cocite).expect("structural_holes");
    let holes_elapsed = t4.elapsed();
    black_box(holes.constraint.len());

    rows.push(BenchRow {
        kernel: "structural_holes (Burt 1992/2004, weighted)".to_string(),
        scale: format!(
            "{} nodes, {} nnz",
            format_count(scale.proj_cited),
            format_count(cocite_nnz)
        ),
        elapsed_ms: holes_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.proj_cited, holes_elapsed, "nodes"),
        est_mem_mb: ((cocite_bytes * 2 + scale.proj_cited * 5 * size_of::<f64>()) as f64) / MIB,
    });

    // 6. Chiba-Nishizeki Clustering Coefficient
    let unweighted = cocite.to_unweighted();
    let unw_bytes = csr_bytes(&unweighted);
    let unw_edges = unweighted.num_edges();
    let t5 = Instant::now();
    let clust = clustering_coefficient(&unweighted).expect("clustering_coefficient");
    let clust_elapsed = t5.elapsed();
    black_box(clust.global_transitivity);

    rows.push(BenchRow {
        kernel: "clustering_coefficient (Chiba-Nishizeki)".to_string(),
        scale: format!(
            "{} nodes, {} edges",
            format_count(scale.proj_cited),
            format_count(unw_edges)
        ),
        elapsed_ms: clust_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(unw_edges, clust_elapsed, "edges"),
        est_mem_mb: ((unw_bytes * 2 + scale.proj_cited * (size_of::<f64>() + size_of::<u64>()))
            as f64)
            / MIB,
    });

    // 7. Batagelj-Zaversnik k-Core Decomposition
    let t6 = Instant::now();
    let kcore = k_core_decomposition(&unweighted).expect("k_core_decomposition");
    let kcore_elapsed = t6.elapsed();
    black_box(kcore.max_core);

    rows.push(BenchRow {
        kernel: format!("k_core_decomposition (max_core={})", kcore.max_core),
        scale: format!(
            "{} nodes, {} edges",
            format_count(scale.proj_cited),
            format_count(unw_edges)
        ),
        elapsed_ms: kcore_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(unw_edges, kcore_elapsed, "edges"),
        est_mem_mb: ((unw_bytes + scale.proj_cited * 4 * size_of::<u32>()) as f64) / MIB,
    });

    rows
}

fn bench_team_geo_and_embeddings(scale: &BenchScale) -> Vec<BenchRow> {
    let mut rows = Vec::new();

    // 1. Zeng et al. (2021) Team Freshness
    let (pa_offsets, pa_authors) =
        generate_paper_authors_csr(scale.team_papers, scale.team_authors, 0x3333_4444_5555_6666);
    let paper_years: Vec<i16> = (0..scale.team_papers)
        .map(|p| 2000 + ((p * 20) / scale.team_papers) as i16)
        .collect();
    let paa_len = pa_authors.len();

    let team_cfg = TeamFreshnessConfig::default();
    let t0 = Instant::now();
    let tf = team_freshness(&pa_offsets, &pa_authors, &paper_years, None, &team_cfg)
        .expect("team_freshness");
    let tf_elapsed = t0.elapsed();
    black_box(tf.freshness.len());

    // Input CSR + author-to-packed-(year,paper) CSR (8 bytes/PAA) + outputs.
    let tf_bytes = pa_offsets.len() * size_of::<u64>()
        + paa_len * (size_of::<NodeId>() + size_of::<u64>())
        + scale.team_authors * size_of::<u64>()
        + scale.team_papers * (5 * size_of::<f64>() + 2 * size_of::<u64>() + 2 * size_of::<u32>());
    rows.push(BenchRow {
        kernel: "team_freshness (Zeng 2021, O(|PAA|) CSR)".to_string(),
        scale: format!(
            "{} papers, {} PAA",
            format_count(scale.team_papers),
            format_count(paa_len)
        ),
        elapsed_ms: tf_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.team_papers, tf_elapsed, "papers"),
        est_mem_mb: (tf_bytes as f64) / MIB,
    });

    // 2. Lin, Frey & Wu (2023) Geographic Dispersion
    let cities: [(f64, f64); 12] = [
        (42.3601, -71.0589),  // Boston
        (37.4275, -122.1697), // Stanford
        (51.5074, -0.1278),   // London
        (48.8566, 2.3522),    // Paris
        (47.3769, 8.5417),    // Zurich
        (39.9042, 116.4074),  // Beijing
        (35.6762, 139.6503),  // Tokyo
        (1.3521, 103.8198),   // Singapore
        (-33.8688, 151.2093), // Sydney
        (43.6532, -79.3832),  // Toronto
        (52.5200, 13.4050),   // Berlin
        (41.8781, -87.6298),  // Chicago
    ];
    let mut rng = SplitMix64::new(0x4444_5555_6666_7777);
    let mut geo_offsets = Vec::with_capacity(scale.geo_papers + 1);
    geo_offsets.push(0u64);
    let mut lats = Vec::with_capacity(scale.geo_papers * 4);
    let mut lons = Vec::with_capacity(scale.geo_papers * 4);
    for _ in 0..scale.geo_papers {
        let m = 2 + rng.next_usize(6); // 2..=7 authors
        let home_city = rng.next_usize(cities.len());
        for slot in 0..m {
            let city_idx = if slot < 2 || rng.next_usize(100) < 55 {
                home_city
            } else {
                rng.next_usize(cities.len())
            };
            let (lat, lon) = cities[city_idx];
            lats.push(lat);
            lons.push(lon);
        }
        geo_offsets.push(lats.len() as u64);
    }
    let geo_points = lats.len();

    let geo_cfg = GeoDispersionConfig::default();
    let t1 = Instant::now();
    let geo_res = geo_dispersion(&geo_offsets, &lats, &lons, &geo_cfg).expect("geo_dispersion");
    let geo_elapsed = t1.elapsed();
    black_box(geo_res.mean_distance_km.len());

    let geo_bytes = geo_offsets.len() * size_of::<u64>()
        + geo_points * 2 * size_of::<f64>()
        + scale.geo_papers
            * (4 * size_of::<f64>() + 2 * size_of::<u32>() + size_of::<Option<bool>>());
    rows.push(BenchRow {
        kernel: "geo_dispersion (Lin 2023 Haversine)".to_string(),
        scale: format!(
            "{} papers, {} coords",
            format_count(scale.geo_papers),
            format_count(geo_points)
        ),
        elapsed_ms: geo_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.geo_papers, geo_elapsed, "papers"),
        est_mem_mb: (geo_bytes as f64) / MIB,
    });

    // 3. Embedding Novelty (128-d f32) + Semantic Disruption
    let (emb_years, emb_src, emb_dst) =
        generate_citation_edges(scale.emb_papers, 15, 12, 0x5555_6666_7777_8888);
    let emb_out =
        CsrGraph::from_edges(scale.emb_papers, &emb_src, &emb_dst, true).expect("emb CSR");
    let emb_in = emb_out.transpose();

    let mut raw_emb = vec![0.0_f32; scale.emb_papers * scale.emb_dim];
    for val in &mut raw_emb {
        *val = rng.next_f32() * 2.0 - 1.0;
    }
    let normalized = NormalizedEmbeddings::from_slice(&raw_emb, scale.emb_dim, None)
        .expect("normalize embeddings");
    drop(raw_emb);

    let emb_bytes = scale.emb_papers * scale.emb_dim * size_of::<f32>()
        + scale.emb_papers * size_of::<bool>()
        + csr_bytes(&emb_out)
        + csr_bytes(&emb_in);

    // Slice CSR offsets for focus papers of embedding_novelty
    let nov_start = scale.emb_papers / 4;
    let nov_end = (nov_start + scale.emb_novelty_focus).min(scale.emb_papers);
    let mut nov_offsets = Vec::with_capacity(nov_end - nov_start + 1);
    nov_offsets.push(0u64);
    let mut nov_refs = Vec::new();
    for p in nov_start..nov_end {
        nov_refs.extend_from_slice(emb_out.neighbors(p as NodeId));
        nov_offsets.push(nov_refs.len() as u64);
    }

    let emb_nov_cfg = EmbeddingNoveltyConfig::default();
    let t2 = Instant::now();
    let emb_nov = embedding_novelty_normalized(&nov_offsets, &nov_refs, &normalized, &emb_nov_cfg)
        .expect("embedding_novelty");
    let emb_nov_elapsed = t2.elapsed();
    black_box(emb_nov.mean.len());

    rows.push(BenchRow {
        kernel: format!(
            "embedding_novelty (Shibayama 2021, {}-d f32)",
            scale.emb_dim
        ),
        scale: format!(
            "{} papers ({} emb)",
            format_count(nov_end - nov_start),
            format_count(scale.emb_papers)
        ),
        elapsed_ms: emb_nov_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(nov_end - nov_start, emb_nov_elapsed, "papers"),
        est_mem_mb: (emb_bytes as f64) / MIB,
    });

    let sd_end = (nov_start + scale.emb_disruption_focus).min(scale.emb_papers * 3 / 4);
    let sd_focus: Vec<NodeId> = (nov_start..sd_end).map(|i| i as NodeId).collect();
    let sd_cfg = SemanticDisruptionConfig {
        cite_window: Some((0, 5)),
        ref_window: None,
    };
    let t3 = Instant::now();
    let sd_res = semantic_disruption_normalized(
        &sd_focus,
        &emb_out,
        &emb_in,
        &normalized,
        Some(&emb_years),
        &sd_cfg,
    )
    .expect("semantic_disruption");
    let sd_elapsed = t3.elapsed();
    black_box(sd_res.semantic_disruption.len());

    rows.push(BenchRow {
        kernel: format!("semantic_disruption ({}-d f32, 5-yr window)", scale.emb_dim),
        scale: format!(
            "{} focus / {} edges",
            format_count(sd_focus.len()),
            format_count(emb_out.num_edges())
        ),
        elapsed_ms: sd_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(sd_focus.len(), sd_elapsed, "papers"),
        est_mem_mb: (emb_bytes as f64) / MIB,
    });

    rows
}

fn bench_novelty_suite(scale: &BenchScale) -> Vec<BenchRow> {
    let mut rng = SplitMix64::new(0x6666_7777_8888_9999);
    let total_edges = scale.novelty_papers * scale.novelty_refs_per_paper;
    let mut citing_papers = Vec::with_capacity(total_edges);
    let mut citing_years = Vec::with_capacity(total_edges);
    let mut cited_journals = Vec::with_capacity(total_edges);
    let mut cited_years = Vec::with_capacity(total_edges);

    let papers_per_year = (scale.novelty_papers / scale.novelty_years).max(1);
    let n_fields = 10usize;
    let journals_per_field = (scale.novelty_journals / n_fields).max(4);

    for p in 0..scale.novelty_papers {
        let cy = 2010 + (p / papers_per_year).min(scale.novelty_years - 1) as i16;
        let field = p % n_fields;
        let j_start = (field * journals_per_field).min(scale.novelty_journals - journals_per_field);
        for _ in 0..scale.novelty_refs_per_paper {
            let j = if rng.next_usize(100) < 82 {
                j_start + rng.next_usize(journals_per_field)
            } else {
                rng.next_usize(scale.novelty_journals)
            };
            let age = (rng.next_usize(8) + 1) as i16;
            citing_papers.push(p as u32);
            citing_years.push(cy);
            cited_journals.push(j as u32);
            cited_years.push(cy - age);
        }
    }

    let edge_bytes = total_edges * (2 * size_of::<u32>() + 2 * size_of::<i16>());
    let mut rows = Vec::new();

    // 1. Lee et al. (2015) Analytical Commonness / PMI
    let comm_cfg = CommonnessConfig::default();
    let t0 = Instant::now();
    let comm = analytical_commonness(
        &citing_papers,
        &citing_years,
        &cited_journals,
        None,
        &comm_cfg,
    )
    .expect("analytical_commonness");
    let comm_elapsed = t0.elapsed();
    black_box(comm.len());

    let est_pairs = (scale.novelty_journals * scale.novelty_journals / 4).min(total_edges);
    rows.push(BenchRow {
        kernel: "analytical_commonness (Lee 2015 PMI)".to_string(),
        scale: format!(
            "{} papers, {} edges",
            format_count(scale.novelty_papers),
            format_count(total_edges)
        ),
        elapsed_ms: comm_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(total_edges, comm_elapsed, "edges"),
        est_mem_mb: ((edge_bytes + est_pairs * 24) as f64) / MIB,
    });

    // 2. Wang et al. (2017) + Lin et al. (2022) First-Time Recombination Novelty
    let recomb_cfg = RecombinationConfig::default();
    let t1 = Instant::now();
    let recomb = recombination_novelty(
        &citing_papers,
        &citing_years,
        &cited_journals,
        None,
        &recomb_cfg,
    )
    .expect("recombination_novelty");
    let recomb_elapsed = t1.elapsed();
    black_box(recomb.len());

    rows.push(BenchRow {
        kernel: "recombination_novelty (Wang 2017 / Lin 2022)".to_string(),
        scale: format!(
            "{} papers, {} edges",
            format_count(scale.novelty_papers),
            format_count(total_edges)
        ),
        elapsed_ms: recomb_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(total_edges, recomb_elapsed, "edges"),
        est_mem_mb: ((edge_bytes + est_pairs * 32) as f64) / MIB,
    });

    // 3. Uzzi et al. (2013) Stratified Null-Ensemble Novelty & Conventionality
    let uzzi_cfg = NoveltyConfig {
        n_samples: scale.uzzi_samples,
        seed: 42,
        ddof: 0,
    };
    let t2 = Instant::now();
    let uzzi = novelty_conventionality(
        &citing_papers,
        &citing_years,
        &cited_journals,
        &cited_years,
        None,
        &uzzi_cfg,
    )
    .expect("novelty_conventionality");
    let uzzi_elapsed = t2.elapsed();
    black_box(uzzi.len());

    rows.push(BenchRow {
        kernel: format!(
            "novelty_conventionality (Uzzi 2013, S={})",
            scale.uzzi_samples
        ),
        scale: format!(
            "{} papers, {} edges",
            format_count(scale.novelty_papers),
            format_count(total_edges)
        ),
        elapsed_ms: uzzi_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(
            total_edges * (scale.uzzi_samples as usize),
            uzzi_elapsed,
            "null-edges",
        ),
        est_mem_mb: ((edge_bytes + est_pairs * 40) as f64) / MIB,
    });

    rows
}

fn bench_career_impact_and_credit(scale: &BenchScale) -> Vec<BenchRow> {
    let mut rng = SplitMix64::new(0x7777_8888_9999_aaaa);
    let mut rows = Vec::new();

    // 1. Career Hot Streak (exact 1D DP, max_k = 2)
    let mut hs_offsets = Vec::with_capacity(scale.hotstreak_authors + 1);
    hs_offsets.push(0u64);
    let mut hs_years = Vec::with_capacity(scale.hotstreak_authors * 30);
    let mut hs_pids = Vec::with_capacity(scale.hotstreak_authors * 30);
    let mut hs_cites = Vec::with_capacity(scale.hotstreak_authors * 30);
    for a in 0..scale.hotstreak_authors {
        let career_len = 16 + rng.next_usize(28); // 16..=43 papers
        let streak_pos = 4 + rng.next_usize(career_len.saturating_sub(8).max(1));
        for t in 0..career_len {
            hs_years.push(1995 + (t / 2) as i16);
            hs_pids.push((a * 64 + t) as u32);
            let base = if t >= streak_pos && t < streak_pos + 5 {
                40.0 + rng.next_f64() * 80.0
            } else {
                2.0 + rng.next_f64() * 12.0
            };
            hs_cites.push(base);
        }
        hs_offsets.push(hs_cites.len() as u64);
    }
    let hs_cfg = HotStreakConfig {
        max_k: 2,
        ..HotStreakConfig::default()
    };
    let t0 = Instant::now();
    let hs = compute_career_hotstreak(&hs_offsets, &hs_years, &hs_pids, &hs_cites, &hs_cfg)
        .expect("career_hotstreak");
    let hs_elapsed = t0.elapsed();
    black_box(hs.len());

    let hs_bytes = hs_offsets.len() * size_of::<u64>()
        + hs_cites.len() * (size_of::<i16>() + size_of::<u32>() + size_of::<f64>());
    rows.push(BenchRow {
        kernel: "career_hotstreak (Liu 2018 exact DP, k<=2)".to_string(),
        scale: format!(
            "{} authors, {} papers",
            format_count(scale.hotstreak_authors),
            format_count(hs_cites.len())
        ),
        elapsed_ms: hs_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.hotstreak_authors, hs_elapsed, "authors"),
        est_mem_mb: (hs_bytes as f64) / MIB,
    });

    // 2. WSB Long-Term Impact (analytical 3x3 Levenberg-Marquardt)
    let mut wsb_pub_years = Vec::with_capacity(scale.wsb_papers);
    let mut wsb_offsets = Vec::with_capacity(scale.wsb_papers + 1);
    wsb_offsets.push(0u64);
    let mut wsb_cite_years = Vec::with_capacity(scale.wsb_papers * 28);
    for p in 0..scale.wsb_papers {
        let py = 2000 + (p % 10) as i16;
        wsb_pub_years.push(py);
        let n_cites = 14 + rng.next_usize(26);
        for _ in 0..n_cites {
            // Log-normal-like citation arrival lags over 0..=14 years.
            let u = rng.next_f64();
            let lag = (u * u * 14.0).floor() as i16;
            wsb_cite_years.push(py + lag);
        }
        wsb_offsets.push(wsb_cite_years.len() as u64);
    }
    let wsb_cfg = WsbConfig::default();
    let t1 = Instant::now();
    let wsb = longterm_impact(&wsb_pub_years, &wsb_offsets, &wsb_cite_years, &wsb_cfg)
        .expect("longterm_impact");
    let wsb_elapsed = t1.elapsed();
    black_box(wsb.len());

    let wsb_bytes = wsb_pub_years.len() * size_of::<i16>()
        + wsb_offsets.len() * size_of::<u64>()
        + wsb_cite_years.len() * size_of::<i16>()
        + scale.wsb_papers * 48;
    rows.push(BenchRow {
        kernel: "longterm_impact (WSB 2013 3x3 LM)".to_string(),
        scale: format!(
            "{} papers, {} cites",
            format_count(scale.wsb_papers),
            format_count(wsb_cite_years.len())
        ),
        elapsed_ms: wsb_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.wsb_papers, wsb_elapsed, "papers"),
        est_mem_mb: (wsb_bytes as f64) / MIB,
    });

    // 3. Sleeping Beauty (Ke et al. 2015)
    let mut sb_pub_years = Vec::with_capacity(scale.sb_papers);
    let mut sb_offsets = Vec::with_capacity(scale.sb_papers + 1);
    sb_offsets.push(0u64);
    let mut sb_cite_years = Vec::with_capacity(scale.sb_papers * 15);
    for p in 0..scale.sb_papers {
        let py = 1995 + (p % 15) as i16;
        sb_pub_years.push(py);
        let n_cites = 5 + rng.next_usize(20);
        for c in 0..n_cites {
            let lag = if p % 17 == 0 && c > 2 {
                10 + rng.next_usize(8) as i16 // delayed awakening pattern
            } else {
                rng.next_usize(15) as i16
            };
            sb_cite_years.push(py + lag);
        }
        sb_offsets.push(sb_cite_years.len() as u64);
    }
    let t2 = Instant::now();
    let sb =
        sleeping_beauty(&sb_pub_years, &sb_offsets, &sb_cite_years, true).expect("sleeping_beauty");
    let sb_elapsed = t2.elapsed();
    black_box(sb.len());

    let sb_bytes = sb_pub_years.len() * size_of::<i16>()
        + sb_offsets.len() * size_of::<u64>()
        + sb_cite_years.len() * size_of::<i16>()
        + scale.sb_papers * 24;
    rows.push(BenchRow {
        kernel: "sleeping_beauty (Ke 2015 B & t_a)".to_string(),
        scale: format!(
            "{} papers, {} cites",
            format_count(scale.sb_papers),
            format_count(sb_cite_years.len())
        ),
        elapsed_ms: sb_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.sb_papers, sb_elapsed, "papers"),
        est_mem_mb: (sb_bytes as f64) / MIB,
    });

    // 4. Batch h-index (O(N) counting buckets)
    let mut h_offsets = Vec::with_capacity(scale.hindex_authors + 1);
    h_offsets.push(0u64);
    let mut h_cites = Vec::with_capacity(scale.hindex_authors * 20);
    for _ in 0..scale.hindex_authors {
        let k = 4 + rng.next_usize(36);
        for _ in 0..k {
            let u = rng.next_f64();
            let c = (1.0 / (1.0 - u * 0.99)).min(500.0) as u32;
            h_cites.push(c);
        }
        h_offsets.push(h_cites.len() as u64);
    }
    let t3 = Instant::now();
    let h_res = compute_h_index(&h_offsets, &h_cites).expect("compute_h_index");
    let h_elapsed = t3.elapsed();
    black_box(h_res.len());

    let h_bytes = h_offsets.len() * size_of::<u64>()
        + h_cites.len() * size_of::<u32>()
        + scale.hindex_authors * size_of::<u32>();
    rows.push(BenchRow {
        kernel: "h_index (O(N) counting buckets)".to_string(),
        scale: format!(
            "{} authors, {} papers",
            format_count(scale.hindex_authors),
            format_count(h_cites.len())
        ),
        elapsed_ms: h_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(scale.hindex_authors, h_elapsed, "authors"),
        est_mem_mb: (h_bytes as f64) / MIB,
    });

    // 5. Radicchi et al. (2009) Diffusion of Scientific Credit (factored 3-SpMV)
    let (_cy, c_src, c_dst) =
        generate_citation_edges(scale.credit_papers, 15, 10, 0x8888_9999_aaaa_bbbb);
    let c_out =
        CsrGraph::from_edges(scale.credit_papers, &c_src, &c_dst, true).expect("credit out_refs");
    let c_in = c_out.transpose();

    let (c_pa_off, c_pa_authors) = generate_paper_authors_csr(
        scale.credit_papers,
        scale.credit_authors,
        0x9999_aaaa_bbbb_cccc,
    );
    let mut ap_rows = Vec::with_capacity(c_pa_authors.len());
    let mut ap_cols = Vec::with_capacity(c_pa_authors.len());
    for p in 0..scale.credit_papers {
        let start = c_pa_off[p] as usize;
        let end = c_pa_off[p + 1] as usize;
        for &a in &c_pa_authors[start..end] {
            ap_rows.push(a);
            ap_cols.push(p as NodeId);
        }
    }
    let author_paper = BipartiteGraph::from_unweighted_edges(
        scale.credit_authors,
        scale.credit_papers,
        &ap_rows,
        &ap_cols,
    )
    .expect("author_paper bipartite");

    let diff_cfg = DiffusionCreditConfig {
        max_iter: 100,
        tol: 1e-8,
        ..DiffusionCreditConfig::default()
    };
    let t4 = Instant::now();
    let diff = diffusion_of_scientific_credit(&c_out, &c_in, &author_paper, None, &diff_cfg)
        .expect("diffusion_of_scientific_credit");
    let diff_elapsed = t4.elapsed();
    black_box(diff.scores.len());

    let diff_bytes = csr_bytes(&c_out)
        + csr_bytes(&c_in)
        + csr_bytes(author_paper.rows_to_cols())
        + csr_bytes(author_paper.cols_to_rows())
        + (scale.credit_authors * 4 + scale.credit_papers * 3) * size_of::<f64>();
    rows.push(BenchRow {
        kernel: format!(
            "diffusion_of_scientific_credit (3-SpMV, {} iters)",
            diff.iterations
        ),
        scale: format!(
            "{} authors, {} edges",
            format_count(scale.credit_authors),
            format_count(c_out.num_edges())
        ),
        elapsed_ms: diff_elapsed.as_secs_f64() * 1_000.0,
        throughput: format_rate(
            (c_out.num_edges() + author_paper.num_edges()) * diff.iterations.max(1),
            diff_elapsed,
            "edge-ops",
        ),
        est_mem_mb: (diff_bytes as f64) / MIB,
    });

    rows
}

fn print_markdown_table(scale: &BenchScale, rows: &[BenchRow], total_elapsed: Duration) {
    let threads = rayon::current_num_threads();
    println!(
        "# `scisci-core` Benchmark Suite (mode: `{}`, threads: {threads})\n",
        scale.mode_label
    );
    println!("| Kernel | Scale | Elapsed (ms) | Throughput | Est. Peak Mem (MB) |");
    println!("| :--- | :--- | ---: | ---: | ---: |");
    for row in rows {
        println!(
            "| {} | {} | {:.2} | {} | {:.2} |",
            row.kernel, row.scale, row.elapsed_ms, row.throughput, row.est_mem_mb
        );
    }
    println!();
    if let Some(hwm) = read_linux_vm_hwm_mib() {
        println!(
            "Total wall time: {:.2} s | Process peak RSS (VmHWM): {:.1} MiB",
            total_elapsed.as_secs_f64(),
            hwm
        );
    } else {
        println!("Total wall time: {:.2} s", total_elapsed.as_secs_f64());
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut quick = false;
    for arg in &args {
        match arg.as_str() {
            "--quick" => quick = true,
            "-h" | "--help" => {
                println!(
                    "Usage: cargo run --release -p scisci-core --example bench_core [-- --quick]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}. Supported flags: --quick, --help");
                std::process::exit(2);
            }
        }
    }

    let scale = if quick {
        BenchScale::quick()
    } else {
        BenchScale::full()
    };

    let suite_start = Instant::now();
    let mut rows = Vec::new();
    rows.push(bench_id_interner(&scale));
    rows.extend(bench_citation_and_disruption(&scale));
    rows.extend(bench_networks_and_topology(&scale));
    rows.extend(bench_team_geo_and_embeddings(&scale));
    rows.extend(bench_novelty_suite(&scale));
    rows.extend(bench_career_impact_and_credit(&scale));
    let total_elapsed = suite_start.elapsed();

    print_markdown_table(&scale, &rows, total_elapsed);
}
