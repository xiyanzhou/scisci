# scisci

High-performance, low-memory Science of Science analytics library powered by Rust, Apache Arrow, and Polars.

## Architecture

- **`crates/scisci-core`**: Pure Rust computation engine (compact `u32` ID interner, CSR/CSC citation and bipartite graphs, scientometric algorithms, and streaming datasource parsers).
- **`crates/scisci-py`**: Zero-copy PyO3 (`abi3-py311`) + Arrow C Data Interface (`pyo3-arrow`) Python bindings.
- **`python/scisci`**: Unified Polars `LazyFrame` + Parquet analytics API across 6 equal-peer datasources (`SciSciNetV2`, `OpenAlex`, `SemanticScholar`, `PubMed`, `WOS`, `CustomDataset`).

## License

MIT — see [LICENSE](LICENSE).
