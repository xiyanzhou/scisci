# scisci

High-performance, low-memory Science of Science analytics library powered by Rust, Apache Arrow, and Polars.

## Architecture

- **`crates/scisci-core`**: Minimal-dependency pure Rust computation engine (compact `u32` ID interner, CSR/CSC citation and bipartite graphs, and scientometric algorithms).
- **`crates/scisci-py`**: Zero-copy PyO3 (`abi3-py311`) + Arrow C Data Interface (`pyo3-arrow`) Python bindings.
- **`python/scisci`**: General-purpose, datasource-agnostic `Dataset` & `TableSpec` built on lazy streaming Polars (`LazyFrame`), composable `Filter` pushdown, and canonical schemas.

## License

MIT — see [LICENSE](LICENSE).
