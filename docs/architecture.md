# Architecture

Contributor notes on repository layout and data flow.

## Repository layout

```text
python/scisci/
  paper.py         paper impact, disruption, and citation trajectory functions
  novelty.py       novelty, interdisciplinarity, and reference distance functions
  author.py        author impact, career dynamics, and pivot functions
  team.py          team, credit, journal, and group impact functions
  networks/        network builders (builders.py) and graph analyzers (analysis.py)
  io/              tabular file scanning and writing (tabular.py; zero-pyarrow Arrow PyCapsule cold-start)
  _bridge.py       Polars/Arrow conversion, ID normalization, ColSpec, and shared join/collection helpers
  _polars.py       slim lazy Polars expression and frame-preservation helpers (delegating shared primitives to _bridge.py)
  schema.py        default column names (Cols) and SchemaValidationError
crates/
  scisci-core/     Rust graph and metric kernels (#![deny(unsafe_code)], internal/{rng,sorted,stats,scratch}, libm)
  scisci-py/       PyO3 + direct Arrow sub-crate bindings exposing scisci._core (#![deny(unsafe_code)], arrow_bridge.rs, domain-split bindings/: common, graph, citation, novelty, diversity, career, embedding)
tests/             Python unit and end-to-end tests
docs/              user documentation
```

## Data flow

1. `io/tabular.py` resolves file paths, globs, directories, and in-memory tables into a Polars `LazyFrame`, duck-typing pandas/PyArrow inputs and converting Arrow tables/batches through Polars' Arrow PyCapsule interface so cold-start imports do not eagerly load `pyarrow`.
2. Each function selects only the columns named by its `*_col` / `ColSpec` arguments using shared resolution, ID-normalization, and join helpers in `_bridge.py`.
3. Pure-Polars functions execute directly on the `LazyFrame` via `_polars.py` (collecting with the streaming engine when the input is not a `LazyFrame`). Rust-backed functions collect the selected columns, pass Arrow buffers across the C Data Interface to `scisci._core` through `crates/scisci-py` (`arrow_bridge.rs` and domain-split `bindings/`), and wrap the returned Arrow table as a Polars `DataFrame`.
4. `finalize_output` writes the result table to `output` (when given) in the format implied by the file suffix and converts Polars results back to `pandas.DataFrame` when a pandas input is passed.

## Local development

```bash
maturin develop --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
ruff check python tests
ruff format --check python tests
mypy
pytest -W error
```
