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
  io/              tabular file scanning and writing (tabular.py)
  _bridge.py       Polars and Arrow conversion helpers
  _polars.py       shared Polars expression helpers
  schema.py        default column names (Cols) and SchemaValidationError
crates/
  scisci-core/     Rust graph and metric kernels
  scisci-py/       PyO3 and Arrow bindings exposing scisci._core
tests/             Python unit and end-to-end tests
docs/              user documentation
```

## Data flow

1. `io/tabular.py` resolves file paths, globs, directories, and in-memory tables into a Polars `LazyFrame`.
2. Each function selects only the columns named by its `*_col` arguments.
3. Polars-based functions execute directly on the `LazyFrame` (collecting with the streaming engine when the input is not a `LazyFrame`). Rust-backed functions collect the selected columns, pass Arrow buffers to `scisci._core` through `crates/scisci-py`, and wrap the returned Arrow table as a Polars `DataFrame`.
4. `finalize_output` writes the result table to `output` (when given) in the format implied by the file suffix and converts Polars results back to `pandas.DataFrame` when a pandas input is passed.

## Local development

```bash
maturin develop --release
cargo test --workspace
pytest -W error
```
