# Architecture

## How it fits together

You hand a function a table and the names of the columns it should read. The function narrows that table to the columns it needs, computes, and hands back a Polars frame, or writes one to disk if you passed `output=`. Nothing about your data has to be reshaped first.

Compute lives in two places. Aggregations, joins, and streaming collection are Polars expressions. The graph kernels and the tight numeric loops are Rust, reached through Apache Arrow. You do not choose between them; each function picks the path that fits the work.

```
python/scisci/
  metrics/         one module per indicator family
  networks/        builders.py for graphs, analysis.py for their statistics
  io/tabular.py    table input resolution and output writing
  schema.py        canonical column names and validation
  _bridge.py       Polars and Arrow plumbing
crates/            the Rust kernels (scisci-core)
```

## The I/O contract

**What counts as a table.** A path, a glob, a directory, a list of paths, a `polars.DataFrame`, a `polars.LazyFrame`, a `pyarrow.Table`, a `pyarrow.dataset.Dataset`, or anything pandas or Arrow C stream shaped. Files may be Parquet, Arrow IPC, CSV, TSV, or NDJSON, with gzip accepted on the text formats. Mixing formats inside one input is an error.

**Column names.** Every function names its keyword after the column's role: `paper_col`, `year_col`, `author_col`, `citing_col`, `cited_col`, `field_col`, `source_col`, `citation_col`, `embedding_col`. Names that hold your data are passed through to the output, so a `work_id` column comes back as `work_id`.

**What comes back.** A `LazyFrame` input returns a `LazyFrame`. Everything else collects to a `DataFrame` with the streaming engine. Functions that return more than one frame return a named tuple or a `(frame, meta)` pair.

**Writing files.** `output="out/result.parquet"` writes the result and still returns it. The suffix picks the format: `.csv`, `.tsv`, `.parquet`, `.ipc`, `.ndjson`. Parent directories are created. Nested list, array, and struct columns become JSON strings in the text formats.

**Failures you can catch.** `FileNotFoundError` when a path, directory, or glob matches nothing. `ValueError` for an unknown or mixed format. `SchemaValidationError` naming the missing column and what the table does have. `TypeError` for an input that is not table-shaped at all.

## Where to go next

[`metrics.md`](metrics.md) lists the indicators and their output columns. [`networks.md`](networks.md) covers graph construction and graph statistics. Both pages assume the contract above.
