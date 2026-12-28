# `parqdiff` — Semantic Diff, Root-Cause Slice Attribution & CI Regression Gate for Parquet

[![CI](https://github.com/systemsinproduction/parqdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/systemsinproduction/parqdiff/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)

**`parqdiff` catches the silent data regressions that `exit 0`, `git diff`, and `assert len(df1) == len(df2)` miss** across `.parquet`, Hive-partitioned directories, GeoParquet, ML `FLOAT[]` embeddings, `.csv`, `.tsv`, `.jsonl`, `.duckdb::table`, and in-memory `pandas` / `polars` / `pyarrow` DataFrames.

- **Try it in 3 seconds (zero config, zero cloud keys):**
  ```bash
  pip install parqdiff
  parqdiff demo --open
  ```
  Needs Python 3.11 or newer; the only dependency is DuckDB (1.3 or newer).
- **Live interactive browser demo (zero network egress):** <https://systemsinproduction.github.io/parqdiff/>

![parqdiff interactive Flexoki HTML diff report](docs/assets/parqdiff-report.png)

---

## How `parqdiff` Compares Honestly

| Capability | `git diff` | `polars` / `pandas` `assert` | `DataComPy v1` (CLI + Python) | `Recce` (dbt) | `DuckDB` one-liner | **`parqdiff`** |
| --- | --- | --- | --- | --- | --- | --- |
| **Native `git diff *.parquet` (+ Git LFS safe)** | No (`Binary files differ`) | No | No | No | No | **Yes (`parqdiff install-git`)** |
| **Out-of-core execution with 1 dep (`duckdb`)** | — | In-RAM | Pandas/Polars/Spark stack | dbt warehouse | Manual SQL | **Yes (`--memory-limit` + temp spill)** |
| **Float tolerances + 64/128-bit exact ints** | No | Manual per-check | Yes (`--abs-tol`, `--rel-tol`) | Profile diff | Manual SQL | **Yes (`--atol`/`--rtol` + exact `INT64`/`INT128`)** |
| **ML `FLOAT[N]` / `DOUBLE[]` embedding tolerance** | No | `polars` only (`abs_tol`) | No | No | Manual lambda | **Yes (elementwise `L∞` + NaN/Inf gate)** |
| **Names `LEFT JOIN` fan-out & `1000×` unit flips** | No | Fails, but does not say which | Row counts only | Manual check | Manual SQL | **Yes (automatic + sparse `p95/stddev` fallback)** |
| **Root-cause slice attribution (Fisher exact + lift)** | No | No | No | No | Manual SQL | **Yes (days, categories, IDs, NULLs & dropped/added rows; Bonferroni `p < 0.001`)** |
| **GeoParquet CRS drift + Hive/Delta safety** | No | No | No | No | Manual | **Yes (CRS gate + Delta/Iceberg fail-closed)** |
| **Zero-egress interactive HTML What-If report** | No | No | Text / JSON | Local server | No | **Yes (single static HTML, exact slider buckets)** |
| **`pytest` plugin + Jupyter `%parqdiff` + GH Action** | No | Manual | Python + CLI | dbt CI | Manual | **Yes (auto-registered `pytest11` + DataFrames)** |

### Benchmarks (Apple M4 Pro, 12 cores, 24 GB, DuckDB `1.5.6`)

Median of five `compare()` runs on an otherwise idle machine. Five workloads are public datasets; the two marked *synthetic* are generated.

| Workload | Rows / Shape | Elapsed | What `parqdiff` Verified |
| --- | --- | ---: | --- |
| **NYC TLC Yellow Taxi** (`2024-01` vs `2024-02`, `100 MB` total) | `2.96M` vs `3.01M` rows × `19` cols | **5.2 s** | Keyless multiset diff, `APPROX_QUANTILE` profiles, null-rate spikes |
| **NYC TLC Yellow Taxi** keyed parity + localized bug | `500k` vs `500k` rows × `20` cols | **1.0 s** | Isolated `payment_type = 2` on `fare_amount` (`100%` of drift, `5.2×` lift) |
| **Wide feature table** (*synthetic*, `150` float features) | `20k` × `152` cols | **2.0 s** | Batched vectorized profiling + chunked join + slice attribution |
| **`DOUBLE[768]` embeddings** (*synthetic*, `1e-7` jitter under `atol=1e-5`) | `1,000` vectors | **0.32 s** | Elementwise `L∞` vector diff (`WITHIN_TOLERANCE`, `0` false drift) |
| **OGC GeoParquet 2.0** (`example.parquet`) | `5` WKB polygons + CRS | **0.02 s** | Extracted `OGC:CRS84` CRS, bbox, geometry types (`IDENTICAL`) |
| **HuggingFace SQuAD** (`STRUCT<VARCHAR[], INT[]>`) | `10,570` nested rows | **0.03 s** | Nested `STRUCT`/`LIST` parity (`IDENTICAL`) |
| **Kaggle Housing CSV ↔ Hive-Partitioned Parquet** | `20,640` rows (`5` partitions) | **0.24 s** | Cross-format CSV vs Hive directory parity (`IDENTICAL`) |

---

## Surfaces & Screenshots

### 1. CLI & Fail-Closed CI Gate

```bash
# Interactive forensic diff (including column subsetting & out-of-core memory cap)
parqdiff prod_features.parquet candidate_features.parquet \
  --key user_id \
  --columns discount_rate,p95_latency_sec,merchant_tier,payment_gateway \
  --atol 1e-6 --rtol 1e-5 \
  --max-null-delta-pct 0.5 \
  --max-zero-delta-pct 5.0 \
  --memory-limit 4GB \
  --check \
  --html-out diff-report.html \
  --md-out pr-summary.md
```

![parqdiff terminal CLI summary](docs/assets/parqdiff-cli.png)

Also supports **Hive-partitioned directories** (`--hive-partitioning auto|true|false`, which ignores `=` in parent folders such as Hydra's `lr=0.001/`), **globs**, **GeoParquet**, **CSV/TSV**, **JSONL**, and **DuckDB tables** (`warehouse.duckdb::mart_orders`).

**Delta Lake and Iceberg:** the folder of such a table also holds the files of deleted and old rows, so `parqdiff` refuses the table folder, folders inside it, and globs over it (`exit 2`). Compare snapshots from Python instead:

```python
import parqdiff
from deltalake import DeltaTable

before = DeltaTable("sales", version=41).to_pyarrow_table()
after = DeltaTable("sales").to_pyarrow_table()   # Iceberg: table.scan().to_arrow()
parqdiff.assert_no_drift(before, after, keys=["order_id"])
```

Every gate can be relaxed or tightened, for example with `--allow-type-change`, `--allow-schema-remove`, `--allow-unit-flip`, `--allow-nan-inf`, `--deny-schema-add`, `--max-row-delta-pct` or `--max-mismatched-pct`. See `parqdiff compare --help` for the full list.

### 2. Native `git diff *.parquet` (Git LFS Safe)

```bash
parqdiff install-git
git diff data/features.parquet
```

Configures a repo-local Git `textconv` driver (`.git/info/attributes` + `.git/config`, or `--gitattributes` for team-shared setup) so `git diff`, `git log -p`, and `git show` render schema, row-count, order-independent `content_digest`, `file_sha256`, null-rate, and quantile diffs cleanly (never silent on single-row edits or column shuffles). Run `parqdiff install-git` again after upgrading, so git drops output cached by the older version. Handles Git LFS pointer stubs gracefully and switches automatically to zero-scan footer mode on `>100 MiB` Parquet files.

![git diff on binary Parquet via parqdiff install-git](docs/assets/parqdiff-gitdiff.png)

### 3. `pytest` Plugin & Zero-Copy DataFrame API

`parqdiff` auto-registers as a `pytest11` plugin (no imports needed) and accepts **file paths OR in-memory `pandas`, `polars`, `pyarrow`, and `duckdb` DataFrames** with zero extra dependencies:

```python
def test_feature_pipeline_parity(parqdiff, tmp_path):
    candidate_df = run_my_pipeline()
    parqdiff.assert_no_drift(
        "tests/golden/features.parquet",
        candidate_df,
        keys=["user_id"],
        ignore_columns=["computed_at"],
        atol=1e-6,
        max_null_delta_pct=0.5,
        max_zero_delta_pct=5.0,
    )
```

A pandas index that carries data (group labels, dates, a named or multi-level index) is compared as columns. A plain row number is not, and neither is an unnamed integer index; for that one the report includes a note.

On failure, `DiffViolationError` (a subclass of `AssertionError`) prints the breached gates, top root-cause slice, and sample `(key, column, baseline -> candidate)` rows directly in the pytest traceback.

### 4. Jupyter / Colab Magic (`%load_ext parqdiff`)

Works on both local paths and in-memory DataFrame variables from your notebook namespace (`%parqdiff df_prod df_cand --key user_id --atol 1e-6`):

![parqdiff Jupyter notebook inline Flexoki card](docs/assets/parqdiff-notebook.png)

### 5. Declarative `.parqdiff.toml` Policy & GitHub Action

```toml
[diff]
keys = ["user_id"]
columns = []
ignore_columns = ["ingested_at"]
atol = 1e-6
rtol = 1e-5
hive_partitioning = "auto"

[gates]
fail_on_drift = true
max_row_delta_pct = 2.0
max_null_delta_pct = 0.5
max_zero_delta_pct = 5.0
max_mismatched_pct = 0.0
max_key_churn_pct = 0.0
deny_schema_remove = true
deny_schema_add = false
deny_type_change = true
deny_duplicate_keys = true
deny_unit_flip = true
deny_nan_inf = true

[output]
sample_limit = 15
redact_samples = false

[runtime]
memory_limit = "4GB"
threads = 4
```

A column name that contains a comma needs double quotes inside the argument: `--ignore-column '"price,eur"'`.

Validate configs fail-closed with `parqdiff validate .parqdiff.toml` (pass `--no-config` for ad-hoc CLI runs).

```yaml
- uses: systemsinproduction/parqdiff@v0.1.0
  with:
    baseline: golden/features.parquet
    candidate: build/features.parquet
    keys: user_id
    atol: '1e-6'
    max-null-delta-pct: '0.5'
    max-zero-delta-pct: '5.0'
    memory-limit: '4GB'
    redact-samples: 'true'
```

The outputs are `verdict`, `gate-passed`, `drifted-rows`, `receipt-sha256` and `html-report`, and a summary is added to the job page. If the data is stored with Git LFS, set `lfs: true` in `actions/checkout`; otherwise only pointer files are present and the step fails with `exit 2`.

---

## How to Read a Result

- **Slices show where the drift is, not why.** `region = 'EU' holds 100% of price drift` is a statistical association (every value passes a Bonferroni-corrected Fisher exact test), not proof of a cause. A second slice is listed only if it still separates drifted rows once the first is known. The report also lists the columns it could not search, such as continuous numbers and free text.
- **A small `--rtol` only covers float noise.** Integers are always exact. Up to `--rtol 1e-4`, the relative tolerance does not apply to decimals either, and in float columns of whole numbers (IDs, counts, epoch seconds) a change of one unit or more is drift. A larger `--rtol` applies to both. Columns that differ within tolerance are labelled `WITHIN_TOLERANCE`, not `IDENTICAL`.
- **From decimal to float, noise passes only with a key.** With `--allow-type-change` and `--key`, a decimal column rewritten as a float may differ by float noise (a relative 1e-12, or `--atol`). Without a key the two values must be equal as doubles, so the same noise fails the gate.
- **Coordinates need a tighter setting.** The default `--rtol 1e-6` accepts moves of about 10 m in latitude and longitude. Tolerances apply to the whole comparison, so compare those columns separately: `--columns lat,lon --rtol 0 --atol 1e-7`.
- **For CSV files, the text in the file is the truth.** `01037` is not `1037`, and a 19-digit ID is not the float that pandas made of it. CSV columns take the types of the other dataset only if nothing is lost; otherwise the type change is reported. An empty field and a NULL are the same thing in a CSV.
- **Pass `--key` when you can.** Without a key, whole rows are matched (within tolerance): the gate still fails when rows differ, but it often cannot tell which column changed (`SAME_STATS`).
- **`--allow-duplicate-keys` still compares those rows.** They cannot be joined one to one, so rows with a duplicate or NULL key are matched as whole rows and must agree.
- **New rows can change null rates.** If you allow new rows with `--max-key-churn-pct`, set `--max-null-delta-pct` as well.
- **`--memory-limit` is DuckDB's limit, not the process's.** Expect a peak of two to three times that value (or more for small limits), and leave room for it in containers.
- **It is not a model-monitoring tool.** It compares two versions of the same data. For distribution drift between time periods (PSI, KS tests), use a tool built for that.

---

## Sandbox Security, PII Redaction & Offline Receipts

- **Zero-egress DuckDB sandbox:** Runs in-memory with `autoload_known_extensions = false`, `preserve_insertion_order = false`, managed temporary spill directory, `TimeZone = 'UTC'`, `allowed_paths` pinned strictly to the resolved local input files, `enable_external_access = false`, and `lock_configuration = true` *before* any `ATTACH` or `VIEW` binds. Remote URIs (`http://`, `s3://`, `gs://`, `hf://`) and Windows UNC shares fail closed (`exit 2`).
- **PII-safe CI logs (`--redact-samples`):** Replaces sample keys, cell values, slice labels, and top categories with per-invocation 256-bit ephemeral HMAC-SHA256 tokens while preserving a deterministic `receipt_sha256`. Minimum, maximum and percentile values are removed, because they are real cell values. Column names, counts, means and file names stay visible.
- **Offline verification receipts (optional compliance):** A receipt is a checksum, not a signature: anyone can edit one and hash it again, so sign it if you need proof of origin. Pass `--receipt-out parqdiff-receipt.json` and verify offline against the dataset files (`parqdiff verify-receipt parqdiff-receipt.json --baseline golden.parquet --candidate build.parquet --require-pass`), optionally pairing with GitHub's `actions/attest-build-provenance` for Sigstore/OIDC provenance.

---

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Clean comparison within configured tolerances (or interactive inspection without `--check`) |
| `1` | Policy regression or drift gate breached (`--check` / `fail_on_drift = true` / invalid receipt) |
| `2` | Nothing was decided about the data: configuration or usage error, missing or unreadable dataset, Delta/Iceberg table folder, Git LFS pointer, out of memory, or an internal error |

---

## License

Apache-2.0 — Copyright 2026 [Systems in Production](https://systemsinproduction.dev).
