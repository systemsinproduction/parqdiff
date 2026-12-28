# `parqdiff` — Semantic Diff, Root-Cause Slice Attribution & CI Regression Gate for Parquet

[![CI](https://github.com/systemsinproduction/parqdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/systemsinproduction/parqdiff/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)

**`parqdiff` catches the silent data regressions that `exit 0`, `git diff`, and `assert len(df1) == len(df2)` miss** across `.parquet` files, partitioned directories, GeoParquet, `.csv`, `.tsv`, `.jsonl`, and `.duckdb` tables.

- **Try it in 3 seconds (zero config, zero cloud keys):**
  ```bash
  pip install parqdiff
  parqdiff demo --open
  ```
- **Live interactive browser demo (zero network egress):** <https://systemsinproduction.github.io/parqdiff/>

---

## Why `parqdiff`?

When a SQL, Spark, Polars, or Pandas pipeline refactor breaks downstream ML models or financial tables, the pipeline almost always **exits `0`**:

| Tool / Check | Reads Binary `.parquet` | Order-Independent + Float Tolerance | Catches `LEFT JOIN` Key Fan-Out | Catches Null Spikes & `1000×` Unit Flips | Explains *Which Slice* Broke | Out-of-Core on 50M+ Rows |
| --- | --- | --- | --- | --- | --- | --- |
| **`git diff`** | No (`Binary files differ`) | No | No | No | No | — |
| **`df1.equals(df2)`** | Via code only | Fragile on sort order | No | No | No (prints `False`) | Crashes RAM |
| **`row_count` + `schema` check** | Header only | Ignores cell values | **No** (`+3%` dup / `-3%` drop ties!) | **No** | No | Yes |
| **CSV diff CLIs (`csv-diff`)** | **No** (CSV/JSON only) | No `--atol`/`--rtol` | Basic | No | No | Crashes RAM |
| **`parqdiff`** | **Yes** (+ `git diff *.parquet`) | **Yes** (`--atol` / `--rtol` + 64-bit exact ints) | **Yes** (1:1 vs fan-out ratio) | **Yes** (`pp` + scale detector) | **Yes** (lift & coverage) | **Yes** (1 dep: `duckdb`) |

### Minimal Footprint & Fail-Closed Sandbox

- **Single runtime dependency:** `duckdb` (`0` transitive sub-dependencies, out-of-core C++ execution on multi-GB Parquet files).
- **Zero servers, zero telemetry, zero network egress:** DuckDB runs in-memory with `autoload_known_extensions = false`, `allowed_paths` locked strictly to the resolved local input files, `enable_external_access = false`, and `lock_configuration = true`. Remote URIs (`http://`, `s3://`, `gs://`, `hf://`) are rejected fail-closed.

---

## Quick Start

### 1. Compare Two Parquet Files (CLI)

```bash
# Interactive forensic diff
parqdiff prod_features.parquet candidate_features.parquet --key user_id

# Fail-closed CI gate + interactive HTML report + SHA-256 verification receipt
parqdiff prod_features.parquet candidate_features.parquet \
  --key user_id \
  --ignore-column updated_at \
  --atol 1e-6 --rtol 1e-5 \
  --max-null-delta-pct 0.5 \
  --check \
  --html-out diff-report.html \
  --md-out pr-summary.md \
  --receipt-out diff-receipt.json
```

Also works across **partitioned Parquet directories** (`parqdiff data/v1/ data/v2/ --key id`), **globs** (`"out/part-*.parquet"`), **GeoParquet** (automatically checks `"geo"` CRS drift), **CSV/TSV**, **JSONL**, and **DuckDB tables** (`warehouse.duckdb::mart_orders`).

### 2. Make `git diff *.parquet` Work Natively in Any Repo

```bash
parqdiff install-git
git diff data/prod_features.parquet
```

Configures a repo-local Git `textconv` driver (`.git/info/attributes` + `.git/config`, or `--gitattributes` for team-shared setup) so `git diff`, `git log -p`, and `git show` print clean schema, row-count, null-rate, and quantile diffs on `.parquet` and `.geoparquet` files.

### 3. `pytest` Fixture & Python API

`parqdiff` auto-registers as a `pytest11` plugin (no imports needed in test files):

```python
def test_feature_pipeline_parity(parqdiff, tmp_path):
    candidate = run_my_pipeline(out=tmp_path / "features.parquet")
    parqdiff.assert_no_drift(
        "tests/golden/features.parquet",
        candidate,
        keys=["user_id"],
        ignore_columns=["computed_at"],
        atol=1e-6,
        max_null_delta_pct=0.5,
    )
```

Or directly in Python:

```python
import parqdiff

report = parqdiff.compare("old.parquet", "new.parquet", parqdiff.PolicyConfig(keys=("user_id",), atol=1e-6))
print(report["verdict"], report["root_cause_slices"])
```

### 4. Jupyter / Colab Notebook Magic

```python
%load_ext parqdiff
%parqdiff prod_features.parquet candidate_features.parquet --key user_id --atol 1e-6
```

Renders a zero-egress inline Flexoki summary card directly below the notebook cell.

### 5. Declarative `.parqdiff.toml` Policy

```toml
[diff]
keys = ["user_id"]
ignore_columns = ["ingested_at"]
atol = 1e-6
rtol = 1e-5

[gates]
fail_on_drift = true
max_row_delta_pct = 2.0
max_null_delta_pct = 0.5
max_mismatched_pct = 0.0
max_key_churn_pct = 0.0
deny_schema_remove = true
deny_schema_add = false
deny_type_change = true
deny_duplicate_keys = true
deny_unit_flip = true

[output]
sample_limit = 15
redact_samples = false
```

Validate your config fail-closed in CI (`parqdiff validate .parqdiff.toml`).

### 6. GitHub Actions + Cryptographic Provenance Attestation

```yaml
- uses: systemsinproduction/parqdiff@v0.1.0
  with:
    baseline: golden/features.parquet
    candidate: build/features.parquet
    keys: user_id
    atol: '1e-6'
    max-null-delta-pct: '0.5'
    redact-samples: 'true'
    receipt-out: parqdiff-receipt.json

# Optional: bind the deterministic SHA-256 receipt to a Sigstore/OIDC build attestation
- uses: actions/attest-build-provenance@v2
  with:
    subject-path: parqdiff-receipt.json
```

Verify any receipt offline against the actual dataset files:

```bash
parqdiff verify-receipt parqdiff-receipt.json \
  --baseline golden/features.parquet \
  --candidate build/features.parquet \
  --require-pass
```

---

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Clean comparison, within configured tolerances (or interactive inspection without `--check`) |
| `1` | Policy regression or drift gate breached (`--check` / `fail_on_drift = true` / invalid receipt) |
| `2` | Fail-closed configuration, missing/unreadable dataset, or usage error |

---

## License

Apache-2.0 — Copyright 2026 [Systems in Production](https://systemsinproduction.dev).
