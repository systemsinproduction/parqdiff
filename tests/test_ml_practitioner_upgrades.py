"""Tests verifying all Lead ML Engineer / Data Scientist practitioner upgrades."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.policy import DiffViolationError, ParqDiffConfigError, PolicyConfig
from parqdiff.receipt import verify_receipt_dict
from parqdiff.reports import render_html, render_profile_textconv


def _write_sql_parquet(path: Path, sql_select: str) -> None:
    con = duckdb.connect(":memory:")
    try:
        lit = "'" + str(path.resolve()).replace("'", "''") + "'"
        con.execute(f"COPY ({sql_select}) TO {lit} (FORMAT PARQUET)")
    finally:
        con.close()


def test_ml_embeddings_float_arrays_fixed_and_variable_tolerance_diff(tmp_path: Path) -> None:
    """ML embeddings (FLOAT[3], DOUBLE[], VARCHAR[], DECIMAL[]) must never crash & honor --atol."""
    p1 = tmp_path / "emb1.parquet"
    p2 = tmp_path / "emb2.parquet"
    p3 = tmp_path / "emb3.parquet"

    _write_sql_parquet(
        p1,
        "SELECT 1 AS id, [1.0, 2.0, 3.0]::FLOAT[3] AS emb_fix, "
        "[0.1, 0.2]::DOUBLE[] AS emb_var, ['ml', 'ops']::VARCHAR[] AS tags, "
        "[1.25::DECIMAL(10,2)] AS decs",
    )
    # 1e-7 float32 jitter -> passes under atol=1e-5, fails under atol=0!
    _write_sql_parquet(
        p2,
        "SELECT 1 AS id, [1.0000001, 2.0, 3.0]::FLOAT[3] AS emb_fix, "
        "[0.1 + 1e-7, 0.2]::DOUBLE[] AS emb_var, ['ml', 'ops']::VARCHAR[] AS tags, "
        "[1.25::DECIMAL(10,2)] AS decs",
    )
    # Large drift + NaN injection in candidate embedding
    _write_sql_parquet(
        p3,
        "SELECT 1 AS id, [1.5, 2.0, 'NaN'::FLOAT]::FLOAT[3] AS emb_fix, "
        "[0.1, 0.9]::DOUBLE[] AS emb_var, ['ml', 'ops']::VARCHAR[] AS tags, "
        "[1.25::DECIMAL(10,2)] AS decs",
    )

    rep_ok = parqdiff.assert_no_drift(p1, p2, keys=["id"], atol=1e-5, rtol=1e-5)
    assert rep_ok["verdict"] == "WITHIN_TOLERANCE"
    cols_ok = {c["name"]: c for c in rep_ok["columns"]}
    assert cols_ok["emb_fix"]["baseline_profile"]["family"] == "vector"
    assert cols_ok["emb_fix"]["baseline_profile"]["min_dim"] == 3
    assert cols_ok["emb_fix"]["mismatched_rows"] == 0
    assert cols_ok["emb_fix"]["tol_mismatch_pcts"]["1e-4"] == 0.0
    assert cols_ok["emb_fix"]["tol_mismatch_pcts"]["0"] == 100.0
    assert cols_ok["tags"]["baseline_profile"]["family"] == "complex"

    rep_bad = parqdiff.compare(p1, p3, PolicyConfig(keys=("id",), atol=1e-5))
    codes = {v["code"] for v in rep_bad["violations"]}
    assert "VALUE_DRIFT_EXCEEDED" in codes
    assert "NAN_INF_INJECTED" in codes
    assert "dim=3" in rep_bad["sample_mismatches"][0]["baseline"]


def test_delta_iceberg_fail_closed_and_ancestor_hive_no_phantom_column(tmp_path: Path) -> None:
    """Delta Lake / Iceberg dirs fail closed; ancestor `exp=v1/` never creates phantom Hive cols."""
    # 1. Delta Lake table directory fails closed
    delta_dir = tmp_path / "delta_tbl"
    (delta_dir / "_delta_log").mkdir(parents=True)
    _write_sql_parquet(delta_dir / "part-0.parquet", "SELECT 1 AS id")
    _write_sql_parquet(delta_dir / "_delta_log" / "0000.checkpoint.parquet", "SELECT 99 AS txn")
    with pytest.raises(ParqDiffConfigError, match="Delta Lake"):
        parqdiff.compare(delta_dir, delta_dir)

    # 2. Apache Iceberg table directory fails closed
    ice_dir = tmp_path / "iceberg_tbl"
    (ice_dir / "metadata").mkdir(parents=True)
    (ice_dir / "data").mkdir(parents=True)
    (ice_dir / "metadata" / "v1.metadata.json").write_text("{}", encoding="utf-8")
    _write_sql_parquet(ice_dir / "data" / "000.parquet", "SELECT 1 AS id")
    with pytest.raises(ParqDiffConfigError, match="Apache Iceberg"):
        parqdiff.compare(ice_dir, ice_dir)

    # 3. Ancestor Hydra/MLflow directory with `=` (`lr=0.001/` vs `lr=0.01/`) must NOT inject phantom `lr` column!
    d1 = tmp_path / "lr=0.001"
    d2 = tmp_path / "lr=0.01"
    d1.mkdir()
    d2.mkdir()
    _write_sql_parquet(d1 / "out.parquet", "SELECT 1 AS id, 10.0 AS score")
    _write_sql_parquet(d2 / "out.parquet", "SELECT 1 AS id, 10.0 AS score")
    rep_single = parqdiff.assert_no_drift(d1 / "out.parquet", d2 / "out.parquet", keys=["id"])
    assert rep_single["verdict"] == "IDENTICAL"
    assert [c["name"] for c in rep_single["columns"]] == ["id", "score"]

    # 4. Internal Hive partition inside ancestor `exp=a/` keeps internal `region` col and strips ancestor `exp`!
    h1 = tmp_path / "exp=a" / "dataset" / "region=IN"
    h2 = tmp_path / "exp=b" / "dataset" / "region=IN"
    h1.mkdir(parents=True)
    h2.mkdir(parents=True)
    _write_sql_parquet(h1 / "part-0.parquet", "SELECT 1 AS id, 5.0 AS val")
    _write_sql_parquet(h2 / "part-0.parquet", "SELECT 1 AS id, 5.0 AS val")
    rep_hive = parqdiff.assert_no_drift(tmp_path / "exp=a" / "dataset", tmp_path / "exp=b" / "dataset", keys=["id"])
    assert rep_hive["verdict"] == "IDENTICAL"
    assert sorted(c["name"] for c in rep_hive["columns"]) == ["id", "region", "val"]


def test_nan_inf_gate_zero_inflation_sparse_unit_flip_and_exact_whatif_buckets(tmp_path: Path) -> None:
    """Verify NaN/Inf gate, zero-rate spike gate, sparse p50=0 unit flip, and exact tol_mismatch_pcts."""
    b = tmp_path / "b.parquet"
    c = tmp_path / "c.parquet"
    # 70% zeros -> p50 == 0.0, yet p95 & stddev jump 1000x; plus zero inflation on `z_col`, NaN on `f_col`, 1e-11 on `jit`
    _write_sql_parquet(
        b,
        "SELECT i AS id, "
        "CASE WHEN i <= 70 THEN 0.0 ELSE CAST(i AS DOUBLE) END AS sparse_sec, "
        "CASE WHEN i <= 10 THEN 0.0 ELSE CAST(i AS DOUBLE) END AS z_col, "
        "CAST(i AS DOUBLE) AS f_col, "
        "CAST(1.0 AS DOUBLE) AS jit "
        "FROM generate_series(1, 100) t(i)",
    )
    _write_sql_parquet(
        c,
        "SELECT i AS id, "
        "CASE WHEN i <= 70 THEN 0.0 ELSE CAST(i * 1000.0 AS DOUBLE) END AS sparse_sec, "
        "CASE WHEN i <= 40 THEN 0.0 ELSE CAST(i AS DOUBLE) END AS z_col, "
        "CASE WHEN i = 1 THEN CAST('NaN' AS DOUBLE) ELSE CAST(i AS DOUBLE) END AS f_col, "
        "CAST(1.0 + 1e-11 AS DOUBLE) AS jit "
        "FROM generate_series(1, 100) t(i)",
    )

    rep = parqdiff.compare(
        b,
        c,
        PolicyConfig(keys=("id",), atol=1e-6, max_zero_delta_pct=5.0, max_mismatched_pct=5.0),
    )
    codes = {v["code"] for v in rep["violations"]}
    assert "UNIT_SCALE_FLIP" in codes
    assert "ZERO_RATE_SPIKE" in codes
    assert "NAN_INF_INJECTED" in codes

    # Exact HTML What-If bucket on `jit` (1e-11 noise): MUST be 0.0% at 1e-9 (no false block!) and 100% at 0
    cols = {x["name"]: x for x in rep["columns"]}
    assert cols["jit"]["tol_mismatch_pcts"]["1e-9"] == 0.0
    assert cols["jit"]["tol_mismatch_pcts"]["0"] == 100.0
    assert cols["z_col"]["zero_delta_pp"] == pytest.approx(30.0, abs=0.1)


def test_columns_subset_no_config_unknown_ignore_and_keyless_no_bogus_key_churn(tmp_path: Path) -> None:
    """Verify --columns, --no-config, unknown --ignore-column warning, and no KEY_CHURN in keyless mode."""
    p1 = tmp_path / "w1.parquet"
    p2 = tmp_path / "w2.parquet"
    _write_sql_parquet(p1, "SELECT i AS id, i * 1.0 AS a, i * 2.0 AS b FROM generate_series(1, 10) t(i)")
    _write_sql_parquet(p2, "SELECT i AS id, i * 1.0 AS a, i * 9.0 AS b FROM generate_series(1, 10) t(i)")

    # --columns a skips drifted column b cleanly
    rep_sub = parqdiff.assert_no_drift(p1, p2, keys=["id"], columns=["a"], ignore_columns=["typo_col"])
    assert rep_sub["gate_passed"] is True
    assert any(w["code"] == "IGNORED_COLUMN_NOT_FOUND" for w in rep_sub["warnings"])

    # Keyless mode must NOT fire KEY_CHURN_EXCEEDED even when rows differ!
    rep_keyless = parqdiff.compare(p1, p2, PolicyConfig(max_mismatched_pct=0.0))
    codes = {v["code"] for v in rep_keyless["violations"]}
    assert "VALUE_DRIFT_EXCEEDED" in codes
    assert "KEY_CHURN_EXCEEDED" not in codes

    # --no-config ignores broken/unrelated .parqdiff.toml in cwd via CLI
    assert main([str(p1), str(p2), "--key", "id", "--columns", "a", "--no-config", "--check", "--quiet"]) == 0


def test_100pct_duplicate_keys_never_marks_columns_identical_and_error_shows_samples(tmp_path: Path) -> None:
    """100% duplicated keys never mark a changed column IDENTICAL; DiffViolationError shows samples."""
    p1 = tmp_path / "dup1.parquet"
    p2 = tmp_path / "dup2.parquet"
    _write_sql_parquet(p1, "SELECT 1 AS id, 10.0 AS v UNION ALL SELECT 1, 10.0")
    _write_sql_parquet(p2, "SELECT 1 AS id, 99.0 AS v UNION ALL SELECT 1, 99.0")
    rep_dup = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",)))
    cols = {c["name"]: c for c in rep_dup["columns"]}
    # No row can be joined 1:1, so the rows are compared as a whole and the change is found.
    assert cols["v"]["status"] == "DRIFTED"
    assert rep_dup["key_integrity"]["excluded_rows_differing"] == 2
    assert "DUPLICATE_OR_NULL_KEYS" in {v["code"] for v in rep_dup["violations"]}

    # Sample mismatches appear in DiffViolationError traceback message
    s1 = tmp_path / "s1.parquet"
    s2 = tmp_path / "s2.parquet"
    _write_sql_parquet(s1, "SELECT 42 AS id, 10.0 AS v")
    _write_sql_parquet(s2, "SELECT 42 AS id, 99.0 AS v")
    with pytest.raises(DiffViolationError, match="Sample mismatches:") as excinfo:
        parqdiff.assert_no_drift(s1, s2, keys=["id"])
    assert "key='42'" in str(excinfo.value)


def test_in_memory_dataframe_duckdb_relation_and_jupyter_user_ns(tmp_path: Path) -> None:
    """Zero-dep in-memory DataFrame/Relation compare + valid deterministic receipt + %parqdiff user_ns."""
    con = duckdb.connect(":memory:")
    try:
        rel_a = con.sql("SELECT 1 AS id, CAST(10.0 AS DOUBLE) AS score UNION ALL SELECT 2, CAST(20.0 AS DOUBLE)")
        rel_b = con.sql("SELECT 1 AS id, CAST(10.0 AS DOUBLE) AS score UNION ALL SELECT 2, CAST(20.0000001 AS DOUBLE)")
        rep = parqdiff.assert_no_drift(rel_a, rel_b, keys=["id"], atol=1e-5)
        assert rep["verdict"] == "WITHIN_TOLERANCE"
        ok, _ = verify_receipt_dict(rep["receipt"], require_gate_passed=True)
        assert ok is True

        # Jupyter %parqdiff resolves variable names from ipython.user_ns cleanly
        registered = {}

        class _FakeIPython:
            user_ns = {"df_old": rel_a, "df_new": rel_b}

            def register_magic_function(self, fn, magic_kind: str, magic_name: str) -> None:
                registered[f"{magic_kind}:{magic_name}"] = fn

        parqdiff.load_ipython_extension(_FakeIPython())
        rep_j = registered["line:parqdiff"]("df_old df_new --key id --atol 1e-5")
        assert rep_j is not None
        assert rep_j["verdict"] == "WITHIN_TOLERANCE"
        # Bad flag prints clean error instead of raising SystemExit
        assert registered["line:parqdiff"]("--nonexistent-flag") is None
    finally:
        con.close()


def test_git_lfs_pointer_textconv_and_memory_limit_threads(tmp_path: Path) -> None:
    """Git LFS pointer stubs render cleanly in textconv; --memory-limit and --threads work fail-closed."""
    lfs_file = tmp_path / "model_features.parquet"
    lfs_file.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
        "size 524288000\n",
        encoding="utf-8",
    )
    prof = parqdiff.profile(lfs_file)
    assert prof["format"] == "git-lfs"
    tc = render_profile_textconv(prof)
    assert "format=git-lfs" in tc
    assert "524,288,000 bytes" in tc
    assert main(["textconv", str(lfs_file)]) == 0

    # --memory-limit & --threads validation + execution
    p1 = tmp_path / "m1.parquet"
    _write_sql_parquet(p1, "SELECT 1 AS id, 2.0 AS x")
    assert main([str(p1), str(p1), "--key", "id", "--memory-limit", "1GB", "--threads", "2", "--check", "--quiet"]) == 0
    assert main([str(p1), str(p1), "--memory-limit", "DROP TABLE", "--quiet"]) == 2

    # Unpulled Git LFS pointer on .csv MUST fail closed in compare() (not parse as a 2-row CSV!)
    lfs_csv = tmp_path / "features.csv"
    lfs_csv.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
        "size 123456\n",
        encoding="utf-8",
    )
    assert main([str(lfs_csv), str(lfs_csv), "--quiet"]) == 2

    # Hyphenated internal Hive partition key (`event-date=2026-01-01`) preserved cleanly
    h_hy = tmp_path / "exp=a" / "ds" / "event-date=2026-01-01"
    h_hy.mkdir(parents=True)
    _write_sql_parquet(h_hy / "part-0.parquet", "SELECT 1 AS id, 5.0 AS val")
    rep_hy = parqdiff.assert_no_drift(tmp_path / "exp=a" / "ds", tmp_path / "exp=a" / "ds", keys=["id"])
    assert "event-date" in [c["name"] for c in rep_hy["columns"]]
    assert "exp" not in [c["name"] for c in rep_hy["columns"]]

    # >200k-row shuffled keyless identical tables MUST stay IDENTICAL (no APPROX_QUANTILE false drift)
    big_a = tmp_path / "big_a.parquet"
    big_b = tmp_path / "big_b.parquet"
    _write_sql_parquet(big_a, "SELECT i AS id, CAST(i AS DOUBLE) AS v FROM generate_series(1, 210000) t(i) ORDER BY i ASC")
    _write_sql_parquet(big_b, "SELECT i AS id, CAST(i AS DOUBLE) AS v FROM generate_series(1, 210000) t(i) ORDER BY i DESC")
    rep_big = parqdiff.assert_no_drift(big_a, big_b)
    assert rep_big["verdict"] == "IDENTICAL"

    # Empty-string "" spike surfaced in empty_delta_pp & terminal/HTML notes + partial fan-out exclusion note
    e1 = tmp_path / "e1.parquet"
    e2 = tmp_path / "e2.parquet"
    _write_sql_parquet(
        e1,
        "SELECT i AS id, 'ok' AS note FROM generate_series(1, 20) t(i)",
    )
    _write_sql_parquet(
        e2,
        "SELECT i AS id, CASE WHEN i <= 10 THEN '' ELSE 'ok' END AS note FROM generate_series(1, 20) t(i) "
        "UNION ALL SELECT 1 AS id, 'ok' AS note",
    )
    rep_e = parqdiff.compare(e1, e2, PolicyConfig(keys=("id",)))
    cols_e = {c["name"]: c for c in rep_e["columns"]}
    assert cols_e["note"]["empty_delta_pp"] > 40.0
    from parqdiff.reports import render_terminal
    term_e = render_terminal(rep_e)
    assert 'empty ""' in term_e
    assert "ambiguous" in term_e and "excluded from 1:1" in term_e
    assert "empty" in render_html(rep_e)
