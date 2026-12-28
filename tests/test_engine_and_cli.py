"""Core functional, multi-format, CLI, git-diff, pytest11, and Jupyter tests for parqdiff."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.demo import generate_demo_files


def _write_sql_parquet(path: Path, sql_select: str) -> None:
    con = duckdb.connect(":memory:")
    try:
        lit = "'" + str(path.resolve()).replace("'", "''") + "'"
        con.execute(f"COPY ({sql_select}) TO {lit} (FORMAT PARQUET)")
    finally:
        con.close()


def test_demo_detects_all_five_silent_pipeline_bugs(tmp_path: Path) -> None:
    html_out = tmp_path / "demo.html"
    json_out = tmp_path / "demo.json"
    rec_out = tmp_path / "receipt.json"

    rc = main(
        [
            "demo",
            "--out-dir",
            str(tmp_path / "data"),
            "--html-out",
            str(html_out),
            "--json-out",
            str(json_out),
            "--receipt-out",
            str(rec_out),
        ]
    )
    assert rc == 0
    assert html_out.is_file()
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["verdict"] == "DRIFT_DETECTED"
    assert report["gate_passed"] is False

    codes = {v["code"] for v in report["violations"]}
    assert "SCHEMA_COLUMN_REMOVED" in codes
    assert "SCHEMA_INCOMPATIBLE_TYPE_CHANGED" in codes
    assert "DUPLICATE_OR_NULL_KEYS" in codes
    assert "NULL_RATE_SPIKE" in codes
    assert "UNIT_SCALE_FLIP" in codes
    assert "VALUE_DRIFT_EXCEEDED" in codes

    # Verify benign 1e-11 jitter on embedding_l2_norm passed under atol=1e-6!
    cols_by_name = {c["name"]: c for c in report["columns"]}
    assert cols_by_name["embedding_l2_norm"]["status"] == "WITHIN_TOLERANCE"  # 1e-11 jitter
    assert cols_by_name["embedding_l2_norm"]["mismatched_rows"] == 0

    # Verify root-cause slice attribution isolated payment_gateway = 'apac_v2'
    assert len(report["root_cause_slices"]) >= 1
    top_slice = report["root_cause_slices"][0]
    assert top_slice["column"] == "payment_gateway"
    assert top_slice["value"] == "apac_v2"
    assert top_slice["share_of_all_drift_pct"] > 90.0
    assert top_slice["lift"] > 4.0

    # Verify receipt integrity passes, and --require-pass exits 1 because gate_passed is False
    assert (
        main(
            [
                "verify-receipt",
                str(rec_out),
                "--baseline",
                str(tmp_path / "data" / "prod_features.parquet"),
                "--candidate",
                str(tmp_path / "data" / "candidate_features.parquet"),
            ]
        )
        == 0
    )
    assert main(["verify-receipt", str(rec_out), "--require-pass"]) == 1


def test_order_shuffled_parquet_is_identical_keyed_and_keyless(tmp_path: Path) -> None:
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    _write_sql_parquet(
        p1,
        "SELECT i AS id, 'tier_' || CAST(i % 3 AS VARCHAR) AS tier, i * 1.25 AS amt "
        "FROM generate_series(1, 500) AS t(i) ORDER BY i ASC",
    )
    _write_sql_parquet(
        p2,
        "SELECT i AS id, 'tier_' || CAST(i % 3 AS VARCHAR) AS tier, i * 1.25 AS amt "
        "FROM generate_series(1, 500) AS t(i) ORDER BY hash(i) DESC",
    )

    rep_keyed = parqdiff.compare(
        p1, p2, parqdiff.PolicyConfig(keys=("id",), atol=0.0, rtol=0.0, fail_on_drift=True)
    )
    assert rep_keyed["verdict"] == "IDENTICAL"
    assert rep_keyed["gate_passed"] is True
    assert rep_keyed["summary"]["drifted_rows"] == 0

    rep_keyless = parqdiff.compare(
        p1, p2, parqdiff.PolicyConfig(atol=0.0, rtol=0.0, fail_on_drift=True)
    )
    assert rep_keyless["verdict"] == "IDENTICAL"
    assert rep_keyless["key_integrity"]["suggested_keys"] == ["id"]


def test_shorthand_cli_check_exit_codes_and_outputs(tmp_path: Path) -> None:
    base_p, cand_p = generate_demo_files(tmp_path)
    md_out = tmp_path / "pr.md"
    rec_out = tmp_path / "rec.json"

    # Without --check, exits 0 even on drift
    rc_audit = main([str(base_p), str(cand_p), "--key", "user_id", "--quiet"])
    assert rc_audit == 0

    # With --check, exits 1 on drift
    rc_gate = main(
        [
            str(base_p),
            str(cand_p),
            "--key",
            "user_id",
            "--check",
            "--md-out",
            str(md_out),
            "--receipt-out",
            str(rec_out),
            "--quiet",
        ]
    )
    assert rc_gate == 1
    assert "Root-Cause Slice Attribution" in md_out.read_text(encoding="utf-8")

    # Identical comparison with --check + --require-pass receipt exits 0
    clean_rec = tmp_path / "clean_rec.json"
    assert (
        main(
            [
                str(base_p),
                str(base_p),
                "--key",
                "user_id",
                "--check",
                "--receipt-out",
                str(clean_rec),
                "--quiet",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "verify-receipt",
                str(clean_rec),
                "--baseline",
                str(base_p),
                "--candidate",
                str(base_p),
                "--require-pass",
            ]
        )
        == 0
    )


def test_multi_format_csv_jsonl_partitioned_dir_and_duckdb_table(tmp_path: Path) -> None:
    # 1. CSV vs JSONL cross-format comparison!
    csv_p = tmp_path / "base.csv"
    jsonl_p = tmp_path / "cand.jsonl"
    csv_p.write_text("id,region,score\n1,IN,10.5\n2,US,20.0\n3,DE,30.25\n", encoding="utf-8")
    jsonl_p.write_text(
        '{"id": 1, "region": "IN", "score": 10.5}\n'
        '{"id": 2, "region": "US", "score": 20.0000001}\n'
        '{"id": 3, "region": "DE", "score": 30.25}\n',
        encoding="utf-8",
    )
    rep_cross = parqdiff.assert_no_drift(csv_p, jsonl_p, keys=["id"], atol=1e-5)
    assert rep_cross["verdict"] == "WITHIN_TOLERANCE"

    # 2. Partitioned Parquet directory vs DuckDB database::table
    part_dir = tmp_path / "partitioned"
    (part_dir / "p1").mkdir(parents=True)
    (part_dir / "p2").mkdir(parents=True)
    _write_sql_parquet(part_dir / "p1" / "part-0.parquet", "SELECT 1 AS id, 'alpha' AS tag")
    _write_sql_parquet(part_dir / "p2" / "part-1.parquet", "SELECT 2 AS id, 'beta' AS tag")

    db_path = tmp_path / "store.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE TABLE items AS SELECT 1 AS id, 'alpha' AS tag UNION ALL SELECT 2, 'beta'")
    finally:
        con.close()

    rep_db = parqdiff.assert_no_drift(part_dir, f"{db_path}::items", keys=["id"], atol=0.0, rtol=0.0)
    assert rep_db["verdict"] == "IDENTICAL"


def test_git_diff_integration_end_to_end(tmp_path: Path) -> None:
    if not shutil.which("git"):
        pytest.skip("git not available")

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)

    pq_file = repo / "metrics.parquet"
    _write_sql_parquet(
        pq_file,
        "SELECT i AS id, CAST(i * 10 AS DOUBLE) AS revenue FROM generate_series(1, 50) AS t(i)",
    )
    subprocess.run(["git", "-C", str(repo), "add", "metrics.parquet"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "baseline"], check=True, capture_output=True)

    assert main(["install-git", "--repo", str(repo)]) == 0

    # Modify the Parquet file with more rows and shifted revenue
    _write_sql_parquet(
        pq_file,
        "SELECT i AS id, CAST(i * 100 AS DOUBLE) AS revenue FROM generate_series(1, 60) AS t(i)",
    )
    diff_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "metrics.parquet"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "-rows=50 | columns=2" in diff_proc.stdout
    assert "+rows=60 | columns=2" in diff_proc.stdout
    assert "revenue: DOUBLE" in diff_proc.stdout


def test_pytest_fixture_and_jupyter_magic(parqdiff: Any, tmp_path: Path) -> None:
    p1 = tmp_path / "f1.parquet"
    p2 = tmp_path / "f2.parquet"
    _write_sql_parquet(p1, "SELECT 1 AS k, 10.0 AS v UNION ALL SELECT 2, 20.0")
    _write_sql_parquet(p2, "SELECT 1 AS k, 10.0 AS v UNION ALL SELECT 2, 99.0")

    parqdiff.assert_no_drift(p1, p1, keys=["k"])
    with pytest.raises(Exception, match="VALUE_DRIFT_EXCEEDED"):
        parqdiff.assert_no_drift(p1, p2, keys=["k"])

    # Test Jupyter %load_ext parqdiff without IPython installed
    registered: dict[str, Any] = {}

    class _FakeIPython:
        def register_magic_function(self, fn: Any, magic_kind: str, magic_name: str) -> None:
            registered[f"{magic_kind}:{magic_name}"] = fn

    from parqdiff.jupyter import _render_notebook_card, load_ipython_extension

    load_ipython_extension(_FakeIPython())
    assert "line:parqdiff" in registered
    rep = registered["line:parqdiff"](f'"{p1}" "{p2}" --key k')
    assert rep["verdict"] == "DRIFT_DETECTED"
    card_html = _render_notebook_card(rep)
    assert "DRIFT_DETECTED" in card_html
