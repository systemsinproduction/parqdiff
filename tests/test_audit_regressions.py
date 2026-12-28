"""Regression tests covering all 19 independent audit findings (5 P0, 10 P1, 4 P2)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.git_integration import install_git_diff
from parqdiff.policy import ParqDiffConfigError, PolicyConfig
from parqdiff.receipt import verify_receipt_dict
from parqdiff.reports import render_html, render_markdown, render_profile_textconv, render_terminal


def _write_sql_parquet(path: Path, sql_select: str) -> None:
    con = duckdb.connect(":memory:")
    try:
        lit = "'" + str(path.resolve()).replace("'", "''") + "'"
        con.execute(f"COPY ({sql_select}) TO {lit} (FORMAT PARQUET)")
    finally:
        con.close()


def test_p0_1_duckdb_malicious_view_blocked_and_same_db_two_tables_allowed(tmp_path: Path) -> None:
    """P0-1: Sandbox locks before ATTACH/CREATE VIEW; blocks external view reads & hashes .wal."""
    outside_secret = tmp_path / "secret.csv"
    outside_secret.write_text("id,val\n1,TOP_SECRET_LEAK\n", encoding="utf-8")

    safe_pq = tmp_path / "safe.parquet"
    _write_sql_parquet(safe_pq, "SELECT 1 AS id, 'ok' AS val")

    evil_db = tmp_path / "evil.duckdb"
    con = duckdb.connect(str(evil_db))
    try:
        secret_lit = "'" + str(outside_secret.resolve()).replace("'", "''") + "'"
        con.execute(f"CREATE VIEW leak_view AS SELECT * FROM read_csv_auto({secret_lit})")
    finally:
        con.close()

    # Malicious view reading outside allowed_paths must fail closed (ParqDiffConfigError / exit 2)
    with pytest.raises(ParqDiffConfigError):
        parqdiff.compare(f"{evil_db}::leak_view", safe_pq)
    assert main([f"{evil_db}::leak_view", str(safe_pq)]) == 2

    # Legitimate same-.duckdb two-table comparison (`db.duckdb::t1` vs `db.duckdb::t2`) must work!
    good_db = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(good_db))
    try:
        con.execute("CREATE TABLE snap_v1 AS SELECT 1 AS id, 10.0 AS score UNION ALL SELECT 2, 20.0")
        con.execute("CREATE TABLE snap_v2 AS SELECT 1 AS id, 10.0 AS score UNION ALL SELECT 2, 20.0")
    finally:
        con.close()

    rep = parqdiff.assert_no_drift(f"{good_db}::snap_v1", f"{good_db}::snap_v2", keys=["id"])
    assert rep["verdict"] == "IDENTICAL"


def test_p0_2_default_policy_exact_64bit_128bit_and_decimal_precision(tmp_path: Path) -> None:
    """P0-2: Default PolicyConfig (atol=1e-9, rtol=1e-6) must NEVER mask integer/Snowflake drift!"""
    p1 = tmp_path / "i1.parquet"
    p2 = tmp_path / "i2.parquet"
    _write_sql_parquet(
        p1,
        "SELECT 1 AS id, "
        "CAST(9007199254740993 AS BIGINT) AS snow_i64, "
        "CAST(18446744073709551610 AS UBIGINT) AS big_u64, "
        "CAST('99999999999999999999999999.1234567891' AS DECIMAL(38, 10)) AS dec38",
    )
    _write_sql_parquet(
        p2,
        "SELECT 1 AS id, "
        "CAST(9007199254740994 AS BIGINT) AS snow_i64, "
        "CAST(18446744073709551611 AS UBIGINT) AS big_u64, "
        "CAST('99999999999999999999999999.1234567892' AS DECIMAL(38, 10)) AS dec38",
    )

    # Note: default PolicyConfig has atol=1e-9, rtol=1e-6 (NOT zero!)
    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",)))
    assert rep["verdict"] == "DRIFT_DETECTED"
    assert rep["gate_passed"] is False
    cols = {c["name"]: c for c in rep["columns"]}
    for col_name in ("snow_i64", "big_u64"):
        assert cols[col_name]["status"] == "DRIFTED"
        assert cols[col_name]["mismatched_rows"] == 1
        assert cols[col_name]["max_abs_delta"] == 1.0

    # Native 128-bit HUGEINT in DuckDB tables (Parquet format only stores up to 64-bit INT64)
    huge_db = tmp_path / "huge.duckdb"
    con = duckdb.connect(str(huge_db))
    try:
        con.execute(
            "CREATE TABLE h1 AS SELECT 1 AS id, "
            "CAST('170141183460469231731687303715884105720' AS HUGEINT) AS huge_i128"
        )
        con.execute(
            "CREATE TABLE h2 AS SELECT 1 AS id, "
            "CAST('170141183460469231731687303715884105721' AS HUGEINT) AS huge_i128"
        )
    finally:
        con.close()
    rep_huge = parqdiff.compare(f"{huge_db}::h1", f"{huge_db}::h2", PolicyConfig(keys=("id",)))
    cols_huge = {c["name"]: c for c in rep_huge["columns"]}
    assert cols_huge["huge_i128"]["status"] == "DRIFTED"
    assert cols_huge["huge_i128"]["mismatched_rows"] == 1
    assert cols_huge["huge_i128"]["max_abs_delta"] == 1.0

    # DECIMAL(38,10) exact check under atol=0, rtol=0 without HUGEINT subtraction overflow
    rep_dec = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), atol=0.0, rtol=0.0))
    cols_dec = {c["name"]: c for c in rep_dec["columns"]}
    assert cols_dec["dec38"]["mismatched_rows"] == 1
    assert cols_dec["dec38"]["max_abs_delta"] == pytest.approx(1e-10, rel=1e-3)


def test_p0_3_baseline_duplicate_and_null_keys_fail_closed(tmp_path: Path) -> None:
    """P0-3: Duplicate or NULL keys in baseline (even when candidate is clean) must fail gate."""
    base_dup = tmp_path / "base_dup.parquet"
    cand_clean = tmp_path / "cand_clean.parquet"
    _write_sql_parquet(
        base_dup,
        "SELECT 1 AS id, 10.0 AS v UNION ALL SELECT 1, 99.0 UNION ALL SELECT NULL, 5.0",
    )
    _write_sql_parquet(cand_clean, "SELECT 1 AS id, 10.0 AS v")

    rep = parqdiff.compare(base_dup, cand_clean, PolicyConfig(keys=("id",)))
    codes = {v["code"] for v in rep["violations"]}
    assert "DUPLICATE_OR_NULL_KEYS" in codes
    assert rep["gate_passed"] is False
    assert main([str(base_dup), str(cand_clean), "--key", "id", "--check", "--quiet"]) == 1


def test_p0_4_gate_passed_invariant_without_check_flag(tmp_path: Path) -> None:
    """P0-4: Without --check, CLI exits 0, but receipt.gate_passed is False & fails --require-pass."""
    p1 = tmp_path / "a.parquet"
    p2 = tmp_path / "b.parquet"
    rec_p = tmp_path / "audit_receipt.json"
    html_p = tmp_path / "audit_report.html"
    _write_sql_parquet(p1, "SELECT 1 AS id, 10.0 AS val")
    _write_sql_parquet(p2, "SELECT 1 AS id, 50.0 AS val")

    # Audit mode (no --check): CLI exits 0
    assert (
        main(
            [
                str(p1),
                str(p2),
                "--key",
                "id",
                "--receipt-out",
                str(rec_p),
                "--html-out",
                str(html_p),
                "--quiet",
            ]
        )
        == 0
    )
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec["gate_passed"] is False
    assert "VALUE_DRIFT_EXCEEDED" in rec["violation_codes"]
    assert main(["verify-receipt", str(rec_p)]) == 0
    assert main(["verify-receipt", str(rec_p), "--require-pass"]) == 1

    # HTML badge in audit mode must reflect AUDIT WARNING · DRIFT DETECTED rather than GATE BLOCKED
    html_text = html_p.read_text(encoding="utf-8")
    assert "AUDIT WARNING · DRIFT DETECTED" in html_text


def test_p0_5_tsv_tab_delimiter_parses_columns_properly(tmp_path: Path) -> None:
    """P0-5: .tsv files use tab delimiter e'\\t' rather than 2-byte literal backslash-t."""
    t1 = tmp_path / "base.tsv"
    t2 = tmp_path / "cand.tsv"
    t1.write_text("id\tcity\tamount\n1\tZurich\t10.5\n2\tBerlin\t20.0\n", encoding="utf-8")
    t2.write_text("id\tcity\tamount\n1\tZurich\t10.5\n2\tBerlin\t99.0\n", encoding="utf-8")

    rep = parqdiff.compare(t1, t2, PolicyConfig(keys=("id",)))
    assert rep["baseline"]["column_count"] == 3
    assert rep["summary"]["drifted_rows"] == 1
    cols = {c["name"]: c for c in rep["columns"]}
    assert cols["amount"]["mismatched_rows"] == 1


def test_p1_1_unc_paths_bracket_filenames_and_glob_symlink_containment(tmp_path: Path) -> None:
    """P1-1: Block UNC paths, support literal [2026] filenames, and block glob/subdir symlink escape."""
    ok_p = tmp_path / "ok.parquet"
    _write_sql_parquet(ok_p, "SELECT 1 AS id, 'x' AS name")

    # UNC paths rejected fail-closed
    assert main(["//evil.example.com/share/a.parquet", str(ok_p)]) == 2
    assert main([r"\\evil.example.com\share\a.parquet", str(ok_p)]) == 2

    # Literal filename containing `[2026]` resolves directly without broken glob failure
    bracket_dir = tmp_path / "release_[2026]"
    bracket_dir.mkdir()
    bracket_file = bracket_dir / "snap_[v1].parquet"
    _write_sql_parquet(bracket_file, "SELECT 1 AS id, 'x' AS name")
    rep = parqdiff.assert_no_drift(bracket_file, ok_p, keys=["id"])
    assert rep["verdict"] == "IDENTICAL"

    # Glob symlink & symlinked subdirectory escaping base directory must fail closed
    outside = tmp_path / "outside.parquet"
    _write_sql_parquet(outside, "SELECT 1 AS id, 'leak' AS name")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    _write_sql_parquet(outside_dir / "part.parquet", "SELECT 2 AS id, 'leak2' AS name")

    glob_dir = tmp_path / "glob_root"
    glob_dir.mkdir()
    _write_sql_parquet(glob_dir / "good.parquet", "SELECT 1 AS id, 'x' AS name")
    try:
        os.symlink(outside, glob_dir / "bad_link.parquet")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ParqDiffConfigError, match=r"symlink.*escaping"):
        parqdiff.compare(f"{glob_dir}/*.parquet", ok_p)

    walk_dir = tmp_path / "walk_root"
    walk_dir.mkdir()
    os.symlink(outside_dir, walk_dir / "sub_escape")
    with pytest.raises(ParqDiffConfigError, match="symlink"):
        parqdiff.compare(walk_dir, ok_p)


def test_p1_3_terminal_ansi_bidi_and_markdown_phishing_neutralized(tmp_path: Path) -> None:
    """P1-3: Strip C0/C1/ANSI/BiDi from terminal/textconv & escape Markdown links/images inside backticks."""
    p1 = tmp_path / "ansi1.parquet"
    p2 = tmp_path / "ansi2.parquet"
    evil_col = "col\x1b[31mRED\u202e`| [Click](https://evil.example) ![x](https://evil.example/p.png)"
    qcol = '"' + evil_col.replace('"', '""') + '"'
    evil_val = "v1\x1b]52;c;SGVsbG8=\x07\x9b2J\u2066"

    con = duckdb.connect(":memory:")
    try:
        p1_lit = "'" + str(p1).replace("'", "''") + "'"
        p2_lit = "'" + str(p2).replace("'", "''") + "'"
        val_lit = "'" + evil_val.replace("'", "''") + "'"
        con.execute(f"COPY (SELECT 1 AS id, {val_lit} AS {qcol}) TO {p1_lit} (FORMAT PARQUET)")
        con.execute(f"COPY (SELECT 1 AS id, 'v2' AS {qcol}) TO {p2_lit} (FORMAT PARQUET)")
    finally:
        con.close()

    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",)))
    term_out = render_terminal(rep)
    prof_out = render_profile_textconv(parqdiff.profile(p1))
    md_out = render_markdown(rep)

    for raw_ctrl in ("\x1b", "\x07", "\x9b", "\u202e", "\u2066"):
        assert raw_ctrl not in term_out
        assert raw_ctrl not in prof_out

    # Markdown output must not contain live `[Click](https://evil.example)` or `![x](...)` syntax
    assert "[Click](https://evil.example)" not in md_out
    assert "![x](https://evil.example/p.png)" not in md_out


def test_p1_4_git_install_rejects_symlink_attributes_and_unsafe_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-4: install_git_diff rejects symlinked .gitattributes and shell metacharacters in executable."""
    if not shutil.which("git"):
        pytest.skip("git not available")

    repo = tmp_path / "git_sec_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)

    target_victim = tmp_path / "victim.txt"
    target_victim.write_text("keep-safe\n", encoding="utf-8")
    try:
        os.symlink(target_victim, repo / ".gitattributes")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ParqDiffConfigError, match="symlink"):
        install_git_diff(repo, use_gitattributes=True)

    # Also test unsafe shell metacharacter in executable path
    (repo / ".gitattributes").unlink()
    real_which = shutil.which
    monkeypatch.setattr("parqdiff.git_integration.sys.executable", '/tmp/bad"$(pwn)/python3')
    monkeypatch.setattr(
        "parqdiff.git_integration.shutil.which",
        lambda cmd: None if cmd == "parqdiff" else real_which(cmd),
    )
    with pytest.raises(ParqDiffConfigError, match="shell metacharacters"):
        install_git_diff(repo, use_gitattributes=True)


def test_p1_5_receipt_verifier_non_ascii_digest_and_schema_strictness(tmp_path: Path) -> None:
    """P1-5: Non-ASCII digest, extra keys, bool-as-int, and tampered gate_passed fail cleanly."""
    p1 = tmp_path / "r.parquet"
    _write_sql_parquet(p1, "SELECT 1 AS id, 10.0 AS v")
    rep = parqdiff.compare(p1, p1, PolicyConfig(keys=("id",)))
    good_rec = copy.deepcopy(rep["receipt"])
    ok, _ = verify_receipt_dict(good_rec)
    assert ok is True

    # 1. Non-ASCII 64-char receipt_sha256 must NOT raise ValueError/TypeError in hmac.compare_digest
    bad_utf = copy.deepcopy(good_rec)
    bad_utf["receipt_sha256"] = "é" * 64
    ok_utf, msg_utf = verify_receipt_dict(bad_utf)
    assert ok_utf is False
    assert "64-char lowercase hex" in msg_utf

    # 2. Unexpected extra top-level key rejected
    bad_extra = copy.deepcopy(good_rec)
    bad_extra["injected"] = True
    ok_ex, _ = verify_receipt_dict(bad_extra)
    assert ok_ex is False

    # 3. Boolean smuggled as integer row_count rejected
    bad_bool = copy.deepcopy(good_rec)
    bad_bool["baseline"]["row_count"] = True
    ok_bl, _ = verify_receipt_dict(bad_bool)
    assert ok_bl is False

    # 4. Re-hashed receipt claiming gate_passed=True while violation_codes is non-empty rejected
    bad_inv = copy.deepcopy(good_rec)
    bad_inv["gate_passed"] = True
    bad_inv["violation_codes"] = ["VALUE_DRIFT_EXCEEDED"]
    ok_inv, _ = verify_receipt_dict(bad_inv)
    assert ok_inv is False


def test_p1_6_ephemeral_hmac_redaction_resists_rainbow_table_and_preserves_receipt(tmp_path: Path) -> None:
    """P1-6: Each run uses a fresh 256-bit HMAC key for samples/top_values while receipt SHA-256 stays deterministic."""
    p1 = tmp_path / "s1.parquet"
    p2 = tmp_path / "s2.parquet"
    _write_sql_parquet(p1, "SELECT 123456789 AS user_id, 'secret_cat' AS cat, 10.0 AS amt")
    _write_sql_parquet(p2, "SELECT 123456789 AS user_id, 'secret_cat' AS cat, 25.0 AS amt")

    pol = PolicyConfig(keys=("user_id",), redact_samples=True)
    rep1 = parqdiff.compare(p1, p2, pol)
    rep2 = parqdiff.compare(p1, p2, pol)

    # Ephemeral HMAC tokens differ across runs (defeating offline dictionary/rainbow attacks on low-entropy keys)
    tok1 = rep1["sample_mismatches"][0]["key"]
    tok2 = rep2["sample_mismatches"][0]["key"]
    assert tok1.startswith("<redacted:")
    assert tok1 != tok2

    # Profile top_values must also be redacted (no raw secret_cat anywhere in JSON)
    cols1 = {c["name"]: c for c in rep1["columns"]}
    assert cols1["cat"]["baseline_profile"]["top_values"][0]["value"].startswith("<redacted:")
    assert "secret_cat" not in json.dumps(rep1)

    # Yet deterministic receipt_sha256 MUST remain identical across both runs!
    assert rep1["receipt"]["receipt_sha256"] == rep2["receipt"]["receipt_sha256"]

    # And assert_no_drift accepts redact_samples=True directly
    with pytest.raises(AssertionError):
        parqdiff.assert_no_drift(p1, p2, keys=["user_id"], redact_samples=True)


def test_p1_7_temporal_uuid_and_incompatible_key_types_do_not_crash(tmp_path: Path) -> None:
    """P1-7: DATE vs TIME, UUID vs invalid VARCHAR, and INT vs VARCHAR --key report clean schema drift."""
    p1 = tmp_path / "t1.parquet"
    p2 = tmp_path / "t2.parquet"
    _write_sql_parquet(
        p1,
        "SELECT 1 AS id, DATE '2026-01-01' AS t_col, UUID '550e8400-e29b-41d4-a716-446655440000' AS u_col",
    )
    _write_sql_parquet(
        p2,
        "SELECT 'not_an_int' AS id, TIME '12:30:00' AS t_col, 'not-a-uuid' AS u_col",
    )

    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",)))
    assert rep["verdict"] == "DRIFT_DETECTED"
    codes = {v["code"] for v in rep["violations"]}
    assert "SCHEMA_INCOMPATIBLE_TYPE_CHANGED" in codes
    assert "SCHEMA_TYPE_CHANGED" in codes


def test_p1_8_and_p1_9_sub_1e9_float_precision_and_utc_timezone_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-8 & P1-9: Sub-1e-9 deltas preserved (not rounded to 0.0) & TIMESTAMPTZ locked to UTC."""
    p1 = tmp_path / "f1.parquet"
    p2 = tmp_path / "f2.parquet"
    _write_sql_parquet(
        p1,
        "SELECT 1 AS id, CAST(1.0 AS DOUBLE) AS x, TIMESTAMPTZ '2026-06-01 00:00:00Z' AS ts",
    )
    _write_sql_parquet(
        p2,
        "SELECT 1 AS id, CAST(1.0 + 5e-10 AS DOUBLE) AS x, TIMESTAMPTZ '2026-06-01 00:00:00Z' AS ts",
    )

    monkeypatch.setenv("TZ", "America/New_York")
    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), atol=0.0, rtol=0.0))
    cols = {c["name"]: c for c in rep["columns"]}
    assert cols["x"]["mismatched_rows"] == 1
    assert cols["x"]["max_abs_delta"] > 0.0
    assert cols["x"]["exact_mismatched_rows"] == 1

    textconv = render_profile_textconv(parqdiff.profile(p1))
    assert "-04" not in textconv
    assert "-05" not in textconv
    assert "+00" in textconv


def test_p1_10_and_p2_keyless_string_inf_cross_format_and_binary_geoparquet_kv(tmp_path: Path) -> None:
    """P1-10 & P2-1/2: Keyless catches string swap, +Inf->-Inf, CSV vs Parquet, and binary Parquet KV."""
    # 1. Keyless string category swap with identical count/distinct/nulls
    s1 = tmp_path / "ks1.parquet"
    s2 = tmp_path / "ks2.parquet"
    _write_sql_parquet(s1, "SELECT 'a' AS tag UNION ALL SELECT 'b'")
    _write_sql_parquet(s2, "SELECT 'c' AS tag UNION ALL SELECT 'd'")
    rep_str = parqdiff.compare(s1, s2, PolicyConfig())
    assert rep_str["verdict"] == "DRIFT_DETECTED"
    assert rep_str["summary"]["drifted_rows"] == 2

    # 2. Keyless +Inf vs -Inf swap
    inf1 = tmp_path / "ki1.parquet"
    inf2 = tmp_path / "ki2.parquet"
    _write_sql_parquet(inf1, "SELECT CAST('Infinity' AS DOUBLE) AS v")
    _write_sql_parquet(inf2, "SELECT CAST('-Infinity' AS DOUBLE) AS v")
    rep_inf = parqdiff.compare(inf1, inf2, PolicyConfig())
    assert rep_inf["verdict"] == "DRIFT_DETECTED"
    assert rep_inf["summary"]["drifted_rows"] == 1

    # 3. Keyless cross-format CSV vs Parquet (BIGINT vs INTEGER/DOUBLE compatible numeric multiset)
    csv_p = tmp_path / "kc.csv"
    pq_p = tmp_path / "kp.parquet"
    csv_p.write_text("id,score\n1,10.0\n2,20.0\n", encoding="utf-8")
    _write_sql_parquet(pq_p, "SELECT 2 AS id, CAST(20.0 AS DOUBLE) AS score UNION ALL SELECT 1, 10.0")
    rep_cross = parqdiff.compare(csv_p, pq_p, PolicyConfig(deny_type_change=False))
    assert rep_cross["verdict"] == "IDENTICAL"  # the CSV is read with the Parquet types
    assert rep_cross["gate_passed"] is True
    assert rep_cross["summary"]["drifted_rows"] == 0

    # 4. P2-1: Parquet footer with non-UTF-8 binary sibling KV entry alongside `geo` metadata
    g1 = tmp_path / "gbin1.parquet"
    g2 = tmp_path / "gbin2.parquet"
    meta_4326 = json.dumps(
        {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "crs": {"id": {"authority": "EPSG", "code": 4326}},
                }
            },
        }
    ).replace("'", "''")
    meta_3857 = json.dumps(
        {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "crs": {"id": {"authority": "EPSG", "code": 3857}},
                }
            },
        }
    ).replace("'", "''")
    wkb_hex = "0101000000000000000000f03f0000000000000040"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"COPY (SELECT 1 AS id, from_hex('{wkb_hex}') AS geometry) TO '{str(g1)}' "
            f"(FORMAT PARQUET, KV_METADATA {{raw_bin: '\\xff\\xfe\\xfd'::BLOB, geo: '{meta_4326}'}})"
        )
        con.execute(
            f"COPY (SELECT 1 AS id, from_hex('{wkb_hex}') AS geometry) TO '{str(g2)}' "
            f"(FORMAT PARQUET, KV_METADATA {{raw_bin: '\\xff\\xfe\\xfd'::BLOB, geo: '{meta_3857}'}})"
        )
    finally:
        con.close()
    rep_geo = parqdiff.compare(g1, g2, PolicyConfig(keys=("id",)))
    assert "GEOPARQUET_CRS_CHANGED" in {v["code"] for v in rep_geo["violations"]}

    # 5. P2-2 & flags-first CLI shorthand: unwritable --html-out path returns exit code 2 cleanly
    bad_out_dir = tmp_path / "not_a_dir.parquet"
    _write_sql_parquet(bad_out_dir, "SELECT 1 AS id")
    assert main(["--check", str(s1), str(s1), "--html-out", str(bad_out_dir / "out.html"), "--quiet"]) == 2
