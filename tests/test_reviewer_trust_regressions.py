"""Adversarial & Monte Carlo trust regression tests covering real-world failure modes."""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.jupyter import _render_notebook_card
from parqdiff.policy import PolicyConfig
from parqdiff.reports import render_html, render_markdown, render_terminal


def _write_sql(path: Path, sql: str) -> None:
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()


def test_git_diff_never_silent_on_single_price_edit_or_column_shuffle(tmp_path: Path) -> None:
    """git diff must surface both a 1-row edit and a whole-column shuffle (same summary stats)."""
    if shutil.which("git") is None:
        pytest.skip("git not installed")

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)

    assert main(["install-git", "--repo", str(repo)]) == 0
    # Point textconv at current venv python so subprocess uses local package
    subprocess.run(
        [
            "git",
            "config",
            "--local",
            "diff.parqdiff.textconv",
            f'"{sys.executable}" -m parqdiff.cli textconv',
        ],
        cwd=repo,
        check=True,
    )

    data_file = repo / "prices.parquet"
    _write_sql(
        data_file,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "ROUND(10.0 + (i % 100) * 0.5, 2) AS price FROM range(1000) t(i)",
    )
    subprocess.run(["git", "add", "prices.parquet"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=repo, check=True)

    # 1. Change ONE single price in 1,000 rows (invisible to rounded summary stats!)
    _write_sql(
        data_file,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "CASE WHEN i = 500 THEN ROUND(10.0 + (i % 100) * 0.5 + 0.01, 2) "
        "ELSE ROUND(10.0 + (i % 100) * 0.5, 2) END AS price FROM range(1000) t(i)",
    )
    diff_single = subprocess.run(
        ["git", "diff", "prices.parquet"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert diff_single.strip() != "", "git diff was silent on single-row price edit!"
    assert "content_digest=" in diff_single
    assert "file_sha256=" in diff_single

    # 2. Shuffle the entire price column across rows (IDENTICAL min/p05/p50/p95/max/mean/stddev!)
    _write_sql(
        data_file,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "ROUND(10.0 + ((i + 37) % 100) * 0.5, 2) AS price FROM range(1000) t(i)",
    )
    diff_shuffle = subprocess.run(
        ["git", "diff", "prices.parquet"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert diff_shuffle.strip() != "", "git diff was silent when entire price column was shuffled!"
    # Compare the digests themselves: file_sha256 is on the same line and always differs.
    digests = [
        ln.split("content_digest=")[1].split(" ")[0]
        for ln in diff_shuffle.splitlines()
        if ln[:1] in "+-" and "content_digest=" in ln
    ]
    assert len(set(digests)) == 2, digests

    # 3. Reorder physical rows WITHOUT changing any (id, region, price) tuple -> content_digest equal, file_sha256 differs
    _write_sql(
        data_file,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "ROUND(10.0 + (i % 100) * 0.5, 2) AS price FROM range(1000) t(i) ORDER BY id DESC",
    )
    diff_reorder = subprocess.run(
        ["git", "diff", "prices.parquet"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert diff_reorder.strip() != "", "git diff was silent on reordered physical file!"
    # Same multiset content_digest appears on both sides (context or identical prefix), file_sha256 changes
    lines = [ln for ln in diff_reorder.splitlines() if "content_digest=" in ln]
    assert len(lines) == 2
    old_cd = lines[0].split("content_digest=")[1].split(" ")[0]
    new_cd = lines[1].split("content_digest=")[1].split(" ")[0]
    assert old_cd == new_cd
    old_sha = lines[0].split("file_sha256=")[1].strip()
    new_sha = lines[1].split("file_sha256=")[1].strip()
    assert old_sha != new_sha


def test_monte_carlo_random_noise_zero_hallucinated_slices_30_runs(tmp_path: Path) -> None:
    """30 seeds × 10 random drifted rows and 30 seeds × 20 random drifted rows must produce 0 false slices."""
    con = duckdb.connect(":memory:")
    try:
        base_p = tmp_path / "base.parquet"
        con.execute(
            f"""
            COPY (
                SELECT
                    i AS id,
                    CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC'
                         WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region,
                    'gw_' || CAST((i * 7 + 3) % 6 AS VARCHAR) AS gateway,
                    CASE (i * 11 + 1) % 4 WHEN 0 THEN 'free' WHEN 1 THEN 'pro'
                         WHEN 2 THEN 'team' ELSE 'ent' END AS tier,
                    i % 8 AS plan_code,
                    (i % 2 = 0) AS is_vip,
                    DATE '2026-01-01' + CAST((i % 20) AS INT) AS event_date,
                    ROUND(50.0 + (i % 100) * 0.25, 2) AS price
                FROM range(1000) t(i)
            ) TO '{base_p.as_posix()}' (FORMAT PARQUET)
            """
        )

        for n_noisy in (10, 20):
            false_positives = 0
            for seed in range(30):
                rng = random.Random(10_000 * n_noisy + seed)
                bad_ids = sorted(rng.sample(range(1000), n_noisy))
                bad_list = ", ".join(str(x) for x in bad_ids)
                cand_p = tmp_path / f"cand_{n_noisy}_{seed}.parquet"
                con.execute(
                    f"""
                    COPY (
                        SELECT id, region, gateway, tier, plan_code, is_vip, event_date,
                               CASE WHEN id IN ({bad_list}) THEN price + 10.0 ELSE price END AS price
                        FROM read_parquet('{base_p.as_posix()}')
                    ) TO '{cand_p.as_posix()}' (FORMAT PARQUET)
                    """
                )
                rep = parqdiff.compare(base_p, cand_p, PolicyConfig(keys=("id",)))
                if rep["root_cause_slices"]:
                    false_positives += 1
            assert false_positives == 0, (
                f"Hallucinated root-cause slice in {false_positives}/30 random-noise runs "
                f"(n_noisy={n_noisy})"
            )
    finally:
        con.close()


def test_date_column_timestamp_and_composite_key_bad_day_slices_detected(tmp_path: Path) -> None:
    """One bad DATE (standalone, inside a composite key, or as daily TIMESTAMP) is isolated cleanly."""
    # 1. Standalone DATE column (30 days × 40 rows/day = 1,200 rows; 2026-01-17 corrupted)
    b_date = tmp_path / "b_date.parquet"
    c_date = tmp_path / "c_date.parquet"
    _write_sql(
        b_date,
        "SELECT i AS id, DATE '2026-01-01' + CAST((i % 30) AS INT) AS event_date, "
        "CASE i % 4 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' ELSE 'LATAM' END AS region, "
        "100.0 + (i % 50) AS price FROM range(1200) t(i)",
    )
    _write_sql(
        c_date,
        "SELECT i AS id, DATE '2026-01-01' + CAST((i % 30) AS INT) AS event_date, "
        "CASE i % 4 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' ELSE 'LATAM' END AS region, "
        "CASE WHEN DATE '2026-01-01' + CAST((i % 30) AS INT) = DATE '2026-01-17' "
        "THEN (100.0 + (i % 50)) * 1.25 ELSE 100.0 + (i % 50) END AS price "
        "FROM range(1200) t(i)",
    )
    rep = parqdiff.compare(b_date, c_date, PolicyConfig(keys=("id",)))
    assert len(rep["root_cause_slices"]) >= 1
    top = rep["root_cause_slices"][0]
    assert top["column"] == "event_date"
    assert top["value"] == "2026-01-17"
    assert top["kind"] == "value_drift"
    assert top["share_of_all_drift_pct"] == 100.0
    assert top["p_value_adj"] < 0.001

    # 2. Composite key (store_id, event_date) where event_date IS part of the primary key
    b_comp = tmp_path / "b_comp.parquet"
    c_comp = tmp_path / "c_comp.parquet"
    _write_sql(
        b_comp,
        "SELECT (i // 30) AS store_id, DATE '2026-01-01' + CAST((i % 30) AS INT) AS event_date, "
        "200.0 + (i % 20) AS revenue FROM range(1200) t(i)",
    )
    _write_sql(
        c_comp,
        "SELECT (i // 30) AS store_id, DATE '2026-01-01' + CAST((i % 30) AS INT) AS event_date, "
        "CASE WHEN DATE '2026-01-01' + CAST((i % 30) AS INT) = DATE '2026-01-17' "
        "THEN 0.0 ELSE 200.0 + (i % 20) END AS revenue FROM range(1200) t(i)",
    )
    rep_comp = parqdiff.compare(b_comp, c_comp, PolicyConfig(keys=("store_id", "event_date")))
    assert len(rep_comp["root_cause_slices"]) >= 1
    assert rep_comp["root_cause_slices"][0]["column"] == "event_date"
    assert rep_comp["root_cause_slices"][0]["value"] == "2026-01-17"

    # 3. Low-cardinality daily TIMESTAMP column (pandas pd.date_range writes TIMESTAMP, not DATE)
    b_ts = tmp_path / "b_ts.parquet"
    c_ts = tmp_path / "c_ts.parquet"
    _write_sql(
        b_ts,
        "SELECT i AS id, CAST(DATE '2026-01-01' + CAST((i % 20) AS INT) AS TIMESTAMP) AS day_ts, "
        "50.0 + (i % 10) AS score FROM range(1000) t(i)",
    )
    _write_sql(
        c_ts,
        "SELECT i AS id, CAST(DATE '2026-01-01' + CAST((i % 20) AS INT) AS TIMESTAMP) AS day_ts, "
        "CASE WHEN (i % 20) = 5 THEN 999.0 ELSE 50.0 + (i % 10) END AS score FROM range(1000) t(i)",
    )
    rep_ts = parqdiff.compare(b_ts, c_ts, PolicyConfig(keys=("id",)))
    assert len(rep_ts["root_cause_slices"]) >= 1
    assert rep_ts["root_cause_slices"][0]["column"] == "day_ts"
    assert rep_ts["root_cause_slices"][0]["value"].startswith("2026-01-06")


def test_dropped_region_and_added_day_slices_detected_keyed_and_keyless(tmp_path: Path) -> None:
    """Dropping every row for a region or adding a new date partition produces an exact slice."""
    b_reg = tmp_path / "b_reg.parquet"
    c_reg = tmp_path / "c_reg.parquet"
    _write_sql(
        b_reg,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "DATE '2026-01-01' + CAST((i % 10) AS INT) AS event_date, "
        "10.0 + (i % 20) AS amount FROM range(1000) t(i)",
    )
    # Candidate drops ALL 200 APAC rows; zero value drift on remaining 800 rows!
    _write_sql(
        c_reg,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, "
        "DATE '2026-01-01' + CAST((i % 10) AS INT) AS event_date, "
        "10.0 + (i % 20) AS amount FROM range(1000) t(i) WHERE i % 5 != 2",
    )

    # 1. Keyed mode: removed_rows slice isolates region = 'APAC'
    rep_keyed = parqdiff.compare(b_reg, c_reg, PolicyConfig(keys=("id",)))
    assert rep_keyed["summary"]["drifted_rows"] == 0
    assert rep_keyed["key_integrity"]["removed_keys"] == 200
    assert len(rep_keyed["root_cause_slices"]) >= 1
    sl = rep_keyed["root_cause_slices"][0]
    assert sl["kind"] == "removed_rows"
    assert sl["column"] == "region"
    assert sl["value"] == "APAC"
    assert sl["share_of_all_drift_pct"] == 100.0
    assert sl["lift"] == 5.0
    assert sl["p_value_adj"] < 0.001

    # Verify clean phrasing in terminal, Markdown, HTML, and Jupyter card (never "removed rows drift")
    term = render_terminal(rep_keyed)
    md = render_markdown(rep_keyed)
    html_out = render_html(rep_keyed)
    nb_card = _render_notebook_card(rep_keyed)
    assert "of removed rows" in term and "removed rows drift" not in term
    assert "of removed rows" in md and "removed rows drift" not in md
    assert "removed rows" in html_out
    assert "of removed rows" in nb_card

    # 2. Keyless mode (NO --key!): STILL isolates dropped region = 'APAC'
    rep_keyless = parqdiff.compare(b_reg, c_reg, PolicyConfig())
    assert len(rep_keyless["root_cause_slices"]) >= 1
    sl_kl = rep_keyless["root_cause_slices"][0]
    assert sl_kl["kind"] == "removed_rows"
    assert sl_kl["column"] == "region"
    assert sl_kl["value"] == "APAC"
    assert sl_kl["share_of_all_drift_pct"] == 100.0

    # 3. Added-rows slice (reverse direction: candidate adds all 200 APAC rows)
    rep_added = parqdiff.compare(c_reg, b_reg, PolicyConfig(keys=("id",)))
    assert len(rep_added["root_cause_slices"]) >= 1
    sl_add = rep_added["root_cause_slices"][0]
    assert sl_add["kind"] == "added_rows"
    assert sl_add["column"] == "region"
    assert sl_add["value"] == "APAC"
    assert sl_add["share_of_all_drift_pct"] == 100.0

    # 4. NULL keys in baseline must NOT pollute removed-row attribution counts
    b_nullk = tmp_path / "b_nullk.parquet"
    _write_sql(
        b_nullk,
        "SELECT i AS id, CASE i % 5 WHEN 0 THEN 'US' WHEN 1 THEN 'EU' WHEN 2 THEN 'APAC' "
        "WHEN 3 THEN 'LATAM' ELSE 'MEA' END AS region, 10.0 AS amount FROM range(1000) t(i) "
        "UNION ALL SELECT NULL::INT AS id, 'US' AS region, 10.0 AS amount FROM range(25)",
    )
    rep_nk = parqdiff.compare(b_nullk, c_reg, PolicyConfig(keys=("id",)))
    assert len(rep_nk["root_cause_slices"]) >= 1
    sl_nk = rep_nk["root_cause_slices"][0]
    assert sl_nk["column"] == "region"
    assert sl_nk["value"] == "APAC"
    assert sl_nk["target_drifted_rows"] == 200
    assert sl_nk["share_of_all_drift_pct"] == 100.0


def test_allow_type_change_fails_closed_on_garbage_but_allows_safe_widening(tmp_path: Path) -> None:
    """--allow-type-change must NEVER waive incompatible/uncomparable type swaps like INT -> 'garbage'."""
    base_p = tmp_path / "base.parquet"
    garbage_p = tmp_path / "garbage.parquet"
    wide_same_p = tmp_path / "wide_same.parquet"
    wide_drift_p = tmp_path / "wide_drift.parquet"
    tz_drop_p = tmp_path / "tz_drop.parquet"
    tz_base_p = tmp_path / "tz_base.parquet"

    _write_sql(base_p, "SELECT i AS id, CAST(i * 10 AS INTEGER) AS qty FROM range(100) t(i)")
    _write_sql(garbage_p, "SELECT i AS id, 'garbage' AS qty FROM range(100) t(i)")
    _write_sql(wide_same_p, "SELECT i AS id, CAST(i * 10 AS BIGINT) AS qty FROM range(100) t(i)")
    _write_sql(
        wide_drift_p,
        "SELECT i AS id, CASE WHEN i = 5 THEN CAST(999999 AS BIGINT) "
        "ELSE CAST(i * 10 AS BIGINT) END AS qty FROM range(100) t(i)",
    )
    _write_sql(
        tz_base_p,
        "SELECT i AS id, TIMESTAMPTZ '2026-01-01 00:00:00Z' AS ts FROM range(20) t(i)",
    )
    _write_sql(
        tz_drop_p,
        "SELECT i AS id, TIMESTAMP '2026-01-01 00:00:00' AS ts FROM range(20) t(i)",
    )

    # 1. INTEGER -> VARCHAR 'garbage' with --allow-type-change --check MUST FAIL CLOSED (exit 1)!
    j_garb = tmp_path / "garb.json"
    rc_garb = main(
        [
            str(base_p),
            str(garbage_p),
            "--key",
            "id",
            "--allow-type-change",
            "--check",
            "--json-out",
            str(j_garb),
        ]
    )
    assert rc_garb == 1
    rep_garb = json.loads(j_garb.read_text(encoding="utf-8"))
    assert rep_garb["verdict"] == "DRIFT_DETECTED"
    assert rep_garb["gate_passed"] is False
    codes_garb = {v["code"] for v in rep_garb["violations"]}
    assert "SCHEMA_INCOMPATIBLE_TYPE_CHANGED" in codes_garb

    # 2. TIMESTAMPTZ -> naive TIMESTAMP with --allow-type-change --check MUST ALSO FAIL CLOSED!
    rc_tz = main(
        [str(tz_base_p), str(tz_drop_p), "--key", "id", "--allow-type-change", "--check"]
    )
    assert rc_tz == 1

    # 3. Safe compatible widening INTEGER -> BIGINT (identical values) with --allow-type-change PASSES!
    j_wide = tmp_path / "wide.json"
    rc_wide = main(
        [
            str(base_p),
            str(wide_same_p),
            "--key",
            "id",
            "--allow-type-change",
            "--check",
            "--json-out",
            str(j_wide),
        ]
    )
    assert rc_wide == 0
    rep_wide = json.loads(j_wide.read_text(encoding="utf-8"))
    assert rep_wide["verdict"] == "WITHIN_TOLERANCE"
    assert rep_wide["gate_passed"] is True
    warn_codes = {w["code"] for w in rep_wide["warnings"]}
    assert "SCHEMA_TYPE_CHANGED" in warn_codes

    # 4. Safe widening INTEGER -> BIGINT WITH a value bug STILL FAILS value comparison!
    rc_wide_drift = main(
        [str(base_p), str(wide_drift_p), "--key", "id", "--allow-type-change", "--check"]
    )
    assert rc_wide_drift == 1

    # 5. Explicitly ignoring the replaced column (--ignore-column qty) passes cleanly
    rc_ign = main(
        [str(base_p), str(garbage_p), "--key", "id", "--ignore-column", "qty", "--check"]
    )
    assert rc_ign == 0
