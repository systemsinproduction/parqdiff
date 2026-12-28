"""Slices must name the real cause, stay quiet when there is none, and never accept wrong IDs."""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import random
import shutil
import subprocess
from typing import Any

import duckdb
import pytest

import parqdiff
from parqdiff.git_integration import install_git_diff
from parqdiff.jupyter import _render_notebook_card
from parqdiff.policy import PolicyConfig
from parqdiff.reports import render_markdown, render_terminal
from parqdiff.slices import hypergeom_sf

ID = PolicyConfig(keys=("id",))


def _write(path: Path, sql: str) -> Path:
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()
    return path


def _slices(report: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(s["kind"], s["column"], s["value"]) for s in report["root_cause_slices"]]


# 500 customers, 40 rows each. Region, plan and device are fixed per customer.
_ORDERS = (
    "SELECT i AS id, i % 500 AS cust, 'r' || (hash((i % 500) * 31) % 5) AS region, "
    "'p' || (hash((i % 500) * 17 + 5) % 3) AS plan, "
    "TIMESTAMP '2026-01-01' + INTERVAL 1 SECOND * (hash(i) % 7776000)::INT AS created_at, "
    "'c' || (hash(i + 9) % 12) AS country, (i % 997)::DOUBLE + 1 AS amount FROM range(20000) r(i)"
)


def _damage(tmp_path: Path, where: str) -> dict[str, Any]:
    base = _write(tmp_path / "base.parquet", _ORDERS)
    cand = _write(
        tmp_path / "cand.parquet",
        f"SELECT * REPLACE (CASE WHEN {where} THEN amount * 1.3 ELSE amount END AS amount) "
        f"FROM ({_ORDERS})",
    )
    return parqdiff.compare(base, cand, ID)


def test_hypergeom_matches_exact_fractions() -> None:
    rng = random.Random(7)
    for _ in range(400):
        population = rng.randint(5, 300)
        positives, sample = rng.randint(1, population), rng.randint(1, population)
        k = rng.randint(0, min(positives, sample))
        exact = sum(
            Fraction(
                math.comb(positives, x) * math.comb(population - positives, sample - x),
                math.comb(population, sample),
            )
            for x in range(k, min(positives, sample) + 1)
        )
        got = hypergeom_sf(k, population, positives, sample)
        assert got == pytest.approx(float(exact), rel=1e-9, abs=1e-290)


def test_keyless_turnover_is_not_a_root_cause(tmp_path: Path) -> None:
    """Two random samples of the same population differ by chance only."""
    dims = (
        "'r' || (hash(j * 31) % 5) AS region, 'p' || (hash(j * 17 + 5) % 3) AS plan, "
        "'d' || (hash(j * 13 + 9) % 12) AS device, (hash(j * 7) % 1000)::DOUBLE AS amount"
    )
    for seed in range(8):
        for turnover in (100, 1_000, 5_000):
            start = 10**6 * (seed + 1)
            base = _write(
                tmp_path / "b.parquet",
                f"SELECT {dims} FROM (SELECT i + {start} AS j FROM range(5000) r(i))",
            )
            cand = _write(
                tmp_path / "c.parquet",
                f"SELECT {dims} FROM (SELECT i + {start + turnover} AS j FROM range(4980) r(i))",
            )
            assert _slices(parqdiff.compare(base, cand, PolicyConfig())) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("SELECT * FROM src WHERE region <> 'r2'", [("removed_rows", "region", "r2")]),
        (
            "SELECT * REPLACE (CASE WHEN region = 'r2' THEN 'r3' ELSE region END AS region) FROM src",
            [("removed_rows", "region", "r2"), ("added_rows", "region", "r3")],
        ),
        (
            "SELECT * REPLACE (CASE WHEN region = 'r2' THEN amount + 1 ELSE amount END AS amount) FROM src",
            [("removed_rows", "region", "r2"), ("added_rows", "region", "r2")],
        ),
        (
            "SELECT * FROM src UNION ALL SELECT * FROM src WHERE region = 'r2'",
            [("added_rows", "region", "r2")],
        ),
    ],
)
def test_keyless_real_causes_are_found(
    tmp_path: Path, change: str, expected: list[tuple[str, str, str]]
) -> None:
    src = f"SELECT region, plan, country, created_at, amount FROM ({_ORDERS})"
    base = _write(tmp_path / "base.parquet", src)
    cand = _write(tmp_path / "cand.parquet", f"WITH src AS ({src}) {change}")
    report = parqdiff.compare(base, cand, PolicyConfig())
    assert sorted(_slices(report)) == sorted(expected)
    assert "baseline-only rows" in render_terminal(report) or expected[0][0] == "added_rows"


@pytest.mark.parametrize("customers", [2, 5, 10])
def test_clustered_drift_names_the_customers_not_their_region(tmp_path: Path, customers: int) -> None:
    for seed in range(4):
        bad = sorted(random.Random(100 * customers + seed).sample(range(500), customers))
        report = _damage(tmp_path, f"cust IN ({', '.join(map(str, bad))})")
        assert [s["column"] for s in report["root_cause_slices"]] == ["cust"]
        top = report["root_cause_slices"][0]
        assert sorted(int(v) for v in top["values"]) == bad
        assert (top["value_count"], top["share_of_all_drift_pct"]) == (customers, 100.0)


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ("created_at::DATE = DATE '2026-01-17'", "2026-01-17"),
        ("created_at::DATE BETWEEN DATE '2026-01-17' AND DATE '2026-01-23'", "2026-01-17 to 2026-01-23"),
    ],
)
def test_timestamps_are_sliced_by_day(tmp_path: Path, where: str, expected: str) -> None:
    assert _slices(_damage(tmp_path, where)) == [("value_drift", "created_at", expected)]


def test_several_bad_values_are_reported_as_one_set(tmp_path: Path) -> None:
    report = _damage(tmp_path, "country IN ('c1', 'c4', 'c7', 'c9')")
    (top,) = report["root_cause_slices"]
    assert sorted(top["values"]) == ["c1", "c4", "c7", "c9"]
    for text in (render_terminal(report), render_markdown(report), _render_notebook_card(report)):
        assert "country in " in text or "`country` in " in text
        assert "holds" in text and "explains" not in text


def test_second_slice_only_when_it_adds_information(tmp_path: Path) -> None:
    # The damage needs both conditions, so both columns matter.
    both = _damage(tmp_path, "country = 'c4' AND created_at::DATE < DATE '2026-01-11'")
    assert {s["column"] for s in both["root_cause_slices"]} == {"country", "created_at"}

    # `channel` merely overlaps with the bad day: it says nothing once the day is known.
    src = (
        "SELECT i AS id, DATE '2026-01-01' + (i % 30)::INT AS day, "
        "CASE WHEN i % 2 = 0 THEN 'web' ELSE 'app' END AS channel, "
        "(i % 997)::DOUBLE + 1 AS amount FROM range(30000) r(i)"
    )
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(
        tmp_path / "c.parquet",
        f"SELECT * REPLACE (CASE WHEN day = DATE '2026-01-17' THEN 0 ELSE amount END AS amount) FROM ({src})",
    )
    assert _slices(parqdiff.compare(base, cand, ID)) == [("value_drift", "day", "2026-01-17")]


@pytest.mark.parametrize("keys", [("id",), ()])
def test_values_with_nul_bytes_and_quotes_can_be_slices(tmp_path: Path, keys: tuple[str, ...]) -> None:
    """The check for a second slice writes the values into SQL. A NUL byte once ended the query."""
    odd = "'it''s' || chr(0) || 'x' || chr(0)"
    row = (
        f"i AS id, CASE i % 7 WHEN 1 THEN {odd} WHEN 2 THEN 'it''s' ELSE 's' || i % 7 END AS seg, "
        "'r' || i % 5 AS reg, i::DOUBLE AS amt FROM range(3000) t(i)"
    )
    base = _write(tmp_path / "b.parquet", f"SELECT {row}")
    cand = _write(
        tmp_path / "c.parquet",
        f"SELECT * REPLACE (amt + CASE WHEN seg = {odd} OR reg = 'r2' THEN 9 ELSE 0 END AS amt) "
        f"FROM (SELECT {row})",
    )
    report = parqdiff.compare(base, cand, PolicyConfig(keys=keys))
    found = {(s["column"], s["values"][0]) for s in report["root_cause_slices"]}
    assert found == {("reg", "r2"), ("seg", "it's\x00x\x00")}
    assert "\x00" not in render_terminal(report) + render_markdown(report)


def test_dominant_slice_is_found_although_its_lift_is_low(tmp_path: Path) -> None:
    src = (
        "SELECT i AS id, CASE WHEN hash(i) % 10 < 7 THEN 'US' ELSE 'r' || (hash(i) % 10) END AS region, "
        "'p' || (hash(i + 3) % 4) AS plan FROM range(5000) r(i)"
    )
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * FROM ({src}) WHERE region <> 'US'")
    report = parqdiff.compare(base, cand, ID)
    assert _slices(report) == [("removed_rows", "region", "US")]
    assert report["root_cause_slices"][0]["lift"] < 1.5


def test_drift_everywhere_has_no_slice(tmp_path: Path) -> None:
    assert _slices(_damage(tmp_path, "TRUE")) == []
    assert _slices(_damage(tmp_path, "hash(id * 7) % 100 < 85")) == []


def test_null_keys_do_not_dilute_removed_row_counts(tmp_path: Path) -> None:
    src = "SELECT i AS id, 'r' || (i % 5) AS region FROM range(1000) r(i)"
    base = _write(
        tmp_path / "b.parquet", f"{src} UNION ALL SELECT NULL, 'r2' FROM range(300)"
    )
    cand = _write(tmp_path / "c.parquet", f"SELECT * FROM ({src}) WHERE region <> 'r2'")
    (top,) = parqdiff.compare(base, cand, ID)["root_cause_slices"]
    assert (top["value"], top["drifted_rows_in_slice"], top["total_rows_in_slice"]) == ("r2", 200, 200)
    assert top["population_share_pct"] == 20.0


def test_redaction_hides_every_value_of_a_set(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", _ORDERS)
    cand = _write(
        tmp_path / "c.parquet",
        "SELECT * REPLACE (CASE WHEN created_at::DATE BETWEEN DATE '2026-01-17' AND DATE '2026-01-23' "
        f"THEN 0 ELSE amount END AS amount) FROM ({_ORDERS})",
    )
    (top,) = parqdiff.compare(base, cand, PolicyConfig(keys=("id",), redact_samples=True))[
        "root_cause_slices"
    ]
    assert top["column"] == "created_at" and top["value_count"] == 7
    assert "2026" not in str(top["value"]) + str(top["values"])


@pytest.mark.parametrize("keys", [("id",), ()])
@pytest.mark.parametrize(
    ("base_sql", "cand_sql", "wrong"),
    [
        ("1234567890 + i", "(1234567890 + i)::DOUBLE", 0),
        ("1234567890 + i", "(1234567890 + i + 1000)::DOUBLE", 1000),
        ("(1234567890 + i)::DOUBLE", "1234567890 + i + 1", 1000),
        ("9007199254740993 + 2 * i", "(9007199254740993 + 2 * i)::DOUBLE", 1000),
        ("i", "(i + 1)::DECIMAL(18, 2)", 1000),
    ],
)
def test_ids_stored_as_floats_are_compared_exactly(
    tmp_path: Path, keys: tuple[str, ...], base_sql: str, cand_sql: str, wrong: int
) -> None:
    base = _write(tmp_path / "b.parquet", f"SELECT i AS id, {base_sql} AS account FROM range(1000) r(i)")
    cand = _write(tmp_path / "c.parquet", f"SELECT i AS id, {cand_sql} AS account FROM range(1000) r(i)")
    report = parqdiff.compare(base, cand, PolicyConfig(keys=keys, deny_type_change=False))
    assert report["gate_passed"] is (wrong == 0)
    assert report["summary"]["drifted_rows"] == wrong


def test_integer_key_read_back_as_float_still_matches(tmp_path: Path) -> None:
    big = 9007199254740993  # 2^53 + 1 has no exact DOUBLE
    base = _write(tmp_path / "b.parquet", "SELECT i AS id, i AS v FROM range(100) r(i)")
    cand = _write(tmp_path / "c.parquet", "SELECT i::DOUBLE AS id, i AS v FROM range(100) r(i)")
    report = parqdiff.compare(base, cand, PolicyConfig(keys=("id",), deny_type_change=False))
    assert report["key_integrity"]["matched_1to1_keys"] == 100
    assert report["gate_passed"] is True

    base = _write(tmp_path / "b.parquet", f"SELECT {big} AS id, 1 AS v")
    cand = _write(tmp_path / "c.parquet", f"SELECT {big}::DOUBLE AS id, 1 AS v")
    report = parqdiff.compare(base, cand, PolicyConfig(keys=("id",), deny_type_change=False))
    assert report["key_integrity"]["matched_1to1_keys"] == 0


def test_incompatible_type_message_says_how_to_accept_it(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", "SELECT i AS id, i AS v FROM range(10) r(i)")
    cand = _write(tmp_path / "c.parquet", "SELECT i AS id, 'x' AS v FROM range(10) r(i)")
    (violation,) = parqdiff.compare(base, cand, ID)["violations"]
    assert "--ignore-column" in violation["message"]


def test_content_digest_depends_on_values_not_on_the_file(tmp_path: Path) -> None:
    def digest(sql: str) -> str:
        return str(parqdiff.profile(_write(tmp_path / "x.parquet", sql))["row_content_digest"])

    rows = "SELECT i AS a, i + 1 AS b FROM range(1000) r(i)"
    assert digest(rows) == digest(f"{rows} ORDER BY i DESC")
    assert digest(rows) != digest("SELECT i + 1 AS a, i AS b FROM range(1000) r(i)")
    assert digest("SELECT []::INT[] AS a") != digest("SELECT NULL::INT[] AS a")
    assert digest("SELECT [1, 1, 2] AS a") != digest("SELECT [2, 1, 1] AS a")


def test_install_git_drops_output_cached_by_an_older_version(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    for seed in (0, 37):
        _write(tmp_path / "p.parquet", f"SELECT i AS id, (i + {seed}) % 100 AS v FROM range(1000) r(i)")
        git("add", "p.parquet")
        git("commit", "-q", "-m", f"v{seed}")

    current = install_git_diff(tmp_path)["textconv"]
    assert " --cache-key " in current
    # An older version printed the same text for both files, and git cached it.
    git("config", "diff.parqdiff.textconv", "echo same; :")
    assert git("diff", "HEAD~1", "HEAD") == ""
    install_git_diff(tmp_path)
    assert "+content_digest=" in git("diff", "HEAD~1", "HEAD")
