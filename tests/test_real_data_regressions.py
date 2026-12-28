"""Problems an independent review found on real Kaggle datasets, reduced to small examples."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.engine import format_pct
from parqdiff.io_sandbox import _memory_bytes
from parqdiff.policy import ParqDiffConfigError, PolicyConfig
from parqdiff.reports import render_html, render_markdown, render_terminal

ID = PolicyConfig(keys=("id",))


def _write(path: Path, sql: str) -> Path:
    fmt = "HEADER" if path.suffix == ".csv" else "FORMAT PARQUET"
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY ({sql}) TO '{path.as_posix()}' ({fmt})")
    finally:
        con.close()
    return path


def _codes(report: dict[str, Any]) -> set[str]:
    return {v["code"] for v in report["violations"]}


def _column(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(c for c in report["columns"] if c["name"] == name)


# --- the gate must not pass wrong data ---------------------------------------------------------


@pytest.mark.parametrize("keys", [("id",), ()])
@pytest.mark.parametrize(
    "change",
    [
        "SELECT * REPLACE (CASE WHEN id = 1234567 THEN 9e9 ELSE v END AS v) FROM src",
        "SELECT * REPLACE (CASE WHEN id = 1234567 THEN NULL ELSE v END AS v) FROM src",
        "SELECT * FROM src WHERE id <> 1234567",
    ],
)
def test_one_bad_row_in_three_million_fails_the_gate(
    tmp_path: Path, keys: tuple[str, ...], change: str
) -> None:
    src = "SELECT i AS id, i * 0.5::DOUBLE AS v FROM range(3000000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"WITH src AS ({src}) {change}")
    report = parqdiff.compare(base, cand, PolicyConfig(keys=keys))
    assert report["gate_passed"] is False
    assert report["verdict"] == "DRIFT_DETECTED"
    assert ("NULL_RATE_SPIKE" in _codes(report)) is ("THEN NULL" in change)


def test_small_shares_are_never_printed_as_zero() -> None:
    assert format_pct(1 / 3_000_000 * 100) == "0.00003%"
    assert (format_pct(0.0), format_pct(12.3456)) == ("0.000%", "12.346%")


PAYMENTS = (
    "SELECT i // 2 AS id, i % 2 AS part, 'card' AS method, (i % 90)::DOUBLE + 1 AS amount "
    "FROM range(1000) r(i) UNION ALL SELECT 5000 + i, 0, 'cash', 9.5 FROM range(200) r(i)"
)
ALLOW_DUPLICATES = PolicyConfig(keys=("id",), deny_duplicate_keys=False)


@pytest.mark.parametrize(
    ("change", "differing", "column"),
    [
        ("SELECT * REPLACE (CASE WHEN id < 500 THEN 0 ELSE amount END AS amount) FROM src", 1000, "amount"),
        ("SELECT * REPLACE (CASE WHEN id = 7 AND part = 1 THEN 0 ELSE amount END AS amount) FROM src", 1, "amount"),
        ("SELECT * FROM src UNION ALL SELECT * FROM src WHERE id = 3", 2, None),
        ("SELECT * FROM src WHERE NOT (id = 3 AND part = 1)", 1, None),
    ],
)
def test_allowed_duplicate_keys_are_still_compared(
    tmp_path: Path, change: str, differing: int, column: str | None
) -> None:
    base = _write(tmp_path / "b.parquet", PAYMENTS)
    cand = _write(tmp_path / "c.parquet", f"WITH src AS ({PAYMENTS}) {change}")
    report = parqdiff.compare(base, cand, ALLOW_DUPLICATES)
    assert "DUPLICATE_KEY_ROWS_DIFFER" in _codes(report)
    assert report["key_integrity"]["excluded_rows_differing"] == differing
    if column:
        assert _column(report, column)["status"] == "DRIFTED"
        assert _column(report, "method")["status"] == "IDENTICAL"


def test_columns_are_judged_even_if_every_key_is_duplicated(tmp_path: Path) -> None:
    src = "SELECT i // 2 AS id, i AS a, i AS b FROM range(400) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN a = 9 THEN -1 ELSE b END AS b) FROM ({src})")
    report = parqdiff.compare(base, cand, ALLOW_DUPLICATES)
    assert (_column(report, "a")["status"], _column(report, "b")["status"]) == ("IDENTICAL", "DRIFTED")
    assert report["key_integrity"]["excluded_rows_differing"] == 1


def test_equal_duplicate_key_rows_pass_in_any_order_and_within_tolerance(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", PAYMENTS)
    cand = _write(
        tmp_path / "c.parquet",
        f"SELECT * REPLACE (amount * (1 + 1e-12) AS amount) FROM ({PAYMENTS}) ORDER BY hash(id, part)",
    )
    report = parqdiff.compare(base, cand, ALLOW_DUPLICATES)
    assert report["violations"] == []
    assert report["key_integrity"]["excluded_rows_baseline"] == 1000


def test_float_noise_does_not_mispair_duplicate_key_rows(tmp_path: Path) -> None:
    # `reading` comes first and ties up to noise, so only `label` tells the rows of a key apart.
    src = "SELECT i // 4 AS id, 0.1::DOUBLE AS reading, 'x' || (i % 4) AS label FROM range(400) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    noise = "reading + CASE WHEN label = 'x0' THEN 2e-10 WHEN label = 'x1' THEN 1e-10 ELSE 0 END AS reading"
    cand = _write(tmp_path / "c.parquet", f"SELECT id, {noise}, label FROM ({src})")
    assert parqdiff.compare(base, cand, ALLOW_DUPLICATES)["violations"] == []


def test_large_groups_with_noise_report_only_the_changed_row(tmp_path: Path) -> None:
    # One key with 2,000 rows that all carry noise, equal latitudes, and one real change.
    src = (
        "SELECT 1 AS id, (hash(i) % 40) / 7.0 + 10 AS lat, (hash(i * 3) % 100000) / 7.0 + 1 AS lng, "
        "'c' || (i % 3) AS city FROM range(2000) r(i)"
    )
    base = _write(tmp_path / "b.parquet", src)
    noisy = f"SELECT id, lat * (1 + 1e-10 * ((hash(lng) % 200) / 100.0 - 1)) AS lat, lng * (1 - 1e-10) AS lng, city FROM ({src})"
    for keys in (("id",), ()):
        policy = PolicyConfig(keys=keys, deny_duplicate_keys=False)
        same = parqdiff.compare(base, _write(tmp_path / "c.parquet", noisy), policy)
        assert same["gate_passed"] is True
        assert _column(same, "lat")["status"] == "WITHIN_TOLERANCE"
        assert _column(same, "city")["status"] == "IDENTICAL"
        changed = f"SELECT * REPLACE (CASE WHEN lng = (SELECT max(lng) FROM ({noisy})) THEN 'zz' ELSE city END AS city) FROM ({noisy})"
        report = parqdiff.compare(base, _write(tmp_path / "c.parquet", changed), policy)
        assert report["gate_passed"] is False
        differing = report["key_integrity"]["excluded_rows_differing"] if keys else report["summary"]["drifted_rows"]
        assert 1 <= differing <= 3
        if keys:
            assert [m["column"] for m in report["sample_mismatches"]][:1] == ["city"]


def test_rows_with_null_keys_are_compared(tmp_path: Path) -> None:
    src = "SELECT CASE WHEN i < 50 THEN NULL ELSE i END AS id, i // 10 AS day, i AS v FROM range(100) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN id IS NULL THEN -v - 1 ELSE v END AS v) FROM ({src})")
    for keys in (("id",), ("id", "day")):
        policy = PolicyConfig(keys=keys, deny_duplicate_keys=False)
        assert parqdiff.compare(base, base, policy)["gate_passed"] is True
        report = parqdiff.compare(base, cand, policy)
        assert report["key_integrity"]["excluded_rows_differing"] == 50
        assert "DUPLICATE_KEY_ROWS_DIFFER" in _codes(report)


@pytest.mark.parametrize(
    ("base_sql", "cand_sql"),
    [
        ("(1234567890 + i)::DOUBLE", "(1234567890 + i + 1)::DOUBLE"),  # IDs that became floats
        ("(1700000000 + i)::DOUBLE", "(1700000000 + i + 900)::DOUBLE"),  # epoch seconds
        ("(1700000000 + i) * 1e9::DOUBLE", "(1700000000 + i + 900) * 1e9::DOUBLE"),  # nanoseconds
        ("(1200000000000000000 + i * 100000)::DOUBLE", "(1200000500000000000 + i * 100000)::DOUBLE"),
        ("(1000000 + i)::DECIMAL(12, 2)", "(1000000 + i + 0.99)::DECIMAL(12, 2)"),  # money
        ("(5000000 + i)::DECIMAL(12, 2)", "(5000000 + i + 0.01)::DOUBLE"),
    ],
)
def test_default_tolerance_never_accepts_another_id_time_or_price(
    tmp_path: Path, base_sql: str, cand_sql: str
) -> None:
    base = _write(tmp_path / "b.parquet", f"SELECT i AS id, {base_sql} AS v FROM range(200) r(i)")
    cand = _write(tmp_path / "c.parquet", f"SELECT i AS id, {cand_sql} AS v FROM range(200) r(i)")
    policy = PolicyConfig(keys=("id",), deny_type_change=False)
    assert parqdiff.compare(base, cand, policy)["summary"]["drifted_rows"] == 200
    # 1e-5 is a common setting for float noise (NumPy, Polars), so it must not switch this off...
    noise = PolicyConfig(keys=("id",), deny_type_change=False, rtol=1e-5)
    assert parqdiff.compare(base, cand, noise)["summary"]["drifted_rows"] == 200
    # ...but a tolerance that is clearly meant for the data is respected.
    loose = PolicyConfig(keys=("id",), deny_type_change=False, rtol=1e-3)
    assert parqdiff.compare(base, cand, loose)["summary"]["drifted_rows"] == 0


def test_a_few_fractions_do_not_switch_off_id_protection(tmp_path: Path) -> None:
    src = "SELECT i AS id, CASE WHEN i = 7 THEN 5000007.25 ELSE 5000000 + i END::DOUBLE AS account FROM range(1000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (account + 1 AS account) FROM ({src})")
    assert parqdiff.compare(base, cand, ID)["summary"]["drifted_rows"] >= 999


def test_float_noise_still_passes_and_is_reported_as_within_tolerance(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", "SELECT i AS id, (1234567 + i)::DOUBLE AS whole, i / 7.0 AS v FROM range(200) r(i)")
    cand = _write(
        tmp_path / "c.parquet",
        "SELECT i AS id, (1234567 + i)::DOUBLE + 1e-7 AS whole, i / 7.0 * (1 + 1e-9) AS v FROM range(200) r(i)",
    )
    report = parqdiff.compare(base, cand, ID)
    assert report["gate_passed"] is True
    assert _column(report, "v")["status"] == "WITHIN_TOLERANCE"
    assert report["summary"]["columns_within_tolerance"] >= 1
    for text in (render_terminal(report), render_markdown(report)):
        assert "within tol" in text


# --- DataFrames, CSV files and names -----------------------------------------------------------


def test_pandas_index_is_data() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"city": ["a", "b", "c"], "rain": [1.0, 2.0, 3.0]})
    by_city = frame.groupby("city")[["rain"]].mean()
    rolled = by_city.copy()
    rolled.index = pd.Index(["c", "a", "b"], name="city")
    assert parqdiff.compare(by_city, by_city.copy())["verdict"] == "IDENTICAL"
    assert parqdiff.compare(by_city, rolled)["gate_passed"] is False
    assert parqdiff.compare(by_city, frame)["verdict"] == "IDENTICAL"

    # Missing text stays missing, whichever way the frame has to be handed to DuckDB.
    gaps = pd.DataFrame({"n": [1, 2, 3], "t": ["x", None, "z"]})
    assert parqdiff.profile(gaps.iloc[::-1])["columns"][1]["null_count"] == 1
    assert parqdiff.compare(gaps, gaps.iloc[::-1])["summary"]["exact_diff_rows"] == 0

    # The integer index that filtering or sorting leaves behind is not data.
    shuffled = frame.iloc[[2, 0, 1]]
    for same in (shuffled, frame.iloc[::-1]):
        report = parqdiff.compare(frame, same)
        assert report["gate_passed"] is True and report["summary"]["exact_diff_rows"] == 0

    clash = frame.set_index("city", drop=False)
    with pytest.raises(ParqDiffConfigError, match="share the name 'city'"):
        parqdiff.compare(frame, clash)


def test_pandas_frames_match_their_own_parquet_copy(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"city": ["a", "b", "c", "d"], "rain": [1.5, 2.5, 3.5, 4.5]})
    monthly = frame.set_index(pd.period_range("2024-01", periods=4, freq="M", name="month"))
    text_index = frame.set_index(pd.Index(list("wxyz")))
    for name, df in {
        "filtered": frame[frame.rain > 2],
        "text index": text_index,
        "categorical": frame.astype({"city": "category"}),
    }.items():
        path = tmp_path / "f.parquet"
        df.to_parquet(path)
        assert parqdiff.compare(path, df)["gate_passed"] is True, name
        assert parqdiff.compare(df, path)["gate_passed"] is True, name
    assert parqdiff.compare(monthly, monthly)["verdict"] == "IDENTICAL"
    assert parqdiff.compare(monthly, monthly.iloc[::-1].set_index(monthly.index))["gate_passed"] is False

    # An unnamed integer index might hold IDs, so ignoring it is said out loud.
    ids = frame.set_index(pd.Index([901, 902, 903, 904]))
    report = parqdiff.compare(ids, frame)
    assert "PANDAS_INDEX_NOT_COMPARED" in {w["code"] for w in report["warnings"]}


def test_csv_matches_its_own_typed_copy(tmp_path: Path) -> None:
    typed = _write(
        tmp_path / "t.parquet",
        "SELECT i AS id, '2024-01-0' || (1 + i % 9) AS day_text, CASE WHEN i % 2 = 0 THEN 'Yes' ELSE 'No' END AS flag, "
        "(i * 1.5)::DECIMAL(10, 2) AS price, i::DOUBLE AS n, '00' || i AS code FROM range(50) r(i)",
    )
    csv = _write(tmp_path / "t.csv", f"SELECT * FROM '{typed.as_posix()}'")
    for a, b in ((typed, csv), (csv, typed)):
        assert parqdiff.compare(a, b, ID)["verdict"] == "IDENTICAL"

    # Values that do not convert cleanly keep their own type and are still caught.
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT * REPLACE (CASE WHEN id = 3 THEN 'n/a' ELSE n::VARCHAR END AS n, price + 0.004 AS price) "
        f"FROM '{typed.as_posix()}') TO '{csv.as_posix()}' (HEADER)"
    )
    report = parqdiff.compare(typed, csv, PolicyConfig(keys=("id",), deny_type_change=False))
    assert "SCHEMA_INCOMPATIBLE_TYPE_CHANGED" in _codes(report)
    assert _column(report, "price")["mismatched_rows"] == 50


@pytest.mark.parametrize(
    ("text", "damaged"),
    [
        ("lpad((i * 37 % 100000)::VARCHAR, 5, '0')", "(i * 37 % 100000)::BIGINT"),  # zip codes
        ("lpad((i * 37 % 100000)::VARCHAR, 5, '0')", "(i * 37 % 100000)::DOUBLE"),
        ("(1212345678901234567 + i)::VARCHAR", "(1212345678901234567 + i)::DOUBLE"),  # long IDs
        ("strftime(TIMESTAMP '2024-01-01' + INTERVAL 1 HOUR * i, '%Y-%m-%d %H:%M:%S') || '-03:00'", "TIMESTAMP '2024-01-01' + INTERVAL 1 HOUR * i"),
        ("strftime(TIMESTAMP '2024-01-01' + INTERVAL 1 HOUR * i, '%Y-%m-%d %H:%M:%S')", "(TIMESTAMP '2024-01-01' + INTERVAL 1 HOUR * i)::DATE"),
        ("(i / 8.0)::VARCHAR", "(i / 8.0)::DECIMAL(10, 1)"),
        ("(123456789 + i)::VARCHAR", "(123456789 + i)::FLOAT"),
        ("(i + 0.123456789012)::VARCHAR", "(i + 0.123456789012)::FLOAT"),  # digits a FLOAT cannot hold
    ],
)
def test_reading_a_csv_with_the_other_types_never_hides_damage(
    tmp_path: Path, text: str, damaged: str
) -> None:
    csv = _write(tmp_path / "raw.csv", f"SELECT i AS id, {text} AS v FROM range(100) r(i)")
    typed = _write(tmp_path / "t.parquet", f"SELECT i AS id, {damaged} AS v FROM range(100) r(i)")
    for a, b in ((csv, typed), (typed, csv)):
        for keys in (("id",), ()):
            assert parqdiff.compare(a, b, PolicyConfig(keys=keys))["gate_passed"] is False


def test_leading_zeros_after_the_sampled_rows_are_kept(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    rows = [f"{i},{10000 + i % 80000}" for i in range(30_000)]
    good.write_text("id,zip\n" + "\n".join([*rows, "30000,01037"]) + "\n", encoding="utf-8")
    bad.write_text("id,zip\n" + "\n".join([*rows, "30000,1037"]) + "\n", encoding="utf-8")
    assert parqdiff.profile(good)["columns"][1]["type"] == "VARCHAR"
    assert parqdiff.compare(good, bad, ID)["gate_passed"] is False
    assert parqdiff.compare(good, good, ID)["verdict"] == "IDENTICAL"


def test_csv_with_a_late_odd_value_loads(tmp_path: Path) -> None:
    csv = tmp_path / "late.csv"
    csv.write_text("n\n" + "1\n" * 30_000 + "3.0M\n", encoding="utf-8")
    assert parqdiff.profile(csv)["columns"][0]["type"] == "VARCHAR"


def test_csv_in_another_encoding_says_what_to_do(tmp_path: Path) -> None:
    csv = tmp_path / "latin.csv"
    csv.write_bytes("id,name\n1,Café\n".encode("latin-1"))
    with pytest.raises(ParqDiffConfigError, match="not UTF-8.*iconv"):
        parqdiff.profile(csv)


def test_names_with_commas_and_spaces(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", 'SELECT i AS "angle(X,mean)", 1 AS " Price ", 1 AS z FROM range(9) r(i)')
    cand = _write(tmp_path / "c.parquet", 'SELECT i AS "angle(X,mean)", 2 AS " Price ", 2 AS z FROM range(9) r(i)')
    args = [str(base), str(cand), "--no-config", "--check", "--quiet", "--key", '"angle(X,mean)"']
    assert main(args) == 1
    assert main([*args, "--ignore-column", '" Price ",z']) == 0
    assert PolicyConfig(keys="id").keys == ("id",)
    with pytest.raises(AssertionError):
        parqdiff.assert_no_drift(base, cand, keys="angle(X,mean)")


def test_every_way_into_a_lakehouse_table_is_refused(tmp_path: Path) -> None:
    for name, marker in (("delta", "_delta_log/0.json"), ("ice", "metadata/v1.metadata.json")):
        table = tmp_path / "warehouse" / name
        part = table / "data" / "region=eu"
        part.mkdir(parents=True)
        (table / marker).parent.mkdir()
        (table / marker).write_text("{}", encoding="utf-8")
        one_file = _write(part / "part-0.parquet", "SELECT 1 AS id")
        for spec in (table, table / "data", part, tmp_path / "warehouse", f"{table.as_posix()}/data/*/*.parquet"):
            with pytest.raises(ParqDiffConfigError, match="deleted and old rows"):
                parqdiff.profile(spec)
        assert parqdiff.profile(one_file)["row_count"] == 1  # one named file is a clear choice
    # An unrelated "metadata" folder is not a table.
    plain = tmp_path / "plain"
    (plain / "metadata").mkdir(parents=True)
    _write(plain / "a.parquet", "SELECT 1 AS id")
    assert parqdiff.profile(plain)["row_count"] == 1


# --- honest reports ----------------------------------------------------------------------------


def test_example_changes_cover_every_changed_column(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", "SELECT i AS id, i AS a, i AS b, i AS c FROM range(50) r(i)")
    cand = _write(tmp_path / "c.parquet", "SELECT i AS id, i + 1 AS a, i + 2 AS b, i + 3 AS c FROM range(50) r(i)")
    text = render_terminal(parqdiff.compare(base, cand, ID)).split("Example Changes")[1]
    assert all(f": {col}: " in text for col in "abc")


def test_keyless_mode_does_not_call_a_shifted_column_identical(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", "SELECT i AS a, i % 97 AS v FROM range(970) r(i)")
    cand = _write(tmp_path / "c.parquet", "SELECT i AS a, (i + 1) % 97 AS v FROM range(970) r(i)")
    report = parqdiff.compare(base, cand)
    assert report["gate_passed"] is False
    assert _column(report, "v")["status"] == "SAME_STATS"
    assert "pass --key" in report["violations"][0]["message"]


def test_keyless_float_noise_passes_but_real_changes_do_not(tmp_path: Path) -> None:
    src = "SELECT 'c' || (hash(i) % 40) AS city, (hash(i * 7) % 100000) / 7.0 AS lat, (hash(i * 3) % 1000) / 9.0 AS v FROM range(5000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    noisy = f"SELECT city, lat * (1 + 1e-12) AS lat, v * (1 - 1e-12) AS v FROM ({src})"
    report = parqdiff.compare(base, _write(tmp_path / "c.parquet", noisy))
    assert (report["verdict"], report["summary"]["drifted_rows"]) == ("WITHIN_TOLERANCE", 0)
    assert _column(report, "city")["status"] == "IDENTICAL"
    assert _column(report, "lat")["status"] == "WITHIN_TOLERANCE"

    changed = f"SELECT city, lat, CASE WHEN lat < 1 THEN v + 0.01 ELSE v END AS v FROM ({noisy})"
    assert parqdiff.compare(base, _write(tmp_path / "c.parquet", changed))["gate_passed"] is False


def test_redaction_removes_extremes_and_percentiles(tmp_path: Path) -> None:
    src = "SELECT 2539 + i AS id, 98765.4321 - i AS salary, DATE '1987-06-05' + i::INT AS born FROM range(60) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN id < 2560 THEN 1 ELSE salary END AS salary) FROM ({src})")
    report = parqdiff.compare(base, cand, PolicyConfig(keys=("id",), redact_samples=True))
    text = json.dumps(report) + render_html(report) + render_markdown(report) + render_terminal(report)
    assert report["gate_passed"] is False
    for secret in ("98765", "98,76", "1987-0", "2539"):
        assert secret not in text


def test_profile_marks_estimates_and_confirms_unique_keys(tmp_path: Path, capsys: Any) -> None:
    path = _write(tmp_path / "big.parquet", "SELECT i AS id, 'k' || (hash(i) % 5000) AS code FROM range(600000) r(i)")
    assert main(["profile", str(path)]) == 0
    text = capsys.readouterr().out
    assert "unique_nonnull_keys: id" in text
    assert "distinct=600,000" in text and "distinct=~" in text and "p50=~" in text
    # An exact count on one side only must not look like drift.
    copy = _write(tmp_path / "copy.parquet", f"SELECT * REPLACE (CASE WHEN id = 5 THEN 'zz' ELSE code END AS code) FROM '{path.as_posix()}'")
    assert _column(parqdiff.compare(path, copy), "id")["status"] == "SAME_STATS"


# --- slices --------------------------------------------------------------------------------------


def test_float_ids_nulls_and_wide_tables_are_searched(tmp_path: Path) -> None:
    flags = ", ".join(f"(hash(i * 100 + {k}) % 9 = 0)::INT AS flag{k}" for k in range(50))
    src = (
        "SELECT i AS id, (10000 + hash(i) % 300)::DOUBLE AS customer, "
        f"CASE WHEN hash(i + 5) % 10 = 0 THEN NULL ELSE i / 7.0 END AS reading, {flags}, "
        "(i % 997)::DOUBLE + 0.5 AS price FROM range(20000) r(i)"
    )
    base = _write(tmp_path / "b.parquet", src)
    bad = sorted(random.Random(3).sample(range(10000, 10300), 3))
    for where, column, values in (
        (f"customer IN ({', '.join(map(str, bad))})", "customer", [str(b) for b in bad]),
        ("reading IS NULL", "reading", ["<NULL>"]),
        ("flag49 = 1", "flag49", ["1"]),
    ):
        cand = _write(
            tmp_path / "c.parquet",
            f"SELECT * REPLACE (CASE WHEN {where} THEN 0 ELSE price END AS price) FROM ({src})",
        )
        report = parqdiff.compare(base, cand, ID)
        (top,) = report["root_cause_slices"]
        assert (top["column"], sorted(top["values"])) == (column, values)
        assert "Not searched: " in render_terminal(report)
        assert {s["column"] for s in report["slice_search"]["skipped"]} >= {"reading"}


def test_renamed_category_is_named_by_its_old_value(tmp_path: Path) -> None:
    src = "SELECT i AS id, 'r' || (hash(i) % 6) AS region, 'p' || (hash(i + 1) % 4) AS plan FROM range(5000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN region = 'r2' THEN 'R-2' ELSE region END AS region) FROM ({src})")
    (top,) = parqdiff.compare(base, cand, ID)["root_cause_slices"]
    assert (top["column"], top["value"], top["target_column"]) == ("region", "r2", "region")


def test_random_new_nulls_are_not_blamed_on_values_being_present(tmp_path: Path) -> None:
    # `b` is present mostly where `a` is, as weather readings from the same station are.
    src = (
        "SELECT i AS id, CASE WHEN hash(i) % 10 < 4 THEN NULL ELSE i / 7.0 END AS a, "
        "CASE WHEN hash(i) % 10 < 4 OR hash(i + 1) % 50 = 0 THEN NULL ELSE i / 9.0 END AS b FROM range(20000) r(i)"
    )
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN hash(id * 7) % 25 = 0 THEN NULL ELSE a END AS a) FROM ({src})")
    assert parqdiff.compare(base, cand, ID)["root_cause_slices"] == []

    # The other way round is a real finding: every NULL was filled in.
    filled = _write(tmp_path / "f.parquet", f"SELECT * REPLACE (coalesce(a, 0) AS a) FROM ({src})")
    (top,) = parqdiff.compare(base, filled, ID)["root_cause_slices"]
    assert (top["column"], top["value"], top["share_of_all_drift_pct"]) == ("a", "<NULL>", 100.0)


def test_scattered_days_are_summarised(tmp_path: Path) -> None:
    src = "SELECT i AS id, DATE '2026-01-01' + (i % 300)::INT AS day, 1.5 AS v FROM range(30000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN id % 300 < 60 AND id % 2 = 0 THEN 9 ELSE v END AS v) FROM ({src})")
    (top,) = parqdiff.compare(base, cand, ID)["root_cause_slices"]
    assert top["value"] == "30 days between 2026-01-01 and 2026-02-28"


def test_overwriting_with_a_common_value_is_not_blamed_on_the_other_values(tmp_path: Path) -> None:
    src = "SELECT i AS id, CASE WHEN hash(i) % 10 < 5 THEN 'common' ELSE 't' || (hash(i) % 10) END AS kind FROM range(20000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN hash(id * 11) % 50 = 0 THEN 'common' ELSE kind END AS kind) FROM ({src})")
    assert parqdiff.compare(base, cand, ID)["root_cause_slices"] == []


def test_a_slice_that_covers_almost_everything_is_not_reported(tmp_path: Path) -> None:
    # The real culprit (a continuous column) cannot be searched, and `rare = 0` says next to nothing.
    src = "SELECT i AS id, (i % 10 = 0)::INT AS rare, i / 7.0 AS x, 1.5 AS v FROM range(20000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN rare = 0 AND x < 20 THEN 9 ELSE v END AS v) FROM ({src})")
    report = parqdiff.compare(base, cand, ID)
    assert report["summary"]["drifted_rows"] > 100
    assert report["root_cause_slices"] == []
    assert "No slice stands out" in render_terminal(report)


def test_running_out_of_memory_in_the_slice_search_keeps_the_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parqdiff import slices

    src = "SELECT i AS id, 'r' || (i % 5) AS region, i % 3 AS k, 1.5 AS v FROM range(1000) r(i)"
    base = _write(tmp_path / "b.parquet", src)
    cand = _write(tmp_path / "c.parquet", f"SELECT * REPLACE (CASE WHEN region = 'r2' THEN 9 ELSE v END AS v) FROM ({src})")
    real = slices._count_values

    def limited(con: Any, rows_sql: Any, dim_ids: list[int], *rest: Any) -> Any:
        if len(dim_ids) > 1 or dim_ids == [1]:
            raise duckdb.OutOfMemoryException("no room")
        return real(con, rows_sql, dim_ids, *rest)

    monkeypatch.setattr(slices, "_count_values", limited)
    report = parqdiff.compare(base, cand, ID)
    assert report["summary"]["drifted_rows"] == 200
    assert [s["value"] for s in report["root_cause_slices"]] == ["r2"]
    assert report["slice_search"]["out_of_memory"] == ["k"]
    assert "out of memory" in render_terminal(report)


def test_small_memory_limit_uses_fewer_threads(tmp_path: Path) -> None:
    from parqdiff.io_sandbox import resolve_dataset, sandboxed_diff_session

    assert (_memory_bytes("512MB"), _memory_bytes("1.5 GiB")) == (512_000_000, 1_610_612_736)
    ds = resolve_dataset(_write(tmp_path / "b.parquet", "SELECT 1 AS id"))
    with sandboxed_diff_session(ds, None, memory_limit="256MB") as con:
        assert con.execute("SELECT current_setting('threads')").fetchone()[0] <= 2
    with sandboxed_diff_session(ds, None, memory_limit="256MB", threads=3) as con:
        assert con.execute("SELECT current_setting('threads')").fetchone()[0] == 3


@pytest.mark.parametrize("encoding", ["cp1252", "cp437", "ascii"])
def test_consoles_with_few_characters_do_not_crash(tmp_path: Path, encoding: str) -> None:
    """Windows pipes and log files often use cp1252. A crash there looked like a failed gate."""
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    good.write_text("id,name,v\n1,Zoë 日本,1.5\n2,b,2.5\n", encoding="utf-8")
    bad.write_text("id,name,v\n1,Zoë 日本,1.5\n2,Ωmega,9.5\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"}

    def run(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [sys.executable, "-c", "import sys; from parqdiff.cli import main; sys.exit(main())", *args],
            capture_output=True, env=env, check=False,
        )

    compare = ("--key", "id", "--no-config", "--check")
    assert run(str(good), str(good), *compare).returncode == 0
    changed = run(str(good), str(bad), *compare)
    assert changed.returncode == 1 and b"VALUE_DRIFT_EXCEEDED" in changed.stdout
    assert changed.stderr == b""
    assert run("profile", str(bad)).returncode == 0
    assert "Zoë 日本".encode() in run("textconv", str(bad)).stdout  # git reads UTF-8


# In upper case, because DuckDB ignores case. The first two are also used as the key.
_CLASHING_NAMES = (
    "_KCNT", "_PQ_KCNT", "_PQ_S", "_PQ_NET", "_PQ_D", "_PQ_N", "_PQ_I", "_PQ_ID", "_PQ_G", "_PQ_O", "__pq_id",
)


@pytest.mark.parametrize("value", ["0", "'abc'[i % 3 + 1]"])
@pytest.mark.parametrize("mode", ["keyless", "duplicate keys", "as key"])
def test_column_names_never_change_the_result(tmp_path: Path, mode: str, value: str) -> None:
    """parqdiff adds columns of its own in SQL. A data column with the same name once hid drift."""

    def results(names: tuple[str, ...]) -> list[Any]:
        def rows(source: str, amount: str) -> str:
            extra = "".join(
                f', {"i" if mode == "as key" and n in names[:2] else value} AS "{n}"' for n in names
            )
            return (
                f"SELECT i // 8 AS id, 'uvwxyz'[i % 6 + 1] AS cat{extra}, {amount} AS amt "
                f"FROM (SELECT {source} AS i FROM range(1200) t(j))"
            )

        # Row 3 is there four times. The drifted file has one copy less, and row 4 twice.
        same, moved = "greatest(j, 3)", "CASE WHEN j = 0 THEN 4 ELSE greatest(j, 3) END"
        amount = "(i * 1.37::DOUBLE + 0.1)"
        base = _write(tmp_path / "b.parquet", rows(same, amount))
        keys = {"keyless": (), "duplicate keys": ("id",), "as key": names[:2]}[mode]
        out: list[Any] = []
        for source, change, passes in (
            (moved, f"{amount} + 5 * (i % 6 = 2)::INT", False),
            (same, f"{amount} * (1 + 1e-10)", True),
        ):
            cand = _write(tmp_path / "c.parquet", rows(source, change))
            report = parqdiff.compare(base, cand, PolicyConfig(keys=keys, deny_duplicate_keys=False))
            assert report["gate_passed"] is passes
            slices = [(s["column"], s["value"], s["lift"]) for s in report["root_cause_slices"]]
            part = {k: report[k] for k in ("verdict", "summary", "key_integrity", "columns")}
            text = json.dumps([part, slices])
            for i, name in enumerate(names):
                text = text.replace(f'"{name}"', f'"column {i}"')
            out.append(json.loads(text))
        return out

    assert results(_CLASHING_NAMES) == results(tuple(f"plain_{i}" for i in range(len(_CLASHING_NAMES))))


def test_a_rejected_query_is_reported_as_a_bug_in_parqdiff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    path = _write(tmp_path / "a.parquet", "SELECT 1 AS id, 2.5 AS v")
    monkeypatch.setattr("parqdiff.engine._comparable_projections", lambda cols, *a: (["no_such"] * 2,) * 2)
    with pytest.raises(parqdiff.ParqDiffError, match="bug in parqdiff, not a problem with your data"):
        parqdiff.compare(path, path)
    assert main([str(path), str(path), "--no-config"]) == 2
    assert "corrupt" not in capsys.readouterr().err


def test_a_bug_in_parqdiff_does_not_look_like_bad_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    path = _write(tmp_path / "a.parquet", "SELECT 1 AS id")
    monkeypatch.setattr("parqdiff.cli.compare", lambda *a, **k: 1 / 0)
    assert main([str(path), str(path), "--no-config"]) == 2
    assert "internal error" in capsys.readouterr().err


def test_pytest_failure_does_not_print_library_source(tmp_path: Path) -> None:
    base = _write(tmp_path / "b.parquet", "SELECT 1 AS id, 1.5 AS v")
    cand = _write(tmp_path / "c.parquet", "SELECT 1 AS id, 9.5 AS v")
    test = tmp_path / "test_x.py"
    test.write_text(
        f"import parqdiff\ndef test_it():\n    parqdiff.assert_no_drift({str(base)!r}, {str(cand)!r}, keys='id')\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(test)],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )
    assert run.returncode == 1
    assert "VALUE_DRIFT_EXCEEDED" in run.stdout
    assert "eff_policy" not in run.stdout
