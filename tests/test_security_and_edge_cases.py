"""Adversarial security, numerical precision, NaN/Inf, GeoParquet, and fail-closed tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pytest

import parqdiff
from parqdiff.cli import main
from parqdiff.policy import ParqDiffConfigError, PolicyConfig, load_policy_toml
from parqdiff.reports import render_html, render_markdown


def test_64bit_integer_precision_preserved_without_float53_loss(tmp_path: Path) -> None:
    """2^53 + 1 and 2^53 + 2 collapse to the same IEEE-754 float64; exact int mode must catch +1!"""
    p1 = tmp_path / "int64_a.parquet"
    p2 = tmp_path / "int64_b.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"COPY (SELECT 1 AS id, CAST(9007199254740993 AS BIGINT) AS snowflake_id) "
            f"TO '{str(p1).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY (SELECT 1 AS id, CAST(9007199254740994 AS BIGINT) AS snowflake_id) "
            f"TO '{str(p2).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET)"
        )
    finally:
        con.close()

    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), atol=0.0, rtol=0.0, fail_on_drift=True))
    assert rep["verdict"] == "DRIFT_DETECTED"
    assert rep["summary"]["drifted_rows"] == 1
    cols = {c["name"]: c for c in rep["columns"]}
    assert cols["snowflake_id"]["mismatched_rows"] == 1


def test_nan_and_infinity_floats_serialize_cleanly_with_allow_nan_false(tmp_path: Path) -> None:
    p1 = tmp_path / "nan1.parquet"
    p2 = tmp_path / "nan2.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"COPY ("
            f"SELECT 1 AS id, CAST('NaN' AS DOUBLE) AS x UNION ALL "
            f"SELECT 2, CAST('Infinity' AS DOUBLE) UNION ALL "
            f"SELECT 3, CAST('-Infinity' AS DOUBLE) UNION ALL "
            f"SELECT 4, 1.5"
            f") TO '{str(p1).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY ("
            f"SELECT 1 AS id, CAST('NaN' AS DOUBLE) AS x UNION ALL "
            f"SELECT 2, CAST('-Infinity' AS DOUBLE) UNION ALL "
            f"SELECT 3, CAST('-Infinity' AS DOUBLE) UNION ALL "
            f"SELECT 4, CAST('NaN' AS DOUBLE)"
            f") TO '{str(p2).replace(chr(39), chr(39)*2)}' (FORMAT PARQUET)"
        )
    finally:
        con.close()

    # Self-comparison with NaN and +-Inf must be IDENTICAL (NaN == NaN, +Inf == +Inf)
    rep_same = parqdiff.compare(p1, p1, PolicyConfig(keys=("id",), fail_on_drift=True))
    assert rep_same["verdict"] == "IDENTICAL"
    json.dumps(rep_same, allow_nan=False)

    # Cross comparison catches id=2 (+Inf vs -Inf) and id=4 (1.5 vs NaN), while id=1 & id=3 match!
    rep_diff = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), fail_on_drift=True))
    assert rep_diff["summary"]["drifted_rows"] == 2
    json.dumps(rep_diff, allow_nan=False)
    html_doc = render_html(rep_diff)
    assert "parqdiff-data" in html_doc


def test_sql_injection_filenames_and_xss_markdown_column_names_neutralized(tmp_path: Path) -> None:
    # Double quotes are illegal in Windows NTFS paths; test single quotes + semicolons + SQL comments everywhere.
    sub = tmp_path / ("weird'dir;DROP" if os.name == "nt" else "weird'dir\"name;DROP")
    sub.mkdir()
    p1 = sub / "a'1;SELECT.parquet"
    p2 = sub / ("b'2--evil.parquet" if os.name == "nt" else 'b"2--evil.parquet')

    evil_col = 'amt"|`<script>alert(1)</script><img src=x onerror=alert(2)>'
    qcol = '"' + evil_col.replace('"', '""') + '"'

    con = duckdb.connect(":memory:")
    try:
        p1_lit = "'" + str(p1).replace("'", "''") + "'"
        p2_lit = "'" + str(p2).replace("'", "''") + "'"
        con.execute(
            f"COPY (SELECT '<script>k1</script>' AS id, 10.0 AS {qcol}) TO {p1_lit} (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY (SELECT '<script>k1</script>' AS id, 99.0 AS {qcol}) TO {p2_lit} (FORMAT PARQUET)"
        )
    finally:
        con.close()

    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), fail_on_drift=True))
    assert rep["summary"]["drifted_rows"] == 1

    html_doc = render_html(rep)
    # Raw unescaped <script>alert(1)</script> or <img src=x onerror=...> must NEVER appear in HTML!
    assert "<script>alert(1)</script>" not in html_doc
    assert "<img src=x onerror=alert(2)>" not in html_doc
    assert "<script>k1</script>" not in html_doc
    assert "https://fonts." not in html_doc

    md_doc = render_markdown(rep)
    assert "<img src=x" not in md_doc


def test_redact_samples_hashes_pii_keys_and_values(tmp_path: Path) -> None:
    p1 = tmp_path / "pii1.parquet"
    p2 = tmp_path / "pii2.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"COPY (SELECT 'alice@secret.example' AS email, 'SSN-999-88-7777' AS ssn, 'tier_a' AS seg) "
            f"TO '{str(p1)}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY (SELECT 'alice@secret.example' AS email, 'SSN-111-22-3333' AS ssn, 'tier_a' AS seg) "
            f"TO '{str(p2)}' (FORMAT PARQUET)"
        )
    finally:
        con.close()

    rep = parqdiff.compare(
        p1, p2, PolicyConfig(keys=("email",), redact_samples=True, fail_on_drift=True)
    )
    serialized = json.dumps(rep)
    html_doc = render_html(rep)
    assert "alice@secret.example" not in serialized
    assert "SSN-999-88-7777" not in serialized
    assert "SSN-111-22-3333" not in html_doc
    assert "<redacted:" in serialized


def test_remote_uris_and_escaping_symlinks_rejected_fail_closed(tmp_path: Path) -> None:
    local_p = tmp_path / "ok.parquet"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT 1 AS id) TO '{str(local_p)}' (FORMAT PARQUET)")
    con.close()

    for remote in (
        "https://example.com/data.parquet",
        "http://169.254.169.254/latest/meta-data/",
        "s3://prod-bucket/data.parquet",
        "gs://prod-bucket/data.parquet",
        "hf://datasets/org/repo/data.parquet",
    ):
        assert main([remote, str(local_p)]) == 2

    # Symlink escaping partitioned directory must fail closed
    outside = tmp_path / "outside_secret.parquet"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT 1 AS id) TO '{str(outside)}' (FORMAT PARQUET)")
    con.close()

    part_dir = tmp_path / "dataset_dir"
    part_dir.mkdir()
    try:
        os.symlink(outside, part_dir / "escape.parquet")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")

    with pytest.raises(ParqDiffConfigError, match="symlink escaping"):
        parqdiff.compare(part_dir, local_p)


def test_toml_config_fail_closed_and_receipt_tampering_caught(tmp_path: Path) -> None:
    bad_section = tmp_path / "bad1.toml"
    bad_section.write_text("[unknown]\nx = 1\n", encoding="utf-8")
    assert main(["validate", str(bad_section)]) == 2

    bad_bool_float = tmp_path / "bad2.toml"
    bad_bool_float.write_text("[diff]\natol = true\n", encoding="utf-8")
    with pytest.raises(ParqDiffConfigError, match="finite number"):
        load_policy_toml(bad_bool_float)

    bad_overlap = tmp_path / "bad3.toml"
    bad_overlap.write_text('[diff]\nkeys = ["id"]\nignore_columns = ["id"]\n', encoding="utf-8")
    with pytest.raises(ParqDiffConfigError, match="cannot also be ignored"):
        load_policy_toml(bad_overlap)

    valid_toml = tmp_path / ".parqdiff.toml"
    valid_toml.write_text(
        '[diff]\nkeys = ["id"]\natol = 1e-6\n[gates]\nfail_on_drift = true\nmax_null_delta_pct = 0.5\n',
        encoding="utf-8",
    )
    assert main(["validate", str(valid_toml)]) == 0

    # Tamper with a valid receipt and ensure verify-receipt rejects it
    p1 = tmp_path / "r1.parquet"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT 1 AS id, 2.0 AS val) TO '{str(p1)}' (FORMAT PARQUET)")
    con.close()
    rec_file = tmp_path / "rec.json"
    assert main([str(p1), str(p1), "--key", "id", "--receipt-out", str(rec_file), "--quiet"]) == 0

    rec_data = json.loads(rec_file.read_text(encoding="utf-8"))
    rec_data["verdict"] = "DRIFT_DETECTED"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(rec_data), encoding="utf-8")
    assert main(["verify-receipt", str(tampered)]) == 1


def test_geoparquet_crs_change_detected(tmp_path: Path) -> None:
    p1 = tmp_path / "geo1.parquet"
    p2 = tmp_path / "geo2.parquet"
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

    # Valid 21-byte little-endian WKB Point(1.0, 2.0) + corrupt WKB fail-closed check
    wkb_point_hex = "0101000000000000000000f03f0000000000000040"
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"COPY (SELECT 1 AS id, from_hex('{wkb_point_hex}') AS geometry) TO '{str(p1)}' "
            f"(FORMAT PARQUET, KV_METADATA {{geo: '{meta_4326}'}})"
        )
        con.execute(
            f"COPY (SELECT 1 AS id, from_hex('{wkb_point_hex}') AS geometry) TO '{str(p2)}' "
            f"(FORMAT PARQUET, KV_METADATA {{geo: '{meta_3857}'}})"
        )
    finally:
        con.close()

    rep = parqdiff.compare(p1, p2, PolicyConfig(keys=("id",), fail_on_drift=True))
    codes = {v["code"] for v in rep["violations"]}
    assert "GEOPARQUET_CRS_CHANGED" in codes

    # Corrupt WKB geometry blob must fail closed as ParqDiffConfigError (exit 2)
    corrupt_geo = tmp_path / "corrupt_geo.parquet"
    con = duckdb.connect(":memory:")
    con.execute(
        f"COPY (SELECT 1 AS id, '\\x01'::BLOB AS geometry) TO '{str(corrupt_geo)}' "
        f"(FORMAT PARQUET, KV_METADATA {{geo: '{meta_4326}'}})"
    )
    con.close()
    # DuckDB 1.5 parses geometry itself and refuses the file; older versions compare the raw bytes.
    parses_geometry = tuple(int(x) for x in duckdb.__version__.split(".")[:2]) >= (1, 5)
    assert main([str(corrupt_geo), str(p1), "--check", "--no-config"]) == (2 if parses_geometry else 1)
