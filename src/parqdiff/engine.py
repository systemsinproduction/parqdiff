"""Out-of-core 6-layer semantic diff, distribution drift, and slice attribution engine."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
from pathlib import Path
import time
from typing import Any

import duckdb

from .io_sandbox import (
    extract_parquet_footer_info,
    open_sandboxed_diff_session,
    quote_ident,
    resolve_dataset,
)
from .policy import DiffViolationError, ParqDiffConfigError, PolicyConfig
from .receipt import build_receipt

TOOL_VERSION = "0.1.0"

_FLOAT_PREFIXES = ("FLOAT", "DOUBLE", "REAL")
_INT_TYPES = frozenset(
    {
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
    }
)
_SCALE_FACTORS: tuple[tuple[float, str], ...] = (
    (1000.0, "~1000x scale jump (e.g. seconds -> milliseconds or kg -> g)"),
    (0.001, "~0.001x scale drop (e.g. milliseconds -> seconds)"),
    (100.0, "~100x scale jump (e.g. dollars -> cents or ratio -> percent)"),
    (0.01, "~0.01x scale drop (e.g. cents -> dollars or percent -> ratio)"),
    (1_000_000.0, "~1,000,000x scale jump (e.g. seconds -> microseconds)"),
    (1e-6, "~1e-6x scale drop (e.g. microseconds -> seconds)"),
    (60.0, "~60x scale jump (e.g. hours/minutes -> minutes/seconds)"),
    (1.0 / 60.0, "~1/60x scale drop (e.g. seconds/minutes -> minutes/hours)"),
    (3600.0, "~3600x scale jump (e.g. hours -> seconds)"),
    (1.0 / 3600.0, "~1/3600x scale drop (e.g. seconds -> hours)"),
)


def classify_duck_type(raw_type: str) -> str:
    """Classify a DuckDB column type into semantic families."""
    t = raw_type.strip().upper()
    if t in _INT_TYPES:
        return "integer"
    if t.startswith(("DECIMAL", "NUMERIC")):
        return "decimal"
    if t.startswith(_FLOAT_PREFIXES):
        return "float"
    if t == "BOOLEAN":
        return "boolean"
    if any(
        t.startswith(p)
        for p in ("DATE", "TIME", "TIMESTAMP", "TIMESTAMPTZ", "INTERVAL")
    ):
        return "temporal"
    if any(t.startswith(p) for p in ("VARCHAR", "CHAR", "TEXT", "UUID", "ENUM")):
        return "string"
    return "complex"


def _temporal_subdomain(upper_type: str) -> str:
    if upper_type.startswith("INTERVAL"):
        return "interval"
    if upper_type.startswith("TIME") and not upper_type.startswith("TIMESTAMP"):
        return "time"
    return "datetime"


def is_numeric_family(family: str) -> bool:
    return family in ("integer", "decimal", "float")


def _clean_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0:
        return 0.0
    return float(f"{f:.12g}")


def _format_cell_val(
    val: Any,
    *,
    redact: bool = False,
    redact_key: bytes = b"",
) -> str | None:
    if val is None:
        return None
    s = str(val)
    if redact:
        key_bytes = redact_key or os.urandom(32)
        digest = hmac.new(
            key_bytes, s.encode("utf-8", errors="replace"), hashlib.sha256
        ).hexdigest()[:10]
        return f"<redacted:{digest}>"
    if len(s) > 120:
        return s[:117] + "..."
    return s


def _describe_view(con: duckdb.DuckDBPyConnection, view_name: str) -> list[tuple[str, str]]:
    sql = f"DESCRIBE SELECT * FROM {quote_ident(view_name)}"  # nosec B608
    rows = con.execute(sql).fetchall()
    return [(str(r[0]), str(r[1])) for r in rows]


def _types_compatible_for_value_diff(t1: str, t2: str) -> tuple[bool, str | None]:
    """Return whether two types can still be value-compared and classify any type mutation."""
    u1, u2 = t1.strip().upper(), t2.strip().upper()
    if u1 == u2:
        return True, None
    f1, f2 = classify_duck_type(u1), classify_duck_type(u2)
    if f1 == "temporal" and f2 == "temporal":
        if _temporal_subdomain(u1) != _temporal_subdomain(u2):
            return False, "incompatible_type_changed"
        tz1 = "TIME ZONE" in u1 or "TIMESTAMPTZ" in u1
        tz2 = "TIME ZONE" in u2 or "TIMESTAMPTZ" in u2
        if tz1 != tz2:
            return False, "timezone_changed"
        return True, "temporal_precision_changed"
    if is_numeric_family(f1) and is_numeric_family(f2):
        return True, "numeric_type_changed"
    if f1 == f2 == "string":
        return True, "string_type_changed"
    return False, "incompatible_type_changed"


def _profile_column(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    col_name: str,
    raw_type: str,
    total_rows: int,
    *,
    redact: bool = False,
    redact_key: bytes = b"",
) -> dict[str, Any]:
    qv = quote_ident(view_name)
    qc = quote_ident(col_name)
    fam = classify_duck_type(raw_type)
    prof: dict[str, Any] = {
        "type": raw_type,
        "family": fam,
        "null_count": 0,
        "null_pct": 0.0,
        "distinct_count": None,
    }
    if total_rows == 0:
        return prof

    null_sql = f"SELECT COUNT(*) FILTER (WHERE {qc} IS NULL) FROM {qv}"  # nosec B608
    null_row = con.execute(null_sql).fetchone()
    null_cnt = int(null_row[0] or 0) if null_row else 0
    prof["null_count"] = null_cnt
    prof["null_pct"] = round((null_cnt * 100.0) / total_rows, 4)

    try:
        if total_rows <= 2_000_000:
            dist_sql = f"SELECT COUNT(DISTINCT {qc}) FROM {qv}"  # nosec B608
        else:
            dist_sql = f"SELECT APPROX_COUNT_DISTINCT({qc}) FROM {qv}"  # nosec B608
        d_row = con.execute(dist_sql).fetchone()
        if d_row and d_row[0] is not None:
            prof["distinct_count"] = int(d_row[0])
    except duckdb.Error:
        prof["distinct_count"] = None

    if is_numeric_family(fam):
        if fam == "float":
            nan_sql = (
                f"SELECT "  # nosec B608
                f"COUNT(*) FILTER (WHERE {qc} IS NOT NULL AND isnan(CAST({qc} AS DOUBLE))), "
                f"COUNT(*) FILTER (WHERE {qc} IS NOT NULL AND isinf(CAST({qc} AS DOUBLE))) "
                f"FROM {qv}"
            )
            nan_row = con.execute(nan_sql).fetchone()
            nan_cnt = int(nan_row[0] or 0) if nan_row else 0
            inf_cnt = int(nan_row[1] or 0) if nan_row else 0
            finite_pred = (
                f"{qc} IS NOT NULL AND NOT isnan(CAST({qc} AS DOUBLE)) "
                f"AND NOT isinf(CAST({qc} AS DOUBLE))"
            )
        else:
            nan_cnt = 0
            inf_cnt = 0
            finite_pred = f"{qc} IS NOT NULL"

        prof["nan_count"] = nan_cnt
        prof["inf_count"] = inf_cnt

        num_sql = (
            f"SELECT "  # nosec B608
            f"COUNT(*), "
            f"COUNT(*) FILTER (WHERE CAST({qc} AS DOUBLE) = 0.0), "
            f"MIN(CAST({qc} AS DOUBLE)), "
            f"QUANTILE_CONT(CAST({qc} AS DOUBLE), 0.05), "
            f"QUANTILE_CONT(CAST({qc} AS DOUBLE), 0.50), "
            f"QUANTILE_CONT(CAST({qc} AS DOUBLE), 0.95), "
            f"MAX(CAST({qc} AS DOUBLE)), "
            f"AVG(CAST({qc} AS DOUBLE)), "
            f"STDDEV_SAMP(CAST({qc} AS DOUBLE)) "
            f"FROM {qv} WHERE {finite_pred}"
        )
        num_row = con.execute(num_sql).fetchone()
        if num_row and int(num_row[0] or 0) > 0:
            prof["finite_count"] = int(num_row[0])
            prof["zero_count"] = int(num_row[1] or 0)
            prof["min"] = _clean_float(num_row[2])
            prof["p05"] = _clean_float(num_row[3])
            prof["p50"] = _clean_float(num_row[4])
            prof["p95"] = _clean_float(num_row[5])
            prof["max"] = _clean_float(num_row[6])
            prof["mean"] = _clean_float(num_row[7])
            prof["stddev"] = _clean_float(num_row[8])
        else:
            prof["finite_count"] = 0
            prof["zero_count"] = 0
    elif fam in ("string", "boolean"):
        d_cnt = prof.get("distinct_count")
        if d_cnt is not None and 0 < d_cnt <= 50:
            top_sql = (
                f"SELECT CAST({qc} AS VARCHAR), COUNT(*) AS c "  # nosec B608
                f"FROM {qv} WHERE {qc} IS NOT NULL "
                f"GROUP BY 1 ORDER BY c DESC, 1 ASC LIMIT 10"
            )
            top_rows = con.execute(top_sql).fetchall()
            prof["top_values"] = [
                {
                    "value": _format_cell_val(r[0], redact=redact, redact_key=redact_key),
                    "count": int(r[1]),
                    "pct": round((int(r[1]) * 100.0) / total_rows, 3),
                }
                for r in top_rows
            ]
            if not redact and d_cnt <= 30:
                cat_sql = (
                    f"SELECT DISTINCT CAST({qc} AS VARCHAR) FROM {qv} "  # nosec B608
                    f"WHERE {qc} IS NOT NULL ORDER BY 1 ASC"
                )
                cat_rows = con.execute(cat_sql).fetchall()
                prof["categories"] = [str(r[0]) for r in cat_rows]
    elif fam == "temporal":
        ts_sql = (
            f"SELECT CAST(MIN({qc}) AS VARCHAR), CAST(MAX({qc}) AS VARCHAR) "  # nosec B608
            f"FROM {qv} WHERE {qc} IS NOT NULL"
        )
        t_row = con.execute(ts_sql).fetchone()
        if t_row:
            prof["min_ts"] = t_row[0]
            prof["max_ts"] = t_row[1]

    return prof


def _detect_unit_flip(
    base_prof: dict[str, Any], cand_prof: dict[str, Any]
) -> dict[str, Any] | None:
    if not (
        is_numeric_family(base_prof.get("family", ""))
        and is_numeric_family(cand_prof.get("family", ""))
    ):
        return None
    b_cnt = int(base_prof.get("finite_count") or 0)
    c_cnt = int(cand_prof.get("finite_count") or 0)
    if b_cnt < 10 or c_cnt < 10:
        return None
    b_p50 = base_prof.get("p50")
    c_p50 = cand_prof.get("p50")
    b_mean = base_prof.get("mean")
    c_mean = cand_prof.get("mean")
    if (
        b_p50 is None
        or c_p50 is None
        or b_mean is None
        or c_mean is None
        or abs(b_p50) < 1e-12
        or abs(b_mean) < 1e-12
    ):
        return None
    r_p50 = c_p50 / b_p50
    r_mean = c_mean / b_mean
    if r_p50 <= 0 or r_mean <= 0:
        return None
    for factor, hint in _SCALE_FACTORS:
        lo, hi = factor * 0.90, factor * 1.10
        if (lo <= r_p50 <= hi) and (lo <= r_mean <= hi):
            return {
                "factor": factor,
                "ratio_p50": round(r_p50, 4),
                "ratio_mean": round(r_mean, 4),
                "hint": hint,
            }
    return None


def _exact_abs_delta_sql(lhs: str, rhs: str, f1: str, f2: str) -> str:
    """Overflow-free exact magnitude |lhs - rhs| preserving >53-bit integer & DECIMAL(38) precision."""
    if f1 in ("integer", "decimal") and f2 in ("integer", "decimal"):
        return (
            f"(CASE WHEN ({lhs} >= 0 AND {rhs} >= 0) OR ({lhs} < 0 AND {rhs} < 0) "
            f"THEN CAST(GREATEST({lhs}, {rhs}) - LEAST({lhs}, {rhs}) AS DOUBLE) "
            f"ELSE ABS(CAST({lhs} AS DOUBLE) - CAST({rhs} AS DOUBLE)) END)"
        )
    return f"ABS(CAST({lhs} AS DOUBLE) - CAST({rhs} AS DOUBLE))"


def _build_mismatch_sql(
    lhs: str,
    rhs: str,
    bt: str,
    ct: str,
    f1: str,
    f2: str,
    atol: float,
    rtol: float,
) -> str:
    """SQL boolean expression evaluating True iff lhs and rhs differ beyond policy tolerances."""
    # Integer-to-integer comparisons are ALWAYS exact (never weakened by float --atol/--rtol or 53-bit DOUBLE casts)
    if f1 == "integer" and f2 == "integer":
        return f"({lhs} IS DISTINCT FROM {rhs})"

    if is_numeric_family(f1) and is_numeric_family(f2):
        if f1 in ("integer", "decimal") and f2 in ("integer", "decimal") and atol == 0.0 and rtol == 0.0:
            return f"({lhs} IS DISTINCT FROM {rhs})"
        dl = f"CAST({lhs} AS DOUBLE)"
        dr = f"CAST({rhs} AS DOUBLE)"
        atol_lit = repr(float(atol))
        rtol_lit = repr(float(rtol))
        abs_diff = _exact_abs_delta_sql(lhs, rhs, f1, f2)
        nan_checks = (
            f"WHEN isnan({dl}) AND isnan({dr}) THEN FALSE "
            f"WHEN isnan({dl}) OR isnan({dr}) THEN TRUE "
            f"WHEN isinf({dl}) OR isinf({dr}) THEN ({dl} != {dr}) "
            if ("float" in (f1, f2))
            else ""
        )
        return (
            f"(CASE "
            f"WHEN {lhs} IS NULL AND {rhs} IS NULL THEN FALSE "
            f"WHEN {lhs} IS NULL OR {rhs} IS NULL THEN TRUE "
            f"{nan_checks}"
            f"ELSE {abs_diff} > ({atol_lit} + {rtol_lit} * ABS({dl})) "
            f"END)"
        )

    if f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper():
        return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"
    return f"({lhs} IS DISTINCT FROM {rhs})"


def _build_exact_diff_sql(lhs: str, rhs: str, bt: str, ct: str, f1: str, f2: str) -> str:
    """SQL boolean expression evaluating True iff lhs and rhs are not bit/value identical."""
    if f1 in ("integer", "decimal") and f2 in ("integer", "decimal"):
        return f"({lhs} IS DISTINCT FROM {rhs})"
    if f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper():
        return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"
    if f1 == f2 and bt.strip().upper() == ct.strip().upper():
        return f"({lhs} IS DISTINCT FROM {rhs})"
    if is_numeric_family(f1) and is_numeric_family(f2):
        return f"(CAST({lhs} AS DOUBLE) IS DISTINCT FROM CAST({rhs} AS DOUBLE))"
    return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"


def profile_dataset(
    spec: str | Path,
    *,
    redact_samples: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic, zero-egress structural & statistical profile of one dataset."""
    redact_key = os.urandom(32) if redact_samples else b""
    ds = resolve_dataset(spec)
    con = open_sandboxed_diff_session(ds, None)
    try:
        footer = extract_parquet_footer_info(con, ds)
        schema = _describe_view(con, "_pq_base")
        row_cnt_row = con.execute('SELECT COUNT(*) FROM "_pq_base"').fetchone()
        row_cnt = int(row_cnt_row[0] or 0) if row_cnt_row else 0
        columns: list[dict[str, Any]] = []
        candidate_keys: list[str] = []
        for col_name, col_type in schema:
            p = _profile_column(
                con,
                "_pq_base",
                col_name,
                col_type,
                row_cnt,
                redact=redact_samples,
                redact_key=redact_key,
            )
            p["name"] = col_name
            columns.append(p)
            if (
                row_cnt > 0
                and p["null_count"] == 0
                and p.get("distinct_count") == row_cnt
                and p["family"] in ("integer", "string")
            ):
                candidate_keys.append(col_name)
        return {
            "tool_version": TOOL_VERSION,
            "display_name": ds.display_name,
            "format": ds.format,
            "file_count": len(ds.files),
            "total_bytes": ds.total_bytes,
            "content_sha256": ds.content_sha256,
            "row_count": row_cnt,
            "column_count": len(schema),
            "footer": footer,
            "candidate_keys": candidate_keys[:5],
            "columns": columns,
        }
    except duckdb.Error as exc:
        raise ParqDiffConfigError(f"Error reading dataset {ds.display_name!r}: {exc}") from exc
    finally:
        con.close()


def compare(
    baseline: str | Path,
    candidate: str | Path,
    policy: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Run a 6-layer semantic diff between baseline and candidate datasets."""
    t0 = time.perf_counter()
    pol = policy or PolicyConfig()
    redact_key = os.urandom(32) if pol.redact_samples else b""
    ds_base = resolve_dataset(baseline)
    ds_cand = resolve_dataset(candidate)

    con = open_sandboxed_diff_session(ds_base, ds_cand)
    try:
        return _execute_compare_in_session(con, ds_base, ds_cand, pol, t0, redact_key)
    except duckdb.Error as exc:
        raise ParqDiffConfigError(
            f"Data comparison failed cleanly on corrupt or unreadable input: {exc}"
        ) from exc
    finally:
        con.close()


def _key_join_pred(qk: str, bt: str, ct: str) -> str:
    can_cmp, _ = _types_compatible_for_value_diff(bt, ct)
    f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
    if can_cmp and not (f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper()):
        return f"b.{qk} = c.{qk}"
    return f"CAST(b.{qk} AS VARCHAR) = CAST(c.{qk} AS VARCHAR)"


def _execute_compare_in_session(
    con: duckdb.DuckDBPyConnection,
    ds_base: Any,
    ds_cand: Any,
    pol: PolicyConfig,
    t0: float,
    redact_key: bytes,
) -> dict[str, Any]:
    base_footer = extract_parquet_footer_info(con, ds_base)
    cand_footer = extract_parquet_footer_info(con, ds_cand)

    base_schema = _describe_view(con, "_pq_base")
    cand_schema = _describe_view(con, "_pq_cand")
    base_map = dict(base_schema)
    cand_map = dict(cand_schema)
    base_order = {name: idx for idx, (name, _) in enumerate(base_schema)}
    cand_order = {name: idx for idx, (name, _) in enumerate(cand_schema)}

    for k in pol.keys:
        if k not in base_map:
            raise ParqDiffConfigError(
                f"Key column {k!r} not found in baseline ({ds_base.display_name})"
            )
        if k not in cand_map:
            raise ParqDiffConfigError(
                f"Key column {k!r} not found in candidate ({ds_cand.display_name})"
            )

    b_cnt_r = con.execute('SELECT COUNT(*) FROM "_pq_base"').fetchone()
    c_cnt_r = con.execute('SELECT COUNT(*) FROM "_pq_cand"').fetchone()
    base_rows = int(b_cnt_r[0] or 0) if b_cnt_r else 0
    cand_rows = int(c_cnt_r[0] or 0) if c_cnt_r else 0
    row_delta = cand_rows - base_rows
    if base_rows > 0:
        row_delta_pct = round((abs(row_delta) * 100.0) / base_rows, 4)
        signed_row_delta_pct = round((row_delta * 100.0) / base_rows, 4)
    else:
        row_delta_pct = 100.0 if cand_rows > 0 else 0.0
        signed_row_delta_pct = row_delta_pct

    ignore_set = set(pol.ignore_columns)
    key_set = set(pol.keys)

    all_col_names: list[str] = [n for n, _ in base_schema]
    for n, _ in cand_schema:
        if n not in base_map:
            all_col_names.append(n)

    columns_added: list[str] = []
    columns_removed: list[str] = []
    columns_type_changed: list[dict[str, str]] = []
    columns_ignored: list[str] = []
    columns_reordered: list[str] = []
    common_cols: list[str] = []
    comparable_value_cols: list[str] = []

    col_entries: dict[str, dict[str, Any]] = {}
    for col in all_col_names:
        in_b = col in base_map
        in_c = col in cand_map
        if col in ignore_set:
            columns_ignored.append(col)
            col_entries[col] = {
                "name": col,
                "status": "IGNORED",
                "is_key": False,
                "base_type": base_map.get(col),
                "cand_type": cand_map.get(col),
                "type_change_kind": None,
            }
            continue
        if in_b and not in_c:
            columns_removed.append(col)
            col_entries[col] = {
                "name": col,
                "status": "REMOVED",
                "is_key": False,
                "base_type": base_map[col],
                "cand_type": None,
                "type_change_kind": None,
            }
            continue
        if in_c and not in_b:
            columns_added.append(col)
            col_entries[col] = {
                "name": col,
                "status": "ADDED",
                "is_key": False,
                "base_type": None,
                "cand_type": cand_map[col],
                "type_change_kind": None,
            }
            continue

        common_cols.append(col)
        bt, ct = base_map[col], cand_map[col]
        can_cmp, t_kind = _types_compatible_for_value_diff(bt, ct)
        if t_kind is not None:
            columns_type_changed.append(
                {"column": col, "baseline_type": bt, "candidate_type": ct, "kind": t_kind}
            )
        if base_order[col] != cand_order[col]:
            columns_reordered.append(col)
        if col not in key_set and can_cmp:
            comparable_value_cols.append(col)
        col_entries[col] = {
            "name": col,
            "status": "KEY" if col in key_set else ("TYPE_CHANGED" if not can_cmp else "PENDING"),
            "is_key": col in key_set,
            "base_type": bt,
            "cand_type": ct,
            "type_change_kind": t_kind,
        }

    suggested_keys: list[str] = []
    for col in all_col_names:
        entry = col_entries[col]
        if entry["status"] == "IGNORED":
            continue
        b_prof = (
            _profile_column(
                con,
                "_pq_base",
                col,
                base_map[col],
                base_rows,
                redact=pol.redact_samples,
                redact_key=redact_key,
            )
            if col in base_map
            else None
        )
        c_prof = (
            _profile_column(
                con,
                "_pq_cand",
                col,
                cand_map[col],
                cand_rows,
                redact=pol.redact_samples,
                redact_key=redact_key,
            )
            if col in cand_map
            else None
        )
        entry["baseline_profile"] = b_prof
        entry["candidate_profile"] = c_prof

        if b_prof is not None and c_prof is not None:
            null_delta = round(c_prof["null_pct"] - b_prof["null_pct"], 4)
            entry["null_delta_pp"] = null_delta
            entry["unit_flip"] = _detect_unit_flip(b_prof, c_prof)
            b_cats = set(b_prof.get("categories") or [])
            c_cats = set(c_prof.get("categories") or [])
            if b_cats or c_cats:
                entry["added_categories"] = sorted(c_cats - b_cats)[:15]
                entry["removed_categories"] = sorted(b_cats - c_cats)[:15]
            if (
                not pol.keys
                and base_rows > 0
                and b_prof["null_count"] == 0
                and b_prof.get("distinct_count") == base_rows
                and b_prof["family"] in ("integer", "string")
            ):
                suggested_keys.append(col)
        else:
            entry["null_delta_pp"] = None
            entry["unit_flip"] = None

    geoparquet_diff: dict[str, Any] | None = None
    b_geo = base_footer.get("geoparquet")
    c_geo = cand_footer.get("geoparquet")
    if b_geo or c_geo:
        geoparquet_diff = {
            "baseline": b_geo,
            "candidate": c_geo,
            "crs_changed": (b_geo or {}).get("crs") != (c_geo or {}).get("crs"),
        }

    key_summary: dict[str, Any]
    root_cause_slices: list[dict[str, Any]] = []
    sample_mismatches: list[dict[str, Any]] = []
    drifted_rows = 0
    drifted_rows_pct = 0.0
    exact_diff_rows = 0

    if pol.keys:
        qkeys = [quote_ident(k) for k in pol.keys]
        k_select = ", ".join(qkeys)
        k_nonnull_b = " AND ".join(f"b.{qk} IS NOT NULL" for qk in qkeys)
        k_nonnull_c = " AND ".join(f"c.{qk} IS NOT NULL" for qk in qkeys)
        k_nonnull_plain = " AND ".join(f"{qk} IS NOT NULL" for qk in qkeys)

        b_kcnt_sql = (
            f'CREATE TEMP VIEW "_pq_b_kcnt" AS '  # nosec B608
            f'SELECT {k_select}, COUNT(*) AS _kcnt FROM "_pq_base" '
            f"WHERE {k_nonnull_plain} GROUP BY {k_select}"
        )
        con.execute(b_kcnt_sql)

        c_kcnt_sql = (
            f'CREATE TEMP VIEW "_pq_c_kcnt" AS '  # nosec B608
            f'SELECT {k_select}, COUNT(*) AS _kcnt FROM "_pq_cand" '
            f"WHERE {k_nonnull_plain} GROUP BY {k_select}"
        )
        con.execute(c_kcnt_sql)

        b_nk_sql = f'SELECT COUNT(*) FROM "_pq_base" b WHERE NOT ({k_nonnull_b})'  # nosec B608
        b_null_k = int((con.execute(b_nk_sql).fetchone() or (0,))[0])
        c_nk_sql = f'SELECT COUNT(*) FROM "_pq_cand" c WHERE NOT ({k_nonnull_c})'  # nosec B608
        c_null_k = int((con.execute(c_nk_sql).fetchone() or (0,))[0])

        b_kstats = con.execute(
            'SELECT COUNT(*), COALESCE(SUM(_kcnt - 1), 0), COUNT(*) FILTER (WHERE _kcnt > 1) '
            'FROM "_pq_b_kcnt"'
        ).fetchone() or (0, 0, 0)
        c_kstats = con.execute(
            'SELECT COUNT(*), COALESCE(SUM(_kcnt - 1), 0), COUNT(*) FILTER (WHERE _kcnt > 1) '
            'FROM "_pq_c_kcnt"'
        ).fetchone() or (0, 0, 0)

        b_dist_keys, b_dup_extra_rows, b_dup_distinct = (
            int(b_kstats[0]),
            int(b_kstats[1]),
            int(b_kstats[2]),
        )
        c_dist_keys, c_dup_extra_rows, c_dup_distinct = (
            int(c_kstats[0]),
            int(c_kstats[1]),
            int(c_kstats[2]),
        )

        join_on = " AND ".join(
            _key_join_pred(quote_ident(k), base_map[k], cand_map[k]) for k in pol.keys
        )
        overlap_sql = (
            f"SELECT "  # nosec B608
            f"COUNT(*) FILTER (WHERE b._kcnt IS NOT NULL AND c._kcnt IS NOT NULL), "
            f"COUNT(*) FILTER (WHERE b._kcnt = 1 AND c._kcnt = 1), "
            f"COUNT(*) FILTER (WHERE b._kcnt IS NOT NULL AND c._kcnt IS NOT NULL AND (b._kcnt > 1 OR c._kcnt > 1)), "
            f"COUNT(*) FILTER (WHERE b._kcnt IS NULL AND c._kcnt IS NOT NULL), "
            f"COUNT(*) FILTER (WHERE b._kcnt IS NOT NULL AND c._kcnt IS NULL) "
            f'FROM "_pq_b_kcnt" b FULL OUTER JOIN "_pq_c_kcnt" c ON {join_on}'
        )
        overlap_row = con.execute(overlap_sql).fetchone() or (0, 0, 0, 0, 0)

        shared_keys = int(overlap_row[0])
        matched_1to1 = int(overlap_row[1])
        ambiguous_dup_keys = int(overlap_row[2])
        added_keys = int(overlap_row[3])
        removed_keys = int(overlap_row[4])

        fanout_base = round((base_rows - b_null_k) / b_dist_keys, 5) if b_dist_keys > 0 else 1.0
        fanout_cand = round((cand_rows - c_null_k) / c_dist_keys, 5) if c_dist_keys > 0 else 1.0
        key_churn_pct = (
            round(((added_keys + removed_keys) * 100.0) / b_dist_keys, 4)
            if b_dist_keys > 0
            else (100.0 if added_keys > 0 else 0.0)
        )

        key_expr_str = (
            f"CAST({qkeys[0]} AS VARCHAR)"
            if len(qkeys) == 1
            else "CONCAT_WS(' | ', " + ", ".join(f"CAST({qk} AS VARCHAR)" for qk in qkeys) + ")"
        )
        dup_sql = (
            f'SELECT {key_expr_str} FROM "_pq_c_kcnt" '  # nosec B608
            f"WHERE _kcnt > 1 ORDER BY _kcnt DESC, 1 ASC LIMIT 5"
        )
        dup_key_samples = [
            _format_cell_val(r[0], redact=pol.redact_samples, redact_key=redact_key)
            for r in con.execute(dup_sql).fetchall()
        ]
        c_key_expr = (
            f"CAST(c.{qkeys[0]} AS VARCHAR)"
            if len(qkeys) == 1
            else "CONCAT_WS(' | ', " + ", ".join(f"CAST(c.{qk} AS VARCHAR)" for qk in qkeys) + ")"
        )
        b_key_expr = (
            f"CAST(b.{qkeys[0]} AS VARCHAR)"
            if len(qkeys) == 1
            else "CONCAT_WS(' | ', " + ", ".join(f"CAST(b.{qk} AS VARCHAR)" for qk in qkeys) + ")"
        )
        add_k_sql = (
            f'SELECT {c_key_expr} FROM "_pq_c_kcnt" c '  # nosec B608
            f'LEFT JOIN "_pq_b_kcnt" b ON {join_on} '
            f"WHERE b._kcnt IS NULL ORDER BY 1 ASC LIMIT 5"
        )
        added_key_samples = [
            _format_cell_val(r[0], redact=pol.redact_samples, redact_key=redact_key)
            for r in con.execute(add_k_sql).fetchall()
        ]
        rem_k_sql = (
            f'SELECT {b_key_expr} FROM "_pq_b_kcnt" b '  # nosec B608
            f'LEFT JOIN "_pq_c_kcnt" c ON {join_on} '
            f"WHERE c._kcnt IS NULL ORDER BY 1 ASC LIMIT 5"
        )
        removed_key_samples = [
            _format_cell_val(r[0], redact=pol.redact_samples, redact_key=redact_key)
            for r in con.execute(rem_k_sql).fetchall()
        ]

        key_summary = {
            "keys": list(pol.keys),
            "baseline_distinct_keys": b_dist_keys,
            "candidate_distinct_keys": c_dist_keys,
            "baseline_null_key_rows": b_null_k,
            "candidate_null_key_rows": c_null_k,
            "baseline_duplicate_extra_rows": b_dup_extra_rows,
            "candidate_duplicate_extra_rows": c_dup_extra_rows,
            "baseline_duplicate_keys": b_dup_distinct,
            "candidate_duplicate_keys": c_dup_distinct,
            "baseline_fanout_ratio": fanout_base,
            "candidate_fanout_ratio": fanout_cand,
            "shared_keys": shared_keys,
            "matched_1to1_keys": matched_1to1,
            "ambiguous_duplicate_keys": ambiguous_dup_keys,
            "added_keys": added_keys,
            "removed_keys": removed_keys,
            "key_churn_pct": key_churn_pct,
            "sample_duplicate_keys": dup_key_samples,
            "sample_added_keys": added_key_samples,
            "sample_removed_keys": removed_key_samples,
        }

        b1_sql = (
            f'CREATE TEMP VIEW "_pq_b_1to1" AS '  # nosec B608
            f'SELECT b.* FROM "_pq_base" b '
            f'INNER JOIN "_pq_b_kcnt" bk ON '
            + " AND ".join(f"b.{qk} = bk.{qk}" for qk in qkeys)
            + f" WHERE ({k_nonnull_b}) AND bk._kcnt = 1"
        )
        con.execute(b1_sql)
        c1_sql = (
            f'CREATE TEMP VIEW "_pq_c_1to1" AS '  # nosec B608
            f'SELECT c.* FROM "_pq_cand" c '
            f'INNER JOIN "_pq_c_kcnt" ck ON '
            + " AND ".join(f"c.{qk} = ck.{qk}" for qk in qkeys)
            + f" WHERE ({k_nonnull_c}) AND ck._kcnt = 1"
        )
        con.execute(c1_sql)

        if comparable_value_cols and matched_1to1 > 0:
            col_mismatch_exprs: dict[str, str] = {}
            exact_exprs: list[str] = []
            agg_parts: list[str] = []
            for idx, col in enumerate(comparable_value_cols):
                qc = quote_ident(col)
                bt, ct = base_map[col], cand_map[col]
                f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
                mexpr = _build_mismatch_sql(
                    f"b.{qc}", f"c.{qc}", bt, ct, f1, f2, pol.atol, pol.rtol
                )
                eexpr = _build_exact_diff_sql(f"b.{qc}", f"c.{qc}", bt, ct, f1, f2)
                col_mismatch_exprs[col] = mexpr
                exact_exprs.append(eexpr)
                agg_parts.append(f"COUNT(*) FILTER (WHERE {mexpr}) AS m_{idx}")
                agg_parts.append(f"COUNT(*) FILTER (WHERE {eexpr}) AS ex_{idx}")
                if is_numeric_family(f1) and is_numeric_family(f2):
                    dl = f"CAST(b.{qc} AS DOUBLE)"
                    dr = f"CAST(c.{qc} AS DOUBLE)"
                    if "float" in (f1, f2):
                        finite_both = (
                            f"b.{qc} IS NOT NULL AND c.{qc} IS NOT NULL "
                            f"AND NOT isnan({dl}) AND NOT isnan({dr}) "
                            f"AND NOT isinf({dl}) AND NOT isinf({dr})"
                        )
                    else:
                        finite_both = f"b.{qc} IS NOT NULL AND c.{qc} IS NOT NULL"
                    exact_abs = _exact_abs_delta_sql(f"b.{qc}", f"c.{qc}", f1, f2)
                    agg_parts.append(f"MAX({exact_abs}) FILTER (WHERE {finite_both}) AS dabs_{idx}")
                    agg_parts.append(
                        f"MAX({exact_abs} / NULLIF(ABS({dl}), 0.0)) "
                        f"FILTER (WHERE {finite_both} AND ABS({dl}) > 0.0) AS drel_{idx}"
                    )
                    agg_parts.append(
                        f"COUNT(*) FILTER (WHERE ({mexpr}) AND NOT ({finite_both})) AS nf_{idx}"
                    )
                else:
                    agg_parts.append(f"NULL AS dabs_{idx}")
                    agg_parts.append(f"NULL AS drel_{idx}")
                    agg_parts.append(f"COUNT(*) FILTER (WHERE {mexpr}) AS nf_{idx}")

            any_row_drift = " OR ".join(col_mismatch_exprs.values())
            any_exact_diff = " OR ".join(exact_exprs)
            agg_sql = (  # nosec B608
                f"SELECT "
                f"COUNT(*) FILTER (WHERE {any_row_drift}) AS _any_drift, "
                f"COUNT(*) FILTER (WHERE {any_exact_diff}) AS _any_exact, "
                + ", ".join(agg_parts)
                + f' FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}'
            )
            agg_res = con.execute(agg_sql).fetchone()
            if agg_res is None:
                raise ParqDiffConfigError("Failed to compute cell-level diff statistics")
            drifted_rows = int(agg_res[0] or 0)
            exact_diff_rows = int(agg_res[1] or 0)
            drifted_rows_pct = round((drifted_rows * 100.0) / matched_1to1, 4)

            for idx, col in enumerate(comparable_value_cols):
                base_off = 2 + idx * 5
                mcnt = int(agg_res[base_off] or 0)
                ex_cnt = int(agg_res[base_off + 1] or 0)
                max_abs = _clean_float(agg_res[base_off + 2])
                max_rel = _clean_float(agg_res[base_off + 3])
                nf_cnt = int(agg_res[base_off + 4] or 0)
                entry = col_entries[col]
                entry["mismatched_rows"] = mcnt
                entry["mismatched_pct"] = round((mcnt * 100.0) / matched_1to1, 4)
                entry["exact_mismatched_rows"] = ex_cnt
                entry["exact_mismatched_pct"] = round((ex_cnt * 100.0) / matched_1to1, 4)
                entry["non_finite_mismatched_rows"] = nf_cnt
                entry["max_abs_delta"] = max_abs
                entry["max_rel_delta"] = max_rel
                if mcnt > 0 or entry.get("unit_flip") is not None:
                    entry["status"] = "DRIFTED"
                elif entry.get("type_change_kind") is not None:
                    entry["status"] = "TYPE_CHANGED"
                else:
                    entry["status"] = "IDENTICAL"

                if mcnt > 0 and pol.sample_limit > 0 and len(sample_mismatches) < pol.sample_limit:
                    per_col_cap = int(max(2, min(5, pol.sample_limit - len(sample_mismatches))))
                    qc = quote_ident(col)
                    samp_sql = (
                        f"SELECT {b_key_expr}, CAST(b.{qc} AS VARCHAR), CAST(c.{qc} AS VARCHAR) "  # nosec B608
                        f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on} '
                        f"WHERE {col_mismatch_exprs[col]} "
                        f"ORDER BY 1 ASC LIMIT {per_col_cap}"
                    )
                    s_rows = con.execute(samp_sql).fetchall()
                    for sr in s_rows:
                        sample_mismatches.append(
                            {
                                "key": _format_cell_val(
                                    sr[0], redact=pol.redact_samples, redact_key=redact_key
                                ),
                                "column": col,
                                "baseline": _format_cell_val(
                                    sr[1], redact=pol.redact_samples, redact_key=redact_key
                                ),
                                "candidate": _format_cell_val(
                                    sr[2], redact=pol.redact_samples, redact_key=redact_key
                                ),
                            }
                        )

            if drifted_rows >= 3:
                root_cause_slices = _compute_root_cause_slices(
                    con=con,
                    join_on=join_on,
                    col_mismatch_exprs=col_mismatch_exprs,
                    any_row_drift=any_row_drift,
                    drifted_rows=drifted_rows,
                    matched_1to1=matched_1to1,
                    common_cols=common_cols,
                    col_entries=col_entries,
                    key_set=key_set,
                    redact=pol.redact_samples,
                    redact_key=redact_key,
                )
        else:
            for col in comparable_value_cols:
                entry = col_entries[col]
                entry["mismatched_rows"] = 0
                entry["mismatched_pct"] = 0.0
                entry["exact_mismatched_rows"] = 0
                entry["exact_mismatched_pct"] = 0.0
                entry["non_finite_mismatched_rows"] = 0
                entry["max_abs_delta"] = None
                entry["max_rel_delta"] = None
                entry["status"] = (
                    "TYPE_CHANGED" if entry.get("type_change_kind") else "IDENTICAL"
                )
    else:
        # Keyless multiset comparison across all comparable common columns (fail-closed on SQL error!)
        only_in_base = 0
        only_in_cand = 0
        if comparable_value_cols:
            b_proj_parts: list[str] = []
            c_proj_parts: list[str] = []
            for col in comparable_value_cols:
                qc = quote_ident(col)
                bt, ct = base_map[col], cand_map[col]
                f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
                if bt.strip().upper() == ct.strip().upper():
                    b_proj_parts.append(qc)
                    c_proj_parts.append(qc)
                elif is_numeric_family(f1) and is_numeric_family(f2):
                    b_proj_parts.append(f"CAST({qc} AS DOUBLE) AS {qc}")
                    c_proj_parts.append(f"CAST({qc} AS DOUBLE) AS {qc}")
                else:
                    b_proj_parts.append(f"CAST({qc} AS VARCHAR) AS {qc}")
                    c_proj_parts.append(f"CAST({qc} AS VARCHAR) AS {qc}")
            b_proj = ", ".join(b_proj_parts)
            c_proj = ", ".join(c_proj_parts)
            ob_sql = (
                f'SELECT COUNT(*) FROM (SELECT {b_proj} FROM "_pq_base" '  # nosec B608
                f'EXCEPT ALL SELECT {c_proj} FROM "_pq_cand")'
            )
            oc_sql = (
                f'SELECT COUNT(*) FROM (SELECT {c_proj} FROM "_pq_cand" '  # nosec B608
                f'EXCEPT ALL SELECT {b_proj} FROM "_pq_base")'
            )
            ob_r = con.execute(ob_sql).fetchone()
            oc_r = con.execute(oc_sql).fetchone()
            only_in_base = int(ob_r[0] or 0) if ob_r else 0
            only_in_cand = int(oc_r[0] or 0) if oc_r else 0

        exact_diff_rows = max(only_in_base, only_in_cand)
        drifted_rows = exact_diff_rows
        denom = max(base_rows, cand_rows, 1)
        drifted_rows_pct = (
            round((drifted_rows * 100.0) / denom, 4) if (base_rows or cand_rows) else 0.0
        )

        for col in comparable_value_cols:
            entry = col_entries[col]
            b_p = entry["baseline_profile"]
            c_p = entry["candidate_profile"]
            f1 = b_p["family"]
            use_exact_int = f1 == "integer" and c_p["family"] == "integer"
            eff_atol = 0.0 if use_exact_int else pol.atol
            eff_rtol = 0.0 if use_exact_int else pol.rtol
            prof_drift = (
                abs(entry.get("null_delta_pp") or 0.0) > 0.0
                or entry.get("unit_flip") is not None
                or b_p.get("distinct_count") != c_p.get("distinct_count")
                or b_p.get("nan_count") != c_p.get("nan_count")
                or b_p.get("inf_count") != c_p.get("inf_count")
                or bool(entry.get("added_categories") or entry.get("removed_categories"))
                or b_p.get("top_values") != c_p.get("top_values")
                or b_p.get("min_ts") != c_p.get("min_ts")
                or b_p.get("max_ts") != c_p.get("max_ts")
                or (
                    is_numeric_family(f1)
                    and any(
                        not _within_tol(b_p.get(stat), c_p.get(stat), eff_atol, eff_rtol)
                        for stat in ("min", "p50", "max", "mean")
                    )
                )
            )
            entry["mismatched_rows"] = None
            entry["mismatched_pct"] = None
            entry["exact_mismatched_rows"] = None
            entry["exact_mismatched_pct"] = None
            entry["non_finite_mismatched_rows"] = None
            entry["max_abs_delta"] = None
            entry["max_rel_delta"] = None
            if prof_drift:
                entry["status"] = "DRIFTED"
            elif entry.get("type_change_kind"):
                entry["status"] = "TYPE_CHANGED"
            else:
                entry["status"] = "IDENTICAL"

        key_summary = {
            "keys": [],
            "suggested_keys": suggested_keys[:5],
            "multiset_only_in_baseline": only_in_base,
            "multiset_only_in_candidate": only_in_cand,
            "baseline_distinct_keys": None,
            "candidate_distinct_keys": None,
            "baseline_null_key_rows": 0,
            "candidate_null_key_rows": 0,
            "baseline_duplicate_extra_rows": 0,
            "candidate_duplicate_extra_rows": 0,
            "baseline_duplicate_keys": 0,
            "candidate_duplicate_keys": 0,
            "baseline_fanout_ratio": 1.0,
            "candidate_fanout_ratio": 1.0,
            "shared_keys": None,
            "matched_1to1_keys": None,
            "ambiguous_duplicate_keys": 0,
            "added_keys": only_in_cand,
            "removed_keys": only_in_base,
            "key_churn_pct": drifted_rows_pct,
            "sample_duplicate_keys": [],
            "sample_added_keys": [],
            "sample_removed_keys": [],
        }

    ordered_cols = [col_entries[c] for c in all_col_names]
    cols_identical = sum(1 for c in ordered_cols if c["status"] in ("IDENTICAL", "KEY"))
    cols_drifted = sum(1 for c in ordered_cols if c["status"] == "DRIFTED")
    cols_type_changed_cnt = len(columns_type_changed)

    violations, warnings = _evaluate_policy_gates(
        pol=pol,
        row_delta_pct=row_delta_pct,
        base_rows=base_rows,
        cand_rows=cand_rows,
        columns_added=columns_added,
        columns_removed=columns_removed,
        columns_type_changed=columns_type_changed,
        ordered_cols=ordered_cols,
        key_summary=key_summary,
        drifted_rows=drifted_rows,
        drifted_rows_pct=drifted_rows_pct,
        geoparquet_diff=geoparquet_diff,
    )

    is_bit_exact = (
        base_rows == cand_rows
        and not columns_added
        and not columns_removed
        and not columns_type_changed
        and not columns_ignored
        and cols_drifted == 0
        and drifted_rows == 0
        and exact_diff_rows == 0
        and key_summary["added_keys"] == 0
        and key_summary["removed_keys"] == 0
        and key_summary["baseline_duplicate_extra_rows"] == 0
        and key_summary["baseline_null_key_rows"] == 0
        and key_summary["candidate_duplicate_extra_rows"] == 0
        and key_summary["candidate_null_key_rows"] == 0
        and not (geoparquet_diff and geoparquet_diff.get("crs_changed"))
    )
    if not violations:
        verdict = "IDENTICAL" if is_bit_exact else "WITHIN_TOLERANCE"
    else:
        verdict = "DRIFT_DETECTED"

    # gate_passed reflects objective policy compliance (cli.py checks pol.fail_on_drift for exit code 1)
    gate_passed = len(violations) == 0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report: dict[str, Any] = {
        "tool_version": TOOL_VERSION,
        "elapsed_ms": elapsed_ms,
        "verdict": verdict,
        "gate_passed": gate_passed,
        "policy": pol.to_dict(),
        "baseline": {
            "raw_spec": ds_base.raw_spec,
            "display_name": ds_base.display_name,
            "format": ds_base.format,
            "file_count": len(ds_base.files),
            "total_bytes": ds_base.total_bytes,
            "content_sha256": ds_base.content_sha256,
            "row_count": base_rows,
            "column_count": len(base_schema),
            "footer": base_footer,
        },
        "candidate": {
            "raw_spec": ds_cand.raw_spec,
            "display_name": ds_cand.display_name,
            "format": ds_cand.format,
            "file_count": len(ds_cand.files),
            "total_bytes": ds_cand.total_bytes,
            "content_sha256": ds_cand.content_sha256,
            "row_count": cand_rows,
            "column_count": len(cand_schema),
            "footer": cand_footer,
        },
        "summary": {
            "mode": "keyed" if pol.keys else "keyless",
            "row_delta": row_delta,
            "row_delta_pct": row_delta_pct,
            "signed_row_delta_pct": signed_row_delta_pct,
            "columns_identical": cols_identical,
            "columns_drifted": cols_drifted,
            "columns_added": len(columns_added),
            "columns_removed": len(columns_removed),
            "columns_type_changed": cols_type_changed_cnt,
            "columns_ignored": len(columns_ignored),
            "columns_reordered": len(columns_reordered),
            "drifted_rows": drifted_rows,
            "drifted_rows_pct": drifted_rows_pct,
            "exact_diff_rows": exact_diff_rows,
            "added_keys": key_summary["added_keys"],
            "removed_keys": key_summary["removed_keys"],
            "duplicate_key_rows_candidate": key_summary["candidate_duplicate_extra_rows"],
        },
        "schema_diff": {
            "added": columns_added,
            "removed": columns_removed,
            "type_changed": columns_type_changed,
            "ignored": columns_ignored,
            "reordered": columns_reordered,
            "geoparquet": geoparquet_diff,
        },
        "key_integrity": key_summary,
        "root_cause_slices": root_cause_slices,
        "columns": ordered_cols,
        "sample_mismatches": sample_mismatches,
        "violations": violations,
        "warnings": warnings,
    }
    report["receipt"] = build_receipt(report)
    return report


def _within_tol(a: float | None, b: float | None, atol: float, rtol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= (atol + rtol * abs(a))


def _compute_root_cause_slices(
    *,
    con: duckdb.DuckDBPyConnection,
    join_on: str,
    col_mismatch_exprs: dict[str, str],
    any_row_drift: str,
    drifted_rows: int,
    matched_1to1: int,
    common_cols: list[str],
    col_entries: dict[str, dict[str, Any]],
    key_set: set[str],
    redact: bool,
    redact_key: bytes,
) -> list[dict[str, Any]]:
    targets: list[tuple[str | None, str, int]] = []
    for tcol, texpr in col_mismatch_exprs.items():
        mcnt = int(col_entries[tcol].get("mismatched_rows") or 0)
        if 3 <= mcnt < int(matched_1to1 * 0.88):
            targets.append((tcol, texpr, mcnt))
    if not targets and 3 <= drifted_rows < int(matched_1to1 * 0.88):
        targets.append((None, any_row_drift, drifted_rows))
    if not targets:
        return []

    dim_cols: list[str] = []
    for col in common_cols:
        if col in key_set or col_entries[col]["status"] == "IGNORED":
            continue
        b_prof = col_entries[col].get("baseline_profile") or {}
        fam = b_prof.get("family")
        dcnt = b_prof.get("distinct_count")
        if fam in ("string", "boolean", "integer") and dcnt is not None and (2 <= dcnt <= 100):
            dim_cols.append(col)

    candidates: list[dict[str, Any]] = []
    for target_col, target_expr, target_total_drift in targets[:6]:
        for dim_col in dim_cols:
            if dim_col == target_col:
                continue
            qc = quote_ident(dim_col)
            slice_sql = (
                f"SELECT COALESCE(CAST(b.{qc} AS VARCHAR), '<NULL>') AS sval, "  # nosec B608
                f"COUNT(*) FILTER (WHERE {target_expr}) AS d_cnt, "
                f"COUNT(*) AS tot_cnt "
                f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on} '
                f"GROUP BY 1 HAVING COUNT(*) FILTER (WHERE {target_expr}) >= 3 "
                f"ORDER BY d_cnt DESC, tot_cnt ASC LIMIT 2"
            )
            rows = con.execute(slice_sql).fetchall()
            for sval, d_cnt_raw, tot_cnt_raw in rows:
                d_cnt = int(d_cnt_raw)
                tot_cnt = int(tot_cnt_raw)
                coverage = d_cnt / target_total_drift
                pop_share = tot_cnt / matched_1to1
                if pop_share <= 0 or coverage < 0.30 or pop_share >= 0.92:
                    continue
                lift = coverage / pop_share
                if lift < 1.5:
                    continue
                dim_self_drifted = (col_entries[dim_col].get("mismatched_rows") or 0) > 0
                score = coverage * math.log2(max(lift, 1.01)) * (0.7 if dim_self_drifted else 1.0)
                candidates.append(
                    {
                        "column": dim_col,
                        "value": _format_cell_val(sval, redact=redact, redact_key=redact_key),
                        "target_column": target_col,
                        "target_drifted_rows": target_total_drift,
                        "drifted_rows_in_slice": d_cnt,
                        "total_rows_in_slice": tot_cnt,
                        "slice_drift_rate_pct": round((d_cnt * 100.0) / tot_cnt, 2),
                        "share_of_all_drift_pct": round(coverage * 100.0, 2),
                        "population_share_pct": round(pop_share * 100.0, 2),
                        "lift": round(lift, 2),
                        "_score": score,
                    }
                )

    candidates.sort(key=lambda x: (-x["_score"], -x["share_of_all_drift_pct"], x["column"]))
    out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str | None]] = set()
    for item in candidates:
        pair = (item["column"], item["target_column"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        out.append({k: v for k, v in item.items() if k != "_score"})
        if len(out) >= 3:
            break
    return out


def _evaluate_policy_gates(
    *,
    pol: PolicyConfig,
    row_delta_pct: float,
    base_rows: int,
    cand_rows: int,
    columns_added: list[str],
    columns_removed: list[str],
    columns_type_changed: list[dict[str, str]],
    ordered_cols: list[dict[str, Any]],
    key_summary: dict[str, Any],
    drifted_rows: int,
    drifted_rows_pct: float,
    geoparquet_diff: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if columns_removed:
        msg = f"{len(columns_removed)} column(s) removed: {', '.join(columns_removed[:8])}"
        if pol.deny_schema_remove:
            violations.append({"code": "SCHEMA_COLUMN_REMOVED", "message": msg})
        else:
            warnings.append({"code": "SCHEMA_COLUMN_REMOVED", "message": msg})

    if columns_added:
        msg = f"{len(columns_added)} column(s) added: {', '.join(columns_added[:8])}"
        if pol.deny_schema_add:
            violations.append({"code": "SCHEMA_COLUMN_ADDED", "message": msg})
        else:
            warnings.append({"code": "SCHEMA_COLUMN_ADDED", "message": msg})

    if columns_type_changed:
        desc = ", ".join(
            f"{t['column']} ({t['baseline_type']} -> {t['candidate_type']})"
            for t in columns_type_changed[:6]
        )
        msg = f"{len(columns_type_changed)} column type change(s): {desc}"
        if pol.deny_type_change:
            violations.append({"code": "SCHEMA_TYPE_CHANGED", "message": msg})
        else:
            warnings.append({"code": "SCHEMA_TYPE_CHANGED", "message": msg})

    if geoparquet_diff and geoparquet_diff.get("crs_changed"):
        b_crs = (geoparquet_diff.get("baseline") or {}).get("crs")
        c_crs = (geoparquet_diff.get("candidate") or {}).get("crs")
        violations.append(
            {
                "code": "GEOPARQUET_CRS_CHANGED",
                "message": f"GeoParquet CRS changed from {b_crs!r} to {c_crs!r}",
            }
        )

    dup_base = int(key_summary.get("baseline_duplicate_extra_rows") or 0)
    null_k_base = int(key_summary.get("baseline_null_key_rows") or 0)
    dup_cand = int(key_summary.get("candidate_duplicate_extra_rows") or 0)
    null_k_cand = int(key_summary.get("candidate_null_key_rows") or 0)
    if pol.keys and (dup_base > 0 or null_k_base > 0 or dup_cand > 0 or null_k_cand > 0):
        fan_b = key_summary.get("baseline_fanout_ratio")
        fan_c = key_summary.get("candidate_fanout_ratio")
        msg = (
            f"Primary key integrity breached (baseline: {dup_base} dup / {null_k_base} NULL, fan-out {fan_b}x; "
            f"candidate: {dup_cand} dup / {null_k_cand} NULL, fan-out {fan_c}x)"
        )
        if pol.deny_duplicate_keys:
            violations.append({"code": "DUPLICATE_OR_NULL_KEYS", "message": msg})
        else:
            warnings.append({"code": "DUPLICATE_OR_NULL_KEYS", "message": msg})

    if pol.max_row_delta_pct is not None and row_delta_pct > pol.max_row_delta_pct:
        violations.append(
            {
                "code": "ROW_COUNT_DELTA_EXCEEDED",
                "message": (
                    f"Row count changed by {row_delta_pct:.2f}% ({base_rows:,} -> {cand_rows:,}), "
                    f"exceeding max_row_delta_pct={pol.max_row_delta_pct}%"
                ),
            }
        )

    if pol.max_key_churn_pct is not None:
        churn = float(key_summary.get("key_churn_pct") or 0.0)
        if churn > pol.max_key_churn_pct and (
            key_summary["added_keys"] > 0 or key_summary["removed_keys"] > 0
        ):
            violations.append(
                {
                    "code": "KEY_CHURN_EXCEEDED",
                    "message": (
                        f"Key/row churn {churn:.3f}% (+{key_summary['added_keys']:,} / "
                        f"-{key_summary['removed_keys']:,}) exceeds max_key_churn_pct={pol.max_key_churn_pct}%"
                    ),
                }
            )

    if pol.max_null_delta_pct is not None:
        null_spikes = [
            c
            for c in ordered_cols
            if c.get("null_delta_pp") is not None and c["null_delta_pp"] > pol.max_null_delta_pct
        ]
        if null_spikes:
            parts = ", ".join(
                f"{c['name']} (+{c['null_delta_pp']:.2f} pp)" for c in null_spikes[:6]
            )
            violations.append(
                {
                    "code": "NULL_RATE_SPIKE",
                    "message": (
                        f"{len(null_spikes)} column(s) exceeded max_null_delta_pct="
                        f"{pol.max_null_delta_pct} pp: {parts}"
                    ),
                }
            )

    unit_flips = [c for c in ordered_cols if c.get("unit_flip") is not None]
    if unit_flips:
        parts = ", ".join(f"{c['name']} ({c['unit_flip']['hint']})" for c in unit_flips[:4])
        if pol.deny_unit_flip:
            violations.append({"code": "UNIT_SCALE_FLIP", "message": f"Scale flip detected: {parts}"})
        else:
            warnings.append({"code": "UNIT_SCALE_FLIP", "message": f"Scale flip detected: {parts}"})

    if pol.max_mismatched_pct is not None and drifted_rows > 0:
        if drifted_rows_pct > pol.max_mismatched_pct:
            drifted_cnames = [
                c["name"]
                for c in ordered_cols
                if (c.get("mismatched_rows") or 0) > 0 or c["status"] == "DRIFTED"
            ]
            if pol.keys:
                vmsg = (
                    f"{drifted_rows:,} row(s) ({drifted_rows_pct:.3f}%) drifted beyond "
                    f"atol={pol.atol}, rtol={pol.rtol} (exact for integers) across "
                    f"{', '.join(drifted_cnames[:6]) or 'dataset'}"
                )
            else:
                vmsg = (
                    f"{drifted_rows:,} row(s) ({drifted_rows_pct:.3f}%) differed in keyless "
                    f"multiset comparison across {', '.join(drifted_cnames[:6]) or 'dataset'}"
                )
            violations.append({"code": "VALUE_DRIFT_EXCEEDED", "message": vmsg})

    if not pol.keys and key_summary.get("suggested_keys"):
        warnings.append(
            {
                "code": "SUGGESTED_PRIMARY_KEY",
                "message": (
                    "Ran in keyless multiset mode; detected unique non-null candidate key(s): "
                    + ", ".join(key_summary["suggested_keys"])
                    + " (pass --key for cell-level & root-cause slice attribution)"
                ),
            }
        )

    return violations, warnings


def assert_no_drift(
    baseline: str | Path,
    candidate: str | Path,
    *,
    keys: list[str] | tuple[str, ...] = (),
    ignore_columns: list[str] | tuple[str, ...] = (),
    atol: float = 1e-9,
    rtol: float = 1e-6,
    max_row_delta_pct: float | None = None,
    max_null_delta_pct: float | None = 0.0,
    max_mismatched_pct: float | None = 0.0,
    max_key_churn_pct: float | None = 0.0,
    deny_schema_remove: bool = True,
    deny_schema_add: bool = False,
    deny_type_change: bool = True,
    deny_duplicate_keys: bool = True,
    deny_unit_flip: bool = True,
    sample_limit: int = 15,
    redact_samples: bool = False,
    policy: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Compare two datasets and raise DiffViolationError if any policy gate fails."""
    eff_policy = policy or PolicyConfig(
        keys=tuple(keys),
        ignore_columns=tuple(ignore_columns),
        atol=atol,
        rtol=rtol,
        fail_on_drift=True,
        max_row_delta_pct=max_row_delta_pct,
        max_null_delta_pct=max_null_delta_pct,
        max_mismatched_pct=max_mismatched_pct,
        max_key_churn_pct=max_key_churn_pct,
        deny_schema_remove=deny_schema_remove,
        deny_schema_add=deny_schema_add,
        deny_type_change=deny_type_change,
        deny_duplicate_keys=deny_duplicate_keys,
        deny_unit_flip=deny_unit_flip,
        sample_limit=sample_limit,
        redact_samples=redact_samples,
    )
    if not eff_policy.fail_on_drift:
        eff_policy = PolicyConfig(**{**eff_policy.to_dict(), "fail_on_drift": True})
    rep = compare(baseline, candidate, policy=eff_policy)
    if not rep["gate_passed"] or rep["violations"]:
        lines = [f"parqdiff detected {len(rep['violations'])} policy violation(s):"]
        for v in rep["violations"]:
            lines.append(f"  - [{v['code']}] {v['message']}")
        if rep["root_cause_slices"]:
            top = rep["root_cause_slices"][0]
            tgt = top.get("target_column") or "drifted rows"
            lines.append(
                f"  Root-cause slice: {top['column']} = {top['value']!r} "
                f"explains {top['share_of_all_drift_pct']}% of {tgt} ({top['lift']}x lift)"
            )
        raise DiffViolationError("\n".join(lines), rep)
    return rep
