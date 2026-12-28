"""Out-of-core 6-layer semantic diff, ML feature/embedding drift, and slice attribution engine."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import hmac
import math
import os
from pathlib import Path
import time
from typing import Any

import duckdb

from .io_sandbox import (
    align_csv_types,
    compute_memory_dataset_digest,
    exact_number_text_sql,
    extract_parquet_footer_info,
    has_unlabelled_integer_index,
    parse_git_lfs_pointer,
    quote_ident,
    resolve_dataset,
    sandboxed_diff_session,
)
from .policy import (
    NOISE_RTOL,
    DiffViolationError,
    ParqDiffConfigError,
    ParqDiffError,
    PolicyConfig,
    as_names,
)
from .receipt import build_receipt
from .slices import (
    MAX_POPULATION_SHARE,
    MIN_SLICE_ROWS,
    SliceTarget,
    find_slices,
    select_dimensions,
    slice_operator,
    top_slices,
)

TOOL_VERSION = "0.1.0"
_PANDAS_INDEX_COLUMN = "__index_level_0__"
# The files are already open when these can happen, so the SQL is at fault and not the data.
_REJECTED_QUERY = (
    duckdb.ParserException,
    duckdb.SyntaxException,
    duckdb.BinderException,
    duckdb.CatalogException,
    duckdb.InternalException,
)

_FLOAT_TYPES = frozenset({"FLOAT", "DOUBLE", "REAL", "FLOAT4", "FLOAT8"})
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
_TOL_TICKS: tuple[tuple[str, float], ...] = (
    ("0", 0.0),
    ("1e-9", 1e-9),
    ("1e-6", 1e-6),
    ("1e-4", 1e-4),
    ("0.01", 1e-2),
    ("0.1", 0.1),
    ("1", 1.0),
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
    """Classify a DuckDB column type into semantic families (checking arrays/containers FIRST)."""
    t = raw_type.strip().upper()
    # Container & nested types MUST be classified before scalar prefix checks!
    if "[" in t:
        # 1-D float embedding arrays: FLOAT[], DOUBLE[], FLOAT[768], DOUBLE[384]
        if t.count("[") == 1 and t.endswith("]"):
            elem = t.split("[", 1)[0].strip()
            if elem in _FLOAT_TYPES:
                return "vector"
        return "complex"
    if t.startswith(("STRUCT", "MAP", "UNION", "LIST", "ARRAY", "BLOB", "GEOMETRY", "BIT", "JSON")):
        return "complex"
    if t in _INT_TYPES:
        return "integer"
    if t.startswith(("DECIMAL", "NUMERIC")):
        return "decimal"
    if t in _FLOAT_TYPES:
        return "float"
    if t == "BOOLEAN":
        return "boolean"
    if any(t.startswith(p) for p in ("DATE", "TIME", "TIMESTAMP", "TIMESTAMPTZ", "INTERVAL")):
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
    is_vector: bool = False,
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
    if is_vector and isinstance(val, (list, tuple)):
        n = len(val)
        head = ", ".join(
            f"{v:.4g}" if isinstance(v, (int, float)) and math.isfinite(v) else str(v)
            for v in val[:4]
        )
        suffix = ", …" if n > 4 else ""
        return f"dim={n} [{head}{suffix}]"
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
    if f1 == "vector" and f2 == "vector":
        return True, "vector_type_changed"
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
        if all(u == "VARCHAR" or u.startswith("ENUM") for u in (u1, u2)):
            return True, None  # A pandas categorical is stored differently, but it is the same text.
        return True, "string_type_changed"
    return False, "incompatible_type_changed"


def _profile_columns_batched(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
    schema: list[tuple[str, str]],
    total_rows: int,
    *,
    redact: bool = False,
    redact_key: bytes = b"",
    chunk_size: int = 30,
) -> dict[str, dict[str, Any]]:
    """Profile all columns in a view using batched single-pass vectorized SQL scans."""
    qv = quote_ident(view_name)
    out: dict[str, dict[str, Any]] = {}
    for col_name, raw_type in schema:
        fam = classify_duck_type(raw_type)
        out[col_name] = {
            "type": raw_type,
            "family": fam,
            "null_count": 0,
            "null_pct": 0.0,
            "distinct_count": None,
        }
    if total_rows == 0 or not schema:
        return out

    use_approx_q = total_rows > 200_000
    use_approx_d = total_rows > 500_000
    q_fn = "APPROX_QUANTILE" if use_approx_q else "QUANTILE_CONT"

    for start in range(0, len(schema), chunk_size):
        chunk = schema[start : start + chunk_size]
        exprs: list[str] = []
        layout: list[tuple[str, str, int]] = []
        pos = 0
        for col_name, raw_type in chunk:
            qc = quote_ident(col_name)
            fam = out[col_name]["family"]
            layout.append((col_name, fam, pos))

            # Slot 0: null_count (all families)
            exprs.append(f"COUNT(*) FILTER (WHERE {qc} IS NULL)")
            pos += 1

            # Distinct count on discrete/categorical AND temporal columns (for DATE/day slice attribution)
            if fam in ("integer", "string", "boolean", "temporal"):
                if use_approx_d:
                    exprs.append(f"APPROX_COUNT_DISTINCT({qc})")
                else:
                    exprs.append(f"COUNT(DISTINCT {qc})")
                pos += 1

            if is_numeric_family(fam):
                dcol = f"CAST({qc} AS DOUBLE)"
                if fam == "float":
                    exprs.append(f"COUNT(*) FILTER (WHERE {qc} IS NOT NULL AND isnan({dcol}))")
                    exprs.append(f"COUNT(*) FILTER (WHERE {qc} IS NOT NULL AND isinf({dcol}))")
                    fin_expr = f"CASE WHEN isnan({dcol}) OR isinf({dcol}) THEN NULL ELSE {dcol} END"
                else:
                    exprs.append("0")
                    exprs.append("0")
                    fin_expr = dcol
                whole_expr = f"COUNT(*) FILTER (WHERE ({fin_expr}) = trunc({fin_expr}))"
                exprs.append(f"COUNT({fin_expr})")
                exprs.append(f"COUNT(*) FILTER (WHERE ({fin_expr}) = 0.0)")
                exprs.append(f"MIN({fin_expr})")
                exprs.append(f"{q_fn}({fin_expr}, [0.05, 0.50, 0.95])")
                exprs.append(f"MAX({fin_expr})")
                exprs.append(f"AVG({fin_expr})")
                exprs.append(f"STDDEV_SAMP({fin_expr})")
                exprs.append(whole_expr if fam == "float" else "0")
                pos += 10
            elif fam == "vector":
                exprs.append(f"MIN(len({qc})) FILTER (WHERE {qc} IS NOT NULL)")
                exprs.append(f"MAX(len({qc})) FILTER (WHERE {qc} IS NOT NULL)")
                exprs.append(
                    f"COUNT(*) FILTER (WHERE {qc} IS NOT NULL AND "
                    f"COALESCE(list_bool_or(list_transform(CAST({qc} AS DOUBLE[]), "
                    f"v -> v IS NOT NULL AND (isnan(v) OR isinf(v)))), FALSE))"
                )
                pos += 3
            elif fam == "string":
                exprs.append(f"COUNT(*) FILTER (WHERE CAST({qc} AS VARCHAR) = '')")
                pos += 1
            elif fam == "temporal":
                exprs.append(f"CAST(MIN({qc}) AS VARCHAR)")
                exprs.append(f"CAST(MAX({qc}) AS VARCHAR)")
                pos += 2

        batch_sql = f"SELECT {', '.join(exprs)} FROM {qv}"  # nosec B608
        row = con.execute(batch_sql).fetchone()
        if row is None:
            continue

        for col_name, fam, off in layout:
            prof = out[col_name]
            idx = off
            null_cnt = int(row[idx] or 0)
            prof["null_count"] = null_cnt
            prof["null_pct"] = _pct(null_cnt, total_rows)
            idx += 1

            if fam in ("integer", "string", "boolean", "temporal"):
                prof["distinct_count"] = int(row[idx]) if row[idx] is not None else None
                idx += 1

            if is_numeric_family(fam):
                nan_cnt = int(row[idx] or 0)
                inf_cnt = int(row[idx + 1] or 0)
                fin_cnt = int(row[idx + 2] or 0)
                zero_cnt = int(row[idx + 3] or 0)
                min_v = row[idx + 4]
                qs = row[idx + 5]
                max_v = row[idx + 6]
                mean_v = row[idx + 7]
                std_v = row[idx + 8]
                prof["nan_count"] = nan_cnt
                prof["inf_count"] = inf_cnt
                prof["finite_count"] = fin_cnt
                prof["zero_count"] = zero_cnt
                prof["zero_pct"] = _pct(zero_cnt, total_rows)
                if fin_cnt > 0:
                    prof["min"] = _clean_float(min_v)
                    if isinstance(qs, (list, tuple)) and len(qs) == 3:
                        prof["p05"] = _clean_float(qs[0])
                        prof["p50"] = _clean_float(qs[1])
                        prof["p95"] = _clean_float(qs[2])
                    prof["max"] = _clean_float(max_v)
                    prof["mean"] = _clean_float(mean_v)
                    prof["stddev"] = _clean_float(std_v)
                    # IDs, counts and epochs that became floats (pandas does this when a NULL
                    # appears). A few odd values do not change what the column is. Beyond the size
                    # of a 64-bit integer (24 bits for FLOAT) every value is whole, IDs or not.
                    limit = 2.0**63 if prof["type"].strip().upper() in ("DOUBLE", "FLOAT8") else 2.0**24
                    prof["whole_numbers"] = (
                        fam == "float"
                        and int(row[idx + 9] or 0) >= 0.99 * fin_cnt
                        and max(abs(float(min_v)), abs(float(max_v))) < limit
                    )
            elif fam == "vector":
                prof["min_dim"] = int(row[idx]) if row[idx] is not None else None
                prof["max_dim"] = int(row[idx + 1]) if row[idx + 1] is not None else None
                prof["nan_inf_rows"] = int(row[idx + 2] or 0)
            elif fam == "string":
                empty_cnt = int(row[idx] or 0)
                prof["empty_count"] = empty_cnt
                prof["empty_pct"] = _pct(empty_cnt, total_rows)
            elif fam == "temporal":
                prof["min_ts"] = row[idx]
                prof["max_ts"] = row[idx + 1]

    # Whole-number floats are usually IDs or codes, so slices need their distinct count too
    whole = [name for name, _ in schema if out[name].get("whole_numbers")]
    for start in range(0, len(whole), chunk_size):
        names = whole[start : start + chunk_size]
        fn = "APPROX_COUNT_DISTINCT({})" if use_approx_d else "COUNT(DISTINCT {})"
        got = con.execute(
            f"SELECT {', '.join(fn.format(quote_ident(n)) for n in names)} FROM {qv}"  # nosec B608
        ).fetchone() or ()
        for name, distinct in zip(names, got):
            out[name]["distinct_count"] = int(distinct or 0)

    for prof in out.values():
        prof["distinct_is_estimate"] = use_approx_d and prof["distinct_count"] is not None
        prof["quantiles_are_estimates"] = use_approx_q and "p50" in prof

    # Top values & categories ONLY for low-cardinality discrete string/boolean columns
    for col_name, _ in schema:
        prof = out[col_name]
        fam = prof["family"]
        d_cnt = prof.get("distinct_count")
        if fam in ("string", "boolean") and d_cnt is not None and 0 < d_cnt <= 50:
            qc = quote_ident(col_name)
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
                if d_cnt <= 10:
                    prof["categories"] = sorted(str(r[0]) for r in top_rows)
                else:
                    cat_sql = (
                        f"SELECT DISTINCT CAST({qc} AS VARCHAR) FROM {qv} "  # nosec B608
                        f"WHERE {qc} IS NOT NULL ORDER BY 1 ASC"
                    )
                    prof["categories"] = [str(r[0]) for r in con.execute(cat_sql).fetchall()]
    return out


def _drop_raw_values(prof: dict[str, Any] | None) -> None:
    """Remove statistics that are themselves cell values (extremes, percentiles) when redacting."""
    for field in ("min", "p05", "p50", "p95", "max", "min_ts", "max_ts"):
        if prof is not None and field in prof:
            prof[field] = None


def _unique_columns(
    con: duckdb.DuckDBPyConnection, view: str, profs: dict[str, dict[str, Any]], rows: int
) -> list[str]:
    """Columns that could be a key. Estimated distinct counts are confirmed exactly."""
    found: list[str] = []
    for name, prof in profs.items():
        distinct = prof.get("distinct_count")
        if (
            rows == 0
            or distinct is None
            or prof["null_count"] != 0
            or prof["family"] not in ("integer", "string")
        ):
            continue
        if prof.get("distinct_is_estimate"):
            if distinct < 0.9 * rows:
                continue
            row = con.execute(
                f"SELECT COUNT(DISTINCT {quote_ident(name)}) FROM {quote_ident(view)}"  # nosec B608
            ).fetchone()
            distinct = int(row[0]) if row else 0
        if distinct == rows:
            found.append(name)
            if len(found) >= 5:
                break
    return found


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

    # Primary pair: (p50, mean); fallback for zero-inflated or zero-centered features: (p95, stddev)
    pairs: list[tuple[float | None, float | None, float | None, float | None]] = [
        (base_prof.get("p50"), cand_prof.get("p50"), base_prof.get("mean"), cand_prof.get("mean")),
        (base_prof.get("p95"), cand_prof.get("p95"), base_prof.get("stddev"), cand_prof.get("stddev")),
    ]
    for b1, c1, b2, c2 in pairs:
        if (
            b1 is None
            or c1 is None
            or b2 is None
            or c2 is None
            or abs(b1) < 1e-12
            or abs(b2) < 1e-12
        ):
            continue
        r1 = c1 / b1
        r2 = c2 / b2
        if r1 <= 0 or r2 <= 0:
            continue
        for factor, hint in _SCALE_FACTORS:
            lo, hi = factor * 0.90, factor * 1.10
            if (lo <= r1 <= hi) and (lo <= r2 <= hi):
                return {
                    "factor": factor,
                    "ratio_p50": round(r1, 4),
                    "ratio_mean": round(r2, 4),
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


def _vector_mismatch_sql(lhs: str, rhs: str, atol: float, rtol: float) -> str:
    """Elementwise tolerance comparison for 1-D float embedding arrays (FLOAT[N] / DOUBLE[])."""
    if atol == 0.0 and rtol == 0.0:
        return f"(CAST({lhs} AS DOUBLE[]) IS DISTINCT FROM CAST({rhs} AS DOUBLE[]))"
    atol_lit = repr(float(atol))
    rtol_lit = repr(float(rtol))
    return (
        f"(CASE "
        f"WHEN {lhs} IS NULL AND {rhs} IS NULL THEN FALSE "
        f"WHEN {lhs} IS NULL OR {rhs} IS NULL THEN TRUE "
        f"WHEN len({lhs}) != len({rhs}) THEN TRUE "
        f"ELSE COALESCE(list_bool_or(list_transform("
        f"list_zip(CAST({lhs} AS DOUBLE[]), CAST({rhs} AS DOUBLE[])), "
        f"p -> CASE "
        f"WHEN p[1] IS NULL AND p[2] IS NULL THEN FALSE "
        f"WHEN p[1] IS NULL OR p[2] IS NULL THEN TRUE "
        f"WHEN isnan(p[1]) AND isnan(p[2]) THEN FALSE "
        f"WHEN isnan(p[1]) OR isnan(p[2]) THEN TRUE "
        f"WHEN isinf(p[1]) OR isinf(p[2]) THEN (p[1] != p[2]) "
        f"ELSE abs(p[1] - p[2]) > ({atol_lit} + {rtol_lit} * abs(p[1])) "
        f"END)), FALSE) END)"
    )


def _vector_linf_sql(lhs: str, rhs: str) -> str:
    """Elementwise L-infinity norm max(|a_i - b_i|) over finite paired vector elements."""
    return (
        f"(CASE WHEN {lhs} IS NOT NULL AND {rhs} IS NOT NULL AND len({lhs}) = len({rhs}) "
        f"THEN list_max(list_transform("
        f"list_zip(CAST({lhs} AS DOUBLE[]), CAST({rhs} AS DOUBLE[])), "
        f"p -> CASE WHEN p[1] IS NOT NULL AND p[2] IS NOT NULL "
        f"AND NOT isnan(p[1]) AND NOT isnan(p[2]) AND NOT isinf(p[1]) AND NOT isinf(p[2]) "
        f"THEN abs(p[1] - p[2]) ELSE NULL END)) "
        f"ELSE NULL END)"
    )


def _build_mismatch_sql(
    lhs: str,
    rhs: str,
    bt: str,
    ct: str,
    f1: str,
    f2: str,
    atol: float,
    rtol: float,
    whole_numbers: bool = False,
) -> str:
    """SQL boolean expression evaluating True iff lhs and rhs differ beyond policy tolerances.

    A small relative tolerance is meant for float noise. It must not accept a different ID, price
    or epoch second. So up to NOISE_RTOL it does not apply to decimals, and in float columns of
    whole numbers a change of half a unit or more is drift.
    """
    if f1 == "integer" and f2 == "integer":
        return f"({lhs} IS DISTINCT FROM {rhs})"
    if f1 == "vector" and f2 == "vector":
        return _vector_mismatch_sql(lhs, rhs, atol, rtol)

    if is_numeric_family(f1) and is_numeric_family(f2):
        if f1 in ("integer", "decimal") and f2 in ("integer", "decimal") and atol == 0.0 and rtol == 0.0:
            return f"({lhs} IS DISTINCT FROM {rhs})"
        dl = f"CAST({lhs} AS DOUBLE)"
        dr = f"CAST({rhs} AS DOUBLE)"
        atol_lit = repr(float(atol))
        for_noise = rtol <= NOISE_RTOL
        if for_noise and "decimal" in (f1, f2):
            rtol = min(rtol, 1e-12) if "float" in (f1, f2) else 0.0
        rtol_lit = repr(float(rtol))
        abs_diff = _exact_abs_delta_sql(lhs, rhs, f1, f2)
        if "integer" in (f1, f2):
            # Integers are often IDs: a relative tolerance would accept a different ID.
            rtol_lit = "0.0"
            if "float" in (f1, f2):
                # Beyond 2^53 a DOUBLE cannot hold every integer, so compare as HUGEINT.
                abs_diff = (
                    f"(CASE WHEN GREATEST(ABS({dl}), ABS({dr})) >= 9007199254740992 "
                    f"THEN COALESCE(ABS(CAST(TRY_CAST({lhs} AS HUGEINT) - TRY_CAST({rhs} AS HUGEINT) AS DOUBLE)), "
                    f"ABS({dl} - {dr})) ELSE {abs_diff} END)"
                )
        nan_checks = (
            f"WHEN isnan({dl}) AND isnan({dr}) THEN FALSE "
            f"WHEN isnan({dl}) OR isnan({dr}) THEN TRUE "
            f"WHEN isinf({dl}) OR isinf({dr}) THEN ({dl} != {dr}) "
            if ("float" in (f1, f2))
            else ""
        )
        allowed = f"({atol_lit} + {rtol_lit} * ABS({dl}))"
        if whole_numbers and for_noise and atol < 0.5:
            allowed = f"(CASE WHEN {dl} = trunc({dl}) THEN LEAST({allowed}, 0.5) ELSE {allowed} END)"
        return (
            f"(CASE "
            f"WHEN {lhs} IS NULL AND {rhs} IS NULL THEN FALSE "
            f"WHEN {lhs} IS NULL OR {rhs} IS NULL THEN TRUE "
            f"{nan_checks}"
            f"ELSE {abs_diff} > {allowed} "
            f"END)"
        )

    if f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper():
        return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"
    return f"({lhs} IS DISTINCT FROM {rhs})"


def _build_exact_diff_sql(lhs: str, rhs: str, bt: str, ct: str, f1: str, f2: str) -> str:
    """SQL boolean expression evaluating True iff lhs and rhs are not bit/value identical."""
    if f1 in ("integer", "decimal") and f2 in ("integer", "decimal"):
        return f"({lhs} IS DISTINCT FROM {rhs})"
    if f1 == "vector" and f2 == "vector":
        if bt.strip().upper() == ct.strip().upper():
            return f"({lhs} IS DISTINCT FROM {rhs})"
        return f"(CAST({lhs} AS DOUBLE[]) IS DISTINCT FROM CAST({rhs} AS DOUBLE[]))"
    if f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper():
        return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"
    if f1 == f2 and bt.strip().upper() == ct.strip().upper():
        return f"({lhs} IS DISTINCT FROM {rhs})"
    if {f1, f2} == {"integer", "float"}:
        return (
            f"({exact_number_text_sql(lhs, f1)} IS DISTINCT FROM {exact_number_text_sql(rhs, f2)})"
        )
    if is_numeric_family(f1) and is_numeric_family(f2):
        return f"(CAST({lhs} AS DOUBLE) IS DISTINCT FROM CAST({rhs} AS DOUBLE))"
    return f"(CAST({lhs} AS VARCHAR) IS DISTINCT FROM CAST({rhs} AS VARCHAR))"


def profile_dataset(
    spec: str | Path | Any,
    *,
    redact_samples: bool = False,
    compute_hash: bool = True,
    fast: bool = False,
    hive_partitioning: str = "auto",
) -> dict[str, Any]:
    """Generate a deterministic, zero-egress structural & statistical profile of one dataset."""
    # Handle Git LFS pointers gracefully in git diff / textconv without crashing
    if isinstance(spec, (str, Path)):
        lfs = parse_git_lfs_pointer(spec)
        if lfs is not None:
            p = Path(spec)
            return {
                "tool_version": TOOL_VERSION,
                "display_name": p.name,
                "format": "git-lfs",
                "file_count": 1,
                "total_bytes": int(lfs.get("size", 0)) if lfs.get("size", "").isdigit() else 0,
                "content_sha256": lfs.get("oid", "").replace("sha256:", ""),
                "row_count": 0,
                "column_count": 0,
                "footer": {"git_lfs": lfs},
                "candidate_keys": [],
                "columns": [],
            }

    redact_key = os.urandom(32) if redact_samples else b""
    ds = resolve_dataset(
        spec,
        hive_partitioning=hive_partitioning,
        compute_hash=compute_hash,
        memory_label="dataset",
    )
    with sandboxed_diff_session(ds, None) as con:
        try:
            footer = extract_parquet_footer_info(con, ds)
            schema = _describe_view(con, "_pq_base")
            if ds.format in ("csv", "tsv") and align_csv_types(con, "_pq_base", ds, schema, []):
                schema = _describe_view(con, "_pq_base")
            # Instant zero-data-scan footer mode for very large (>100 MiB) Parquet files in `textconv` / `--fast`
            if fast and ds.format == "parquet" and ds.total_bytes > 100 * 1024 * 1024:
                rc_row = con.execute(
                    "SELECT COALESCE(SUM(num_rows), 0) FROM parquet_file_metadata(?)",
                    [list(ds.files)],
                ).fetchone()
                row_cnt = int(rc_row[0] or 0) if rc_row else 0
                columns = [
                    {
                        "name": col_name,
                        "type": col_type,
                        "family": classify_duck_type(col_type),
                        "null_count": None,
                        "null_pct": None,
                        "distinct_count": None,
                    }
                    for col_name, col_type in schema
                ]
                footer["fast_footer_only"] = True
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
                    "candidate_keys": [],
                    "columns": columns,
                }

            row_cnt_row = con.execute('SELECT COUNT(*) FROM "_pq_base"').fetchone()
            row_cnt = int(row_cnt_row[0] or 0) if row_cnt_row else 0
            row_digest = ""
            try:
                row_digest = compute_memory_dataset_digest(con, "_pq_base", schema, row_cnt)
            except duckdb.Error:
                row_digest = ""
            c_sha = ds.content_sha256
            if ds.format == "memory" and compute_hash:
                c_sha = row_digest

            profs = _profile_columns_batched(
                con, "_pq_base", schema, row_cnt, redact=redact_samples, redact_key=redact_key
            )
            columns: list[dict[str, Any]] = []
            candidate_keys = _unique_columns(con, "_pq_base", profs, row_cnt)
            for name in candidate_keys:
                profs[name].update(distinct_count=row_cnt, distinct_is_estimate=False)
            for col_name, _ in schema:
                p = profs[col_name]
                p["name"] = col_name
                if redact_samples:
                    _drop_raw_values(p)
                columns.append(p)
            return {
                "tool_version": TOOL_VERSION,
                "display_name": ds.display_name,
                "format": ds.format,
                "file_count": len(ds.files),
                "total_bytes": ds.total_bytes,
                "content_sha256": c_sha,
                "row_content_digest": row_digest,
                "row_count": row_cnt,
                "column_count": len(schema),
                "footer": footer,
                "candidate_keys": candidate_keys,
                "columns": columns,
            }
        except duckdb.Error as exc:
            raise ParqDiffConfigError(f"Error reading dataset {ds.display_name!r}: {exc}") from exc


def compare(
    baseline: str | Path | Any,
    candidate: str | Path | Any,
    policy: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Run a 6-layer semantic diff between baseline and candidate datasets (files or DataFrames)."""
    t0 = time.perf_counter()
    pol = policy or PolicyConfig()
    redact_key = os.urandom(32) if pol.redact_samples else b""
    ds_base = resolve_dataset(
        baseline, hive_partitioning=pol.hive_partitioning, memory_label="baseline"
    )
    ds_cand = resolve_dataset(
        candidate, hive_partitioning=pol.hive_partitioning, memory_label="candidate"
    )

    with sandboxed_diff_session(
        ds_base,
        ds_cand,
        memory_limit=pol.memory_limit,
        threads=pol.threads,
    ) as con:
        try:
            return _execute_compare_in_session(con, ds_base, ds_cand, pol, t0, redact_key)
        except duckdb.OutOfMemoryException as exc:
            limit = f" of {pol.memory_limit}" if pol.memory_limit else ""
            raise ParqDiffConfigError(
                f"The comparison ran out of its memory limit{limit}. Raise --memory-limit, lower "
                f"--threads, or compare fewer columns with --columns. DuckDB said: {exc}"
            ) from exc
        except _REJECTED_QUERY as exc:
            raise ParqDiffError(
                "DuckDB rejected a query that parqdiff wrote. This is a bug in parqdiff, not a "
                f"problem with your data; please report it. DuckDB said: {exc}"
            ) from exc
        except duckdb.Error as exc:
            raise ParqDiffConfigError(
                f"Data comparison failed cleanly on corrupt or unreadable input: {exc}"
            ) from exc


def _pct(part: int, whole: int) -> float:
    """Percentage at full precision. Gates compare it, so one bad row must never round to 0."""
    return float(f"{part * 100.0 / whole:.12g}") if whole else 0.0


def format_pct(value: float, unit: str = "%") -> str:
    """Three decimals, but never print a small non-zero share as 0.000."""
    if value != 0 and abs(value) < 0.0005:
        return f"{value:.{-math.floor(math.log10(abs(value)))}f}{unit}"
    return f"{value:.3f}{unit}"


def _key_join_pred(qk: str, bt: str, ct: str) -> str:
    can_cmp, _ = _types_compatible_for_value_diff(bt, ct)
    f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
    if can_cmp and not (f1 == f2 == "string" and bt.strip().upper() != ct.strip().upper()):
        # An integer key read back as DOUBLE (pandas does this when a NULL appears) must still
        # match, without merging keys beyond 2^53.
        if {f1, f2} == {"integer", "float"}:
            return (
                f"{exact_number_text_sql(f'b.{qk}', f1)} = {exact_number_text_sql(f'c.{qk}', f2)}"
            )
        return f"b.{qk} = c.{qk}"
    return f"CAST(b.{qk} AS VARCHAR) = CAST(c.{qk} AS VARCHAR)"


def _helper_prefix(columns: Iterable[str]) -> str:
    """A prefix for our own columns in SQL that no data column starts with.

    With a clash DuckDB may silently read the data column instead, and real drift is missed.
    """
    names = [c.lower() for c in columns]  # DuckDB ignores case
    prefix = "_pq_"
    while any(n.startswith(prefix) for n in names):
        prefix = f"_{prefix}"
    return prefix


def _comparable_projections(
    cols: list[str], base_map: dict[str, str], cand_map: dict[str, str]
) -> tuple[list[str], list[str]]:
    """One SQL expression per column and side, with matching types, to compare whole rows exactly."""
    b_parts: list[str] = []
    c_parts: list[str] = []
    for col in cols:
        qc = quote_ident(col)
        bt, ct = base_map[col], cand_map[col]
        f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
        if bt.strip().upper() == ct.strip().upper():
            b_sql = c_sql = qc
        elif f1 == f2 == "integer":
            b_sql = c_sql = f"CAST({qc} AS HUGEINT)"
        elif f1 == f2 == "vector":
            b_sql = c_sql = f"CAST({qc} AS DOUBLE[])"
        elif {f1, f2} == {"integer", "float"}:
            b_sql, c_sql = exact_number_text_sql(qc, f1), exact_number_text_sql(qc, f2)
        elif is_numeric_family(f1) and is_numeric_family(f2) and "float" in (f1, f2):
            b_sql = c_sql = f"CAST({qc} AS DOUBLE)"
        else:
            b_sql = c_sql = f"CAST({qc} AS VARCHAR)"
        b_parts.append(b_sql)
        c_parts.append(c_sql)
    return b_parts, c_parts


def _is_fuzzy(duck_type: str) -> bool:
    return classify_duck_type(duck_type) in ("float", "decimal", "vector")


def _match_rows_within_tolerance(
    con: duckdb.DuckDBPyConnection,
    *,
    cols: list[str],
    n_keys: int,
    base_map: dict[str, str],
    cand_map: dict[str, str],
    mismatch_exprs: dict[str, str],
    exact_first: bool,
    aux: str,
) -> None:
    """Pair rows of "_pq_l_b" and "_pq_l_c" that are equal within tolerance.

    Both tables have a row number in the column `id` (with the prefix `aux`).

    Fills "_pq_pairs" (bid, cid). Every pair is checked with the real tolerance rule, so a pair is
    always right; at worst a possible pair is missed, and its rows are reported as different.

    Rows are looked up by their exact columns plus their numbers rounded to a FLOAT (about seven
    digits). The second round shifts the numbers a little, for values that noise pushed across a
    rounding border. The last round pairs what remains in sorted order.
    """
    b_exprs, c_exprs = _comparable_projections(cols, base_map, cand_map)
    fuzzy = [_is_fuzzy(base_map[c]) and _is_fuzzy(cand_map[c]) for c in cols]

    def rounded(expr: str, col: str, shift: float) -> str:
        if classify_duck_type(base_map[col]) == "vector":
            return f"list_transform(CAST({expr} AS DOUBLE[]), v -> TRY_CAST(v * {shift!r} AS FLOAT))"
        return f"TRY_CAST(CAST({expr} AS DOUBLE) * {shift!r} AS FLOAT)"

    def group(exprs: list[str], shift: float | None, upto: int) -> str:
        parts = [
            rounded(e, c, shift) if shift is not None and f else e
            for e, c, f in zip(exprs[:upto], cols, fuzzy)
        ]
        return f"STRUCT_PACK({', '.join(f'f{i} := {e}' for i, e in enumerate(parts))})" if parts else "0"

    def order(exprs: list[str]) -> str:
        return ", ".join(exprs[i] for i in sorted(range(len(cols)), key=lambda i: fuzzy[i])) or "1"

    con.execute('CREATE OR REPLACE TEMP TABLE "_pq_pairs" (bid BIGINT, cid BIGINT)')
    mismatch = " OR ".join(mismatch_exprs.values()) or "FALSE"
    rounds: list[tuple[float | None, int, str]] = []
    if exact_first:
        rounds.append((None, len(cols), "FALSE"))
    if any(fuzzy):
        rounds += [(1.0, len(cols), mismatch), (1.00000003, len(cols), mismatch)]
        rounds.append((None, n_keys, mismatch))
    for shift, upto, differs in rounds:
        sides = [
            f"(SELECT *, {group(exprs, shift, upto)} AS {aux}g, ROW_NUMBER() OVER "  # nosec B608
            f"(PARTITION BY {group(exprs, shift, upto)} ORDER BY {order(exprs)}) AS {aux}o "
            f'FROM "_pq_l_{side}" l ANTI JOIN "_pq_pairs" p ON l.{aux}id = p.{side}id) {side}'
            for side, exprs in (("b", b_exprs), ("c", c_exprs))
        ]
        con.execute(
            f'INSERT INTO "_pq_pairs" SELECT b.{aux}id, c.{aux}id FROM {sides[0]} JOIN {sides[1]} '  # nosec B608
            f"ON b.{aux}g IS NOT DISTINCT FROM c.{aux}g AND b.{aux}o = c.{aux}o WHERE NOT ({differs})"
        )


def _count_differences_inside_pairs(
    con: duckdb.DuckDBPyConnection,
    cols: list[str],
    base_map: dict[str, str],
    cand_map: dict[str, str],
    aux: str,
) -> dict[str, int]:
    """Per column: matched pairs whose values are not bit-identical (they agree within tolerance)."""
    if not cols:
        return {}
    exact = [
        _build_exact_diff_sql(
            f"b.{quote_ident(c)}",
            f"c.{quote_ident(c)}",
            base_map[c],
            cand_map[c],
            classify_duck_type(base_map[c]),
            classify_duck_type(cand_map[c]),
        )
        for c in cols
    ]
    row = con.execute(
        f"SELECT {', '.join(f'COUNT(*) FILTER (WHERE {e})' for e in exact)} "  # nosec B608
        f'FROM "_pq_pairs" p JOIN "_pq_l_b" b ON b.{aux}id = p.bid JOIN "_pq_l_c" c ON c.{aux}id = p.cid'
    ).fetchone() or ()
    return {c: int(n) for c, n in zip(cols, row)}


@dataclass
class _ExcludedRows:
    """Result of comparing the rows that a 1:1 key join leaves out."""

    base_rows: int
    cand_rows: int
    differing: int
    mismatches: dict[str, int]
    within_tolerance: dict[str, int]
    samples: list[tuple[Any, str, Any, Any]]


def _compare_rows_without_unique_key(
    con: duckdb.DuckDBPyConnection,
    *,
    keys: tuple[str, ...],
    value_cols: list[str],
    base_map: dict[str, str],
    cand_map: dict[str, str],
    join_on: str,
    mismatch_exprs: dict[str, str],
    sample_limit: int,
    aux: str,
) -> _ExcludedRows:
    """Compare the rows with a duplicate or NULL key as whole rows, within tolerance.

    Rows without a partner count as different. To say which column changed, they are lined up with
    the unmatched rows of the same key on the other side.
    """
    cols = [*keys, *value_cols]
    key_select = ", ".join(quote_ident(k) for k in keys)
    any_null = " OR ".join(f"{quote_ident(k)} IS NULL" for k in keys)
    counts: list[int] = []
    for side, view in (("b", "_pq_base"), ("c", "_pq_cand")):
        side_keys = ", ".join(f"{side}.{quote_ident(k)}" for k in keys)
        con.execute(
            f'CREATE OR REPLACE TEMP TABLE "_pq_l_{side}" AS '  # nosec B608
            f"SELECT {', '.join(quote_ident(c) for c in cols)}, ROW_NUMBER() OVER () AS {aux}id "
            f'FROM "{view}" WHERE ({any_null}) OR ({key_select}) IN (SELECT ({side_keys}) '
            f'FROM "_pq_b_kcnt" b JOIN "_pq_c_kcnt" c ON {join_on} WHERE b.{aux}kcnt > 1 OR c.{aux}kcnt > 1)'
        )
        counts.append(int((con.execute(f'SELECT COUNT(*) FROM "_pq_l_{side}"').fetchone() or (0,))[0]))  # nosec B608
    _match_rows_within_tolerance(
        con,
        cols=cols,
        n_keys=len(keys),
        base_map=base_map,
        cand_map=cand_map,
        mismatch_exprs=mismatch_exprs,
        exact_first=True,
        aux=aux,
    )
    within = _count_differences_inside_pairs(con, value_cols, base_map, cand_map, aux)

    b_exprs, c_exprs = _comparable_projections(cols, base_map, cand_map)
    order_ids = sorted(range(len(cols)), key=lambda i: _is_fuzzy(base_map[cols[i]]))
    lined_up = []
    for side, exprs in (("b", b_exprs), ("c", c_exprs)):
        key = f"STRUCT_PACK({', '.join(f'f{i} := {e}' for i, e in enumerate(exprs[: len(keys)]))})"
        lined_up.append(
            f"(SELECT *, {key} AS {aux}g, ROW_NUMBER() OVER (PARTITION BY {key} "  # nosec B608
            f"ORDER BY {', '.join(exprs[i] for i in order_ids)}) AS {aux}o "
            f'FROM "_pq_l_{side}" l ANTI JOIN "_pq_pairs" p ON l.{aux}id = p.{side}id) {side}'
        )
    source = (
        f"FROM {lined_up[0]} FULL JOIN {lined_up[1]} "
        f"ON b.{aux}g IS NOT DISTINCT FROM c.{aux}g AND b.{aux}o = c.{aux}o"
    )
    paired = f"b.{aux}id IS NOT NULL AND c.{aux}id IS NOT NULL"
    row = con.execute(
        "SELECT COUNT(*)"  # nosec B608
        + "".join(f", COUNT(*) FILTER (WHERE {paired} AND ({mismatch_exprs[c]}))" for c in value_cols)
        + f" {source}"
    ).fetchone() or (0,)
    mismatches = {c: int(n) for c, n in zip(value_cols, row[1:])}
    samples: list[tuple[Any, str, Any, Any]] = []
    key_text = " || ' | ' || ".join(f"COALESCE(CAST(b.{quote_ident(k)} AS VARCHAR), 'NULL')" for k in keys)
    for col in [c for c in value_cols if mismatches.get(c)][:sample_limit]:
        qc = quote_ident(col)
        for r in con.execute(
            f"SELECT {key_text} AS k, CAST(b.{qc} AS VARCHAR), CAST(c.{qc} AS VARCHAR) {source} "  # nosec B608
            f"WHERE {paired} AND ({mismatch_exprs[col]}) ORDER BY 1, 2, 3 LIMIT 2"
        ).fetchall():
            samples.append((r[0], col, r[1], r[2]))
    for table in ("_pq_l_b", "_pq_l_c", "_pq_pairs"):
        con.execute(f'DROP TABLE "{table}"')
    return _ExcludedRows(
        counts[0], counts[1], int(row[0] or 0), mismatches, within, samples[:sample_limit]
    )


_KEYLESS_PROBE_ROWS = 20_000


def _diff_rows_keyless(
    con: duckdb.DuckDBPyConnection,
    *,
    cols: list[str],
    base_map: dict[str, str],
    cand_map: dict[str, str],
    b_proj: str,
    c_proj: str,
    mismatch_exprs: dict[str, str],
    use_tolerance: bool,
    aux: str,
) -> tuple[int, int, int, dict[str, int]]:
    """Find the rows that have no equal partner on the other side.

    Leaves them in "_pq_only_b" and "_pq_only_c" (all columns, plus the number of
    copies per row in the column `d`, with the prefix `aux`).
    Returns (exact differences, baseline-only rows, candidate-only rows, columns that differ only
    within tolerance).
    """
    names = ", ".join(quote_ident(c) for c in cols)
    con.execute(
        'CREATE OR REPLACE TEMP TABLE "_pq_diff" AS '  # nosec B608
        f"SELECT {names}, CAST(SUM({aux}s) AS BIGINT) AS {aux}net FROM ("
        f'SELECT {b_proj}, 1 AS {aux}s FROM "_pq_base" UNION ALL SELECT {c_proj}, -1 FROM "_pq_cand") '
        f"GROUP BY {names} HAVING SUM({aux}s) <> 0"
    )
    for side, sign in (("b", ""), ("c", "-")):
        con.execute(
            f'CREATE OR REPLACE TEMP VIEW "_pq_only_{side}" AS SELECT {names}, {sign}{aux}net AS {aux}d '  # nosec B608
            f'FROM "_pq_diff" WHERE {sign}{aux}net > 0'
        )

    def totals() -> tuple[int, int]:
        only_b, only_c = (
            int((con.execute(f'SELECT COALESCE(SUM({aux}d), 0) FROM "_pq_only_{x}"').fetchone() or (0,))[0])  # nosec B608
            for x in "bc"
        )
        return only_b, only_c

    only_b, only_c = totals()
    exact_diff = max(only_b, only_c)
    same_types = all(
        base_map[c] == cand_map[c]
        or classify_duck_type(base_map[c]) == classify_duck_type(cand_map[c]) == "float"
        for c in cols
    )
    fuzzy = [c for c in cols if _is_fuzzy(base_map[c])]
    if not (use_tolerance and same_types and fuzzy and only_b and only_c):
        return exact_diff, only_b, only_c, {}

    # Look first whether float noise explains the differences at all. For two unrelated datasets
    # the matching below would be a lot of work for nothing.
    match = " AND ".join(
        f"TRY_CAST(CAST(b.{q} AS DOUBLE) AS FLOAT) IS NOT DISTINCT FROM TRY_CAST(CAST(c.{q} AS DOUBLE) AS FLOAT)"
        if c in fuzzy and classify_duck_type(base_map[c]) != "vector"
        else f"b.{q} IS NOT DISTINCT FROM c.{q}"
        for c, q in ((c, quote_ident(c)) for c in cols)
        if classify_duck_type(base_map[c]) != "vector"
    )
    hit = con.execute(
        f'SELECT 1 FROM (SELECT * FROM "_pq_only_b" LIMIT {_KEYLESS_PROBE_ROWS}) b '  # nosec B608
        f'JOIN "_pq_only_c" c ON {match or "TRUE"} LIMIT 1'
    ).fetchone()
    if hit is None and (only_b != only_c or only_b > _KEYLESS_PROBE_ROWS):
        return exact_diff, only_b, only_c, {}

    try:
        for side in "bc":
            con.execute(
                f'CREATE OR REPLACE TEMP TABLE "_pq_l_{side}" AS SELECT {names}, '  # nosec B608
                f"ROW_NUMBER() OVER () AS {aux}id FROM (SELECT *, UNNEST(range({aux}d)) AS {aux}i "
                f'FROM "_pq_only_{side}")'
            )
        _match_rows_within_tolerance(
            con,
            cols=cols,
            n_keys=0,
            base_map=base_map,
            cand_map=cand_map,
            mismatch_exprs=mismatch_exprs,
            exact_first=False,
            aux=aux,
        )
        within = _count_differences_inside_pairs(con, cols, base_map, cand_map, aux)
        for side in "bc":
            con.execute(
                f'CREATE OR REPLACE TEMP VIEW "_pq_only_{side}" AS SELECT {names}, 1 AS {aux}d '  # nosec B608
                f'FROM "_pq_l_{side}" l ANTI JOIN "_pq_pairs" p ON l.{aux}id = p.{side}id'
            )
    except duckdb.OutOfMemoryException:
        return exact_diff, only_b, only_c, {}
    only_b, only_c = totals()
    return exact_diff, only_b, only_c, within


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
    base_untyped, cand_untyped = (ds.format in ("csv", "tsv") for ds in (ds_base, ds_cand))
    if base_untyped:
        other = [] if cand_untyped else cand_schema
        if align_csv_types(con, "_pq_base", ds_base, base_schema, other):
            base_schema = _describe_view(con, "_pq_base")
    if cand_untyped:
        other = [] if base_untyped else base_schema
        if align_csv_types(con, "_pq_cand", ds_cand, cand_schema, other):
            cand_schema = _describe_view(con, "_pq_cand")
    # pandas saves an unnamed index to Parquet as "__index_level_0__".
    index_notes: list[str] = []
    for view, ds, mine, other in (
        ("_pq_base", ds_base, base_schema, cand_schema),
        ("_pq_cand", ds_cand, cand_schema, base_schema),
    ):
        names, other_names = [n for n, _ in mine], [n for n, _ in other]
        if (
            ds.format == "memory"
            and "index" in names
            and "index" not in other_names
            and _PANDAS_INDEX_COLUMN in other_names
        ):
            con.execute(f'ALTER TABLE "{view}" RENAME "index" TO "{_PANDAS_INDEX_COLUMN}"')
            mine[:] = [(_PANDAS_INDEX_COLUMN if n == "index" else n, t) for n, t in mine]
        if has_unlabelled_integer_index(ds.memory_obj):
            index_notes.append(
                f"{ds.display_name}: its unnamed integer index is not compared. "
                "If it holds data such as IDs, call reset_index() first."
            )
    base_map = dict(base_schema)
    cand_map = dict(cand_schema)
    aux = _helper_prefix([*base_map, *cand_map])
    if (_PANDAS_INDEX_COLUMN in base_map) != (_PANDAS_INDEX_COLUMN in cand_map):
        if _PANDAS_INDEX_COLUMN not in (*pol.keys, *pol.columns):
            for mapping, listed in ((base_map, base_schema), (cand_map, cand_schema)):
                mapping.pop(_PANDAS_INDEX_COLUMN, None)
                listed[:] = [item for item in listed if item[0] != _PANDAS_INDEX_COLUMN]
            index_notes.append(
                f"Only one side has the pandas row index {_PANDAS_INDEX_COLUMN}; it is not compared."
            )
    base_order = {name: idx for idx, (name, _) in enumerate(base_schema)}
    cand_order = {name: idx for idx, (name, _) in enumerate(cand_schema)}

    for k in pol.keys:
        if k not in base_map:
            raise ParqDiffConfigError(
                f"Key column {k!r} not found in baseline ({ds_base.display_name}). "
                "On the command line, put double quotes inside the argument if the name "
                "contains a comma: --key '\"a,b\"'"
            )
        if k not in cand_map:
            raise ParqDiffConfigError(
                f"Key column {k!r} not found in candidate ({ds_cand.display_name})."
            )

    b_cnt_r = con.execute('SELECT COUNT(*) FROM "_pq_base"').fetchone()
    c_cnt_r = con.execute('SELECT COUNT(*) FROM "_pq_cand"').fetchone()
    base_rows = int(b_cnt_r[0] or 0) if b_cnt_r else 0
    cand_rows = int(c_cnt_r[0] or 0) if c_cnt_r else 0

    base_sha = (
        compute_memory_dataset_digest(con, "_pq_base", base_schema, base_rows)
        if ds_base.format == "memory"
        else ds_base.content_sha256
    )
    cand_sha = (
        compute_memory_dataset_digest(con, "_pq_cand", cand_schema, cand_rows)
        if ds_cand.format == "memory"
        else ds_cand.content_sha256
    )

    row_delta = cand_rows - base_rows
    if base_rows > 0:
        row_delta_pct = _pct(abs(row_delta), base_rows)
        signed_row_delta_pct = _pct(row_delta, base_rows)
    else:
        row_delta_pct = 100.0 if cand_rows > 0 else 0.0
        signed_row_delta_pct = row_delta_pct

    ignore_set = set(pol.ignore_columns)
    key_set = set(pol.keys)
    select_set = (set(pol.columns) | key_set) if pol.columns else None

    if pol.columns:
        missing_both = [c for c in pol.columns if c not in base_map and c not in cand_map]
        if missing_both:
            raise ParqDiffConfigError(
                f"Selected --columns not found in baseline or candidate: {', '.join(missing_both)}"
            )

    unknown_ignored = sorted(c for c in pol.ignore_columns if c not in base_map and c not in cand_map)

    all_col_names: list[str] = [n for n, _ in base_schema]
    for n, _ in cand_schema:
        if n not in base_map:
            all_col_names.append(n)
    if select_set is not None:
        all_col_names = [n for n in all_col_names if n in select_set]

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

    # Batched single-pass column profiling (1 vectorized scan per 30 columns instead of 4×N!)
    active_base_schema = [
        (c, base_map[c])
        for c in all_col_names
        if c in base_map and col_entries[c]["status"] != "IGNORED"
    ]
    active_cand_schema = [
        (c, cand_map[c])
        for c in all_col_names
        if c in cand_map and col_entries[c]["status"] != "IGNORED"
    ]
    base_profs = _profile_columns_batched(
        con, "_pq_base", active_base_schema, base_rows, redact=pol.redact_samples, redact_key=redact_key
    )
    cand_profs = _profile_columns_batched(
        con, "_pq_cand", active_cand_schema, cand_rows, redact=pol.redact_samples, redact_key=redact_key
    )

    suggested_keys = [] if pol.keys else _unique_columns(con, "_pq_base", base_profs, base_rows)
    for col in all_col_names:
        entry = col_entries[col]
        if entry["status"] == "IGNORED":
            continue
        b_prof = base_profs.get(col)
        c_prof = cand_profs.get(col)
        entry["baseline_profile"] = b_prof
        entry["candidate_profile"] = c_prof

        if b_prof is not None and c_prof is not None:
            entry["null_delta_pp"] = round(c_prof["null_pct"] - b_prof["null_pct"], 10)
            if "zero_pct" in b_prof and "zero_pct" in c_prof:
                entry["zero_delta_pp"] = round(c_prof["zero_pct"] - b_prof["zero_pct"], 10)
            else:
                entry["zero_delta_pp"] = None
            if "empty_pct" in b_prof and "empty_pct" in c_prof:
                entry["empty_delta_pp"] = round(c_prof["empty_pct"] - b_prof["empty_pct"], 10)
            else:
                entry["empty_delta_pp"] = None
            b_ni = int(b_prof.get("nan_count") or 0) + int(b_prof.get("inf_count") or 0) + int(b_prof.get("nan_inf_rows") or 0)
            c_ni = int(c_prof.get("nan_count") or 0) + int(c_prof.get("inf_count") or 0) + int(c_prof.get("nan_inf_rows") or 0)
            entry["nan_inf_delta"] = c_ni - b_ni
            entry["unit_flip"] = _detect_unit_flip(b_prof, c_prof)
            b_cats = set(b_prof.get("categories") or [])
            c_cats = set(c_prof.get("categories") or [])
            if b_cats or c_cats:
                entry["added_categories"] = sorted(c_cats - b_cats)[:15]
                entry["removed_categories"] = sorted(b_cats - c_cats)[:15]
        else:
            entry["null_delta_pp"] = None
            entry["zero_delta_pp"] = None
            entry["empty_delta_pp"] = None
            entry["nan_inf_delta"] = 0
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

    def mismatch_sql(col: str, atol: float = pol.atol, rtol: float = pol.rtol) -> str:
        qc = quote_ident(col)
        bt, ct = base_map[col], cand_map[col]
        return _build_mismatch_sql(
            f"b.{qc}",
            f"c.{qc}",
            bt,
            ct,
            classify_duck_type(bt),
            classify_duck_type(ct),
            atol,
            rtol,
            bool((col_entries[col].get("baseline_profile") or {}).get("whole_numbers")),
        )

    key_summary: dict[str, Any]
    root_cause_slices: list[dict[str, Any]] = []
    slice_jobs: list[tuple[str, str, list[SliceTarget]]] = []
    slices_out_of_memory: list[str] = []
    slice_search: dict[str, Any] | None = None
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

        # Materialize narrow key-count TEMP TABLEs once (prevents re-executing GROUP BY 7+ times)
        b_kcnt_sql = (
            f'CREATE TEMP TABLE "_pq_b_kcnt" AS '  # nosec B608
            f'SELECT {k_select}, COUNT(*) AS {aux}kcnt FROM "_pq_base" '
            f"WHERE {k_nonnull_plain} GROUP BY {k_select}"
        )
        con.execute(b_kcnt_sql)

        c_kcnt_sql = (
            f'CREATE TEMP TABLE "_pq_c_kcnt" AS '  # nosec B608
            f'SELECT {k_select}, COUNT(*) AS {aux}kcnt FROM "_pq_cand" '
            f"WHERE {k_nonnull_plain} GROUP BY {k_select}"
        )
        con.execute(c_kcnt_sql)

        b_nk_sql = f'SELECT COUNT(*) FROM "_pq_base" b WHERE NOT ({k_nonnull_b})'  # nosec B608
        b_null_k = int((con.execute(b_nk_sql).fetchone() or (0,))[0])
        c_nk_sql = f'SELECT COUNT(*) FROM "_pq_cand" c WHERE NOT ({k_nonnull_c})'  # nosec B608
        c_null_k = int((con.execute(c_nk_sql).fetchone() or (0,))[0])

        b_kstats = con.execute(
            f'SELECT COUNT(*), COALESCE(SUM({aux}kcnt - 1), 0), COUNT(*) FILTER (WHERE {aux}kcnt > 1) '  # nosec B608
            'FROM "_pq_b_kcnt"'
        ).fetchone() or (0, 0, 0)
        c_kstats = con.execute(
            f'SELECT COUNT(*), COALESCE(SUM({aux}kcnt - 1), 0), COUNT(*) FILTER (WHERE {aux}kcnt > 1) '  # nosec B608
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
            f"COUNT(*) FILTER (WHERE b.{aux}kcnt IS NOT NULL AND c.{aux}kcnt IS NOT NULL), "
            f"COUNT(*) FILTER (WHERE b.{aux}kcnt = 1 AND c.{aux}kcnt = 1), "
            f"COUNT(*) FILTER (WHERE b.{aux}kcnt IS NOT NULL AND c.{aux}kcnt IS NOT NULL AND (b.{aux}kcnt > 1 OR c.{aux}kcnt > 1)), "
            f"COUNT(*) FILTER (WHERE b.{aux}kcnt IS NULL AND c.{aux}kcnt IS NOT NULL), "
            f"COUNT(*) FILTER (WHERE b.{aux}kcnt IS NOT NULL AND c.{aux}kcnt IS NULL) "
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
            _pct(added_keys + removed_keys, b_dist_keys)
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
            f"WHERE {aux}kcnt > 1 ORDER BY {aux}kcnt DESC, 1 ASC LIMIT 5"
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
            f"WHERE b.{aux}kcnt IS NULL ORDER BY 1 ASC LIMIT 5"
        )
        added_key_samples = [
            _format_cell_val(r[0], redact=pol.redact_samples, redact_key=redact_key)
            for r in con.execute(add_k_sql).fetchall()
        ]
        rem_k_sql = (
            f'SELECT {b_key_expr} FROM "_pq_b_kcnt" b '  # nosec B608
            f'LEFT JOIN "_pq_c_kcnt" c ON {join_on} '
            f"WHERE c.{aux}kcnt IS NULL ORDER BY 1 ASC LIMIT 5"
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
            "excluded_rows_baseline": 0,
            "excluded_rows_candidate": 0,
            "excluded_rows_differing": 0,
            "excluded_rows_differing_pct": 0.0,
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
            + f" WHERE ({k_nonnull_b}) AND bk.{aux}kcnt = 1"
        )
        con.execute(b1_sql)
        c1_sql = (
            f'CREATE TEMP VIEW "_pq_c_1to1" AS '  # nosec B608
            f'SELECT c.* FROM "_pq_cand" c '
            f'INNER JOIN "_pq_c_kcnt" ck ON '
            + " AND ".join(f"c.{qk} = ck.{qk}" for qk in qkeys)
            + f" WHERE ({k_nonnull_c}) AND ck.{aux}kcnt = 1"
        )
        con.execute(c1_sql)

        col_mismatch_exprs: dict[str, str] = {}
        any_row_drift = "FALSE"
        if comparable_value_cols and matched_1to1 > 0:
            exact_exprs: list[str] = []
            col_agg_blocks: list[tuple[str, list[str]]] = []

            for idx, col in enumerate(comparable_value_cols):
                qc = quote_ident(col)
                bt, ct = base_map[col], cand_map[col]
                f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
                mexpr = mismatch_sql(col)
                eexpr = _build_exact_diff_sql(f"b.{qc}", f"c.{qc}", bt, ct, f1, f2)
                col_mismatch_exprs[col] = mexpr
                exact_exprs.append(eexpr)
                parts = [
                    f"COUNT(*) FILTER (WHERE {mexpr}) AS m_{idx}",
                    f"COUNT(*) FILTER (WHERE {eexpr}) AS ex_{idx}",
                ]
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
                    parts.append(f"MAX({exact_abs}) FILTER (WHERE {finite_both}) AS dabs_{idx}")
                    parts.append(
                        f"MAX({exact_abs} / NULLIF(ABS({dl}), 0.0)) "
                        f"FILTER (WHERE {finite_both} AND ABS({dl}) > 0.0) AS drel_{idx}"
                    )
                    parts.append(
                        f"COUNT(*) FILTER (WHERE ({mexpr}) AND NOT ({finite_both})) AS nf_{idx}"
                    )
                elif f1 == "vector" and f2 == "vector":
                    vlinf = _vector_linf_sql(f"b.{qc}", f"c.{qc}")
                    parts.append(f"MAX({vlinf}) AS dabs_{idx}")
                    parts.append(f"NULL AS drel_{idx}")
                    parts.append(
                        f"COUNT(*) FILTER (WHERE ({mexpr}) AND ({vlinf}) IS NULL) AS nf_{idx}"
                    )
                else:
                    parts.append(f"NULL AS dabs_{idx}")
                    parts.append(f"NULL AS drel_{idx}")
                    parts.append(f"COUNT(*) FILTER (WHERE {mexpr}) AS nf_{idx}")
                col_agg_blocks.append((col, parts))

            any_row_drift = " OR ".join(col_mismatch_exprs.values())
            any_exact_diff = " OR ".join(exact_exprs)

            # Chunk wide tables (40 cols/query) to prevent quadratic DuckDB SQL binder overhead
            agg_chunk_sz = 40
            per_col_stats: dict[str, tuple[int, int, float | None, float | None, int]] = {}
            if len(col_agg_blocks) <= agg_chunk_sz:
                flat_parts = [p for _, blk in col_agg_blocks for p in blk]
                agg_sql = (  # nosec B608
                    f"SELECT "
                    f"COUNT(*) FILTER (WHERE {any_row_drift}) AS _any_drift, "
                    f"COUNT(*) FILTER (WHERE {any_exact_diff}) AS _any_exact, "
                    + ", ".join(flat_parts)
                    + f' FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}'
                )
                agg_res = con.execute(agg_sql).fetchone()
                if agg_res is None:
                    raise ParqDiffConfigError("Failed to compute cell-level diff statistics")
                drifted_rows = int(agg_res[0] or 0)
                exact_diff_rows = int(agg_res[1] or 0)
                for c_idx, (col, _) in enumerate(col_agg_blocks):
                    off = 2 + c_idx * 5
                    per_col_stats[col] = (
                        int(agg_res[off] or 0),
                        int(agg_res[off + 1] or 0),
                        _clean_float(agg_res[off + 2]),
                        _clean_float(agg_res[off + 3]),
                        int(agg_res[off + 4] or 0),
                    )
            else:
                for start in range(0, len(col_agg_blocks), agg_chunk_sz):
                    sub_blks = col_agg_blocks[start : start + agg_chunk_sz]
                    flat_parts = [p for _, blk in sub_blks for p in blk]
                    chunk_sql = (
                        f"SELECT {', '.join(flat_parts)} "  # nosec B608
                        f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}'
                    )
                    cres = con.execute(chunk_sql).fetchone()
                    if cres is None:
                        raise ParqDiffConfigError("Failed to compute chunked cell-level diff statistics")
                    for c_idx, (col, _) in enumerate(sub_blks):
                        off = c_idx * 5
                        per_col_stats[col] = (
                            int(cres[off] or 0),
                            int(cres[off + 1] or 0),
                            _clean_float(cres[off + 2]),
                            _clean_float(cres[off + 3]),
                            int(cres[off + 4] or 0),
                        )
                # Compute overall drifted_rows / exact_diff_rows using ONLY columns with non-zero diffs!
                drifted_exprs = [
                    col_mismatch_exprs[c] for c in comparable_value_cols if per_col_stats[c][0] > 0
                ]
                exact_nz_exprs = [
                    _build_exact_diff_sql(
                        f"b.{quote_ident(c)}",
                        f"c.{quote_ident(c)}",
                        base_map[c],
                        cand_map[c],
                        classify_duck_type(base_map[c]),
                        classify_duck_type(cand_map[c]),
                    )
                    for c in comparable_value_cols
                    if per_col_stats[c][1] > 0
                ]
                if drifted_exprs or exact_nz_exprs:
                    d_pred = " OR ".join(drifted_exprs) if drifted_exprs else "FALSE"
                    e_pred = " OR ".join(exact_nz_exprs) if exact_nz_exprs else "FALSE"
                    any_row_drift = d_pred
                    row_cnt_sql = (
                        f"SELECT COUNT(*) FILTER (WHERE {d_pred}), "  # nosec B608
                        f"COUNT(*) FILTER (WHERE {e_pred}) "
                        f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}'
                    )
                    rc_res = con.execute(row_cnt_sql).fetchone() or (0, 0)
                    drifted_rows = int(rc_res[0] or 0)
                    exact_diff_rows = int(rc_res[1] or 0)
                else:
                    drifted_rows = 0
                    exact_diff_rows = 0

            drifted_rows_pct = _pct(drifted_rows, matched_1to1)

            # Compute exact 7-tick tolerance buckets ONLY for numeric/vector columns with exact diffs!
            tick_cols: list[str] = []
            for col in comparable_value_cols:
                ex_cnt = per_col_stats[col][1]
                f1 = classify_duck_type(base_map[col])
                f2 = classify_duck_type(cand_map[col])
                is_tol_elig = (
                    (is_numeric_family(f1) and is_numeric_family(f2) and not (f1 == "integer" and f2 == "integer"))
                    or (f1 == "vector" and f2 == "vector")
                )
                if is_tol_elig and ex_cnt > 0:
                    tick_cols.append(col)

            tick_results: dict[str, dict[str, float]] = {}
            if tick_cols:
                for start in range(0, len(tick_cols), 15):
                    sub_t = tick_cols[start : start + 15]
                    t_exprs: list[str] = []
                    for col in sub_t:
                        qc = quote_ident(col)
                        bt, ct = base_map[col], cand_map[col]
                        f1, f2 = classify_duck_type(bt), classify_duck_type(ct)
                        for _, tval in _TOL_TICKS:
                            eff_rtol = 0.0 if tval == 0.0 else pol.rtol
                            texpr = mismatch_sql(col, tval, eff_rtol)
                            t_exprs.append(f"COUNT(*) FILTER (WHERE {texpr})")
                    t_sql = (
                        f"SELECT {', '.join(t_exprs)} "  # nosec B608
                        f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}'
                    )
                    tres = con.execute(t_sql).fetchone() or ()
                    tpos = 0
                    for col in sub_t:
                        tp: dict[str, float] = {}
                        for tlabel, _ in _TOL_TICKS:
                            tp[tlabel] = _pct(int(tres[tpos] or 0), matched_1to1)
                            tpos += 1
                        tick_results[col] = tp

            for col in comparable_value_cols:
                mcnt, ex_cnt, max_abs, max_rel, nf_cnt = per_col_stats[col]
                f1 = classify_duck_type(base_map[col])
                f2 = classify_duck_type(cand_map[col])
                is_tol_elig = (
                    (is_numeric_family(f1) and is_numeric_family(f2) and not (f1 == "integer" and f2 == "integer"))
                    or (f1 == "vector" and f2 == "vector")
                )
                tol_pcts: dict[str, float] | None = None
                if is_tol_elig:
                    tol_pcts = tick_results.get(col) or {lbl: 0.0 for lbl, _ in _TOL_TICKS}

                entry = col_entries[col]
                entry["mismatched_rows"] = mcnt
                entry["mismatched_pct"] = _pct(mcnt, matched_1to1)
                entry["exact_mismatched_rows"] = ex_cnt
                entry["exact_mismatched_pct"] = _pct(ex_cnt, matched_1to1)
                entry["non_finite_mismatched_rows"] = nf_cnt
                entry["max_abs_delta"] = max_abs
                entry["max_rel_delta"] = max_rel
                entry["tol_mismatch_pcts"] = tol_pcts
                if mcnt > 0 or entry.get("unit_flip") is not None:
                    entry["status"] = "DRIFTED"
                elif entry.get("type_change_kind") is not None:
                    entry["status"] = "TYPE_CHANGED"
                elif ex_cnt > 0:
                    entry["status"] = "WITHIN_TOLERANCE"
                else:
                    entry["status"] = "IDENTICAL"

                if mcnt > 0 and pol.sample_limit > 0 and len(sample_mismatches) < pol.sample_limit:
                    per_col_cap = int(max(2, min(5, pol.sample_limit - len(sample_mismatches))))
                    qc = quote_ident(col)
                    is_vec = classify_duck_type(base_map[col]) == "vector"
                    sel_b = f"b.{qc}" if is_vec else f"CAST(b.{qc} AS VARCHAR)"
                    sel_c = f"c.{qc}" if is_vec else f"CAST(c.{qc} AS VARCHAR)"
                    samp_sql = (
                        f"SELECT {b_key_expr}, {sel_b}, {sel_c} "  # nosec B608
                        f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on} '
                        f"WHERE {col_mismatch_exprs[col]} "
                        f"ORDER BY 1 ASC LIMIT {per_col_cap}"
                    )
                    for sr in con.execute(samp_sql).fetchall():
                        sample_mismatches.append(
                            {
                                "key": _format_cell_val(
                                    sr[0], redact=pol.redact_samples, redact_key=redact_key
                                ),
                                "column": col,
                                "baseline": _format_cell_val(
                                    sr[1],
                                    redact=pol.redact_samples,
                                    redact_key=redact_key,
                                    is_vector=is_vec,
                                ),
                                "candidate": _format_cell_val(
                                    sr[2],
                                    redact=pol.redact_samples,
                                    redact_key=redact_key,
                                    is_vector=is_vec,
                                ),
                            }
                        )

        else:
            # Never falsely claim IDENTICAL when 100% of shared keys are ambiguous duplicates!
            skipped_due_to_dups = shared_keys > 0 and matched_1to1 == 0
            for col in comparable_value_cols:
                entry = col_entries[col]
                entry["mismatched_rows"] = None if skipped_due_to_dups else 0
                entry["mismatched_pct"] = None if skipped_due_to_dups else 0.0
                entry["exact_mismatched_rows"] = None if skipped_due_to_dups else 0
                entry["exact_mismatched_pct"] = None if skipped_due_to_dups else 0.0
                entry["non_finite_mismatched_rows"] = 0
                entry["max_abs_delta"] = None
                entry["max_rel_delta"] = None
                entry["tol_mismatch_pcts"] = None
                if skipped_due_to_dups:
                    entry["status"] = "SKIPPED"
                elif entry.get("type_change_kind"):
                    entry["status"] = "TYPE_CHANGED"
                else:
                    entry["status"] = "IDENTICAL"

        if ambiguous_dup_keys or b_null_k or c_null_k:
            ex = _compare_rows_without_unique_key(
                con,
                keys=pol.keys,
                value_cols=comparable_value_cols,
                base_map=base_map,
                cand_map=cand_map,
                join_on=join_on,
                mismatch_exprs={c: mismatch_sql(c) for c in comparable_value_cols},
                sample_limit=max(0, pol.sample_limit - len(sample_mismatches)),
                aux=aux,
            )
            key_summary["excluded_rows_baseline"] = ex.base_rows
            key_summary["excluded_rows_candidate"] = ex.cand_rows
            key_summary["excluded_rows_differing"] = ex.differing
            key_summary["excluded_rows_differing_pct"] = _pct(
                ex.differing, max(ex.base_rows, ex.cand_rows)
            )
            for col in comparable_value_cols:
                entry = col_entries[col]
                entry["excluded_mismatched_rows"] = ex.mismatches[col]
                entry["excluded_within_tolerance_rows"] = ex.within_tolerance[col]
                if ex.mismatches[col] > 0:
                    entry["status"] = "DRIFTED"
                elif entry["status"] in ("IDENTICAL", "SKIPPED"):
                    if entry.get("type_change_kind"):
                        entry["status"] = "TYPE_CHANGED"
                    else:
                        entry["status"] = (
                            "WITHIN_TOLERANCE" if ex.within_tolerance[col] > 0 else "IDENTICAL"
                        )
            for sample in ex.samples:
                key_v, base_v, cand_v = (
                    _format_cell_val(v, redact=pol.redact_samples, redact_key=redact_key)
                    for v in (sample[0], sample[2], sample[3])
                )
                sample_mismatches.append(
                    {"key": key_v, "column": sample[1], "baseline": base_v, "candidate": cand_v}
                )

        # Which rows drifted, went missing, or appeared: (rows to scan, alias, targets)
        slice_jobs.append(
            (
                f'FROM "_pq_b_1to1" b INNER JOIN "_pq_c_1to1" c ON {join_on}',
                "b",
                _value_drift_targets(
                    col_mismatch_exprs, col_entries, any_row_drift, drifted_rows, matched_1to1
                ),
            )
        )
        if removed_keys > 0:
            slice_jobs.append(
                (
                    f'FROM "_pq_base" b LEFT JOIN "_pq_c_kcnt" c ON {join_on} WHERE ({k_nonnull_b})',
                    "b",
                    [SliceTarget("removed_rows", "removed rows", _flag(f"c.{aux}kcnt IS NULL"))],
                )
            )
        if added_keys > 0:
            slice_jobs.append(
                (
                    f'FROM "_pq_cand" c LEFT JOIN "_pq_b_kcnt" b ON {join_on} WHERE ({k_nonnull_c})',
                    "c",
                    [SliceTarget("added_rows", "added rows", _flag(f"b.{aux}kcnt IS NULL"))],
                )
            )
    else:
        # Keyless multiset comparison across all comparable common columns (fail-closed!)
        only_in_base = only_in_cand = exact_diff_rows = 0
        within: dict[str, int] = {}
        if comparable_value_cols:
            b_proj, c_proj = (
                ", ".join(f"{e} AS {quote_ident(c)}" for e, c in zip(exprs, comparable_value_cols))
                for exprs in _comparable_projections(comparable_value_cols, base_map, cand_map)
            )
            exact_diff_rows, only_in_base, only_in_cand, within = _diff_rows_keyless(
                con,
                cols=comparable_value_cols,
                base_map=base_map,
                cand_map=cand_map,
                b_proj=b_proj,
                c_proj=c_proj,
                mismatch_exprs={c: mismatch_sql(c) for c in comparable_value_cols},
                use_tolerance=pol.atol > 0 or pol.rtol > 0,
                aux=aux,
            )
        drifted_rows = max(only_in_base, only_in_cand)
        denom = max(base_rows, cand_rows, 1)
        drifted_rows_pct = (
            _pct(drifted_rows, denom)
        )

        multiset_equal = (only_in_base == 0 and only_in_cand == 0 and base_rows == cand_rows)
        use_approx_p50 = max(base_rows, cand_rows) > 200_000
        num_stats = ("min", "max", "mean") if use_approx_p50 else ("min", "p50", "max", "mean")
        for col in comparable_value_cols:
            entry = col_entries[col]
            b_p = entry["baseline_profile"]
            c_p = entry["candidate_profile"]
            f1 = b_p["family"]
            use_exact_int = f1 == "integer" and c_p["family"] == "integer"
            eff_atol = 0.0 if use_exact_int else pol.atol
            eff_rtol = 0.0 if use_exact_int else pol.rtol
            prof_drift = (
                False
                if multiset_equal
                else (
                    abs(entry.get("null_delta_pp") or 0.0) > 0.0
                    or entry.get("unit_flip") is not None
                    or b_p.get("distinct_count") != c_p.get("distinct_count")
                    or b_p.get("nan_count") != c_p.get("nan_count")
                    or b_p.get("inf_count") != c_p.get("inf_count")
                    or b_p.get("nan_inf_rows") != c_p.get("nan_inf_rows")
                    or b_p.get("min_dim") != c_p.get("min_dim")
                    or b_p.get("max_dim") != c_p.get("max_dim")
                    or bool(entry.get("added_categories") or entry.get("removed_categories"))
                    or b_p.get("top_values") != c_p.get("top_values")
                    or b_p.get("min_ts") != c_p.get("min_ts")
                    or b_p.get("max_ts") != c_p.get("max_ts")
                    or (
                        is_numeric_family(f1)
                        and any(
                            not _within_tol(b_p.get(stat), c_p.get(stat), eff_atol, eff_rtol)
                            for stat in num_stats
                        )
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
            entry["tol_mismatch_pcts"] = None
            if prof_drift:
                entry["status"] = "DRIFTED"
            elif entry.get("type_change_kind"):
                entry["status"] = "TYPE_CHANGED"
            else:
                # Without a key only whole rows are compared. If some differ, equal statistics do
                # not show that this column is unchanged (its values may have moved between rows).
                entry["status"] = "IDENTICAL" if multiset_equal else "SAME_STATS"
                if multiset_equal and within.get(col, 0) > 0:
                    entry["status"] = "WITHIN_TOLERANCE"
                    entry["exact_mismatched_rows"] = within[col]
                    entry["exact_mismatched_pct"] = _pct(within[col], base_rows)

        key_summary = {
            "keys": [],
            "suggested_keys": suggested_keys,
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
        # Unmatched rows are drifted, all rows are the population. Net counts per value must not be
        # used here: ordinary turnover would look like dropped rows.
        for count, side_rows, kind, label, proj, view, only in (
            (only_in_base, base_rows, "removed_rows", "baseline-only rows", "b", "_pq_base", "_pq_only_b"),
            (only_in_cand, cand_rows, "added_rows", "candidate-only rows", "c", "_pq_cand", "_pq_only_c"),
        ):
            if not MIN_SLICE_ROWS <= count < MAX_POPULATION_SHARE * side_rows:
                continue
            names = ", ".join(quote_ident(c) for c in comparable_value_cols)
            slice_jobs.append(
                (
                    f"FROM (SELECT {b_proj if proj == 'b' else c_proj}, 1 AS {aux}n, 0 AS {aux}d "  # nosec B608
                    f'FROM "{view}" UNION ALL SELECT {names}, 0, {aux}d FROM "{only}") r',
                    "r",
                    [SliceTarget(kind, label, f"r.{aux}d")],
                )
            )

    slice_jobs = [job for job in slice_jobs if job[2]]
    if slice_jobs:
        slice_dims, slices_skipped = select_dimensions(
            common_cols if pol.keys else comparable_value_cols,
            col_entries,
            key_set,
            max(base_rows, cand_rows),
        )
        tests = max(1, sum(d.buckets for d in slice_dims) * sum(len(j[2]) for j in slice_jobs))
        found: list[dict[str, Any]] = []
        for from_sql, alias, targets in slice_jobs:
            got, too_big = find_slices(
                con,
                from_sql=from_sql,
                alias=alias,
                rows_sql="1" if pol.keys else f"r.{aux}n",
                dims=slice_dims,
                targets=targets,
                tests=tests,
                redacted=pol.redact_samples,
                fmt=lambda v: _format_cell_val(v, redact=pol.redact_samples, redact_key=redact_key),
                clean=_clean_float,
            )
            found += got
            slices_out_of_memory += [c for c in too_big if c not in slices_out_of_memory]
        root_cause_slices = top_slices(found)
        slice_search = {
            "searched": sorted({d.column for d in slice_dims}),
            "skipped": slices_skipped,
            "out_of_memory": slices_out_of_memory,
        }

    ordered_cols = [col_entries[c] for c in all_col_names]
    cols_identical = sum(1 for c in ordered_cols if c["status"] in ("IDENTICAL", "KEY"))
    warnings_first = [{"code": "PANDAS_INDEX_NOT_COMPARED", "message": n} for n in index_notes]
    cols_drifted = sum(1 for c in ordered_cols if c["status"] == "DRIFTED")
    cols_within = sum(1 for c in ordered_cols if c["status"] == "WITHIN_TOLERANCE")
    cols_same_stats = sum(1 for c in ordered_cols if c["status"] == "SAME_STATS")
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
        cols_drifted=cols_drifted,
        unknown_ignored=unknown_ignored,
        geoparquet_diff=geoparquet_diff,
    )

    warnings = [*warnings_first, *warnings]

    is_bit_exact = (
        base_rows == cand_rows
        and not columns_added
        and not columns_removed
        and not columns_type_changed
        and not columns_ignored
        and not index_notes
        and not pol.columns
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

    gate_passed = len(violations) == 0
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if pol.redact_samples:
        for entry in ordered_cols:
            _drop_raw_values(entry.get("baseline_profile"))
            _drop_raw_values(entry.get("candidate_profile"))
            # The largest change can be a value itself, when the other side is zero.
            entry["max_abs_delta"] = entry["max_rel_delta"] = None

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
            "content_sha256": base_sha,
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
            "content_sha256": cand_sha,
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
            "columns_within_tolerance": cols_within,
            "columns_same_stats": cols_same_stats,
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
        "slice_search": slice_search,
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


def _flag(condition: str) -> str:
    return f"CAST(COALESCE({condition}, FALSE) AS INTEGER)"


def _value_drift_targets(
    col_mismatch_exprs: dict[str, str],
    col_entries: dict[str, dict[str, Any]],
    any_row_drift: str,
    drifted_rows: int,
    matched_rows: int,
) -> list[SliceTarget]:
    """The columns whose drift is worth explaining, most drifted first."""
    limit = MAX_POPULATION_SHARE * matched_rows
    drifted = sorted(
        (
            (int(col_entries[col].get("mismatched_rows") or 0), col)
            for col in col_mismatch_exprs
        ),
        key=lambda item: (-item[0], item[1]),
    )
    picked = [
        SliceTarget("value_drift", col, _flag(col_mismatch_exprs[col]))
        for cnt, col in drifted
        if MIN_SLICE_ROWS <= cnt < limit
    ][:6]
    if not picked and MIN_SLICE_ROWS <= drifted_rows < limit:
        picked = [SliceTarget("value_drift", None, _flag(any_row_drift))]
    return picked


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
    cols_drifted: int,
    unknown_ignored: list[str],
    geoparquet_diff: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if unknown_ignored:
        warnings.append(
            {
                "code": "IGNORED_COLUMN_NOT_FOUND",
                "message": (
                    f"--ignore-column specified column(s) absent from both datasets: "
                    f"{', '.join(unknown_ignored[:8])}"
                ),
            }
        )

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
        incompat_kinds = frozenset({"incompatible_type_changed", "timezone_changed"})
        incompat = [t for t in columns_type_changed if t["kind"] in incompat_kinds]
        compat = [t for t in columns_type_changed if t["kind"] not in incompat_kinds]

        # Incompatible type changes skip value comparison -> ALWAYS fail closed even under --allow-type-change!
        if incompat:
            desc_in = ", ".join(
                f"{t['column']} ({t['baseline_type']} -> {t['candidate_type']})"
                for t in incompat[:6]
            )
            violations.append(
                {
                    "code": "SCHEMA_INCOMPATIBLE_TYPE_CHANGED",
                    "message": (
                        f"{len(incompat)} incompatible column type change(s) (values cannot be compared, so "
                        f"--allow-type-change does not apply; use --ignore-column to accept): {desc_in}"
                    ),
                }
            )
        if compat:
            desc_ok = ", ".join(
                f"{t['column']} ({t['baseline_type']} -> {t['candidate_type']})"
                for t in compat[:6]
            )
            msg = f"{len(compat)} compatible column type change(s): {desc_ok}"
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
    ambig_k = int(key_summary.get("ambiguous_duplicate_keys") or 0)
    if pol.keys and (dup_base > 0 or null_k_base > 0 or dup_cand > 0 or null_k_cand > 0):
        fan_b = key_summary.get("baseline_fanout_ratio")
        fan_c = key_summary.get("candidate_fanout_ratio")
        ex_rows = max(key_summary["excluded_rows_baseline"], key_summary["excluded_rows_candidate"])
        ex_diff = key_summary["excluded_rows_differing"]
        excl_note = (
            f"; {ambig_k:,} ambiguous duplicate key(s) excluded from 1:1 cell diff"
            if ambig_k > 0
            else ""
        )
        if ex_rows:
            excl_note += (
                f"; {ex_rows:,} row(s) with a duplicate or NULL key compared as whole rows, "
                f"{ex_diff:,} differ"
            )
        msg = (
            f"Primary key integrity breached (baseline: {dup_base} dup / {null_k_base} NULL, fan-out {fan_b}x; "
            f"candidate: {dup_cand} dup / {null_k_cand} NULL, fan-out {fan_c}x{excl_note})"
        )
        if pol.deny_duplicate_keys:
            violations.append({"code": "DUPLICATE_OR_NULL_KEYS", "message": msg})
        else:
            warnings.append({"code": "DUPLICATE_OR_NULL_KEYS", "message": msg})
            if (
                pol.max_mismatched_pct is not None
                and key_summary["excluded_rows_differing_pct"] > pol.max_mismatched_pct
            ):
                changed = [
                    c["name"] for c in ordered_cols if (c.get("excluded_mismatched_rows") or 0) > 0
                ]
                where = f" in {', '.join(changed[:6])}" if changed else " (extra or missing copies)"
                violations.append(
                    {
                        "code": "DUPLICATE_KEY_ROWS_DIFFER",
                        "message": (
                            f"{ex_diff:,} of {ex_rows:,} row(s) with a duplicate or NULL key "
                            f"differ{where}"
                        ),
                    }
                )

    if pol.max_row_delta_pct is not None and row_delta_pct > pol.max_row_delta_pct:
        violations.append(
            {
                "code": "ROW_COUNT_DELTA_EXCEEDED",
                "message": (
                    f"Row count changed by {format_pct(row_delta_pct)} ({base_rows:,} -> {cand_rows:,}), "
                    f"exceeding max_row_delta_pct={pol.max_row_delta_pct}%"
                ),
            }
        )

    # KEY_CHURN_EXCEEDED only applies in keyed mode (keyless multiset diffs use VALUE_DRIFT_EXCEEDED)
    if pol.keys and pol.max_key_churn_pct is not None:
        churn = float(key_summary.get("key_churn_pct") or 0.0)
        if churn > pol.max_key_churn_pct and (
            key_summary["added_keys"] > 0 or key_summary["removed_keys"] > 0
        ):
            violations.append(
                {
                    "code": "KEY_CHURN_EXCEEDED",
                    "message": (
                        f"Key churn {format_pct(churn)} (+{key_summary['added_keys']:,} / "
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
                f"{c['name']} (+{format_pct(c['null_delta_pp'], ' pp')})" for c in null_spikes[:6]
            )
            violations.append(
                {
                    "code": "NULL_RATE_SPIKE",
                    "message": (
                        f"{len(null_spikes)} column(s) exceeded max_null_delta_pct="
                        f"{pol.max_null_delta_pct} pp: {parts}"
                        + (
                            " (if new rows may change this, set --max-null-delta-pct)"
                            if cand_rows != base_rows and pol.max_null_delta_pct == 0
                            else ""
                        )
                    ),
                }
            )

    if pol.max_zero_delta_pct is not None:
        zero_spikes = [
            c
            for c in ordered_cols
            if c.get("zero_delta_pp") is not None and c["zero_delta_pp"] > pol.max_zero_delta_pct
        ]
        if zero_spikes:
            parts = ", ".join(
                f"{c['name']} (+{c['zero_delta_pp']:.2f} pp)" for c in zero_spikes[:6]
            )
            violations.append(
                {
                    "code": "ZERO_RATE_SPIKE",
                    "message": (
                        f"{len(zero_spikes)} column(s) exceeded max_zero_delta_pct="
                        f"{pol.max_zero_delta_pct} pp: {parts}"
                    ),
                }
            )

    nan_inf_cols = [c for c in ordered_cols if int(c.get("nan_inf_delta") or 0) > 0]
    if nan_inf_cols:
        parts = ", ".join(f"{c['name']} (+{c['nan_inf_delta']:,})" for c in nan_inf_cols[:6])
        msg = f"Non-finite NaN/Inf values increased in candidate: {parts}"
        if pol.deny_nan_inf:
            violations.append({"code": "NAN_INF_INJECTED", "message": msg})
        else:
            warnings.append({"code": "NAN_INF_INJECTED", "message": msg})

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
                    f"{drifted_rows:,} row(s) ({format_pct(drifted_rows_pct)}) drifted beyond "
                    f"atol={pol.atol}, rtol={pol.rtol} (exact for integers) across "
                    f"{', '.join(drifted_cnames[:6]) or 'dataset'}"
                )
            else:
                where = (
                    f"across {', '.join(drifted_cnames[:6])}"
                    if drifted_cnames
                    else "although no column's statistics changed, so values may have moved between "
                    "rows; pass --key to see which column"
                )
                vmsg = (
                    f"{drifted_rows:,} row(s) ({format_pct(drifted_rows_pct)}) differed in keyless "
                    f"multiset comparison {where}"
                )
            violations.append({"code": "VALUE_DRIFT_EXCEEDED", "message": vmsg})

    if not pol.keys and (pol.atol > 0 or pol.rtol > 0) and drifted_rows > 0 and cols_drifted == 0:
        warnings.append(
            {
                "code": "KEYLESS_EXACT_MULTISET",
                "message": (
                    "Rows differ although every column's statistics agree within tolerance; "
                    "pass --key for a cell-level comparison."
                ),
            }
        )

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
    baseline: str | Path | Any,
    candidate: str | Path | Any,
    *,
    keys: str | list[str] | tuple[str, ...] = (),
    columns: str | list[str] | tuple[str, ...] = (),
    ignore_columns: str | list[str] | tuple[str, ...] = (),
    atol: float = 1e-9,
    rtol: float = 1e-6,
    hive_partitioning: str = "auto",
    max_row_delta_pct: float | None = None,
    max_null_delta_pct: float | None = 0.0,
    max_zero_delta_pct: float | None = None,
    max_mismatched_pct: float | None = 0.0,
    max_key_churn_pct: float | None = 0.0,
    deny_schema_remove: bool = True,
    deny_schema_add: bool = False,
    deny_type_change: bool = True,
    deny_duplicate_keys: bool = True,
    deny_unit_flip: bool = True,
    deny_nan_inf: bool = True,
    sample_limit: int = 15,
    redact_samples: bool = False,
    memory_limit: str | None = None,
    threads: int | None = None,
    policy: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Compare two datasets (files or DataFrames) and raise DiffViolationError if any gate fails."""
    __tracebackhide__ = True  # pytest: show the message, not this function's source
    eff_policy = policy or PolicyConfig(
        keys=as_names(keys),
        columns=as_names(columns),
        ignore_columns=as_names(ignore_columns),
        atol=atol,
        rtol=rtol,
        hive_partitioning=hive_partitioning,
        fail_on_drift=True,
        max_row_delta_pct=max_row_delta_pct,
        max_null_delta_pct=max_null_delta_pct,
        max_zero_delta_pct=max_zero_delta_pct,
        max_mismatched_pct=max_mismatched_pct,
        max_key_churn_pct=max_key_churn_pct,
        deny_schema_remove=deny_schema_remove,
        deny_schema_add=deny_schema_add,
        deny_type_change=deny_type_change,
        deny_duplicate_keys=deny_duplicate_keys,
        deny_unit_flip=deny_unit_flip,
        deny_nan_inf=deny_nan_inf,
        sample_limit=sample_limit,
        redact_samples=redact_samples,
        memory_limit=memory_limit,
        threads=threads,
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
                f"  Root-cause slice: {top['column']} {slice_operator(top)} {top['value']!r} "
                f"holds {top['share_of_all_drift_pct']}% of {tgt} ({top['lift']}x lift)"
            )
        if rep.get("sample_mismatches"):
            lines.append("  Sample mismatches:")
            for sm in rep["sample_mismatches"][:3]:
                lines.append(
                    f"    key={sm['key']!r} col={sm['column']}: "
                    f"{sm['baseline']!r} -> {sm['candidate']!r}"
                )
        raise DiffViolationError("\n".join(lines), rep)
    return rep
