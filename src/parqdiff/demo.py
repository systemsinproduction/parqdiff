"""Deterministic offline synthetic feature-pipeline regression generator for `parqdiff demo`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from .engine import compare
from .policy import PolicyConfig
from .reports import atomic_write_text, render_html


def generate_demo_files(out_dir: str | Path) -> tuple[Path, Path]:
    """Generate deterministic baseline & candidate Parquet datasets exhibiting 5 silent bugs."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    base_path = (d / "prod_features.parquet").resolve()
    cand_path = (d / "candidate_features.parquet").resolve()
    if base_path.exists():
        base_path.unlink()
    if cand_path.exists():
        cand_path.unlink()

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET TimeZone = 'UTC'")
        # 2,400 deterministic user feature rows
        con.execute(
            """
            CREATE TEMP TABLE base_tbl AS
            SELECT
                'usr_' || LPAD(CAST(i AS VARCHAR), 5, '0') AS user_id,
                CASE (i % 5)
                    WHEN 0 THEN 'apac_v2'
                    WHEN 1 THEN 'us_stripe'
                    WHEN 2 THEN 'eu_adyen'
                    WHEN 3 THEN 'in_upi'
                    ELSE 'latam_pix'
                END AS payment_gateway,
                CASE (i % 4)
                    WHEN 0 THEN 'IN'
                    WHEN 1 THEN 'US'
                    WHEN 2 THEN 'DE'
                    ELSE 'SG'
                END AS country_code,
                CASE
                    WHEN (i % 80) = 0 THEN NULL
                    WHEN (i % 3) = 0 THEN 'enterprise'
                    WHEN (i % 3) = 1 THEN 'growth'
                    ELSE 'starter'
                END AS merchant_tier,
                CAST(14 + (i * 7) % 1200 AS INTEGER) AS account_age_days,
                CAST((i * 13) % 95 AS INTEGER) AS txn_count_30d,
                (i % 7) <> 0 AS is_verified,
                CAST(ROUND(0.015 + ((i % 25) * 0.002), 6) AS DOUBLE) AS discount_rate,
                CAST(ROUND(0.080 + ((i % 40) * 0.0075), 6) AS DOUBLE) AS p95_latency_sec,
                CAST(0.500000000 + ((i % 97) * 0.005123456) AS DOUBLE) AS embedding_l2_norm,
                TIMESTAMPTZ '2026-12-01 00:00:00+00' + INTERVAL (i) MINUTE AS event_ts,
                CASE WHEN (i % 10) = 0 THEN 'elevated' ELSE 'normal' END AS legacy_risk_band
            FROM generate_series(1, 2400) AS t(i)
            """
        )
        base_lit = "'" + str(base_path).replace("'", "''") + "'"
        con.execute(f"COPY base_tbl TO {base_lit} (FORMAT PARQUET, COMPRESSION ZSTD)")

        # Candidate introduces 5 realistic silent bugs:
        # 1. LEFT JOIN fan-out duplicating 36 user_id rows (1.015x fan-out)
        # 2. Null-rate spike on merchant_tier (1.25% -> ~34.5% NULL)
        # 3. 1000x unit flip on p95_latency_sec (emitted in ms instead of seconds!)
        # 4. Localized value drift on discount_rate concentrated 96.9% in payment_gateway = 'apac_v2'
        #    (plus benign 1e-11 float jitter on embedding_l2_norm that passes atol=1e-6)
        # 5. Schema drift: legacy_risk_band dropped, event_ts stripped from TIMESTAMPTZ -> TIMESTAMP
        con.execute(
            """
            CREATE TEMP TABLE cand_core AS
            SELECT
                user_id,
                payment_gateway,
                country_code,
                CASE
                    WHEN CAST(SUBSTR(user_id, 5) AS INTEGER) % 3 = 0 THEN NULL
                    ELSE merchant_tier
                END AS merchant_tier,
                account_age_days,
                txn_count_30d,
                is_verified,
                CASE
                    WHEN payment_gateway = 'apac_v2' AND (CAST(SUBSTR(user_id, 5) AS INTEGER) % 15) <> 0
                        THEN CAST(ROUND(discount_rate + 0.0325, 6) AS DOUBLE)
                    WHEN CAST(SUBSTR(user_id, 5) AS INTEGER) IN (101, 202, 303, 404, 507, 608, 709, 811, 912, 1013, 1114, 1216, 1317, 1418)
                        THEN CAST(ROUND(discount_rate + 0.012, 6) AS DOUBLE)
                    ELSE CAST(discount_rate AS DOUBLE)
                END AS discount_rate,
                CAST(ROUND(p95_latency_sec * 1000.0, 3) AS DOUBLE) AS p95_latency_sec,
                CAST(embedding_l2_norm + 1e-11 AS DOUBLE) AS embedding_l2_norm,
                CAST(event_ts AT TIME ZONE 'UTC' AS TIMESTAMP) AS event_ts
            FROM base_tbl
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE cand_tbl AS
            SELECT * FROM cand_core
            UNION ALL
            SELECT * FROM cand_core WHERE CAST(SUBSTR(user_id, 5) AS INTEGER) <= 36
            """
        )
        cand_lit = "'" + str(cand_path).replace("'", "''") + "'"
        con.execute(f"COPY cand_tbl TO {cand_lit} (FORMAT PARQUET, COMPRESSION ZSTD)")
    finally:
        con.close()

    return base_path, cand_path


def run_demo(
    out_dir: str | Path,
    *,
    html_out: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Generate demo Parquet files, execute parqdiff, and write an interactive HTML report."""
    d = Path(out_dir)
    base_p, cand_p = generate_demo_files(d)
    pol = PolicyConfig(
        keys=("user_id",),
        atol=1e-6,
        rtol=1e-5,
        fail_on_drift=True,
        max_null_delta_pct=1.0,
        max_mismatched_pct=0.0,
        max_key_churn_pct=0.0,
    )
    report = compare(base_p, cand_p, policy=pol)
    target_html = Path(html_out) if html_out is not None else (d / "parqdiff-demo.html")
    atomic_write_text(target_html, render_html(report))
    return report, target_html
