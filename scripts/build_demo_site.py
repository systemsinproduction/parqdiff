"""Generate (or verify) the zero-egress live GitHub Pages demo (`docs/index.html`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from parqdiff.demo import generate_demo_files  # noqa: E402
from parqdiff.engine import compare  # noqa: E402
from parqdiff.policy import PolicyConfig  # noqa: E402
from parqdiff.receipt import verify_receipt_dict  # noqa: E402
from parqdiff.reports import atomic_write_text, render_html  # noqa: E402


def build_deterministic_demo_html() -> str:
    with tempfile.TemporaryDirectory() as td:
        base_p, cand_p = generate_demo_files(td)
        pol = PolicyConfig(
            keys=("user_id",),
            atol=1e-6,
            rtol=1e-5,
            fail_on_drift=True,
            max_null_delta_pct=1.0,
            max_mismatched_pct=0.0,
            max_key_churn_pct=0.0,
        )
        rep = compare(base_p, cand_p, policy=pol)
        rep["elapsed_ms"] = 18.4
        rep["baseline"]["raw_spec"] = "prod_features.parquet"
        rep["candidate"]["raw_spec"] = "candidate_features.parquet"
        return render_html(rep)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify docs/index.html is non-empty and zero-egress")
    ns = ap.parse_args()

    docs_index = ROOT / "docs" / "index.html"
    rendered = build_deterministic_demo_html()

    if ns.check:
        if not docs_index.is_file():
            sys.stderr.write("ERROR: docs/index.html is missing\n")
            return 1
        existing = docs_index.read_text(encoding="utf-8")
        for forbidden in ("https://fonts.", "http://", "cdn.", "unpkg.com", "jsdelivr"):
            if forbidden in existing:
                sys.stderr.write(f"ERROR: forbidden reference {forbidden!r} found in docs/index.html\n")
                return 1
        tz_leak = re.search(r"\d{2}:\d{2}:\d{2}(?:\.\d+)?[+-](?!00(?::00)?\b)\d{2}:\d{2}", existing)
        if tz_leak:
            sys.stderr.write(f"ERROR: non-UTC timestamp offset leaked in docs/index.html: {tz_leak.group(0)!r}\n")
            return 1
        m = re.search(r'<script id="parqdiff-data" type="application/json">(.*?)</script>', existing, re.S)
        if not m:
            sys.stderr.write("ERROR: docs/index.html missing parqdiff-data script block\n")
            return 1
        payload = json.loads(m.group(1))
        ok, msg = verify_receipt_dict(payload.get("receipt"))
        if not ok:
            sys.stderr.write(f"ERROR: embedded demo receipt invalid: {msg}\n")
            return 1
        print(f"docs/index.html verified ({len(existing):,} bytes, zero egress, UTC-normalized, {msg})")
        return 0

    atomic_write_text(docs_index, rendered)
    print(f"Wrote {docs_index} ({len(rendered):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
