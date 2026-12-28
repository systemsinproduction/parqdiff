"""Deterministic SHA-256 Verification Receipt generation and validation for parqdiff."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
import re
from typing import Any

from .policy import ParqDiffConfigError, PolicyConfig

RECEIPT_SCHEMA = "parqdiff-receipt-v1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_VERDICTS = frozenset({"IDENTICAL", "WITHIN_TOLERANCE", "DRIFT_DETECTED"})
_ROOT_KEYS = frozenset(
    {
        "schema",
        "tool_version",
        "baseline",
        "candidate",
        "policy",
        "verdict",
        "gate_passed",
        "violation_codes",
        "summary",
        "receipt_sha256",
    }
)
_DATASET_KEYS = frozenset(
    {
        "display_name",
        "format",
        "file_count",
        "total_bytes",
        "content_sha256",
        "row_count",
        "column_count",
    }
)
_SUMMARY_KEYS = frozenset(
    {
        "mode",
        "columns_identical",
        "columns_drifted",
        "columns_added",
        "columns_removed",
        "columns_type_changed",
        "columns_ignored",
        "drifted_rows",
        "drifted_rows_pct",
        "added_keys",
        "removed_keys",
        "duplicate_key_rows_candidate",
    }
)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a receipt payload canonically (sorted keys, compact separators, finite floats)."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def build_receipt(report: dict[str, Any]) -> dict[str, Any]:
    """Build a deterministic SHA-256 verification receipt from a completed DiffReport dict."""
    base = report["baseline"]
    cand = report["candidate"]
    summary = report["summary"]
    payload: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "tool_version": report["tool_version"],
        "baseline": {
            "display_name": base["display_name"],
            "format": base["format"],
            "file_count": base["file_count"],
            "total_bytes": base["total_bytes"],
            "content_sha256": base["content_sha256"],
            "row_count": base["row_count"],
            "column_count": base["column_count"],
        },
        "candidate": {
            "display_name": cand["display_name"],
            "format": cand["format"],
            "file_count": cand["file_count"],
            "total_bytes": cand["total_bytes"],
            "content_sha256": cand["content_sha256"],
            "row_count": cand["row_count"],
            "column_count": cand["column_count"],
        },
        "policy": report["policy"],
        "verdict": report["verdict"],
        "gate_passed": report["gate_passed"],
        "violation_codes": [v["code"] for v in report.get("violations", [])],
        "summary": {
            "mode": summary["mode"],
            "columns_identical": summary["columns_identical"],
            "columns_drifted": summary["columns_drifted"],
            "columns_added": summary["columns_added"],
            "columns_removed": summary["columns_removed"],
            "columns_type_changed": summary["columns_type_changed"],
            "columns_ignored": summary["columns_ignored"],
            "drifted_rows": summary["drifted_rows"],
            "drifted_rows_pct": summary["drifted_rows_pct"],
            "added_keys": summary["added_keys"],
            "removed_keys": summary["removed_keys"],
            "duplicate_key_rows_candidate": summary["duplicate_key_rows_candidate"],
        },
    }
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return {**payload, "receipt_sha256": digest}


def _is_nonneg_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def verify_receipt_dict(
    data: Any,
    *,
    expected_baseline_sha256: str | None = None,
    expected_candidate_sha256: str | None = None,
    require_gate_passed: bool = False,
) -> tuple[bool, str]:
    """Verify a parsed receipt dictionary fail-closed."""
    if not isinstance(data, dict):
        return False, "Receipt root must be a JSON object"
    if set(data.keys()) != _ROOT_KEYS:
        missing = sorted(_ROOT_KEYS - set(data.keys()))
        extra = sorted(set(data.keys()) - _ROOT_KEYS)
        return False, f"Invalid receipt top-level keys (missing={missing}, extra={extra})"
    if data.get("schema") != RECEIPT_SCHEMA:
        return False, f"Unsupported receipt schema: {data.get('schema')!r}"
    if not isinstance(data.get("tool_version"), str) or not data["tool_version"]:
        return False, "Invalid 'tool_version'"

    claimed = data.get("receipt_sha256")
    if not isinstance(claimed, str) or not _HEX64_RE.match(claimed):
        return False, "Missing or invalid 64-char lowercase hex 'receipt_sha256'"

    if not isinstance(data["gate_passed"], bool):
        return False, "'gate_passed' must be a boolean"
    verdict = data.get("verdict")
    if verdict not in _VALID_VERDICTS:
        return False, f"Invalid receipt verdict: {verdict!r}"

    vcodes = data.get("violation_codes")
    if not isinstance(vcodes, list) or not all(isinstance(c, str) and c for c in vcodes):
        return False, "'violation_codes' must be a list of non-empty strings"

    # Enforce logical consistency between gate_passed, verdict, and violation_codes
    expected_pass = len(vcodes) == 0 and verdict in ("IDENTICAL", "WITHIN_TOLERANCE")
    if data["gate_passed"] != expected_pass:
        return False, "Inconsistent 'gate_passed' relative to 'verdict' and 'violation_codes'"

    for side_name in ("baseline", "candidate"):
        side = data.get(side_name)
        if not isinstance(side, dict) or set(side.keys()) != _DATASET_KEYS:
            return False, f"Invalid '{side_name}' metadata structure"
        if not isinstance(side["display_name"], str) or not isinstance(side["format"], str):
            return False, f"Invalid '{side_name}' name or format"
        c_sha = side["content_sha256"]
        if not isinstance(c_sha, str) or not _HEX64_RE.match(c_sha):
            return False, f"Invalid '{side_name}.content_sha256'"
        for ikey in ("file_count", "total_bytes", "row_count", "column_count"):
            if not _is_nonneg_int(side[ikey]):
                return False, f"Invalid non-negative integer '{side_name}.{ikey}'"

    pol_raw = data.get("policy")
    if not isinstance(pol_raw, dict):
        return False, "'policy' must be a JSON object"
    try:
        pol_kwargs = dict(pol_raw)
        if isinstance(pol_kwargs.get("keys"), list):
            pol_kwargs["keys"] = tuple(pol_kwargs["keys"])
        else:
            return False, "'policy.keys' must be a list"
        if "columns" in pol_kwargs:
            if isinstance(pol_kwargs["columns"], list):
                pol_kwargs["columns"] = tuple(pol_kwargs["columns"])
            else:
                return False, "'policy.columns' must be a list"
        if isinstance(pol_kwargs.get("ignore_columns"), list):
            pol_kwargs["ignore_columns"] = tuple(pol_kwargs["ignore_columns"])
        else:
            return False, "'policy.ignore_columns' must be a list"
        PolicyConfig(**pol_kwargs)
    except (TypeError, ParqDiffConfigError) as exc:
        return False, f"Invalid 'policy' in receipt: {exc}"

    summ = data.get("summary")
    if not isinstance(summ, dict) or set(summ.keys()) != _SUMMARY_KEYS:
        return False, "Invalid 'summary' structure in receipt"
    if summ.get("mode") not in ("keyed", "keyless"):
        return False, "Invalid 'summary.mode'"
    for ikey in (
        "columns_identical",
        "columns_drifted",
        "columns_added",
        "columns_removed",
        "columns_type_changed",
        "columns_ignored",
        "drifted_rows",
        "added_keys",
        "removed_keys",
        "duplicate_key_rows_candidate",
    ):
        if not _is_nonneg_int(summ[ikey]):
            return False, f"Invalid non-negative integer 'summary.{ikey}'"
    dpct = summ["drifted_rows_pct"]
    if isinstance(dpct, bool) or not isinstance(dpct, (int, float)) or dpct < 0:
        return False, "Invalid 'summary.drifted_rows_pct'"

    payload = {k: v for k, v in data.items() if k != "receipt_sha256"}
    try:
        recomputed = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    except (TypeError, ValueError) as exc:
        return False, f"Receipt contains non-canonical values: {exc}"

    if not hmac.compare_digest(claimed, recomputed):
        return False, f"SHA-256 mismatch (claimed {claimed[:12]}…, computed {recomputed[:12]}…)"

    if expected_baseline_sha256 is not None:
        if not _HEX64_RE.match(expected_baseline_sha256):
            return False, "Expected baseline SHA-256 is not valid 64-char hex"
        got_b = data["baseline"]["content_sha256"]
        if not hmac.compare_digest(got_b, expected_baseline_sha256):
            return (
                False,
                f"Baseline file SHA-256 mismatch (receipt {got_b[:12]}… vs file {expected_baseline_sha256[:12]}…)",
            )
    if expected_candidate_sha256 is not None:
        if not _HEX64_RE.match(expected_candidate_sha256):
            return False, "Expected candidate SHA-256 is not valid 64-char hex"
        got_c = data["candidate"]["content_sha256"]
        if not hmac.compare_digest(got_c, expected_candidate_sha256):
            return (
                False,
                f"Candidate file SHA-256 mismatch (receipt {got_c[:12]}… vs file {expected_candidate_sha256[:12]}…)",
            )

    if require_gate_passed and data["gate_passed"] is not True:
        return False, f"Receipt integrity valid, but gate_passed is False (verdict={verdict})"

    return True, f"VERIFIED ({verdict}, sha256={recomputed[:16]}…)"


def verify_receipt_file(
    receipt_path: str | Path,
    *,
    baseline_sha256: str | None = None,
    candidate_sha256: str | None = None,
    require_gate_passed: bool = False,
) -> tuple[bool, str]:
    """Load and verify a receipt JSON file from disk."""
    p = Path(receipt_path)
    if not p.is_file():
        return False, f"Receipt file not found: {p}"
    try:
        raw = p.read_bytes()
    except OSError as exc:
        return False, f"Cannot read receipt file {p}: {exc}"
    if len(raw) > 2 * 1024 * 1024:
        return False, "Receipt file exceeds 2 MiB safety limit"
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return False, f"Invalid JSON in receipt: {exc}"
    return verify_receipt_dict(
        parsed,
        expected_baseline_sha256=baseline_sha256,
        expected_candidate_sha256=candidate_sha256,
        require_gate_passed=require_gate_passed,
    )
