"""Fail-closed policy & TOML configuration loader for parqdiff."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import tomllib
from typing import Any


class ParqDiffError(Exception):
    """Base error for parqdiff."""


class ParqDiffConfigError(ParqDiffError):
    """Raised when configuration, CLI arguments, or input paths are invalid."""


class DiffViolationError(ParqDiffError, AssertionError):
    """Raised by assert_no_drift() when a diff breaches configured policy gates."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


_ALLOWED_TOP_SECTIONS = frozenset({"diff", "gates", "output"})
_ALLOWED_DIFF_KEYS = frozenset({"keys", "ignore_columns", "atol", "rtol"})
_ALLOWED_GATE_KEYS = frozenset(
    {
        "fail_on_drift",
        "max_row_delta_pct",
        "max_null_delta_pct",
        "max_mismatched_pct",
        "max_key_churn_pct",
        "deny_schema_remove",
        "deny_schema_add",
        "deny_type_change",
        "deny_duplicate_keys",
        "deny_unit_flip",
    }
)
_ALLOWED_OUTPUT_KEYS = frozenset({"sample_limit", "redact_samples"})


def _expect_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ParqDiffConfigError(f"Expected boolean for '{name}', got {type(val).__name__}")
    return val


def _expect_nonneg_float(val: Any, name: str, *, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ParqDiffConfigError(f"Expected finite number for '{name}', got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ParqDiffConfigError(f"'{name}' must be a finite number >= 0, got {val!r}")
    if max_val is not None and f > max_val:
        raise ParqDiffConfigError(f"'{name}' must be <= {max_val}, got {val!r}")
    return f


def _expect_nonneg_int(val: Any, name: str, *, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ParqDiffConfigError(f"Expected integer for '{name}', got {type(val).__name__}")
    if val < 0:
        raise ParqDiffConfigError(f"'{name}' must be >= 0, got {val}")
    if max_val is not None and val > max_val:
        raise ParqDiffConfigError(f"'{name}' must be <= {max_val}, got {val}")
    return val


def _expect_str_list(val: Any, name: str) -> list[str]:
    if not isinstance(val, list):
        raise ParqDiffConfigError(f"Expected list of strings for '{name}', got {type(val).__name__}")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(val):
        if not isinstance(item, str) or not item.strip():
            raise ParqDiffConfigError(f"'{name}[{idx}]' must be a non-empty string")
        cleaned = item.strip()
        if "\x00" in cleaned:
            raise ParqDiffConfigError(f"'{name}[{idx}]' must not contain NUL bytes")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


@dataclass(frozen=True)
class PolicyConfig:
    """Immutable, validated comparison and gate thresholds."""

    keys: tuple[str, ...] = field(default_factory=tuple)
    ignore_columns: tuple[str, ...] = field(default_factory=tuple)
    atol: float = 1e-9
    rtol: float = 1e-6
    fail_on_drift: bool = False
    max_row_delta_pct: float | None = None
    max_null_delta_pct: float | None = 0.0
    max_mismatched_pct: float | None = 0.0
    max_key_churn_pct: float | None = 0.0
    deny_schema_remove: bool = True
    deny_schema_add: bool = False
    deny_type_change: bool = True
    deny_duplicate_keys: bool = True
    deny_unit_flip: bool = True
    sample_limit: int = 15
    redact_samples: bool = False

    def __post_init__(self) -> None:
        _expect_nonneg_float(self.atol, "atol")
        _expect_nonneg_float(self.rtol, "rtol")
        _expect_bool(self.fail_on_drift, "fail_on_drift")
        if self.max_row_delta_pct is not None:
            _expect_nonneg_float(self.max_row_delta_pct, "max_row_delta_pct", max_val=100000.0)
        if self.max_null_delta_pct is not None:
            _expect_nonneg_float(self.max_null_delta_pct, "max_null_delta_pct", max_val=100.0)
        if self.max_mismatched_pct is not None:
            _expect_nonneg_float(self.max_mismatched_pct, "max_mismatched_pct", max_val=100.0)
        if self.max_key_churn_pct is not None:
            _expect_nonneg_float(self.max_key_churn_pct, "max_key_churn_pct", max_val=100000.0)
        _expect_bool(self.deny_schema_remove, "deny_schema_remove")
        _expect_bool(self.deny_schema_add, "deny_schema_add")
        _expect_bool(self.deny_type_change, "deny_type_change")
        _expect_bool(self.deny_duplicate_keys, "deny_duplicate_keys")
        _expect_bool(self.deny_unit_flip, "deny_unit_flip")
        _expect_nonneg_int(self.sample_limit, "sample_limit", max_val=100)
        _expect_bool(self.redact_samples, "redact_samples")
        overlap = set(self.keys) & set(self.ignore_columns)
        if overlap:
            joined = ", ".join(sorted(overlap))
            raise ParqDiffConfigError(f"Key column(s) cannot also be ignored: {joined}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "keys": list(self.keys),
            "ignore_columns": list(self.ignore_columns),
            "atol": self.atol,
            "rtol": self.rtol,
            "fail_on_drift": self.fail_on_drift,
            "max_row_delta_pct": self.max_row_delta_pct,
            "max_null_delta_pct": self.max_null_delta_pct,
            "max_mismatched_pct": self.max_mismatched_pct,
            "max_key_churn_pct": self.max_key_churn_pct,
            "deny_schema_remove": self.deny_schema_remove,
            "deny_schema_add": self.deny_schema_add,
            "deny_type_change": self.deny_type_change,
            "deny_duplicate_keys": self.deny_duplicate_keys,
            "deny_unit_flip": self.deny_unit_flip,
            "sample_limit": self.sample_limit,
            "redact_samples": self.redact_samples,
        }


def load_policy_toml(path: str | Path) -> PolicyConfig:
    """Parse and strictly validate a .parqdiff.toml file (fails closed on unknown keys)."""
    p = Path(path)
    if not p.is_file():
        raise ParqDiffConfigError(f"Config file does not exist: {p}")
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        raise ParqDiffConfigError(f"Cannot read config file {p}: {exc}") from exc
    if len(raw_bytes) > 512 * 1024:
        raise ParqDiffConfigError(f"Config file {p} exceeds 512 KiB safety limit")
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ParqDiffConfigError(f"Malformed TOML in {p}: {exc}") from exc

    unknown_top = set(data.keys()) - _ALLOWED_TOP_SECTIONS
    if unknown_top:
        raise ParqDiffConfigError(f"Unknown section(s) in {p}: {', '.join(sorted(unknown_top))}")

    diff_sec = data.get("diff", {})
    gates_sec = data.get("gates", {})
    out_sec = data.get("output", {})
    for sec_name, sec_obj, allowed in (
        ("diff", diff_sec, _ALLOWED_DIFF_KEYS),
        ("gates", gates_sec, _ALLOWED_GATE_KEYS),
        ("output", out_sec, _ALLOWED_OUTPUT_KEYS),
    ):
        if not isinstance(sec_obj, dict):
            raise ParqDiffConfigError(f"Section '[{sec_name}]' in {p} must be a table")
        extra = set(sec_obj.keys()) - allowed
        if extra:
            raise ParqDiffConfigError(
                f"Unknown key(s) in '[{sec_name}]' of {p}: {', '.join(sorted(extra))}"
            )

    kwargs: dict[str, Any] = {}
    if "keys" in diff_sec:
        kwargs["keys"] = tuple(_expect_str_list(diff_sec["keys"], "diff.keys"))
    if "ignore_columns" in diff_sec:
        kwargs["ignore_columns"] = tuple(
            _expect_str_list(diff_sec["ignore_columns"], "diff.ignore_columns")
        )
    if "atol" in diff_sec:
        kwargs["atol"] = _expect_nonneg_float(diff_sec["atol"], "diff.atol")
    if "rtol" in diff_sec:
        kwargs["rtol"] = _expect_nonneg_float(diff_sec["rtol"], "diff.rtol")

    for bkey in (
        "fail_on_drift",
        "deny_schema_remove",
        "deny_schema_add",
        "deny_type_change",
        "deny_duplicate_keys",
        "deny_unit_flip",
    ):
        if bkey in gates_sec:
            kwargs[bkey] = _expect_bool(gates_sec[bkey], f"gates.{bkey}")

    for fkey, cap in (
        ("max_row_delta_pct", 100000.0),
        ("max_null_delta_pct", 100.0),
        ("max_mismatched_pct", 100.0),
        ("max_key_churn_pct", 100000.0),
    ):
        if fkey in gates_sec:
            kwargs[fkey] = _expect_nonneg_float(gates_sec[fkey], f"gates.{fkey}", max_val=cap)

    if "sample_limit" in out_sec:
        kwargs["sample_limit"] = _expect_nonneg_int(
            out_sec["sample_limit"], "output.sample_limit", max_val=100
        )
    if "redact_samples" in out_sec:
        kwargs["redact_samples"] = _expect_bool(out_sec["redact_samples"], "output.redact_samples")

    return PolicyConfig(**kwargs)
