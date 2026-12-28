"""Command-line interface for parqdiff."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import traceback
from typing import Sequence
import webbrowser

from .demo import run_demo
from .engine import TOOL_VERSION, compare, profile_dataset
from .git_integration import install_git_diff
from .io_sandbox import resolve_dataset
from .policy import ParqDiffConfigError, PolicyConfig, load_policy_toml
from .receipt import verify_receipt_file
from .reports import (
    atomic_write_text,
    render_html,
    render_markdown,
    render_profile_textconv,
    render_terminal,
)

_SUBCOMMANDS = frozenset(
    {
        "compare",
        "profile",
        "textconv",
        "install-git",
        "verify-receipt",
        "validate",
        "demo",
    }
)


def _split_csv_flags(items: list[str] | None) -> tuple[str, ...]:
    if not items:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        # CSV rules, so a name that contains a comma or outer spaces can be quoted: '"a,b"'
        for part in next(csv.reader([raw], skipinitialspace=True), []):
            cleaned = part if f'"{part}"' in raw else part.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
    return tuple(out)


def add_compare_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("baseline", help="Baseline dataset (.parquet, dir/, glob, .csv, .tsv, .jsonl, or .duckdb::table)")
    p.add_argument("candidate", help="Candidate dataset (.parquet, dir/, glob, .csv, .tsv, .jsonl, or .duckdb::table)")
    p.add_argument("-c", "--config", help="Path to .parqdiff.toml policy configuration file")
    p.add_argument(
        "--no-config",
        action="store_true",
        help="Ignore any .parqdiff.toml in the current working directory",
    )
    p.add_argument(
        "-k",
        "--key",
        action="append",
        dest="keys",
        help="Primary key column(s) (repeatable or comma-separated, e.g. --key user_id,date)",
    )
    p.add_argument(
        "--columns",
        action="append",
        dest="columns",
        help="Compare only these column(s) (repeatable or comma-separated; keys are auto-included)",
    )
    p.add_argument(
        "--ignore-column",
        action="append",
        dest="ignore_columns",
        help="Column(s) to exclude from comparison (repeatable or comma-separated)",
    )
    p.add_argument("--atol", type=float, default=None, help="Numeric absolute tolerance (default: 1e-9)")
    p.add_argument("--rtol", type=float, default=None, help="Numeric relative tolerance (default: 1e-6). Up to 1e-4 it only covers float noise: IDs, counts and decimals stay exact")
    p.add_argument(
        "--hive-partitioning",
        choices=("auto", "true", "false"),
        default=None,
        help="Hive partition parsing for Parquet inputs (default: auto for subdirs only)",
    )
    p.add_argument(
        "--check",
        "--fail-on-drift",
        action="store_true",
        dest="fail_on_drift",
        help="Exit 1 when any configured regression or drift gate is breached",
    )
    p.add_argument(
        "--max-row-delta-pct",
        type=float,
        default=None,
        help="Maximum allowed row-count change in percent (e.g. 5.0)",
    )
    p.add_argument(
        "--max-null-delta-pct",
        type=float,
        default=None,
        help="Maximum allowed null-rate increase on any column in percentage points (default: 0.0)",
    )
    p.add_argument(
        "--max-zero-delta-pct",
        type=float,
        default=None,
        help="Maximum allowed zero-value rate increase in percentage points (catches COALESCE->0 spikes)",
    )
    p.add_argument(
        "--max-mismatched-pct",
        type=float,
        default=None,
        help="Maximum allowed percentage of matched rows with value drift (default: 0.0)",
    )
    p.add_argument(
        "--max-key-churn-pct",
        type=float,
        default=None,
        help="Maximum allowed added+removed keys as percent of baseline keys (default: 0.0)",
    )
    p.add_argument(
        "--allow-schema-remove",
        action="store_true",
        help="Allow removed columns without failing the schema gate",
    )
    p.add_argument(
        "--deny-schema-add",
        action="store_true",
        help="Fail the schema gate when new columns are added",
    )
    p.add_argument(
        "--allow-type-change",
        action="store_true",
        help="Allow compatible column type changes (e.g. INT32->INT64); incompatible changes still fail closed",
    )
    p.add_argument(
        "--allow-duplicate-keys",
        action="store_true",
        help="Warn instead of failing when duplicate or NULL primary keys exist (their rows are still compared)",
    )
    p.add_argument(
        "--allow-unit-flip",
        action="store_true",
        help="Warn instead of failing on ~100x / ~1000x numeric scale flips",
    )
    p.add_argument(
        "--allow-nan-inf",
        action="store_true",
        help="Warn instead of failing when candidate injects additional NaN/Inf values",
    )
    p.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Maximum sample mismatched cells to record (0..100, default: 15)",
    )
    p.add_argument(
        "--redact-samples",
        action="store_true",
        help="Hash sample cell values & keys with ephemeral HMAC for PII-safe CI logs and HTML reports",
    )
    p.add_argument(
        "--memory-limit",
        default=None,
        help="DuckDB out-of-core memory cap (e.g. '4GB', '512MB') before spilling to temp disk",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of DuckDB execution threads (1..256)",
    )
    p.add_argument("--json-out", help="Write full structured JSON diff report atomically to file")
    p.add_argument("--md-out", help="Write GitHub PR Markdown summary atomically to file")
    p.add_argument("--html-out", help="Write zero-egress interactive Flexoki HTML report atomically to file")
    p.add_argument("--receipt-out", help="Write deterministic SHA-256 verification receipt JSON to file")
    p.add_argument("--quiet", action="store_true", help="Suppress stdout terminal report")


def create_compare_argparser(prog: str = "parqdiff compare") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Semantic diff and CI regression gate for tabular datasets.")
    add_compare_arguments(p)
    return p


def build_policy_from_args(ns: argparse.Namespace) -> PolicyConfig:
    if getattr(ns, "no_config", False):
        base_pol = PolicyConfig()
    elif getattr(ns, "config", None):
        base_pol = load_policy_toml(ns.config)
    else:
        default_toml = Path(".parqdiff.toml")
        base_pol = load_policy_toml(default_toml) if default_toml.is_file() else PolicyConfig()

    d = base_pol.to_dict()
    cli_keys = _split_csv_flags(getattr(ns, "keys", None))
    d["keys"] = cli_keys if cli_keys else tuple(d["keys"])

    cli_cols = _split_csv_flags(getattr(ns, "columns", None))
    d["columns"] = cli_cols if cli_cols else tuple(d["columns"])

    cli_ign = _split_csv_flags(getattr(ns, "ignore_columns", None))
    if cli_ign:
        merged_ign = list(dict.fromkeys([*d["ignore_columns"], *cli_ign]))
        d["ignore_columns"] = tuple(merged_ign)
    else:
        d["ignore_columns"] = tuple(d["ignore_columns"])

    if ns.atol is not None:
        d["atol"] = ns.atol
    if ns.rtol is not None:
        d["rtol"] = ns.rtol
    if getattr(ns, "hive_partitioning", None) is not None:
        d["hive_partitioning"] = ns.hive_partitioning
    if ns.fail_on_drift:
        d["fail_on_drift"] = True
    if ns.max_row_delta_pct is not None:
        d["max_row_delta_pct"] = ns.max_row_delta_pct
    if ns.max_null_delta_pct is not None:
        d["max_null_delta_pct"] = ns.max_null_delta_pct
    if getattr(ns, "max_zero_delta_pct", None) is not None:
        d["max_zero_delta_pct"] = ns.max_zero_delta_pct
    if ns.max_mismatched_pct is not None:
        d["max_mismatched_pct"] = ns.max_mismatched_pct
    if ns.max_key_churn_pct is not None:
        d["max_key_churn_pct"] = ns.max_key_churn_pct
    if ns.allow_schema_remove:
        d["deny_schema_remove"] = False
    if ns.deny_schema_add:
        d["deny_schema_add"] = True
    if ns.allow_type_change:
        d["deny_type_change"] = False
    if ns.allow_duplicate_keys:
        d["deny_duplicate_keys"] = False
    if ns.allow_unit_flip:
        d["deny_unit_flip"] = False
    if getattr(ns, "allow_nan_inf", False):
        d["deny_nan_inf"] = False
    if ns.sample_limit is not None:
        d["sample_limit"] = ns.sample_limit
    if ns.redact_samples:
        d["redact_samples"] = True
    if getattr(ns, "memory_limit", None) is not None:
        d["memory_limit"] = ns.memory_limit
    if getattr(ns, "threads", None) is not None:
        d["threads"] = ns.threads

    return PolicyConfig(**d)


def _cmd_compare(ns: argparse.Namespace) -> int:
    pol = build_policy_from_args(ns)
    report = compare(ns.baseline, ns.candidate, policy=pol)

    if ns.json_out:
        atomic_write_text(
            ns.json_out,
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
    if ns.md_out:
        atomic_write_text(ns.md_out, render_markdown(report))
    if ns.html_out:
        atomic_write_text(ns.html_out, render_html(report))
    if ns.receipt_out:
        atomic_write_text(
            ns.receipt_out,
            json.dumps(report["receipt"], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n",
        )

    if not ns.quiet:
        sys.stdout.write(render_terminal(report))

    if pol.fail_on_drift and (not report["gate_passed"] or report["violations"]):
        return 1
    return 0


def _cmd_profile(ns: argparse.Namespace) -> int:
    prof = profile_dataset(
        ns.dataset,
        redact_samples=ns.redact_samples,
        compute_hash=bool(ns.json_out),
        fast=ns.fast,
        hive_partitioning=ns.hive_partitioning,
    )
    if ns.json_out:
        atomic_write_text(
            ns.json_out,
            json.dumps(prof, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
    sys.stdout.write(render_profile_textconv(prof))
    return 0


def _cmd_textconv(ns: argparse.Namespace) -> int:
    prof = profile_dataset(ns.dataset, redact_samples=False, compute_hash=True, fast=True)
    sys.stdout.write(render_profile_textconv(prof))
    return 0


def _cmd_install_git(ns: argparse.Namespace) -> int:
    info = install_git_diff(ns.repo, use_gitattributes=ns.gitattributes)
    sys.stdout.write(
        f"Configured Git semantic Parquet diff in {info['repo_root']}\n"
        f"  attributes : {info['attributes_file']}\n"
        f"  textconv   : {info['textconv']}\n"
        f"Try running  : git diff <file.parquet>\n"
    )
    return 0


def _cmd_verify_receipt(ns: argparse.Namespace) -> int:
    exp_b: str | None = None
    exp_c: str | None = None
    if ns.baseline:
        exp_b = resolve_dataset(ns.baseline).content_sha256
    if ns.candidate:
        exp_c = resolve_dataset(ns.candidate).content_sha256

    ok, msg = verify_receipt_file(
        ns.receipt,
        baseline_sha256=exp_b,
        candidate_sha256=exp_c,
        require_gate_passed=ns.require_pass,
    )
    stream = sys.stdout if ok else sys.stderr
    stream.write(f"parqdiff verify-receipt: {msg}\n")
    return 0 if ok else 1


def _cmd_validate(ns: argparse.Namespace) -> int:
    pol = load_policy_toml(ns.config)
    sys.stdout.write(
        f"Valid parqdiff config: {ns.config} "
        f"(keys={list(pol.keys)}, atol={pol.atol}, rtol={pol.rtol}, fail_on_drift={pol.fail_on_drift})\n"
    )
    return 0


def _cmd_demo(ns: argparse.Namespace) -> int:
    out_dir = Path(ns.out_dir)
    report, html_path = run_demo(out_dir, html_out=ns.html_out)
    if ns.json_out:
        atomic_write_text(
            ns.json_out,
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )
    if ns.receipt_out:
        atomic_write_text(
            ns.receipt_out,
            json.dumps(report["receipt"], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n",
        )
    sys.stdout.write(render_terminal(report))
    sys.stdout.write(f"\nInteractive zero-egress HTML report written to: {html_path}\n")
    if ns.open_browser:
        webbrowser.open(html_path.resolve().as_uri())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parqdiff",
        description=(
            "Zero-server semantic diff, root-cause slice attribution, git diff driver, "
            "and CI regression gate for Parquet, CSV, JSONL, and DuckDB tables."
        ),
    )
    parser.add_argument("--version", action="version", version=f"parqdiff {TOOL_VERSION}")
    sub = parser.add_subparsers(dest="subcommand")

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate datasets")
    add_compare_arguments(p_cmp)

    p_prof = sub.add_parser("profile", help="Inspect schema, candidate keys, nulls, and quantiles of a dataset")
    p_prof.add_argument("dataset", help="Dataset path (.parquet, dir/, .csv, .jsonl, or .duckdb::table)")
    p_prof.add_argument("--redact-samples", action="store_true", help="Omit raw category values")
    p_prof.add_argument("--fast", action="store_true", help="Use zero-scan Parquet footer metadata on >100 MiB files")
    p_prof.add_argument(
        "--hive-partitioning",
        choices=("auto", "true", "false"),
        default="auto",
        help="Hive partition parsing for Parquet inputs (default: auto)",
    )
    p_prof.add_argument("--json-out", help="Write JSON profile to file")

    p_tc = sub.add_parser("textconv", help="Git textconv driver for `git diff *.parquet`")
    p_tc.add_argument(
        "--cache-key",
        help="Ignored. `install-git` sets it so git drops cached output from older versions",
    )
    p_tc.add_argument("dataset", help="File path supplied by git diff")

    p_git = sub.add_parser("install-git", help="Configure local Git repo so `git diff *.parquet` works natively")
    p_git.add_argument("--repo", default=".", help="Git repository path (default: current directory)")
    p_git.add_argument(
        "--gitattributes",
        action="store_true",
        help="Write to tracked .gitattributes instead of local .git/info/attributes",
    )

    p_ver = sub.add_parser("verify-receipt", help="Verify a parqdiff SHA-256 verification receipt offline")
    p_ver.add_argument("receipt", help="Path to receipt JSON file")
    p_ver.add_argument("--baseline", help="Optional baseline dataset to cross-check content SHA-256")
    p_ver.add_argument("--candidate", help="Optional candidate dataset to cross-check content SHA-256")
    p_ver.add_argument(
        "--require-pass",
        action="store_true",
        help="Also require gate_passed == true inside the receipt",
    )

    p_val = sub.add_parser("validate", help="Validate a .parqdiff.toml policy configuration file")
    p_val.add_argument("config", nargs="?", default=".parqdiff.toml", help="Path to .parqdiff.toml")

    p_demo = sub.add_parser("demo", help="Generate synthetic feature-pipeline drift Parquet pair & HTML report")
    p_demo.add_argument(
        "--out-dir",
        default="./parqdiff-demo",
        help="Directory for generated demo Parquet files and HTML report (default: ./parqdiff-demo)",
    )
    p_demo.add_argument("--html-out", help="Custom output path for HTML report")
    p_demo.add_argument("--json-out", help="Optional output path for JSON report")
    p_demo.add_argument("--receipt-out", help="Optional output path for SHA-256 receipt")
    p_demo.add_argument("--open", action="store_true", dest="open_browser", help="Open HTML report in browser")

    return parser


def _use_safe_output(utf8: bool) -> None:
    """Never crash because the console or pipe cannot show a character (Windows: cp1252, cp437).

    Git expects UTF-8 from a textconv program; elsewhere such characters are printed as '?'.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            if utf8:
                stream.reconfigure(encoding="utf-8", errors="replace")
            else:
                stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Ergonomic shorthand: `parqdiff [--flags] old.parquet new.parquet` -> `parqdiff compare ...`
    if (
        args_list
        and args_list[0] not in _SUBCOMMANDS
        and args_list[0] not in ("-h", "--help", "--version")
    ):
        args_list = ["compare", *args_list]

    _use_safe_output(utf8=args_list[:1] == ["textconv"])
    parser = build_parser()
    if not args_list:
        parser.print_help(sys.stdout)
        return 0

    try:
        ns = parser.parse_args(args_list)
        cmd = ns.subcommand
        if cmd == "compare":
            return _cmd_compare(ns)
        if cmd == "profile":
            return _cmd_profile(ns)
        if cmd == "textconv":
            return _cmd_textconv(ns)
        if cmd == "install-git":
            return _cmd_install_git(ns)
        if cmd == "verify-receipt":
            return _cmd_verify_receipt(ns)
        if cmd == "validate":
            return _cmd_validate(ns)
        if cmd == "demo":
            return _cmd_demo(ns)
        parser.print_help(sys.stderr)
        return 2
    except ParqDiffConfigError as exc:
        sys.stderr.write(f"parqdiff error: {exc}\n")
        return 2
    except Exception:
        # Exit code 1 means "the data breached a gate", so a bug in parqdiff must not use it.
        traceback.print_exc()
        sys.stderr.write("parqdiff error: unexpected internal error (please report it)\n")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
