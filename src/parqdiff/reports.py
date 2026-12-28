"""Terminal, GitHub PR Markdown, JSON/Receipt, and Zero-Egress Flexoki HTML renderers."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from .policy import ParqDiffConfigError
from .slices import slice_operator

# Strip C0 controls, DEL, C1 controls (\x80-\x9f incl. CSI \x9b), line separators, and BiDi overrides
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\u202a-\u202e\u2066-\u2069]")
_SAFE_BARE_CODE_RE = re.compile(r"^[A-Za-z0-9_./ @+-]+$")
_MD_META_MAP = {
    "\\": "&#92;",
    "`": "&#96;",
    "|": "&#124;",
    "[": "&#91;",
    "]": "&#93;",
    "(": "&#40;",
    ")": "&#41;",
    "!": "&#33;",
    "*": "&#42;",
    "_": "&#95;",
    "~": "&#126;",
    ":": "&#58;",
}


def atomic_write_text(path: str | Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace (fails closed with exit 2)."""
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
    except OSError as exc:
        raise ParqDiffConfigError(f"Cannot write output file {target}: {exc}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except OSError as exc:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise ParqDiffConfigError(f"Cannot write output file {target}: {exc}") from exc
    except BaseException:
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _clean_text(val: Any) -> str:
    if val is None:
        return "NULL"
    return _CTRL_RE.sub(" ", str(val))


def _md_escape_all(val: Any) -> str:
    s = html.escape(_clean_text(val), quote=False)
    for ch, ent in _MD_META_MAP.items():
        s = s.replace(ch, ent)
    return s


def _md_code(val: Any) -> str:
    s = _clean_text(val)
    if s and _SAFE_BARE_CODE_RE.match(s) and not (s.startswith(" ") or s.endswith(" ")):
        return f"`{s}`"
    return f"<code>{_md_escape_all(s)}</code>"


def _md_cell(val: Any) -> str:
    return _md_escape_all(val)


def _clamp_zero(val: float | None, eps: float = 0.005) -> float | None:
    if val is None:
        return None
    return 0.0 if abs(val) < eps else val


def _fmt_num(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        av = abs(val)
        if av == 0.0:
            return "0"
        if av >= 1000:
            return f"{val:,.2f}"
        if av >= 1:
            return f"{val:.4f}".rstrip("0").rstrip(".")
        if av >= 1e-4:
            return f"{val:.6f}".rstrip("0").rstrip(".")
        return f"{val:.3e}"
    return _clean_text(val)


# A key column that did not change is not worth a line; everything else that differs is.
_SHOWN_STATUSES = frozenset(
    {"DRIFTED", "WITHIN_TOLERANCE", "ADDED", "REMOVED", "TYPE_CHANGED", "SKIPPED"}
)


def _pct_cell(count: int, pct: float | None) -> str:
    """`1 (<0.01%)`: a small non-zero share must not read as zero."""
    pct = pct or 0.0
    shown = "<0.01%" if count > 0 and pct < 0.01 else f"{pct:.2f}%"
    return f"{count:,} ({shown})"


def _mismatch_cell(col: dict[str, Any]) -> str:
    if col["status"] == "WITHIN_TOLERANCE":
        count = col["exact_mismatched_rows"]
        return f"{_pct_cell(count, col['exact_mismatched_pct'])} within tol."
    extra = col.get("excluded_mismatched_rows") or 0
    if col.get("mismatched_rows") is None and not extra:
        return "-"
    cell = _pct_cell(col.get("mismatched_rows") or 0, col.get("mismatched_pct"))
    return f"{cell} +{extra:,} dup-key" if extra else cell


def _varied_samples(samples: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """The first example of every column, then second examples, and so on."""
    seen: dict[str, int] = {}
    ranked: list[tuple[int, int]] = []
    for i, sample in enumerate(samples):
        nth = seen[sample["column"]] = seen.get(sample["column"], 0) + 1
        ranked.append((nth, i))
    return [samples[i] for _, i in sorted(ranked)[:limit]]


def _slice_search_notes(report: dict[str, Any]) -> list[str]:
    """Say what the slice search did not look at, so that silence is not read as 'no cause'."""
    search = report.get("slice_search")
    if not search:
        return []
    notes: list[str] = []
    if not report["root_cause_slices"]:
        notes.append(
            f"No slice stands out: the drift is not concentrated in any value of the "
            f"{len(search['searched'])} column(s) searched."
        )
    if search["skipped"]:
        names = [f"{s['column']} ({s['reason']})" for s in search["skipped"]]
        more = f", +{len(names) - 5} more" if len(names) > 5 else ""
        notes.append(f"Not searched: {', '.join(names[:5])}{more}")
    if search["out_of_memory"]:
        notes.append(
            "Not searched, out of memory (raise --memory-limit): "
            + ", ".join(search["out_of_memory"][:8])
        )
    return notes


def render_terminal(report: dict[str, Any]) -> str:
    """Render a crisp, terminal-escape-safe plain-text summary of a DiffReport."""
    b = report["baseline"]
    c = report["candidate"]
    s = report["summary"]
    k = report["key_integrity"]
    pol = report["policy"]
    rec = report["receipt"]

    lines: list[str] = []
    verdict = _clean_text(report["verdict"])
    if report["gate_passed"] and not report["violations"]:
        gate_tag = "GATE PASSED"
    elif pol.get("fail_on_drift"):
        gate_tag = "DRIFT BLOCKED"
    else:
        gate_tag = "AUDIT WARNING (DRIFT DETECTED)"

    lines.append(f"parqdiff v{_clean_text(report['tool_version'])}  |  {verdict}  |  {gate_tag}")
    lines.append("=" * 78)
    lines.append(
        f"Baseline : {_clean_text(b['display_name'])} ({_clean_text(b['format'])}, {b['row_count']:,} rows, "
        f"{b['column_count']} cols, sha256={_clean_text(b['content_sha256'])[:12]}...)"
    )
    lines.append(
        f"Candidate: {_clean_text(c['display_name'])} ({_clean_text(c['format'])}, {c['row_count']:,} rows, "
        f"{c['column_count']} cols, sha256={_clean_text(c['content_sha256'])[:12]}...)"
    )
    sign = "+" if s["row_delta"] >= 0 else ""
    lines.append(
        f"Row delta: {sign}{s['row_delta']:,} ({sign}{s['signed_row_delta_pct']:.3f}%)  |  "
        f"Mode: {_clean_text(s['mode'])}  |  Tolerance: atol={pol['atol']}, rtol={pol['rtol']}  |  "
        f"{report['elapsed_ms']:.1f} ms"
    )

    if k["keys"]:
        safe_keys = ", ".join(_clean_text(x) for x in k["keys"])
        excl_s = (
            f"  |  {k['ambiguous_duplicate_keys']:,} ambiguous dup key(s) excluded from 1:1 diff"
            if (k.get("ambiguous_duplicate_keys") or 0) > 0
            else ""
        )
        ex_rows = max(k.get("excluded_rows_baseline") or 0, k.get("excluded_rows_candidate") or 0)
        if ex_rows:
            excl_s += (
                f"  |  {ex_rows:,} row(s) with duplicate/NULL keys compared as whole rows, "
                f"{k['excluded_rows_differing']:,} differ"
            )
        lines.append(
            f"Keys ({safe_keys}): "
            f"{k['matched_1to1_keys']:,} matched 1:1  |  "
            f"+{k['added_keys']:,} added  |  -{k['removed_keys']:,} removed  |  "
            f"dup rows: {k['baseline_duplicate_extra_rows']:,} -> {k['candidate_duplicate_extra_rows']:,} "
            f"(fan-out {k['candidate_fanout_ratio']:.4f}x){excl_s}"
        )
    else:
        lines.append(
            f"Multiset diff (no --key): +{k['added_keys']:,} candidate-only rows  |  "
            f"-{k['removed_keys']:,} baseline-only rows"
        )

    lines.append(
        f"Columns  : {s['columns_identical']} identical  |  "
        + (
            f"{s['columns_within_tolerance']} within tolerance  |  "
            if s["columns_within_tolerance"]
            else ""
        )
        + (
            f"{s['columns_same_stats']} same statistics (not proof of no change)  |  "
            if s["columns_same_stats"]
            else ""
        )
        + f"{s['columns_drifted']} drifted  |  "
        f"+{s['columns_added']} added  |  -{s['columns_removed']} removed  |  "
        f"{s['columns_type_changed']} type-changed  |  {s['columns_ignored']} ignored"
    )

    if report["violations"]:
        lines.append("")
        lines.append(f"Policy Violations ({len(report['violations'])}):")
        for v in report["violations"]:
            lines.append(f"  [FAIL] {_clean_text(v['code'])}: {_clean_text(v['message'])}")

    if report["warnings"]:
        lines.append("")
        lines.append(f"Notes ({len(report['warnings'])}):")
        for w in report["warnings"]:
            lines.append(f"  [NOTE] {_clean_text(w['code'])}: {_clean_text(w['message'])}")

    if report["root_cause_slices"]:
        lines.append("")
        lines.append("Root-Cause Slice Attribution:")
        lines.append("  (where the drift is, not proof of why)")
        for sl in report["root_cause_slices"]:
            kind = sl.get("kind", "value_drift")
            tgt = _clean_text(sl.get("target_column") or "dataset")
            tgt_phrase = tgt if kind in ("removed_rows", "added_rows") else f"{tgt} drift"
            denom = sl.get("target_drifted_rows") or s["drifted_rows"]
            sval_clean = _clean_text(sl["value"])
            lines.append(
                f"  -> {_clean_text(sl['column'])} {slice_operator(sl)} {sval_clean!r} holds "
                f"{sl['share_of_all_drift_pct']:.1f}% of {tgt_phrase} "
                f"({sl['drifted_rows_in_slice']:,}/{denom:,} rows, "
                f"{sl['lift']:.2f}x lift; slice rate {sl['slice_drift_rate_pct']:.1f}%)"
            )
    for note in _slice_search_notes(report):
        lines.append(f"  {_clean_text(note)}")

    interesting = [
        col
        for col in report["columns"]
        if col["status"] in _SHOWN_STATUSES
        or abs(col.get("null_delta_pp") or 0.0) >= 0.5
        or int(col.get("nan_inf_delta") or 0) > 0
    ]
    if interesting:
        lines.append("")
        lines.append("Column Changes & Drift:")
        lines.append(
            f"  {'Column':<24} {'Status':<17} {'Type':<22} {'Mismatched':<30} {'Null Δ':<12} {'Note'}"
        )
        lines.append("  " + "-" * 112)
        for col in interesting[:25]:
            cname = _clean_text(col["name"])[:23]
            st = _clean_text(col["status"])
            bt = _clean_text(col.get("base_type") or "-")
            ct = _clean_text(col.get("cand_type") or "-")
            t_disp = (bt if bt == ct else f"{bt}->{ct}")[:21]
            mm_disp = _mismatch_cell(col)
            nd = _clamp_zero(col.get("null_delta_pp"))
            nd_disp = f"{'+' if (nd or 0) >= 0 else ''}{nd:.2f} pp" if nd is not None else "-"
            notes: list[str] = []
            if col.get("unit_flip"):
                notes.append(_clean_text(col["unit_flip"]["hint"]))
            elif col.get("max_abs_delta") is not None and (col.get("mismatched_rows") or 0) > 0:
                bp = col.get("baseline_profile") or {}
                lbl = "max L∞" if bp.get("family") == "vector" else "max |Δ|"
                notes.append(f"{lbl}={_fmt_num(col['max_abs_delta'])}")
            if int(col.get("nan_inf_delta") or 0) > 0:
                notes.append(f"+{col['nan_inf_delta']:,} NaN/Inf")
            zd = _clamp_zero(col.get("zero_delta_pp"))
            if zd is not None and abs(zd) >= 5.0:
                notes.append(f"zeros {'+' if zd > 0 else ''}{zd:.1f} pp")
            ed = _clamp_zero(col.get("empty_delta_pp"))
            if ed is not None and abs(ed) >= 5.0:
                notes.append(f'empty "" {"+" if ed > 0 else ""}{ed:.1f} pp')
            lines.append(
                f"  {cname:<24} {st:<17} {t_disp:<22} {mm_disp:<30} {nd_disp:<12} {'; '.join(notes)}"
            )

    samples = report.get("sample_mismatches") or []
    if samples:
        lines.append("")
        lines.append("Example Changes (key: column: baseline -> candidate):")
        for sm in _varied_samples(samples, 5):
            lines.append(
                f"  {_clean_text(sm['key'])}: {_clean_text(sm['column'])}: "
                f"{_clean_text(sm['baseline'])} -> {_clean_text(sm['candidate'])}"
            )

    lines.append("")
    lines.append(
        f"Receipt  : {_clean_text(rec['schema'])}  sha256={_clean_text(rec['receipt_sha256'])}"
    )
    return "\n".join(lines) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    """Render an injection-safe GitHub Pull Request Markdown summary."""
    b = report["baseline"]
    c = report["candidate"]
    s = report["summary"]
    k = report["key_integrity"]
    rec = report["receipt"]

    icon = "✅" if (report["gate_passed"] and not report["violations"]) else "❌"
    out: list[str] = [
        f"## {icon} `parqdiff` Data Regression Report — {_md_code(report['verdict'])}",
        "",
        "| Dataset | Rows | Columns | Format | Content SHA-256 |",
        "| --- | ---: | ---: | --- | --- |",
        f"| **Baseline** ({_md_code(b['display_name'])}) | {b['row_count']:,} | {b['column_count']} | {_md_code(b['format'])} | `{_clean_text(b['content_sha256'])[:16]}…` |",
        f"| **Candidate** ({_md_code(c['display_name'])}) | {c['row_count']:,} ({'+' if s['row_delta'] >= 0 else ''}{s['row_delta']:,}) | {c['column_count']} | {_md_code(c['format'])} | `{_clean_text(c['content_sha256'])[:16]}…` |",
        "",
    ]

    if k["keys"]:
        out.append(
            f"**Key Integrity ({', '.join(_md_code(x) for x in k['keys'])}):** "
            f"`{k['matched_1to1_keys']:,}` matched 1:1 · `+{k['added_keys']:,}` added · "
            f"`-{k['removed_keys']:,}` removed · duplicate extra rows `{k['candidate_duplicate_extra_rows']:,}` "
            f"(fan-out `{k['candidate_fanout_ratio']:.4f}x`)"
        )
        out.append("")

    if report["violations"]:
        out.append("### Policy Violations")
        for v in report["violations"]:
            out.append(f"- **{_md_code(v['code'])}**: {_md_cell(v['message'])}")
        out.append("")

    if report["root_cause_slices"]:
        out.append("### Root-Cause Slice Attribution")
        out.append("_Where the drift is, not proof of why._")
        out.append("")
        for sl in report["root_cause_slices"]:
            kind = sl.get("kind", "value_drift")
            tgt = _md_code(sl["target_column"]) if sl.get("target_column") else "dataset"
            tgt_phrase = _md_cell(sl["target_column"]) if kind in ("removed_rows", "added_rows") else f"{tgt} drift"
            denom = sl.get("target_drifted_rows") or s["drifted_rows"]
            out.append(
                f"- {_md_code(sl['column'])} {slice_operator(sl)} {_md_code(sl['value'])} holds "
                f"**{sl['share_of_all_drift_pct']:.1f}%** of {tgt_phrase} "
                f"(`{sl['drifted_rows_in_slice']:,} / {denom:,}`, **{sl['lift']:.2f}× lift**)"
            )
        out.append("")

    changed_cols = [
        col
        for col in report["columns"]
        if col["status"] in _SHOWN_STATUSES
        or abs(col.get("null_delta_pp") or 0.0) >= 0.5
        or int(col.get("nan_inf_delta") or 0) > 0
    ]
    if changed_cols:
        out.append("### Changed & Drifted Columns")
        out.append("| Column | Status | Type | Mismatched Rows | Null Δ | Details |")
        out.append("| --- | --- | --- | ---: | ---: | --- |")
        for col in changed_cols[:30]:
            bt = col.get("base_type") or "—"
            ct = col.get("cand_type") or "—"
            t_str = _md_code(bt) if bt == ct else f"{_md_code(bt)} → {_md_code(ct)}"
            mm = _md_cell(_mismatch_cell(col)) if _mismatch_cell(col) != "-" else "—"
            nd = _clamp_zero(col.get("null_delta_pp"))
            nd_s = f"{'+' if (nd or 0) >= 0 else ''}{nd:.2f} pp" if nd is not None else "—"
            detail_parts: list[str] = []
            if col.get("unit_flip"):
                detail_parts.append(_md_cell(col["unit_flip"]["hint"]))
            if col.get("max_abs_delta") is not None and (col.get("mismatched_rows") or 0) > 0:
                bp = col.get("baseline_profile") or {}
                lbl = "max L∞" if bp.get("family") == "vector" else "max &#124;Δ&#124;"
                detail_parts.append(f"{lbl} = `{_fmt_num(col['max_abs_delta'])}`")
            if int(col.get("nan_inf_delta") or 0) > 0:
                detail_parts.append(f"+{col['nan_inf_delta']:,} NaN/Inf")
            zd = _clamp_zero(col.get("zero_delta_pp"))
            if zd is not None and abs(zd) >= 5.0:
                detail_parts.append(f"zeros {'+' if zd > 0 else ''}{zd:.1f} pp")
            ed = _clamp_zero(col.get("empty_delta_pp"))
            if ed is not None and abs(ed) >= 5.0:
                detail_parts.append(f'empty `""` {"+" if ed > 0 else ""}{ed:.1f} pp')
            out.append(
                f"| {_md_code(col['name'])} | {_md_code(col['status'])} | {t_str} | {mm} | {nd_s} | {'; '.join(detail_parts) or '—'} |"
            )
        out.append("")

    out.append(
        f"_Deterministic receipt (`{_clean_text(rec['schema'])}`): `{_clean_text(rec['receipt_sha256'])}` · "
        f"`parqdiff v{_clean_text(report['tool_version'])}`_"
    )
    return "\n".join(out) + "\n"


def render_profile_textconv(profile: dict[str, Any]) -> str:
    """Render a deterministic, escape-sanitized plain-text summary for `git diff *.parquet`."""
    if profile.get("format") == "git-lfs":
        lfs = (profile.get("footer") or {}).get("git_lfs") or {}
        return (
            f"parqdiff-textconv v1 | format=git-lfs\n"
            f"file={_clean_text(profile['display_name'])} | "
            f"oid={_clean_text(lfs.get('oid', 'unknown'))} | "
            f"size={profile['total_bytes']:,} bytes\n"
            f"(Git LFS pointer — run `git lfs pull` to inspect Parquet contents)\n"
        )

    lines: list[str] = [
        f"parqdiff-textconv v1 | format={_clean_text(profile['format'])}",
        f"rows={profile['row_count']:,} | columns={profile['column_count']}",
    ]
    digest_parts: list[str] = []
    if profile.get("row_content_digest"):
        digest_parts.append(f"content_digest={_clean_text(profile['row_content_digest'])[:16]}")
    if profile.get("content_sha256"):
        digest_parts.append(f"file_sha256={_clean_text(profile['content_sha256'])[:16]}")
    if digest_parts:
        lines.append(" | ".join(digest_parts))
    footer = profile.get("footer") or {}
    if footer.get("fast_footer_only"):
        lines.append(
            f"mode=fast-footer-only | row_groups={footer.get('row_groups', '?')} | "
            f"compression={_clean_text(footer.get('compressions', 'unknown'))}"
        )
    geo = footer.get("geoparquet")
    if geo:
        lines.append(
            f"geoparquet: primary={_clean_text(geo.get('primary_column'))} "
            f"crs={_clean_text(geo.get('crs'))} "
            f"types={_clean_text(geo.get('geometry_types'))} "
            f"bbox={_clean_text(geo.get('bbox'))}"
        )
    if profile.get("candidate_keys"):
        safe_ckeys = ", ".join(_clean_text(k) for k in profile["candidate_keys"])
        lines.append(f"unique_nonnull_keys: {safe_ckeys}")
    lines.append("")
    lines.append("schema_and_stats:")
    for idx, col in enumerate(profile["columns"], start=1):
        name = _clean_text(col["name"])
        dtype = _clean_text(col["type"])
        if col.get("null_count") is None:
            lines.append(f"  {idx:02d}. {name}: {dtype}")
            continue
        null_s = f"nulls={col['null_count']:,} ({col['null_pct']:.2f}%)"
        dist_s = (
            f"distinct={'~' if col.get('distinct_is_estimate') else ''}{col['distinct_count']:,}"
            if col.get("distinct_count") is not None
            else "distinct=n/a"
        )
        extra = ""
        approx = "~" if col.get("quantiles_are_estimates") else ""
        if col["family"] in ("integer", "decimal", "float") and col.get("finite_count", 0) > 0:
            extra = (
                f" | min={_fmt_num(col.get('min'))} p50={approx}{_fmt_num(col.get('p50'))} "
                f"p95={approx}{_fmt_num(col.get('p95'))} max={_fmt_num(col.get('max'))} "
                f"mean={_fmt_num(col.get('mean'))}"
            )
            if col.get("nan_count"):
                extra += f" nan={col['nan_count']}"
            if col.get("inf_count"):
                extra += f" inf={col['inf_count']}"
        elif col["family"] == "vector":
            dmin, dmax = col.get("min_dim"), col.get("max_dim")
            dim_s = f"{dmin}" if dmin == dmax else f"{dmin}..{dmax}"
            extra = f" | dim={dim_s}"
            if col.get("nan_inf_rows"):
                extra += f" nan_inf_rows={col['nan_inf_rows']}"
        elif col.get("top_values"):
            tops = ", ".join(
                f"{_clean_text(tv['value'])}({tv['pct']:.1f}%)" for tv in col["top_values"][:4]
            )
            extra = f" | top=[{tops}]"
        elif col.get("min_ts") is not None:
            extra = f" | range=[{_clean_text(col.get('min_ts'))} .. {_clean_text(col.get('max_ts'))}]"
        lines.append(f"  {idx:02d}. {name}: {dtype} | {null_s} | {dist_s}{extra}")
    return "\n".join(lines) + "\n"


def _safe_json_for_html_script(data: dict[str, Any]) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html(report: dict[str, Any]) -> str:
    """Render an interactive, zero-egress Flexoki warm-paper HTML diff & forensic report."""
    payload_json = _safe_json_for_html_script(report)
    notes = _slice_search_notes(report)
    if report["root_cause_slices"]:
        notes.insert(0, "Slices show where the drift is, not proof of why.")
    slice_notes = "".join(
        f'<p style="font-size:13px;margin:6px 0 12px;">{html.escape(_clean_text(n))}</p>' for n in notes
    )
    title_str = html.escape(
        _clean_text(
            f"parqdiff · {report['baseline']['display_name']} vs {report['candidate']['display_name']}"
        )
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;" />
<title>{title_str}</title>
<style>
  :root {{
    --paper: #fffcf0;
    --paper-2: #f2f0e5;
    --line: #e6e4d9;
    --line-2: #dad8ce;
    --ink: #100f0f;
    --ink-2: #403e3c;
    --muted: #6f6e69;
    --accent: #af3029;
    --accent-wash: rgba(175, 48, 41, 0.08);
    --accent-line: rgba(175, 48, 41, 0.38);
    --pass: #66800b;
    --pass-wash: rgba(102, 128, 11, 0.10);
    --warn: #ad8301;
    --warn-wash: rgba(173, 131, 1, 0.11);
    --blue: #205ea6;
    --serif: 'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, serif;
    --sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif;
    --mono: 'SF Mono', ui-monospace, Menlo, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14.5px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}
  .topbar {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--ink);
    margin-bottom: 22px;
  }}
  .brand {{
    font-family: var(--serif);
    font-size: 21px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }}
  .brand span {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 400;
    color: var(--muted);
    margin-left: 10px;
  }}
  .meta-pill {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-2);
    background: var(--paper-2);
    border: 1px solid var(--line-2);
    padding: 4px 10px;
    border-radius: 4px;
  }}
  .verdict-card {{
    background: var(--paper-2);
    border: 1px solid var(--line-2);
    border-left: 4px solid var(--ink);
    border-radius: 0 6px 6px 0;
    padding: 18px 22px;
    margin-bottom: 22px;
  }}
  .verdict-card.fail {{ border-left-color: var(--accent); background: #fbf4ef; }}
  .verdict-card.pass {{ border-left-color: var(--pass); }}
  .verdict-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 8px;
  }}
  .badge {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--paper);
    border: 1px solid var(--line-2);
  }}
  .badge.fail {{ color: var(--accent); background: var(--accent-wash); border-color: var(--accent-line); }}
  .badge.pass {{ color: var(--pass); background: var(--pass-wash); border-color: rgba(102, 128, 11, 0.35); }}
  .badge.warn {{ color: var(--warn); background: var(--warn-wash); border-color: rgba(173, 131, 1, 0.35); }}
  .verdict-title {{
    font-family: var(--serif);
    font-size: 26px;
    font-weight: 600;
    line-height: 1.2;
    margin: 4px 0 6px;
  }}
  .verdict-sub {{
    color: var(--ink-2);
    margin: 0;
    font-size: 14px;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 26px;
  }}
  @media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 520px) {{ .kpis {{ grid-template-columns: 1fr; }} }}
  .kpi {{
    border-top: 2px solid var(--ink);
    padding: 10px 0 6px;
  }}
  .kpi .k-lbl {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .kpi .k-val {{
    font-family: var(--serif);
    font-size: 30px;
    font-weight: 600;
    line-height: 1.1;
    margin: 6px 0 4px;
    font-variant-numeric: tabular-nums;
  }}
  .kpi .k-note {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-2);
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 20px;
    margin-bottom: 26px;
  }}
  @media (max-width: 960px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--paper-2);
    border: 1px solid var(--line-2);
    border-radius: 6px;
    padding: 16px 18px;
  }}
  .panel h2 {{
    font-family: var(--serif);
    font-size: 19px;
    font-weight: 600;
    margin: 0 0 10px;
  }}
  .kicker {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 0 0 4px;
  }}
  .viol-list {{
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: 8px;
  }}
  .viol-list li {{
    background: var(--paper);
    border: 1px solid var(--line-2);
    border-left: 3px solid var(--accent);
    padding: 8px 11px;
    border-radius: 0 4px 4px 0;
    font-size: 13.5px;
  }}
  .viol-list li code {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--accent);
    font-weight: 600;
  }}
  .slice-row {{
    background: var(--paper);
    border: 1px solid var(--line-2);
    border-radius: 4px;
    padding: 10px 12px;
    margin-bottom: 8px;
  }}
  .slice-top {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    font-family: var(--mono);
    font-size: 12.5px;
    margin-bottom: 6px;
  }}
  .bar-track {{
    height: 8px;
    background: var(--paper-2);
    border: 1px solid var(--line-2);
    border-radius: 4px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    background: var(--accent);
  }}
  .sim-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 10px;
  }}
  @media (max-width: 680px) {{ .sim-grid {{ grid-template-columns: 1fr; }} }}
  .sim-box {{
    background: var(--paper);
    border: 1px solid var(--line-2);
    border-radius: 4px;
    padding: 10px 12px;
  }}
  .sim-box label {{
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-2);
    margin-bottom: 6px;
  }}
  .sim-box input[type=range] {{
    width: 100%;
    accent-color: var(--accent);
  }}
  .sim-result {{
    margin-top: 10px;
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--ink);
    padding: 8px 10px;
    background: var(--paper);
    border: 1px dashed var(--line-2);
    border-radius: 4px;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin: 26px 0 12px;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .tab {{
    font-family: var(--mono);
    font-size: 12px;
    padding: 6px 11px;
    border-radius: 4px;
    border: 1px solid var(--line-2);
    background: var(--paper-2);
    color: var(--ink-2);
    cursor: pointer;
  }}
  .tab.active {{
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }}
  .search-in {{
    font-family: var(--mono);
    font-size: 12.5px;
    padding: 6px 10px;
    border-radius: 4px;
    border: 1px solid var(--line-2);
    background: var(--paper);
    color: var(--ink);
    min-width: 256px;
  }}
  .table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--line-2);
    border-radius: 6px;
    background: var(--paper);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
  }}
  th, td {{
    text-align: left;
    padding: 9px 12px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  th {{
    font-family: var(--mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    background: var(--paper-2);
  }}
  tr:last-child td {{ border-bottom: 0; }}
  td.mono {{ font-family: var(--mono); font-size: 12.5px; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: var(--mono); font-size: 12.5px; }}
  .receipt-box {{
    margin-top: 26px;
    padding: 14px 18px;
    background: var(--paper-2);
    border: 1px solid var(--line-2);
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-2);
    overflow-wrap: anywhere;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">parqdiff <span id="ver-span"></span></div>
    <div class="meta-pill" id="meta-pill"></div>
  </header>

  <section class="verdict-card" id="verdict-card">
    <div class="verdict-head">
      <span class="badge" id="verdict-badge"></span>
      <span class="meta-pill" id="pair-pill"></span>
    </div>
    <h1 class="verdict-title" id="verdict-title"></h1>
    <p class="verdict-sub" id="verdict-sub"></p>
  </section>

  <section class="kpis" id="kpis"></section>

  <section class="grid-2">
    <div class="panel">
      <p class="kicker">Root-Cause Forensics &amp; Policy Checks</p>
      <h2>Where the Data Changed</h2>
      <div id="slices-box"></div>
      {slice_notes}
      <ul class="viol-list" id="viol-list"></ul>
    </div>
    <div class="panel">
      <p class="kicker">Interactive What-If Tolerance Explorer</p>
      <h2>Preview Gate Sensitivity</h2>
      <p style="margin:0 0 8px;font-size:13px;color:var(--ink-2);">
        Adjust numeric and null-rate tolerances in-browser to see which drifted columns are minor noise versus real structural shifts.
      </p>
      <div class="sim-grid">
        <div class="sim-box">
          <label><span>Abs tol (atol)</span><strong id="lbl-atol"></strong></label>
          <input type="range" id="rng-atol" min="0" max="6" step="1" value="1" />
        </div>
        <div class="sim-box">
          <label><span>Max null Δ</span><strong id="lbl-null"></strong></label>
          <input type="range" id="rng-null" min="0" max="50" step="0.5" value="0" />
        </div>
        <div class="sim-box">
          <label><span>Max row mismatch</span><strong id="lbl-mm"></strong></label>
          <input type="range" id="rng-mm" min="0" max="20" step="0.5" value="0" />
        </div>
      </div>
      <div class="sim-result" id="sim-result"></div>
    </div>
  </section>

  <div class="toolbar">
    <div class="tabs" id="filter-tabs"></div>
    <input type="search" class="search-in" id="col-search" placeholder="Filter column name or type…" aria-label="Filter columns" />
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Column</th>
          <th>Status</th>
          <th>Type (Base → Cand)</th>
          <th class="num">Mismatched</th>
          <th class="num">Null % (Base → Cand)</th>
          <th>Distribution / Forensic Notes</th>
        </tr>
      </thead>
      <tbody id="col-tbody"></tbody>
    </table>
  </div>

  <section id="samples-sec" style="margin-top:26px;"></section>

  <footer class="receipt-box" id="receipt-box"></footer>
</div>

<script id="parqdiff-data" type="application/json">{payload_json}</script>
<script>
(function() {{
  const R = JSON.parse(document.getElementById('parqdiff-data').textContent);
  const ATOL_STEPS = [0, 1e-9, 1e-6, 1e-4, 1e-2, 0.1, 1.0];
  const ATOL_KEYS = ['0', '1e-9', '1e-6', '1e-4', '0.01', '0.1', '1'];

  const el = (tag, cls, txt) => {{
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined) n.textContent = txt;
    return n;
  }};
  const fmtInt = (v) => (v === null || v === undefined) ? '—' : Number(v).toLocaleString('en-US');
  const fmtNum = (v) => {{
    if (v === null || v === undefined) return '—';
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a >= 1000) return Number(v).toLocaleString('en-US', {{ maximumFractionDigits: 2 }});
    if (a >= 1) return Number(v).toFixed(4).replace(/\\.?0+$/, '');
    if (a >= 1e-4) return Number(v).toFixed(6).replace(/\\.?0+$/, '');
    return Number(v).toExponential(2);
  }};

  document.getElementById('ver-span').textContent = 'v' + R.tool_version + ' · zero-egress semantic diff';
  document.getElementById('meta-pill').textContent = R.summary.mode.toUpperCase() + ' MODE · ' + R.elapsed_ms.toFixed(1) + ' ms';
  document.getElementById('pair-pill').textContent = R.baseline.display_name + '  →  ' + R.candidate.display_name;

  const vCard = document.getElementById('verdict-card');
  const vBadge = document.getElementById('verdict-badge');
  const vTitle = document.getElementById('verdict-title');
  const vSub = document.getElementById('verdict-sub');
  const hasViol = R.violations && R.violations.length > 0;
  if (!hasViol) {{
    vCard.classList.add('pass');
    vBadge.className = 'badge pass';
    vBadge.textContent = R.verdict === 'IDENTICAL' ? 'BIT-EXACT / IDENTICAL' : 'PASSED (WITHIN TOLERANCE)';
    vTitle.textContent = R.verdict === 'IDENTICAL'
      ? 'Datasets match identically across schema, keys, and cell values.'
      : 'All changes sit within configured numeric and policy tolerances.';
  }} else {{
    vCard.classList.add('fail');
    vBadge.className = 'badge fail';
    vBadge.textContent = R.policy.fail_on_drift ? 'GATE BLOCKED · DRIFT DETECTED' : 'AUDIT WARNING · DRIFT DETECTED';
    vTitle.textContent = R.violations.length + ' data regression check(s) breached between baseline and candidate.';
  }}
  vSub.textContent = 'Baseline SHA-256: ' + R.baseline.content_sha256.slice(0, 16) + '…  |  Candidate SHA-256: ' + R.candidate.content_sha256.slice(0, 16) + '…';

  // KPIs
  const kpis = document.getElementById('kpis');
  const sign = R.summary.row_delta >= 0 ? '+' : '';
  const kData = [
    {{
      lbl: 'Row Count (Base → Cand)',
      val: fmtInt(R.candidate.row_count),
      note: 'from ' + fmtInt(R.baseline.row_count) + ' (' + sign + fmtInt(R.summary.row_delta) + ', ' + sign + R.summary.signed_row_delta_pct.toFixed(2) + '%)'
    }},
    {{
      lbl: R.key_integrity.keys.length ? 'Key Integrity (' + R.key_integrity.keys.join(', ') + ')' : 'Multiset Row Churn',
      val: R.key_integrity.keys.length ? R.key_integrity.candidate_fanout_ratio.toFixed(3) + '×' : fmtInt(R.summary.drifted_rows),
      note: R.key_integrity.keys.length
        ? fmtInt(R.key_integrity.matched_1to1_keys) + ' 1:1 · ' + fmtInt(R.key_integrity.candidate_duplicate_extra_rows) + ' dup rows · +' + fmtInt(R.key_integrity.added_keys) + '/-' + fmtInt(R.key_integrity.removed_keys)
        : '+' + fmtInt(R.key_integrity.added_keys) + ' added / -' + fmtInt(R.key_integrity.removed_keys) + ' removed'
    }},
    {{
      lbl: 'Columns Identical vs Drifted',
      val: R.summary.columns_identical + ' / ' + (R.summary.columns_identical + R.summary.columns_within_tolerance + R.summary.columns_same_stats + R.summary.columns_drifted),
      note: R.summary.columns_drifted + ' drifted · ' + R.summary.columns_within_tolerance + ' within tolerance · +' + R.summary.columns_added + ' added · -' + R.summary.columns_removed + ' removed · ' + R.summary.columns_type_changed + ' type'
    }},
    {{
      lbl: 'Top Root-Cause Slice',
      val: (R.root_cause_slices && R.root_cause_slices.length) ? R.root_cause_slices[0].share_of_all_drift_pct.toFixed(1) + '%' : 'None',
      note: (R.root_cause_slices && R.root_cause_slices.length)
        ? R.root_cause_slices[0].column + (R.root_cause_slices[0].value_count > 1 ? ' in ' : '=') + R.root_cause_slices[0].value + ' on ' + (R.root_cause_slices[0].target_column || 'rows') + ' (' + R.root_cause_slices[0].lift.toFixed(1) + '× lift)'
        : (R.summary.drifted_rows > 0 ? 'Distributed across population' : '0 drifted rows')
    }}
  ];
  kData.forEach(kd => {{
    const d = el('div', 'kpi');
    d.append(el('div', 'k-lbl', kd.lbl), el('div', 'k-val', kd.val), el('div', 'k-note', kd.note));
    kpis.appendChild(d);
  }});

  // Slices + Violations
  const sBox = document.getElementById('slices-box');
  if (R.root_cause_slices && R.root_cause_slices.length) {{
    R.root_cause_slices.forEach(sl => {{
      const card = el('div', 'slice-row');
      const top = el('div', 'slice-top');
      const slNoun = (sl.kind === 'removed_rows' || sl.kind === 'added_rows') ? (sl.target_column || 'rows') : 'drift';
      top.append(
        el('strong', '', sl.column + (sl.value_count > 1 ? ' in "' : ' = "') + sl.value + '"' + (sl.target_column ? '  →  ' + sl.target_column : '')),
        el('span', '', sl.share_of_all_drift_pct.toFixed(1) + '% of ' + slNoun + ' (' + sl.lift.toFixed(2) + '× lift)')
      );
      const tr = el('div', 'bar-track');
      const fl = el('div', 'bar-fill');
      fl.style.width = Math.min(100, Math.max(2, sl.share_of_all_drift_pct)) + '%';
      tr.appendChild(fl);
      card.append(top, tr);
      sBox.appendChild(card);
    }});
  }}
  const vList = document.getElementById('viol-list');
  if (hasViol) {{
    R.violations.forEach(v => {{
      const li = el('li');
      const cd = el('code', '', v.code);
      li.append(cd, document.createTextNode(' — ' + v.message));
      vList.appendChild(li);
    }});
  }} else {{
    const li = el('li');
    li.style.borderLeftColor = 'var(--pass)';
    li.textContent = 'Zero policy violations triggered under current configuration.';
    vList.appendChild(li);
  }}

  // Tolerance Explorer (aligned with backend PolicyConfig semantics)
  const rngAtol = document.getElementById('rng-atol');
  const rngNull = document.getElementById('rng-null');
  const rngMm = document.getElementById('rng-mm');
  let initIdx = ATOL_STEPS.findIndex(x => x >= (R.policy.atol || 0));
  rngAtol.value = String(initIdx >= 0 ? initIdx : 1);
  rngNull.value = String(Math.min(50, R.policy.max_null_delta_pct === null ? 50 : R.policy.max_null_delta_pct));
  rngMm.value = String(Math.min(20, R.policy.max_mismatched_pct === null ? 20 : R.policy.max_mismatched_pct));

  function updateSimulator() {{
    const stepIdx = Number(rngAtol.value) || 0;
    const simAtol = ATOL_STEPS[stepIdx] || 0;
    const simKey = ATOL_KEYS[stepIdx] || '0';
    const simNull = Number(rngNull.value);
    const simMm = Number(rngMm.value);
    document.getElementById('lbl-atol').textContent = simAtol === 0 ? '0 (exact)' : simAtol.toExponential(0);
    document.getElementById('lbl-null').textContent = '+' + simNull.toFixed(1) + ' pp';
    document.getElementById('lbl-mm').textContent = simMm.toFixed(1) + '%';

    const colBlockers = [];
    const globalBlockers = [];
    const K = R.key_integrity;
    const P = R.policy;

    if (R.schema_diff && R.schema_diff.geoparquet && R.schema_diff.geoparquet.crs_changed) {{
      globalBlockers.push('GeoParquet CRS drift');
    }}
    if (K.keys.length && P.deny_duplicate_keys) {{
      const anyDupOrNull = (K.baseline_duplicate_extra_rows || 0) + (K.baseline_null_key_rows || 0)
        + (K.candidate_duplicate_extra_rows || 0) + (K.candidate_null_key_rows || 0);
      if (anyDupOrNull > 0) globalBlockers.push('duplicate/NULL primary keys');
    }}
    if (K.keys.length && !P.deny_duplicate_keys && (K.excluded_rows_differing_pct || 0) > simMm) {{
      globalBlockers.push('rows with duplicate/NULL keys differ (' + fmtInt(K.excluded_rows_differing) + ')');
    }}
    if (P.max_row_delta_pct !== null && P.max_row_delta_pct !== undefined && R.summary.row_delta_pct > P.max_row_delta_pct) {{
      globalBlockers.push('row count Δ (' + R.summary.row_delta_pct.toFixed(2) + '%)');
    }}
    if (K.keys.length && P.max_key_churn_pct !== null && P.max_key_churn_pct !== undefined && (K.added_keys > 0 || K.removed_keys > 0) && K.key_churn_pct > P.max_key_churn_pct) {{
      globalBlockers.push('key churn (' + K.key_churn_pct.toFixed(2) + '%)');
    }}
    if (!K.keys.length && (R.summary.drifted_rows_pct || 0) > simMm) {{
      globalBlockers.push('keyless multiset drift (' + R.summary.drifted_rows_pct.toFixed(2) + '%)');
    }}

    R.columns.forEach(c => {{
      if (c.status === 'IGNORED') return;
      const isIncompatType = c.type_change_kind === 'incompatible_type_changed' || c.type_change_kind === 'timezone_changed';
      if (c.is_key) {{
        if (isIncompatType) colBlockers.push(c.name + ' (incompatible type)');
        else if (c.type_change_kind && P.deny_type_change) colBlockers.push(c.name + ' (type)');
        return;
      }}
      const reasons = [];
      if (c.status === 'REMOVED' && P.deny_schema_remove) reasons.push('removed');
      if (c.status === 'ADDED' && P.deny_schema_add) reasons.push('added');
      if (isIncompatType) reasons.push('incompatible type');
      else if ((c.status === 'TYPE_CHANGED' || c.type_change_kind) && P.deny_type_change) reasons.push('type');
      if (c.unit_flip && P.deny_unit_flip) reasons.push('unit flip');
      if (P.deny_nan_inf && (c.nan_inf_delta || 0) > 0) reasons.push('NaN/Inf injected');
      if (c.null_delta_pp !== null && c.null_delta_pp !== undefined && c.null_delta_pp > simNull) reasons.push('null Δ');
      if (P.max_zero_delta_pct !== null && P.max_zero_delta_pct !== undefined && c.zero_delta_pp !== null && c.zero_delta_pp > P.max_zero_delta_pct) reasons.push('zero Δ');

      if (K.keys.length) {{
        let effPct = c.mismatched_pct || 0;
        if (c.tol_mismatch_pcts && Object.prototype.hasOwnProperty.call(c.tol_mismatch_pcts, simKey)) {{
          effPct = c.tol_mismatch_pcts[simKey];
        }}
        if (effPct > simMm) reasons.push('value drift (' + effPct.toFixed(2) + '%)');
      }}
      if (reasons.length) colBlockers.push(c.name + ' (' + reasons[0] + ')');
    }});

    const simBox = document.getElementById('sim-result');
    if (colBlockers.length === 0 && globalBlockers.length === 0) {{
      simBox.textContent = 'Simulated Verdict: PASS — all columns and dataset checks clear these tolerances.';
      simBox.style.borderColor = 'var(--pass)';
    }} else {{
      const parts = [];
      if (colBlockers.length) parts.push(colBlockers.length + ' column(s): ' + colBlockers.slice(0, 5).join(', '));
      if (globalBlockers.length) parts.push(globalBlockers.join(', '));
      simBox.textContent = 'Simulated Verdict: BLOCK — ' + parts.join(' · ');
      simBox.style.borderColor = 'var(--accent-line)';
    }}
  }}
  [rngAtol, rngNull, rngMm].forEach(inp => inp.addEventListener('input', updateSimulator));
  updateSimulator();

  // Filterable Column Matrix
  let curFilter = 'all';
  const filters = [
    ['all', 'All (' + R.columns.length + ')'],
    ['drifted', 'Drifted (' + R.columns.filter(c => c.status === 'DRIFTED').length + ')'],
    ['schema', 'Schema / Type (' + R.columns.filter(c => ['ADDED','REMOVED','TYPE_CHANGED'].includes(c.status) || c.type_change_kind).length + ')'],
    ['nulls', 'Null Δ (' + R.columns.filter(c => Math.abs(c.null_delta_pp || 0) > 0).length + ')'],
    ['unit', 'Unit Flips (' + R.columns.filter(c => !!c.unit_flip).length + ')'],
    ['identical', 'Identical (' + R.columns.filter(c => ['IDENTICAL','KEY'].includes(c.status)).length + ')'],
  ];
  const tabsBox = document.getElementById('filter-tabs');
  const searchIn = document.getElementById('col-search');

  function renderTable() {{
    const q = (searchIn.value || '').trim().toLowerCase();
    const tbody = document.getElementById('col-tbody');
    tbody.replaceChildren();
    const rows = R.columns.filter(c => {{
      if (q && !(c.name.toLowerCase().includes(q) || String(c.base_type || '').toLowerCase().includes(q) || String(c.cand_type || '').toLowerCase().includes(q))) return false;
      if (curFilter === 'drifted') return c.status === 'DRIFTED';
      if (curFilter === 'schema') return ['ADDED','REMOVED','TYPE_CHANGED'].includes(c.status) || !!c.type_change_kind;
      if (curFilter === 'nulls') return Math.abs(c.null_delta_pp || 0) > 0;
      if (curFilter === 'unit') return !!c.unit_flip;
      if (curFilter === 'identical') return ['IDENTICAL','KEY'].includes(c.status);
      return true;
    }});
    if (!rows.length) {{
      const tr = el('tr');
      const td = el('td', '', 'No columns match this filter.');
      td.colSpan = 6;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }}
    rows.forEach(c => {{
      const tr = el('tr');
      tr.appendChild(el('td', 'mono', c.name + (c.is_key ? ' [KEY]' : '')));

      const tdSt = el('td');
      const bCls = ['IDENTICAL','KEY','WITHIN_TOLERANCE'].includes(c.status) ? 'badge pass' : (['IGNORED','SAME_STATS'].includes(c.status) ? 'badge warn' : 'badge fail');
      tdSt.appendChild(el('span', bCls, c.status));
      tr.appendChild(tdSt);

      const bt = c.base_type || '—', ct = c.cand_type || '—';
      tr.appendChild(el('td', 'mono', bt === ct ? bt : (bt + ' → ' + ct)));

      const cnt = (n, p) => fmtInt(n) + ' (' + (n > 0 && p < 0.01 ? '<0.01' : (p || 0).toFixed(2)) + '%)';
      let mmTxt = '—';
      if (c.status === 'WITHIN_TOLERANCE') mmTxt = cnt(c.exact_mismatched_rows, c.exact_mismatched_pct) + ' within tolerance';
      else if (c.mismatched_rows !== null && c.mismatched_rows !== undefined) mmTxt = cnt(c.mismatched_rows, c.mismatched_pct);
      if (c.excluded_mismatched_rows) mmTxt += ' + ' + fmtInt(c.excluded_mismatched_rows) + ' in duplicate-key rows';
      tr.appendChild(el('td', 'num', mmTxt));

      const bp = c.baseline_profile, cp = c.candidate_profile;
      let nullTxt = '—';
      if (bp && cp) {{
        let ndVal = c.null_delta_pp || 0;
        if (Math.abs(ndVal) < 0.005) ndVal = 0;
        const sgn = ndVal > 0 ? '+' : '';
        nullTxt = bp.null_pct.toFixed(2) + '% → ' + cp.null_pct.toFixed(2) + '% (' + sgn + ndVal.toFixed(2) + ' pp)';
      }} else if (bp) nullTxt = bp.null_pct.toFixed(2) + '% → —';
      else if (cp) nullTxt = '— → ' + cp.null_pct.toFixed(2) + '%';
      tr.appendChild(el('td', 'num', nullTxt));

      const notes = [];
      if (c.unit_flip) notes.push('UNIT FLIP: ' + c.unit_flip.hint);
      if (c.nan_inf_delta && c.nan_inf_delta > 0) notes.push('+' + fmtInt(c.nan_inf_delta) + ' NaN/Inf');
      if (c.max_abs_delta !== null && c.max_abs_delta !== undefined && (c.mismatched_rows || 0) > 0) {{
        const lbl = (bp && bp.family === 'vector') ? 'max L∞=' : 'max |Δ|=';
        notes.push(lbl + fmtNum(c.max_abs_delta));
      }}
      if (bp && bp.family === 'vector' && bp.min_dim !== undefined && bp.min_dim !== null) {{
        notes.push('dim=' + (bp.min_dim === bp.max_dim ? bp.min_dim : (bp.min_dim + '..' + bp.max_dim)));
      }}
      if (bp && cp && bp.p50 !== undefined && cp.p50 !== undefined && bp.p50 !== null) {{
        notes.push('p50: ' + fmtNum(bp.p50) + ' → ' + fmtNum(cp.p50) + ' · p95: ' + fmtNum(bp.p95) + ' → ' + fmtNum(cp.p95));
      }} else if (c.added_categories && c.added_categories.length) {{
        notes.push('added categories: ' + c.added_categories.join(', '));
      }} else if (c.removed_categories && c.removed_categories.length) {{
        notes.push('dropped categories: ' + c.removed_categories.join(', '));
      }}
      if (c.zero_delta_pp !== null && c.zero_delta_pp !== undefined && Math.abs(c.zero_delta_pp) >= 5.0) {{
        notes.push('zeros: ' + (c.zero_delta_pp > 0 ? '+' : '') + c.zero_delta_pp.toFixed(1) + ' pp');
      }}
      if (c.empty_delta_pp !== null && c.empty_delta_pp !== undefined && Math.abs(c.empty_delta_pp) >= 5.0) {{
        notes.push('empty "": ' + (c.empty_delta_pp > 0 ? '+' : '') + c.empty_delta_pp.toFixed(1) + ' pp');
      }}
      tr.appendChild(el('td', 'mono', notes.join(' · ') || '—'));
      tbody.appendChild(tr);
    }});
  }}

  filters.forEach(([id, label]) => {{
    const btn = el('button', 'tab' + (id === curFilter ? ' active' : ''), label);
    btn.type = 'button';
    btn.addEventListener('click', () => {{
      curFilter = id;
      [...tabsBox.children].forEach(ch => ch.classList.remove('active'));
      btn.classList.add('active');
      renderTable();
    }});
    tabsBox.appendChild(btn);
  }});
  searchIn.addEventListener('input', renderTable);
  renderTable();

  // Sample Mismatches
  const sSec = document.getElementById('samples-sec');
  if (R.sample_mismatches && R.sample_mismatches.length) {{
    const h = el('h2', '', 'Sample Cell-Level Mismatches (' + R.sample_mismatches.length + ')');
    h.style.fontFamily = 'var(--serif)';
    h.style.fontSize = '20px';
    h.style.margin = '0 0 10px';
    const tw = el('div', 'table-wrap');
    const tbl = el('table');
    const thead = el('thead');
    const trh = el('tr');
    ['Primary Key', 'Column', 'Baseline Value', 'Candidate Value'].forEach(t => trh.appendChild(el('th', '', t)));
    thead.appendChild(trh);
    const tb = el('tbody');
    R.sample_mismatches.forEach(sm => {{
      const tr = el('tr');
      tr.append(
        el('td', 'mono', sm.key === null ? 'NULL' : sm.key),
        el('td', 'mono', sm.column),
        el('td', 'mono', sm.baseline === null ? 'NULL' : sm.baseline),
        el('td', 'mono', sm.candidate === null ? 'NULL' : sm.candidate)
      );
      tb.appendChild(tr);
    }});
    tbl.append(thead, tb);
    tw.appendChild(tbl);
    sSec.append(h, tw);
  }}

  document.getElementById('receipt-box').textContent =
    'Deterministic Verification Receipt (' + R.receipt.schema + ') · receipt_sha256=' + R.receipt.receipt_sha256 +
    ' · Verify offline: parqdiff verify-receipt <receipt.json>';
}})();
</script>
</body>
</html>
"""
