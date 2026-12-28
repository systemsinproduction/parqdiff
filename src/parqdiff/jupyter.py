"""Zero-dependency IPython / Jupyter magic (`%load_ext parqdiff` -> `%parqdiff a.parquet b.parquet`)."""

from __future__ import annotations

import html
from pathlib import Path
import shlex
import sys
from typing import Any

from .cli import build_policy_from_args, create_compare_argparser
from .engine import compare
from .io_sandbox import is_dataframe_like
from .policy import ParqDiffConfigError
from .slices import slice_operator


def _render_notebook_card(report: dict[str, Any]) -> str:
    b = report["baseline"]
    c = report["candidate"]
    s = report["summary"]
    k = report["key_integrity"]
    has_viol = bool(report.get("violations"))
    border = "#af3029" if has_viol else "#66800b"
    badge_bg = "rgba(175,48,41,0.10)" if has_viol else "rgba(102,128,11,0.12)"
    badge_fg = "#af3029" if has_viol else "#66800b"
    verdict = html.escape(str(report["verdict"]))

    slice_html = ""
    if report.get("root_cause_slices"):
        sl = report["root_cause_slices"][0]
        kind = sl.get("kind", "value_drift")
        if kind in ("removed_rows", "added_rows"):
            tgt_label = f" ({html.escape(str(sl.get('target_column') or kind))})"
            noun = html.escape(str(sl.get("target_column") or kind))
        else:
            tgt_label = (
                f" on <code>{html.escape(str(sl['target_column']))}</code>"
                if sl.get("target_column")
                else ""
            )
            noun = "drifted rows"
        slice_html = (
            f'<div style="margin-top:8px;padding:7px 10px;background:#fffcf0;border:1px solid #dad8ce;border-radius:4px;font-size:12.5px;">'
            f"<strong>Root-cause slice{tgt_label}:</strong> <code>{html.escape(str(sl['column']))} {slice_operator(sl)} {html.escape(repr(sl['value']))}</code> "
            f"holds <strong>{sl['share_of_all_drift_pct']:.1f}%</strong> of {noun} ({sl['lift']:.2f}&times; lift)"
            f"</div>"
        )

    rows_html = ""
    changed = [
        col
        for col in report["columns"]
        if col["status"] in ("DRIFTED", "ADDED", "REMOVED", "TYPE_CHANGED")
    ][:10]
    if changed:
        trs = []
        for col in changed:
            cname = html.escape(str(col["name"]))
            st = html.escape(str(col["status"]))
            bt = html.escape(str(col.get("base_type") or "—"))
            ct = html.escape(str(col.get("cand_type") or "—"))
            t_str = bt if bt == ct else f"{bt} &rarr; {ct}"
            mm = (
                f"{col['mismatched_rows']:,} ({col['mismatched_pct']:.2f}%)"
                if col.get("mismatched_rows") is not None
                else "—"
            )
            nd = col.get("null_delta_pp")
            if nd is not None and abs(nd) < 0.005:
                nd = 0.0
            nd_s = f"{'+' if (nd or 0) > 0 else ''}{nd:.2f} pp" if nd is not None else "—"
            trs.append(
                f"<tr><td style='padding:4px 8px;border-top:1px solid #e6e4d9;'><code>{cname}</code></td>"
                f"<td style='padding:4px 8px;border-top:1px solid #e6e4d9;'>{st}</td>"
                f"<td style='padding:4px 8px;border-top:1px solid #e6e4d9;'><code>{t_str}</code></td>"
                f"<td style='padding:4px 8px;border-top:1px solid #e6e4d9;text-align:right;'>{mm}</td>"
                f"<td style='padding:4px 8px;border-top:1px solid #e6e4d9;text-align:right;'>{nd_s}</td></tr>"
            )
        rows_html = (
            "<table style='width:100%;border-collapse:collapse;margin-top:10px;font-size:12.5px;background:#fffcf0;border:1px solid #dad8ce;'>"
            "<thead><tr style='background:#f2f0e5;text-align:left;'>"
            "<th style='padding:5px 8px;'>Column</th><th style='padding:5px 8px;'>Status</th>"
            "<th style='padding:5px 8px;'>Type</th><th style='padding:5px 8px;text-align:right;'>Mismatched</th>"
            "<th style='padding:5px 8px;text-align:right;'>Null &Delta;</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table>"
        )

    fanout_str = (
        f" · key fan-out <code>{k['candidate_fanout_ratio']:.3f}x</code>"
        if k.get("keys")
        else ""
    )
    return (
        f"<div style='font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;background:#f2f0e5;"
        f"color:#100f0f;border:1px solid #dad8ce;border-left:4px solid {border};border-radius:0 6px 6px 0;"
        f"padding:12px 15px;margin:6px 0;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"<div><strong>parqdiff</strong> · <code>{html.escape(b['display_name'])}</code> &rarr; "
        f"<code>{html.escape(c['display_name'])}</code></div>"
        f"<span style='font-family:monospace;font-size:11.5px;font-weight:600;padding:2px 8px;border-radius:999px;"
        f"background:{badge_bg};color:{badge_fg};'>{verdict}</span></div>"
        f"<div style='font-family:monospace;font-size:12px;color:#403e3c;margin-top:6px;'>"
        f"Rows: {b['row_count']:,} &rarr; {c['row_count']:,} ({'+' if s['row_delta'] >= 0 else ''}{s['row_delta']:,}) · "
        f"Identical cols: {s['columns_identical']} · Drifted: {s['columns_drifted']} · "
        f"Schema +{s['columns_added']}/-{s['columns_removed']}{fanout_str} · {report['elapsed_ms']:.1f} ms</div>"
        f"{slice_html}{rows_html}</div>"
    )


def _resolve_magic_arg(raw_arg: str, user_ns: dict[str, Any]) -> Any:
    """Resolve a Jupyter `%parqdiff` positional arg to a DataFrame variable in user_ns or file path."""
    try:
        path_exists = Path(raw_arg).expanduser().exists()
    except OSError:
        path_exists = False
    if not path_exists and raw_arg in user_ns:
        obj = user_ns[raw_arg]
        if is_dataframe_like(obj):
            return obj
    return raw_arg


def load_ipython_extension(ipython: Any) -> None:
    """Register `%parqdiff` line magic in IPython / Jupyter without requiring IPython at install time."""

    def _parqdiff_magic(line: str) -> dict[str, Any] | None:
        try:
            tokens = shlex.split(line)
            parser = create_compare_argparser(prog="%parqdiff")
            ns = parser.parse_args(tokens)
            pol = build_policy_from_args(ns)
            user_ns = getattr(ipython, "user_ns", None) or {}
            base_arg = _resolve_magic_arg(ns.baseline, user_ns)
            cand_arg = _resolve_magic_arg(ns.candidate, user_ns)
            rep = compare(base_arg, cand_arg, policy=pol)
        except SystemExit:
            return None
        except ParqDiffConfigError as exc:
            sys.stderr.write(f"%parqdiff error: {exc}\n")
            return None
        try:
            from IPython.display import HTML, display  # type: ignore[import-not-found]

            display(HTML(_render_notebook_card(rep)))
        except ImportError:
            pass
        return rep

    ipython.register_magic_function(_parqdiff_magic, magic_kind="line", magic_name="parqdiff")
