"""Render publication-grade @2x screenshots of the HTML report, CLI, git diff, and Jupyter card."""

from __future__ import annotations

import html
from pathlib import Path
import shutil
import subprocess
import tempfile

from parqdiff.demo import generate_demo_files, run_demo
from parqdiff.git_integration import install_git_diff
from parqdiff.jupyter import _render_notebook_card
from parqdiff.reports import render_terminal


def _find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    raise RuntimeError("Google Chrome / Chromium not found for screenshot rendering")


def _capture(chrome: str, html_file: Path, png_out: Path, width: int, height: int) -> None:
    png_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={width},{height}",
        f"--screenshot={png_out}",
        html_file.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _render_terminal_html(title: str, prompt_cmd: str, output_text: str, *, colorize_diff: bool = False) -> str:
    if colorize_diff:
        html_lines: list[str] = []
        for raw in output_text.splitlines():
            esc = html.escape(raw)
            if raw.startswith("+++") or raw.startswith("---") or raw.startswith("diff --git") or raw.startswith("index "):
                html_lines.append(f'<span style="color:#9c9a92;font-weight:600;">{esc}</span>')
            elif raw.startswith("@@"):
                html_lines.append(f'<span style="color:#4385be;">{esc}</span>')
            elif raw.startswith("+"):
                html_lines.append(f'<span style="color:#879a39;">{esc}</span>')
            elif raw.startswith("-"):
                html_lines.append(f'<span style="color:#d14d41;">{esc}</span>')
            else:
                html_lines.append(esc)
        body = "\n".join(html_lines)
    else:
        body = html.escape(output_text)

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  body {{ margin: 0; background: #fffcf0; padding: 22px; font-family: ui-monospace, 'SF Mono', Menlo, monospace; }}
  .win {{ background: #171615; color: #f2f0e5; border-radius: 10px; overflow: hidden;
          border: 1px solid #343331; box-shadow: 0 18px 40px -12px rgba(16,15,15,0.28); }}
  .bar {{ background: #242321; padding: 10px 14px; display: flex; align-items: center; gap: 7px;
          border-bottom: 1px solid #343331; font-size: 12px; color: #9c9a92; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .d1 {{ background: #af3029; }} .d2 {{ background: #ad8301; }} .d3 {{ background: #66800b; }}
  .title {{ margin-left: 8px; }}
  pre {{ margin: 0; padding: 16px 18px; font-size: 11.7px; line-height: 1.44; white-space: pre-wrap; color: #f2f0e5; }}
</style></head><body>
  <div class="win">
    <div class="bar"><span class="dot d1"></span><span class="dot d2"></span><span class="dot d3"></span>
      <span class="title">{html.escape(title)}</span></div>
    <pre>$ {html.escape(prompt_cmd)}

{body}</pre>
  </div>
</body></html>"""


def _render_notebook_html(jupyter_card: str) -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
  body {{ margin: 0; background: #f2f0e5; padding: 24px;
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #100f0f; }}
  .nb {{ max-width: 1040px; margin: 0 auto; background: #fffcf0; border: 1px solid #dad8ce;
         border-radius: 8px; padding: 20px 24px; box-shadow: 0 14px 32px -12px rgba(16,15,15,0.14); }}
  .nb-hdr {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #e6e4d9;
             padding-bottom: 10px; margin-bottom: 16px; font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: #6f6e69; }}
  .cell {{ display: grid; grid-template-columns: 62px 1fr; gap: 10px; margin-bottom: 14px; align-items: start; }}
  .prompt {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: #6f6e69; text-align: right; padding-top: 8px; }}
  .code {{ background: #f2f0e5; border: 1px solid #dad8ce; border-left: 3px solid #af3029; border-radius: 4px;
           padding: 10px 12px; font-family: ui-monospace, Menlo, monospace; font-size: 12.5px; line-height: 1.5; white-space: pre; }}
  .kw {{ color: #af3029; font-weight: 600; }}
  .cm {{ color: #6f6e69; }}
  .out {{ padding-top: 2px; }}
</style></head><body>
  <div class="nb">
    <div class="nb-hdr"><span>feature_parity_check.ipynb · JupyterLab</span><span>Python 3.12 · parqdiff extension</span></div>
    <div class="cell">
      <div class="prompt">In [1]:</div>
      <div class="code"><span class="kw">%load_ext</span> parqdiff</div>
    </div>
    <div class="cell">
      <div class="prompt">In [2]:</div>
      <div class="code"><span class="cm"># Diff local Parquet files or in-memory pandas / polars / pyarrow DataFrames directly:</span>
<span class="kw">%parqdiff</span> prod_features.parquet candidate_features.parquet --key user_id --atol 1e-6 --max-null-delta-pct 1.0</div>
    </div>
    <div class="cell">
      <div class="prompt">Out [2]:</div>
      <div class="out">{jupyter_card}</div>
    </div>
  </div>
</body></html>"""


def _capture_real_git_diff_output(tmp_path: Path) -> str:
    repo = tmp_path / "demo-repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Systems in Production"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "hello@systemsinproduction.dev"], check=True)

    data_dir = tmp_path / "gen"
    base_p, cand_p = generate_demo_files(data_dir)
    target = repo / "data" / "features.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base_p, target)
    subprocess.run(["git", "-C", str(repo), "add", "data/features.parquet"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "baseline features"], check=True, capture_output=True)

    install_git_diff(repo)
    shutil.copyfile(cand_p, target)
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "data/features.parquet"],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    chrome = _find_chrome()

    docs_index = repo_root / "docs" / "index.html"
    if not docs_index.is_file():
        raise RuntimeError("Run scripts/build_demo_site.py first to generate docs/index.html")

    # 1. Interactive Flexoki HTML Report screenshot
    _capture(chrome, docs_index, assets_dir / "parqdiff-report.png", width=1360, height=1220)

    with tempfile.TemporaryDirectory(prefix="pq-shots-") as tmp:
        tmp_path = Path(tmp)
        report, _ = run_demo(tmp_path / "demo_data")
        report["elapsed_ms"] = 18.4

        # 2. Terminal CLI screenshot
        cli_text = render_terminal(report).strip()
        cli_html = tmp_path / "cli.html"
        cli_html.write_text(
            _render_terminal_html(
                "zsh — parqdiff prod_features.parquet candidate_features.parquet --key user_id --atol 1e-6 --check",
                "parqdiff prod_features.parquet candidate_features.parquet --key user_id --atol 1e-6 --check",
                cli_text,
            ),
            encoding="utf-8",
        )
        _capture(chrome, cli_html, assets_dir / "parqdiff-cli.png", width=1190, height=705)

        # 3. Real `git diff *.parquet` terminal screenshot
        git_diff_out = _capture_real_git_diff_output(tmp_path).strip()
        git_html = tmp_path / "gitdiff.html"
        git_html.write_text(
            _render_terminal_html(
                "zsh — git diff data/features.parquet (after `parqdiff install-git`)",
                "git diff data/features.parquet",
                git_diff_out,
                colorize_diff=True,
            ),
            encoding="utf-8",
        )
        _capture(chrome, git_html, assets_dir / "parqdiff-gitdiff.png", width=1140, height=690)

        # 4. Jupyter Notebook inline card screenshot
        nb_html = tmp_path / "notebook.html"
        nb_html.write_text(_render_notebook_html(_render_notebook_card(report)), encoding="utf-8")
        _capture(chrome, nb_html, assets_dir / "parqdiff-notebook.png", width=1080, height=580)

    for p in sorted(assets_dir.glob("*.png")):
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
