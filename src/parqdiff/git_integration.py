"""Local Git textconv & diff driver integration (`git diff *.parquet`)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess  # nosec B404
import sys

import duckdb

from .policy import ParqDiffConfigError
from .reports import atomic_write_text

_ATTR_LINES = (
    "*.parquet diff=parqdiff",
    "*.pq diff=parqdiff",
    "*.geoparquet diff=parqdiff",
)
# Raise this when the text printed by `parqdiff textconv` changes.
_TEXTCONV_FORMAT = 2
_UNSAFE_SHELL_CHARS = frozenset({'"', "'", "$", "`", "\\", "\n", "\r", "\x00", ";", "&", "|"})


def _validate_safe_exec_path(exe_posix: str) -> None:
    if any(ch in exe_posix for ch in _UNSAFE_SHELL_CHARS):
        raise ParqDiffConfigError(
            f"Refusing executable path containing shell metacharacters for git textconv: {exe_posix!r}"
        )


def install_git_diff(
    repo_dir: str | Path = ".",
    *,
    use_gitattributes: bool = False,
) -> dict[str, str]:
    """Configure repo-local Git diff driver so `git diff file.parquet` prints semantic diffs."""
    git_bin = shutil.which("git")
    if not git_bin:
        raise ParqDiffConfigError("`git` executable not found on PATH")

    root_p = Path(repo_dir).resolve()
    proc = subprocess.run(  # nosec B603
        [git_bin, "-C", str(root_p), "rev-parse", "--show-toplevel", "--git-dir"],
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if proc.returncode != 0:
        raise ParqDiffConfigError(
            f"Not inside a Git repository ({root_p}): {proc.stderr.strip()}"
        )
    out_lines = [ln.rstrip("\r\n") for ln in proc.stdout.splitlines() if ln.rstrip("\r\n")]
    if len(out_lines) < 2:
        raise ParqDiffConfigError("Could not determine Git top-level and git-dir")
    top_level = Path(out_lines[0]).resolve()
    git_dir = (root_p / out_lines[1]).resolve()

    py_abspath = os.path.abspath(sys.executable)
    venv_parqdiff = Path(py_abspath).parent / ("parqdiff.exe" if os.name == "nt" else "parqdiff")
    if venv_parqdiff.is_file():
        bin_posix = venv_parqdiff.as_posix()
        _validate_safe_exec_path(bin_posix)
        textconv_cmd = f'"{bin_posix}" textconv'
    elif shutil.which("parqdiff"):
        textconv_cmd = "parqdiff textconv"
    else:
        py_posix = py_abspath.replace("\\", "/")
        _validate_safe_exec_path(py_posix)
        textconv_cmd = f'"{py_posix}" -m parqdiff.cli textconv'
    # git caches textconv output until this command changes. The content digest also depends on
    # DuckDB's hash function, so its version is part of the key.
    textconv_cmd += f" --cache-key {_TEXTCONV_FORMAT}-{duckdb.__version__}"

    for cfg_key, cfg_val in (
        ("diff.parqdiff.textconv", textconv_cmd),
        ("diff.parqdiff.cachetextconv", "true"),
        ("diff.parqdiff.binary", "true"),
    ):
        c_proc = subprocess.run(  # nosec B603
            [git_bin, "-C", str(top_level), "config", "--local", cfg_key, cfg_val],
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
        )
        if c_proc.returncode != 0:
            raise ParqDiffConfigError(
                f"Failed to set local git config {cfg_key}: {c_proc.stderr.strip()}"
            )

    allowed_root = top_level if use_gitattributes else git_dir
    attr_target = (
        top_level / ".gitattributes"
        if use_gitattributes
        else git_dir / "info" / "attributes"
    )
    if attr_target.parent.is_symlink() or attr_target.is_symlink():
        raise ParqDiffConfigError(
            f"Refusing to write Git attributes through symlink: {attr_target}"
        )
    attr_target.parent.mkdir(parents=True, exist_ok=True)
    if not attr_target.parent.resolve().is_relative_to(allowed_root):
        raise ParqDiffConfigError(
            f"Attributes target {attr_target} escapes repository boundary {allowed_root}"
        )

    existing_lines: list[str] = []
    if attr_target.is_file():
        existing_lines = attr_target.read_text(encoding="utf-8").splitlines()

    existing_set = {ln.strip() for ln in existing_lines}
    added = [ln for ln in _ATTR_LINES if ln not in existing_set]
    if added:
        updated = existing_lines + ([""] if existing_lines and existing_lines[-1] else []) + added
        atomic_write_text(attr_target, "\n".join(updated) + "\n")

    return {
        "repo_root": str(top_level),
        "attributes_file": str(attr_target),
        "textconv": textconv_cmd,
    }
