"""parqdiff — Zero-server semantic diff, root-cause slice attribution & CI gate for Parquet."""

from __future__ import annotations

from .engine import TOOL_VERSION, assert_no_drift, compare, profile_dataset
from .git_integration import install_git_diff
from .jupyter import load_ipython_extension
from .policy import (
    DiffViolationError,
    ParqDiffConfigError,
    ParqDiffError,
    PolicyConfig,
    load_policy_toml,
)
from .receipt import verify_receipt_dict, verify_receipt_file

__version__ = TOOL_VERSION
profile = profile_dataset

__all__ = [
    "__version__",
    "DiffViolationError",
    "ParqDiffConfigError",
    "ParqDiffError",
    "PolicyConfig",
    "assert_no_drift",
    "compare",
    "install_git_diff",
    "load_ipython_extension",
    "load_policy_toml",
    "profile",
    "profile_dataset",
    "verify_receipt_dict",
    "verify_receipt_file",
]
