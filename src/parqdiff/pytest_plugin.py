"""Auto-registered pytest11 plugin providing the `parqdiff` regression assertion fixture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from .engine import assert_no_drift, compare, profile_dataset
from .policy import PolicyConfig


class ParqDiffHelper:
    """Fixture helper exposed to pytest tests via `def test_pipeline(parqdiff):`."""

    @staticmethod
    def compare(
        baseline: str | Path,
        candidate: str | Path,
        policy: PolicyConfig | None = None,
    ) -> dict[str, Any]:
        return compare(baseline, candidate, policy=policy)

    @staticmethod
    def profile(dataset: str | Path, *, redact_samples: bool = False) -> dict[str, Any]:
        return profile_dataset(dataset, redact_samples=redact_samples)

    @staticmethod
    def assert_no_drift(
        baseline: str | Path,
        candidate: str | Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return assert_no_drift(baseline, candidate, **kwargs)


@pytest.fixture
def parqdiff() -> ParqDiffHelper:
    """Provide semantic Parquet/CSV/JSONL/DuckDB regression assertions in pytest."""
    return ParqDiffHelper()
