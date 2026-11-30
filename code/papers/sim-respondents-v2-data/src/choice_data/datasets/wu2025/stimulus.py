"""Verbatim stimulus and option reconstruction for Electricity (Wu et al. 2025) (`wu2025`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `wu2025` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/wu2025/stimulus.py.")
