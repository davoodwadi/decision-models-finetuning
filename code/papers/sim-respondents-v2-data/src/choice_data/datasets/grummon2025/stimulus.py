"""Verbatim stimulus and option reconstruction for Food labels (Grummon et al. 2025) (`grummon2025`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `grummon2025` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/nutrition/grummon2025/stimulus.py.")
