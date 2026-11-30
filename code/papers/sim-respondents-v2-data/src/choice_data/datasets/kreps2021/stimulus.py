"""Verbatim stimulus and option reconstruction for Vaccines 2021 (Kreps et al. 2021) (`kreps2021`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `kreps2021` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/kreps2021/stimulus.py.")
