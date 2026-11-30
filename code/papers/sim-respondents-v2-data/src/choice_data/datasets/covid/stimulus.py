"""Verbatim stimulus and option reconstruction for Vaccines 2020 (Kreps et al. 2020) (`covid`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `covid` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/covid/stimulus.py.")
