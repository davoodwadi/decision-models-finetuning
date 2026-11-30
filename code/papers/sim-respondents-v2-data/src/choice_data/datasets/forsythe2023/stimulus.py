"""Verbatim stimulus and option reconstruction for EV adoption (Forsythe et al. 2023) (`forsythe2023`)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_archive(raw_dir: Path) -> pd.DataFrame:
    """Read raw source files for `forsythe2023` from `raw_dir` without extracting PII columns."""
    raise NotImplementedError("TODO: Migrate stimulus loader from code/data/Forsythe2023/stimulus.py.")
