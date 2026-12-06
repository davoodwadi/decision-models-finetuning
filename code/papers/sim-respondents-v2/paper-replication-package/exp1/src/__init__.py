"""Training and evaluation code of Experiment 1."""

from __future__ import annotations

from pathlib import Path
import sys

EXP1_DIR = Path(__file__).resolve().parents[1]
PACKAGE_DIR = EXP1_DIR.parent

# `src.*` and `data.*` are imported from exp1/, `models.*` from the package root, and `kev` from the bundled, modified copy
# (environment/kev, installed by environment/install_kev.sh).
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))
if (PACKAGE_DIR / "models").is_dir() and str(PACKAGE_DIR) not in sys.path:
    sys.path.append(str(PACKAGE_DIR))
