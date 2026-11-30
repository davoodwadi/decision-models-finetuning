"""Self-contained Experiment 1 training and evaluation package (`sim-respondents-v2/exp1`)."""

from __future__ import annotations

from pathlib import Path
import sys

EXP1_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = EXP1_DIR / "vendor"

# 1. Always place EXP1_DIR first so `src.*` and `data.*` resolve strictly from this experiment
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

# 2. Prefer this experiment's vendored `kev/` and `models/` snapshot whenever present (e.g. on HPC clusters),
#    so a shared cluster venv or another experiment's code tree can never leak into Experiment 1.
if VENDOR_DIR.is_dir():
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(1, str(VENDOR_DIR))
else:
    # Local monorepo fallback when running directly inside `code/papers/sim-respondents-v2/exp1/`
    if len(EXP1_DIR.parents) >= 3:
        code_dir = EXP1_DIR.parents[2]
        if (code_dir / "models").is_dir() and str(code_dir) not in sys.path:
            sys.path.append(str(code_dir))
        if (code_dir / "kev" / "kev").is_dir() and str(code_dir / "kev") not in sys.path:
            sys.path.append(str(code_dir / "kev"))
