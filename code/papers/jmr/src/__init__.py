"""Self-contained training and evaluation package for the jmr paper (`code/papers/jmr`).

Structure, names and conventions follow `code/papers/sim-respondents-v2/exp1/src/`.
"""

from __future__ import annotations

from pathlib import Path
import sys

PAPER_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = PAPER_DIR / "vendor"

# 1. Always place PAPER_DIR first so `src.*` and `data.*` resolve strictly from this paper
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

# 2. Prefer this paper's vendored `kev/` and `models/` snapshot whenever present (e.g. on HPC clusters),
#    so a shared cluster venv or another paper's code tree can never leak into this paper.
if VENDOR_DIR.is_dir():
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(1, str(VENDOR_DIR))
else:
    # Local monorepo fallback: code/papers/jmr -> code
    if len(PAPER_DIR.parents) >= 2:
        code_dir = PAPER_DIR.parents[1]
        if (code_dir / "models").is_dir() and str(code_dir) not in sys.path:
            sys.path.append(str(code_dir))
        if (code_dir / "kev" / "kev").is_dir() and str(code_dir / "kev") not in sys.path:
            sys.path.append(str(code_dir / "kev"))
