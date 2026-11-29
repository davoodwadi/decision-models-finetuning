"""Self-contained Experiment 1 training and evaluation package (`sim-respondents-v2/exp1`)."""

from __future__ import annotations

from pathlib import Path
import sys

EXP1_DIR = Path(__file__).resolve().parents[1]
CODE_DIR = EXP1_DIR.parents[2]

if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))
if str(CODE_DIR) not in sys.path:
    sys.path.append(str(CODE_DIR))
if str(CODE_DIR / "kev") not in sys.path:
    sys.path.append(str(CODE_DIR / "kev"))
