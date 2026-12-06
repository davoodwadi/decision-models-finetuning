"""Monitoring, diagnostics, and plotting of Experiment 1 runs on the CPU.

The module reads the run records written atomically during training (`run.json`, `steps.csv`, `val_history.csv`,
and `test_best/metrics.csv`). It applies equally to runs in progress (`status="running"`), interrupted runs, and
finished runs, and it neither imports PyTorch nor uses a GPU.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import pickle
import subprocess
import time

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from data.persona_spec import DEFAULT_SPEC_PATH

from src.cache import file_sha256
from src.display import BEST_CELL_STYLE, BEST_ROW_STYLE, VALIDATION_PANELS, format_duration
from src.ols import METRIC_NAMES

# The 3 by 3 design of Experiment 1, model size by training regime (see training-setup-model-size-regime.md)
MODEL_SIZE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("0.8b", "KEV-0.8B", "jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f"),
    ("4b", "KEV-4B", "jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52"),
    ("9b", "KEV-9B", "jaredpalmer/kev-9b@db029f08b290afd9fee4aa4bbcd9ae48602d1eb0"),
)

REGIME_SPECS: tuple[tuple[str, str], ...] = (
    ("electricity", "Electricity"),
    ("drones", "Drones"),
    ("drones-electricity", "Drones + Electricity"),
)

HELD_OUT_TEST_DATASETS: tuple[str, ...] = ("grummon2025", "kantorowicz2026", "magistro2025", "covid")

# All published KEV checkpoints use LoRA rank 16 with alpha 32 (adapter_config.json)
SHIPPED_LORA_RANK = 16
SHIPPED_LORA_ALPHA = 32

# Cross-entropy of a uniform choice (ln(K)), used for the chance-normalized validation metrics
NULL_CE_BY_DATASET: dict[str, float] = {
    "kriner2026": math.log(2.0),
    "forsythe2023": math.log(3.0),
}

REGIME_COLORS: dict[str, str] = {
    "electricity": "#1f77b4",
    "drones": "#ff7f0e",
    "drones-electricity": "#2ca02c",
}

SIZE_COLORS: dict[str, str] = {
    "0.8b": "#1f77b4",
    "4b": "#ff7f0e",
    "9b": "#2ca02c",
}

VALIDATOR_COLORS: dict[str, str] = {
    "kriner2026": "#1f77b4",
    "forsythe2023": "#ff7f0e",
}


@dataclass(frozen=True)
class RunSpec:
    """Identifier of one cell of the design of Experiment 1 (model size by training regime)."""

    size_slug: str
    size_label: str
    regime_slug: str
    regime_label: str
    run_name: str
    base_checkpoint: str


EXPECTED_RUN_SPECS: tuple[RunSpec, ...] = tuple(
    RunSpec(
        size_slug=size_slug,
        size_label=size_label,
        regime_slug=regime_slug,
        regime_label=regime_label,
        run_name=f"kev-{size_slug}-{regime_slug}",
        base_checkpoint=base_checkpoint,
    )
    for size_slug, size_label, base_checkpoint in MODEL_SIZE_SPECS
    for regime_slug, regime_label in REGIME_SPECS
)

_SIZE_LOOKUP: dict[str, tuple[str, str]] = {
    size_slug: (size_label, base_checkpoint) for size_slug, size_label, base_checkpoint in MODEL_SIZE_SPECS
}
_BASE_TO_SIZE: dict[str, str] = {
    base_checkpoint: size_slug for size_slug, _size_label, base_checkpoint in MODEL_SIZE_SPECS
}
_REGIME_LOOKUP: dict[str, str] = dict(REGIME_SPECS)


@dataclass
class RunSnapshot:
    """State of one Experiment 1 run folder at a given time (missing, running, interrupted, or finished), read on the CPU."""

    size_slug: str
    size_label: str
    regime_slug: str
    regime_label: str
    run_name: str
    run_dir: Path
    base_checkpoint: str
    exists: bool
    status: str
    created: str | None
    steps_per_epoch: int | None
    total_steps: int | None
    current_step: int
    current_epoch: int
    progress_pct: float
    eta_sec: float | None
    validator_names: tuple[str, ...]
    best_metric: str | None
    best_mode: str | None
    best_step: int | None
    best_value: float | None
    best_row: dict[str, float] | None
    latest_row: dict[str, float] | None
    step_df: pd.DataFrame
    val_df: pd.DataFrame
    test_metrics_df: pd.DataFrame | None
    nan_count: int
    inf_count: int
    recent_grad_norm_median: float | None
    recent_grad_norm_max: float | None
    median_step_ms: float | None
    has_best_ckpt: bool
    has_last_ckpt: bool
    has_test_best: bool
    last_update_age_sec: float | None


def resolve_exp1_dir(start: Path | None = None) -> Path:
    """Search upward from `start` (by default, the working directory) for the `exp1/` folder that contains `src/` and `data/`."""
    current = (Path.cwd() if start is None else Path(start)).resolve()
    while not ((current / "src").is_dir() and (current / "data").is_dir()):
        if current.parent == current:
            raise FileNotFoundError(
                f"Could not find exp1 root (containing src/ and data/) above {(Path.cwd() if start is None else Path(start)).resolve()}"
            )
        current = current.parent
    return current


def _compute_step_budget(identity: Mapping[str, object]) -> tuple[int, int]:
    """Compute `(steps_per_epoch, total_steps)` from the fixed `identity` block of `run.json`."""
    config = identity["config"]
    train_items = identity["train_items"]
    sample_sizes = config["sample_size_by_dataset"]
    train_datasets = config["train_datasets"]
    epochs = int(config["epochs"])

    steps_per_epoch = 0
    for dataset_name in train_datasets:
        n_items = int(train_items[dataset_name]["items"])
        batch_items = int(sample_sizes[dataset_name])
        if batch_items <= 0:
            raise ValueError(f"sample_size_by_dataset[{dataset_name!r}] must be positive, got {batch_items!r}")
        steps_per_epoch += math.ceil(n_items / batch_items)
    return steps_per_epoch, steps_per_epoch * epochs


def _select_best_row(
    val_df: pd.DataFrame,
    best_metric: str,
    best_mode: str,
) -> tuple[int | None, float | None, dict[str, float] | None]:
    """Return `(best_step, best_value, best_row_dict)` from `val_df` under the configured selection rule."""
    if val_df.empty:
        return None, None, None
    if best_metric not in val_df.columns:
        raise KeyError(f"Selection metric {best_metric!r} missing from val_history.csv columns: {list(val_df.columns)}")
    finite_mask = np.isfinite(val_df[best_metric].to_numpy(dtype=float))
    if not finite_mask.any():
        return None, None, None
    finite_df = val_df.loc[finite_mask]
    if best_mode == "min":
        best_idx = finite_df[best_metric].idxmin()
    elif best_mode == "max":
        best_idx = finite_df[best_metric].idxmax()
    else:
        raise ValueError(f"Unsupported best_mode {best_mode!r}; expected 'min' or 'max'")
    row = finite_df.loc[best_idx]
    return int(row["step"]), float(row[best_metric]), row.to_dict()


def _estimate_eta_sec(
    status: str,
    current_step: int,
    total_steps: int,
    step_df: pd.DataFrame,
    val_df: pd.DataFrame,
    validator_names: tuple[str, ...],
    eval_every_by_validator: Mapping[str, int],
) -> float | None:
    """Estimate the remaining time in seconds, for training and validation, of a running job."""
    if status == "finished" or current_step >= total_steps:
        return 0.0
    remaining_steps = total_steps - current_step
    if remaining_steps <= 0:
        return 0.0

    # Use the observed time per step from steps.csv and the observed validation time from val_history.csv where available
    if not step_df.empty and "step_ms" in step_df.columns:
        recent_step_ms = float(step_df["step_ms"].tail(256).median())
        train_rem_sec = (recent_step_ms / 1000.0) * remaining_steps
    elif len(val_df) >= 2 and "train_elapsed_sec" in val_df.columns:
        delta_steps = val_df["step"].diff().iloc[1:]
        delta_sec = val_df["train_elapsed_sec"].diff().iloc[1:]
        valid = (delta_steps > 0) & (delta_sec > 0)
        if not valid.any():
            return None
        sec_per_step = float((delta_sec[valid] / delta_steps[valid]).median())
        train_rem_sec = sec_per_step * remaining_steps
    else:
        return None

    eval_rem_sec = 0.0
    for validator_name in validator_names:
        wall_col = f"{validator_name}/eval_wall_sec"
        if wall_col in val_df.columns and not val_df[wall_col].dropna().empty:
            per_eval_sec = float(val_df[wall_col].dropna().median())
            cadence = int(eval_every_by_validator[validator_name])
            remaining_evals = sum(
                1 for step in range(current_step + 1, total_steps + 1) if step % cadence == 0 or step == total_steps
            )
            eval_rem_sec += per_eval_sec * remaining_evals
    return train_rem_sec + eval_rem_sec


def _latest_mtime_age_sec(paths: Sequence[Path], now: float) -> float | None:
    """Return the time in seconds since the most recent modification among the existing files in `paths`."""
    mtimes = [path.stat().st_mtime for path in paths if path.is_file()]
    if not mtimes:
        return None
    return max(0.0, now - max(mtimes))


def inspect_run(
    run_dir: Path,
    *,
    spec: RunSpec | None = None,
    now: float | None = None,
) -> RunSnapshot:
    """Inspect one run folder of Experiment 1 on the CPU and return a `RunSnapshot`."""
    run_path = Path(run_dir)
    current_time = time.time() if now is None else now
    run_json_path = run_path / "run.json"

    if not run_json_path.is_file():
        if spec is None:
            raise FileNotFoundError(f"Expected run.json in {run_path}")
        return RunSnapshot(
            size_slug=spec.size_slug,
            size_label=spec.size_label,
            regime_slug=spec.regime_slug,
            regime_label=spec.regime_label,
            run_name=spec.run_name,
            run_dir=run_path,
            base_checkpoint=spec.base_checkpoint,
            exists=False,
            status="missing",
            created=None,
            steps_per_epoch=None,
            total_steps=None,
            current_step=0,
            current_epoch=0,
            progress_pct=0.0,
            eta_sec=None,
            validator_names=(),
            best_metric=None,
            best_mode=None,
            best_step=None,
            best_value=None,
            best_row=None,
            latest_row=None,
            step_df=pd.DataFrame(),
            val_df=pd.DataFrame(),
            test_metrics_df=None,
            nan_count=0,
            inf_count=0,
            recent_grad_norm_median=None,
            recent_grad_norm_max=None,
            median_step_ms=None,
            has_best_ckpt=False,
            has_last_ckpt=False,
            has_test_best=False,
            last_update_age_sec=None,
        )

    meta = json.loads(run_json_path.read_text(encoding="utf-8"))
    identity = meta["identity"]
    config = identity["config"]
    status = str(meta["status"])
    created = str(meta["created"])

    base_checkpoint = str(identity["run_metadata"]["model"]["base"])
    if spec is not None:
        size_slug, size_label = spec.size_slug, spec.size_label
        regime_slug, regime_label = spec.regime_slug, spec.regime_label
        run_name = spec.run_name
    else:
        size_slug = _BASE_TO_SIZE[base_checkpoint] if base_checkpoint in _BASE_TO_SIZE else "other"
        size_label = _SIZE_LOOKUP[size_slug][0] if size_slug in _SIZE_LOOKUP else base_checkpoint.split("@")[0]
        raw_regime = str(config["regime_name"]).replace("_", "-")
        regime_slug = raw_regime
        regime_label = _REGIME_LOOKUP[raw_regime] if raw_regime in _REGIME_LOOKUP else raw_regime
        run_name = run_path.name

    steps_per_epoch, total_steps = _compute_step_budget(identity)
    validator_names = tuple(str(name) for name in config["val_datasets"])
    best_metric = str(identity["best_metric"])
    best_mode = str(identity["best_mode"])

    steps_csv = run_path / "steps.csv"
    val_csv = run_path / "val_history.csv"
    test_csv = run_path / "test_best" / "metrics.csv"

    step_df = pd.read_csv(steps_csv) if steps_csv.is_file() and steps_csv.stat().st_size > 0 else pd.DataFrame()
    val_df = pd.read_csv(val_csv) if val_csv.is_file() and val_csv.stat().st_size > 0 else pd.DataFrame()
    test_metrics_df = pd.read_csv(test_csv) if test_csv.is_file() and test_csv.stat().st_size > 0 else None

    if not step_df.empty:
        current_step = int(step_df["step"].max())
        current_epoch = int(step_df["epoch"].iloc[-1])
        numeric_cols = [col for col in ("ce_loss", "grad_norm", "lr", "step_ms") if col in step_df.columns]
        numeric_values = step_df[numeric_cols].to_numpy(dtype=float)
        nan_count = int(np.isnan(numeric_values).sum())
        inf_count = int(np.isinf(numeric_values).sum())
        recent_window = step_df.tail(256)
        recent_grad_norm_median = float(recent_window["grad_norm"].median())
        recent_grad_norm_max = float(recent_window["grad_norm"].max())
        median_step_ms = float(recent_window["step_ms"].median())
    else:
        current_step = int(val_df["step"].max()) if not val_df.empty else 0
        current_epoch = int(val_df["epoch"].iloc[-1]) if not val_df.empty else 0
        nan_count = 0
        inf_count = 0
        recent_grad_norm_median = None
        recent_grad_norm_max = None
        median_step_ms = None

    progress_pct = (100.0 * current_step / total_steps) if total_steps > 0 else 0.0
    best_step, best_value, best_row = _select_best_row(val_df, best_metric, best_mode)
    latest_row = val_df.iloc[-1].to_dict() if not val_df.empty else None
    eta_sec = _estimate_eta_sec(
        status=status,
        current_step=current_step,
        total_steps=total_steps,
        step_df=step_df,
        val_df=val_df,
        validator_names=validator_names,
        eval_every_by_validator=config["eval_every_by_validator"],
    )

    last_update_age_sec = _latest_mtime_age_sec([run_json_path, steps_csv, val_csv, test_csv], current_time)

    return RunSnapshot(
        size_slug=size_slug,
        size_label=size_label,
        regime_slug=regime_slug,
        regime_label=regime_label,
        run_name=run_name,
        run_dir=run_path,
        base_checkpoint=base_checkpoint,
        exists=True,
        status=status,
        created=created,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        current_step=current_step,
        current_epoch=current_epoch,
        progress_pct=progress_pct,
        eta_sec=eta_sec,
        validator_names=validator_names,
        best_metric=best_metric,
        best_mode=best_mode,
        best_step=best_step,
        best_value=best_value,
        best_row=best_row,
        latest_row=latest_row,
        step_df=step_df,
        val_df=val_df,
        test_metrics_df=test_metrics_df,
        nan_count=nan_count,
        inf_count=inf_count,
        recent_grad_norm_median=recent_grad_norm_median,
        recent_grad_norm_max=recent_grad_norm_max,
        median_step_ms=median_step_ms,
        has_best_ckpt=(run_path / "checkpoints" / "best.pt").is_file(),
        has_last_ckpt=(run_path / "checkpoints" / "last.pt").is_file(),
        has_test_best=test_metrics_df is not None,
        last_update_age_sec=last_update_age_sec,
    )


def discover_size_regime_runs(
    runs_root: Path,
    *,
    sizes: Sequence[str] | None = None,
    regimes: Sequence[str] | None = None,
    include_missing: bool = True,
) -> list[RunSnapshot]:
    """Find all runs under `runs_root` (by default, `runs/model-size-regime/`), ordered as in the 3 by 3 design."""
    root = Path(runs_root)
    allowed_sizes = set(sizes) if sizes is not None else None
    allowed_regimes = set(regimes) if regimes is not None else None
    if allowed_sizes is not None:
        unknown_sizes = allowed_sizes - set(_SIZE_LOOKUP)
        if unknown_sizes:
            raise ValueError(f"Unknown model size(s) {sorted(unknown_sizes)}; expected subset of {sorted(_SIZE_LOOKUP)}")
    if allowed_regimes is not None:
        unknown_regimes = allowed_regimes - set(_REGIME_LOOKUP)
        if unknown_regimes:
            raise ValueError(
                f"Unknown regime(s) {sorted(unknown_regimes)}; expected subset of {sorted(_REGIME_LOOKUP)}"
            )

    now = time.time()
    snapshots: list[RunSnapshot] = []
    seen_names: set[str] = set()

    for spec in EXPECTED_RUN_SPECS:
        if allowed_sizes is not None and spec.size_slug not in allowed_sizes:
            continue
        if allowed_regimes is not None and spec.regime_slug not in allowed_regimes:
            continue
        snap = inspect_run(root / spec.run_name, spec=spec, now=now)
        seen_names.add(spec.run_name)
        if snap.exists or include_missing:
            snapshots.append(snap)

    # Also include any further run folders under runs_root, so that no run is omitted from the overview
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name not in seen_names and (child / "run.json").is_file():
                snap = inspect_run(child, now=now)
                if allowed_sizes is not None and snap.size_slug not in allowed_sizes:
                    continue
                if allowed_regimes is not None and snap.regime_slug not in allowed_regimes:
                    continue
                snapshots.append(snap)
    return snapshots


def load_shipped_baselines(
    cache_dir: Path,
    *,
    persona_spec_path: Path = DEFAULT_SPEC_PATH,
    shipped_lora_rank: int = SHIPPED_LORA_RANK,
    shipped_lora_alpha: int = SHIPPED_LORA_ALPHA,
) -> pd.DataFrame:
    """Load the stored metrics of the off-the-shelf baselines (`r=16, alpha=32`, without respondent attributes) from `.cache/persona_study/`.

    When several stored entries exist for the same `(size_slug, dataset)`, the most recently modified entry that
    matches the SHA-256 hash of the current `persona_spec.yaml` is used.
    """
    cache_path = Path(cache_dir)
    if not cache_path.is_dir():
        return pd.DataFrame(
            columns=["size_slug", "size_label", "dataset", "ce_over_null", *METRIC_NAMES]
        )

    expected_persona_sha = file_sha256(persona_spec_path)
    best_by_pair: dict[tuple[str, str], tuple[float, dict[str, object]]] = {}

    for pkl_path in sorted(cache_path.glob("step0_*.pkl")):
        payload = pickle.loads(pkl_path.read_bytes())
        cache_key = payload["key"]
        model_info = cache_key["model"]
        if cache_key["persona_cols"] or cache_key["include_country"]:
            continue
        if cache_key["persona_spec_sha256"] != expected_persona_sha:
            continue
        if (
            "lora_alpha" not in model_info
            or model_info["lora_rank"] != shipped_lora_rank
            or model_info["lora_alpha"] != shipped_lora_alpha
        ):
            continue

        base_checkpoint = str(model_info["base"])
        if base_checkpoint not in _BASE_TO_SIZE:
            continue
        size_slug = _BASE_TO_SIZE[base_checkpoint]
        size_label = _SIZE_LOOKUP[size_slug][0]
        dataset = str(cache_key["validator"])
        metrics = payload["value"][0]
        mtime = pkl_path.stat().st_mtime

        pair = (size_slug, dataset)
        if pair not in best_by_pair or mtime > best_by_pair[pair][0]:
            ce_value = float(metrics["ce"])
            ce_over_null = ce_value / NULL_CE_BY_DATASET[dataset] if dataset in NULL_CE_BY_DATASET else float("nan")
            row: dict[str, object] = {
                "size_slug": size_slug,
                "size_label": size_label,
                "dataset": dataset,
                "ce_over_null": ce_over_null,
            }
            for metric_name in METRIC_NAMES:
                row[metric_name] = float(metrics[metric_name])
            best_by_pair[pair] = (mtime, row)

    if not best_by_pair:
        return pd.DataFrame(columns=["size_slug", "size_label", "dataset", "ce_over_null", *METRIC_NAMES])
    return pd.DataFrame([entry[1] for entry in best_by_pair.values()]).sort_values(
        ["size_slug", "dataset"], ignore_index=True
    )


def shipped_composite_ce_over_null(
    shipped_baselines: pd.DataFrame | None,
    size_slug: str,
    validator_names: Sequence[str],
) -> float | None:
    """Compute the composite `val/ce_over_null` of the off-the-shelf model of size `size_slug`, averaged over `validator_names`."""
    if shipped_baselines is None or shipped_baselines.empty or not validator_names:
        return None
    sub = shipped_baselines[
        (shipped_baselines["size_slug"] == size_slug) & (shipped_baselines["dataset"].isin(validator_names))
    ]
    if len(sub) != len(validator_names):
        return None
    values = sub["ce_over_null"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None
    return float(values.mean())


def _format_age(age_sec: float | None) -> str:
    if age_sec is None:
        return "-"
    if age_sec < 60:
        return f"{int(round(age_sec))}s ago"
    if age_sec < 3600:
        return f"{age_sec / 60.0:.1f}m ago"
    return f"{age_sec / 3600.0:.1f}h ago"


def build_status_table(snapshots: Sequence[RunSnapshot]) -> pd.DataFrame:
    """Build a summary table of the status of all runs found."""
    rows: list[dict[str, object]] = []
    for snap in snapshots:
        best_row = snap.best_row or {}
        latest_row = snap.latest_row or {}
        step_text = f"{snap.current_step}/{snap.total_steps}" if snap.total_steps is not None else "-"
        eta_text = format_duration(snap.eta_sec) if snap.eta_sec is not None else "-"
        grad_text = (
            f"{snap.recent_grad_norm_median:.2f} / {snap.recent_grad_norm_max:.2f}"
            if snap.recent_grad_norm_median is not None and snap.recent_grad_norm_max is not None
            else "-"
        )
        ckpt_flags = []
        if snap.has_best_ckpt:
            ckpt_flags.append("best")
        if snap.has_last_ckpt:
            ckpt_flags.append("last")

        rows.append(
            {
                "size": snap.size_label,
                "regime": snap.regime_label,
                "status": snap.status,
                "step": step_text,
                "progress_%": round(snap.progress_pct, 1) if snap.exists else float("nan"),
                "eta": eta_text,
                "best_step": snap.best_step if snap.best_step is not None else pd.NA,
                "best_val/ce_null": snap.best_value if snap.best_value is not None else float("nan"),
                "latest_val/ce_null": float(latest_row["val/ce_over_null"])
                if "val/ce_over_null" in latest_row
                else float("nan"),
                "best_kriner_ce": float(best_row["kriner2026/ce"]) if "kriner2026/ce" in best_row else float("nan"),
                "best_kriner_norm_mse": float(best_row["kriner2026/norm_beta_mse"])
                if "kriner2026/norm_beta_mse" in best_row
                else float("nan"),
                "best_forsythe_ce": float(best_row["forsythe2023/ce"])
                if "forsythe2023/ce" in best_row
                else float("nan"),
                "best_forsythe_norm_mse": float(best_row["forsythe2023/norm_beta_mse"])
                if "forsythe2023/norm_beta_mse" in best_row
                else float("nan"),
                "grad_med/max": grad_text,
                "nan/inf": f"{snap.nan_count}/{snap.inf_count}" if snap.exists else "-",
                "step_ms": round(snap.median_step_ms, 0) if snap.median_step_ms is not None else float("nan"),
                "ckpts": "+".join(ckpt_flags) if ckpt_flags else ("none" if snap.exists else "-"),
                "test_best": "done" if snap.has_test_best else ("pending" if snap.exists else "-"),
                "updated": _format_age(snap.last_update_age_sec),
            }
        )
    return pd.DataFrame(rows)


def style_status_table(status_df: pd.DataFrame):
    """Apply color coding of status and diagnostics to the table returned by `build_status_table`."""

    def _status_color(val: object) -> str:
        text = str(val)
        if text == "finished":
            return "background-color: rgba(0, 160, 0, 0.18); font-weight: bold"
        if text == "running":
            return "background-color: rgba(30, 136, 229, 0.18); font-weight: bold"
        if text == "interrupted":
            return "background-color: rgba(255, 152, 0, 0.25); font-weight: bold"
        return "color: gray"

    def _nan_color(val: object) -> str:
        text = str(val)
        if text in ("0/0", "-"):
            return ""
        return "background-color: rgba(220, 38, 38, 0.30); font-weight: bold"

    float_cols = [
        "best_val/ce_null",
        "latest_val/ce_null",
        "best_kriner_ce",
        "best_kriner_norm_mse",
        "best_forsythe_ce",
        "best_forsythe_norm_mse",
    ]
    fmt = {col: "{:.4f}" for col in float_cols if col in status_df.columns}
    if "progress_%" in status_df.columns:
        fmt["progress_%"] = "{:.1f}%"
    if "step_ms" in status_df.columns:
        fmt["step_ms"] = "{:.0f}"

    return (
        status_df.style.map(_status_color, subset=["status"])
        .map(_nan_color, subset=["nan/inf"])
        .format(fmt, na_rep="-")
    )


def style_val_history(snapshot: RunSnapshot):
    """Format the `val_history.csv` of a run, highlighting the best checkpoint row and the selection metric."""
    if snapshot.val_df.empty:
        return pd.DataFrame().style
    val_df = snapshot.val_df.set_index("step").round(5)
    styles = pd.DataFrame("", index=val_df.index, columns=val_df.columns)
    index_styles = pd.Series("", index=val_df.index)
    if snapshot.best_step is not None and snapshot.best_step in val_df.index:
        styles.loc[snapshot.best_step, :] = BEST_ROW_STYLE
        if snapshot.best_metric is not None and snapshot.best_metric in val_df.columns:
            styles.loc[snapshot.best_step, snapshot.best_metric] = BEST_CELL_STYLE
        index_styles.loc[snapshot.best_step] = BEST_ROW_STYLE

    return (
        val_df.style.apply(lambda _df: styles, axis=None)
        .apply_index(lambda _idx: list(index_styles))
        .format(precision=5, na_rep="NaN")
    )


def build_stability_table(snapshot: RunSnapshot) -> pd.DataFrame:
    """Summarize the training loss, the gradient norms, and the time per step of `snapshot` by epoch."""
    if snapshot.step_df.empty:
        return pd.DataFrame()
    grouped = (
        snapshot.step_df.groupby("epoch")
        .agg(
            steps=("step", "count"),
            step_min=("step", "min"),
            step_max=("step", "max"),
            lr_start=("lr", "first"),
            lr_end=("lr", "last"),
            ce_mean=("ce_loss", "mean"),
            ce_median=("ce_loss", "median"),
            grad_norm_med=("grad_norm", "median"),
            grad_norm_p95=("grad_norm", lambda s: float(np.percentile(s, 95))),
            grad_norm_max=("grad_norm", "max"),
            step_ms_med=("step_ms", "median"),
            step_ms_p95=("step_ms", lambda s: float(np.percentile(s, 95))),
        )
        .reset_index()
    )
    return grouped


def build_test_comparison_table(
    snapshots: Sequence[RunSnapshot],
    shipped_baselines: pd.DataFrame,
    *,
    metric: str = "norm_beta_mse",
) -> pd.DataFrame:
    """Compare the test evaluations (`test_best`) of the off-the-shelf and trained models across the test datasets."""
    if metric not in METRIC_NAMES:
        raise ValueError(f"metric must be one of {METRIC_NAMES}, got {metric!r}")

    rows: list[dict[str, object]] = []
    present_sizes = list(dict.fromkeys(snap.size_slug for snap in snapshots if snap.exists))
    if not present_sizes and not shipped_baselines.empty:
        present_sizes = list(dict.fromkeys(shipped_baselines["size_slug"].tolist()))

    # Include the off-the-shelf baseline of each model size, followed by its finished runs with test evaluations
    for size_slug in present_sizes:
        size_label = _SIZE_LOOKUP[size_slug][0] if size_slug in _SIZE_LOOKUP else size_slug
        if not shipped_baselines.empty:
            sub = shipped_baselines[
                (shipped_baselines["size_slug"] == size_slug)
                & (shipped_baselines["dataset"].isin(HELD_OUT_TEST_DATASETS))
            ]
            if not sub.empty:
                by_ds = {str(r["dataset"]): float(r[metric]) for _, r in sub.iterrows()}
                vals = [by_ds[ds] for ds in HELD_OUT_TEST_DATASETS if ds in by_ds]
                row: dict[str, object] = {"size": size_label, "regime": "Off-the-shelf", "best_step": "-"}
                for ds in HELD_OUT_TEST_DATASETS:
                    row[ds] = by_ds[ds] if ds in by_ds else float("nan")
                row["macro_mean"] = float(np.mean(vals)) if len(vals) == len(HELD_OUT_TEST_DATASETS) else float("nan")
                rows.append(row)

        for snap in snapshots:
            if snap.size_slug != size_slug or snap.test_metrics_df is None:
                continue
            by_ds = {str(r["dataset"]): float(r[metric]) for _, r in snap.test_metrics_df.iterrows()}
            vals = [by_ds[ds] for ds in HELD_OUT_TEST_DATASETS if ds in by_ds]
            row = {
                "size": snap.size_label,
                "regime": snap.regime_label,
                "best_step": snap.best_step if snap.best_step is not None else "-",
            }
            for ds in HELD_OUT_TEST_DATASETS:
                row[ds] = by_ds[ds] if ds in by_ds else float("nan")
            row["macro_mean"] = float(np.mean(vals)) if len(vals) == len(HELD_OUT_TEST_DATASETS) else float("nan")
            rows.append(row)

    return pd.DataFrame(rows)


def _padded_ylim(values: Sequence[float], *, pad_fraction: float = 0.05) -> tuple[float, float] | None:
    """Return padded limits `(ymin, ymax)` computed from the finite values, or `None` when there are no finite values."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return None
    lo = min(finite)
    hi = max(finite)
    span = hi - lo
    pad = span * pad_fraction if span > 0 else max(abs(lo) * pad_fraction, 1e-3)
    return (lo - pad, hi + pad)


def compute_dashboard_ylims(
    snapshots: Sequence[RunSnapshot],
    *,
    shipped_baselines: pd.DataFrame | None = None,
    rolling_steps: int = 25,
) -> dict[str, tuple[float, float]]:
    """Compute common y-axis limits for each panel across runs, so that the 2 by 3 overviews of all models share the same axes."""
    buckets: dict[str, list[float]] = {
        "train_ce": [],
        "lr": [],
        **{metric_name: [] for metric_name, _title in VALIDATION_PANELS},
    }

    for snapshot in snapshots:
        if not snapshot.exists:
            continue
        if not snapshot.step_df.empty:
            for _, dataset_steps in snapshot.step_df.groupby("dataset"):
                rolling_ce = dataset_steps["ce_loss"].rolling(rolling_steps, min_periods=1).mean()
                buckets["train_ce"].extend(rolling_ce.dropna().astype(float).tolist())
            buckets["lr"].extend(snapshot.step_df["lr"].dropna().astype(float).tolist())

        shipped_sub = (
            shipped_baselines[shipped_baselines["size_slug"] == snapshot.size_slug]
            if shipped_baselines is not None and not shipped_baselines.empty
            else pd.DataFrame()
        )
        for metric_name, _title in VALIDATION_PANELS:
            if not snapshot.val_df.empty:
                for validator_name in snapshot.validator_names:
                    col = f"{validator_name}/{metric_name}"
                    if col in snapshot.val_df.columns:
                        buckets[metric_name].extend(snapshot.val_df[col].dropna().astype(float).tolist())
                    if not shipped_sub.empty and metric_name != "ce_over_null":
                        match = shipped_sub[shipped_sub["dataset"] == validator_name]
                        if not match.empty and metric_name in match.columns:
                            buckets[metric_name].append(float(match[metric_name].iloc[0]))
                if metric_name == "ce_over_null":
                    if len(snapshot.validator_names) > 1 and "val/ce_over_null" in snapshot.val_df.columns:
                        buckets["ce_over_null"].extend(
                            snapshot.val_df["val/ce_over_null"].dropna().astype(float).tolist()
                        )
                    ots_comp = shipped_composite_ce_over_null(
                        shipped_baselines, snapshot.size_slug, snapshot.validator_names
                    )
                    if ots_comp is not None:
                        buckets["ce_over_null"].append(ots_comp)
                    buckets["ce_over_null"].append(1.0)

    ylims: dict[str, tuple[float, float]] = {}
    for panel_key, vals in buckets.items():
        limits = _padded_ylim(vals)
        if limits is not None:
            ylims[panel_key] = limits
    return ylims


def plot_run_dashboard(
    snapshot: RunSnapshot,
    *,
    shipped_baselines: pd.DataFrame | None = None,
    rolling_steps: int = 25,
    shared_ylims: Mapping[str, tuple[float, float]] | None = None,
) -> Figure:
    """Plot the 2 by 3 overview of training and validation of one run, as in `LiveDisplay`, with the off-the-shelf reference lines.

    Passing `shared_ylims` from `compute_dashboard_ylims(all_snapshots, ...)` gives identical y-axis scales for every
    model and regime.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 7.2))

    # 1. Top left: rolling training cross-entropy by training dataset; bottom right: learning-rate schedule
    train_axis = axes[0, 0]
    lr_axis = axes[1, 2]
    if not snapshot.step_df.empty:
        for dataset_name, dataset_steps in snapshot.step_df.groupby("dataset"):
            rolling_ce = dataset_steps["ce_loss"].rolling(rolling_steps, min_periods=1).mean()
            train_axis.plot(
                dataset_steps["step"],
                rolling_ce,
                label=f"{dataset_name} (rolling {rolling_steps})",
            )
        train_axis.legend(fontsize=8)
        lr_axis.plot(snapshot.step_df["step"], snapshot.step_df["lr"], color="#1f77b4")
    train_axis.set_title("train CE by dataset")
    lr_axis.set_title("learning rate")
    if shared_ylims is not None:
        if "train_ce" in shared_ylims:
            train_axis.set_ylim(shared_ylims["train_ce"])
        if "lr" in shared_ylims:
            lr_axis.set_ylim(shared_ylims["lr"])

    # 2. Four validation panels, as defined in src/display.py:VALIDATION_PANELS
    validation_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    shipped_sub = (
        shipped_baselines[shipped_baselines["size_slug"] == snapshot.size_slug]
        if shipped_baselines is not None and not shipped_baselines.empty
        else pd.DataFrame()
    )

    for axis, (metric_name, panel_title) in zip(validation_axes, VALIDATION_PANELS, strict=True):
        if not snapshot.val_df.empty:
            for validator_name in snapshot.validator_names:
                col = f"{validator_name}/{metric_name}"
                if col not in snapshot.val_df.columns:
                    continue
                valid = snapshot.val_df[col].notna()
                color = VALIDATOR_COLORS.get(validator_name)
                axis.plot(
                    snapshot.val_df.loc[valid, "step"],
                    snapshot.val_df.loc[valid, col],
                    marker="o",
                    markersize=3.5,
                    color=color,
                    label=validator_name,
                )
                # Overlay the off-the-shelf baseline (r = 16, alpha = 32) when its evaluation is stored locally
                if not shipped_sub.empty and metric_name != "ce_over_null":
                    match = shipped_sub[shipped_sub["dataset"] == validator_name]
                    if not match.empty and metric_name in match.columns:
                        ots_value = float(match[metric_name].iloc[0])
                        axis.axhline(
                            ots_value,
                            color=color,
                            linestyle="--",
                            linewidth=1.0,
                            alpha=0.75,
                            label=f"Off-the-shelf {validator_name} ({ots_value:.3f})",
                        )

            if metric_name == "ce_over_null":
                if len(snapshot.validator_names) > 1 and "val/ce_over_null" in snapshot.val_df.columns:
                    valid = snapshot.val_df["val/ce_over_null"].notna()
                    axis.plot(
                        snapshot.val_df.loc[valid, "step"],
                        snapshot.val_df.loc[valid, "val/ce_over_null"],
                        color="black",
                        linewidth=2.0,
                        marker="o",
                        markersize=4.5,
                        label="val/ce_over_null (mean)",
                    )
                ots_comp = shipped_composite_ce_over_null(
                    shipped_baselines, snapshot.size_slug, snapshot.validator_names
                )
                if ots_comp is not None:
                    axis.axhline(
                        ots_comp,
                        color="black",
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.75,
                        label=f"Off-the-shelf mean ({ots_comp:.3f})",
                    )
                axis.axhline(1.0, color="crimson", linestyle=":", linewidth=1.1, label="uniform chance (1.0)")

        if snapshot.best_step is not None:
            axis.axvline(
                snapshot.best_step,
                color="green",
                linestyle=":",
                linewidth=1.3,
                label=f"best {snapshot.best_metric} (step {snapshot.best_step})",
            )
        if shared_ylims is not None and metric_name in shared_ylims:
            axis.set_ylim(shared_ylims[metric_name])
        axis.set_title(panel_title)
        axis.legend(fontsize=7.5)

    # 3. Draw vertical dashed lines at the epoch boundaries in every panel
    max_step = max(
        int(snapshot.step_df["step"].max()) if not snapshot.step_df.empty else 0,
        int(snapshot.val_df["step"].max()) if not snapshot.val_df.empty else 0,
    )
    for axis in axes.flat:
        axis.set_xlabel("step")
        if snapshot.steps_per_epoch is not None and snapshot.steps_per_epoch > 1:
            for epoch_boundary in range(snapshot.steps_per_epoch, max_step + 1, snapshot.steps_per_epoch):
                axis.axvline(epoch_boundary, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)

    eta_label = f", ETA {format_duration(snapshot.eta_sec)}" if snapshot.eta_sec is not None else ""
    best_label = (
        f"best {snapshot.best_metric}={snapshot.best_value:.4f} @ step {snapshot.best_step}"
        if snapshot.best_step is not None and snapshot.best_value is not None
        else "no validation yet"
    )
    fig.suptitle(
        f"{snapshot.size_label} — {snapshot.regime_label}  |  status={snapshot.status}  |  "
        f"step {snapshot.current_step}/{snapshot.total_steps} ({snapshot.progress_pct:.1f}%{eta_label})  |  {best_label}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def _extract_x(val_df: pd.DataFrame, snapshot: RunSnapshot, x_axis: str) -> pd.Series:
    if x_axis == "epoch_progress":
        if snapshot.steps_per_epoch is None or snapshot.steps_per_epoch <= 0:
            raise ValueError(f"{snapshot.run_name}: invalid steps_per_epoch {snapshot.steps_per_epoch!r}")
        return val_df["step"] / float(snapshot.steps_per_epoch)
    if x_axis == "step":
        return val_df["step"]
    raise ValueError(f"x_axis must be 'epoch_progress' or 'step', got {x_axis!r}")


def plot_matrix_overlays(
    snapshots: Sequence[RunSnapshot],
    *,
    shipped_baselines: pd.DataFrame | None = None,
    x_axis: str = "epoch_progress",
    group_by: str = "size",
    skip_step0: bool = True,
    share_y: bool = True,
) -> Figure:
    """Plot a 3 by 3 grid of the main validation metrics (`val/ce_over_null` and `norm_beta_mse` of `kriner` and `forsythe`).

    With `group_by="size"`, the columns correspond to model sizes (`0.8B`, `4B`, `9B`) and the lines compare training
    regimes. With `group_by="regime"`, the columns correspond to training regimes (`Electricity`, `Drones`,
    `Drones + Electricity`) and the lines compare model sizes. With `skip_step0=True`, step 0 (the reparameterized
    initialization of training) is omitted so that the trajectory after warm-up is easier to read, while the dashed
    horizontal line of the off-the-shelf model (`r=16, alpha=32`) remains in every panel. With `share_y=True`, all
    panels in a row share the same y-axis scale, so that models and regimes can be compared directly.
    """
    if group_by not in ("size", "regime"):
        raise ValueError(f"group_by must be 'size' or 'regime', got {group_by!r}")

    metrics: tuple[tuple[str, str], ...] = (
        ("val/ce_over_null", "Composite val/ce_over_null (lower is better)"),
        ("kriner2026/norm_beta_mse", "kriner2026 norm_beta_mse (lower is better)"),
        ("forsythe2023/norm_beta_mse", "forsythe2023 norm_beta_mse (lower is better)"),
    )

    if group_by == "size":
        columns = [(slug, label) for slug, label, _ckpt in MODEL_SIZE_SPECS]
    else:
        columns = list(REGIME_SPECS)

    fig, axes = plt.subplots(len(metrics), len(columns), figsize=(18, 10.5), sharex=False)
    x_label = "epoch progress (steps / steps_per_epoch)" if x_axis == "epoch_progress" else "step"
    row_y_values: list[list[float]] = [[] for _ in metrics]

    for col_idx, (col_slug, col_label) in enumerate(columns):
        col_snaps = [
            snap
            for snap in snapshots
            if snap.exists
            and not snap.val_df.empty
            and (snap.size_slug == col_slug if group_by == "size" else snap.regime_slug == col_slug)
        ]

        for row_idx, (metric_col, metric_title) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            for snap in col_snaps:
                if metric_col not in snap.val_df.columns:
                    continue
                df = snap.val_df[snap.val_df[metric_col].notna()]
                if skip_step0:
                    df = df[df["step"] > 0]
                if df.empty:
                    continue
                x_vals = _extract_x(df, snap, x_axis)
                y_vals = df[metric_col]
                row_y_values[row_idx].extend(y_vals.astype(float).tolist())
                if group_by == "size":
                    color = REGIME_COLORS.get(snap.regime_slug)
                    line_label = f"{snap.regime_label} ({snap.progress_pct:.0f}%)"
                else:
                    color = SIZE_COLORS.get(snap.size_slug)
                    line_label = f"{snap.size_label} ({snap.progress_pct:.0f}%)"
                axis.plot(x_vals, y_vals, marker="o", markersize=3.5, color=color, label=line_label)

                # Mark the best composite checkpoint of this run with a star
                if snap.best_step is not None and snap.best_step in df["step"].values:
                    best_pt = df[df["step"] == snap.best_step].iloc[0]
                    best_x = float(best_pt["step"]) / float(snap.steps_per_epoch) if x_axis == "epoch_progress" else float(best_pt["step"])
                    axis.scatter([best_x], [float(best_pt[metric_col])], marker="*", s=110, color=color, zorder=5)

            # Reference lines of the off-the-shelf model
            if shipped_baselines is not None and not shipped_baselines.empty:
                if group_by == "size":
                    ref_val = _add_shipped_hline(
                        axis, shipped_baselines, col_slug, metric_col, color="black", label_prefix="Off-the-shelf"
                    )
                    if ref_val is not None:
                        row_y_values[row_idx].append(ref_val)
                else:
                    for size_slug, size_label, _ckpt in MODEL_SIZE_SPECS:
                        ref_val = _add_shipped_hline(
                            axis,
                            shipped_baselines,
                            size_slug,
                            metric_col,
                            color=SIZE_COLORS[size_slug],
                            label_prefix=f"Off-the-shelf {size_label}",
                        )
                        if ref_val is not None:
                            row_y_values[row_idx].append(ref_val)

            if metric_col == "val/ce_over_null":
                axis.axhline(1.0, color="crimson", linestyle=":", linewidth=1.0, alpha=0.8)
                row_y_values[row_idx].append(1.0)

            if x_axis == "epoch_progress":
                for epoch_mark in (1.0, 2.0, 3.0):
                    axis.axvline(epoch_mark, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)

            if row_idx == 0:
                axis.set_title(col_label, fontsize=11, fontweight="bold")
            if col_idx == 0:
                axis.set_ylabel(metric_title, fontsize=9)
            if row_idx == len(metrics) - 1:
                axis.set_xlabel(x_label)
            if not col_snaps:
                axis.text(0.5, 0.5, "No runs yet", ha="center", va="center", transform=axis.transAxes, color="gray")
            else:
                axis.legend(fontsize=7.5, loc="best")
            axis.grid(alpha=0.2)

    if share_y:
        for row_idx in range(len(metrics)):
            shared_limits = _padded_ylim(row_y_values[row_idx])
            if shared_limits is not None:
                for col_idx in range(len(columns)):
                    axes[row_idx, col_idx].set_ylim(shared_limits)

    title_kind = "Comparing training regimes within each model size" if group_by == "size" else "Comparing model sizes within each training regime"
    fig.suptitle(f"{title_kind}  (stars mark each run's best val/ce_over_null checkpoint)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def _add_shipped_hline(
    axis,
    shipped_baselines: pd.DataFrame,
    size_slug: str,
    metric_col: str,
    *,
    color: str,
    label_prefix: str,
) -> float | None:
    if metric_col == "val/ce_over_null":
        value = shipped_composite_ce_over_null(shipped_baselines, size_slug, ("kriner2026", "forsythe2023"))
    else:
        dataset, metric_name = metric_col.split("/", 1)
        sub = shipped_baselines[
            (shipped_baselines["size_slug"] == size_slug) & (shipped_baselines["dataset"] == dataset)
        ]
        value = float(sub[metric_name].iloc[0]) if not sub.empty and metric_name in sub.columns else None
    if value is not None and math.isfinite(value):
        axis.axhline(
            value,
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
            label=f"{label_prefix} ({value:.3f})",
        )
        return value
    return None


def pull_from_clusters(
    exp1_dir: Path,
    clusters: Sequence[str],
    *,
    include_checkpoints: bool = False,
    dry_run: bool = False,
) -> None:
    """Run `cluster/pull.sh` for each computing cluster with an open SSH ControlMaster connection.

    The connection is first checked with `ssh -O check <cluster>`, so that the call does not wait for an interactive
    authentication prompt within a notebook. The connection can be opened beforehand in a terminal with `ssh -fN <cluster>`.
    """
    pull_script = Path(exp1_dir) / "cluster" / "pull.sh"
    if not pull_script.is_file():
        raise FileNotFoundError(f"Expected cluster pull script at {pull_script}")

    for cluster in clusters:
        check = subprocess.run(["ssh", "-O", "check", cluster], capture_output=True, text=True)
        if check.returncode != 0:
            raise RuntimeError(
                f"No active SSH ControlMaster for {cluster!r}. Open one in a terminal first (`ssh -fN {cluster}` "
                f"and complete MFA), then re-run this cell so Jupyter does not hang on an interactive prompt."
            )
        cmd = [str(pull_script), cluster]
        if not include_checkpoints:
            cmd.append("--no-checkpoints")
        if dry_run:
            cmd.append("--dry-run")
        print(f"$ {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(exp1_dir), check=True)


def watch_dashboard(
    render_fn: Callable[[int], None],
    *,
    interval_sec: float = 60.0,
    max_iterations: int | None = None,
) -> None:
    """Clear and redraw a notebook cell every `interval_sec` seconds until interrupted or until `max_iterations` is reached."""
    from IPython.display import clear_output

    if interval_sec <= 0:
        raise ValueError(f"interval_sec must be positive, got {interval_sec!r}")
    iteration = 0
    try:
        while max_iterations is None or iteration < max_iterations:
            iteration += 1
            clear_output(wait=True)
            print(f"[watch] refresh #{iteration} at {time.strftime('%Y-%m-%d %H:%M:%S')} (interrupt kernel to stop)")
            render_fn(iteration)
            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print(f"\n[watch] stopped after {iteration} refresh(es).")
