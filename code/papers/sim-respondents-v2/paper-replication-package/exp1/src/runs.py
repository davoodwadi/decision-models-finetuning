"""Atomic storage of run folders, checkpoints (`best.pt` and `last.pt`), and the state required to resume a run exactly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess

import pandas as pd
import torch

from data.persona_spec import DEFAULT_SPEC_PATH

from src.cache import file_sha256
from src.config import (
    COMPOSITE_SELECTION_METRICS,
    VALID_BEST_MODES,
    VALID_SINGLE_VALIDATOR_METRICS,
)
from src.model_state import snapshot_trainable
from src.ols import METRIC_NAMES

STATUS_RUNNING = "running"
STATUS_INTERRUPTED = "interrupted"
STATUS_FINISHED = "finished"

# Settings that affect only memory use, leave the expected gradients unchanged, and may differ when a run is resumed
MEMORY_ONLY_SETTINGS = ("micro_chunk", "gradient_checkpointing")


def check_best_rule(best_metric: str, best_mode: str, val_row: Mapping[str, object], validator_names: list[str]) -> None:
    """Verify that `best_metric` is a supported composite or single-dataset metric and that it is present and finite in `val_row`."""
    if best_mode not in VALID_BEST_MODES:
        raise ValueError(f"best_mode must be one of {VALID_BEST_MODES}, got {best_mode!r}")
    allowed_metrics = [metric for metric in COMPOSITE_SELECTION_METRICS if metric in val_row]
    allowed_metrics.extend(
        f"{validator_name}/{metric_name}"
        for validator_name in validator_names
        for metric_name in VALID_SINGLE_VALIDATOR_METRICS
        if f"{validator_name}/{metric_name}" in val_row
    )
    if best_metric not in allowed_metrics:
        raise KeyError(f"best_metric {best_metric!r} must be one of {allowed_metrics}")
    step0_value = float(val_row[best_metric])
    if not math.isfinite(step0_value):
        raise ValueError(f"best_metric {best_metric!r} is non-finite on step 0: {step0_value!r}")


def is_better(value: float, best_value: float, best_mode: str) -> bool:
    """Return True when `value` improves on `best_value` under `best_mode` (`'min'` or `'max'`)."""
    if math.isnan(value):
        return False
    if best_mode == "min":
        return value < best_value
    if best_mode == "max":
        return value > best_value
    raise ValueError(f"best_mode must be one of {VALID_BEST_MODES}, got {best_mode!r}")


# ---------------------------------------------------------------- Identity of a run


def items_fingerprint(items_by_dataset: Mapping[str, list[dict]], train_datasets: tuple[str, ...]) -> dict[str, dict]:
    """Hash the ordered list `(caseid, qids)` of each training dataset, in order to verify that the order of items is unchanged on resumption."""
    fingerprints = {}
    for dataset_name in train_datasets:
        ordered_item_keys = [[item["caseid"], item["qids"]] for item in items_by_dataset[dataset_name]]
        fingerprints[dataset_name] = {
            "items": len(ordered_item_keys),
            "keys_sha256": hashlib.sha256(json.dumps(ordered_item_keys).encode()).hexdigest(),
        }
    return fingerprints


def run_identity(
    config_dict: dict,
    run_metadata: dict,
    items_by_dataset: Mapping[str, list[dict]],
    validators: Mapping,
    init_snapshot: Mapping[str, torch.Tensor],
    best_metric: str,
    best_mode: str,
) -> dict:
    """Build the fixed identity record that is stored in `run.json` and checked before a run is resumed."""
    validator_fingerprints = {
        validator_name: {
            "kind": validator.KIND,
            "choice_rows": validator.choice_fingerprint,
            "null_ce": float(validator.null_ce),
            "persona_cols": list(validator.persona_cols),
            "include_country": bool(validator.include_country),
        }
        for validator_name, validator in validators.items()
    }
    trainable_shapes = {param_name: list(tensor.shape) for param_name, tensor in init_snapshot.items()}
    identity = {
        "config": config_dict,
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
        "run_metadata": run_metadata,
        "train_items": items_fingerprint(items_by_dataset, tuple(config_dict["train_datasets"])),
        "validators": validator_fingerprints,
        "trainable_shapes": trainable_shapes,
        "best_metric": best_metric,
        "best_mode": best_mode,
    }
    # Pass the record through JSON, so that tuples and NumPy types are normalized exactly as when the file is reloaded
    return json.loads(json.dumps(identity))


def identity_differences(stored: dict, current: dict) -> list[str]:
    """List every field in which the identity of a resumed run differs from `run.json`, ignoring the memory settings."""
    differences = []
    for field_name in current:
        if field_name == "config":
            continue
        if field_name not in stored or stored[field_name] != current[field_name]:
            differences.append(field_name)

    stored_config = stored["config"]
    current_config = current["config"]
    if set(stored_config) != set(current_config):
        differences.append("config keys")
    for setting_name in current_config:
        if setting_name in MEMORY_ONLY_SETTINGS:
            continue
        if setting_name not in stored_config or stored_config[setting_name] != current_config[setting_name]:
            stored_val = stored_config[setting_name] if setting_name in stored_config else "<missing>"
            differences.append(f"config.{setting_name}: {stored_val!r} -> {current_config[setting_name]!r}")
    return differences


# ---------------------------------------------------------------- run.json


def git_state(folder: Path) -> dict:
    """Return the git commit and the state of the working tree, or the information in `PUSH_MANIFEST.json` for copies deployed to a cluster."""
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"], cwd=folder, capture_output=True, text=True, check=False
    )
    if inside.returncode != 0:
        if "not a git repository" not in inside.stderr:
            raise RuntimeError(f"git failed in {folder}: {inside.stderr.strip()}")
        # Copies of the code deployed outside a git working tree contain PUSH_MANIFEST.json in EXP1_DIR
        manifest_path = Path(__file__).resolve().parents[1] / "PUSH_MANIFEST.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            return {
                "commit": manifest["commit"],
                "uncommitted_changes": manifest["uncommitted_changes"],
                "pushed_at": manifest["pushed_at"],
            }
        return {"commit": None, "uncommitted_changes": None}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True, check=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=folder, capture_output=True, text=True, check=True)
    return {"commit": commit.stdout.strip(), "uncommitted_changes": len(status.stdout.strip()) > 0}


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fsync_directory(directory: Path) -> None:
    """Flush a directory entry to disk, so that a completed rename persists after a failure of the node."""
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_text_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` safely: write a temporary file, synchronize its data, rename it to `path`, and synchronize the folder.

    After a terminated job or a failure of the node, `path` contains either its previous complete contents or the new ones.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    fsync_directory(path.parent)


def read_run_json(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "run.json").read_text())


def write_run_json(run_dir: Path, run_info: dict) -> None:
    write_text_atomic(Path(run_dir) / "run.json", json.dumps(run_info, indent=2))


def create_run_folder(run_dir: Path, identity: dict) -> dict:
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(
            f"{run_dir} exists without run.json; choose another run_dir or clean it up explicitly"
        )
    (run_dir / "betas").mkdir(parents=True)
    (run_dir / "partworths").mkdir()
    (run_dir / "checkpoints").mkdir()
    run_info = {
        "identity": identity,
        "created": now_text(),
        "git": git_state(run_dir),
        "status": STATUS_RUNNING,
        "resumes": [],
        "summary": None,
    }
    write_run_json(run_dir, run_info)
    return run_info


def open_run_for_resume(run_dir: Path, identity: dict) -> dict:
    run_dir = Path(run_dir)
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"No run.json in {run_dir}")
    run_info = read_run_json(run_dir)
    differences = identity_differences(run_info["identity"], identity)
    if differences:
        raise ValueError(
            f"Cannot resume {run_dir}: identity differs in {differences}. "
            "Use another run_dir or pass from_scratch=True."
        )
    return run_info


def delete_run_folder(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    if not (run_dir / "run.json").exists():
        raise FileNotFoundError(f"{run_dir} has no run.json; refusing to delete a non-run directory")
    shutil.rmtree(run_dir)


def record_resume(run_dir: Path, run_info: dict, identity: dict, resumed_from_step: int) -> dict:
    changed = {}
    for setting in MEMORY_ONLY_SETTINGS:
        old_val = run_info["identity"]["config"][setting]
        new_val = identity["config"][setting]
        if old_val != new_val:
            changed[setting] = [old_val, new_val]
    run_info["resumes"].append(
        {"at": now_text(), "from_step": resumed_from_step, "git": git_state(run_dir), "changed_settings": changed}
    )
    run_info["identity"]["config"] = identity["config"]
    run_info["status"] = STATUS_RUNNING
    write_run_json(run_dir, run_info)
    return run_info


def set_status(run_dir: Path, status: str, summary: dict | None) -> None:
    run_info = read_run_json(run_dir)
    run_info["status"] = status
    if summary is not None:
        run_info["summary"] = summary
    write_run_json(run_dir, run_info)


# ---------------------------------------------------------------- Tables, coefficients, and part-worths


def write_tables(run_dir: Path, step_rows: list[dict], val_rows: list[dict]) -> None:
    run_dir = Path(run_dir)
    write_text_atomic(run_dir / "steps.csv", pd.DataFrame(step_rows).to_csv(index=False))
    write_text_atomic(run_dir / "val_history.csv", pd.DataFrame(val_rows).to_csv(index=False))


def _write_stacked_frames(path: Path, frames_by_name: Mapping[str, pd.DataFrame]) -> None:
    frames = []
    for name, df in frames_by_name.items():
        frame = df.reset_index()
        frame.insert(0, "validator", name)
        frames.append(frame)
    write_text_atomic(path, pd.concat(frames, ignore_index=True).to_csv(index=False))


def _read_stacked_frames(path: Path) -> dict[str, pd.DataFrame]:
    stacked = pd.read_csv(path)
    return {
        str(name): frame.drop(columns="validator").set_index("term")
        for name, frame in stacked.groupby("validator", sort=False)
    }


def betas_file(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "betas" / f"step_{step:06d}.csv"


def best_betas_file(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "betas" / f"best_step_{step:06d}.csv"


def partworths_file(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "partworths" / f"step_{step:06d}.csv"


def best_partworths_file(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / "partworths" / f"best_step_{step:06d}.csv"


def write_validation_tables(run_dir: Path, step: int, validation: Mapping) -> None:
    """Store the OLS coefficients (`betas/step_*.csv`) and the normalized part-worths (`partworths/step_*.csv`) of each validation dataset."""
    _write_stacked_frames(
        betas_file(run_dir, step),
        {validator_name: result_tuple[1] for validator_name, result_tuple in validation.items()},
    )
    _write_stacked_frames(
        partworths_file(run_dir, step),
        {validator_name: result_tuple[2] for validator_name, result_tuple in validation.items()},
    )


def write_best_validation_tables(run_dir: Path, step: int, validation: Mapping) -> None:
    """Store the OLS coefficients and the normalized part-worths of the selected checkpoint."""
    _write_stacked_frames(
        best_betas_file(run_dir, step),
        {validator_name: result_tuple[1] for validator_name, result_tuple in validation.items()},
    )
    _write_stacked_frames(
        best_partworths_file(run_dir, step),
        {validator_name: result_tuple[2] for validator_name, result_tuple in validation.items()},
    )


def read_betas(run_dir: Path, step: int) -> dict[str, pd.DataFrame]:
    return _read_stacked_frames(betas_file(run_dir, step))


def read_best_betas(run_dir: Path, step: int) -> dict[str, pd.DataFrame]:
    return _read_stacked_frames(best_betas_file(run_dir, step))


def read_partworths(run_dir: Path, step: int) -> dict[str, pd.DataFrame]:
    return _read_stacked_frames(partworths_file(run_dir, step))


def read_best_partworths(run_dir: Path, step: int) -> dict[str, pd.DataFrame]:
    return _read_stacked_frames(best_partworths_file(run_dir, step))


def write_best_row(run_dir: Path, best_row: dict) -> None:
    write_text_atomic(Path(run_dir) / "best_validation.csv", pd.DataFrame([best_row]).to_csv(index=False))


def read_best_row(run_dir: Path) -> dict:
    return pd.read_csv(Path(run_dir) / "best_validation.csv").iloc[0].to_dict()


# ---------------------------------------------------------------- Storage of the test evaluations


def held_out_test_dir(run_dir: Path) -> Path:
    """Return the folder `test_best/`, which stores the test predictions of `best.pt`."""
    return Path(run_dir) / "test_best"


def _held_out_test_signature(
    *,
    best: Mapping[str, object],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    include_country: bool,
) -> dict:
    """Build the identity signature used to verify that a stored `test_best/` corresponds to `best.pt` and to the attribute settings."""
    return {
        "best_step": int(best["step"]),
        "best_metric": str(best["metric"]),
        "best_mode": str(best["mode"]),
        "persona_cols_by_dataset": {
            str(dataset_name): [str(col) for col in cols]
            for dataset_name, cols in sorted(persona_cols_by_dataset.items())
        },
        "include_country": bool(include_country),
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
    }


def write_held_out_test(
    run_dir: Path,
    test_results: Mapping[str, tuple[dict[str, float], pd.DataFrame, pd.DataFrame]],
    *,
    best: Mapping[str, object],
    persona_cols_by_dataset: Mapping[str, Sequence[str]],
    include_country: bool,
) -> pd.DataFrame:
    """Store the test files `metrics.csv`, `betas.csv`, `partworths.csv`, and `meta.json` atomically."""
    if not test_results:
        raise ValueError("test_results must be non-empty")
    if set(test_results) != set(persona_cols_by_dataset):
        raise ValueError(
            f"test_results datasets {sorted(test_results)} != persona_cols_by_dataset {sorted(persona_cols_by_dataset)}"
        )

    out_dir = held_out_test_dir(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build the table of test metrics per dataset (the three primary metrics, the diagnostics, and the timing)
    ordered_metric_keys = [*METRIC_NAMES, "eval_wall_sec", "eval_ms_per_task"]
    metric_rows = []
    for dataset_name, (metrics_dict, _, _) in test_results.items():
        row: dict[str, object] = {"dataset": dataset_name}
        for metric_key in ordered_metric_keys:
            row[metric_key] = float(metrics_dict[metric_key])
        metric_rows.append(row)
    metrics_df = pd.DataFrame(metric_rows)

    # 2. Write the metrics, the OLS coefficients, the range-normalized part-worths, and the metadata atomically
    write_text_atomic(out_dir / "metrics.csv", metrics_df.to_csv(index=False))
    _write_stacked_frames(
        out_dir / "betas.csv",
        {dataset_name: result_tuple[1] for dataset_name, result_tuple in test_results.items()},
    )
    _write_stacked_frames(
        out_dir / "partworths.csv",
        {dataset_name: result_tuple[2] for dataset_name, result_tuple in test_results.items()},
    )
    meta_payload = {
        **_held_out_test_signature(
            best=best,
            persona_cols_by_dataset=persona_cols_by_dataset,
            include_country=include_country,
        ),
        "best_value": float(best["value"]),
        "datasets": list(test_results.keys()),
        "created": now_text(),
    }
    write_text_atomic(out_dir / "meta.json", json.dumps(meta_payload, indent=2))
    return metrics_df.set_index("dataset")


def held_out_test_matches(
    run_dir: Path,
    *,
    expected_best: Mapping[str, object],
    expected_persona_cols_by_dataset: Mapping[str, Sequence[str]],
    expected_include_country: bool,
) -> bool:
    """Return True if and only if `run_dir/test_best/` exists and corresponds to the `best` checkpoint and the attribute settings."""
    out_dir = held_out_test_dir(run_dir)
    required_files = ("meta.json", "metrics.csv", "betas.csv", "partworths.csv")
    if not all((out_dir / filename).is_file() for filename in required_files):
        return False
    stored_meta = json.loads((out_dir / "meta.json").read_text())
    expected_sig = _held_out_test_signature(
        best=expected_best,
        persona_cols_by_dataset=expected_persona_cols_by_dataset,
        include_country=expected_include_country,
    )
    return all(key in stored_meta and stored_meta[key] == value for key, value in expected_sig.items())


def read_held_out_test(
    run_dir: Path,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict]:
    """Load the stored test results `(metrics_df, betas_by_dataset, partworths_by_dataset, meta)`."""
    out_dir = held_out_test_dir(run_dir)
    metrics_df = pd.read_csv(out_dir / "metrics.csv").set_index("dataset")
    betas_by_dataset = _read_stacked_frames(out_dir / "betas.csv")
    partworths_by_dataset = _read_stacked_frames(out_dir / "partworths.csv")
    meta = json.loads((out_dir / "meta.json").read_text())
    return metrics_df, betas_by_dataset, partworths_by_dataset, meta


# ---------------------------------------------------------------- Checkpoints and random-number-generator state


def save_torch_atomic(path: Path, payload: dict) -> None:
    """Apply `torch.save` safely: write a temporary file, synchronize its data, rename it to `path`, and synchronize the folder."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)
    fsync_directory(path.parent)


def best_path(run_dir: Path) -> Path:
    return Path(run_dir) / "checkpoints" / "best.pt"


def pending_best_path(run_dir: Path) -> Path:
    """Name of a newly staged best checkpoint (`best.pt.new`), which becomes `best.pt` only after `last.pt` records that checkpoint."""
    return Path(run_dir) / "checkpoints" / "best.pt.new"


def save_pending_best(run_dir: Path, model, best: dict) -> None:
    """Stage the current weights as the new best checkpoint without modifying `best.pt` (see `promote_pending_best`)."""
    payload = {"trainable": snapshot_trainable(model), "best": dict(best)}
    save_torch_atomic(pending_best_path(run_dir), payload)


def promote_pending_best(run_dir: Path) -> None:
    """Rename `best.pt.new` to `best.pt`; this is called only after `last.pt`, which records this checkpoint, has been saved."""
    pending_path = pending_best_path(run_dir)
    pending_path.replace(best_path(run_dir))
    fsync_directory(pending_path.parent)


def reconcile_best_on_resume(run_dir: Path, expected_best: dict) -> None:
    """Make `best.pt` consistent with the best checkpoint recorded in `last.pt` after an interrupted save, or raise an error.

    A staged `best.pt.new` whose step equals `expected_best` was interrupted after `last.pt` had been saved, and it is
    therefore promoted. Any other staged file predates the saved `last.pt`, because the job stopped before `last.pt` was
    written, and it is therefore discarded; training then resumes from `last.pt` and reaches that step again. Finally,
    `best.pt` must contain exactly `expected_best`, and any mismatch raises an error rather than allowing training to continue.
    """
    pending_path = pending_best_path(run_dir)
    if pending_path.exists():
        pending_best = torch.load(pending_path, map_location="cpu", weights_only=True)["best"]
        if pending_best == dict(expected_best):
            promote_pending_best(run_dir)
        else:
            pending_path.unlink()
            fsync_directory(pending_path.parent)

    stored_best = load_best(run_dir)["best"]
    if stored_best != dict(expected_best):
        raise ValueError(
            f"{best_path(run_dir)} holds best={stored_best}, but last.pt records best={dict(expected_best)}; "
            "the best checkpoint no longer matches this run's history"
        )


def load_best(run_dir: Path) -> dict:
    return torch.load(best_path(run_dir), map_location="cpu", weights_only=True)


def save_last(run_dir: Path, state: dict) -> None:
    save_torch_atomic(Path(run_dir) / "checkpoints" / "last.pt", state)


def load_last(run_dir: Path) -> dict:
    return torch.load(Path(run_dir) / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)


def rng_states(rng: random.Random) -> dict:
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {"python": rng.getstate(), "torch": torch.get_rng_state(), "cuda": cuda_states}


def restore_rng_states(rng: random.Random, states: dict) -> None:
    rng.setstate(states["python"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] is None:
        if torch.cuda.is_available():
            raise ValueError("Saved resume state has no CUDA RNG state, but CUDA is available")
        return
    torch.cuda.set_rng_state_all(states["cuda"])


def epoch_plan_positions(
    epoch_samples: list[tuple[str, list[dict]]],
    items_by_dataset: Mapping[str, list[dict]],
) -> list[tuple[str, list[int]]]:
    """Store the mini-batch plan of an epoch as integer item indices, so that `last.pt` remains small."""
    item_positions_by_dataset: dict[str, dict[int, int]] = {}
    for dataset_name, _ in epoch_samples:
        if dataset_name not in item_positions_by_dataset:
            item_positions_by_dataset[dataset_name] = {
                id(item): position for position, item in enumerate(items_by_dataset[dataset_name])
            }
    return [
        (dataset_name, [item_positions_by_dataset[dataset_name][id(item)] for item in sample_items])
        for dataset_name, sample_items in epoch_samples
    ]


def epoch_plan_from_positions(
    plan: list[tuple[str, list[int]]],
    items_by_dataset: Mapping[str, list[dict]],
) -> list[tuple[str, list[dict]]]:
    """Reconstruct the exact mini-batch item lists from the stored integer positions when a run is resumed."""
    return [
        (dataset_name, [items_by_dataset[dataset_name][position] for position in positions])
        for dataset_name, positions in plan
    ]
