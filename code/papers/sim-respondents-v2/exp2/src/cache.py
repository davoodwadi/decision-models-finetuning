"""Fail-fast, content-addressed disk caching for Experiment 2 probabilities and DataFrames.

Every cached artifact is keyed by an explicit JSON-serializable dictionary built in the calling notebook
and stored under `exp2/.cache/eval/` alongside a human-readable `.meta.json` sidecar:
  - `<name>_<sha256[:12]>.npy` + `<name>_<sha256[:12]>.meta.json` for 2D probability arrays
  - `<name>_<sha256[:12]>.parquet` + `<name>_<sha256[:12]>.meta.json` for pandas DataFrames

Writes are atomic (per-process `.tmp` -> `os.replace`), and cache hits verify exact key equality
against the stored metadata before returning.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

EXP2_DIR = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_CACHE_DIR = EXP2_DIR / ".cache" / "eval"


def file_sha256(file_path: Path | str) -> str:
    """Return the hex SHA-256 digest of `file_path` so data edits automatically invalidate caches."""
    resolved_path = Path(file_path).resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing file: {resolved_path}")

    hasher = hashlib.sha256()
    with resolved_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_cache_key(cache_key: dict) -> tuple[dict, str]:
    """Round-trip `cache_key` through canonical JSON and return `(normalized_key, sha256_prefix_12)`."""
    if not isinstance(cache_key, dict) or not cache_key:
        raise ValueError("cache_key must be a non-empty dict")

    # Round-trip through JSON so tuples/ints normalize identically to what `.meta.json` stores on disk
    canonical_json = json.dumps(cache_key, sort_keys=True, separators=(",", ":"))
    normalized_key = json.loads(canonical_json)
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:12]
    return normalized_key, digest


def _validate_cache_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Cache name must be a non-empty string, got {name!r}")
    if "/" in name or "\\" in name:
        raise ValueError(f"Cache name must not contain path separators, got {name!r}")
    return name


def _write_meta_atomic(meta_path: Path, normalized_key: dict) -> None:
    """Atomically write the human-readable `.meta.json` sidecar."""
    tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    tmp_meta.write_text(json.dumps({"key": normalized_key}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)


def _verify_stored_key(meta_path: Path, expected_key: dict) -> None:
    """Confirm that the cached `.meta.json` sidecar exists and matches `expected_key` verbatim."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Cache metadata sidecar missing for existing artifact: {meta_path}")
    stored_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if stored_meta["key"] != expected_key:
        raise ValueError(f"Cache key mismatch in {meta_path}: stored key does not equal requested key")


def load_or_compute_probs(
    name: str,
    cache_key: dict,
    compute_fn: Callable[[], np.ndarray],
    *,
    cache_dir: Path = DEFAULT_EVAL_CACHE_DIR,
    force_recompute: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, bool]:
    """Load a cached 2D float64 probability matrix or compute and store it atomically.

    Args:
        name: Human-readable prefix for the cache filename (e.g., `"vaccines_2020_epoch0"`).
        cache_key: Explicit JSON-serializable dict uniquely identifying the computation.
        compute_fn: Zero-argument callable returning a finite 2D array of shape `(num_tasks, num_options)`.
        cache_dir: Directory where `.npy` and `.meta.json` files are written.
        force_recompute: When True, bypass any existing entry and overwrite it with a fresh computation.
        verbose: When True, print a 1-line hit/miss status message with the cache filename.

    Returns:
        `(probabilities, from_cache)` where `probabilities` has dtype `float64` and `from_cache` is `True` on a hit.
    """
    clean_name = _validate_cache_name(name)
    normalized_key, digest = _normalize_cache_key(cache_key)
    artifact_path = Path(cache_dir) / f"{clean_name}_{digest}.npy"
    meta_path = Path(cache_dir) / f"{clean_name}_{digest}.meta.json"

    if not force_recompute and artifact_path.is_file():
        _verify_stored_key(meta_path, normalized_key)
        with artifact_path.open("rb") as handle:
            probabilities = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
        if probabilities.ndim != 2 or not np.all(np.isfinite(probabilities)):
            raise ValueError(f"Corrupt cached probabilities in {artifact_path}: shape={probabilities.shape}")
        if verbose:
            print(f"[cache hit] {artifact_path.name} (shape={probabilities.shape})")
        return probabilities, True

    probabilities = np.asarray(compute_fn(), dtype=np.float64)
    if probabilities.ndim != 2 or not np.all(np.isfinite(probabilities)):
        raise ValueError(f"{clean_name}: expected finite 2D probability array, got shape={probabilities.shape}")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tmp_artifact = artifact_path.with_name(f"{artifact_path.name}.{os.getpid()}.tmp")
    with tmp_artifact.open("wb") as handle:
        np.save(handle, probabilities, allow_pickle=False)
    os.replace(tmp_artifact, artifact_path)
    _write_meta_atomic(meta_path, normalized_key)

    if verbose:
        print(f"[computed & cached] {artifact_path.name} (shape={probabilities.shape})")
    return probabilities, False


def load_or_compute_df(
    name: str,
    cache_key: dict,
    compute_fn: Callable[[], pd.DataFrame],
    *,
    cache_dir: Path = DEFAULT_EVAL_CACHE_DIR,
    force_recompute: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """Load a cached pandas DataFrame (`.parquet`) or compute and store it atomically.

    Args:
        name: Human-readable prefix for the cache filename (e.g., `"human_baseline_curve_2021"`).
        cache_key: Explicit JSON-serializable dict uniquely identifying the computation.
        compute_fn: Zero-argument callable returning a `pandas.DataFrame`.
        cache_dir: Directory where `.parquet` and `.meta.json` files are written.
        force_recompute: When True, bypass any existing entry and overwrite it with a fresh computation.
        verbose: When True, print a 1-line hit/miss status message with the cache filename.

    Returns:
        `(dataframe, from_cache)` where `from_cache` is `True` on a cache hit.
    """
    clean_name = _validate_cache_name(name)
    normalized_key, digest = _normalize_cache_key(cache_key)
    artifact_path = Path(cache_dir) / f"{clean_name}_{digest}.parquet"
    meta_path = Path(cache_dir) / f"{clean_name}_{digest}.meta.json"

    if not force_recompute and artifact_path.is_file():
        _verify_stored_key(meta_path, normalized_key)
        dataframe = pd.read_parquet(artifact_path)
        if verbose:
            print(f"[cache hit] {artifact_path.name} (shape={dataframe.shape})")
        return dataframe, True

    dataframe = compute_fn()
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"{clean_name}: compute_fn must return a pandas DataFrame, got {type(dataframe).__name__}")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tmp_artifact = artifact_path.with_name(f"{artifact_path.name}.{os.getpid()}.tmp")
    dataframe.to_parquet(tmp_artifact, index=False)
    os.replace(tmp_artifact, artifact_path)
    _write_meta_atomic(meta_path, normalized_key)

    if verbose:
        print(f"[computed & cached] {artifact_path.name} (shape={dataframe.shape})")
    return dataframe, False


# ---------------------------------------------------------------------------
# Atomic persistence & per-component reuse for synchronized K-fold runs
# ---------------------------------------------------------------------------

DEFAULT_RUNS_DIR = EXP2_DIR / "runs"
DEFAULT_SYNC_KFOLD_STORE = DEFAULT_RUNS_DIR / "sync_kfold"

# Fields that must match verbatim for an existing synchronized K-fold Part A to be reused
KFOLD_MATCH_FIELDS: tuple[str, ...] = (
    "mode",
    "vaccines_2021_task",
    "include_country",
    "persona_cols_2021",
    "seed",
    "num_recruited",
    "n_folds",
    "kev_base_checkpoint",
    "lora_rank",
    "weights_dtype",
    "head_temperature",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "micro_batch_size",
    "grad_clip_norm",
    "train_shuffle_seed",
    "eval_every_steps",
    "vaccines_2021_parquet_sha256",
    "persona_spec_sha256",
)


def dict_hash8(payload: dict) -> str:
    """Return a deterministic 8-char SHA-256 hex digest of a JSON-serializable dictionary."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def save_json_atomic(payload: dict | list, path: Path) -> None:
    """Write JSON atomically via a per-process temporary file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def save_npy_atomic(array: np.ndarray, path: Path) -> None:
    """Write a float64 NumPy array atomically without triggering NumPy's implicit `.npy` suffixing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float64), allow_pickle=False)
    os.replace(tmp_path, path)


def save_csv_atomic(dataframe: pd.DataFrame, path: Path) -> None:
    """Write a pandas DataFrame to CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    dataframe.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def canonical_kfold_dir(
    kfold_identity: dict,
    *,
    store_dir: Path = DEFAULT_SYNC_KFOLD_STORE,
) -> Path:
    """Build the content-addressed directory name for one `(n, seed, k, lora_rank, lr, hash8)` entry."""
    kfold_hash = dict_hash8(kfold_identity)
    return store_dir / (
        f"n{kfold_identity['num_recruited']}_seed{kfold_identity['seed']}_"
        f"k{kfold_identity['n_folds']}_r{kfold_identity['lora_rank']}_"
        f"lr{kfold_identity['learning_rate']:.0e}_{kfold_hash}"
    )


def load_reusable_kfold_part_a(
    kfold_identity: dict,
    *,
    expected_num_tasks: int,
    target_max_steps: int,
    canonical_dir: Path,
    legacy_runs_dir: Path | None = DEFAULT_RUNS_DIR,
) -> dict | None:
    """Load reusable synchronized K-fold Part A (`ensemble_probs`, `best_oof_step`, `pooled_df`) if compatible.

    Checks `canonical_dir` first, then any compatible `04-train-sync-kfold-*` run under `legacy_runs_dir`.
    Returns `None` if no matching completed entry exists.
    """
    missing_fields = [f for f in KFOLD_MATCH_FIELDS if f not in kfold_identity]
    if missing_fields:
        raise KeyError(f"kfold_identity is missing required fields: {missing_fields}")

    candidate_dirs = [canonical_dir]
    if legacy_runs_dir is not None and legacy_runs_dir.is_dir():
        pattern = (
            f"04-train-sync-kfold-*_seed{kfold_identity['seed']}_"
            f"n{kfold_identity['num_recruited']}_k{kfold_identity['n_folds']}_*"
        )
        candidate_dirs.extend(sorted([p for p in legacy_runs_dir.glob(pattern) if p.is_dir()], reverse=True))

    for cand_dir in candidate_dirs:
        cfg_path = cand_dir / "config.json"
        hist_path = cand_dir / "pooled_history.csv"
        probs_path = (
            cand_dir / "ensemble_sync_best_probs.npy"
            if (cand_dir / "ensemble_sync_best_probs.npy").is_file()
            else cand_dir / "ensemble_sync_best_probs_2021.npy"
        )
        if not (cfg_path.is_file() and hist_path.is_file() and probs_path.is_file()):
            continue

        stored_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if any(field not in stored_cfg or stored_cfg[field] != kfold_identity[field] for field in KFOLD_MATCH_FIELDS):
            continue

        pooled_df = pd.read_csv(hist_path)
        if len(pooled_df) < 2 or "pooled_oof_val_ce" not in pooled_df.columns:
            continue

        best_row = pooled_df.loc[pooled_df["pooled_oof_val_ce"].idxmin()]
        best_oof_step = int(best_row["optimizer_steps"])
        best_oof_val_ce = float(best_row["pooled_oof_val_ce"])
        last_step = int(pooled_df["optimizer_steps"].max())

        # Require either an interior minimum (curve rose after t*) or completion of target_max_steps
        if best_oof_step >= last_step and last_step < target_max_steps:
            continue

        with probs_path.open("rb") as handle:
            ensemble_probs = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
        if ensemble_probs.shape != (expected_num_tasks, 2) or not np.all(np.isfinite(ensemble_probs)):
            raise ValueError(f"Corrupt cached ensemble probabilities in {probs_path}: shape={ensemble_probs.shape}")

        return {
            "ensemble_probs": ensemble_probs,
            "best_oof_step": best_oof_step,
            "best_oof_val_ce": best_oof_val_ce,
            "last_step": last_step,
            "pooled_df": pooled_df,
            "source_dir": cand_dir,
        }
    return None


def save_kfold_part_a(
    canonical_dir: Path,
    kfold_identity: dict,
    *,
    pooled_df: pd.DataFrame,
    ensemble_probs: np.ndarray,
    best_oof_step: int,
    best_oof_val_ce: float,
    last_step: int,
    extra_config: dict | None = None,
) -> None:
    """Persist Part A artifacts (`pooled_history.csv`, `ensemble_sync_best_probs.npy`, `config.json`) atomically."""
    save_csv_atomic(pooled_df, canonical_dir / "pooled_history.csv")
    save_npy_atomic(ensemble_probs, canonical_dir / "ensemble_sync_best_probs.npy")
    config_payload = {
        **kfold_identity,
        "best_oof_step": int(best_oof_step),
        "best_oof_val_ce": float(best_oof_val_ce),
        "last_step": int(last_step),
        **(extra_config or {}),
    }
    save_json_atomic(config_payload, canonical_dir / "config.json")


def load_reusable_refit_part_b(
    canonical_dir: Path,
    expected_refit_identity: dict,
    *,
    expected_num_tasks: int,
) -> np.ndarray | None:
    """Load cached Part B (`refit_best_probs.npy`) if `refit_meta.json` matches `expected_refit_identity`."""
    meta_path = canonical_dir / "refit_meta.json"
    probs_path = canonical_dir / "refit_best_probs.npy"
    if not (meta_path.is_file() and probs_path.is_file()):
        return None

    stored_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if stored_meta["refit_identity"] != expected_refit_identity:
        return None

    with probs_path.open("rb") as handle:
        refit_probs = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
    if refit_probs.shape != (expected_num_tasks, 2) or not np.all(np.isfinite(refit_probs)):
        raise ValueError(f"Corrupt cached refit probabilities in {probs_path}: shape={refit_probs.shape}")
    return refit_probs


def save_refit_part_b(
    canonical_dir: Path,
    refit_identity: dict,
    refit_probs: np.ndarray,
    *,
    completed_at: str,
) -> None:
    """Persist Part B artifacts (`refit_best_probs.npy`, `refit_meta.json`) atomically."""
    save_npy_atomic(refit_probs, canonical_dir / "refit_best_probs.npy")
    save_json_atomic(
        {"refit_identity": refit_identity, "completed_at": completed_at},
        canonical_dir / "refit_meta.json",
    )


def list_saved_sync_kfold_runs(store_dir: Path = DEFAULT_SYNC_KFOLD_STORE) -> pd.DataFrame:
    """Return an inspectable index DataFrame of all completed runs stored under `exp2/runs/sync_kfold/`."""
    if not store_dir.is_dir():
        return pd.DataFrame()

    rows: list[dict] = []
    for run_dir in sorted(store_dir.iterdir()):
        cfg_path = run_dir / "config.json"
        if not run_dir.is_dir() or not cfg_path.is_file():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        refit_meta_path = run_dir / "refit_meta.json"
        refit_steps = (
            int(json.loads(refit_meta_path.read_text(encoding="utf-8"))["refit_identity"]["refit_steps"])
            if refit_meta_path.is_file()
            else None
        )
        rows.append(
            {
                "n": int(cfg["num_recruited"]),
                "seed": int(cfg["seed"]),
                "n_folds": int(cfg["n_folds"]),
                "lora_rank": int(cfg["lora_rank"]),
                "learning_rate": float(cfg["learning_rate"]),
                "best_oof_step": int(cfg["best_oof_step"]),
                "last_step": int(cfg["last_step"]),
                "refit_steps": refit_steps,
                "best_oof_val_ce": float(cfg["best_oof_val_ce"]),
                "has_ensemble_probs": (run_dir / "ensemble_sync_best_probs.npy").is_file(),
                "has_refit_probs": (run_dir / "refit_best_probs.npy").is_file(),
                "run_dir": str(run_dir),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["seed", "n"]).reset_index(drop=True)
