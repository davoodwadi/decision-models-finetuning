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
        name: Human-readable prefix for the cache filename (e.g., `"vaccines_2021_epoch0"`).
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
        name: Human-readable prefix for the cache filename (e.g., `"paired_metrics_2021"`).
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
# Exact-match atomic persistence for single-n epoch-based K-fold runs
# ---------------------------------------------------------------------------

DEFAULT_RUNS_DIR = EXP2_DIR / "runs"
DEFAULT_SINGLE_N_STORE = DEFAULT_RUNS_DIR / "single_n"


def checkpoint_slug(checkpoint: str) -> str:
    """Turn a HuggingFace checkpoint spec like `'jaredpalmer/kev-0.8b@bf75a6a...'` into `'kev-0.8b'`."""
    base = checkpoint.split("@", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    slug = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base).strip("._-")
    if not slug:
        raise ValueError(f"Could not derive a filesystem slug from checkpoint {checkpoint!r}")
    return slug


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


def _run_model_slug(run_config: dict) -> str:
    """Derive a filesystem-safe model slug from `kev_base_checkpoint` and optional `init_model_slug`."""
    base_slug = checkpoint_slug(str(run_config["kev_base_checkpoint"]))
    init_slug = run_config.get("init_model_slug")
    if init_slug is None or not str(init_slug).strip():
        return base_slug
    clean_init = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(init_slug)).strip("._-")
    if not clean_init:
        raise ValueError(f"Invalid init_model_slug: {init_slug!r}")
    return f"{base_slug}_{clean_init}"


def single_n_run_dir(
    run_config: dict,
    *,
    store_dir: Path = DEFAULT_SINGLE_N_STORE,
) -> Path:
    """Build a readable, collision-proof run directory keyed by the exact `run_config`."""
    required = (
        "kev_base_checkpoint",
        "n_recruited",
        "seed",
        "n_folds",
        "lora_rank",
        "learning_rate",
        "max_epochs",
        "eval_every_steps",
    )
    missing = [field for field in required if field not in run_config]
    if missing:
        raise KeyError(f"run_config is missing required directory-naming fields: {missing}")

    slug = _run_model_slug(run_config)
    cfg_hash = dict_hash8(run_config)
    max_ep = run_config["max_epochs"]
    max_ep_str = str(int(max_ep)) if float(max_ep).is_integer() else f"{float(max_ep):g}"
    sampling = str(run_config.get("sampling", "random"))
    sampling_tag = (
        ""
        if sampling == "random"
        else f"_{''.join(ch if (ch.isalnum() or ch in '._-') else '-' for ch in sampling)}"
    )
    selection_metric = str(run_config.get("selection_metric", "pooled_heldout_ce"))
    selection_tag = (
        ""
        if selection_metric == "pooled_heldout_ce"
        else f"_{''.join(ch if (ch.isalnum() or ch in '._-') else '-' for ch in selection_metric)}"
    )
    lr_schedule = str(run_config.get("lr_schedule", "constant"))
    lr_schedule_tag = (
        ""
        if lr_schedule == "constant"
        else f"_{''.join(ch if (ch.isalnum() or ch in '._-') else '-' for ch in lr_schedule)}"
    )
    group_t = int(run_config.get("group_tasks_per_respondent", 1))
    group_tag = "" if group_t == 1 else f"_grp{group_t}"
    full_mse_tag = "_fullmse" if run_config.get("track_full_sample_mse_every_eval") else ""
    dataset = str(run_config.get("dataset", "vaccines_2021"))
    if dataset == "vaccines_2021":
        dataset_prefix = ""
    else:
        clean_ds = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in dataset)
        persona_regime = run_config.get("persona_regime")
        if persona_regime is not None and str(persona_regime).strip():
            clean_pr = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in str(persona_regime))
            dataset_prefix = f"{clean_ds}_{clean_pr}_"
        else:
            dataset_prefix = f"{clean_ds}_p{len(run_config.get('persona_cols', ()))}_"
    return Path(store_dir) / (
        f"{dataset_prefix}{slug}_n{int(run_config['n_recruited'])}_seed{int(run_config['seed'])}_"
        f"k{int(run_config['n_folds'])}_r{int(run_config['lora_rank'])}_"
        f"lr{float(run_config['learning_rate']):.0e}_e{max_ep_str}_"
        f"ev{int(run_config['eval_every_steps'])}{sampling_tag}{selection_tag}{lr_schedule_tag}{group_tag}{full_mse_tag}_{cfg_hash}"
    )


def load_saved_run(
    run_dir: Path,
    *,
    expected_config: dict | None = None,
    expected_num_tasks: int | None = None,
    expected_num_options: int | None = None,
) -> dict | None:
    """Load a finished run from `run_dir` (`trained_probs.npy` written last), failing fast on mismatch.

    Returns `None` when `trained_probs.npy` does not exist yet. Raises `FileNotFoundError` if any
    companion artifact (`config.json`, `cv_history.csv`, `fold_probs.npy`, `pooled_probs.npy`) is
    missing, or `ValueError` on config mismatch or corrupt array shapes.
    """
    run_dir = Path(run_dir)
    probs_path = run_dir / "trained_probs.npy"
    if not probs_path.is_file():
        return None

    cfg_path = run_dir / "config.json"
    cv_path = run_dir / "cv_history.csv"
    fold_probs_path = run_dir / "fold_probs.npy"
    pooled_probs_path = run_dir / "pooled_probs.npy"
    missing_files = [
        p.name for p in (cfg_path, cv_path, fold_probs_path, pooled_probs_path) if not p.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Incomplete or outdated run directory {run_dir}: missing {missing_files}; set RETRAIN = True"
        )

    saved_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if expected_config is not None:
        normalized_expected = json.loads(json.dumps(expected_config, sort_keys=True))
        if saved_config != normalized_expected:
            raise ValueError(
                f"{run_dir} was trained with a different design; set RETRAIN = True or change the design"
            )

    cv_df = pd.read_csv(cv_path)
    required_cv_cols = {"fold", "step", "epoch", "train_ce", "heldout_ce", "heldout_tasks"}
    missing_cv_cols = required_cv_cols - set(cv_df.columns)
    if missing_cv_cols:
        raise ValueError(
            f"Outdated or corrupt cv_history.csv in {run_dir}: missing columns {sorted(missing_cv_cols)}; "
            "set RETRAIN = True"
        )
    with probs_path.open("rb") as handle:
        trained_probs = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
    with fold_probs_path.open("rb") as handle:
        fold_probs = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
    with pooled_probs_path.open("rb") as handle:
        pooled_probs = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)

    num_folds = int(saved_config["n_folds"])
    if trained_probs.ndim != 2 or trained_probs.shape[1] < 2 or not np.all(np.isfinite(trained_probs)):
        raise ValueError(f"Corrupt trained_probs.npy in {probs_path}: shape={trained_probs.shape}")
    num_tasks, num_options = int(trained_probs.shape[0]), int(trained_probs.shape[1])
    if expected_num_tasks is not None and num_tasks != expected_num_tasks:
        raise ValueError(
            f"trained_probs.npy in {probs_path} has {num_tasks} rows, expected {expected_num_tasks}"
        )
    if expected_num_options is not None and num_options != expected_num_options:
        raise ValueError(
            f"trained_probs.npy in {probs_path} has {num_options} options, expected {expected_num_options}"
        )
    if fold_probs.shape != (num_folds, num_tasks, num_options) or not np.all(np.isfinite(fold_probs)):
        raise ValueError(
            f"Corrupt fold_probs.npy in {fold_probs_path}: shape={fold_probs.shape}, "
            f"expected {(num_folds, num_tasks, num_options)}"
        )
    if pooled_probs.shape != (num_tasks, num_options) or not np.all(np.isfinite(pooled_probs)):
        raise ValueError(
            f"Corrupt pooled_probs.npy in {pooled_probs_path}: shape={pooled_probs.shape}, "
            f"expected {(num_tasks, num_options)}"
        )

    return {
        "run_dir": run_dir,
        "config": saved_config,
        "cv_df": cv_df,
        "fold_probs": fold_probs,
        "pooled_probs": pooled_probs,
        "trained_probs": trained_probs,
    }


def save_run_artifacts(
    run_dir: Path,
    run_config: dict,
    cv_df: pd.DataFrame,
    trained_probs: np.ndarray,
    *,
    fold_probs: np.ndarray,
    pooled_probs: np.ndarray,
) -> None:
    """Persist run config, CV history, fold/pooled/retrained probabilities atomically (`trained_probs.npy` last)."""
    run_dir = Path(run_dir)
    trained_arr = np.asarray(trained_probs, dtype=np.float64)
    fold_arr = np.asarray(fold_probs, dtype=np.float64)
    pooled_arr = np.asarray(pooled_probs, dtype=np.float64)

    num_folds = int(run_config["n_folds"])
    if trained_arr.ndim != 2 or trained_arr.shape[1] < 2 or not np.all(np.isfinite(trained_arr)):
        raise ValueError(
            f"trained_probs must be finite with shape (num_tasks, num_options>=2), got {trained_arr.shape}"
        )
    num_tasks, num_options = int(trained_arr.shape[0]), int(trained_arr.shape[1])
    if fold_arr.shape != (num_folds, num_tasks, num_options) or not np.all(np.isfinite(fold_arr)):
        raise ValueError(
            f"fold_probs must be finite with shape {(num_folds, num_tasks, num_options)}, got {fold_arr.shape}"
        )
    if pooled_arr.shape != (num_tasks, num_options) or not np.all(np.isfinite(pooled_arr)):
        raise ValueError(
            f"pooled_probs must be finite with shape {(num_tasks, num_options)}, got {pooled_arr.shape}"
        )
    if not np.allclose(pooled_arr, fold_arr.mean(axis=0), atol=1e-12, rtol=0.0):
        raise ValueError("pooled_probs does not match fold_probs.mean(axis=0)")

    save_json_atomic(run_config, run_dir / "config.json")
    save_csv_atomic(cv_df, run_dir / "cv_history.csv")
    save_npy_atomic(fold_arr, run_dir / "fold_probs.npy")
    save_npy_atomic(pooled_arr, run_dir / "pooled_probs.npy")
    save_npy_atomic(trained_arr, run_dir / "trained_probs.npy")


def load_matching_epoch0_probs(
    run_cfg: dict,
    *,
    expected_num_tasks: int | None = None,
    expected_num_options: int | None = None,
    cache_dir: Path = DEFAULT_EVAL_CACHE_DIR,
) -> tuple[np.ndarray, Path]:
    """Load the exact cached step-0 probabilities matching a saved run's `config.json`.

    Supports both `vaccines_2021` (default when `'dataset'` is omitted) and `vaccines_2020`.
    Fails fast if any identity field is missing from `run_cfg`, if the content-addressed `.npy`
    file is absent, or if its `.meta.json` sidecar does not match verbatim.
    """
    dataset = str(run_cfg.get("dataset", "vaccines_2021"))
    if dataset == "vaccines_2021":
        task_field = "vaccines_2021_task"
        sha_field = "vaccines_2021_parquet_sha256"
        cache_prefix = "vaccines_2021_epoch0"
    elif dataset == "vaccines_2020":
        task_field = "vaccines_2020_task"
        sha_field = "vaccines_2020_parquet_sha256"
        cache_prefix = "vaccines_2020_epoch0"
    else:
        raise ValueError(f"Unsupported dataset in run_cfg: {dataset!r}")

    required_fields = (
        "kev_base_checkpoint",
        "weights_dtype",
        "head_temperature",
        task_field,
        "include_country",
        "persona_cols",
        sha_field,
        "persona_spec_sha256",
    )
    missing = [field for field in required_fields if field not in run_cfg]
    if missing:
        raise KeyError(f"run_cfg is missing required off-the-shelf identity fields: {missing}")

    expected_key = {
        "checkpoint": run_cfg["kev_base_checkpoint"],
        "weights_dtype": run_cfg["weights_dtype"],
        "head_temperature": float(run_cfg["head_temperature"]),
        "task": run_cfg[task_field],
        "include_country": bool(run_cfg["include_country"]),
        "persona_cols": list(run_cfg["persona_cols"]),
        "parquet_sha256": run_cfg[sha_field],
        "persona_spec_sha256": run_cfg["persona_spec_sha256"],
    }
    if dataset != "vaccines_2021":
        expected_key["dataset"] = dataset
    if run_cfg.get("init_weights_sha256") is not None:
        if "lora_rank" not in run_cfg:
            raise KeyError("run_cfg with init_weights_sha256 must also include 'lora_rank'")
        expected_key["init_weights_sha256"] = str(run_cfg["init_weights_sha256"])
        expected_key["lora_rank"] = int(run_cfg["lora_rank"])
    normalized_key, digest = _normalize_cache_key(expected_key)
    artifact_path = Path(cache_dir) / f"{cache_prefix}_{digest}.npy"
    meta_path = Path(cache_dir) / f"{cache_prefix}_{digest}.meta.json"
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"No cached step-0 probabilities found for dataset={dataset!r}, checkpoint={expected_key['checkpoint']!r} "
            f"(expected {artifact_path})"
        )

    _verify_stored_key(meta_path, normalized_key)
    with artifact_path.open("rb") as handle:
        probabilities = np.load(handle, allow_pickle=False).astype(np.float64, copy=False)
    if probabilities.ndim != 2 or not np.all(np.isfinite(probabilities)):
        raise ValueError(f"Corrupt cached step-0 probabilities in {artifact_path}: shape={probabilities.shape}")
    if expected_num_tasks is not None and probabilities.shape[0] != expected_num_tasks:
        raise ValueError(
            f"Cached step-0 probabilities in {artifact_path} have {probabilities.shape[0]} rows, "
            f"expected {expected_num_tasks}"
        )
    if expected_num_options is not None and probabilities.shape[1] != expected_num_options:
        raise ValueError(
            f"Cached step-0 probabilities in {artifact_path} have {probabilities.shape[1]} options, "
            f"expected {expected_num_options}"
        )
    return probabilities, artifact_path


def load_matching_epoch0_2021_probs(
    run_cfg: dict,
    *,
    expected_num_tasks: int | None = None,
    cache_dir: Path = DEFAULT_EVAL_CACHE_DIR,
) -> tuple[np.ndarray, Path]:
    """Backward-compatible wrapper loading cached step-0 probabilities matching `run_cfg`."""
    return load_matching_epoch0_probs(
        run_cfg,
        expected_num_tasks=expected_num_tasks,
        cache_dir=cache_dir,
    )


def list_saved_runs(store_dir: Path = DEFAULT_SINGLE_N_STORE) -> pd.DataFrame:
    """Return an inspectable index DataFrame of all completed runs stored under `exp2/runs/single_n/`."""
    store_dir = Path(store_dir)
    if not store_dir.is_dir():
        return pd.DataFrame()

    rows: list[dict] = []
    for run_dir in sorted(store_dir.iterdir()):
        cfg_path = run_dir / "config.json"
        cv_path = run_dir / "cv_history.csv"
        fold_probs_path = run_dir / "fold_probs.npy"
        pooled_probs_path = run_dir / "pooled_probs.npy"
        probs_path = run_dir / "trained_probs.npy"
        if not (
            run_dir.is_dir()
            and cfg_path.is_file()
            and cv_path.is_file()
            and fold_probs_path.is_file()
            and pooled_probs_path.is_file()
            and probs_path.is_file()
        ):
            continue

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cv_df = pd.read_csv(cv_path)
        if not {"fold", "step", "epoch", "heldout_ce", "heldout_tasks"}.issubset(cv_df.columns):
            continue
        nll_sum = cv_df["heldout_ce"].astype(float) * cv_df["heldout_tasks"].astype(float)
        totals = pd.DataFrame(
            {"step": cv_df["step"], "nll_sum": nll_sum, "tasks": cv_df["heldout_tasks"].astype(float)}
        ).groupby("step", sort=True)[["nll_sum", "tasks"]].sum()
        pooled_ce = totals["nll_sum"] / totals["tasks"]
        selection_metric = str(cfg.get("selection_metric", "pooled_heldout_ce"))
        if selection_metric == "pooled_heldout_ce":
            best_step = int(pooled_ce.idxmin())
        elif selection_metric == "mean_fold_heldout_mse" and "heldout_mse" in cv_df.columns:
            best_step = int(cv_df.groupby("step", sort=True)["heldout_mse"].mean().idxmin())
        elif selection_metric == "mean_fold_heldout_cosine" and "heldout_cosine" in cv_df.columns:
            best_step = int(cv_df.groupby("step", sort=True)["heldout_cosine"].mean().idxmax())
        else:
            raise ValueError(
                f"Cannot compute best_step for selection_metric={selection_metric!r} in {run_dir}"
            )
        best_epoch = float(cv_df.loc[cv_df["step"] == best_step, "epoch"].mean())

        rows.append(
            {
                "model_slug": _run_model_slug(cfg),
                "kev_base_checkpoint": str(cfg["kev_base_checkpoint"]),
                "n": int(cfg["n_recruited"]),
                "seed": int(cfg["seed"]),
                "sampling": str(cfg.get("sampling", "random")),
                "group_tasks_per_respondent": int(cfg.get("group_tasks_per_respondent", 1)),
                "selection_metric": selection_metric,
                "n_folds": int(cfg["n_folds"]),
                "lora_rank": int(cfg["lora_rank"]),
                "learning_rate": float(cfg["learning_rate"]),
                "max_epochs": float(cfg["max_epochs"]),
                "eval_every_steps": int(cfg["eval_every_steps"]),
                "refit_steps_mode": str(cfg["refit_steps_mode"]),
                "best_step": best_step,
                "best_epoch": best_epoch,
                "best_pooled_heldout_ce": float(pooled_ce.loc[best_step]),
                "has_final_model": (run_dir / "final_model").is_dir(),
                "run_dir": str(run_dir),
            }
        )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "model_slug",
                "seed",
                "n_folds",
                "lora_rank",
                "learning_rate",
                "max_epochs",
                "eval_every_steps",
                "refit_steps_mode",
                "n",
            ]
        )
        .reset_index(drop=True)
    )
