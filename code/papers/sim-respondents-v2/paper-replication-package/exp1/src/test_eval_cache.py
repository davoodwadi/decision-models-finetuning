"""Storage of test evaluations per dataset and scheduling of the GPU evaluations grouped by model.

Adding a test dataset does not invalidate the evaluations already stored under `<run_dir>/test_best/`. The module
provides the following functionality.

1. Atomic storage per dataset, at the following locations:
   - for trained runs, `<run_dir>/test_best/by_dataset/<dataset>/{meta.json, metrics.json, betas.csv, partworths.csv}`;
   - for off-the-shelf models, `<ots_cache_dir>/<target_id>/by_dataset/<dataset>/{meta.json, metrics.json, betas.csv, partworths.csv}`.
2. Reading of two earlier storage formats:
   - the combined files `<run_dir>/test_best/{meta.json, metrics.csv, betas.csv, partworths.csv}` written at the end
     of a training run (`source="legacy_test_best"`);
   - the files `.cache/persona_study/step0_<dataset>_*.pkl` of the off-the-shelf models (`source="legacy_step0_pkl"`).
3. An audit on the CPU that assigns each pair of model and dataset to one of four states (`CACHED`, `SCHEDULED`,
   `MISSING_BEST_PT`, `NOT_FINISHED`).
4. A GPU evaluation (`execute_eval_plan`) that loads each model `(base_checkpoint, lora_rank, lora_alpha)` once,
   evaluates only the scheduled `(target, dataset)` pairs, and stores each dataset atomically as soon as it is complete.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import pickle
import time

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from data.persona_spec import DEFAULT_SPEC_PATH

from src import runs
from src.cache import file_sha256
from src.display import BEST_CELL_STYLE
from src.monitor import (
    MODEL_SIZE_SPECS,
    REGIME_COLORS,
    REGIME_SPECS,
    SHIPPED_LORA_ALPHA,
    SHIPPED_LORA_RANK,
    inspect_run,
)
from src.ols import METRIC_NAMES, compute_centered_ols_metrics
from src.studies import (
    ALL_EVAL_STUDY_NAMES,
    ALL_TEST_STUDY_NAMES,
    EXTRA_TEST_STUDY_NAMES,
    TEST_STUDY_NAMES,
    VAL_STUDY_NAMES,
    PersonaColsSpec,
    get_study,
    resolve_persona_cols,
)

CACHE_SCHEMA_VERSION = 1
DEFAULT_SIGMA_CACHE_PATH = Path(__file__).resolve().parent.parent / ".cache" / "test_eval" / "study_sigmas.json"

STATUS_CACHED = "CACHED"
STATUS_SCHEDULED = "SCHEDULED"
STATUS_MISSING_BEST_PT = "MISSING_BEST_PT"
STATUS_NOT_FINISHED = "NOT_FINISHED"

PER_DATASET_FILES: tuple[str, ...] = ("meta.json", "metrics.json", "betas.csv", "partworths.csv")

_SIZE_LABEL_BY_SLUG: dict[str, str] = {slug: label for slug, label, _ in MODEL_SIZE_SPECS}
_BASE_BY_SIZE_SLUG: dict[str, str] = {slug: base for slug, _, base in MODEL_SIZE_SPECS}
_SIZE_ORDER: dict[str, int] = {slug: idx for idx, (slug, _, _) in enumerate(MODEL_SIZE_SPECS)}
_REGIME_ORDER: dict[str, int] = {
    "off-the-shelf": 0,
    **{slug: idx + 1 for idx, (slug, _) in enumerate(REGIME_SPECS)},
}

# In-process, read-only caches of the choice table, the uniform-choice cross-entropy, and the outcome standard deviation of each dataset
_CHOICE_DF_CACHE: dict[str, pd.DataFrame] = {}
_DATASET_NULL_CE_CACHE: dict[str, float] = {}
_STUDY_SIGMA_CACHE: dict[str, dict[str, float]] = {}


@dataclass(frozen=True)
class EvalTarget:
    """One model to be evaluated, either the `best.pt` of a trained run or a published off-the-shelf KEV checkpoint."""

    target_id: str
    label: str
    kind: str  # Either "trained_run" or "off_the_shelf"
    size_slug: str
    size_label: str
    regime_slug: str
    regime_label: str
    run_dir: Path | None
    cache_base_dir: Path
    status: str  # One of "finished", "running", "interrupted", or "off_the_shelf"
    base_checkpoint: str
    lora_rank: int
    lora_alpha: int
    weights_dtype: str
    head_temperature: float
    persona_cols_spec: PersonaColsSpec
    include_country: bool
    best_step: int | None
    best_metric: str | None
    best_mode: str | None
    best_value: float | None
    has_best_ckpt: bool


@dataclass(frozen=True)
class EvalAuditItem:
    """Result of the audit for one `(EvalTarget, dataset)` pair."""

    target: EvalTarget
    dataset: str
    persona_cols: tuple[str, ...]
    state: str  # One of CACHED, SCHEDULED, MISSING_BEST_PT, or NOT_FINISHED
    cache_source: str | None  # One of "per_dataset", "legacy_test_best", "legacy_step0_pkl", or None (names of the storage formats)
    cache_path: Path | None
    reason: str


@dataclass(frozen=True)
class EvalPlan:
    """Complete audit of all `(target, dataset)` pairs, partitioned by state."""

    targets: tuple[EvalTarget, ...]
    datasets: tuple[str, ...]
    items: tuple[EvalAuditItem, ...]
    cached: tuple[EvalAuditItem, ...]
    scheduled: tuple[EvalAuditItem, ...]
    missing_best_pt: tuple[EvalAuditItem, ...]
    not_finished: tuple[EvalAuditItem, ...]

    def summary_df(self) -> pd.DataFrame:
        """Return a status table of all pairs for display in notebooks."""
        rows = []
        for item in self.items:
            rows.append(
                {
                    "target_id": item.target.target_id,
                    "model": item.target.size_label,
                    "regime": item.target.regime_label,
                    "run_status": item.target.status,
                    "best_step": item.target.best_step,
                    "dataset": item.dataset,
                    "state": item.state,
                    "cache_source": item.cache_source or "-",
                    "reason": item.reason,
                }
            )
        return pd.DataFrame(rows)

    def matrix_df(self) -> pd.DataFrame:
        """Return a matrix of `target_id` by dataset showing the state of each cell."""
        summary = self.summary_df()
        if summary.empty:
            return pd.DataFrame()
        pivot = summary.pivot(index="target_id", columns="dataset", values="state")
        ordered_rows = [target.target_id for target in self.targets if target.target_id in pivot.index]
        ordered_cols = [dataset for dataset in self.datasets if dataset in pivot.columns]
        return pivot.loc[ordered_rows, ordered_cols]

    def counts_by_state(self) -> dict[str, int]:
        """Return the number of pairs in each of the four audit states."""
        return {
            STATUS_CACHED: len(self.cached),
            STATUS_SCHEDULED: len(self.scheduled),
            STATUS_MISSING_BEST_PT: len(self.missing_best_pt),
            STATUS_NOT_FINISHED: len(self.not_finished),
        }


# ---------------------------------------------------------------- Dataset metadata


def load_study_choice_df_cached(dataset_name: str) -> pd.DataFrame:
    """Load `get_study(dataset_name).load_choice_df()` and keep it in memory."""
    if dataset_name not in _CHOICE_DF_CACHE:
        _CHOICE_DF_CACHE[dataset_name] = get_study(dataset_name).load_choice_df()
    return _CHOICE_DF_CACHE[dataset_name]


def dataset_null_ce(dataset_name: str) -> float:
    """Return the cross-entropy of a uniform choice, `mean(ln(K_i))`, for `dataset_name`."""
    if dataset_name not in _DATASET_NULL_CE_CACHE:
        choice_df = load_study_choice_df_cached(dataset_name)
        option_counts = [len(options) for options in choice_df["option_texts"]]
        if not option_counts or min(option_counts) < 2:
            raise ValueError(f"{dataset_name}: expected option_texts length >= 2 on all rows")
        _DATASET_NULL_CE_CACHE[dataset_name] = float(np.mean(np.log(option_counts)))
    return _DATASET_NULL_CE_CACHE[dataset_name]


def dataset_split_label(dataset_name: str) -> str:
    """Classify a dataset name as `validation`, `test_core`, `test_extra`, or `other`."""
    if dataset_name in VAL_STUDY_NAMES:
        return "validation"
    if dataset_name in TEST_STUDY_NAMES:
        return "test_core"
    if dataset_name in EXTRA_TEST_STUDY_NAMES:
        return "test_extra"
    return "other"


def load_study_sigmas(
    dataset_name: str,
    *,
    sigma_cache_path: Path | None = DEFAULT_SIGMA_CACHE_PATH,
) -> dict[str, float]:
    """Return `{regression_name: human_outcome_sigma}` for `dataset_name`, stored on disk for fast reloading on the CPU."""
    if dataset_name in _STUDY_SIGMA_CACHE:
        return dict(_STUDY_SIGMA_CACHE[dataset_name])

    study = get_study(dataset_name)
    choice_df = load_study_choice_df_cached(dataset_name)
    num_choice_rows = int(len(choice_df))
    expected_regressions = set(study.attribute_specs.keys())

    # Check the persistent JSON cache, keyed by the dataset name, the number of choice rows, and the set of regressions
    cache_payload: dict[str, dict[str, object]] = {}
    if sigma_cache_path is not None and Path(sigma_cache_path).is_file():
        cache_payload = json.loads(Path(sigma_cache_path).read_text(encoding="utf-8"))
        if dataset_name in cache_payload:
            entry = cache_payload[dataset_name]
            stored_sigmas = entry["sigmas"]
            if (
                int(entry["num_choice_rows"]) == num_choice_rows
                and isinstance(stored_sigmas, Mapping)
                and set(stored_sigmas.keys()) == expected_regressions
            ):
                parsed = {str(reg): float(val) for reg, val in stored_sigmas.items()}
                _STUDY_SIGMA_CACHE[dataset_name] = parsed
                return dict(parsed)

    # Cache miss: compute RegressionSpec.sigma from the human regression rows of the study
    regression_rows = study.regression_rows(choice_df)
    specs = study.regression_specs(regression_rows)
    if set(specs.keys()) != expected_regressions:
        raise ValueError(
            f"{dataset_name}: regression_specs keys {sorted(specs)} != attribute_specs keys {sorted(expected_regressions)}"
        )
    sigmas = {reg_name: float(spec.sigma) for reg_name, spec in specs.items()}
    _STUDY_SIGMA_CACHE[dataset_name] = sigmas

    if sigma_cache_path is not None:
        cache_file = Path(sigma_cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_payload[dataset_name] = {
            "num_choice_rows": num_choice_rows,
            "sigmas": sigmas,
        }
        runs.write_text_atomic(cache_file, json.dumps(cache_payload, indent=2, sort_keys=True))

    return dict(sigmas)


def resolve_target_persona_cols(target: EvalTarget, dataset_name: str) -> tuple[str, ...]:
    """Determine the respondent-attribute columns for `(target, dataset_name)` against `persona_spec.yaml`."""
    choice_df = load_study_choice_df_cached(dataset_name)
    return resolve_persona_cols(choice_df, target.persona_cols_spec, include_country=target.include_country)


# ---------------------------------------------------------------- Discovery of evaluation targets


def _parse_run_lora_params(config: Mapping[str, object], model_meta: Mapping[str, object]) -> tuple[int, int]:
    """Extract `(lora_rank, lora_alpha)` from current or earlier `run.json` metadata, and raise an error if they cannot be determined."""
    if "lora_rank" in config:
        lora_rank = int(config["lora_rank"])
    elif "lora_rank" in model_meta:
        lora_rank = int(model_meta["lora_rank"])
    else:
        raise KeyError("Neither config nor run_metadata['model'] defines 'lora_rank'")

    if "lora_alpha" in config:
        lora_alpha = int(config["lora_alpha"])
        if "lora_alpha" in model_meta and int(model_meta["lora_alpha"]) != lora_alpha:
            raise ValueError(
                f"lora_alpha mismatch between config ({lora_alpha}) and run_metadata ({model_meta['lora_alpha']})"
            )
    elif "lora_alpha" in model_meta:
        lora_alpha = int(model_meta["lora_alpha"])
    else:
        # Earlier runs, created before alpha was fixed, recorded only lora_rank and used the PEFT default of alpha = 2r
        lora_alpha = 2 * lora_rank
    return lora_rank, lora_alpha


def _read_finished_best_summary(
    run_dir: Path,
    run_meta: Mapping[str, object],
    identity: Mapping[str, object],
) -> tuple[int, str, str, float]:
    """Read `(best_step, best_metric, best_mode, best_value)` of a finished run and check them for consistency."""
    summary = run_meta["summary"]
    if not isinstance(summary, Mapping):
        raise ValueError(f"{run_dir}: finished run has missing/invalid summary in run.json")

    best_step = int(summary["best_step"])
    best_metric = str(summary["best_metric"])
    best_mode = str(summary["best_mode"])
    best_value = float(summary["best_value"])

    if best_metric != str(identity["best_metric"]) or best_mode != str(identity["best_mode"]):
        raise ValueError(
            f"{run_dir}: run.json summary ({best_metric}, {best_mode}) disagrees with identity "
            f"({identity['best_metric']}, {identity['best_mode']})"
        )

    best_val_csv = run_dir / "best_validation.csv"
    if best_val_csv.is_file():
        best_val_df = pd.read_csv(best_val_csv)
        if len(best_val_df) != 1:
            raise ValueError(f"{best_val_csv}: expected 1 row, got {len(best_val_df)}")
        csv_step = int(best_val_df["step"].iloc[0])
        if csv_step != best_step:
            raise ValueError(f"{run_dir}: best_validation.csv step ({csv_step}) != run.json summary ({best_step})")
    return best_step, best_metric, best_mode, best_value


def build_trained_run_target(
    run_dir: Path,
    *,
    target_id: str | None = None,
) -> EvalTarget:
    """Build an `EvalTarget` from a run folder of Experiment 1 that contains `run.json`."""
    run_path = Path(run_dir).resolve()
    run_meta = runs.read_run_json(run_path)
    identity = run_meta["identity"]
    config = identity["config"]
    model_meta = identity["run_metadata"]["model"]
    snapshot = inspect_run(run_path)

    lora_rank, lora_alpha = _parse_run_lora_params(config, model_meta)
    persona_spec = config["persona_cols"]
    if isinstance(persona_spec, list):
        persona_spec = tuple(str(col) for col in persona_spec)
    include_country = bool(config["include_country"])

    status = str(run_meta["status"])
    if status == runs.STATUS_FINISHED:
        best_step, best_metric, best_mode, best_value = _read_finished_best_summary(run_path, run_meta, identity)
    else:
        best_step = snapshot.best_step
        best_metric = snapshot.best_metric
        best_mode = snapshot.best_mode
        best_value = snapshot.best_value

    resolved_id = target_id if target_id is not None else run_path.name
    return EvalTarget(
        target_id=resolved_id,
        label=f"{snapshot.size_label} | {snapshot.regime_label}",
        kind="trained_run",
        size_slug=snapshot.size_slug,
        size_label=snapshot.size_label,
        regime_slug=snapshot.regime_slug,
        regime_label=snapshot.regime_label,
        run_dir=run_path,
        cache_base_dir=runs.held_out_test_dir(run_path),
        status=status,
        base_checkpoint=str(model_meta["base"]),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        weights_dtype=str(model_meta["weights_dtype"]),
        head_temperature=float(model_meta["head_temperature"]),
        persona_cols_spec=persona_spec,
        include_country=include_country,
        best_step=best_step,
        best_metric=best_metric,
        best_mode=best_mode,
        best_value=best_value,
        has_best_ckpt=runs.best_path(run_path).is_file(),
    )


def build_off_the_shelf_target(
    size_slug: str,
    *,
    ots_cache_dir: Path,
    persona_cols_spec: PersonaColsSpec = "none",
    include_country: bool = False,
    weights_dtype: str = "bf16",
    head_temperature: float = 1.0,
) -> EvalTarget:
    """Build an `EvalTarget` for a published off-the-shelf KEV checkpoint (`r=16, alpha=32`)."""
    if size_slug not in _SIZE_LABEL_BY_SLUG:
        raise ValueError(f"Unknown model size {size_slug!r}; expected one of {sorted(_SIZE_LABEL_BY_SLUG)}")
    size_label = _SIZE_LABEL_BY_SLUG[size_slug]
    base_checkpoint = _BASE_BY_SIZE_SLUG[size_slug]
    target_id = f"kev-{size_slug}-off-the-shelf"
    return EvalTarget(
        target_id=target_id,
        label=f"{size_label} | Off-the-shelf",
        kind="off_the_shelf",
        size_slug=size_slug,
        size_label=size_label,
        regime_slug="off-the-shelf",
        regime_label="Off-the-shelf",
        run_dir=None,
        cache_base_dir=Path(ots_cache_dir).resolve() / target_id,
        status="off_the_shelf",
        base_checkpoint=base_checkpoint,
        lora_rank=SHIPPED_LORA_RANK,
        lora_alpha=SHIPPED_LORA_ALPHA,
        weights_dtype=weights_dtype,
        head_temperature=head_temperature,
        persona_cols_spec=persona_cols_spec,
        include_country=bool(include_country),
        best_step=0,
        best_metric=None,
        best_mode=None,
        best_value=None,
        has_best_ckpt=True,
    )


def discover_eval_targets(
    run_roots: Sequence[Path],
    *,
    ots_cache_dir: Path,
    include_off_the_shelf: bool = True,
    off_the_shelf_sizes: Sequence[str] | None = None,
    off_the_shelf_persona_cols: PersonaColsSpec = "none",
    off_the_shelf_include_country: bool = False,
    sizes: Sequence[str] | None = None,
    regimes: Sequence[str] | None = None,
    only_finished: bool = False,
) -> list[EvalTarget]:
    """Find the trained runs under `run_roots` and, optionally, the off-the-shelf baselines, in the order used for display.

    Each entry of `run_roots` may be a single run folder (containing `run.json`) or a parent folder whose direct
    subfolders are run folders.
    """
    allowed_sizes = set(sizes) if sizes is not None else None
    allowed_regimes = set(regimes) if regimes is not None else None

    discovered_run_dirs: list[Path] = []
    seen_resolved: set[Path] = set()
    for root in run_roots:
        root_path = Path(root).resolve()
        if not root_path.exists():
            raise FileNotFoundError(f"Run root does not exist: {root_path}")
        if (root_path / "run.json").is_file():
            candidates = [root_path]
        else:
            candidates = sorted(
                child for child in root_path.iterdir() if child.is_dir() and (child / "run.json").is_file()
            )
        for candidate in candidates:
            if candidate not in seen_resolved:
                seen_resolved.add(candidate)
                discovered_run_dirs.append(candidate)

    # Distinguish run folders with the same name under different roots by using `<parent>/<name>`
    name_counts: dict[str, int] = {}
    for run_dir in discovered_run_dirs:
        name_counts[run_dir.name] = name_counts.get(run_dir.name, 0) + 1

    trained_targets: list[EvalTarget] = []
    for run_dir in discovered_run_dirs:
        target_id = run_dir.name if name_counts[run_dir.name] == 1 else f"{run_dir.parent.name}/{run_dir.name}"
        target = build_trained_run_target(run_dir, target_id=target_id)
        if allowed_sizes is not None and target.size_slug not in allowed_sizes:
            continue
        if allowed_regimes is not None and target.regime_slug not in allowed_regimes:
            continue
        if only_finished and target.status != runs.STATUS_FINISHED:
            continue
        trained_targets.append(target)

    targets: list[EvalTarget] = []
    if include_off_the_shelf:
        if off_the_shelf_sizes is not None:
            ots_sizes = [str(slug) for slug in off_the_shelf_sizes]
        else:
            # By default, use every model size that appears among the discovered runs
            present_sizes = {t.size_slug for t in trained_targets if t.size_slug in _SIZE_LABEL_BY_SLUG}
            ots_sizes = sorted(present_sizes, key=lambda slug: _SIZE_ORDER[slug])
        for size_slug in ots_sizes:
            if allowed_sizes is not None and size_slug not in allowed_sizes:
                continue
            targets.append(
                build_off_the_shelf_target(
                    size_slug,
                    ots_cache_dir=ots_cache_dir,
                    persona_cols_spec=off_the_shelf_persona_cols,
                    include_country=off_the_shelf_include_country,
                )
            )

    targets.extend(trained_targets)
    targets.sort(
        key=lambda t: (
            _SIZE_ORDER.get(t.size_slug, 99),
            _REGIME_ORDER.get(t.regime_slug, 99),
            t.target_id,
        )
    )
    return targets


# ---------------------------------------------------------------- Reading and writing the per-dataset cache


def per_dataset_cache_dir(target: EvalTarget, dataset_name: str) -> Path:
    """Return `<target.cache_base_dir>/by_dataset/<dataset_name>/`."""
    return target.cache_base_dir / "by_dataset" / dataset_name


def _dataset_cache_signature(
    target: EvalTarget,
    dataset_name: str,
    persona_cols: Sequence[str],
    persona_spec_sha256: str,
) -> dict[str, object]:
    """Identity fields that a stored evaluation of a dataset must match."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "target_kind": target.kind,
        "dataset": str(dataset_name),
        "best_step": int(target.best_step) if target.best_step is not None else None,
        "best_metric": target.best_metric,
        "best_mode": target.best_mode,
        "base_checkpoint": target.base_checkpoint,
        "lora_rank": int(target.lora_rank),
        "lora_alpha": int(target.lora_alpha),
        "weights_dtype": target.weights_dtype,
        "head_temperature": float(target.head_temperature),
        "persona_cols": [str(col) for col in persona_cols],
        "include_country": bool(target.include_country),
        "persona_spec_sha256": persona_spec_sha256,
    }


def write_per_dataset_cache(
    target: EvalTarget,
    dataset_name: str,
    result_tuple: tuple[dict[str, float], pd.DataFrame, pd.DataFrame],
    *,
    persona_cols: Sequence[str],
    persona_spec_path: Path = DEFAULT_SPEC_PATH,
) -> Path:
    """Write the evaluation of one `(target, dataset)` pair atomically to `by_dataset/<dataset>/`."""
    metrics_dict, beta_df, partworths_df = result_tuple
    out_dir = per_dataset_cache_dir(target, dataset_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    ordered_metric_keys = [*METRIC_NAMES, "eval_wall_sec", "eval_ms_per_task"]
    metrics_payload: dict[str, float] = {}
    for metric_key in ordered_metric_keys:
        if metric_key not in metrics_dict:
            raise KeyError(f"{target.target_id}/{dataset_name}: missing expected metric {metric_key!r}")
        metrics_payload[metric_key] = float(metrics_dict[metric_key])

    beta_frame = beta_df.reset_index()
    partworths_frame = partworths_df.reset_index()

    meta_payload = {
        **_dataset_cache_signature(target, dataset_name, persona_cols, file_sha256(persona_spec_path)),
        "target_id": target.target_id,
        "best_value": float(target.best_value) if target.best_value is not None else None,
        "created": runs.now_text(),
    }

    # Write the data files first and meta.json last, so that an incomplete write is never taken as valid
    runs.write_text_atomic(out_dir / "metrics.json", json.dumps(metrics_payload, indent=2))
    runs.write_text_atomic(out_dir / "betas.csv", beta_frame.to_csv(index=False))
    runs.write_text_atomic(out_dir / "partworths.csv", partworths_frame.to_csv(index=False))
    runs.write_text_atomic(out_dir / "meta.json", json.dumps(meta_payload, indent=2))
    return out_dir


def _per_dataset_cache_matches(
    target: EvalTarget,
    dataset_name: str,
    persona_cols: Sequence[str],
    persona_spec_sha256: str,
) -> Path | None:
    """Return the cache folder of the dataset if and only if all required files exist and match the signature."""
    cache_dir = per_dataset_cache_dir(target, dataset_name)
    if not all((cache_dir / filename).is_file() for filename in PER_DATASET_FILES):
        return None
    stored_meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    expected_sig = _dataset_cache_signature(target, dataset_name, persona_cols, persona_spec_sha256)
    if all(key in stored_meta and stored_meta[key] == value for key, value in expected_sig.items()):
        return cache_dir
    return None


def _legacy_test_best_matches(
    target: EvalTarget,
    dataset_name: str,
    persona_cols: Sequence[str],
    persona_spec_sha256: str,
) -> Path | None:
    """Return the combined `run_dir/test_best/` if and only if it contains an entry for `dataset_name` that matches the signature."""
    if target.kind != "trained_run" or target.run_dir is None or target.best_step is None:
        return None
    out_dir = runs.held_out_test_dir(target.run_dir)
    required = ("meta.json", "metrics.csv", "betas.csv", "partworths.csv")
    if not all((out_dir / filename).is_file() for filename in required):
        return None

    stored_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    if dataset_name not in stored_meta["datasets"]:
        return None
    persona_by_dataset = stored_meta["persona_cols_by_dataset"]
    if dataset_name not in persona_by_dataset:
        return None

    matches = (
        int(stored_meta["best_step"]) == int(target.best_step)
        and str(stored_meta["best_metric"]) == str(target.best_metric)
        and str(stored_meta["best_mode"]) == str(target.best_mode)
        and bool(stored_meta["include_country"]) == bool(target.include_country)
        and str(stored_meta["persona_spec_sha256"]) == persona_spec_sha256
        and list(persona_by_dataset[dataset_name]) == [str(col) for col in persona_cols]
    )
    return out_dir if matches else None


def _legacy_val_best_matches(
    target: EvalTarget,
    dataset_name: str,
    persona_cols: Sequence[str],
    persona_spec_sha256: str,
) -> Path | None:
    """Return `target.run_dir` if and only if the validation files stored at `best_step` match `(target, dataset_name)`."""
    if target.kind != "trained_run" or target.run_dir is None or target.best_step is None:
        return None
    best_step = int(target.best_step)
    best_val_csv = target.run_dir / "best_validation.csv"
    betas_csv = target.run_dir / "betas" / f"best_step_{best_step:06d}.csv"
    partworths_csv = target.run_dir / "partworths" / f"best_step_{best_step:06d}.csv"
    if not (best_val_csv.is_file() and betas_csv.is_file() and partworths_csv.is_file()):
        return None

    run_meta = runs.read_run_json(target.run_dir)
    identity = run_meta["identity"]
    if str(identity["persona_spec_sha256"]) != persona_spec_sha256:
        return None
    validators_meta = identity["validators"]
    if dataset_name not in validators_meta:
        return None
    val_meta = validators_meta[dataset_name]
    if (
        list(val_meta["persona_cols"]) != [str(col) for col in persona_cols]
        or bool(val_meta["include_country"]) != bool(target.include_country)
    ):
        return None

    best_val_df = pd.read_csv(best_val_csv)
    if len(best_val_df) != 1 or int(best_val_df["step"].iloc[0]) != best_step:
        return None
    required_cols = [f"{dataset_name}/{metric_key}" for metric_key in METRIC_NAMES]
    if not all(col in best_val_df.columns for col in required_cols):
        return None
    if not all(np.isfinite(float(best_val_df[col].iloc[0])) for col in required_cols):
        return None
    return target.run_dir


def _find_legacy_step0_pkl(
    target: EvalTarget,
    dataset_name: str,
    persona_cols: Sequence[str],
    persona_spec_sha256: str,
    legacy_step0_cache_dir: Path | None,
) -> Path | None:
    """Find the most recent matching file `.cache/persona_study/step0_<dataset>_*.pkl` for an off-the-shelf model."""
    if target.kind != "off_the_shelf" or legacy_step0_cache_dir is None:
        return None
    cache_dir = Path(legacy_step0_cache_dir)
    if not cache_dir.is_dir():
        return None

    expected_persona = [str(col) for col in persona_cols]
    matched: list[tuple[float, Path]] = []
    for pkl_path in sorted(cache_dir.glob(f"step0_{dataset_name}_*.pkl")):
        payload = pickle.loads(pkl_path.read_bytes())
        cache_key = payload["key"]
        model_info = cache_key["model"]
        if str(cache_key["validator"]) != dataset_name:
            continue
        if list(cache_key["persona_cols"]) != expected_persona:
            continue
        if bool(cache_key["include_country"]) != bool(target.include_country):
            continue
        if str(cache_key["persona_spec_sha256"]) != persona_spec_sha256:
            continue
        if (
            "lora_alpha" not in model_info
            or str(model_info["base"]) != target.base_checkpoint
            or int(model_info["lora_rank"]) != target.lora_rank
            or int(model_info["lora_alpha"]) != target.lora_alpha
            or str(model_info["weights_dtype"]) != target.weights_dtype
            or float(model_info["head_temperature"]) != target.head_temperature
        ):
            continue
        matched.append((pkl_path.stat().st_mtime, pkl_path))

    if not matched:
        return None
    matched.sort(key=lambda pair: pair[0])
    return matched[-1][1]


def read_cached_eval_item(item: EvalAuditItem) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Load `(metrics_dict, beta_df, partworths_df)` for an `EvalAuditItem` in the state `CACHED`."""
    if item.state != STATUS_CACHED or item.cache_path is None or item.cache_source is None:
        raise ValueError(
            f"Cannot read uncached item ({item.target.target_id}, {item.dataset}): state={item.state}"
        )

    if item.cache_source == "per_dataset":
        metrics_dict = json.loads((item.cache_path / "metrics.json").read_text(encoding="utf-8"))
        beta_df = pd.read_csv(item.cache_path / "betas.csv").set_index("term")
        partworths_df = pd.read_csv(item.cache_path / "partworths.csv").set_index("term")
        return {k: float(v) for k, v in metrics_dict.items()}, beta_df, partworths_df

    if item.cache_source == "legacy_test_best":
        metrics_df = pd.read_csv(item.cache_path / "metrics.csv").set_index("dataset")
        if item.dataset not in metrics_df.index:
            raise KeyError(f"{item.cache_path / 'metrics.csv'} missing dataset {item.dataset!r}")
        metrics_dict = {col: float(metrics_df.loc[item.dataset, col]) for col in metrics_df.columns}
        betas_by_ds = runs._read_stacked_frames(item.cache_path / "betas.csv")
        pws_by_ds = runs._read_stacked_frames(item.cache_path / "partworths.csv")
        return metrics_dict, betas_by_ds[item.dataset], pws_by_ds[item.dataset]

    if item.cache_source == "legacy_val_best":
        if item.target.best_step is None:
            raise ValueError(f"{item.target.target_id}/{item.dataset}: legacy_val_best requires best_step")
        best_step = int(item.target.best_step)
        best_val_df = pd.read_csv(item.cache_path / "best_validation.csv")
        if len(best_val_df) != 1 or int(best_val_df["step"].iloc[0]) != best_step:
            raise ValueError(
                f"{item.cache_path / 'best_validation.csv'}: expected 1 row at step {best_step}"
            )
        metrics_dict = {
            metric_key: float(best_val_df[f"{item.dataset}/{metric_key}"].iloc[0])
            for metric_key in METRIC_NAMES
        }
        wall_col = f"{item.dataset}/eval_wall_sec"
        if wall_col in best_val_df.columns and pd.notna(best_val_df[wall_col].iloc[0]):
            metrics_dict["eval_wall_sec"] = float(best_val_df[wall_col].iloc[0])

        betas_all = pd.read_csv(item.cache_path / "betas" / f"best_step_{best_step:06d}.csv")
        pws_all = pd.read_csv(item.cache_path / "partworths" / f"best_step_{best_step:06d}.csv")
        beta_sub = betas_all[betas_all["validator"] == item.dataset].drop(columns=["validator"]).set_index("term")
        pw_sub = pws_all[pws_all["validator"] == item.dataset].drop(columns=["validator"]).set_index("term")
        if beta_sub.empty or pw_sub.empty:
            raise ValueError(
                f"{item.cache_path}: missing validator rows for {item.dataset!r} at best_step={best_step}"
            )
        return metrics_dict, beta_sub, pw_sub

    if item.cache_source == "legacy_step0_pkl":
        payload = pickle.loads(item.cache_path.read_bytes())
        metrics_dict, beta_df, partworths_df = payload["value"]
        return {k: float(v) for k, v in metrics_dict.items()}, beta_df.copy(), partworths_df.copy()

    raise ValueError(f"Unsupported cache_source {item.cache_source!r}")


# ---------------------------------------------------------------- Audit and scheduling


def audit_test_eval_plan(
    targets: Sequence[EvalTarget],
    datasets: Sequence[str],
    *,
    legacy_step0_cache_dir: Path | None = None,
    persona_spec_path: Path = DEFAULT_SPEC_PATH,
    force_recompute: bool = False,
) -> EvalPlan:
    """Audit every `(target, dataset)` pair on the CPU and assign it to `CACHED`, `SCHEDULED`, `MISSING_BEST_PT`, or `NOT_FINISHED`."""
    if not datasets:
        raise ValueError("datasets must be non-empty")
    # Validate all requested dataset names at the outset, so that misspelled names raise an error before any computation
    for dataset_name in datasets:
        get_study(dataset_name)

    persona_spec_sha256 = file_sha256(persona_spec_path)
    items: list[EvalAuditItem] = []

    for target in targets:
        for dataset_name in datasets:
            persona_cols = resolve_target_persona_cols(target, dataset_name)

            if not force_recompute:
                # 1. Check the per-dataset cache first
                per_ds_dir = _per_dataset_cache_matches(target, dataset_name, persona_cols, persona_spec_sha256)
                if per_ds_dir is not None:
                    items.append(
                        EvalAuditItem(
                            target=target,
                            dataset=dataset_name,
                            persona_cols=persona_cols,
                            state=STATUS_CACHED,
                            cache_source="per_dataset",
                            cache_path=per_ds_dir,
                            reason="Matched per-dataset cache",
                        )
                    )
                    continue

                # 2. Check the earlier storage formats: a combined test_best/, the validation files at best_step, or step0_*.pkl
                legacy_tb = _legacy_test_best_matches(target, dataset_name, persona_cols, persona_spec_sha256)
                if legacy_tb is not None:
                    items.append(
                        EvalAuditItem(
                            target=target,
                            dataset=dataset_name,
                            persona_cols=persona_cols,
                            state=STATUS_CACHED,
                            cache_source="legacy_test_best",
                            cache_path=legacy_tb,
                            reason="Matched existing monolithic test_best/",
                        )
                    )
                    continue

                legacy_val = _legacy_val_best_matches(target, dataset_name, persona_cols, persona_spec_sha256)
                if legacy_val is not None:
                    items.append(
                        EvalAuditItem(
                            target=target,
                            dataset=dataset_name,
                            persona_cols=persona_cols,
                            state=STATUS_CACHED,
                            cache_source="legacy_val_best",
                            cache_path=legacy_val,
                            reason=f"Matched saved validation artifacts at best_step={target.best_step}",
                        )
                    )
                    continue

                legacy_pkl = _find_legacy_step0_pkl(
                    target, dataset_name, persona_cols, persona_spec_sha256, legacy_step0_cache_dir
                )
                if legacy_pkl is not None:
                    items.append(
                        EvalAuditItem(
                            target=target,
                            dataset=dataset_name,
                            persona_cols=persona_cols,
                            state=STATUS_CACHED,
                            cache_source="legacy_step0_pkl",
                            cache_path=legacy_pkl,
                            reason=f"Matched legacy step-0 cache ({legacy_pkl.name})",
                        )
                    )
                    continue

            # 3. Not stored: determine whether the evaluation can run now, whether best.pt is missing, or whether training is still in progress
            if target.kind == "trained_run" and target.status != runs.STATUS_FINISHED:
                items.append(
                    EvalAuditItem(
                        target=target,
                        dataset=dataset_name,
                        persona_cols=persona_cols,
                        state=STATUS_NOT_FINISHED,
                        cache_source=None,
                        cache_path=None,
                        reason=f"Run status is {target.status!r} (wait for training to finish)",
                    )
                )
            elif target.kind == "trained_run" and not target.has_best_ckpt:
                items.append(
                    EvalAuditItem(
                        target=target,
                        dataset=dataset_name,
                        persona_cols=persona_cols,
                        state=STATUS_MISSING_BEST_PT,
                        cache_source=None,
                        cache_path=None,
                        reason="checkpoints/best.pt missing locally (pull checkpoint from cluster)",
                    )
                )
            else:
                items.append(
                    EvalAuditItem(
                        target=target,
                        dataset=dataset_name,
                        persona_cols=persona_cols,
                        state=STATUS_SCHEDULED,
                        cache_source=None,
                        cache_path=None,
                        reason="Scheduled for GPU evaluation" if not force_recompute else "Scheduled (force_recompute)",
                    )
                )

    return EvalPlan(
        targets=tuple(targets),
        datasets=tuple(datasets),
        items=tuple(items),
        cached=tuple(i for i in items if i.state == STATUS_CACHED),
        scheduled=tuple(i for i in items if i.state == STATUS_SCHEDULED),
        missing_best_pt=tuple(i for i in items if i.state == STATUS_MISSING_BEST_PT),
        not_finished=tuple(i for i in items if i.state == STATUS_NOT_FINISHED),
    )


# ---------------------------------------------------------------- GPU evaluation grouped by model


def group_scheduled_items(
    scheduled: Sequence[EvalAuditItem],
) -> list[tuple[tuple[str, int, int, str, float], list[tuple[EvalTarget, list[EvalAuditItem]]]]]:
    """Group the scheduled items by `(base_checkpoint, lora_rank, lora_alpha, weights_dtype, head_temperature)` and then by target."""
    by_model_key: dict[tuple[str, int, int, str, float], dict[str, tuple[EvalTarget, list[EvalAuditItem]]]] = {}
    for item in scheduled:
        model_key = (
            item.target.base_checkpoint,
            item.target.lora_rank,
            item.target.lora_alpha,
            item.target.weights_dtype,
            item.target.head_temperature,
        )
        targets_map = by_model_key.setdefault(model_key, {})
        if item.target.target_id not in targets_map:
            targets_map[item.target.target_id] = (item.target, [])
        targets_map[item.target.target_id][1].append(item)

    return [
        (model_key, list(targets_map.values()))
        for model_key, targets_map in by_model_key.items()
    ]


def execute_eval_plan(
    plan: EvalPlan,
    *,
    device: str = "cuda",
    max_questions: int = 1024,
    max_chars: int = 1_000_000,
    persona_spec_path: Path = DEFAULT_SPEC_PATH,
    model_builder: Callable[[str, int, int, str, float, str], object] | None = None,
    validator_builder: Callable[[str, tuple[str, ...], bool], object] | None = None,
    checkpoint_loader: Callable[[Path], dict] | None = None,
    trainable_restorer: Callable[[object, dict], None] | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run all items of `plan` in the state `SCHEDULED`, grouped by base model, and store each dataset atomically when it is complete.

    The optional functions `model_builder`, `validator_builder`, `checkpoint_loader`, and `trainable_restorer` allow
    the CPU unit tests to exercise the scheduling, grouping, checkpoint verification, and atomic storage without a GPU.
    When `model_builder` is None, the function builds `KevPointerModel` instances and `PopulationValidator` objects.
    """
    if not plan.scheduled:
        return pd.DataFrame(
            columns=["target_id", "dataset", "norm_beta_mse", "ce", "ce_over_null", "beta_mse", "eval_wall_sec", "cache_dir"]
        )

    using_default_gpu = model_builder is None
    if using_default_gpu:
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"{len(plan.scheduled)} evaluation pair(s) are SCHEDULED, but CUDA is unavailable. "
                "Run this cell on a GPU machine to populate the missing caches."
            )

    # 1. Build each distinct validator (dataset, persona_cols, include_country) once at the outset
    validators_by_key: dict[tuple[str, tuple[str, ...], bool], object] = {}
    for item in plan.scheduled:
        val_key = (item.dataset, item.persona_cols, item.target.include_country)
        if val_key in validators_by_key:
            continue
        if validator_builder is not None:
            validators_by_key[val_key] = validator_builder(*val_key)
        else:
            from src.validation import PopulationValidator

            study = get_study(item.dataset)
            choice_df = load_study_choice_df_cached(item.dataset)
            rows = study.regression_rows(choice_df)
            specs = study.regression_specs(rows)
            validators_by_key[val_key] = PopulationValidator(
                study,
                choice_df,
                specs,
                persona_cols=item.persona_cols,
                include_country=item.target.include_country,
                max_questions=max_questions,
                max_chars=max_chars,
            )

    load_ckpt_fn = checkpoint_loader if checkpoint_loader is not None else runs.load_best

    # 2. Group the scheduled items by base checkpoint and LoRA shape, so that each backbone is loaded once
    grouped = group_scheduled_items(plan.scheduled)
    completed_rows: list[dict[str, object]] = []

    for group_idx, (model_key, target_entries) in enumerate(grouped, start=1):
        base_checkpoint, lora_rank, lora_alpha, weights_dtype, head_temperature = model_key
        if show_progress:
            print(
                f"[Group {group_idx}/{len(grouped)}] Loading {base_checkpoint.split('@')[0]} "
                f"(r={lora_rank}, alpha={lora_alpha}, dtype={weights_dtype}) "
                f"for {len(target_entries)} target(s)..."
            )

        if model_builder is not None:
            model = model_builder(base_checkpoint, lora_rank, lora_alpha, weights_dtype, head_temperature, device)
            restore_fn = trainable_restorer
        else:
            from models.kev_pointer import KevPointerModel
            from src.model_state import free_gpu, get_model_lora_config, reset_trainable

            model = KevPointerModel.build(
                base_checkpoint,
                device=device,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                weights_dtype=weights_dtype,
            )
            actual_lora = get_model_lora_config(model)
            if actual_lora != (lora_rank, lora_alpha):
                raise ValueError(
                    f"Built model has LoRA {actual_lora}, expected ({lora_rank}, {lora_alpha})"
                )
            model.net.head.temperature = head_temperature
            model.eval()
            restore_fn = trainable_restorer if trainable_restorer is not None else reset_trainable

        try:
            for target, target_items in target_entries:
                if target.kind == "off_the_shelf":
                    if using_default_gpu:
                        from kev.checkpoint import Checkpoint

                        shipped_cfg = Checkpoint(base_checkpoint).adapter_config()
                        shipped_rank = int(shipped_cfg["r"])
                        shipped_alpha = int(shipped_cfg["lora_alpha"])
                        if (lora_rank, lora_alpha) != (shipped_rank, shipped_alpha):
                            raise ValueError(
                                f"Off-the-shelf {base_checkpoint} ships (r={shipped_rank}, alpha={shipped_alpha}), "
                                f"got (r={lora_rank}, alpha={lora_alpha})"
                            )
                elif target.kind == "trained_run":
                    if target.run_dir is None:
                        raise ValueError(f"Trained target {target.target_id} has run_dir=None")
                    best_payload = load_ckpt_fn(target.run_dir)
                    ckpt_step = int(best_payload["best"]["step"])
                    if target.best_step is not None and ckpt_step != int(target.best_step):
                        raise ValueError(
                            f"{target.target_id}: checkpoints/best.pt holds step {ckpt_step}, "
                            f"expected best_step={target.best_step}"
                        )
                    if restore_fn is not None:
                        restore_fn(model, best_payload["trainable"])
                else:
                    raise ValueError(f"Unknown target kind {target.kind!r}")

                for item in target_items:
                    val_key = (item.dataset, item.persona_cols, item.target.include_country)
                    validator = validators_by_key[val_key]
                    t0 = time.perf_counter()
                    result_tuple = validator.validate(model)
                    elapsed = time.perf_counter() - t0
                    cache_dir = write_per_dataset_cache(
                        target,
                        item.dataset,
                        result_tuple,
                        persona_cols=item.persona_cols,
                        persona_spec_path=persona_spec_path,
                    )
                    metrics_dict = result_tuple[0]
                    null_ce = dataset_null_ce(item.dataset)
                    completed_rows.append(
                        {
                            "target_id": target.target_id,
                            "dataset": item.dataset,
                            "norm_beta_mse": float(metrics_dict["norm_beta_mse"]),
                            "ce": float(metrics_dict["ce"]),
                            "ce_over_null": float(metrics_dict["ce"]) / null_ce,
                            "beta_mse": float(metrics_dict["beta_mse"]),
                            "eval_wall_sec": float(metrics_dict["eval_wall_sec"]),
                            "cache_dir": str(cache_dir),
                        }
                    )
                    if show_progress:
                        print(
                            f"  Cached {target.target_id} on {item.dataset}: "
                            f"norm_beta_mse={metrics_dict['norm_beta_mse']:.5f}, "
                            f"ce={metrics_dict['ce']:.5f} ({elapsed:.1f}s)"
                        )
        finally:
            del model
            if using_default_gpu:
                from src.model_state import free_gpu

                free_gpu()

    return pd.DataFrame(completed_rows)


# ---------------------------------------------------------------- Reports and plots from the stored evaluations


def load_cached_results(
    plan: EvalPlan,
    *,
    sigma_cache_path: Path | None = DEFAULT_SIGMA_CACHE_PATH,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], pd.DataFrame]]:
    """Load all items of `plan` in the state `CACHED` into `(metrics_long_df, betas_by_pair, partworths_by_pair)`.

    In addition to the stored metrics `METRIC_NAMES` (`ce`, `beta_mse`, `norm_beta_mse`, and others), the function derives
    from `betas.csv` the zero-centered OLS error `zc_raw_mse`, the standardized part-worth MSE `zc_cohen_d_mse` (using
    the standard deviation of the human outcome of each regression, `sigma_y`), `range_ratio`, `ce_over_null`, and `split`.
    """
    rows: list[dict[str, object]] = []
    betas_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    partworths_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    sigmas_by_dataset: dict[str, dict[str, float]] = {}

    for item in plan.cached:
        metrics_dict, beta_df, partworths_df = read_cached_eval_item(item)
        null_ce = dataset_null_ce(item.dataset)
        if item.dataset not in sigmas_by_dataset:
            sigmas_by_dataset[item.dataset] = load_study_sigmas(item.dataset, sigma_cache_path=sigma_cache_path)
        study = get_study(item.dataset)
        centered_metrics = compute_centered_ols_metrics(
            beta_df,
            study.attribute_specs,
            sigmas=sigmas_by_dataset[item.dataset],
            dataset_label=f"{item.target.target_id}/{item.dataset}",
        )
        row: dict[str, object] = {
            "target_id": item.target.target_id,
            "label": item.target.label,
            "kind": item.target.kind,
            "size_slug": item.target.size_slug,
            "size_label": item.target.size_label,
            "regime_slug": item.target.regime_slug,
            "regime_label": item.target.regime_label,
            "best_step": item.target.best_step,
            "dataset": item.dataset,
            "split": dataset_split_label(item.dataset),
            "cache_source": item.cache_source,
            "null_ce": null_ce,
            "ce_over_null": float(metrics_dict["ce"]) / null_ce,
            "zc_raw_mse": centered_metrics["zc_raw_mse"],
            "zc_cohen_d_mse": centered_metrics["zc_cohen_d_mse"],
            "range_ratio": centered_metrics["range_ratio"],
        }
        for metric_key in METRIC_NAMES:
            row[metric_key] = float(metrics_dict[metric_key])
        if "eval_wall_sec" in metrics_dict:
            row["eval_wall_sec"] = float(metrics_dict["eval_wall_sec"])
        if "eval_ms_per_task" in metrics_dict:
            row["eval_ms_per_task"] = float(metrics_dict["eval_ms_per_task"])
        rows.append(row)
        betas_by_pair[(item.target.target_id, item.dataset)] = beta_df
        partworths_by_pair[(item.target.target_id, item.dataset)] = partworths_df

    metrics_long_df = pd.DataFrame(rows)
    return metrics_long_df, betas_by_pair, partworths_by_pair


def build_metric_pivot_table(
    metrics_long_df: pd.DataFrame,
    *,
    metric: str = "norm_beta_mse",
    datasets: Sequence[str] = ALL_TEST_STUDY_NAMES,
) -> pd.DataFrame:
    """Arrange the stored metrics with `(size_label, regime_label)` as rows and the datasets as columns, together with a `Mean` column."""
    if metrics_long_df.empty:
        return pd.DataFrame()
    if metric not in metrics_long_df.columns:
        raise KeyError(f"Metric {metric!r} not in metrics_long_df columns {list(metrics_long_df.columns)}")

    ordered_datasets = [ds for ds in datasets if ds in set(metrics_long_df["dataset"])]
    pivot = metrics_long_df.pivot(
        index=["size_slug", "size_label", "regime_slug", "regime_label", "target_id"],
        columns="dataset",
        values=metric,
    )
    pivot = pivot[[ds for ds in ordered_datasets if ds in pivot.columns]].copy()
    pivot["Mean"] = pivot.mean(axis=1, skipna=True)
    pivot = pivot.reset_index()
    pivot["_size_ord"] = pivot["size_slug"].map(lambda s: _SIZE_ORDER.get(s, 99))
    pivot["_reg_ord"] = pivot["regime_slug"].map(lambda s: _REGIME_ORDER.get(s, 99))
    pivot = (
        pivot.sort_values(["_size_ord", "_reg_ord", "target_id"])
        .drop(columns=["size_slug", "regime_slug", "_size_ord", "_reg_ord"])
        .set_index(["size_label", "regime_label", "target_id"])
    )
    pivot.columns.name = None
    return pivot


def style_metric_pivot_table(pivot_df: pd.DataFrame, *, lower_is_better: bool = True):
    """Highlight the best value in each dataset column across all evaluated models."""
    if pivot_df.empty:
        return pivot_df.style
    styler = pivot_df.style.format("{:.5f}", na_rep="-")
    if lower_is_better:
        styler = styler.highlight_min(axis=0, props=BEST_CELL_STYLE)
    else:
        styler = styler.highlight_max(axis=0, props=BEST_CELL_STYLE)
    return styler


def plot_test_dataset_comparison(
    metrics_long_df: pd.DataFrame,
    *,
    datasets: Sequence[str],
    metric: str = "norm_beta_mse",
    ylabel: str | None = None,
    title: str | None = None,
    share_y: bool = True,
) -> Figure:
    """Plot a grouped bar comparison with a common y-axis across model sizes and test datasets."""
    if metrics_long_df.empty:
        raise ValueError("metrics_long_df is empty; no cached results available to plot")

    present_sizes = sorted(
        metrics_long_df["size_slug"].unique(),
        key=lambda slug: _SIZE_ORDER.get(slug, 99),
    )
    ordered_datasets = [ds for ds in datasets if ds in set(metrics_long_df["dataset"])]
    if not ordered_datasets:
        raise ValueError("None of the requested datasets are present in metrics_long_df")

    regime_palette = {
        "off-the-shelf": "#7f7f7f",
        **REGIME_COLORS,
    }
    n_sizes = len(present_sizes)
    fig, axes = plt.subplots(1, n_sizes, figsize=(max(6.0, 1.35 * len(ordered_datasets)) * n_sizes, 4.6), sharey=share_y)
    if n_sizes == 1:
        axes = [axes]

    all_values = metrics_long_df.loc[metrics_long_df["dataset"].isin(ordered_datasets), metric].dropna().to_numpy(dtype=float)
    y_max = float(np.max(all_values)) if all_values.size > 0 else 1.0
    y_min = min(0.0, float(np.min(all_values))) if all_values.size > 0 else 0.0
    y_pad = 0.08 * max(y_max - y_min, 1e-6)

    x_positions = np.arange(len(ordered_datasets), dtype=float)
    legend_handles: dict[str, object] = {}

    for ax, size_slug in zip(axes, present_sizes, strict=True):
        sub = metrics_long_df[metrics_long_df["size_slug"] == size_slug]
        size_label = str(sub["size_label"].iloc[0])
        target_meta = (
            sub[["target_id", "regime_slug", "regime_label"]]
            .drop_duplicates()
            .assign(_reg_ord=lambda frame: frame["regime_slug"].map(lambda s: _REGIME_ORDER.get(s, 99)))
            .sort_values(["_reg_ord", "target_id"])
        )
        duplicate_regimes = target_meta["regime_slug"].duplicated(keep=False).any()
        bar_width = 0.78 / max(len(target_meta), 1)
        offsets = (np.arange(len(target_meta)) - 0.5 * (len(target_meta) - 1)) * bar_width

        for offset, row in zip(offsets, target_meta.itertuples(index=False), strict=True):
            t_sub = sub[sub["target_id"] == row.target_id]
            legend_label = f"{row.regime_label} ({row.target_id})" if duplicate_regimes else str(row.regime_label)
            vals = []
            for ds in ordered_datasets:
                ds_match = t_sub.loc[t_sub["dataset"] == ds, metric]
                vals.append(float(ds_match.iloc[0]) if len(ds_match) > 0 else np.nan)
            bars = ax.bar(
                x_positions + offset,
                vals,
                width=bar_width * 0.92,
                color=regime_palette.get(str(row.regime_slug), "#9467bd"),
                alpha=0.88,
                label=legend_label,
            )
            if legend_label not in legend_handles:
                legend_handles[legend_label] = bars

        ax.set_title(size_label)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(ordered_datasets, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.3)
        if share_y:
            ax.set_ylim(y_min, y_max + y_pad)

    axes[0].set_ylabel(ylabel if ylabel is not None else metric)
    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="upper center",
            ncol=len(legend_handles),
            frameon=False,
            bbox_to_anchor=(0.5, 0.98),
        )
    fig.suptitle(
        title if title is not None else f"Unseen-study test performance ({metric})",
        y=1.04,
        fontsize=12,
    )
    fig.tight_layout()
    return fig
