"""CPU-only unit tests for `kreps2021`/`grummon2023` wiring and `src.test_eval_cache`."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

EXP1_DIR = Path(__file__).resolve().parents[1]
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

from data.persona_spec import DEFAULT_SPEC_PATH
from src import runs
from src.cache import file_sha256
from src.monitor import MODEL_SIZE_SPECS, SHIPPED_LORA_ALPHA, SHIPPED_LORA_RANK
from src.ols import METRIC_NAMES, evaluate_predictions
from src.studies import (
    ALL_TEST_STUDY_NAMES,
    EXTRA_TEST_STUDY_NAMES,
    TEST_STUDY_NAMES,
    get_study,
)
from src.test_eval_cache import (
    STATUS_CACHED,
    STATUS_MISSING_BEST_PT,
    STATUS_NOT_FINISHED,
    STATUS_SCHEDULED,
    audit_test_eval_plan,
    build_metric_pivot_table,
    discover_eval_targets,
    execute_eval_plan,
    load_cached_results,
    per_dataset_cache_dir,
    plot_test_dataset_comparison,
)
from src.validation import PopulationValidator

BASE_08B = MODEL_SIZE_SPECS[0][2]


def _make_fake_result(seed_val: float, dataset_name: str) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    metrics = {
        "ce": 0.50 + seed_val,
        "beta_mse": 0.01 + seed_val * 0.1,
        "norm_beta_mse": 0.10 + seed_val,
        "beta_mae": 0.05 + seed_val * 0.1,
        "beta_mape_pct": 12.0 + seed_val * 10.0,
        "spearman_rho": 0.85 - seed_val * 0.1,
        "partworth_cosine": 0.90 - seed_val * 0.1,
        "eval_wall_sec": 1.25,
        "eval_ms_per_task": 0.5,
    }
    study = get_study(dataset_name)
    beta_rows = []
    pw_rows = []
    for reg_name, attrs in study.attribute_specs.items():
        for attr_name, attr_spec in attrs.items():
            pw_rows.append(
                {
                    "term": attr_spec.ref_label,
                    "model": reg_name,
                    "attribute": attr_name,
                    "human_pop_beta": -0.25,
                    "model_pop_beta": -0.25 + seed_val,
                }
            )
            for idx, (raw_term, disp_label) in enumerate(attr_spec.non_ref_levels):
                beta_rows.append(
                    {
                        "term": raw_term,
                        "model": reg_name,
                        "human_pop_beta": 0.2 + 0.02 * idx,
                        "model_pop_beta": 0.2 + 0.02 * idx - seed_val,
                    }
                )
                pw_rows.append(
                    {
                        "term": disp_label,
                        "model": reg_name,
                        "attribute": attr_name,
                        "human_pop_beta": 0.5 + 0.02 * idx,
                        "model_pop_beta": 0.5 + 0.02 * idx - seed_val,
                    }
                )
    beta_df = pd.DataFrame(beta_rows).set_index("term")
    pw_df = pd.DataFrame(pw_rows).set_index("term")
    return metrics, beta_df, pw_df


def _create_fake_run(
    root: Path,
    run_name: str,
    *,
    regime_name: str,
    status: str = runs.STATUS_FINISHED,
    best_step: int = 256,
    with_best_ckpt: bool = True,
    legacy_test_datasets: tuple[str, ...] = (),
    base_checkpoint: str = BASE_08B,
    lora_rank: int = 128,
    lora_alpha: int = 128,
) -> Path:
    run_dir = root / run_name
    (run_dir / "checkpoints").mkdir(parents=True)
    identity = {
        "config": {
            "regime_name": regime_name,
            "train_datasets": ["wu2025"],
            "sample_size_by_dataset": {"wu2025": 40},
            "val_datasets": ["kriner2026"],
            "eval_every_by_validator": {"kriner2026": 32},
            "best_metric": "val/ce_over_null",
            "best_mode": "min",
            "persona_cols": "none",
            "include_country": False,
            "epochs": 3,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
        },
        "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
        "run_metadata": {
            "model": {
                "base": base_checkpoint,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "weights_dtype": "bf16",
                "head_temperature": 1.0,
            }
        },
        "train_items": {"wu2025": {"items": 400, "keys_sha256": "abc"}},
        "validators": {},
        "trainable_shapes": {},
        "best_metric": "val/ce_over_null",
        "best_mode": "min",
    }
    summary = (
        {
            "best_step": best_step,
            "best_metric": "val/ce_over_null",
            "best_mode": "min",
            "best_value": 0.91,
        }
        if status == runs.STATUS_FINISHED
        else None
    )
    run_json = {
        "identity": identity,
        "created": "2026-11-30T00:00:00",
        "git": {"commit": "deadbeef", "uncommitted_changes": False},
        "status": status,
        "resumes": [],
        "summary": summary,
    }
    runs.write_run_json(run_dir, run_json)
    if with_best_ckpt:
        (run_dir / "checkpoints" / "best.pt").write_bytes(b"placeholder")
    if status == runs.STATUS_FINISHED:
        pd.DataFrame([{"step": best_step, "val/ce_over_null": 0.91}]).to_csv(
            run_dir / "best_validation.csv", index=False
        )
    if legacy_test_datasets:
        fake_results = {ds: _make_fake_result(0.02, ds) for ds in legacy_test_datasets}
        runs.write_held_out_test(
            run_dir,
            fake_results,
            best={"step": best_step, "metric": "val/ce_over_null", "mode": "min", "value": 0.91},
            persona_cols_by_dataset={ds: [] for ds in legacy_test_datasets},
            include_country=False,
        )
    return run_dir


def test_kreps2021_and_grummon2023_studies_and_registry() -> None:
    """Verify frozen kreps2021, grummon2023, and grummon2023_labels studies produce exact human OLS benchmarks."""
    assert TEST_STUDY_NAMES == ("grummon2025", "kantorowicz2026", "magistro2025", "covid")
    assert EXTRA_TEST_STUDY_NAMES == ("kreps2021", "grummon2023_labels")
    assert ALL_TEST_STUDY_NAMES == (*TEST_STUDY_NAMES, *EXTRA_TEST_STUDY_NAMES)

    # Kreps 2021: 1,096 respondents x 7 binary vaccine choices = 7,672 tasks, 11 AMCE slopes
    k_study = get_study("kreps2021")
    k_df = k_study.load_choice_df()
    assert len(k_df) == 7672
    k_rows = k_study.regression_rows(k_df)
    k_specs = k_study.regression_specs(k_rows)
    k_val = PopulationValidator(k_study, k_df, k_specs, persona_cols=(), include_country=False)
    k_probs = [np.asarray(r["human_dist"], dtype=float) for r in k_val.bundle["records"]]
    k_metrics, k_betas, _ = evaluate_predictions(k_val.eval_ops, k_probs, k_val.human_choices)
    assert len(k_betas) == 11
    assert k_metrics["beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert k_metrics["norm_beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert k_betas.loc["Efficacy: 90% vs 50%", "human_pop_beta"] == pytest.approx(0.203961, abs=1e-5)

    # Grummon 2023 (calories DV): 7,943 respondents x 2 tasks (16 options) = 15,886 tasks, 8 kcal treatment slopes
    g_study = get_study("grummon2023")
    g_df = g_study.load_choice_df()
    assert len(g_df) == 15886
    g_rows = g_study.regression_rows(g_df)
    g_specs = g_study.regression_specs(g_rows)
    g_val = PopulationValidator(g_study, g_df, g_specs, persona_cols=(), include_country=False)
    g_probs = [np.asarray(r["human_dist"], dtype=float) for r in g_val.bundle["records"]]
    g_metrics, g_betas, _ = evaluate_predictions(g_val.eval_ops, g_probs, g_val.human_choices)
    assert len(g_betas) == 8
    assert g_metrics["beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert g_metrics["norm_beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert g_betas.loc["Beverage kcal | Green vs Calorie", "human_pop_beta"] == pytest.approx(-34.173158, abs=1e-4)
    assert g_betas.loc["Beverage kcal | PhysicalActivity vs Calorie", "human_pop_beta"] == pytest.approx(
        -39.121259, abs=1e-4
    )

    # Grummon 2023 (label-choice DV): 16 product rows per task, 10 label slopes (5 bev + 5 snack) matching DECISIONS.md
    gl_study = get_study("grummon2023_labels")
    gl_df = gl_study.load_choice_df()
    assert len(gl_df) == 15886
    gl_rows = gl_study.regression_rows(gl_df)
    gl_specs = gl_study.regression_specs(gl_rows)
    gl_val = PopulationValidator(gl_study, gl_df, gl_specs, persona_cols=(), include_country=False)
    gl_probs = [np.asarray(r["human_dist"], dtype=float) for r in gl_val.bundle["records"]]
    gl_metrics, gl_betas, _ = evaluate_predictions(gl_val.eval_ops, gl_probs, gl_val.human_choices)
    assert len(gl_betas) == 10
    assert gl_metrics["beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert gl_metrics["norm_beta_mse"] == pytest.approx(0.0, abs=1e-12)
    assert gl_betas.loc["Beverage choice | Green: CHOOSE OFTEN", "human_pop_beta"] == pytest.approx(0.0375, abs=1e-4)
    assert gl_betas.loc["Beverage choice | TrafficLight: CHOOSE OFTEN", "human_pop_beta"] == pytest.approx(
        0.0578, abs=1e-4
    )
    assert gl_betas.loc["Snack choice | Warning: octagons", "human_pop_beta"] == pytest.approx(-0.0313, abs=1e-4)


def test_audit_four_states_legacy_fallback_and_grouped_execution(tmp_path: Path) -> None:
    """Exercise all 4 audit states, legacy cache hits, model-grouped execution, and atomic per-dataset caching."""
    runs_root = tmp_path / "runs"
    ots_cache = tmp_path / "ots_cache"
    legacy_step0 = tmp_path / "legacy_step0"
    legacy_step0.mkdir()

    # 1. Seed 4 distinct trained run situations
    run_elec = _create_fake_run(
        runs_root,
        "kev-0.8b-electricity",
        regime_name="electricity",
        status=runs.STATUS_FINISHED,
        best_step=256,
        with_best_ckpt=True,
        legacy_test_datasets=("covid",),
    )
    run_drones = _create_fake_run(
        runs_root,
        "kev-0.8b-drones",
        regime_name="drones",
        status=runs.STATUS_FINISHED,
        best_step=512,
        with_best_ckpt=True,
        legacy_test_datasets=(),
    )
    _create_fake_run(
        runs_root,
        "kev-0.8b-drones-electricity",
        regime_name="drones_electricity",
        status=runs.STATUS_FINISHED,
        best_step=768,
        with_best_ckpt=False,  # missing best.pt -> MISSING_BEST_PT
        legacy_test_datasets=("covid",),
    )
    _create_fake_run(
        runs_root,
        "kev-4b-electricity",
        regime_name="electricity",
        status=runs.STATUS_RUNNING,  # still running -> NOT_FINISHED
        best_step=128,
        with_best_ckpt=True,
        base_checkpoint=MODEL_SIZE_SPECS[1][2],
    )

    # 2. Seed one legacy step0_*.pkl for off-the-shelf 0.8b on covid
    step0_payload = {
        "key": {
            "kind": "exp1_step0_validation",
            "validator": "covid",
            "validator_kind": "fused",
            "model": {
                "base": BASE_08B,
                "lora_rank": SHIPPED_LORA_RANK,
                "lora_alpha": SHIPPED_LORA_ALPHA,
                "weights_dtype": "bf16",
                "head_temperature": 1.0,
            },
            "persona_cols": [],
            "include_country": False,
            "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
        },
        "value": _make_fake_result(0.30, "covid"),
    }
    (legacy_step0 / "step0_covid_deadbeef.pkl").write_bytes(pickle.dumps(step0_payload))

    datasets = ("covid", "kreps2021")
    targets = discover_eval_targets(
        [runs_root],
        ots_cache_dir=ots_cache,
        include_off_the_shelf=True,
        off_the_shelf_sizes=("0.8b",),
    )
    plan = audit_test_eval_plan(targets, datasets, legacy_step0_cache_dir=legacy_step0)
    by_pair = {(item.target.target_id, item.dataset): item for item in plan.items}

    # Check all 4 states + legacy cache sources
    assert by_pair[("kev-0.8b-off-the-shelf", "covid")].state == STATUS_CACHED
    assert by_pair[("kev-0.8b-off-the-shelf", "covid")].cache_source == "legacy_step0_pkl"
    assert by_pair[("kev-0.8b-off-the-shelf", "kreps2021")].state == STATUS_SCHEDULED

    assert by_pair[("kev-0.8b-electricity", "covid")].state == STATUS_CACHED
    assert by_pair[("kev-0.8b-electricity", "covid")].cache_source == "legacy_test_best"
    assert by_pair[("kev-0.8b-electricity", "kreps2021")].state == STATUS_SCHEDULED

    assert by_pair[("kev-0.8b-drones", "covid")].state == STATUS_SCHEDULED
    assert by_pair[("kev-0.8b-drones", "kreps2021")].state == STATUS_SCHEDULED

    assert by_pair[("kev-0.8b-drones-electricity", "covid")].state == STATUS_CACHED
    assert by_pair[("kev-0.8b-drones-electricity", "kreps2021")].state == STATUS_MISSING_BEST_PT

    assert by_pair[("kev-4b-electricity", "covid")].state == STATUS_NOT_FINISHED
    assert by_pair[("kev-4b-electricity", "kreps2021")].state == STATUS_NOT_FINISHED

    # 3. Execute scheduled items with fake CPU hooks and assert model-group & validator deduplication
    model_loads: list[tuple[str, int, int]] = []
    validator_builds: list[tuple[str, tuple[str, ...], bool]] = []
    restored_steps: list[int] = []

    class _FakeModel:
        def __init__(self, key: tuple[str, int, int]):
            self.key = key
            self.active_step = 0

    class _FakeValidator:
        def __init__(self, ds: str):
            self.ds = ds

        def validate(self, model: _FakeModel):
            return _make_fake_result(0.05 + 0.0001 * model.active_step, self.ds)

    def _build_model(base: str, rank: int, alpha: int, _dtype: str, _temp: float, _dev: str) -> _FakeModel:
        model_loads.append((base, rank, alpha))
        return _FakeModel((base, rank, alpha))

    def _build_validator(ds: str, persona_cols: tuple[str, ...], include_country: bool) -> _FakeValidator:
        validator_builds.append((ds, persona_cols, include_country))
        return _FakeValidator(ds)

    step_by_dir = {run_elec.resolve(): 256, run_drones.resolve(): 512}

    def _load_ckpt(run_dir: Path) -> dict:
        return {"best": {"step": step_by_dir[run_dir.resolve()]}, "trainable": {"step": step_by_dir[run_dir.resolve()]}}

    def _restore(model: _FakeModel, trainable: dict) -> None:
        model.active_step = int(trainable["step"])
        restored_steps.append(model.active_step)

    completed_df = execute_eval_plan(
        plan,
        device="cpu",
        model_builder=_build_model,
        validator_builder=_build_validator,
        checkpoint_loader=_load_ckpt,
        trainable_restorer=_restore,
        show_progress=False,
    )

    assert len(completed_df) == 4  # ots/kreps2021, elec/kreps2021, drones/covid, drones/kreps2021
    # 2 model loads total: (0.8b, 16, 32) for off-the-shelf and (0.8b, 128, 128) shared by electricity + drones!
    assert len(model_loads) == 2
    assert (BASE_08B, SHIPPED_LORA_RANK, SHIPPED_LORA_ALPHA) in model_loads
    assert (BASE_08B, 128, 128) in model_loads
    # Each unique dataset validator built exactly once!
    assert len(validator_builds) == 2
    assert sorted(restored_steps) == [256, 512]

    # 4. Re-audit: every previously scheduled pair is now CACHED (per_dataset)
    plan_after = audit_test_eval_plan(targets, datasets, legacy_step0_cache_dir=legacy_step0)
    assert len(plan_after.scheduled) == 0
    assert len(plan_after.cached) == 7
    after_by_pair = {(item.target.target_id, item.dataset): item for item in plan_after.items}
    assert after_by_pair[("kev-0.8b-electricity", "kreps2021")].cache_source == "per_dataset"
    assert per_dataset_cache_dir(after_by_pair[("kev-0.8b-electricity", "kreps2021")].target, "kreps2021").is_dir()

    # 5. Load cached results, pivot, and render shared-y plot cleanly
    metrics_long, betas_by_pair, pws_by_pair = load_cached_results(plan_after)
    assert len(metrics_long) == 7
    assert set(METRIC_NAMES).issubset(metrics_long.columns)
    assert ("kev-0.8b-electricity", "kreps2021") in betas_by_pair
    assert ("kev-0.8b-electricity", "kreps2021") in pws_by_pair

    pivot = build_metric_pivot_table(metrics_long, metric="norm_beta_mse", datasets=datasets)
    assert list(pivot.columns) == ["covid", "kreps2021", "Mean"]

    fig = plot_test_dataset_comparison(metrics_long, datasets=datasets, metric="norm_beta_mse", share_y=True)
    plt.close(fig)

    # 6. Signature invalidation: changing best_step invalidates per-dataset cache for that run only
    run_meta = runs.read_run_json(run_drones)
    run_meta["summary"]["best_step"] = 999
    runs.write_run_json(run_drones, run_meta)
    pd.DataFrame([{"step": 999, "val/ce_over_null": 0.89}]).to_csv(run_drones / "best_validation.csv", index=False)

    targets_updated = discover_eval_targets(
        [runs_root], ots_cache_dir=ots_cache, include_off_the_shelf=True, off_the_shelf_sizes=("0.8b",)
    )
    plan_invalidated = audit_test_eval_plan(targets_updated, datasets, legacy_step0_cache_dir=legacy_step0)
    inv_by_pair = {(item.target.target_id, item.dataset): item for item in plan_invalidated.items}
    assert inv_by_pair[("kev-0.8b-drones", "covid")].state == STATUS_SCHEDULED
    assert inv_by_pair[("kev-0.8b-drones", "kreps2021")].state == STATUS_SCHEDULED
    assert inv_by_pair[("kev-0.8b-electricity", "kreps2021")].state == STATUS_CACHED


def test_execute_eval_plan_fails_fast_on_best_step_mismatch(tmp_path: Path) -> None:
    """Loading a best.pt whose step disagrees with run.json must raise ValueError immediately."""
    runs_root = tmp_path / "runs"
    _create_fake_run(runs_root, "kev-0.8b-drones", regime_name="drones", best_step=512, with_best_ckpt=True)
    targets = discover_eval_targets([runs_root], ots_cache_dir=tmp_path / "ots", include_off_the_shelf=False)
    plan = audit_test_eval_plan(targets, ("kreps2021",))
    assert len(plan.scheduled) == 1

    with pytest.raises(ValueError, match="holds step 128, expected best_step=512"):
        execute_eval_plan(
            plan,
            device="cpu",
            model_builder=lambda *_: object(),
            validator_builder=lambda *_: object(),
            checkpoint_loader=lambda _p: {"best": {"step": 128}, "trainable": {}},
            trainable_restorer=lambda _m, _t: None,
            show_progress=False,
        )
