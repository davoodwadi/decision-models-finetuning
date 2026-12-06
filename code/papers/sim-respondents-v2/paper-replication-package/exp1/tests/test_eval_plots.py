"""CPU unit tests of the centered OLS metrics, the reading of earlier validation records, and the figures in the style of the manuscript."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

EXP1_DIR = Path(__file__).resolve().parents[1]
if str(EXP1_DIR) not in sys.path:
    sys.path.insert(0, str(EXP1_DIR))

from data.persona_spec import DEFAULT_SPEC_PATH
from src.cache import file_sha256
from src.eval_plots import (
    FOUR_OLS_METRICS,
    build_multi_metric_summary_table,
    plot_dataset_slopes,
    plot_metric_dumbbell,
    plot_scaling_by_dataset,
    plot_scaling_curves,
    plot_training_gain_grid,
)
from src.ols import AttributeSpec, centered_partworths_df, compute_centered_ols_metrics
from src.studies import ALL_EVAL_STUDY_NAMES, TEST_STUDY_NAMES, VAL_STUDY_NAMES
from src.test_eval_cache import (
    STATUS_CACHED,
    STATUS_SCHEDULED,
    audit_test_eval_plan,
    build_trained_run_target,
    load_cached_results,
    load_study_sigmas,
)


# ---------------------------------------------------------------- Invariance properties of the centered OLS metrics


def _sample_reg_specs() -> dict[str, dict[str, AttributeSpec]]:
    return {
        "reg_a": {
            "attr_1": AttributeSpec(
                ref_label="reg_a | A0",
                non_ref_levels=(("reg_a | A1", "reg_a | A1"), ("reg_a | A2", "reg_a | A2")),
            ),
        },
        "reg_b": {
            "attr_2": AttributeSpec(
                ref_label="reg_b | B0",
                non_ref_levels=(
                    ("reg_b | B1", "reg_b | B1"),
                    ("reg_b | B2", "reg_b | B2"),
                    ("reg_b | B3", "reg_b | B3"),
                ),
            ),
        },
    }


def _sample_betas_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "human_pop_beta": [0.20, -0.10, 0.40, 0.15, -0.25],
            "model_pop_beta": [0.35, -0.05, 0.80, 0.25, -0.45],
        },
        index=["reg_a | A1", "reg_a | A2", "reg_b | B1", "reg_b | B2", "reg_b | B3"],
    )


def test_centered_ols_reference_category_and_unit_scaling_invariance() -> None:
    reg_specs = _sample_reg_specs()
    betas = _sample_betas_df()
    sigmas = {"reg_a": 0.5, "reg_b": 1.2}

    base_metrics = compute_centered_ols_metrics(betas, reg_specs, sigmas=sigmas)

    # Shifting the raw coefficients of all levels of an attribute by a constant corresponds to changing the reference level.
    # Under dummy coding with the reference at 0, changing the reference from A0 to A1 replaces (A1, A2) with (-A1, A2 - A1).
    shifted = betas.copy()
    for col in ("human_pop_beta", "model_pop_beta"):
        a1 = float(betas.loc["reg_a | A1", col])
        a2 = float(betas.loc["reg_a | A2", col])
        shifted.loc["reg_a | A1", col] = -a1
        shifted.loc["reg_a | A2", col] = a2 - a1
    shifted_metrics = compute_centered_ols_metrics(shifted, reg_specs, sigmas=sigmas)

    assert shifted_metrics["zc_raw_mse"] == pytest.approx(base_metrics["zc_raw_mse"], rel=1e-12)
    assert shifted_metrics["zc_cohen_d_mse"] == pytest.approx(base_metrics["zc_cohen_d_mse"], rel=1e-12)
    assert shifted_metrics["range_ratio"] == pytest.approx(base_metrics["range_ratio"], rel=1e-12)

    # Multiplying the outcome by c = 100 (e.g., from probabilities to calories) scales the coefficients and sigma_y by 100.
    scale = 100.0
    scaled_betas = betas * scale
    scaled_sigmas = {k: v * scale for k, v in sigmas.items()}
    scaled_metrics = compute_centered_ols_metrics(scaled_betas, reg_specs, sigmas=scaled_sigmas)

    assert scaled_metrics["zc_cohen_d_mse"] == pytest.approx(base_metrics["zc_cohen_d_mse"], rel=1e-12)
    assert scaled_metrics["range_ratio"] == pytest.approx(base_metrics["range_ratio"], rel=1e-12)
    assert scaled_metrics["zc_raw_mse"] == pytest.approx(base_metrics["zc_raw_mse"] * (scale**2), rel=1e-12)


def test_centered_ols_fails_fast_on_bad_sigmas_or_term_mismatch() -> None:
    reg_specs = _sample_reg_specs()
    betas = _sample_betas_df()

    with pytest.raises(ValueError, match="non-positive|finite"):
        centered_partworths_df(betas, reg_specs, sigmas={"reg_a": 0.0, "reg_b": 1.0})

    with pytest.raises(KeyError, match="reg_b"):
        centered_partworths_df(betas, reg_specs, sigmas={"reg_a": 0.5})

    with pytest.raises(ValueError, match="term mismatch"):
        centered_partworths_df(betas.iloc[:-1], reg_specs, sigmas={"reg_a": 0.5, "reg_b": 1.0})


# ---------------------------------------------------------------- Earlier validation storage and the cache of standard deviations


def _write_synthetic_val_run(
    run_dir: Path,
    *,
    dataset: str = "kriner2026",
    best_step: int = 128,
    persona_cols: list[str] | None = None,
) -> Path:
    """Create a minimal finished run folder containing the validation files stored at `best_step`."""
    from src.monitor import MODEL_SIZE_SPECS
    from src.studies import get_study

    study = get_study(dataset)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "betas").mkdir(exist_ok=True)
    (run_dir / "partworths").mkdir(exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "checkpoints" / "best.pt").write_bytes(b"dummy")

    val_persona_cols = ["age", "gender"] if persona_cols is None else list(persona_cols)
    run_meta = {
        "status": "finished",
        "created": "2026-11-30T00:00:00",
        "git": {"commit": "deadbeef", "uncommitted_changes": False},
        "resumes": [],
        "identity": {
            "config": {
                "regime_name": "electricity",
                "train_datasets": ["wu2025"],
                "sample_size_by_dataset": {"wu2025": 40},
                "val_datasets": [dataset],
                "eval_every_by_validator": {dataset: 32},
                "best_metric": "val/ce_over_null",
                "best_mode": "min",
                "persona_cols": "all",
                "include_country": False,
                "epochs": 3,
                "lora_rank": 128,
                "lora_alpha": 128,
            },
            "persona_spec_sha256": file_sha256(DEFAULT_SPEC_PATH),
            "run_metadata": {
                "model": {
                    "base": MODEL_SIZE_SPECS[0][2],
                    "lora_rank": 128,
                    "lora_alpha": 128,
                    "weights_dtype": "bf16",
                    "head_temperature": 1.0,
                }
            },
            "train_items": {"wu2025": {"items": 400, "keys_sha256": "abc"}},
            "validators": {
                dataset: {"persona_cols": val_persona_cols, "include_country": False},
            },
            "best_metric": "val/ce_over_null",
            "best_mode": "min",
        },
        "summary": {
            "best_step": best_step,
            "best_metric": "val/ce_over_null",
            "best_mode": "min",
            "best_value": 0.90,
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")

    # Write best_validation.csv in the wide `<dataset>/<metric>` layout of the training runs
    pd.DataFrame(
        [
            {
                "step": best_step,
                f"{dataset}/ce": 0.62,
                f"{dataset}/beta_mse": 0.006,
                f"{dataset}/norm_beta_mse": 0.15,
                f"{dataset}/beta_mae": 0.05,
                f"{dataset}/beta_mape_pct": 12.0,
                f"{dataset}/spearman_rho": 0.88,
                f"{dataset}/partworth_cosine": 0.91,
                f"{dataset}/eval_wall_sec": 1.0,
                f"{dataset}/eval_ms_per_task": 0.5,
            }
        ]
    ).to_csv(run_dir / "best_validation.csv", index=False)

    # Write betas/best_step_XXXXXX.csv and partworths/best_step_XXXXXX.csv consistent with the attribute specifications of the study
    beta_rows = []
    pw_rows = []
    for reg_name, attrs in study.attribute_specs.items():
        for attr_name, attr_spec in attrs.items():
            pw_rows.append(
                {
                    "validator": dataset,
                    "model": reg_name,
                    "attribute": attr_name,
                    "term": attr_spec.ref_label,
                    "human_pop_beta": -0.20,
                    "model_pop_beta": -0.18,
                }
            )
            for idx, (raw_term, disp_label) in enumerate(attr_spec.non_ref_levels):
                beta_rows.append(
                    {
                        "validator": dataset,
                        "model": reg_name,
                        "term": raw_term,
                        "human_pop_beta": 0.10 * (idx + 1),
                        "model_pop_beta": 0.08 * (idx + 1),
                    }
                )
                pw_rows.append(
                    {
                        "validator": dataset,
                        "model": reg_name,
                        "attribute": attr_name,
                        "term": disp_label,
                        "human_pop_beta": 0.20 * (idx + 1),
                        "model_pop_beta": 0.18 * (idx + 1),
                    }
                )
    pd.DataFrame(beta_rows).to_csv(run_dir / "betas" / f"best_step_{best_step:06d}.csv", index=False)
    pd.DataFrame(pw_rows).to_csv(run_dir / "partworths" / f"best_step_{best_step:06d}.csv", index=False)
    return run_dir


def test_legacy_val_best_cache_hit_and_persona_mismatch(tmp_path: Path) -> None:
    from src.studies import get_study
    from src.test_eval_cache import _STUDY_SIGMA_CACHE, load_study_choice_df_cached, resolve_target_persona_cols

    # Create a local cache of standard deviations that matches the row count and regression names of kriner2026
    n_rows = len(load_study_choice_df_cached("kriner2026"))
    kriner_regs = {reg: 0.5 for reg in get_study("kriner2026").attribute_specs}
    sigma_cache = tmp_path / "study_sigmas.json"
    sigma_cache.write_text(
        json.dumps({"kriner2026": {"num_choice_rows": n_rows, "sigmas": kriner_regs}}),
        encoding="utf-8",
    )
    _STUDY_SIGMA_CACHE.pop("kriner2026", None)

    run_dir = _write_synthetic_val_run(
        tmp_path / "kev-0.8b-electricity",
        dataset="kriner2026",
        persona_cols=["age"],
    )
    target = build_trained_run_target(run_dir)
    expected_cols = list(resolve_target_persona_cols(target, "kriner2026"))
    _write_synthetic_val_run(run_dir, dataset="kriner2026", persona_cols=expected_cols)
    target = build_trained_run_target(run_dir)

    plan = audit_test_eval_plan([target], ["kriner2026"])
    assert len(plan.items) == 1
    assert plan.items[0].state == STATUS_CACHED
    assert plan.items[0].cache_source == "legacy_val_best"

    metrics_df, betas_by_pair, pw_by_pair = load_cached_results(plan, sigma_cache_path=sigma_cache)
    assert len(metrics_df) == 1
    assert metrics_df["split"].iloc[0] == "validation"
    assert np.isfinite(float(metrics_df["zc_raw_mse"].iloc[0]))
    assert np.isfinite(float(metrics_df["zc_cohen_d_mse"].iloc[0]))
    assert np.isfinite(float(metrics_df["range_ratio"].iloc[0]))
    assert (target.target_id, "kriner2026") in betas_by_pair
    assert (target.target_id, "kriner2026") in pw_by_pair
    _STUDY_SIGMA_CACHE.pop("kriner2026", None)

    # A validator with different persona_cols must not be treated as a cache hit
    _write_synthetic_val_run(run_dir, dataset="kriner2026", persona_cols=["age"])
    target_mismatch = build_trained_run_target(run_dir)
    plan_mismatch = audit_test_eval_plan([target_mismatch], ["kriner2026"])
    assert plan_mismatch.items[0].state == STATUS_SCHEDULED


def test_load_study_sigmas_reads_cached_json(tmp_path: Path) -> None:
    from src.test_eval_cache import _STUDY_SIGMA_CACHE, load_study_choice_df_cached

    n_rows = len(load_study_choice_df_cached("grummon2023_labels"))
    expected = {"grummon2023_labels/bev": 0.25, "grummon2023_labels/snack": 0.24}
    sigma_cache = tmp_path / "study_sigmas.json"
    sigma_cache.write_text(
        json.dumps({"grummon2023_labels": {"num_choice_rows": n_rows, "sigmas": expected}}),
        encoding="utf-8",
    )
    _STUDY_SIGMA_CACHE.pop("grummon2023_labels", None)
    loaded = load_study_sigmas("grummon2023_labels", sigma_cache_path=sigma_cache)
    assert loaded == expected
    _STUDY_SIGMA_CACHE.pop("grummon2023_labels", None)


# ---------------------------------------------------------------- Rendering of all views of eval_plots without a display


def _synthetic_partial_metrics_df() -> pd.DataFrame:
    """Build a table with partially stored evaluations (0.8B with all four regimes, 4B with some datasets, and 9B with the off-the-shelf and Electricity models)."""
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    size_labels = {"0.8b": "KEV-0.8B", "4b": "KEV-4B", "9b": "KEV-9B"}
    regime_labels = {
        "off-the-shelf": "Off-the-shelf",
        "electricity": "Electricity",
        "drones": "Drones",
        "drones-electricity": "Drones + Electricity",
    }

    for size_slug in ("0.8b", "4b", "9b"):
        regimes = (
            ("off-the-shelf", "electricity", "drones", "drones-electricity")
            if size_slug == "0.8b"
            else ("off-the-shelf", "electricity")
        )
        for regime_slug in regimes:
            for ds in ALL_EVAL_STUDY_NAMES:
                # Simulate missing evaluations of the three additional test datasets for the 4B Electricity model
                if size_slug == "4b" and regime_slug == "electricity" and ds not in (*VAL_STUDY_NAMES, *TEST_STUDY_NAMES):
                    continue
                scale = 1.0 if regime_slug == "off-the-shelf" else 0.35
                base = float(rng.uniform(0.005, 0.04)) * scale
                rows.append(
                    {
                        "target_id": f"kev-{size_slug}-{regime_slug}",
                        "size_slug": size_slug,
                        "size_label": size_labels[size_slug],
                        "regime_slug": regime_slug,
                        "regime_label": regime_labels[regime_slug],
                        "dataset": ds,
                        "split": "validation" if ds in VAL_STUDY_NAMES else "test",
                        "beta_mse": base,
                        "zc_raw_mse": base * 0.4,
                        "zc_cohen_d_mse": base * 0.8,
                        "norm_beta_mse": float(rng.uniform(0.04, 0.35)) * (1.0 if regime_slug == "off-the-shelf" else 0.55),
                        "ce_over_null": 1.25 if regime_slug == "off-the-shelf" else 0.90,
                        "range_ratio": 1.6 if regime_slug == "off-the-shelf" else 0.75,
                    }
                )
    return pd.DataFrame(rows)


def test_all_eval_plots_render_headlessly_with_partial_caches(tmp_path: Path) -> None:
    metrics_df = _synthetic_partial_metrics_df()

    # View 1: dumbbell plots for the four OLS metrics and ce_over_null
    for metric in (*FOUR_OLS_METRICS, "ce_over_null"):
        fig = plot_metric_dumbbell(metrics_df, metric=metric, datasets=ALL_EVAL_STUDY_NAMES)
        assert len(fig.axes) == 3
        plt.close(fig)

    # View 2: grid of training-gain ratios with four columns
    fig_gain = plot_training_gain_grid(metrics_df, datasets=ALL_EVAL_STUDY_NAMES)
    assert len(fig_gain.axes) == 3 * len(FOUR_OLS_METRICS)
    plt.close(fig_gain)

    # Views 3a and 3b: curves across model sizes and a 3 by 3 grid by dataset
    fig_scale = plot_scaling_curves(metrics_df, datasets=TEST_STUDY_NAMES)
    assert len(fig_scale.axes) == len(FOUR_OLS_METRICS)
    plt.close(fig_scale)

    fig_grid = plot_scaling_by_dataset(metrics_df, metric="zc_cohen_d_mse", datasets=ALL_EVAL_STUDY_NAMES)
    assert len(fig_grid.axes) == 9
    plt.close(fig_grid)

    # Summary table
    summary_core = build_multi_metric_summary_table(metrics_df, datasets=TEST_STUDY_NAMES)
    assert not summary_core.empty
    assert "zc_cohen_d_mse_pct_vs_ots" in summary_core.columns
    assert pd.isna(summary_core.loc[("KEV-0.8B", "Off-the-shelf"), "zc_cohen_d_mse_pct_vs_ots"])
    assert np.isfinite(float(summary_core.loc[("KEV-9B", "Electricity"), "zc_cohen_d_mse_pct_vs_ots"]))

    # View 4: attribute part-worths of single datasets in all four modes
    from src.studies import get_study
    from src.test_eval_cache import _STUDY_SIGMA_CACHE, load_study_choice_df_cached

    study = get_study("grummon2023_labels")
    n_rows = len(load_study_choice_df_cached("grummon2023_labels"))
    sigma_cache = tmp_path / "study_sigmas.json"
    sigma_cache.write_text(
        json.dumps(
            {
                "grummon2023_labels": {
                    "num_choice_rows": n_rows,
                    "sigmas": {"grummon2023_labels/bev": 0.2421, "grummon2023_labels/snack": 0.2421},
                }
            }
        ),
        encoding="utf-8",
    )
    _STUDY_SIGMA_CACHE.pop("grummon2023_labels", None)

    betas_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    pw_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    raw_terms = [
        raw_term
        for attrs in study.attribute_specs.values()
        for attr_spec in attrs.values()
        for raw_term, _ in attr_spec.non_ref_levels
    ]
    pw_terms = [
        label
        for attrs in study.attribute_specs.values()
        for attr_spec in attrs.values()
        for label in (attr_spec.ref_label, *(disp for _, disp in attr_spec.non_ref_levels))
    ]
    for tid in metrics_df.loc[metrics_df["dataset"] == "grummon2023_labels", "target_id"].unique():
        betas_by_pair[(tid, "grummon2023_labels")] = pd.DataFrame(
            {
                "human_pop_beta": np.linspace(-0.10, 0.20, len(raw_terms)),
                "model_pop_beta": np.linspace(-0.15, 0.25, len(raw_terms)),
            },
            index=raw_terms,
        )
        pw_by_pair[(tid, "grummon2023_labels")] = pd.DataFrame(
            {
                "human_pop_beta": np.linspace(-0.5, 0.5, len(pw_terms)),
                "model_pop_beta": np.linspace(-0.6, 0.6, len(pw_terms)),
            },
            index=pw_terms,
        )

    for mode in ("raw", "centered", "y_standardized", "cohen_d", "normalized"):
        fig_slopes = plot_dataset_slopes(
            "grummon2023_labels",
            metrics_df,
            betas_by_pair,
            pw_by_pair,
            mode=mode,
            sigma_cache_path=sigma_cache,
        )
        assert len(fig_slopes.axes) == 3
        if mode in ("y_standardized", "cohen_d"):
            assert fig_slopes.axes[0].get_xlabel() == "Standardized part-worth"
        plt.close(fig_slopes)
    _STUDY_SIGMA_CACHE.pop("grummon2023_labels", None)


def test_manuscript_asset_layer_labels_filtering_and_validation_curves(tmp_path: Path) -> None:
    """Verify the terminology of the figures, the filtering of regressions, the computation of the validation curves, and the export of files."""
    import matplotlib.pyplot as plt
    from src.eval_plots import (
        MANUSCRIPT_ROW_GROUPS,
        METRIC_PLOT_SPECS,
        load_validation_curve_history,
        plot_dataset_slopes,
        plot_metric_dumbbell,
        plot_training_curves,
        save_figure_assets,
    )
    from src.ols import compute_centered_ols_metrics
    from src.studies import get_study
    from src.test_eval_cache import _STUDY_SIGMA_CACHE, load_study_choice_df_cached

    # 1. Verify that the axis labels use the terminology of the manuscript (and never "Cohen's d")
    assert METRIC_PLOT_SPECS["zc_cohen_d_mse"].short_title == "Standardized part-worth MSE"
    assert METRIC_PLOT_SPECS["zc_cohen_d_mse"].xlabel == "Standardized part-worth MSE"
    for spec in METRIC_PLOT_SPECS.values():
        assert "cohen" not in spec.short_title.lower()
        assert "cohen" not in spec.xlabel.lower()

    # 2. Verify show_title=False, MANUSCRIPT_ROW_GROUPS, and save_figure_assets (.png and .pdf)
    metrics_df = _synthetic_partial_metrics_df()
    fig_overall = plot_metric_dumbbell(
        metrics_df,
        metric="zc_cohen_d_mse",
        row_groups=MANUSCRIPT_ROW_GROUPS,
        include_summary_rows=False,
        show_title=False,
    )
    assert fig_overall._suptitle is None
    assert fig_overall.axes[0].get_xlabel() == "Standardized part-worth MSE"
    png_path, pdf_path = save_figure_assets(fig_overall, tmp_path / "fig-results-overall", dpi=100)
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    plt.close(fig_overall)

    # 3. Verify regression_filter, strip_regression_prefix, and divider_after_terms on a study with several regressions
    study_kant = get_study("kantorowicz2026")
    n_rows_kant = len(load_study_choice_df_cached("kantorowicz2026"))
    sigma_cache = tmp_path / "study_sigmas.json"
    sigma_cache.write_text(
        json.dumps(
            {
                "kantorowicz2026": {
                    "num_choice_rows": n_rows_kant,
                    "sigmas": {"kantorowicz2026/computers": 0.5, "kantorowicz2026/laundry": 0.5},
                },
                "kriner2026": {
                    "num_choice_rows": len(load_study_choice_df_cached("kriner2026")),
                    "sigmas": {"kriner2026": 0.5},
                },
            }
        ),
        encoding="utf-8",
    )
    _STUDY_SIGMA_CACHE.pop("kantorowicz2026", None)
    _STUDY_SIGMA_CACHE.pop("kriner2026", None)

    kant_records = [
        {"term": raw_term, "model": reg_name}
        for reg_name, attrs in study_kant.attribute_specs.items()
        for attr_spec in attrs.values()
        for raw_term, _ in attr_spec.non_ref_levels
    ]
    betas_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    pw_by_pair: dict[tuple[str, str], pd.DataFrame] = {}
    for tid in metrics_df.loc[metrics_df["dataset"] == "kantorowicz2026", "target_id"].unique():
        df_b = pd.DataFrame(kant_records).set_index("term")
        df_b["human_pop_beta"] = np.linspace(-0.2, 0.2, len(df_b))
        df_b["model_pop_beta"] = np.linspace(-0.25, 0.25, len(df_b))
        betas_by_pair[(tid, "kantorowicz2026")] = df_b

    fig_laptops = plot_dataset_slopes(
        "kantorowicz2026",
        metrics_df,
        betas_by_pair,
        pw_by_pair,
        mode="y_standardized",
        sigma_cache_path=sigma_cache,
        regression_filter="kantorowicz2026/computers",
        strip_regression_prefix=True,
        divider_after_terms=("Price: $500",),
        show_title=False,
    )
    tick_labels = [t.get_text() for t in fig_laptops.axes[0].get_yticklabels()]
    assert len(tick_labels) == 28
    assert all(" | " not in lbl for lbl in tick_labels)
    assert fig_laptops.axes[0].get_xlabel() == "Standardized part-worth"
    plt.close(fig_laptops)

    # 4. Verify that load_validation_curve_history computes the standardized MSE exactly and that plot_training_curves renders
    study_kr = get_study("kriner2026")
    kr_terms = [
        raw_term
        for attrs in study_kr.attribute_specs.values()
        for attr_spec in attrs.values()
        for raw_term, _ in attr_spec.non_ref_levels
    ]
    run_dir = tmp_path / "kev-0.8b-drones-electricity"
    (run_dir / "betas").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "finished",
                "identity": {
                    "config": {
                        "regime_name": "drones_electricity",
                        "val_datasets": ["kriner2026"],
                    },
                    # Include an actual kev-9b revision that contains the characters `4b`, to guard against confusing the revision with a model size
                    "run_metadata": {"model": {"base": "jaredpalmer/kev-9b@db029f08b290afd9fee4aa4bbcd9ae48602d1eb0"}},
                },
                "summary": {"best_step": 128, "total_steps": 256, "epochs": 3},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"step": [1, 128, 256], "ce_loss": [0.9, 0.6, 0.55]}).to_csv(run_dir / "steps.csv", index=False)
    pd.DataFrame(
        {
            "step": [0, 128],
            "val/ce_over_null": [1.2, 0.88],
            "kriner2026/norm_beta_mse": [0.15, 0.04],
        }
    ).to_csv(run_dir / "val_history.csv", index=False)

    expected_step128_mse = None
    for step_int, scale in ((0, 0.15), (128, 0.04)):
        step_df = pd.DataFrame(
            {
                "validator": "kriner2026",
                "term": kr_terms,
                "model": "kriner2026",
                "human_pop_beta": np.linspace(-0.2, 0.2, len(kr_terms)),
                "model_pop_beta": np.linspace(-0.2, 0.2, len(kr_terms)) + scale,
            }
        )
        step_df.to_csv(run_dir / "betas" / f"step_{step_int:06d}.csv", index=False)
        if step_int == 128:
            expected_step128_mse = compute_centered_ols_metrics(
                step_df.set_index("term"),
                study_kr.attribute_specs,
                sigmas={"kriner2026": 0.5},
            )["zc_cohen_d_mse"]

    bundle = load_validation_curve_history(run_dir, sigma_cache_path=sigma_cache)
    assert bundle.size_slug == "9b"
    assert bundle.regime_slug == "drones-electricity"
    assert bundle.best_step == 128
    assert np.isclose(float(bundle.val_df.loc[bundle.val_df["step"] == 128, "val/zc_cohen_d_mse"].iloc[0]), expected_step128_mse)

    fig_curves = plot_training_curves([bundle], show_title=False)
    assert fig_curves.axes[2].get_ylabel() == "Validation standardized\npart-worth MSE"
    plt.close(fig_curves)

    # A missing CSV file of step coefficients must raise FileNotFoundError
    (run_dir / "betas" / "step_000128.csv").unlink()
    with pytest.raises(FileNotFoundError, match="step_000128.csv"):
        load_validation_curve_history(run_dir, sigma_cache_path=sigma_cache)

    _STUDY_SIGMA_CACHE.pop("kantorowicz2026", None)
    _STUDY_SIGMA_CACHE.pop("kriner2026", None)
