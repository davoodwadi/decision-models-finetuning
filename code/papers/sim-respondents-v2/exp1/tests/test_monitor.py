"""CPU unit tests for `src.monitor` live run inspection, baseline loading, and plotting."""

from __future__ import annotations

import json
import math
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
from src.cache import file_sha256
from src.monitor import (
    MODEL_SIZE_SPECS,
    build_stability_table,
    build_status_table,
    build_test_comparison_table,
    compute_dashboard_ylims,
    discover_size_regime_runs,
    inspect_run,
    load_shipped_baselines,
    plot_matrix_overlays,
    plot_run_dashboard,
)
from src.ols import METRIC_NAMES


def _write_synthetic_run(
    run_dir: Path,
    *,
    base_checkpoint: str,
    regime_name: str,
    status: str,
    steps_done: int,
    include_nan: bool = False,
    with_test_best: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    run_json = {
        "created": "2026-11-30T09:00:00",
        "status": status,
        "summary": None,
        "identity": {
            "config": {
                "regime_name": regime_name,
                "train_datasets": ["wu2025"],
                "sample_size_by_dataset": {"wu2025": 40},
                "val_datasets": ["kriner2026", "forsythe2023"],
                "eval_every_by_validator": {"kriner2026": 2, "forsythe2023": 2},
                "epochs": 3,
                "lr": 5e-5,
                "lora_rank": 128,
                "lora_alpha": 128,
            },
            "run_metadata": {"model": {"base": base_checkpoint}},
            "train_items": {"wu2025": {"items": 160, "keys_sha256": "abc"}},
            "best_metric": "val/ce_over_null",
            "best_mode": "min",
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_json), encoding="utf-8")

    # 160 items / 40 per step = 4 steps/epoch -> 12 total steps across 3 epochs
    step_rows = []
    for step in range(1, steps_done + 1):
        loss = float("nan") if (include_nan and step == steps_done) else (0.60 - 0.01 * step)
        step_rows.append(
            {
                "step": step,
                "epoch": ((step - 1) // 4) + 1,
                "dataset": "wu2025",
                "sample_items": 40,
                "rows_seen": step * 40,
                "ce_loss": loss,
                "grad_norm": 0.5 + 0.02 * step,
                "lr": 5e-5 * (step / max(steps_done, 1)),
                "fwd_ms": 100.0,
                "bwd_ms": 200.0,
                "step_ms": 300.0,
            }
        )
    if step_rows:
        pd.DataFrame(step_rows).to_csv(run_dir / "steps.csv", index=False)

    val_rows = []
    for step in [0, *[s for s in range(2, steps_done + 1, 2)]]:
        kr_ce = 1.05 if step == 0 else (0.64 - 0.005 * step)
        fo_ce = 1.30 if step == 0 else (1.02 - 0.008 * step)
        val_rows.append(
            {
                "step": step,
                "epoch": 0 if step == 0 else ((step - 1) // 4) + 1,
                "rows_seen": step * 40,
                "train_ce": float("nan") if step == 0 else 0.55,
                "val/ce_over_null": 0.5 * (kr_ce / math.log(2.0) + fo_ce / math.log(3.0)),
                "kriner2026/ce_over_null": kr_ce / math.log(2.0),
                "kriner2026/ce": kr_ce,
                "kriner2026/beta_mse": 0.004,
                "kriner2026/norm_beta_mse": 0.16,
                "kriner2026/beta_mae": 0.05,
                "kriner2026/beta_mape_pct": 50.0,
                "kriner2026/spearman_rho": 0.80,
                "kriner2026/partworth_cosine": 0.85,
                "forsythe2023/ce_over_null": fo_ce / math.log(3.0),
                "forsythe2023/ce": fo_ce,
                "forsythe2023/beta_mse": 0.010,
                "forsythe2023/norm_beta_mse": 0.12,
                "forsythe2023/beta_mae": 0.08,
                "forsythe2023/beta_mape_pct": 70.0,
                "forsythe2023/spearman_rho": 0.60,
                "forsythe2023/partworth_cosine": 0.75,
                "lr": float("nan") if step == 0 else 4e-5,
                "kriner2026/eval_wall_sec": 5.0,
                "forsythe2023/eval_wall_sec": 15.0,
                "train_elapsed_sec": step * 0.3,
            }
        )
    pd.DataFrame(val_rows).to_csv(run_dir / "val_history.csv", index=False)

    if with_test_best:
        test_dir = run_dir / "test_best"
        test_dir.mkdir(exist_ok=True)
        pd.DataFrame(
            [
                {
                    "dataset": ds,
                    "ce": 0.90,
                    "beta_mse": 0.005,
                    "norm_beta_mse": 0.08,
                    "beta_mae": 0.05,
                    "beta_mape_pct": 50.0,
                    "spearman_rho": 0.70,
                    "partworth_cosine": 0.80,
                }
                for ds in ("grummon2025", "kantorowicz2026", "magistro2025", "covid")
            ]
        ).to_csv(test_dir / "metrics.csv", index=False)


def _write_shipped_cache(cache_dir: Path, base_checkpoint: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    persona_sha = file_sha256(DEFAULT_SPEC_PATH)
    for ds in ("kriner2026", "forsythe2023", "grummon2025", "kantorowicz2026", "magistro2025", "covid"):
        payload = {
            "key": {
                "kind": "exp1_step0_validation",
                "validator": ds,
                "model": {"base": base_checkpoint, "lora_rank": 16, "lora_alpha": 32},
                "persona_cols": [],
                "include_country": False,
                "persona_spec_sha256": persona_sha,
            },
            "value": (
                {metric: 0.42 if metric == "norm_beta_mse" else 1.15 for metric in METRIC_NAMES},
                pd.DataFrame(),
                pd.DataFrame(),
            ),
        }
        (cache_dir / f"step0_{ds}_shipped.pkl").write_bytes(pickle.dumps(payload))


def test_inspect_running_finished_missing_and_nan_detection(tmp_path: Path) -> None:
    base_08b = MODEL_SIZE_SPECS[0][2]
    base_4b = MODEL_SIZE_SPECS[1][2]
    runs_root = tmp_path / "runs"
    _write_synthetic_run(
        runs_root / "kev-0.8b-electricity",
        base_checkpoint=base_08b,
        regime_name="electricity",
        status="finished",
        steps_done=12,
        with_test_best=True,
    )
    _write_synthetic_run(
        runs_root / "kev-4b-drones-electricity",
        base_checkpoint=base_4b,
        regime_name="drones_electricity",
        status="running",
        steps_done=6,
        include_nan=True,
    )

    snaps = discover_size_regime_runs(runs_root, include_missing=True)
    assert len(snaps) == 9
    by_name = {s.run_name: s for s in snaps}

    fin = by_name["kev-0.8b-electricity"]
    assert fin.exists and fin.status == "finished"
    assert fin.steps_per_epoch == 4 and fin.total_steps == 12
    assert fin.progress_pct == pytest.approx(100.0)
    assert fin.best_step == 12
    assert fin.nan_count == 0 and fin.inf_count == 0
    assert fin.eta_sec == pytest.approx(0.0)
    assert fin.has_test_best

    running = by_name["kev-4b-drones-electricity"]
    assert running.exists and running.status == "running"
    assert running.current_step == 6 and running.progress_pct == pytest.approx(50.0)
    assert running.best_step == 6
    assert running.nan_count == 1
    assert running.eta_sec is not None and running.eta_sec > 0.0

    missing = by_name["kev-9b-drones"]
    assert not missing.exists and missing.status == "missing"

    status_df = build_status_table(snaps)
    assert len(status_df) == 9
    assert status_df.loc[status_df["status"] == "running", "nan/inf"].iloc[0] == "1/0"
    assert len(build_stability_table(fin)) == 3


def test_inspect_run_fails_fast_on_malformed_run_json(tmp_path: Path) -> None:
    bad_dir = tmp_path / "kev-0.8b-drones"
    bad_dir.mkdir()
    (bad_dir / "run.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    with pytest.raises(KeyError):
        inspect_run(bad_dir)


def test_shipped_baselines_tables_and_all_plots(tmp_path: Path) -> None:
    base_08b = MODEL_SIZE_SPECS[0][2]
    runs_root = tmp_path / "runs"
    cache_dir = tmp_path / "cache"
    _write_synthetic_run(
        runs_root / "kev-0.8b-electricity",
        base_checkpoint=base_08b,
        regime_name="electricity",
        status="finished",
        steps_done=12,
        with_test_best=True,
    )
    _write_shipped_cache(cache_dir, base_08b)

    shipped = load_shipped_baselines(cache_dir)
    assert len(shipped) == 6
    assert set(shipped["dataset"]) == {"kriner2026", "forsythe2023", "grummon2025", "kantorowicz2026", "magistro2025", "covid"}

    snaps = discover_size_regime_runs(runs_root, include_missing=True)
    test_table = build_test_comparison_table(snaps, shipped, metric="norm_beta_mse")
    assert list(test_table["regime"]) == ["Off-the-shelf", "Electricity"]
    assert np.isclose(test_table.loc[0, "macro_mean"], 0.42)
    assert np.isclose(test_table.loc[1, "macro_mean"], 0.08)

    fig_run = plot_run_dashboard(snaps[0], shipped_baselines=shipped)
    assert len(fig_run.axes) == 6
    plt.close(fig_run)

    fig_size = plot_matrix_overlays(snaps, shipped_baselines=shipped, group_by="size")
    assert len(fig_size.axes) == 9
    plt.close(fig_size)

    fig_regime = plot_matrix_overlays(snaps, shipped_baselines=shipped, group_by="regime")
    assert len(fig_regime.axes) == 9
    plt.close(fig_regime)


def test_shared_y_axes_across_models_and_dashboards(tmp_path: Path) -> None:
    base_08b = MODEL_SIZE_SPECS[0][2]
    base_9b = MODEL_SIZE_SPECS[2][2]
    runs_root = tmp_path / "runs"
    cache_dir = tmp_path / "cache"
    _write_synthetic_run(
        runs_root / "kev-0.8b-electricity",
        base_checkpoint=base_08b,
        regime_name="electricity",
        status="finished",
        steps_done=12,
    )
    _write_synthetic_run(
        runs_root / "kev-9b-drones",
        base_checkpoint=base_9b,
        regime_name="drones",
        status="running",
        steps_done=6,
    )
    # Give 9b noticeably lower validation losses than 0.8b so independent y-axes would differ
    val_9b_path = runs_root / "kev-9b-drones" / "val_history.csv"
    val_9b = pd.read_csv(val_9b_path)
    val_9b["kriner2026/norm_beta_mse"] = 0.02
    val_9b["forsythe2023/norm_beta_mse"] = 0.05
    val_9b["val/ce_over_null"] = 0.82
    val_9b.to_csv(val_9b_path, index=False)

    _write_shipped_cache(cache_dir, base_08b)
    shipped = load_shipped_baselines(cache_dir)
    snaps = discover_size_regime_runs(runs_root, include_missing=True)
    active = [s for s in snaps if s.exists]

    # 1. Matrix overlays must share identical y-limits across all 3 columns of each row (including empty columns)
    for group_by in ("size", "regime"):
        fig = plot_matrix_overlays(snaps, shipped_baselines=shipped, group_by=group_by)
        for row_idx in range(3):
            row_ylims = [fig.axes[row_idx * 3 + col_idx].get_ylim() for col_idx in range(3)]
            assert row_ylims[0] == pytest.approx(row_ylims[1])
            assert row_ylims[0] == pytest.approx(row_ylims[2])
        plt.close(fig)

    # 2. Per-run dashboards given shared_ylims must share identical y-limits across all 6 panels
    shared_ylims = compute_dashboard_ylims(active, shipped_baselines=shipped, rolling_steps=25)
    assert set(shared_ylims) == {"train_ce", "ce_over_null", "beta_mse", "norm_beta_mse", "partworth_cosine", "lr"}
    fig_08b = plot_run_dashboard(active[0], shipped_baselines=shipped, shared_ylims=shared_ylims)
    fig_9b = plot_run_dashboard(active[1], shipped_baselines=shipped, shared_ylims=shared_ylims)
    for ax_a, ax_b in zip(fig_08b.axes, fig_9b.axes, strict=True):
        assert ax_a.get_ylim() == pytest.approx(ax_b.get_ylim())
    plt.close(fig_08b)
    plt.close(fig_9b)
