"""Unit tests of the stratified jackknife variance estimate (JKn) of Experiment 2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP2_DIR = Path(__file__).resolve().parents[1]
EXP1_DIR = EXP2_DIR.parent / "exp1"
sys.path.insert(0, str(EXP1_DIR))
sys.path.insert(0, str(EXP2_DIR / "src"))

import pilot_eb


def _unweighted_stratified_jackknife(
    pilot_ols: pilot_eb.PilotOLS,
    pilot_by_stratum: dict[int, np.ndarray],
    stratum_sizes: dict[int, int],
) -> float:
    """Reference implementation of the unweighted stratified delete-one jackknife, without the reweighting by n_h/(n_h - 1)."""
    all_idx = np.concatenate(list(pilot_by_stratum.values()))
    xtx_sum = {g: xtx[all_idx].sum(axis=0) for g, xtx in pilot_ols.xtx_by_regression.items()}
    xto_sum = {g: xto[all_idx].sum(axis=0) for g, xto in pilot_ols.xto_by_regression.items()}

    v_hat = 0.0
    for stratum, stratum_idx in pilot_by_stratum.items():
        n_h = len(stratum_idx)
        leave_one_out = np.empty((n_h, pilot_ols.num_partworths), dtype=np.float64)
        for j, respondent in enumerate(stratum_idx):
            loo_xtx = {g: xtx_sum[g] - pilot_ols.xtx_by_regression[g][respondent] for g in xtx_sum}
            loo_xto = {g: xto_sum[g] - pilot_ols.xto_by_regression[g][respondent] for g in xto_sum}
            leave_one_out[j] = pilot_ols.partworths_from_sums(loo_xtx, loo_xto)
        centered = leave_one_out - leave_one_out.mean(axis=0)
        fpc = 1.0 - n_h / stratum_sizes[stratum]
        v_hat += fpc * ((n_h - 1.0) / n_h) * float(np.sum(np.mean(centered**2, axis=1)))
    return float(v_hat)


def test_stratified_jkn_matches_exact_analytical_variance_for_pooled_covariate() -> None:
    """The stratified jackknife must recover the exact analytical variance when a covariate is pooled across strata."""
    rng = np.random.default_rng(123)
    num_strata = 5
    pop_per_stratum = 20
    pilot_per_stratum = 2  # Smallest valid n_h, at which the bias of the unweighted delete-one jackknife is largest

    # Every respondent evaluates item 0 and item 1; the arm indicators are specific to each stratum, and the item effect is pooled.
    # Because the item is orthogonal to the stratum intercepts, beta_item equals the pooled mean of (y_{i,1} - y_{i,0}).
    records: list[dict[str, float | int | str]] = []
    diffs_by_stratum: dict[int, list[float]] = {h: [] for h in range(num_strata)}
    respondent_ids_by_stratum: dict[int, list[str]] = {h: [] for h in range(num_strata)}
    for stratum in range(num_strata):
        for unit in range(pop_per_stratum):
            cid = f"s{stratum}_u{unit:02d}"
            respondent_ids_by_stratum[stratum].append(cid)
            y0 = float(stratum * 0.5 + rng.normal(0.0, 1.0))
            diff = float(0.4 + rng.normal(0.0, 1.5))
            y1 = y0 + diff
            diffs_by_stratum[stratum].append(diff)
            for item_value, y_value in ((0.0, y0), (1.0, y1)):
                row: dict[str, float | int | str] = {
                    "CASEID": cid,
                    "group": "pooled",
                    "const": 1.0,
                    "item": item_value,
                    "y": y_value,
                }
                for arm in range(1, num_strata):
                    row[f"arm_{arm}"] = 1.0 if stratum == arm else 0.0
                records.append(row)

    regression_rows = pd.DataFrame(records)
    design_columns = ("const", "item") + tuple(f"arm_{arm}" for arm in range(1, num_strata))
    layout = pilot_eb.RegressionLayout(
        regression="pooled",
        design_columns=design_columns,
        attribute_slope_columns=((1,),),
        attribute_slope_terms=(("item",),),
    )
    pilot_ols = pilot_eb.PilotOLS(regression_rows, (layout,))

    pilot_by_stratum = {
        h: pilot_ols.respondent_index(respondent_ids_by_stratum[h][:pilot_per_stratum])
        for h in range(num_strata)
    }
    stratum_sizes = {h: pop_per_stratum for h in range(num_strata)}

    _, v_hat_jkn = pilot_ols.pilot_partworths_and_jackknife(pilot_by_stratum, stratum_sizes)

    # Analytical stratified variance of beta_item = (1/H) * sum_h mean_h(d_i).
    # The zero-centered part-worths of two levels are (-beta/2, +beta/2), so the mean squared error over P = 2 equals Var(beta)/4.
    exact_var_beta = 0.0
    for h in range(num_strata):
        pilot_diffs = np.asarray(diffs_by_stratum[h][:pilot_per_stratum], dtype=np.float64)
        sample_var_h = float(np.var(pilot_diffs, ddof=1))
        fpc_h = 1.0 - pilot_per_stratum / pop_per_stratum
        exact_var_beta += fpc_h * (1.0 / num_strata) ** 2 * (sample_var_h / pilot_per_stratum)
    exact_v_hat = exact_var_beta / 4.0

    assert v_hat_jkn == pytest.approx(exact_v_hat, rel=1e-12, abs=1e-14)

    # Confirm that the unweighted formula is biased downward by the known factor ((n_h - 1)/n_h * n/(n - 1))^2
    v_hat_unweighted = _unweighted_stratified_jackknife(pilot_ols, pilot_by_stratum, stratum_sizes)
    n_total = num_strata * pilot_per_stratum
    expected_unweighted_ratio = ((pilot_per_stratum - 1.0) / pilot_per_stratum) ** 2 * (n_total / (n_total - 1.0)) ** 2
    assert v_hat_unweighted / exact_v_hat == pytest.approx(expected_unweighted_ratio, rel=1e-12)


def test_jkn_matches_unweighted_loo_for_unstratified_and_stratum_isolated_designs() -> None:
    """When H = 1 or each stratum has its own regression, the stratified jackknife must equal the unweighted delete-one jackknife to machine precision."""
    rng = np.random.default_rng(7)
    records: list[dict[str, float | str]] = []
    cids_by_stratum: dict[int, list[str]] = {0: [], 1: []}
    for stratum in (0, 1):
        group_name = f"cell_{stratum}"
        for unit in range(15):
            cid = f"c{stratum}_{unit:02d}"
            cids_by_stratum[stratum].append(cid)
            for x_val in (0.0, 1.0):
                records.append(
                    {
                        "CASEID": cid,
                        "group": group_name,
                        "const": 1.0,
                        "x": x_val,
                        "y": float(0.2 + (0.5 + stratum) * x_val + rng.normal(0.0, 0.8)),
                    }
                )
    regression_rows = pd.DataFrame(records)

    # Case A: a separate regression for each stratum
    layouts_isolated = tuple(
        pilot_eb.RegressionLayout(
            regression=f"cell_{s}",
            design_columns=("const", "x"),
            attribute_slope_columns=((1,),),
            attribute_slope_terms=(("x",),),
        )
        for s in (0, 1)
    )
    ols_isolated = pilot_eb.PilotOLS(regression_rows, layouts_isolated)
    pilot_iso = {s: ols_isolated.respondent_index(cids_by_stratum[s][:4]) for s in (0, 1)}
    sizes_iso = {0: 15, 1: 15}
    _, v_jkn_iso = ols_isolated.pilot_partworths_and_jackknife(pilot_iso, sizes_iso)
    v_unw_iso = _unweighted_stratified_jackknife(ols_isolated, pilot_iso, sizes_iso)
    assert v_jkn_iso == pytest.approx(v_unw_iso, rel=1e-12, abs=1e-14)

    # Case B: a single pool without strata (H = 1)
    rows_single = regression_rows.loc[regression_rows["group"] == "cell_0"].copy()
    ols_single = pilot_eb.PilotOLS(rows_single, (layouts_isolated[0],))
    pilot_single = {0: ols_single.respondent_index(cids_by_stratum[0][:6])}
    sizes_single = {0: 15}
    _, v_jkn_single = ols_single.pilot_partworths_and_jackknife(pilot_single, sizes_single)
    v_unw_single = _unweighted_stratified_jackknife(ols_single, pilot_single, sizes_single)
    assert v_jkn_single == pytest.approx(v_unw_single, rel=1e-12, abs=1e-14)


def test_grummon2023_labels_jkn_calibration_at_n10() -> None:
    """On the vending-choice study (grummon2023_labels) at n = 10, the jackknife estimate V_hat in raw units should agree with the Monte Carlo MSE."""
    from src.studies import get_study

    study = get_study("grummon2023_labels")
    choice_df = study.load_choice_df()
    regression_rows = study.regression_rows(choice_df)
    specs = study.regression_specs(regression_rows)
    layouts = pilot_eb.build_regression_layouts(specs, study.attribute_specs)
    pilot_ols = pilot_eb.PilotOLS(regression_rows, layouts)
    respondent_stratum = choice_df.groupby("CASEID")["arm"].first()

    draws = pilot_eb.draw_pilots(pilot_ols, respondent_stratum, n_grid=(10,), n_draws=300, seed=42)
    mean_v_hat = float(np.mean(draws[10]["v_hats"]))
    raw_mc_mse = float(
        np.mean(
            [
                pilot_eb.raw_partworth_mse(pw, pilot_ols.human_benchmark_partworths)
                for pw in draws[10]["pilot_partworths"]
            ]
        )
    )
    ratio = mean_v_hat / raw_mc_mse
    assert 0.90 <= ratio <= 1.10, f"Expected well-calibrated JKn ratio in [0.90, 1.10], got {ratio:.4f}"


def test_mse_beta_matches_exp1_cohen_d_mse_and_estimation_is_leak_free() -> None:
    """The evaluation by mse_beta must equal the MSE_beta of Experiment 1 (zc_cohen_d_mse), while the Empirical Bayes estimation does not use sigma_y."""
    from src.ols import compute_centered_ols_metrics
    from src.studies import get_study
    from src.test_eval_cache import audit_test_eval_plan, discover_eval_targets, read_cached_eval_item

    targets = discover_eval_targets(
        [EXP1_DIR / "runs" / "model-size-regime"],
        ots_cache_dir=EXP1_DIR / ".cache" / "test_eval" / "off_the_shelf",
        include_off_the_shelf=True,
        off_the_shelf_sizes=("9b",),
        off_the_shelf_persona_cols="none",
        sizes=("9b",),
        regimes=("drones-electricity",),
    )

    # Test on magistro2025 (four regressions with different sigma_{y,g}) and grummon2023_labels (two regressions)
    for dataset in ("magistro2025", "grummon2023_labels"):
        study = get_study(dataset)
        choice_df = study.load_choice_df()
        regression_rows = study.regression_rows(choice_df)
        specs = study.regression_specs(regression_rows)
        layouts = pilot_eb.build_regression_layouts(specs, study.attribute_specs)
        pilot_ols = pilot_eb.PilotOLS(regression_rows, layouts)

        exp1_sigmas = {name: spec.sigma for name, spec in specs.items()}
        for reg_name, exp1_sigma in exp1_sigmas.items():
            assert pilot_ols.sigma_y_by_regression[reg_name] == pytest.approx(exp1_sigma, rel=1e-14)

        plan = audit_test_eval_plan(
            targets, [dataset], legacy_step0_cache_dir=EXP1_DIR / ".cache" / "persona_study"
        )
        for item in plan.items:
            _, beta_df, _ = read_cached_eval_item(item)
            synth_pw = pilot_eb.synthetic_partworths_from_cached_betas(
                beta_df, layouts, pilot_ols.human_benchmark_partworths, context=item.target.target_id
            )
            exp2_mse = pilot_eb.mse_beta(
                synth_pw, pilot_ols.human_benchmark_partworths, pilot_ols.partworth_sigma_y
            )
            exp1_metrics = compute_centered_ols_metrics(beta_df, study.attribute_specs, sigmas=exp1_sigmas)
            assert exp2_mse == pytest.approx(exp1_metrics["zc_cohen_d_mse"], rel=1e-13, abs=1e-15)

    # Verify that sigma_y is never passed to eb_combination (scaling sigma_y changes only the evaluation, not lambda_hat)
    synth = np.array([-0.2, 0.2, -0.1, 0.1], dtype=np.float64)
    pilot = np.array([-0.3, 0.3, -0.05, 0.05], dtype=np.float64)
    eb_pw, weight = pilot_eb.eb_combination(synth, pilot, v_hat=0.002)
    sigma_a = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    sigma_b = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    assert pilot_eb.mse_beta(eb_pw, synth, sigma_a) == pytest.approx(
        4.0 * pilot_eb.mse_beta(eb_pw, synth, sigma_b), rel=1e-14
    )
    assert 0.0 <= weight <= 1.0
