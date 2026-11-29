"""Read-only, strictly paired tabular diagnostics for inspecting Experiment 2 models.

Every comparison is strictly paired on the exact same fixed `recruited_ids` (`S_n`) and
`unrecruited_ids` (`U_n`) respondent partition—zero Monte Carlo resampling is mixed into comparisons.
Plotting and styled display helpers live separately in `src/viz.py`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

from .ols import (
    DesignBundle,
    RespondentSplit,
    attach_predictions_df,
    evaluate_split_metrics,
    fit_ols_slopes,
    normalize_partworths,
    task_probs_to_ols_outcomes,
)
from .training import summarize_cv_history


def summarize_persona_balance(
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    persona_cols: Sequence[str],
) -> pd.DataFrame:
    """Measure marginal persona balance of `recruited_ids` vs. the full respondent population.

    Returns one row per attribute in `persona_cols` with:
      - `attribute`: persona column name
      - `num_levels`: number of unique levels in the full population (including missing if present)
      - `covered_levels`: number of levels represented in `recruited_ids`
      - `tvd`: total variation distance `0.5 * sum_l |p_sample(l) - p_pop(l)|` (0 = exact match)
      - `max_abs_diff`: largest absolute level-proportion deviation `max_l |p_sample(l) - p_pop(l)|`
    """
    cols = [str(c) for c in persona_cols]
    if not cols:
        raise ValueError("persona_cols must be non-empty")
    missing = [c for c in cols if c not in choice_df.columns]
    if missing:
        raise KeyError(f"persona_cols missing from choice_df: {missing}")

    recruited_set = {str(cid) for cid in recruited_ids}
    if not recruited_set:
        raise ValueError("recruited_ids must be non-empty")

    resp_df = choice_df[["CASEID", *cols]].copy()
    resp_df["CASEID"] = resp_df["CASEID"].astype(str)
    resp_df = resp_df.drop_duplicates(subset=["CASEID"], keep="first")
    sample_df = resp_df[resp_df["CASEID"].isin(recruited_set)]
    if len(sample_df) != len(recruited_set):
        raise ValueError(
            f"Found {len(sample_df)} matching respondents for {len(recruited_set)} recruited_ids"
        )

    rows: list[dict] = []
    for col in cols:
        pop_vals = resp_df[col].astype("object").where(resp_df[col].notna(), "__MISSING__").astype(str)
        sam_vals = sample_df[col].astype("object").where(sample_df[col].notna(), "__MISSING__").astype(str)
        p_pop = pop_vals.value_counts(normalize=True)
        p_sam = sam_vals.value_counts(normalize=True).reindex(p_pop.index, fill_value=0.0)
        diffs = np.abs(p_pop.to_numpy(dtype=np.float64) - p_sam.to_numpy(dtype=np.float64))
        rows.append(
            {
                "attribute": col,
                "num_levels": int(len(p_pop)),
                "covered_levels": int((p_sam > 0.0).sum()),
                "tvd": float(0.5 * diffs.sum()),
                "max_abs_diff": float(diffs.max()),
            }
        )
    return pd.DataFrame(rows)


def summarize_split_stratification(
    choice_df: pd.DataFrame,
    split: RespondentSplit,
    persona_cols: Sequence[str],
    *,
    reference_split: RespondentSplit | None = None,
) -> pd.DataFrame:
    """Summarize persona marginal balance (TVD vs. full population) for $S_n$ and every $K$-fold.

    Each fold row reports both the held-out validation fold's TVD and its complementary
    $(K-1)/K$ training split's TVD against the full population. When `reference_split`
    (e.g., random sampling on the same seed) is provided, paired baseline columns are included.
    """
    cols = list(persona_cols)
    if not cols:
        raise ValueError("persona_cols must be non-empty")

    recruited_set = set(split.recruited_ids)
    sn_bal = summarize_persona_balance(choice_df, recruited_set, cols)

    ref_sn_tvd: float | None = None
    ref_fold_tvds: list[float] = []
    ref_train_tvds: list[float] = []
    if reference_split is not None:
        if len(reference_split.fold_val_id_sets) != len(split.fold_val_id_sets):
            raise ValueError(
                f"reference_split has {len(reference_split.fold_val_id_sets)} folds, "
                f"expected {len(split.fold_val_id_sets)}"
            )
        ref_recruited_set = set(reference_split.recruited_ids)
        ref_sn_tvd = float(summarize_persona_balance(choice_df, ref_recruited_set, cols)["tvd"].mean())
        for ref_val_ids in reference_split.fold_val_id_sets:
            ref_fold_tvds.append(float(summarize_persona_balance(choice_df, ref_val_ids, cols)["tvd"].mean()))
            ref_train_tvds.append(
                float(summarize_persona_balance(choice_df, ref_recruited_set - set(ref_val_ids), cols)["tvd"].mean())
            )

    rows: list[dict] = []
    sn_row: dict = {
        "subset": f"S_n (n={len(recruited_set)})",
        "respondents": len(recruited_set),
        "mean_tvd": float(sn_bal["tvd"].mean()),
        "max_tvd": float(sn_bal["tvd"].max()),
        "levels_covered": f"{int(sn_bal['covered_levels'].sum())}/{int(sn_bal['num_levels'].sum())}",
        "train_split_mean_tvd": np.nan,
    }
    if ref_sn_tvd is not None:
        sn_row["random_mean_tvd"] = ref_sn_tvd
        sn_row["random_train_tvd"] = np.nan
    rows.append(sn_row)

    fold_mean_tvds: list[float] = []
    fold_max_tvds: list[float] = []
    train_mean_tvds: list[float] = []
    for fold_idx, val_ids in enumerate(split.fold_val_id_sets):
        val_bal = summarize_persona_balance(choice_df, val_ids, cols)
        train_ids = recruited_set - set(val_ids)
        train_bal = summarize_persona_balance(choice_df, train_ids, cols)
        v_mean = float(val_bal["tvd"].mean())
        v_max = float(val_bal["tvd"].max())
        t_mean = float(train_bal["tvd"].mean())
        fold_mean_tvds.append(v_mean)
        fold_max_tvds.append(v_max)
        train_mean_tvds.append(t_mean)
        row: dict = {
            "subset": f"Fold {fold_idx} (val)",
            "respondents": len(val_ids),
            "mean_tvd": v_mean,
            "max_tvd": v_max,
            "levels_covered": f"{int(val_bal['covered_levels'].sum())}/{int(val_bal['num_levels'].sum())}",
            "train_split_mean_tvd": t_mean,
        }
        if ref_sn_tvd is not None:
            row["random_mean_tvd"] = ref_fold_tvds[fold_idx]
            row["random_train_tvd"] = ref_train_tvds[fold_idx]
        rows.append(row)

    mean_row: dict = {
        "subset": "Fold mean",
        "respondents": float(np.mean([len(v) for v in split.fold_val_id_sets])),
        "mean_tvd": float(np.mean(fold_mean_tvds)),
        "max_tvd": float(np.mean(fold_max_tvds)),
        "levels_covered": "-",
        "train_split_mean_tvd": float(np.mean(train_mean_tvds)),
    }
    if ref_sn_tvd is not None:
        mean_row["random_mean_tvd"] = float(np.mean(ref_fold_tvds))
        mean_row["random_train_tvd"] = float(np.mean(ref_train_tvds))
    rows.append(mean_row)
    return pd.DataFrame(rows)


def summarize_persona_value_distributions(
    choice_df: pd.DataFrame,
    split: RespondentSplit,
    persona_cols: Sequence[str],
    *,
    reference_split: RespondentSplit | None = None,
) -> dict[str, pd.DataFrame]:
    """Return per-level percentage distributions (%) in population, $S_n$, and every $K$-fold.

    Returns `{attribute: DataFrame}` with columns `pop_%`, `S_n_%`, optional `random_%`,
    and `fold_0_% .. fold_{K-1}_%` (rows ordered by descending population share).
    """
    cols = list(persona_cols)
    if not cols:
        raise ValueError("persona_cols must be non-empty")
    missing = [c for c in cols if c not in choice_df.columns]
    if missing:
        raise KeyError(f"persona_cols missing from choice_df: {missing}")

    resp_df = choice_df[["CASEID", *cols]].copy()
    resp_df["CASEID"] = resp_df["CASEID"].astype(str)
    resp_df = resp_df.drop_duplicates(subset=["CASEID"], keep="first").set_index("CASEID")

    recruited_ids = list(split.recruited_ids)
    out: dict[str, pd.DataFrame] = {}
    for col in cols:
        vals = resp_df[col].astype("object").where(resp_df[col].notna(), "__MISSING__").astype(str)
        pop = vals.value_counts(normalize=True)
        tbl = pd.DataFrame(
            {
                "pop_%": pop * 100.0,
                "S_n_%": vals.loc[recruited_ids].value_counts(normalize=True).reindex(pop.index, fill_value=0.0) * 100.0,
            }
        )
        if reference_split is not None:
            ref_ids = list(reference_split.recruited_ids)
            tbl["random_%"] = (
                vals.loc[ref_ids].value_counts(normalize=True).reindex(pop.index, fill_value=0.0) * 100.0
            )
        for fold_idx, val_ids in enumerate(split.fold_val_id_sets):
            tbl[f"F{fold_idx}_%"] = (
                vals.loc[list(val_ids)].value_counts(normalize=True).reindex(pop.index, fill_value=0.0) * 100.0
            )
        tbl.index.name = col
        out[col] = tbl
    return out


def cv_history_pivot_table(
    cv_df: pd.DataFrame,
    *,
    include_fold_heldout_ce: bool = False,
    include_fold_heldout_mse: bool = False,
    include_fold_heldout_cosine: bool = False,
    include_fold_full_mse: bool = False,
) -> pd.DataFrame:
    """Pivot step-based CV history into a compact step-indexed table (per-fold columns excluded by default)."""
    pooled_heldout_ce, mean_train_ce, _, _, _ = summarize_cv_history(cv_df)
    table = pd.DataFrame(index=pooled_heldout_ce.index)
    table.index.name = "step"
    table["epoch"] = cv_df.groupby("step", sort=True)["epoch"].mean()
    if "lr" in cv_df.columns and cv_df["lr"].dropna().nunique() > 1:
        table["lr"] = cv_df.groupby("step", sort=True)["lr"].mean()
    if include_fold_heldout_ce:
        ce_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_ce").sort_index()
        for fold in ce_pivot.columns:
            table[f"fold {int(fold)} held-out CE"] = ce_pivot[fold]
    table["pooled held-out CE"] = pooled_heldout_ce
    table["mean train CE"] = mean_train_ce
    if "heldout_cosine" in cv_df.columns:
        if include_fold_heldout_cosine:
            ho_cos_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_cosine").sort_index()
            for fold in ho_cos_pivot.columns:
                table[f"fold {int(fold)} held-out cosine"] = ho_cos_pivot[fold]
        table["mean fold held-out cosine"] = cv_df.groupby("step", sort=True)["heldout_cosine"].mean()
    if "heldout_mse" in cv_df.columns:
        if include_fold_heldout_mse:
            ho_mse_pivot = cv_df.pivot(index="step", columns="fold", values="heldout_mse").sort_index()
            for fold in ho_mse_pivot.columns:
                table[f"fold {int(fold)} held-out MSE"] = ho_mse_pivot[fold]
        table["mean fold held-out MSE"] = cv_df.groupby("step", sort=True)["heldout_mse"].mean()
    if "full_sample_mse" in cv_df.columns:
        if include_fold_full_mse:
            mse_pivot = cv_df.pivot(index="step", columns="fold", values="full_sample_mse").sort_index()
            for fold in mse_pivot.columns:
                table[f"fold {int(fold)} full MSE"] = mse_pivot[fold]
        table["mean fold full MSE"] = cv_df.groupby("step", sort=True)["full_sample_mse"].mean()
    if "pooled_full_sample_mse" in cv_df.columns:
        table["pooled full MSE"] = cv_df.groupby("step", sort=True)["pooled_full_sample_mse"].first()
    if "step_sec" in cv_df.columns:
        table["step_sec"] = cv_df.groupby("step", sort=True)["step_sec"].first()
    return table


def compare_regimes_table(
    design: DesignBundle,
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    probs_by_regime: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build a strictly paired summary DataFrame comparing multiple regimes on one fixed `(S_n, U_n)` split."""
    if not probs_by_regime:
        raise ValueError("probs_by_regime must be non-empty")

    rows: list[dict] = []
    for regime_name, task_probs in probs_by_regime.items():
        metrics = evaluate_split_metrics(design, choice_df, recruited_ids, task_probs)
        rows.append({"regime": regime_name, **metrics})
    return pd.DataFrame(rows)


def build_single_run_comparison_table(
    design: DesignBundle,
    choice_df: pd.DataFrame,
    recruited_ids: Collection[str],
    *,
    off_the_shelf_probs: np.ndarray,
    fold_probs: np.ndarray,
    pooled_probs: np.ndarray,
    retrained_probs: np.ndarray,
    best_step: int,
    best_epoch: float,
    refit_steps: int | None = None,
    refit_steps_mode: str = "raw_steps",
    step0_label: str = "Off-the-shelf (step 0)",
) -> pd.DataFrame:
    """Compare S_n humans, off-the-shelf, each fold at `best_step`, pooled ensemble, and retrained model.

    Columns report strictly paired errors on the same `(S_n, U_n)` split:
      - `full_sample_mse`: model-only OLS across all N respondents vs. full human benchmark
        (for `S_n humans only`, equals `human_only_mse` vs. full human benchmark).
      - `hybrid_mse`: real humans on `S_n` + synthetic choice data on `U_n` vs. full human benchmark.
      - `unseen_un_mse`: part-worth MSE vs. unseen `U_n` humans (`human_vs_unrecruited_mse` for `S_n`).
      - `unseen_un_ce_nats`: mean choice cross-entropy (nats) on unseen `U_n` tasks.
    """
    fold_arr = np.asarray(fold_probs, dtype=np.float64)
    if fold_arr.ndim != 3 or fold_arr.shape[1:] != (len(choice_df), design.num_options):
        raise ValueError(
            f"Expected fold_probs shape (K, {len(choice_df)}, {design.num_options}), got {fold_arr.shape}"
        )

    actual_refit_steps = int(best_step if refit_steps is None else refit_steps)
    ots_m = evaluate_split_metrics(design, choice_df, recruited_ids, off_the_shelf_probs)
    pooled_m = evaluate_split_metrics(design, choice_df, recruited_ids, pooled_probs)
    retrained_m = evaluate_split_metrics(design, choice_df, recruited_ids, retrained_probs)
    fold_metrics = [
        evaluate_split_metrics(design, choice_df, recruited_ids, fold_arr[k])
        for k in range(fold_arr.shape[0])
    ]

    step_tag = f"step {best_step}, {best_epoch:.2f} ep"
    rows: list[dict] = [
        {
            "estimate": "S_n humans only",
            "kind": "human",
            "full_sample_mse": ots_m["human_only_mse"],
            "hybrid_mse": ots_m["human_only_mse"],
            "unseen_un_mse": ots_m["human_vs_unrecruited_mse"],
            "unseen_un_ce_nats": float("nan"),
        },
        {
            "estimate": step0_label,
            "kind": "off_the_shelf",
            "full_sample_mse": ots_m["full_model_mse"],
            "hybrid_mse": ots_m["hybrid_mse"],
            "unseen_un_mse": ots_m["heldout_model_mse"],
            "unseen_un_ce_nats": ots_m["heldout_model_ce_nats"],
        },
    ]

    for fold_idx, fm in enumerate(fold_metrics):
        rows.append(
            {
                "estimate": f"Fold {fold_idx} ({step_tag})",
                "kind": "fold",
                "full_sample_mse": fm["full_model_mse"],
                "hybrid_mse": fm["hybrid_mse"],
                "unseen_un_mse": fm["heldout_model_mse"],
                "unseen_un_ce_nats": fm["heldout_model_ce_nats"],
            }
        )

    metric_keys = (
        ("full_sample_mse", "full_model_mse"),
        ("hybrid_mse", "hybrid_mse"),
        ("unseen_un_mse", "heldout_model_mse"),
        ("unseen_un_ce_nats", "heldout_model_ce_nats"),
    )
    ddof = 1 if len(fold_metrics) > 1 else 0
    rows.append(
        {
            "estimate": f"Fold mean (step {best_step})",
            "kind": "fold_mean",
            **{col: float(np.mean([fm[src_key] for fm in fold_metrics])) for col, src_key in metric_keys},
        }
    )
    rows.append(
        {
            "estimate": f"Fold SD (step {best_step})",
            "kind": "fold_sd",
            **{col: float(np.std([fm[src_key] for fm in fold_metrics], ddof=ddof)) for col, src_key in metric_keys},
        }
    )
    rows.append(
        {
            "estimate": f"Pooled K-fold ensemble ({step_tag})",
            "kind": "pooled",
            "full_sample_mse": pooled_m["full_model_mse"],
            "hybrid_mse": pooled_m["hybrid_mse"],
            "unseen_un_mse": pooled_m["heldout_model_mse"],
            "unseen_un_ce_nats": pooled_m["heldout_model_ce_nats"],
        }
    )
    rows.append(
        {
            "estimate": f"Retrained on full S_n (step {actual_refit_steps}, {refit_steps_mode})",
            "kind": "retrained",
            "full_sample_mse": retrained_m["full_model_mse"],
            "hybrid_mse": retrained_m["hybrid_mse"],
            "unseen_un_mse": retrained_m["heldout_model_mse"],
            "unseen_un_ce_nats": retrained_m["heldout_model_ce_nats"],
        }
    )
    return pd.DataFrame(rows)


def compare_partworths_table(
    design: DesignBundle,
    probs_by_regime: dict[str, np.ndarray],
    *,
    normalize: bool = True,
    recruited_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Compare human benchmark, optional recruited-human OLS, and model regimes level-by-level.

    Args:
        design: Precomputed `DesignBundle` for the study.
        probs_by_regime: Mapping `{regime_label: task_probabilities}` aligned with `design`.
        normalize: If `True`, report Option A normalized part-worths; if `False`, report unnormalized
            raw OLS probability-point slopes (with reference levels at `0.0`).
        recruited_ids: Optional fixed set of recruited respondent IDs; when provided, adds a
            `recruited_humans` column showing the OLS estimates on `S_n` alone.
    """
    if not probs_by_regime:
        raise ValueError("probs_by_regime must be non-empty")

    def _estimate_vector(design_matrix: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
        raw_slopes = fit_ols_slopes(design_matrix, outcomes)
        if normalize:
            return normalize_partworths(raw_slopes, design.attributes)
        # Expand raw slopes by prepending 0.0 for each attribute's omitted reference level
        blocks = []
        cursor = 0
        for attr in design.attributes:
            num_non_ref = attr.num_levels - 1
            blocks.append(np.concatenate(([0.0], raw_slopes[cursor : cursor + num_non_ref])))
            cursor += num_non_ref
        return np.concatenate(blocks)

    human_full = _estimate_vector(design.design_matrix, design.human_outcomes)
    columns: dict[str, object] = {
        "attribute": [attr.attribute_name for attr in design.attributes for _ in attr.all_labels],
        "level": list(design.level_names),
        "human_full_benchmark": human_full,
    }

    if recruited_ids is not None and len(recruited_ids) > 0:
        recruited_mask = np.isin(design.row_respondent_ids, [str(rid) for rid in recruited_ids])
        columns["recruited_humans"] = _estimate_vector(
            design.design_matrix[recruited_mask], design.human_outcomes[recruited_mask]
        )

    for regime_name, task_probs in probs_by_regime.items():
        outcomes = task_probs_to_ols_outcomes(task_probs, design)
        regime_vec = _estimate_vector(design.design_matrix, outcomes)
        columns[regime_name] = regime_vec
        columns[f"abs_err_{regime_name}"] = np.abs(regime_vec - human_full)

    return pd.DataFrame(columns)


def compare_calibration_table(
    choice_df: pd.DataFrame,
    unrecruited_ids: Collection[str],
    probs_by_regime: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Inspect out-of-sample (`U_n`) predicted probability spread, sharpness, accuracy, and CE."""
    unrecruited_set = {str(rid) for rid in unrecruited_ids}
    unrecruited_mask = choice_df["CASEID"].astype(str).isin(unrecruited_set).to_numpy()
    if not unrecruited_mask.any():
        raise ValueError("unrecruited_ids matched zero rows in choice_df")

    human_one_hot = np.stack(choice_df.loc[unrecruited_mask, "one_hot"].to_numpy())
    human_positive_rate = float(human_one_hot[:, 0].mean())

    rows: list[dict] = []
    for regime_name, task_probs in probs_by_regime.items():
        preds_df = attach_predictions_df(choice_df, task_probs)
        sub = preds_df.loc[unrecruited_mask]
        p_choose = sub["prob_opt_0"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "regime": regime_name,
                "human_choose_rate": human_positive_rate,
                "mean_pred_prob": float(p_choose.mean()),
                "std_pred_prob": float(p_choose.std()),
                "p10": float(np.percentile(p_choose, 10)),
                "p50": float(np.percentile(p_choose, 50)),
                "p90": float(np.percentile(p_choose, 90)),
                "pct_extreme_lt05_or_gt95": float(100.0 * np.mean((p_choose < 0.05) | (p_choose > 0.95))),
                "binary_accuracy": float((sub["pred_choice_idx"] == sub["true_choice_idx"]).mean()),
                "heldout_model_ce_nats": float(sub["task_ce_nats"].mean()),
            }
        )
    return pd.DataFrame(rows)
