"""Evaluation metrics for between-segment consumer heterogeneity and within-segment dispersion.

Implements the exact metric specification in `manuscript/jmr/metrics.md`:
- Primary objective: pooled per-attribute `R2_het(d)` on centered demographic shifts in human SD units
- Accompanying diagnostics: weighted calibration slope `slope_s(d)` and weighted correlation `corr_rho(d)`
- Guardrail: pooled within-segment dispersion ratio `disp_ratio(d)` on full K-option probability vectors
- Cross-attribute summary: unweighted attribute average (`attr_avg`) across evaluated demographic axes
- Reference ceiling: 20-split empirical human split-half benchmark on respondent-level microdata
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

PROB_SUM_TOLERANCE = 1e-4
REQUIRED_PRED_COLS = (
    "qid",
    "attribute",
    "level",
    "n_respondents",
    "sigma_q",
    "human_probs",
    "model_probs",
)


def option_score_vector(num_options: int) -> np.ndarray:
    """Return equally spaced ordinal option scores `[0, 1/(K-1), ..., 1]` for `num_options >= 2`."""
    if num_options < 2:
        raise ValueError(f"Expected num_options >= 2, got {num_options}")
    return np.linspace(0.0, 1.0, num_options, dtype=np.float64)


def distribution_mean_and_sd(probs: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return expected score and standard deviation of a discrete distribution over `scores`."""
    p = np.asarray(probs, dtype=np.float64)
    v = np.asarray(scores, dtype=np.float64)
    if p.ndim != 1 or p.shape != v.shape:
        raise ValueError(f"Shape mismatch between probs {p.shape} and scores {v.shape}")
    prob_sum = float(p.sum())
    if abs(prob_sum - 1.0) > PROB_SUM_TOLERANCE:
        raise ValueError(f"Probability vector must sum to 1 within {PROB_SUM_TOLERANCE}, got {prob_sum:.6f}")
    if np.any(p < -PROB_SUM_TOLERANCE):
        raise ValueError(f"Probability vector contains negative entry: min={float(p.min()):.6f}")
    p = np.clip(p, 0.0, 1.0)
    p = p / float(p.sum())
    mean = float(np.dot(p, v))
    var = float(np.dot(p, (v - mean) ** 2))
    return mean, float(np.sqrt(max(var, 0.0)))


def compute_het_metrics(
    pred_df: pd.DataFrame,
    *,
    attributes: Sequence[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute per-attribute and attribute-averaged heterogeneity metrics from saved probability predictions.

    Parameters
    ----------
    pred_df:
        DataFrame containing columns `REQUIRED_PRED_COLS`, where `human_probs` and `model_probs` hold
        1D probability arrays over the K ordered options of each eligible binary or ordinal question.
    attributes:
        Optional subset/ordering of demographic attributes to include. When None, uses all attributes
        present in `pred_df` in order of appearance.

    Returns
    -------
    summary:
        Unweighted attribute-average (`attr_avg`) summary dictionary containing `R2_het_avg`,
        `slope_s_avg`, `corr_rho_avg`, `disp_ratio_avg`, `n_attributes`, and `n_questions`.
    by_attr:
        Per-attribute DataFrame indexed by `attribute` with columns `R2_het`, `slope_s`, `corr_rho`,
        `disp_ratio`, `num`, `den`, `n_questions`, and `n_cells`.
    """
    missing = [col for col in REQUIRED_PRED_COLS if col not in pred_df.columns]
    if missing:
        raise KeyError(f"pred_df is missing required columns: {missing}")
    if pred_df.empty:
        raise ValueError("pred_df must be non-empty")

    if attributes is None:
        attr_order = list(dict.fromkeys(pred_df["attribute"].astype(str).tolist()))
    else:
        attr_order = [str(a) for a in attributes]
        present = set(pred_df["attribute"].astype(str).unique())
        missing_attrs = [a for a in attr_order if a not in present]
        if missing_attrs:
            raise KeyError(f"Requested attributes not found in pred_df: {missing_attrs}")

    df = pred_df[pred_df["attribute"].astype(str).isin(set(attr_order))].copy()
    if df.empty:
        raise ValueError("No rows remain after filtering pred_df to requested attributes")

    # Precompute scalar means and within-group SDs from full K-option probability vectors
    human_means = np.empty(len(df), dtype=np.float64)
    model_means = np.empty(len(df), dtype=np.float64)
    human_sds = np.empty(len(df), dtype=np.float64)
    model_sds = np.empty(len(df), dtype=np.float64)

    for idx, (h_probs, m_probs) in enumerate(zip(df["human_probs"], df["model_probs"], strict=True)):
        h_arr = np.asarray(h_probs, dtype=np.float64)
        m_arr = np.asarray(m_probs, dtype=np.float64)
        if h_arr.shape != m_arr.shape:
            raise ValueError(f"Row {idx}: human_probs shape {h_arr.shape} != model_probs shape {m_arr.shape}")
        scores = option_score_vector(len(h_arr))
        human_means[idx], human_sds[idx] = distribution_mean_and_sd(h_arr, scores)
        model_means[idx], model_sds[idx] = distribution_mean_and_sd(m_arr, scores)

    df = df.assign(
        human_mean=human_means,
        model_mean=model_means,
        human_sd=human_sds,
        model_sd=model_sds,
    )

    attr_rows: list[dict[str, object]] = []
    for attr in attr_order:
        attr_df = df[df["attribute"].astype(str) == attr]
        num_total = 0.0
        den_total = 0.0
        xy_total = 0.0
        xx_total = 0.0
        human_within_var_sum = 0.0
        model_within_var_sum = 0.0
        n_questions = 0
        n_cells = 0

        for qid, q_df in attr_df.groupby("qid", sort=False):
            if len(q_df) < 2:
                raise ValueError(f"({qid}, {attr}): expected >= 2 demographic levels, got {len(q_df)}")
            counts = q_df["n_respondents"].to_numpy(dtype=np.float64)
            if np.any(counts <= 0):
                raise ValueError(f"({qid}, {attr}): n_respondents must be positive, got min={counts.min()}")
            weights = counts / float(counts.sum())

            sigmas = q_df["sigma_q"].to_numpy(dtype=np.float64)
            sigma_q = float(sigmas[0])
            if not np.allclose(sigmas, sigma_q, rtol=1e-6, atol=1e-9):
                raise ValueError(f"({qid}, {attr}): inconsistent sigma_q values within question")
            if sigma_q <= 0.0:
                raise ValueError(f"({qid}, {attr}): sigma_q must be > 0, got {sigma_q}")

            mu_h = q_df["human_mean"].to_numpy(dtype=np.float64)
            mu_m = q_df["model_mean"].to_numpy(dtype=np.float64)
            # Center each side around its own population-weighted grand mean and scale by human SD
            delta_h = (mu_h - float(np.dot(weights, mu_h))) / sigma_q
            delta_m = (mu_m - float(np.dot(weights, mu_m))) / sigma_q

            den_total += float(np.dot(weights, delta_h ** 2))
            num_total += float(np.dot(weights, (delta_m - delta_h) ** 2))
            xy_total += float(np.dot(weights, delta_m * delta_h))
            xx_total += float(np.dot(weights, delta_m ** 2))

            # Pool within-segment variance across groups (weighted by w_g), then across questions
            sd_h = q_df["human_sd"].to_numpy(dtype=np.float64)
            sd_m = q_df["model_sd"].to_numpy(dtype=np.float64)
            human_within_var_sum += float(np.dot(weights, sd_h ** 2))
            model_within_var_sum += float(np.dot(weights, sd_m ** 2))
            n_questions += 1
            n_cells += len(q_df)

        if den_total <= 0.0:
            raise ValueError(f"Attribute {attr!r} has zero human heterogeneity signal (den_total=0)")
        if human_within_var_sum <= 0.0:
            raise ValueError(f"Attribute {attr!r} has zero human within-segment variance")

        r2_het = 1.0 - num_total / den_total
        slope_s = xy_total / den_total
        corr_rho = xy_total / float(np.sqrt(xx_total * den_total)) if xx_total > 0.0 else 0.0
        disp_ratio = float(np.sqrt(model_within_var_sum) / np.sqrt(human_within_var_sum))

        attr_rows.append(
            {
                "attribute": attr,
                "R2_het": float(r2_het),
                "slope_s": float(slope_s),
                "corr_rho": float(corr_rho),
                "disp_ratio": float(disp_ratio),
                "num": float(num_total),
                "den": float(den_total),
                "n_questions": int(n_questions),
                "n_cells": int(n_cells),
            }
        )

    by_attr = pd.DataFrame(attr_rows).set_index("attribute")
    summary = {
        "R2_het_avg": float(by_attr["R2_het"].mean()),
        "slope_s_avg": float(by_attr["slope_s"].mean()),
        "corr_rho_avg": float(by_attr["corr_rho"].mean()),
        "disp_ratio_avg": float(by_attr["disp_ratio"].mean()),
        "n_attributes": int(len(by_attr)),
        "n_questions": int(df["qid"].nunique()),
    }
    return summary, by_attr


def compute_human_split_half(
    raw_df: pd.DataFrame,
    *,
    attributes: Sequence[str],
    n_splits: int = 20,
    seed: int = 42,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute the empirical human split-half benchmark for `R2_het(d)` and its attribute average.

    Within each `(qid, attribute, level)` cell with `n >= 2`, respondents are split randomly 50/50
    into Half A and Half B. Half B's centered shifts predict Half A's centered shifts under the exact
    `R2_het(d)` formula, averaged across `n_splits` random partitions.

    Parameters
    ----------
    raw_df:
        Respondent-level DataFrame containing `qid`, `option_codes`, `answer_code`, and every column
        named in `attributes`, filtered to eligible binary and ordinal items.
    attributes:
        Demographic columns to evaluate.
    n_splits:
        Number of random half splits to average (default 20).
    seed:
        RNG seed for deterministic splits.
    """
    required_raw = ("qid", "option_codes", "answer_code", *attributes)
    missing = [col for col in required_raw if col not in raw_df.columns]
    if missing:
        raise KeyError(f"raw_df is missing required columns: {missing}")
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")

    attr_list = [str(a) for a in attributes]

    # Pre-extract scalar y scores in [0, 1] and per-question sigma_q once for speed
    prepared_questions: list[tuple[str, float, dict[str, list[np.ndarray]]]] = []
    for qid, q_df in raw_df.groupby("qid", sort=False):
        codes = [int(c) for c in q_df["option_codes"].iloc[0]]
        if len(codes) < 2:
            raise ValueError(f"{qid}: expected >= 2 option codes, got {len(codes)}")
        pos_map = {code: idx / (len(codes) - 1) for idx, code in enumerate(codes)}
        y_series = q_df["answer_code"].astype(int).map(pos_map)
        if y_series.isna().any():
            raise ValueError(f"{qid}: answer_code values do not match option_codes {codes}")
        y_all = y_series.to_numpy(dtype=np.float64)
        sigma_q = float(np.std(y_all, ddof=0))
        if sigma_q <= 0.0:
            raise ValueError(f"{qid}: zero human response variance (sigma_q=0)")

        attr_arrays: dict[str, list[np.ndarray]] = {}
        for attr in attr_list:
            col = q_df[attr]
            valid_mask = col.notna().to_numpy()
            if not np.any(valid_mask):
                continue
            vals = col.to_numpy()[valid_mask]
            y_valid = y_all[valid_mask]
            level_groups: list[np.ndarray] = []
            for lvl in pd.unique(vals):
                lvl_y = y_valid[vals == lvl]
                # Require at least 2 respondents in the cell to split cleanly into Half A and Half B
                if len(lvl_y) >= 2:
                    level_groups.append(lvl_y)
            if len(level_groups) >= 2:
                attr_arrays[attr] = level_groups
        prepared_questions.append((str(qid), sigma_q, attr_arrays))

    rng = np.random.default_rng(seed)
    split_r2: dict[str, list[float]] = {attr: [] for attr in attr_list}

    for _ in range(n_splits):
        num_by_attr = {attr: 0.0 for attr in attr_list}
        den_by_attr = {attr: 0.0 for attr in attr_list}

        for _qid, sigma_q, attr_arrays in prepared_questions:
            for attr, level_groups in attr_arrays.items():
                mu_a = np.empty(len(level_groups), dtype=np.float64)
                mu_b = np.empty(len(level_groups), dtype=np.float64)
                counts = np.empty(len(level_groups), dtype=np.float64)

                for g_idx, lvl_y in enumerate(level_groups):
                    n_g = len(lvl_y)
                    perm = rng.permutation(n_g)
                    half = n_g // 2
                    mu_a[g_idx] = float(lvl_y[perm[:half]].mean())
                    mu_b[g_idx] = float(lvl_y[perm[half:]].mean())
                    counts[g_idx] = float(n_g)

                weights = counts / float(counts.sum())
                delta_a = (mu_a - float(np.dot(weights, mu_a))) / sigma_q
                delta_b = (mu_b - float(np.dot(weights, mu_b))) / sigma_q
                den_by_attr[attr] += float(np.dot(weights, delta_a ** 2))
                num_by_attr[attr] += float(np.dot(weights, (delta_b - delta_a) ** 2))

        for attr in attr_list:
            if den_by_attr[attr] <= 0.0:
                raise ValueError(f"Split-half denominator is 0 for attribute {attr!r}")
            split_r2[attr].append(1.0 - num_by_attr[attr] / den_by_attr[attr])

    rows = [
        {
            "attribute": attr,
            "R2_het_split_half": float(np.mean(split_r2[attr])),
            "R2_het_split_half_sd": float(np.std(split_r2[attr], ddof=1)) if n_splits > 1 else 0.0,
        }
        for attr in attr_list
    ]
    by_attr = pd.DataFrame(rows).set_index("attribute")
    summary = {
        "R2_het_split_half_avg": float(by_attr["R2_het_split_half"].mean()),
        "n_splits": int(n_splits),
        "n_attributes": int(len(by_attr)),
        "n_questions": int(len(prepared_questions)),
    }
    return summary, by_attr


def compute_human_segment_split_half(
    raw_df: pd.DataFrame,
    *,
    attributes: Sequence[str],
    level_order: dict[str, Sequence[str]],
    n_splits: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Human split-half ceiling for the live validation segment metrics (dashboard "Live per-attribute").

    The live validator logs, per `attribute=level` segment, the human answer position averaged over the
    validator's questions (`segment_table`). The dashboard compares model and human segment positions with:

    - Segment R² proxy: `1 - Σ(Δm - Δh)² / ΣΔh²` on level-centered (unweighted level mean) positions
    - Contrast r: Pearson r of the same centered positions (defined for >= 3 levels)

    This function answers "what would a second, independent half of the human sample score?". Within each
    `(qid, attribute, level)` cell with `n >= 2`, respondents are split randomly 50/50 into Half A and Half B;
    each half's segment position is the mean over questions of its cell mean answer position (option scores
    `[0, 1/(K-1), ..., 1]`, matching `answer_position`). Half B plays the model and Half A the human. Values
    are combined over `n_splits` random partitions: the R² is pooled (`1 - ΣSSE / ΣSS_A` over splits), because a
    per-split ratio explodes when an attribute's human level differences are close to zero, and r is the mean
    over splits. Like `compute_human_split_half`, each half has half the respondents, so this is a conservative
    ceiling.

    Parameters
    ----------
    raw_df:
        Respondent-level rows with `qid`, `option_codes`, `answer_code`, and every column in `attributes`.
    attributes:
        Demographic columns to evaluate.
    level_order:
        attribute -> levels in `persona_spec.yaml` order (the live segment order).
    n_splits:
        Number of random half splits to average.
    seed:
        RNG seed for deterministic splits.

    Returns
    -------
    DataFrame indexed by attribute with `segment_r2_split_half` (pooled), `segment_r2_split_half_median`
    (median of per-split values), `contrast_r_split_half`, `contrast_r_split_half_sd` (NaN for < 3 levels),
    `n_levels`, `n_questions`.
    """
    required_raw = ("qid", "option_codes", "answer_code", *attributes)
    missing = [col for col in required_raw if col not in raw_df.columns]
    if missing:
        raise KeyError(f"raw_df is missing required columns: {missing}")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2 for a standard deviation, got {n_splits}")
    attr_list = [str(a) for a in attributes]
    unknown_attrs = [a for a in attr_list if a not in level_order]
    if unknown_attrs:
        raise KeyError(f"level_order is missing attributes: {unknown_attrs}")

    # 1. Per question: scalar answer scores in [0, 1], grouped by (attribute, level) cells with n >= 2
    #    cells_by_attr[attr][level] = list of per-question score arrays
    cells_by_attr: dict[str, dict[str, list[np.ndarray]]] = {attr: {} for attr in attr_list}
    n_questions_by_attr: dict[str, set[str]] = {attr: set() for attr in attr_list}
    for qid, q_df in raw_df.groupby("qid", sort=False):
        codes = [int(c) for c in q_df["option_codes"].iloc[0]]
        scores = option_score_vector(len(codes))
        code_to_score = {code: float(scores[idx]) for idx, code in enumerate(codes)}
        y_series = q_df["answer_code"].astype(int).map(code_to_score)
        if y_series.isna().any():
            raise ValueError(f"{qid}: answer_code values do not match option_codes {codes}")
        y_all = y_series.to_numpy(dtype=np.float64)
        for attr in attr_list:
            col = q_df[attr]
            valid_mask = col.notna().to_numpy()
            levels = col.to_numpy()[valid_mask].astype(str)
            y_valid = y_all[valid_mask]
            for level in pd.unique(levels):
                level_scores = y_valid[levels == level]
                # A cell needs >= 2 respondents to split into two non-empty halves
                if len(level_scores) >= 2:
                    cells_by_attr[attr].setdefault(str(level), []).append(level_scores)
                    n_questions_by_attr[attr].add(str(qid))

    rng = np.random.default_rng(seed)
    rows = []
    for attr in attr_list:
        # 2. Live segment order: persona_spec.yaml level order, restricted to realized levels
        unknown_levels = sorted(set(cells_by_attr[attr]) - set(level_order[attr]))
        if unknown_levels:
            raise ValueError(f"{attr}: levels {unknown_levels} are not in persona_spec.yaml")
        ordered_levels = [lvl for lvl in level_order[attr] if lvl in cells_by_attr[attr]]
        if len(ordered_levels) < 2:
            raise ValueError(f"{attr}: expected >= 2 splittable levels, got {ordered_levels}")

        # 3. Repeated random half splits: segment positions per half, then the two live metrics
        sse_values: list[float] = []
        ss_a_values: list[float] = []
        r_values: list[float] = []
        for _ in range(n_splits):
            position_a = np.empty(len(ordered_levels), dtype=np.float64)
            position_b = np.empty(len(ordered_levels), dtype=np.float64)
            for level_idx, level in enumerate(ordered_levels):
                half_a_means = []
                half_b_means = []
                for level_scores in cells_by_attr[attr][level]:
                    perm = rng.permutation(len(level_scores))
                    half = len(level_scores) // 2
                    half_a_means.append(float(level_scores[perm[:half]].mean()))
                    half_b_means.append(float(level_scores[perm[half:]].mean()))
                position_a[level_idx] = float(np.mean(half_a_means))
                position_b[level_idx] = float(np.mean(half_b_means))
            centered_a = position_a - position_a.mean()
            centered_b = position_b - position_b.mean()
            ss_a = float(np.sum(centered_a**2))
            if ss_a <= 0.0:
                raise ValueError(f"{attr}: Half A has zero between-level variance")
            sse_values.append(float(np.sum((centered_b - centered_a) ** 2)))
            ss_a_values.append(ss_a)
            if len(ordered_levels) >= 3:
                ss_b = float(np.sum(centered_b**2))
                if ss_b <= 0.0:
                    raise ValueError(f"{attr}: Half B has zero between-level variance")
                r_values.append(float(np.dot(centered_a, centered_b)) / float(np.sqrt(ss_a * ss_b)))

        rows.append(
            {
                "attribute": attr,
                "segment_r2_split_half": 1.0 - float(np.sum(sse_values)) / float(np.sum(ss_a_values)),
                "segment_r2_split_half_median": float(
                    np.median(1.0 - np.asarray(sse_values) / np.asarray(ss_a_values))
                ),
                "contrast_r_split_half": float(np.mean(r_values)) if r_values else float("nan"),
                "contrast_r_split_half_sd": float(np.std(r_values, ddof=1)) if r_values else float("nan"),
                "n_levels": len(ordered_levels),
                "n_questions": len(n_questions_by_attr[attr]),
            }
        )
    return pd.DataFrame(rows).set_index("attribute")
