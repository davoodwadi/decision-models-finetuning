"""Minimal proof-of-concept: single train/val split choice training + no-refit Empirical Bayes blend.

Reuses all dataset, OLS, caching, tokenization, and PyTorch primitives from `exp2/src/`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from IPython.display import display
from tqdm.auto import tqdm

from data.base import build_long_records, predict_probs_grouped
from src.ols import (
    DesignBundle,
    compute_subset_partworth_mse,
    fit_ols_slopes,
    normalize_partworths,
    normalized_mse,
    task_probs_to_ols_outcomes,
)
from src.training import (
    CarryOverBatchStream,
    LRSchedule,
    build_lr_scheduler,
    epochs_to_steps,
    evaluate_binary_items_ce_and_probs,
    prepare_binary_training_items,
    restore_trainable_weights,
    snapshot_trainable_weights,
    summed_nll,
)


def subset_normalized_partworths(
    design: DesignBundle,
    resp_ids: set[str] | frozenset[str] | tuple[str, ...] | list[str],
) -> np.ndarray:
    """Fit OLS on human outcomes for `resp_ids` and return normalized part-worths."""
    id_set = {str(r) for r in resp_ids}
    if not id_set:
        raise ValueError("resp_ids must be non-empty")
    mask = np.isin(design.row_respondent_ids.astype(str), list(id_set))
    if not np.any(mask):
        raise ValueError("No design rows matched resp_ids")
    slopes = fit_ols_slopes(design.design_matrix[mask], design.human_outcomes[mask])
    return normalize_partworths(slopes, design.attributes)


def jackknife_subset_mse(
    design: DesignBundle,
    resp_ids: set[str] | frozenset[str] | tuple[str, ...] | list[str],
) -> float:
    """Finite-population-corrected delete-1 respondent jackknife MSE estimate strictly inside `resp_ids`."""
    unique_sub = sorted({str(r) for r in resp_ids})
    n = len(unique_sub)
    if n < 2:
        raise ValueError(f"Delete-1 jackknife requires at least 2 respondents, got {n}")

    all_rids = design.row_respondent_ids.astype(str)
    n_total = int(np.unique(all_rids).size)
    if n > n_total:
        raise ValueError(f"Subset size {n} exceeds total respondents {n_total}")

    p = design.design_matrix.shape[1]
    a_sub = np.empty((n, p, p), dtype=np.float64)
    b_sub = np.empty((n, p), dtype=np.float64)
    for i, rid in enumerate(unique_sub):
        mask = all_rids == rid
        if not np.any(mask):
            raise KeyError(f"Respondent {rid!r} not found in design")
        xi = design.design_matrix[mask]
        yi = design.human_outcomes[mask]
        a_sub[i] = xi.T @ xi
        b_sub[i] = xi.T @ yi

    a_loo = a_sub.sum(axis=0, keepdims=True) - a_sub
    b_loo = b_sub.sum(axis=0, keepdims=True) - b_sub
    conds = np.linalg.cond(a_loo)
    if not np.all(np.isfinite(conds) & (conds < 1e10)):
        raise np.linalg.LinAlgError(
            f"Ill-conditioned leave-one-respondent-out OLS at n={n} (max cond={float(np.max(conds)):.2e})"
        )

    coefs_loo = np.linalg.solve(a_loo, b_loo[:, :, None])[..., 0]
    pws_loo = np.stack(
        [normalize_partworths(coefs_loo[i, 1:], design.attributes) for i in range(n)],
        axis=0,
    )
    mean_loo = pws_loo.mean(axis=0, keepdims=True)
    fpc = 1.0 - (n / n_total)
    level_vars = fpc * ((n - 1.0) / n) * np.sum((pws_loo - mean_loo) ** 2, axis=0)
    return float(np.mean(level_vars))


def eb_blend_partworths(
    model_pw: np.ndarray,
    human_pw: np.ndarray,
    v_hat: float,
) -> tuple[np.ndarray, float]:
    """Zero-leakage Scalar Empirical Bayes blend `(1 - alpha) * model_pw + alpha * human_pw`."""
    m = np.asarray(model_pw, dtype=np.float64)
    h = np.asarray(human_pw, dtype=np.float64)
    if m.shape != h.shape or m.ndim != 1:
        raise ValueError(f"Part-worth shape mismatch: {m.shape} vs {h.shape}")
    if not np.isfinite(v_hat) or v_hat < 0.0:
        raise ValueError(f"v_hat must be finite and >= 0, got {v_hat}")
    d2 = float(np.mean((h - m) ** 2))
    alpha = float(np.clip(1.0 - v_hat / max(d2, 1e-12), 0.0, 1.0))
    return (1.0 - alpha) * m + alpha * h, alpha


def split_train_val_respondents(
    recruited_ids: tuple[str, ...] | list[str],
    *,
    n_train: int,
    n_val: int,
    seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministically partition `recruited_ids` into disjoint train (`T`) and validation (`V`) IDs."""
    ids = [str(r) for r in recruited_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("recruited_ids contains duplicates")
    if n_train < 1 or n_val < 2 or (n_train + n_val) != len(ids):
        raise ValueError(
            f"Invalid split sizes: n_train={n_train}, n_val={n_val}, len(recruited_ids)={len(ids)}"
        )
    rng = np.random.default_rng(seed + 100_000)
    perm = rng.permutation(len(ids))
    train_ids = tuple(ids[i] for i in perm[:n_train])
    val_ids = tuple(ids[i] for i in perm[n_train:])
    return train_ids, val_ids


def _format_live_table(rows: list[dict[str, Any]], best_step: int) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["epoch"] = df["epoch"].map(lambda x: round(float(x), 2))
    df["lr"] = df["lr"].map(lambda x: f"{float(x):.2e}")
    df["train_nll"] = df["train_nll"].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    df["val_nll"] = df["val_nll"].map(lambda x: f"{float(x):.4f}")
    df["val_pw_mse"] = df["val_pw_mse"].map(lambda x: f"{float(x):.4f}")
    df["best"] = np.where(df["step"] == best_step, "<--", "")
    cols = ["step", "epoch", "lr", "train_nll", "val_nll", "val_pw_mse", "best"]
    return df[cols]


def _predict_full_probs(kev: Any, eval_bundle: Any, *, show_progress: bool) -> np.ndarray:
    return np.stack(
        predict_probs_grouped(kev, eval_bundle, show_progress=show_progress)
    ).astype(np.float64)


def run_single_split_seed(
    *,
    seed: int,
    choice_df: pd.DataFrame,
    design: DesignBundle,
    persona_cols: list[str],
    include_country: bool,
    recruited_ids: tuple[str, ...],
    n_train: int,
    n_val: int,
    step0_probs: np.ndarray,
    seed_dir: Path,
    kev: Any | None = None,
    initial_weights: list[torch.Tensor] | None = None,
    eval_bundle: Any | None = None,
    max_epochs: float = 10.0,
    learning_rate: float = 5e-6,
    lr_schedule: LRSchedule = "onecycle",
    onecycle_pct_start: float = 0.1,
    onecycle_div_factor: float = 25.0,
    onecycle_final_div_factor: float = 1e4,
    weight_decay: float = 0.01,
    batch_size: int = 32,
    micro_batch_size: int = 16,
    eval_batch_size: int = 64,
    grad_clip_norm: float = 1.0,
    group_tasks_per_respondent: int = 5,
    retrain: bool = True,
    show_progress: bool = True,
    show_live_table: bool = True,
    full_eval_fn: Any | None = None,
) -> dict[str, Any]:
    """Train on T (n_train) while tracking held-out V (n_val) at every step; score full dataset once at t*."""
    seed_dir = Path(seed_dir)
    hist_path = seed_dir / "history.csv"
    probs_path = seed_dir / "probs_tstar.npy"
    meta_path = seed_dir / "meta.json"

    train_ids, val_ids = split_train_val_respondents(
        recruited_ids, n_train=n_train, n_val=n_val, seed=seed
    )

    if (not retrain) and hist_path.is_file() and probs_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tuple(meta["train_ids"]) != train_ids or tuple(meta["val_ids"]) != val_ids:
            raise ValueError(f"Saved split mismatch in {seed_dir}; set retrain=True to recompute.")
        history_df = pd.read_csv(hist_path)
        probs_tstar = np.load(probs_path)
        print(
            f"[Seed {seed}] Loaded saved run from {seed_dir.name} "
            f"(best_step={meta['best_step']}, val_nll={meta['best_val_nll']:.4f})"
        )
        return {
            "seed": seed,
            "recruited_ids": recruited_ids,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "history_df": history_df,
            "best_step": int(meta["best_step"]),
            "best_val_nll": float(meta["best_val_nll"]),
            "step0_val_nll": float(meta["step0_val_nll"]),
            "probs_tstar": probs_tstar,
        }

    if kev is None or initial_weights is None or (eval_bundle is None and full_eval_fn is None):
        raise ValueError("Loaded `kev`, `initial_weights`, and `eval_bundle` are required when training.")

    train_id_set = frozenset(train_ids)
    val_id_set = frozenset(val_ids)

    all_records = build_long_records(
        choice_df,
        persona_cols=persona_cols,
        include_country=include_country,
        year="covid",
    )
    train_records = [rec for rec in all_records if str(rec["CASEID"]) in train_id_set]
    val_records = [rec for rec in all_records if str(rec["CASEID"]) in val_id_set]

    train_items = prepare_binary_training_items(train_records, kev.encoder, show_progress=False)
    val_items = prepare_binary_training_items(val_records, kev.encoder, show_progress=False)
    val_row_indices = np.array([int(item["row_idx"]) for item in val_items], dtype=np.int64)

    max_steps = epochs_to_steps(max_epochs, num_tasks=len(train_items), batch_size=batch_size)
    eval_fn = full_eval_fn if full_eval_fn is not None else (
        lambda m: _predict_full_probs(m, eval_bundle, show_progress=show_progress)
    )

    restore_trainable_weights(kev, initial_weights)
    try:
        # Step 0 evaluation on V
        val_nll_0, val_probs_0 = evaluate_binary_items_ce_and_probs(
            kev, val_items, batch_size=eval_batch_size
        )
        val_mse_0 = float(compute_subset_partworth_mse(design, val_row_indices, val_probs_0))

        best_step = 0
        best_val_nll = float(val_nll_0)
        best_weights = snapshot_trainable_weights(kev)

        rows: list[dict[str, Any]] = [
            {
                "seed": seed,
                "step": 0,
                "epoch": 0.0,
                "lr": 0.0,
                "train_nll": float("nan"),
                "val_nll": float(val_nll_0),
                "val_pw_mse": val_mse_0,
            }
        ]

        print(
            f"\n=== Seed {seed} | T={n_train} ({len(train_items)} tasks), "
            f"V={n_val} ({len(val_items)} tasks), max_steps={max_steps} ==="
        )
        live_handle = None
        if show_live_table:
            live_handle = display(
                _format_live_table(rows, best_step),
                display_id=True,
            )

        optimizer = torch.optim.AdamW(
            kev.trainable_parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
        )
        scheduler = build_lr_scheduler(
            optimizer,
            lr_schedule=lr_schedule,
            max_lr=float(learning_rate),
            total_steps=max_steps,
            pct_start=onecycle_pct_start,
            div_factor=onecycle_div_factor,
            final_div_factor=onecycle_final_div_factor,
        )
        stream = CarryOverBatchStream(
            train_items,
            batch_size=batch_size,
            shuffle_rng=np.random.default_rng(seed + 200_000),
            group_tasks_per_respondent=group_tasks_per_respondent,
        )

        pbar = tqdm(
            range(1, max_steps + 1),
            desc=f"Seed {seed} (T={n_train}, V={n_val})",
            unit="step",
            disable=not show_progress,
        )
        for step in pbar:
            batch = stream.next_batch()
            current_lr = float(optimizer.param_groups[0]["lr"])
            kev.train()
            optimizer.zero_grad(set_to_none=True)
            total_batch_nll = 0.0
            for start in range(0, len(batch), micro_batch_size):
                micro = batch[start : start + micro_batch_size]
                loss_sum = summed_nll(kev, micro)
                (loss_sum / float(len(batch))).backward()
                total_batch_nll += float(loss_sum.detach().item())

            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(kev.trainable_parameters(), float(grad_clip_norm))
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            train_nll = total_batch_nll / float(len(batch))
            val_nll, val_probs = evaluate_binary_items_ce_and_probs(
                kev, val_items, batch_size=eval_batch_size
            )
            val_mse = float(compute_subset_partworth_mse(design, val_row_indices, val_probs))
            epoch = float(step * batch_size) / float(len(train_items))

            if float(val_nll) < best_val_nll - 1e-12:
                best_val_nll = float(val_nll)
                best_step = int(step)
                best_weights = snapshot_trainable_weights(kev)

            rows.append(
                {
                    "seed": seed,
                    "step": int(step),
                    "epoch": epoch,
                    "lr": current_lr,
                    "train_nll": train_nll,
                    "val_nll": float(val_nll),
                    "val_pw_mse": val_mse,
                }
            )
            pbar.set_postfix(
                ep=f"{epoch:.2f}",
                tr=f"{train_nll:.4f}",
                val=f"{val_nll:.4f}",
                v_mse=f"{val_mse:.4f}",
                best=best_step,
            )
            if live_handle is not None:
                live_handle.update(_format_live_table(rows, best_step))

        # Single full-dataset evaluation at best_step (skip if best_step == 0)
        if best_step == 0:
            probs_tstar = np.asarray(step0_probs, dtype=np.float64).copy()
            print(f"[Seed {seed}] best_step=0 (no step beat step 0); reused cached step-0 predictions.")
        else:
            restore_trainable_weights(kev, best_weights)
            print(f"[Seed {seed}] Evaluating full dataset once at best_step={best_step} (val_nll={best_val_nll:.4f})...")
            probs_tstar = np.asarray(eval_fn(kev), dtype=np.float64)
            if probs_tstar.shape != step0_probs.shape:
                raise AssertionError(
                    f"Full-dataset probs shape {probs_tstar.shape} != expected {step0_probs.shape}"
                )

        history_df = pd.DataFrame(rows)
        seed_dir.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(hist_path, index=False)
        np.save(probs_path, probs_tstar)
        meta_path.write_text(
            json.dumps(
                {
                    "seed": int(seed),
                    "n_train": int(n_train),
                    "n_val": int(n_val),
                    "recruited_ids": list(recruited_ids),
                    "train_ids": list(train_ids),
                    "val_ids": list(val_ids),
                    "best_step": int(best_step),
                    "best_val_nll": float(best_val_nll),
                    "step0_val_nll": float(val_nll_0),
                    "max_steps": int(max_steps),
                    "learning_rate": float(learning_rate),
                    "lr_schedule": str(lr_schedule),
                    "batch_size": int(batch_size),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "seed": seed,
            "recruited_ids": recruited_ids,
            "train_ids": train_ids,
            "val_ids": val_ids,
            "history_df": history_df,
            "best_step": best_step,
            "best_val_nll": best_val_nll,
            "step0_val_nll": float(val_nll_0),
            "probs_tstar": probs_tstar,
        }
    finally:
        restore_trainable_weights(kev, initial_weights)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_seed_methods(
    design: DesignBundle,
    *,
    full_pw: np.ndarray,
    step0_pw: np.ndarray,
    seed_result: dict[str, Any],
) -> dict[str, Any]:
    """Compare all 5 methods on one seed using Normalized Part-Worth MSE vs. full-sample benchmark."""
    recruited_ids = seed_result["recruited_ids"]
    val_ids = seed_result["val_ids"]

    # 1. Human-only S_25
    pw_s25 = subset_normalized_partworths(design, recruited_ids)
    human_only_mse = float(normalized_mse(pw_s25, full_pw))

    # 2. Step-0 alone
    step0_mse = float(normalized_mse(step0_pw, full_pw))

    # 3. Step-0 + S_25 Zero-leakage EB (no training)
    v_hat_s25 = jackknife_subset_mse(design, recruited_ids)
    pw_step0_eb, alpha_step0_eb = eb_blend_partworths(step0_pw, pw_s25, v_hat_s25)
    step0_eb_mse = float(normalized_mse(pw_step0_eb, full_pw))

    # 4. Trained M_{t*}(T) alone
    trained_outcomes = task_probs_to_ols_outcomes(seed_result["probs_tstar"], design)
    pw_trained = normalize_partworths(
        fit_ols_slopes(design.design_matrix, trained_outcomes),
        design.attributes,
    )
    trained_only_mse = float(normalized_mse(pw_trained, full_pw))

    # 5. No-refit EB blend: M_{t*}(T) + untouched V
    pw_val = subset_normalized_partworths(design, val_ids)
    v_hat_val = jackknife_subset_mse(design, val_ids)
    pw_trained_eb, alpha_trained_eb = eb_blend_partworths(pw_trained, pw_val, v_hat_val)
    trained_eb_mse = float(normalized_mse(pw_trained_eb, full_pw))

    # 6. EB blend with full subsample S_n: M_{t*}(T) + S_n
    pw_trained_s25_eb, alpha_trained_s25_eb = eb_blend_partworths(pw_trained, pw_s25, v_hat_s25)
    trained_s25_eb_mse = float(normalized_mse(pw_trained_s25_eb, full_pw))

    return {
        "seed": int(seed_result["seed"]),
        "best_step": int(seed_result["best_step"]),
        "step0_val_nll": float(seed_result["step0_val_nll"]),
        "best_val_nll": float(seed_result["best_val_nll"]),
        "human_only_mse": human_only_mse,
        "step0_mse": step0_mse,
        "step0_eb_alpha": float(alpha_step0_eb),
        "step0_eb_mse": step0_eb_mse,
        "trained_only_mse": trained_only_mse,
        "trained_eb_alpha": float(alpha_trained_eb),
        "trained_eb_mse": trained_eb_mse,
        "trained_s25_eb_alpha": float(alpha_trained_s25_eb),
        "trained_s25_eb_mse": trained_s25_eb_mse,
    }
