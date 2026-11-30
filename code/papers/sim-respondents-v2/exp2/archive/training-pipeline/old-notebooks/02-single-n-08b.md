# 02-single-n-08b — notes

This notebook choice-trains `KEV-0.8B` on the answers of one recruited sample of `n` Vaccines 2021 respondents and scores the result. It handles one `n` per run. To study another `n`, change `N_RECRUITED` and run it again; each design gets its own run folder. It replaces the multi-`n` sweep notebook (now `archive/02-sweep-sync-kfold-08b.ipynb`).

## Terms

- **Task:** one vaccine profile shown to one respondent, who answers whether they would get it (binary). Every respondent has 7 tasks, so there are 7,672 tasks across 1,096 respondents.
- **S_n (recruited):** the first `n` respondents after shuffling all 1,096 with `SEED`. Their answers are the only human data the model trains on. With the same `SEED`, S_25 lies inside S_50, and so on.
- **U_n (unrecruited):** the other 1,096 − n respondents. They are used only for scoring, never for training or for choosing the stopping point.
- **Step and carry-over batch stream (`CarryOverBatchStream`):** one optimizer update over an exact batch of `BATCH_SIZE` tasks (`32`). Whenever fewer than `BATCH_SIZE` tasks remain in the current shuffled pass, a fresh shuffled pass over all training tasks is appended and the leftovers carry over seamlessly into the next batch. Every optimizer step therefore has identical size `BATCH_SIZE` (no small noisy remainder steps, and zero dropped tasks).
- **Epoch budget (`MAX_EPOCHS`):** total training budget expressed intuitively as passes over a fold's training tasks and converted to exact steps via `max_steps = round(MAX_EPOCHS * mean_fold_train_tasks / BATCH_SIZE)` (for `n = 25`, `MAX_EPOCHS = 10` gives `round(10 * 140 / 32) = 44` steps per fold).
- **Eval cadence (`EVAL_EVERY_STEPS`):** how many optimizer steps elapse between held-out CV evaluations across all $K$ folds (`1` gives a granular step-by-step lens for debugging).
- **Fold:** S_n is split into `N_FOLDS` groups of respondents. Fold k's model trains on the other groups and is scored on group k, its held-out respondents.
- **Held-out CE:** mean −log P(the option the respondent chose), over tasks the model never trained on. A coin flip scores ln 2 ≈ 0.693.
- **Pooled held-out CE (per step):** held-out CE over all S_n tasks at that step, each task scored by the one fold model that never trained on it.
- **Best step ($s^*$):** the single optimizer step minimizing pooled held-out CE across all $K$ folds (chosen from $S_n$ alone, avoiding per-fold survivorship bias), alongside its equivalent fractional epoch $e^* = s^* \cdot \text{BATCH\_SIZE} / \text{mean\_fold\_train\_tasks}$.
- **Full-$S_n$ retrain length (`REFIT_STEPS_MODE`):** translates $s^*$ from fold CV (which trains on $(K-1)/K$ of $S_n$) into the step count for retraining on 100% of $S_n$:
  - **`"raw_steps"` (default):** retrain on full $S_n$ for exact $s^*$ optimizer steps. This matches the exact AdamW update count and parameter-update distance of each fold (while each task is seen $(K-1)/K$ as many times).
  - **`"match_epochs"`:** retrain for `round(s* * full_train_tasks / mean_fold_train_tasks)` steps (e.g., `round(1.25 * s*)` for $K = 5$) so every task in $S_n$ receives the same number of data passes as in fold CV.
  - *(Note: the pooled $K$-fold ensemble evaluates each fold directly at $s^*$, requiring no conversion.)*

## Steps

0. **Design:** every choice that can change between runs (`n`, `seed`, `n_folds`, `max_epochs`, `eval_every_steps`, `refit_steps_mode`, optimizer settings, where results go).
1. **S_n and U_n:** respondent and task counts for each group.
2. **Folds and step budget:** which respondents each fold holds out, task counts, and the derived `MAX_STEPS`.
3. **Run folder:** `runs/single_n/{model_slug}_n{n}_seed{seed}_k{folds}_r{lora_rank}_lr{lr}_e{max_epochs}_ev{eval_every_steps}_{hash8}/`.
   - If `trained_probs.npy` (plus `fold_probs.npy` and `pooled_probs.npy`) is already there and `RETRAIN` is False, the notebook loads the saved results and cached off-the-shelf predictions on CPU instead of training.
   - It first checks that the saved `config.json` equals the current design, and stops if it doesn't.
4. **Model:** when training, loads KEV-0.8B (released rank-16 LoRA adapter + pointer head), keeps a copy of its off-the-shelf trainable weights, loads or computes the cached off-the-shelf predictions, and tokenizes the S_n tasks.
5. **Cross-validation (`src.training.run_step_kfold_cv` + `src.viz.make_live_cv_table_callback`):** all $K$ fold models advance in lockstep from step `0` through `MAX_STEPS` with isolated per-fold `AdamW` states, `CarryOverBatchStream` buffers, and deterministic RNG states, updating a live cross-fold table every `EVAL_EVERY_STEPS` steps and retaining each fold's trainable weights at the shared best step $s^*$.
   - Micro-batches only save GPU memory: each adds its summed NLL divided by `BATCH_SIZE` to the gradient, so one optimizer step uses the exact mean gradient over `BATCH_SIZE` tasks.
   - A best step of `0` means the off-the-shelf model is kept.
6. **Curves (`src.viz.plot_cv_curves`):** one thin line per fold, the pooled held-out CE in bold, the mean train CE dashed, the best step $s^*$ marked, and a top axis showing equivalent fractional epochs.
7. **Per-fold predictions, pooled ensemble, and full-$S_n$ retrain:**
   - Restores each fold's weights at $s^*$ and predicts all 7,672 tasks (`fold_probs`, shape `(K, 7672, 2)`).
   - Pools the $K$ fold models by averaging predicted probabilities across folds (`pooled_probs = fold_probs.mean(axis=0)`).
   - Resolves `refit_steps` via `resolve_refit_steps(best_step, mode=REFIT_STEPS_MODE, ...)`, retrains one final model from off-the-shelf weights on 100% of $S_n$ using `CarryOverBatchStream` (`src.training.train_full_sample_steps`), and predicts all 7,672 tasks (`retrained_probs`).
   - Saves `final_model/` and writes `config.json`, `cv_history.csv`, `fold_probs.npy`, `pooled_probs.npy`, and `trained_probs.npy` atomically (`trained_probs.npy` last).
8. **Errors (`src.diagnostics.build_single_run_comparison_table` + `src.viz.plot_fold_and_ensemble_mse`):** strictly paired table and chart comparing $S_n$ humans only, off-the-shelf, every individual fold at $s^*$ (plus fold mean and SD), pooled $K$-fold ensemble at $s^*$, and retrained full-$S_n$ model on full-sample MSE, hybrid MSE, unseen-$U_n$ MSE, and unseen-$U_n$ choice CE.
9. **Part-worths and choice probabilities (`src.viz.plot_partworth_comparison`, `src.viz.plot_probability_distributions`):** attribute-level normalized part-worths and unseen-$U_n$ predicted probability histograms for off-the-shelf, pooled $K$-fold ensemble, and retrained full-$S_n$ model.

## Saved files (run folder)

- `config.json`: the design (including `max_epochs`, `max_steps`, `eval_every_steps`, and `refit_steps_mode`), persona columns, and data fingerprints.
- `cv_history.csv`: one row per fold × eval step, with `step`, `epoch`, `train_ce`, `heldout_ce`, `heldout_tasks`, and `step_sec`.
- `fold_probs.npy`: each fold model's predicted probabilities at $s^*$ for all 7,672 tasks, shape `(K, 7672, 2)`.
- `pooled_probs.npy`: the pooled $K$-fold ensemble probabilities (`fold_probs.mean(axis=0)`), shape `(7672, 2)`.
- `final_model/`: the choice-trained full-$S_n$ model in KEV checkpoint format.
- `trained_probs.npy`: the retrained full-$S_n$ model's predicted probabilities for all 7,672 tasks, written last so its presence means the run finished.
