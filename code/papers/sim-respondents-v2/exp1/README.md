# Experiment 1: Cross-domain choice training on historical microdata

Self-contained codebase for Experiment 1 of `sim-respondents-v2`, isolated from both v1 (`code/papers/sim-respondents/`) and live edits to `code/data/`.

## Design summary

- **Training regimes** (pure respondent-level cross-entropy, one-pass exact micro-chunked gradient accumulation):
  - `electricity` — Wu et al. (2025) electricity plans (`wu2025`, 18,591 tasks).
  - `drones` — Berke et al. (2023) drone delivery split into 4 pure-vendor pieces (`berke2023/delivery_choice_v0`–`v3`, 36,297 tasks).
  - `drones_electricity` — pooled `wu2025` + `berke2023` (54,888 tasks).
- **Validation during training:** Synchronized evaluation on Goldfarb, Kriner et al. (2026) airline flights (`kriner2026`, 2-option, 5,000 tasks) and Forsythe et al. (2023) EV adoption (`forsythe2023`, 3-option Car and SUV, 24,390 tasks). Default cadence is regime-matched (`64` steps for `electricity`, `128` steps for `drones` and `drones_electricity`, plus step 0 and the final step). All four held-out test datasets (`grummon2025`, `kantorowicz2026`, `magistro2025`, `covid`) remain strictly out-of-sample.
- **Three primary metrics per dataset** (computed jointly from one pass of predicted probabilities):
  1. `ce` — respondent-level cross-entropy in nats ($-\frac{1}{T}\sum_t \log p_{t, y_t}$), plus chance-normalized `ce_over_null = ce / H_unif` where $H_{\text{unif}} = \frac{1}{T}\sum_t \ln K_t$ ($\ln 2$ for 2-option tasks, $\ln 3$ for 3-option tasks).
  2. `beta_mse` — MSE between synthetic and human raw dummy-coded OLS slopes.
  3. `norm_beta_mse` — Option A normalized part-worth MSE ($\mathrm{MSE}_\beta$: restore omitted reference levels at 0, zero-center within each attribute, scale jointly per regression to unit average attribute range, MSE across all levels).
- **Checkpoint selection:** Defaults to `val/ce_over_null`, the equal-weighted (50/50) average of chance-normalized cross-entropy across the synchronized validation datasets ($\frac{1}{2}(\mathrm{CE}_{\mathrm{kriner2026}}/\ln 2 + \mathrm{CE}_{\mathrm{forsythe2023}}/\ln 3)$), and also supports any single-validator metric (`<val>/ce`, `<val>/ce_over_null`, `<val>/beta_mse`, `<val>/norm_beta_mse`). Composite selection fails fast if validators use unsynchronized `eval_every` intervals.
- **Persona columns:** Canonical snake_case attributes from the frozen `exp1/data/persona_spec.yaml`. Defaults to `"all"` (every standardized persona column present in each study, excluding `country`), and configurable per run (`"all"`, `"core"`, `"none"`, explicit list, or per-study dict) plus `include_country`.

## LoRA scaling policy

Experiment 1 supersedes the legacy `lora_alpha = 2 * lora_rank` convention and fixes `lora_alpha` to a constant across all adapter ranks (`FIXED_LORA_ALPHA = 128` in `src/config.py`). Under AdamW, per-parameter adapter updates have roughly constant entrywise step size, so summing across `r` rank directions scales weight updates roughly linearly with `r`. Fixing `lora_alpha = 128` gives PEFT scaling `s = 128 / r` (i.e., `s = 2.0` at rank 64, `s = 1.0` at rank 128, and `s = 0.5` at rank 256), which cancels that linear rank growth so a single peak learning rate transfers cleanly across ranks without re-tuning. Never revert to `lora_alpha = 2 * lora_rank` in Experiment 1 notebooks or scripts.

Always configure both `lora_rank` and `lora_alpha` on `Exp1TrainConfig` (via `build_regime_config`, which defaults `lora_alpha` to `FIXED_LORA_ALPHA`) and construct the model with `build_exp1_kev_model(base_checkpoint, config, ...)` from `src/model_state.py` rather than calling `KevPointerModel.build` directly. Both `lora_rank` and `lora_alpha` are recorded inside `run.json`, and `run_training` calls `assert_model_lora_config(model, config)` before training starts so any model built with a mismatched or legacy `2 * lora_rank` alpha fails immediately.

## Layout

- `data/` — Frozen minimal snapshot of `code/data/` (`base.py`, `persona_spec.py`, `persona_spec.yaml`, `persona_loaders.py`, and the 8 processed `*_long.parquet` files + loaders/stimuli).
- `src/ols.py` — Exact population OLS operators (`raw_beta_operator`, `build_population_eval`), Option A normalized part-worth computation (`normalized_partworths_df`), and unified 3-metric evaluator (`evaluate_predictions`).
- `src/studies.py` — Registry of all 8 Experiment 1 datasets (`WU2025`, `BERKE2023`, `KRINER2026`, `FORSYTHE2023`, `GRUMMON2025`, `COVID`, `KANTOROWICZ2026`, `MAGISTRO2025`) with `resolve_persona_cols`.
- `src/config.py` — CE-only `Exp1TrainConfig` and `build_regime_config` for the 3 regimes.
- `src/cache.py` — Atomic disk cache keyed by data fingerprints, `persona_spec.yaml` SHA-256, and module source hashes.
- `src/model_state.py` — Trainable-weight snapshotting, reset, gradient checkpointing toggle, and GPU cleanup.
- `src/items.py` — Per-row tokenization and caching with target-alignment assertions.
- `src/batching.py` — Single-dataset shuffled mini-batching and micro-chunking.
- `src/validation.py` — `PopulationValidator` (fused Qwen3.5 kernels + CUDA graphs) and `TrainingPathValidator` (unmerged CPU/GPU eval) returning all 3 metrics, raw OLS slopes, and normalized part-worths.
- `src/runs.py` — Atomic run-folder persistence (`run.json`, `steps.csv`, `val_history.csv`, `betas/`, `partworths/`, `best_validation.csv`, `checkpoints/best.pt`, `checkpoints/last.pt`) and exact resume state.
- `src/display.py` — `HtmlProgress`, `NullProgress`, and `LiveDisplay`.
- `src/trainer.py` — One-pass micro-chunked CE trainer (`ce_one_pass_step`, `run_training`, `load_run`).
- `tests/test_exp1_pipeline.py` — Fail-fast CPU unit test suite.
