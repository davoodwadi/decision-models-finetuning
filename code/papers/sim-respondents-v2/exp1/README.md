# Experiment 1: Cross-domain choice training on historical microdata

Self-contained codebase for Experiment 1 of `sim-respondents-v2`, isolated from both v1 (`code/papers/sim-respondents/`) and live edits to `code/data/`.

## Design summary

- **Training regimes** (pure respondent-level cross-entropy, one-pass exact micro-chunked gradient accumulation):
  - `electricity` — Wu et al. (2025) electricity plans (`wu2025`, 18,591 tasks).
  - `drones` — Berke et al. (2023) drone delivery split into 4 pure-vendor pieces (`berke2023/delivery_choice_v0`–`v3`, 36,297 tasks).
  - `drones_electricity` — pooled `wu2025` + `berke2023` (54,888 tasks).
- **Validation during training:** Goldfarb, Kriner et al. (2026) airline flights (`kriner2026`, 5,000 tasks). All four held-out test studies (`grummon2025`, `kantorowicz2026`, `magistro2025`, `covid`) remain strictly out-of-sample.
- **Three primary metrics per study** (computed jointly from one pass of predicted probabilities):
  1. `ce` — respondent-level cross-entropy in nats ($-\frac{1}{T}\sum_t \log p_{t, y_t}$).
  2. `beta_mse` — MSE between synthetic and human raw dummy-coded OLS slopes.
  3. `norm_beta_mse` — Option A normalized part-worth MSE ($\mathrm{MSE}_\beta$: restore omitted reference levels at 0, zero-center within each attribute, scale jointly per regression to unit average attribute range, MSE across all levels).
- **Checkpoint selection:** Configurable across any of the three metrics (`<val>/ce`, `<val>/beta_mse`, `<val>/norm_beta_mse`), defaulting to `kriner2026/ce`.
- **Persona columns:** Canonical snake_case attributes from the frozen `exp1/data/persona_spec.yaml`. Defaults to `"all"` (every standardized persona column present in each study, excluding `country`), and configurable per run (`"all"`, `"core"`, `"none"`, explicit list, or per-study dict) plus `include_country`.

## Layout

- `data/` — Frozen minimal snapshot of `code/data/` (`base.py`, `persona_spec.py`, `persona_spec.yaml`, `persona_loaders.py`, and the 7 processed `*_long.parquet` files + loaders/stimuli).
- `src/ols.py` — Exact population OLS operators (`raw_beta_operator`, `build_population_eval`), Option A normalized part-worth computation (`normalized_partworths_df`), and unified 3-metric evaluator (`evaluate_predictions`).
- `src/studies.py` — Registry of all 7 Experiment 1 studies (`WU2025`, `BERKE2023`, `KRINER2026`, `GRUMMON2025`, `COVID`, `KANTOROWICZ2026`, `MAGISTRO2025`) with `resolve_persona_cols`.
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
