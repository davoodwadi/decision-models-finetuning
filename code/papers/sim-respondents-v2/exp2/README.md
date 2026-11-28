# Experiment 2: Reducing human sample size through target-study choice training

Self-contained codebase for Experiment 2 of `sim-respondents-v2`, strictly separated from Experiment 1 (`code/papers/sim-respondents/`) and insulated from live edits to `code/data/`.

## Design summary

- **Target study:** `Vaccines 2021` (`exp2/data/kreps2021/kreps2021_US_long.parquet`, `v == "vax_bin"`, $N = 1{,}096$ US respondents, $7{,}672$ tasks, $K = 2$, $11$ OLS slopes $\to 16$ Option A normalized part-worths).
- **External validation study:** `Vaccines 2020` (`exp2/data/covid/covid_US_long.parquet`, `v == "vax_choice"`, $N = 1{,}971$ US respondents, $9{,}855$ tasks, $K = 3$, $11$ OLS slopes $\to 18$ Option A normalized part-worths).
- **Notebook-controlled experimental choices:** Task filtering, persona column selection (from `persona_spec.yaml`), `INCLUDE_COUNTRY`, `SEED`, `N_RECRUITED`, `N_GRID`, and nested respondent splits are defined explicitly inside each notebook—never buried in helper modules or JSON split files.

## Layout

- `data/` — Minimal frozen snapshot of the required `code/data/` files (`base.py`, `persona_spec.py`, `persona_spec.yaml`, `persona_loaders.py`, `kreps2021/`, and `covid/` with processed parquets only). Provides dataset loaders, KEV view/record builders, and fast fused `CudaGraphs` evaluation (`predict_probs_grouped`).
- `src/ols.py` — OLS design matrices, Option A normalized part-worths, raw unnormalized slope tables, prediction DataFrame attachment, and strictly paired split metrics (`evaluate_split_metrics`).
- `src/training.py` — Pure PyTorch binary choice training, synchronized step-interleaved $K$-fold CV (`train_synchronized_kfold`), and epoch-adjusted full-sample refits (`train_full_sample_refit`), with zero disk I/O and zero hardcoded defaults.
- `src/cache.py` — Fail-fast atomic disk caching and per-component reuse (`load_reusable_kfold_part_a`, `load_reusable_refit_part_b`, `list_saved_sync_kfold_runs`) under `exp2/.cache/eval/` and `exp2/runs/sync_kfold/`.
- `src/diagnostics.py` — Strictly paired inspection tables and plots (normalized part-worths, raw OLS slopes, probability calibration histograms, and learning curves).
- `notebooks/01-data-validation.ipynb` — DataFrame-first data inspection, nested splits, OLS checks, decoded KEV prompts, and `n = 0` off-the-shelf `KEV-0.8B` baseline.
- `notebooks/02-sweep-sync-kfold-08b.ipynb` — Clean multi-$n$ synchronized $K$-fold sweep notebook using `src/` modules with per-component reuse and strictly paired comparisons.
- `notebooks/03-inspect-fitted-models.ipynb` — CPU-only deep-dive inspection notebook for auditing any saved `n` run (OOF curves, raw vs. normalized slopes, calibration histograms, and paired summary curves).
- `tests/test_exp2_pipeline.py` — Fail-fast CPU unit tests including bit-for-bit interleaved vs. independent $K$-fold parity, paired metrics, OLS parity vs. `statsmodels` and `normalized_partworths.py`, and per-component cache invalidation.
