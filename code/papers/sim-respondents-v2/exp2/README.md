# Experiment 2: Reducing human sample size through target-study choice training

Self-contained codebase for Experiment 2 of `sim-respondents-v2`, strictly separated from Experiment 1 (`code/papers/sim-respondents/`) and insulated from live edits to `code/data/`.

## Design summary

- **Target study:** `Vaccines 2021` (`exp2/data/kreps2021/kreps2021_US_long.parquet`, `v == "vax_bin"`, $N = 1{,}096$ US respondents, $7{,}672$ tasks, $K = 2$, $11$ OLS slopes $\to 16$ Option A normalized part-worths).
- **External validation study:** `Vaccines 2020` (`exp2/data/covid/covid_US_long.parquet`, `v == "vax_choice"`, $N = 1{,}971$ US respondents, $9{,}855$ tasks, $K = 3$, $11$ OLS slopes $\to 18$ Option A normalized part-worths).
- **Notebook-controlled experimental choices:** Task filtering, persona column selection (from `persona_spec.yaml`), `INCLUDE_COUNTRY`, `SEED`, `N_RECRUITED`, `N_GRID`, and nested respondent splits are defined explicitly inside each notebook—never buried in helper modules or JSON split files.

## Layout

- `data/` — Minimal frozen snapshot of the required `code/data/` files (`base.py`, `persona_spec.py`, `persona_spec.yaml`, `persona_loaders.py`, `kreps2021/`, and `covid/` with processed parquets only). Provides dataset loaders, KEV view/record builders, and fast fused `CudaGraphs` evaluation (`predict_probs_grouped`).
- `src/ols.py` — Experiment 2-specific OLS design matrices, Option A normalized part-worths, prediction DataFrame attachment, replacement/effective-$n$ evaluation, and Monte Carlo human-only baseline curves.
- `notebooks/01-data-validation.ipynb` — DataFrame-first data inspection, explicit nested splits, OLS/human-baseline checks, decoded KEV prompt previews, and `n = 0` off-the-shelf `KEV-0.8B` predictions via `predict_probs_grouped`.
- `tests/test_exp2_pipeline.py` — Fail-fast unit tests covering local snapshot isolation, canonical personas, OLS parity vs. `statsmodels` and `normalized_partworths.py`, replacement identities, and strict KEV encoding.
