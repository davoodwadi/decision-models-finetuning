# 04-monitor-release-runs

This monitor runs on the CPU and checks the three release runs in `runs/release-model/`:

- `kev-0.8b-8train-2val`
- `kev-4b-8train-2val`
- `kev-9b-8train-2val`

Each release run trains on all 8 train and test studies and validates on `kriner2026` and `forsythe2023`. The monitor works on both finished and in-progress runs, so the 4B and 9B runs show the steps completed so far. It reads only the run artifacts: `run.json`, `steps.csv` and `val_history.csv`.

Sections:

1. **Setup.** Declares the run folders and an optional pull from Fir. The pull needs `ssh -fN fir` open first; set `PULL_CLUSTERS = ()` to read only local runs.
2. **Status.** One table covering the three release runs and the three paper Drones + Electricity runs (`runs/model-size-regime/kev-*-drones-electricity`). The `test_best` column is dropped because release runs have no held-out test set.
3. **Release dashboards.** One 2x3 training and validation dashboard per release run, with shared y-axes and off-the-shelf reference lines.
4. **Paper part-worth error.** Adds the paper's y-standardized part-worth MSE (`zc_cohen_d_mse`) to every validation step of every run. It is computed from `betas/step_*.csv` with `compute_centered_ols_metrics` and the human outcome SDs in `.cache/test_eval/study_sigmas.json`, the same calculation as the paper's training-curve figure (`load_validation_curve_history`). The table and dashboards above still show the older metrics stored in `val_history.csv`.
5. **Release vs Drones + Electricity within each model size.** One column per size. Each panel overlays the release run and the paper Drones + Electricity run on composite `val/ce_over_null` and on the `kriner2026` and `forsythe2023` y-standardized part-worth MSE. Each row shares one y-axis.
6. **Release runs across model sizes.** The same three metrics, with 0.8B, 4B and 9B overlaid in one panel per metric.
7. **Diagnostic on validation and training studies.** Reads cached evaluations of each run's best checkpoint on the two validation studies (from its saved validation results) and on the full data of the 8 release training studies (from `05-eval-train-studies-best-checkpoints.ipynb`). Two tables (chance-normalized cross-entropy, nCE, and standardized part-worth MSE, paper dataset names as columns; `Mean` is left blank until a run has all 10 studies) and one figure styled like the paper's `fig-results-overall`: studies as rows, one column per size, one row of panels per metric (MSE_beta on a log axis, nCE with the chance line at 1). Rows are bracketed into three groups separated by dashed lines: Validation (Flights, EV adoption) on a tinted band, unseen by both regimes; Training by both regimes (Electricity, Drones); and Training by the release runs only (the paper's 6 test studies). Both dots sit on the study's row line, joined by a horizontal gray connector, as in the paper's figure. Pairs not yet evaluated are left out.

The comparison plots have no off-the-shelf reference lines, so the y-axes stay zoomed in on the trained runs.

The x-axis defaults to epoch progress (step divided by steps per epoch). Release runs have about 3x more steps per epoch than Drones + Electricity runs (4255 vs 1375), so a given epoch progress means more steps for a release run. Set `X_AXIS = "step"` to compare by step count instead.
