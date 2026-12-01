# Experiment 2: Combining fixed synthetic part-worths with a human pilot (Empirical Bayes)

A researcher recruits a small human pilot sample S_n of n respondents for a new study. The pilot's OLS part-worths are combined with the synthetic part-worths of a decision model whose weights θ stay fixed (no target-study training). The pilot weight λ̂ is a positive-part Empirical Bayes weight, estimated only from the pilot (via a delete-1 respondent jackknife). Experiment 2 asks whether a choice-trained model is a better prior than the off-the-shelf model, and how much each lowers part-worth error relative to the human pilot alone.

Estimation operates strictly on raw zero-centered part-worths (without dividing by full-sample σ_{y,g}), so every quantity the researcher needs (pilot part-worths, V̂_n, D², λ̂, and the EB combination) is computed from S_n and the fixed model alone. Post-hoc evaluation scores every arm against the full-sample human benchmark using the paper's y-standardized `@eq-eval-mse` (Exp1's `zc_cohen_d_mse`), so n = 0 matches Experiment 1's Table 2 identically and MSE_β is comparable across datasets. Notation follows the paper's Methodology section; Exp2-only symbols (S_n, V̂_n, D², λ̂) are defined in `src/pilot_eb.py`.

## Inputs (all from v2 Experiment 1, read-only)

- **Human data and OLS coding:** `exp1/src/studies.py` (`get_study(<dataset>)`).
- **Synthetic slopes:** cached Exp1 test evaluations, read through `exp1/src/test_eval_cache.py`.
  - Off-the-shelf: `kev-{size}-off-the-shelf`.
  - Choice-trained: `exp1/runs/model-size-regime/kev-{size}-drones-electricity`.

## Layout

- `notebooks/` — one notebook per held-out test dataset of the paper, all built from the same template. Each declares its design (dataset, stratification, n grid, draws, seed, Exp1 runs). The shared method is in `pilot-eb-method.md`; each notebook's same-name `.md` has its dataset notes.

  | Notebook | Dataset | Pilot sampling |
  |---|---|---|
  | `01-consumer-rights-pilot-eb` | `kantorowicz2026` | simple random |
  | `02-ai-offshoring-pilot-eb` | `magistro2025` | stratified by 4 country × arm cells |
  | `03-vaccine-incentives-pilot-eb` | `kreps2021` | simple random |
  | `04-vaccine-attributes-pilot-eb` | `covid` | simple random |
  | `05-food-labels-pilot-eb` | `grummon2025` | stratified by 6 label arms |
  | `06-vending-choice-pilot-eb` | `grummon2023_labels` | stratified by 5 labeling arms |
- `src/pilot_eb.py` — computation only: zero-centered part-worths, per-respondent sufficient-statistic OLS, stratified jackknife, EB combination, comparison table and plot. It does not import exp1; the notebook passes the data in.
- `results/<notebook name>/` (e.g. `results/02-ai-offshoring/`) — `pilot_eb_comparison.csv` and `design.json` written by each notebook; `design.json` records the dataset code.
- `archive/` — superseded work, kept for reference:
  - `training-pipeline/` — the earlier target-study training design (K-fold inside S_n, refit, replacement estimator), with its `src/`, `data/`, `tests/`, `old-notebooks/` and `.cache/`.
  - `step0-poc/` — proof-of-concept notebooks comparing target-study weight updates with fixed-prior EB.
  - `eb-v1-checkpoints/` — the first EB notebooks (03–07) and `EXPERIMENT2_PILOT_EB_GUIDE.md`. They used the v1 paper's Exp1 checkpoints and range-normalized part-worths, so their numbers are not comparable with the current ones.

## Running

Everything runs on CPU in about a minute per dataset. Run from `exp2/notebooks/` with the repository's Python environment.
