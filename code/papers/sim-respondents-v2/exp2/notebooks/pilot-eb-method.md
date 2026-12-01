# Experiment 2 method: Empirical Bayes combination of fixed synthetic part-worths with a human pilot

Shared by notebooks `01`–`06` (one per held-out test dataset of the paper). Dataset-specific notes are in each notebook's same-name `.md`.

## Question

A researcher runs a new study and recruits only a small human pilot sample S_n of n respondents. The pilot's part-worths are combined with the synthetic part-worths of a decision model whose weights θ stay fixed, with no target-study training. This is a post-inference adjustment of fixed model outputs using target-study human data. The question is whether choice training (Exp1) makes the decision model a better prior than the off-the-shelf model, and how much either one lowers part-worth error relative to the human pilot alone.

## Inputs (v2 Experiment 1, read-only)

- **Human regression rows and OLS coding:** `exp1/src/studies.py` (`get_study(<dataset>)`), the same rows Exp1 uses. In those rows, the column `group` is regression g and `y` is the human outcome o^(g).
- **Synthetic slopes:** v2 Exp1 cached test evaluations (`exp1/src/test_eval_cache.py`). θ is fixed and no persona columns are used.
  - Off-the-shelf: `kev-{0.8b,4b,9b}-off-the-shelf`.
  - Choice-trained: `exp1/runs/model-size-regime/kev-{0.8b,4b,9b}-drones-electricity`, at the checkpoint selected by the equal-weight validation nCE.

## Part-worth scale (estimation vs. evaluation)

- **Estimation (raw zero-centered, zero leakage):** For each regression g and attribute a, restore the reference level u_{a,1}^(g) = 0 and subtract the attribute mean ū_a^(g) without dividing by σ_{y,g}. Because σ_{y,g} is computed from all N human outcomes (which a researcher holding only pilot S_n never sees), every quantity used by the estimator (pilot part-worths, synthetic part-worths, V̂_n, D², λ̂, and the EB part-worths) is computed strictly in raw zero-centered units from S_n and the fixed model alone.
- **Evaluation (paper's `@eq-eval-mse`):** Once the estimator is formed, post-hoc evaluation scores all three arms (human-only, off-the-shelf + pilot (EB), choice-trained + pilot (EB)) against the full-sample human benchmark using the exact same y-standardized `@eq-eval-mse` used in Experiment 1 (dividing each regression's zero-centered part-worths by the full-sample human outcome standard deviation σ_{y,g} = SD(o^(g)) with `ddof=0`). Because σ_{y,g} enters only at evaluation time alongside the full-sample human benchmark, there is zero leakage into λ̂ or the EB estimate.

Consequence: MSE_β is in common outcome standard-deviation units across all six datasets, and at n = 0 each synthetic prior's MSE_β equals Experiment 1's primary metric (`@eq-eval-mse`, `zc_cohen_d_mse` in Table 2). On the five test datasets where σ_{y,g} is constant across regressions within the dataset, raw-unit shrinkage is exact for `@eq-eval-mse`.

## Steps (per pilot draw)

1. **Human benchmark:** OLS on all N humans, zero-centered.
2. **Synthetic part-worths:** OLS on the model's expected outcomes ō^(g)(θ) for all N respondents, zero-centered. The cached human slopes must reproduce the human benchmark; otherwise the notebook stops.
3. **Pilot part-worths:** draw S_n without replacement, fit OLS on S_n, zero-center.
   - In between-subject designs, the pilot takes n/H respondents from each of the H strata.
   - Otherwise it is a simple random sample.
4. **V̂_n:** delete-1 respondent jackknife (stratified JKn) within each stratum, with finite-population correction (1 − n_h/N_h) and factor (n_h − 1)/n_h. When a respondent is dropped from stratum h, the remaining n_h − 1 respondents in that stratum are upweighted by n_h/(n_h − 1) so stratum weights stay fixed in regressions that pool covariates across strata. It estimates the pilot's MSE_β.
5. **Pilot weight:**
   - D² = (1/P)‖pilot − synthetic‖².
   - λ̂ = max(D² − V̂_n, 0) / (max(D² − V̂_n, 0) + V̂_n).
   - EB part-worths = (1 − λ̂)·synthetic + λ̂·pilot.
   - λ̂ is used instead of α because α̂^(g) is the OLS intercept in the Methods.
6. **Score:** y-standardized `@eq-eval-mse` against the full-sample human benchmark (dividing each regression's part-worths by full-sample σ_{y,g} only at scoring time) for three arms: human-only, off-the-shelf + pilot (EB), choice-trained + pilot (EB).

There are 200 draws per n with seed 42. The draws are shared across all models and arms, so every comparison is paired.

## Outputs (per notebook)

- **Per model size, a table:**
  - mean MSE_β per arm;
  - % reduction vs. human-only;
  - % reduction of choice-trained vs. off-the-shelf;
  - draw-level win rate of choice-trained over off-the-shelf;
  - mean λ̂ per synthetic prior;
  - each prior's MSE_β alone (n = 0).
- **Per model size, two plots:**
  - MSE_β vs. n, with each prior's n = 0 value as a dotted line;
  - % reduction vs. human-only.
- **Saved files:** `exp2/results/<notebook name>/pilot_eb_comparison.csv` and `design.json` (e.g. `results/02-ai-offshoring/`; `design.json` records the dataset code, design values, metric, and the Exp1 targets used).
