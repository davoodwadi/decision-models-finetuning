# Experiment 2: combining a fixed decision model with a human pilot sample

Experiment 2 considers a researcher who conducts a new study and recruits a small human pilot sample of n respondents. The OLS part-worths estimated from the pilot are combined with the part-worths implied by a decision model whose weights remain fixed, so that the model receives no training on the target study. The combination is a positive-part Empirical Bayes weighted average, and the weight assigned to the pilot is estimated from the pilot sample alone. The experiment examines whether the choice-trained model provides a better prior than the off-the-shelf model, and by how much each prior reduces part-worth error relative to the pilot sample alone. The method is described in the Methodology section of the paper, and the notation used here follows that section.

## Implementation

The human part-worths, the OLS specifications, and the choice probabilities of the models are taken from Experiment 1, through `exp1/src/studies.py` and the stored test evaluations in `exp1/.cache/test_eval/`. The off-the-shelf priors are the models `kev-{0.8b,4b,9b}-off-the-shelf`, and the choice-trained priors are the `drones_electricity` runs in `exp1/runs/model-size-regime/`, evaluated at their selected checkpoints.

Each pilot sample is drawn without replacement. In studies with between-subject arms, an equal number of respondents is drawn from each arm, and in the remaining studies the pilot is a simple random sample. The sampling variance of the pilot part-worths is estimated with a delete-one-respondent jackknife within each arm, including a finite-population correction. The pilot weight is $\hat\lambda = \max(D^2 - \hat V_n, 0) / (\max(D^2 - \hat V_n, 0) + \hat V_n)$, where $D^2$ denotes the mean squared difference between the pilot and the model part-worths and $\hat V_n$ denotes the jackknife variance estimate. Estimation is carried out on zero-centered part-worths in the raw units of the outcome, so that it requires only the pilot sample and the fixed model. For evaluation, the part-worths are divided by the full-sample standard deviation of the outcome and compared with the full-sample human part-worths using the $\mathrm{MSE}_\beta$ criterion of the paper. Consequently, the error of each prior at n = 0 equals the value reported in Table 2. Each pilot size is evaluated over 200 draws with seed 42, and the same draws are used for all models, so that every comparison is paired.

## Organization

| Path | Contents |
|---|---|
| `src/pilot_eb.py` | Computation of the part-worths, the stratified jackknife, the Empirical Bayes combination, and the comparison tables and plots. |
| `notebooks/` | One notebook per test study. Each notebook specifies the study, the pilot sampling scheme, the pilot sizes, the number of draws, and the seed. |
| `results/<notebook name>/` | The files `pilot_eb_comparison.csv` and `design.json` written by each notebook. |
| `tests/` | CPU unit tests. |

| Notebook | Dataset | Pilot sampling |
|---|---|---|
| `01-consumer-rights-pilot-eb` | `kantorowicz2026` | Simple random sample |
| `02-ai-offshoring-pilot-eb` | `magistro2025` | Stratified by four country-by-arm cells |
| `03-vaccine-incentives-pilot-eb` | `kreps2021` | Simple random sample |
| `04-vaccine-attributes-pilot-eb` | `covid` | Simple random sample |
| `05-food-labels-pilot-eb` | `grummon2025` | Stratified by six label arms |
| `06-vending-choice-pilot-eb` | `grummon2023_labels` | Stratified by five labeling arms |

For each study, the smallest pilot size is the smallest n for which the OLS fit on the pilot and every jackknife fit are of full rank in all 200 draws. For the two studies with label arms, this size corresponds to two respondents per arm, which is the minimum required by the jackknife. In stratified studies, every pilot size is divisible by the number of strata.

## Execution

Each notebook runs on a CPU in approximately one minute and should be executed from `exp2/notebooks/`. The summary figure and the table in Web Appendix D are subsequently produced by `assets/exp2-pilot-eb-summary.ipynb`.
