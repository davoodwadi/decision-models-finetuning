# Migration notes from v1 to v2

## Replacing raw OLS MSE with Sawtooth Zero-Centered Diffs

In v1, primary treatment-effect evaluation relies on raw OLS slope MSE ($\mathrm{MSE}_\beta$) at unit temperature alongside empirical cross-entropy (CE). Because multinomial logit utilities are identified only up to a positive scale factor, raw $\mathrm{MSE}_\beta$ conflates structural preference recovery with logit sharpness on unseen response formats. On held-out test datasets with noisier multi-option or ordinal Likert formats, choice-trained `KEV-9B` learns accurate relative preferences yet produces sharper choice probabilities than human respondents. Raw $\mathrm{MSE}_\beta$ penalizes that uniform stretch heavily, creating a misleading paradox in which off-the-shelf `KEV-0.8B` appears to outperform choice-trained `KEV-9B` on `Food labels` (5.46 versus 14.82) and `AI & offshoring` (33.92 versus 63.49).

An earlier note ([decomposed-ols-mse.md](./decomposed-ols-mse.md)) explored splitting raw $\mathrm{MSE}_\beta$ orthogonally into Scale MSE and Shape MSE via a scalar projection $a^*$ onto the human slope benchmark $\mathbf{h}$. We do not adopt that decomposition as the primary v2 evaluation metric for two reasons. First, computing $a^*$ uses the target-study human slope benchmark to rescale model predictions, which conflicts with the paper's core positioning of unseen-study evaluation without target-study human data. Second, the decomposition introduces a bespoke metric that requires methodological defense, whereas marketing conjoint research already relies on a standard scale-free normalization.

In v2, we adopt Sawtooth Zero-Centered Diffs (ZCD) with average attribute range fixed at 100 as our primary slope standardization prior to computing MSE. Zero-Centered Diffs follow established marketing conjoint practice [Sawtooth Software\; grounded in Swait and Louviere 1993 on logit scale-factor non-identification], standardize human and synthetic part-worths independently with zero access to target-study human data, and require no newly invented metric. Unlike $L_1$-sum normalization, which changes whenever a study's authors select a different omitted reference category, Zero-Centered Diffs are strictly invariant to reference-level coding. Fixing the average attribute range at 100 also places binary choices, multi-option opt-out choices, and 1 to 5 ordinal Likert ratings on a common scale across datasets with different numbers of attributes, removing the outcome-scale mismatch noted in v1 for `AI & offshoring`.

## Specification across all datasets

Every dataset across v1 and v2 (`Electricity`, `Drones`, `EV adoption`, `Flights`, `Consumer rights`, `AI & offshoring`, `Food labels`, and `Vaccines`) estimates linear OLS treatment effects exclusively over discrete categorical attribute indicators relative to an omitted reference level. As a result, the exact same ZCD rule applies uniformly to every dataset without special cases. Single-factor designs such as `Food labels` correspond to the $A = 1$ attribute case with six levels, while multi-attribute conjoints such as `AI & offshoring` ($A = 4$ attributes, three levels each) and `Vaccines` ($A = 7$ attributes) follow the general multi-attribute formula directly.

Within each regression $g$ containing $A_g \ge 1$ discrete attributes, we restore the omitted reference level at $0$ for each attribute $a \in \{1, \dots, A_g\}$ to form its $L_a$-level part-worth vector $\boldsymbol{\beta}_a = (\beta_{a,1}, \dots, \beta_{a,L_a})$. We zero-center each attribute around its level mean, $u_{a,\ell}^{\mathrm{zc}} = \beta_{a,\ell} - \bar{\beta}_a$, compute each attribute range $r_a = \max_\ell u_{a,\ell}^{\mathrm{zc}} - \min_\ell u_{a,\ell}^{\mathrm{zc}}$, and rescale all attributes jointly by a single positive constant so that the average attribute range equals 100 (equivalently, $\sum_{a=1}^{A_g} r_a = 100 A_g$):

$$\tilde{u}_{a,\ell} = \frac{100 A_g}{\sum_{a'=1}^{A_g} r_{a'}} \, u_{a,\ell}^{\mathrm{zc}}.$$

This transformation is applied independently to the human OLS slopes $\hat{\boldsymbol{\beta}}^{(g)}$ and to the synthetic OLS slopes $\bar{\boldsymbol{\beta}}^{(g)}(\theta)$. We then evaluate mean squared error across all standardized part-worths in the dataset.

## Pairing with cross-entropy in main v2 tables

Main evaluation tables in v2 pair ZCD $\mathrm{MSE}_\beta$ with empirical cross-entropy (CE), which is already reported in v1. This pairing creates a clean division of labor using two textbook metrics and zero target-study human data. ZCD $\mathrm{MSE}_\beta$ isolates structural preference recovery (relative part-worths, attribute importance weights, and trade-offs) free of logit-scale distortion, while CE isolates choice-probability sharpness and conditional distribution accuracy through a strictly proper scoring rule. Raw unnormalized $\mathrm{MSE}_\beta$ can be retained in the Web Appendix for backward comparability with v1. Alongside the multi-format dataset split detailed in [dataset-allocation.md](./dataset-allocation.md), this evaluation protocol tests whether multi-format choice training improves both structural preference recovery (ZCD $\mathrm{MSE}_\beta$) and probability sharpness across formats (CE) out of the box.

## Empirical verification on v1 post-hoc notebooks

Independent ZCD normalization was tested against raw $\mathrm{MSE}_\beta$, projection Shape MSE, and $L_1$-sum normalization in [01-post-hoc-food-labels.ipynb](../../code/papers/sim-respondents/analysis/post-hoc/01-post-hoc-food-labels.ipynb) and [02-conjoint-ai-offshoring.ipynb](../../code/papers/sim-respondents/analysis/post-hoc/02-conjoint-ai-offshoring.ipynb), comparing off-the-shelf `KEV-0.8B` against choice-trained `KEV-9B` (`Drones + Electricity`). On both datasets, independent normalization resolves the raw-MSE paradox without using the human slope benchmark to rescale any model.

| Dataset | Metric | KEV-0.8B Off-the-shelf | KEV-9B Drones + Electricity | 0.8B / 9B ratio |
| --- | --- | ---: | ---: | ---: |
| Food labels ($A = 1$, 6 levels) | Raw $\mathrm{MSE}_\beta$ ($\times 10^3$, 5 slopes) | 5.46 | 14.82 | 0.37x |
| Food labels ($A = 1$, 6 levels) | Shape MSE ($\times 10^3$, projection) | 5.41 | 0.77 | 7.04x |
| Food labels ($A = 1$, 6 levels) | $L_1$-sum = 100 MSE (independent, 5 slopes) | 154.66 | 22.23 | 6.96x |
| Food labels ($A = 1$, 6 levels) | Sawtooth ZCD avg range = 100 MSE (6 levels) | 1178.02 | 157.06 | 7.50x |
| AI & offshoring ($A = 4$, 4 groups) | Raw $\mathrm{MSE}_\beta$ ($\times 10^3$, 32 slopes) | 33.92 | 63.49 | 0.53x |
| AI & offshoring ($A = 4$, 4 groups) | Shape MSE ($\times 10^3$, projection) | 33.57 | 10.17 | 3.30x |
| AI & offshoring ($A = 4$, 4 groups) | $L_1$-sum = 100 MSE (independent, 32 slopes) | 298.77 | 53.68 | 5.57x |
| AI & offshoring ($A = 4$, 4 groups) | Sawtooth ZCD avg range = 100 MSE (48 levels) | 1682.44 | 440.93 | 3.82x |

On `Food labels` ($A = 1$), average attribute range equals total range, so Sawtooth ZCD produces a 7.50x advantage for choice-trained `KEV-9B`. On `AI & offshoring` ($A = 4$), Sawtooth ZCD with average attribute range equal to 100 yields a 3.82x advantage for `KEV-9B` (the same 3.82x ratio holds under sum-of-ranges equal to 100, with MSE values of 105.15 versus 27.56), exceeding even the 3.30x ratio from projection Shape MSE because off-the-shelf `KEV-0.8B` cannot shrink its misordered price and data-science slopes toward zero.

## Removing the empirical comparison with generative LLMs

In v2, we fully remove the empirical comparison with off-the-shelf generative LLMs on the 200-respondent `Vaccines` conjoint subsample. The motivation regarding biases in off-the-shelf generative LLMs and the limits of prompting or higher reasoning effort should rest on the published literature rather than a separate subsample experiment.

This removal spans the abstract, introduction, experimental setup, results, conclusion, and Web Appendix of v1. Specifically, we drop `@fig-intro-off-the-shelf` along with its subsample discussion in the introduction, remove the sentences in the abstract and conclusion summarizing proprietary-model and reasoning-effort findings from that subsample, remove the cross-reference to generative LLM scaling in the results section, and delete the Web Appendix baseline protocol and `@apptbl-llm-baseline` covering Gemini and Qwen3.5 generation on the 200-respondent `Vaccines` subsample.

## Removing all mentions of temperature

In v2, we remove all mentions of temperature throughout the manuscript and Web Appendix. The softmax definition in the methodology (`@eq-model-pmf`) should simply state that applying a softmax transformation produces the conditional choice probabilities without mentioning unit temperature, and the experimental setup should describe loading the `KEV-0.8B`, `KEV-4B`, and `KEV-9B` checkpoints in `bfloat16` precision without referencing unit temperature.

Dropping the Web Appendix LLM subsample section also removes the Qwen sampling temperature notes and the shipped model-card temperatures (2.35, 2.41, and 2.19) that created an inconsistency between the introduction baseline and the main evaluation tables in v1. With Sawtooth Zero-Centered Diffs handling logit-scale invariance in slope evaluation and CE measuring raw choice-probability accuracy directly, v2 needs no temperature parameter or post-hoc temperature tuning in prose, equations, or tables.

