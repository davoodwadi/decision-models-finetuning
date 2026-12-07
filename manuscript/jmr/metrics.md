# Evaluation metrics for the Journal of Marketing Research paper

## Scope and question eligibility

The primary evaluation framework covers all binary and ordered categorical (Likert) survey items across held-out consumer benchmarks. Each item $q$ has $K$ ordered response options mapped to an equally spaced score vector $\mathbf{v} = [0, 1/(K-1), \dots, 1]^\top \in \mathbb{R}^K$. Because every subgroup shift is divided by the human sample standard deviation $\sigma_q$, any positive affine rescaling of $\mathbf{v}$ (e.g., raw integer scores from 1 to 5 on a five-point Likert scale) yields identical values for every reported metric. Every respondent $i \in \{1, \dots, N\}$ is scored under their full demographic profile with no respondent exclusions and no dropped demographic levels.

## Primary metric for between-segment heterogeneity

For a given question $q$, human respondent $i$ selects a single option represented by the one-hot vector $\mathbf{e}_i \in \{0, 1\}^K$, giving scalar score $y_i = \mathbf{v}^\top \mathbf{e}_i$. The model outputs an analytical $K$-option probability vector $\hat{\mathbf{p}}_i \in [0, 1]^K$ summing to one, giving expected scalar score $\hat{\mu}_i = \mathbf{v}^\top \hat{\mathbf{p}}_i$. For a target demographic attribute $d$ whose realized levels partition the respondents into groups $g \in \{1, \dots, G\}$ with sample sizes $n_g$ and population shares $w_g = n_g / N$, averaging the option vectors inside each group produces the empirical human group distribution $\bar{\mathbf{p}}_g$ and the model group distribution $\hat{\mathbf{p}}_g$. By linearity of the inner product, taking the dot product of each group distribution with $\mathbf{v}$ equals averaging the individual respondent scores directly:

$$
\mu_g = \mathbf{v}^\top \bar{\mathbf{p}}_g = \frac{1}{n_g} \sum_{i \in g} y_i, \qquad \hat{\mu}_g = \mathbf{v}^\top \hat{\mathbf{p}}_g = \frac{1}{n_g} \sum_{i \in g} \hat{\mu}_i.
$$

Let $\bar{\mu} = \frac{1}{N} \sum_{i=1}^N y_i$ and $\bar{\hat{\mu}} = \frac{1}{N} \sum_{i=1}^N \hat{\mu}_i$ denote the human and model grand means across all $N$ respondents, and let $\sigma = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \bar{\mu})^2}$ denote the overall human standard deviation on question $q$. Subtracting each side's own grand mean removes aggregate level bias, and dividing both shifts by the human standard deviation $\sigma$ puts binary and multi-point Likert items on a common, scale-free unit:

$$
\delta_g = \frac{\mu_g - \bar{\mu}}{\sigma}, \qquad \hat{\delta}_g = \frac{\hat{\mu}_g - \bar{\hat{\mu}}}{\sigma}.
$$

Both centered shift vectors satisfy $\sum_g w_g \delta_g = 0$ and $\sum_g w_g \hat{\delta}_g = 0$. On a single question $q$, the weighted sum of squared human shifts $\sum_g w_g \delta_g^2$ equals the ANOVA effect size $\eta^2_{q,d}$ (the fraction of human response variance explained by demographic attribute $d$). Pooling numerator error and denominator signal across all $Q$ eligible questions for attribute $d$ yields the primary heterogeneity objective:

$$
R^2_{\text{het}}(d) = 1 - \frac{\sum_{q=1}^Q \sum_g w_{q,g} (\hat{\delta}_{q,g} - \delta_{q,g})^2}{\sum_{q=1}^Q \sum_g w_{q,g} \delta_{q,g}^2}.
$$

A flat baseline that ignores demographics predicts $\hat{\delta}_{q,g} = 0$ for every group and scores exactly $R^2_{\text{het}}(d) = 0$. Negative values indicate that the model's demographic predictions are worse than predicting zero heterogeneity (due to reversed signs or severe stereotyping), while a value of 1 indicates exact recovery of human shifts. Because human survey estimates contain finite-sample noise, every model is benchmarked against the empirical human split-half benchmark defined below.

Two pooled diagnostics accompany $R^2_{\text{het}}(d)$ to separate directional accuracy from magnitude distortion. The weighted calibration slope $s(d)$ regresses model shifts on human shifts through the origin, and the weighted correlation $\rho(d)$ measures linear rank and directional alignment:

$$
s(d) = \frac{\sum_{q=1}^Q \sum_g w_{q,g} \hat{\delta}_{q,g} \delta_{q,g}}{\sum_{q=1}^Q \sum_g w_{q,g} \delta_{q,g}^2}, \qquad \rho(d) = \frac{\sum_{q=1}^Q \sum_g w_{q,g} \hat{\delta}_{q,g} \delta_{q,g}}{\sqrt{\left(\sum_{q=1}^Q \sum_g w_{q,g} \hat{\delta}_{q,g}^2\right)\left(\sum_{q=1}^Q \sum_g w_{q,g} \delta_{q,g}^2\right)}}.
$$

A calibration slope $s < 1$ diagnoses variance flattening (compressing genuine demographic gaps toward the population mean), whereas $s > 1$ diagnoses demographic stereotyping (exaggerating gaps beyond human magnitudes). Together, $s$ and $\rho$ decompose exactly why $R^2_{\text{het}}$ falls below the human split-half benchmark.

## Cross-attribute summary and human split-half benchmark

Each metric above is first computed separately for each demographic attribute $d \in \{1, \dots, D\}$ by pooling across all $Q$ eligible questions. To summarize performance across all $D$ demographic attributes in a single overall column, we use the unweighted attribute average (attr-avg):

$$
R^2_{\text{het, avg}} = \frac{1}{D} \sum_{d=1}^D R^2_{\text{het}}(d), \qquad s_{\text{avg}} = \frac{1}{D} \sum_{d=1}^D s(d), \qquad \rho_{\text{avg}} = \frac{1}{D} \sum_{d=1}^D \rho(d).
$$

Using the attribute average gives every demographic axis equal weight, ensuring that a single high-signal attribute (such as religion or political party) cannot mask poor recovery on core consumer marketing axes (such as age, income, education, or gender). Every overall attr-avg summary is always accompanied by the per-attribute breakdown $R^2_{\text{het}}(d)$.

Because human survey estimates come from finite respondent samples, each group mean carries sampling noise, so even an independent human re-survey of the same population would not score 1.00. To provide a concrete human-vs.-human reference using the identical metric, we compute the empirical human split-half benchmark for each attribute $d$. On each question $q$, we randomly partition human respondents into two equal halves $A$ and $B$, compute centered shifts $\delta^A_{q,g}$ and $\delta^B_{q,g}$ on each half (scaled by the question's human standard deviation $\sigma_q$), and evaluate Half $B$ against Half $A$ using the exact same formula:

$$
R^2_{\text{het, split-half}}(d) = 1 - \frac{\sum_{q=1}^Q \sum_g w_{q,g} \left(\delta^B_{q,g} - \delta^A_{q,g}\right)^2}{\sum_{q=1}^Q \sum_g w_{q,g} \left(\delta^A_{q,g}\right)^2}.
$$

We average $R^2_{\text{het, split-half}}(d)$ across 20 random splits and report both the per-attribute values and their unweighted attribute average. Because each half uses half the full sample size, the split-half benchmark serves as a conservative human-vs.-human reference rather than an absolute mathematical upper bound against the full sample.

## Link to small-area Empirical-Bayes subgroup estimation

The primary metric $R^2_{\text{het}}$ connects directly to the paper's applied econometric payoff in small-area Empirical-Bayes subgroup estimation. In finite human samples with small cell sizes $n_g$, standard Empirical Bayes shrinks noisy sample cell means $\bar{y}_{q,g}$ toward the sample grand mean $\bar{y}_q$. Using the trained decision model's centered demographic shift $\hat{\delta}_{q,g}$ instead yields the centered Empirical-Bayes subgroup estimator:

$$
\hat{\mu}^{\text{EB}}_{q,g} = \bar{y}_q + \lambda_g (\bar{y}_{q,g} - \bar{y}_q) + (1 - \lambda_g) \sigma_q \hat{\delta}_{q,g},
$$

where $\lambda_g \in [0, 1]$ is the Empirical-Bayes shrinkage weight determined by the cell's sampling variance relative to prior shift accuracy. Centering decouples aggregate survey level bias from subgroup heterogeneity recovery, so shrinking toward the model prior reduces subgroup mean squared error relative to grand-mean Empirical Bayes if and only if $R^2_{\text{het}} > 0$.

## Guardrail metric for within-segment dispersion

Because $\delta_g$ projects each $K$-option probability vector onto its expected scalar score $\mathbf{v}^\top \hat{\mathbf{p}}_g$, $R^2_{\text{het}}$ alone cannot detect whether a model achieves accurate group means while collapsing within-group probability mass onto a single modal option (consensus collapse) rather than preserving realistic dispersion across options. To prevent this blind spot without introducing a second competing objective, the main report includes one guardrail column measuring within-segment dispersion directly on the full $K$-option group distributions $\bar{\mathbf{p}}_g$ and $\hat{\mathbf{p}}_g$.

For any group distribution $\mathbf{p}_g \in [0, 1]^K$ with expected score $\mu_g = \mathbf{v}^\top \mathbf{p}_g$, the within-group standard deviation is $\text{SD}(\mathbf{p}_g) = \sqrt{\sum_{k=1}^K p_{g,k} (v_k - \mu_g)^2}$. Pooling within-group variances across demographic groups by population share $w_g$ gives the human and model within-segment standard deviations and their ratio:

$$
\text{SD}_{\text{human, within}} = \sqrt{\sum_g w_g \, \text{SD}(\bar{\mathbf{p}}_g)^2}, \qquad \text{SD}_{\text{model, within}} = \sqrt{\sum_g w_g \, \text{SD}(\hat{\mathbf{p}}_g)^2}, \qquad r_{\text{SD}} = \frac{\text{SD}_{\text{model, within}}}{\text{SD}_{\text{human, within}}}.
$$

Across $Q$ questions, $r_{\text{SD}}$ is averaged (or pooled by root mean squared within-group SD). A ratio of 1.00 reflects exact within-segment spread, values below 1.00 indicate consensus collapse (with 0.00 corresponding to deterministic point-mass predictions), and values above 1.00 indicate over-dispersion toward uniform noise. Full $K$-option distributional distances such as subgroup Jensen-Shannon divergence (JSD) and one-dimensional Earth Mover's Distance (EMD) are reserved for Web Appendix robustness tables. As a planned future refinement for the guardrail column, we may replace the within-group standard deviation ratio with an ordinal consensus metric (e.g., Tastle and Wierman consensus) so that dispersion evaluation preserves the strictly ordinal nature of Likert scales without assuming equal metric spacing between response categories.

## Summary of report table columns

The main results table reports four numbers per model, summarized across demographic attributes by the unweighted attribute average (attr-avg) alongside the per-attribute breakdown, keeping model selection and narrative anchored on $R^2_{\text{het}}$ while diagnosing mechanism and guarding against consensus collapse.

| Metric | Role | Ideal target | Interpretation |
| --- | --- | --- | --- |
| $R^2_{\text{het}}$ (attr-avg and per attribute) | Primary objective | 1.00 (human split-half benchmark) | Overall recovery of demographic shifts; positive values beat grand-mean Empirical Bayes |
| Calibration slope $s$ | Diagnostic | 1.00 | Magnitude accuracy; $s < 1$ signals flattening and $s > 1$ signals stereotyping |
| Weighted correlation $\rho$ | Diagnostic | 1.00 | Directional and rank alignment across demographic levels |
| Dispersion ratio $r_{\text{SD}}$ | Guardrail | 1.00 | Within-segment spread on full $K$-option vectors; $< 1$ signals consensus collapse (candidate for later ordinal consensus metric) |

## Worked five-point Likert numeric example

Consider a single five-point Likert item ("I am comfortable with my monthly finances", with options 1 = Strongly disagree through 5 = Strongly agree) answered by $N = 5$ respondents partitioned by income into Low ($n_{\text{Low}} = 2$, $w_{\text{Low}} = 0.40$) and High ($n_{\text{High}} = 3$, $w_{\text{High}} = 0.60$). The option score vector is $\mathbf{v} = [0.00, 0.25, 0.50, 0.75, 1.00]^\top$. Each respondent's human one-hot vector $\mathbf{e}_i$, scalar score $y_i$, model five-option probability vector $\hat{\mathbf{p}}_i$, and expected score $\hat{\mu}_i = \mathbf{v}^\top \hat{\mathbf{p}}_i$ are listed below.

| Respondent $i$ | Income group $g$ | Human one-hot $\mathbf{e}_i$ | Human $y_i$ | Model probability vector $\hat{\mathbf{p}}_i$ | Model $\hat{\mu}_i$ |
| --- | --- | --- | --- | --- | --- |
| 1 | Low | [1, 0, 0, 0, 0] | 0.00 | [0.20, 0.20, 0.40, 0.20, 0.00] | 0.40 |
| 2 | Low | [0, 0, 1, 0, 0] | 0.50 | [0.10, 0.20, 0.40, 0.20, 0.10] | 0.50 |
| 3 | High | [0, 1, 0, 0, 0] | 0.25 | [0.00, 0.20, 0.20, 0.40, 0.20] | 0.65 |
| 4 | High | [0, 0, 0, 0, 1] | 1.00 | [0.00, 0.10, 0.20, 0.50, 0.20] | 0.70 |
| 5 | High | [0, 0, 0, 0, 1] | 1.00 | [0.00, 0.10, 0.10, 0.50, 0.30] | 0.75 |

Averaging the five-option vectors within each income group and across all five respondents produces the group distributions and scalar means:

$$
\begin{aligned}
\bar{\mathbf{p}}_{\text{Low}} &= [0.50, 0.00, 0.50, 0.00, 0.00], \quad \mu_{\text{Low}} = 0.25, \\
\bar{\mathbf{p}}_{\text{High}} &= [0.00, 0.333, 0.00, 0.00, 0.667], \quad \mu_{\text{High}} = 0.75, \\
\bar{\mathbf{p}} &= [0.20, 0.20, 0.20, 0.00, 0.40], \quad \bar{\mu} = 0.55, \quad \sigma = 0.40,
\end{aligned}
$$

and for the model:

$$
\begin{aligned}
\hat{\mathbf{p}}_{\text{Low}} &= [0.15, 0.20, 0.40, 0.20, 0.05], \quad \hat{\mu}_{\text{Low}} = 0.45, \\
\hat{\mathbf{p}}_{\text{High}} &= [0.00, 0.133, 0.167, 0.467, 0.233], \quad \hat{\mu}_{\text{High}} = 0.70, \\
\hat{\mathbf{p}} &= [0.06, 0.16, 0.26, 0.36, 0.16], \quad \bar{\hat{\mu}} = 0.60.
\end{aligned}
$$

Subtracting each side's grand mean removes the $+0.05$ upward aggregate bias of the model, and dividing by $\sigma = 0.40$ produces exact centered shifts:

$$
\begin{aligned}
\delta_{\text{Low}} &= \frac{0.25 - 0.55}{0.40} = -0.750, \qquad \delta_{\text{High}} = \frac{0.75 - 0.55}{0.40} = +0.500, \\
\hat{\delta}_{\text{Low}} &= \frac{0.45 - 0.60}{0.40} = -0.375, \qquad \hat{\delta}_{\text{High}} = \frac{0.70 - 0.60}{0.40} = +0.250.
\end{aligned}
$$

Weighting by $w_{\text{Low}} = 0.40$ and $w_{\text{High}} = 0.60$ yields denominator signal $\text{Den} = 0.40(-0.750)^2 + 0.60(0.500)^2 = 0.375$ and numerator error $\text{Num} = 0.40(-0.375 + 0.750)^2 + 0.60(0.250 - 0.500)^2 = 0.09375$. The resulting between-segment metrics are $R^2_{\text{het}} = 1 - 0.09375 / 0.375 = 0.750$, calibration slope $s = 0.1875 / 0.375 = 0.500$, and weighted correlation $\rho = 1.000$. The model recovers the direction perfectly but flattens the income contrast to half the human magnitude.

For the within-segment dispersion guardrail, the human five-option distributions have within-group standard deviations $\text{SD}(\bar{\mathbf{p}}_{\text{Low}}) = 0.250$ and $\text{SD}(\bar{\mathbf{p}}_{\text{High}}) = 0.354$, pooling to $\text{SD}_{\text{human, within}} = \sqrt{0.40(0.250)^2 + 0.60(0.354)^2} = 0.316$. The model five-option distributions have within-group standard deviations $\text{SD}(\hat{\mathbf{p}}_{\text{Low}}) = 0.269$ and $\text{SD}(\hat{\mathbf{p}}_{\text{High}}) = 0.236$, pooling to $\text{SD}_{\text{model, within}} = \sqrt{0.40(0.269)^2 + 0.60(0.236)^2} = 0.250$. Their ratio is $r_{\text{SD}} = 0.250 / 0.316 = 0.79$, indicating mild within-segment compression concentrated in the High income group.
