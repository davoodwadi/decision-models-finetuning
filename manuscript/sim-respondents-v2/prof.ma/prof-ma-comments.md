# Prof. Ma's comments on sim-respondents-v2

Source: `prof.ma/manuscript-decision-model-training_marketing-science 20261124.docx` (Word comments by "Yu Ma, Dr", 2026-11-25). The `-dw-20261126.docx` copy is byte-identical. `comments.pdf` is a LibreOffice print of the same file. There are no tracked changes, only comments.

Comments are listed in document order. **Anchor** is the manuscript text the comment is attached to. Comment text is verbatim. Each comment is tagged with its v2 revision status (`[ADDRESSED]`, `[PARTIALLY ADDRESSED]`, or `[NEEDS ACTION]`) against the current v2 manuscript.

## Status overview (v2)

| # | Section | Core point | v2 status | Remaining action |
|---:|---|---|---|---|
| 1 | Abstract | Temperature and Table 2 vs. Table W2 | Addressed | None (v1 Table W2 mismatch removed; temperature intentionally excluded from v2) |
| 2 | Abstract | Small model vs. training driving gains | Addressed | None (why 9B off-the-shelf is worse tracked in #20) |
| 3 | Abstract | Was complementarity tested? Managerial framing | Addressed | None (Experiment 2 added; Abstract reframed) |
| 4 | Intro | Qwen beats untrained KEV in v1 Fig. 1 | Addressed | None (v1 Fig. 1 / Table W2 removed) |
| 5 | Intro | Dataset in v1 Fig. 1; could Qwen be trained too? | Addressed | None (v1 Fig. 1 removed; focus stays on decision models, LLM comparison in Conclusion) |
| 6 | Intro | Plain-language managerial payoff (fewer surveys) | Addressed | None (Abstract, Intro, Exp. 2, Conclusion updated) |
| 7 | Method | Pipeline figure did not render in Word | Addressed | None (all figures are high-DPI PNGs) |
| 8 | Method | Why single-label training pins probabilities at test time; citation | Addressed | None (test-time logit-magnitude bridge added in Methodology and demonstrated empirically in `@fig-choice-distributions`) |
| 9 | Datasets | Could KEV have seen these datasets in pretraining? | Addressed | None (`Unseen-study transfer` now notes KEV's non-choice training corpus, 2025–2026 publication dates, and poor off-the-shelf accuracy across older and newer datasets) |
| 10 | Protocol | (a) Pooling diversity vs. sample size; (b) 10/50/100% pilot ESS | Addressed | None ((b) addressed by Exp. 2; (a) Exp. 1 Results now cites 2x-smaller Electricity beating Drones and matched-exposure step-384 validation nCE across all scales, leaving formal matched-volume ablations to future work in Conclusion) |
| 11 | Protocol | Temperature = 1 vs. Table W2; is temperature driving off-the-shelf error? | Addressed | None (v1 Table W2 mismatch removed; temperature intentionally excluded from v2) |
| 12 | Protocol | Multiple random seeds; respondent-level bootstrap CIs | Addressed | None (discussed with Prof. Ma; multi-seed runs not required, and Exp. 2 already quantifies respondent-level sampling uncertainty across 200 paired draws) |
| 13 | Exp. 1 | Mechanism intuition for transfer; test temperature scaling | Addressed | None (Methodology `@eq-ce-kl` and Exp. 1 `@fig-choice-distributions` already report the directly observable mechanism without speculative claims; temperature intentionally excluded) |
| 14 | Exp. 1 | Why off-the-shelf fails; temperature; zero-slope ($\beta = 0$) baseline | Addressed | None (zero-slope $\hat{\boldsymbol{\beta}} = \mathbf{0}$ baseline added to `@tbl-results-mse` note and Exp. 1 Results, reproducible in `tbl-results-mse.ipynb`; temperature intentionally excluded) |
| 15 | Exp. 1 | Pooling is not universally better on every cell | Addressed | None (explicitly discussed in Exp. 1 Results paragraph 1) |
| 16 | Exp. 1 | How fast does adding human data close the residual gap? | Addressed | None (directly answered via Exp. 2 Empirical Bayes pilots) |
| 17 | Conclusion | Managerial archival-asset framing | Addressed | None (adopted in Conclusion and Abstract; optional brief echo in Intro) |
| 18 | Conclusion | Reference for "less compute than" | Addressed | None (removed; grounded in single-pass vs. Monte Carlo citation) |
| 19 | Appendix | Why Gemini prompts omit respondent region | Addressed | None (v1 Gemini appendix removed; v2 uses no covariates) |
| 20 | Appendix | Why does off-the-shelf 0.8B beat off-the-shelf 9B? | Addressed | None (pattern reported in Exp. 1 Results; diagnosing off-the-shelf pretraining scale differences is out of scope) |

## Abstract

### 1. [ADDRESSED] Anchor: "lowers treatment-effect error by 22% to 89%"
> See comments about temperature and table 2

**Status (v2).** Addressed. The v1 Table W2 subsample comparison with tuned KEV temperatures was removed in v2, eliminating the inconsistency with Table 2, and temperature discussions are intentionally excluded from v2.

### 2. [ADDRESSED] Anchor: "A small choice-trained model"
> A small untrained model also perform better, see table W4. is this driven by model size or training ?

**Status (v2).** Addressed. Experiment 1 Results explicitly contrasts off-the-shelf scaling (mean $\mathrm{MSE}_\beta$ worsens from 0.0214 at 0.8B to 0.0393 at 9B) against choice training, where choice-trained 0.8B (0.0056) beats both off-the-shelf 0.8B (0.0214) and off-the-shelf 9B (0.0393) and larger choice-trained models improve monotonically (0.0056 to 0.0050 to 0.0022). Explaining why off-the-shelf 9B underperforms 0.8B is tracked under comment 20.

### 3. [ADDRESSED] Anchor: "Choice training thus complements post-inference calibration by providing a stronger starting point for estimating human preferences"
> Was this tested?
>
> I still have problem with the writing. It is technical without marketing application. The last two sentence should make it clear what it can do for marketing managers.

**Status (v2).** Addressed. Experiment 2 directly tests complementarity via Empirical Bayes shrinkage across all six held-out studies, three scales, and multiple pilot sizes. The final two sentences of the Abstract now explicitly state the managerial payoff for marketing practitioners (reducing recruitment costs and accelerating market research with effective sample sizes of 66 to 601 versus 41 to 264 off-the-shelf).

## 1. Introduction

### 4. [ADDRESSED] Anchor: ", off-the-shelf decision models still incur high treatment-effect error"
> Qwen model beats the untrain KEV models in figure 1 I think. So this statement is not true. See next comment.

**Status (v2).** Addressed. The v1 generative-LLM subsample comparison (Figure 1 and Table W2) was removed from v2, and the claim regarding off-the-shelf decision-model error is now supported by Gao et al. (2026) and the full-sample Experiment 1 results in Table 2.

### 5. [ADDRESSED] Anchor: Figure caption ". OLS treatment-effect error across off-the-shelf generative LLMs and decision models"
> This is based on what dataset? Vaccine in W2, right? Why Qwen 3.5-4B /9B perform so well? Even better than choice model? This leads to a question if Qwen can be trained with the datasets to do even better?

**Status (v2).** Addressed. The v1 Vaccines subsample figure was removed, eliminating the Qwen versus KEV discrepancy. To keep scope focused on decision models without inviting generative-LLM training comparisons, the Introduction motivates decision models via exact single-forward-pass choice probabilities and the Conclusion lists comparisons against choice-trained generative LLMs as future research.

### 6. [ADDRESSED] Anchor: ". First, we show that choice training lowers treatment-effect error on unseen studies without any target-study human data, complementing existing post-inference calibration methods (Hullman et al. 2026)."
> I think this is an interesting point and should be made more straightforward in the applications. My understanding is that for a marketing manager, a trained AI let them get the same accuracy with fewer human surveys, correct?
> Right now the writing is technical and the direct implications have to be accessible to non-technical readers.

**Status (v2).** Addressed. The Abstract, Introduction (paragraphs 4 and 5), Experiment 2 Results, and Conclusion (paragraph 2) now state the practical payoff directly in plain language, translating part-worth MSE reductions into effective human sample size savings.

## 3. Methodology

### 7. [ADDRESSED] Anchor: "Figure"
> This figure does not show.

**Status (v2).** Addressed. All figures in the v2 manuscript, including the pipeline diagram (`diagrams-tikz/fig_pipeline_v8.png`), use high-DPI PNG assets that render cleanly in both Word and PDF exports.

### 8. [ADDRESSED] Anchor: "Off-the-shelf decision models are trained on deterministic tasks with single-label answers. Therefore, the true conditional distribution of labels places all probability mass on one option. Minimizing cross-entropy on such data pushes predicted probabilities toward zero and one"
> I understand the point but I think this only happens during training. For test data, the model still tries to pin prob onto one option?
>
> Is there a paper you can cite to support this on predicted probability?

**Status (v2).** Addressed. Methodology (`Choice training`) now explains that minimizing cross-entropy on deterministic labels drives large score differences $z_{t,k}(\theta) - z_{t,m}(\theta)$ whose sharp softmax behavior persists in the learned weights at test time on unseen tasks, supported directly by our own empirical evidence in `@fig-choice-distributions` (2x2 high- vs. low-entropy choice distributions on `Drones` and held-out `Food labels`) and discussed in Experiment 1 Results. The `@gao2026choicesfewerdecisionsordinalscale` preprint citation was also removed from the Introduction.

## 4.1 Datasets

### 9. [ADDRESSED] Anchor: "training"
> Could people argue that these data have been seen by KEV model? Do you know when KEV comes out? 2026? If the papers are published after the training data of KEV, at least we can mention that is not an alternative explanation.

**Status (v2).** Addressed. The `Unseen-study transfer` section (`@sec-transfer`, immediately following `@tbl-results-mse`) now explicitly notes that KEV's documented training corpus contains text-classification, policy, document, and software-engineering tasks rather than choice microdata (`@palmer2026kev`), that four evaluation studies were published in late 2025 or 2026 (`Flights`, `Consumer rights`, `AI & offshoring`, and `Food labels`), and that off-the-shelf KEV incurs large errors across both older and newer held-out test datasets (`@tbl-results-mse`) while choice training lowers error across both groups alike, ruling out memorization as an alternative explanation.

## 4.2 Choice-training regimes and protocol

### 10. [ADDRESSED] Anchor: "This design tests whether single-dataset training transfers to unseen datasets and whether pooling both choice datasets improves the model beyond each individual dataset."
> Pooling data also means the sample size is larger, so does the advantage come from pooling varied study or from larger sample size? Can you tease them apart? I notice that you mentioned it in future research but I think it should be partially addressed here. Otherwise we don't know if it is really pooling or not.
>
> Maybe a random sample of the same size from the two data, like 100 data 1, vs 100 data 2, vs 50 data1 + 50 data 2 to rule out the volume issue?
>
> I am curious if we can test using 10%, 50%, or 100% of the same survey data and how it would affect the model's performance. Can I say something like with 100 real respondents, the trained model gives the accuracy of 200 people etc. , see my last comment on managerial implication.

**Status (v2).** Addressed. The third paragraph (effective sample size from adding target-study human respondents) is fully addressed by Experiment 2. For the first two paragraphs (disentangling study diversity from training volume), Experiment 1 Results now notes that `Drones` contains nearly twice as many tasks as `Electricity` (36,297 vs. 18,591) yet yields higher average held-out $\mathrm{MSE}_\beta$ at all three scales, and that at a matched exposure of 384 steps (about 15,360 unique tasks, under one epoch of either dataset), `Drones + Electricity` already beats both single-dataset regimes on composite validation $\mathrm{nCE}$ across every scale (0.900 vs. 0.921/0.940 at 0.8B; 0.863 vs. 0.891/0.878 at 4B; 0.851 vs. 0.877/0.876 at 9B), while leaving formal matched-volume ablations to future work in the Conclusion.

### 11. [ADDRESSED] Anchor: "unit temperature"
> Temperature = 1? In Table W2, temperature is different. Is the temperature setting driving the low performance of off-shelf model in Table 2?

**Status (v2).** Addressed. The v1 Table W2 temperature mismatch was removed in v2, and temperature discussions/ablations are intentionally excluded from the v2 manuscript.

### 12. [ADDRESSED] Anchor: "random seed"
> Is it a good idea to try a few random seed to show robustness? Is bootstrapped confidence interval possible (resample human participants) or too time consuming?

**Status (v2).** Addressed. Discussed directly with Prof. Ma and agreed that multi-seed retraining is unnecessary (LoRA initialization is deterministic from the shipped KEV rank-16 weights, and Experiment 2 already quantifies respondent-level sampling uncertainty across 200 paired respondent draws).

## 5.1 Unseen-study transfer across domains and model scales

### 13. [ADDRESSED] Anchor: section heading "Unseen-study transfer across domains and model scales"
> This is what interest me most. But there is no explanation. I think reviewers will ask why. Here is my understanding. Correct me if I am wrong. This could be the main intuition behind the methodical contribution.
>
> The main idea in this paper is the off shelf model is trained on one correct answer, where the choice training allows it to give more weights to other options. The learning from choice training is really the ability to say there are more than one correct answer. If this is the case, we need to give an explicit explanation.
>
> In simpler language, maybe it learns the general sense of how survey answers typically look like without really understanding the questions better. The knowledge is already in the model
>
> If changing the temperature leads to similar results, then it is the probably the reason.

**Status (v2).** Addressed. Methodology (`Choice training`, `@eq-ce-kl`) and Experiment 1 Results (`@fig-choice-distributions`, showing selective dispersion on high- vs. low-entropy tasks and mode-ranking reversals on unseen `Food labels`) already state what is mathematically and empirically observable without adding unsupported claims about latent backbone representations; temperature discussions are intentionally excluded.

### 14. [ADDRESSED] Anchor: table value "12.07"
> Why does the off-shelf model perform so badly? And Table W2 shows much better performance for off-shelf models. Can I compare the MSE(b) between Table 4 to Table W2? The MSE in table W2 is much closer to the MSE after fine tuning. Is it the higher temperature in W2 that spreads out the choice probs? We need an explanation.
>
> What is the MSE if without a model, like all betas = 0,

**Status (v2).** Addressed. The v1 Table W2 contradiction was removed in v2 and temperature discussions are intentionally excluded. For the zero-slope null baseline ($\hat{\boldsymbol{\beta}} = \mathbf{0}$, corresponding to uniform choice probabilities), `@tbl-results-mse`'s note now reports exact per-dataset values (held-out mean 0.0107, reproducible in `assets/tbl-results-mse.ipynb`), and Experiment 1 Results contrasts off-the-shelf models (worse than predicting zero on 13 of 18 held-out cells, 2.0 to 3.7 times higher error) against choice-trained models (every trained checkpoint across all three regimes and scales beats zero on every validation and held-out dataset, with pooled `KEV-9B` 65% to 88% below zero).

### 15. [ADDRESSED] Anchor: table value "10.90"
> Pooling does not seem to be universally better though

**Status (v2).** Addressed. Experiment 1 Results (paragraph 1) explicitly acknowledges that single-dataset runs capture most of the gain and can edge out pooling on individual datasets, while showing that every single-dataset regime worsens error on at least one held-out test dataset whereas pooling (`Drones + Electricity`) is the only regime that improves everywhere and achieves the best validation performance.

## 5.2 Attribute-level transfer across shared and unseen attributes

### 16. [ADDRESSED] Anchor: "pooled choice training narrows but does not close the gap to human estimates."
> See my earlier comments. How fast does adding human answers to training approximate human choices?

**Status (v2).** Addressed. The final sentence of Experiment 1 Results now leads directly into Experiment 2, which quantifies how rapidly combining a small human pilot with the choice-trained model closes the residual error gap across pilot sizes (`Figure 3` and `Table W11`) without requiring study-specific GPU retraining.

## 6. Conclusion

### 17. [ADDRESSED] Anchor: "choice training relies strictly on historical datasets and can serve as a stronger starting point before any statistical calibration"
> If we frame this work as a marketing contribution we can better differentiate and perhaps we don't even need to cite this paper. Something like below: this will be more relevant to marketing science. This could be adapted for intro too.
>
> For marketing practice, choice training turns a firm's archive of past conjoint and choice studies into a reusable asset. Many firms and research agencies hold years of respondent-level choice data from studies whose original questions have long been answered. We show that as few as two such studies, from unrelated categories, can adapt a compact decision model so that its treatment-effect estimates in a new study move closer to human benchmarks, without collecting any data for that study. This gives researchers a better-calibrated synthetic benchmark before fielding, for pre-testing attribute levels, screening designs, and anticipating effect sizes for power analysis, at a fraction of the cost of generative LLMs.

**Status (v2).** Addressed. Paragraph 2 of the Conclusion now adopts this exact managerial archival-asset framing, echoed in the Abstract. Optionally, a single sentence reinforcing the archival-asset angle can also be added to the Introduction.

### 18. [ADDRESSED] Anchor: "less compute than"
> Reference?

**Status (v2).** Addressed. The uncited "less compute than" phrasing was removed from the Conclusion; efficiency is now grounded specifically in single-forward-pass exact probabilities versus autoregressive Monte Carlo sampling (Wadi and Fredette 2025).

## Appendix: Off-the-shelf generative LLM baseline protocol

### 19. [ADDRESSED] Anchor: "Gemini prompts omit the respondent's region"
> Why?

**Status (v2).** Addressed. The v1 generative-LLM Gemini appendix was removed in v2, and the v2 pipeline does not include respondent demographic covariates.

## Appendix: Attribute-level treatment-effect tables and diagnostics

### 20. [ADDRESSED] Anchor: "0.8B Base"
> the small untrained model already beats the big untrained model on 3 of 4 studies, 0.8B vs 9B. Why?

**Status (v2).** Addressed. Experiment 1 Results (paragraph 2) explicitly reports that off-the-shelf scaling degrades recovery (mean $\mathrm{MSE}_\beta$ rises from 0.0214 at 0.8B to 0.0393 at 9B, driven by severe errors on multi-option tasks such as `Food labels` and `Vending choice`). Investigating why unmodified off-the-shelf checkpoints differ across parameter scales is outside the scope of this study.

## Yellow highlights (no comment attached)

Word does not record who adds a highlight, so these cannot be attributed with certainty. They match comments 11 and 14 (temperature; Table 2 vs Table W2), so they are probably his.

- **Table 2**, Off-the-shelf row, MSE(b) **12.07** (also the anchor of comment 14).
- **Appendix, off-the-shelf decision models paragraph**: "temperature (2.35, 2.41, and 2.19, respectively" (the temperatures used for KEV-0.8B/4B/9B in Table W2).
- **Table W2** (Vaccines 200-respondent subsample), MSE(b) values: Qwen3.5-4B Off **1.94**, Qwen3.5-9B Off **1.49**, KEV-0.8B **5.85**, KEV-4B **2.77**, KEV-9B **4.38**.

**Status (v2).** Addressed. The v1 Table W2 and inconsistent temperatures were removed in v2, temperature discussions are intentionally excluded, and the zero-slope $\hat{\boldsymbol{\beta}} = \mathbf{0}$ baseline is now reported in `@tbl-results-mse` and Experiment 1 Results (Comment 14).
