# Literature on prior information in conjoint and choice estimation

This note responds to the co-author comment on the contributions paragraph ("Our research makes..."). It collects published work on using information from past studies, managers, or AI to improve estimation in a new study. None of these papers is in `refs/*.bib` yet, except @wang2026large. Bibliographic details were checked against publisher or index records, but full texts were not read, so each summary reflects the abstract and secondary descriptions.

## Stream 1. Prior knowledge in Bayesian conjoint estimation

**Allenby, Arora and Ginter (1995).** "Incorporating prior knowledge into the analysis of conjoint studies," Journal of Marketing Research 32(2), 152 to 162, doi 10.2307/3152044 (also listed as 10.1177/002224379503200203). The prior knowledge is ordinal, i.e., order and range restrictions on part-worths such as "lower price is preferred," imposed through a Bayesian (Gibbs) estimator for ratings and choice data. Estimates gain face validity and predictive accuracy. This paper does not transfer part-worth estimates from earlier studies, so the co-author's phrase "informative priors derived from earlier studies" overstates it. It fits the "managerial judgment" half of his sentence.

**Hansen and Wittink (1995).** "Combining self-explicated priors with conjoint data using Bayesian regression," Marketing Letters. Self-stated attribute importances serve as the prior for individual part-worths. The prior comes from the same respondent, not from a past study.

**ter Hofstede, Kim and Wedel (2002).** "Bayesian prediction in hybrid conjoint analysis," Journal of Marketing Research 39(2), 253 to 261, doi 10.1509/jmkr.39.2.253.19087. They find that treating self-stated importances as data in the likelihood predicts better than treating them as a prior. This is a useful caution that a badly specified prior can lose to modeling the auxiliary information directly.

**Sándor and Wedel (2001).** "Designing conjoint choice experiments using managers' prior beliefs," Journal of Marketing Research 38(4), 430 to 444, doi 10.1509/jmkr.38.4.430.18904. Managers' elicited beliefs about part-worths and their uncertainty become a Bayesian prior used to design more efficient choice experiments. Prior information here serves design rather than estimation.

**Lenk and Orme (2009).** "The value of informative priors in Bayesian inference with sparse data," Journal of Marketing Research 46(6), 832 to 845, doi 10.1509/jmkr.46.6.832_JMR6J. Informative priors that reflect the model's structure improve hierarchical Bayes conjoint estimates when data are sparse, while default "noninformative" priors can distort them. This is the closest classic support for the sparse-pilot motivation of our EB estimator.

**Ainslie and Rossi (1998).** "Similarities in choice behavior across product categories," Marketing Science 17(2), 91 to 106, doi 10.1287/mksc.17.2.91. Marketing-mix sensitivities are substantially correlated across categories for the same households, which justifies borrowing strength across categories. Transfer still requires the same households and the same predefined coefficients.

**Evgeniou, Pontil and Toubia (2007).** "A convex optimization approach to modeling consumer heterogeneity in conjoint estimation," Marketing Science 26(6), 805 to 818, doi 10.1287/mksc.1070.0291. This is a machine-learning counterpart to hierarchical Bayes that shrinks individual part-worths toward a population mean, with the amount of shrinkage chosen from the data. It is a precedent for data-driven shrinkage, as in our empirical Bayes step.

## Stream 2. Meta-analysis and empirical generalizations

**Bijmolt, van Heerde and Pieters (2005).** "New empirical generalizations on the determinants of price elasticity," Journal of Marketing Research 42(2), 141 to 156. They pool 1,851 elasticities from 81 studies, with an average of about minus 2.6, updating Tellis (1988). This can fill the co-author's citation gap for "meta-analyses summarize typical attribute effects," although it covers price elasticities from market data rather than conjoint part-worths.

**Schmidt and Bijmolt (2020).** Meta-analysis of hypothetical bias in willingness to pay, Journal of the Academy of Marketing Science, doi 10.1007/s11747-019-00666-6. They find about 21 percent hypothetical bias, larger for indirect methods such as conjoint. This is a second example of cross-study summaries of conjoint-related effects.

I found no meta-analysis that pools conjoint part-worths across studies as a reusable prior. That absence supports the co-author's argument that prior information in marketing is tied to specific attributes.

## Stream 3. Empirical Bayes priors learned from past studies (outside marketing)

**You (2026).** "Using prior studies to design experiments: an empirical Bayes approach," arXiv 2602.20581 (econ.EM, 2026 Econometric Society NASM). Each study's effect is treated as a draw from a cross-study distribution, which is estimated by EB from published estimates and standard errors and used as a predictive prior for a new study. This is the closest formal analogue to our "prior learned from archival studies." It still requires that the new study estimate the same kind of parameter as the earlier ones.

**Power priors and dynamic borrowing.** Clinical-trial statistics discounts historical data by a power parameter, chosen by experts or by prior-data conflict criteria [e.g., normalized power priors, arXiv 2204.05615]. I found no application to conjoint or choice models. This literature could support a sentence on how much to trust the model-implied prior, which our EB weight already handles.

## Stream 4. AI-generated priors and AI-human combinations (closest recent work)

**Wang, Zhang and Zhang (2026).** "Large language models for market research: a data-augmentation approach," Marketing Science 45(4), 728 to 751 [@wang2026large, already cited]. LLM-generated conjoint data is combined with a small human sample that corrects its bias, cutting data costs by 24.9 to 79.8 percent. This is the most direct marketing competitor to our pilot-plus-model result. Its combination is post-inference and per study, whereas ours shrinks toward a model trained on archival studies.

**Arora, Chakraborty and Nishimura (2025).** "AI-human hybrids for marketing research: leveraging large language models (LLMs) as collaborators," Journal of Marketing 89(2), doi 10.1177/00222429241276529. Human-LLM hybrids outperform human-only or LLM-only research. It is broad support for hybrids but has no formal prior or estimator.

**O'Hagan and Ročková (2025).** "AI-powered Bayesian inference," arXiv 2502.19231. Generative AI imputes labels for synthetic data, which then forms a nonparametric prior whose strength is tuned out of sample. This is a general statistical counterpart to treating model output as a prior.

**Arai, Selby, Vargo and Vollmer (2025).** "How many patients could we save with LLM priors?" arXiv 2509.04250. LLM-elicited hyperpriors in hierarchical Bayesian clinical-trial models raise sample efficiency relative to meta-analytic priors. This is evidence from another field for "AI prior means fewer human subjects."

**Hammer et al. (2025).** "Using large language models to suggest informative prior distributions in Bayesian regression analysis," Scientific Reports, doi 10.1038/s41598-025-18425-9. LLM-suggested priors are often reasonable but overconfident.

**When do LLM-elicited priors help? (2026).** arXiv 2611.27075 (authors not verified). In a controlled audit, LLM priors stop beating weak priors once n reaches about 35, and an EB baseline beats the best LLM prior at n = 20. This is a caution that elicited priors do not automatically help. It is also a contrast with our approach, where the prior comes from a model trained on human choices rather than elicited from a chat model.

**Kim (2026).** "Partial pooling beats synthetic respondents as estimators, not as covariates," arXiv 2611.14526. In a preregistered survey tournament, multilevel partial pooling beats every synthetic-respondent estimator, and synthetic data helps only as a covariate inside the multilevel model. This is directly relevant to reviewers' likely skepticism and argues for combining model output with human data through shrinkage rather than substituting it.

## What this means for the paragraph

The search supports the co-author's main claim. Bayesian marketing has long added prior information, but that information is always attached to predefined attributes, levels, or coefficients, whether it is ordinal restrictions [Allenby, Arora and Ginter 1995], self-explicated importances [Hansen and Wittink 1995], manager beliefs [Sándor and Wedel 2001], informative hyperpriors [Lenk and Orme 2009], cross-category correlations [Ainslie and Rossi 1998], or meta-analytic averages [Bijmolt, van Heerde and Pieters 2005]. I found no marketing paper that forms a prior for an attribute or response format absent from all earlier studies. The recent AI-prior papers come closest, but they either elicit priors from general chat models (Stream 4) or combine LLM output with humans within one study [@wang2026large]. Neither trains the prior on archival human choices.

Two corrections to the draft text follow. The Allenby, Arora and Ginter (1995) citation should support "managerial knowledge" or "ordinal constraints," not "priors derived from earlier studies." For priors that reuse earlier estimates, Lenk and Orme (2009) and You (2026) fit better, with Bijmolt, van Heerde and Pieters (2005) for meta-analysis. The claim that choice training "generalizes" prior-informed estimation is best stated as an analogy unless the Methods show a formal nesting.

## Gaps in this search

The full texts were not read, so the summaries rest on abstracts and secondary descriptions. Sawtooth Software technical papers and conference proceedings (e.g., ART Forum) were not searched. A search for language-embedding methods that predict part-worths for unseen attributes returned only computer-vision zero-shot work, so I am fairly but not fully confident that no marketing paper does this.
