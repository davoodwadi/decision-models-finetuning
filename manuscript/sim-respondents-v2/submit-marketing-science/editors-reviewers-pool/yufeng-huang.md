# Yufeng Huang (reviewer)

| Field | Value |
|---|---|
| First name | Yufeng |
| Last name | Huang |
| Role | Reviewer |
| Affiliation | Associate Professor of Marketing, Simon Business School, University of Rochester |
| Email | yufeng.huang@simon.rochester.edu |
| Email source | https://simon.rochester.edu/faculty/yufeng-huang and https://sites.google.com/site/yufenghuangphd (same address, differing only in capitalization) |
| Reason (97 chars) | Develops demand estimation methods; can judge how our models predict choices. |

## Citation in our manuscript (applied in the qmd, 2026-12-06)
Paper: Wang & Huang (2026), Scalable Just-in-Time Price Elasticity Estimation, Management Science, doi:10.1287/mnsc.2024.04791.

Location: Introduction, first sentence (qmd line 121).

Why "cf.": the paper uses machine learning to estimate causal price elasticities, correcting for price endogeneity. That is a machine-learning route to econometric inference, the goal the sentence names for synthetic respondents. The paper does not use synthetic respondents, so it is cited as related work ("cf."), not as an example of them.

Before:
> Foundation models are increasingly used as synthetic respondents in marketing and behavioral research [@argyle2023out; @horton2023large; @goli2024frontiers; @pmlr-v202-santurkar23a; @toubia2025database], where a primary goal is downstream econometric inference (e.g., estimating conjoint part-worths and experimental treatment effects).

After (as now in the qmd):
> Foundation models are increasingly used as synthetic respondents in marketing and behavioral research [@argyle2023out; @horton2023large; @goli2024frontiers; @pmlr-v202-santurkar23a; @toubia2025database], where a primary goal is downstream econometric inference, such as estimating conjoint part-worths and experimental treatment effects [cf. @wang2026scalable].

BibTeX (as now in refs/ai-marketing.bib):
```bibtex
@article{wang2026scalable,
  title={Scalable just-in-time price elasticity estimation},
  author={Wang, Jingbo and Huang, Yufeng},
  journal={Management Science},
  year={2026},
  publisher={INFORMS}
}
```

Dropped: an earlier proposal that added "as in other machine-learning approaches to marketing estimation [@wang2026scalable]" mid-sentence. It split an already long sentence with a second aside.

## Research
The Simon page lists frictions faced by consumers and firms (decision heuristics, information frictions, switching costs, transportation costs), platform design, pricing and e-commerce, and quantitative marketing / empirical IO. His personal site says his work spans learning, search, pricing, advertising and "demand estimation methodology".

## Recent work (personal site)
- Scalable Just-in-Time Price Elasticity Estimation, Management Science, forthcoming (with Jingbo Wang).
- Platform Information Design and Competitive Price Targeting, Marketing Science, forthcoming (with Wu, Li).
- The Promotional Effects of Live Streams by Twitch Influencers, Marketing Science 2025 (with Morozov).
- Learning to Set Prices, JMR 2022 (with Ellickson, Lovett); Paul E. Green Award finalist.
- Tied Goods and Consumer Switching Costs, Marketing Science 2022.
- Consumer Transportation Costs and the Value of E-commerce, Marketing Science 2023 (with Bronnenberg).

Note: the Simon page also lists "Weighted-average quantile regression" (J. Econometrics 2025) and "Labor Links, Comovement, and Predictable Returns" (JFQA 2025). Neither his personal site nor his Google Scholar profile lists them, so the Simon page has most likely attributed another author's papers to him. Do not cite them as his work.

## Latest work on Google Scholar (sorted by date, checked 2026-12-06)
Profile: https://scholar.google.com/citations?user=f8G1Wf8AAAAJ (verified email at simon.rochester.edu; labels: quantitative marketing, empirical industrial organization)
- Platform Information Design and Competitive Price Targeting, Marketing Science 2026 (with R. Wu, N. Li).
- Peak-Load Pricing in Platform Markets, SSRN 6038354, 2026 (with T. Sunada, D. Aparicio).
- "No-Interest" Advertising in High-Interest Loan Markets, no venue or year shown (with Y. Liu, B. Luo, X. Wu).
- The Promotional Effects of Live Streams by Twitch Influencers, Marketing Science 2025 (with I. Morozov).
- Scalable Just-in-Time Price Elasticity Estimation, SSRN 3557359, 2025 (with J. Wang); forthcoming at Management Science per his site.
- Make Every Second Count: Time Allocation in Online Shopping, SSRN 4643819, 2023 (with R. Greminger, I. Morozov).
- Marketing Science 2022 (two papers) and JMR 2022, listed above.

## Abstracts read (paraphrased from Google Scholar, checked 2026-12-06)
### Huang, Ellickson & Lovett (2022), Learning to Set Prices, JMR 59(2), 411-434, doi:10.1177/00222437211068527
Scholar page: https://scholar.google.com/citations?view_op=view_citation&hl=en&user=f8G1Wf8AAAAJ&citation_for_view=f8G1Wf8AAAAJ:eQOLeE2rZwMC
- Setup: Washington State privatized liquor sales in 2012. The authors follow how retailers learned to set prices in this new market from the start.
- Findings: prices became more profitable over time, tracked demand more closely, and converged to static profit-maximizing levels.
- The first pricing mistakes were largest for products whose demand differed most from previously privatized markets. Retailers with experience in the category started out better informed, and learning was faster where sales information was more precise.

### Wang & Huang (2026), Scalable Just-in-Time Price Elasticity Estimation, Management Science, doi:10.1287/mnsc.2024.04791 (SSRN 3557359)
Scholar page: https://scholar.google.com/citations?view_op=view_citation&hl=en&user=f8G1Wf8AAAAJ&citation_for_view=f8G1Wf8AAAAJ:L8Ckcad2t8MC
- Method: a scalable nonparametric way to estimate price elasticities point by point for real-time pricing.
- It corrects for price endogeneity with nonparametric control functions, breaking estimation into a series of prediction tasks. It uses bagged nearest neighbours, which have a closed form and run in real time.
- Evidence: the estimator is proven consistent, recovers local elasticities in Monte Carlo simulations, and is applied to New York City ride-sharing.

### Huang, Korganbekova & Korganbekova (2026), Ranking Algorithms and Equilibrium Prices, SSRN / Chicago Booth Research Paper (not on his Scholar profile; found by Scholar search)
- Question: ranking algorithms concentrate consumer attention on top-ranked products. How do they affect equilibrium prices?
- Setup: a major US e-commerce platform whose ranking algorithm the authors fully observe, and a platform experiment that boosted some sellers' rankings exogenously.
- Findings: boosted sellers cut prices by 2.3% even though their impressions and sales rose substantially. Demand elasticity stays stable, which rules out a static pricing response; the Scholar snippet ends before the authors' explanation.

### Huang (2021/2025), Pricing Frictions and Platform Remedies: The Case of Airbnb, SSRN 3767103
- Scholar shows only the first lines: the paper documents how common pricing frictions are among Airbnb sellers and measures the effect of platform policies designed to address them. The full abstract was not available (SSRN shows a bot check).

Search note: a Scholar search for his papers since 2020 with AI, LLM, machine learning, algorithm or agent terms found no AI or agent paper by him. The closest are the ranking-algorithm paper above and the machine-learning estimator in Wang & Huang (bagged nearest neighbours).

## Fit
Moderate. He works on empirical demand and price-elasticity estimation, which is close to what our models predict. His Scholar profile, sorted by date back to 2010, shows no work on LLMs, conjoint, surveys or Bayesian methods. He is now cited once in the manuscript (Introduction, line 121).

## Conflict check
No shared papers or institution with the authors that we know of.
