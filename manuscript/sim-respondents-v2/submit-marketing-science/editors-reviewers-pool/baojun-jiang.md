# Baojun Jiang (reviewer)

| Field | Value |
|---|---|
| First name | Baojun |
| Last name | Jiang |
| Role | Reviewer |
| Affiliation | Professor of Marketing, Olin Business School, Washington University in St. Louis |
| Email | baojunjiang@wustl.edu |
| Email source | https://olin.washu.edu/faculty/baojun-jiang (Contact section) |
| Reason (95 chars) | Recent paper on how LLM agents make decisions, close to our marketing research setup. |

## Citation in our manuscript (applied in the qmd, 2026-12-06)
Paper: Jin, Jiang & Tian (2025), Effects of LLM Agent Capability and Capability Gradients on the Bullwhip Effect in the Supply Chain, SSRN 5266281.

Location: Introduction, mode-collapse sentence (qmd line 124).

Why "cf.": the paper evaluates LLM agents in the Beer Game, where every ordering decision is scored against an objective (total supply-chain cost and the bullwhip effect). That makes it an example of a task with an objectively better action. It does not study mode collapse, so it is cited as related work ("cf."), not as evidence that mode collapse suits such tasks.

Before:
> As a result, they exhibit mode collapse---repeating nearly the same choice on identical queries.

After (as now in the qmd):
> As a result, they exhibit mode collapse---repeating nearly the same choice on identical queries, which suits tasks with an objectively better action [cf. @jin2025effects].

The qmd now uses `[cf. @jin2025effects]`, which renders "(cf. Jin et al. 2025)".

BibTeX (as now in refs/ai-marketing.bib):
```bibtex
@article{jin2025effects,
  title={Effects of LLM Agent Capability and Capability Gradients on the Bullwhip Effect in the Supply Chain},
  author={Jin, Kairui and Jiang, Baojun and Tian, Lin},
  journal={Available at SSRN 5266281},
  year={2025}
}
```

Dropped: an earlier proposal to cite it in the Conclusion's first sentence ("even though more capable models make better operational decisions"). It had no logical link to the sentence it was attached to.

## Research
The Olin page lists his interests as competitive strategy, behavioral economics, the sharing economy, platform business models, pricing, distribution channels, innovation, the operations/marketing interface and game theory. His listed areas of expertise include "Consumer Behavior and Decision Making". He is on the Editorial Review Board of Marketing Science and JMR, an Editor of Service Science and a Senior Editor of POM.

## Recent work (Olin page, selected publications)
- Ad Intensity Policies and Content Provision on Revenue-Sharing Content Platforms, JMR 2026 (with Wei, Tian).
- Content Exclusivity on Advertising Revenue-Sharing Platforms, ISR 2026 (with Wei, Wei, Tian).
- Peer-to-Peer Markets with Bilateral Ratings, Marketing Science 2024 (with Ke, Sun).
- Consumer Fairness Concerns and Dynamic Pricing in a Channel, Marketing Science 2023 (with Diao, Harutyunyan).

## Latest work on Google Scholar (sorted by date, checked 2026-12-06)
Profile: https://scholar.google.com/citations?user=OISnRksAAAAJ (verified email at wustl.edu)
- Self-Publishing versus Publisher-Backed Publishing in Digital Game Distribution, 2026 (with Guo, Seetharaman).
- Dynamic Pricing and Demand Learning in Decentralized Supply Chains, POM 2026 (with Jin, Liu, Wei).
- Transport Priority and Equilibrium Composition Effects in Liver Transplantation, SSRN 2026 (with Diao, Gao, Xiang).
- Search vs. Site Retargeting: A Holistic Look to Retargeting, J. Business Research 2026 (with Narasimhan, Turut).
- Ad Intensity Policies and Content Provision on Revenue-Sharing Content Platforms, JMR 2026 (with Wei, Tian).
- Content Exclusivity on Advertising Revenue-Sharing Platforms, ISR 2026 (with Wei, Wei, Tian).
- Information Sharing and Product Co-creation on Crowdsourcing Platform, EJOR 2025 (with Shi).
- Effects of LLM Agent Capability and Capability Gradients on the Bullwhip Effect in the Supply Chain, SSRN 5266281, 2025 (with K. Jin, L. Tian). His only LLM paper among his 2023–2026 works on the profile. It studies LLM agents as decision makers in a supply chain.
- Effects of Consumers' Context-Dependent Preferences on Product Bundling, POM 2023 (with Yin, Zhou).

## Abstracts read (paraphrased from Google Scholar, checked 2026-12-06)
### Jin, Jiang & Tian (2025), Effects of LLM Agent Capability and Capability Gradients on the Bullwhip Effect in the Supply Chain, SSRN 5266281
Scholar page: https://scholar.google.com/citations?view_op=view_citation&hl=en&user=OISnRksAAAAJ&citation_for_view=OISnRksAAAAJ:vV6vV6tmYwMC
- Setup: GPT-3.5, GPT-4 and DeepSeek-R1 act as agents in the Beer Game supply-chain simulation, in three settings: the standard game, information sharing, and vendor-managed inventory.
- Findings: more capable agents reduce the bullwhip effect and total cost. GPT-4 cuts the bullwhip effect by 58% and cost by 24% compared with GPT-3.5; DeepSeek-R1 cuts them by 44% and 18%.
- Information sharing and vendor-managed inventory both reduce the bullwhip effect. Information sharing depends on agent capability; vendor-managed inventory holds up across all models.
- The paper defines a "capability gradient": the gain from upgrading the agent in one role. Which role gains most depends on the setting.

### Jin, Jiang & Tian, AI Capability and Supply Chain Coordination: Differential Effects of Information Sharing and Vendor-Managed Inventory, Production and Operations Management 2024 (unverified)
- Google Scholar lists this only as a citation ([C]), with no link and no abstract, and Crossref has no record of it. The title matches the SSRN paper above, so it may be an earlier or later version. Cite the SSRN paper unless a published version is confirmed.

Search note: a Scholar search for his papers since 2020 with AI, LLM, algorithm or agent terms turned up only the Jin, Jiang & Tian work as AI or agent research.

## Fit
Weak to moderate. Almost all of his work is analytical (game-theory models of pricing, platforms and supply chains). The one link to our paper is the 2025 SSRN preprint on LLM agents as decision makers. That paper is about LLMs making firm decisions, not LLMs predicting human survey or conjoint choices. Scholar shows no work on conjoint, choice estimation, surveys or Bayesian methods. He is now cited once in the manuscript (Introduction, line 124).

## Conflict check
No shared papers or institution with the authors that we know of.
