# 06 — `Vending choice` (`grummon2023_labels`)

Method: `pilot-eb-method.md`.

- **Data:** N = 7,943 respondents in 5 between-subject labeling arms (calorie-only control plus four label systems). Each respondent makes one beverage and one snack choice from 16 products. Each product type is its own regression g, P = 18.
- **Pilot sampling:** Stratified by arm: n/5 respondents per arm, so every labeling system is in the pilot.
- **n grid:** (10, 20, 50, 100, 200, 400). 10 (2 per arm) is the jackknife minimum, and every fit stays full rank in all 200 draws (seed 42).
