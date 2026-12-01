# 03 — `Vaccine incentives` (`kreps2021`)

Method: `pilot-eb-method.md`.

- **Data:** N = 1,096 respondents, 7 binary accept-or-reject tasks each, one regression, P = 16.
- **Pilot sampling:** No between-subject strata, so pilots are simple random samples.
- **n grid:** (6, 10, 15, 25, 36, 50, 100, 200). 6 is the smallest pilot whose own OLS fit and every leave-one-out fit stay full rank in all 200 draws (seed 42); n = 2 to 5 had at least one rank-deficient fit.
