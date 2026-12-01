# 02 — `AI & offshoring` (`magistro2025`)

Method: `pilot-eb-method.md`.

- **Data:** N = 5,525 respondents in 4 between-subject country × arm cells (US AI, US Offshoring, Canada AI, Canada Offshoring), each its own regression g, P = 48. The outcome is the 1–5 support score.
- **Pilot sampling:** Stratified by cell (regression g): n/4 respondents per cell.
- **n grid:** (36, 60, 100, 200, 400). 36 (9 per cell) is the smallest pilot whose own OLS fit and every leave-one-out fit stay full rank in all 200 draws (seed 42). Each cell's regression has 9 columns (intercept plus 8 slopes), and 120 + 198 + 339 respondents completed only 1, 2 or 3 of the 4 tasks. With 2 to 8 per cell, at least one draw had a rank-deficient fit.
