# Notebook 12: learning-rate test at LoRA rank 128 (lr 5e-5 vs. 5e-6)

Same notebook as 10 (LoRA rank 128, `Drones + Electricity`, `No persona`) with `PEAK_LEARNING_RATE = 5e-5`, ten times the 5e-6 used in Notebooks 05–11. Everything else is unchanged: same base checkpoint, data, sample size 40, 3 epochs (4,125 steps), onecycle schedule shape, weight decay 0.01, grad clip 1.0, seed 42, `best.pt` by minimum `kriner2026/ce` every 32 steps.

## Comparison

The rank-64 reference run (Notebook 05, lr 5e-6) is required for sections 6–7. Its config must match this notebook in every training setting except `lr` (listed in `SETTINGS_DIFFERENT_FROM_REFERENCE`), LoRA rank, and the memory-only settings; the notebook also checks the reference really used lr 5e-6. So this notebook compares two changes at once against rank 64 (rank 64 → 128 and lr 5e-6 → 5e-5). Notebook 10 (rank 128, lr 5e-6) is the same-rank comparison for isolating the learning-rate effect.

## Runs

| Run | Folder | Notebook |
|---|---|---|
| rank 128, lr 5e-5 | `runs/lr-study/kev-0.8b-lora128-lr5e-5-drones-electricity-no-persona` | 12 |
| rank 128, lr 5e-6 | `runs/lora-rank-study/kev-0.8b-lora128-drones-electricity-no-persona` | 10 |
| rank 64, lr 5e-6 (reference) | `runs/persona-study-pooled/kev-0.8b-drones-electricity-no-persona` | 05 |

First run on Narval (A100 40 GB). Memory settings are auto-tuned for whichever A100 or A100 slice the session gets.
