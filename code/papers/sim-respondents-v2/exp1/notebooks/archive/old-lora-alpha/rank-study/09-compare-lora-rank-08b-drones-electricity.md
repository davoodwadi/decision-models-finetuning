# Notebook 09: LoRA rank 16 vs. 64 vs. 128 on `kriner2026` validation

Purpose: choose the LoRA rank for the 4B and 9B runs from validation data only, so the four held-out test datasets stay unseen.

## Runs compared

| LoRA rank | Run folder | Notebook |
|---|---|---|
| 16 | `runs/lora-rank-study/kev-0.8b-lora16-drones-electricity-no-persona` | 08 |
| 64 (reference) | `runs/persona-study-pooled/kev-0.8b-drones-electricity-no-persona` | 05 |
| 128 | `runs/lora-rank-study/kev-0.8b-lora128-drones-electricity-no-persona` | 10 |

All are KEV-0.8B on `Drones + Electricity` with `No persona`. Section 2 stops with an error unless every run matches the rank-64 reference in all training settings except LoRA rank and the memory-only settings (`micro_chunk`, `gradient_checkpointing`). A run folder that is not on this machine yet is reported and left out; the rank-64 reference is required.

## How the comparison is made

- Section 3: each run's best value and step per metric over all the steps it has completed. While runs are still training these ranges differ, so this table is not a like-for-like comparison.
- Section 4: the same, restricted to the steps every run has reached. All runs use the same 4,125-step onecycle schedule, so the learning rate is identical at each of these steps.
- Section 5: rolling training CE and the three `kriner2026` validation metrics (`ce`, `beta_mse`, `norm_beta_mse`) over each run's full completed range, on a 0–4,125 axis; a dashed black line marks the last step every run has reached.
- The notebook reads only CSVs and `run.json` (CPU, no model). Run `cluster/pull.sh rorqual` first to include the latest steps.

## Reading it

Higher ranks move further per step (same learning rate and `alpha / rank = 2`), so at the same step a lower rank can sit at an earlier point of the same trajectory. Comparing metrics at similar `ce`, not only at the same step, separates "slower" from "different".

## Limits

One model size (0.8B), one training regime, one seed. Carrying the chosen rank to 4B and 9B is an assumption, not a result of this comparison.
