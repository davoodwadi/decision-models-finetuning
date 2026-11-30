# Notebook 18: LoRA rank 32 / 64 / 128 / 256 at fixed alpha 128 and lr 5e-5

Purpose: choose the LoRA rank from `kriner2026` validation only (the four held-out test datasets stay unseen), under the fixed-alpha rule (each adapted layer adds (alpha / r) · B · A with alpha = 128 at every rank) and the best rank-64 learning rate.

## Runs compared

| LoRA rank | Run folder (`runs/lr-study/`) | Notebook | Steps completed |
|---|---|---|---|
| 32 | `kev-0.8b-lora32-alpha128-lr5e-5-drones-electricity-no-persona` | 17 | 4,125 |
| 64 | `kev-0.8b-lora64-lr5e5-drones-electricity-no-persona` | 13 | 3,072 (stopped early) |
| 128 | `kev-0.8b-lora128-alpha128-lr5e-5-drones-electricity-no-persona` | 12-lora128-lr5e-5 | 4,125 |
| 256 | `kev-0.8b-lora256-alpha128-lr5e-5-drones-electricity-no-persona` | 16 | 4,125 |

All are KEV-0.8B on `Drones + Electricity` with `No persona`, 3 epochs at sample size 40, onecycle schedule, seed 42. Section 2 stops unless each run has its expected rank, alpha 128 and lr 5e-5, and matches the rank-64 run in every other training setting (memory-only settings excepted). The rank-64 run was saved before `lora_rank` / `lora_alpha` were config fields; its rank comes from `run_metadata` and its alpha is 2 × 64 = 128, the rule it trained under.

## How the comparison is made

- Section 3: each run's best value and step per metric over all the steps it completed. Rank 64 stopped at step 3,072, so this table gives the other ranks 1,053 more steps to find their best.
- Section 4: the same, restricted to steps 0–3,072, which every run reached. Same schedule, so the same learning rate at each of these steps: this is the like-for-like table.
- Section 5: rolling training CE and the three `kriner2026` validation metrics (`ce`, `beta_mse`, `norm_beta_mse`) over each run's full range; a dashed black line marks step 3,072.
- Reads only CSVs and `run.json` (CPU, no model). No held-out test comparison: none of these runs has `test_best/`.

## What differs besides rank

The runs share the learning rate and the per-step update scale, not the starting model: the shipped kev adapter (rank 16, alpha 32) is copied into the first 16 directions, so at alpha 128 it acts at 2× its shipped strength at rank 32, 1× at rank 64, 0.5× at rank 128 and 0.25× at rank 256. One model size, one training regime, one seed.
