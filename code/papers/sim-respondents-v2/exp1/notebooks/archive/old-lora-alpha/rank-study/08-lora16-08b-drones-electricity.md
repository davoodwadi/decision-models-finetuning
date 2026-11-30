# Notebook 08: LoRA-rank ablation (rank 16 vs. 64)

Question: does KEV-0.8B trained on `Drones + Electricity` transfer better to the unseen test studies with LoRA rank 16 or rank 64?

## What is fixed

Everything in Notebooks 05–07 except the LoRA rank: base checkpoint `jaredpalmer/kev-0.8b@bf75a6a`, bf16 weights, head temperature 1.0, the `drones_electricity` training pieces (`wu2025` + `berke2023/delivery_choice_v0`–`v3`), sample size 40, 3 epochs (4,125 steps), `lr = 5e-6` onecycle, weight decay 0.01, grad clip 1.0, seed 42, `best.pt` chosen by minimum `kriner2026/ce` every 32 steps. Memory-only settings (`micro_chunk`, `gradient_checkpointing`) are auto-tuned per GPU, as in 05–07.

## What varies

- **LoRA rank 16 (this notebook):** the released `kev-0.8b` adapter is rank 16 (`lora_alpha = 32`), so it is loaded and trained as-is.
- **LoRA rank 64 (Notebooks 05–07):** the released rank-16 adapter is copied into the first 16 directions of a rank-64 adapter. The 48 extra directions start with `lora_B = 0`, and `lora_alpha = 2 × rank` keeps the scale `alpha / rank = 2`. Both ranks therefore start from the same model; rank 64 only adds trainable capacity.

## Persona regime

`PERSONA_REGIME = "none"` (decided 2026-11-29: at rank 64, No persona performed better than Shared persona; Full persona had not finished yet). The setting selects the matching rank-64 reference run:

| `PERSONA_REGIME` | Rank-16 run (this notebook) | Rank-64 reference |
|---|---|---|
| `"none"` | `runs/lora-rank-study/kev-0.8b-lora16-drones-electricity-no-persona` | Notebook 05 |
| `"shared"` | `runs/lora-rank-study/kev-0.8b-lora16-drones-electricity-shared-persona` | Notebook 06 |
| `"all"` | `runs/lora-rank-study/kev-0.8b-lora16-drones-electricity-full-persona` | Notebook 07 |

## Comparison

Sections 6–7 need the rank-64 reference run to be finished, with its `test_best/` already saved by its own notebook's held-out cell. A rank-64 `best.pt` cannot be loaded into this rank-16 model, so its held-out results are read from `test_best/`, not recomputed.
