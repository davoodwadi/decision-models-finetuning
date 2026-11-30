# Notebook 11: LoRA-rank ablation (rank 256 vs. 64)

Same notebook as 10, with `LORA_RANK = 256`: a fourth rank, to see whether adapter capacity beyond 128 still helps. Also the first notebook set up to run on Fir (from `$SCRATCH`; see `cluster/paths.sh`).

## What is fixed

Everything in Notebooks 05, 08 and 10 except the LoRA rank: base checkpoint `jaredpalmer/kev-0.8b@bf75a6a`, bf16 weights, head temperature 1.0, `drones_electricity` training pieces, sample size 40, 3 epochs (4,125 steps), `lr = 5e-6` onecycle, weight decay 0.01, grad clip 1.0, seed 42, `best.pt` by minimum `kriner2026/ce` every 32 steps, `PERSONA_REGIME = "none"`. Memory-only settings are auto-tuned per GPU.

## Rank 256

The released `kev-0.8b` adapter (rank 16, `lora_alpha = 32`) is copied into the first 16 directions of a rank-256 adapter. The other 240 directions start with `lora_B = 0`, and `lora_alpha = 2 × rank` keeps `alpha / rank = 2`, so training starts from the same model as ranks 16, 64 and 128.

## Runs

| LoRA rank | Run folder | Notebook |
|---|---|---|
| 256 | `runs/lora-rank-study/kev-0.8b-lora256-drones-electricity-no-persona` | 11 |
| 128 | `runs/lora-rank-study/kev-0.8b-lora128-drones-electricity-no-persona` | 10 |
| 64 (reference) | `runs/persona-study-pooled/kev-0.8b-drones-electricity-no-persona` | 05 |
| 16 | `runs/lora-rank-study/kev-0.8b-lora16-drones-electricity-no-persona` | 08 |

Sections 6–7 compare against rank 64 as in Notebook 08 and need its finished run and `test_best/` on the machine running this notebook (copied to rorqual and Fir). Notebook 09 compares the ranks on validation only.
