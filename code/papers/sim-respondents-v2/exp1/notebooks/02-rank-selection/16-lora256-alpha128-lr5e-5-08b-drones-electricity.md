# Notebook 16: LoRA rank 256 vs. 64 at the best rank-64 learning rate

Equal-footing rank comparison under the fixed-alpha rule: rank 256 and rank 64, both with `lora_alpha = 128` and `lr = 5e-5` (the best rank-64 learning rate from Notebooks 12-lora64-lr1e5 to 15). LoRA rank is the only training setting that differs: section 2 stops unless the reference run matches in every other setting (memory-only settings excepted) and used lr 5e-5.

## Runs

| Run | Folder | Notebook |
|---|---|---|
| rank 256, alpha 128, lr 5e-5 | `runs/lr-study/kev-0.8b-lora256-alpha128-lr5e-5-drones-electricity-no-persona` | this notebook |
| rank 64, alpha 128, lr 5e-5 (reference) | `runs/lr-study/kev-0.8b-lora64-lr5e5-drones-electricity-no-persona` | 13 |

The folder name includes `alpha128` to keep fixed-alpha runs apart from any run trained under the old rule (alpha = 2 × rank).

## What still differs besides rank

Both runs start from the shipped kev-0.8b adapter (rank 16, alpha 32) copied into the first 16 directions. With alpha fixed at 128, that copy acts at the shipped strength at rank 64 (scale 2) but at a quarter of the shipped strength (scale 0.5) at rank 256, so the two runs share the learning rate and the per-step update scale, not the starting model. The off-the-shelf column is the shipped kev itself (rank 16, alpha 32; section 3b).

Sections 6–7 need the reference run finished, with its `test_best/`, on the machine running this notebook.

Together with Notebooks 12 (lora128-lr5e-5, rank 128) and 13 (rank 64), this completes the fixed-alpha rank sweep at lr 5e-5: ranks 32, 64, 128 and 256.
