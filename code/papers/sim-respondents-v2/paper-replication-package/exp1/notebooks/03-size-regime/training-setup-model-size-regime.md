# Experiment 1: training configuration of the model-size and training-regime runs

This document describes the configuration of the nine main runs, in which each of KEV-0.8B, KEV-4B, and KEV-9B is trained under three training regimes. Only the base model and the training data vary across runs, and all other settings listed below are identical. The LoRA rank of 128 was selected on the validation datasets by comparing several ranks on KEV-0.8B, and the test datasets were not consulted in this choice.

## Settings common to all runs

| Setting | Value |
|---|---|
| LoRA rank and alpha | Rank 128 and alpha 128, which yields a scaling factor of `alpha / rank = 1`. Adapters are applied to all attention, MLP, and Gated DeltaNet projections. |
| LoRA initialization | The published KEV adapter (rank 16) is copied into the first 16 directions, and the remaining 112 directions are initialized with `lora_B = 0`. |
| Trainable parameters | The LoRA adapter and the pointer decision head. The backbone is kept frozen in bfloat16 precision. |
| Optimizer | AdamW with a single parameter group, so that the adapter and the decision head share the same learning rate. |
| Peak learning rate | 5e-5 |
| Learning-rate schedule | One-cycle schedule (PyTorch `OneCycleLR`). The learning rate starts at `peak / 25 = 2e-6`, increases to `5e-5` over the first 10% of steps, and then follows a cosine decay to `2e-6 / 10^4 = 2e-10`. The schedule is scaled to the total number of steps of each run. |
| Weight decay and gradient clipping | Weight decay of 0.01 and a gradient-norm limit of 1.0. |
| Epochs | Three, where one epoch is a single pass over every training choice task. |
| Batch composition | Each optimizer step uses 40 choice tasks, all drawn from a single piece of one training dataset. |
| Random seed | 42 |
| Respondent attributes | None. Neither respondent attributes nor the country are included in the input. |
| Decision-head temperature | 1.0 |
| Validation datasets | `kriner2026` (Flights, two options, 5,000 choice tasks) and the complete `forsythe2023` dataset (EV adoption, three options, car and SUV segments, 24,390 choice tasks). Both are evaluated at the same steps. |
| Validation interval | Every 128 steps in every regime, in addition to step 0 and the final step. Because each step contains 40 choice tasks, the k-th validation always follows 128 × 40 × k = 5,120 × k training choice tasks, so that validation curves from different regimes align on a common axis of training samples. |
| Checkpoint selection | The selected checkpoint (`best.pt`) minimizes the composite criterion `val/ce_over_null`, defined as the equally weighted average of chance-normalized cross-entropy over the two validation datasets, `0.5 * (ce_kriner2026 / ln(2) + ce_forsythe2023 / ln(3))`. |
| Memory settings | The micro-batch size (`micro_chunk`) and the use of gradient checkpointing are determined automatically for each GPU at the start of a job, and the fastest configuration that fits in memory is retained. These settings affect memory use and speed only and leave the gradients unchanged. |

## Base models

| Model | Base checkpoint (fixed revision) | Published adapter used for the off-the-shelf comparison |
|---|---|---|
| KEV-0.8B | `jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f` (backbone `Qwen/Qwen3.5-0.8B-Base`) | Rank 16, alpha 32 |
| KEV-4B | `jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52` (backbone `Qwen/Qwen3.5-4B-Base`) | Rank 16, alpha 32 |
| KEV-9B | `jaredpalmer/kev-9b@db029f08b290afd9fee4aa4bbcd9ae48602d1eb0` (backbone `Qwen/Qwen3.5-9B-Base`) | Rank 16, alpha 32 |

The off-the-shelf model is the published checkpoint evaluated as released, with the rank and alpha given in its `adapter_config.json`. It is therefore distinct from step 0 of a training run, at which the adapter has already been expanded to rank 128.

## Training regimes

| Regime | Training datasets | Training choice tasks | Steps per epoch | Total steps (three epochs) | Validation interval (`eval_every`) | Validation evaluations, including step 0 and the final step |
|---|---|---|---|---|---|---|
| `electricity` | `wu2025` | 18,591 | 465 | 1,395 | 128 steps | 12 (approximately 3.6 per epoch) |
| `drones` | `berke2023`, pieces `delivery_choice_v0` to `v3`, each treated as a separate piece | 36,297 | 910 | 2,730 | 128 steps | 23 (approximately 7.1 per epoch) |
| `drones_electricity` | `wu2025` and `berke2023` pieces `v0` to `v3` | 54,888 | 1,375 | 4,125 | 128 steps | 34 (approximately 10.7 per epoch) |

The number of steps per epoch equals the sum over training pieces of `ceil(choice tasks / 40)`.

## Notebooks and run folders

| Model | `electricity` | `drones` | `drones_electricity` |
|---|---|---|---|
| KEV-0.8B | `0.8b/01-train-08b-electricity` | `0.8b/02-train-08b-drones` | `0.8b/03-train-08b-drones-electricity` |
| KEV-4B | `4b/01-train-4b-electricity` | `4b/02-train-4b-drones` | `4b/03-train-4b-drones-electricity` |
| KEV-9B | `9b/01-train-9b-electricity` | `9b/02-train-9b-drones` | `9b/03-train-9b-drones-electricity` |

The notebooks are located in `notebooks/03-size-regime/`. Each notebook writes its run to `runs/model-size-regime/kev-<size>-<regime>` (for example, `kev-4b-drones-electricity`). The run folder contains the checkpoints `best.pt` and `last.pt`, the validation history, and the test-set results in `test_best/`. The run record of `0.8b/02-train-08b-drones` stores the notebook name `20-train-08b-drones`, and the notebook retains this name so that it remains consistent with the record.

## Evaluation

Checkpoint selection uses all respondents in `kriner2026` (two-option airline flight choices, 5,000 choice tasks, 12 regression coefficients) and in the complete `forsythe2023` dataset (three-option electric-vehicle adoption across the car and SUV segments, 24,390 choice tasks, 46 regression coefficients), both evaluated at the same steps. The two datasets are combined through the equally weighted average of chance-normalized cross-entropy, $\frac{1}{2}(\mathrm{CE}_{\mathrm{kriner2026}} / \ln 2 + \mathrm{CE}_{\mathrm{forsythe2023}} / \ln 3)$. Normalizing by the entropy of a uniform choice removes the difference in scale between two-option and three-option tasks ($\ln 2 \approx 0.6931$ compared with $\ln 3 \approx 1.0986$). Equal weighting avoids weighting by the number of tasks, which would assign 83% of the weight to `forsythe2023`, and it keeps the selection rule identical across model sizes. Cross-entropy and the part-worth errors are recorded for both validation datasets at every evaluation step.

The test evaluation uses `kantorowicz2026`, `magistro2025`, `kreps2021`, `covid`, `grummon2025`, and `grummon2023_labels`. These six datasets are never used for training or checkpoint selection. Each is evaluated once with the selected checkpoint (`best.pt`) and once with the off-the-shelf model.
