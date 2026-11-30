# Experiment 1: training setup for the model-size and training-regime runs

Fixed setup for the KEV-0.8B, KEV-4B, and KEV-9B runs across the three training regimes. Only the model and the training data change between runs; every other setting below, including the validation interval, is identical. The LoRA rank (128) was chosen on `kriner2026` validation from the 0.8B rank sweep at fixed alpha (`notebooks/02-rank-selection/`, Notebook 18), and unseen-study transfer to `forsythe2023` was verified in Notebook 19 (same folder); the four held-out test datasets were never used.

## Fixed settings (all runs)

| Setting | Value |
|---|---|
| LoRA rank / alpha | 128 / 128 (scale `alpha / rank = 1`), on all attention, MLP, and Gated DeltaNet projections |
| LoRA initialization | shipped KEV adapter (rank 16) copied into the first 16 directions; the remaining 112 start with `lora_B = 0` |
| Trainable parameters | LoRA adapter + pointer decision head; backbone frozen in bf16 |
| Optimizer | AdamW, one parameter group (adapter and head share the learning rate) |
| Peak learning rate | 5e-5 |
| Learning-rate schedule | onecycle (PyTorch `OneCycleLR`): starts at `peak / 25 = 2e-6`, rises over the first 10% of steps to `5e-5`, then cosine decays to `2e-6 / 10^4 = 2e-10`; stretched to each run's total steps |
| Weight decay / gradient clip | 0.01 / 1.0 |
| Epochs | 3 (one epoch = one pass over every training choice task) |
| Sample size | 40 choice tasks per optimizer step, each step drawn from a single training dataset piece |
| Seed | 42 |
| Persona | none (no persona attributes, no country) |
| Decision-head temperature | 1.0 |
| Validation datasets | `kriner2026` (Flights, 2-option, 5,000 tasks) and full `forsythe2023` (EV adoption, 3-option Car and SUV, 24,390 tasks), evaluated synchronously on the same steps (plus step 0 and the final step) |
| Validation cadence | every 128 steps in every regime (plus step 0 and the final step). Each step is 40 choice tasks, so validation k always follows the same number of training samples (128 × 40 × k = 5,120 × k), and validation curves from different regimes line up on a samples-seen axis |
| Checkpoint selection | `best.pt` = lowest composite `val/ce_over_null`, the equal-weighted (50/50) average of chance-normalized cross-entropy across both validation datasets: `0.5 * (ce_kriner2026 / ln(2) + ce_forsythe2023 / ln(3))` |
| Memory-only settings | `micro_chunk` and gradient checkpointing auto-tuned per GPU at the start of each job (the faster setting that fits is kept; checkpointing on and off are both allowed for every model size); they do not change the gradients |

## Per model

| Model | Base checkpoint (pinned revision) | Shipped adapter used for the off-the-shelf comparison |
|---|---|---|
| KEV-0.8B | `jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f` (backbone `Qwen/Qwen3.5-0.8B-Base`) | rank 16, alpha 32 |
| KEV-4B | `jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52` (backbone `Qwen/Qwen3.5-4B-Base`) | rank 16, alpha 32 |
| KEV-9B | `jaredpalmer/kev-9b@db029f08b290afd9fee4aa4bbcd9ae48602d1eb0` (backbone `Qwen/Qwen3.5-9B-Base`) | rank 16, alpha 32 |

The off-the-shelf model is each shipped checkpoint evaluated exactly as published (its own rank and alpha, read from its `adapter_config.json`), not the training run's step 0.

## Per training regime

| Regime | Training datasets | Training choice tasks | Steps per epoch | Total steps (3 epochs) | Validation cadence (`eval_every`) | Total validation evaluations (incl. step 0 and final) |
|---|---|---|---|---|---|---|
| `electricity` | `wu2025` | 18,591 | 465 | 1,395 | every 128 steps | 12 (~3.6 per epoch) |
| `drones` | `berke2023` `delivery_choice_v0` to `v3` (each its own piece) | 36,297 | 910 | 2,730 | every 128 steps | 23 (~7.1 per epoch) |
| `drones_electricity` | `wu2025` + `berke2023` `v0` to `v3` | 54,888 | 1,375 | 4,125 | every 128 steps | 34 (~10.7 per epoch) |

Steps per epoch equal the sum over training pieces of `ceil(choice tasks / 40)`.

## Notebooks and run folders

| Model | `electricity` | `drones` | `drones_electricity` |
|---|---|---|---|
| KEV-0.8B | `0.8b/01-train-08b-electricity` | `0.8b/02-train-08b-drones` | `0.8b/03-train-08b-drones-electricity` |
| KEV-4B | `4b/01-train-4b-electricity` | `4b/02-train-4b-drones` | `4b/03-train-4b-drones-electricity` |
| KEV-9B | `9b/01-train-9b-electricity` | `9b/02-train-9b-drones` | `9b/03-train-9b-drones-electricity` |

Notebooks are under `notebooks/03-size-regime/`. Each writes its run to `runs/model-size-regime/kev-<size>-<regime>` (for example `kev-4b-drones-electricity`), with `best.pt`, `last.pt`, the validation history, and the held-out results in `test_best/`. `0.8b/02-train-08b-drones` keeps `NOTEBOOK_NAME = "20-train-08b-drones"`, the name recorded in its finished run.

## Evaluation

Validation for checkpoint selection uses all respondents from `kriner2026` (2-option airline flights, 5,000 tasks, 12 regression slopes) and full `forsythe2023` (3-option electric-vehicle adoption covering both Car and SUV segments, 24,390 tasks, 46 regression slopes), evaluated synchronously on the same steps. Combining the two datasets through equal-weighted chance-normalized cross-entropy, $\frac{1}{2}(\mathrm{CE}_{\mathrm{kriner2026}} / \ln 2 + \mathrm{CE}_{\mathrm{forsythe2023}} / \ln 3)$, removes the 2-option versus 3-option entropy scale mismatch ($\ln 2 \approx 0.6931$ versus $\ln 3 \approx 1.0986$), avoids weighting by task count (which would give `forsythe2023` 83% weight), and keeps the selection scale fixed across all model sizes without depending on off-the-shelf step-0 performance. All three primary metrics (`ce`, `beta_mse`, and `norm_beta_mse`) plus diagnostics are logged on both validation datasets at every evaluation step.

Held-out test evaluation uses `grummon2025`, `kantorowicz2026`, `magistro2025`, and `covid`. These four held-out test datasets never enter training or checkpoint selection and are evaluated once on `best.pt` and once on the off-the-shelf model.

## Open decision

The learning rate (`5e-5`) was calibrated on KEV-0.8B with `drones_electricity` only. Whether it suits KEV-4B and KEV-9B is an assumption that has not yet been checked. In addition, Notebook 19 showed that on KEV-0.8B the `kriner2026`-selected rank-32 checkpoint achieved slightly lower `forsythe2023` cross-entropy and normalized part-worth MSE than rank 128, so re-checking rank under the synchronized composite validation rule remains optional if desired.
