# Experiment 1: choice training and evaluation on unseen studies

This folder contains the code, run records, and evaluation records of Experiment 1. In this experiment, a decision model is trained on respondent-level choices from one or two studies, a checkpoint is selected on two validation studies, and the selected model is then evaluated on six test studies that are used neither for training nor for checkpoint selection.

## Design

Three training regimes are considered. The `electricity` regime uses the electricity-plan study of Wu et al. (2025), denoted `wu2025`, with 18,591 choice tasks. The `drones` regime uses the drone-delivery study of Berke et al. (2023), denoted `berke2023`, which comprises four product pieces and 36,297 choice tasks. The `drones_electricity` regime pools both studies, for a total of 54,888 choice tasks. Each regime is trained on KEV-0.8B, KEV-4B, and KEV-9B, which yields the nine runs reported in the paper. The training objective is respondent-level cross-entropy, and the complete training configuration is documented in `notebooks/03-size-regime/training-setup-model-size-regime.md`.

The validation studies are `kriner2026` (airline flights, two options, 5,000 choice tasks) and `forsythe2023` (electric-vehicle adoption, three options, 24,390 choice tasks). Both are evaluated every 128 steps, at step 0, and at the final step. The selected checkpoint (`best.pt`) minimizes the equally weighted average of chance-normalized cross-entropy over the two studies, $\frac{1}{2}(\mathrm{CE}_{\mathrm{kriner2026}}/\ln 2 + \mathrm{CE}_{\mathrm{forsythe2023}}/\ln 3)$.

The test studies are `kantorowicz2026`, `magistro2025`, `kreps2021`, `covid`, `grummon2025`, and `grummon2023_labels`. Each test study is evaluated once with the selected checkpoint and once with the off-the-shelf model. None of the runs reported in the paper uses respondent attributes.

## Organization

| Path | Contents |
|---|---|
| `data/` | The dataset builders (`build_all.py`) and one folder per dataset containing `stimulus.py`, `__init__.py`, `question_audit.csv`, and `question_tags.json`. The file `SOURCES.md` lists the raw data to be downloaded. |
| `src/studies.py` | The registry of the ten datasets and their OLS specifications. |
| `src/ols.py` | Estimation of OLS part-worths and computation of the evaluation metrics (cross-entropy and part-worth error). |
| `src/config.py` | The training configuration and the definition of the three regimes. |
| `src/items.py`, `src/batching.py` | Tokenization of choice tasks and construction of mini-batches. |
| `src/trainer.py`, `src/model_state.py`, `src/memory_tune.py` | The training loop, the handling of trainable weights, and the selection of GPU memory settings, which do not affect the gradients. |
| `src/validation.py` | Evaluation on the validation studies during training. |
| `src/display.py`, `src/monitor.py` | Progress display and monitoring of training runs within the notebooks. |
| `src/runs.py` | Storage of run records (`run.json`, `steps.csv`, `val_history.csv`, `betas/`, `partworths/`, and the checkpoints). |
| `src/test_eval_cache.py`, `src/eval_plots.py` | Storage and retrieval of test-set evaluation records, and the plotting functions shared by the figures of the paper. |
| `src/cache.py` | A disk cache whose keys are derived from fingerprints of the data and the code. |
| `notebooks/03-size-regime/` | The training notebooks of the nine main runs. |
| `notebooks/05-evaluation/` | Evaluation of every checkpoint on the validation and test studies. |
| `notebooks/06-posthoc-diagnostics/` | The choice-distribution diagnostics underlying the corresponding figure. |
| `notebooks/07-release-model/` | The three release runs reported in Web Appendix E. |
| `runs/` | The run records of all twelve runs, without model weights. |
| `.cache/` | The stored evaluation records from which the table and figure notebooks read. |
| `tests/` | CPU unit tests. |

## Scaling of the LoRA adapter

The LoRA alpha is fixed at 128 for every adapter rank (`FIXED_LORA_ALPHA` in `src/config.py`), so that the adapter is scaled by `128 / rank`. Under AdamW, the magnitude of the weight update grows approximately linearly with the rank, and this scaling offsets that growth, which allows a single learning rate to be used across ranks. The runs reported in the paper use rank 128, for which the scaling factor equals one. Both the rank and alpha are recorded in each `run.json`.
