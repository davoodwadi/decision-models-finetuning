# Replication package

This package contains the code, run records, and evaluation outputs that underlie every table and figure in the manuscript and its Web Appendices. It does not contain respondent data or model weights. The ten datasets used in the study are reconstructed from the public replication archives of their original authors, as documented in `exp1/data/SOURCES.md`. The choice-trained checkpoints will be released after the review process. In the meantime, every table and figure can be regenerated on a CPU from the run records included here, and the complete training and evaluation code that produced those records is provided.

## Organization

| Folder | Contents |
|---|---|
| `environment/` | Exact package versions (`requirements.txt`), the Python version (`python-version`), and a copy of the `kev` decision-model library in `kev/` together with its installation script `install_kev.sh`. The library corresponds to upstream commit `2074cc4` with two modifications, which are recorded in `kev-2074cc4.patch`. |
| `models/` | The pointer-model wrapper around `kev` that is used for training and evaluation. |
| `exp1/` | Experiment 1 (choice training and evaluation on unseen studies): source code, unit tests, dataset builders, notebooks, run records, and stored evaluation records. |
| `exp2/` | Experiment 2 (combination of a fixed model with a human pilot sample): the estimation module, unit tests, one notebook per test dataset, and results. |
| `assets/` | The notebooks that generate every table and figure of the manuscript, together with the generated files. |
| `checkpoints/` | A description of the model weights and their intended location. |

The files `exp1/README.md`, `exp2/README.md`, and `assets/README.md` describe each component in more detail.

## Software environment

The results reported in the paper were produced with Python 3.13.12 on Linux. The environment is created from the package root with the following four commands.

```bash
python3.13 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r environment/requirements.txt
```

```bash
bash environment/install_kev.sh
```

The file `requirements.txt` specifies the CUDA 13.2 build of PyTorch. On a machine without a GPU, the line `torch==2.13.0+cu132` should be replaced with `torch==2.13.0` before installation. The builder for the `kantorowicz2026` dataset additionally requires R, with `Rscript` available on the system path.

## Levels of reproduction

The package supports three levels of reproduction, which differ in the hardware they require.

| Level | Hardware | Results reproduced | Requirements |
|---|---|---|---|
| A | CPU | Every table and figure in the main text and the Web Appendices, and all of Experiment 2 | The raw data from the public archives |
| B | One GPU | The test-set evaluations stored in `exp1/runs/*/test_best/` and `exp1/.cache/test_eval/` | Level A, the trained checkpoints (to be released after review), and the public base models `jaredpalmer/kev-{0.8b,4b,9b}` on Hugging Face |
| C | GPU cluster | Choice training of the nine main runs and the three release runs | Level A and the public base models |

### Level A

The raw files listed in `exp1/data/SOURCES.md` are first downloaded and placed as described there. The datasets are then rebuilt, and the build script verifies that each rebuilt table is identical to the table used in the paper.

```bash
python exp1/data/build_all.py --check
```

The CPU unit tests are run next.

```bash
python -m pytest exp1/tests exp2/tests
```

The six Experiment 2 notebooks are then executed. Each notebook takes approximately one minute and writes its results to `exp2/results/`.

```bash
cd exp2/notebooks && for nb in 0*-pilot-eb.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Finally, every table and figure is regenerated from within `assets/`. The script executes the asset notebooks on the CPU and writes each output next to the notebook that produces it.

```bash
cd assets && ./run_notebooks.py
```

### Levels B and C

The notebook `exp1/notebooks/05-evaluation/01-eval-test-datasets.ipynb` evaluates every checkpoint on the validation and test datasets and writes the corresponding evaluation records. Pairs of checkpoint and dataset that already have a record are skipped, so a result is recomputed by deleting the run's `test_best/` folder or the folder `exp1/.cache/test_eval/`. The training notebooks for the nine main runs are located in `exp1/notebooks/03-size-regime/{0.8b,4b,9b}/`, and their common settings are documented in `training-setup-model-size-regime.md` in the same folder. The three release runs are located in `exp1/notebooks/07-release-model/`. Each training run writes its own folder under `exp1/runs/`, including the selected checkpoint `checkpoints/best.pt`, which the evaluation notebook subsequently reads.

## Correspondence between results and code

| Manuscript item | Generating notebook | Inputs |
|---|---|---|
| Table 1 (datasets) | `assets/tbl-datasets.ipynb` | Rebuilt datasets and `exp1/.cache/test_eval/` |
| Figure on part-worth error across datasets and training regimes | `assets/fig-results-overall.ipynb` | `exp1/runs/model-size-regime/*/test_best/` and `exp1/.cache/test_eval/` |
| Table 2 (part-worth error and normalized cross-entropy) | `assets/tbl-results-mse.ipynb` | As for the preceding figure |
| Figure on choice distributions | `exp1/notebooks/06-posthoc-diagnostics/03-plot-high-entropy-distributions.ipynb` | `exp1/.cache/posthoc_diagnostics/*.parquet`, written by notebooks 01 and 02 in the same folder (notebook 02 requires a GPU and the checkpoints) |
| Figure for Experiment 2 and the Web Appendix D table | `assets/exp2-pilot-eb-summary.ipynb` | `exp2/results/` |
| Web Appendix B tables and figures | `assets/training-regimes/*.ipynb` | `exp1/runs/model-size-regime/*` |
| Web Appendix C figures and tables | `assets/appendix-ols/build-appendix-ols.ipynb` | Rebuilt datasets and evaluation records |
| Web Appendix E table (release models) | `assets/release-models/apptbl-release-models.ipynb` | `exp1/runs/release-model/*` and `exp1/runs/model-size-regime/*` |

The two schematic diagrams in the manuscript, which depict the overall pipeline and the serialization of a choice task, were drawn by hand and are not generated from data.

## Additional notes

Each run record contains the training configuration, the training loss at every step, the validation history, the step of the selected checkpoint, and the OLS part-worths of every evaluation. Model weights are not included. The source-control commit recorded in each `run.json` has been redacted for anonymous review.

The file `exp1/data/persona_spec.yaml` defines respondent attributes for more data sources than the ten datasets included here. It is retained without modification because its SHA-256 hash is recorded in every run and evaluation record. None of the runs reported in the paper uses respondent attributes.

The code in this package is released under the MIT License (`LICENSE`), with the exception of `environment/kev/`, which retains its original license. The `kev` library is third-party software distributed under the Apache License 2.0. The folder `environment/kev/` redistributes its `kev/` package at upstream commit `2074cc4`, together with the two modifications made for this study, under the terms of that license, and `environment/kev/NOTICE.md` describes the modifications.
