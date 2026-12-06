# Manuscript tables and figures

Every table and figure of the manuscript is generated on a CPU from the evaluation records of Experiment 1, the results of Experiment 2, and the rebuilt datasets. The files generated in this folder are those included in the manuscript.

| File | Type | Generating notebook |
|---|---|---|
| `plot_style.py` | Shared visual style (colors, markers, and typography) | Imported by every figure notebook and by `../exp1/src/eval_plots.py` |
| `tbl-datasets.md` | Main-text table | `tbl-datasets.ipynb` |
| `fig-results-overall.{png,pdf}` | Main-text figure | `fig-results-overall.ipynb` |
| `fig-choice-distributions.png` | Main-text figure | `../exp1/notebooks/06-posthoc-diagnostics/03-plot-high-entropy-distributions.ipynb` |
| `tbl-results-mse.md` | Main-text table | `tbl-results-mse.ipynb` |
| `fig-exp2-pilot-eb.{png,pdf}` | Main-text figure (Experiment 2) | `exp2-pilot-eb-summary.ipynb`, which reads `../exp2/results/` |
| `apptbl-exp2-pilot-eb.md` | Web Appendix D table (Experiment 2) | `exp2-pilot-eb-summary.ipynb`, which reads `../exp2/results/` |
| `training-regimes/apptbl-hyperparameters.md` | Web Appendix B table | `training-regimes/apptbl-hyperparameters.ipynb` |
| `training-regimes/apptbl-checkpoint-selection.md` | Web Appendix B table | `training-regimes/apptbl-checkpoint-selection.ipynb` |
| `training-regimes/appfig-training-curves.{png,pdf}` | Web Appendix B figure | `training-regimes/appfig-training-curves.ipynb` |
| `training-regimes/appfig-validation-by-dataset.{png,pdf}` | Web Appendix B figure | `training-regimes/appfig-validation-by-dataset.ipynb` |
| `appendix-ols/appfig-*-slopes.{png,pdf}` (11 figures) | Web Appendix C figures | `appendix-ols/build-appendix-ols.ipynb` |
| `appendix-ols/apptbl-*-slopes.md` (8 tables) | Web Appendix C tables | `appendix-ols/build-appendix-ols.ipynb` |
| `release-models/apptbl-release-models.md` | Web Appendix E table | `release-models/apptbl-release-models.ipynb` |

The visual style shared by all figures is defined in `plot_style.py`, and the plotting and data-loading functions shared by the figure notebooks are defined in `../exp1/src/eval_plots.py`. The two schematic diagrams of the manuscript, which depict the overall pipeline and the serialization of a choice task, were drawn by hand and are therefore not part of this package.

## Execution

The script `run_notebooks.py` executes the asset notebooks on the CPU, in parallel, using the Python environment from which it is invoked. Its main options are illustrated below.

```bash
./run_notebooks.py
```

```bash
./run_notebooks.py --figures
```

```bash
./run_notebooks.py --tables
```

```bash
./run_notebooks.py fig-results-overall
```

```bash
./run_notebooks.py --list
```

The first command executes all eleven asset notebooks, the second and third execute only the figure or table notebooks, the fourth executes one or more notebooks selected by name, and the fifth lists the notebooks that match the given selection without executing them.
