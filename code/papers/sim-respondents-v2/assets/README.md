# Manuscript-training assets (v2)

Each figure or table in `manuscript/sim-respondents-v2/manuscript-decision-model-training_marketing-science.qmd` is generated on CPU from the verified `exp1` evaluation cache and dataset pipeline.
Nothing is copied into `manuscript/sim-respondents-v2/`. The symlink `manuscript/sim-respondents-v2/manuscript-training-assets` points to this folder, and the manuscript reads `manuscript-training-assets/<path>` directly through it.

| Asset | Kind | Generator |
|---|---|---|
| `plot_style.py` | Shared visual style module (`lancet_emerald` preset) | Imported by every figure notebook and `../exp1/src/eval_plots.py` |
| `tbl-datasets.md` | Main table | `tbl-datasets.ipynb` |
| `fig-results-overall.{png,pdf}` | Main figure | `fig-results-overall.ipynb` |
| `fig-choice-distributions.png` | Main figure | `../exp1/notebooks/06-posthoc-diagnostics/03-plot-high-entropy-distributions.ipynb` |
| `tbl-results-mse.md` | Main table | `tbl-results-mse.ipynb` |
| `fig-exp2-pilot-eb.{png,pdf}` | Main figure (Experiment 2) | `exp2-pilot-eb-summary.ipynb` (reads `../exp2/results/`) |
| `apptbl-exp2-pilot-eb.md` | Web Appendix C table (Experiment 2) | `exp2-pilot-eb-summary.ipynb` (reads `../exp2/results/`) |
| `training-regimes/apptbl-hyperparameters.md` | Web Appendix B table | `training-regimes/apptbl-hyperparameters.ipynb` |
| `training-regimes/apptbl-checkpoint-selection.md` | Web Appendix B table | `training-regimes/apptbl-checkpoint-selection.ipynb` |
| `training-regimes/appfig-training-curves.{png,pdf}` | Web Appendix B figure | `training-regimes/appfig-training-curves.ipynb` |
| `training-regimes/appfig-validation-by-dataset.{png,pdf}` | Web Appendix B figure | `training-regimes/appfig-validation-by-dataset.ipynb` |
| `appendix-ols/appfig-*-slopes.{png,pdf}` (11 figures) | Web Appendix C figures | `appendix-ols/build-appendix-ols.ipynb` |
| `appendix-ols/apptbl-*-slopes.md` (8 tables) | Web Appendix C tables | `appendix-ols/build-appendix-ols.ipynb` |
| `release-models/apptbl-release-models.md` | Web Appendix E table | `release-models/apptbl-release-models.ipynb` |

Shared visual styling lives in `plot_style.py`; shared CPU plotting and cache-loading helpers live in `../exp1/src/eval_plots.py`.
TikZ diagrams (`fig_pipeline_v8.png` and `fig_input_vaccines.png`) live in `manuscript/sim-respondents-v2/diagrams-tikz/`.

## Running asset notebooks

Use `run_notebooks.py` to execute the asset notebooks on CPU (using the workspace `.venv-cu13` environment in parallel):

```bash
./run_notebooks.py                           # all 11 asset notebooks
./run_notebooks.py --figures                 # figure notebooks only
./run_notebooks.py --tables                  # table notebooks only
./run_notebooks.py fig-results-overall       # one or more notebooks by name
./run_notebooks.py --figures --render docx   # run figures, then render DOCX
./run_notebooks.py --list                    # inspect matching notebooks
```
