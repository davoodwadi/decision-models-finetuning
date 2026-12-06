# Model weights

The model weights are not included in this package during the review process and will be released after its conclusion.

The twelve checkpoints are the selected checkpoints (`best.pt`) of the run folders listed below. Each checkpoint is to be placed at `exp1/runs/<group>/<run>/checkpoints/best.pt`, alongside the run record already included in the package.

| Group | Runs |
|---|---|
| `model-size-regime` (main text) | `kev-{0.8b,4b,9b}-electricity`, `kev-{0.8b,4b,9b}-drones`, `kev-{0.8b,4b,9b}-drones-electricity` |
| `release-model` (Web Appendix E) | `kev-0.8b-8train-2val`, `kev-4b-8train-2val`, `kev-9b-8train-2val` |

The off-the-shelf baselines are the public base models `jaredpalmer/kev-0.8b`, `jaredpalmer/kev-4b`, and `jaredpalmer/kev-9b` on Hugging Face, at the revisions recorded in each run's `run.json` (field `run_metadata.model.base`).
