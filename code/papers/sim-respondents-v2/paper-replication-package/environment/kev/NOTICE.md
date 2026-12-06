# Bundled kev library

This folder contains a copy of the `kev` decision-model library (https://github.com/jaredpalmer/kev), which is distributed under the Apache License 2.0 (`LICENSE`). The copy corresponds to the `kev/` package at upstream commit `2074cc44256200bb37540103fa4572901faa10f3`, in which two files were modified for this study.

| File | Modification |
|---|---|
| `kev/model.py` | Adds a `lora_alpha` argument to `DecisionModel.__init__`. The study fixes `lora_alpha = 128`, whereas the upstream code sets it to twice the rank. |
| `kev/shared_prefix.py` | Pads the shared state prefix to a length of at least two tokens, which prevents an error in the CUDA backward pass when the state is empty. |

The file `../kev-2074cc4.patch` contains the exact difference from the upstream commit. Only the `kev/` package and its `LICENSE` are included, and `pyproject.toml` is a minimal build file written for this package.
