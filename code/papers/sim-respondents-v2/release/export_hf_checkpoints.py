"""Export finished 8-dataset CHOICE release checkpoints into native `kev` Hugging Face folders (CPU-only).

Converts `exp1/runs/release-model/kev-{0.8b,4b,9b}-8train-2val/checkpoints/best.pt` into self-contained
Hugging Face adapter directories under `staging/choice-{0.8b,4b,9b}/`:
  - `adapter_config.json` and `adapter_model.safetensors` (PEFT LoRA, r=128, alpha=128, dropout=0.05)
  - `head.pt` (native `kev.checkpoint.Meta` with pointer-head weights, base revision, and provenance)
  - tokenizer files copied from the corresponding shipped KEV snapshot
  - `README.md` (Hugging Face model card with exact training/validation provenance and quickstart)

Run on CPU:
    CUDA_VISIBLE_DEVICES="" .venv-cu13/bin/python code/papers/sim-respondents-v2/release/export_hf_checkpoints.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from safetensors.torch import load_file, save_file
import torch

RELEASE_DIR = Path(__file__).resolve().parent
PAPER_DIR = RELEASE_DIR.parent
EXP1_ROOT = PAPER_DIR / "exp1"
REPO_ROOT = PAPER_DIR.parents[2]
KEV_ROOT = REPO_ROOT / "code" / "kev"
RELEASE_RUNS_ROOT = EXP1_ROOT / "runs" / "release-model"
POOLED_RUNS_ROOT = EXP1_ROOT / "runs" / "model-size-regime"
SIGMA_CACHE_PATH = EXP1_ROOT / ".cache" / "test_eval" / "study_sigmas.json"
DEFAULT_STAGING_ROOT = RELEASE_DIR / "staging"

for import_root in (EXP1_ROOT, KEV_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from kev.checkpoint import Checkpoint, Meta, write_meta
from src.eval_plots import (
    DATASET_DISPLAY_LABELS,
    MANUSCRIPT_ROW_GROUPS,
    load_exp1_eval_bundle,
    load_study_sigmas,
)
from src.ols import centered_partworths_df
from src.studies import get_study

HF_NAMESPACE = "davoodwadi"
ARXIV_URL = "https://arxiv.org/abs/2611.31613"
ARXIV_ID = "2611.31613"
HF_PAPER_URL = f"https://huggingface.co/papers/{ARXIV_ID}"
HF_COLLECTION_URL = "https://huggingface.co/collections/davoodwadi/choice-decision-models-6b11ddb87d6ceedd5d080d80"
DATA_PIPELINE_URL = "https://github.com/davoodwadi/sim-respondents-data"
LICENSE_ID = "apache-2.0"
RELEASE_VERSION = "v1.0"
VALIDATION_DATASETS = ("kriner2026", "forsythe2023")
HELD_OUT_TEST_DATASETS = tuple(ds for group_name, ds_list in MANUSCRIPT_ROW_GROUPS if group_name == "Test" for ds in ds_list)

# Tokenizer files recognized by kev.publish.FILES
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)


@dataclass(frozen=True)
class ReleaseModelSpec:
    """Static mapping from one Experiment 1 release run to its Hugging Face repository."""

    size_slug: str
    run_dirname: str
    pooled_dirname: str
    choice_name: str
    kev_name: str
    repo_slug: str


MODEL_SPECS: tuple[ReleaseModelSpec, ...] = (
    ReleaseModelSpec(
        size_slug="0.8b",
        run_dirname="kev-0.8b-8train-2val",
        pooled_dirname="kev-0.8b-drones-electricity",
        choice_name="CHOICE-0.8B",
        kev_name="KEV-0.8B",
        repo_slug="choice-0.8b",
    ),
    ReleaseModelSpec(
        size_slug="4b",
        run_dirname="kev-4b-8train-2val",
        pooled_dirname="kev-4b-drones-electricity",
        choice_name="CHOICE-4B",
        kev_name="KEV-4B",
        repo_slug="choice-4b",
    ),
    ReleaseModelSpec(
        size_slug="9b",
        run_dirname="kev-9b-8train-2val",
        pooled_dirname="kev-9b-drones-electricity",
        choice_name="CHOICE-9B",
        kev_name="KEV-9B",
        repo_slug="choice-9b",
    ),
)

# Exact eight training datasets (169,927 choice tasks across 14 task variants), matching Table 1 of the paper
TRAINING_DATASETS_TABLE = """| Dataset | Citation | Options ($K$) | Respondents ($N$) | Tasks |
|:---|:---|---:|---:|---:|
| Electricity | Wu (2025) | 2 | 1,861 | 18,591 |
| Drones | Berke et al. (2023) | 2 | 3,625 | 36,297 |
| Consumer rights | Kantorowicz-Reznichenko et al. (2026) | 2 | 2,242 | 26,823 |
| AI & offshoring | Magistro et al. (2026) | 5 | 5,525 | 21,005 |
| Vaccine incentives | Kreps et al. (2021) | 2 | 1,096 | 7,672 |
| Vaccine attributes | Kreps et al. (2020) | 3 | 1,971 | 9,855 |
| Food labels | Grummon et al. (2025) | 3 | 5,633 | 33,798 |
| Vending choice | Grummon et al. (2023) | 16 | 7,943 | 15,886 |
| **Total** | **8 studies (14 task variants)** | **2 to 16** | **29,896** | **169,927** |"""


def compute_run_validation_metrics(
    run_dir: Path,
    sigmas: dict[str, dict[str, float]],
) -> dict[str, float | int]:
    """Read best-step validation nCE and y-standardized MSE_beta from a finished run folder."""
    run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run_info["status"] != "finished":
        raise RuntimeError(f"{run_dir.name} is not finished (status={run_info['status']!r})")

    summary = run_info["summary"]
    total_steps = int(summary["total_steps"])
    epochs = int(summary["epochs"])
    best_step = int(pd.read_csv(run_dir / "best_validation.csv")["step"].iloc[0])
    if best_step != int(summary["best_step"]):
        raise ValueError(f"{run_dir.name}: best_step mismatch ({best_step} vs {summary['best_step']})")

    val_history = pd.read_csv(run_dir / "val_history.csv")
    matched = val_history.loc[val_history["step"] == best_step]
    if len(matched) != 1:
        raise ValueError(f"{run_dir.name}: expected 1 val_history row at step {best_step}, got {len(matched)}")
    val_row = matched.iloc[0]

    betas_df = pd.read_csv(run_dir / "betas" / f"step_{best_step:06d}.csv")
    per_ds: dict[str, float] = {}
    for dataset_name in VALIDATION_DATASETS:
        sub_betas = betas_df.loc[betas_df["validator"] == dataset_name].drop(columns=["validator"]).set_index("term")
        if sub_betas.empty:
            raise ValueError(f"{run_dir.name}: missing beta rows for validator {dataset_name!r}")
        partworths = centered_partworths_df(
            sub_betas,
            get_study(dataset_name).attribute_specs,
            sigmas=sigmas[dataset_name],
            dataset_label=dataset_name,
        )
        per_ds[f"{dataset_name}_mse"] = float((partworths["diff_cohen_d"] ** 2).mean())
        per_ds[f"{dataset_name}_nce"] = float(val_row[f"{dataset_name}/ce_over_null"])

    comp_nce = float(val_row["val/ce_over_null"])
    expected_comp = 0.5 * (per_ds["kriner2026_nce"] + per_ds["forsythe2023_nce"])
    if abs(comp_nce - expected_comp) >= 1e-9:
        raise ValueError(f"{run_dir.name}: composite nCE {comp_nce} != average {expected_comp}")

    return {
        "best_step": best_step,
        "total_steps": total_steps,
        "epochs": epochs,
        "best_epoch": best_step / (total_steps / epochs),
        "comp_nce": comp_nce,
        "flights_nce": per_ds["kriner2026_nce"],
        "flights_mse": per_ds["kriner2026_mse"],
        "ev_nce": per_ds["forsythe2023_nce"],
        "ev_mse": per_ds["forsythe2023_mse"],
    }


def extract_adapter_and_head(
    best_ckpt_path: Path,
    shipped_ckpt: Checkpoint,
    *,
    expected_lora_rank: int,
    expected_head_dim: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Split `checkpoints/best.pt` into native PEFT safetensors weights and pointer-head state dict."""
    payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    trainable = payload["trainable"]
    best_step = int(payload["best"]["step"])

    shipped_adapter = load_file(Path(shipped_ckpt.path) / "adapter_model.safetensors")
    adapter_tensors: dict[str, torch.Tensor] = {}
    head_tensors: dict[str, torch.Tensor] = {}

    for raw_key, tensor in trainable.items():
        if raw_key.startswith("net.lm."):
            # Convert training PEFT key (`net.lm....lora_A.default.weight`) to save_pretrained format
            clean_key = raw_key.removeprefix("net.lm.").replace(".default.", ".")
            if clean_key in adapter_tensors:
                raise ValueError(f"Duplicate mapped adapter key: {clean_key}")
            adapter_tensors[clean_key] = tensor.detach().cpu().contiguous()
        elif raw_key.startswith("net.head."):
            clean_key = raw_key.removeprefix("net.head.")
            head_tensors[clean_key] = tensor.detach().cpu().contiguous()
        else:
            raise ValueError(f"Unexpected trainable key in {best_ckpt_path}: {raw_key!r}")

    # Verify exact 1-to-1 key alignment with the shipped KEV adapter and expected rank-128 shapes
    if set(adapter_tensors.keys()) != set(shipped_adapter.keys()):
        missing = sorted(set(shipped_adapter.keys()) - set(adapter_tensors.keys()))[:5]
        extra = sorted(set(adapter_tensors.keys()) - set(shipped_adapter.keys()))[:5]
        raise ValueError(f"Adapter key mismatch vs shipped KEV: missing={missing}, extra={extra}")

    for key, tensor in adapter_tensors.items():
        shipped_shape = tuple(shipped_adapter[key].shape)
        if ".lora_A." in key:
            expected_shape = (expected_lora_rank, shipped_shape[1])
        elif ".lora_B." in key:
            expected_shape = (shipped_shape[0], expected_lora_rank)
        else:
            raise ValueError(f"Unexpected non-LoRA adapter tensor: {key!r}")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"{key}: expected shape {expected_shape}, got {tuple(tensor.shape)}")

    expected_head_keys = set(shipped_ckpt.meta.head.keys())
    if set(head_tensors.keys()) != expected_head_keys:
        raise ValueError(f"Head keys {sorted(head_tensors)} != expected {sorted(expected_head_keys)}")
    for key, tensor in head_tensors.items():
        if tuple(tensor.shape) != tuple(shipped_ckpt.meta.head[key].shape):
            raise ValueError(f"head.{key}: shape {tuple(tensor.shape)} != {tuple(shipped_ckpt.meta.head[key].shape)}")
        if tensor.shape[0] != expected_head_dim:
            raise ValueError(f"head.{key}: leading dim {tensor.shape[0]} != {expected_head_dim}")

    return adapter_tensors, head_tensors, best_step


def build_unseen_benchmark_table(cache_indexed: pd.DataFrame) -> str:
    """Build the paper's 6-dataset unseen-study transfer benchmark table (Table 2) from cached evaluations."""
    lines = [
        "| Held-out test dataset | KEV-0.8B Off-the-shelf | KEV-0.8B Choice-trained | KEV-4B Off-the-shelf | KEV-4B Choice-trained | KEV-9B Off-the-shelf | KEV-9B Choice-trained |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    accum: dict[tuple[str, str, str], list[float]] = {}
    for ds in HELD_OUT_TEST_DATASETS:
        row_cells = [DATASET_DISPLAY_LABELS[ds]]
        for spec in MODEL_SPECS:
            for regime in ("off-the-shelf", "drones-electricity"):
                row = cache_indexed.loc[(spec.size_slug, ds, regime)]
                mse = float(row["zc_cohen_d_mse"])
                nce = float(row["ce_over_null"])
                accum.setdefault((spec.size_slug, regime, "mse"), []).append(mse)
                accum.setdefault((spec.size_slug, regime, "nce"), []).append(nce)
            ots_mse = accum[(spec.size_slug, "off-the-shelf", "mse")][-1]
            tr_mse = accum[(spec.size_slug, "drones-electricity", "mse")][-1]
            ots_nce = accum[(spec.size_slug, "off-the-shelf", "nce")][-1]
            tr_nce = accum[(spec.size_slug, "drones-electricity", "nce")][-1]
            row_cells.append(f"{ots_mse:.4f} ({ots_nce:.3f})")
            tr_mse_s = f"**{tr_mse:.4f}**" if tr_mse < ots_mse else f"{tr_mse:.4f}"
            tr_nce_s = f"**{tr_nce:.3f}**" if tr_nce < ots_nce else f"{tr_nce:.3f}"
            row_cells.append(f"{tr_mse_s} ({tr_nce_s})")
        lines.append("| " + " | ".join(row_cells) + " |")

    mean_cells = ["**Mean (6 test datasets)**"]
    for spec in MODEL_SPECS:
        ots_mse = sum(accum[(spec.size_slug, "off-the-shelf", "mse")]) / len(HELD_OUT_TEST_DATASETS)
        tr_mse = sum(accum[(spec.size_slug, "drones-electricity", "mse")]) / len(HELD_OUT_TEST_DATASETS)
        ots_nce = sum(accum[(spec.size_slug, "off-the-shelf", "nce")]) / len(HELD_OUT_TEST_DATASETS)
        tr_nce = sum(accum[(spec.size_slug, "drones-electricity", "nce")]) / len(HELD_OUT_TEST_DATASETS)
        mean_cells.append(f"{ots_mse:.4f} ({ots_nce:.3f})")
        mean_cells.append(f"**{tr_mse:.4f}** (**{tr_nce:.3f}**)")
    lines.append("| " + " | ".join(mean_cells) + " |")
    return "\n".join(lines)


def build_model_card(
    spec: ReleaseModelSpec,
    *,
    base_model: str,
    base_revision: str,
    init_kev_spec: str,
    metrics_by_size: dict[str, dict[str, dict[str, float | int]]],
    unseen_benchmark_md: str,
) -> str:
    """Render the Hugging Face README.md model card for one CHOICE checkpoint."""
    repo_id = f"{HF_NAMESPACE}/{spec.repo_slug}"
    own_rel = metrics_by_size[spec.size_slug]["release"]

    # Build full cross-scale validation summary table matching Web Appendix Table W12
    table_lines = [
        "| Model | Step | Epoch | Composite nCE | Flights nCE | Flights MSE_β | EV adoption nCE | EV adoption MSE_β |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row_spec in MODEL_SPECS:
        ots = metrics_by_size[row_spec.size_slug]["off_the_shelf"]
        pooled = metrics_by_size[row_spec.size_slug]["pooled"]
        rel = metrics_by_size[row_spec.size_slug]["release"]
        metric_cols = (("comp_nce", ".3f"), ("flights_nce", ".3f"), ("flights_mse", ".4f"), ("ev_nce", ".3f"), ("ev_mse", ".4f"))
        best_rounded = {
            col: min(f"{row[col]:{fmt}}" for row in (ots, pooled, rel))
            for col, fmt in metric_cols
        }

        def fmt_cells(row: dict[str, float | int]) -> str:
            parts = []
            for col, fmt in metric_cols:
                text = f"{row[col]:{fmt}}"
                parts.append(f"**{text}**" if text == best_rounded[col] else text)
            return " | ".join(parts)

        table_lines.append(f"| {row_spec.kev_name} (Off-the-shelf) | | | {fmt_cells(ots)} |")
        table_lines.append(
            f"| {row_spec.kev_name} (Drones + Electricity) | {int(pooled['best_step']):,} | "
            f"{pooled['best_epoch']:.2f} | {fmt_cells(pooled)} |"
        )
        name_cell = f"**{row_spec.choice_name} (8 datasets)**" if row_spec.size_slug == spec.size_slug else f"{row_spec.choice_name} (8 datasets)"
        table_lines.append(
            f"| {name_cell} | {int(rel['best_step']):,} | {rel['best_epoch']:.2f} | {fmt_cells(rel)} |"
        )
    validation_table_md = "\n".join(table_lines)

    return f"""---
license: {LICENSE_ID}
base_model: {base_model}
base_model_relation: adapter
library_name: peft
tags:
  - decision-model
  - choice-modeling
  - conjoint-analysis
  - discrete-choice
  - synthetic-respondents
  - marketing-science
  - kev
---

# {spec.choice_name}

**{spec.choice_name}** is an open-weight decision model for simulating human choices in conjoint surveys, discrete-choice experiments, and structured preference tasks, released alongside [*Training Decision Models for Simulating Human Respondents*]({ARXIV_URL}) (Wadi and Ma, 2026).

[Paper (arXiv)]({ARXIV_URL}) | [Hugging Face Paper]({HF_PAPER_URL}) | [CHOICE Collection]({HF_COLLECTION_URL}) | [Data Pipeline (GitHub)]({DATA_PIPELINE_URL})

It is initialized from `{init_kev_spec}` (Palmer, 2026), which wraps `{base_model}` (`{base_revision}`) with a query-key pointer readout, and choice-trained via respondent-level cross-entropy on **169,927 human choice tasks pooled across eight empirical studies** (14 single-task variants), holding out `Flights` and `EV adoption` strictly for validation checkpoint selection.

Unlike text-generating LLMs, {spec.choice_name} scores all presented options in a single forward pass and outputs exact conditional choice probabilities over arbitrary choice-set sizes without Monte Carlo sampling or safety refusals.

## Model family

- [`{HF_NAMESPACE}/choice-0.8b`](https://huggingface.co/{HF_NAMESPACE}/choice-0.8b) (initialized from `KEV-0.8B` / `Qwen/Qwen3.5-0.8B-Base`)
- [`{HF_NAMESPACE}/choice-4b`](https://huggingface.co/{HF_NAMESPACE}/choice-4b) (initialized from `KEV-4B` / `Qwen/Qwen3.5-4B-Base`)
- [`{HF_NAMESPACE}/choice-9b`](https://huggingface.co/{HF_NAMESPACE}/choice-9b) (initialized from `KEV-9B` / `Qwen/Qwen3.5-9B-Base`)

## Quickstart

{spec.choice_name} uses the native [`kev`](https://github.com/jaredpalmer/kev) adapter + pointer-head checkpoint format and loads directly on CUDA, CPU, or Apple Silicon (MLX). Install `kev` first:

```bash
pip install git+https://github.com/jaredpalmer/kev.git
```

Then load {spec.choice_name} and score any choice task:

```python
from kev.checkpoint import Checkpoint

tok, model = Checkpoint("{repo_id}").load("cuda")  # or "mps" / "cpu"

record = {{
    "state": "",
    "questions": [
        {{
            "instr": "Which flight would you choose?",
            "options": [
                "Airline: Delta | Fuel: Sustainable aviation fuel | Baggage: Checked bag + carry-on | Space: Extra legroom | Seat: Window | Price: $275",
                "Airline: Frontier | Fuel: Conventional jet fuel | Baggage: Personal item only | Space: Standard legroom | Seat: Middle | Price: $250",
            ],
            "label": None,
        }}
    ],
}}

encoded = model.encode(tok, record)
probs = model.probs(encoded)[0].tolist()
print(probs)  # exact choice probabilities summing to 1.0
```

## Architecture and training details

- **Backbone:** `{base_model}` (revision `{base_revision}`), loaded in `bfloat16`
- **Initialization:** `{init_kev_spec}`
- **Readout:** Query-key pointer head (`head_dim = 256`) over `<decide>` and option-end `</opt>` tokens
- **Adapter:** LoRA rank $r = 128$, scaling $\\alpha_{{\\mathrm{{LoRA}}}} = 128$ ($\\alpha_{{\\mathrm{{LoRA}}}} / r = 1$), dropout `0.05` across all attention, MLP, and Gated DeltaNet linear projections
- **Optimization:** AdamW ($\\beta_1 = 0.9$, $\\beta_2 = 0.999$, $\\epsilon = 10^{{-8}}$), peak learning rate $5 \\times 10^{{-5}}$, OneCycle cosine schedule (10% warmup, `div_factor=25`, `final_div_factor=1e4`), weight decay `0.01`, gradient-norm clipping `1.0`, mini-batches of up to 40 tasks from a single task variant, 3 epochs (12,765 steps), seed `42`
- **Selected checkpoint:** Step **{int(own_rel['best_step']):,}** (epoch **{own_rel['best_epoch']:.2f}**), selected by lowest equal-weight average validation chance-normalized cross-entropy (nCE) across `Flights` and `EV adoption` evaluated every 256 steps

## Training data and contamination notice

> **Important for benchmarking:** {spec.choice_name} is released as a downstream practitioner and research artifact and is **strictly separate** from the paper's main unseen-study evaluation (which trains only on `Electricity` and `Drones` and holds out the other six studies as unseen test datasets). **Do not evaluate {spec.choice_name} on any of the eight training datasets listed below as an unseen test dataset.**

{TRAINING_DATASETS_TABLE}

`Flights` (Goldfarb et al., 2026; $N = 1{{,}}000$, 5,000 tasks) and `EV adoption` (Forsythe et al., 2023; $N = 1{{,}}626$, 24,390 tasks) were excluded from training and used solely for checkpoint selection.

To reproduce the standardized choice tables from the upstream public archives without redistributing third-party microdata, see the open-source standardization pipeline at [`davoodwadi/sim-respondents-data`]({DATA_PIPELINE_URL}).

## Benchmarks

### Release-model validation diagnostics (`Flights` and `EV adoption`)

Because `Flights` and `EV adoption` govern checkpoint selection for the eight-dataset release models, the metrics below are validation-selected unseen-study diagnostics (matching Web Appendix Table W12 of the paper) rather than an independent held-out test evaluation:

{validation_table_md}

Lower nCE (chance-normalized cross-entropy; `1.000` = uniform guessing) and lower y-standardized $\\mathrm{{MSE}}_\\beta$ (squared part-worth error relative to full-sample human OLS estimates) indicate closer agreement with human choice behavior.

### Paper unseen-study transfer benchmark (6 held-out test datasets)

To evaluate strict unseen-study generalization without data overlap, the main paper (Table 2) trains only on `Drones + Electricity` and evaluates on six held-out test datasets never seen during training or validation. Each cell reports $\\mathrm{{MSE}}_\\beta$ (`nCE` in parentheses; lower is better):

{unseen_benchmark_md}

Across the six held-out test datasets, choice training reduces mean $\\mathrm{{MSE}}_\\beta$ by **3.8x** at 0.8B (`0.0214` to `0.0056`), **5.2x** at 4B (`0.0257` to `0.0050`), and **17.7x** at 9B (`0.0393` to `0.0022`). When combined with a small human pilot (36 to 50 respondents) via empirical Bayes shrinkage (Web Appendix Table W11), choice-trained models match the part-worth accuracy of **66 to 601** human respondents alone.

## Intended use and limitations

- **Intended use:** Exploratory pre-testing of conjoint and discrete-choice designs prior to human fieldwork, and post-inference adjustment (e.g., empirical Bayes shrinkage) combined with a small human pilot on a new target study.
- **Limitations:** Trained primarily on US online survey choice microdata without respondent demographic conditioning (`state` empty). Model-implied part-worths substantially reduce bias relative to off-the-shelf models but still contain residual attribute-level error and should be paired with human data when high-stakes empirical estimates are required.

## Citation

If you use {spec.choice_name}, please cite our paper:

```bibtex
@misc{{wadi2026training,
  title={{Training Decision Models for Simulating Human Respondents}},
  author={{Wadi, Davood and Ma, Yu}},
  year={{2026}},
  eprint={{{ARXIV_ID}}},
  archivePrefix={{arXiv}},
  url={{{ARXIV_URL}}}
}}
```
"""


def export_all(staging_root: Path) -> None:
    """Export all three CHOICE release checkpoints into `staging_root/choice-{0.8b,4b,9b}` on CPU."""
    if not SIGMA_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing study sigma cache: {SIGMA_CACHE_PATH}")

    sigmas = {ds: load_study_sigmas(ds, sigma_cache_path=SIGMA_CACHE_PATH) for ds in VALIDATION_DATASETS}
    all_eval_datasets = VALIDATION_DATASETS + HELD_OUT_TEST_DATASETS
    metrics_long_df, _, _ = load_exp1_eval_bundle(EXP1_ROOT, datasets=all_eval_datasets, require_complete=True)
    cache_indexed = metrics_long_df.set_index(["size_slug", "dataset", "regime_slug"])
    unseen_benchmark_md = build_unseen_benchmark_table(cache_indexed)

    # Compute exact metrics for all three scales up front so every model card shows the full Table W12 summary
    metrics_by_size: dict[str, dict[str, dict[str, float | int]]] = {}
    run_infos: dict[str, dict] = {}
    for spec in MODEL_SPECS:
        rel_dir = RELEASE_RUNS_ROOT / spec.run_dirname
        pooled_dir = POOLED_RUNS_ROOT / spec.pooled_dirname
        run_infos[spec.size_slug] = json.loads((rel_dir / "run.json").read_text(encoding="utf-8"))

        ots_f = cache_indexed.loc[(spec.size_slug, "kriner2026", "off-the-shelf")]
        ots_e = cache_indexed.loc[(spec.size_slug, "forsythe2023", "off-the-shelf")]
        metrics_by_size[spec.size_slug] = {
            "off_the_shelf": {
                "comp_nce": 0.5 * (float(ots_f["ce_over_null"]) + float(ots_e["ce_over_null"])),
                "flights_nce": float(ots_f["ce_over_null"]),
                "flights_mse": float(ots_f["zc_cohen_d_mse"]),
                "ev_nce": float(ots_e["ce_over_null"]),
                "ev_mse": float(ots_e["zc_cohen_d_mse"]),
            },
            "pooled": compute_run_validation_metrics(pooled_dir, sigmas),
            "release": compute_run_validation_metrics(rel_dir, sigmas),
        }

    # Verify all three release runs share identical optimization hyperparameters
    shared_keys = (
        "lora_rank",
        "lora_alpha",
        "lr",
        "lr_schedule",
        "weight_decay",
        "grad_clip",
        "epochs",
        "seed",
        "train_datasets",
        "eval_every_by_validator",
    )
    for key in shared_keys:
        distinct = {json.dumps(run_infos[s.size_slug]["identity"]["config"][key], sort_keys=True) for s in MODEL_SPECS}
        if len(distinct) != 1:
            raise ValueError(f"Release runs disagree on {key!r}: {distinct}")

    staging_root.mkdir(parents=True, exist_ok=True)
    for spec in MODEL_SPECS:
        rel_dir = RELEASE_RUNS_ROOT / spec.run_dirname
        run_info = run_infos[spec.size_slug]
        cfg = run_info["identity"]["config"]
        run_meta = run_info["identity"]["run_metadata"]
        rel_metrics = metrics_by_size[spec.size_slug]["release"]

        init_kev_spec = str(run_meta["model"]["base"])
        shipped_ckpt = Checkpoint(init_kev_spec)
        lora_rank = int(cfg["lora_rank"])
        lora_alpha = int(cfg["lora_alpha"])
        head_dim = int(shipped_ckpt.meta.head_dim)
        weights_dtype = str(run_meta["model"]["weights_dtype"])
        if weights_dtype != "bf16":
            raise ValueError(f"{spec.run_dirname}: expected weights_dtype='bf16', got {weights_dtype!r}")

        adapter_tensors, head_tensors, ckpt_best_step = extract_adapter_and_head(
            rel_dir / "checkpoints" / "best.pt",
            shipped_ckpt,
            expected_lora_rank=lora_rank,
            expected_head_dim=head_dim,
        )
        if ckpt_best_step != int(rel_metrics["best_step"]):
            raise ValueError(
                f"{spec.run_dirname}: best.pt holds step {ckpt_best_step}, expected {rel_metrics['best_step']}"
            )

        stage_dir = staging_root / spec.repo_slug
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True)

        # 1. Write adapter_config.json (matching shipped KEV PEFT config, updated to r=128, lora_alpha=128)
        shipped_adapter_cfg = json.loads((Path(shipped_ckpt.path) / "adapter_config.json").read_text(encoding="utf-8"))
        adapter_cfg = dict(shipped_adapter_cfg)
        adapter_cfg["r"] = lora_rank
        adapter_cfg["lora_alpha"] = lora_alpha
        adapter_cfg["task_type"] = "FEATURE_EXTRACTION"
        adapter_cfg["inference_mode"] = True
        (stage_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

        # 2. Write adapter_model.safetensors
        save_file(adapter_tensors, str(stage_dir / "adapter_model.safetensors"))

        # 3. Write native kev head.pt (Meta)
        out_meta = Meta(
            base=str(shipped_ckpt.meta.base),
            head=head_tensors,
            base_revision=shipped_ckpt.meta.base_revision,
            lora=lora_rank,
            head_dim=head_dim,
            option_isolation=bool(shipped_ckpt.meta.option_isolation),
            special_embeddings=bool(shipped_ckpt.meta.special_embeddings),
            weights_dtype=weights_dtype,
            temperature=1.0,
            holdout=list(VALIDATION_DATASETS),
            weights="lora",
            extra={
                "choice_model_name": spec.choice_name,
                "choice_release_version": RELEASE_VERSION,
                "init_from": init_kev_spec,
                "paper_arxiv": ARXIV_URL,
                "lora_alpha": lora_alpha,
                "train_datasets": list(cfg["train_datasets"]),
                "best_step": int(rel_metrics["best_step"]),
                "total_steps": int(rel_metrics["total_steps"]),
                "epochs": int(rel_metrics["epochs"]),
                "validation_metrics": {
                    "composite_nce": float(rel_metrics["comp_nce"]),
                    "flights_nce": float(rel_metrics["flights_nce"]),
                    "flights_mse_beta": float(rel_metrics["flights_mse"]),
                    "ev_adoption_nce": float(rel_metrics["ev_nce"]),
                    "ev_adoption_mse_beta": float(rel_metrics["ev_mse"]),
                },
            },
        )
        write_meta(str(stage_dir), out_meta)

        # 4. Copy tokenizer files from shipped KEV snapshot
        copied_tok_files = []
        for fname in TOKENIZER_FILES:
            src_file = Path(shipped_ckpt.path) / fname
            if src_file.is_file():
                shutil.copy2(src_file, stage_dir / fname)
                copied_tok_files.append(fname)
        if "tokenizer.json" not in copied_tok_files or "tokenizer_config.json" not in copied_tok_files:
            raise FileNotFoundError(f"{spec.choice_name}: missing required tokenizer files in {shipped_ckpt.path}")

        # 5. Render README.md model card
        card_text = build_model_card(
            spec,
            base_model=str(shipped_ckpt.meta.base),
            base_revision=str(shipped_ckpt.meta.base_revision),
            init_kev_spec=init_kev_spec,
            metrics_by_size=metrics_by_size,
            unseen_benchmark_md=unseen_benchmark_md,
        )
        (stage_dir / "README.md").write_text(card_text, encoding="utf-8")

        # 6. CPU-only structural verification through kev.checkpoint.Checkpoint
        verified = Checkpoint(str(stage_dir))
        if verified.full:
            raise RuntimeError(f"{stage_dir}: unexpectedly detected as full-weight checkpoint")
        if verified.meta.lora != lora_rank or verified.meta.weights_dtype != "bf16":
            raise RuntimeError(f"{stage_dir}: head.pt round-trip mismatch")
        if verified.adapter_config()["lora_alpha"] != lora_alpha or verified.adapter_config()["r"] != lora_rank:
            raise RuntimeError(f"{stage_dir}: adapter_config.json round-trip mismatch")

        size_mb = (stage_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
        print(
            f"Exported {spec.choice_name} -> {stage_dir} "
            f"({len(adapter_tensors)} LoRA tensors, {size_mb:.1f} MB safetensors, "
            f"step {rel_metrics['best_step']:,}, comp nCE={rel_metrics['comp_nce']:.3f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CHOICE-{0.8B,4B,9B} checkpoints into native kev HF format.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    args = parser.parse_args()
    export_all(args.staging_root.resolve())


if __name__ == "__main__":
    main()
