# Replication package plan (Marketing Science, anonymous OSF)

Status: built on 2026-12-05 in `paper-replication-package/` (this plan file sits outside it so it is not uploaded). The data folder ended up as `exp1/data/` (builders must sit next to the loaders), not a top-level `data/`.

## Proposed layout

```
replication-package/
  README.md                 what each folder is, how to run each tier, result→file map
  LICENSE                   our code (e.g. MIT); third-party licenses kept in place
  environment/              requirements.txt (pinned, from .venv-cu13), python version, CUDA note,
                            kev/ (bundled copy: upstream 2074cc4 + patch), install_kev.sh, kev-2074cc4.patch
  models/                   our kev_pointer.py and base.py
  data/
    build/                  raw→long-parquet standardizers (per-dataset __init__.py, stimulus.py,
                            question_audit.csv, question_tags.json, DECISIONS.md), persona_spec.*
    raw/                    empty; user downloads upstream files here (see SOURCES.md)
    SOURCES.md              per dataset: citation, archive URL/DOI, which raw files to download,
                            expected SHA-256 and row count of each built parquet
  exp1/
    src/ tests/             as in exp1/ today
    notebooks/              03-size-regime, 05-evaluation, 06-posthoc-diagnostics, 07-release-model
                            (+ 01-lr-calibration, 02-rank-selection if Web Appendix B cites them)
    runs/                   model-size-regime/* and release-model/* WITHOUT checkpoints/
                            (run.json, steps.csv, val_history.csv, best_validation.csv, betas/, partworths/, test_best/)
    cache/                  .cache/test_eval (0.5 MB) and .cache/posthoc_diagnostics parquets (no plots, ~a few MB)
  exp2/
    src/pilot_eb.py tests/ notebooks/ (01–06 + .md + pilot-eb-method.md) results/
  assets/                   all asset notebooks + run_notebooks.py + plot_style.py + generated figures/tables
  checkpoints/              README only: weights released after acceptance; where to place them in exp1/runs/*/checkpoints
```

Size without weights: well under 100 MB (run folders ~20 MB, data ~14 MB, code + notebooks ~25 MB).

## Reproduction tiers (state these in README.md)

| Tier | Hardware | Reproduces | Inputs |
|---|---|---|---|
| A | CPU, minutes (after downloading raw data) | Every table and figure in the main paper and Web Appendices; all of Experiment 2 | shipped `runs/*` (no weights), `cache/test_eval`, parquets built from `data/raw` |
| B | 1 GPU, hours | Test-set evaluations behind Tier A (`test_best/`, off-the-shelf caches) | checkpoints + base KEV weights |
| C | GPU cluster | Choice training of the 9 main runs and 3 release runs | data + base KEV weights |

A results map table in README.md lists each manuscript item (tbl-datasets, fig-results-overall, tbl-results-mse, fig-choice-distributions, fig-exp2-pilot-eb, every apptbl/appfig) → generating notebook → inputs. `assets/README.md` already has most of this.

## Leave out

`exp1/notebooks/archive`, `exp1/notebooks/04-monitoring`, `compute-canada-docs`, `exp1/cluster` (account paths; replace with a generic SLURM example if wanted), `exp1/notebooks/00-data`, `exp2/archive`, `exp2/old-notebooks`, `assets/palette-playground.ipynb`, persona-study / parity-check / lr-study / lora-rank-study runs (unless an appendix reports them), `.cache/persona_study` and the encodings `.pkl` caches (regenerable, 5 GB), `.pytest_cache`, `__pycache__`, raw source PDFs and papers of the cited studies, `release/publish_hf.py`.

## Anonymity work (must be done before upload)

1. Clear outputs of every shipped notebook, or re-run and scrub: most notebooks currently print `/home/dw/...` paths. Simplest: `jupyter nbconvert --clear-output` on all, and ship the generated figures/tables separately in `assets/`.
2. Replace absolute paths in code with paths relative to the package root.
3. Remove the author's name and HF username from `release/staging/*/README.md`, `release/export_hf_checkpoints.py`, and any `huggingface.co/<user>` link.
4. Strip git history (upload a fresh copy, not the repo) and check file metadata (docx/pdf author fields).
5. Final grep over the whole package for: name, surname, username, email, institution, cluster names, `/home/`, allocation account ids.

## Open decisions

**1. Where the model weights go. DECIDED (2026-12-05): no weights during review.** The review package supports Tier A only. Tiers B and C are documented in README.md (code and commands ship), but the checkpoints they need are released after acceptance. `checkpoints/README.md` says this and lists the 12 checkpoints that will be released (9 main runs, 3 release runs) with their run-folder names. The Hugging Face repos under the author's account must not be linked anywhere in the package. Follow-up for the user: the manuscript's Data and code availability paragraph says the checkpoints are released publicly; decide whether the review version should say "upon acceptance".

**2. Processed data vs. build-from-raw. DECIDED (2026-12-05): build code only.** No `*_long.parquet` and no raw upstream files ship. `data/processed/` is dropped from the layout; the builders write into it. `data/SOURCES.md` gives, per dataset, the citation, archive DOI/URL, the exact raw files to download, and where to put them under `data/raw/<dataset>/`. A single `data/build_all.py` (or one documented command per dataset) runs every builder. Consequence: Tier A now starts with "download raw files, run the builders", because Experiment 2 and the OLS appendix re-read the human data. The shipped run records and `cache/test_eval` still let the main tables and figures regenerate without the GPU. To let a user check their rebuild, SOURCES.md lists a SHA-256 and row count for each built parquet (computed from our current parquets; hashes and counts, not data).

**3. Vendored vs. pinned kev. DECIDED (2026-12-05): pin upstream; REVISED same day: bundle the copy.** The user chose to ship our kev copy (`environment/kev/`, 33 files + LICENSE + NOTICE.md, 0.7 MB) so the package does not depend on the upstream repo; `install_kev.sh` now installs that copy, and the patch stays as the record of our edits. Original reasoning below. Checked on 2026-12-05 against https://github.com/jaredpalmer/kev: our `code/kev/kev/*.py` equals upstream commit `2074cc44256200bb37540103fa4572901faa10f3` (2026-10-22) in 31 of 33 files. The other two carry local edits that the results depend on, and no later upstream commit touches either file:

   `kev/model.py` adds a `lora_alpha` argument (the paper fixes `lora_alpha = 128`; upstream hardcodes `2 * lora`).
   `kev/shared_prefix.py` pads the state prefix to length ≥ 2, avoiding a CUDA backward error when every state is empty.

   So the package ships `environment/kev-2074cc4.patch` (a diff of those two files only, generated from our copy) and `environment/install_kev.sh`, which clones upstream, checks out `2074cc4`, applies the patch, and runs `pip install -e`. `models/kev_pointer.py` and `models/base.py` are our own code and ship in the package. The upstream URL is not identifying (it is a third-party repo).

## Steps once decisions are made

1. Copy files into the layout above (script in scratchpad, not shipped).
2. Rewrite imports/paths so `exp1`, `exp2`, `assets` resolve inside the package.
3. Clear notebook outputs; anonymity grep.
4. User runs Tier A on CPU in a fresh venv from `environment/requirements.txt`, and confirms the regenerated tables match the manuscript.
5. Zip, upload to a private OSF project, create an anonymous view-only link, put the link in the manuscript's Data and code availability paragraph.
