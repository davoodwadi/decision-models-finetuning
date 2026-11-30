# Public data standardization pipeline for sim-respondents-v2

This folder plans and holds the standalone open-source release for the choice-data standardization pipeline used in the sim-respondents-v2 manuscript. The release packages the schema, covariate harmonization rules, verbatim stimulus reconstructors, audited question metadata, and validation suite that convert publicly archived choice studies into a uniform format for decision-model choice training and econometric evaluation. No third-party respondent microdata, derived Parquet tables, or publisher PDFs are redistributed. Users download the original public replication archives from their respective repositories and run a single local build command to reproduce every training, validation, and held-out test dataset bit for bit.

## Planned folder structure

The directory tree below shows the complete layout targeted for public release (as a standalone GitHub repository and archival Zenodo snapshot, with an anonymized mirror prepared for double-blind review).

```text
sim-respondents-v2-data/
  .gitignore                    # Blocks raw archives, derived Parquet microdata, PDFs, and audit UI scratch files
  README.md                     # Quickstart, schema overview, and citation instructions
  LICENSE                       # MIT license for pipeline code and curated metadata
  CITATION.cff                  # Machine-readable citation metadata
  pyproject.toml                # CPU-only package config (pandas, pyarrow, pyyaml, openpyxl; no torch/CUDA)
  sources.yaml                  # Archive manifest: citations, DOIs/URLs, raw filenames, SHA-256 checksums, expected counts
  docs/
    schema.md                   # Output Parquet column specification, types, invariants, and toy example row
    harmonization.md            # Cross-study covariate harmonization rules and fail-fast validation contract
    adding-a-dataset.md         # Guide for researchers adapting a new public or proprietary choice study
  src/
    choice_data/
      __init__.py               # Public Python API for loading standardized Parquet files and metadata
      cli.py                    # CLI: `choice-data verify-raw`, `choice-data build`, `choice-data verify-out`
      schema.py                 # Output table validation, one-hot encoding, and PII-column guardrails
      persona_spec.yaml         # Single source of truth for canonical covariate names, levels, aliases, and overrides
      persona_spec.py           # Fail-fast YAML loader and DataFrame standardizer
      persona_loaders.py        # Per-dataset raw covariate extractors (scoped strictly to the 9 released datasets)
      option_labels.py          # Shared Stata value-label formatting helpers
      adapters.py               # Thin model-agnostic adapters (KEV prompt view, Hugging Face / PyTorch dict records)
      datasets/
        __init__.py             # Dataset registry mapping canonical keys to builder modules
        wu2025/                 # Electricity (Wu et al. 2025)
          stimulus.py           # Verbatim stimulus and attribute-order reconstruction from raw archive
          build.py              # Parquet exporter and integrity assertions
          question_audit.csv    # Curated inclusion, type, and context metadata
          question_tags.json    # Question taxonomy tags
          DECISIONS.md          # Clean provenance and coding decision log
        berke2023/              # Drones (Berke et al. 2023)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        kriner2026/             # Flights (Goldfarb, Kriner et al. 2026)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        forsythe2023/           # EV adoption (Forsythe et al. 2023)
          stimulus.py
          build.py
          question_audit.csv
          DECISIONS.md
        grummon2025/            # Food labels (Grummon et al. 2025)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        covid/                  # Vaccines 2020 (Kreps et al. 2020)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        kantorowicz2026/        # Consumer rights (Kantorowicz-Reznichenko et al. 2026)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        magistro2025/           # AI & offshoring (Magistro et al. 2026)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
        kreps2021/              # Vaccines 2021 (Kreps et al. 2021)
          stimulus.py
          build.py
          question_audit.csv
          question_tags.json
          DECISIONS.md
  tests/
    test_persona_spec.py        # Schema integrity, alias resolution, and fail-fast error tests
    test_schema.py              # Output contract, one-hot matching, and PII-exclusion tests on synthetic fixtures
    test_cli.py                 # End-to-end build and checksum verification tests using mock archives
  raw/                          # Git-ignored local landing directory where users place downloaded public archives
    .gitkeep
  processed/                    # Git-ignored local output directory written by `choice-data build`
    .gitkeep
```

## Datasets covered by the release

The release is scoped strictly to the nine public discrete-choice datasets evaluated across Experiment 1 and Experiment 2 of sim-respondents-v2. Broader survey corpora developed elsewhere in the working repository (e.g., ISSP, WVS, HINTS, SHED, Twin-2K-500, and SubPOP) are intentionally excluded so the release mirrors the manuscript exactly.

| Dataset key | Paper label | Role in sim-respondents-v2 | $K$ | Respondents ($N$) | Choice tasks | Expected raw archive |
|---|---|---|---:|---:|---:|---|
| `wu2025` | Electricity (Wu et al. 2025) | Exp. 1 training dataset | 2 | 1,861 | 18,591 | `dataverse_files.zip` |
| `berke2023` | Drones (Berke et al. 2023) | Exp. 1 training dataset | 2 | 3,625 | 36,297 | `drones-consumer-privacy-master.zip` |
| `kriner2026` | Flights (Goldfarb, Kriner et al. 2026) | Exp. 1 validation dataset | 2 | 1,000 | 5,000 | `Goldfarb_etal_SAF_JCP_replication.dta` |
| `forsythe2023` | EV adoption (Forsythe et al. 2023) | Exp. 1 validation dataset | 3 | 1,626 | 24,390 | `DrivingElectrificationReplication-v1.0.2.zip` |
| `grummon2025` | Food labels (Grummon et al. 2025) | Exp. 1 held-out test dataset | 3 | 5,633 | 33,798 | `ParentFile_wide.csv` |
| `covid` | Vaccines 2020 (Kreps et al. 2020) | Exp. 1 held-out test dataset | 3 | 1,971 | 9,855 | `dataverse_files.zip` |
| `kantorowicz2026` | Consumer rights (Kantorowicz-Reznichenko et al. 2026) | Exp. 1 held-out test dataset | 2 | 2,242 | 26,823 | `dataverse_files.zip` |
| `magistro2025` | AI & offshoring (Magistro et al. 2026) | Exp. 1 held-out test dataset | 5 | 5,525 | 21,005 | `dataverse_files.zip` |
| `kreps2021` | Vaccines 2021 (Kreps et al. 2021) | Exp. 2 target dataset | 2 | 1,096 | 7,672 | `dataverse_files.zip` |

## Canonical output schema

Every dataset builder writes a standardized long-format Parquet table with one row per respondent choice task. Keeping the exported representation independent of any specific model library allows researchers to run choice training on decision models or load the exact same tasks into other frameworks.

| Column | Type | Description |
|---|---|---|
| `CASEID` | string | Globally unique respondent identifier prefixed with the dataset key (e.g., `wu2025_1042`) |
| `qid` | string | Globally unique question or task identifier (`<dataset>:<v>`) |
| `year` | int | Survey fielding or publication year |
| `v` | string | Within-dataset item or task group key (e.g., `plan_choice`, `vax_bin`) |
| `type` | string | Question response structure (`choice` or `score`) |
| `question` | string | Reconstructed participant-facing task context and question stem |
| `option_texts` | list of string | Ordered candidate option labels shown to the respondent (length $K_t$) |
| `option_descriptions` | list of string or null | Per-option attribute tables or profile text when options carry structured descriptions |
| `option_codes` | list of int | Integer codes matched one to one with `option_texts` |
| `answer_code` | int | Observed human choice code matching an entry in `option_codes` |
| `arm` | string or null | Experimental arm or between-subject condition label when applicable |
| `country` | string | Canonical respondent country from `persona_spec.yaml` |
| Harmonized covariate columns | string or null | Dataset-present canonical snake_case attributes validated strictly against `persona_spec.yaml` |

## What is excluded from the public release

To respect dataset licenses, copyright, and respondent privacy, four classes of files from the working repository are strictly excluded from the release and blocked via `.gitignore`. First, raw replication archives (e.g., `.zip`, `.dta`, `.csv`, and `.xlsx` files downloaded from Dataverse, OSF, or GitHub) are never committed; users download them directly from the upstream DOIs listed in `sources.yaml`. Second, processed Parquet files (`*_long.parquet`) are excluded because they still contain respondent-level microdata; they are recreated locally by the CLI. Third, published journal articles and supplementary PDFs are omitted to avoid copyright redistribution. Fourth, internal audit UI state files (`.audit_details.json` and `.question_audit.review_progress.json`) and working scratch notes are stripped, leaving only clean provenance logs in each dataset's `DECISIONS.md`. Any raw archive columns containing direct identifiers or geolocation fields (e.g., `IPAddress`, `LocationLatitude`, and `LocationLongitude` in `wu2025`) are dropped in memory on load and verified absent by automated schema checks.

## Implementation and release plan

Building the release from the existing working codebase requires five sequential steps. The first step is decoupling the data package from GPU and KEV runtime code by extracting pure Python schema, persona, and record utilities out of `code/data/base.py` so `pyproject.toml` depends only on lightweight CPU libraries (`pandas`, `pyarrow`, `pyyaml`, and `openpyxl`). The second step is copying and harmonizing the nine dataset modules from `code/data/` into `src/choice_data/datasets/`, replacing hardcoded relative paths with configurable `raw_dir` and `out_dir` arguments, pruning `persona_spec.yaml` and `persona_loaders.py` to the nine released datasets, and polishing every `DECISIONS.md` into concise, publication-grade provenance notes.

The third step is authoring `sources.yaml` and `cli.py` so a user can validate downloaded raw archive SHA-256 checksums, build all nine Parquet tables in one command, and run automated count assertions that verify exact agreement with the respondent and task counts reported in the manuscript. The fourth step is adding CPU-only unit tests in `tests/` using synthetic fixtures (with zero real microdata) and running a clean-room replication test from an empty folder to confirm every download instruction and build command succeeds without manual edits. The fifth step is preparing an anonymized copy (free of author names, affiliations, and local paths) for Marketing Science double-blind review, followed by publishing the non-anonymous GitHub repository and minting a permanent Zenodo DOI upon acceptance.

## Citation

If you use this standardization pipeline or its curated metadata in your research, please cite the accompanying preprint alongside the original public choice studies listed in `sources.yaml`.

```bibtex
@article{wadi2026training,
  title={Training decision models for simulating human respondents},
  author={Wadi, Davood and Ma, Yu},
  journal={arXiv preprint arXiv:2611.31613},
  year={2026}
}
```

## License

The standardization pipeline code, schemas, and curated metadata in this repository are released under the MIT License (see `LICENSE`). All underlying survey and choice microdata, as well as any verbatim survey text read from upstream replication archives, remain governed by the licenses and terms of use of their original authors and public repositories listed in `sources.yaml`.
