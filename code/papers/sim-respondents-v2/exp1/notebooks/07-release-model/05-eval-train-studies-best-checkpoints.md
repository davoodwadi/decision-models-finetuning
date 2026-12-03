# 05-eval-train-studies-best-checkpoints

This is a diagnostic, run on the GPU. It evaluates the best checkpoint (`checkpoints/best.pt`, selected on `val/ce_over_null`) of each of six runs on the full data of the 8 studies the release runs train on: `wu2025`, `berke2023`, `grummon2025`, `kantorowicz2026`, `magistro2025`, `covid`, `kreps2021` and `grummon2023_labels`.

The six runs:

- the release runs `runs/release-model/kev-{0.8b,4b,9b}-8train-2val`, which trained on all 8 studies;
- the paper runs `runs/model-size-regime/kev-{0.8b,4b,9b}-drones-electricity`, which trained only on `wu2025` and `berke2023`. The other 6 studies are their held-out test studies.

It uses the paper's evaluation pipeline (`src/test_eval_cache.py`) with the same budget (`MAX_QUESTIONS = 1024`, `MAX_CHARS = 1_000_000`). Each (run, study) result is cached under `<run>/test_best/by_dataset/<study>/` as soon as it finishes. Pairs already cached are not evaluated again, including the paper runs' test evaluations of the 6 studies they never trained on. Off-the-shelf models are excluded.

The CPU audit marks the 4B and 9B release runs `NOT_FINISHED` until their training ends. After that, pull them with their checkpoints (`cluster/pull.sh fir`, without `--no-checkpoints`) and re-run this notebook; only their pairs get scheduled.

Section 7 of `04-monitor-release-runs.ipynb` reads the cached results on the CPU.
