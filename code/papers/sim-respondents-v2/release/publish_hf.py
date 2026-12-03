"""Upload staged CHOICE-{0.8B,4B,9B} checkpoints to Hugging Face Hub via `HfApi().upload_folder`.

Defaults to creating and uploading to **private** repositories under `davoodwadi/choice-{0.8b,4b,9b}`
for double-blind review. Requires `--public` explicitly to make repositories public, and supports
optional `--tag v1.0` to pin a release git tag on each Hub repo.

Usage:
    # Preview what will be uploaded (no network writes)
    .venv-cu13/bin/python code/papers/sim-respondents-v2/release/publish_hf.py --dry-run

    # Upload all three models privately and tag v1.0
    .venv-cu13/bin/python code/papers/sim-respondents-v2/release/publish_hf.py --tag v1.0

    # Later, after acceptance, flip existing repos to public
    .venv-cu13/bin/python code/papers/sim-respondents-v2/release/publish_hf.py --flip-public-only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from huggingface_hub import HfApi

RELEASE_DIR = Path(__file__).resolve().parent
PAPER_DIR = RELEASE_DIR.parent
REPO_ROOT = PAPER_DIR.parents[2]
KEV_ROOT = REPO_ROOT / "code" / "kev"
DEFAULT_STAGING_ROOT = RELEASE_DIR / "staging"
DEFAULT_NAMESPACE = "davoodwadi"
DEFAULT_MODELS = ("choice-0.8b", "choice-4b", "choice-9b")
REQUIRED_FILES = (
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "head.pt",
    "tokenizer.json",
    "tokenizer_config.json",
)

if str(KEV_ROOT) not in sys.path:
    sys.path.insert(0, str(KEV_ROOT))


def validate_stage_dir(stage_dir: Path) -> list[Path]:
    """Fail fast if any required native `kev` checkpoint file is missing from a staged folder."""
    if not stage_dir.is_dir():
        raise FileNotFoundError(f"Missing staged checkpoint directory: {stage_dir}")
    missing = [name for name in REQUIRED_FILES if not (stage_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{stage_dir} is missing required files: {missing}")
    return sorted(p for p in stage_dir.iterdir() if p.is_file())


def publish_all(
    staging_root: Path,
    *,
    namespace: str,
    model_slugs: list[str],
    public: bool,
    tag: str | None,
    dry_run: bool,
    flip_public_only: bool,
    readme_only: bool,
) -> None:
    """Create/upload all requested CHOICE repos to Hugging Face Hub."""
    api = HfApi()

    if flip_public_only:
        if dry_run:
            for slug in model_slugs:
                print(f"[DRY RUN] Would flip {namespace}/{slug} to public")
            return
        whoami = api.whoami()
        print(f"Authenticated on Hugging Face as: {whoami.get('name', whoami.get('fullname', 'unknown'))}")
        for slug in model_slugs:
            repo_id = f"{namespace}/{slug}"
            api.update_repo_visibility(repo_id=repo_id, private=False, repo_type="model")
            print(f"Set {repo_id} visibility -> public")
        return

    if readme_only:
        for slug in model_slugs:
            readme_path = staging_root / slug / "README.md"
            if not readme_path.is_file():
                raise FileNotFoundError(f"Missing model card: {readme_path}")
        if dry_run:
            for slug in model_slugs:
                print(f"[DRY RUN] Would upload README.md to {namespace}/{slug}")
            return
        whoami = api.whoami()
        print(f"Authenticated on Hugging Face as: {whoami.get('name', whoami.get('fullname', 'unknown'))}")
        for slug in model_slugs:
            repo_id = f"{namespace}/{slug}"
            readme_path = staging_root / slug / "README.md"
            commit_info = api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Update {slug} README.md model card",
            )
            print(f"Updated {repo_id}/README.md -> {commit_info.commit_url}")
        return

    # Validate all staged directories locally before making any network calls
    staged_files: dict[str, list[Path]] = {}
    for slug in model_slugs:
        stage_dir = staging_root / slug
        staged_files[slug] = validate_stage_dir(stage_dir)

    if dry_run:
        visibility = "public" if public else "private"
        for slug, files in staged_files.items():
            total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
            print(f"[DRY RUN] {namespace}/{slug} ({visibility}, tag={tag or 'none'}, {total_mb:.1f} MB):")
            for path in files:
                print(f"  - {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
        return

    whoami = api.whoami()
    print(f"Authenticated on Hugging Face as: {whoami.get('name', whoami.get('fullname', 'unknown'))}")

    for slug in model_slugs:
        repo_id = f"{namespace}/{slug}"
        stage_dir = staging_root / slug

        api.create_repo(repo_id=repo_id, repo_type="model", private=not public, exist_ok=True)
        # Double-check visibility on pre-existing repos so we never accidentally push private models publicly
        if not public:
            info = api.repo_info(repo_id=repo_id, repo_type="model")
            if not info.private:
                raise RuntimeError(
                    f"Refusing to upload to {repo_id}: repo already exists as PUBLIC, but --public was not passed"
                )

        commit_msg = f"Release {slug} ({tag})" if tag else f"Upload {slug} checkpoint"
        commit_info = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(stage_dir),
            commit_message=commit_msg,
            delete_patterns="*",
        )
        print(f"Uploaded {repo_id} -> {commit_info.commit_url}")

        if tag:
            api.create_tag(repo_id=repo_id, tag=tag, repo_type="model", exist_ok=True)
            print(f"Tagged {repo_id} @ {tag}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload staged CHOICE checkpoints to Hugging Face Hub.")
    parser.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--public", action="store_true", help="Make repos public (default is private).")
    parser.add_argument("--tag", default=None, help="Optional git tag to create on each Hub repo (e.g., v1.0).")
    parser.add_argument("--dry-run", action="store_true", help="Validate staged files and print plan without uploading.")
    parser.add_argument(
        "--flip-public-only",
        action="store_true",
        help="Do not upload weights; only change existing repos from private to public.",
    )
    parser.add_argument(
        "--readme-only",
        action="store_true",
        help="Upload only staging/<model>/README.md without re-uploading weight files.",
    )
    args = parser.parse_args()
    publish_all(
        args.staging_root.resolve(),
        namespace=args.namespace,
        model_slugs=args.models,
        public=args.public,
        tag=args.tag,
        dry_run=args.dry_run,
        flip_public_only=args.flip_public_only,
        readme_only=args.readme_only,
    )


if __name__ == "__main__":
    main()
