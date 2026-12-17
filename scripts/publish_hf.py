# ruff: noqa: INP001
"""Publish ManifoldDiff's 3D Atlas (HF Static Space) and L4 Parquet studies (HF Dataset).

Usage:
    # 1. Authenticate once (zero secrets stored in repo):
    uvx --from huggingface_hub hf auth login

    # 2. Preview staged Space & Dataset payloads locally:
    uv run --with huggingface_hub python scripts/publish_hf.py --dry-run

    # 3. Publish both to Hugging Face Hub ($0 Static Space + Dataset):
    uv run --with huggingface_hub python scripts/publish_hf.py
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIST_DIR = REPO_ROOT / "ui" / "dist"
ATLAS_DATA_DIR = REPO_ROOT / "ui" / "public" / "data"
SPACE_README_PATH = REPO_ROOT / "docs" / "hf" / "SPACE_README.md"
DATASET_README_PATH = REPO_ROOT / "docs" / "hf" / "DATASET_README.md"


def stage_space_bundle(dest: Path) -> int:
    if not (UI_DIST_DIR / "index.html").exists():
        msg = f"Missing built UI bundle at {UI_DIST_DIR}. Run `cd ui && npm run build` first."
        raise FileNotFoundError(msg)
    shutil.copytree(UI_DIST_DIR, dest, dirs_exist_ok=True)
    cf_headers = dest / "_headers"
    if cf_headers.exists():
        cf_headers.unlink()
    shutil.copy2(SPACE_README_PATH, dest / "README.md")
    return sum(1 for p in dest.rglob("*") if p.is_file())


def stage_dataset_bundle(dest: Path) -> int:
    if not (ATLAS_DATA_DIR / "manifest.json").exists():
        msg = f"Missing Atlas data at {ATLAS_DATA_DIR}."
        raise FileNotFoundError(msg)
    shutil.copytree(ATLAS_DATA_DIR, dest, dirs_exist_ok=True)
    shutil.copy2(DATASET_README_PATH, dest / "README.md")
    return sum(1 for p in dest.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish ManifoldDiff to Hugging Face Hub.")
    parser.add_argument("--namespace", default="sashwat2212", help="HF username or org.")
    parser.add_argument("--space-name", default="manifolddiff-atlas", help="HF Static Space name.")
    parser.add_argument(
        "--dataset-name", default="manifolddiff-atlas-data", help="HF Dataset name."
    )
    parser.add_argument("--dry-run", action="store_true", help="Stage bundles locally only.")
    args = parser.parse_args()

    space_repo = f"{args.namespace}/{args.space_name}"
    dataset_repo = f"{args.namespace}/{args.dataset_name}"

    with tempfile.TemporaryDirectory(prefix="manifolddiff-hf-") as tmp:
        tmp_path = Path(tmp)
        space_dir = tmp_path / "space"
        dataset_dir = tmp_path / "dataset"

        space_files = stage_space_bundle(space_dir)
        dataset_files = stage_dataset_bundle(dataset_dir)
        print(f"Staged Space ({space_repo}): {space_files} files")
        print(f"Staged Dataset ({dataset_repo}): {dataset_files} files")

        if args.dry_run:
            print("Dry run complete — zero network uploads performed.")
            return

        hf_hub: Any = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi()
        api.create_repo(
            repo_id=space_repo,
            repo_type="space",
            space_sdk="static",
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=space_repo,
            repo_type="space",
            commit_message="Publish ManifoldDiff 3D Model Geometry Atlas",
        )
        print(f"Published Space: https://huggingface.co/spaces/{space_repo}")

        api.create_repo(
            repo_id=dataset_repo,
            repo_type="dataset",
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(dataset_dir),
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message="Publish 6 SHA-256 verified NVIDIA L4 MSA studies",
        )
        print(f"Published Dataset: https://huggingface.co/datasets/{dataset_repo}")


if __name__ == "__main__":
    main()
