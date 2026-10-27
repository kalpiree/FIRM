#!/usr/bin/env python3


from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
from pathlib import Path


RAW_BASE_URL = "https://raw.githubusercontent.com/kalpiree/FIRM/main/datasets"
DATASET_FILES = (
    "bookcrossing.csv",
    "gowalla.csv",
    "lastfm.csv",
    "movielens.csv",
    "steam.csv",
    "taobao.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or copy the raw datasets needed by preprocessing."
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=DATASET_FILES,
        help="Dataset filename to fetch. Repeat to select multiple datasets.",
    )
    parser.add_argument(
        "--dest",
        default="output",
        help="Destination directory for raw CSV files (default: output).",
    )
    parser.add_argument(
        "--local-mirror",
        default="datasets",
        help="Optional local mirror directory to copy from before downloading.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Ignore any local mirror and always download from GitHub.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination files if they already exist.",
    )
    return parser.parse_args()


def selected_datasets(args: argparse.Namespace) -> list[str]:
    return args.dataset or list(DATASET_FILES)


def copy_from_mirror(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def download_file(filename: str, dest: Path) -> None:
    url = f"{RAW_BASE_URL}/{filename}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url) as response, dest.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    except Exception:
        subprocess.run(
            ["curl", "-L", "--fail", "-o", str(dest), url],
            check=True,
        )


def main() -> None:
    args = parse_args()
    dest_root = Path(args.dest)
    mirror_root = Path(args.local_mirror)

    for filename in selected_datasets(args):
        dest_path = dest_root / filename
        mirror_path = mirror_root / filename

        if dest_path.exists() and not args.overwrite:
            print(f"skip {dest_path} (already exists)")
            continue

        if mirror_path.exists() and not args.force_download:
            copy_from_mirror(mirror_path, dest_path)
            print(f"copied {filename} from {mirror_path}")
            continue

        download_file(filename, dest_path)
        print(f"downloaded {filename} to {dest_path}")


if __name__ == "__main__":
    main()
