#!/usr/bin/env python3


from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


RUN_DIR_PATTERN = re.compile(r"^(?P<dataset>.+)_model(?P<model_id>\d+)_(?P<family>.+)$")
PHASE_FILE_PATTERN = re.compile(r"^phase\d+_eval_output\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy model prediction CSVs into datasets/<model>/<dataset>/model_<id>/."
    )
    parser.add_argument(
        "--source-root",
        nargs="+",
        default=["outputs", "fmlp_runs", "outputs_ncf", "caser_runs"],
        help="Directories to scan for per-model run folders.",
    )
    parser.add_argument(
        "--output-root",
        default="datasets",
        help="Root folder for CARE input files (default: datasets).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing phase CSVs in the CARE input folder.",
    )
    return parser.parse_args()


def canonical_family_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower())
    return cleaned.strip("_")


def canonical_dataset_name(name: str) -> str:
    if name.lower().endswith(".csv"):
        name = name[:-4]
    return name


def phase_files(run_dir: Path) -> list[Path]:
    return sorted(
        path for path in run_dir.iterdir() if path.is_file() and PHASE_FILE_PATTERN.match(path.name)
    )


def copy_run_dir(run_dir: Path, output_root: Path, overwrite: bool) -> tuple[Path, int] | None:
    match = RUN_DIR_PATTERN.match(run_dir.name)
    if not match:
        return None

    files = phase_files(run_dir)
    if not files:
        return None

    dataset = canonical_dataset_name(match.group("dataset"))
    family = canonical_family_name(match.group("family"))
    model_id = int(match.group("model_id"))

    dest_dir = output_root / family / dataset / f"model_{model_id}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src in files:
        dest = dest_dir / src.name
        if dest.exists() and not overwrite:
            continue
        shutil.copy2(src, dest)
        copied += 1

    return dest_dir, copied


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    prepared_any = False

    for root_name in args.source_root:
        root = Path(root_name)
        if not root.exists():
            continue

        for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            result = copy_run_dir(run_dir, output_root, overwrite=args.overwrite)
            if result is None:
                continue
            dest_dir, copied = result
            prepared_any = True
            print(f"prepared {dest_dir} from {run_dir} ({copied} files copied)")

    if not prepared_any:
        print("no model prediction folders were found")


if __name__ == "__main__":
    main()
