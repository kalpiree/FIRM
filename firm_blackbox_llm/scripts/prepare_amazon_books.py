#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
from pathlib import Path


BOOKS_5CORE_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
    "benchmark/5core/rating_only/Books.csv.gz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=BOOKS_5CORE_URL)
    parser.add_argument("--raw-dir", default="firm_blackbox_llm/data/raw/amazon_books")
    parser.add_argument("--output", default="FIRM/datasets/amazon_books.csv")
    parser.add_argument("--stats-output", default="firm_blackbox_llm/outputs/amazon_books_prepare_stats.json")
    parser.add_argument("--user-map-output", default="firm_blackbox_llm/outputs/amazon_books_user_map.csv")
    parser.add_argument("--item-map-output", default="firm_blackbox_llm/outputs/amazon_books_item_map.csv")
    parser.add_argument("--max-rows", type=int, default=None, help="Debug cap; omit for full dataset.")
    return parser.parse_args()


def download_if_needed(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"[amazon-books] raw exists: {target} ({target.stat().st_size:,} bytes)", flush=True)
        return
    print(f"[amazon-books] downloading {url}", flush=True)
    subprocess.run(
        ["curl", "-L", "--fail", "--continue-at", "-", "--output", str(target), url],
        check=True,
    )


def _write_map(path: Path, dense_col: str, raw_col: str, mapping: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([dense_col, raw_col])
        for raw_id, dense_id in sorted(mapping.items(), key=lambda pair: pair[1]):
            writer.writerow([dense_id, raw_id])


def prepare(
    raw_gz: Path,
    output: Path,
    stats_output: Path,
    user_map_output: Path,
    item_map_output: Path,
    max_rows: int | None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    user_map: dict[str, int] = {}
    item_map: dict[str, int] = {}
    rows = 0

    with gzip.open(raw_gz, "rt", encoding="utf-8", newline="") as src, output.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        required = {"user_id", "parent_asin", "timestamp"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {raw_gz}: {sorted(missing)}")

        writer = csv.writer(dst)
        writer.writerow(["user_idx", "item_idx", "timestamp"])
        for payload in reader:
            user_id = payload["user_id"]
            parent_asin = payload["parent_asin"]
            timestamp = payload["timestamp"]
            if not user_id or not parent_asin or not timestamp:
                continue
            if user_id not in user_map:
                user_map[user_id] = len(user_map)
            if parent_asin not in item_map:
                item_map[parent_asin] = len(item_map)
            writer.writerow([user_map[user_id], item_map[parent_asin], timestamp])
            rows += 1
            if rows % 1_000_000 == 0:
                print(
                    f"[amazon-books] rows={rows:,} users={len(user_map):,} items={len(item_map):,}",
                    flush=True,
                )
            if max_rows is not None and rows >= max_rows:
                break

    stats = {
        "source_url": BOOKS_5CORE_URL,
        "raw_gz": str(raw_gz),
        "output": str(output),
        "rows": rows,
        "users": len(user_map),
        "items": len(item_map),
        "user_map_output": str(user_map_output),
        "item_map_output": str(item_map_output),
        "max_rows": max_rows,
        "format": "user_idx,item_idx,timestamp",
    }
    _write_map(user_map_output, "user_idx", "user_id", user_map)
    _write_map(item_map_output, "item_idx", "parent_asin", item_map)
    stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    print(f"[amazon-books] wrote {output}", flush=True)


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    raw_gz = raw_dir / "Books.csv.gz"
    download_if_needed(args.url, raw_gz)
    prepare(
        raw_gz,
        Path(args.output),
        Path(args.stats_output),
        Path(args.user_map_output),
        Path(args.item_map_output),
        args.max_rows,
    )


if __name__ == "__main__":
    main()
