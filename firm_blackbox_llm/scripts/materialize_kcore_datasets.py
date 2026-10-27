#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd


DATASETS = {
    "movielens1m": "FIRM/datasets/movielens.csv",
    "steam": "FIRM/datasets/steam.csv",
    "amazon_books": "FIRM/datasets/amazon_books.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=int, default=5)
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS))
    parser.add_argument("--output-dir", default="firm_blackbox_llm/data/kcore5")
    parser.add_argument("--stats-output", default="firm_blackbox_llm/outputs/kcore5_dataset_stats.json")
    parser.add_argument("--redensify", action="store_true", default=True)
    return parser.parse_args()


def iterative_k_core(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, int]:
    current = df
    iterations = 0
    while True:
        iterations += 1
        before = len(current)
        user_counts = current["user_idx"].value_counts(sort=False)
        item_counts = current["item_idx"].value_counts(sort=False)
        valid_users = user_counts.index[user_counts >= k]
        valid_items = item_counts.index[item_counts >= k]
        current = current[
            current["user_idx"].isin(valid_users)
            & current["item_idx"].isin(valid_items)
        ]
        if len(current) == before:
            return current.copy(), iterations


def _redensify(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    old_user = df["user_idx"].copy()
    old_item = df["item_idx"].copy()
    df["user_idx"], user_uniques = pd.factorize(df["user_idx"], sort=True)
    df["item_idx"], item_uniques = pd.factorize(df["item_idx"], sort=True)
    user_map = pd.DataFrame({"user_idx": range(len(user_uniques)), "old_user_idx": user_uniques})
    item_map = pd.DataFrame({"item_idx": range(len(item_uniques)), "old_item_idx": item_uniques})
    assert len(old_user) == len(df)
    assert len(old_item) == len(df)
    return df, user_map, item_map


def materialize_dataset(name: str, source: Path, output_dir: Path, core: int, redensify: bool) -> dict:
    started = time.time()
    if not source.exists():
        return {"dataset": name, "source": str(source), "status": "missing"}

    df = pd.read_csv(source, usecols=["user_idx", "item_idx", "timestamp"])
    df = df.dropna(subset=["user_idx", "item_idx", "timestamp"])
    raw = {
        "interactions": int(len(df)),
        "users": int(df["user_idx"].nunique()),
        "items": int(df["item_idx"].nunique()),
    }

    filtered, iterations = iterative_k_core(df, core)
    filtered = filtered.sort_values(["user_idx", "timestamp", "item_idx"]).reset_index(drop=True)
    if redensify:
        filtered, user_map, item_map = _redensify(filtered)
        user_map_path = output_dir / f"{name}_user_map.csv"
        item_map_path = output_dir / f"{name}_item_map.csv"
        user_map.to_csv(user_map_path, index=False)
        item_map.to_csv(item_map_path, index=False)
    else:
        user_map_path = None
        item_map_path = None

    output_path = output_dir / f"{name}.csv"
    filtered.to_csv(output_path, index=False)
    lengths = filtered.groupby("user_idx").size()

    result = {
        "dataset": name,
        "status": "ok",
        "core": core,
        "source": str(source),
        "output": str(output_path),
        "raw": raw,
        "interactions": int(len(filtered)),
        "users": int(filtered["user_idx"].nunique()),
        "items": int(filtered["item_idx"].nunique()),
        "avg_user_length": round(float(lengths.mean()), 3) if len(lengths) else 0.0,
        "min_user_length": int(lengths.min()) if len(lengths) else 0,
        "max_user_length": int(lengths.max()) if len(lengths) else 0,
        "iterations": iterations,
        "redensified": redensify,
        "user_map": str(user_map_path) if user_map_path else None,
        "item_map": str(item_map_path) if item_map_path else None,
        "seconds": round(time.time() - started, 3),
    }
    print(
        f"[materialize-kcore] dataset={name} core={core} "
        f"interactions={result['interactions']:,} users={result['users']:,} "
        f"items={result['items']:,} seconds={result['seconds']}",
        flush=True,
    )
    return result


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_output = Path(args.stats_output)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    dataset_names = args.dataset or list(DATASETS)
    results = [
        materialize_dataset(name, Path(DATASETS[name]), output_dir, args.core, args.redensify)
        for name in dataset_names
    ]
    payload = {"purpose": "CARE RQ1 materialized k-core datasets", "core": args.core, "results": results}
    stats_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    print(f"[materialize-kcore] wrote {stats_output}", flush=True)


if __name__ == "__main__":
    main()
