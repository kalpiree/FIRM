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
    parser.add_argument("--cores", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS))
    parser.add_argument("--output-json", default="firm_blackbox_llm/outputs/kcore_size_profile.json")
    parser.add_argument("--output-csv", default="firm_blackbox_llm/outputs/kcore_size_profile.csv")
    return parser.parse_args()


def load_interactions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["user_idx", "item_idx"])
    df = df.dropna()
    df["user_idx"] = pd.to_numeric(df["user_idx"], downcast="integer")
    df["item_idx"] = pd.to_numeric(df["item_idx"], downcast="integer")
    return df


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
            return current, iterations


def profile_dataset(name: str, path: Path, cores: list[int]) -> list[dict]:
    if not path.exists():
        return [{"dataset": name, "path": str(path), "status": "missing"}]

    started = time.time()
    df = load_interactions(path)
    raw = {
        "interactions": int(len(df)),
        "users": int(df["user_idx"].nunique()),
        "items": int(df["item_idx"].nunique()),
    }
    print(
        f"[kcore] loaded dataset={name} interactions={raw['interactions']:,} "
        f"users={raw['users']:,} items={raw['items']:,}",
        flush=True,
    )

    rows = []
    for k in cores:
        core_started = time.time()
        kcore, iterations = iterative_k_core(df, k)
        user_lengths = kcore.groupby("user_idx").size()
        rows.append(
            {
                "dataset": name,
                "path": str(path),
                "status": "ok",
                "core": k,
                "raw_interactions": raw["interactions"],
                "raw_users": raw["users"],
                "raw_items": raw["items"],
                "interactions": int(len(kcore)),
                "users": int(kcore["user_idx"].nunique()),
                "items": int(kcore["item_idx"].nunique()),
                "avg_user_length": round(float(user_lengths.mean()), 3) if len(user_lengths) else 0.0,
                "min_user_length": int(user_lengths.min()) if len(user_lengths) else 0,
                "max_user_length": int(user_lengths.max()) if len(user_lengths) else 0,
                "iterations": iterations,
                "seconds": round(time.time() - core_started, 3),
            }
        )
        print(
            f"[kcore] dataset={name} core={k} interactions={len(kcore):,} "
            f"users={rows[-1]['users']:,} items={rows[-1]['items']:,} "
            f"seconds={rows[-1]['seconds']}",
            flush=True,
        )

    print(f"[kcore] finished dataset={name} seconds={time.time() - started:.3f}", flush=True)
    return rows


def main() -> None:
    args = parse_args()
    dataset_names = args.dataset or list(DATASETS)
    output_json = Path(args.output_json)
    output_csv = Path(args.output_csv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for name in dataset_names:
        results.extend(profile_dataset(name, Path(DATASETS[name]), args.cores))

    payload = {
        "purpose": "CARE RQ1 k-core size sweep",
        "cores": args.cores,
        "results": results,
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(json.dumps(payload, indent=2), flush=True)
    print(f"[kcore] wrote {output_json}", flush=True)
    print(f"[kcore] wrote {output_csv}", flush=True)


if __name__ == "__main__":
    main()
