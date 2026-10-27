#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_DATASETS = {
    "movielens1m": "FIRM/datasets/movielens.csv",
    "steam": "FIRM/datasets/steam.csv",
    "amazon_books": "FIRM/datasets/amazon_books.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DEFAULT_DATASETS),
        help="Dataset key to profile. Repeatable. Defaults to all RQ1 datasets.",
    )
    parser.add_argument("--output", default="firm_blackbox_llm/outputs/rq1_dataset_profile.json")
    return parser.parse_args()


def _iterative_k_core(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    current = df
    while True:
        before = len(current)
        user_counts = current["user_idx"].value_counts()
        item_counts = current["item_idx"].value_counts()
        current = current[
            current["user_idx"].isin(user_counts[user_counts >= k].index)
            & current["item_idx"].isin(item_counts[item_counts >= k].index)
        ]
        if len(current) == before:
            return current


def _profile_one(name: str, path: Path) -> dict:
    if not path.exists():
        return {"dataset": name, "path": str(path), "status": "missing"}

    df = pd.read_csv(path)
    required = {"user_idx", "item_idx", "timestamp"}
    missing = sorted(required - set(df.columns))
    if missing:
        return {
            "dataset": name,
            "path": str(path),
            "status": "invalid",
            "missing_columns": missing,
            "columns": list(df.columns),
        }

    df = df[["user_idx", "item_idx", "timestamp"]].dropna()
    df["user_idx"] = df["user_idx"].astype(str)
    df["item_idx"] = df["item_idx"].astype(str)
    kcore = _iterative_k_core(df, k=5)
    user_lengths = kcore.groupby("user_idx").size()

    return {
        "dataset": name,
        "path": str(path),
        "status": "ok",
        "raw_interactions": int(len(df)),
        "raw_users": int(df["user_idx"].nunique()),
        "raw_items": int(df["item_idx"].nunique()),
        "kcore_interactions": int(len(kcore)),
        "kcore_users": int(kcore["user_idx"].nunique()),
        "kcore_items": int(kcore["item_idx"].nunique()),
        "avg_user_length": round(float(user_lengths.mean()), 3) if len(user_lengths) else 0.0,
        "min_user_length": int(user_lengths.min()) if len(user_lengths) else 0,
        "max_user_length": int(user_lengths.max()) if len(user_lengths) else 0,
        "rq1_split": {"init": "earliest 50%", "validation": "next 10%", "continual_test": "last 40%"},
    }


def main() -> None:
    args = parse_args()
    dataset_keys = args.dataset or list(DEFAULT_DATASETS)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "purpose": "CARE RQ1 dataset readiness/profile audit",
        "datasets": [_profile_one(key, Path(DEFAULT_DATASETS[key])) for key in dataset_keys],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"[care-rq1-profile] wrote {output_path}")


if __name__ == "__main__":
    main()
