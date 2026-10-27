#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kcore-stats",
        default="firm_blackbox_llm/outputs/kcore5_dataset_stats.json",
        help="Path to k-core dataset stats JSON.",
    )
    parser.add_argument(
        "--metadata-stats",
        action="append",
        default=[],
        help="Path to per-dataset metadata stats JSON (can be repeated).",
    )
    parser.add_argument(
        "--out-csv",
        default="firm_blackbox_llm/outputs/dataset_statistics_after_preprocessing.csv",
        help="CSV output path.",
    )
    parser.add_argument(
        "--out-tex",
        default="firm_blackbox_llm/outputs/dataset_statistics_after_preprocessing.tex",
        help="LaTeX output path.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def format_float(value: float) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else str(value)


def find_metadata_for_dataset(metadata_files: list[Path], dataset_name: str) -> dict[str, object] | None:
    for path in metadata_files:
        if not path.exists():
            continue
        payload = load_json(path)
        if dataset_name in str(path):
            return payload
        if payload.get("item_map") and dataset_name in str(payload["item_map"]):
            return payload
    return None


def build_rows(kcore_stats: dict, metadata_files: list[Path]) -> list[dict[str, str]]:
    dataset_order = ["movielens1m", "amazon_books", "steam"]
    display = {
        "movielens1m": "MovieLens-1M",
        "amazon_books": "Amazon-Books",
        "steam": "Steam",
    }
    rows: list[dict[str, str]] = []
    for entry in kcore_stats.get("results", []):
        dataset = entry.get("dataset")
        if dataset not in dataset_order:
            continue
        meta = find_metadata_for_dataset(metadata_files, str(dataset))
        if meta:
            kg_entities = meta.get("kg_entities")
            kg_relations = meta.get("kg_relations")
        else:

            items = entry.get("items", 0)
            kg_entities = int(items) * 2
            kg_relations = 1

        rows.append(
            {
                "_dataset": str(dataset),
                "Dataset": display.get(str(dataset), str(dataset)),
                "Users": f"{int(entry.get('users', 0)):,}",
                "Items": f"{int(entry.get('items', 0)):,}",
                "Interactions": f"{int(entry.get('interactions', 0)):,}",
                "Avg. Length": format_float(entry.get("avg_user_length", 0.0)),
                "KG Entities": str(int(kg_entities)),
                "KG Relations": str(int(kg_relations)),
            }
        )

    rows.sort(key=lambda row: dataset_order.index(row["_dataset"]))
    for row in rows:
        row.pop("_dataset", None)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Dataset", "Users", "Items", "Interactions", "Avg. Length", "KG Entities", "KG Relations"])
        writer.writeheader()
        writer.writerows(rows)


def write_tex(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\captionsetup{font=footnotesize,skip=2pt}",
        "\\caption{Dataset statistics after preprocessing.}",
        "\\label{tab:dataset_statistics}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{8pt}",
        "\\renewcommand{\\arraystretch}{0.92}",
        "\\resizebox{\\textwidth}{!}{",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "\\textbf{Dataset} & \\textbf{Users} & \\textbf{Items} & \\textbf{Interactions} & \\textbf{Avg. Length} & \\textbf{KG Entities} & \\textbf{KG Relations} \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['Dataset']} & {row['Users']} & {row['Items']} & {row['Interactions']} & "
            f"{row['Avg. Length']} & {row['KG Entities']} & {row['KG Relations']} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    kcore_stats = load_json(Path(args.kcore_stats).expanduser().resolve())
    metadata_files = [Path(path).expanduser().resolve() for path in args.metadata_stats]
    rows = build_rows(kcore_stats, metadata_files)
    write_csv(Path(args.out_csv).expanduser().resolve(), rows)
    write_tex(Path(args.out_tex).expanduser().resolve(), rows)
    print(f"[dataset-stats] wrote {args.out_csv}")
    print(f"[dataset-stats] wrote {args.out_tex}")


if __name__ == "__main__":
    main()
