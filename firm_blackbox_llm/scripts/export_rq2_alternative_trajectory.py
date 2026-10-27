#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_rq1_prompts as rq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--round-curves", required=True)
    parser.add_argument("--item-metadata", default="firm_blackbox_llm/data/metadata/movielens1m_item_features.json")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in {"", None}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value: Any, default: int = 0) -> int:
    try:
        if value in {"", None}:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def mean_or_zero(values: list[float]) -> float:
    return round(mean(values), 6) if values else 0.0


def load_round_curves(path: Path) -> dict[tuple[str, str, int], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (str(row["condition"]), str(row["method"]), as_int(row["round_idx"])): row
        for row in rows
    }


def phase_start(row: dict[str, Any]) -> int:
    meta = row.get("condition_meta") or {}
    condition = str(row.get("condition", ""))
    round_idx = as_int(row.get("round_idx"))
    if condition == "transient":
        return as_int(meta.get("transient_burst_length"), round_idx)
    if condition == "sustained_shift":
        return as_int(meta.get("sustained_shift_change_point"), round_idx)
    return 0


def summarize_prompt(row: dict[str, Any]) -> dict[str, float | int | str]:
    condition = str(row.get("condition", ""))
    method = str(row.get("method", ""))
    round_idx = as_int(row.get("round_idx"))
    meta = row.get("condition_meta") or {}
    alternate_group = str(meta.get("alternate_group") or "")
    context = row.get("context") or []
    alt_weights = []
    alt_weight_mass = 0.0
    total_weight_mass = 0.0
    alt_events = 0
    for event in context:
        weight = as_float(event.get("weight", 1.0), 1.0)
        total_weight_mass += weight
        if alternate_group and rq.item_group(as_int(event.get("item_idx"))) == alternate_group:
            alt_events += 1
            alt_weights.append(weight)
            alt_weight_mass += weight
    return {
        "condition": condition,
        "method": method,
        "round_idx": round_idx,
        "phase": str(row.get("condition_phase") or condition),
        "phase_start_round": phase_start(row),
        "relative_round": round_idx - phase_start(row),
        "alternate_group": alternate_group,
        "alt_event_count": alt_events,
        "alt_admission_weight_mean": mean_or_zero(alt_weights),
        "alt_admission_weight_mass": round(alt_weight_mass, 6),
        "total_context_weight_mass": round(total_weight_mass, 6),
        "alt_admission_weight_share": round(alt_weight_mass / total_weight_mass, 6) if total_weight_mass else 0.0,
    }


def main() -> None:
    args = parse_args()
    rq.ITEM_METADATA = rq.load_item_metadata(args.item_metadata)
    curve_lookup = load_round_curves(Path(args.round_curves))
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    with Path(args.prompts).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("condition", "")) not in {"transient", "sustained_shift"}:
                continue
            summary = summarize_prompt(row)
            groups[(str(summary["condition"]), str(summary["method"]), int(summary["round_idx"]))].append(summary)

    output_rows = []
    for key, rows in sorted(groups.items()):
        condition, method, round_idx = key
        curve = curve_lookup.get(key, {})
        first = rows[0]
        output_rows.append(
            {
                "condition": condition,
                "method": method,
                "round_idx": round_idx,
                "phase": first["phase"],
                "phase_start_round": first["phase_start_round"],
                "relative_round": first["relative_round"],
                "n": len(rows),
                "alt_event_count_mean": mean_or_zero([as_float(row["alt_event_count"]) for row in rows]),
                "alt_admission_weight_mean": mean_or_zero([as_float(row["alt_admission_weight_mean"]) for row in rows]),
                "alt_admission_weight_share": mean_or_zero([as_float(row["alt_admission_weight_share"]) for row in rows]),
                "ndcg@10": curve.get("ndcg@10", ""),
                "hr@10": curve.get("hr@10", ""),
                "spurious@10": curve.get("spurious@10", ""),
                "admrisk": curve.get("admrisk", ""),
                "json_parse_rate": curve.get("json_parse_rate", ""),
                "source": "actual_prompt_context_and_rankings",
            }
        )

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "condition",
        "method",
        "round_idx",
        "phase",
        "phase_start_round",
        "relative_round",
        "n",
        "alt_event_count_mean",
        "alt_admission_weight_mean",
        "alt_admission_weight_share",
        "ndcg@10",
        "hr@10",
        "spurious@10",
        "admrisk",
        "json_parse_rate",
        "source",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    output_json.write_text(json.dumps(output_rows, indent=2), encoding="utf-8")
    print(f"[rq2-alt-trajectory] wrote {output_csv}")
    print(f"[rq2-alt-trajectory] wrote {output_json}")


if __name__ == "__main__":
    main()
