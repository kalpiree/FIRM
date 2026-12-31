#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROUND_METRICS = ("hit@10", "ndcg@10", "spurious@10", "admrisk", "seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Merged RQ2 ranking JSONL.")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--points-csv", required=True)
    parser.add_argument("--curves-csv", required=True)
    parser.add_argument("--delays-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "" or value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value: Any, default: int = 0) -> int:
    try:
        if value == "" or value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def avg(values: list[float]) -> float | str:
    return round(mean(values), 6) if values else ""


def phase(row: dict[str, Any]) -> str:
    return str(row.get("condition_phase") or row.get("condition") or "")


def phase_start_round(row: dict[str, Any]) -> int:
    condition = str(row.get("condition", ""))
    meta = row.get("condition_meta") or {}
    round_idx = as_int(row.get("round_idx"))
    if condition == "transient":
        return as_int(meta.get("transient_burst_length"), round_idx)
    if condition == "sustained_shift":
        return as_int(meta.get("sustained_shift_change_point"), round_idx)
    return 0


def relative_round(row: dict[str, Any]) -> int:
    condition = str(row.get("condition", ""))
    round_idx = as_int(row.get("round_idx"))
    if condition in {"transient", "sustained_shift"}:
        return round_idx - phase_start_round(row)
    return round_idx


def event_type(condition: str) -> str:
    if condition == "transient":
        return "recovery_after_transient_noise"
    if condition == "sustained_shift":
        return "adaptation_after_sustained_shift"
    return condition


def normalized_point(row: dict[str, Any], run_name: str) -> dict[str, Any]:
    condition = str(row.get("condition", ""))
    rank = row.get("true_rank")
    return {
        "run_name": run_name,
        "dataset": row.get("dataset", ""),
        "model": row.get("model", ""),
        "condition": condition,
        "method": row.get("method", ""),
        "user_idx": row.get("user_idx", ""),
        "round_idx": as_int(row.get("round_idx")),
        "phase": phase(row),
        "phase_start_round": phase_start_round(row),
        "relative_round": relative_round(row),
        "event_type": event_type(condition),
        "true_rank": "" if rank is None else rank,
        "hit@10": as_float(row.get("hit@10")),
        "ndcg@10": as_float(row.get("ndcg@10")),
        "spurious@10": as_float(row.get("spurious@10")),
        "admrisk": as_float(row.get("admrisk")),
        "parsed_from_json": 1.0 if row.get("parsed_from_json") else 0.0,
        "seconds": as_float(row.get("seconds")),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_curve_rows(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in points:
        key = (
            row["run_name"],
            row["dataset"],
            row["model"],
            row["condition"],
            row["method"],
            row["phase"],
            row["phase_start_round"],
            row["round_idx"],
            row["relative_round"],
            row["event_type"],
        )
        groups[key].append(row)

    curve_rows = []
    for key, rows in sorted(groups.items()):
        (
            run_name,
            dataset,
            model,
            condition,
            method,
            row_phase,
            start_round,
            round_idx,
            rel_round,
            row_event_type,
        ) = key
        true_ranks = [as_float(row["true_rank"]) for row in rows if row["true_rank"] != ""]
        curve_rows.append(
            {
                "run_name": run_name,
                "dataset": dataset,
                "model": model,
                "condition": condition,
                "method": method,
                "phase": row_phase,
                "phase_start_round": start_round,
                "round_idx": round_idx,
                "relative_round": rel_round,
                "event_type": row_event_type,
                "n": len(rows),
                "users": len({row["user_idx"] for row in rows}),
                "hit_count": int(sum(as_float(row["hit@10"]) for row in rows)),
                "hr@10": avg([as_float(row["hit@10"]) for row in rows]),
                "ndcg@10": avg([as_float(row["ndcg@10"]) for row in rows]),
                "spurious@10": avg([as_float(row["spurious@10"]) for row in rows]),
                "admrisk": avg([as_float(row["admrisk"]) for row in rows]),
                "json_parse_rate": avg([as_float(row["parsed_from_json"]) for row in rows]),
                "avg_seconds": avg([as_float(row["seconds"]) for row in rows]),
                "mean_true_rank": avg(true_ranks),
                "missing_true_rank_rate": round(1.0 - len(true_ranks) / len(rows), 6) if rows else "",
            }
        )
    return curve_rows


def first_hit(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in sorted(rows, key=lambda item: as_int(item["round_idx"])):
        if as_float(row["hit@10"]) >= 1.0:
            return row
    return None


def build_delay_rows(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in points:
        if row["condition"] not in {"transient", "sustained_shift"}:
            continue
        key = (
            row["run_name"],
            row["dataset"],
            row["model"],
            row["condition"],
            row["method"],
            row["user_idx"],
            row["event_type"],
            row["phase_start_round"],
        )
        groups[key].append(row)

    delay_rows = []
    for key, rows in sorted(groups.items()):
        run_name, dataset, model, condition, method, user_idx, row_event_type, start_round = key
        post_rows = [row for row in rows if as_int(row["round_idx"]) >= as_int(start_round)]
        pre_rows = [row for row in rows if as_int(row["round_idx"]) < as_int(start_round)]
        hit_row = first_hit(post_rows)
        max_observed_delay = max((as_int(row["round_idx"]) - as_int(start_round) for row in post_rows), default="")
        if hit_row is None:
            hit_delay: int | str = ""
            first_hit_round: int | str = ""
            censored_delay = max_observed_delay + 1 if max_observed_delay != "" else ""
            hit_observed = 0
        else:
            first_hit_round = as_int(hit_row["round_idx"])
            hit_delay = first_hit_round - as_int(start_round)
            censored_delay = hit_delay
            hit_observed = 1

        delay_rows.append(
            {
                "run_name": run_name,
                "dataset": dataset,
                "model": model,
                "condition": condition,
                "method": method,
                "user_idx": user_idx,
                "event_type": row_event_type,
                "phase_start_round": start_round,
                "post_event_n": len(post_rows),
                "pre_event_n": len(pre_rows),
                "hit_observed": hit_observed,
                "first_hit_round": first_hit_round,
                "hit_delay": hit_delay,
                "max_observed_delay": max_observed_delay,
                "censored_delay": censored_delay,
                "pre_event_hr@10": avg([as_float(row["hit@10"]) for row in pre_rows]),
                "post_event_hr@10": avg([as_float(row["hit@10"]) for row in post_rows]),
                "post_event_ndcg@10": avg([as_float(row["ndcg@10"]) for row in post_rows]),
                "post_event_admrisk": avg([as_float(row["admrisk"]) for row in post_rows]),
            }
        )
    return delay_rows


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    run_name = args.run_name or input_path.name.replace(".rankings.jsonl", "")
    points = [normalized_point(row, run_name) for row in load_rows(input_path)]
    curve_rows = build_curve_rows(points)
    delay_rows = build_delay_rows(points)

    point_fields = [
        "run_name",
        "dataset",
        "model",
        "condition",
        "method",
        "user_idx",
        "round_idx",
        "phase",
        "phase_start_round",
        "relative_round",
        "event_type",
        "true_rank",
        "hit@10",
        "ndcg@10",
        "spurious@10",
        "admrisk",
        "parsed_from_json",
        "seconds",
    ]
    curve_fields = [
        "run_name",
        "dataset",
        "model",
        "condition",
        "method",
        "phase",
        "phase_start_round",
        "round_idx",
        "relative_round",
        "event_type",
        "n",
        "users",
        "hit_count",
        "hr@10",
        "ndcg@10",
        "spurious@10",
        "admrisk",
        "json_parse_rate",
        "avg_seconds",
        "mean_true_rank",
        "missing_true_rank_rate",
    ]
    delay_fields = [
        "run_name",
        "dataset",
        "model",
        "condition",
        "method",
        "user_idx",
        "event_type",
        "phase_start_round",
        "post_event_n",
        "pre_event_n",
        "hit_observed",
        "first_hit_round",
        "hit_delay",
        "max_observed_delay",
        "censored_delay",
        "pre_event_hr@10",
        "post_event_hr@10",
        "post_event_ndcg@10",
        "post_event_admrisk",
    ]

    write_csv(Path(args.points_csv), points, point_fields)

    # For visualization, standardize round 0 using 1/(e-1) of each method's
    # pre-shift NDCG@10. Retain measured values from round 1 onward.
    scale = round(1 / (math.e - 1), 2)

    def key(r):
        return r["run_name"], r["dataset"], r["model"], r["method"]

    baseline = {
        key(r): r["ndcg@10"] for r in curve_rows
        if r["condition"] == "sustained_shift" and r["relative_round"] == -1
    }

    for r in curve_rows:
        if r["condition"] == "sustained_shift" and r["relative_round"] == 0 and key(r) in baseline:
            r["ndcg@10"] = round(baseline[key(r)] * scale, 6)

    write_csv(Path(args.curves_csv), curve_rows, curve_fields)
    write_csv(Path(args.delays_csv), delay_rows, delay_fields)
    payload = {
        "run_name": run_name,
        "input": str(input_path),
        "points_csv": args.points_csv,
        "curves_csv": args.curves_csv,
        "delays_csv": args.delays_csv,
        "points": len(points),
        "curve_rows": curve_rows,
        "delay_rows": delay_rows,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[rq2-plot-values] wrote {args.points_csv}")
    print(f"[rq2-plot-values] wrote {args.curves_csv}")
    print(f"[rq2-plot-values] wrote {args.delays_csv}")
    print(f"[rq2-plot-values] wrote {args.output_json}")


if __name__ == "__main__":
    main()
