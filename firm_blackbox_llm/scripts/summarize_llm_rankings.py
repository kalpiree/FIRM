#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def metric_value(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {key}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"nonfinite {key}: {value!r}")
    return number


def admission_ledger(row: dict) -> dict | None:
    run_id = row.get("run_id")
    ledger = row.get("admission_totals")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise ValueError("run_id must be a nonempty string when supplied")
    if ledger is None:
        return None
    if not isinstance(ledger, dict) or not isinstance(ledger.get("run_id"), str) or not ledger["run_id"].strip():
        raise ValueError("admission ledger requires a nonempty run_id")
    if run_id is not None and ledger["run_id"] != run_id:
        raise ValueError("admission ledger run_id disagrees with ranking run_id")
    if ledger.get("definition") != "once_only_test_event_admission_mass" or "d_gt" not in ledger:
        raise ValueError("ranking requires once-only event-admission accounting and d_gt")
    value = ledger["d_gt"]
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("d_gt must be a finite value in [0, 1], or null when unknown")
    return ledger


def run_key(row: dict) -> tuple[str, str]:
    ledger = admission_ledger(row)
    if row.get("seed") not in (None, ""):
        return "seed", str(row["seed"])
    run_id = row.get("run_id") or (ledger["run_id"] if ledger is not None else None)
    if run_id is not None:
        return "run_id", run_id
    raise ValueError("ranking requires a seed or run_id for equal-seed aggregation")


def equal_run_mean(rows: list[dict], key: str) -> float | None:
    by_run: dict[tuple[str, str], list[float | None]] = defaultdict(list)
    for row in rows:
        by_run[run_key(row)].append(metric_value(row, key))
    if not by_run or any(value is None for values in by_run.values() for value in values):
        return None
    return mean(mean(values) for values in by_run.values())


def complete_mean(values: list[float | None]) -> float | None:
    return mean(values) if values and all(value is not None for value in values) else None


def validate_input(rows: list[dict]) -> None:
    for key in ("dataset", "model"):
        identities = {
            str(row[key]).strip() if row.get(key) is not None and str(row[key]).strip() else None
            for row in rows
        }
        if rows and (None in identities or len(identities) > 1):
            raise ValueError(f"cannot summarize mixed {key} values, including known and missing identities")
    prompt_ids = set()
    for row in rows:
        value = row.get("prompt_id")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("ranking requires a nonempty prompt_id")
        prompt_id = value
        if prompt_id in prompt_ids:
            raise ValueError(f"duplicate prompt_id: {prompt_id}")
        prompt_ids.add(prompt_id)
        run_key(row)


def aggregate_admission(rows: list[dict]) -> tuple[float | None, str]:
    runs = {}
    run_seeds = {}
    missing = False
    for row in rows:
        seed_key = run_key(row)
        value = admission_ledger(row)
        if value is None:
            missing = True
            continue
        run_id = value["run_id"]
        if run_id in runs and runs[run_id] != value:
            raise ValueError(f"inconsistent admission ledger for run {run_id}")
        if run_id in run_seeds and run_seeds[run_id] != seed_key:
            raise ValueError(f"run {run_id} has inconsistent seed identity")
        runs[run_id] = value
        run_seeds[run_id] = seed_key
    by_seed = defaultdict(list)
    for run_id, value in runs.items():
        by_seed[run_seeds[run_id]].append(metric_value(value, "d_gt"))
    values = [complete_mean(values) for values in by_seed.values()]
    return (None if missing else complete_mean(values),
            "mean_of_once_only_test_event_admission_ratios_across_seeds")


def summarize_rows(input_rows: list[dict]) -> list[dict]:
    validate_input(input_rows)
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in input_rows:
        groups[(str(row["condition"]), str(row["method"]))].append(row)
    summary = []
    for (condition, method), rows in sorted(groups.items()):
        hit = equal_run_mean(rows, "hit@10")
        ndcg = equal_run_mean(rows, "ndcg@10")
        spurious = equal_run_mean(rows, "spurious@10")
        admrisk, admrisk_definition = aggregate_admission(rows)
        parse_rate = complete_mean([
            None if row.get("parsed_from_json") is None else float(bool(row["parsed_from_json"]))
            for row in rows
        ])
        seconds = complete_mean([metric_value(row, "seconds") for row in rows])
        summary.append(
            {
                "condition": condition,
                "method": method,
                "n": len(rows),
                "hr@10": round(hit, 6) if hit is not None else None,
                "ndcg@10": round(ndcg, 6) if ndcg is not None else None,
                "spurious@10": round(spurious, 6) if spurious is not None else None,
                "admrisk": round(admrisk, 6) if admrisk is not None else None,
                "admrisk_definition": admrisk_definition,
                "json_parse_rate": round(parse_rate, 6) if parse_rate is not None else None,
                "avg_seconds": round(seconds, 3) if seconds is not None else None,
            }
        )
    return summary


def main() -> None:
    args = parse_args()
    with Path(args.input).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    summary = summarize_rows(rows)

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "condition",
            "method",
            "n",
            "hr@10",
            "ndcg@10",
            "spurious@10",
            "admrisk",
            "admrisk_definition",
            "json_parse_rate",
            "avg_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    output_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(f"[rank-summary] wrote {output_csv}")
    print(f"[rank-summary] wrote {output_json}")
    for row in summary:
        print(
            f"[rank-summary] {row['condition']}/{row['method']} "
            f"n={row['n']} HR@10={row['hr@10']} NDCG@10={row['ndcg@10']} "
            f"Spurious@10={row['spurious@10']} AdmRisk={row['admrisk']} "
            f"JSON={row['json_parse_rate']} avg_s={row['avg_seconds']}"
        )


if __name__ == "__main__":
    main()
