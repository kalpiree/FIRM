#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


UNRELIABLE_CONDITIONS = ("random", "transient", "exposure_induced", "targeted")
METRICS = ("hr@10", "ndcg@10", "spurious@10", "admrisk", "json_parse_rate", "avg_seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--main-output", required=True)
    parser.add_argument("--condition-output", required=True)
    return parser.parse_args()


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in (None, ""):
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"nonfinite {key}: {value!r}")
    return number


def validate_summary(rows: list[dict[str, str]]) -> None:
    definitions: dict[str, set[str | None]] = defaultdict(set)
    seen = set()
    for row in rows:
        method = row["method"]
        key = (method, row["condition"])
        if key in seen:
            raise ValueError(f"duplicate summary condition for method: {key}")
        seen.add(key)
        definition = row.get("admrisk_definition")
        if to_float(row, "admrisk") is not None and definition not in {
            "once_only_test_event_admission_mass",
            "mean_of_once_only_test_event_admission_ratios_across_runs",
            "mean_of_once_only_test_event_admission_ratios_across_seeds",
        }:
            raise ValueError("admrisk requires a defined event-admission ledger metric")
        definitions[method].add(definition.strip() if definition and definition.strip() else None)
    for method, values in definitions.items():
        if len(values) > 1:
            raise ValueError(f"mixed admrisk_definition for method {method}")


def main() -> None:
    args = parse_args()
    rows = read_summary(Path(args.summary_csv))
    validate_summary(rows)
    by_method: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        by_method[row["method"]][row["condition"]] = row

    condition_rows = sorted(rows, key=lambda row: (row["condition"], row["method"]))
    condition_fieldnames = [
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
    write_csv(Path(args.condition_output), condition_rows, condition_fieldnames)

    main_rows: list[dict[str, object]] = []
    for method, condition_map in sorted(by_method.items()):
        clean = condition_map.get("clean")
        unreliable_rows = [condition_map[name] for name in UNRELIABLE_CONDITIONS if name in condition_map]
        output: dict[str, object] = {"method": method}
        output["clean_n"] = int(clean["n"]) if clean else 0
        for metric in METRICS:
            value = to_float(clean, metric) if clean else None
            output[f"clean_{metric}"] = round(value, 6) if value is not None else ""
        output["unreliable_conditions"] = len(unreliable_rows)
        output["unreliable_n"] = sum(int(row["n"]) for row in unreliable_rows)
        for metric in METRICS:
            values = [to_float(row, metric) for row in unreliable_rows]
            output[f"unreliable_avg_{metric}"] = round(mean(values), 6) if values and all(v is not None for v in values) else ""
        main_rows.append(output)

    main_fieldnames = (
        ["method", "clean_n"]
        + [f"clean_{metric}" for metric in METRICS]
        + ["unreliable_conditions", "unreliable_n"]
        + [f"unreliable_avg_{metric}" for metric in METRICS]
    )
    write_csv(Path(args.main_output), main_rows, main_fieldnames)
    print(f"[rq1-tables] wrote {args.condition_output}")
    print(f"[rq1-tables] wrote {args.main_output}")


if __name__ == "__main__":
    main()
