#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean
from typing import Any


REQUIRED_COLUMNS = (
    "seed", "method", "condition", "relative_round", "ndcg", "reference_ndcg"
)
CONDITIONS = {
    "transient": (0.95, "paired_clean"),
    "sustained_shift": (0.90, "paired_oracle"),
}
STREAK_LENGTH = 3
OUTPUT_COLUMNS = (
    "seed", "method", "condition", "reference_kind", "threshold_fraction",
    "status", "observed_rounds", "streak_start_round", "confirmation_round",
    "reported_delay", "delay_convention", "postshift_mean_ndcg",
    "postshift_mean_reference_ndcg",
)


def _label(row: Mapping[str, Any], name: str, row_number: int) -> str:
    value = row.get(name)
    if value is None or not str(value).strip():
        raise ValueError(f"row {row_number}: missing {name}")
    return str(value).strip()


def _nonnegative_number(row: Mapping[str, Any], name: str, row_number: int) -> float:
    value = row.get(name)
    try:
        if value is None or isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: {name} must be a finite nonnegative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"row {row_number}: {name} must be a finite nonnegative number")
    return number


def _validated_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    validated = []
    for row_number, row in enumerate(rows, start=2):
        missing = [column for column in REQUIRED_COLUMNS if column not in row]
        if missing:
            raise ValueError(f"row {row_number}: missing required columns: {', '.join(missing)}")
        condition = _label(row, "condition", row_number)
        if condition not in CONDITIONS:
            raise ValueError(f"row {row_number}: unknown condition {condition!r}; paired reference type is undefined")
        round_text = _label(row, "relative_round", row_number)
        if not re.fullmatch(r"[1-9][0-9]*", round_text):
            raise ValueError(f"row {row_number}: relative_round must be a positive integer")
        validated.append({
            "seed": _label(row, "seed", row_number),
            "method": _label(row, "method", row_number),
            "condition": condition,
            "relative_round": int(round_text),
            "ndcg": _nonnegative_number(row, "ndcg", row_number),
            "reference_ndcg": _nonnegative_number(row, "reference_ndcg", row_number),
        })
    if not validated:
        raise ValueError("input contains no trajectory rows")
    return validated


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
        if missing:
            raise ValueError(f"missing required CSV columns: {', '.join(missing)}")
        if len(columns) != len(set(columns)):
            raise ValueError("duplicate CSV column names")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError("CSV row contains more fields than the header")
    return rows


def summarize_rows(
    rows: Iterable[Mapping[str, Any]], delay_convention: str = "confirmation"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if delay_convention not in {"confirmation", "streak-start"}:
        raise ValueError("delay_convention must be confirmation or streak-start")
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in _validated_rows(rows):
        groups[(row["seed"], row["method"], row["condition"])].append(row)

    per_run = []
    for (seed, method, condition), trajectory in sorted(groups.items()):
        trajectory.sort(key=lambda row: row["relative_round"])
        rounds = [row["relative_round"] for row in trajectory]
        if rounds != list(range(1, len(trajectory) + 1)):
            raise ValueError(
                f"seed={seed!r}, method={method!r}, condition={condition!r}: "
                "relative_round must contain each consecutive round 1..N exactly once"
            )
        fraction, reference_kind = CONDITIONS[condition]
        streak = 0
        confirmation = None
        for row in trajectory:
            streak = streak + 1 if row["ndcg"] >= fraction * row["reference_ndcg"] else 0
            if streak == STREAK_LENGTH:
                confirmation = row["relative_round"]
                break
        streak_start = confirmation - STREAK_LENGTH + 1 if confirmation is not None else None
        reported_delay = confirmation if delay_convention == "confirmation" else streak_start
        per_run.append({
            "seed": seed,
            "method": method,
            "condition": condition,
            "reference_kind": reference_kind,
            "threshold_fraction": fraction,
            "status": "reached" if confirmation is not None else "censored",
            "observed_rounds": len(trajectory),
            "streak_start_round": streak_start,
            "confirmation_round": confirmation,
            "reported_delay": reported_delay,
            "delay_convention": delay_convention,
            "postshift_mean_ndcg": mean(row["ndcg"] for row in trajectory),
            "postshift_mean_reference_ndcg": mean(row["reference_ndcg"] for row in trajectory),
        })

    by_method_condition: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for run in per_run:
        by_method_condition[(run["method"], run["condition"])].append(run)
    summaries = []
    for (method, condition), runs in sorted(by_method_condition.items()):
        reached = [run for run in runs if run["status"] == "reached"]
        summaries.append({
            "method": method,
            "condition": condition,
            "reference_kind": CONDITIONS[condition][1],
            "threshold_fraction": CONDITIONS[condition][0],
            "total_runs": len(runs),
            "reached_runs": len(reached),
            "censored_runs": len(runs) - len(reached),
            "reached_fraction": len(reached) / len(runs),
            "mean_reported_delay_among_reached": mean(run["reported_delay"] for run in reached) if reached else None,
            "mean_streak_start_round_among_reached": mean(run["streak_start_round"] for run in reached) if reached else None,
            "mean_confirmation_round_among_reached": mean(run["confirmation_round"] for run in reached) if reached else None,
            "postshift_mean_ndcg": mean(run["postshift_mean_ndcg"] for run in runs),
            "postshift_mean_reference_ndcg": mean(run["postshift_mean_reference_ndcg"] for run in runs),
            "min_observed_rounds": min(run["observed_rounds"] for run in runs),
            "max_observed_rounds": max(run["observed_rounds"] for run in runs),
        })
    summary = {
        "schema_version": 1,
        "streak_length": STREAK_LENGTH,
        "criterion": "ndcg >= threshold_fraction * reference_ndcg at each of three consecutive rounds",
        "reported_delay_convention": delay_convention,
        "round_origin": "relative_round=1 is the first round after the transient burst ends or sustained changepoint",
        "reference_pairing": "same seed, method/paired reference, condition and relative round; transient uses clean and sustained_shift uses oracle",
        "censoring": "unreached runs are censored at their last observed round; their delays are null/blank and excluded from delay means",
        "postshift_mean_weighting": "equal weight per seed/run; all supplied post-burst/post-changepoint rounds within each run",
        "total_runs": len(per_run),
        "groups": summaries,
    }
    return per_run, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Observed trajectory CSV with paired reference_ndcg at every round.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Per-run recovery/adaptation metrics.")
    parser.add_argument("--output-json", required=True, type=Path, help="Summary and explicit metric conventions.")
    parser.add_argument("--delay-convention", choices=("confirmation", "streak-start"), default="confirmation")
    args = parser.parse_args()
    if len({path.resolve() for path in (args.input, args.output_csv, args.output_json)}) != 3:
        parser.error("input, output-csv and output-json must be distinct files")
    try:
        per_run, summary = summarize_rows(load_rows(args.input), args.delay_convention)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(per_run)
    args.output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
