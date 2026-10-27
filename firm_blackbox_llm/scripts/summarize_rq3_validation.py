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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--controller-audits", default=None)
    parser.add_argument("--admissions", default=None)
    parser.add_argument("--method", default="care")
    parser.add_argument("--risk-tolerance", type=float, default=0.10)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scope(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row.get("run_id", "")), str(row["condition"]), str(row["method"])


def finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def average(values: list[float]) -> float | None:
    return round(mean(values), 6) if values else None


def support_auc(reliable_scores: list[float], unreliable_scores: list[float]) -> float | None:
    if not reliable_scores or not unreliable_scores:
        return None
    values = sorted([(score, 1) for score in reliable_scores] + [(score, 0) for score in unreliable_scores])
    rank_sum, rank, index = 0.0, 1, 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[end][0] == values[index][0]:
            end += 1
        average_rank = (2 * rank + end - index - 1) / 2.0
        rank_sum += sum(label for _, label in values[index:end]) * average_rank
        rank += end - index
        index = end
    positives, negatives = len(reliable_scores), len(unreliable_scores)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def admission_ratio(rows: list[dict[str, Any]], epsilon: float) -> float | None:
    epsilon = finite(epsilon, "epsilon")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    mass, unreliable = 0.0, 0.0
    for row in rows:
        weight = finite(row["weight"], "weight")
        if weight < 0:
            raise ValueError("weight must be nonnegative")
        label = row.get("inserted_unreliable")
        if weight and label is None:
            return None
        if label is not None and label not in (0, 1, False, True):
            raise ValueError("inserted_unreliable must be a binary label or null")
        mass += weight
        unreliable += weight * (int(label) if label is not None else 0)
    return unreliable / (epsilon + mass)


def summarize_group(audits: list[dict[str, Any]], ledger: list[dict[str, Any]], prompt_count: int,
                    risk_tolerance: float, epsilon_by_run: dict[str, float] | None = None) -> dict[str, Any]:
    epsilon_by_run = epsilon_by_run or {}
    event_map = {}
    for row in ledger:
        key = (*scope(row), str(row["event_id"]))
        if key in event_map and event_map[key] != row:
            raise ValueError(f"conflicting admission record for {key}")
        event_map[key] = row
    test_ledger = [row for row in event_map.values() if row.get("phase") == "test"]
    reliable_supports, unreliable_supports = [], []
    reliable_weights, unreliable_weights = [], []
    predictions = []
    unknown_labels, matured_counts, controller_risks = 0, [], []
    certified, committed, seen_events, seen_audits = [], [], set(), set()
    for audit in audits:
        audit_key = (*scope(audit), audit.get("phase"), audit.get("round_idx"))
        if audit_key in seen_audits:
            raise ValueError(f"duplicate controller round audit for {audit_key}")
        seen_audits.add(audit_key)
        certified.append(float(bool(audit.get("certified_policies"))))
        committed.append(float(bool(audit.get("committed"))))
        selected = audit.get("selected_policy")
        if selected is not None and audit.get("risk_available", True):
            policy = (audit.get("policies") or {}).get(str(selected), {})
            if policy.get("risk") is not None:
                controller_risks.append(finite(policy["risk"], "risk"))
        matured_count = 0
        for event in audit.get("validated_events", []):
            key = (*scope(audit), str(event["event_id"]))
            source = event_map.get(key)
            if source is not None and source.get("phase") != "test":
                continue
            if key in seen_events:
                raise ValueError(f"validation event counted more than once: {key}")
            seen_events.add(key)
            matured_count += 1
            label = None if source is None else source.get("inserted_unreliable")
            if label is None:
                unknown_labels += 1
                continue
            if label not in (0, 1, False, True):
                raise ValueError("inserted_unreliable must be a binary label or null")
            score = finite(event["delayed_support"], "delayed_support")
            weight = finite(event["committed_weight"], "committed_weight")
            predicted = event["validation_label"]
            if predicted not in (0, 1, False, True):
                raise ValueError("validation_label must be binary")
            predictions.append((int(not label), int(predicted)))
            if label:
                unreliable_supports.append(score)
                unreliable_weights.append(weight)
            else:
                reliable_supports.append(score)
                reliable_weights.append(weight)
        matured_counts.append(matured_count)
    by_run, by_round = defaultdict(list), defaultdict(list)
    for row in test_ledger:
        by_run[scope(row)].append(row)
        by_round[(*scope(row), row["round_idx"])].append(row)
    run_risks = [admission_ratio(rows, epsilon_by_run.get(key[0], 1e-12)) for key, rows in by_run.items()]
    round_risks = [admission_ratio(rows, epsilon_by_run.get(key[0], 1e-12)) for key, rows in by_round.items()]
    measured_round_risks = [value for value in round_risks if value is not None]
    mean_reliable = average(reliable_supports) if not unknown_labels else None
    mean_unreliable = average(unreliable_supports) if not unknown_labels else None
    weight_reliable = average(reliable_weights) if not unknown_labels else None
    weight_unreliable = average(unreliable_weights) if not unknown_labels else None
    auc = support_auc(reliable_supports, unreliable_supports) if not unknown_labels else None
    true_positive = sum(truth == prediction == 1 for truth, prediction in predictions)
    predicted_positive = sum(prediction for _, prediction in predictions)
    actual_positive = sum(truth for truth, _ in predictions)
    return {
        "prompts": prompt_count,
        "controller_rounds": len(audits),
        "validated_events": len(seen_events),
        "unknown_label_events": unknown_labels,
        "reliable_validated_events": len(reliable_supports),
        "unreliable_validated_events": len(unreliable_supports),
        "support_auc_reliable_gt_unreliable": round(auc, 6) if auc is not None else None,
        "mean_reliable_support": mean_reliable,
        "mean_unreliable_support": mean_unreliable,
        "support_gap": round(mean_reliable - mean_unreliable, 6) if mean_reliable is not None and mean_unreliable is not None else None,
        "mean_reliable_weight": weight_reliable,
        "mean_unreliable_weight": weight_unreliable,
        "weight_gap": round(weight_reliable - weight_unreliable, 6) if weight_reliable is not None and weight_unreliable is not None else None,
        "supported_precision": round(true_positive / predicted_positive, 6) if predicted_positive and not unknown_labels else None,
        "supported_recall": round(true_positive / actual_positive, 6) if actual_positive and not unknown_labels else None,
        "validation_accuracy": average([float(truth == prediction) for truth, prediction in predictions]) if not unknown_labels else None,
        "event_admission_risk": average(run_risks) if run_risks and all(value is not None for value in run_risks) else None,
        "admission_violation_rate": average([float(value > risk_tolerance) for value in measured_round_risks]),
        "admission_rounds_evaluated": len(measured_round_risks),
        "admission_rounds_unavailable": len(round_risks) - len(measured_round_risks),
        "mean_controller_risk": average(controller_risks),
        "selected_policy_rounds_evaluated": len(controller_risks),
        "certified_rate": average(certified),
        "commit_rate": average(committed),
        "mean_validation_records": average(matured_counts),
    }


def main() -> None:
    args = parse_args()
    prompts = [row for row in load_jsonl(Path(args.prompts)) if str(row.get("method")) == args.method]
    audits = [row for row in load_jsonl(Path(args.controller_audits or args.prompts + ".controller.jsonl"))
              if str(row.get("method")) == args.method and row.get("phase") == "test"]
    ledger = [row for row in load_jsonl(Path(args.admissions or args.prompts + ".admissions.jsonl"))
              if str(row.get("method")) == args.method]
    if not audits:
        raise ValueError(f"no test-round controller audits for method {args.method}")
    datasets = {str(row.get("dataset", "")) for row in prompts}
    if len(datasets) > 1:
        raise ValueError("one RQ3 summary input must contain one dataset")
    dataset = next(iter(datasets), "")
    epsilon_by_run = {}
    for row in prompts:
        totals = row.get("admission_totals") or {}
        if totals.get("epsilon") is not None:
            run_id = str(row.get("run_id", totals.get("run_id", "")))
            epsilon = finite(totals["epsilon"], "epsilon")
            if run_id in epsilon_by_run and epsilon_by_run[run_id] != epsilon:
                raise ValueError("conflicting epsilon for admission run")
            epsilon_by_run[run_id] = epsilon
    output_rows = []
    conditions = sorted({str(row["condition"]) for row in audits}) + ["ALL"]
    for condition in conditions:
        selected_audits = [row for row in audits if condition == "ALL" or row["condition"] == condition]
        selected_ledger = [row for row in ledger if condition == "ALL" or row["condition"] == condition]
        count = sum(condition == "ALL" or row["condition"] == condition for row in prompts)
        result = summarize_group(selected_audits, selected_ledger, count, args.risk_tolerance, epsilon_by_run)
        for phase in ("test", "ALL"):
            output_rows.append({"dataset": dataset, "condition": condition, "phase": phase, "method": args.method, **result})
    output_csv, output_json = Path(args.output_csv), Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    output_json.write_text(json.dumps(output_rows, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[rq3-summary] wrote {output_csv}")
    print(f"[rq3-summary] wrote {output_json}")


if __name__ == "__main__":
    main()
