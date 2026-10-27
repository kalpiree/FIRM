#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PARAM_KEYS = [
    "seed",
    "negatives",
    "context_cap",
    "recent_window",
    "decay_tau",
    "ltt_risk_tolerance",
    "care_alpha",
    "care_delay_window",
    "care_retention_gamma",
    "care_validation_threshold",
    "random_noise_prob",
    "transient_burst_length",
    "sustained_shift_change_point",
]

RANKING_METRICS = [
    "n",
    "hr@10",
    "ndcg@10",
    "spurious@10",
    "admrisk",
    "json_parse_rate",
    "avg_seconds",
]

RQ3_METRICS = [
    "support_auc_reliable_gt_unreliable",
    "support_gap",
    "weight_gap",
    "mean_context_admrisk",
    "empirical_violation_rate",
    "mean_controller_risk",
    "mean_risk_upper",
    "risk_upper_violation_rate",
    "certified_rate",
    "mean_validation_records",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="firm_blackbox_llm/outputs")
    parser.add_argument("--run-prefix", default=None)
    parser.add_argument("--variants", nargs="*", default=[])
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Explicit mapping in variant=run_name format. Can be passed multiple times.",
    )
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_runs(args: argparse.Namespace) -> list[tuple[str, str]]:
    explicit = []
    for entry in args.run:
        if "=" not in entry:
            raise ValueError(f"--run must use variant=run_name format: {entry}")
        variant, run_name = entry.split("=", 1)
        explicit.append((variant, run_name))
    if explicit:
        return explicit
    if not args.run_prefix:
        raise ValueError("Provide --run-prefix with --variants, or one or more --run variant=run_name entries.")
    if not args.variants:
        raise ValueError("--variants is required when --run-prefix is used.")
    return [(variant, f"{args.run_prefix}_{variant}") for variant in args.variants]


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def event_is_unreliable(event: dict[str, Any]) -> bool:
    return str(event.get("source", "observed")) != "observed"


def empty_prompt_aggregate() -> dict[str, Any]:
    return {
        "dataset": "",
        "prompt_count": 0,
        "prompt_chars": 0.0,
        "context_events": 0.0,
        "context_weight_mass": 0.0,
        "nonzero_context_events": 0.0,
        "context_unreliable_rate": 0.0,
        "context_unreliable_rate_n": 0,
        "controller_risk": 0.0,
        "controller_risk_n": 0,
        "risk_upper": 0.0,
        "risk_upper_n": 0,
        "certified": 0.0,
        "certified_n": 0,
        "validation_records": 0.0,
        "validation_records_n": 0,
        "params": {},
    }


def accumulate_prompt(group: dict[str, Any], row: dict[str, Any]) -> None:
    group["dataset"] = group["dataset"] or str(row.get("dataset", ""))
    group["prompt_count"] += 1
    group["prompt_chars"] += len(str(row.get("prompt", "")))

    params = group["params"]
    for key in PARAM_KEYS:
        if key not in params and row.get(key) is not None:
            params[key] = row.get(key)

    context = row.get("context") or []
    if isinstance(context, list):
        group["context_events"] += len(context)
        group["context_weight_mass"] += sum(as_float(event.get("weight", 1.0), 1.0) for event in context)
        group["nonzero_context_events"] += sum(1 for event in context if as_float(event.get("weight", 1.0), 1.0) > 0)
        if context and all(isinstance(event.get("source"), str) and event["source"] for event in context):
            unreliable = sum(1 for event in context if event_is_unreliable(event))
            group["context_unreliable_rate"] += unreliable / len(context)
            group["context_unreliable_rate_n"] += 1

    payload = row.get("method_payload") or {}
    if isinstance(payload, dict):
        if payload.get("risk") is not None:
            group["controller_risk"] += as_float(payload.get("risk"))
            group["controller_risk_n"] += 1
        if payload.get("risk_upper") is not None:
            group["risk_upper"] += as_float(payload.get("risk_upper"))
            group["risk_upper_n"] += 1
        if payload.get("certified") is not None:
            group["certified"] += 1.0 if payload.get("certified") else 0.0
            group["certified_n"] += 1
        if payload.get("validation_records") is not None:
            group["validation_records"] += as_float(payload.get("validation_records"))
            group["validation_records_n"] += 1


def load_prompt_groups(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(empty_prompt_aggregate)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            condition = str(row.get("condition", ""))
            method = str(row.get("method", ""))
            accumulate_prompt(groups[(condition, method)], row)
            accumulate_prompt(groups[("ALL", method)], row)
    return dict(groups)


def finalize_prompt_stats(group: dict[str, Any] | None) -> dict[str, Any]:
    if not group:
        return {
            "dataset": "",
            "prompt_count": 0,
            "mean_prompt_chars": "",
            "mean_context_events": "",
            "mean_context_weight_mass": "",
            "mean_nonzero_context_events": "",
            "mean_context_unreliable_rate": "",
            "prompt_mean_controller_risk": "",
            "prompt_mean_risk_upper": "",
            "prompt_certified_rate": "",
            "prompt_mean_validation_records": "",
            **{key: "" for key in PARAM_KEYS},
        }
    count = int(group["prompt_count"])

    def mean_field(total_key: str) -> float | str:
        return round(float(group[total_key]) / count, 6) if count else ""

    def conditional_mean(total_key: str, n_key: str) -> float | str:
        n = int(group[n_key])
        return round(float(group[total_key]) / n, 6) if n else ""

    params = group.get("params") or {}
    return {
        "dataset": group.get("dataset", ""),
        "prompt_count": count,
        "mean_prompt_chars": mean_field("prompt_chars"),
        "mean_context_events": mean_field("context_events"),
        "mean_context_weight_mass": mean_field("context_weight_mass"),
        "mean_nonzero_context_events": mean_field("nonzero_context_events"),
        "mean_context_unreliable_rate": (conditional_mean("context_unreliable_rate", "context_unreliable_rate_n")
                                        if group["context_unreliable_rate_n"] == count else ""),
        "prompt_mean_controller_risk": conditional_mean("controller_risk", "controller_risk_n"),
        "prompt_mean_risk_upper": conditional_mean("risk_upper", "risk_upper_n"),
        "prompt_certified_rate": conditional_mean("certified", "certified_n"),
        "prompt_mean_validation_records": conditional_mean("validation_records", "validation_records_n"),
        **{key: params.get(key, "") for key in PARAM_KEYS},
    }


def load_ranking_summary(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = read_csv(path)
    return {(str(row.get("condition", "")), str(row.get("method", ""))): row for row in rows}


def load_rq3_summary(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = read_csv(path)
    return {
        (str(row.get("condition", "")), str(row.get("method", ""))): row
        for row in rows
        if str(row.get("phase", "")) == "ALL"
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_rows: list[dict[str, Any]] = []

    for variant, run_name in parse_runs(args):
        prompts_path = output_root / "prompts" / f"{run_name}.jsonl"
        summary_path = output_root / "tables" / f"{run_name}.summary.csv"
        audit_path = output_root / "manifests" / f"{run_name}.audit.json"
        rq3_path = output_root / "tables" / f"{run_name}.rq3_validation.csv"

        prompt_groups = load_prompt_groups(prompts_path)
        ranking_groups = load_ranking_summary(summary_path)
        rq3_groups = load_rq3_summary(rq3_path)
        audit = read_json(audit_path)
        keys = sorted(set(prompt_groups) | set(ranking_groups) | set(rq3_groups))
        if not keys:
            keys = [("", "")]

        for condition, method in keys:
            prompt_stats = finalize_prompt_stats(prompt_groups.get((condition, method)))
            ranking = ranking_groups.get((condition, method), {})
            rq3 = rq3_groups.get((condition, method), {})
            row = {
                "variant": variant,
                "run_name": run_name,
                "dataset": prompt_stats.pop("dataset"),
                "condition": condition,
                "method": method,
                "audit_complete": audit.get("complete", ""),
                "audit_missing_count": audit.get("missing_count", ""),
                "audit_ranking_count": audit.get("ranking_count", ""),
                **prompt_stats,
                **{f"ranking_{key}": ranking.get(key, "") for key in RANKING_METRICS},
                **{f"rq3_{key}": rq3.get(key, "") for key in RQ3_METRICS},
            }
            output_rows.append(row)

    fieldnames = [
        "variant",
        "run_name",
        "dataset",
        "condition",
        "method",
        "audit_complete",
        "audit_missing_count",
        "audit_ranking_count",
        "prompt_count",
        "ranking_n",
        "ranking_hr@10",
        "ranking_ndcg@10",
        "ranking_spurious@10",
        "ranking_admrisk",
        "ranking_json_parse_rate",
        "ranking_avg_seconds",
        "mean_prompt_chars",
        "mean_context_events",
        "mean_context_weight_mass",
        "mean_nonzero_context_events",
        "mean_context_unreliable_rate",
        "prompt_mean_controller_risk",
        "prompt_mean_risk_upper",
        "prompt_certified_rate",
        "prompt_mean_validation_records",
        *PARAM_KEYS,
        *[f"rq3_{key}" for key in RQ3_METRICS],
    ]
    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    output_json.write_text(json.dumps(output_rows, indent=2), encoding="utf-8")
    print(f"[rq4-summary] wrote {output_csv}")
    print(f"[rq4-summary] wrote {output_json}")


if __name__ == "__main__":
    main()
