#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_rq1_prompts as rq

COMPONENTS = (
    ("evidence_weighting", "Evidence-density and weighting"),
    ("delayed_validation", "Delayed validation"),
    ("policy_monitor_selection", "Policy monitoring and selection"),
    ("commit", "Memory commit"),
    ("controller_overhead", "Controller overhead"),
    ("llm_generation", "LLM generation"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", default="movielens1m")
    parser.add_argument("--dataset-path", default="firm_blackbox_llm/data/kcore5/movielens1m.csv")
    parser.add_argument("--item-metadata", default=None)
    parser.add_argument("--sampled-users-input", default=None)
    parser.add_argument("--sampled-users-output", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-users", type=int, default=500)
    parser.add_argument("--user-sample-mode", choices=["first", "random"], default="random")
    parser.add_argument("--max-rounds-per-user", type=int, default=4)
    parser.add_argument("--negatives", type=int, default=99)
    parser.add_argument("--context-cap", type=int, default=30)
    parser.add_argument("--ltt-risk-tolerance", type=float, default=None)
    parser.add_argument("--care-alpha", type=float, default=None)
    parser.add_argument("--care-delay-window", type=int, default=None)
    parser.add_argument("--care-retention-gamma", type=float, default=None)
    parser.add_argument("--care-validation-threshold", type=float, default=None)
    parser.add_argument("--transient-burst-length", type=int, default=3)
    parser.add_argument("--sustained-shift-change-point", type=int, default=3)
    parser.add_argument("--random-noise-prob", type=float, default=0.05)
    parser.add_argument("--conditions", nargs="+", default=["transient", "exposure_induced", "sustained_shift"])
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--controller-config", default=None)
    parser.add_argument("--policy-utilities", default=None)
    parser.add_argument("--controller-inputs", default=None)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--llm-summary-csv", default=None)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-latex", required=True)
    return parser.parse_args()


def experiment_args(args: argparse.Namespace) -> argparse.Namespace:
    argv = ["--methods", "care", "--conditions", *args.conditions]
    names = (
        "dataset_name", "dataset_path", "item_metadata", "sampled_users_input",
        "sampled_users_output", "seed", "max_users", "user_sample_mode",
        "max_rounds_per_user", "negatives", "context_cap", "ltt_risk_tolerance",
        "care_alpha", "care_delay_window", "care_retention_gamma",
        "care_validation_threshold", "transient_burst_length",
        "sustained_shift_change_point", "random_noise_prob",
    )
    for name in names:
        value = getattr(args, name)
        if value not in (None, ""):
            argv.extend(["--" + name.replace("_", "-"), str(value)])
    root = os.environ.get("FIRM_CONTROLLER_INPUT_ROOT", "")
    for name in ("embeddings", "controller_config", "policy_utilities", "controller_inputs"):
        value = getattr(args, name) or os.environ.get("FIRM_RQ1_" + name.upper()) or os.environ.get("FIRM_" + name.upper())
        if not value and root and name != "controller_inputs":
            value = str(Path(root) / "{dataset}" / "seed{seed}" / "{variant}" / (name + ".json"))
        if value:
            value = value.replace("{dataset}", args.dataset_name).replace("{seed}", str(args.seed)).replace("{variant}", args.variant)
            argv.extend(["--" + name.replace("_", "-"), value])
    return rq.parse_args(argv)


def read_llm_seconds(path: str | None, conditions: list[str]) -> float | None:
    if not path or not Path(path).exists():
        return None
    seconds, count = 0.0, 0
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("method") == "care" and row.get("condition") in conditions]
    if {row["condition"] for row in rows} != set(conditions):
        return None
    for row in rows:
        if row.get("avg_seconds") in (None, "") or row.get("n") in (None, ""):
            return None
        value, n = float(row["avg_seconds"]), int(row["n"])
        if not math.isfinite(value) or value < 0 or n < 1:
            raise ValueError("LLM timing summary requires finite nonnegative seconds and positive counts")
        seconds += value * n
        count += n
    return seconds / count if count else None


def profile_totals(audits: list[dict]) -> tuple[dict[str, float], int]:
    totals = dict.fromkeys([key for key, _ in COMPONENTS if key != "llm_generation"], 0.0)
    seen = set()
    for audit in audits:
        if audit.get("method") != "care" or audit.get("phase") != "test":
            continue
        key = (audit.get("run_id"), audit.get("condition"), audit.get("method"), audit.get("round_idx"))
        if key in seen:
            raise ValueError("duplicate controller timing audit")
        seen.add(key)
        timing = audit.get("timings_ms")
        if timing is None:
            raise ValueError("controller audit has no measured timings_ms")
        measured = {}
        for component in ("evidence_weighting", "delayed_validation", "policy_monitor_selection", "commit", "total"):
            value = float(timing[component]) / 1000.0
            if not math.isfinite(value) or value < 0:
                raise ValueError("controller timings must be finite and nonnegative")
            measured[component] = value
        stages = sum(measured[key] for key in measured if key != "total")
        if stages > measured["total"] + 1e-9:
            raise ValueError("controller component timings exceed total")
        for component in ("evidence_weighting", "delayed_validation", "policy_monitor_selection", "commit"):
            totals[component] += measured[component]
        totals["controller_overhead"] += max(0.0, measured["total"] - stages)
    if not seen:
        raise ValueError("no measured test-round controller timings")
    return totals, len(seen)


def fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 1:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds:.3f} s"


def main() -> None:
    args = parse_args()
    records, audits, _ledger, _totals = rq.build_experiment(experiment_args(args), profile=True)
    totals, batches = profile_totals(audits)
    prompt_count = sum(row.get("method") == "care" for row in records)
    llm_seconds = read_llm_seconds(args.llm_summary_csv, args.conditions)
    totals["llm_generation"] = None if llm_seconds is None else llm_seconds * prompt_count
    total_per_batch = None if llm_seconds is None else sum(totals.values()) / batches
    rows, latex_lines = [], []
    for key, label in COMPONENTS:
        seconds = totals[key]
        per_batch = None if seconds is None else seconds / batches
        share = per_batch / total_per_batch if per_batch is not None and total_per_batch else None
        rows.append({
            "component": label,
            "time_per_batch_seconds": "" if per_batch is None else f"{per_batch:.9f}",
            "time_per_batch": fmt_time(per_batch),
            "share": "" if share is None else f"{share:.6f}",
            "share_percent": "" if share is None else f"{share * 100:.2f}%",
            "batches": batches,
            "measurement_basis": "measured_prompt_mean_scaled_to_profiled_prompt_count" if key == "llm_generation" and per_batch is not None else ("unavailable" if per_batch is None else "measured_controller_rounds"),
        })
        share_text = "" if share is None else f"{share * 100:.2f}\\%"
        latex_lines.append(f"{label} & {fmt_time(per_batch)} & {share_text} " + r"\\")
    rows.append({"component": "Total", "time_per_batch_seconds": "" if total_per_batch is None else f"{total_per_batch:.9f}",
                 "time_per_batch": fmt_time(total_per_batch), "share": "" if total_per_batch is None else "1.000000",
                 "share_percent": "" if total_per_batch is None else "100.00%", "batches": batches,
                 "measurement_basis": "unavailable" if total_per_batch is None else "controller_plus_scaled_llm"})
    latex_lines.append(r"\midrule")
    latex_lines.append(f"Total & {fmt_time(total_per_batch)} & " + (r"100\%" if total_per_batch is not None else "") + r" \\")
    output_csv, output_latex = Path(args.output_csv), Path(args.output_latex)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_latex.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output_latex.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
    print(f"[runtime-breakdown] batches={batches} prompts={prompt_count}")
    print(f"[runtime-breakdown] wrote {output_csv}")
    print(f"[runtime-breakdown] wrote {output_latex}")


if __name__ == "__main__":
    main()
