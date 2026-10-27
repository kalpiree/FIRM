#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", default="firm_blackbox_llm/outputs")
    parser.add_argument("--mode", choices=["rq1", "rq2"], default="rq1")
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("[finalize]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    run_name = args.run_name

    prompts = output_root / "prompts" / f"{run_name}.jsonl"
    rankings = output_root / "llm_rankings" / f"{run_name}.rankings.jsonl"
    shard_pattern = str(output_root / "llm_rankings" / f"{run_name}.shard*-of-*.rankings.jsonl")
    summary_csv = output_root / "tables" / f"{run_name}.summary.csv"
    summary_json = output_root / "tables" / f"{run_name}.summary.json"
    main_table = output_root / "tables" / f"{run_name}.main_table.csv"
    condition_table = output_root / "tables" / f"{run_name}.condition_table.csv"
    audit_json = output_root / "manifests" / f"{run_name}.audit.json"
    rq2_table = output_root / "tables" / f"{run_name}.rq2_shift_table.csv"
    rq2_json = output_root / "tables" / f"{run_name}.rq2_shift_table.json"
    rq2_points = output_root / "tables" / f"{run_name}.rq2_plot_points.csv"
    rq2_curves = output_root / "tables" / f"{run_name}.rq2_round_curves.csv"
    rq2_delays = output_root / "tables" / f"{run_name}.rq2_user_delays.csv"
    rq2_plot_json = output_root / "tables" / f"{run_name}.rq2_plot_values.json"

    run(
        [
            sys.executable,
            "firm_blackbox_llm/scripts/merge_rankings.py",
            "--inputs",
            shard_pattern,
            "--output",
            str(rankings),
        ]
    )
    run(
        [
            sys.executable,
            "firm_blackbox_llm/scripts/summarize_llm_rankings.py",
            "--input",
            str(rankings),
            "--output-csv",
            str(summary_csv),
            "--output-json",
            str(summary_json),
        ]
    )
    if args.mode == "rq1":
        run(
            [
                sys.executable,
                "firm_blackbox_llm/scripts/build_rq1_tables.py",
                "--summary-csv",
                str(summary_csv),
                "--main-output",
                str(main_table),
                "--condition-output",
                str(condition_table),
            ]
        )
    else:
        run(
            [
                sys.executable,
                "firm_blackbox_llm/scripts/summarize_rq2_shift.py",
                "--input",
                str(rankings),
                "--output-csv",
                str(rq2_table),
                "--output-json",
                str(rq2_json),
            ]
        )
        run(
            [
                sys.executable,
                "firm_blackbox_llm/scripts/export_rq2_plot_values.py",
                "--input",
                str(rankings),
                "--run-name",
                run_name,
                "--points-csv",
                str(rq2_points),
                "--curves-csv",
                str(rq2_curves),
                "--delays-csv",
                str(rq2_delays),
                "--output-json",
                str(rq2_plot_json),
            ]
        )

    run(
        [
            sys.executable,
            "firm_blackbox_llm/scripts/audit_rq1_run.py",
            "--prompts",
            str(prompts),
            "--rankings",
            str(rankings),
            "--summary-csv",
            str(summary_csv),
            "--output",
            str(audit_json),
        ]
    )
    audit = json.loads(audit_json.read_text(encoding="utf-8"))
    if args.require_complete and not audit.get("complete"):
        print(
            f"[finalize] incomplete run={run_name} "
            f"rankings={audit.get('ranking_count')} missing={audit.get('missing_count')}",
            flush=True,
        )
        raise SystemExit(2)
    print(
        f"[finalize] run={run_name} complete={audit.get('complete')} "
        f"rankings={audit.get('ranking_count')} missing={audit.get('missing_count')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
