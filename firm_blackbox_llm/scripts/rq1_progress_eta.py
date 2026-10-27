#!/usr/bin/env python3


from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="firm_blackbox_llm/outputs")
    parser.add_argument("--run-name", action="append", required=True)
    parser.add_argument("--expected-prompts", type=int, default=None)
    return parser.parse_args()


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "?"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def ranking_paths(output_root: Path, run_name: str) -> list[Path]:
    shard_pattern = output_root / "llm_rankings" / f"{run_name}.shard*-of-*.rankings.jsonl"
    paths = [Path(path) for path in sorted(glob.glob(str(shard_pattern)))]
    merged = output_root / "llm_rankings" / f"{run_name}.rankings.jsonl"
    if not paths and merged.exists():
        paths = [merged]
    return paths


def load_ranking_state(paths: list[Path]) -> dict[str, Any]:
    prompt_ids: set[str] = set()
    completed_times = []
    seconds = []
    rows = 0
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rows += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prompt_id = str(row.get("prompt_id", ""))
                if prompt_id:
                    prompt_ids.add(prompt_id)
                if row.get("completed_at_epoch") is not None:
                    completed_times.append(float(row["completed_at_epoch"]))
                if row.get("seconds") is not None:
                    seconds.append(float(row["seconds"]))
    return {
        "rows": rows,
        "unique": len(prompt_ids) if prompt_ids else rows,
        "completed_times": completed_times,
        "avg_prompt_seconds": sum(seconds) / len(seconds) if seconds else None,
    }


def report_one(output_root: Path, run_name: str, expected_prompts: int | None) -> dict[str, Any]:
    prompts_path = output_root / "prompts" / f"{run_name}.jsonl"
    total = count_jsonl(prompts_path)
    if total == 0 and expected_prompts is not None:
        total = expected_prompts
    paths = ranking_paths(output_root, run_name)
    state = load_ranking_state(paths)
    completed = min(state["unique"], total) if total else state["unique"]
    remaining = max(0, total - completed) if total else 0
    pct = (completed / total * 100.0) if total else 0.0

    now = time.time()
    eta_seconds = None
    throughput = None
    completed_times = state["completed_times"]
    if completed > 0 and completed_times:
        started = min(completed_times)
        elapsed = max(1.0, now - started)
        throughput = completed / elapsed
        eta_seconds = remaining / throughput if throughput > 0 else None

    return {
        "run": run_name,
        "total": total,
        "completed": completed,
        "remaining": remaining,
        "pct": pct,
        "eta_seconds": eta_seconds,
        "throughput": throughput,
        "avg_prompt_seconds": state["avg_prompt_seconds"],
        "paths": paths,
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    rows = [report_one(output_root, run_name, args.expected_prompts) for run_name in args.run_name]

    print("run,total,done,remaining,pct,throughput_prompt_per_s,avg_prompt_s,eta,shard_files")
    for row in rows:
        print(
            ",".join(
                [
                    row["run"],
                    str(row["total"]),
                    str(row["completed"]),
                    str(row["remaining"]),
                    f"{row['pct']:.2f}%",
                    f"{row['throughput']:.3f}" if row["throughput"] else "?",
                    f"{row['avg_prompt_seconds']:.3f}" if row["avg_prompt_seconds"] else "?",
                    fmt_duration(row["eta_seconds"]),
                    str(len(row["paths"])),
                ]
            )
        )

    total = sum(row["total"] for row in rows)
    completed = sum(row["completed"] for row in rows)
    remaining = max(0, total - completed)
    pct = (completed / total * 100.0) if total else 0.0
    throughputs = [row["throughput"] for row in rows if row["throughput"]]
    aggregate_throughput = sum(throughputs) if throughputs else None
    aggregate_eta = remaining / aggregate_throughput if aggregate_throughput else None
    print(
        ",".join(
            [
                "TOTAL",
                str(total),
                str(completed),
                str(remaining),
                f"{pct:.2f}%",
                f"{aggregate_throughput:.3f}" if aggregate_throughput else "?",
                "?",
                fmt_duration(aggregate_eta),
                str(sum(len(row["paths"]) for row in rows)),
            ]
        )
    )


if __name__ == "__main__":
    main()
