#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def avg(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key, 0.0)) for row in rows]
    return round(mean(values), 6) if values else 0.0


def first_hit_delay(rows: list[dict[str, Any]], start_round_key: str) -> int | None:
    ordered = sorted(rows, key=lambda row: int(row.get("round_idx", 0)))
    for row in ordered:
        if float(row.get("hit@10", 0.0)) >= 1.0:
            meta = row.get("condition_meta") or {}
            start_round = int(meta.get(start_round_key, int(row.get("round_idx", 0))))
            return max(0, int(row.get("round_idx", 0)) - start_round)
    return None


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input))
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_method_user_condition: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        method = str(row.get("method", ""))
        condition = str(row.get("condition", ""))
        user_idx = int(row.get("user_idx", -1))
        by_method[method].append(row)
        by_method_user_condition[(method, user_idx, condition)].append(row)

    output_rows = []
    for method, method_rows in sorted(by_method.items()):
        transient_burst = [row for row in method_rows if row.get("condition_phase") == "transient_burst"]
        transient_recovery = [row for row in method_rows if row.get("condition_phase") == "transient_recovery"]
        sustained_pre = [row for row in method_rows if row.get("condition_phase") == "sustained_pre_shift"]
        sustained_post = [row for row in method_rows if row.get("condition_phase") == "sustained_post_shift"]

        recovery_delays = []
        adaptation_delays = []
        for (key_method, _user_idx, condition), group_rows in by_method_user_condition.items():
            if key_method != method:
                continue
            if condition == "transient":
                recovery_rows = [row for row in group_rows if row.get("condition_phase") == "transient_recovery"]
                delay = first_hit_delay(recovery_rows, "transient_burst_length")
                if delay is not None:
                    recovery_delays.append(delay)
            elif condition == "sustained_shift":
                post_rows = [row for row in group_rows if row.get("condition_phase") == "sustained_post_shift"]
                delay = first_hit_delay(post_rows, "sustained_shift_change_point")
                if delay is not None:
                    adaptation_delays.append(delay)

        output_rows.append(
            {
                "method": method,
                "transient_burst_n": len(transient_burst),
                "transient_burst_hr@10": avg(transient_burst, "hit@10"),
                "transient_burst_ndcg@10": avg(transient_burst, "ndcg@10"),
                "transient_recovery_n": len(transient_recovery),
                "transient_recovery_hr@10": avg(transient_recovery, "hit@10"),
                "transient_recovery_ndcg@10": avg(transient_recovery, "ndcg@10"),
                "recovery_users_hit": len(recovery_delays),
                "avg_recovery_delay": round(mean(recovery_delays), 6) if recovery_delays else "",
                "sustained_pre_n": len(sustained_pre),
                "sustained_pre_hr@10": avg(sustained_pre, "hit@10"),
                "sustained_pre_ndcg@10": avg(sustained_pre, "ndcg@10"),
                "sustained_post_n": len(sustained_post),
                "sustained_post_hr@10": avg(sustained_post, "hit@10"),
                "sustained_post_ndcg@10": avg(sustained_post, "ndcg@10"),
                "adaptation_users_hit": len(adaptation_delays),
                "avg_adaptation_delay": round(mean(adaptation_delays), 6) if adaptation_delays else "",
            }
        )

    fieldnames = [
        "method",
        "transient_burst_n",
        "transient_burst_hr@10",
        "transient_burst_ndcg@10",
        "transient_recovery_n",
        "transient_recovery_hr@10",
        "transient_recovery_ndcg@10",
        "recovery_users_hit",
        "avg_recovery_delay",
        "sustained_pre_n",
        "sustained_pre_hr@10",
        "sustained_pre_ndcg@10",
        "sustained_post_n",
        "sustained_post_hr@10",
        "sustained_post_ndcg@10",
        "adaptation_users_hit",
        "avg_adaptation_delay",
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
    print(f"[rq2-summary] wrote {output_csv}")
    print(f"[rq2-summary] wrote {output_json}")


if __name__ == "__main__":
    main()
