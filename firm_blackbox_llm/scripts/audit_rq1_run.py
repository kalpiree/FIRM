#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--rankings", default=None)
    parser.add_argument("--summary-csv", default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def count_by_condition_method(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        counts[(str(row.get("condition", "")), str(row.get("method", "")))] += 1
    return {f"{condition}/{method}": count for (condition, method), count in sorted(counts.items())}


def duplicate_ids(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("prompt_id", "")) for row in rows if row.get("prompt_id"))
    return {prompt_id: count for prompt_id, count in counts.items() if count > 1}


def completion_audit(prompts: list[dict[str, Any]], rankings: list[dict[str, Any]]) -> dict[str, Any]:
    def valid_ids(rows: list[dict[str, Any]]) -> list[str]:
        return [row["prompt_id"] for row in rows
                if isinstance(row.get("prompt_id"), str) and row["prompt_id"]]

    prompt_ids, ranking_ids = valid_ids(prompts), valid_ids(rankings)
    prompt_set, ranking_set = set(prompt_ids), set(ranking_ids)
    prompt_duplicates, ranking_duplicates = duplicate_ids(prompts), duplicate_ids(rankings)
    missing, extra = sorted(prompt_set - ranking_set), sorted(ranking_set - prompt_set)
    invalid_prompts, invalid_rankings = len(prompts) - len(prompt_ids), len(rankings) - len(ranking_ids)
    return {
        "prompt_count": len(prompts), "unique_prompt_ids": len(prompt_set),
        "ranking_count": len(rankings), "unique_ranking_prompt_ids": len(ranking_set),
        "complete": bool(prompts) and prompt_set == ranking_set
                    and not prompt_duplicates and not ranking_duplicates
                    and not invalid_prompts and not invalid_rankings,
        "missing_count": len(missing), "extra_ranking_count": len(extra),
        "invalid_prompt_id_count": invalid_prompts, "invalid_ranking_prompt_id_count": invalid_rankings,
        "duplicate_prompt_ids": prompt_duplicates, "duplicate_ranking_prompt_ids": ranking_duplicates,
        "missing_prompt_ids_sample": missing[:25], "extra_ranking_ids_sample": extra[:25],
    }


def load_summary(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    prompts_path = Path(args.prompts)
    rankings_path = Path(args.rankings) if args.rankings else None
    summary_path = Path(args.summary_csv) if args.summary_csv else None
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = load_jsonl(prompts_path)
    rankings = load_jsonl(rankings_path) if rankings_path else []
    summary_rows = load_summary(summary_path)
    payload = {
        "prompts_path": str(prompts_path),
        "rankings_path": str(rankings_path) if rankings_path else None,
        "summary_csv": str(summary_path) if summary_path else None,
        "prompts_sha256": file_sha256(prompts_path),
        "rankings_sha256": file_sha256(rankings_path) if rankings_path else None,
        **completion_audit(prompts, rankings),
        "prompt_counts_by_condition_method": count_by_condition_method(prompts),
        "ranking_counts_by_condition_method": count_by_condition_method(rankings),
        "summary_rows": summary_rows,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[rq1-audit] prompts={payload['prompt_count']} rankings={payload['ranking_count']} "
        f"missing={payload['missing_count']} complete={payload['complete']} output={output_path}"
    )


if __name__ == "__main__":
    main()
