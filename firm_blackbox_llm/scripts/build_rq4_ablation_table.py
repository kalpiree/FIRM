#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from typing import Any


ABLATION_ROWS = (
    ("care_euclidean", "Cosine Similarity"),
    ("care_no_retention", "w/o Retention"),
    ("care_binary_weight", "Binary Weight"),
    ("care_no_delayed_validation", "w/o Delayed Validation"),
    ("care_no_anytime", "w/o Anytime Control"),
    ("care_no_utility", "w/o Utility"),
    ("care", r"\textsc{CARE}"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", default="firm_blackbox_llm/outputs")
    parser.add_argument("--risk-tolerance", type=float, default=0.10)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-latex", required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: Any) -> float | None:
    try:
        if value is None or value == "" or isinstance(value, bool):
            return None
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def macro_metric(summary_rows: list[dict[str, str]], method: str, metric: str) -> float | None:
    values = []
    for row in summary_rows:
        if row.get("method") != method:
            continue
        value = as_float(row.get(metric))
        if value is None:
            return None
        values.append(value)
    return round(mean(values), 6) if values else None


def shift_delay(rq2_rows: list[dict[str, str]], method: str) -> float | None:
    for row in rq2_rows:
        if row.get("method") == method:
            return as_float(row.get("avg_adaptation_delay"))
    return None


def fmt(value: float | None) -> str:
    return "--" if value is None else f"{value:.4f}"


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    summary_path = output_root / "tables" / f"{args.run_name}.summary.csv"
    rq2_path = output_root / "tables" / f"{args.run_name}.rq2_shift_table.csv"

    summary_rows = read_csv(summary_path)
    rq2_rows = read_csv(rq2_path)

    output_rows = []
    latex_lines = []
    for method, label in ABLATION_ROWS:
        ndcg = macro_metric(summary_rows, method, "ndcg@10")
        admrisk = macro_metric(summary_rows, method, "admrisk")
        delay = shift_delay(rq2_rows, method)
        fcp = None
        output_rows.append(
            {
                "variant": label.replace(r"\textsc{CARE}", "CARE"),
                "method": method,
                "ndcg@10": "" if ndcg is None else f"{ndcg:.6f}",
                "admrisk": "" if admrisk is None else f"{admrisk:.6f}",
                "shift_delay": "" if delay is None else f"{delay:.6f}",
                "fcp": "" if fcp is None else f"{fcp:.6f}",
            }
        )
        latex_lines.append(f"{label:<22} & {fmt(ndcg)} & {fmt(admrisk)} & {fmt(delay)} & {fmt(fcp)} \\\\")

    output_csv = Path(args.output_csv)
    output_latex = Path(args.output_latex)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_latex.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "method", "ndcg@10", "admrisk", "shift_delay", "fcp"])
        writer.writeheader()
        writer.writerows(output_rows)
    output_latex.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
    print(f"[rq4-ablation] wrote {output_csv}")
    print(f"[rq4-ablation] wrote {output_latex}")


if __name__ == "__main__":
    main()
