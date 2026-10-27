#!/usr/bin/env python3


from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="Input JSONL files or glob patterns.")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def expand_inputs(patterns: list[str]) -> list[Path]:
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(match) for match in matches)
        else:
            paths.append(Path(pattern))
    return paths


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    written = 0
    inputs = expand_inputs(args.inputs)
    with output.open("w", encoding="utf-8") as dst:
        for path in inputs:
            if not path.exists():
                print(f"[merge-rankings] skip missing {path}")
                continue
            with path.open(encoding="utf-8") as src:
                for line in src:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    prompt_id = str(row.get("prompt_id", ""))
                    if prompt_id in seen:
                        continue
                    seen.add(prompt_id)
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
    print(f"[merge-rankings] inputs={len(inputs)} written={written} output={output}")


if __name__ == "__main__":
    main()
