#!/usr/bin/env python3


from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-strategy", choices=["modulo", "hash"], default="modulo")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    return parser.parse_args()


def ranking_identity(args: argparse.Namespace) -> dict[str, Any]:
    model_path = Path(args.model_path).expanduser()
    model_reference = str(model_path.resolve()) if model_path.exists() else args.model_path
    return {
        "model": args.model_name or Path(args.model_path).name,
        "model_path": model_reference,
        "generation_config": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "dtype": args.dtype,
        },
    }


def validate_record_contract(row: dict[str, Any]) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("prompt_id"), str) or not row["prompt_id"].strip():
        raise ValueError("ranking requires a nonempty prompt_id")
    if row.get("run_id") is not None and (not isinstance(row["run_id"], str) or not row["run_id"].strip()):
        raise ValueError("run_id must be a nonempty string when supplied")
    ledger = row.get("admission_totals")
    if ledger is None:
        return
    if not isinstance(ledger, dict) or not isinstance(ledger.get("run_id"), str) or not ledger["run_id"].strip():
        raise ValueError("admission ledger requires a nonempty run_id")
    if row.get("run_id") is not None and ledger["run_id"] != row["run_id"]:
        raise ValueError("admission ledger run_id disagrees with ranking run_id")
    if ledger.get("definition") != "once_only_test_event_admission_mass" or "d_gt" not in ledger:
        raise ValueError("ranking requires once-only event-admission accounting and d_gt")
    value = ledger["d_gt"]
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("d_gt must be a finite value in [0, 1], or null when unknown")


def load_done(path: Path, identity: dict[str, Any]) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid ranking JSON; repair the file or use a new output path") from exc
            validate_record_contract(row)
            for key, expected in identity.items():
                if row.get(key) != expected:
                    raise ValueError(f"{path}:{line_number}: existing {key} does not match this ranking run; use a new output path")
            if row["prompt_id"] in done:
                raise ValueError(f"{path}:{line_number}: duplicate ranking prompt_id {row['prompt_id']!r}")
            done.add(row["prompt_id"])
    return done


def prompt_shard(row: dict[str, Any], line_index: int, num_shards: int, strategy: str) -> int:
    if strategy == "hash":
        digest = hashlib.sha256(row["prompt_id"].encode("utf-8")).hexdigest()
        return int(digest, 16) % num_shards
    return line_index % num_shards


def read_prompts(
    path: Path,
    limit: int | None,
    num_shards: int,
    shard_index: int,
    shard_strategy: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_record_contract(row)
            if prompt_shard(row, line_index, num_shards, shard_strategy) != shard_index:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def torch_dtype(dtype_name: str):
    import torch

    if dtype_name == "auto":
        return "auto"
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def format_chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    snippet = text[start : end + 1]
    try:
        payload = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def parse_ranking(text: str, candidate_keys: list[str]) -> tuple[list[str], bool]:
    payload = extract_json_object(text)
    parsed_from_json = False
    keys: list[str] = []
    if payload is not None and isinstance(payload.get("ranking"), list):
        keys = [str(key).strip() for key in payload["ranking"]]
        parsed_from_json = True
    if not keys:
        pattern = re.compile(r"\bC\d{3}\b")
        keys = pattern.findall(text)
    valid = set(candidate_keys)
    deduped = []
    for key in keys:
        if key in valid and key not in deduped:
            deduped.append(key)
    deduped.extend(key for key in candidate_keys if key not in deduped)
    return deduped, parsed_from_json


def score_ranking(
    ranking: list[str],
    true_key: str,
    spurious_keys: list[str] | None = None,
    k: int = 10,
) -> dict[str, float | int | None]:
    try:
        rank = ranking.index(true_key) + 1
    except ValueError:
        rank = None
    hit = 1.0 if rank is not None and rank <= k else 0.0
    ndcg = 1.0 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0
    spurious_set = set(spurious_keys or [])
    top_k = ranking[:k]
    spurious = None if spurious_keys is None else sum(1 for key in top_k if key in spurious_set) / k
    return {"true_rank": rank, f"hit@{k}": hit, f"ndcg@{k}": ndcg, f"spurious@{k}": spurious}


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = ranking_identity(args)
    done = load_done(output, identity)
    rows = [
        row
        for row in read_prompts(
            Path(args.prompts),
            args.limit,
            args.num_shards,
            args.shard_index,
            args.shard_strategy,
        )
        if str(row["prompt_id"]) not in done
    ]
    if not rows:
        print("[local-llm-ranker] no pending prompts")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[local-llm-ranker] loading {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype(args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    with output.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            started = time.time()
            prompt_text = format_chat_prompt(tokenizer, str(row["prompt"]))
            inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
            new_tokens = generated[0, inputs["input_ids"].shape[-1] :]
            raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            candidate_keys = [str(candidate["key"]) for candidate in row["candidates"]]
            ranking, parsed_from_json = parse_ranking(raw_output, candidate_keys)
            scores = score_ranking(ranking, str(row["true_key"]), row.get("spurious_keys"))
            elapsed = round(time.time() - started, 3)
            completed_at = time.time()
            result = {
                **{key: row[key] for key in ["prompt_id", "dataset", "seed", "condition", "method", "user_idx", "round_idx", "true_key", "true_item_idx"]},
                **identity,
                "condition_phase": row.get("condition_phase", row["condition"]),
                "condition_meta": row.get("condition_meta", {}),
                "num_shards": args.num_shards,
                "shard_index": args.shard_index,
                "shard_strategy": args.shard_strategy,
                "ranking": ranking,
                "spurious_keys": row.get("spurious_keys"),
                "spurious_groups": row.get("spurious_groups"),
                "implementation": row.get("implementation"),
                "run_id": row.get("run_id"),
                "candidate_count": len(row["candidates"]),
                "admission_totals": row.get("admission_totals"),
                "admrisk": row["admission_totals"]["d_gt"] if row.get("admission_totals") is not None else None,
                "admrisk_definition": "once_only_test_event_admission_mass",
                "parsed_from_json": parsed_from_json,
                "raw_output": raw_output,
                "seconds": elapsed,
                "completed_at_epoch": completed_at,
                **scores,
            }
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            print(
                f"[local-llm-ranker] {index}/{len(rows)} "
                f"{row['condition']}/{row['method']} user={row['user_idx']} round={row['round_idx']} "
                f"rank={scores['true_rank']} seconds={elapsed}",
                flush=True,
            )


if __name__ == "__main__":
    main()
