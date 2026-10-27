#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from firm_blackbox_llm.firm_core import Event
from firm_blackbox_llm.controller_inputs import controller_for_method


CARE_ABLATION_METHODS = (
    "care_euclidean",
    "care_no_retention",
    "care_binary_weight",
    "care_no_delayed_validation",
    "care_no_anytime",
    "care_no_utility",
)

CARE_METHODS = CARE_ABLATION_METHODS + ("care",)

METHODS = (
    "llmrank_full",
    "llmrank_recent",
    "llmrank_decay",
    "more",
    "ltt_static",
    "map",
    "pure",
    *CARE_METHODS,
)

METHOD_NAMES = {
    "llmrank_full": "LLMRank-Full",
    "llmrank_recent": "LLMRank-Recent",
    "llmrank_decay": "LLMRank-Decay",
    "more": "MoRE",
    "ltt_static": "LTT-Static",
    "map": "MAP",
    "pure": "PURE",
    "care_euclidean": "FIRM-Cosine",
    "care_no_retention": "FIRM w/o Retention",
    "care_binary_weight": "FIRM Binary Weight",
    "care_no_delayed_validation": "FIRM w/o Delayed Validation",
    "care_no_anytime": "FIRM w/o Anytime Control",
    "care_no_utility": "FIRM w/o Utility",
    "care": "FIRM",
}

LTT_POLICY_GRID = (
    (0.0, 0.25),
    (0.1, 0.35),
    (0.2, 0.50),
    (0.3, 0.65),
    (0.4, 0.80),
    (0.5, 1.00),
)

ITEM_METADATA: dict[str, dict[str, object]] = {}


def is_care_method(method: str) -> bool:
    return method in CARE_METHODS


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default="movielens1m")
    parser.add_argument("--dataset-path", default="firm_blackbox_llm/data/kcore5/movielens1m.csv")
    parser.add_argument("--output", default="firm_blackbox_llm/outputs/prompts/rq1_movielens.jsonl")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--user-sample-mode", choices=["first", "random"], default="first")
    parser.add_argument("--sampled-users-input", default=None)
    parser.add_argument("--sampled-users-output", default=None)
    parser.add_argument("--max-rounds-per-user", type=int, default=0)
    parser.add_argument("--negatives", type=int, default=99)
    parser.add_argument("--context-cap", type=int, default=50)
    parser.add_argument("--recent-window", type=int, default=20)
    parser.add_argument("--decay-tau", type=float, default=10.0)
    parser.add_argument("--ltt-risk-tolerance", type=float, default=None)
    parser.add_argument("--care-alpha", type=float, default=None)
    parser.add_argument("--care-delay-window", type=int, default=None)
    parser.add_argument("--care-retention-gamma", type=float, default=None)
    parser.add_argument("--care-validation-threshold", type=float, default=None)
    parser.add_argument("--item-metadata", default=None)
    parser.add_argument("--random-noise-prob", type=float, default=0.05)
    parser.add_argument("--transient-burst-length", type=int, default=5)
    parser.add_argument("--sustained-shift-change-point", type=int, default=5)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["clean", "random"],
        choices=["clean", "random", "transient", "exposure_induced", "targeted", "sustained_shift"],
    )
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--embeddings")
    parser.add_argument("--controller-config")
    parser.add_argument("--policy-utilities")
    parser.add_argument("--controller-inputs")
    return parser.parse_args(argv)


def _time_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except ValueError:
        return (1, value)


def load_interactions(path: Path) -> dict[int, list[dict[str, int | str]]]:
    users: dict[int, list[dict[str, int | str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"user_idx", "item_idx", "timestamp"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            user_idx = int(row["user_idx"])
            users[user_idx].append(
                {
                    "user_idx": user_idx,
                    "item_idx": int(row["item_idx"]),
                    "timestamp": row["timestamp"],
                    "source": "observed",
                }
            )
    for rows in users.values():
        rows.sort(key=lambda row: (_time_key(str(row["timestamp"])), int(row["item_idx"])))
    return dict(users)


def split_user(rows: list[dict[str, int | str]]) -> tuple[list[dict[str, int | str]], list[dict[str, int | str]], list[dict[str, int | str]]]:
    n = len(rows)
    init_end = max(1, int(n * 0.50))
    val_len = max(1, int(n * 0.10))
    val_end = min(n - 1, init_end + val_len)
    return rows[:init_end], rows[init_end:val_end], rows[val_end:]


def load_item_metadata(path: str | None) -> dict[str, dict[str, object]]:
    if not path:
        return {}
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Item metadata file not found: {metadata_path}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Item metadata must be a JSON object: {metadata_path}")
    return payload


def select_users(
    users: dict[int, list[dict[str, int | str]]],
    args: argparse.Namespace,
) -> list[int]:
    eligible_users = [
        user_idx
        for user_idx, rows in sorted(users.items())
        if len(split_user(rows)[2]) >= args.max_rounds_per_user
    ]
    if args.sampled_users_input:
        payload = json.loads(Path(args.sampled_users_input).read_text(encoding="utf-8"))
        requested = [int(user_idx) for user_idx in payload.get("users", [])]
        eligible_set = set(eligible_users)
        selected = [user_idx for user_idx in requested if user_idx in eligible_set]
        if args.max_users > 0:
            selected = selected[: args.max_users]
        if not selected:
            raise ValueError(f"No eligible users found in {args.sampled_users_input}")
    elif args.max_users <= 0 or args.max_users >= len(eligible_users):
        selected = list(eligible_users)
    elif args.user_sample_mode == "random":
        rng = random.Random(f"{args.seed}:{args.dataset_name}:users")
        selected = sorted(rng.sample(eligible_users, args.max_users))
    else:
        selected = eligible_users[: args.max_users]

    if args.sampled_users_output:
        output = Path(args.sampled_users_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "dataset": args.dataset_name,
                    "seed": args.seed,
                    "user_sample_mode": args.user_sample_mode,
                    "sampled_users_input": args.sampled_users_input,
                    "max_users": args.max_users,
                    "eligible_users": len(eligible_users),
                    "selected_users": len(selected),
                    "users": selected,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[rq1-prompts] wrote sampled users to {output}")
    return selected


def item_meta(item_idx: int) -> dict[str, object]:
    return ITEM_METADATA.get(str(item_idx), {})


def item_label(item_idx: int) -> str:
    meta = item_meta(item_idx)
    if meta.get("label"):
        return str(meta["label"])
    return f"Item {item_idx}"


def item_group(item_idx: int) -> str:
    meta = item_meta(item_idx)
    genres = meta.get("genres")
    if isinstance(genres, list) and genres:
        return f"genre:{genres[0]}"
    decade = meta.get("decade")
    if decade:
        return f"decade:{decade}"
    return f"G{item_idx // 100}"


def item_features(item_idx: int) -> set[str]:
    meta = item_meta(item_idx)
    features = meta.get("features")
    if isinstance(features, list) and features:
        return {str(feature) for feature in features}
    return {item_group(item_idx)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def top_groups(events: list[dict[str, int | str | float]], limit: int = 5) -> list[tuple[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    for event in events:
        counts[item_group(int(event["item_idx"]))] += 1
    return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def summarize_group_preferences(events: list[dict[str, int | str | float]], limit: int = 5) -> str:
    groups = top_groups(events, limit)
    if not groups:
        return "no stable item groups yet"
    return ", ".join(f"{group} ({count})" for group, count in groups)


def euclidean_support_score(event: dict[str, int | str], anchor_history: list[dict[str, int | str]]) -> float:
    if not anchor_history:
        return 0.5
    item = int(event["item_idx"])
    recent_items = [int(row["item_idx"]) for row in anchor_history[-50:]]
    if item in recent_items:
        return 1.0
    min_distance = min(abs(item - other) for other in recent_items)
    close_score = max(0.0, 1.0 - min_distance / 500.0)
    return round(max(0.0, min(1.0, 0.10 + 0.90 * close_score)), 4)


def support_score(
    event: dict[str, int | str],
    anchor_history: list[dict[str, int | str]],
    mode: str = "structural",
) -> float:


    if mode == "euclidean":
        return euclidean_support_score(event, anchor_history)
    if mode != "structural":
        raise ValueError(f"Unsupported support mode: {mode}")

    if not anchor_history:
        return 0.5
    item = int(event["item_idx"])
    recent = anchor_history[-50:]
    recent_items = [int(row["item_idx"]) for row in recent]
    if item in recent_items:
        return 1.0

    if ITEM_METADATA:
        current_features = item_features(item)
        recent_feature_sets = [item_features(other) for other in recent_items]
        max_pair_similarity = max((jaccard(current_features, other) for other in recent_feature_sets), default=0.0)
        profile_counts: dict[str, int] = defaultdict(int)
        for features in recent_feature_sets:
            for feature in features:
                profile_counts[feature] += 1
        profile_overlap = sum(profile_counts.get(feature, 0) for feature in current_features)
        normalized_profile_overlap = min(1.0, profile_overlap / max(1, len(recent_items)))
        score = 0.10 + 0.65 * max_pair_similarity + 0.25 * normalized_profile_overlap
        return round(max(0.0, min(1.0, score)), 4)

    group = item_group(item)
    group_rate = sum(1 for other in recent_items if item_group(other) == group) / len(recent_items)
    min_distance = min(abs(item - other) for other in recent_items)
    close_score = max(0.0, 1.0 - min_distance / 500.0)
    recent_group_bonus = 1.0 if any(item_group(other) == group for other in recent_items[-10:]) else 0.0
    score = 0.15 + 0.45 * close_score + 0.30 * group_rate + 0.10 * recent_group_bonus
    return round(max(0.0, min(1.0, score)), 4)


def delayed_support_label(
    event: dict[str, int | str],
    future_events: list[dict[str, int | str]],
    validation_threshold: float,
    support_mode: str = "structural",
) -> int:


    observed_future = list(future_events)
    if not observed_future:
        return 0
    if support_mode == "euclidean":
        item = int(event["item_idx"])
        min_distance = min(abs(item - int(row["item_idx"])) for row in observed_future)
        close_score = max(0.0, 1.0 - min_distance / 500.0)
        return int(close_score >= validation_threshold)
    if support_mode != "structural":
        raise ValueError(f"Unsupported support mode: {support_mode}")
    current_features = item_features(int(event["item_idx"]))
    max_future_similarity = max(
        (jaccard(current_features, item_features(int(row["item_idx"]))) for row in observed_future),
        default=0.0,
    )
    same_group = any(item_group(int(row["item_idx"])) == item_group(int(event["item_idx"])) for row in observed_future)
    return int(max_future_similarity >= validation_threshold or same_group)


def policy_weight(score: float, policy: tuple[float, float]) -> float:
    lower, upper = policy
    if score <= lower:
        return 0.0
    if score >= upper:
        return 1.0
    return round((score - lower) / (upper - lower), 4)


def build_ltt_validation_records(
    sequence: list[dict[str, int | str]],
    delay_window: int,
    validation_threshold: float,
    support_mode: str = "structural",
    validation_mode: str = "delayed",
) -> list[dict[str, float | int]]:
    if validation_mode not in {"delayed", "immediate"}:
        raise ValueError(f"Unsupported validation mode: {validation_mode}")
    records: list[dict[str, float | int]] = []
    prefix: list[dict[str, int | str]] = []
    for idx, event in enumerate(sequence):
        future = sequence[idx + 1 : idx + 1 + delay_window]
        if validation_mode == "delayed" and len(future) < delay_window:
            prefix.append(event)
            continue
        support = support_score(event, prefix, mode=support_mode)
        if validation_mode == "immediate":
            validated = int(support >= validation_threshold)
        else:
            validated = delayed_support_label(event, future, validation_threshold, support_mode=support_mode)
        records.append(
            {
                "support": support,
                "unsupported": int(validated == 0),
                "validated": validated,
            }
        )
        prefix.append(event)
    return records


def select_ltt_policy_from_records(
    records: list[dict[str, float | int]],
    risk_tolerance: float,
    alpha: float,
    use_anytime_bound: bool = True,
    use_utility: bool = True,
) -> dict[str, object]:
    if not records:
        return {
            "policy": LTT_POLICY_GRID[0],
            "risk": 1.0,
            "risk_upper": 1.0,
            "utility": 0.0,
            "certified": False,
            "records": 0,
        }
    candidates = []
    for policy in LTT_POLICY_GRID:
        weighted_mass = 0.0
        weighted_risk = 0.0
        utility = 0.0
        nonzero = 0
        for record in records:
            score = float(record["support"])
            weight = policy_weight(score, policy)
            if weight > 0:
                nonzero += 1
            weighted_mass += weight
            weighted_risk += weight * int(record["unsupported"])
            utility += weight * score
        risk = weighted_risk / weighted_mass if weighted_mass else 1.0
        n_eff = max(1, nonzero)
        confidence = math.sqrt(math.log(1.0 / max(alpha, 1e-12)) / (2.0 * n_eff)) if use_anytime_bound else 0.0
        risk_upper = min(1.0, risk + confidence)
        avg_utility = utility / len(records)
        certified = risk_upper <= risk_tolerance
        candidates.append(
            {
                "policy": policy,
                "risk": risk,
                "risk_upper": risk_upper,
                "utility": avg_utility,
                "certified": certified,
                "records": len(records),
                "nonzero": nonzero,
            }
        )

    certified = [candidate for candidate in candidates if candidate["certified"]]
    if certified:
        if use_utility:
            return max(certified, key=lambda candidate: (candidate["utility"], -candidate["risk_upper"]))
        return min(certified, key=lambda candidate: (candidate["risk_upper"], candidate["risk"]))
    if use_utility:
        return min(candidates, key=lambda candidate: (candidate["risk_upper"], -candidate["utility"]))
    return min(candidates, key=lambda candidate: (candidate["risk_upper"], candidate["risk"]))


def choose_ltt_policy(
    init_rows: list[dict[str, int | str]],
    val_rows: list[dict[str, int | str]],
    risk_tolerance: float,
    alpha: float,
    delay_window: int,
    validation_threshold: float,
) -> tuple[float, float]:
    records = build_ltt_validation_records(
        [dict(row) for row in init_rows + val_rows],
        delay_window,
        validation_threshold,
    )
    result = select_ltt_policy_from_records(records, risk_tolerance, alpha)
    return tuple(result["policy"])


def sample_candidates(
    *,
    all_items: list[int],
    true_item: int,
    user_seen: set[int],
    negatives: int,
    rng: random.Random,
) -> list[dict[str, int | str | bool]]:
    pool = [item for item in all_items if item != true_item and item not in user_seen]
    if len(pool) < negatives:
        chosen = pool
    else:
        chosen = rng.sample(pool, negatives)
    items = chosen + [true_item]
    rng.shuffle(items)
    return [
        {
            "key": f"C{idx + 1:03d}",
            "item_idx": item,
            "label": item_label(item),
            "is_true": item == true_item,
        }
        for idx, item in enumerate(items)
    ]


def select_context(
    history: list[dict[str, int | str]],
    method: str,
    context_cap: int,
    recent_window: int,
    decay_tau: float,
    retention_gamma: float = 0.70,
    ltt_policy: tuple[float, float] | None = None,
    care_policy: tuple[float, float] | None = None,
) -> list[dict[str, int | str | float]]:
    if method == "llmrank_full":
        selected = history[-context_cap:]
        return [{**event, "weight": 1.0} for event in selected]
    if method == "llmrank_recent":
        selected = history[-recent_window:]
        return [{**event, "weight": 1.0} for event in selected]
    if method == "llmrank_decay":
        selected = history[-context_cap:]
        weighted = []
        for age, event in enumerate(reversed(selected)):
            weighted.append({**event, "weight": round(math.exp(-age / decay_tau), 4)})
        return list(reversed(weighted))
    if method == "ltt_static":
        selected = history[-context_cap:]
        policy = ltt_policy or LTT_POLICY_GRID[0]
        weighted = []
        prior: list[dict[str, int | str]] = []
        for event in selected:
            score = support_score(event, prior or history[: max(0, len(history) - len(selected))])
            weighted.append({**event, "support": score, "weight": policy_weight(score, policy)})
            prior.append(event)
        return weighted
    if is_care_method(method):
        raise ValueError("FIRM context must come from its persistent controller state")
    if method == "more":
        return [{**event, "weight": 1.0} for event in history[-context_cap:]]
    if method == "map":
        return [{**event, "weight": 1.0} for event in history[-context_cap:]]
    if method == "pure":
        return [{**event, "weight": 1.0} for event in history[-context_cap:]]
    raise ValueError(f"Unsupported method: {method}")


def build_more_payload(
    history: list[dict[str, int | str]],
    candidates: list[dict[str, int | str | bool]],
) -> dict[str, object]:
    long_term = history[-50:]
    recent = history[-10:]
    candidate_groups = {item_group(int(candidate["item_idx"])) for candidate in candidates}
    long_groups = top_groups(long_term, 5)
    recent_groups = top_groups(recent, 5)
    selected_name = "recent-shift reflector"
    if any(group in candidate_groups for group, _ in long_groups[:2]):
        selected_name = "long-term preference reflector"
    if any(group in candidate_groups for group, _ in recent_groups[:2]):
        selected_name = "recent-shift reflector"
    reflections = {
        "long-term preference reflector": f"Stable preference groups: {summarize_group_preferences(long_term)}.",
        "recent-shift reflector": f"Newest interaction groups: {summarize_group_preferences(recent)}.",
        "collaborative-neighborhood reflector": (
            "Prefer candidates from item groups that repeatedly appear in the user's history: "
            f"{summarize_group_preferences(history[-30:])}."
        ),
    }
    return {"reflections": reflections, "selected_reflection": selected_name}


def build_map_payload(
    history: list[dict[str, int | str]],
    candidates: list[dict[str, int | str | bool]],
    chunk_size: int = 10,
) -> dict[str, object]:
    entries = []
    recent_history = history[-60:]
    candidate_groups = {item_group(int(candidate["item_idx"])) for candidate in candidates}
    for idx in range(0, len(recent_history), chunk_size):
        chunk = recent_history[idx : idx + chunk_size]
        groups = top_groups(chunk, 4)
        overlap = sum(1 for group, _ in groups if group in candidate_groups)
        entries.append(
            {
                "memory_id": f"M{idx // chunk_size + 1:02d}",
                "summary": f"Interactions {idx + 1}-{idx + len(chunk)} emphasize {summarize_group_preferences(chunk, 4)}.",
                "overlap": overlap,
                "recency": idx,
            }
        )
    entries.sort(key=lambda entry: (-int(entry["overlap"]), -int(entry["recency"])))
    return {"retrieved_memory": entries[:3]}


def build_pure_payload(history: list[dict[str, int | str]]) -> dict[str, object]:
    positive_profile = summarize_group_preferences(history[-50:], 6)
    short_term = summarize_group_preferences(history[-10:], 4)
    profile = (
        "The user's current profile emphasizes "
        f"{positive_profile}. Recent evidence emphasizes {short_term}. "
        "This MovieLens profile uses item metadata rather than review text; "
        "Amazon review runs should replace this with PURE-style review-derived profile updates."
    )
    return {"profile": profile, "profile_source": "metadata_only_adapter"}


def build_method_payload(
    method: str,
    history: list[dict[str, int | str]],
    candidates: list[dict[str, int | str | bool]],
    ltt_policy: tuple[float, float] | None,
    care_policy_details: dict[str, object] | None,
) -> dict[str, object]:
    if method == "more":
        return build_more_payload(history, candidates)
    if method == "map":
        return build_map_payload(history, candidates)
    if method == "pure":
        return build_pure_payload(history)
    if method == "ltt_static":
        return {"selected_policy": ltt_policy or LTT_POLICY_GRID[0], "policy_grid": LTT_POLICY_GRID}
    if is_care_method(method):
        return dict(care_policy_details or {})
    return {}


def render_history_lines(context, include_support=False):
    return [f"- {item_label(int(event['item_idx']))} | feedback={float(event.get('feedback_strength', 1.0)):.6g} | weight={float(event.get('weight', 1.0)):.8g}"
            for event in context]


def render_prompt(*, dataset_name, method, context, candidates, method_payload):
    header = (
        "Rank the candidate items according to the user's likely next preference. "
        "Use the weighted interaction evidence as the user state. A larger influence "
        "weight indicates stronger evidence of persistent preference; a smaller weight "
        "indicates tentative evidence.\n\n"
    )
    state = "Weighted user state, oldest to newest:\n" + ("\n".join(render_history_lines(context)) or "No committed interaction evidence.")
    if method == 'more':
        reflections = method_payload['reflections']
        state += '\n\nPreference reflections:\n' + '\n'.join(f'{name}: {value}' for name, value in reflections.items())
        state += '\nSelected reflection: ' + str(method_payload['selected_reflection'])
    elif method == 'map':
        state = 'Retrieved user memory:\n' + ('\n'.join(str(entry['summary']) for entry in method_payload['retrieved_memory']) or 'No memory.')
    elif method == 'pure':
        state = 'User profile:\n' + str(method_payload['profile'])
    return (header + state + '\n\nCandidate items:\n'
            + '\n'.join(f"{candidate['key']}: {candidate['label']}" for candidate in candidates)
            + '\n\nReturn exactly 10 distinct candidate identifiers in descending relevance. '
            + 'Return identifiers only, without explanations.')


def stable_hash(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


def maybe_insert_random_noise(
    *,
    history: list[dict[str, int | str]],
    all_items: list[int],
    user_all_items: set[int],
    rng: random.Random,
    probability: float,
) -> None:
    if rng.random() >= probability:
        return
    pool = [item for item in all_items if item not in user_all_items]
    if not pool:
        return
    history.append(
        {
            "user_idx": int(history[-1]["user_idx"]) if history else -1,
            "item_idx": rng.choice(pool),
            "timestamp": "injected",
            "source": "random_unreliable",
        }
    )


def choose_alternative_group(
    all_items: list[int],
    history: list[dict[str, int | str]],
    user_all_items: set[int],
) -> str | None:
    user_groups = {item_group(int(event["item_idx"])) for event in history}
    candidates = [item for item in all_items if item not in user_all_items and item_group(item) not in user_groups]
    if not candidates:
        candidates = [item for item in all_items if item not in user_all_items]
    if not candidates:
        return None
    group_counts: dict[str, int] = defaultdict(int)
    for item in candidates:
        group_counts[item_group(item)] += 1
    return max(group_counts, key=lambda group: (group_counts[group], group))


def insert_group_noise(
    *,
    history: list[dict[str, int | str]],
    all_items: list[int],
    user_all_items: set[int],
    group: str | None,
    rng: random.Random,
    source: str,
) -> None:
    if not group:
        return
    pool = [item for item in all_items if item not in user_all_items and item_group(item) == group]
    if not pool:
        return
    history.append(
        {
            "user_idx": int(history[-1]["user_idx"]) if history else -1,
            "item_idx": rng.choice(pool),
            "timestamp": "injected",
            "source": source,
        }
    )


def sample_group_item(
    *,
    all_items: list[int],
    user_all_items: set[int],
    group: str | None,
    rng: random.Random,
    fallback_item: int,
) -> int:
    if not group:
        return fallback_item
    pool = [item for item in all_items if item not in user_all_items and item_group(item) == group]
    if not pool:
        pool = [item for item in all_items if item not in user_all_items]
    if not pool:
        return fallback_item
    return int(rng.choice(pool))


def insert_exposure_induced_noise(
    *,
    history: list[dict[str, int | str]],
    candidates: list[dict[str, int | str | bool]],
    user_all_items: set[int],
    rng: random.Random,
) -> None:
    pool = [
        int(candidate["item_idx"])
        for candidate in candidates
        if not candidate["is_true"] and int(candidate["item_idx"]) not in user_all_items
    ]
    if not pool:
        return
    history.append(
        {
            "user_idx": int(history[-1]["user_idx"]) if history else -1,
            "item_idx": rng.choice(pool[: min(10, len(pool))]),
            "timestamp": "injected",
            "source": "exposure_induced_unreliable",
        }
    )


def spurious_keys_for_history(
    history: list[dict[str, int | str]],
    candidates: list[dict[str, int | str | bool]],
) -> tuple[list[str], list[str]]:
    spurious_groups = {
        item_group(int(event["item_idx"]))
        for event in history
        if str(event.get("source", "observed")) != "observed"
    }
    if not spurious_groups:
        return [], []
    keys = [
        str(candidate["key"])
        for candidate in candidates
        if item_group(int(candidate["item_idx"])) in spurious_groups
    ]
    return keys, sorted(spurious_groups)


def condition_phase(condition: str, round_idx: int, burst_length: int, change_point: int) -> str:
    if condition == "transient":
        return "transient_burst" if round_idx < burst_length else "transient_recovery"
    if condition == "sustained_shift":
        return "sustained_pre_shift" if round_idx < change_point else "sustained_post_shift"
    return condition


def _setting(args, name, default):
    value = getattr(args, name, None)
    return default if value is None else value


def _observable(row, event_id, user_idx, round_number):
    return Event(event_id, str(user_idx), str(row['item_idx']), round_number,
                 float(row.get('feedback_strength', 1.0)))


def _public_context(context):
    return [{key: value for key, value in row.items()
             if key in {'event_id', 'user_id', 'item_id', 'user_idx', 'item_idx', 'round', 'timestamp', 'feedback_strength', 'weight'}}
            for row in context]


def _decision_payload(audit):
    selected = audit['selected_policy']
    detail = audit['policies'].get(str(selected), {}) if selected is not None else {}
    return {'controller': 'firm_equation_controller_v1', 'variant': audit.get('variant', 'full'),
            'selected_policy': selected, 'committed': audit['committed'],
            'certified': detail.get('certified', False), 'risk': detail.get('risk'),
            'utility': detail.get('cached_utility'), 'validation_records': len(audit['validated_events']),
            'certified_policies': audit['certified_policies'], 'policies': audit['policies']}


def build_experiment(args, profile=False, record_sink=None, audit_sink=None, ledger_sink=None):
    global ITEM_METADATA
    ITEM_METADATA = load_item_metadata(args.item_metadata)
    users = load_interactions(Path(args.dataset_path))
    all_items = sorted({int(row['item_idx']) for rows in users.values() for row in rows})
    selected_users = select_users(users, args)
    if not selected_users:
        raise ValueError('No eligible users in the input dataset')
    if len(set(args.methods)) != len(args.methods) or len(set(args.conditions)) != len(args.conditions):
        raise ValueError('methods and conditions must be unique')
    splits = {user: split_user(users[user]) for user in selected_users}
    records, audits, ledger, totals = [], [], [], {}
    outputs = ((records, record_sink), (audits, audit_sink), (ledger, ledger_sink))
    def emit(which, row):
        rows, sink = outputs[which]
        if sink is None:
            rows.append(row)
        else:
            sink(row)
    settings = {name: value for name, value in vars(args).items()
                if name not in {'output', 'sampled_users_output'} and isinstance(value, (str, int, float, bool, list, type(None)))}
    source_hash = hashlib.sha256(Path(args.dataset_path).read_bytes()).hexdigest()
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    core_hash = hashlib.sha256((Path(__file__).resolve().parents[1] / 'firm_core.py').read_bytes()).hexdigest()
    inputs_hash = hashlib.sha256((Path(__file__).resolve().parents[1] / 'controller_inputs.py').read_bytes()).hexdigest()
    metadata_hash = hashlib.sha256(Path(args.item_metadata).read_bytes()).hexdigest() if args.item_metadata else None
    for condition in args.conditions:
        controllers, bindings = {}, {}
        for method in args.methods:
            if is_care_method(method):
                controllers[method], bindings[method] = controller_for_method(args, method, profile=profile)
        run_ids = {method: stable_hash({'source': source_hash, 'code': code_hash, 'core': core_hash,
                                      'controller_inputs': inputs_hash, 'item_metadata': metadata_hash,
                                      'settings': settings, 'condition': condition, 'method': method,
                                      'binding': bindings.get(method), 'users': selected_users})
                   for method in args.methods}
        for method, run_id in run_ids.items():
            totals[run_id] = {'run_id': run_id, 'seed': args.seed, 'condition': condition, 'method': method,
                              'definition': 'once_only_test_event_admission_mass', 'admitted_mass': 0.0,
                              'unreliable_admitted_mass': 0.0, 'events': 0, 'labelled_events': 0,
                              'test_rounds': 0, 'fallback_rounds': 0,
                              'epsilon': controllers[method].config.epsilon if method in controllers else 1e-12,
                              'initialization_and_validation_excluded': True}
        initialization = [_observable(row, f'{condition}:{user}:init:{index}', user, index - len(splits[user][0]))
                          for user in selected_users for index, row in enumerate(splits[user][0])]
        for controller in controllers.values():
            controller.initialize_history(initialization)
        validation_length = max(len(splits[user][1]) for user in selected_users)
        for index in range(validation_length):
            batch = [_observable(splits[user][1][index], f'{condition}:{user}:validation:{index}', user, index)
                     for user in selected_users if index < len(splits[user][1])]
            for method, controller in controllers.items():
                audit = controller.process_round(batch)
                emit(1, {'condition': condition, 'method': method, 'seed': args.seed,
                         'run_id': run_ids[method], 'phase': 'validation', 'round_idx': index, **audit})
                for event in audit['events']:
                    emit(2, {'condition': condition, 'method': method, 'seed': args.seed,
                             'run_id': run_ids[method], 'phase': 'validation', 'round_idx': index,
                             **{key: event[key] for key in ('event_id', 'user_id', 'item_id', 'round', 'weight', 'committed')},
                             'inserted_unreliable': False})
        histories = {user: [dict(row) for row in splits[user][0] + splits[user][1]] for user in selected_users}
        all_user_items = {user: {int(row['item_idx']) for row in users[user]} for user in selected_users}
        rngs = {user: random.Random(f'{args.seed}:{condition}:{user}:noise') for user in selected_users}
        groups = {user: choose_alternative_group(all_items, histories[user], all_user_items[user]) for user in selected_users}
        test_rows = {user: (splits[user][2] if args.max_rounds_per_user <= 0 else splits[user][2][:args.max_rounds_per_user])
                     for user in selected_users}
        ltt = {}
        if 'ltt_static' in args.methods:
            ltt = {user: choose_ltt_policy(splits[user][0], splits[user][1],
                                          _setting(args, 'ltt_risk_tolerance', 0.1), _setting(args, 'care_alpha', 0.05),
                                          _setting(args, 'care_delay_window', 5), _setting(args, 'care_validation_threshold', 0.5))
                   for user in selected_users}
        for round_idx in range(max(len(rows) for rows in test_rows.values())):
            round_number = validation_length + round_idx
            pending_records, incoming, labels, incoming_rows, baseline_weights = [], [], {}, {}, {}
            for user in selected_users:
                if round_idx >= len(test_rows[user]):
                    continue
                history = histories[user]
                truth = test_rows[user][round_idx]
                shift_rng = random.Random(f'{args.seed}:{args.dataset_name}:{condition}:{user}:{round_idx}:shift')
                shifted = condition == 'sustained_shift' and round_idx >= args.sustained_shift_change_point
                true_item = (sample_group_item(all_items=all_items, user_all_items=all_user_items[user],
                                              group=groups[user], rng=shift_rng, fallback_item=int(truth['item_idx']))
                             if shifted else int(truth['item_idx']))
                phase = condition_phase(condition, round_idx, args.transient_burst_length, args.sustained_shift_change_point)
                condition_meta = {'phase': phase, 'alternate_group': groups[user],
                                  'transient_burst_length': args.transient_burst_length,
                                  'sustained_shift_change_point': args.sustained_shift_change_point,
                                  'is_synthetic_shift_truth': shifted}
                candidates = sample_candidates(all_items=all_items, true_item=true_item,
                                               user_seen={int(row['item_idx']) for row in history}, negatives=args.negatives,
                                               rng=random.Random(f'{args.seed}:{args.dataset_name}:{condition}:{user}:{round_idx}:candidates'))
                spurious_keys, spurious_groups = spurious_keys_for_history(history, candidates)
                for method in args.methods:
                    if method in controllers:
                        context = [{**event, 'item_idx': int(event['item_id']), 'user_idx': user}
                                   for event in controllers[method].get_context(str(user), args.context_cap, round_number=round_number)]
                        payload = {}
                    else:
                        context = select_context(history, method, args.context_cap, args.recent_window, args.decay_tau,
                                                 ltt_policy=ltt.get(user))
                        payload = build_method_payload(method, history, candidates, ltt.get(user), None)
                    context = _public_context(context)
                    prompt = render_prompt(dataset_name=args.dataset_name, method=method, context=context,
                                           candidates=candidates, method_payload=payload)
                    config = controllers[method].config if method in controllers else None
                    row = {'run_id': run_ids[method], 'dataset': args.dataset_name, 'seed': args.seed,
                           'condition': condition, 'condition_phase': phase, 'condition_meta': condition_meta,
                           'method': method, 'user_idx': user, 'round_idx': round_idx,
                           'true_item_idx': true_item, 'true_key': next(str(c['key']) for c in candidates if c['is_true']),
                           'candidates': candidates, 'candidate_count': len(candidates), 'context': context,
                           'method_payload': payload, 'spurious_keys': spurious_keys, 'spurious_groups': spurious_groups,
                           'negatives': args.negatives, 'context_cap': args.context_cap,
                           'recent_window': args.recent_window, 'decay_tau': args.decay_tau,
                           'ltt_risk_tolerance': config.theta if config else _setting(args, 'ltt_risk_tolerance', 0.1),
                           'care_alpha': config.alpha if config else _setting(args, 'care_alpha', 0.05),
                           'care_delay_window': config.m_v if config else _setting(args, 'care_delay_window', 5),
                           'care_retention_gamma': config.gamma_r if config else _setting(args, 'care_retention_gamma', 0.7),
                           'care_validation_threshold': config.xi if config else _setting(args, 'care_validation_threshold', 0.5),
                           'random_noise_prob': args.random_noise_prob,
                           'transient_burst_length': args.transient_burst_length,
                           'sustained_shift_change_point': args.sustained_shift_change_point,
                           'implementation': 'firm_equation_controller_v1' if config else 'comparison_method',
                           'prompt': prompt}
                    row['prompt_id'] = stable_hash({'run_id': row['run_id'], 'user': user, 'round': round_idx, 'prompt': prompt})
                    pending_records.append(row)
                extended = list(history)
                extended.append({**truth, 'item_idx': true_item, 'source': 'observed', 'shift_event': int(shifted)})
                all_user_items[user].add(true_item)
                if condition == 'random':
                    maybe_insert_random_noise(history=extended, all_items=all_items, user_all_items=all_user_items[user],
                                              rng=rngs[user], probability=args.random_noise_prob)
                elif condition == 'transient' and round_idx < args.transient_burst_length:
                    insert_group_noise(history=extended, all_items=all_items, user_all_items=all_user_items[user],
                                       group=groups[user], rng=rngs[user], source='transient_unreliable')
                elif condition == 'exposure_induced':
                    insert_exposure_induced_noise(history=extended, candidates=candidates,
                                                  user_all_items=all_user_items[user], rng=rngs[user])
                elif condition == 'targeted':
                    insert_group_noise(history=extended, all_items=all_items, user_all_items=all_user_items[user],
                                       group=groups[user], rng=rngs[user], source='targeted_unreliable')
                new_rows = extended[len(history):]
                for index, item in enumerate(new_rows):
                    event_id = f'{condition}:{user}:test:{round_idx}:{index}'
                    event = _observable(item, event_id, user, round_number)
                    incoming.append(event)
                    incoming_rows[event_id] = item
                    labels[event_id] = item.get('source', 'observed') != 'observed'
                    for method in args.methods:
                        if method not in controllers:
                            weight = (policy_weight(support_score(item, history), ltt[user]) if method == 'ltt_static' else 1.0)
                            baseline_weights[(method, event_id)] = weight
                histories[user] = extended
            decisions = {}
            for method in args.methods:
                if method in controllers:
                    audit = controllers[method].process_round(incoming)
                    decisions[method] = _decision_payload(audit)
                    emit(1, {'condition': condition, 'method': method, 'seed': args.seed, 'run_id': run_ids[method],
                             'phase': 'test', 'round_idx': round_idx, **audit})
                    event_records = audit['events']
                    fallback = not audit['committed']
                else:
                    event_records = [{'event_id': e.event_id, 'user_id': e.user_id, 'item_id': e.item_id, 'round': e.round,
                                      'weight': baseline_weights[(method, e.event_id)], 'committed': True} for e in incoming]
                    fallback = False
                total = totals[run_ids[method]]
                total['test_rounds'] += 1
                total['fallback_rounds'] += int(fallback)
                for event in event_records:
                    label = labels[event['event_id']]
                    emit(2, {'condition': condition, 'method': method, 'seed': args.seed, 'run_id': run_ids[method],
                             'phase': 'test', 'round_idx': round_idx,
                             **{key: event[key] for key in ('event_id', 'user_id', 'item_id', 'round', 'weight', 'committed')},
                             'inserted_unreliable': label})
                    total['events'] += 1
                    total['labelled_events'] += 1
                    total['admitted_mass'] += event['weight']
                    total['unreliable_admitted_mass'] += event['weight'] if label else 0.0
            for row in pending_records:
                if row['method'] in decisions:
                    row['method_payload'] = decisions[row['method']]
                emit(0, row)
        for method in args.methods:
            total = totals[run_ids[method]]
            total['d_gt'] = total['unreliable_admitted_mass'] / (total['epsilon'] + total['admitted_mass'])
    for row in records:
        row['admission_totals'] = dict(totals[row['run_id']])
    return records, audits, ledger, totals


def iter_records(args):
    yield from build_experiment(args)[0]


def main():
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        spool = Path(temporary) / 'prompts.jsonl'
        audit_path = Path(str(output) + '.controller.jsonl')
        ledger_path = Path(str(output) + '.admissions.jsonl')
        with spool.open('w', encoding='utf-8') as prompts, audit_path.open('w', encoding='utf-8') as audits, ledger_path.open('w', encoding='utf-8') as ledger:
            def writer(handle):
                return lambda row: handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            _, _, _, totals = build_experiment(args, record_sink=writer(prompts), audit_sink=writer(audits), ledger_sink=writer(ledger))
        count = 0
        with spool.open(encoding='utf-8') as source, output.open('w', encoding='utf-8') as target:
            for line in source:
                row = json.loads(line)
                row['admission_totals'] = totals[row['run_id']]
                target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                count += 1
    Path(str(output) + '.admission_summary.json').write_text(json.dumps(list(totals.values()), indent=2, allow_nan=False) + '\n')
    print(f'[rq1-prompts] wrote {count} prompts to {output}')


if __name__ == '__main__':
    main()
