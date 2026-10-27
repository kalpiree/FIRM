from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Mapping, Sequence


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Event:

    event_id: str
    user_id: str
    item_id: str
    round: int
    feedback_strength: float = 1.0

    def __post_init__(self) -> None:
        for name in ("event_id", "user_id", "item_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        if isinstance(self.round, bool) or not isinstance(self.round, int):
            raise ValueError("round must be an integer")
        strength = _finite(self.feedback_strength, "feedback_strength")
        if not 0 <= strength <= 1:
            raise ValueError("feedback_strength must lie in [0, 1]")
        object.__setattr__(self, "feedback_strength", strength)


@dataclass(frozen=True)
class FIRMConfig:

    policies: tuple[float, ...]
    lambda_h: float
    theta: float = 0.10
    alpha: float = 0.05
    gamma_r: float = 0.70
    gamma_v: float = 1.0
    m_v: int = 5
    xi: float = 0.50
    epsilon: float = 1e-12
    eta_max: float | None = None

    def __post_init__(self) -> None:
        policies = tuple(_finite(p, "policy") for p in self.policies)
        object.__setattr__(self, "policies", policies)
        for name in ("lambda_h", "theta", "alpha", "gamma_r", "gamma_v", "xi", "epsilon"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not policies or len(set(policies)) != len(policies):
            raise ValueError("policies must be nonempty and unique")
        if not 0 < self.lambda_h <= 1 or any(not 0 <= p < self.lambda_h for p in policies):
            raise ValueError("require 0 <= every policy < lambda_h <= 1")
        for name in ("theta", "alpha", "gamma_r", "xi"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must lie strictly between zero and one")
        if not 0 < self.gamma_v <= 1:
            raise ValueError("gamma_v must lie in (0, 1]")
        if isinstance(self.m_v, bool) or not isinstance(self.m_v, int) or self.m_v < 1:
            raise ValueError("m_v must be a positive integer")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")
        maximum = 0.99 / (1 - self.theta) if self.eta_max is None else _finite(self.eta_max, "eta_max")
        if not 0 <= maximum < 1 / (1 - self.theta):
            raise ValueError("eta_max must satisfy 0 <= eta_max < 1/(1-theta)")

        if 1 + maximum * (self.theta - 1) <= 0:
            raise ValueError("eta_max is numerically too close to the open upper bound")
        object.__setattr__(self, "eta_max", maximum)


class PoincareKernel:

    def __init__(self, embeddings: Mapping[str, Sequence[float]], curvature: float = 1.0,
                 sigma: float = 1.0) -> None:
        self.curvature = _finite(curvature, "curvature")
        self.sigma = _finite(sigma, "sigma")
        if self.curvature <= 0 or self.sigma <= 0:
            raise ValueError("curvature and sigma must be positive")
        if not embeddings:
            raise ValueError("fixed Poincare embeddings are required")
        self._embeddings: dict[str, tuple[float, ...]] = {}
        self._norms: dict[str, float] = {}
        dimension: int | None = None
        for item_id, vector in embeddings.items():
            if not isinstance(item_id, str) or not item_id:
                raise ValueError("embedding item identifiers must be nonempty strings")
            point = tuple(_finite(v, f"embedding[{item_id}]") for v in vector)
            dimension = len(point) if dimension is None else dimension
            if not point or len(point) != dimension:
                raise ValueError("embeddings must have a common positive dimension")
            norm = math.fsum(x * x for x in point)
            if not math.isfinite(norm) or self.curvature * norm >= 1:
                raise ValueError(f"item {item_id!r} is outside the open Poincare ball")
            self._embeddings[item_id] = point
            self._norms[item_id] = norm

    def require_items(self, item_ids: Sequence[str]) -> None:
        missing = sorted(set(item_ids).difference(self._embeddings))
        if missing:
            raise ValueError(f"missing fixed Poincare embeddings: {missing[:10]}")

    def distance(self, first: str, second: str) -> float:
        self.require_items((first, second))
        square = math.fsum((a - b) ** 2 for a, b in zip(self._embeddings[first], self._embeddings[second]))
        denominator = (1 - self.curvature * self._norms[first]) * (1 - self.curvature * self._norms[second])


        return 2 * math.asinh(math.sqrt(self.curvature * square / denominator)) / math.sqrt(self.curvature)

    def __call__(self, first: str, second: str) -> float:
        scaled = self.distance(first, second) / self.sigma
        return math.exp(-0.5 * scaled * scaled)

    def require_cosine_items(self, item_ids: Sequence[str]) -> None:
        self.require_items(item_ids)
        zero = sorted({item_id for item_id in item_ids if self._norms[item_id] == 0})
        if zero:
            raise ValueError(f"cosine similarity requires nonzero embeddings: {zero[:10]}")

    def cosine(self, first: str, second: str) -> float:
        self.require_cosine_items((first, second))
        dot = math.fsum(a * b for a, b in zip(self._embeddings[first], self._embeddings[second]))
        similarity = dot / (math.sqrt(self._norms[first]) * math.sqrt(self._norms[second]))
        return min(1.0, max(-1.0, similarity))


def predictable_eta(previous_risks: Sequence[float], theta: float, eta_max: float) -> float:
    differences = [theta - risk for risk in previous_risks]
    if not differences or eta_max == 0 or math.fsum(differences) <= 0:
        return 0.0
    def derivative(eta: float) -> float:
        return math.fsum(d / (1 + eta * d) for d in differences)
    if derivative(eta_max) >= 0:
        return eta_max
    lower, upper = 0.0, eta_max
    for _ in range(80):
        middle = (lower + upper) / 2
        if derivative(middle) > 0:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


@dataclass
class _Record:
    event: Event
    sequence: int
    support: float
    candidate_weights: dict[float, float]
    committed_weight: float = 0.0
    committed: bool = False
    initialization: bool = False
    followup_count: int = 0
    followup_numerator: float = 0.0
    followup_denominator: float = 0.0
    validation_label: int | None = None
    validation_round: int | None = None
    delayed_support: float | None = None


class FIRMController:

    def __init__(self, config: FIRMConfig, kernel: PoincareKernel,
                 utilities: Mapping[float, float], variant: str = "full",
                 profile: bool = False) -> None:
        variants = {
            "full": "full", "care": "full", "firm": "full",
            "cosine": "cosine", "care_euclidean": "cosine",
            "no_retention": "no_retention", "care_no_retention": "no_retention",
            "binary_weight": "binary_weight", "care_binary_weight": "binary_weight",
            "no_delayed_validation": "no_delayed_validation", "care_no_delayed_validation": "no_delayed_validation",
            "no_anytime": "no_anytime", "care_no_anytime": "no_anytime",
            "no_utility": "no_utility", "care_no_utility": "no_utility",
        }
        if variant not in variants:
            raise ValueError(f"unsupported controller variant: {variant!r}")
        if type(profile) is not bool:
            raise ValueError("profile must be a boolean")
        self.variant = variants[variant]
        self.profile = profile
        self._delayed_enabled = self.variant != "no_delayed_validation"
        self._certification_enabled = self.variant not in {"no_delayed_validation", "no_anytime"}
        self.config = config
        self.kernel = kernel
        normalized = {float(key): _finite(value, "cached validation utility") for key, value in utilities.items()}
        if len(normalized) != len(utilities) or set(normalized) != set(config.policies):
            raise ValueError("cached validation utilities must cover exactly every candidate policy")
        self._utilities = normalized
        self._records: dict[str, _Record] = {}
        self._by_user: dict[str, list[_Record]] = {}
        self._pending: dict[str, list[_Record]] = {}
        self._log_e = dict.fromkeys(config.policies, 0.0)
        self._risk_history: dict[float, list[float]] = {p: [] for p in config.policies}
        self._last_round: int | None = None
        self._started = False
        self._initialized = False
        self._sequence = 0

    def _check_events(self, events: Sequence[Event]) -> list[Event]:
        events = list(events)
        if any(not isinstance(event, Event) for event in events):
            raise TypeError("events must be Event instances containing only observable fields")
        identifiers = [event.event_id for event in events]
        if len(identifiers) != len(set(identifiers)) or any(event_id in self._records for event_id in identifiers):
            raise ValueError("event_id must be unique across initialization and the entire stream")
        item_ids = [event.item_id for event in events]
        if self.variant == "cosine":
            self.kernel.require_cosine_items(item_ids)
        else:
            self.kernel.require_items(item_ids)
        return events

    def initialize_history(self, events: Sequence[Event]) -> None:
        if self._started or self._initialized:
            raise ValueError("initialize_history is allowed only once before processing any round")
        events = self._check_events(events)
        for event in sorted(events, key=lambda event: event.round):
            record = _Record(event, self._sequence, 1.0, dict.fromkeys(self.config.policies, 1.0),
                             committed_weight=1.0, committed=True, initialization=True)
            self._store(record)
        self._last_round = max((event.round for event in events), default=None)
        self._initialized = True

    def _store(self, record: _Record) -> None:
        self._records[record.event.event_id] = record
        self._by_user.setdefault(record.event.user_id, []).append(record)
        self._sequence += 1

    def _retention(self, record: _Record, round_number: int) -> float:
        weight = record.committed_weight
        if self.variant == "no_retention":
            return weight
        return weight + (1 - weight) * self.config.gamma_r ** (round_number - record.event.round)

    def _similarity(self, first: str, second: str) -> float:
        return self.kernel.cosine(first, second) if self.variant == "cosine" else self.kernel(first, second)

    def _support(self, event: Event) -> float:
        masses, terms = [], []
        for record in self._by_user.get(event.user_id, ()):
            mass = self._retention(record, event.round) * record.event.feedback_strength
            masses.append(mass)
            terms.append(mass * self._similarity(event.item_id, record.event.item_id))
        denominator = math.fsum(masses)
        density = math.fsum(terms) / denominator if denominator > 0 else 0.0
        return min(1.0, max(0.0, event.feedback_strength * density))

    def process_round(self, events: Sequence[Event]) -> dict:
        started = time.perf_counter() if self.profile else None
        events = self._check_events(events)
        if not events or len({event.round for event in events}) != 1:
            raise ValueError("process_round requires a nonempty batch with one shared round")
        round_number = events[0].round
        if self._last_round is not None and round_number <= self._last_round:
            raise ValueError("round numbers must increase strictly across process_round calls")

        records = []
        for index, event in enumerate(events):
            support = self._support(event)
            weights = {p: (float(support >= p) if self.variant == "binary_weight"
                           else min(1.0, max(0.0, (support - p) / (self.config.lambda_h - p))))
                       for p in self.config.policies}
            records.append(_Record(event, self._sequence + index, support, weights))
        evidence_finished = time.perf_counter() if self.profile else None
        proposed_eta = {p: (predictable_eta(self._risk_history[p], self.config.theta, self.config.eta_max)
                           if self._certification_enabled else 0.0)
                        for p in self.config.policies}
        eta_finished = time.perf_counter() if self.profile else None
        grouped: dict[str, list[Event]] = {}
        for event in events:
            grouped.setdefault(event.user_id, []).append(event)
        matured: list[_Record] = []
        for user_id, incoming in grouped.items():
            remaining = []
            for record in self._pending.get(user_id, ()):
                temporal = self.config.gamma_v ** (round_number - record.event.round - 1)
                record.followup_count += len(incoming)
                record.followup_numerator += math.fsum(
                    temporal * event.feedback_strength * self._similarity(record.event.item_id, event.item_id)
                    for event in incoming)
                record.followup_denominator += math.fsum(temporal * event.feedback_strength for event in incoming)
                if record.followup_count >= self.config.m_v:
                    record.delayed_support = record.followup_numerator / (self.config.epsilon + record.followup_denominator)
                    record.validation_label = int(record.delayed_support >= self.config.xi)
                    record.validation_round = round_number
                    matured.append(record)
                else:
                    remaining.append(record)
            self._pending[user_id] = remaining
        validation_finished = time.perf_counter() if self.profile else None
        policy_audit: dict[str, dict] = {}
        feasible: list[float] = []
        certified: list[float] = []
        log_threshold = math.log(len(self.config.policies)) - math.log(self.config.alpha)
        for policy in self.config.policies:
            mass = math.fsum(record.candidate_weights[policy] for record in matured)
            unsupported = math.fsum(record.candidate_weights[policy] * (1 - record.validation_label) for record in matured)
            risk = (unsupported / mass if mass > 0 else 0.0) if self._delayed_enabled else None
            monitor_updated = mass > 0 and self._certification_enabled
            eta = proposed_eta[policy] if monitor_updated else 0.0
            if monitor_updated:
                self._log_e[policy] += math.log1p(eta * (self.config.theta - risk))
            is_certified = self._certification_enabled and self._log_e[policy] >= log_threshold
            is_feasible = ((not self._delayed_enabled) or
                           ((is_certified or not self._certification_enabled) and risk <= self.config.theta))
            if is_certified:
                certified.append(policy)
            if is_feasible:
                feasible.append(policy)
            policy_audit[str(policy)] = {
                "risk": risk, "validated_admitted_mass": mass, "unsupported_admitted_mass": unsupported,
                "eta": eta, "proposed_eta_from_previous_risks": proposed_eta[policy],
                "prior_validation_rounds": len(self._risk_history[policy]),
                "monitor_updated": monitor_updated, "log_e": self._log_e[policy],
                "risk_available": self._delayed_enabled and mass > 0,
                "certified": is_certified, "feasible": is_feasible, "cached_utility": self._utilities[policy],
            }


            if matured:
                self._risk_history[policy].append(risk)
        if self.variant == "no_utility":
            selected = min(feasible, key=lambda policy: (policy_audit[str(policy)]["risk"], policy)) if feasible else None
        else:
            selected = min(feasible, key=lambda policy: (-self._utilities[policy], policy)) if feasible else None
        selection_finished = time.perf_counter() if self.profile else None
        for record in records:
            record.committed = selected is not None
            record.committed_weight = record.candidate_weights[selected] if selected is not None else 0.0
            self._store(record)
            if self._delayed_enabled:
                self._pending.setdefault(record.event.user_id, []).append(record)
        self._started = True
        self._last_round = round_number
        result = {
            "variant": self.variant, "delayed_validation_enabled": self._delayed_enabled,
            "certification_enabled": self._certification_enabled,
            "risk_available": self._delayed_enabled and bool(matured),
            "selection_objective": "minimum_current_risk" if self.variant == "no_utility" else "maximum_cached_validation_utility",
            "round": round_number, "selected_policy": selected, "committed": selected is not None,
            "certified_policies": certified, "feasible_policies": feasible,
            "certification_threshold": len(self.config.policies) / self.config.alpha if self._certification_enabled else None,
            "log_certification_threshold": log_threshold if self._certification_enabled else None, "policies": policy_audit,
            "events": [self._record_json(record) for record in records],
            "validated_events": [self._record_json(record) for record in matured],
            "committed_weights": {record.event.event_id: record.committed_weight for record in records},
            "newly_validated_event_ids": [record.event.event_id for record in matured],
            "pending_events": sum(len(queue) for queue in self._pending.values()),
            "total_admitted_weight": self.total_admitted_weight,
            "fallback_reason": (None if selected is not None else
                                ("no certified policy passes current observed-risk constraint" if self._certification_enabled
                                 else "no policy passes current observed-risk constraint")),
        }
        if self.profile:
            finished = time.perf_counter()
            result["timings_ms"] = {
                "evidence_weighting": (evidence_finished - started) * 1000,
                "delayed_validation": (validation_finished - eta_finished) * 1000,
                "policy_monitor_selection": (eta_finished - evidence_finished + selection_finished - validation_finished) * 1000,
                "commit": (finished - selection_finished) * 1000,
                "total": (finished - started) * 1000,
            }
        return result

    @staticmethod
    def _record_json(record: _Record) -> dict:
        event = record.event
        return {
            "event_id": event.event_id, "user_id": event.user_id, "item_id": event.item_id,
            "round": event.round, "feedback_strength": event.feedback_strength,
            "support": record.support,
            "candidate_weights": {str(p): weight for p, weight in record.candidate_weights.items()},
            "weight": record.committed_weight, "committed_weight": record.committed_weight,
            "committed": record.committed, "initialization": record.initialization,
            "followup_count": record.followup_count, "delayed_support": record.delayed_support,
            "validation_label": record.validation_label, "validation_round": record.validation_round,
        }

    @property
    def total_admitted_weight(self) -> float:
        return math.fsum(record.committed_weight for record in self._records.values() if not record.initialization)

    @property
    def event_records(self) -> list[dict]:
        return [self._record_json(record) for record in self._records.values()]

    def get_context(self, user_id: str, max_events: int | None = None, *,
                    round_number: int | None = None) -> list[dict]:
        if max_events is not None and (isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 0):
            raise ValueError("max_events must be a nonnegative integer or None")
        records = [record for record in self._by_user.get(user_id, ())
                   if record.committed and record.committed_weight > 0 and record.event.feedback_strength > 0]
        next_round = (self._last_round + 1) if self._last_round is not None else 0
        if round_number is not None:
            if isinstance(round_number, bool) or not isinstance(round_number, int):
                raise ValueError("round_number must be an integer")
            if self._last_round is not None and round_number <= self._last_round:
                raise ValueError("context round_number must follow all observed feedback")
            next_round = round_number
        if max_events is not None:
            records = sorted(records, key=lambda record: (
                self._retention(record, next_round) * record.event.feedback_strength,
                record.event.round, record.sequence), reverse=True)[:max_events]
        return [self._record_json(record) for record in sorted(records, key=lambda record: (record.event.round, record.sequence))]
