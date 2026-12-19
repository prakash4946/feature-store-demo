"""Synthetic feature events + label events (honestly labelled synthetic).

50 users over 60 days. Every 5 days each user emits feature values
(spend_7d, txn_count_7d, days_since_login) that drift over time; labels are
recorded at days 30/45/60. Because features keep changing after each label,
joining labels to the *latest* feature values would leak the future -- which
is exactly what the point-in-time join in store.py prevents, and what the
demo measures.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
FEATURES = ["spend_7d", "txn_count_7d", "days_since_login"]
LABEL_DAYS = [30, 45, 60]


def ts(day: int) -> str:
    return (BASE + timedelta(days=day)).isoformat()


@dataclass(frozen=True)
class FeatureEvent:
    entity_id: str
    feature_name: str
    value: float
    event_ts: str       # when the feature value was true
    ingestion_ts: str   # when it arrived in the store (may be late)


@dataclass(frozen=True)
class LabelEvent:
    entity_id: str
    label_ts: str
    label: int


def generate(n_users: int = 50, seed: int = 5):
    rng = random.Random(seed)
    events: list[FeatureEvent] = []
    labels: list[LabelEvent] = []
    for u in range(n_users):
        entity = f"user-{u:03d}"
        spend = rng.uniform(20, 200)
        history: dict[int, dict[str, float]] = {}
        for day in range(0, 61, 5):
            spend = max(0.0, spend + rng.gauss(0, 25))          # random walk
            values = {
                "spend_7d": round(spend, 2),
                "txn_count_7d": float(max(0, round(spend / 18 + rng.gauss(0, 1.5)))),
                "days_since_login": float(rng.randint(0, 14)),
            }
            history[day] = values
            # ~15% of events arrive 3 days late (ingestion lag).
            lag = 3 if rng.random() < 0.15 else 0
            for name, value in values.items():
                events.append(FeatureEvent(entity, name, value, ts(day), ts(day + lag)))
        for day in LABEL_DAYS:
            # Label depends on features as of that day (churn-like rule + noise).
            v = history[day]
            score = v["days_since_login"] - 0.02 * v["spend_7d"] + rng.gauss(0, 2)
            labels.append(LabelEvent(entity, ts(day), int(score > 4)))
    return events, labels
