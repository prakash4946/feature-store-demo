"""SQLite offline/online feature store with point-in-time-correct joins.

Offline store: append-only ``feature_events`` (entity, feature, value,
event_ts, ingestion_ts). Online store: ``online_features`` holding the
latest value per (entity, feature) for low-latency serving lookups.

Point-in-time join: for a label at time T, each feature takes the value with
the greatest event_ts <= T (never a future value). With
``respect_ingestion=True`` it additionally requires ingestion_ts <= T, i.e.
only values that had actually arrived by T -- the stricter, training-
reproducible semantics.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from pathlib import Path

from .dataset import FeatureEvent, LabelEvent

MAX_EVENTS_PER_INGEST = 100_000
MAX_LABELS_PER_JOIN = 100_000
MAX_FEATURES_PER_JOIN = 256
MAX_NAME_LENGTH = 256


def _check_name(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_NAME_LENGTH:
        raise ValueError(f"{field} must be a non-empty string of at most "
                         f"{MAX_NAME_LENGTH} characters")


def _check_join_inputs(labels, feature_names):
    if len(labels) > MAX_LABELS_PER_JOIN:
        raise ValueError(f"at most {MAX_LABELS_PER_JOIN} labels per join")
    if len(feature_names) > MAX_FEATURES_PER_JOIN:
        raise ValueError(f"at most {MAX_FEATURES_PER_JOIN} features per join")
    for feature in feature_names:
        _check_name(feature, "feature_name")


def _check_timestamp(value, field):
    _check_name(value, field)
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc


class FeatureStore:
    def __init__(self, db_path: str | Path = ":memory:"):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS feature_events (
                entity_id TEXT, feature_name TEXT, value REAL,
                event_ts TEXT, ingestion_ts TEXT,
                PRIMARY KEY (entity_id, feature_name, event_ts));
            CREATE INDEX IF NOT EXISTS idx_events
                ON feature_events (entity_id, feature_name, event_ts);
            CREATE TABLE IF NOT EXISTS online_features (
                entity_id TEXT, feature_name TEXT, value REAL, event_ts TEXT,
                PRIMARY KEY (entity_id, feature_name));
        """)

    # -- ingestion -----------------------------------------------------------
    def ingest(self, events: list[FeatureEvent]) -> int:
        """Insert events (idempotent on PK) and update the online store.

        The online value only moves forward: an old event arriving late does
        not overwrite a newer value.
        """
        events = list(events)
        if len(events) > MAX_EVENTS_PER_INGEST:
            raise ValueError(f"at most {MAX_EVENTS_PER_INGEST} events per ingest")
        # Validate the whole batch before writing anything, so a bad
        # event cannot leave a partially-ingested batch behind.
        for e in events:
            _check_name(e.entity_id, "entity_id")
            _check_name(e.feature_name, "feature_name")
            if (not isinstance(e.value, (int, float))
                    or isinstance(e.value, bool) or not math.isfinite(e.value)):
                raise ValueError("feature value must be a finite number")
            _check_timestamp(e.event_ts, "event_ts")
            _check_timestamp(e.ingestion_ts, "ingestion_ts")
        inserted = 0
        with self.conn:
            for e in events:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO feature_events VALUES (?,?,?,?,?)",
                    (e.entity_id, e.feature_name, e.value, e.event_ts, e.ingestion_ts))
                inserted += cur.rowcount
                self.conn.execute("""
                    INSERT INTO online_features VALUES (?,?,?,?)
                    ON CONFLICT(entity_id, feature_name) DO UPDATE
                    SET value=excluded.value, event_ts=excluded.event_ts
                    WHERE excluded.event_ts >= online_features.event_ts
                """, (e.entity_id, e.feature_name, e.value, e.event_ts))
        return inserted

    # -- offline: point-in-time join ----------------------------------------
    def _value_as_of(self, entity: str, feature: str, as_of: str,
                     respect_ingestion: bool) -> tuple[float, str] | None:
        sql = ("SELECT value, event_ts FROM feature_events "
               "WHERE entity_id=? AND feature_name=? AND event_ts<=? ")
        params: list = [entity, feature, as_of]
        if respect_ingestion:
            sql += "AND ingestion_ts<=? "
            params.append(as_of)
        sql += "ORDER BY event_ts DESC LIMIT 1"
        row = self.conn.execute(sql, params).fetchone()
        return (row["value"], row["event_ts"]) if row else None

    def point_in_time_join(self, labels: list[LabelEvent], feature_names: list[str],
                           respect_ingestion: bool = True) -> list[dict]:
        _check_join_inputs(labels, feature_names)
        rows = []
        for label in labels:
            row: dict = {"entity_id": label.entity_id, "label_ts": label.label_ts,
                         "label": label.label}
            for feature in feature_names:
                found = self._value_as_of(label.entity_id, feature,
                                          label.label_ts, respect_ingestion)
                row[feature] = found[0] if found else None
                row[f"{feature}__event_ts"] = found[1] if found else None
            rows.append(row)
        return rows

    def naive_latest_join(self, labels: list[LabelEvent],
                          feature_names: list[str]) -> list[dict]:
        """The leaky baseline: latest value overall, ignoring label time."""
        _check_join_inputs(labels, feature_names)
        rows = []
        for label in labels:
            row = {"entity_id": label.entity_id, "label_ts": label.label_ts,
                   "label": label.label}
            for feature in feature_names:
                found = self._value_as_of(label.entity_id, feature,
                                          "9999-12-31", respect_ingestion=False)
                row[feature] = found[0] if found else None
            rows.append(row)
        return rows

    # -- online serving --------------------------------------------------------
    def get_online_features(self, entity_id: str) -> dict[str, dict]:
        rows = self.conn.execute(
            "SELECT feature_name, value, event_ts FROM online_features "
            "WHERE entity_id=? ORDER BY feature_name", (entity_id,)).fetchall()
        return {r["feature_name"]: {"value": r["value"], "event_ts": r["event_ts"]}
                for r in rows}

    # -- freshness -------------------------------------------------------------
    def freshness_metrics(self, now_ts: str, sla_days: float = 7.0) -> dict:
        """Per-feature staleness of the online store as of ``now_ts``."""
        _check_timestamp(now_ts, "now_ts")
        if not math.isfinite(sla_days) or sla_days < 0:
            raise ValueError("sla_days must be finite and non-negative")
        now = datetime.fromisoformat(now_ts)
        metrics = {}
        features = [r[0] for r in self.conn.execute(
            "SELECT DISTINCT feature_name FROM online_features ORDER BY 1")]
        for feature in features:
            rows = self.conn.execute(
                "SELECT event_ts FROM online_features WHERE feature_name=?",
                (feature,)).fetchall()
            ages = [(now - datetime.fromisoformat(r["event_ts"])).total_seconds() / 86400
                    for r in rows]
            metrics[feature] = {
                "entities": len(ages),
                "mean_age_days": round(sum(ages) / len(ages), 3),
                "max_age_days": round(max(ages), 3),
                "pct_within_sla": round(
                    100 * sum(a <= sla_days for a in ages) / len(ages), 1),
                "sla_days": sla_days,
            }
        return metrics

    def event_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM feature_events").fetchone()[0]

    def close(self) -> None:
        self.conn.close()
