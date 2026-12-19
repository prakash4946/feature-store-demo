"""Run: python3 demo.py

Builds the store from synthetic events, runs the point-in-time join, and
quantifies how much a naive latest-value join would have leaked. Writes
results.json; the SQLite db lands in artifacts/ (gitignored).
"""
import json
from pathlib import Path

from src.dataset import FEATURES, generate, ts
from src.store import FeatureStore


def main() -> None:
    events, labels = generate(n_users=50, seed=5)
    db_path = Path("artifacts/feature_store.db")
    if db_path.exists():
        db_path.unlink()  # demo is reproducible from scratch
    store = FeatureStore(db_path)
    inserted = store.ingest(events)

    pit_rows = store.point_in_time_join(labels, FEATURES, respect_ingestion=True)
    naive_rows = store.naive_latest_join(labels, FEATURES)

    # Leakage audit: PIT feature timestamps must never exceed the label time,
    # and count how many naive values differ from the PIT values.
    future_violations = sum(
        1 for row in pit_rows for f in FEATURES
        if row[f"{f}__event_ts"] and row[f"{f}__event_ts"] > row["label_ts"])
    differing = {f: sum(1 for p, n in zip(pit_rows, naive_rows) if p[f] != n[f])
                 for f in FEATURES}
    missing = {f: sum(1 for row in pit_rows if row[f] is None) for f in FEATURES}
    label_rate = round(sum(l.label for l in labels) / len(labels), 4)

    results = {
        "data": "synthetic feature/label events (seeded); ~15% arrive 3 days late",
        "n_events_ingested": inserted, "n_label_rows": len(labels),
        "label_positive_rate": label_rate,
        "point_in_time_join": {
            "respect_ingestion": True,
            "future_leakage_violations": future_violations,
            "missing_values_per_feature": missing,
            "example_row": pit_rows[0],
        },
        "naive_latest_join_leakage": {
            "rows_where_naive_differs_from_pit": differing,
            "note": "each differing value is a future feature value the naive "
                    "join would have trained on",
        },
        "online_lookup_example": {"entity_id": "user-000",
                                  "features": store.get_online_features("user-000")},
        "freshness_at_day_60": store.freshness_metrics(ts(60), sla_days=7.0),
        "freshness_at_day_75": store.freshness_metrics(ts(75), sla_days=7.0),
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    store.close()

    print(f"ingested {inserted} events, {len(labels)} label rows, "
          f"positive rate {label_rate}")
    print(f"PIT join future-leakage violations: {future_violations}")
    print(f"naive join differs from PIT on: {differing} of {len(labels)} rows per feature")
    print("online user-000:", results["online_lookup_example"]["features"])
    print("freshness @day60:", results["freshness_at_day_60"])
    print("freshness @day75:", results["freshness_at_day_75"])


if __name__ == "__main__":
    main()
