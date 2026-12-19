import unittest

from src.dataset import FEATURES, FeatureEvent, LabelEvent, generate, ts
from src.store import FeatureStore


def ev(entity, feature, value, event_day, ingest_day=None):
    return FeatureEvent(entity, feature, value, ts(event_day),
                        ts(event_day if ingest_day is None else ingest_day))


class TestPointInTimeJoin(unittest.TestCase):
    def setUp(self):
        self.store = FeatureStore(":memory:")
        self.store.ingest([
            ev("user-1", "spend_7d", 100.0, 10),
            ev("user-1", "spend_7d", 999.0, 40),   # future relative to label
        ])

    def test_no_future_leakage(self):
        rows = self.store.point_in_time_join(
            [LabelEvent("user-1", ts(30), 1)], ["spend_7d"])
        self.assertEqual(rows[0]["spend_7d"], 100.0)
        self.assertLessEqual(rows[0]["spend_7d__event_ts"], ts(30))

    def test_naive_join_would_leak(self):
        rows = self.store.naive_latest_join(
            [LabelEvent("user-1", ts(30), 1)], ["spend_7d"])
        self.assertEqual(rows[0]["spend_7d"], 999.0)

    def test_late_arriving_event_excluded_when_respecting_ingestion(self):
        store = FeatureStore(":memory:")
        store.ingest([ev("u", "spend_7d", 50.0, 10),
                      ev("u", "spend_7d", 80.0, 28, ingest_day=35)])  # late
        label = [LabelEvent("u", ts(30), 0)]
        strict = store.point_in_time_join(label, ["spend_7d"], respect_ingestion=True)
        lax = store.point_in_time_join(label, ["spend_7d"], respect_ingestion=False)
        self.assertEqual(strict[0]["spend_7d"], 50.0)   # not yet arrived at day 30
        self.assertEqual(lax[0]["spend_7d"], 80.0)

    def test_missing_feature_is_none_not_crash(self):
        rows = self.store.point_in_time_join(
            [LabelEvent("ghost", ts(30), 0)], ["spend_7d"])
        self.assertIsNone(rows[0]["spend_7d"])


class TestOnlineStore(unittest.TestCase):
    def test_online_lookup_returns_latest_and_ignores_late_old_event(self):
        store = FeatureStore(":memory:")
        store.ingest([ev("u", "spend_7d", 200.0, 20)])
        store.ingest([ev("u", "spend_7d", 50.0, 10, ingest_day=25)])  # old, late
        online = store.get_online_features("u")
        self.assertEqual(online["spend_7d"]["value"], 200.0)

    def test_ingest_is_idempotent(self):
        store = FeatureStore(":memory:")
        events, _ = generate(n_users=3, seed=1)
        first = store.ingest(events)
        second = store.ingest(events)
        self.assertEqual(first, len(events))
        self.assertEqual(second, 0)
        self.assertEqual(store.event_count(), len(events))

    def test_freshness_metrics(self):
        store = FeatureStore(":memory:")
        store.ingest([ev("fresh", "spend_7d", 1.0, 58),
                      ev("stale", "spend_7d", 1.0, 30)])
        metrics = store.freshness_metrics(ts(60), sla_days=7.0)["spend_7d"]
        self.assertEqual(metrics["entities"], 2)
        self.assertEqual(metrics["pct_within_sla"], 50.0)
        self.assertEqual(metrics["max_age_days"], 30.0)

    def test_full_dataset_pit_join_has_zero_violations(self):
        events, labels = generate(n_users=20, seed=3)
        store = FeatureStore(":memory:")
        store.ingest(events)
        rows = store.point_in_time_join(labels, FEATURES)
        for row in rows:
            for feature in FEATURES:
                event_ts = row[f"{feature}__event_ts"]
                if event_ts:
                    self.assertLessEqual(event_ts, row["label_ts"])


if __name__ == "__main__":
    unittest.main()
