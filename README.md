# feature-store-demo

Offline/online feature store on SQLite with point-in-time-correct historical
joins, online serving lookups, and feature freshness metrics. The demo
quantifies exactly how much a naive latest-value join would leak.

## Problem

Training/serving skew and label leakage are classic silent ML failures: if
training features include values from *after* the label time, offline metrics
look great and production disappoints. A feature store's core job is to make
the correct join the easy join.

## Approach

- **Data (synthetic, seeded):** 50 users x 60 days, 3 features
  (`spend_7d`, `txn_count_7d`, `days_since_login`) emitted every 5 days with
  drifting values; ~15% of events arrive 3 days late; some users go inactive
  so their online features go stale. Labels at days 30/45/60.
- **Offline store:** append-only `feature_events(entity, feature, value,
  event_ts, ingestion_ts)` in SQLite, idempotent ingestion.
- **Point-in-time join:** for a label at time T, each feature takes the value
  with greatest `event_ts <= T`. With `respect_ingestion=True` (default) it
  also requires `ingestion_ts <= T` — only values that had actually arrived,
  which is what makes training reproducible.
- **Online store:** `online_features` latest-value table updated on ingest
  (a late old event never overwrites a newer value);
  `get_online_features(entity)` is the serving lookup.
- **Freshness:** per-feature mean/max age of online values and % of entities
  within a 7-day SLA.

## How to run

```bash
python3 demo.py                              # writes results.json + artifacts/*.db
python3 -m unittest discover -s tests -v     # stdlib only
```

## Actual results (from `python3 demo.py`, see `results.json`)

- Ingested **1,728 events**, 150 label rows, positive rate 0.5467
- **Point-in-time join: 0 future-leakage violations** (audited per row/feature)
- **Naive latest-value join would have leaked** on 91/150 rows for `spend_7d`,
  81/150 for `txn_count_7d`, 83/150 for `days_since_login` — i.e. most
  training rows would contain future information
- Online lookup example (`user-000`): spend_7d=320.49, txn_count_7d=17,
  days_since_login=5, all as of day 60
- Freshness at day 60: mean age **7.4 days**, max 25 days, **66% of entities
  within the 7-day SLA** (inactive users are stale — exactly what the metric
  exists to surface); by day 75 with no new events, 0% within SLA

## Limitations

- SQLite, single node, per-row join queries: fine for a demo, not a
  distributed feature platform (no streaming ingestion, TTL/eviction,
  feature registry/versioning, or access control).
- Features are precomputed values; no feature transformation definitions or
  backfill jobs.
- Freshness is computed on demand, not monitored/alerted continuously.
