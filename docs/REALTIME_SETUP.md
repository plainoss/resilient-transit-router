# Real-Time Backbone Setup Checklist

This document covers configuring the three-tier real-time target state:

1. **Tier 1 (fast, honest delivery)** — gzip + conditional GET (`ETag` / `Last-Modified`), 25s GTFS-RT polling, tightened `Cache-Control: public, max-age=5, stale-while-revalidate=10`, browser auto-polling & stale-feed (`>120s`) indicator, PB `header.timestamp` staleness & RTRP stamping, `fchg` 401/403 circuit-breaker, `--promote-ob-real-upstream`, and per-stage inference timing logs.
2. **DB OpenBoards fast path** — decoupled standalone poller + on-demand hub enricher pushing strictly fresh (`<=120s`) updates into `POST /api/rt/openboards_overlay`.
3. **Mobilithek DELFI-Realtime backbone** — pluggable primary national GTFS-RT feed (offer `858688352316981248`) with automatic fallback to `https://realtime.gtfs.de/realtime-free.pb`.

---

## 1. Provisioning Mobilithek DELFI-Realtime (`offer_id = 858688352316981248`)

1. Register an organization/account on [Mobilithek](https://mobilithek.info/) and request a subscription to **DELFI-Realtime** (offer ID `858688352316981248`).
2. Obtain your pull subscription URL and authentication material (either mTLS client certificate + key PEM, or API/subscription key).
3. Store secrets **only** in `/opt/resilient-transit-router/.env` (`chmod 0600`) — never commit `.env` or PEM files:

   ```bash
   MOBILITHEK_DELFI_RT_URL=https://...            # Direct Mobilithek pull URL
   MOBILITHEK_CERT_PATH=/etc/rtr/mobilithek.crt   # Optional mTLS client cert (PEM)
   MOBILITHEK_KEY_PATH=/etc/rtr/mobilithek.key    # Optional mTLS client key (PEM)
   MOBILITHEK_API_KEY=...                         # Optional Bearer or custom header key
   MOBILITHEK_HEADER_NAME=                        # Leave empty for Authorization: Bearer
   GTFS_RT_FALLBACK_URL=https://realtime.gtfs.de/realtime-free.pb
   ```

4. Verify readiness and perform a live probe (never prints secrets):

   ```bash
   python3 -m pipeline.delfi_rt_connector --check-readiness --probe-live
   ```

   Expected output reports `"delfi_configured": true` and `"source": "mobilithek:delfi:858688352316981248"` (with automatic fallback to `"fallback:realtime.gtfs.de"` if the primary is unreachable or returns a non-2xx/truncated body).

5. Restart the engine and sidecar. Both Rust (`engine/src/main.rs`) and Python (`pipeline/rt_inference_daemon.py`) read the same `MOBILITHEK_*` variables automatically.

---

## 2. Optional DB Timetables v1 (`fchg/{eva}`) Subscription

If `DB_CLIENT_ID` / `DB_API_KEY` are configured **without** an active **Timetables v1** subscription in the DB API Marketplace, DB returns HTTP 401 `Cannot find valid subscription`.

- **Current behavior (safe):** `DbTimetablesFchgPoller` trips an in-process circuit-breaker on the first HTTP `401` or `403`, logs a single warning, and cleanly stops polling `fchg` for the rest of the process lifetime.
- **To suppress even the initial probe:** pass `--no-db-fchg` to `pipeline/rt_inference_daemon.py`.
- **To enable `fchg`:** subscribe your app in DB API Marketplace to **Timetables v1**, then restart the sidecar without `--no-db-fchg`.

---

## 3. Standalone DB OpenBoards Fast Path (Decoupled from RTRP)

The Rust engine exposes **`POST /api/rt/openboards_overlay`** on the admin router (same `require_admin_middleware` as `/api/rt/reload_snapshot` — mount behind `ADMIN_BIND=127.0.0.1:8081` + `ADMIN_TOKEN`).

Server-side safeguards:
- `max_age_secs` is **hard-capped to `120s`** — even if a caller sends `21600`, stale records are rejected so 6h backfill maps never leak into live routing.
- Sub-minute `REAL` delays override stale GTFS-RT on that stop; non-`REAL` updates only backfill missing stops.
- Platform changes (`pp -> pa`) are surfaced on `/api/trip` as `track`.
- Cancellations are stop-scoped (`skipped_stops`), promoting to full-trip cancellation only when every stop is skipped.
- Enriched trips/stops carry source tags (`openboards:fast`, `openboards:real`, `openboards:cancel`, `openboards:plat`, `gtfs-rt+openboards`) so A/B shadow eval stays clean.
- Fresh OpenBoards overlays are preserved across subsequent GTFS-RT background refreshes while still `<= 120s` old.

### Dry-run test (no POST to engine)

```bash
python3 -m pipeline.openboards_overlay_poller \
  --hubs 8000105,8000244,8000207,8000261 \
  --dry-run --once
```

### Continuous daemon mode (respects burst <= 10, <= 55 req/min, HTTP 429 Retry-After)

```bash
ADMIN_TOKEN="$ADMIN_TOKEN" \
python3 -m pipeline.openboards_overlay_poller \
  --engine-url http://127.0.0.1:8081/api/rt/openboards_overlay \
  --interval-sec 30 \
  --max-req-per-min 50 \
  --burst 10
```

### On-demand route/trip hub enrichment helper (~0.23s for 2–6 active hubs)

```python
from pipeline.openboards_overlay_poller import enrich_route_hubs

summary = enrich_route_hubs(
    ["8000105", "8000244", "8000207"],
    engine_url="http://127.0.0.1:8081/api/rt/openboards_overlay",
    dry_run=False,
)
```

---

## 4. Tier 1 Operational Tuning

- `GTFS_RT_POLL_SECS=25` (engine default `25`, minimum `10`; replaces previous `120s` interval).
- Both engine (`reqwest` `"gzip"`) and Python connector send `Accept-Encoding: gzip` and conditional `If-None-Match` / `If-Modified-Since` headers, skipping protobuf decode and disk writes on HTTP `304 Not Modified`.
- `/api/route` and `/api/trip` emit `Cache-Control: public, max-age=5, stale-while-revalidate=10` (`no-store` when `?sim=` or replay mode is active).
- `pipeline/rt_inference_daemon.py` now supports `--promote-ob-real-upstream` (opt-in, off by default) and logs per-stage timings (`stage_seconds`) after each cycle.
