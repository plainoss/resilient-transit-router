# Real-Time & Static DELFI Feed Setup

Pure safe-Rust `bins/rtr` consumes official German national transit feeds directly with zero Python sidecars or external connectors required:

1. **Static timetable:** Official `DELFI-Timetable GTFS` (`--single-gtfs-feed --rail-only`), fetched via stdlib-only [`scripts/update_gtfs.py`](../scripts/update_gtfs.py).
2. **Live GTFS-RT:** `Mobilithek DELFI-Realtime` over mTLS (`--rt-url`, `--rt-client-cert`, `--rt-client-key`, `--rt-etag-file`), with optional `--rt-fallback-url` failover (e.g. `https://realtime.gtfs.de/realtime-free.pb`).

---

## 1. Secrets & `.env` Hygiene

- Place mTLS client certificates/keys in a gitignored directory (e.g. `secrets/` locally or `/opt/resilient-transit-router/secrets/` on servers) with `chmod 0600`.
- Store feed URLs and paths **only** in `.env` (`chmod 0600`).
- **Never** commit `.env`, PEM/P12 keys, subscription URLs, or private bucket names to git.

---

## 2. Official `DELFI-Timetable GTFS` (Static)

> **Quota Warning:** The official `DELFI_STATIC_GTFS_URL` enforces a **`5 downloads/week` quota**. Always keep conditional GET state intact and avoid repeated manual downloads.

Fetch and validate a unified single-zip feed (or configure `DELFI_STATIC_GTFS_URL` for `scripts/update_gtfs.py`):

```bash
python3 scripts/update_gtfs.py \
  --raw-dir data/raw \
  --single-url "$DELFI_STATIC_GTFS_URL" \
  --single-name delfi_static.zip \
  --client-cert secrets/mobilithek.crt \
  --client-key secrets/mobilithek.key
```

Pass these flags (or env vars) to `bins/rtr`:
- `--single-gtfs-feed` (`RTR_SINGLE_GTFS_FEED=true`) — ingests a unified single GTFS zip (e.g. `delfi_static.zip`) when `fv_free.zip` and `rv_free.zip` are absent.
- `--rail-only` (`RTR_RAIL_ONLY=true`) — restricts ingestion to rail route types (`2` and `100..=117`).

If `DELFI-Timetable GTFS` is unavailable locally, `scripts/update_gtfs.py` (with no `--single-url`) defaults to public split feeds `fv_free.zip` + `rv_free.zip` from `download.gtfs.de`.

---

## 3. `Mobilithek DELFI-Realtime` (mTLS)

1. Subscribe to **DELFI-Realtime** on [Mobilithek](https://mobilithek.info/) and retrieve your pull URL and client certificate/key (convert `.p12` to PEM `.crt` + `.key` locally with `openssl pkcs12` if needed).
2. Configure `.env` (`chmod 0600`):

   ```bash
   RTR_RT_URL=https://...                  # Your Mobilithek DELFI-Realtime pull URL
   RTR_RT_CLIENT_CERT=secrets/mobilithek.crt
   RTR_RT_CLIENT_KEY=secrets/mobilithek.key
   RTR_RT_ETAG_FILE=data/live/rt_etag.json
   RTR_RT_POLL_SECS=15
   # Optional fallback (mTLS client cert/key are NEVER sent to fallback URLs):
   # RTR_RT_FALLBACK_URL=https://realtime.gtfs.de/realtime-free.pb
   ```

   *(Note: if `RTR_RT_CLIENT_CERT` and `RTR_RT_CLIENT_KEY` are unset and `RTR_RT_URL` targets `mobilithek.info` or a subdomain, `bins/rtr` falls back to `MOBILITHEK_CERT_PATH` / `MOBILITHEK_KEY_PATH`. Both cert and key are required.)*

3. Pass the matching CLI flags if not using environment variables:

   ```bash
   ./target/release/rtr --role monolith \
     --gtfs-dir data/raw \
     --single-gtfs-feed \
     --rail-only \
     --rt-url "$RTR_RT_URL" \
     --rt-client-cert secrets/mobilithek.crt \
     --rt-client-key secrets/mobilithek.key \
     --rt-etag-file data/live/rt_etag.json
   ```

---

## 4. Optional DB OpenBoards v1 (`commercial_gated`, default OFF)

DB OpenBoards v1 (`--openboards-enabled` / `RTR_OPENBOARDS_ENABLED=true`) adds a layered real-time primary lane isolated strictly inside `GatedPayload<T>` (see [`DATA_LICENSES.md`](../DATA_LICENSES.md) for WBT restrictions):

- **Credentials (env-only):** set `DB_OPENBOARDS_API_KEY` and `DB_OPENBOARDS_CLIENT_ID` in `.env` (`chmod 0600`). There are **no CLI flags** for these credentials, **no fallback** to `DB_API_KEY` / `DB_CLIENT_ID`, and values are never echoed in logs.
- **ML / Archive isolation:** OpenBoards never calls `BronzeObserver` (open archive). By default (`RTR_OPENBOARDS_ALLOW_ML_FEATURES=false`), all ML inference, `rt_history`, WAL settlement, and live scoring read strictly from `World::open_overlay()` (open feeds only).
- **Rate limits & merge mode:**
  - `RTR_OPENBOARDS_MAX_RPM` (`40`, clamped `5..=55`), `RTR_OPENBOARDS_BURST` (`5`, clamped `1..=10`)
  - `RTR_OPENBOARDS_TIER1_POLL_SECS` (`75`, `DIRECT` strictly 1 EVA/POST), `RTR_OPENBOARDS_TIER2_POLL_SECS` (`240`, round-robin `NONE` batch)
  - `RTR_OPENBOARDS_LOOKAHEAD_MIN` (`45`)
  - `RTR_OPENBOARDS_MERGE_MODE` (`layered` | `failover` | `primary-only`, default `layered`)
  - `RTR_OPENBOARDS_STATIONS_FILE` (default `data/openboards_hubs.json`)

## 5. Optional SIRI-ET (`has-a.name`, `CC BY 4.0`)

Configuration flags `--rt-siri-url` (`RTR_RT_SIRI_URL`), `--rt-siri-etag-file` (`RTR_RT_SIRI_ETAG_FILE`), `--rt-siri-allow-http-host` (`RTR_RT_SIRI_ALLOW_HTTP_HOST`), and `--rt-siri-poll-secs` (`RTR_RT_SIRI_POLL_SECS`, default `60`) drive the live `siri_rt` conditional-GET XML poller (`OpenLicense::CcBy4`, `feed_id = "siri_hasaname"`) with host-scoped HTTP allowlisting (never a global TLS bypass).

When `--archive-dir` is enabled, `bins/rtr` writes open-licensed Bronze frames into license- and feed-isolated paths (`bronze/license=<tag>/feed=<feed_id>/dt=YYYY-MM-DD/hr=HH/<cadence>_<epoch_ts>_<sha12>.<fmt>.zst` plus `.meta.json` sidecar) at `--archive-interval-secs` (default `300`, decoupled from live routing polls) with **per-`(license, feed_id)`** byte quotas and upload-ACK watermark gating via `scripts/sync_bronze_r2.py`.

## 6. Verification & Offline Replay

- **Live probe:** `python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz` (verifies `ready`, `degraded_reason`, `forecast.availability.status`, `forecast.age_sec`, and `rt.matched_trips`).
- **Offline `.pb` replay:** unset `RTR_RT_URL` and pass `--rt-file data/live/realtime-free.pb` (`RTR_RT_FILE`). `--rt-file` and `--rt-url` are mutually exclusive.
- **Conditional GET & freeze detection:** `rtr` sends `ETag` / `If-Modified-Since` and skips protobuf decode on HTTP `304`. `/readyz` flips to `503 rt_frozen` if the payload content hash stalls past the freeze threshold, even if upstream returns HTTP `200`.
