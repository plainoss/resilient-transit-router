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

## 4. Verification & Offline Replay

- **Live probe:** `python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz` (verifies `ready`, `degraded_reason`, `forecast.availability.status`, `forecast.age_sec`, and `rt.matched_trips`).
- **Offline `.pb` replay:** unset `RTR_RT_URL` and pass `--rt-file data/live/realtime-free.pb` (`RTR_RT_FILE`). `--rt-file` and `--rt-url` are mutually exclusive.
- **Conditional GET & freeze detection:** `rtr` sends `ETag` / `If-Modified-Since` and skips protobuf decode on HTTP `304`. `/readyz` flips to `503 rt_frozen` if the payload content hash stalls past the freeze threshold, even if upstream returns HTTP `200`.
