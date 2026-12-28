# Production Cutover Runbook (`rtr` v2 Monolith)

Zero-downtime cutover checklist for swapping `:8080` to pure safe-Rust v2 (`bins/rtr --role monolith`) with official `DELFI-Timetable GTFS`, `Mobilithek DELFI-Realtime` mTLS, and Stage 3 live-only `.rtrm` v2 (`s3_l4_live_only_v1.rtrm`). Keep `ADMIN_BIND` loopback-only (`127.0.0.1:8081` / `127.0.0.1:8085`) with `RTR_ADMIN_TOKEN` set.

## Stage 3 Champion Upgrade Notes (`s2_l4_can_only` → `s3_l4_live_only_v1`)

- Bundle: `s3_l4_live_only_v1.rtrm` (`13.5 MB`, schema `78/26/3/70`, `trip_next:1`, `has_embedded_scaler=true`).
- Morning-rush live shadow A/B vs `s2_l4_can_only`: `owner_unk` dropped `80.1% → 2.0%`, feature imputation dropped `71.9% → 28.9%`.
- **Fresh recalibrator WAL directory required:** When switching the champion bundle from `s2_l4` to `s3_l4`, configure a **brand-new empty `RTR_WAL_DIR`** (e.g. `data/live/wal_s3_v1/`) so Stage 2 residual calibration entries are never replayed against Stage 3 predictions.
- **Static DELFI quota:** Official `DELFI_STATIC_GTFS_URL` enforces a **`5 downloads/week` quota** — never run uncached loops or redundant fetches against it. Keep `scripts/update_gtfs.py` conditional GET state intact.

## 1. Build & Verify Artifacts

```bash
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr -p rtr-cli --locked
(cd web-app && npm ci && npm run build) && test -f web-app/dist/index.html
./target-v2/release/rtr-cli rtrm verify \
  --input data/models/s3_l4_live_only_v1.rtrm \
  --pubkey-file data/models/s3_l4_live_only_v1.pub
./target-v2/release/rtr-cli rtrm leak-check \
  --input data/models/s3_l4_live_only_v1.rtrm
```

Abort on any non-zero exit or if any Ed25519 secret signing key is present on the production host.

## 2. Side-by-Side Bring-Up (`:8084` / `:8085`, Full Mode)

Create required runtime directories (and fresh WAL dir if migrating from `s2_l4`) before starting the engine or systemd units:

```bash
sudo install -d -o rtr -g rtr -m 0750 \
  /opt/resilient-transit-router/data/raw \
  /opt/resilient-transit-router/data/raw_delfi \
  /opt/resilient-transit-router/data/live \
  /opt/resilient-transit-router/data/live/wal_s3_v1 \
  /opt/resilient-transit-router/data/archive
```

If enabling R2 archive sync under `ProtectHome=true`, place `rclone.conf` outside `/home` and set `RCLONE_CONFIG=/etc/rtr/rclone.conf` in `.env`:

```bash
sudo install -d -o root -g rtr -m 0750 /etc/rtr
sudo install -o rtr -g rtr -m 0600 /path/to/rclone.conf /etc/rtr/rclone.conf
```

Then start v2 alongside live `:8080` **without** `--allow-no-forecast`:

```bash
RTR_BIND=127.0.0.1:8084 ADMIN_BIND=127.0.0.1:8085 RTR_ADMIN_TOKEN="$RTR_ADMIN_TOKEN" \
RTR_GTFS_DIR=/opt/resilient-transit-router/data/raw \
RTR_SINGLE_GTFS_FEED=true \
RTR_RAIL_ONLY=true \
RTR_RT_URL="$MOBILITHEK_DELFI_RT_URL" \
RTR_RT_CLIENT_CERT=/opt/resilient-transit-router/secrets/mobilithek.crt \
RTR_RT_CLIENT_KEY=/opt/resilient-transit-router/secrets/mobilithek.key \
RTR_RT_ETAG_FILE=/opt/resilient-transit-router/data/live/rt_etag.json \
RTR_DATA_DIR=/opt/resilient-transit-router/data \
RTR_WEB_DIST=/opt/resilient-transit-router/web-app/dist \
RTR_AUDIT_JSONL=/opt/resilient-transit-router/data/live/audit-shadow.jsonl \
RTR_RTRM_BUNDLE=/opt/resilient-transit-router/data/models/s3_l4_live_only_v1.rtrm \
RTR_RTRM_PUBKEY=/opt/resilient-transit-router/data/models/s3_l4_live_only_v1.pub \
RTR_WAL_DIR=/opt/resilient-transit-router/data/live/wal_s3_v1 \
RTR_ARCHIVE_DIR=/opt/resilient-transit-router/data/archive \
./target-v2/release/rtr --role monolith
```

> Note: `RTR_RT_CLIENT_CERT` and `RTR_RT_CLIENT_KEY` (PEM) are sent **only** to the primary `RTR_RT_URL`, never to optional `RTR_RT_FALLBACK_URL` endpoints. Store credentials and PEM files outside git (`chmod 0600`). See [`REALTIME_SETUP.md`](REALTIME_SETUP.md).

Verify before shifting traffic:
1. Readiness probe: `python3 scripts/check_health.py --url http://127.0.0.1:8084/readyz` → exit `0` (`ready=True`, `degraded=False`, `degraded_reason=none`, `inference_failed=False`, `rt.matched_trips > 100`).
2. Health detail: `python3 scripts/check_health.py --url http://127.0.0.1:8084/api/health` → exit `0`.
3. Metrics: `curl -fsS -H "Authorization: Bearer $RTR_ADMIN_TOKEN" http://127.0.0.1:8085/metrics` → `rtr_ready 1`, `rtr_forecast_generation >= 1`, `rtr_rt_matched_trips > 100`.
4. SPA & API boundary: `http://127.0.0.1:8084/` → HTTP `200`; `/api` → HTTP `404` JSON (not HTML).
5. Shadow diff: `python3 scripts/rtr_shadow_verify.py --candidate-url http://127.0.0.1:8084 --fixtures-dir <recorded_fixtures_dir>`.

## 3. Atomic Swap Behind `cloudflared` / Caddy

1. Point ingress to `:8084` and reload:
   - `cloudflared`: set `service: http://127.0.0.1:8084` in `/etc/cloudflared/config.yml` → `sudo systemctl reload cloudflared`.
   - Caddy: set `reverse_proxy 127.0.0.1:8084` in `/etc/caddy/Caddyfile` → `sudo systemctl reload caddy`.
2. Drain in-flight requests for 15–30 s, then stop the previous `:8080`/`:8081` process (retain previous binary, `.rtrm` bundle, and WAL dir for instant rollback).
3. Install & start v2 systemd units on `:8080`/`:8081`:
   ```bash
   sudo cp deploy/systemd/rtr-engine.service deploy/systemd/rtr-gtfs-update.service \
           deploy/systemd/rtr-gtfs-update.timer deploy/systemd/rtr-healthcheck.service \
           deploy/systemd/rtr-healthcheck.timer deploy/systemd/rtr-archive-sync.service \
           /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now rtr-engine.service rtr-gtfs-update.timer rtr-healthcheck.timer rtr-archive-sync.service
   # Audit log rotation & journald disk cap
   sudo cp deploy/logrotate-rtr-audit /etc/logrotate.d/rtr-audit
   sudo install -d /etc/systemd/journald.conf.d
   printf '[Journal]\nSystemMaxUse=1G\n' | sudo tee /etc/systemd/journald.conf.d/rtr.conf >/dev/null
   sudo systemctl restart systemd-journald
   ```
   > On hosts upgrading from the legacy hourly timer, run `sudo systemctl disable --now rtr-archive-sync.timer` so it does not compete with continuous `rtr-archive-sync.service`.
4. Confirm `python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz` exits `0`, repoint `cloudflared`/Caddy to `:8080`, reload, then `SIGTERM` the temporary `:8084` process.

## 4. 72-Hour Soak Gates

- `rtr-healthcheck.timer`: `100%` pass rate via `scripts/check_health.py` on `/readyz` (zero `rt_frozen`, `inference_failed`, or `forecast_stale > 900s`; verifies `.upload_ack.json` freshness when R2 sync is configured).
- Steady RSS safely below `MemoryHigh=5G` / `MemoryMax=6G` (host `≥ 8 GB RAM`, no monotonic growth across RT ticks or GTFS reloads).
- `rtr_audit_dropped_total == 0`, `rtr_rt_failures_total` flat, `rtr_route_overloaded_total` near zero; `audit.jsonl` rotation active via `/etc/logrotate.d/rtr-audit` and `journald` capped at `SystemMaxUse=1G`.
- At least one `rtr-gtfs-update.service` run succeeded (`POST /admin/reload` HTTP `200`, `TimeoutStartSec=600`) while staying well inside the `5 downloads/week` DELFI static quota (`--min-interval-hours 48`); daily `Europe/Berlin` date rollovers trigger `/admin/reload` even on HTTP `304`.
- `rtr-archive-sync.service` stays active continuously (`--loop --interval-sec 300 --strict-static`, or exits `0` cleanly when `RTR_R2_BUCKET`/`R2_BUCKET` or `RTR_R2_REMOTE` are unset). Note that `RTR_ARCHIVE_MAX_MB` is **per `(license, feed_id)` bucket**, not a global cap.
- Sampled `x-rtr-replay-manifest` stamps pass `rtr-cli replay`; `rtr_calib_wal_offset > 0` in the new WAL directory.

## 5. Instant Rollback

```bash
# 1. Revert .env to the previous N-1 .rtrm bundle, pubkey, and WAL directory (or use /admin/shadow-rollback for hot swap).
# 2. Restart rtr-engine.service and verify readiness:
sudo systemctl restart rtr-engine.service
python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz
# 3. If a bad GTFS swap caused the failure, restore data/raw/*.zip.prev and POST /admin/reload.
```

## 6. Post-Cutover Cleanup (After 72 h Soak Only)

1. Confirm only the expected `rtr` PID is bound to `:8080`/`:8081` (`ss -tlnp`).
2. Archive the old `s2_l4` WAL directory and rollback bundle offsite (exclude `.env*`, `secrets/`, and any gated data).
3. Verify CI passes on Rust `1.95.0` and `web-app` builds cleanly.
