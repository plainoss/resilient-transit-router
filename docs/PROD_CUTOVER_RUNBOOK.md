# Production Cutover Runbook (`rtr` v2 Monolith)

Zero-downtime cutover checklist for swapping `:8080` to pure safe-Rust v2 (`bins/rtr --role monolith`). Keep `ADMIN_BIND` loopback-only (`127.0.0.1:8081` / `127.0.0.1:8085`) with `RTR_ADMIN_TOKEN` set.

## 1. Build & Verify Artifacts

```bash
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr -p rtr-cli --locked
(cd web-app && npm ci && npm run build) && test -f web-app/dist/index.html
./target-v2/release/rtr-cli rtrm verify --input data/models/model.rtrm --pubkey-file data/models/model.pub
./target-v2/release/rtr-cli rtrm leak-check --input data/models/model.rtrm
```

Abort on any non-zero exit or if any secret signing key exists on the prod host.

## 2. Side-by-Side Bring-Up (`:8084` / `:8085`, Full Mode)

Start v2 alongside live `:8080` **without** `--allow-no-forecast`:

```bash
RTR_BIND=127.0.0.1:8084 ADMIN_BIND=127.0.0.1:8085 RTR_ADMIN_TOKEN="$RTR_ADMIN_TOKEN" \
RTR_GTFS_DIR=/opt/resilient-transit-router/data/raw \
RTR_RT_URL=https://realtime.gtfs.de/realtime-free.pb \
RTR_RT_ETAG_FILE=/opt/resilient-transit-router/data/live/rt_etag.json \
RTR_DATA_DIR=/opt/resilient-transit-router/data \
RTR_WEB_DIST=/opt/resilient-transit-router/web-app/dist \
RTR_AUDIT_JSONL=/opt/resilient-transit-router/data/live/audit-shadow.jsonl \
RTR_RTRM_BUNDLE=/opt/resilient-transit-router/data/models/model.rtrm \
RTR_RTRM_PUBKEY=/opt/resilient-transit-router/data/models/model.pub \
RTR_WAL_DIR=/opt/resilient-transit-router/data/live/wal \
RTR_ARCHIVE_DIR=/opt/resilient-transit-router/data/archive \
./target-v2/release/rtr --role monolith
```

> Note: `RTR_RT_URL` supports primary + optional `RTR_RT_FALLBACK_URL` failover. Pure-Rust `rtr` v2 supports optional mTLS client certificates (PEM) on the primary URL via `RTR_RT_CLIENT_CERT` / `RTR_RT_CLIENT_KEY` (falling back to `MOBILITHEK_CERT_PATH` / `MOBILITHEK_KEY_PATH` when `RTR_RT_URL` is set and the explicit vars are unset; both cert and key are required, and client certs are never sent to fallback URLs). Set credentials in `/opt/resilient-transit-router/.env` (chmod `0600`). For offline snapshot replay only, unset `RTR_RT_URL` and pass `RTR_RT_FILE`. Optional ingest knobs: `RTR_DB_RAIL_ONLY=false`, `RTR_SERVICE_DAYS_AHEAD=2`.

Verify before shifting traffic:
1. `/readyz` (full mode): `curl -fsS http://127.0.0.1:8084/readyz` → HTTP `200`, `degraded: false` (never `no_forecast_allowed`, `forecast_stale`, or `rt_frozen`).
2. `/metrics`: `curl -fsS -H "Authorization: Bearer $RTR_ADMIN_TOKEN" http://127.0.0.1:8085/metrics` → `rtr_ready 1`, `rtr_forecast_generation >= 1`, `rtr_rt_matched_trips > 100`.
3. SPA & API boundary: `http://127.0.0.1:8084/` → HTTP `200`; `/api` → HTTP `404` JSON (not HTML).
4. Shadow diff: `python3 scripts/rtr_shadow_verify.py --candidate-url http://127.0.0.1:8084 --fixtures-dir <recorded_fixtures_dir>` (zero fabricated quantiles, zero hub U-turns, valid `x-rtr-replay-manifest`).

## 3. Atomic Swap Behind `cloudflared` / Caddy

1. Point ingress to `:8084` and reload:
   - `cloudflared`: set `service: http://127.0.0.1:8084` in `/etc/cloudflared/config.yml` → `sudo systemctl reload cloudflared`.
   - Caddy: set `reverse_proxy 127.0.0.1:8084` in `/etc/caddy/Caddyfile` → `sudo systemctl reload caddy`.
2. Wait 15–30 s to drain in-flight requests, then stop legacy `:8080`/`:8081` (retain binaries for rollback).
3. Install & start v2 systemd units on `:8080`/`:8081`:
   ```bash
   sudo cp deploy/systemd/rtr-engine.service deploy/systemd/rtr-gtfs-update.service \
           deploy/systemd/rtr-gtfs-update.timer deploy/systemd/rtr-healthcheck.service \
           deploy/systemd/rtr-healthcheck.timer deploy/systemd/rtr-archive-sync.service \
           deploy/systemd/rtr-archive-sync.timer /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl disable --now rtr-sidecar.service 2>/dev/null || true
   sudo systemctl enable --now rtr-engine.service rtr-gtfs-update.timer rtr-healthcheck.timer rtr-archive-sync.timer
   ```
4. Confirm `http://127.0.0.1:8080/readyz` is HTTP `200`, repoint `cloudflared`/Caddy to `:8080`, reload, then `SIGTERM` the temporary `:8084` process.

## 4. 72-Hour Soak Gates

- `rtr-healthcheck.timer`: `100%` HTTP `200` on `/readyz` (zero `rt_frozen` or `forecast_stale > 900s`).
- Steady RSS safely below `MemoryMax=3G` (no monotonic growth across RT ticks or GTFS reloads).
- `rtr_audit_dropped_total == 0`, `rtr_rt_failures_total` flat, `rtr_route_overloaded_total` near zero.
- At least one `rtr-gtfs-update.service` run succeeded (`POST /admin/reload` HTTP `200`), and daily `Europe/Berlin` date rollovers trigger `/admin/reload` even when static zips return `304`.
- `rtr-archive-sync.timer` runs hourly (exiting `0` with a skip notice when `RTR_R2_BUCKET`/`R2_BUCKET` or `RTR_R2_REMOTE` are unset; uploading Bronze/Silver archives when configured).
- Sampled `x-rtr-replay-manifest` stamps pass `rtr-cli replay`; `rtr_calib_wal_offset > 0`.

## 5. Instant Rollback

```bash
sudo systemctl stop rtr-engine.service
# Repoint cloudflared/Caddy to standby legacy port or restart preserved legacy unit + sidecar:
sudo systemctl start rtr-engine-legacy.service rtr-sidecar.service
sudo systemctl reload cloudflared   # or: sudo systemctl reload caddy
# If a bad GTFS swap caused the failure, restore data/raw/*.zip.prev and POST reload.
```

## 6. Post-Cutover Cleanup (After 72 h Soak Only)

1. Verify zero legacy PIDs remain (`ss -tlnp`, `ps aux | grep -E 'resilient-transit-router|nigiri-gateway|rt_inference_daemon'`).
2. Delete obsolete untracked dirs once confirmed unreferenced: `engine/target-shadow/` and `services/nigiri-gateway/deps/`.
3. Archive rollback backups offsite (exclude `.env*`, secrets, and `commercial_gated/`).

## 7. Remaining External / Operator Items

- **Online GitHub Actions `1.95.0` CI run:** confirm `rust-v2` (`fmt`, `clippy`, `test`, edge `zstd-sys` guard), `web-app`, and `python` pass on real `rustc 1.95.0`.
- **Digest-pinned GHCR oracle images:** build & push `oracles/nigiri` and `oracles/pytorch-ort` to GHCR and pin `@sha256:...` digests in CI (never `:latest`).
- **Optional Linux `x86_64` AVX-512 `rtr-ml` benchmark:** run `s2_l3_lgb_prior` / `s2_l4_can_only` latency & RSS on target `x86_64` AVX-512 (dual-arch gate vs retired C++23 v3).
