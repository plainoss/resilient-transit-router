# Production Deployment (GCP `europe-west1` + Cloudflare Edge & Tunnel)

## Phase 1 (Recommended): Single EU VM Behind Cloudflare Tunnel

Co-locates the Rust routing engine and the live ML sidecar on one **GCP `europe-west1` (Belgium, `amd64`)** VM — **`e2-standard-2`** (2 non-burstable vCPU / 8 GB RAM / 30 GB `pd-balanced`, ~$57/mo on-demand / ~$37/mo 1-yr CUD; step up to `e2-standard-4` for extra headroom during concurrent queries + inference bursts). **Cloudflare Tunnel (`cloudflared`)** keeps zero inbound ports open, serves static/cached traffic at the edge, and keeps RTRP hot-reloads over `127.0.0.1` in `<10 ms`.

- **Alternatives (same Docker/systemd layout):** Hetzner `CPX32`/`CPX42` (cost-optimized `CX*`/`CAX*` tiers are currently `nicht verfügbar`) or Fly.io `fra`.

## Phase 2 Scale-Out (Future Architecture)

When public read traffic warrants horizontal scaling, keep **1× GCP Writer VM** (`MIG size=1`, periodic `ring_buffer.sqlite` backup to GCS) publishing `live_snapshot.rtrp` (~10 MB) to **GCS (`europe-west1`)** or **Cloudflare R2**, and serve stateless **Cloud Run `europe-west1`** Rust read replicas pulling RTRP snapshots (not yet wired into the engine — Phase 1 runs both on the single VM).

## What to Copy (Exclude Secrets, macOS Binaries & Training Artifacts)

Upload only runtime files (never copy `.env`, `eval_audit.sqlite`, `*/preds`, `snapshots_*`, or **`data/processed/tl2cgen_cache_v5/`**):

> **Important (Linux / `amd64`):** Do **not** copy `data/processed/tl2cgen_cache_v5/` — it contains macOS ARM64 `.dylib` files and machine-local absolute paths in `tl2cgen_manifest.json`. Omit it on Linux and keep **`DISABLE_TL2CGEN=1`** (uses native LightGBM C++ fallback). If you want compiled predictors on Linux later, rebuild `.so` libraries directly on the VM via `pipeline/compile_tl2cgen.py`.

- Code: `Cargo.toml`, `Cargo.lock`, `crates/`, `bins/`, `web-app/dist/` (built with `npm run build`), `pipeline/` (runtime files + `.venv`), `scripts/update_gtfs.py`, `scripts/check_health.py` (legacy `engine/` retired; see [`../docs/LEGACY_APPROACHES.md`](../docs/LEGACY_APPROACHES.md))
- Static engine data (~21 MB): `data/*.json` (required — 4 `gtfs.rs` loaders silently fall back to empty defaults if missing), `data/processed/delay_model.json`, `data/raw/{fv_free.zip,rv_free.zip}` (do **not** copy `data/raw/realtime-free.pb`; both services share `data/live/realtime-free.pb` via `RT_CACHE_DIR` and `--gtfs-rt`)
- Minimal `models_v5` runtime bundle (~244 MiB excl. `preds/` and live SQLite):
  - `data/processed/models_v5/` (excluding `*/preds`)
  - `data/processed/gnn_cache_v5/scaler_stats.pt`
  - `data/processed/features_v5/feature_manifest_v5.json`
  - `data/processed/benchmarks/poc_eb_causal_v5.json`
  - `data/processed/benchmarks/causal_owner_line.parquet`
  - `data/processed/benchmarks_v5/seq_gnn_results.json`
  - `data/processed/corridor_topology.parquet`
  - `data/processed/db_stations_2026_11.parquet`

## Security & Concurrency Setup

1. Create `/opt/resilient-transit-router/.env` from [`deploy/.env.example`](.env.example), `chmod 0600`, `chown rtr:rtr`.
2. Set `ADMIN_BIND=127.0.0.1:8081` and a strong `ADMIN_TOKEN=$(openssl rand -hex 32)`.
   - Public `PORT=8080` does **not** mount `/api/rt/reload_snapshot`, `/api/admin/reload_feeds`, or `/api/rt/load_frame` when `ADMIN_BIND` is set.
   - `cloudflared` forwards **only** `http://127.0.0.1:8080` (see [`cloudflared-config.yml.example`](cloudflared-config.yml.example)).
   - Even if `ADMIN_TOKEN` is omitted, admin endpoints reject non-loopback IPs and any request bearing proxy headers (`CF-Connecting-IP`, `CF-Ray`, `X-Forwarded-*`, `Forwarded`, `X-Real-IP`, `True-Client-IP`).
3. Set `ALLOWED_ORIGINS` explicitly if calling cross-origin.
4. Keep `DISABLE_TL2CGEN=1` on Linux, and tune `RAYON_NUM_THREADS`, `MAX_CONCURRENT_ROUTES` (default `4`, returns `503` + `Retry-After: 1` when saturated), and sidecar `--threads` to match your VM vCPU count (`2` for `e2-standard-2`, `4` for `e2-standard-4`).

## systemd Installation

```bash
sudo cp deploy/systemd/rtr-*.service deploy/systemd/rtr-*.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rtr-engine.service rtr-sidecar.service rtr-gtfs-update.timer rtr-healthcheck.timer
```

Note: `rtr-sidecar.service` passes `--no-shadow-ab --no-openboards-archive` so production keeps `ring_buffer.sqlite` compact and avoids writing `ob40_*.json.zlib` audit snapshots.

## Automatic Data Updates

- **Live GTFS-RT (`realtime-free.pb`)**: Engine polls every 120s; sidecar reads the shared `data/live/realtime-free.pb` every cycle.
- **Live ML RTRP (`live_snapshot.rtrp`)**: Sidecar writes atomically every 180s and calls `POST http://127.0.0.1:8081/api/rt/reload_snapshot` with `Authorization: Bearer $ADMIN_TOKEN`.
- **Static GTFS (`fv_free.zip`, `rv_free.zip`)**: `rtr-gtfs-update.timer` runs `scripts/update_gtfs.py` every 6h + daily 03:30 Europe/Berlin with conditional GET (`ETag`/`Last-Modified`), `zf.testzip()` CRC/calendar/trip validation, `.prev` rollback, atomic rename, and `POST http://127.0.0.1:8081/api/admin/reload_feeds`. Both Rust (`ArcSwap<StaticFeeds>` + `feeds_generation`) and Python (`GtfsDayCache` inode/size/mtime_ns fingerprint) stay in lockstep automatically.

## Docker Notes

[`Dockerfile.rtr`](Dockerfile.rtr) builds the safe-Rust v2 binary (`bins/rtr`) as either the default `monolith` image or the slim `--build-arg RTR_FEATURES=edge --build-arg RTR_DEFAULT_FEATURES=false` worker. The legacy `deploy/Dockerfile.engine` has been retired — see [`../docs/LEGACY_APPROACHES.md`](../docs/LEGACY_APPROACHES.md) for recovery instructions. (Existing `deploy/systemd/` units remain in place during cutover.)

## One-Time Cleanup for Existing 1.1 GB `ring_buffer.sqlite`

When upgrading an existing DB that accumulated `shadow_openboards_ab` rows (stop the sidecar first):

```bash
sqlite3 data/live/ring_buffer.sqlite \
  "DELETE FROM shadow_openboards_ab;
   DELETE FROM seen_events WHERE hour_epoch < (strftime('%s','now')/3600 - 48);
   DELETE FROM seen_calib_events WHERE hour_epoch < (strftime('%s','now')/3600 - 48);
   DELETE FROM seen_eva_tn_events WHERE day_epoch < (strftime('%s','now')/86400 - 3);
   DELETE FROM pending_calib_preds WHERE created_ts < (strftime('%s','now') - 172800);
   DELETE FROM ris_rev_history WHERE last_ris_ts < (strftime('%s','now') - 172800);
   VACUUM;"
```
