# Production Deployment — Resilient Transit Router v2

Pure safe-Rust v2 (`bins/rtr`, `#![forbid(unsafe_code)]`) replaces the retired legacy `engine/`, Python ML sidecar, and C++23 services (`docs/LEGACY_APPROACHES.md`). Run on a single EU VM (e.g., GCP `europe-west1` `e2-standard-2`/`e2-standard-4` or equivalent `x86_64`/`aarch64` host, ≥ 4 GB RAM for `MemoryMax=3G`) behind Cloudflare Tunnel (`cloudflared`) or Caddy with zero exposed admin ports.

## 1. Build Binaries & Web Assets

```bash
# Default monolith build (includes rtr-ml, rtr-archive, rtr-ingest, rtr-routing, rtr-serve)
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr --locked

# Companion ops / signing / verification CLI
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr-cli --locked

# Slim edge worker (excludes rtr-ml, rtr-archive, arrow, parquet, zstd-sys, eu-xml, openboards)
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr --no-default-features --features edge --locked

# Frontend SPA bundle
(cd web-app && npm ci && npm run build)
```

For container deployments, [`Dockerfile.rtr`](Dockerfile.rtr) builds static musl `distroless` images for both monolith (default) and slim edge (`--build-arg RTR_FEATURES=edge --build-arg RTR_DEFAULT_FEATURES=false`).

## 2. Configuration & Security

1. Copy [`deploy/.env.example`](.env.example) to `/opt/resilient-transit-router/.env`, `chown rtr:rtr`, `chmod 0600`.
2. Generate `RTR_ADMIN_TOKEN` with `openssl rand -hex 32`. Keep `ADMIN_BIND=127.0.0.1:8081`; `rtr` **refuses to start** if `ADMIN_BIND` is non-loopback without `RTR_ADMIN_TOKEN`.
3. Forward **only** `http://127.0.0.1:8080` through `cloudflared` (see [`cloudflared-config.yml.example`](cloudflared-config.yml.example)) or Caddy.
4. Runtime directories (writable by user `rtr`):
   - `data/raw/` — `fv_free.zip`, `rv_free.zip`
   - `data/live/` — `rt_etag.json`, `audit.jsonl`, `wal/` (plus optional offline `realtime-free.pb`)
   - `data/archive/` — immutable `zstd` Bronze GTFS-RT archives
   - `data/archive_staging/` — staging dir for optional hourly `rtr-archive-sync.timer` R2 uploads
   - `data/models/` — signed `.rtrm` v2 bundle + Ed25519 `.pub` key (**never** deploy secret signing keys to prod)
   - `data/*.json` — static config JSONs hashed into every `ReplayManifest`
   - `web-app/dist/` — built SPA bundle

## 3. systemd Installation

```bash
sudo cp deploy/systemd/rtr-engine.service deploy/systemd/rtr-gtfs-update.service \
        deploy/systemd/rtr-gtfs-update.timer deploy/systemd/rtr-healthcheck.service \
        deploy/systemd/rtr-healthcheck.timer deploy/systemd/rtr-archive-sync.service \
        deploy/systemd/rtr-archive-sync.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rtr-engine.service rtr-gtfs-update.timer rtr-healthcheck.timer rtr-archive-sync.timer
```

- `rtr-sidecar.service` is **deprecated** — leave it disabled (`sudo systemctl disable --now rtr-sidecar.service`).
- `rtr-healthcheck.service` probes `http://127.0.0.1:8080/readyz` every 5 min and fails loudly on any non-200 status.
- `rtr-gtfs-update.service` conditionally fetches/validates `fv_free.zip` + `rv_free.zip` and triggers `POST http://127.0.0.1:8081/admin/reload` with `Authorization: Bearer $RTR_ADMIN_TOKEN` (rolling back swapped zips on non-2xx). It also triggers a daily reload whenever the `Europe/Berlin` date advances even if both zips returned `304`/unchanged SHA-256, and warns when calendar coverage drops below 7 days.
- `rtr-archive-sync.service` runs hourly via `rtr-archive-sync.timer` and calls `python3 -m pipeline.archiver.archiver --shadow-once --upload-r2`. When `RTR_R2_BUCKET`/`R2_BUCKET` or `RTR_R2_REMOTE` are unset, it logs a notice and exits `0` cleanly instead of failing.
- Live GTFS-RT defaults to `RTR_RT_URL=https://realtime.gtfs.de/realtime-free.pb` with `RTR_RT_ETAG_FILE=/opt/resilient-transit-router/data/live/rt_etag.json` (primary + optional `RTR_RT_FALLBACK_URL` or Mobilithek DELFI-Realtime credentials in `.env`). Comment out `RTR_RT_URL` and set `RTR_RT_FILE` only for offline snapshot replay.

## 4. `rtr-cli` Ops Commands

```bash
RTR_CLI=./target-v2/release/rtr-cli

# Verify .rtrm v2 integrity (CRC32C, SHA-256, 64B alignment) & Ed25519 signature
$RTR_CLI rtrm verify --input data/models/model.rtrm --pubkey-file data/models/model.pub

# Scan manifest & attribution strings for leaks and verify CC BY-SA 4.0 / ODbL
$RTR_CLI rtrm leak-check --input data/models/model.rtrm

# Inspect a saved /api/health snapshot for rt_frozen / forecast_stale
$RTR_CLI ops feeds-health --snapshot /tmp/health.json

# Validate a ReplayManifest against local feeds, static configs, and .rtrm bundle
$RTR_CLI replay --manifest /tmp/manifest.json --data-dir data --rtrm-bundle data/models/model.rtrm

# Dump SILVER_SCHEMA & FeatureSchema contract
$RTR_CLI ops print-schema
```

## 5. Prometheus `/metrics` Scrape

Metrics are exposed on the loopback-only `ADMIN_BIND` (`http://127.0.0.1:8081/metrics`, Prometheus text exposition `0.0.4`, bearer-protected when `RTR_ADMIN_TOKEN` is set):

```yaml
scrape_configs:
  - job_name: rtr
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:8081"]
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/secrets/rtr_admin_token
```

Key gauges/counters: `rtr_ready`, `rtr_route_requests_total`, `rtr_route_rejected_total`, `rtr_route_overloaded_total`, `rtr_active_delayed_trips`, `rtr_rt_last_entity_change_ts`, `rtr_rt_failures_total`, `rtr_forecast_generation`, `rtr_forecast_age_sec`, `rtr_calib_wal_offset`, `rtr_audit_dropped_total`, `rtr_audit_written_total`.

## 6. Hot-Reload, Scale-Out & Rollback

- **Manual static GTFS reload:** `curl -fsS -X POST -H "Authorization: Bearer $RTR_ADMIN_TOKEN" http://127.0.0.1:8081/admin/reload`
- **Model reload / shadow promote / rollback:** `POST /admin/reload-model`, `POST /admin/shadow-promote`, `POST /admin/shadow-rollback` (loopback `ADMIN_BIND` + Bearer token).
- **Scale-out split:** run one `--role control` node and stateless `--role edge` workers built with `--no-default-features --features edge`.
- **Instant rollback:** point `cloudflared`/Caddy back to the previous listener or swap back the previous binary/bundle, restart `rtr-engine.service`, and verify `curl -fsS http://127.0.0.1:8080/readyz`. For full zero-downtime cutover steps and 72h soak gates, see [`../docs/PROD_CUTOVER_RUNBOOK.md`](../docs/PROD_CUTOVER_RUNBOOK.md).
