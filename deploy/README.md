# Production Deployment — Resilient Transit Router v2

Pure safe-Rust v2 (`bins/rtr`, `#![forbid(unsafe_code)]`) runs as a single self-contained binary with zero C/C++ or Python ML sidecars (see [`../docs/LEGACY_APPROACHES.md`](../docs/LEGACY_APPROACHES.md)). Deploy on an EU VM (e.g. `x86_64` or `aarch64`, ≥ 8 GB RAM for `MemoryMax=6G` / `MemoryHigh=5G`) behind Cloudflare Tunnel (`cloudflared`) or Caddy with loopback-only admin ports.

## 1. Build Binaries & Web Assets

```bash
# Default monolith build (includes rtr-ml, rtr-archive, rtr-ingest, rtr-routing, rtr-serve)
CARGO_TARGET_DIR=target-v2 cargo build --release --bin rtr --locked

# Companion ops / signing / verification CLI
CARGO_TARGET_DIR=target-v2 cargo build --release -p rtr-cli --locked

# Slim edge worker (excludes rtr-ml, rtr-archive, arrow, parquet, zstd-sys)
CARGO_TARGET_DIR=target-v2 cargo build --release --bin rtr --no-default-features --features edge --locked

# Frontend SPA bundle
(cd web-app && npm ci && npm run build)
```

[`Dockerfile.rtr`](Dockerfile.rtr) builds static musl `distroless` images for both monolith (default) and slim edge (`--build-arg RTR_FEATURES=edge --build-arg RTR_DEFAULT_FEATURES=false`), binding `RTR_BIND=0.0.0.0:8080` and running `CMD ["--role", "monolith"]`. For container deployments on a single host, use [`docker-compose.yml`](docker-compose.yml) (`network_mode: host`, `restart: unless-stopped`, `RTR_BIND=127.0.0.1:8080`, `ADMIN_BIND=127.0.0.1:8081`, bind-mounted `../data` and `/etc/rtr/rclone.conf:ro`).

## 2. Configuration & Security

1. Copy [`.env.example`](.env.example) to `/opt/resilient-transit-router/.env`, `chown rtr:rtr`, `chmod 0600`.
2. Generate `RTR_ADMIN_TOKEN` with `openssl rand -hex 32`. Keep `ADMIN_BIND=127.0.0.1:8081`; `rtr` refuses to start if `ADMIN_BIND` is non-loopback without `RTR_ADMIN_TOKEN`.
3. Forward **only** `http://127.0.0.1:8080` through `cloudflared` (see [`cloudflared-config.yml.example`](cloudflared-config.yml.example)) or Caddy.
4. Never commit `.env`, `secrets/`, PEM keys, private URLs, or bucket names.
5. Create required runtime directories before starting systemd units (prevents `226/NAMESPACE` errors from `ReadWritePaths=`):
   ```bash
   sudo install -d -o rtr -g rtr -m 0750 \
     /opt/resilient-transit-router/data/raw \
     /opt/resilient-transit-router/data/raw_delfi \
     /opt/resilient-transit-router/data/live \
     /opt/resilient-transit-router/data/archive
   ```
   - `data/raw/` — `delfi_static.zip` (when `RTR_SINGLE_GTFS_FEED=true`) or `fv_free.zip` + `rv_free.zip`
   - `data/raw_delfi/` — secondary DELFI static zip for hybrid horizon mode (`RTR_FUTURE_GTFS_PATH`)
   - `data/live/` — `rt_etag.json`, `audit.jsonl`, `wal_s3_v1/` (fresh directory per model generation), optional offline `.pb`
   - `data/archive/` — immutable `zstd` Bronze GTFS-RT/SIRI archives (`RTR_ARCHIVE_MAX_MB` applies **per `(license, feed_id)` bucket**, not globally)
   - `data/models/` — signed `.rtrm` v2 bundles (`s3_l4_live_only_v1.rtrm`) + Ed25519 `.pub` keys (**never** deploy secret signing keys to prod)
   - `data/*.json` — static config JSONs hashed into every `ReplayManifest`
   - `web-app/dist/` — built React 19 SPA bundle
6. For optional R2 archive sync under `ProtectHome=true`, place `rclone.conf` outside `/home` at `/etc/rtr/rclone.conf` and set `RCLONE_CONFIG=/etc/rtr/rclone.conf` in `.env`:
   ```bash
   sudo install -d -o root -g rtr -m 0750 /etc/rtr
   sudo install -o rtr -g rtr -m 0600 /path/to/rclone.conf /etc/rtr/rclone.conf
   ```

### Key Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `RTR_SINGLE_GTFS_FEED` | `true` to ingest a unified single GTFS zip (e.g. `delfi_static.zip`) when `fv_free.zip` / `rv_free.zip` are absent. |
| `RTR_RAIL_ONLY` | `true` to filter static GTFS ingestion to rail route types (`2` and `100..=117`). |
| `DELFI_STATIC_GTFS_URL` | Official unified DELFI static GTFS URL for `scripts/update_gtfs.py` (**`5 downloads/week` quota**). |
| `RTR_RT_URL` / `RTR_RT_ETAG_FILE` | Primary GTFS-RT protobuf URL (e.g. Mobilithek DELFI-Realtime) and persistent conditional-GET state file. When using offline `RTR_RT_FILE`, both `RTR_RT_URL` and `RTR_RT_ETAG_FILE` must be unset (under systemd, clear their `Environment=` defaults in a drop-in). |
| `RTR_RT_SIRI_URL` / `RTR_RT_SIRI_ETAG_FILE` | Optional `has-a.name` SIRI-ET feed URL and ETag state file (`RTR_RT_SIRI_ETAG_FILE` requires `RTR_RT_SIRI_URL`). |
| `RTR_RT_CLIENT_CERT` / `RTR_RT_CLIENT_KEY` | Optional mTLS client cert + key (PEM) sent **only** to `RTR_RT_URL`, never to `RTR_RT_FALLBACK_URL`. |
| `RTR_RTRM_BUNDLE` / `RTR_RTRM_PUBKEY` | Champion signed `.rtrm` v2 bundle and Ed25519 public key. |
| `RTR_RTRM_CHALLENGER_BUNDLE` / `RTR_RTRM_CHALLENGER_PUBKEY` | Optional shadow challenger bundle + public key (hot-swappable via `/admin/shadow-*`). |
| `RTR_WAL_DIR` | Hourly-rotated CRC32C calibration WAL directory (default `data/live/wal_s3_v1`; **start a fresh empty dir when switching champion `s2_l4` → `s3_l4`**). |
| `RTR_ARCHIVE_MAX_MB` | Bronze disk budget in MiB **per `(license, feed_id)` bucket** (default `2048` MiB per bucket, not a global cap). |
| `RTR_R2_REMOTE` / `RTR_R2_BUCKET` / `RCLONE_CONFIG` | Optional object-storage target for `rtr-archive-sync.service` (exits `0` cleanly when unset; use `RCLONE_CONFIG=/etc/rtr/rclone.conf` with mode `0600` owned by `rtr:rtr` for `ProtectHome=true`). |

## 3. systemd Installation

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

- `rtr-healthcheck.timer` / `rtr-healthcheck.service` — runs `scripts/check_health.py` every 5 min against `/readyz` (derived from `RTR_BIND`). Automatically passes `--check-ack-file` (defaulting to `${RTR_ARCHIVE_DIR}/bronze/.upload_ack.json`) when R2 sync or `RTR_HEALTHCHECK_ACK_FILE` is configured, plus `--fail-degraded-flags` when `RTR_HEALTHCHECK_FAIL_DEGRADED_FLAGS` is set.
- `rtr-gtfs-update.timer` / `rtr-gtfs-update.service` — runs `scripts/update_gtfs.py` (`TimeoutStartSec=600`) respecting `RTR_GTFS_DIR`, `ADMIN_BIND`, `DELFI_STATIC_GTFS_URL` (`--min-interval-hours 48` for DELFI's `5 downloads/week` quota), `RTR_SINGLE_GTFS_FEED` (`--single-url` vs `--delfi-url` into `data/raw_delfi/`), `RTR_RT_CLIENT_CERT`/`RTR_RT_CLIENT_KEY`, and `RTR_STATIC_ARCHIVE_R2=true` (`--archive-r2`). Rolls back swapped zips if `POST /admin/reload` fails, triggers daily reloads when the `Europe/Berlin` date advances even on HTTP `304`, and warns if calendar coverage drops below 7 days.
- `rtr-archive-sync.service` — continuous `Type=simple` daemon (`Restart=on-failure`, `RestartSec=30`, `TimeoutStopSec=60`) running `scripts/sync_bronze_r2.py --loop --interval-sec 300 --strict-static` against `RTR_ARCHIVE_DIR` and `RTR_GTFS_DIR`. Exits `0` cleanly when `RTR_R2_REMOTE` or `RTR_R2_BUCKET`/`R2_BUCKET` are unset; fails loudly (exit `1`) if R2 is configured and `RCLONE_CONFIG` is unreadable. (`rtr-archive-sync.timer` is deprecated/superseded — do not enable it.)

## 4. `rtr-cli` Ops Commands

```bash
RTR_CLI=./target-v2/release/rtr-cli

# Verify .rtrm v2 integrity (CRC32C, SHA-256, 64B alignment) & Ed25519 signature
$RTR_CLI rtrm verify --input data/models/s3_l4_live_only_v1.rtrm --pubkey-file data/models/s3_l4_live_only_v1.pub

# Scan manifest & attribution strings for leaks and verify CC BY-SA 4.0 / ODbL
$RTR_CLI rtrm leak-check --input data/models/s3_l4_live_only_v1.rtrm

# Inspect a saved /api/health snapshot for rt_frozen / forecast_stale
$RTR_CLI ops feeds-health --snapshot /tmp/health.json

# Validate a ReplayManifest against local feeds, static configs, and .rtrm bundle
$RTR_CLI replay --manifest /tmp/manifest.json --data-dir data --rtrm-bundle data/models/s3_l4_live_only_v1.rtrm

# Dump SILVER_SCHEMA & FeatureSchema contract
$RTR_CLI ops print-schema
```

## 5. Prometheus `/metrics` Scrape

Metrics are served on loopback-only `ADMIN_BIND` (`http://127.0.0.1:8081/metrics`, Prometheus text `0.0.4`, bearer-protected when `RTR_ADMIN_TOKEN` is set):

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

Key metrics: `rtr_ready`, `rtr_route_requests_total`, `rtr_route_rejected_total`, `rtr_route_overloaded_total`, `rtr_active_delayed_trips`, `rtr_rt_last_entity_change_ts`, `rtr_rt_failures_total`, `rtr_forecast_generation`, `rtr_forecast_age_sec`, `rtr_calib_wal_offset`, `rtr_audit_dropped_total`, `rtr_audit_written_total`.

## 6. Hot-Reload, Scale-Out & Rollback

- **Manual static GTFS reload:** `curl -fsS -X POST -H "Authorization: Bearer $RTR_ADMIN_TOKEN" http://127.0.0.1:8081/admin/reload`
- **Model reload / shadow promote / rollback:** `POST /admin/reload-model`, `POST /admin/shadow-promote`, `POST /admin/shadow-rollback`.
- **Health probe CLI:** `python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz`
- **Scale-out split:** run one `--role control` node and stateless `--role edge` workers built with `--no-default-features --features edge`.
- **Rollback:** swap back the previous binary/bundle (and matching WAL dir), restart `rtr-engine.service`, and verify `/readyz`. Full zero-downtime cutover steps and 72h soak gates are in [`../docs/PROD_CUTOVER_RUNBOOK.md`](../docs/PROD_CUTOVER_RUNBOOK.md).
