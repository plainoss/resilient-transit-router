# Resilient Rail Germany — Delay-Aware 24h Transit Router

> **Status: Experimental — Active Research & Engineering.** This is a fast-moving research and engineering project, **not** a publicly hardened SaaS deployment. Delay models, APIs, and UI are still evolving; put appropriate edge rate limiting, TLS, and legal pages in front of it before exposing it to the public internet.

A delay-aware, resilience-optimizing public transit router for German rail (`ICE`, `IC`, `EC`, `FLX`, `RE`, `RB`, `S`). Rather than returning only scheduled times, it models arrival-delay probability distributions, compound multi-leg connection risks, fallback trains (*Plan B / Plan C*), station bottlenecks, and live GTFS-RT disruptions across an entire 24-hour departure window.

> **Disclaimer:** Independent open-source project — **not** affiliated with, endorsed by, or sponsored by Deutsche Bahn AG, DB InfraGO AG, DELFI e.V., Mobilithek, or any transit operator. Delay predictions, transfer probabilities, and passenger-rights indicators are probabilistic estimates provided without warranty.

---

## Architecture

1. **Pure Safe-Rust v2 Workspace (`crates/`, `bins/rtr`, `bins/rtr-cli`)**
   - Workspace-wide `#![forbid(unsafe_code)]`, Rust `1.95` (edition `2024`), zero C/C++ dependencies in production.
   - **7 library crates:** `rtr-core` (types, schemas, replay manifest), `rtr-timetable` (CSR timetable, sub-hub splits, walk matrix), `rtr-ingest` (GTFS/GTFS-RT decoding, single-feed DELFI & rail filtering), `rtr-ml` (in-process `.rtrm` v2 inference, Ed25519 + CRC32C verification, embedded scaler), `rtr-routing` (corridor extraction, distributional backward MEAT, correlated Monte Carlo re-scoring), `rtr-archive` (immutable `zstd` Bronze GTFS-RT archiving), `rtr-serve` (Axum public/admin HTTP, Prometheus `/metrics`, readiness gates, bounded audit bus).
   - **2 binary crates:** `bins/rtr` (`--role monolith | control | edge`, slim `--no-default-features --features edge` build excludes `rtr-ml` and `rtr-archive`) and `bins/rtr-cli` (bundle verification, leak checks, replay verification, schema dumps, offline ops).
   - **In-process ML inference:** Runs signed `.rtrm` v2 bundles directly inside `bins/rtr` — currently Stage 3 live-only `s3_l4_live_only_v1.rtrm` (`78` numeric / `26` mask / `3` categorical / `70` canonical owner tokens, `trip_next:1` directed edges, `13.5 MB`, `has_embedded_scaler=true`).

2. **Official DELFI Static + Realtime Feeds**
   - **Static timetable:** Official `DELFI-Timetable GTFS` (`--single-gtfs-feed --rail-only`) fetched conditionally via stdlib-only [`scripts/update_gtfs.py`](scripts/update_gtfs.py), or split `fv_free.zip` + `rv_free.zip` fallback.
   - **Realtime overlay:** `Mobilithek DELFI-Realtime` over optional mTLS (`--rt-url`, `--rt-client-cert`, `--rt-client-key`, `--rt-etag-file`) with conditional `ETag`/`If-Modified-Since` polling and optional fallback URL (e.g. `https://realtime.gtfs.de/realtime-free.pb`). See [`docs/REALTIME_SETUP.md`](docs/REALTIME_SETUP.md).

3. **React 19 Web UI (`web-app/`)**
   - TypeScript + Vite + TanStack Router SPA served directly from `web-app/dist/` by `rtr`.
   - Provides a 24-hour Departure Resilience timeline, Plan A + Plan B/C transfer ledger, trip delay trajectories, stateless what-if simulation (`?sim=<trip_id>:<delay_min|cancel>`), and Germany delay hotspot explorer.

4. **Training & Export Pipeline (`pipeline/`)**
   - Isolated Stage 3 live-only training, evaluation, and `.rtrm` v2 export pipeline under [`pipeline/phase2/`](pipeline/phase2/README.md) and `pipeline/rtrm_v2/`.

---

## Repository Layout

```text
.
├── Cargo.toml                  # Pure safe-Rust v2 workspace (9 crates)
├── rust-toolchain.toml         # Pinned Rust 1.95 toolchain
├── bins/
│   ├── rtr/                    # Unified server binary (--role monolith|control|edge)
│   └── rtr-cli/                # Bundle verify, leak-check, replay, and ops CLI
├── crates/
│   ├── rtr-core/               # Shared domain types, ReplayManifest, health enums
│   ├── rtr-timetable/          # CSR timetable, station clusters, transfer walks
│   ├── rtr-ingest/             # GTFS static & GTFS-RT ingest (DELFI + rail-only)
│   ├── rtr-ml/                 # Pure-Rust .rtrm v2 inference & Ed25519 verification
│   ├── rtr-routing/            # Corridor extraction, MEAT, correlated Monte Carlo
│   ├── rtr-archive/            # Immutable zstd Bronze GTFS-RT archive writer
│   └── rtr-serve/              # Public/admin HTTP servers, /metrics, audit bus
├── web-app/                    # React 19 + TypeScript + Vite SPA
├── pipeline/
│   ├── phase2/                 # Stage 3 live-only cache, training, cloud runners
│   ├── rtrm_v2/                # .rtrm v2 exporter, self-check, parity verifier
│   ├── archiver/               # Hourly Bronze/Silver archive & optional R2 sync
│   └── eu_feeds/               # Cross-border EU feed registry helpers
├── scripts/
│   ├── update_gtfs.py          # Stdlib GTFS conditional fetcher & hot-reload trigger
│   ├── check_health.py         # /readyz and /api/health v2 probe
│   ├── rtr_shadow_verify.py    # Shadow response verifier
│   └── compare_routing_od.py   # OD routing comparison helper
├── deploy/                     # Dockerfile.rtr, systemd units, .env.example, runbook
├── docs/                       # Operational, design, legacy, and research docs
├── oracles/                    # Offline differential verification images (never linked)
├── fixtures/                   # Synthetic test fixtures
└── data/                       # Committed static JSON metadata (raw feeds gitignored)
```

---

## Quick Start (Fresh Clone)

### Prerequisites
- Rust `1.95` (see [`rust-toolchain.toml`](rust-toolchain.toml))
- Python `3.11+` (stdlib-only for `scripts/update_gtfs.py` and `scripts/check_health.py`; [`uv`](https://docs.astral.sh/uv/) for `pipeline/`)
- Node.js `20+` (for `web-app/`)

### 1. Fetch Static GTFS Data
Raw GTFS feeds under `data/raw/` and trained `.rtrm` bundles under `data/models/` are gitignored. Use `scripts/update_gtfs.py` to fetch and validate feeds:

```bash
# Default split public feeds (fv_free.zip + rv_free.zip)
python3 scripts/update_gtfs.py --raw-dir data/raw

# Or official unified DELFI-Timetable GTFS (note: 5 downloads/week quota!)
python3 scripts/update_gtfs.py --raw-dir data/raw \
  --single-url "$DELFI_STATIC_GTFS_URL" \
  --single-name delfi_static.zip
```

### 2. Build the Frontend SPA (`web-app/`)
```bash
(cd web-app && npm ci && npm run build)
```

### 3. Build & Run `rtr`
```bash
cargo build --release --bin rtr --locked
cargo build --release -p rtr-cli --locked

# With a signed .rtrm v2 bundle (full mode; add --single-gtfs-feed --rail-only for DELFI static)
RTR_BIND=127.0.0.1:8080 \
ADMIN_BIND=127.0.0.1:8081 \
RTR_ADMIN_TOKEN="$(openssl rand -hex 32)" \
./target/release/rtr --role monolith \
  --gtfs-dir data/raw \
  --data-dir data \
  --web-dist web-app/dist \
  --rt-url https://realtime.gtfs.de/realtime-free.pb \
  --rt-etag-file data/live/rt_etag.json \
  --rtrm-bundle data/models/s3_l4_live_only_v1.rtrm \
  --rtrm-pubkey data/models/s3_l4_live_only_v1.pub
```

For quick local exploration without a `.rtrm` bundle, omit `--rtrm-bundle`/`--rtrm-pubkey` and pass `--allow-no-forecast` (serves with `degraded_flags: ["no_forecast_allowed"]` without inventing quantiles).

Open `http://127.0.0.1:8080` in your browser, and check health with:
```bash
python3 scripts/check_health.py --url http://127.0.0.1:8080/readyz
```

For container builds, see [`deploy/Dockerfile.rtr`](deploy/Dockerfile.rtr) (supports both default monolith and slim `--build-arg RTR_FEATURES=edge --build-arg RTR_DEFAULT_FEATURES=false`).

---

## Key Endpoints

### Public listener (`RTR_BIND`, default `127.0.0.1:8080`)
- `GET /readyz` — Readiness probe (`200` when ready, `503` with explicit `degraded_reason` otherwise).
- `GET /api/health` — Full serving health, timetable counts, live RT stats, and forecast freshness.
- `GET /api/stations?q=...&limit=...` — Normalized station autocomplete ranked by hub traffic.
- `GET /api/route?from=...&to=...&date=YYYY-MM-DD&mode=flex|regional|sparpreis&max_transfers=3&deadline=HH:MM&risk=balanced|mean|p90&walk_pace=fast|normal|relaxed3|relaxed5&sim=<trip_id>:<delay_min|cancel>` — 24-hour resilient departure profile, top recommendations, decision trees, and Plan B/C fallbacks (also accepts strict typed `POST /api/route`).
- `GET /api/trip?trip_id=...&sim=...` — Per-stop delay distribution trajectory for a single trip.
- `GET /api/bottlenecks?limit=40&min_events=2000` — Live delay-inflicting German rail hotspots.

### Admin listener (`ADMIN_BIND`, loopback-only default `127.0.0.1:8081`, Bearer `RTR_ADMIN_TOKEN`)
- `GET /metrics` — Prometheus text exposition (`0.0.4`).
- `POST /admin/reload` — Single-flight static GTFS hot-reload (`409` if already running).
- `POST /admin/reload-model`, `POST /admin/shadow-promote`, `POST /admin/shadow-rollback` — Verified `.rtrm` v2 model lifecycle controls.
- `GET /admin/status`, `GET /admin/audit-stats` — Refresh loop and audit bus counters.

---

## Documentation

- [`docs/REALTIME_SETUP.md`](docs/REALTIME_SETUP.md) — Official `DELFI-Timetable GTFS` + `Mobilithek DELFI-Realtime` mTLS setup.
- [`docs/PROD_CUTOVER_RUNBOOK.md`](docs/PROD_CUTOVER_RUNBOOK.md) — Zero-downtime cutover, WAL reset note, rollback, and 72h soak gates.
- [`deploy/README.md`](deploy/README.md) — Production VM, systemd timers, Docker, and `rtr-cli` ops guide.
- [`pipeline/phase2/README.md`](pipeline/phase2/README.md) — Stage 3 live-only training pipeline and benchmark metrics.
- [`docs/TRANSFER_WALK_DESIGN.md`](docs/TRANSFER_WALK_DESIGN.md) — Transfer walk duration architecture & design decisions.
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — Survey of evaluated German & European static, real-time, and coach-formation data sources.
- [`docs/RESILIENT_RAIL_RESEARCH_REPORT_V2.html`](docs/RESILIENT_RAIL_RESEARCH_REPORT_V2.html) — Research & benchmark report (v2).
- [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md) — Retired implementations with `git show` / `git checkout` recovery commands.
- [`oracles/README.md`](oracles/README.md) — Offline differential verification oracles (never linked into `bins/rtr`).
- [`DATA_LICENSES.md`](DATA_LICENSES.md), [`NOTICE`](NOTICE), & [`LICENSE`](LICENSE) — Code license, dataset licenses, and attributions.

---

## Data Sources & Attribution

Source code is licensed under the **[MIT License](LICENSE)**. External datasets and committed reference files under `data/` remain under their respective upstream licenses — see **[`DATA_LICENSES.md`](DATA_LICENSES.md)** and **[`NOTICE`](NOTICE)** for full details:

- **Static Timetables (`DELFI-Timetable GTFS` / `fv_free.zip`, `rv_free.zip`):** DELFI e.V. / Mobilithek / `download.gtfs.de` (**CC BY 4.0**)
- **Live GTFS-RT (`DELFI-Realtime` / `realtime-free.pb`):** DELFI e.V. / Mobilithek / `realtime.gtfs.de` (**CC BY-SA 4.0**)
- **Historical DB Delay Archive:** [`piebro/deutsche-bahn-data`](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (**CC BY 4.0**, Deutsche Bahn AG / DB Timetables origin)
- **Station Coordinates (`data/cross_border_stations.json`):** [`trainline-eu/stations`](https://github.com/trainline-eu/stations) (**ODbL v1.0**)
- **Station Geometry Metadata (`data/hub_platforms.json`):** © OpenStreetMap contributors (**ODbL v1.0**)
- **Weather (optional training archives):** Deutscher Wetterdienst (DWD) (**GeoNutzV / CC BY 4.0**)
