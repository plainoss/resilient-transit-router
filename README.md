# Resilient Rail Germany — Delay-Aware 24h Transit Router

> **Status: Highly Experimental — Work in Progress.** This is an active research prototype, **not** a production-ready or publicly hardened service. Delay models, binary formats, APIs, and UI are actively changing without backwards-compatibility guarantees, and the server is **not** ready to be exposed directly to the public internet as-is (see [Project Status & Work in Progress](#project-status--work-in-progress)).

A delay-aware, resilience-optimizing public transit router for German rail (`ICE`, `IC`, `EC`, `FLX`, `RE`, `RB`, `S`). Unlike deterministic journey planners that only show scheduled times, this system models full arrival-delay probability distributions, compound multi-leg connection risks, fallback trains (*Plan B / Plan C*), bottleneck stations, time-of-day cascade effects, and live GTFS-RT disruptions across an entire 24-hour departure window.

> **Disclaimer:** Independent open-source project — **not** affiliated with, endorsed by, or sponsored by Deutsche Bahn AG, DB InfraGO AG, DELFI e.V., Trainline, or any transit operator. Delay predictions, transfer probabilities, and passenger-rights indicators are probabilistic estimates provided without warranty.

---

## Architecture

1. **Historical Modeling & Live ML Sidecar (`pipeline/`, Python 3.11+ / `uv` / DuckDB / PyTorch / GBDTs)**
   - Bootstraps static GTFS (`fv_free.zip`, `rv_free.zip`), station coordinates (`trainline-eu/stations`), and historical delay data (`piebro/deutsche-bahn-data`) to build `data/processed/delay_model.json` (Hierarchical Empirical-Bayes baseline PMFs, cancellation rates, station bottlenecks, hub correlations, and recovery kernel).
   - Optional v5/v6 live inference sidecar (`pipeline/rt_inference_daemon.py`) emits atomic binary [`RTRP` v1](docs/RTRP_SPEC.md) prediction snapshots (`live_snapshot.rtrp`) consumed by the Rust engine. See [`docs/RESEARCH_REPORT.html`](docs/RESEARCH_REPORT.html) for model benchmarks.
   - Optional connectors (`DB_OPENBOARDS_API_KEY`, `STRECKEN_INFO_ENABLED=1`, `MOBILITHEK_DELFI_RT_KEY`) are **disabled / opt-in by default** and require their respective credentials or explicit configuration.

2. **Rust Routing & Simulation Core (`engine/`, Rust + Axum + Tokio + Prost)**
   - **GTFS Loader (`gtfs.rs`, `data/transfer_times.json`):** Unifies `fv_free` + `rv_free` with selective structural sub-hub splits (`(tief)`, München `Gl.5-10`/`Gl.27-36`, Berlin `oben`/`tief`, Köln Messe/Deutz `Gl.11-12`, Frankfurt Flughafen `Fernbf ↔ Regionalbf`) and hub-specific walk durations. See [`docs/TRANSFER_WALK_DESIGN.md`](docs/TRANSFER_WALK_DESIGN.md).
   - **3-Stage Whole-Day Resilient Query Pipeline:**
     - **Stage 1 — Corridor Subgraph Extraction (`meat.rs`):** Multi-source static minimum-travel-time bidirectional Dijkstra over precomputed adjacency + footpaths.
     - **Stage 2 — Round-Based Distributional Backward MEAT (`meat.rs`):** Chronological backward scan with end-of-round `alight_profiles`, `trip_best` same-train continuation, boarding cancellation mixing, and Plan B/C fallback extraction.
     - **Stage 3 — Vectorized Correlated Monte Carlo Re-Scorer (`montecarlo.rs`):** 1,000-trial correlated copula simulation modeling network stress, per-hub delay correlation, platform-coordinate walk refinement, right-skewed walk distributions, dispatcher holding, and *Fahrgastrechte* thresholds (*Zugbindung* lift at >=20m, 25% refund at >=60m).
   - **Live GTFS-RT Overlay (`realtime.rs`, `main.rs`):** Zero-`protoc` `prost` protobuf decoder polling `https://realtime.gtfs.de/realtime-free.pb` every 120s, plus **stateless per-request disruption simulation** via `?sim=<trip_id>:<delay_min|cancel>`.
   - **Admin Endpoint Isolation (`main.rs`):** Reload endpoints (`/api/rt/reload_snapshot`, `/api/admin/reload_feeds`, `/api/rt/load_frame`) bind to a separate `ADMIN_BIND` listener (e.g. `127.0.0.1:8081`) with Bearer `ADMIN_TOKEN` auth and fail-closed loopback/proxy-header checks.

3. **Interactive Web UI (`web-app/`, React 19 + TypeScript + Vite + TanStack Router)**
   - Serves from `web-app/dist/` (with `web/` retained only as a legacy fallback when `web-app/dist/index.html` is absent; its old `/api/rt/inject` disruption controls are superseded by stateless `?sim=` in `web-app/`).
   - Includes a 24-hour Departure Resilience timeline, Plan A + Plan B/C transfer ledger, trip trajectory inspection, stateless what-if delay simulation (`?sim=`), and Germany delay hotspots explorer.

---

## Project Status & Work in Progress

This repository is **highly experimental** and under active iteration. Expect rough edges, breaking changes, and incomplete features:

### Working locally today
- Rust 3-stage whole-day routing & Monte Carlo engine (`engine/`) with static GTFS (`fv_free.zip`, `rv_free.zip`) and `delay_model.json` baseline.
- Live GTFS-RT overlay polling (`realtime.gtfs.de`) and stateless per-request simulation (`?sim=<trip_id>:<delay_min|cancel>`).
- React 19 / Vite frontend (`web-app/`).
- Optional Python live ML sidecar (`pipeline/rt_inference_daemon.py`) emitting atomic `RTRP` v1 snapshots.

### Active WIP & known limitations
- **ML generations & live evaluation:** Model generations v5/v6, online calibration, transfer-catch residual modeling, and live audit/replay harnesses are actively evolving research code.
- **No self-contained CI fixtures yet:** GitHub Actions CI checks compilation, lockfiles, syntax, and frontend builds only; full Rust/Python integration tests require gitignored `data/raw/*.zip` and `data/processed/*` artifacts.
- **Legacy `web/` fallback:** Retained only when `web-app/dist/index.html` is absent; its old `/api/rt/inject` controls no longer work.
- **Transfer walk matrix:** Curated walk times cover major hubs with parametric fallbacks elsewhere; `RIS::Stations` / DHID-IFOPT integration is future work (see [`docs/TRANSFER_WALK_DESIGN.md`](docs/TRANSFER_WALK_DESIGN.md)).
- **Horizontal scale-out:** Phase 2 Cloud Run / GCS / R2 snapshot-replica architecture in [`deploy/README.md`](deploy/README.md) is planned design only and not yet implemented.
- **Fresh-clone Docker builds:** [`deploy/Dockerfile.rtr`](deploy/Dockerfile.rtr) builds the v2 workspace (`bins/rtr`) without requiring pre-bootstrapped GTFS zips; legacy `deploy/Dockerfile.engine` has been retired (see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md)).

### Not yet done before public internet hosting
- **Security & DoS hardening:** Cap/index `?sim=` overrides (currently linear scan on async worker before semaphore), cache or gate `GET /api/rt/overlay_snapshot`, move/gate `POST /api/rt/refresh` with a download size cap, remove `CorsLayer::permissive()` fallback, and add security headers, request timeouts, graceful shutdown, and edge rate limiting.
- **Legal / GDPR (DE & EU hosting):** Self-host Google Fonts in `web-app/index.html`, add `Impressum` (§ 5 DDG) / `Datenschutzerklärung` (GDPR) / in-app open-data attribution footer (CC BY-SA 4.0, CC BY 4.0, ODbL v1.0, DWD), rename `"DB live"` UI labels to `"GTFS-RT"` / `"Live feed"`, and verify DB OpenBoards (*Web Bahnhofstafel*) terms before enabling `DB_OPENBOARDS_API_KEY` publicly.
- **Ops hygiene:** Default `HOST` to `127.0.0.1` in `engine/src/main.rs`, tighten systemd resource limits / alerting, add Docker `HEALTHCHECK`, and configure SQLite backups.

---

## Documentation

- [`docs/RTRP_SPEC.md`](docs/RTRP_SPEC.md) — Canonical `RTRP` v1 binary snapshot specification.
- [`docs/TRANSFER_WALK_DESIGN.md`](docs/TRANSFER_WALK_DESIGN.md) — Transfer walk duration architecture & design decisions.
- [`docs/RESEARCH_REPORT.html`](docs/RESEARCH_REPORT.html) — Model generation v5/v6 research & benchmark report.
- [`deploy/README.md`](deploy/README.md) — Production VM, systemd, Cloudflare Tunnel, and Docker deployment guide.
- [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md) — Retired legacy `v5`, C++23, ORT, and monolithic `engine/` approaches with `git show` recovery commands.
- [`DATA_LICENSES.md`](DATA_LICENSES.md) & [`NOTICE`](NOTICE) — Third-party dataset licenses, provenance, and attributions.

---

## Quick Start (Fresh Clone)

### Prerequisites
- Rust stable toolchain (see `engine/Cargo.toml`)
- Python 3.11+ with [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ (for building `web-app/`)

### 1. Fetch Data & Build Baseline Delay Model
Raw GTFS feeds (`data/raw/fv_free.zip`, `data/raw/rv_free.zip`) and derived model artifacts (`data/processed/delay_model.json`) are **gitignored** and must be bootstrapped before running the engine or building the Docker image:

```bash
cd pipeline
uv sync
uv run python fetch_data.py
uv run python train_delay_model.py
```

### 2. Build Frontend (`web-app/`)
```bash
cd web-app
npm ci
npm run build
cd ..
```

### 3. Build, Test, and Run the Rust Router
```bash
cd engine
cargo test --locked
cargo build --release --locked
cd ..
HOST=127.0.0.1 PORT=8080 ./engine/target/release/resilient-transit-router
```
Open `http://127.0.0.1:8080` in your browser.

### 4. End-to-End Verification
```bash
python3 scripts/verify_e2e.py
```

### Docker Build Note
[`deploy/Dockerfile.rtr`](deploy/Dockerfile.rtr) builds the safe-Rust v2 workspace (`bins/rtr` monolith or slim `--features edge` image). The legacy `deploy/Dockerfile.engine` and monolithic `engine/` crate have been retired — see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md). See [`deploy/README.md`](deploy/README.md) for deployment details.

> **Security Note (Model Artifacts):** The optional Python ML sidecar loads pickled/PyTorch checkpoint artifacts (`pickle.load` / `torch.load(..., weights_only=False)`). Only load checkpoints you trained yourself or verified via cryptographic checksums from a trusted source.

---

## Key API Endpoints

- `GET /api/health` — Timetable counts, model evaluation summary, and live GTFS-RT match stats.
- `GET /api/stations?q=...` — Normalized station autocomplete ranked by hub traffic.
- `GET /api/route?from=...&to=...&date=YYYY-MM-DD&mode=flex|regional|sparpreis&max_transfers=3&deadline=HH:MM&risk=balanced|mean|p90&walk_pace=fast|normal|relaxed3|relaxed5&hub_walks=...&sim=<trip_id>:<delay_min|cancel>` — Full 24h resilient departure profile, top recommendations, decision trees, and Plan B/C fallbacks.
- `GET /api/trip?trip_id=...&sim=...` — Per-stop delay distribution trajectory for a single trip.
- `GET /api/bottlenecks?limit=40&min_events=2000` — Empirical delay-inflicting German rail hotspots.
- `POST /api/rt/refresh` — Trigger live GTFS-RT protobuf refresh from `realtime.gtfs.de` (15s cooldown).

---

## Data Sources & Attribution

Source code is licensed under the **[MIT License](LICENSE)**. External datasets and committed reference files under `data/` remain under their respective upstream licenses — see **[`DATA_LICENSES.md`](DATA_LICENSES.md)** and **[`NOTICE`](NOTICE)** for full details:

- **Static Rail Timetables (`fv_free.zip`, `rv_free.zip`):** `download.gtfs.de` / DELFI e.V. (**CC BY 4.0**)
- **Live GTFS-RT (`realtime-free.pb`):** `realtime.gtfs.de` / DELFI e.V. (**CC BY-SA 4.0**)
- **Historical DB Delay Archive:** [`piebro/deutsche-bahn-data`](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (**CC BY 4.0**, Deutsche Bahn AG / DB Timetables origin)
- **Station Coordinates (`stations.csv` → `data/cross_border_stations.json`):** [`trainline-eu/stations`](https://github.com/trainline-eu/stations) (**ODbL v1.0**)
- **Historical Multi-Year Training Archives (optional):** Bahn-Vorhersage / Mobilithek (**ODbL v1.0**)
- **Weather (optional):** Deutscher Wetterdienst (DWD) / Bright Sky (**GeoNutzV / CC BY 4.0**)
- **Station Geometry Metadata (`data/hub_platforms.json`):** © OpenStreetMap contributors (**ODbL v1.0**)
