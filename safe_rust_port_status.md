# Safe-Rust Port v2 — Living Status Checkpoint

> **Baseline:** `main == origin/main == 4b633aa`
> **Current Stage:** Stage 1 (`feat/stage1-foundation`) — **COMPLETE, ready for `@reviewer`**
> **Shared Build Cache:** `CARGO_TARGET_DIR=target-v2` (repo-root, gitignored; Stage 2+ should reuse it to save disk)
> **Live Services:** Untouched (`engine/` preserved intact; no live PIDs, models, or data dirs modified)

---

## 1. Stage 1 Deliverables Summary

| Area | Path(s) | Status |
| :--- | :--- | :--- |
| Root virtual workspace (`edition = "2024"`, 9 members) | `Cargo.toml`, `Cargo.lock` | Done |
| 8 non-core crate scaffolds (`#![forbid(unsafe_code)]`) | `crates/rtr-{timetable,ingest,ml,routing,archive,serve}`, `bins/{rtr,rtr-cli}` | Done |
| `rtr-core` full implementation + 26 unit tests | `crates/rtr-core/src/{lib,error,ids,time,journey,license,causal,dto,schema}.rs` | Done |
| Toolchain pin & offline-safe config | `rust-toolchain.toml` | Done |
| Transitive dependency ban policy | `deny.toml` | Done |
| Additive static musl distroless container | `deploy/Dockerfile.rtr` (`deploy/Dockerfile.engine` untouched) | Done |
| Upgraded CI workflow (`fmt + clippy + test + edge`) | `.github/workflows/ci.yml` | Done |
| Digest-pinned offline oracle Dockerfile skeletons | `oracles/nigiri/Dockerfile`, `oracles/pytorch-ort/Dockerfile`, `oracles/README.md` | Done |
| Committed synthetic CI fixtures | `fixtures/synthetic/{fv_free,rv_free}/*`, `{cross_feed_cliques,levels,dst_transitions}.csv`, `README.md` | Done |
| Gitignore update | `.gitignore` (`target-v2/`) | Done |

---

## 2. Toolchain & Offline Cargo Registry Inventory

- **Local toolchains installed:**
  - `1.95-aarch64-apple-darwin` → `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)` — components: `cargo`, `rustc`, `rust-std` (`rustfmt` and `clippy` **not installed** locally on `1.95`).
  - `1.90.0-aarch64-apple-darwin` — components: `cargo`, `rustc`, `rust-std`, `rust-std-wasm32-unknown-unknown`.
  - `stable-aarch64-apple-darwin` (`rustc 1.90.0 (1159e78c4 2025-09-14)`) — includes `clippy` and `rustfmt`.
- **Network / TLS constraint:** `rustup` sync fails locally with `invalid peer certificate: UnknownIssuer`. All Stage 1 builds and tests ran strictly with `CARGO_NET_OFFLINE=true`.
- **Local cargo cache (`1,137` `.crate` archives):**
  - **Cached (used or ready for Stages 2–5):** `serde` (`1.0.230`), `serde_json` (`1.0.157`), `sha2` (`0.10.9`, `0.11.1`), `hex` (`0.4.3`), `thiserror` (`2.0.21`), `ed25519-dalek` (`2.2.0`), `ring` (`0.17.14`), `bytemuck` (`1.25.2`), `arc-swap` (`1.9.5`), `axum` (`0.7.9`), `tokio` (`1.54.x`), `tower-http` (`0.6.11`), `tracing` (`0.1.45`), `tracing-subscriber` (`0.3.23`), `chrono` (`0.4.46`), `chrono-tz` (`0.10.4`), `csv` (`1.4.0`), `zip` (`2.6.1`), `flate2` (`1.1.11`), `prost` (`0.13.5`), `quick-xml` (`0.42.0`), `roxmltree` (`0.20.0`), `rayon` (`1.12.0`), `rand` (`0.8.x`–`0.10.x`), `memmap2` (`0.9.11`), `clap` (`4.6.7`), `reqwest` (`0.12.28`, `0.13.5`), `rustls` (`0.23.x`), `zstd` (`0.13.6`), `zstd-sys` (`2.2.0+zstd.1.6.0`), `crc32fast` (`1.5.x`), `anyhow` (`1.0.105`).
  - **Not cached (deferred to online / Stage 2+):** `faer`, `pulp`, `arrow`, `parquet`, `crc32c` (replaced in `rtr-core` with zero-dep Castagnoli CRC32C), `cargo-deny`, `proptest`, `criterion`.

---

## 3. Verification Results (Stage 1)

| Command | Result |
| :--- | :--- |
| `rustc --version && cargo --version` | `rustc 1.95.0 (59807616e 2026-04-14)` / `cargo 1.95.0 (f2d3ce0bd 2026-03-21)` |
| `cargo +stable fmt --all --check` | **PASS** (local `stable` 1.90.0 proxy used since `1.95` lacks `rustfmt` offline) |
| `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` | **PASS** (`0` warnings/errors; local `stable` 1.90.0 proxy used since `1.95` lacks `clippy` offline) |
| `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo test --workspace --locked` | **PASS** — `0` warnings, `0` errors; `28 passed, 0 failed` unit tests + `1` `compile_fail` doctest in `rtr-core` |
| `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo check -p rtr --no-default-features --features edge --locked` | **PASS** — `rtr-archive` and `rtr-ml` completely excluded from edge graph |
| `cargo tree -p rtr --no-default-features --features edge -i zstd-sys` | **PASS** — zero `zstd-sys` in edge dependency graph (also asserted in CI) |

### Review Fixes Applied (Post-`aaf4fab`)
- **B1/B2:** Formatted entire workspace with `cargo +stable fmt --all`; fixed `manual_range_contains` (`causal.rs`), `useless_vec` (`ids.rs`), and `if_same_then_else` (`bins/rtr/src/main.rs`).
- **B3:** Pinned `RUSTUP_TOOLCHAIN: "1.95.0"` in both `.github/workflows/ci.yml` jobs and `ENV RUSTUP_TOOLCHAIN=1.95.0` in `deploy/Dockerfile.rtr` so `rust-toolchain.toml` (`"1.95"`) never splits rustup toolchains in CI/Docker.
- **H1:** Removed `Deserialize` from `BucketedAt` and `SettledAt`; switched `string_id!`, `OperatorUid`, `TzId`, `JourneyUidV2`, and `StudentNu` to `#[serde(try_from = ..., into = ...)]` so untrusted JSON cannot bypass constructors.
- **H2:** Enforced `event_ts.floor_hour_epoch() == hour_epoch` in `SettledAt::new`.
- **M1:** Removed `into_inner()` and `map()` from `GatedPayload<T>` and added a `compile_fail` doctest proving `OpenPayload::new(CcBy4, g.into_inner())` cannot compile.
- **M2:** `RtrmHeader::decode` rejects nonzero `flags` and nonzero reserved bytes `[72..128]`; added `verify_manifest_consistency`; documented Ed25519 signature scope (`header[0..128] || manifest_bytes || payload_bytes`); implemented `RtrmTrailer::{encode,decode}` (100B) and re-exported it.
- **M3:** `FeatureSchema::validate` now checks `cat_fields` (non-empty, unique) and `mask_fields ⊆ num_fields`; documented canonical JSON serialization order for Python exporter parity.
- **Nits:** Switched `norm_line_token` / `service_class` to Unicode `.to_uppercase()`; documented `Delayed`/`Early` sign conventions + added `delayed_sec`/`early_sec` helpers; added CI assertion excluding `zstd-sys` from edge builds.

---

## 4. Autonomous Engineering Decisions

1. **Edition `"2024"` across the 9-crate workspace.**
   - *Rationale:* Verified clean zero-warning compile & test on `rustc 1.95.0`. Unlocks modern Rust 2024 defaults for greenfield v2 crates while leaving legacy `engine/` on `edition = "2021"`.
   - *Alternative considered:* `edition = "2021"` — rejected because `1.95.0` handles `2024` natively with zero offline dependency issues.

2. **`rust-toolchain.toml` pins `channel = "1.95"` without `components`; CI and `Dockerfile.rtr` pin exact `1.95.0`.**
   - *Rationale:* Locally, `1.95-aarch64-apple-darwin` is installed as `rustc 1.95.0 (59807616e 2026-04-14)`. Pinning `"1.95.0"` or listing missing `rustfmt`/`clippy` components in `rust-toolchain.toml` causes `rustup` to attempt network downloads that fail behind the TLS proxy (`UnknownIssuer`). CI (`dtolnay/rust-toolchain`) explicitly pins `"1.95.0"` with `components: rustfmt, clippy`, and `deploy/Dockerfile.rtr` uses `rust:1.95.0-bookworm`.
   - *Alternative considered:* Pinning `"1.95.0"` in `rust-toolchain.toml` — rejected after observing `rustup` attempting to re-download the already-installed `1.95.0` binaries.

3. **Zero-dependency Castagnoli `crc32c()` in `crates/rtr-core/src/schema.rs` + cached `sha2 = "0.10"`.**
   - *Rationale:* `crc32c` is absent from the offline cargo cache, whereas `sha2 = "0.10.9"` and `hex = "0.4.3"` are cached pure-Rust crates. Our `crc32c` matches RFC 3720 test vector `0xE306_9283` for `"123456789"`.
   - *Alternative considered:* Adding `crc32c` crate online — deferred (Stage 3 `rtr-ml` WAL can optionally switch to a SIMD-accelerated `crc32c` crate if profiling shows need).

4. **`JourneyUidV2` SHA-256 contract aligned byte-for-byte with `pipeline/archiver/schema.py`.**
   - *Rationale:* Hashes `"jv2|<operator_uid>|<SERVICE_CLASS>|<LINE_TOKEN>|<origin_cluster>|<dest_cluster>|<YYYY-MM-DD>|<disambig>"` → `jv2_<sha256[:16]>` with **no** `round_to_2min`. Dual-read parser handles legacy `v2:<OPERATOR_UID>:<fnv1a_hex16>` (splitting on rightmost `:` so namespaced `de_fv:DB` inside `v2:` parses cleanly).

5. **`SettledAt` separates `new()` (120s settle lag, exposes `is_final_locked()`) and `new_final_locked()` (1800s lock).**
   - *Rationale:* Allows provisional-settled tracking (`120s..1799s`) and strict immutable final-lock gating (`>= 1800s`) without relaxing any causal constraint (`hr <= cur_hour_epoch - 1`, `h_lead >= 20m`, `obs_upstream < 30.0`, `is_canceled_ris < 0.5`).

6. **Synthetic CI fixtures committed as plain CSVs (`fixtures/synthetic/`).**
   - *Rationale:* Human-readable, git-diffable, license-clean, zero binary blobs. DST vectors in `dst_transitions.csv` were verified directly against Python `zoneinfo` (`Europe/Berlin` 23h/25h transitions + `Europe/London`).

7. **`RtrmHeader` is fixed 128-byte little-endian (exact multiple of 64 bytes), trailing 64-byte Ed25519 signature in `RtrmTrailer`.**
   - *Rationale:* Keeps header size aligned to cache lines (`64B`) while leaving full 64-byte Ed25519 signature, CRC32C, and SHA-256 trailers cleanly separated for streaming verification.

8. **Module-scoped `clippy::indexing_slicing = "deny"` enabled on `rtr-ingest` and `rtr-serve` scaffolds.**
   - *Rationale:* Enforces panic-free untrusted input handling from day one without penalizing benchmarked CSR/RAPTOR inner loops in `rtr-ml` and `rtr-routing`.

9. **`.rtrm` v2 manifest references `x_mask` polarity matching `train_rtrm_bakeoff` (`OneIsPresentZeroIsMissing`).**
   - *Rationale:* Confirmed in `pipeline/tests/test_rtrm_eval_adapter.py:421` (`1.0` = finite/present, `0.0` = missing/NaN).

---

## 5. Deferred Items (For Stages 2–6 & CI)

- Install `rustfmt` and `clippy` on `1.95` once network/CA access is available (or verify via GitHub Actions CI run).
- Stage 2 (`rtr-timetable` + `rtr-ingest/gtfs`): `chrono-tz` noon-minus-12h DST parser tested against `fixtures/synthetic/dst_transitions.csv`, `fv_free + rv_free` ingestion, cross-feed clique clustering (`<= 150.0 m`), inter-level edge table, `block_id`/split-join, `station_search`, `feature = "wire"` delta codec.
- Stage 3 (`rtr-ml` + `rtr-archive`): verify `faer`/`pulp`/`arrow`/`parquet` MSRV against Rust `1.95.0` once online; benchmark M1 Max + Linux AVX-512; implement CRC32C hourly WAL using `rtr-core::causal::{SettledAt, BucketedAt}`; fix DELFI-RT default license tag (`cc_by_4 -> cc_by_sa_4`).
- Build & digest-pin `oracles/nigiri` (`deps/` locked tarball + `pkg` SHA-256) and `oracles/pytorch-ort` (hash-pinned `requirements.lock`) on GHCR.
- Run `cargo-deny check` in CI (optional follow-up workflow step once `cargo-deny` action/binary is pinned).

---

## Stage 2 — cli

- **Branch / Crate:** `feat/s2-cli` — `bins/rtr-cli` only (plus `fixtures/synthetic/gen_eval_audit_fixture.py` and `fixtures/synthetic/eval_audit_synthetic.sqlite`). `rtr-core` and all other crates untouched.
- **Dependencies added (in `bins/rtr-cli/Cargo.toml` only):** `clap` (`4.6`, minimal features), `csv` (`1.4`), `ed25519-dalek` (`2.2`, `std`, `zeroize`, `fast`), `getrandom` (`0.2`). One-time `cargo fetch` succeeded cleanly for transitive crates (`pkcs8`, `spki`, `base64ct`, `const-oid`, `clap_*`, `anstyle`); all builds/tests then ran with `CARGO_NET_OFFLINE=true`.
- **Safety:** `#![forbid(unsafe_code)]` and crate-wide `#![deny(clippy::indexing_slicing)]` (opted out only inside `#[cfg(test)]`). No `unwrap`/`expect`/`panic` outside tests.

### Autonomous Engineering Decisions (`cli`)
1. **`.rtrm` v2 layout & key convention aligned with `@ml` (#16/#17).**
   - *Choice:* `header[128] || manifest_json[manifest_len] || payload[payload_len] || trailer[100]`; manifest right-padded with ASCII spaces so `manifest_len % 64 == 0`; signature = plain RFC 8032 Ed25519 over `header || manifest || payload`; keys = 32 raw bytes or 64 trimmed hex chars (never logged). Preserves unknown JSON keys (`model_spec`, `feature_schema`).
   - *Alternative considered:* Re-serializing `RtrmManifest` before signing — rejected because it would drop `model_spec`/`feature_schema` and break signature parity.
2. **One-time `cargo fetch` for `pkcs8` (transitive dep of `ed25519-dalek` 2.2 / `ed25519` 2.2.3).**
   - *Choice:* Ran one sanctioned `cargo fetch` as allowed by #9 rule 4; fetched only missing crates (`pkcs8`, `spki`, `base64ct`, `const-oid`, `clap` patch) and returned to `CARGO_NET_OFFLINE=true`.
   - *Alternative considered:* Implementing Ed25519 in pure Rust or switching to `ring` — rejected since `ed25519-dalek` 2.2 was explicitly requested.
3. **Pure-safe-Rust special functions (`erf`, `erfc_cf`, `ln_gamma`, `betai`) and SplitMix64 bootstrap PRNG in `eval.rs`.**
   - *Choice:* Zero extra dependencies (`statrs`/`rand` not needed); verified Gaussian CRPS to `1e-12` analytic, Student-t CRPS against 40k-step quadrature (`< 2e-3`) and Gaussian limit (`nu = 500`), empirical CRPS against naive `O(m^2)`.
   - *Alternative considered:* Pulling `rand` + `statrs` — rejected to keep `rtr-cli` lean and offline-minimal.
4. **Minimal read-only SQLite v3 reader (`bins/rtr-cli/src/sqlite.rs`).**
   - *Choice:* Implements header validation, table b-tree interior (`0x05`) and leaf (`0x0D`) traversal, overflow page chains, 1–9 byte varint decoder, serial types `0..=9`/BLOB/TEXT, `sqlite_schema` lookup, `CREATE TABLE` column parsing + `INTEGER PRIMARY KEY` rowid alias substitution, cycle & depth/size caps, and strict `-wal` sidecar refusal unless `--allow-wal-ignore`. Tested against a committed 8.7 KB `page_size=512` synthetic fixture (3 interior pages, 12 leaf pages, 2 overflow pages) plus 180+ fuzz-style corrupt-page/record mutations.
   - *Alternative considered:* Shelling out to `sqlite3` or using `rusqlite` — rejected (`libsqlite3-sys` banned by `deny.toml`; pure Rust guarantees no writes/sidecars).
5. **Stage 3 integration seam for `replay`.**
   - *Choice:* Defined `rtr_cli::replay::ReplayExecutor` trait with `PlanOnlyExecutor` default and marked `// TODO(Stage 3)` for `rtr-serve`/`rtr-ml` wiring.
   - *Alternative considered:* Stubbing routing inside `rtr-cli` — rejected (out of scope and violates crate boundaries).
6. **`ops feeds-health` accepts a superset JSON (`HealthSnapshotInput`).**
   - *Choice:* Flattens `rtr_core::HealthSnapshot` and adds optional `now_ts`, `forecast_ts`, `forecast_age_sec` without modifying frozen `rtr-core`.

---

## Stage 2 — `timetable` (`rtr-timetable` + `rtr-ingest`)

> **Branch:** `feat/s2-timetable` (rebased onto `origin/main` `7771b64`)
> **Step 0 API Freeze SHA:** `e4ca945` (pre-rebase `b58e682`, posted to `@routing` in board `#19`)

### Deliverables

| Area | Path(s) | Status |
| :--- | :--- | :--- |
| Dense `u32` indices | `crates/rtr-timetable/src/idx.rs` | Done |
| Domain model (`Stop`, `Cluster`, `Line`, `Route`, `Trip`, `StopTime`, `Footpath`, `InterLevelEdge`, `Block`, `Coupling`, `TransferPolicy`) | `crates/rtr-timetable/src/model.rs` | Done |
| Immutable owned `Timetable` (`Send + Sync`, no `memmap2`) + CSR lookups | `crates/rtr-timetable/src/timetable.rs` | Done |
| `RtOverlay` (`StopEventRt`, `TripRt`, `AddedTrip`/`AddedTripSignature`, `FeedRtMeta`, `NoData` default) | `crates/rtr-timetable/src/rt_overlay.rs` | Done |
| `TimetableBuilder`: cross-feed `<= 150 m` clique clustering, `(epoch, anchor_id)` stability, stay-seated `block_id`, split/join couplings, transitive footpath closure | `crates/rtr-timetable/src/builder.rs` | Done |
| Hub autocomplete & cluster/level query resolution (`station_search.rs` salvage) | `crates/rtr-timetable/src/station_search.rs` | Done |
| Optional `feature = "wire"` compact delta codec (`RTRD` v1) + legacy `RTRP` v1/v2 read-only decoder (`clippy::indexing_slicing = "deny"`) | `crates/rtr-timetable/src/wire.rs` | Done |
| DST-correct `chrono-tz` local-noon-minus-12h parser (no hardcoded Berlin TZ) | `crates/rtr-ingest/src/time.rs` | Done |
| `HealthCounters` (restart-invariant `active_delayed_trips` vs `cumulative_delayed_today`, SHA-256 `last_entity_change_ts`) | `crates/rtr-ingest/src/health.rs` | Done |
| Fuzz-hardened GTFS static zip/dir parser (refuses FV-only unless overridden, `clippy::indexing_slicing = "deny"`) | `crates/rtr-ingest/src/gtfs.rs` | Done |
| Hand-written `prost` GTFS-RT v2 decoder into `RtOverlay` (never overwrites `SchedEpoch`, `ADDED` signature matching, track-change detection) | `crates/rtr-ingest/src/gtfs_rt.rs` | Done |
| Gated Stage 6 stubs (`eu-xml`, `openboards` emitting `GatedPayload` only) | `crates/rtr-ingest/src/{eu_xml,openboards}.rs` | Done |
| Synthetic + fuzz + health-restart + `#[ignore]` real-data integration tests | `crates/rtr-ingest/tests/integration.rs` | Done |

### Real-Data DE GTFS Load Benchmark (`#[ignore]`)

- **Command:** `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 RTR_GTFS_DIR=<data/raw> cargo test -p rtr-ingest --test integration real_de_gtfs_loads_and_merges_known_pairs --release --locked -- --ignored --nocapture`
- **Inputs:** real DE `fv_free.zip` + `rv_free.zip` (service date `2026-12-22`, gitignored, not committed)
- **Result:** **PASS** — loaded in **`0.78s`**, peak RSS **`173.5 MB`**
- **Graph stats:** `stops=25512`, `clusters=8193`, `lines=1051`, `routes=13598`, `trips=43647`, `bad_stops=0`, `bad_st=0`
- **Real cross-feed merges verified:** `2or8 <-> 1ok1` (Frankfurt Hbf / tief) and `d57m <-> 88lx` (Hamburg Hbf) share identical `ClusterId`.

### Verification Results

- `cargo +stable fmt --all --check` — **PASS**
- `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo +stable clippy -p rtr-timetable --all-targets --features wire --locked --ignore-rust-version -- -D warnings` — **PASS** (0 warnings)
- `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo +stable clippy -p rtr-ingest --all-targets --features eu-xml,openboards --locked --ignore-rust-version -- -D warnings` — **PASS** (0 warnings)
- `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo test -p rtr-timetable --features wire --locked` — **PASS** (`9 passed, 0 failed`)
- `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2 cargo test -p rtr-ingest --features eu-xml,openboards --locked` — **PASS** (`3 unit + 6 integration passed, 1 ignored, 0 failed`)

### Autonomous Engineering Decisions

1. **Owned safe-Rust `Timetable` (no `memmap2`).**
   - *Rationale:* Real DE `fv_free + rv_free` loads in `0.78s` at `173.5 MB` RSS into fully owned `Vec`s with `#![forbid(unsafe_code)]`, eliminating mmap truncation UB while leaving per-tick swaps on `Arc<RtOverlay>`.
   - *Alternative considered:* `memmap2` snapshot loader — deferred unless EU-scale (`> 1M` stops) exceeds budgeted RAM.
2. **True clique constraint (`<= 150 m` between all top-level pairs across merged groups) using latitude-row-consistent spatial hashing.**
   - *Rationale:* Prevents transitive chaining across cities while keeping clustering deterministic regardless of `HashMap` order; fixed two real bugs caught by the synthetic test (per-stop `cos_lat` bucket drift and pre-existing parent-child union-find root keying in `top_members`).
   - *Alternative considered:* Single-linkage union-find — rejected because dense urban stop graphs chain beyond `150 m`.
3. **Pure-Rust IEEE CRC32 in `rtr-timetable::wire` (`feature = "wire"`).**
   - *Rationale:* Keeps `rtr-timetable` free of extra dependencies while matching `crc32fast` (`0xCBF4_3926` vector) for both `RTRD` v1 deltas and legacy `RTRP` v1/v2 snapshots.
   - *Alternative considered:* Adding `crc32fast` dependency to `rtr-timetable` — unnecessary for delta-sized frames.
4. **Separate `StopEventRt` / `TripRt` in `RtOverlay` with `chrono-tz` local-noon-minus-12h parsing.**
   - *Rationale:* Enforces `SchedEpoch` vs `RtEpoch` separation at the type level and handles 23h/25h DST days plus non-Berlin timezones (`Europe/London`) without hardcoded defaults.
   - *Alternative considered:* Mutating stop times in-place on RT updates — rejected (breaks `ECE 20 @ 10:20 +2m` regression).
5. **Gated Stage 6 stubs for `eu-xml` and `openboards`.**
   - *Rationale:* `openboards` uses `GatedPayload::new_commercial_gated` exclusively (no `OpenPayload` path); both features compile cleanly off by default.
6. **Note on `Cargo.lock`:** `chrono` uses `features = ["std", "serde"]` (offline cached `0.4.46`); `chrono-tz` (`0.10.4`), `csv` (`1.4.0`), `zip` (`2.6.1`, `deflate` only), and `prost` (`0.13.5`) resolved strictly offline.
## Stage 2 — routing

**Branch:** `feat/s2-routing` (rebased onto `origin/main` `27e39b5`, which includes `rtr-timetable` + `rtr-ingest`)
**Crate owned:** `crates/rtr-routing` (plus appended schema docs in `oracles/README.md`)

### Deliverables

| Item | Path(s) | Status |
| :--- | :--- | :--- |
| Dense-index `TimetableView` trait + `SyntheticTimetable` | `crates/rtr-routing/src/timetable_view.rs` | Done |
| Zero-copy `TimetableRtView` adapter for `rtr_timetable::{Timetable, RtOverlay}` (incl. unmatched `ADDED`/`DUPLICATED` trips) | `crates/rtr-routing/src/rtr_timetable_adapter.rs` | Done |
| Provably admissible backward corridor bound + brute-force baseline | `crates/rtr-routing/src/corridor.rs` | Done |
| Stochastic-safe profile RAPTOR/McRAPTOR (unscaled `access_sec`, `[min_dep, max_dep]` on first transit leg, `block_id`/coupling stay-seated, `Vec<TransitRunKey>` dedup, K-sweep + RT/static fallback) | `crates/rtr-routing/src/raptor.rs` | Done |
| Joint MEAT DP + antithetic Student-`t` copula MC (`FactorVec`, continuous `StudentNu`, zero placeholders) | `crates/rtr-routing/src/{copula,meat}.rs` | Done |
| Typed `ForecastSource` trait (`NoForecastSource` / `InMemoryForecastSource`, explicit `Missing`/`Degraded`) | `crates/rtr-routing/src/forecast.rs` | Done |
| Deterministic replayable `Xoshiro256**` PRNG + `RngSeedRecord` | `crates/rtr-routing/src/rng.rs` | Done |
| `HolidayCalendar` (`calendar_ferien_de.json` semantics) | `crates/rtr-routing/src/calendar.rs` | Done |
| Dedicated `RoutingPool` (`rayon::ThreadPool` isolation) | `crates/rtr-routing/src/pool.rs` | Done |
| Recorded `nigiri` oracle superset-recall harness + synthetic fixture + schema docs | `crates/rtr-routing/src/oracle.rs`, `tests/fixtures/nigiri_synthetic_recorded.json`, `oracles/README.md` | Done |
| All 6 plan §7 regression fixtures + placeholder ban guard + adapter E2E + `#[ignore]` real-data hook | `crates/rtr-routing/tests/regression_fixtures.rs` | Done |
| Randomized brute-force recall proofs (40 seeded graphs, wide & 45m slack) + oracle recall test | `crates/rtr-routing/tests/recall_and_oracle.rs` | Done |

### Engineering Decisions

1. **Profile-aware dominance (`a.dep_sched >= b.dep_sched`) in RAPTOR and backward corridor pruning.**
   - *Rationale:* In profile queries over `[min_dep, max_dep]` (e.g., `10:00–13:00`), comparing arrival time alone with `ε`-slack caused an earlier hourly train (`ICE 40 @ 10:57 -> 14:07`) to wrongly prune later departures (`ICE 41 @ 11:57 -> 15:07`, `ICE 11 @ 11:50 -> 15:16`). Restricting dominance and backward pruning to `d_dep >= cand_dep_sched` preserves both distinct takt departures and slower-but-safer direct options (`ICE 11`).
   - *Alternative considered:* Arrival-only dominance with `risk_slack_sec` — rejected after our own `nigiri` oracle harness caught it dropping `ICE 41`/`ICE 11`.

2. **Pure-Rust `Xoshiro256**` seeded via `SplitMix64` (zero extra RNG crate dep) + `RngSeedRecord`.**
   - *Rationale:* Avoids version drift across cached `rand` 0.8/0.9/0.10 crates and guarantees exact cross-platform replay from `(algo, seed, trials)` recorded in `ReplayManifest`.

3. **Generalized continuous Student-`t` CDF via regularized incomplete beta (`betai`/`betacf`) + Marsaglia-Tsang `chi^2(nu)`.**
   - *Rationale:* Plan §5.3 promotes `StudentNu` to continuous `f32` (`>= 3.0`, or `0.0` Gaussian sentinel). The legacy integer-only recurrence in `engine/src/rtrp.rs` only handled integer `nu`.

4. **Strict `Option<f64>` quantile fields on `ItineraryMetrics` with no placeholder offsets.**
   - *Rationale:* Legacy `nigiri_gateway.rs` fabricated placeholder quantile offsets when forecasts were missing. Returning `ForecastAvailability::Missing` / `Degraded(ForecastStale)` with `None` fields eliminates silent degradation; verified by both runtime test and source-tree grep test.

5. **Real-data structural regression and median latency benchmark deferred to `#[ignore]` hook pending `rtr-ingest` GTFS loader.**
   - *Rationale:* `rtr-ingest` is being built concurrently by `@timetable`. Once merged, `real_data_structural_regression_and_latency_bench` can wire `rtr_ingest::load_gtfs_pair` over `RTR_GTFS_DIR` without changing any `rtr-routing` algorithms.

6. **Zero-copy `TimetableRtView` adapter directly compiled against merged `rtr_timetable` (`27e39b5`).**
   - *Rationale:* Rebased onto `@timetable`'s frozen API SHA so `rtr-routing` compiles and tests directly against the real `Timetable` and `RtOverlay` types (no feature-gated stub drift), including virtual route injection for unmatched `ADDED`/`DUPLICATED` overlay trips.
