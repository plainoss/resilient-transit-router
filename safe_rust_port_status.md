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
---
---
## Stage 2 — ml

- **Branch:** `feat/s2-ml`
- **Ownership:** `crates/rtr-ml/`, `crates/rtr-archive/`, `pipeline/rtrm_v2/`, `pipeline/archiver/{archiver.py,backfill_verify.py,tests/test_archiver.py}`, `scripts/rtr_shadow_verify.py`, `Cargo.lock` (`rtr-core` and all other crates untouched).

### Deliverables Summary
1. **`crates/rtr-ml` (`#![forbid(unsafe_code)]`, zero non-test `unwrap`/`expect`/`panic`):**
   - `src/container.rs` (`#![deny(clippy::indexing_slicing)]`): `.rtrm` v2 loader/packer aligned with `rtr-core::schema` and `rtr-cli` (`header[128] || manifest[64B-padded] || payload || trailer[100]`). Verifies CRC32C (fast 256-entry Castagnoli LUT matching `rtr_core::crc32c` RFC 3720 `0xE306_9283`), SHA-256, Ed25519 signature over `header || manifest || payload` (`ed25519-dalek` 2.2), canonical `FeatureSchema` hash, explicit `x_mask` polarity, continuous `StudentNu`, non-overlapping 64B-aligned sections, and `bytemuck`/checked decoding. Pre-packs `eg_e_w_t`, `eg_rel_plus_eb`, `eg_qkv_w`, `ffn_gu_w` on load (`0.22 ms` tile-pack on L3-sized bundle, `< 5 ms` gate PASS).
   - `src/gemm.rs`: `Gemm` trait with `FaerGemm` (`faer 0.20.2`, `Parallelism::None` inside outer `rayon` regions) and pure safe-Rust cache-blocked `BlockedGemm` fallback.
   - `src/simd.rs`: `pulp 0.18.22` vector add, IEEE-754 NaN-safe `clamp_nan_safe` / `fast_expf` / `fast_silu` / `fast_sigmoid` / `fast_softplus` / `leaky_relu_02`, portable `sincos_slice` (no `vvsincosf`).
   - `src/engine.rs`: Pure safe-Rust DF-ST-GSN inference mirroring `services/rtrm-cpu/src/rtrm_cpu.cpp` v3 — tiled PLR stem + optional GBDT prior, `AxialTripTransformer` with RoPE + deterministic parallel node-CSR direct writes, lock-free dst-sorted CSR max-subtracted softmax attention (`FactorizedEdgeGATv2`, zero `[E, d]` materialization, inline transposed `e_proj`), optional `#[cfg(feature = "fp16_ecsr")]` (`half 2.7`), tiled SwiGLUFFN with `for_each_init` slab reuse, final norm + FiLM + delay MLP + Hurdle-MoLN (`f64` mean/CDF/quantile, `delta=-15`, `t_max=240`) + dual-mode cancel + `FactorVec` loadings, explicit P-core `rayon` pool sizing (`DEFAULT_MAX_PCORES = 8`), tiled inference for `N > 250_000` with `activation_workspace_bytes(n, d) = 7*N*d*4`, and reusable lock-free `LatestWinsTrigger`.
   - `src/wal.rs` (`#![deny(clippy::indexing_slicing)]`): Hourly-rotated CRC32C append-only WAL (`wal_hour_<epoch>.seg`), bounded `1..=168h` ring buffer, O(1) GC via segment unlink, crash-safe tail truncation (tested for torn writes and bad CRCs), and `CausalRecalibrator` accepting only `rtr_core::causal::SettledAt` witnesses with explicit `&dyn Clock` (`FixedClock` replay never leaks future labels).
2. **`crates/rtr-archive` (`#![forbid(unsafe_code)]`, sole crate with `zstd`/`zstd-sys`):**
   - `BronzeWriter` + `ArchiveWriter` enforcing compile-time `OpenPayload<T>` vs `GatedPayload<T>` isolation (`compile_fail` doctest verifies `write_silver` rejects `GatedPayload`).
   - `ArchiveCodec` trait with default `ZstdNdjsonCodec` (strict 17-column `SILVER_SCHEMA` header check) and optional `feature = "parquet"` `ParquetCodec` (`arrow`/`parquet` `53.4.1`, `Compression::ZSTD(3)`).
   - `DELFI_RT_DEFAULT_LICENSE = OpenLicense::CcBySa4`. Excluded from `bins/rtr --no-default-features --features edge` (`zstd-sys` absent from edge tree).
3. **Python `.rtrm` v2 exporter, archiver license fix, and shadow verifier:**
   - `pipeline/rtrm_v2/export_rtrm_v2.py` (pure-stdlib RFC 8032 Ed25519 signing, `numpy.tobytes()`, canonical-JSON `FeatureSchema` hash, key path CLI arg, zero committed keys), `pipeline/rtrm_v2/self_check.py` (pytest-free self-check PASS), `pipeline/rtrm_v2/verify_parity.py`.
   - Fixed DELFI-RT default `cc_by_4` → `cc_by_sa_4` in `pipeline/archiver/archiver.py` and `pipeline/archiver/backfill_verify.py`, plus affected assertions in `pipeline/archiver/tests/test_archiver.py` (`42 passed in 0.64s`).
   - `scripts/rtr_shadow_verify.py`: shadow diff tool refusing protected ports `:8080`, `:8082`, `:8090`.

### Stage 5 Parity & Benchmark Gates (M1 Max, `t=8`, `--release`)

| Gate | Model / Graph | Measured | Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| Tile-pack on load | L3-sized synthetic (5.17 MB) | `0.22 ms` (`total=54.03 ms`, `verify=38.12 ms`) | `< 5 ms` | **PASS** (tile-pack); note pure-Rust SW SHA-256 × 3 accounts for verify time |
| FP32 parity vs PyTorch | `s2_l3_lgb_prior` (`N=125,631 / E=868,492`, synthetic inputs, real weights) | `max_abs <= 3.719e-5` (`mu`), `p99 <= 5.484e-6` | `max_abs < 1e-4`, `p99 <= 1e-5` | **PASS** |
| FP32 parity vs PyTorch | `s2_l3_lgb_prior` (`N=256 / E=1,200`) | `max_abs <= 1.109e-5`, `p99 <= 4.530e-6` | `max_abs < 1e-4`, `p99 <= 1e-5` | **PASS** |
| FP32 parity vs PyTorch | `s2_l4_can_only` (`N=256 / E=1,200`) | `max_abs <= 5.245e-6`, `p99 <= 2.384e-6` | `max_abs < 1e-4`, `p99 <= 1e-5` | **PASS** |
| FP32 parity vs PyTorch | `s2_l4_lgb_prior` (`N=256 / E=1,200`) | `max_abs <= 3.767e-5`, `p99 <= 9.537e-6` | `max_abs < 1e-4`, `p99 <= 1e-5` | **PASS** |
| Thread determinism (`t=1` vs `t=8`) | `s2_l3_lgb_prior` (`N=125,631`) & all 3 (`N=256`) | `0.000e0` across all outputs | `<= 1e-6` | **PASS** |
| M1 Max latency vs C++ v3 | `s2_l3_lgb_prior` (`N=125,631 / E=868,492`, `t=8`) | `med 1,467.5 ms` (`min 1,433.3 ms`), RSS `1.12 GB` | `490 ms` C++ v3 (ref: ORT `t=8` `3,689 ms`, `t=4` `6,881 ms`) | **2.5× faster than ORT `t=8`, 3.0× slower than C++ v3 (Accelerate/NEON)** — RSS `1.12 GB` beats C++ v3 `1.49 GB` |
| M1 Max latency vs C++ v3 | `s2_l4_can_only` (`N=125,631 / E=868,492`, `t=8`) | `med 2,766.1 ms` (`min 2,614.3 ms`), RSS `1.38 GB` | `914 ms` C++ v3 (ref: ORT `t=4` `14,100 ms`) | **5.1× faster than ORT `t=4`, 3.0× slower than C++ v3** |
| Linux `x86_64` AVX-512 benchmark | — | Not run (no paid cloud VMs allowed) | Dual-arch gate before retiring `services/rtrm-cpu/` | **DEFERRED** |

> Note on inputs: Real Stage 2 checkpoints (`s2_l3_lgb_prior`, `s2_l4_can_only`, `s2_l4_lgb_prior`) were loaded read-only from `$RTR_STAGE2_DIR`. Graph tensors used the exact `N=125,631 / E=868,492` synthetic generator from `rtrm_extreme_speed_bench.md` (same distribution as the C++ v3 baseline); real live-vault frame tensors were not used offline.

### Autonomous Engineering Decisions
1. **One-shot `cargo fetch` succeeded:** `faer 0.20.2`, `pulp 0.18.22`, `gemm 0.18.2`, `arrow 53.4.1`, and `parquet 53.4.1` downloaded cleanly into the local cargo cache and all subsequent builds ran with `CARGO_NET_OFFLINE=true`. Used `faer` (safe wrapper over `gemm`) behind `trait Gemm` with `BlockedGemm` fallback, and `parquet` (`default-features = false, features = ["arrow", "zstd"]`) as an opt-in `rtr-archive` feature alongside default `ZstdNdjsonCodec`.
   - *Alternative considered:* Hand-rolled GEMM-only fallback and NDJSON-only archive — kept both behind traits/features so offline/minimal builds remain simple.
2. **Pure-stdlib RFC 8032 Ed25519 in `pipeline/rtrm_v2/export_rtrm_v2.py`:** `pipeline/.venv` lacks `cryptography` and `PyNaCl` and pip installs are forbidden. Pure Python stdlib Ed25519 verified directly against Rust `ed25519-dalek` 2.2 on all 3 real checkpoints.
3. **Deterministic node→`(trip, pos)` CSR writeback + fixed `KTILE = 1024` partitioning:** Guarantees exact `0.000e0` `t=1` vs `t=8` determinism even on overlapping trips, matching plan §5.3 without mutex contention or atomic float ordering drift.
4. **Fast 256-entry Castagnoli CRC32C LUT in `rtr-ml/src/container.rs`:** `rtr_core` is frozen with a bit-by-bit CRC32C loop (~50 ms on 6 MB). Adding a private table-driven CRC32C verified equal to `rtr_core::crc32c` speeds up bundle verification without modifying `rtr-core`.
5. **Follow-up optimization opportunity before retiring `services/rtrm-cpu/`:** Closing the remaining `3.0×` gap vs C++ v3 (`1.47s → ~0.5s` on L3) can be done with explicit `pulp` SIMD inside `FactorizedEdgeGATv2` gather/softmax, `sha2/asm` (or `ring::digest`) to cut crypto verify from `38 ms → < 5 ms`, and reusing workspace buffers across `forward()` calls (plus validating on Linux AVX-512).

---

## Stage 3 — serve

- **Branch:** `feat/s3-serve` (rebased onto `origin/main` `a59d419`)
- **Ownership:** `crates/rtr-serve/`, `bins/rtr/`, `Cargo.lock`, and this section of `safe_rust_port_status.md` (`rtr-core`, `rtr-timetable`, `rtr-ingest`, `rtr-routing`, `rtr-ml`, `rtr-archive`, `bins/rtr-cli`, `engine/`, and `services/` untouched).

### Deliverables Summary
1. **`crates/rtr-serve` (`#![forbid(unsafe_code)]`, crate-wide `#![deny(clippy::indexing_slicing)]`, zero non-test `unwrap`/`expect`/`panic`):**
   - `src/world.rs`: Three independent `ArcSwap`s (`ArcSwapOption<Timetable>`, `ArcSwap<RtOverlay>`, `Arc<ArcSwap<ForecastSnapshot>>` shared with shadow runner) with seqlock `swap_epoch` so request snapshots never tear a new timetable with an old overlay and RT ticks never rebuild or double `Timetable`. Tracks `(timetable, overlay, forecast)` generation IDs.
   - `src/forecast.rs`: Swappable `ForecastSnapshot` wrapping `Arc<dyn ForecastSource>` (ready for `rtr-ml` `.rtrm` v2 drop-in).
   - `src/shadow.rs`: `[champion, challenger]` shadow slots (`ShadowForecastSlots`) with pinned `N-1` `previous` rollback slot, detached single-permit blocking comparison runner, and comparison counters (`compared`, `skipped_busy`, `errors`, `same_best_tradeoff`, `same_itinerary_set`, `mean_abs_delta_expected_min`).
   - `src/audit.rs`: Bounded non-blocking `mpsc` typed `AuditBus` (`try_send` never blocks `/api/route`), drop/write/error counters, `by_kind` breakdown, and optional durable JSONL append sink (counts `written` strictly after flush).
   - `src/refresh.rs`: Separate latest-wins single-flight RT refresh trigger (`Notify` coalescing) + `FileRtSource` polling local `.pb` files on `spawn_blocking` (never sharing `RoutingPool`).
   - `src/reload.rs`: Single-flight static GTFS pair reload (`fv_free + rv_free`) swapping `Arc<Timetable>` atomically and triggering RT refresh.
   - `src/readiness.rs`: Anti-stale / anti-freeze health assessment with explicit `degraded_reason` precedence (`missing_feed`, `model_checksum_failed`, `rt_frozen`, `forecast_stale`). `--allow-no-forecast` allows only *missing* forecasts as HTTP 200 flagged `degraded: true` + `"no_forecast_allowed"`; *stale* forecasts (`> 900s`) still fail `/readyz` (503).
   - `src/manifest.rs`: Stamps `x-rtr-replay-manifest` header and `replay_manifest` JSON field with SHA-256 of all 6 determinism inputs (`feed_content_hashes`, `rtrm_bundle_hash`, `wall_clock_now`, `calib_wal_offset`, `static_config_hashes`, `rng_algo_and_seed` + `isa_thread_mode`).
   - `src/query.rs` / `src/api.rs` / `src/admin.rs` / `src/server.rs` / `src/config.rs` / `src/state.rs` / `src/error.rs`: Public router (`/livez`, `/readyz`, `/api/health`, `/api/stations`, `GET`/`POST /api/route`, optional `web-app/dist` SPA fallback via `tower-http`, 64 KiB body cap, `503` + `Retry-After: 1` backpressure gate) strictly separated from admin router (`/admin/status`, `/admin/reload`, `/admin/audit-stats` + optional constant-time bearer `RTR_ADMIN_TOKEN`). Zero fabricated `+5/+10/+15/+12` quantiles.
2. **`bins/rtr` (`#![forbid(unsafe_code)]`):**
   - Flags/env: `--role monolith|control|edge`, `--bind` (`RTR_BIND`, default `127.0.0.1:8080`), `--admin-bind` (`ADMIN_BIND`, default `127.0.0.1:8081`), `--gtfs-dir` (`RTR_GTFS_DIR`), `--rt-file` (`RTR_RT_FILE`), `--data-dir` (`RTR_DATA_DIR`), `--web-dist` (`RTR_WEB_DIST`), `--audit-jsonl` (`RTR_AUDIT_JSONL`), `--rt-poll-secs` (`RTR_RT_POLL_SECS`, default `15`), `--allow-no-forecast`, `--service-date`, `--routing-threads`, `--max-concurrent-routes`.
   - Rejects `--role monolith|control` in edge-only builds; cleanly aborts refresh loop and flushes audit sink on `Ctrl-C`.
   - Feature split excludes `rtr-archive`, `rtr-ml`, and `zstd-sys` under `--no-default-features --features edge`.
3. **Tests (`crates/rtr-serve/tests/`):**
   - `http_api.rs` (`20` tests on `127.0.0.1:0`): `/livez`, `/readyz` (healthy, `missing_feed`, `forecast_stale` boundary at 900s, `rt_frozen` by content hash, `model_checksum_failed`, `allow_no_forecast`), `/api/health` (`active_delayed_trips` vs `cumulative_delayed_today`), `/api/stations`, `/api/route` GET & POST (`mode=regional`, `walk_pace`, `max_transfers`, `risk=p90`, `alternatives=false`, origin-TZ `HH:MM`, invalid requests -> `400`/`404`/`413`, backpressure `503`, `ReplayManifest` 6 inputs + header, zero placeholder quantiles, RT delay preserves `sched_dep`), admin isolation + bearer token + synthetic GTFS reload, SPA serving and absent `web-dist` fallback.
   - `audit_shadow.rs` (`9` tests on `127.0.0.1:0`): bounded audit bus + non-blocking stalled consumer + JSONL sink, `[champion, challenger]` comparison + promote + `N-1` rollback, `Arc::ptr_eq` proving RT ticks never rebuild `Timetable`, refresh error counting, latest-wins single-flight coalescing (`200` triggers -> `<= 6` runs), static config hashing.
   - `real_data.rs` (`1` `#[ignore]` smoke test over `RTR_GTFS_DIR` + optional `RTR_RT_FILE`).

### Verification Results (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (0 warnings)
- `cargo test --workspace --locked` — **PASS** (`139` unit/integ + `2` `compile_fail` doctests passed, `4` ignored, `0` failed; `rtr-serve`: `29` passed, `1` ignored)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `cargo tree -p rtr --no-default-features --features edge -i zstd-sys --locked` — **PASS** (absent; `rtr-archive` and `rtr-ml` also absent)
- `cargo tree -p rtr --locked | grep -E 'openssl|native-tls|libsqlite3-sys'` — **CLEAN** (none present)

### Real-Data Smoke Observation (`#[ignore]`)
- Ran `real_data_end_to_end_smoke` (`--release --ignored --nocapture`) against real DE `fv_free.zip + rv_free.zip + realtime-free.pb`:
  - `reload`: `stops=25512 clusters=8193 trips=43647` in **`778 ms`**
  - `rt`: `entity_count=107324 matched_trips=9586 overlay_generation=2`
  - `health`: `active_delayed=3790 cumulative=4411 reason="none"`
  - `stations`: Frankfurt hub returned (`cluster=417, departure_count=2228, served_stop_count=41/51`)
  - **Follow-up perf note for `rtr-routing`:** Full DE `FRA -> MUC` `route_query` over 43k trips exceeded a 45s cap (likely due to per-call `Vec` allocations in `TimetableRtView` / RAPTOR inner loops; outside `rtr-serve` ownership).

### Autonomous Engineering Decisions
1. **Added `rtr-ingest` as a direct dependency of `rtr-serve`.**
   - *Rationale:* Allows `refresh.rs` (`decode_gtfs_rt_into_overlay`, `HealthCounters`), `reload.rs` (`ingest_gtfs_pair_from_dir`), and `query.rs` (`parse_tz`, `service_day_anchor_utc`) to live directly inside `rtr-serve` without duplicating glue code in `bins/rtr` or pulling `eu-xml`/`openboards` features into `rtr-serve`.
   - *Alternative considered:* Callback traits in `rtr-serve` wired from `bins/rtr` — rejected as unnecessary indirection since `rtr-ingest` default (`gtfs`) is pure safe Rust with no C deps and is already required by `edge`.
2. **`ArcSwapOption<Timetable>` + `swap_epoch` seqlock in `World`.**
   - *Rationale:* Keeps `Timetable`, `RtOverlay`, and `ForecastSnapshot` as three strictly independent `ArcSwap`s (no `Timetable` doubling on RT ticks), represents unloaded timetable honestly as `None` (`missing_feed`), and guarantees a request never pairs a new timetable with an old overlay's `TripIdx` space.
3. **`allow_no_forecast` covers *missing* forecasts only (still 503 on *stale*).**
   - *Rationale:* Prevents an expired forecast (`> 900s`) from masquerading as no-forecast mode during side-by-side verification, while letting fresh side-by-side tests without a model run with explicit `degraded: true` and `mode: "no_forecast_allowed"`.
4. **Minimal dependency-free HTTP/1.1 test client in `tests/common/mod.rs`.**
   - *Rationale:* Avoids adding `reqwest`/`rustls`/`ring` into `rtr-serve` or the slim `edge` build lockfile.
5. **Note on `Cargo.lock`:** Added only 5 cached pure-Rust crates (`lazy_static`, `nu-ansi-term`, `sharded-slab`, `thread_local`, `tracing-subscriber`). Regenerated strictly offline after rebasing onto `origin/main` `a59d419`.

---

## Stage 3.1 — routing-perf

- **Branch:** `feat/s3-routing-perf` (from `origin/main` `5b73c39`)
- **Ownership:** `crates/rtr-routing/`, `crates/rtr-timetable/src/rt_overlay.rs` (review nit #24), `crates/rtr-serve/tests/real_data.rs`, `Cargo.lock`, and this section of `safe_rust_port_status.md`.

### Root Causes Profiled (Real DE `fv_free.zip + rv_free.zip + realtime-free.pb`, `2026-12-22`)
- **Graph stats:** `stops=25512`, `clusters=8193`, `lines=1051`, `routes=13598`, `trips=43647`, `couplings=0`, `blocks=0`, `fp_total=51592`, `fp_max=56`, `matched_trips=9518`, `added_trips=0`, `cancelled=0`, `reachable_stops=16574/25512` (`FRA->MUC flex`).
- **Bottleneck 1 — Per-call SHA-256 + `Vec` allocations in `TimetableRtView` / `corridor`:** `trip_meta()` ran SHA-256 `JourneyUidV2::compute` and allocated strings for all 43,647 trips inside `compute_backward_corridor_bound` (`77.3 ms`) and millions of times inside RAPTOR inner loops. `Timetable::couplings_of` was also an `O(couplings)` scan per call.
- **Bottleneck 2 — Non-grouped per-label RAPTOR loop + full `CandidateTransitLeg` cloning:** `run_single_pass` cloned `Vec<CandidateTransitLeg>` (with `StopId`, `TransitRunKey`, stop names, and `Vec<u32>`) on every candidate edge before dominance checking, sorted bags on every insert past 64, and re-ran Round 1 identically across all 4 K-sweep profiles.
- **Bottleneck 3 — `earliest_possible_arr_sec` time-travel clamping bug (`pruned_corr = 0.7%`):** Round 2+ clamped `earliest_arr = trip_min_arr.min(prev_label.earliest_possible_arr_sec)`, pinning long detours back to the first leg's arrival time so the admissible corridor bound pruned only `0.7%` (`36,538 / 4,726,128`) of Round 2 edges. Combined with per-hop `-30 min` subtraction collapsing multi-hop regional trips to `0 s`, Round 2 emitted `2.7M` labels and Round 3 exploded past `45 s`.
- **Bottleneck 4 — Final-round wasted work:** Round 3 (`round + 1 == max_legs`) wrote `3.2M` unreachable non-destination labels into `next_bags` and scanned `~90k` route instances instead of only routes calling at the destination cluster.
- **Bottleneck 5 — `retain_direct_and_one_transfer` skipped `dest_frontier` for `next_transfers <= 1`:** With `skip_frontier` active only on `next_transfers == 0` (direct trains), 1-transfer detours are still never pruned against 2-transfer routes because `best_arr_at_or_after(dep, max_t)` strictly bounds `tr <= max_t`.

### Key Optimizations (Pure Safe Rust, `#![forbid(unsafe_code)]`, Zero Non-Test `unwrap`/`expect`/`panic`)
1. **Zero-alloc defaulted fast hooks on `TimetableView` + `TimetableRtView`:** `trip_is_long_distance`, `trip_is_added_or_duplicated`, `has_trip_rt`, `has_any_couplings`, `route_trip_range`, `route_is_fifo_static`, `route_is_long_distance`, `trip_stop_at`, `trip_sched_dep_at`, `visit_*`, `fill_*`, FIFO binary search `first_route_trip_at_or_after`, and pre-indexed `couplings_by_trip_stop` + cached `min_policy_transfer_sec`. Also aligned `TimetableRtView::trip_stop_rt` with `trip_delay_sec` fallback (guarded by `!ev.is_unavailable()`).
2. **`corridor.rs`:** Flat CSR reverse graph (2 allocs instead of 25,512 `Vec`s), route-hop min-edge collapsing, `trip_is_long_distance` + `has_trip_rt` + `has_any_couplings` short-circuits, and `can_beat_limit_with_legs(..., remaining_legs)` replacing per-hop `-30m` collapse with provably admissible per-remaining-leg recovery subtraction (`77.3 ms → 12.3 ms`).
3. **`raptor.rs`:**
   - Compact `Copy` arena `FastLabel` (zero heap allocs during search; `TransitRunKey`/`JourneyUidV2`/strings materialized only for surviving `dest_labels`).
   - Exact suffix-min skyline `DestFrontier` per transfer bucket (`O(log F)` `best_arr_at_or_after`).
   - Fixed `earliest_arr = trip_min_arr` (no backward clamping to leg 1).
   - Round 1 shared across all 4 K-sweep profiles; deterministic `rayon` parallel execution across the `2 × 4` independent `(use_rt, k_sweep_scale)` passes with thread-local scratch buffers (sorted deterministically in `deduplicate_candidates`).
   - Final-round `dest_route_max_pos` filter (`R3`: `2,101 ms → 14–21 ms`, `142×` faster) and hoisted per-`(trip, alight_stop)` corridor upper-bound check before `eligible_buf`.
   - Inline leaf-first duplicate check + lazy bag trimming (trim on `2 × max_len` overflow and at round end).
4. **`rtr-timetable/src/rt_overlay.rs` (nit #24):** Guarded `arr_delay_sec` and `dep_delay_sec` with `if ev.is_unavailable() { return None; }` so `Skipped`/`Cancelled` stop events never fall back to `tr.trip_delay_sec`, plus unit test `unavailable_stop_event_does_not_fall_back_to_trip_delay`.

### Before / After Timings (`--release`, `RTR_GTFS_DIR` + `RTR_RT_FILE`, `10:00–13:00` local, `2026-12-22`, `n=5`)

| OD / Mode | Before (`origin/main`) | After (median) | Min / Max | Itineraries | Directs Verified |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `FRA -> MUC` (`flex`) | `> 45,000 ms` (`max_tr=1` alone `> 10 s`) | **`297.4 ms`** (`> 150×`) | `293.1 / 315.8 ms` | `392` | `ICE 40 10:57->14:06`, **`ICE 11 11:50->15:16`**, **`ICE 41 11:57->15:07`**, `ICE 62 12:11->16:10`, `ICE 40 12:57->16:06` |
| `HAM -> MUC` (`flex`) | `> 45,000 ms` | **`296.9 ms`** | `286.5 / 303.5 ms` | `348` | **`ICE 25(+4m) 10:01->15:42`**, `ICE 28 10:35->17:03`, `ICE 25 11:01->16:41`, `ICE 5 11:23->16:45`, `ICE 25 12:01->17:42`, `ICE 28 12:35->19:03` |
| `FRA -> Basel` (`flex`) | `> 45,000 ms` | **`253.8 ms`** | `246.6 / 267.2 ms` | `345` | **`ECE 20 10:20->13:19`**, `ICE 12 10:50->13:47`, `ECE 20 12:21->15:23`, `ICE 12(+0m) 12:50->15:47` |
| `FRA -> Stuttgart` (`flex`) | `> 45,000 ms` | **`221.1 ms`** | `217.0 / 238.9 ms` | `415` | `ICE 62(+3m) 10:10->11:53`, **`ICE 22 11:20->12:38`**, `ICE 11 11:50->13:11`, `ICE 62 12:11->13:52` |
| `FRA -> MUC` (`regional`) | `> 45,000 ms` | **`401.7 ms`** | `397.4 / 402.4 ms` | `125` | `0` directs, `0` ICE/IC leaks (`S6/S3/S5 -> RE55 -> RE80`) |
| `rtr-serve` `GET /api/route` `FRA->MUC` | `> 45,000 ms` | **`289.5 ms`** | HTTP `200`, `ReplayManifest` | `333` | No fabricated quantiles (`p90_duration_min: null`) |

- Phase breakdown (`FRA->MUC flex`): `TimetableRtView::new = 0.01 ms`, `corridor = 12.3 ms` (was `77.3 ms`), `R1 = 0.5 ms`, `R3 = 14–21 ms` (was `2,101 ms`), `score_candidates (NoForecastSource) = 0.4 ms`.
- Notes on live 2026-12-22 data (`feed_timestamp = 1797935086`): `ICE 25` shows live `+4m`, `ICE 62` shows `+3m`, `ICE 40`/`ICE 11`/`ICE 41`/`ICE 22`/`ECE 20` were on-time/scheduled in that snapshot; `RE70` was not a direct `FRA->Basel` or `FRA->Stuttgart` run in the 10:00–13:00 window (only appeared as intermediate leg in `FRA->Basel` / `FRA->Stuttgart` transfers), and `added_trips=0`/`cancelled=0` in `realtime-free.pb`.
- Note on `Cargo.lock`: added `rtr-ingest` and `chrono-tz` strictly as `[dev-dependencies]` of `rtr-routing` (zero new external crates; resolved offline).

---

## Stage 3.2 — live-qa-fixes

- **Branch:** `feat/s3-live-qa-fixes` (from `origin/main` `a99fb9c`)
- **Ownership:** `crates/rtr-routing/src/raptor.rs`, `crates/rtr-routing/tests/regression_fixtures.rs`, and this section of `safe_rust_port_status.md`. No changes to `rtr-core`, `rtr-ingest`, `rtr-timetable`, `rtr-serve`, or `Cargo.lock`.

### Root Causes Reproduced & Fixed (Real DE `fv_free.zip + rv_free.zip + realtime-free.pb`, `2026-12-22`)
1. **CRITICAL — `8.36 GB` RSS explosion (reproduced `8,302.3 MB` after 10 queries; `+6,266 MB` on a single `Essen->Nürnberg t3` query):**
   - *Cause:* `FastLabel` was `136 B` (carrying unused-during-search `sched_*`, `rt_*`, delay, `rt_state`, and `track_changed` fields), and `insert_fast_label` / `trim_bag` never freed evicted slots from `scratch.nodes`. On `Essen->Nürnberg flex 3h t3`, Round 2 pushed **`5,546,801` nodes (`864.9 MB` capacity per thread × 8 `rayon` threads)** while only `210,704` (`3.8%`) were live! On `FRA->MUC flex 3h t2`, Round 1 pushed `367,594` nodes (`85.9 MB/thread`) while only `60,603` were live. On macOS `libmalloc`, large slabs remain resident after free, pinning RSS at the single-query peak.
   - *Fix:*
     - Shrunk `FastLabel` **`136 B → 56 B`** (`2.43×` smaller) by replacing `earliest_possible_arr_sec: i64` with non-negative `earliest_delta_sec: u32`, using `u16` stop positions (with checked `u16::try_from`), and materializing `sched_*`/`rt_*`/delays/`rt_state`/`track_changed` from `TimetableView` only for surviving `dest_labels` in `materialize_itinerary`.
     - Added per-round `free_list: Vec<u32>` slot recycling in `RaptorScratch` with `recycle_floor = scratch.nodes.len() as u32` at the start of each round. Only indices `>= recycle_floor` (guaranteed zero children) are recycled immediately on dominance eviction or `trim_bag`; Round-1 snapshot nodes remain immutable.
     - Added lossless per-`label_idx` dedup in `board_bags` (keeping smallest `ready_sec`) and exact same-train Pareto dominance inside `eligible_buf` (`dep_sched_sec >=`, `next_transfers <=`, `risk_upper_bound <=` for the exact same `(trip, board_pos, alight_pos, arr_sec)`).
2. **HIGH — Hub U-turn loops (`263/1605 = 16.4%` in live shadow; `780/3652 = 21.4%` overall and `244/340 = 71.8%` on `FRA->Basel` in repro):**
   - *Cause:* Leaving the origin cluster on an S-Bahn/RE leg and returning to another platform in the origin cluster (e.g. `S9 Frankfurt Hbf (tief) -> Frankfurt-Niederrad -> RE70 -> Frankfurt(Main)Hbf -> ICE 12`) departed earlier and arrived at the same time as the direct ICE, escaping `label_dominates` due to `risk_slack_sec`.
   - *Fix:* Precomputed dense `stop_clusters: Vec<u32>` once per query (`build_stop_cluster_map`) and added O(1)/depth-bounded `visited_cluster` + `visited_ancestor_cluster` checks:
     - Disallow Round-1 transit hops staying inside `origin_cluster` (unless `is_dest`).
     - Disallow Round `r >= 1` transit legs (and stay-seated continuations) returning to `origin_cluster`, hopping intra-cluster (`target_cluster == board_cluster`), or revisiting any ancestor cluster.
     - Disallow footpath walk-backs into `origin_cluster`, previously visited ancestor clusters, or `dest_access_map`.
     - Preserves stay-seated `block_id` continuations and inter-level transfers at intermediate hubs (`A -> B(tief) -> [inter-level] -> B(surface) -> C`).
   - *Regression test:* Added `fixture8_no_hub_uturn_loop_preserves_inter_level_and_stay_seated` reproducing `S9 -> RE3 -> ICE 41` and asserting zero cluster loops, direct `ICE 41` present, intermediate inter-level `RE55 -> RE80` preserved, and stay-seated `RE55 -> RB80` (`transfers == 0`) preserved.
3. **MEDIUM — Tail latency (`Essen->Nürnberg t3` `2,790.5 ms` / live `4,656.9 ms`, `Düsseldorf->Köln t3` `846.8 ms` / live `2,538.4 ms`, `FRA->MUC t3` `3,314.2 ms`):**
   - *Cause:* Same root cause as RSS explosion (`5.5M` dead `FastLabel` writes + `128`-element bag churn + U-turn frontier fanout + undeduped `eligible_buf`).
   - *Fix:* Eliminated via fixes 1 & 2 above; `t2` queries are now `67.7–89.8 ms` and `t3` queries are `141.2–247.9 ms` (all well under `350 ms`).

### Before / After Real-DE Release Benchmarks (`RTR_GTFS_DIR` + `RTR_RT_FILE`, `10:00–13:00` Berlin, `2026-12-22`)

| OD / Mode | Before (`a99fb9c`) | After (median, `n=5`) | Min / Max | Itins | U-turns (Before → After) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `FRA->MUC flex` (`t2`) | `311.0 ms` (`+212 MB`) | **`89.8 ms`** (`3.5×`) | `84.2 / 105.8 ms` | `399` | `91/393 → 0/399` |
| `Essen->Nürnberg flex` (`t2`) | `189.6 ms` (`+536 MB`) | **`71.9 ms`** (`2.6×`) | `69.4 / 81.7 ms` | `113` | `63/499 → 0/113` |
| `Düsseldorf->Köln flex` (`t2`) | `161.1 ms` | **`70.5 ms`** (`2.3×`) | `65.6 / 82.1 ms` | `345` | `0/315 → 0/345` |
| `HAM->MUC flex` (`t2`) | `287.8 ms` | **`67.7 ms`** (`4.3×`) | `65.3 / 80.2 ms` | `119` | `57/345 → 0/119` |
| `FRA->Basel flex` (`t2`) | `275.9 ms` | **`73.3 ms`** (`3.8×`) | `66.0 / 74.5 ms` | `96` | `244/340 (71.8%) → 0/96` |
| `FRA->Stuttgart flex` (`t2`) | `274.6 ms` | **`69.7 ms`** (`3.9×`) | `60.2 / 83.0 ms` | `147` | `168/408 (41.2%) → 0/147` |
| `FRA->MUC regional` (`t2`) | `424.8 ms` | **`78.7 ms`** (`5.4×`) | `76.9 / 80.8 ms` | `83` | `0/125 → 0/83` |
| `Essen->Nürnberg flex` (`t3`) | `2,790.5 ms` (`+6,266 MB`) | **`247.9 ms`** (`11.3×`) | `241.6 / 265.7 ms` | `252` | `65/517 → 0/252` |
| `Düsseldorf->Köln flex` (`t3`) | `846.8 ms` | **`141.2 ms`** (`6.0×`) | `127.8 / 154.4 ms` | `345` | `0/315 → 0/345` |
| **Process RSS** (`45` queries incl. `t3`) | **`8,302.3 MB`** | **`706.6 MB`** (`11.7×` lower; `520.6 MB` after all `t2`) | — | — | **`780/3652 → 0`** |

- All directs preserved (`FRA->MUC`: 5 incl. `ICE 40/11/41/62`; `HAM->MUC`: 6 incl. `ICE 25(+4m)`; `FRA->Basel`: 4 incl. `ECE 20(+14m)/ICE 12`; `FRA->Stuttgart`: 4 incl. `ICE 62(+3m)/ICE 22`; `Essen->Nürnberg`: 5 incl. `ICE 40(+3m)/91(+3m)/41`; `Düsseldorf->Köln`: 36).
- Follow-up note (outside `rtr-routing` ownership): `rtr-ingest/src/gtfs_rt.rs::decode_gtfs_rt_into_overlay` currently has a `~147–190 MB` transient RSS spike per decode (largely from unconditionally building `build_signature_index(tt)` for all `43,647` trips even when `added_trips == 0`), while the live `RtOverlay` itself is only `~6.4 MB` (`1.2 MB` map + `5.2 MB` stop events). Skipping `build_signature_index` lazily on the first `ADDED`/`DUPLICATED` entity in a follow-up `rtr-ingest` change would drop post-RT steady RSS from `~344 MB` to `~190 MB`.

### Autonomous Engineering Decisions (`live-qa-fixes`)
1. **Materialize `sched_*`/`rt_*`/delays/`rt_state` lazily in `materialize_itinerary` instead of storing them in `FastLabel`.**
   - *Rationale:* Only ~100–400 surviving destination labels are materialized per query vs. millions of explored labels, shrinking `FastLabel` from `136 B` to `56 B` with zero extra latency and no loss of RT/scheduled type separation.
   - *Alternative considered:* Storing a side-table `Vec<LabelRtMeta>` — rejected because it keeps the same dead-slot overhead and cache misses.
2. **Per-round `free_list` with `recycle_floor` instead of global refcounting or arena compaction.**
   - *Rationale:* During round `r`, newly allocated nodes (`>= recycle_floor`) are provably childless, so recycling on eviction is O(1), safe, and keeps `nodes` bounded by live labels without touching immutable Round-1 snapshot entries.
   - *Alternative considered:* Copying live bags into a fresh arena after each round — rejected due to extra allocation/copying and parent-index remapping complexity.
3. **Dense cluster-index cycle check (`visited_cluster` + `visited_ancestor_cluster`) rather than tightening `risk_slack_sec`.**
   - *Rationale:* Eliminates 100% of hub U-turn loops (including `FRA->Basel` 71.8%) while keeping full `45 min` `ε`-slack safety margin for slower-but-safer direct options like `ICE 11`.

---

## Stage 3.3 — audit-fix-core-data

- **Branch:** `feat/audit-fix-core-data` (from `origin/main` `86c7e04`)
- **Ownership:** `crates/rtr-core/`, `crates/rtr-timetable/`, `crates/rtr-ingest/`, and this section of `safe_rust_port_status.md`. No changes to `rtr-routing`, `rtr-serve`, `rtr-ml`, `rtr-archive`, `bins/`, `engine/`, `services/`, or `Cargo.lock`.

### Audit 1 Findings Fixed (14/14)

#### HIGH
1. **`crates/rtr-ingest/src/gtfs.rs` + `time.rs` — bounded reads, streaming dir hash, single `ZipArchive`, zero-String `stop_times`:**
   - Added `read_bounded` using `take(max_bytes + 1)` returning `IngestError::InvalidZip` on oversize/zip-bomb entries (`MAX_ENTRY_BYTES = 1 GiB`, `MAX_ZIP_FILE_BYTES = 1 GiB`) across `ZipPath`, `Dir`, and `Zip` reads.
   - Stream-hashed directory files with `std::io::copy(&mut f, &mut hasher)` instead of buffering whole files into RAM.
   - Stored a single `ZipArchive<Cursor<Vec<u8>>>` in `FeedBackend::Zip` so the central directory is parsed once per archive rather than once per file.
   - Parsed `arrival_time`/`departure_time` directly into `Option<i64>` offsets via `parse_gtfs_time_sec` (reusing shared `resolve_gtfs_offset` in `time.rs`), eliminating two heap `String` allocations per stop-time row while preserving per-trip rejection on invalid timestamps.
   - Unit test: `read_bounded_rejects_oversized_zip_entry`.
2. **`crates/rtr-ingest/src/gtfs_rt.rs` — lazy `signature_index`:**
   - Changed `build_signature_index(tt)` to run lazily via `sig_index.get_or_insert_with(...)` only when an `ADDED`/`DUPLICATED` entity is encountered, eliminating the ~147–190 MB transient allocation on normal RT polls.
   - Unit test: `normal_feed_skips_signature_index_lazily` (asserts `0` builder invocations on a normal feed).
3. **`crates/rtr-timetable/src/station_search.rs` + `builder.rs` — `Bremen Hbf` ranking fix:**
   - Factored `((f64::from(deps) + 1.0).log10() * 700.0).round() as i32` into primary ranking score (`(match_score + hbf_bonus) * 10 + dep_bonus`) so a major hub (`e1:100h`, 615 deps, prefix match) outranks a tiny `<10`-dep exact-name duplicate (`e1:asjv`, 4 deps) without adding arbitrary cliffs (`exact` 100-dep still beats `starts` 1000-dep; `exact` 4-dep rural still beats `starts` 100-dep).
   - Preferred a `LocationKind::Station` member's display name in `builder.rs` when a stable anchor is a platform (without altering `ClusterId` identity or `pick_cluster_anchor`).
   - Unit test: `bremen_hbf_prefers_high_dep_hub_over_tiny_exact_match`.
4. **`crates/rtr-ingest/src/gtfs_rt.rs` — `ADDED`/`DUPLICATED` matching correctness:**
   - Derived scheduled origin departure as `e.time - i64::from(e.delay.unwrap_or(0))` and skipped/counted as `unmatched_entities` when absent instead of fabricating `fetched_ts`.
   - Shared `gtfs::classify_service_class_from_short_name` (`S` + ASCII digit, non-alphabetic boundary for `RE`/`RB`/`IRE`/`R`/etc.) so `infer_class_from_token` matches `gtfs.rs::classify_service_class`.
   - Indexed both `line.short_name` and `line.gtfs_id` (`route_id`) in `build_signature_index`.
   - Stored `Option<TripIdx>` in `SignatureIndex` so distinct-trip signature collisions become ambiguous (`None`) instead of silently overwriting; used `entry(...).or_insert(idx)` on `overlay.added_by_signature`.
   - Unit tests: `infer_class_matches_gtfs_rules`, `added_trip_uses_sched_dep_matches_route_id_and_skips_collisions`.

#### MEDIUM
5. **`crates/rtr-timetable/src/rt_overlay.rs` + `crates/rtr-ingest/src/health.rs` + `gtfs_rt.rs` — unavailable & explicit `NO_DATA` guards:**
   - Guarded `StopEventRt::rt_arr`/`rt_dep` with `if self.is_unavailable() { return None; }`.
   - Guarded `TripRt::event_at`, `TripRt::has_active_delay`, and `RtOverlay::arr_delay_sec`/`dep_delay_sec` with `tr.state.is_unavailable()`.
   - Distinguished explicit `STU_REL_NO_DATA` from unreported stops: `gtfs_rt.rs` seeds unreported stops from `tu.delay` (leaving `stop_events` empty when `tu.stop_time_update` is empty) while writing explicit `StopEventRt::NO_DATA` for `STU_REL_NO_DATA`; `rt_overlay.rs` returns `None` / skips `ev.state == RealtimeState::NoData` instead of masking it with `trip_delay_sec`. Updated `unavailable_stop_event_does_not_fall_back_to_trip_delay` (old masking check at line 485) and verified unreported stops in `gtfs_rt.rs` and empty-`stop_events` `TripRt`.
   - Guarded `health.rs::update_from_overlay` with `if tr.state.is_unavailable() { continue; }` and `!ev.is_unavailable()`.
   - Follow-up note (outside ownership): `rtr-routing/src/rtr_timetable_adapter.rs:318` currently checks only `ev.is_unavailable()` when falling back to `trip_delay_sec`; it should also check `ev.state == RealtimeState::NoData` if explicit `STU_REL_NO_DATA` needs to suppress trip-level fallback on the routing adapter path.
6. **`crates/rtr-ingest/src/gtfs.rs` — blank `stop_timezone` fallback:**
   - Recorded only explicit valid `stop_timezone` entries in `stop_tzs` so blank values fall back to the serving route's `agency_timezone` (`rm.tz`) instead of the first agency in `agency.txt`.
   - Unit test: `blank_stop_tz_uses_route_agency_tz_and_empty_transfer_type_is_zero`.
7. **`crates/rtr-timetable/src/builder.rs` — parent-child star clustering docs:**
   - Documented the GTFS parent-child star membership exception clearly on `build_clusters`, union-find loop, and clique-diameter guard (preserving `2or8`/`1ok1` and `d57m`/`88lx` merges).
8. **`crates/rtr-timetable/src/builder.rs` — deterministic `#2`/`#3` collision suffixes:**
   - Looped `while !seen_*.insert(candidate)` appending `#2`, `#3`, ... on 3rd+ collisions for both `lines` (`seen_line_ids`) and `trips` (`seen_trip_id_date`).
   - Unit test: `third_line_and_trip_collision_gets_deterministic_hash_suffix`.

#### LOW
9. **`crates/rtr-core/src/ids.rs`:** Lowercased `feed` in `OperatorUid::parse` to match `from_parts` and `schema.py` (tested in `operator_uid_validates_namespace`).
10. **`crates/rtr-core/src/time.rs`:** Implemented custom `Deserialize` for `RealtimeState` via a mirror enum preserving the exact tagged JSON format while validating `Delayed(d >= 0)` and `Early(d <= 0)` (tested in `realtime_state_serde_validates_delay_signs`).
11. **`crates/rtr-timetable/src/station_search.rs`:** Added `"e<N>:<anchor>"` cluster ID lookup in `resolve_query_stops` (tested in `search_and_resolve_cluster_and_level` and `bremen_hbf_prefers_high_dep_hub_over_tiny_exact_match`).
12. **`crates/rtr-timetable/src/builder.rs`:** Updated stale comment on same-cluster same-level footpaths (no cap is enforced).
13. **`crates/rtr-ingest/src/gtfs.rs` + `health.rs` + `gtfs_rt.rs`:** Counted invalid UTF-8 `levels.csv` in `bad_level_rows`; propagated CSV errors in `parse_agencies` instead of `.flatten()`; treated blank `transfer_type` as `0` per GTFS spec (not `2`); added `HealthCounters::record_feed_payload_with_hash` so `gtfs_rt.rs` hashes raw protobuf bytes once (tested in `gtfs.rs`).
14. **`crates/rtr-core/src/schema.rs`:** Added duplicate-name, `checked_add` overflow, and non-overlap checks for non-empty sections in `RtrmManifest::validate`, plus `byte_offset + byte_len <= payload_len` bounds check in `RtrmHeader::verify_manifest_consistency` (updated existing fixture test + added negative/adjacent tests).

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — passed
- `cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` — passed
- `cargo test --workspace --locked` — `151` passed + `2` doc-tests (`153` total), `0` failed, `4` ignored (`rtr_archive: 2`, `rtr_cli: 24`, `rtr_core: 29`, `rtr_ingest: 10+6`, `rtr_ml: 11+3`, `rtr_routing: 11+5+9`, `rtr_serve: 0+9+20`, `rtr_timetable: 12`, doc-tests: `2`)
- `cargo check -p rtr --no-default-features --features edge --locked` — passed
- `cargo tree -p rtr --no-default-features --features edge -i zstd-sys --locked` — empty (`did not match any packages`)

## Stage 3.3 — audit-fix-ml-cli-infra

- **Branch:** `feat/audit-fix-ml-cli-infra` (from `origin/main` `86c7e04`)
- **Ownership:** `crates/rtr-ml/`, `crates/rtr-archive/`, `bins/rtr-cli/`, `.github/workflows/ci.yml`, `scripts/rtr_shadow_verify.py`, `pipeline/rtrm_v2/verify_parity.py`, and this section of `safe_rust_port_status.md`. `rtr-core`, `rtr-timetable`, `rtr-ingest`, `rtr-routing`, `rtr-serve`, `bins/rtr`, `rust-toolchain.toml`, `engine/`, and `services/` untouched.

### Audit Subagent 3 Fixes Landed (18/18)
**HIGH**
1. `bins/rtr-cli/src/sqlite.rs`: `assemble_overflow_payload` rejects `total_len > self.header.file_len` and caps initial `Vec::with_capacity` to `local.len().saturating_add(max_chunk.saturating_mul(4)).min(total_len)` (stops untrusted 64 MiB prealloc OOM).
2. `crates/rtr-archive/src/lib.rs`: `ZstdNdjsonCodec::decode` caps `Vec::with_capacity` to `hdr.row_count.min(raw.len() / 64 + 1)`.
3. `bins/rtr-cli/src/rtrm.rs`: `leak_check_bytes` parses manifest JSON as `serde_json::Value` and recursively scans every decoded object key and string value (closing JSON-escape bypasses like `\/Users\/`, `\u002fhome`, `commercial\u005fgated`) while redacting leaked keys from nested `location` strings.
4. `bins/rtr-cli/src/util.rs` + `rtrm.rs`: Added `write_secret_file` using `OpenOptionsExt::mode(0o600)` + `create_new(true)` on a PID/nonce sibling temp path before writing any secret bytes; removed post-rename `let _ = set_permissions`.

**MEDIUM**
5. `crates/rtr-ml/src/engine.rs`: Upgraded `LatestWinsTrigger` `requested_gen` and `in_flight` ops in `request`/`complete` to `Ordering::SeqCst` (fixes Dekker Store-Load lost-wakeup race); added 4-thread stress test.
6. `.github/workflows/ci.yml`: Removed `2>/dev/null` from edge `zstd-sys` guard, captured `cargo tree -p rtr --no-default-features --features edge --locked -e normal --prefix none`, and matched exact crate name via `awk '{print $1}' | grep -qx 'zstd-sys'` (so `cargo tree` failures abort CI and `zstd-sys vX.Y.Z` lines match accurately).
7. `crates/rtr-ml/src/engine.rs`: Switched `validate_inputs` to `checked_mul`, validated `prior_vec` length whenever `is_some()` (even when `!s.use_prior`), and validated `edge_src`/`edge_dst`/`trip_node_idx` bounds before tiled execution.
8. `crates/rtr-ml/src/engine.rs`: Preserved `NaN` in `moln_mean_f64`, `moln_cdf_f64`, and `moln_quantile_f64` (avoiding `NaN.max(1e-6)` / `NaN.clamp(0.0, 1.0)` swallowing).
9. `bins/rtr-cli/src/rtrm.rs`: Enforced `manifest_len % RTRM_ALIGNMENT == 0` in `parse_bundle`/`sign_bundle_bytes` and duplicate-name + sorted-span overlap checks in `validate_sections`.
10. `crates/rtr-ml/src/wal.rs`: Rejected out-of-order old hours before opening/writing any segment when `buckets.len() >= retention_hours && hr < buckets[0].hour_epoch` (no write-then-unlink).

**LOW**
11. `bins/rtr-cli/src/sqlite.rs`: Added `strip_sql_comments_and_literals` and identifier-token matching for `WITHOUT ROWID`, `PRIMARY KEY`, and `DESC`.
12. `crates/rtr-ml/src/simd.rs` + `engine.rs`: Handled `-inf`/`+inf` in `fast_silu`, initialized attention `mx` to `f32::NEG_INFINITY`, and guarded non-finite `n2` in factor norm clamping (max-abs rescaling on finite `f32` overflow, `NaN` preserved, `0.0` on literal `±inf`).
13. `crates/rtr-ml/src/container.rs`: Enforced `payload_len % RTRM_ALIGNMENT == 0` in `load_rtrm_v2_timed` (verified `export_rtrm_v2.py` and `pack_rtrm_v2` always pad payloads to 64 B).
14. `crates/rtr-archive/src/lib.rs` + `bins/rtr-cli/src/util.rs`: Allowlisted `fmt` chars in `write_bronze_inner` (`[A-Za-z0-9_-]{1,16}` after stripping leading `.`) and switched temp paths to PID/nonce-qualified `create_new(true)` with cleanup on error.
15. `bins/rtr-cli/src/ops.rs` + `replay.rs`: Flagged `no_feeds` and `future_skew:<feed_id>` (`last_fetched_ts > ref_now`) as unhealthy in `ops.rs`; required `!file_checks.is_empty()` for `all_files_verified` in `replay.rs`.
16. `bins/rtr-cli/src/eval.rs`: Guarded `!crps.is_finite()` in `crps_student_t` instead of clamping via `.max(0.0)`.
17. `scripts/rtr_shadow_verify.py`: Added `_NoRedirectHandler` to disable HTTP 3xx redirects (preventing redirects to `:8080`/`:8082`/`:8090`) and normalized `None`/numeric/string tuple elements before sorting.
18. `pipeline/rtrm_v2/verify_parity.py`: Created `ephemeral.seed` via `os.open(..., os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)`.

### Autonomous Engineering Decisions (`audit-fix-ml-cli-infra`)
1. **`HourlyWal::append` returns `Err(MlError::Wal(_))` on out-of-order expired hours instead of silently skipping.**
   - *Rationale:* Explicit failure prevents callers from receiving a misleading offset for a discarded record while still guaranteeing no segment file is created or unlinked.
2. **`cargo tree --prefix none` matched via `awk '{print $1}' | grep -qx 'zstd-sys'`.**
   - *Rationale:* `cargo tree --prefix none` prints `<crate> v<version>`, so bare `grep -qx 'zstd-sys'` would miss `zstd-sys v2.x`; matching the first whitespace field is exact and avoids substring false positives.
3. **Max-abs rescaling fallback for `f32` overflow in factor norm clamping (`engine.rs`).**
   - *Rationale:* Preserves exact unit-ball direction for large finite factor outputs while preserving `NaN` and returning finite `0.0` on literal `±inf`.
4. **Enforced `payload_len % RTRM_ALIGNMENT == 0` in `rtr-ml::container::load_rtrm_v2_timed`.**
   - *Rationale:* Both `pipeline/rtrm_v2/export_rtrm_v2.py` and `rtr-ml::container::pack_rtrm_v2` always pad payloads to 64 B; left `rtr-cli::rtrm::pack_bundle` unpadded to preserve its existing arbitrary-payload API.

## Stage 3.3 — audit-fix-route-serve

- **Branch:** `feat/audit-fix-route-serve` (rebased onto `origin/main` `cbc9824`)
- **Ownership:** `crates/rtr-routing/`, `crates/rtr-serve/`, `bins/rtr/`, and this section of `safe_rust_port_status.md`. `rtr-core`, `rtr-timetable`, `rtr-ingest`, `rtr-ml`, `rtr-archive`, `bins/rtr-cli`, `Cargo.lock`, `engine/`, and `services/` untouched.

### Audit Subagent 2 Fixes Landed (16/16 + coordinator follow-up #56)
**HIGH**
1. `crates/rtr-routing/src/corridor.rs`: Relaxed horizontal footpaths with `0.35` (`0.70 * 0.50` matching `WalkPace::Fast` and the `0.50` floor in `scale_intermediate_transfer_sec`) so backward corridor pruning is strictly admissible; added exhaustive relaxation and end-to-end `Fast` + `k=0.5` tests.
2. `crates/rtr-routing/src/raptor.rs`: Computed `rem_legs` from the round budget (`max_legs.saturating_sub(round + 1)` after alighting, `max_legs.saturating_sub(round)` before boarding) at all 4 sites instead of `max_transfers.saturating_sub(transfers)`; added stay-seated 3-leg chain regression test.

**MEDIUM**
3. `crates/rtr-routing/src/raptor.rs` + `meat.rs`: Stored unscaled `base_transfer_walk_before_sec` in `FastLabel` (keeping `FastLabel` at 56 B) and exposed it on `CandidateTransitLeg` (with `#[serde(default)]`); `materialize_itinerary` computes scaled `transfer_walk_before_sec`, while MC `walk_triangular_params_with_platform` uses `base_transfer_walk_before_sec` so `walk_pace` is applied once and `k_sweep_scale` never distorts MC scoring; added test.
4. `crates/rtr-routing/src/meat.rs`: Fixed dead `rt_floor_arr.min(leg_sched_arr_min - 15.0)` floor (now respects live `rt_arr` when present while preserving `-15 min` early MoLN recovery when `rt_arr` is `None`); on cancellation, set `cur_arr_min = cur_arr_min.max(cand.arr_sched / 60.0)` and `break` without double-penalizing `fc.p95_delay_min.max(30.0)` on top of `miss_penalty_min`; added both tests.
5. `crates/rtr-routing/src/raptor.rs`: Updated `visited_cluster` and `visited_ancestor_cluster` to also inspect each ancestor leg's boarding stop cluster via `view.trip_stop_at(node.trip, usize::from(node.board_pos))`, preventing inter-cluster footpath + leg chains from looping back into a previously boarded cluster; added test.
6. `crates/rtr-serve/src/readiness.rs` + `api.rs`: Added `assess_for_snapshot(state, Option<&WorldSnapshot>, now)` reusing cached `health.active_delayed_trips` (zero `overlay.trips` scan on HTTP requests); `/api/route` evaluates degradation flags against its captured `snapshot` (no second `world.snapshot()` skew). Updated `health_separates_active_from_cumulative_delayed_trips` to call `refresh_once` after advancing the clock.
7. `crates/rtr-serve/src/shadow.rs` + `api.rs`: Guarded `set_challenger`, `promote_challenger`, and `rollback` with `transition_lock: Mutex<()>` (keeping atomic `N-1` swap semantics; `rollback` logs rolled-back generation and returns `bool` consuming `N-1`); skipped shadow dispatch (and called `record_skipped_busy()`) when `route_gate.available_permits() == 0`; added test.
8. `crates/rtr-routing/src/raptor.rs`: Added bounded static `SCRATCH_POOL` (`OnceLock<Mutex<Vec<RaptorScratch>>>`, capped at `(2 * rayon::current_num_threads()).clamp(2, 16)`) with RAII `ScratchGuard` and `RaptorScratch::reset_for` to reuse scratch buffers across Round 1 and all K-sweep jobs; covered by repeated-query reuse assertion.

**LOW**
9. `crates/rtr-serve/src/refresh.rs`: Added `MAX_RT_FILE_BYTES` (64 MiB) metadata + `.take(MAX + 1)` cap and 3-attempt short torn-read retry (25 ms) on `FileRtSource::fetch`; added empty/oversized test.
10. `crates/rtr-serve/src/readiness.rs`: Aligned `degraded_reason` precedence strictly with docs (`missing_feed` → `model_checksum_failed` → `rt_frozen` → `forecast_stale`); added test.
11. `crates/rtr-serve/src/query.rs`: Treated trimmed-empty `?min_dep=` (and `?max_dep=`) identically to `None` for the 24 h vs 3 h default span; added test.
12. `crates/rtr-serve/src/admin.rs`: Compared fixed-length `rtr_core::sha256_bytes` digests in `constant_time_eq` (no early return on length mismatch); added test.
13. `crates/rtr-serve/src/server.rs`: Routed bare `/api` to `api::api_not_found` (404 JSON, never SPA `index.html`); asserted in `spa_is_served_when_dist_exists_and_absent_dist_never_fails_startup`.
14. `crates/rtr-serve/src/audit.rs`: Set `jsonl_sink = true` inside `drain()` only when opening the JSONL sink succeeds (not preemptively in `AuditBus::spawn`); added failing-open test (uses `handle.abort()` since `drain` holds a clone of `AuditBus`/`tx`).
15. `crates/rtr-routing/src/raptor.rs`: Added total-order `cmp_transit_keys` tie-breaker in `deduplicate_candidates` sort for cross-process determinism; added test.
16. `crates/rtr-routing/src/forecast.rs`: Marked future-dated `generated_at` (negative age or overflow) as `Degraded(DegradedReason::ForecastStale)`; added test.

**Follow-up (#56)**
17. `crates/rtr-routing/src/rtr_timetable_adapter.rs`: Guarded `trip_stop_rt` against `trip_state.is_unavailable()` and explicit `ev.state == RealtimeState::NoData` (matching `rt_overlay.rs:324-350`), preserving `trip_state` when the trip is cancelled/skipped and clearing delays.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — passed
- `cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` — passed (0 warnings)
- `cargo test --workspace --locked` — `181` passed + `2` doc-tests (`183` total), `0` failed, `4` ignored (`rtr_archive: 4`, `rtr_cli: 32`, `rtr_core: 29`, `rtr_ingest: 10+6`, `rtr_ml: 16+3`, `rtr_routing: 20+5+9` incl. 40-graph recall, `nigiri` oracle, §7 fixtures, `fixture8`, `rtr_serve: 1+12+22+0`, `rtr_timetable: 12`, doc-tests: `2`)
- `cargo check -p rtr --no-default-features --features edge --locked` — passed
- `cargo tree -p rtr --no-default-features --features edge --locked -e normal --prefix none` exact `zstd-sys` guard — passed (`OK: zstd-sys absent`)

### Autonomous Engineering Decisions (`audit-fix-route-serve`)
1. **Conservative `0.35` horizontal footpath relaxation in `corridor.rs`.**
   - *Rationale:* Matches `WalkPace::Fast` (`0.70`) × minimum `k_sweep_scale` clamp (`0.50`) without breaking `CorridorConfig` or `compute_backward_corridor_bound` signatures.
2. **Stored `base_transfer_walk_before_sec` in `FastLabel` instead of adding a second `u32` field.**
   - *Rationale:* Preserves `FastLabel`'s `56 B` cache-line footprint (retaining the `86c7e04` tail-latency win); `materialize_itinerary` computes scaled `transfer_walk_before_sec` once per surviving candidate.
3. **Preserved `ShadowForecastSlots::rollback(&self) -> bool` and `ShadowJob` signatures.**
   - *Rationale:* Keeps existing public API and test contract (`audit_shadow.rs:192` asserts `N-1` slot consumption) while guarding all transitions with `transition_lock: Mutex<()>` and checking `route_gate.available_permits() > 0` before dispatch in `api.rs`.
4. **Module-level bounded `SCRATCH_POOL` (`OnceLock<Mutex<Vec<RaptorScratch>>>`) in `raptor.rs`.**
   - *Rationale:* Reuses scratch buffers even for direct `discover_candidates` / `route_query` callers that do not pass `&RoutingPool`; capped at `(2 * rayon::current_num_threads()).clamp(2, 16)`.

---

## Stage 3.4 — station-search-fix

- **Branch:** `feat/s3-station-search-fix` (from `origin/main` `dc3adc7`)
- **Ownership:** `crates/rtr-timetable/src/station_search.rs`, `crates/rtr-timetable/src/builder.rs` (display-name selection ONLY — `ClusterId` / `anchor` untouched), and this section of `safe_rust_port_status.md`.

### Root Causes Fixed
1. **German rail token normalization & `S+U` / `U+S` prefix stripping (`station_search.rs`):**
   - `norm_station` now maps standalone tokens `hauptbahnhof` → `hbf`, `bahnhof` → `bf`, and `strasse` → `str` (after lowercasing, German umlaut/ß folding, and punctuation-to-space collapsing).
   - Added `strip_su_prefix` to strip leading standalone `s` / `u` transit-mode prefix tokens (`S+U Berlin Hauptbahnhof`, `U+S ...`, `S ...`, `U ...`) while preserving full-form matching for exact aliases and keeping trailing `s` tokens intact for autocomplete (e.g., `"Berlin S"` matches `"Berlin Spandau"`, not `"S+U Berlin Hauptbahnhof"`).
   - Fixes `"Berlin Hbf"`, `"Frankfurt Hbf"`, `"Hannover Hbf"`, `"Mainz Hbf"`, `"Dresden Hbf"`, `"Karlsruhe Hbf"`, `"Wiesbaden Hbf"`, `"Mannheim Hbf"`, and `"Bremen Hbf"` (`e1:100h` `"Bremen Hauptbahnhof"` 615 deps now beats `e1:asjv` `"Bremen Hbf"` 4 deps).
2. **Member stop name matching (`station_search.rs`):**
   - `search_hubs` now scores each cluster against `cluster.name` AND all unique normalized member stop names in `cluster.members` (reusing `seen_raw`/`seen_norms` scratch buffers to skip duplicate platform names cheaply), taking the best `(match_score + hbf_bonus)` before applying `log10(deps + 1) * 700.0` ranking.
   - Name matching runs before `cluster_departure_count` so non-matching clusters avoid scanning `routes_at_stop`.
3. **Generic anchor display-name refinement (`builder.rs`):**
   - Added `refine_generic_cluster_names` right after Step 5 (`stop_routes` CSR construction) when `is_generic_station_name(&cl.name)` is true (e.g., `"Hauptbahnhof"`, `"Hauptbahnhof (tief)"`, `"Hbf"`, `"S+U Hauptbahnhof"`, `"Bahnhof"` without a city/locality token).
   - Aggregates departures across served member stops sharing the exact non-generic name and selects the highest-departure name (tie-broken by preferring non-`(tief)/(oben)` then lexicographically smallest name).
   - Never alters `Cluster::id`, `Cluster::anchor`, `Cluster::members`, or `cluster_by_id`. Preserves specific parent names like `"Frankfurt (Main) Hauptbahnhof"` and `"München Hbf"` untouched.

### Autonomous Engineering Decisions (`station-search-fix`)
1. **Kept leading `s`/`u` inside `norm_station` and stripped via `strip_su_prefix` only during matching.**
   - *Rationale:* Preserves exact alias matching (`"S+U Berlin Hauptbahnhof"`) and prevents stripping single-token `"S"`/`"U"` or trailing autocomplete tokens (`"Berlin S"`).
2. **Aggregated departures by exact member stop name in `refine_generic_cluster_names`.**
   - *Rationale:* In multi-platform stations like Stuttgart Hbf (`16` surface stops all named `"Stuttgart Hbf"` plus a single `(tief)` stop), summing across identical member names selects `"Stuttgart Hbf"` over a single higher-volume `(tief)` platform while keeping selection deterministic and `HashMap`-order-independent.
3. **No live-server or real-GTFS run inside this worktree.**
   - *Rationale:* Local `data/raw` is absent in this worktree and live ports (`:8080`, `:8082`, `:8090`, `:8084`, `:8085`) are off-limits; all 3 live bug patterns are covered by deterministic unit tests.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy -p rtr-timetable --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test --workspace --locked` — **PASS** (`185` passed + `2` doc-tests = `187` total, `0` failed, `4` ignored: `rtr_archive: 4`, `rtr_cli: 32`, `rtr_core: 29`, `rtr_ingest: 10+6`, `rtr_ml: 16+3`, `rtr_routing: 20+5+9`, `rtr_serve: 1+12+22+0`, `rtr_timetable: 16`, doc-tests: `2`)

---

## Stage 3.5 — tief-edge-fix

- **Branch:** `feat/s3-tief-edge` (from `origin/main` `1891af6`)
- **Ownership:** `crates/rtr-timetable/src/builder.rs` and this section of `safe_rust_port_status.md`. `rtr-core`, `rtr-routing`, `rtr-ingest`, `rtr-serve`, and `station_search.rs` untouched.

### Root Cause Fixed (Live 26-Hub QA Tick 9/20)
- `Stuttgart Hbf` (`1rk4`, `48.78473, 9.183172`, `level_id=""`) and `Stuttgart Hbf (tief)` (`1uod`, `48.783386, 9.180225`, `level_id=""`) are **`262.6 m`** apart (beyond the `150.0 m` horizontal parent-station clique!).
- Without an explicit `InterLevelEdge` / `Footpath` connecting `1uod (tief)` ↔ `1rk4 (surface/oben)`, transfers at `Stuttgart Hbf (tief)` could not walk upstairs to `Stuttgart Hbf`.

### Changes (`crates/rtr-timetable/src/builder.rs`)
1. **Fallback `LevelTag::Tief` inference in Step 1 (`name_has_tief`):**
   - When `rs.level == LevelTag::Surface` (empty `level_id` / default) and `rs.name` contains `"tief"` as a standalone Unicode-alphanumeric word (e.g. `"(tief)"`, `" tief"`), infer `LevelTag::Tief`. Explicit non-default levels (`Oben`, `Other(_)`, `Tief`) and non-standalone substrings (e.g. `"Tiefenbach"`) remain untouched.
2. **Inferred bidirectional `tief <-> base` inter-level edges in Step 7 (`infer_tief_inter_level_edges`):**
   - Keeps horizontal cliques strictly `<= 150.0 m` and immutable `(epoch, anchor_id)` `ClusterId`s unchanged.
   - Identifies `Tief` clusters (anchor is `Tief`, cluster name has standalone `"tief"`, or all boardable members are `Tief`) and matches them against non-`Tief` clusters within `400.0 m` (`INTER_LEVEL_TIEF_MAX_DIST_M`, with a `0.005°` lat bounding box pre-filter) when their normalized base names intersect (`norm_station` folding `hauptbahnhof`↔`hbf`, `bahnhof`↔`bf`, `strasse`↔`str`, stripping standalone `"tief"`, optional `"oben"` on base clusters, and leading standalone `"s"`/`"u"` prefix tokens).
   - Connects `Tief` boardable stops directly to non-`Tief` boardable stops (falling back to all boardable members or cluster anchor when needed, e.g. `Tief` parent with blank-level children or `Station`-only clusters) with unscaled `walk_sec = max(180, ceil(dist_m / 1.2) + 60)` (`279 s` at `262.6 m`) and `step_free: true`.
   - Tracks existing `(from, to)` pairs so explicit `levels.csv` edges are never overwritten or duplicated, then sorts and dedups `inter_level` before Step 8 (`build_footpaths`), which emits `FootpathKind::InterLevel` edges and runs transitive Dijkstra closure.
3. **Unit tests added:**
   - `stuttgart_tief_and_surface_clusters_get_bidirectional_inter_level_edge`: exact `1rk4`/`1uod` coordinates (`262.6 m`), asserts distinct clusters (`e1:1rk4` != `e1:1uod`), `LevelTag::Tief` inference, bidirectional `InterLevelEdge` and `FootpathKind::InterLevel` with `walk_sec == 279` and `step_free == true`.
   - `stuttgart_parent_child_tief_edges_respect_bounds_names_and_explicit_overrides`: parent+child platforms get direct `InterLevel` edges without bloated `300 s` closure hops; explicit edge (`195 s`, `step_free: false`) preserved without overwrite; `> 400 m` (`far_tief`), mismatched name (`"Hauptbahnhof Nord"`), and `"Tiefenbach"` (stays `Surface`) receive no inferred inter-level edges.

### Autonomous Engineering Decisions (`tief-edge-fix`)
1. **Connected boardable stops directly rather than a single anchor-to-anchor bridge edge.**
   - *Rationale:* `build_footpaths` only emits same-cluster edges between boardable stops, and a single bridge pair would bloat transitive closure walks to `279 + 300 = 579 s` (or `879 s`) for sibling platforms. Direct edges keep the CSR closure size identical while keeping every `tief <-> oben` edge at `~279 s`.
2. **Filtered `tief_stops`/`tief_names` to `LevelTag::Tief` members when the cluster has at least one `Tief` boardable stop (symmetric with `base_stops`/`base_names`).**
   - *Rationale:* Prevents an unrelated surface bus stop merged into a `Tief` cluster within `150 m` from receiving bogus inter-level edges or causing false name matches, while falling back cleanly when a `Tief` parent has blank-level children.
3. **Kept `rtr-routing` untouched and noted origin-side follow-up:**
   - *Observation (outside ownership):* `rtr-routing/src/rtr_timetable_adapter.rs::cluster_access_stops` only yields stops in `cl.members`, and `rtr-routing/src/raptor.rs::run_round_1` does not expand cross-cluster footpaths from `origin_access` before boarding Round 1. Transfers *arriving* at `1uod` walk `1uod -> 1rk4` immediately via the new `FootpathKind::InterLevel` edge, whereas queries whose *origin* is directly `e1:1uod` would need a small `rtr-routing` follow-up (origin footpath expansion) to walk upstairs to `1rk4` before Round 1.

---

## Stage 4 — legacy-cleanup

- **Branch:** `feat/cleanup-legacy-v5-cpp` (rebased onto `origin/main` `ef50c07`)
- **Scope:** Tracked legacy removals (`git rm` only), `.github/workflows/ci.yml`, root `Cargo.toml`, `docs/LEGACY_APPROACHES.md`, active doc links (`README.md`, `deploy/README.md`), and this section of `safe_rust_port_status.md`. Zero edits to `crates/`, `bins/`, `deploy/Dockerfile.rtr`, `deploy/systemd/`, or `oracles/`.

### Tracked Files Removed (48 files, 42,225 deletions; recoverable via `git show 1891af6:<path>`)
1. `services/` (`26` files: `services/nigiri-gateway/` and `services/rtrm-cpu/`).
2. `engine/` (`13` files: `engine/{Cargo.toml,Cargo.lock,build.rs,src/*}`).
3. `deploy/Dockerfile.engine` (`1` file).
4. `pipeline/phase05/ort_bench/` (`4` files).
5. Confirmed-dead `v5` scripts (`4` files): `pipeline/cloud/nebius_run_v5.sh`, `pipeline/models/eval_v5_on_frozen_v4.py`, `pipeline/tests/test_features_v5_leakage.py`, `pipeline/tests/test_v5_live_parity.py`.

### Config & Doc Updates
- Created concise [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md) (`53` lines) documenting retired approaches, `git show 1891af6:<path>` recovery, M1 Max perf trade-off (`490 ms` C++ v3 vs `1,467.5 ms` / `1.12 GB` RSS pure-Rust `rtr-ml`), kept `v5` files, and untouched references.
- Removed `rust-engine-legacy` job from `.github/workflows/ci.yml` (`yaml.safe_load` verified; jobs: `rust-v2`, `web-app`, `python`).
- Updated root `Cargo.toml` `exclude = ["oracles/*"]` (dropping deleted `pipeline/phase05/ort_bench` and `engine`).
- Updated active doc references in `README.md` and `deploy/README.md` to point at `deploy/Dockerfile.rtr`, the v2 workspace, and `docs/LEGACY_APPROACHES.md`.

### Kept & Untouched (with Rationale)
- **Kept `v5`-named scripts (imported/invoked by non-`v5` code/tests):** `pipeline/build_snapshots_v5.py`, `pipeline/models/build_features_v5.py`, `pipeline/models/calibrate_v5_val.py`.
- **Untouched references:** `pipeline/rtrm_native.py` and `pipeline/tests/test_rtrm_native.py`, `deploy/Dockerfile.rtr` comment (line 2), `deploy/systemd/`, `crates/rtr-ml/src/{engine,simd}.rs` provenance comments, `.gitignore`, `DATA_LICENSES.md`, `docs/REALTIME_SETUP.md`, historical `docs/RESEARCH_REPORT.html`, and all untracked runtime/data dirs (`engine/target-shadow/`, `services/nigiri-gateway/{.pkg.lock,deps/}`, `docs/RESILIENT_RAIL_RESEARCH_REPORT*.html`).
- **Live services:** No live PIDs or protected ports touched.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test --workspace --locked` — **PASS** (`187` passed + `2` doc-tests = `189` total, `0` failed, `4` ignored: `rtr_archive: 4`, `rtr_cli: 32`, `rtr_core: 29`, `rtr_ingest: 10+6`, `rtr_ml: 16+3`, `rtr_routing: 20+5+9`, `rtr_serve: 1+12+22+0`, `rtr_timetable: 18`, doc-tests: `2`)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `cargo tree -p rtr --no-default-features --features edge --locked -e normal --prefix none` exact `zstd-sys` guard — **PASS** (`OK: zstd-sys absent from edge tree`)
- `yaml.safe_load('.github/workflows/ci.yml')` — **PASS** (`['rust-v2', 'web-app', 'python']`)
- Hygiene: `0` `/Users/` paths added; untracked runtime/report files confirmed intact on disk.

---

## Stage 3.5b — tief-origin

- **Branch:** `feat/s3-tief-origin` (rebased onto `origin/main` `2f90d17`)
- **Ownership / Files Changed:** `crates/rtr-routing/src/rtr_timetable_adapter.rs`, `crates/rtr-routing/src/raptor.rs` (minimal `origin_access` cluster aliasing in `build_stop_cluster_map`), `crates/rtr-routing/tests/regression_fixtures.rs`, and this section of `safe_rust_port_status.md`.

### Changes
1. **`crates/rtr-routing/src/rtr_timetable_adapter.rs::cluster_access_stops`:**
   - Preserves existing `cluster_served_stops(cidx)` output and `SameCluster` / same-level `access_sec = 0` invariant unchanged.
   - Scans every cluster member (`cl.members`, including unserved parent stations) for direct `inter_level_from(src)` edges and `footpaths_from(src)` edges with `FootpathKind::InterLevel` (ignoring non-`InterLevel` transfers/closures/proximity edges).
   - Filters targets to served stops (`!routes_at_stop(to).is_empty() || extra_stop_routes.contains_key(&to.0)`), inserts them with their exact unscaled `walk_sec` (and `step_free`), and takes `min` (tie-breaking `step_free |= edge.step_free`) if a stop is already present.
   - Enables both *originating* and *terminating* queries at `Stuttgart Hbf (tief)` (`e1:1uod`) to step upstairs to `Stuttgart Hbf` (`1rk4`, unscaled `279 s`) before Round 1 / after the final leg without shifting `dep_min`/`arr_min` or scaling `access_sec` under `WalkPace`.
2. **`crates/rtr-routing/src/raptor.rs::build_stop_cluster_map`:**
   - Aliases clusters of direct `origin_access` stops (e.g. `e1:1rk4` when originating at `e1:1uod`) to `origin_id` (`+5` lines + call site update + 1 unit-test arg).
   - *Rationale:* Without this alias, `fixture9` confirmed `route_query` still emitted `["S1", "MEX 12", "ICE 11"]` alongside direct `["ICE 11"]` because `e1:1rk4 != e1:1uod` and profile dominance (`slack_sec = 45 min`) does not prune equal-arrival higher-transfer detours.
   - Keeps `e1:1uod` and `e1:1rk4` distinct for all queries where neither is the origin (preserving intermediate inter-level transfers as in `fixture8`) and keeps `!is_dest` guards intact so direct trips `1uod -> 1rk4` still work.
3. **Tests added:**
   - `rtr_timetable_adapter::tests::cluster_access_keeps_same_level_zero_and_takes_min_inter_level`: verifies same-level `access_sec = 0` invariant, `min` selection across `inter_level_from` edges (`210 < 360`, `195 < 280`), `step_free` tie-breaking, and exclusion of non-`InterLevel` `GtfsTransfer` neighbors.
   - `regression_fixtures::fixture9_stuttgart_tief_origin_steps_up_inter_level_to_ice11_without_uturn`: exact `1rk4`/`1uod` coords (`262.6 m`), asserts distinct clusters, `cluster_access_stops(e1:1uod)` yields `1uod` (`0 s`, `Tief`) and `1rk4` (`279 s`, `Surface`, `step_free`), `WalkPace::Relaxed5` query from `e1:1uod` -> `aug1` boards `ICE 11` directly at `1rk4` (`origin_access_sec == 279`, `dep_min == 10:50`, `arr_min == 12:25`, `transfers == 0`) with zero `S1 -> MEX 12 -> ICE 11` U-turn; reverse query `aug1` -> `e1:1uod` arrives at `1rk4` with unscaled `dest_access_sec == 279` and exact `dep_min`/`arr_min`.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy -p rtr-routing --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test -p rtr-routing --locked` — **PASS** (`21` unit + `5` `recall_and_oracle` + `10` `regression_fixtures` = `36` passed, `0` failed, `1` ignored)

---

## Stage 5 — prod-ops-deploy

- **Branch:** `feat/prod-ops-deploy` (from `origin/main` `f3109b4`)
- **Ownership:** `deploy/`, `crates/rtr-routing/src/raptor.rs` (`SCRATCH_POOL` cap trim only), `docs/PROD_CUTOVER_RUNBOOK.md`, and this section of `safe_rust_port_status.md`. `crates/rtr-serve`, `crates/rtr-ingest`, `bins/rtr`, `Cargo.lock`, and untracked files untouched.

### Changes
1. **`deploy/systemd/` updated for pure safe-Rust v2 (`bins/rtr`):**
   - `rtr-engine.service`: switched `ExecStart` to `/opt/resilient-transit-router/target-v2/release/rtr --role monolith` with hardening (`NoNewPrivileges=true`, `PrivateTmp=true`, `ProtectSystem=strict`, `ProtectHome=true`, `ReadWritePaths=/opt/resilient-transit-router/data/live /opt/resilient-transit-router/data/archive`, `MemoryMax=3G`, `TimeoutStopSec=30`, `Restart=always`, `RestartSec=3`), non-secret defaults for `RTR_BIND`, `ADMIN_BIND`, `RTR_GTFS_DIR`, `RTR_RT_FILE`, `RTR_DATA_DIR`, `RTR_WEB_DIST`, `RTR_AUDIT_JSONL`, `RTR_WAL_DIR`, `RTR_ARCHIVE_DIR`, and `.env` documentation for `RTR_ADMIN_TOKEN`, `RTR_RTRM_BUNDLE`, `RTR_RTRM_PUBKEY`.
   - `rtr-healthcheck.service`: probes `http://127.0.0.1:8080/readyz` directly via `curl --noproxy 127.0.0.1` and fails non-zero (printing status + response body to stderr) on connection errors or any HTTP status `!= 200` (with systemd `%%` escaping).
   - `rtr-gtfs-update.service`: updated reload trigger to `POST http://127.0.0.1:8081/admin/reload`, forwarding `RTR_ADMIN_TOKEN` via env as `ADMIN_TOKEN` (never argv) so `scripts/update_gtfs.py` sends `Authorization: Bearer $RTR_ADMIN_TOKEN` and preserves automatic zip rollback on non-2xx.
   - `rtr-sidecar.service`: marked `# DEPRECATED — DO NOT ENABLE FOR v2` (retired in favor of pure safe-Rust monolith) while documenting the `--role control` / slim `--no-default-features --features edge` split.
2. **`deploy/.env.example` & `deploy/README.md`:** complete secret-free v2 env template (noting `RTR_ADMIN_TOKEN` required on non-loopback `ADMIN_BIND`), build commands (monolith, `rtr-cli`, slim `edge`), `rtr-cli` ops commands, Prometheus `/metrics` scrape config, systemd install, and rollback.
3. **`docs/PROD_CUTOVER_RUNBOOK.md`:** concise zero-downtime `:8080` cutover checklist (build, `.rtrm` v2 verify + leak-check, `:8084`/`:8085` side-by-side without `--allow-no-forecast`, `web-app/dist` + `/readyz` + `/metrics`, atomic `cloudflared`/Caddy swap, 72h soak gates, instant rollback, post-cutover cleanup) plus explicit external/operator items (online GH Actions `1.95.0` run, digest-pinned GHCR oracle images, optional Linux `x86_64` AVX-512 `rtr-ml` benchmark).
4. **`crates/rtr-routing/src/raptor.rs` (`SCRATCH_POOL` cap trim):** changed `max_pooled` from `(2 * rayon::current_num_threads()).clamp(2, 16)` to `rayon::current_num_threads().clamp(1, 8)` (plus matching assertion in `stay_seated_chain_keeps_round_budget_recovery_margin_and_reuses_scratch_pool`), halving warm idle scratch RSS while retaining full 1-scratch-per-thread concurrency for `t=8`.

### Autonomous Engineering Decisions (`prod-ops-deploy`)
1. **Forwarded `RTR_ADMIN_TOKEN` into `ADMIN_TOKEN` via `env sh -c` in `rtr-gtfs-update.service`.**
   - *Rationale:* `scripts/update_gtfs.py` (outside ownership) reads `ADMIN_TOKEN` and rolls back swapped GTFS zips if reload returns non-2xx. Passing via environment keeps the token out of `/proc/PID/cmdline` and preserves rollback safety.
   - *Alternative considered:* Calling `curl -H "Authorization: Bearer ${RTR_ADMIN_TOKEN}"` in `ExecStartPost` — rejected because it leaks the token in process argv and bypasses `update_gtfs.py` zip rollback.
2. **Kept `deploy/systemd/rtr-sidecar.service` with prominent deprecation header rather than deleting.**
   - *Rationale:* Preserves clean disable/rollback visibility while documenting the pure safe-Rust monolith replacement and `rtr-edge` split.
3. **Probed `/readyz` via `curl --noproxy 127.0.0.1` + exact `"200"` check with `%%` systemd escaping.**
   - *Rationale:* Zero temp files, avoids proxy interception, catches `3xx`/`4xx`/`5xx`, and prints the full `/readyz` JSON payload to `journald` on failure.

---

## Stage 5 — prod-http-ingest

- **Branch:** `feat/prod-http-ingest` (rebased onto `origin/main` `838dcc5`)
- **Ownership / Files Changed:** `crates/rtr-ingest/Cargo.toml`, `crates/rtr-ingest/src/lib.rs`, `crates/rtr-ingest/src/http.rs`, `Cargo.lock`, and this section of `safe_rust_port_status.md`.

### Changes
1. **Feature-gated `http` module (`crates/rtr-ingest/Cargo.toml`, `src/lib.rs`):**
   - Added optional `http = ["dep:reqwest", "dep:serde", "dep:serde_json", "dep:tokio", "dep:url"]` feature (NOT in `default`), keeping `--no-default-features --features edge` slim and free of `reqwest`/`rustls`.
   - Uses `reqwest = { version = "0.12.28", default-features = false, features = ["rustls-tls"] }` (`rustls` + `ring` + `webpki-roots` only).
   - Crate- and module-level `#![forbid(unsafe_code)]`, `#![deny(clippy::indexing_slicing)]`, zero non-test `unwrap`/`expect`/`panic`.
2. **`HttpFeedConfig`, `HttpFetchOutcome`, `HttpCacheState`, `HttpFetchError`, `HttpConditionalFetcher` (`src/http.rs`):**
   - Production defaults: `connect_timeout = 10s`, `request_timeout = 30s`, `max_bytes = 64 MiB`, `max_retries = 3`, `base_backoff = 250ms`, `allow_http_loopback = true`.
   - Enforces HTTPS for all non-loopback targets (including every redirect hop via custom `RedirectPolicy`, max 10 hops). Allows plaintext `http://` only for loopback (`localhost`, IPv4 loopback, `::1`) when `allow_http_loopback = true`.
   - Sends `User-Agent`, `If-None-Match`, and `If-Modified-Since`; optionally persists `HttpCacheState` (`etag`, `last_modified`, `last_sha256_hex`) atomically (`create_new` PID/ts/nonce `.tmp -> sync_all -> rename`, removing `.tmp` on error).
   - Streams response bodies via `Response::chunk()` with hard `Content-Length` fast-fail and `max_bytes + 1` cap to reject oversize payloads (including chunked responses without `Content-Length`) before OOM.
   - Exponential backoff with SplitMix64-mixed jitter (no extra RNG crate) on `429`/`5xx` and transient network errors (`!is_redirect && !is_builder`), honoring numeric `Retry-After` seconds capped at `60s`.
   - Computes SHA-256 hex via `HealthCounters::payload_hash` on every `200` body so callers can pin `last_entity_change_ts` and detect frozen HTTP `200` feeds.
3. **`HttpGtfsFetcher` & `GtfsRefreshOutcome` (`src/http.rs`):**
   - Validates ZIP local-file header magic (`PK\x03\x04`) and completes `atomic_write_file` **before** committing cache headers or saving state (`fetch_checked` + `commit_body_state`), so neither corrupted `200` responses nor failed disk writes can poison `ETag` into a `304` loop.
   - Compares SHA-256 (and checks `output_path.exists()`) to return `Unchanged` without needless rewrite; writes new archives atomically via `tokio::task::spawn_blocking`.
4. **Tests (`src/http.rs`, ephemeral `127.0.0.1:0` `tokio` TCP HTTP server, zero external network):**
   - `200` body + SHA-256 + persisted ETag reload + `304 Not Modified` with `If-None-Match` and `If-Modified-Since`.
   - `500` retry/backoff -> `200`.
   - `429` with `Retry-After: 1` honored.
   - Oversize body rejected (both `Content-Length` and chunked transfer encoding without `Content-Length`).
   - Non-HTTPS non-loopback URL rejected even with `allow_http_loopback = true`; loopback HTTP rejected when `false`.
   - Identical HTTP `200` body produces identical SHA-256 and triggers `DegradedReason::RtFrozen` with `HealthCounters`.
   - `HttpGtfsFetcher` rejects non-zip payload without saving file/ETag, keeps ETag uncommitted when atomic disk write fails, atomically writes valid zip with zero leftover `.tmp` files, and returns `Unchanged` on identical SHA-256.
   - `Retry-After` parser caps numeric seconds at `60` and ignores HTTP-date values.

### Decisions & Alternatives
- **Standalone `HttpFetchError`:** Defined in `http.rs` rather than extending `IngestError` so default (non-`http`) builds keep their error enum unchanged.
- **`Response::chunk()` over `bytes_stream()`:** Avoids adding `reqwest/stream`, `futures-util`, and `tokio-util` features while giving exact chunk-by-chunk `max_bytes + 1` enforcement.
- **No `rand` dependency for jitter:** Used a SplitMix64 mixer over counter + subsec nanos + PID to avoid extra crate surface.
- **`PendingStateCommit` / `commit_body_state`:** Validates ZIP magic **and** waits for `atomic_write_file` to succeed before committing `ETag`/`Last-Modified`/`last_sha256_hex` to memory and disk.
- **Note on `Cargo.lock`:** `cargo` offline resolution added `reqwest 0.12.28` + `rustls`/`ring`/`webpki-roots` deps; zero `openssl`, `native-tls`, `libsqlite3-sys`, or `zstd-sys`.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy -p rtr-ingest --all-targets --features http --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test -p rtr-ingest --features http --locked` — **PASS** (`20` unit + `6` integration = `26` passed, `0` failed, `1` ignored)
- `cargo test -p rtr-ingest --locked` — **PASS** (`10` unit + `6` integration = `16` passed, `0` failed, `1` ignored)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `cargo tree -p rtr-ingest --features http --locked -e normal | grep -E "openssl|native-tls|libsqlite3-sys|zstd-sys"` — **PASS** (empty)
- `cargo tree -p rtr --no-default-features --features edge --locked -e normal | grep -E "openssl|native-tls|libsqlite3-sys|zstd-sys|reqwest"` — **PASS** (empty)

---

## Stage 5 — prod-ml-wire

- **Branch:** `feat/prod-ml-wire` (rebased onto `origin/main` `b7e4843`)
- **Ownership / Files Changed:** `crates/rtr-serve/` (`admin.rs`, `api.rs`, `error.rs`, `lib.rs`, `manifest.rs`, `query.rs`, `refresh.rs`, `reload.rs`, `server.rs`, `state.rs`, `world.rs`, `tests/http_api.rs`), `bins/rtr/src/` (`main.rs`, `control.rs`), and this section of `safe_rust_port_status.md`. Zero `Cargo.toml` / `Cargo.lock` edits.

### Changes
1. **`crates/rtr-serve` hardening, observability & SPA compatibility (zero new deps):**
   - **Real `calib_wal_offset`:** added `calib_wal_offset: AtomicU64` + accessors on `World`, stamped into every `ReplayManifest` (replacing hardcoded `0`).
   - **Prometheus `/metrics` on `ADMIN_BIND`:** pure safe Rust text exposition `0.0.4` exposing all 15 series (`rtr_route_requests_total`, `rtr_route_rejected_total`, `rtr_route_overloaded_total`, `rtr_active_delayed_trips`, `rtr_cumulative_delayed_trips`, `rtr_rt_entity_count`, `rtr_rt_matched_trips`, `rtr_rt_last_entity_change_ts`, `rtr_rt_failures_total`, `rtr_forecast_generation`, `rtr_forecast_age_sec`, `rtr_calib_wal_offset`, `rtr_audit_dropped_total`, `rtr_audit_written_total`, `rtr_ready`).
   - **Admin security & model/shadow control routes (`ADMIN_BIND` only):** `spawn_servers` refuses non-loopback `admin_bind` without non-empty `RTR_ADMIN_TOKEN` (`PermissionDenied`). Added `POST /admin/reload-model` (invokes optional `Arc<dyn ModelReloader>`; `501` if unconfigured, `500` on failed reload), `POST /admin/shadow-promote`, and `POST /admin/shadow-rollback` (`409` if no challenger / `N-1`).
   - **Security response headers** middleware on public router (`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`).
   - **Hooks (`rtr-serve` stays free of `rtr-ml`/`rtr-archive`/`zstd-sys`):** `ModelReloader`, `WorldUpdateObserver`, and `RtFrameObserver` (+ `refresh_once_with_observer`, `run_refresh_loop_with_observer`).
   - **`web-app` compatibility:** added `POST /api/rt/refresh` (`202 Accepted` + coalesced single-flight `refresh.trigger()`), `GET /api/trip` (real `Timetable` + `RtOverlay` + optional `ForecastSnapshot` trajectory, honest `400`/`404` JSON, zero fabricated forecasts), `GET /api/bottlenecks` (live per-cluster stats from `Timetable` + `RtOverlay`, honest `rho: 0.0`, honors `min_events`), legacy SPA field aliases on `GET /api/stations` (`id`, `gtfs_id`, `daily_departures`, `sub_hub_count`) alongside canonical `StationSuggestion` fields, and legacy query aliases on `GET /api/route` (`origin`, `destination`, `risk_profile`, `include_alternatives`, `miss_penalty`, `hub_walks`, `sim`, `deadline`, `walk_offset`) without weakening `QueryRequest` validation.
2. **`bins/rtr` `control` feature wiring (`bins/rtr/src/control.rs`, `#[cfg(feature = "control")]`) & graceful shutdown:**
   - CLI flags matching `deploy/systemd/rtr-engine.service`: `--rtrm-bundle` (`RTR_RTRM_BUNDLE`), `--rtrm-pubkey` (`RTR_RTRM_PUBKEY`), `--rtrm-challenger-bundle` (`RTR_RTRM_CHALLENGER_BUNDLE`), `--rtrm-challenger-pubkey` (`RTR_RTRM_CHALLENGER_PUBKEY`), `--wal-dir` (`RTR_WAL_DIR`), `--wal-retention-hours` (`RTR_WAL_RETENTION_HOURS`, `1..=168`, default `48`), `--archive-dir` (`RTR_ARCHIVE_DIR`).
   - Verifies `.rtrm` v2 bundles via `rtr_ml::load_rtrm_v2` (Ed25519 + CRC32C + SHA-256). On failure: logs error, sets `model_checksum_failed = true`, retains `N-1` pinned bundle on reload — never panics.
   - Dedicated single-flight inference worker thread (`rtr-ml-worker`) driven by `rtr_ml::LatestWinsTrigger` (separate from `RoutingPool`), building honest `RtrmInputs` (`x_mask = 0` for unavailable live features), running `RtrmEngine::forward_budgeted`, checking all outputs finite, converting Hurdle-MoLN outputs (`moln_mean_f64`, `moln_cdf_f64`, `moln_quantile_f64`) to `InMemoryForecastSource`, and publishing `ForecastSnapshot` (`champion` + optional `challenger`) with real `generated_at` and `bundle_sha256` so `/readyz` reaches `200` full mode without `--allow-no-forecast`.
   - Opens `rtr_ml::HourlyWal` when `--wal-dir` is set and propagates `last_offset` into `World::calib_wal_offset` on open, every append, and shutdown.
   - Spawns dedicated `rtr-bronze` writer thread fed by a bounded `sync_channel` (`try_send`, off routing & RT-decode hot paths) writing immutable `zstd` Bronze frames under `DELFI_RT_DEFAULT_LICENSE` (`CcBySa4`) on every payload-hash change.
   - Graceful `SIGTERM`/`SIGINT` shutdown: stops accepting & drains in-flight requests, aborts/joins refresh task, stops/joins inference worker, drains Bronze writer, closes/flushes `HourlyWal`, drops `AppState`, and flushes audit sink with timeout.
3. **Tests added:**
   - `crates/rtr-serve/tests/http_api.rs`: 6 new integration tests (`prometheus_metrics_exposes_all_required_series`, `spawn_servers_refuses_non_loopback_admin_bind_without_token`, `public_responses_include_security_headers`, `calib_wal_offset_propagates_into_replay_manifest`, `admin_reload_model_and_shadow_promote_rollback`, `spa_compat_rt_refresh_trip_bottlenecks_and_aliases`).
   - `bins/rtr/src/control.rs`: `control_loads_valid_rtrm_infers_ready_full_and_handles_bad_sig_wal_bronze` (ephemeral Ed25519 key + synthetic `.rtrm` v2 bundle -> verifies `/readyz` `200` full mode, `SettledAt` `HourlyWal` offset propagation, Bronze `.zst` frame flush, and corrupted-signature reload retaining `N-1` while setting `model_checksum_failed = true`).

### Decisions
- **Hook traits instead of crate coupling:** `ModelReloader`, `WorldUpdateObserver`, and `RtFrameObserver` live in `rtr-serve` so `edge` stays 100% free of `rtr-ml`, `rtr-archive`, and `zstd-sys` without extra feature matrices in `rtr-serve`.
- **Zero `Cargo.toml`/`Cargo.lock` edits:** reused existing workspace deps, a 6-line `encode_hex` helper, and `rtr_ml::parse_signing_key` in tests (no `hex`/`ed25519-dalek` added to `bins/rtr`).
- **Honest live SPA responses:** `/api/trip` returns `null` for `live_*` and `expected_*` when neither RT nor forecast data exists (zero fabricated predictions); `/api/bottlenecks` reports `rho: 0.0` (no fake archive history) and honors caller `min_events`; `/api/rt/refresh` returns `202` with coalesced trigger status.
- **No silent rollback flag clearing:** failed reload keeps `N-1` and sets `model_checksum_failed = true`; only a subsequent verified reload clears it.

### Verification (rebased onto `origin/main` `b7e4843`, `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy --workspace --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test --workspace --locked` — **PASS** (`rtr` 1, `rtr-archive` 4, `rtr-cli` 32, `rtr-core` 29, `rtr-ingest` 10+6 [1 ign], `rtr-ml` 16+3 [1 ign], `rtr-routing` 21+5+10 [1 ign], `rtr-serve` 1+12+28 [1 ign], `rtr-timetable` 18, doc-tests 2; total `198` passed, `0` failed, `4` ignored)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `cargo tree -p rtr --no-default-features --features edge --locked -e normal --prefix none | grep -qx 'zstd-sys.*'` — **PASS** (`OK: zstd-sys absent from edge tree`)

---

## Stage 5 — prod-wire-http-rt

- **Branch:** `feat/prod-wire-http-rt` (from `origin/main` `f816e69`)
- **Ownership / Files Changed:** `bins/rtr/Cargo.toml`, `bins/rtr/src/main.rs`, `bins/rtr/src/http_rt.rs`, `crates/rtr-serve/src/refresh.rs` (additive `RefreshTrigger::{record_run, record_failure}` only, `+12` lines), and this section of `safe_rust_port_status.md`. Zero `Cargo.lock` edits.

### Changes
1. **`bins/rtr/Cargo.toml`:** enabled `rtr-ingest/http` under `control` only, keeping `--no-default-features --features edge` 100% free of `reqwest`, `rtr-ml`, `rtr-archive`, `zstd-sys`, `openssl`, `native-tls`, and `libsqlite3-sys` (`Cargo.lock` unchanged).
2. **`bins/rtr/src/main.rs`:**
   - Added `#[cfg(feature = "control")]` CLI flags: `--rt-url <URL>` (`RTR_RT_URL`) and `--rt-etag-file <PATH>` (`RTR_RT_ETAG_FILE`).
   - Added `validate_rt_args` rejecting conflicting `--rt-url` + `--rt-file` and orphan `--rt-etag-file` without `--rt-url`.
   - Sets `ServeConfig::require_rt = args.rt_file.is_some() || rt_url.is_some()` and constructs `HttpRtSource` before `spawn_servers` so insecure non-loopback `http://` URLs fail fast at startup.
   - Logs redacted URL (`redact_url_for_log` strips userinfo, query string, and fragment so API keys never leak to logs).
3. **`bins/rtr/src/http_rt.rs` (`#[cfg(feature = "control")]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::indexing_slicing)]`, zero non-test `unwrap`/`expect`/`panic`):**
   - `HttpRtFrame` and `HttpRtSource` wrapping `rtr_ingest::HttpConditionalFetcher` + a lightweight current-thread Tokio runtime (calling `shutdown_background()` in `Drop` so dropping on a Tokio worker thread never panics).
   - `fetch_frame(&self) -> Result<Option<HttpRtFrame>, String>`: returns `Ok(None)` on `304 Not Modified`, `Ok(Some(HttpRtFrame { feed_id, bytes, sha256_hex, fetched_ts, etag, last_modified }))` on `200 OK`, and `Err(reason)` on failure after retries.
   - `refresh_http_once` & `run_http_refresh_loop`: on `304 Not Modified`, leaves existing `Arc<RtOverlay>`, `overlay_generation`, and `last_entity_change_ts` completely untouched (no re-decode, no `RefreshFailed`, no failure bump). On `200 OK`, decodes on `spawn_blocking`, reuses precomputed SHA-256 to detect changes (keeping `last_entity_change_ts` pinned to payload content hashes), invokes `RtFrameObserver` + `notify_world_updated` only when changed, and emits `AuditEvent::RefreshApplied`. On error, increments `refresh.failures` and emits `AuditEvent::RefreshFailed` while leaving the existing overlay intact.
4. **`crates/rtr-serve/src/refresh.rs` (minimal additive instrumentation):**
   - Added `RefreshTrigger::record_run(&self)` and `RefreshTrigger::record_failure(&self)` (`+12` lines, zero breaking changes, zero new deps) so `/admin/status` `refresh.{runs, failures}` and Prometheus `rtr_rt_failures_total` remain accurate when `--rt-url` is active.
5. **Tests added (`bins/rtr/src/`):**
   - `main.rs::tests::rt_arg_validation_rejects_conflicts_and_orphan_etag_file`.
   - `http_rt::tests::rejects_non_loopback_plaintext_http_and_redacts_secrets`.
   - `http_rt::tests::http_rt_sequence_200_304_500_backoff_200_and_persisted_etag`: ephemeral `127.0.0.1:0` server exercising `200` → `304 Not Modified` (verifying `If-None-Match` + `If-Modified-Since`, identical `Arc::ptr_eq`, pinned `last_entity_change_ts`, `failures == 0`) → `500` backoff retry → `200` (`v2`, updated ETag & observer) → exhausted `500` (`failures == 1`, overlay preserved) → fresh source reloading persisted `ETag` (`v2`) and receiving `304` on `spawn_blocking` → safe `drop` inside `#[tokio::test]` + `audit.stats().emitted == 3`.

### Decisions
- **Custom `refresh_http_once` / `run_http_refresh_loop` instead of squeezing `304` into `RtFrameSource::fetch -> Result<Vec<u8>, String>`:** `RtFrameSource` has no `Ok(None)` variant; returning empty bytes would break decoding and returning `Err` would spam `RefreshFailed` and `rtr_rt_failures_total` on every `304`. Keeping `RtFrameSource` unchanged and adding two 3-line counters on `RefreshTrigger` preserves exact `304` semantics and accurate Prometheus/admin metrics with minimal diff outside `bins/rtr/`.
- **Fail fast on `--rt-url` + `--rt-file` conflict:** rejecting ambiguity avoids silently ignoring an env var (`RTR_RT_FILE`) when enabling `--rt-url`.
- **`redact_url_for_log`:** prevents query-string API tokens in transit feed URLs from hitting logs.

### Verification (`CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=target-v2`)
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy -p rtr -p rtr-serve --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test -p rtr -p rtr-serve --locked` — **PASS** (`rtr` 4, `rtr-serve` 1+12+28 [1 ignored]; `45` passed, `0` failed, `1` ignored)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `cargo tree -p rtr --no-default-features --features edge --locked -e normal --prefix none | awk '{print $1}' | grep -E '^(zstd-sys|reqwest|rtr-ml|rtr-archive)$'` — **PASS** (empty)
- `cargo tree -p rtr --locked -e normal | grep -E 'openssl|native-tls|libsqlite3-sys'` — **PASS** (empty)

## Stage 5 — prod-ml-active-window

- **Branch:** `feat/prod-ml-active-window` (from `origin/main` `c79cace`)
- **Problem:** `bins/rtr/src/control.rs` (`build_inputs`) built live inference graphs over all trips in the 24h timetable (`43,647` trips / `~600k+` nodes / `~4.4M` padded axial-trip slots on real DE data), causing `O(n_trips * trip_len^2)` stalls (>70s CPU, `/readyz` stuck at `503`).
- **Fix (`bins/rtr/src/control.rs` only):**
  - Scoped `build_inputs` (taking `now: EpochSec` from `infer_snapshot`) to stop-times overlapping `[now - 1800, now + 4 * 3600]` using RT-adjusted effective arrival/departure times (`arr_delay_sec` / `dep_delay_sec`), preserving original stop positions for overlay lookups while tightly packing output slots `0..kept_len`.
  - Added `MAX_STOPS_PER_TRIP = 48` cap per trip so mega-trips cannot pad every other trip's axial attention matrix.
  - Added soft `MAX_LIVE_NODES = 131_072` guard prioritizing long-distance → delayed → soonest-departing trips (keeping admitted trips intact and computing `JourneyUidV2` only for admitted trips).
  - Preserved a clean fallback to all trips (still capped to `MAX_STOPS_PER_TRIP` and `MAX_LIVE_NODES`) when zero trips overlap `[now - 1800, now + 4 * 3600]` (for synthetic tests with fixed clocks outside trip timestamps).
  - Added `InferStats` and `tracing::info!(role, n_nodes, n_trips, trip_len, n_edges, elapsed_ms, gen, "forecast snapshot published")` plus `tracing::warn!` on `Ok(None)` and `Err` in `run_inference_worker`.
  - Added unit test `build_inputs_filters_window_caps_trip_len_and_keeps_delayed_trips` covering window exclusion, `MAX_STOPS_PER_TRIP` cap, RT-delayed trip inclusion, original-index delay alignment on partial overlap, priority ordering, and `max_live_nodes` soft cap.

## Stage 6 — fix-skip-cancels

- **Branch:** `feat/fix-skip-cancels` (from `origin/main` `d71f6e9`)
- **Problem:** Live DELFI-RT `realtime-free.pb` had `0` trip-level `CANCELED (3)` across `112,202` trips while carrying `21,112` stop-level `SKIPPED (1)` events. `/api/bottlenecks` already counted stop-level `is_unavailable()` in `cancel_rate`, but `POST /api/rt/refresh` (`canceled_trips`) and Prometheus `/metrics` only reflected trip-level `count_cancelled()`.
- **Changes:**
  - `crates/rtr-timetable/src/rt_overlay.rs`: added `RtOverlay::count_skipped_stop_events(&self) -> u64` and `RtOverlay::count_trips_with_skipped_stops(&self) -> u64` (excluding trip-level `RealtimeState::Cancelled` trips so they are not double-counted alongside `count_cancelled()`), plus unit test `counts_skipped_stop_events_and_excludes_cancelled_trips`.
  - `crates/rtr-serve/src/api.rs`: added `skipped_stop_events` and `trips_with_skipped_stops` to `POST /api/rt/refresh` JSON response from a single `state.world.overlay()` snapshot (keeping `canceled_trips` intact for backward compatibility).
  - `crates/rtr-serve/src/admin.rs`: exposed `rtr_skipped_stop_events` and `rtr_trips_with_skipped_stops` Prometheus gauges on `/metrics` and `skipped_stop_events` / `trips_with_skipped_stops` on `/admin/status` (each computed from a single `state.world.overlay()` snapshot).
  - `crates/rtr-serve/tests/http_api.rs`: added `rtr_skipped_stop_events` / `rtr_trips_with_skipped_stops` assertions in `prometheus_metrics_exposes_all_required_series` and added regression test `skipped_stops_surface_in_rt_refresh_metrics_status_and_bottlenecks` covering 2 `SKIPPED` stops on a non-cancelled trip, `/api/rt/refresh`, `/metrics`, `/admin/status`, `/api/bottlenecks` (`cancel_rate > 0.0`), and a trip-level `CANCELED (3)` trip confirming no double-counting.
- **Decisions:**
  - *Exclude `t.state == RealtimeState::Cancelled` in both `count_skipped_stop_events` and `count_trips_with_skipped_stops`:* matches `count_cancelled()` as a disjoint partition and matches `TripRt::event_at`, where trip-level `Cancelled` shadows per-stop events.
  - *Keep `canceled_trips` unchanged and do not modify `readiness.rs`:* preserves backward compatibility and keeps edits strictly within assigned ownership.
  - *Read `state.world.overlay()` once per handler:* prevents tearing between `canceled_trips`, `skipped_stop_events`, and `trips_with_skipped_stops` during concurrent RT swaps.

---

## Stage 6 — fix-live-ml-features

- **Branch:** `feat/fix-live-ml-features` (rebased onto latest `origin/main`)
- **Ownership / Files Changed:** `pipeline/rtrm_v2/export_rtrm_v2.py`, `bins/rtr/src/control.rs`, `bins/rtr/src/main.rs`, and this section of `safe_rust_port_status.md`. Zero edits to `crates/rtr-{core,timetable,serve,ml,archive}`, `Cargo.toml`, `Cargo.lock`, or untracked files.

### Changes Implemented
1. **Fix #1 — Embedded `scaler_stats` + Real Live Features + Exact Standardization:**
   - `pipeline/rtrm_v2/export_rtrm_v2.py`: loads `scaler_path` read-only (`torch.load(..., weights_only=False)`) when present in `--manifest`, cross-checks `x_mask_missing_is_one` polarity and tensor/col lengths, rounds floats to 7 significant digits (exact `f32` precision, compact JSON, non-finite mean/impute → `0.0`, non-finite/non-positive std → `1.0`), embeds `"scaler"` (`num_cols`, `mask_cols`, `mean`, `std`, `impute_vals`, `cat_vocab`, `x_mask_missing_is_one`) inside manifest JSON (64B space-padded, `allow_nan=False`, `<= 1 MiB` cap, zero `/Users/` paths).
   - `bins/rtr/src/control.rs`: parses optional `"scaler"` directly from the verified bundle's `header[128] || manifest_json` prefix via a strict zero-dependency JSON parser (`#![forbid(unsafe_code)]`, `#![deny(clippy::indexing_slicing)]`, zero `Cargo.toml`/`Cargo.lock` edits, zero `rtr-core`/`rtr-ml` edits). Populates real live `(Timetable, RtOverlay, now)` features by exact column name from `num_cols`: RT (`d_ris`, `asinh_d_ris`, `d_obs_upstream`, `d_obs_arr_last`, `d_obs_dep_last`, `d_obs_origin`, `d_obs_max_so_far`, `d_obs_min_so_far`, `d_obs_delta_3stops`, `v_delay`, `dwell_recovery_min`, `has_ris_snapshot`, `has_obs_upstream`, `is_platform_changed`, `is_canceled_ris` including stop-level `Skipped`, `n_stops_gained_delay`, `frac_stops_late`, `n_upstream_stops_canceled`, `skipped_stops_ahead`, `bypassed_sched_min`, `platform_changed_upstream`) and schedule/geometry/calendar/network (`h_arr_min`, `log1p_h_arr_min`, `h_arr_log1p`, `sqrt_h_arr_min`, `h_arr_clamped_210`, `h_over_210`, `elapsed_stops`, `stops_remaining`, `stops_to_terminus`, `is_terminus_stop`, `stop_seq`, `frac_done`, `tod_sin`, `tod_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `is_friday_pm`, `is_sunday_pm`, `lat`, `lon`, `dist_km`, `bearing`, `dwell_sched_min`, `is_regional`, `hub_n_platforms`, `hub_late_rate_at_tnow`, `hub_late_15m`, `hub_late_60m`, `hub_cancel_rate_60m`, `line_cancel_rate_60m`, `corridor_late_60m`). Respects `x_mask_missing_is_one` polarity explicitly, fills unavailable slots with `impute_vals[i]` (standardized, or `0.0` if missing/non-finite), clamps `(val - mean[i]) / std[i].max(1e-6)` to finite `[-20.0, 20.0]`, and maps `cat_idx` via embedded `cat_vocab`. Preserves legacy fallback when no `"scaler"` is embedded.
2. **Fix #2 — Multi-Batch Chunked Inference:**
   - Replaced single-batch cap with `MAX_BATCH_NODES = 131_072` and `MAX_LIVE_BATCHES = 3` (`~393k` nodes across 3 sequential batches merged into a single `InMemoryForecastSource` without increasing peak single-batch RAM).
   - Updated candidate sort priority to `!is_long_distance` → `!has_delay` → `!has_skip` → `earliest_eff_dep` → `tidx`.
3. **Fix #3 — CPU Isolation (`--ml-threads`):**
   - Added `--ml-threads` (`env = "RTR_ML_THREADS"`, default `0` = auto `(available_parallelism / 2).clamp(2, 4)`, yielding `4` threads on M1 Max).
   - Passed resolved count directly to `RtrmEngine::new(bundle, ml_threads)`, which executes `forward_budgeted` inside its dedicated `rtr-ml-{i}` `rayon::ThreadPool` (zero new deps, `edge` build unaffected).
4. **Fix #5 — Causal `SettlementTracker` → `HourlyWal` + Bronze Archive Retention:**
   - Added bounded `SettlementTracker` wired into `run_inference_worker`: records `>= 20m`-ahead champion forecasts and settles matured RT observations strictly via `SettledAt` (`hr <= cur_hour_epoch - 1`, `settle_lag >= 120s`, `lead >= 1200s`, skipping canceled/skipped stops), deduplicating `(juid, seq)`, updating `World::calib_wal_offset`, and logging errors without panicking.
   - Added `--archive-max-mb` (`RTR_ARCHIVE_MAX_MB`, default `2048`) and `--archive-retention-hours` (`RTR_ARCHIVE_RETENTION_HOURS`, default `48`) pruning oldest `.pb.zst` files strictly under `archive_dir/bronze` (skipping symlinks and verifying `starts_with(&bronze_root)`).

### Decisions
- **Zero-dependency strict JSON parser in `control.rs` instead of adding `serde_json` to `bins/rtr/Cargo.toml`:** preserves `Cargo.toml`/`Cargo.lock` untouched and stays inside owned files while verifying bounds and polarity strictly.
- **Pass `ml_threads` to `RtrmEngine::new` instead of wrapping a second `rayon::ThreadPool`:** `RtrmEngine` already isolates every `forward_budgeted` call inside its own named `rtr-ml-{i}` `rayon::ThreadPool`, avoiding nested pool overhead and keeping `Cargo.lock` untouched.
- **Settle residuals in `run_inference_worker` on world updates:** keeps RT ingest / HTTP refresh completely non-blocking and works whenever `--wal-dir` is enabled (even without `--archive-dir`).
- **Keep legacy fallback in `control.rs` when manifest omits `"scaler"`:** preserves backward compatibility with synthetic test bundles created by `pack_rtrm_v2`.

### Verification
- `cargo +stable fmt --all --check` — **PASS**
- `cargo +stable clippy -p rtr --all-targets --locked --ignore-rust-version -- -D warnings` — **PASS** (`0` warnings)
- `cargo test -p rtr --locked` — **PASS** (`10` passed, `0` failed, `0` ignored)
- `cargo check -p rtr --no-default-features --features edge --locked` — **PASS**
- `python3 -m py_compile pipeline/rtrm_v2/export_rtrm_v2.py` — **PASS**
- `pipeline/.venv/bin/python pipeline/rtrm_v2/self_check.py` + embedded scaler export check — **PASS** (`sections=57, nu=16.5000`; embedded scaler `bytes=35940`)
