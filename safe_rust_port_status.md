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
