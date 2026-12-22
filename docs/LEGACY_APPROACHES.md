# Legacy Approaches (Retired)

Superseded implementations were removed from the default branch after the pure safe-Rust v2 workspace (`crates/`, `bins/rtr`, `bins/rtr-cli`) reached functional and verification parity. Historical research reports (`docs/RESEARCH_REPORT.html`, `docs/RESILIENT_RAIL_RESEARCH_REPORT*.html`) are left untouched.

## Recovery

Every removed file remains in git history at commit `1891af6` (the last commit before cleanup):

```bash
# Inspect a removed file
git show 1891af6:<path>

# Restore a removed file or directory into the working tree
git checkout 1891af6 -- <path>
```

## What Was Tried & Retired

| Approach | Removed Paths | Why Retired / Replacement |
| :--- | :--- | :--- |
| **Monolithic Rust v1 (`engine/`)** | `engine/` (13 files), `deploy/Dockerfile.engine`, CI job `rust-engine-legacy` | Replaced by the 9-crate `#![forbid(unsafe_code)]` v2 workspace (`crates/`, `bins/rtr`, `bins/rtr-cli`) and `deploy/Dockerfile.rtr`. Salvaged GTFS, RTRP, MEAT, and Monte Carlo logic now lives under `crates/rtr-{timetable,routing}/`. |
| **C++23 `nigiri-gateway`** | `services/nigiri-gateway/` (21 files) | Production routing uses pure safe-Rust `crates/rtr-routing/`. Differential verification moved to the offline oracle image [`oracles/nigiri/Dockerfile`](../oracles/nigiri/Dockerfile) (never linked into `bins/rtr`). |
| **C++23 `rtrm-cpu`** | `services/rtrm-cpu/` (5 files) | Replaced by pure safe-Rust `crates/rtr-ml/` (`.rtrm` v2, Ed25519 + CRC32C, `t=1` vs `t=8` exact determinism `0.000e0`, zero C/C++ build dependency). |
| **ORT CPU / `QInt8` / `QUInt8` bench** | `pipeline/phase05/ort_bench/` (4 files) | Early ONNX Runtime benchmarking harness (Phase 0.5). Superseded by `crates/rtr-ml/`; dropped from root `Cargo.toml` `exclude`. |
| **Legacy `v5` MPS / Python scripts** | `pipeline/cloud/nebius_run_v5.sh`, `pipeline/models/eval_v5_on_frozen_v4.py`, `pipeline/tests/test_features_v5_leakage.py`, `pipeline/tests/test_v5_live_parity.py` | Dead `v5` runner, eval, and test scripts with no imports from kept Python modules/tests. |

## Performance Trade-Off Note (`rtrm-cpu` vs Pure-Rust `rtr-ml`)

Measured on M1 Max (`N=125,631 / E=868,492`, `t=8`, `--release`, synthetic graph inputs, real Stage 2 weights; see `safe_rust_port_status.md` Stage 2 — `ml`):

| Model | C++23 `rtrm-cpu` v3 (Accelerate/NEON) | Pure-Rust `crates/rtr-ml` | ORT CPU Reference |
| :--- | :--- | :--- | :--- |
| `s2_l3_lgb_prior` | **`490 ms`** (`1.49 GB` RSS) | `1,467.5 ms` median (`1.12 GB` RSS) | `3,689 ms` (`t=8`) / `6,881 ms` (`t=4`) |
| `s2_l4_can_only` | **`914 ms`** | `2,766.1 ms` median (`1.38 GB` RSS) | `14,100 ms` (`t=4`) |

- Pure-Rust `rtr-ml` is **`2.5–5.1×` faster than ORT** and uses **lower RSS** than C++23 v3 (`1.12 GB` vs `1.49 GB`), but remains **`3.0×` slower than C++23 v3** on M1 Max wall latency (Accelerate/NEON).
- Linux `x86_64` AVX-512 benchmarking was deferred (no paid cloud VMs run during cleanup).
- Future optimization paths if latency becomes critical: explicit `pulp` SIMD in `FactorizedEdgeGATv2` gather/softmax, hardware-accelerated SHA-256 (`sha2/asm` or `ring::digest`), and workspace buffer reuse across `forward()` calls.

## `v5`-Named Files Intentionally Kept

Three `v5`-named scripts were **not** removed because active non-`v5` code or tests still import or invoke them:

- `pipeline/build_snapshots_v5.py` — imported by `pipeline/rt_inference_daemon.py`, `pipeline/phase2/tests/test_sr_fallback.py`, and `pipeline/test_phase0c.py`; invoked by `nebius_run_v6.sh`, `nebius_run_v7_lean.sh`, and `pipeline/phase2/run_stage2_cpu_prep.sh`.
- `pipeline/models/build_features_v5.py` — imported by `pipeline/test_phase0c.py`; invoked by `nebius_run_v6.sh`, `nebius_run_v7_lean.sh`, and `pipeline/phase2/run_stage2_cpu_prep.sh`.
- `pipeline/models/calibrate_v5_val.py` — imported by `pipeline/tests/test_v7_wiring.py`; invoked by `nebius_run_v6.sh` and `nebius_run_v7_lean.sh`.

## Other Untouched References

- `pipeline/rtrm_native.py` and `pipeline/tests/test_rtrm_native.py` remain in place as optional ctypes bindings (tests skip cleanly when `librtrm_cpu` is absent).
- `deploy/systemd/` units and `deploy/Dockerfile.rtr` were left untouched during this cleanup.
- Comments in `crates/rtr-ml/src/{engine,simd}.rs` and Python docstrings referencing `engine/src/*` describe historical design provenance.
- Untracked local runtime directories (`engine/target-shadow/`, `services/nigiri-gateway/{.pkg.lock,deps/}`) and frozen data/model artifacts were left untouched.
