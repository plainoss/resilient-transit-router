# Legacy Approaches (Retired)

Superseded implementations were removed from the default branch once the pure safe-Rust v2 workspace (`crates/`, `bins/rtr`, `bins/rtr-cli`) and Stage 3 live-only `.rtrm` v2 model reached parity.

## Recovery

Every removed file remains in git history at the commits immediately preceding each cleanup batch:

```bash
# Batch 1 (engine/, services/, ort_bench/, v5 scripts)
git show 1891af6:<path>
git checkout 1891af6 -- <path>

# Batch 2 (legacy pipeline/ v1-v4/iter1-9/phase05/stage2/sidecar, web/, rtr-sidecar.service, legacy docs/scripts)
git show f0fbbd1:<path>
git checkout f0fbbd1 -- <path>
```

## Retired Implementations & Models

| Approach / Batch | Removed Paths | Why Retired / Replacement |
| :--- | :--- | :--- |
| **Monolithic Rust v1 (`1891af6`)** | `engine/`, `deploy/Dockerfile.engine`, CI `rust-engine-legacy` | Replaced by the 9-crate `#![forbid(unsafe_code)]` v2 workspace (`crates/`, `bins/rtr`, `bins/rtr-cli`) and `deploy/Dockerfile.rtr`. |
| **C++23 `nigiri-gateway` (`1891af6`)** | `services/nigiri-gateway/` | Production routing uses pure safe-Rust `crates/rtr-routing/`; differential checks use offline [`oracles/nigiri/Dockerfile`](../oracles/nigiri/Dockerfile). |
| **C++23 `rtrm-cpu` (`1891af6`)** | `services/rtrm-cpu/` | Replaced by pure safe-Rust `crates/rtr-ml/` (`.rtrm` v2, Ed25519 + CRC32C, exact `t=1` vs `t=8` determinism, zero C/C++ deps). |
| **ORT CPU bench (`1891af6`)** | `pipeline/phase05/ort_bench/` | Phase 0.5 ONNX Runtime benchmark harness; superseded by `crates/rtr-ml/`. |
| **Legacy `v5` scripts (`1891af6`)** | `pipeline/cloud/nebius_run_v5.sh`, `pipeline/models/eval_v5_on_frozen_v4.py`, `pipeline/tests/test_{features_v5_leakage,v5_live_parity}.py` | Dead `v5` runner/eval/test scripts. |
| **Legacy Python pipeline & sidecar (`f0fbbd1`)** | Legacy `pipeline/` v1–v4 / iter1–9 / `phase05` / `stage2` / sidecar / `rt_inference_daemon.py` / `live_audit` / `openboards` / `strecken` | Replaced by in-process pure-Rust `bins/rtr` + `crates/rtr-ml/` and Stage 3 live-only training under [`pipeline/phase2/`](../pipeline/phase2/README.md). |
| **Legacy UI, unit & scripts (`f0fbbd1`)** | `web/`, `deploy/systemd/rtr-sidecar.service`, `scripts/{start_live_audit.sh,verify_e2e.py}` | Replaced by `web-app/` (React 19 SPA), `deploy/systemd/rtr-engine.service`, and `scripts/check_health.py` / `scripts/rtr_shadow_verify.py`. |
| **Superseded docs (`f0fbbd1`)** | `docs/upstream_nigiri_rfcs/`, `docs/{RESEARCH_REPORT.html,RTRP_SPEC.md,RELEASE_BUNDLE_LAYOUT.md,PHASE4_MULTIMODAL_PLAN.md}`, `safe_rust_port_status.md` | Superseded by `docs/RESILIENT_RAIL_RESEARCH_REPORT_V2.html`, `docs/REALTIME_SETUP.md`, and `docs/PROD_CUTOVER_RUNBOOK.md`. |
| **Stage 2 `s2_l4_can_only` model** | Bundle schema `197` num / `38` mask / `317` owner vocab | Required heavy historical priors/IRIS owner codes (`80.1%` `owner_unk` and `71.9%` imputation on live DELFI). Superseded by Stage 3 `s3_l4_live_only_v1` (`78/26/3/70`, `trip_next:1`). |

## Performance Trade-Off Note (`rtrm-cpu` vs Pure-Rust `rtr-ml`)

Measured on M1 Max (`N=125,631 / E=868,492`, `t=8`, `--release`, synthetic graph inputs, real Stage 2 weights):

| Model | C++23 `rtrm-cpu` v3 (Accelerate/NEON) | Pure-Rust `crates/rtr-ml` | ORT CPU Reference |
| :--- | :--- | :--- | :--- |
| `s2_l3_lgb_prior` | **`490 ms`** (`1.49 GB` RSS) | `1,467.5 ms` median (`1.12 GB` RSS) | `3,689 ms` (`t=8`) / `6,881 ms` (`t=4`) |
| `s2_l4_can_only` | **`914 ms`** | `2,766.1 ms` median (`1.38 GB` RSS) | `14,100 ms` (`t=4`) |

- Pure-Rust `rtr-ml` is **`2.5–5.1×` faster than ORT** with lower RSS than C++23 v3 (`1.12 GB` vs `1.49 GB`), while trading `3.0×` M1 Max wall latency for `#![forbid(unsafe_code)]`, zero C/C++ build dependencies, and exact multi-thread determinism.
