# Stage 3 Live-Only Training Pipeline (`pipeline/phase2/`)

Active training, evaluation, cloud orchestration, and export pipeline for the pure-live `.rtrm` v2 delay/cancellation/transfer models consumed in-process by `bins/rtr` (`crates/rtr-ml`). Stage 2 prior-dependent bundles (`s2_l4_can_only`) are retired — see [`docs/LEGACY_APPROACHES.md`](../../docs/LEGACY_APPROACHES.md).

## Pipeline Files

| File | Role |
| :--- | :--- |
| [`live_only_schema_v1.json`](live_only_schema_v1.json) | Frozen feature & edge contract (`78` numeric / `26` mask / `3` categorical / `70` canonical owner tokens, directed `trip_next:1` edges, `x_mask` polarity `1=present, 0=missing`). Key substring-collision rules are aligned with `bins/rtr/src/control.rs`. |
| [`build_live_only_cache.py`](build_live_only_cache.py) | Builds isolated live-only feature parquets and GNN graph cache without LightGBM prior dependencies, mapping legacy IRIS tokens and GTFS `agency_name` strings to the 70-token `owner_vocab`. |
| [`train_rtrm_bakeoff.py`](train_rtrm_bakeoff.py) | Trains Hurdle-MoLN delay, cancellation, Student-`t` factor, and pairwise transfer-catch heads; includes `$0` `--smoke-test` mode. |
| [`run_stage3_live_cpu_prep.sh`](run_stage3_live_cpu_prep.sh) | Remote CPU prep runner (2024+2025 snapshots → live-only features/cache, cost-guarded with `VM_CREATED_EPOCH`, `--dry-run` supported). |
| [`run_stage3_live_gpu.sh`](run_stage3_live_gpu.sh) | Remote GPU training runner launching `s3_l4_live_only_v1` and `s3_l3_live_only_v1` concurrently when RAM permits (`--dry-run` supported). |
| [`../rtrm_v2/export_rtrm_v2.py`](../rtrm_v2/export_rtrm_v2.py) | Exports `.pt` checkpoints to 64-byte-aligned Ed25519-signed `.rtrm` v2 bundles with embedded scaler (`has_embedded_scaler=true`). |

## Stage 3 Test Metrics

| Model | Test CRPS | FV CRPS | Cancel AUC | Transfer AUC |
| :--- | ---: | ---: | ---: | ---: |
| **`s3_l4_live_only_v1`** *(recommended champion)* | **`1.87931`** | `3.60744` | **`0.90418`** | **`0.92582`** |
| `s3_l3_live_only_v1` | `1.88176` | `3.59781` | `0.90415` | `0.92467` |

In morning-rush live shadow A/B on DELFI feeds vs Stage 2 `s2_l4_can_only`, `s3_l4_live_only_v1.rtrm` (`13.5 MB`, `has_embedded_scaler=true`) reduced `owner_unk` from `80.1% → 2.0%` and feature imputation from `71.9% → 28.9%`.

## Quick Checks (Local, `$0`)

```bash
# Dry-run cloud runners
bash pipeline/phase2/run_stage3_live_cpu_prep.sh --dry-run
bash pipeline/phase2/run_stage3_live_gpu.sh --dry-run

# Smoke-test training loop
python3 pipeline/phase2/train_rtrm_bakeoff.py \
  --arm scratch_l4 \
  --agg-mode scatter_max \
  --smoke-test \
  --out-json .tmp/stage3_smoke/smoke.json
```

## Export & Verify `.rtrm` v2

After syncing checkpoints back with `rsync -a --partial` (and completing full VM/volume/staging teardown with `0` leftover billable resources), export with `pipeline/rtrm_v2/export_rtrm_v2.py` and verify before deployment:

```bash
./target-v2/release/rtr-cli rtrm verify \
  --input data/models/s3_l4_live_only_v1.rtrm \
  --pubkey-file data/models/s3_l4_live_only_v1.pub
./target-v2/release/rtr-cli rtrm leak-check \
  --input data/models/s3_l4_live_only_v1.rtrm
```
