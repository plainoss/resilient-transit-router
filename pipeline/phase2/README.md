# Phase 2A: Unified `.rtrm` DF-ST-GSN GPU Bake-Off

Prepares the isolated training, evaluation, ONNX opset-18 export, and Nebius GPU runner for the Phase 2A bake-off.

## Frozen Gate 0 Decisions
- **Hurdle-MoLN delay head**: right-censored analytic CRPS with `delta=-15m`, `T_max=240m`, `sigma_min=0.02`, exact Dirac spike at `0.0` (`half_w=0.0`).
- **Per-feed FiLM adapter**: zero-init (`gamma=0`, `beta=0`, `<10k` params) conditioned on `feed_id` + `floor_bias_indicator` (`0.0` init diff).
- **Dual-mode cancel head**: `z_can = z_intr + sigmoid(z_g) * z_feed` + `0.25 * BCE(z_intr)` auxiliary loss + Ph0.5 parity augmentations.
- **Factor & catch heads**: Student-`t` factor head `L_k in R^16` (`||L_k||_2 <= 0.98`, learned `nu in [3, 30]`) + pairwise `P(catch)` head.
- **ONNX export**: `dynamo=True`, opset 18, pluggable `--agg-mode {padded_reducemax,scatter_max,softcap_add}`. Never emits `index_reduce_` or `index_add_`. No CoreML or BF16-CPU.
- **Online causal recalibration**: strictly `>= 2-4h` settlement lag (`default=4.0h`) with pseudocount shrinkage `tau_eff=2000`.

## Cancel Auto-Fallback Rule (Gate G3)
If pure-neural cancel misses **either**:
- `cancel_obs_up_auc` within `0.005` of `lgb_prior` / `v7`, OR
- live cancel Brier `> 0.02188`,

then enable the single `cancel_lgbm.txt` fallback slot (`--cancel-lgbm-fallback <path>`).

## Local `$0` Smoke Test
```bash
python3 pipeline/phase2/train_rtrm_bakeoff.py \
  --arm scratch_l4 \
  --agg-mode scatter_max \
  --smoke-test \
  --export-onnx \
  --out-json .tmp/phase2a_smoke/smoke.json
```

## Cloud Runbook (Nebius `eu-south1` `gpu-rtx6000-a`)
- Rate: `$1.80/hr` | Hard cap: `$20.00` | Estimated bake-off spend: `~$11.80`
- Pre-stage `code_pipeline.tar.gz` (excluding `.env*`/secrets), `gnn_cache_v2/`, `features_v2/`, and `snapshots/` to R2 before booting the VM.
- Launch with exact cloud creation timestamp:
```bash
R2_PREFIX="r2:<bucket>/phase2a_rtrm" \
VM_CREATED_EPOCH="<cloud_created_at_epoch>" \
HOURLY_USD=1.80 SOFT_CAP_USD=20.00 \
bash pipeline/phase2/run_phase2a_gpu.sh
```
- Monitor `logs/telemetry.csv` (30s GPU/VRAM/RAM) and `logs/watchdog.log` (10-min `<20%` idle flag).
- Sync milestone JSONs back with resumable transfer:
```bash
rsync -a --partial -e "ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3" \
  <user>@<host>:~/rtr_phase2a/out/ ./data/processed/phase2a_out/
```

## Mandatory `0/0/0` Teardown Checklist
After syncing outputs back:
1. Delete the Nebius compute instance (`0` running/stopped VMs).
2. Delete all attached/boot/staging volumes and snapshots (`0` orphaned disks/snapshots).
3. Delete temporary R2 staging objects (`0` leftover staging objects) and verify local/remote `.rclone.conf` removed.
4. Re-query across all projects/regions in the account and confirm **`0` remaining billable resources**.
