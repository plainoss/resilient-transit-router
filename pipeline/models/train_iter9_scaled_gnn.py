"""Overnight Phase E Step 2A: Iter 9 Scaled Het-ST-GATv2 (d=256, H=8, L=5, d_ff=512).

Trains ``HetSTGATv2(d_model=256, n_heads=8, n_layers=5, d_ff=512, n_prior_extra=9)``
(7,922,393 params) on Apple Silicon MPS over ``data/processed/gnn_cache_v2/`` anchored as a
residual delta over the unbiased 50/50 Iter 5 + Iter 6 priors:
  - Full 8-epoch Jul–Nov 18 curriculum (all 43 chunks every epoch, 0 IRIS-only epochs)
    with AdamW, linear warmup + cosine LR decay (2.5e-4 -> 1e-5), grad clipping, and
    EMA (decay=0.996).
  - Reuses memory-clean ``load_v2_store_with_priors`` (OOD clamping on both
    ``h_arr_log1p`` and ``log1p_h_arr_min`` <= 210, ``h_over_210 == 0``, mmap priors,
    2GB DuckDB cap, freeing ``store_train`` before Test scoring so peak RSS <= 18 GiB).
  - Validates EMA Val CRPS & Val Transfer Copula Brier every epoch, saving best EMA
    checkpoint ``data/processed/models/iter9/iter9_best_ema.pt``.
  - Strictly-on-Val calibration (regime/horizon blend + T, GroupKFold cancel cal,
    horizon Copula alpha(h) <= 1.0 with Brier objective + exact discrete inverse-CDF MC),
    exports all 21 float16 prediction files under ``data/processed/models/iter9/preds/``,
    and writes ``data/processed/benchmarks/iter9_results.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from pipeline.eval_harness import (
    HORIZON_BUCKETS,
    _transfer_slice_metrics,
    ece_10bin,
    roc_auc_score_fast,
)
from pipeline.models.build_gnn_graphs_v2 import (
    CACHE_V2_DIR,
    FEATURE_V2_FILES,
    PRIOR_EXTRA_COLS,
    SNAPSHOT_V2_FILES,
    configure_v2_paths,
)
from pipeline.models.common import (
    BENCH_DIR,
    BIN_CENTERS,
    MODELS_DIR,
    NUM_BINS,
    load_aligned_eval_datasets,
    make_pmf_bundle,
    score_and_save_model,
)
from pipeline.models.het_st_gat import (
    HetSTGATv2,
    collate_snapshot_batch,
    device_empty_cache,
    device_synchronize,
    load_scaler_stats,
    predict_split_from_cache,
    resolve_device,
)
from pipeline.models.train_iter3 import (
    compute_indep_pmf_transfer_probs_fast,
    tune_val_cancel_blend_and_cal,
    verify_edge_type_gradients,
)
from pipeline.models.train_iter7_gnn_v2 import (
    COPULA_HORIZON_NAMES,
    CompositeGNNv2Loss,
    ModelEMA,
    _apply_cancel_calibrator,
    _load_is_regional_col,
    _logit_np,
    _peak_rss_gib,
    _sigmoid_np,
    apply_posthoc_delay_blend_and_temp,
    build_val_multileg_chains_from_snapshots,
    build_val_transfer_pairs_from_snapshots,
    check_disk_budget,
    compute_discrete_copula_transfer_probs_mc,
    evaluate_sample_routes_discrete_copula,
    evaluate_val_checkpoint_v2,
    evaluate_val_multileg_joint_mc,
    get_device,
    inspect_edge_type_gates_v2,
    load_v2_store_with_priors,
    scale_factor_L_by_horizon,
    tune_horizon_copula_alpha_on_val,
    tune_val_posthoc_blend_and_temp,
)

ITER9_MODEL_DIR = MODELS_DIR / "iter9"
ITER9_PREDS_DIR = ITER9_MODEL_DIR / "preds"
ITER9_RESULTS_PATH = BENCH_DIR / "iter9_results.json"

ITER9_ARCH = {
    "d_model": 256,
    "n_heads": 8,
    "n_layers": 5,
    "d_ff": 512,
    "factor_dim": 16,
    "dropout": 0.1,
    "max_factor_norm": 0.98,
}
EXPECTED_ITER9_PARAMS = 7_922_393


def build_iter9_model(scaler: dict[str, Any]) -> HetSTGATv2:
    return HetSTGATv2(
        n_num_features=len(scaler["num_cols"]),
        n_mask_features=len(scaler["nullable_cols"]),
        n_cat_vocab=len(scaler["cat_vocab"]),
        n_owner_vocab=len(scaler["owner_vocab"]),
        d_model=ITER9_ARCH["d_model"],
        n_heads=ITER9_ARCH["n_heads"],
        n_layers=ITER9_ARCH["n_layers"],
        d_ff=ITER9_ARCH["d_ff"],
        factor_dim=ITER9_ARCH["factor_dim"],
        n_prior_extra=len(PRIOR_EXTRA_COLS),
        dropout=ITER9_ARCH["dropout"],
        max_factor_norm=ITER9_ARCH["max_factor_norm"],
    )


def run_smoke_test(
    cache_dir: Path = CACHE_V2_DIR,
    snaps_per_batch: int = 3,
    device_arg: str = "auto",
    modality_dropout_p: float = 0.0,
    variogram_weight: float = 0.0,
    transfer_brier_weight: float = 0.0,
) -> dict[str, Any]:
    """Verify d=256 L=5 CUDA/MPS forward/backward, EMA, Copula alpha=0 parity, and RSS <= 12 GiB."""
    t_all = time.time()
    device = resolve_device(device_arg)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(202)
    rng = np.random.default_rng(202)

    cm_path = cache_dir / "cache_manifest.json"
    if not cm_path.exists():
        cm_path = cache_dir / "manifest.json"
    with cm_path.open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    store_va = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=5000
    )
    assert len(val_tr_pairs["caught"]) > 1000

    model = build_iter9_model(scaler).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if len(scaler["num_cols"]) == 136:
        assert n_params == EXPECTED_ITER9_PARAMS, f"Expected {EXPECTED_ITER9_PARAMS:,} params, got {n_params:,}"

    from pipeline.models.het_st_gat import apply_v6_modality_dropout, resolve_modality_dropout_indices

    md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
    criterion = CompositeGNNv2Loss(
        variogram_weight=float(variogram_weight),
        transfer_brier_weight=float(transfer_brier_weight),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=2e-4)
    ema = ModelEMA(model, decay=0.996)

    ch_va0 = torch.load(cache_dir / cm["splits"]["val"]["chunks"][0]["file"], map_location="cpu", weights_only=True)
    model.eval()
    with torch.no_grad():
        bv0 = collate_snapshot_batch(ch_va0, [0, 1], store_va, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ov0 = model(
                bv0["x_num"], bv0["x_mask"], bv0["x_cat"], bv0["h_arr_min"],
                bv0["edge_index"], bv0["edge_attr"], bv0["prior_logits"], bv0["prior_logit_cancel"],
                prior_extra=bv0["prior_extra"],
            )
        assert torch.allclose(ov0["logits"].float(), bv0["prior_logits"].float(), atol=0.15)
        del bv0, ov0

    model.train()
    grad_report = None
    step_ms: list[float] = []
    n_va_snaps = int(ch_va0["n_snaps"])
    for step_i in range(10):
        s0 = (step_i * snaps_per_batch) % n_va_snaps
        sb = [min(n_va_snaps - 1, s0 + k) for k in range(snaps_per_batch)]
        batch = collate_snapshot_batch(ch_va0, sb, store_va, device=device)
        device_synchronize(device)
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        xn_in, xm_in = apply_v6_modality_dropout(
            batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=float(modality_dropout_p), training=True
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                xn_in, xm_in, batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"], batch["prior_logits"], batch["prior_logit_cancel"],
                prior_extra=batch["prior_extra"],
            )
            res = criterion(
                out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                sample_weight=None, pair_index=batch["pair_index"], training=True,
            )
        res["loss"].backward()
        assert torch.isfinite(res["loss"]).all()
        assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["L"]).all()
        l_norm_max = float(torch.linalg.vector_norm(out["L"].float(), dim=-1).max().item())
        assert l_norm_max <= 1.0, f"||L||_2 exceeded 1.0: {l_norm_max}"
        if (
            grad_report is None
            and batch["edge_index"]["overtaking_conflict"].shape[1] > 0
            and batch["edge_index"]["umlauf"].shape[1] > 0
        ):
            grad_report = verify_edge_type_gradients(model)
            for et, gi in grad_report.items():
                assert gi["sum_grad_norm"] > 0.0, f"Zero grad on {et}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)
        device_synchronize(device)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        del batch, out, res

    device_empty_cache(device)

    ema.apply_shadow(model)
    gate_report = inspect_edge_type_gates_v2(model, "val", store_va, device=device, cache_dir=cache_dir, n_snaps_sample=4)
    ema.restore(model)

    # Verify Exact Discrete Copula alpha=0 parity vs exact discrete convolution
    pmf_va = F.softmax(store_va.prior_logits, dim=-1).numpy()
    pcan_va = torch.sigmoid(store_va.prior_logit_cancel).numpy()
    u, v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    p_ind = compute_indep_pmf_transfer_probs_fast(
        pmf_va[u], pcan_va[u], pmf_va[v], pcan_va[v], val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"]
    )
    zero_L = np.zeros((len(pmf_va), 16), dtype=np.float32)
    p_mc0 = compute_discrete_copula_transfer_probs_mc(
        pmf_va[u], pcan_va[u], zero_L[u],
        pmf_va[v], pcan_va[v], zero_L[v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=4000, chunk_size=8192, seed=202,
    )
    br_ind = float(np.mean((p_ind - val_tr_pairs["caught"]) ** 2))
    br_mc0 = float(np.mean((p_mc0 - val_tr_pairs["caught"]) ** 2))
    parity_diff = abs(br_mc0 - br_ind)
    assert parity_diff < 0.0002, f"Parity check failed: {parity_diff}"

    syn_L = rng.normal(0.0, 0.5, size=(len(pmf_va), 16)).astype(np.float32)
    scaled_L = scale_factor_L_by_horizon(
        syn_L, store_va.h_arr_min.numpy(), {k: 1.3 for k in COPULA_HORIZON_NAMES}, max_norm=0.98
    )
    assert float(np.linalg.norm(scaled_L, axis=-1).max()) <= 0.98 + 1e-5

    del store_va, ch_va0, pmf_va, pcan_va, zero_L, syn_L, scaled_L
    gc.collect()
    device_empty_cache(device)

    store_sr_arr = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=cache_dir)
    store_sr_dep = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=cache_dir)
    sr_out = predict_split_from_cache(model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=cache_dir)
    n_sr = pq.ParquetFile(FEATURE_V2_FILES["sample_routes_test"]).metadata.num_rows
    assert sr_out["logits_arr"].shape == (n_sr, NUM_BINS) and sr_out["L_dep"].shape == (n_sr, 16)
    assert np.all(np.isfinite(sr_out["logits_arr"])) and np.all(np.isfinite(sr_out["L_dep"]))

    eval_con_sm = duckdb.connect(config={"memory_limit": "2000MB", "threads": "4"})
    try:
        eval_ds = load_aligned_eval_datasets(
            con=eval_con_sm,
            snap_dir=SNAPSHOT_V2_FILES["test"].parent,
            feat_dir=FEATURE_V2_FILES["test"].parent,
        )
    finally:
        eval_con_sm.close()
    sr_cop = evaluate_sample_routes_discrete_copula(
        eval_ds.sample_routes_test,
        sr_out["pmf_arr"], sr_out["p_cancel_arr"], sr_out["L_arr"],
        sr_out["pmf_dep"], sr_out["p_cancel_dep"], sr_out["L_dep"],
        device=device, n_draws=2000, seed=202,
    )
    assert sr_cop["metrics"]["n_itineraries"] == eval_ds.sample_routes_test["itinerary_id"].nunique()

    peak_rss = round(_peak_rss_gib(), 2)
    assert peak_rss <= 12.0, f"Smoke test peak RSS {peak_rss:.2f} GiB exceeded 12.0 GiB guardrail"

    summary = {
        "device": str(device),
        "n_params": n_params,
        "snaps_per_batch": snaps_per_batch,
        "median_ms_per_step_val_smoke": round(float(np.median(step_ms)), 2),
        "val_tr_pairs_smoke": int(len(val_tr_pairs["caught"])),
        "discrete_copula_alpha0_brier": round(br_mc0, 6),
        "exact_conv_brier": round(br_ind, 6),
        "parity_abs_diff": round(parity_diff, 6),
        "sr_smoke_joint_brier_ml": sr_cop["metrics"]["joint_itinerary_mc"]["missed_conn_brier_multileg"],
        "val_edge_gates": gate_report,
        "peak_rss_gib": peak_rss,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    print(f"[iter9][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def run_mem_bench(cache_dir: Path = CACHE_V2_DIR, snaps_per_batch: int = 3) -> float:
    """Benchmark full store_train + store_val + heaviest train chunk with d=256, L=5."""
    t0 = time.time()
    device = get_device()
    assert device.type == "mps"
    with (cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(cache_dir)

    store_val = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=cache_dir)
    store_train = load_v2_store_with_priors("train", scaler, "train_oof", include_targets=True, cache_dir=cache_dir)
    model = build_iter9_model(scaler).to(device)
    criterion = CompositeGNNv2Loss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=2e-4)
    ema = ModelEMA(model, decay=0.996)

    chunks = cm["splits"]["train"]["chunks"]
    heaviest_idx = max(range(len(chunks)), key=lambda i: int(chunks[i]["n_nodes"]))
    ch = torch.load(cache_dir / chunks[heaviest_idx]["file"], map_location="cpu", weights_only=True)
    n_snaps = int(ch["n_snaps"])
    # Pick top snapshots by node count
    np_ptr = ch["node_ptr"].numpy()
    sizes = np_ptr[1:] - np_ptr[:-1]
    top_snaps = np.argsort(-sizes)[: min(n_snaps, snaps_per_batch * 6)]

    model.train()
    step_ms = []
    for s0 in range(0, len(top_snaps), snaps_per_batch):
        sb = top_snaps[s0 : s0 + snaps_per_batch]
        batch = collate_snapshot_batch(ch, sb, store_train, device=device)
        device_synchronize(device)
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                batch["x_num"], batch["x_mask"], batch["x_cat"], batch["h_arr_min"],
                batch["edge_index"], batch["edge_attr"], batch["prior_logits"], batch["prior_logit_cancel"],
                prior_extra=batch["prior_extra"],
            )
            res = criterion(
                out, batch["y_delay"], batch["y_bin"], batch["y_canceled"],
                sample_weight=None, pair_index=batch["pair_index"], training=True,
            )
        res["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema.update(model)
        device_synchronize(device)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        del batch, out, res

    device_empty_cache(device)
    peak_rss = _peak_rss_gib()
    print(
        f"[iter9][mem-bench] snaps_per_batch={snaps_per_batch} heaviest_chunk={heaviest_idx} "
        f"median_step_ms={np.median(step_ms):.1f} peak_rss={peak_rss:.2f} GiB elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    del store_train, store_val, ch, model, optimizer, ema, criterion
    gc.collect()
    device_empty_cache(device)
    return peak_rss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-epochs", type=int, default=8, help="Epochs on full Jul-Nov18 chunks (default: 8)")
    parser.add_argument("--iris-epochs", type=int, default=0, help="Optional final epochs on Oct-Nov18 IRIS chunks (default: 0)")
    parser.add_argument("--max-train-min", type=float, default=110.0, help="Adaptive training time budget in minutes (default: 110)")
    parser.add_argument("--snaps-per-batch", type=int, default=3, help="Snapshots per MPS optimizer step (default: 3)")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Peak learning rate (default: 2.5e-4)")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Cosine minimum learning rate (default: 1e-5)")
    parser.add_argument("--weight-decay", type=float, default=2e-4, help="AdamW weight decay (default: 2e-4)")
    parser.add_argument("--warmup-frac", type=float, default=0.06, help="Linear warmup fraction (default: 0.06)")
    parser.add_argument("--ema-decay", type=float, default=0.996, help="EMA decay (default: 0.996)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip (default: 1.0)")
    parser.add_argument("--mc-draws", type=int, default=4000, help="Discrete Gaussian-Copula MC draws (default: 4000)")
    parser.add_argument("--seed", type=int, default=202, help="Random seed (default: 202)")
    parser.add_argument("--cache-dir", "--gnn-cache-dir", dest="cache_dir", type=Path, default=CACHE_V2_DIR)
    parser.add_argument("--feat-dir", "--features-dir", dest="feat_dir", type=Path, default=None, help="Optional features directory (e.g. features_v3, features_v4, features_v5)")
    parser.add_argument("--snap-dir", "--snapshots-dir", dest="snap_dir", type=Path, default=None, help="Optional snapshots directory (e.g. snapshots_v2, snapshots_v5)")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Optional feature manifest JSON path")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional models root directory (iter9 saved under <models_dir>/iter9)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output model directory (default: data/processed/models/iter9)")
    parser.add_argument("--results-path", type=Path, default=ITER9_RESULTS_PATH, help="Output benchmark JSON path (default: data/processed/benchmarks/iter9_results.json)")
    parser.add_argument("--rescore-ckpt", type=Path, default=None, help="Skip training and run Val cal + Test export/eval from ckpt")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Torch device (default: auto)")
    parser.add_argument("--modality-dropout-p", type=float, default=0.0, help="v6 modality dropout prob on message_codes & ris_vel (default: 0.0; v6 uses 0.5)")
    parser.add_argument("--variogram-weight", type=float, default=0.0, help="Variogram regularization weight on L_16 (v6 uses 0.12)")
    parser.add_argument("--transfer-brier-weight", type=float, default=0.0, help="Joint differentiable Transfer-Brier loss weight on L_16 (v6 uses 0.20)")
    parser.add_argument("--blocked-cv", action="store_true", help="Accepted for CLI consistency across cloud pipeline")
    parser.add_argument("--mem-bench", action="store_true", help="Benchmark full store_train peak RSS on heaviest chunk and exit")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast smoke test and exit")
    args = parser.parse_args()

    configure_v2_paths(
        feat_dir=args.feat_dir,
        manifest_path=args.manifest_path,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        snap_dir=args.snap_dir,
    )

    if args.smoke_test:
        run_smoke_test(
            cache_dir=args.cache_dir,
            snaps_per_batch=args.snaps_per_batch,
            device_arg=args.device,
            modality_dropout_p=float(args.modality_dropout_p),
            variogram_weight=float(args.variogram_weight),
            transfer_brier_weight=float(args.transfer_brier_weight),
        )
        return
    if args.mem_bench:
        run_mem_bench(cache_dir=args.cache_dir, snaps_per_batch=args.snaps_per_batch)
        return

    out_dir = args.out_dir if args.out_dir is not None else ((Path(args.models_dir) / "iter9") if args.models_dir is not None else ITER9_MODEL_DIR)
    preds_dir = out_dir / "preds"
    results_path = args.results_path

    t_all = time.time()
    free_gib = check_disk_budget()
    device = resolve_device(args.device)
    use_bf16 = device.type == "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    total_epochs = args.full_epochs + args.iris_epochs
    print(
        f"[iter9] Starting Scaled HetSTGATv2 (d=256, H=8, L=5, d_ff=512 | device={device}, "
        f"full_epochs={args.full_epochs}, iris_epochs={args.iris_epochs}, total={total_epochs}, "
        f"max_train_min={args.max_train_min}, snaps_per_batch={args.snaps_per_batch}, "
        f"lr={args.lr}->{args.min_lr}, ema_decay={args.ema_decay}, seed={args.seed}, "
        f"mc_draws={args.mc_draws}, free_disk={free_gib:.2f} GiB)",
        flush=True,
    )

    with (args.cache_dir / "cache_manifest.json").open("r", encoding="utf-8") as f:
        cm = json.load(f)
    scaler = load_scaler_stats(args.cache_dir)

    # 1. Load Val Store + Val Transfer Pairs
    t_load = time.time()
    store_val = load_v2_store_with_priors("val", scaler, "val", include_targets=True, cache_dir=args.cache_dir)
    val_is_reg = _load_is_regional_col("val")
    val_dates = (
        pq.read_table(SNAPSHOT_V2_FILES["val"], columns=["service_date"])["service_date"]
        .to_pandas()
        .astype(str)
        .to_numpy()
    )
    val_tr_pairs = build_val_transfer_pairs_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_buf_min=4.0, max_buf_min=35.0, min_transfer_min=6.0, max_pairs_per_bucket=50_000
    )

    # 2. Initialize HetSTGATv2(d=256, H=8, L=5, d_ff=512, n_prior_extra=9)
    model = build_iter9_model(scaler).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if len(scaler["num_cols"]) == 136:
        assert n_params == EXPECTED_ITER9_PARAMS, f"Expected {EXPECTED_ITER9_PARAMS:,} params, got {n_params:,}"
    else:
        print(f"[iter9] Scaled HetSTGATv2 initialized with {n_params:,} params ({len(scaler['num_cols'])} num cols)", flush=True)

    train_chunks = list(cm["splits"]["train"]["chunks"])
    all_indices = list(range(len(train_chunks)))
    oct_nov_indices = [i for i, c in enumerate(train_chunks) if c["min_t_now"] >= "2026-10-01"]
    if not oct_nov_indices and all_indices:
        oct_nov_indices = all_indices[-max(1, len(all_indices) // 4) :]
    edge_grad_report: dict[str, dict[str, float]] = {}

    if args.rescore_ckpt is not None:
        ckpt_loaded = torch.load(args.rescore_ckpt, map_location="cpu", weights_only=True)
        best_state = ckpt_loaded["state_dict"]
        best_epoch = int(ckpt_loaded.get("best_epoch", 0))
        history = list(ckpt_loaded.get("history", []))
        train_total_s = float(ckpt_loaded.get("train_seconds", 0.0))
        edge_grad_report = dict(ckpt_loaded.get("edge_grad_report", {}))
        print(
            f"[iter9][rescore] Loaded checkpoint {args.rescore_ckpt} (best_epoch={best_epoch}) | "
            f"val ({len(store_val.x_num):,} rows) in {time.time() - t_load:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )
    else:
        store_train = load_v2_store_with_priors(
            "train", scaler, "train_oof", include_targets=True, cache_dir=args.cache_dir
        )
        print(
            f"[iter9] Loaded train ({len(store_train.x_num):,} rows) & val ({len(store_val.x_num):,} rows, "
            f"{len(val_tr_pairs['caught']):,} val transfer pairs) "
            f"in {time.time() - t_load:.2f}s | peak_rss={_peak_rss_gib():.2f} GiB",
            flush=True,
        )

        from pipeline.models.het_st_gat import apply_v6_modality_dropout, resolve_modality_dropout_indices

        md_num_idx, md_mask_idx = resolve_modality_dropout_indices(scaler["num_cols"], scaler["nullable_cols"])
        criterion = CompositeGNNv2Loss(
            ce_weight=0.30,
            crps_weight=0.70,
            label_smoothing=0.02,
            cancel_weight=0.40,
            copula_weight=0.15,
            variogram_weight=float(args.variogram_weight),
            transfer_brier_weight=float(args.transfer_brier_weight),
            delta_reg_weight=5e-4,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        ema = ModelEMA(model, decay=args.ema_decay)

        print(
            f"[iter9] Chunks: {len(all_indices)} full Jul-Nov18, {len(oct_nov_indices)} Oct-Nov18 IRIS-era | params={n_params:,}",
            flush=True,
        )

        steps_full = sum(math.ceil(int(train_chunks[i]["n_snaps"]) / args.snaps_per_batch) for i in all_indices)
        steps_iris = sum(math.ceil(int(train_chunks[i]["n_snaps"]) / args.snaps_per_batch) for i in oct_nov_indices)
        total_steps = max(1, args.full_epochs * steps_full + args.iris_epochs * steps_iris)
        warmup_steps = max(1, int(round(args.warmup_frac * total_steps)))
        min_lr_ratio = float(args.min_lr) / max(1e-8, float(args.lr))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        # Epoch 0 baseline (prior-anchored init)
        ep0 = evaluate_val_checkpoint_v2(
            model, store_val, val_is_reg, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=2
        )
        best_val_crps = ep0["val_crps"]
        best_epoch = 0
        best_state = ema.state_dict_cpu()
        history: list[dict[str, Any]] = [
            {
                "epoch": 0,
                "era": "init",
                "val_crps": ep0["val_crps"],
                "val_fv_crps": ep0["val_fv_crps"],
                "val_rv_crps": ep0["val_rv_crps"],
                "val_logloss": ep0["val_logloss"],
                "val_cancel_brier": ep0["val_cancel_brier"],
                "val_tr_brier_copula": ep0["val_tr_brier_copula"],
                "val_tr_auc_copula": ep0["val_tr_auc_copula"],
                "eval_seconds": ep0["eval_seconds"],
                "peak_rss_gib": round(_peak_rss_gib(), 2),
            }
        ]
        print(
            f"[iter9][epoch 00 (init)] Val CRPS={ep0['val_crps']:.5f} (FV={ep0['val_fv_crps']:.5f}, RV={ep0['val_rv_crps']:.5f}) "
            f"LL={ep0['val_logloss']:.5f} CanBr={ep0['val_cancel_brier']:.6f} TrBrCop={ep0['val_tr_brier_copula']:.5f} "
            f"({ep0['eval_seconds']:.1f}s) rss={_peak_rss_gib():.2f}G",
            flush=True,
        )

        out_dir.mkdir(parents=True, exist_ok=True)

        # 3. Multi-Epoch MPS Training Loop with Time Cap
        t_train = time.time()
        max_train_sec = args.max_train_min * 60.0

        for ep in range(1, total_epochs + 1):
            elapsed_train = time.time() - t_train
            if elapsed_train > max_train_sec:
                print(
                    f"[iter9][time-cap] Reached {elapsed_train/60:.1f} min >= {args.max_train_min} min; stopping training cleanly.",
                    flush=True,
                )
                break

            era_label = "full_jul_nov" if ep <= args.full_epochs else "oct_nov_iris"
            chunk_pool = all_indices if ep <= args.full_epochs else oct_nov_indices
            steps_ep_expected = steps_full if ep <= args.full_epochs else steps_iris
            chunk_order = rng.permutation(chunk_pool)

            te = time.time()
            model.train()
            loss_tot_sum = loss_delay_sum = loss_can_sum = loss_cop_sum = loss_reg_sum = 0.0
            n_steps_ep = 0

            for c_idx in chunk_order:
                ch = torch.load(args.cache_dir / train_chunks[int(c_idx)]["file"], map_location="cpu", weights_only=True)
                n_snaps = int(ch["n_snaps"])
                snap_perm = rng.permutation(n_snaps)
                for s0 in range(0, n_snaps, args.snaps_per_batch):
                    sb = snap_perm[s0 : min(n_snaps, s0 + args.snaps_per_batch)]
                    batch = collate_snapshot_batch(ch, sb, store_train, device=device)

                    optimizer.zero_grad(set_to_none=True)
                    xn_in, xm_in = apply_v6_modality_dropout(
                        batch["x_num"], batch["x_mask"], md_num_idx, md_mask_idx, p=float(args.modality_dropout_p), training=True
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            xn_in,
                            xm_in,
                            batch["x_cat"],
                            batch["h_arr_min"],
                            batch["edge_index"],
                            batch["edge_attr"],
                            batch["prior_logits"],
                            batch["prior_logit_cancel"],
                            prior_extra=batch["prior_extra"],
                        )
                        res = criterion(
                            out,
                            batch["y_delay"],
                            batch["y_bin"],
                            batch["y_canceled"],
                            sample_weight=None,
                            pair_index=batch["pair_index"],
                            training=True,
                        )
                    loss = res["loss"]
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite training loss at epoch={ep}, step={n_steps_ep}: {loss.item()}")
                    loss.backward()
                    if (
                        not edge_grad_report
                        and batch["edge_index"]["overtaking_conflict"].shape[1] > 0
                        and batch["edge_index"]["umlauf"].shape[1] > 0
                    ):
                        edge_grad_report = verify_edge_type_gradients(model)
                        print(f"[iter9][grad-check] {edge_grad_report}", flush=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                    scheduler.step()
                    ema.update(model)

                    loss_tot_sum += float(loss.item())
                    loss_delay_sum += float(res["loss_delay"].item())
                    loss_can_sum += float(res["loss_cancel"].item())
                    loss_cop_sum += float(res["loss_copula"].item())
                    loss_reg_sum += float(res["loss_reg"].item())
                    n_steps_ep += 1

                    del batch, out, res, loss
                    if n_steps_ep % 20 == 0:
                        device_empty_cache(device)

                    if n_steps_ep % 200 == 0:
                        print(
                            f"  [ep {ep:02d}/{total_epochs} {era_label} step {n_steps_ep:4d}/{steps_ep_expected}] "
                            f"loss={loss_tot_sum/n_steps_ep:.4f} (del={loss_delay_sum/n_steps_ep:.4f}, "
                            f"can={loss_can_sum/n_steps_ep:.4f}, cop={loss_cop_sum/n_steps_ep:.4f}) "
                            f"lr={scheduler.get_last_lr()[0]:.2e} rss={_peak_rss_gib():.2f}G",
                            flush=True,
                        )
                del ch
                device_empty_cache(device)
            gc.collect()

            device_synchronize(device)
            ep_train_s = time.time() - te

            # Evaluate using EMA weights
            ema.apply_shadow(model)
            ep_val = evaluate_val_checkpoint_v2(
                model, store_val, val_is_reg, val_tr_pairs, device=device, cache_dir=args.cache_dir, snaps_per_batch=2
            )
            improved = ep_val["val_crps"] < best_val_crps - 1e-6
            if improved:
                best_val_crps = ep_val["val_crps"]
                best_epoch = ep
                best_state = ema.state_dict_cpu()
            ema.restore(model)
            del ep_val["preds"]
            gc.collect()

            ep_rec = {
                "epoch": ep,
                "era": era_label,
                "train_loss": round(loss_tot_sum / max(1, n_steps_ep), 5),
                "train_loss_delay": round(loss_delay_sum / max(1, n_steps_ep), 5),
                "train_loss_cancel": round(loss_can_sum / max(1, n_steps_ep), 5),
                "train_loss_copula": round(loss_cop_sum / max(1, n_steps_ep), 5),
                "train_seconds": round(ep_train_s, 2),
                "val_crps": ep_val["val_crps"],
                "val_fv_crps": ep_val["val_fv_crps"],
                "val_rv_crps": ep_val["val_rv_crps"],
                "val_logloss": ep_val["val_logloss"],
                "val_cancel_brier": ep_val["val_cancel_brier"],
                "val_tr_brier_copula": ep_val["val_tr_brier_copula"],
                "val_tr_auc_copula": ep_val["val_tr_auc_copula"],
                "eval_seconds": ep_val["eval_seconds"],
                "improved": bool(improved),
                "peak_rss_gib": round(_peak_rss_gib(), 2),
            }
            history.append(ep_rec)

            # Save best EMA checkpoint incrementally for crash safety
            if improved:
                torch.save(
                    {
                        "state_dict": best_state,
                        "best_epoch": int(best_epoch),
                        "history": history,
                        "train_seconds": round(time.time() - t_train, 2),
                        "edge_grad_report": edge_grad_report,
                        "model_config": {
                            "n_num_features": len(scaler["num_cols"]),
                            "n_mask_features": len(scaler["nullable_cols"]),
                            "n_cat_vocab": len(scaler["cat_vocab"]),
                            "n_owner_vocab": len(scaler["owner_vocab"]),
                            **ITER9_ARCH,
                            "n_prior_extra": len(PRIOR_EXTRA_COLS),
                        },
                    },
                    out_dir / "iter9_best_ema.pt",
                )

            print(
                f"[iter9][epoch {ep:02d} {era_label}] train={ep_rec['train_loss']:.4f} ({ep_train_s:.1f}s) | "
                f"EMA Val CRPS={ep_val['val_crps']:.5f} (FV={ep_val['val_fv_crps']:.5f}, RV={ep_val['val_rv_crps']:.5f}) "
                f"LL={ep_val['val_logloss']:.5f} TrBrCop={ep_val['val_tr_brier_copula']:.5f} "
                f"AUC={ep_val['val_tr_auc_copula']:.4f} rss={ep_rec['peak_rss_gib']:.2f}G {'*' if improved else ''}",
                flush=True,
            )

        train_total_s = round(time.time() - t_train, 2)

        # Free store_train immediately before Val calibration & Test scoring!
        del store_train, optimizer, scheduler, ema, criterion
        gc.collect()
        device_empty_cache(device)
        print(
            f"[iter9] Freed store_train (rss={_peak_rss_gib():.2f} GiB). "
            f"Restoring best EMA epoch {best_epoch} (Val CRPS={best_val_crps:.5f})",
            flush=True,
        )

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    # 4. Strictly-on-Val Post-Hoc Calibration (Delay Blend + T, Cancel Calibrator, Copula alpha(h))
    val_raw = predict_split_from_cache(
        model, "val", store_val, device=device, cache_dir=args.cache_dir, snaps_per_batch=2, temperature=1.0
    )
    assert store_val.prior_logits is not None and store_val.prior_logit_cancel is not None
    assert store_val.y_delay is not None and store_val.y_canceled is not None
    val_prior_lgt = store_val.prior_logits.numpy()
    val_prior_lcan = store_val.prior_logit_cancel.numpy()
    val_h_arr = store_val.h_arr_min.numpy()
    val_y_delay = store_val.y_delay.numpy()
    val_y_can = store_val.y_canceled.numpy()

    blend_cfg, best_T, delay_cal_report = tune_val_posthoc_blend_and_temp(
        val_raw["logits"], val_prior_lgt, val_h_arr, val_is_reg, val_y_delay, val_y_can
    )
    alpha_can, can_cal_method, can_calibrator, can_cal_report = tune_val_cancel_blend_and_cal(
        val_raw["logit_cancel"], val_prior_lcan, val_y_can, val_dates
    )

    val_lp_cal = apply_posthoc_delay_blend_and_temp(
        val_raw["logits"], val_prior_lgt, val_h_arr, val_is_reg, blend_cfg, best_T
    )
    val_pmf_cal = np.exp(val_lp_cal).astype(np.float32)
    val_pmf_cal /= val_pmf_cal.sum(axis=1, keepdims=True)
    val_pcan_raw_blend = _sigmoid_np((1.0 - alpha_can) * val_prior_lcan + alpha_can * val_raw["logit_cancel"])
    val_pcan_cal = _apply_cancel_calibrator(val_pcan_raw_blend, can_cal_method, can_calibrator)
    val_lcan_cal = np.clip(_logit_np(val_pcan_cal), -15.0, 15.0).astype(np.float16)

    val_L_raw = val_raw["L"]
    del store_val, val_raw
    gc.collect()
    device_empty_cache(device)

    alpha_by_h, copula_val_report = tune_horizon_copula_alpha_on_val(
        val_pmf=val_pmf_cal,
        val_pcan=val_pcan_cal,
        val_L=val_L_raw,
        val_tr_pairs=val_tr_pairs,
        device=device,
        n_draws=args.mc_draws,
        seed=args.seed,
    )
    val_L_scaled = scale_factor_L_by_horizon(val_L_raw, val_h_arr, alpha_by_h, max_norm=0.98)
    del val_L_raw

    u_v, v_v = val_tr_pairs["u_row"], val_tr_pairs["v_row"]
    val_p_cop_cal = compute_discrete_copula_transfer_probs_mc(
        val_pmf_cal[u_v], val_pcan_cal[u_v], val_L_scaled[u_v],
        val_pmf_cal[v_v], val_pcan_cal[v_v], val_L_scaled[v_v],
        val_tr_pairs["sched_buf"], val_tr_pairs["min_tr"],
        device=device, n_draws=args.mc_draws, chunk_size=8192, seed=args.seed,
    )
    val_tr_cop_brier = float(np.mean((val_p_cop_cal - val_tr_pairs["caught"]) ** 2))
    val_tr_cop_ece = ece_10bin(val_tr_pairs["caught"], val_p_cop_cal)
    val_tr_cop_auc = roc_auc_score_fast(val_tr_pairs["caught"], val_p_cop_cal)
    val_chains = build_val_multileg_chains_from_snapshots(
        SNAPSHOT_V2_FILES["val"], min_transfer_min=6.0, max_chains=4000
    )
    val_chain_res = evaluate_val_multileg_joint_mc(
        val_chains, val_pmf_cal, val_pcan_cal, val_L_scaled, device=device, n_draws=args.mc_draws, seed=args.seed
    )

    copula_val_report["calibrated_overall"] = {
        "brier": round(val_tr_cop_brier, 6),
        "ece_10bin": round(val_tr_cop_ece, 6),
        "roc_auc": round(val_tr_cop_auc, 5),
    }
    copula_val_report["val_3leg_joint_mc"] = val_chain_res

    print(
        f"[iter9][Val Calibrated] mode={blend_cfg['mode']} T={best_T:.4f} | "
        f"prior_CRPS={delay_cal_report['prior_only_val']['crps_min']:.5f} -> "
        f"selected_CRPS={delay_cal_report['selected_val_metrics']['crps_min']:.5f} | "
        f"alpha(h)={alpha_by_h} | Val TrBrier(indep/cop)={copula_val_report['indep_overall']['brier']:.6f}/{val_tr_cop_brier:.6f} | "
        f"Val 3-leg joint Brier={val_chain_res['joint_mc_brier']:.6f} AUC={val_chain_res['joint_mc_auc']:.5f}",
        flush=True,
    )

    val_metrics = {
        "n_val_total": int(len(val_y_can)),
        "n_val_noncanceled": int((val_y_can < 0.5).sum()),
        "best_epoch": int(best_epoch),
        "delay_calibration": delay_cal_report,
        "cancel_calibration": can_cal_report,
        "copula_val_calibration": copula_val_report,
        "training_history": history,
    }

    # 5. Export Predictions & Calibrated Arrays across All Splits
    preds_dir.mkdir(parents=True, exist_ok=True)
    preds_manifest: dict[str, Any] = {}

    def _calibrate_arrays(
        gnn_logits: np.ndarray,
        prior_logits: np.ndarray,
        h_arr: np.ndarray,
        is_reg: np.ndarray,
        gnn_lcan: np.ndarray,
        prior_lcan: np.ndarray,
        L_raw: np.ndarray,
        keep_L: bool = True,
    ) -> dict[str, np.ndarray]:
        lp = apply_posthoc_delay_blend_and_temp(gnn_logits, prior_logits, h_arr, is_reg, blend_cfg, best_T)
        pmf = np.exp(lp).astype(np.float32)
        pmf /= pmf.sum(axis=1, keepdims=True)
        p_raw_c = _sigmoid_np((1.0 - alpha_can) * prior_lcan + alpha_can * gnn_lcan)
        p_cal_c = _apply_cancel_calibrator(p_raw_c, can_cal_method, can_calibrator)
        l_can_cal = np.clip(_logit_np(p_cal_c), -15.0, 15.0)
        L_scaled = scale_factor_L_by_horizon(L_raw, h_arr, alpha_by_h, max_norm=0.98)
        out: dict[str, np.ndarray] = {
            "delay_lp_f16": np.clip(lp, -25.0, 0.0).astype(np.float16),
            "cancel_lgt_f16": l_can_cal.astype(np.float16),
            "L_f16": L_scaled.astype(np.float16),
            "pmf": pmf,
            "p_cancel": p_cal_c.astype(np.float64),
        }
        if keep_L:
            out["L"] = L_scaled
        return out

    def _save_pred_export(prefix: str, cal_dict: dict[str, np.ndarray]) -> None:
        delay_lp_f16 = cal_dict.pop("delay_lp_f16")
        cancel_lgt_f16 = cal_dict.pop("cancel_lgt_f16")
        L_f16 = cal_dict.pop("L_f16")
        assert np.all(np.isfinite(delay_lp_f16)) and np.all(np.isfinite(cancel_lgt_f16)) and np.all(np.isfinite(L_f16))
        dp = preds_dir / f"{prefix}_delay_logits.npy"
        cp = preds_dir / f"{prefix}_cancel_logits.npy"
        lp_f = preds_dir / f"{prefix}_factor_L.npy"
        np.save(dp, delay_lp_f16)
        np.save(cp, cancel_lgt_f16)
        np.save(lp_f, L_f16)
        preds_manifest[prefix] = {
            "delay_file": dp.name,
            "delay_shape": list(delay_lp_f16.shape),
            "cancel_file": cp.name,
            "cancel_shape": list(cancel_lgt_f16.shape),
            "factor_file": lp_f.name,
            "factor_shape": list(L_f16.shape),
            "dtype": "float16",
        }

    # Export Val
    _save_pred_export(
        "val",
        {
            "delay_lp_f16": np.clip(val_lp_cal, -25.0, 0.0).astype(np.float16),
            "cancel_lgt_f16": val_lcan_cal,
            "L_f16": val_L_scaled.astype(np.float16),
        },
    )
    del val_lp_cal, val_pmf_cal, val_prior_lgt, val_prior_lcan, val_L_scaled, val_tr_pairs, val_chains
    gc.collect()
    device_empty_cache(device)

    t_pred = time.time()
    # Test
    store_test = load_v2_store_with_priors("test", scaler, "test", cache_dir=args.cache_dir)
    edge_gate_report = inspect_edge_type_gates_v2(
        model, "test", store_test, device=device, cache_dir=args.cache_dir, n_snaps_sample=2
    )
    raw_test = predict_split_from_cache(model, "test", store_test, device=device, cache_dir=args.cache_dir, snaps_per_batch=2)
    cal_test = _calibrate_arrays(
        raw_test["logits"], store_test.prior_logits.numpy(), store_test.h_arr_min.numpy(),
        _load_is_regional_col("test"), raw_test["logit_cancel"], store_test.prior_logit_cancel.numpy(), raw_test["L"],
        keep_L=False,
    )
    _save_pred_export("test", cal_test)
    del store_test, raw_test
    gc.collect()

    # Knock-on slice test
    store_ko = load_v2_store_with_priors("knockon_slice_test", scaler, "knockon_slice_test", cache_dir=args.cache_dir)
    raw_ko = predict_split_from_cache(
        model, "knockon_slice_test", store_ko, device=device, cache_dir=args.cache_dir, snaps_per_batch=2
    )
    cal_ko = _calibrate_arrays(
        raw_ko["logits"], store_ko.prior_logits.numpy(), store_ko.h_arr_min.numpy(),
        _load_is_regional_col("knockon_slice_test"), raw_ko["logit_cancel"], store_ko.prior_logit_cancel.numpy(), raw_ko["L"],
        keep_L=False,
    )
    _save_pred_export("knockon_slice_test", cal_ko)
    del store_ko, raw_ko
    gc.collect()

    # Transfers test (A & B)
    store_tr_a = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_A", suffix="_A", cache_dir=args.cache_dir)
    store_tr_b = load_v2_store_with_priors("transfers_test", scaler, "transfers_test_B", suffix="_B", cache_dir=args.cache_dir)
    raw_tr = predict_split_from_cache(
        model, "transfers_test", (store_tr_a, store_tr_b), device=device, cache_dir=args.cache_dir, snaps_per_batch=128
    )
    cal_tr_a = _calibrate_arrays(
        raw_tr["logits_A"], store_tr_a.prior_logits.numpy(), store_tr_a.h_arr_min.numpy(),
        _load_is_regional_col("transfers_test", "_A"), raw_tr["logit_cancel_A"], store_tr_a.prior_logit_cancel.numpy(), raw_tr["L_A"],
    )
    cal_tr_b = _calibrate_arrays(
        raw_tr["logits_B"], store_tr_b.prior_logits.numpy(), store_tr_b.h_arr_min.numpy(),
        _load_is_regional_col("transfers_test", "_B"), raw_tr["logit_cancel_B"], store_tr_b.prior_logit_cancel.numpy(), raw_tr["L_B"],
    )
    _save_pred_export("transfers_test_A", cal_tr_a)
    _save_pred_export("transfers_test_B", cal_tr_b)
    del store_tr_a, store_tr_b, raw_tr
    gc.collect()

    # Sample routes test (arr & dep)
    store_sr_arr = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test", suffix="_arr", cache_dir=args.cache_dir)
    store_sr_dep = load_v2_store_with_priors("sample_routes_test", scaler, "sample_routes_test_dep", suffix="_dep", cache_dir=args.cache_dir)
    raw_sr = predict_split_from_cache(
        model, "sample_routes_test", (store_sr_arr, store_sr_dep), device=device, cache_dir=args.cache_dir, snaps_per_batch=64
    )
    cal_sr_arr = _calibrate_arrays(
        raw_sr["logits_arr"], store_sr_arr.prior_logits.numpy(), store_sr_arr.h_arr_min.numpy(),
        _load_is_regional_col("sample_routes_test", "_arr"), raw_sr["logit_cancel_arr"], store_sr_arr.prior_logit_cancel.numpy(), raw_sr["L_arr"],
    )
    cal_sr_dep = _calibrate_arrays(
        raw_sr["logits_dep"], store_sr_dep.prior_logits.numpy(), store_sr_dep.h_arr_min.numpy(),
        _load_is_regional_col("sample_routes_test", "_dep"), raw_sr["logit_cancel_dep"], store_sr_dep.prior_logit_cancel.numpy(), raw_sr["L_dep"],
    )
    _save_pred_export("sample_routes_test", cal_sr_arr)
    _save_pred_export("sample_routes_test_dep", cal_sr_dep)
    del store_sr_arr, store_sr_dep, raw_sr, model
    gc.collect()
    device_empty_cache(device)
    pred_export_s = round(time.time() - t_pred, 2)

    # Save Final Checkpoint & Calibrator
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "best_epoch": int(best_epoch),
            "history": history,
            "train_seconds": float(train_total_s),
            "edge_grad_report": edge_grad_report,
            "model_config": {
                "n_num_features": len(scaler["num_cols"]),
                "n_mask_features": len(scaler["nullable_cols"]),
                "n_cat_vocab": len(scaler["cat_vocab"]),
                "n_owner_vocab": len(scaler["owner_vocab"]),
                **ITER9_ARCH,
                "n_prior_extra": len(PRIOR_EXTRA_COLS),
            },
            "blend_cfg": blend_cfg,
            "best_temperature": float(best_T),
            "alpha_cancel": float(alpha_can),
            "cancel_cal_method": can_cal_method,
            "copula_alpha_by_horizon": alpha_by_h,
        },
        out_dir / "iter9_best_ema.pt",
    )
    with (out_dir / "cancel_calibrator.pkl").open("wb") as f:
        pickle.dump({"alpha_cancel": alpha_can, "method": can_cal_method, "calibrator": can_calibrator}, f)
    with (preds_dir / "preds_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(preds_manifest, f, indent=2)

    # 6. Held-Out Evaluation (Indep + Exact Discrete 16-Factor Copula MC)
    eval_con = duckdb.connect(config={"memory_limit": "2000MB", "threads": "4"})
    try:
        eval_ds = load_aligned_eval_datasets(
            con=eval_con,
            snap_dir=SNAPSHOT_V2_FILES["test"].parent,
            feat_dir=FEATURE_V2_FILES["test"].parent,
        )
    finally:
        eval_con.close()
    gc.collect()

    test_bundle = make_pmf_bundle(cal_test["pmf"], cal_test["p_cancel"], centers=BIN_CENTERS)
    ko_bundle = make_pmf_bundle(cal_ko["pmf"], cal_ko["p_cancel"], centers=BIN_CENTERS)
    tr_a_bundle = make_pmf_bundle(cal_tr_a["pmf"], cal_tr_a["p_cancel"], centers=BIN_CENTERS)
    tr_b_bundle = make_pmf_bundle(cal_tr_b["pmf"], cal_tr_b["p_cancel"], centers=BIN_CENTERS)
    sr_arr_bundle = make_pmf_bundle(cal_sr_arr["pmf"], cal_sr_arr["p_cancel"], centers=BIN_CENTERS)
    sr_dep_bundle = make_pmf_bundle(cal_sr_dep["pmf"], cal_sr_dep["p_cancel"], centers=BIN_CENTERS)

    extra_meta = {
        "architecture": "HetSTGATv2",
        "model_dims": ITER9_ARCH,
        "n_params": n_params,
        "seed": args.seed,
        "full_epochs": args.full_epochs,
        "iris_epochs": args.iris_epochs,
        "epochs_completed": len(history) - 1,
        "best_epoch": int(best_epoch),
        "snaps_per_batch": args.snaps_per_batch,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "ema_decay": args.ema_decay,
        "blend_cfg": blend_cfg,
        "best_temperature": float(best_T),
        "alpha_cancel": float(alpha_can),
        "cancel_calibrator_method": can_cal_method,
        "copula_alpha_by_horizon": alpha_by_h,
        "edge_type_grad_norms": edge_grad_report,
        "edge_type_gates_test": edge_gate_report,
        "train_seconds": train_total_s,
        "pred_export_seconds": pred_export_s,
    }

    indep_payload = score_and_save_model(
        name="iter9_scaled_gnn_indep",
        test_bundle=test_bundle,
        ko_bundle=ko_bundle,
        tr_A_bundle=tr_a_bundle,
        tr_B_bundle=tr_b_bundle,
        sr_bundle=(sr_arr_bundle, sr_dep_bundle),
        out_path=results_path,
        eval_datasets=eval_ds,
        val_metrics=val_metrics,
        extra_meta=extra_meta,
    )

    t_cop = time.time()
    tr_df = eval_ds.transfers_test
    tr_buf = tr_df["sched_buffer_min"].to_numpy(dtype=np.float32)
    tr_mtr = tr_df["min_transfer_min"].to_numpy(dtype=np.float32)
    tr_y = tr_df["caught"].to_numpy(dtype=np.float64)
    tr_hb = tr_df["horizon_bucket"].to_numpy()

    p_catch_cop = compute_discrete_copula_transfer_probs_mc(
        cal_tr_a["pmf"], cal_tr_a["p_cancel"], cal_tr_a["L"],
        cal_tr_b["pmf"], cal_tr_b["p_cancel"], cal_tr_b["L"],
        tr_buf, tr_mtr,
        device=device, n_draws=args.mc_draws, chunk_size=8192, seed=args.seed,
    )
    rho_tr = np.clip(np.sum(cal_tr_a["L"] * cal_tr_b["L"], axis=-1), -0.95, 0.95)
    all_tr_mask = np.ones(len(tr_df), dtype=bool)
    cop_tr_res = {
        "overall": _transfer_slice_metrics(tr_y, p_catch_cop, all_tr_mask),
        "short_buffer_le16m": _transfer_slice_metrics(tr_y, p_catch_cop, tr_buf <= (tr_mtr + 10.0)),
        "by_horizon": {h: _transfer_slice_metrics(tr_y, p_catch_cop, tr_hb == h) for h in HORIZON_BUCKETS},
        "rho_summary": {
            "mean": round(float(np.mean(rho_tr)), 4),
            "std": round(float(np.std(rho_tr)), 4),
            "p10": round(float(np.quantile(rho_tr, 0.10)), 4),
            "p50": round(float(np.quantile(rho_tr, 0.50)), 4),
            "p90": round(float(np.quantile(rho_tr, 0.90)), 4),
            "max": round(float(np.max(rho_tr)), 4),
        },
    }

    sr_cop_out = evaluate_sample_routes_discrete_copula(
        eval_ds.sample_routes_test,
        cal_sr_arr["pmf"], cal_sr_arr["p_cancel"], cal_sr_arr["L"],
        cal_sr_dep["pmf"], cal_sr_dep["p_cancel"], cal_sr_dep["L"],
        device=device, n_draws=args.mc_draws, seed=args.seed,
    )
    cop_eval_s = round(time.time() - t_cop, 2)

    indep_tr = indep_payload["results"]["transfers_test"]["overall"]
    cop_tr = cop_tr_res["overall"]
    indep_sr = indep_payload["results"]["sample_routes_test"]
    cop_sr = sr_cop_out["metrics"]

    copula_summary = {
        "model_name": "iter9_scaled_gnn_discrete_copula",
        "mc_draws": args.mc_draws,
        "alpha_by_horizon": alpha_by_h,
        "eval_seconds": cop_eval_s,
        "transfers_test": cop_tr_res,
        "sample_routes_test": cop_sr,
        "delta_vs_indep": {
            "tr_brier": round(cop_tr["brier"] - indep_tr["brier"], 6),
            "tr_roc_auc": round(cop_tr["roc_auc"] - indep_tr["roc_auc"], 5),
            "tr_ece_10bin": round(cop_tr["ece_10bin"] - indep_tr["ece_10bin"], 6),
            "tr_logloss": round(cop_tr["logloss"] - indep_tr["logloss"], 6),
            "short_buffer_le16m_brier": round(
                cop_tr_res["short_buffer_le16m"]["brier"]
                - indep_payload["results"]["transfers_test"]["short_buffer_le16m"]["brier"],
                6,
            ),
            "sr_missed_conn_brier_multileg": round(
                cop_sr["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
            "sr_missed_conn_brier_joint_multileg": round(
                cop_sr["joint_itinerary_mc"]["missed_conn_brier_multileg"] - indep_sr["missed_conn_brier_multileg"], 6
            ),
        },
    }

    peak_rss = round(_peak_rss_gib(), 2)
    free_after = check_disk_budget()
    total_s = round(time.time() - t_all, 2)

    indep_payload["copula_evaluation"] = copula_summary
    indep_payload["meta"]["peak_rss_gib"] = peak_rss
    indep_payload["meta"]["total_seconds"] = total_s
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(indep_payload, f, indent=2, ensure_ascii=False)

    meta_out = {
        **extra_meta,
        "preds_manifest": preds_manifest,
        "val_metrics": val_metrics,
        "indep_headline": indep_payload["headline"],
        "copula_evaluation": copula_summary,
        "peak_rss_gib": peak_rss,
        "free_disk_after_gib": round(free_after, 2),
        "total_seconds": total_s,
    }
    with (out_dir / "model_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== ITER 9 SCALED GNN: INDEP vs EXACT DISCRETE 16-FACTOR COPULA MC ===", flush=True)
    print(
        f"Test Headline | CRPS={indep_payload['headline']['crps_min']:.4f} MAE={indep_payload['headline']['mae_min']:.4f} "
        f"KO_CRPS={indep_payload['headline']['ko_crps_min']:.4f} "
        f"FV={indep_payload['results']['snapshots_test']['by_service_group']['long_distance']['crps_min']:.4f} "
        f"RV={indep_payload['results']['snapshots_test']['by_service_group']['regional']['crps_min']:.4f}",
        flush=True,
    )
    print(
        f"Transfers | indep Brier={indep_tr['brier']:.5f} AUC={indep_tr['roc_auc']:.4f} ECE={indep_tr['ece_10bin']:.5f} | "
        f"discrete_copula Brier={cop_tr['brier']:.5f} AUC={cop_tr['roc_auc']:.4f} ECE={cop_tr['ece_10bin']:.5f}",
        flush=True,
    )
    print(
        f"Sample Routes | E2E MAE={cop_sr['e2e_dur_mae_min']:.4f} CRPS={cop_sr['e2e_dur_crps_min']:.4f} | "
        f"joint_mc MissBr(ML)={cop_sr['joint_itinerary_mc']['missed_conn_brier_multileg']:.5f} "
        f"MissAUC(ML)={cop_sr['joint_itinerary_mc']['missed_conn_auc_multileg']:.4f}",
        flush=True,
    )
    print(f"[iter9] Complete in {total_s}s ({total_s/60:.2f} min) | peak_rss={peak_rss:.2f} GiB | free_disk={free_after:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
