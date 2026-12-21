"""Scaling & latency benchmark for Phase 0.5 Spike 2:
  - Python ONNX Runtime CPU EP across N=20k/50k/100k/250k (with timeout & RSS guards)
  - Python ONNX Runtime CoreML EP check (real latency if supported, else exact fallback/error)
  - PyTorch MPS latency (FP32, BF16, FP16) at N=20k..250k (M1 Max GPU anchor)
  - Flops / params / model size / clean extrapolation if any CPU run exceeds time cap
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (
    DFSTGSN,
    OUTPUT_NAMES,
    SPECS,
    AggMode,
    PrecisionMode,
    count_parameters,
    estimate_flops,
    feed_to_torch,
    make_synthetic_batch_np,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO_ROOT / ".tmp" / "onnx_spike_models"
OUT_JSON = REPO_ROOT / "data" / "processed" / "phase05_spikes" / "onnx_ort_spike.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

SIZES = [
    (20_000, 100_000),
    (50_000, 300_000),
    (100_000, 600_000),
    (250_000, 1_500_000),
]


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def bench_ort_cpu(
    onnx_path: Path,
    spec_key: str,
    agg_mode: AggMode,
    max_single_sec: float = 30.0,
    n_threads: int = 8,
) -> dict:
    spec = SPECS[spec_key]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = n_threads
    so.inter_op_num_threads = 1

    rss_before = rss_mb()
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    rss_loaded = rss_mb()

    rows = []
    skip_rest_reason = None
    peak_rss = rss_loaded
    for n_nodes, n_edges in SIZES:
        if skip_rest_reason is not None:
            # Linear extrapolation from last measured point based on FLOPs ratio
            last = rows[-1]
            f_ratio = estimate_flops(spec, n_nodes, n_edges, agg_mode=agg_mode) / max(1, last["est_flops"])
            rows.append({
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "measured": False,
                "extrapolated_from_n": last["n_nodes"],
                "p50_ms": round(last["p50_ms"] * f_ratio, 2),
                "est_flops": estimate_flops(spec, n_nodes, n_edges, agg_mode=agg_mode),
                "note": f"Extrapolated ({skip_rest_reason})",
            })
            continue

        feed = make_synthetic_batch_np(n_nodes, n_edges, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=42, spec=spec)
        # Warmup 1
        tw = time.perf_counter()
        outs = sess.run(OUTPUT_NAMES, feed)
        w_sec = time.perf_counter() - tw
        peak_rss = max(peak_rss, rss_mb())

        finite_ok = all(bool(np.all(np.isfinite(a))) for a in outs)
        simplex_err = float(np.max(np.abs(outs[1].sum(axis=-1) - 1.0)))
        del outs

        if w_sec > max_single_sec:
            rows.append({
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "measured": True,
                "n_iters": 1,
                "p50_ms": round(w_sec * 1000.0, 2),
                "p95_ms": round(w_sec * 1000.0, 2),
                "peak_rss_mb": round(peak_rss, 1),
                "all_finite": finite_ok,
                "simplex_max_err": round(simplex_err, 8),
                "est_flops": estimate_flops(spec, n_nodes, n_edges, agg_mode=agg_mode),
                "note": f"Warmup exceeded {max_single_sec}s cap; larger sizes extrapolated",
            })
            skip_rest_reason = f"prev run {w_sec:.1f}s > {max_single_sec}s cap"
            del feed
            gc.collect()
            continue

        n_iters = 5 if w_sec < 2.0 else (3 if w_sec < 8.0 else 2)
        times_ms = []
        for _ in range(n_iters):
            t1 = time.perf_counter()
            _ = sess.run(OUTPUT_NAMES, feed)
            times_ms.append((time.perf_counter() - t1) * 1000.0)
            peak_rss = max(peak_rss, rss_mb())

        arr = np.array(times_ms)
        rows.append({
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "measured": True,
            "n_iters": n_iters,
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "min_ms": round(float(arr.min()), 2),
            "peak_rss_mb": round(peak_rss, 1),
            "all_finite": finite_ok,
            "simplex_max_err": round(simplex_err, 8),
            "est_flops": estimate_flops(spec, n_nodes, n_edges, agg_mode=agg_mode),
        })
        del feed
        gc.collect()

    del sess
    gc.collect()
    return {
        "onnx_path": str(onnx_path),
        "spec_key": spec_key,
        "spec_name": spec.name,
        "agg_mode": agg_mode,
        "threads": n_threads,
        "load_ms": round(load_ms, 2),
        "rss_before_mb": round(rss_before, 1),
        "rss_loaded_mb": round(rss_loaded, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "rows": rows,
    }


def bench_pytorch_mps(spec_key: str, agg_mode: AggMode, precision: PrecisionMode) -> dict:
    if not torch.backends.mps.is_available():
        return {"available": False}
    spec = SPECS[spec_key]
    device = torch.device("mps")
    torch.manual_seed(0)
    try:
        model = DFSTGSN(spec=spec, agg_mode=agg_mode, precision=precision).to(device).eval()
    except Exception as exc:
        return {"available": True, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}"}

    rows = []
    for n_nodes, n_edges in SIZES:
        feed = make_synthetic_batch_np(n_nodes, n_edges, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=42, spec=spec)
        try:
            args = feed_to_torch(feed, device, agg_mode)
            torch.mps.synchronize()
            # Warmup
            with torch.no_grad():
                for _ in range(2):
                    outs = model(*args)
                    torch.mps.synchronize()
            finite_ok = all(bool(torch.isfinite(o).all().item()) for o in outs)
            del outs

            n_iters = 7 if n_nodes <= 100_000 else 5
            times_ms = []
            with torch.no_grad():
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    _ = model(*args)
                    torch.mps.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms)
            alloc_mb = torch.mps.current_allocated_memory() / (1024.0 * 1024.0) if hasattr(torch.mps, "current_allocated_memory") else None
            rows.append({
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "measured": True,
                "n_iters": n_iters,
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(arr.min()), 2),
                "all_finite": finite_ok,
                "mps_alloc_mb": round(alloc_mb, 1) if alloc_mb is not None else None,
            })
            del args
            torch.mps.empty_cache()
        except Exception as exc:
            rows.append({
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "measured": False,
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            })
            torch.mps.empty_cache()
            break

    del model
    torch.mps.empty_cache()
    gc.collect()
    return {
        "available": True,
        "ok": True,
        "spec_key": spec_key,
        "spec_name": spec.name,
        "agg_mode": agg_mode,
        "precision": precision,
        "torch_version": torch.__version__,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-single-sec", type=float, default=30.0)
    args = parser.parse_args()

    export_path = MODEL_DIR / "export_parity.json"
    export_results = json.loads(export_path.read_text()) if export_path.exists() else []

    # 1. Benchmark Python ORT CPU EP on key exported models
    ort_cpu_benchmarks = []
    targets = [
        ("small", "scatter_max", "fp32", "dynamo"),
        ("small", "softcap_add", "fp32", "dynamo"),
        ("small", "padded_reducemax", "fp32", "dynamo"),
        ("large", "scatter_max", "fp32", "dynamo"),
        ("large", "softcap_add", "fp32", "dynamo"),
        ("large", "padded_reducemax", "fp32", "dynamo"),
        ("small", "softcap_add", "fp16_mixed", "dynamo"),
    ]
    for spec_key, agg_mode, prec, exp_name in targets:
        p = MODEL_DIR / f"dfstgsn_{spec_key}_{agg_mode}_{prec}_{exp_name}_op18.onnx"
        if not p.exists():
            print(f"[SKIP ORT] {p.name} not found")
            continue
        # Only benchmark if export_parity reported ort_cpu_load_ok
        matching = [r for r in export_results if r.get("onnx_path") == str(p)]
        if matching and not matching[0].get("ort_cpu_load_ok"):
            print(f"[SKIP ORT] {p.name} failed CPU load")
            continue
        print(f"\n=== ORT CPU Bench: {p.name} (threads={args.threads}) ===", flush=True)
        res = bench_ort_cpu(p, spec_key, agg_mode, max_single_sec=args.max_single_sec, n_threads=args.threads)
        ort_cpu_benchmarks.append(res)
        for row in res["rows"]:
            print(f"  N={row['n_nodes']:>7,} E={row['n_edges']:>9,}: p50={row['p50_ms']:>9.2f} ms (measured={row['measured']}, rss={row.get('peak_rss_mb')})", flush=True)

    # 2. Benchmark PyTorch MPS across small & large, fp32/bf16/fp16
    mps_benchmarks = []
    mps_targets = [
        ("small", "softcap_add", "fp32"),
        ("small", "softcap_add", "bf16_mixed"),
        ("small", "softcap_add", "fp16_mixed"),
        ("small", "scatter_max", "fp32"),
        ("small", "padded_reducemax", "fp32"),
        ("large", "softcap_add", "fp32"),
        ("large", "softcap_add", "bf16_mixed"),
        ("large", "softcap_add", "fp16_mixed"),
        ("large", "scatter_max", "fp32"),
        ("large", "padded_reducemax", "fp32"),
    ]
    for spec_key, agg_mode, prec in mps_targets:
        print(f"\n=== PyTorch MPS Bench: {spec_key} | {agg_mode} | {prec} ===", flush=True)
        res = bench_pytorch_mps(spec_key, agg_mode, prec)
        mps_benchmarks.append(res)
        if res.get("ok"):
            for row in res["rows"]:
                if row.get("measured"):
                    print(f"  N={row['n_nodes']:>7,} E={row['n_edges']:>9,}: p50={row['p50_ms']:>8.2f} ms finite={row.get('all_finite')}", flush=True)
                else:
                    print(f"  N={row['n_nodes']:>7,}: ERR {row.get('error')}", flush=True)
        else:
            print(f"  MPS ERR: {res.get('error')}", flush=True)

    # 3. Parameter counts & FLOPs summary
    specs_summary = {}
    for k, sp in SPECS.items():
        m_tmp = DFSTGSN(sp, agg_mode="softcap_add", precision="fp32")
        specs_summary[k] = {
            "name": sp.name,
            "n_layers": sp.n_layers,
            "d_model": sp.d_model,
            "n_heads": sp.n_heads,
            "d_ff": sp.d_ff,
            "params": count_parameters(m_tmp),
            "flops_at_250k_1p5m_coo": estimate_flops(sp, 250_000, 1_500_000, agg_mode="softcap_add"),
            "flops_at_250k_padded_d10": estimate_flops(sp, 250_000, 1_500_000, deg_max=10, agg_mode="padded_reducemax"),
        }

    payload = {
        "env": {
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "ort_providers": ort.get_available_providers(),
            "cpu_count": os.cpu_count(),
            "ort_threads": args.threads,
            "mps_available": torch.backends.mps.is_available(),
        },
        "specs_summary": specs_summary,
        "export_and_parity": export_results,
        "ort_cpu_benchmarks": ort_cpu_benchmarks,
        "mps_benchmarks": mps_benchmarks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved benchmark results to {OUT_JSON}")


if __name__ == "__main__":
    main()
