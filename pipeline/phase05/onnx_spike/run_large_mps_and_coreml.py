"""Lean PyTorch MPS large-backbone anchor + CoreML EP partition/latency diagnostics."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import DFSTGSN, OUTPUT_NAMES, SPECS, feed_to_torch, make_synthetic_batch_np

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO_ROOT / ".tmp" / "onnx_spike_models"
OUT_PATH = MODEL_DIR / "large_mps_and_coreml.json"


def bench_mps_lean(spec_key: str, agg_mode: str, precision: str, sizes: list[tuple[int, int]]) -> dict:
    spec = SPECS[spec_key]
    device = torch.device("mps")
    torch.manual_seed(0)
    model = DFSTGSN(spec=spec, agg_mode=agg_mode, precision=precision).to(device).eval()
    rows = []
    for n_nodes, n_edges in sizes:
        feed = make_synthetic_batch_np(n_nodes, n_edges, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=42, spec=spec)
        args = feed_to_torch(feed, device, agg_mode)
        torch.mps.synchronize()
        try:
            tw = time.perf_counter()
            with torch.no_grad():
                outs = model(*args)
                torch.mps.synchronize()
            warm_s = time.perf_counter() - tw
            finite_ok = all(bool(torch.isfinite(o).all().item()) for o in outs)
            del outs

            times = []
            if warm_s <= 25.0:
                n_it = 3 if warm_s < 4.0 else 2
                with torch.no_grad():
                    for _ in range(n_it):
                        t0 = time.perf_counter()
                        _ = model(*args)
                        torch.mps.synchronize()
                        times.append((time.perf_counter() - t0) * 1000.0)
                p50 = float(np.median(times))
                p95 = float(np.percentile(times, 95))
            else:
                n_it = 1
                p50 = warm_s * 1000.0
                p95 = p50

            alloc_mb = torch.mps.current_allocated_memory() / (1024 * 1024) if hasattr(torch.mps, "current_allocated_memory") else None
            row = {
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "measured": True,
                "n_iters": n_it,
                "warmup_ms": round(warm_s * 1000.0, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "all_finite": finite_ok,
                "mps_alloc_mb": round(alloc_mb, 1) if alloc_mb is not None else None,
            }
            print(f"  [{spec_key}|{agg_mode}|{precision}] N={n_nodes:>7,} E={n_edges:>9,}: p50={p50:>9.2f} ms (warm={warm_s*1000:.0f}ms, finite={finite_ok}, alloc={row['mps_alloc_mb']}MB)", flush=True)
            rows.append(row)
            del args
            torch.mps.empty_cache()
            if warm_s > 25.0:
                break
        except Exception as exc:
            print(f"  [{spec_key}|{agg_mode}|{precision}] N={n_nodes:>7,}: ERR {exc}", flush=True)
            rows.append({"n_nodes": n_nodes, "n_edges": n_edges, "measured": False, "error": str(exc)[:300]})
            torch.mps.empty_cache()
            break
    del model
    torch.mps.empty_cache()
    gc.collect()
    return {"spec_key": spec_key, "agg_mode": agg_mode, "precision": precision, "rows": rows}


def check_coreml_ep(fname: str, spec_key: str, agg_mode: str) -> dict:
    p = MODEL_DIR / fname
    if not p.exists():
        return {"fname": fname, "exists": False}
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # INFO level (1) shows how many nodes CoreML partitioned vs fell back to CPU
    so.log_severity_level = 2
    res: dict = {"fname": fname, "spec_key": spec_key, "agg_mode": agg_mode}
    try:
        sess = ort.InferenceSession(
            str(p),
            sess_options=so,
            providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        )
        res["providers_active"] = sess.get_providers()
        spec = SPECS[spec_key]
        lat = []
        for n_nodes, n_edges in [(128, 768), (20_000, 100_000)]:
            feed = make_synthetic_batch_np(n_nodes, n_edges, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=42, spec=spec)
            tw = time.perf_counter()
            outs = sess.run(OUTPUT_NAMES, feed)
            w_ms = (time.perf_counter() - tw) * 1000.0
            finite_ok = all(bool(np.all(np.isfinite(a))) for a in outs)
            t1 = time.perf_counter()
            _ = sess.run(OUTPUT_NAMES, feed)
            r_ms = (time.perf_counter() - t1) * 1000.0
            lat.append({"n_nodes": n_nodes, "n_edges": n_edges, "warmup_ms": round(w_ms, 2), "run2_ms": round(r_ms, 2), "all_finite": finite_ok})
            print(f"  [CoreML] {fname} N={n_nodes:>6,}: warm={w_ms:>8.2f}ms run2={r_ms:>8.2f}ms finite={finite_ok}", flush=True)
        res["ok"] = True
        res["latencies"] = lat
    except Exception as exc:
        res["ok"] = False
        res["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        print(f"  [CoreML] {fname} ERR: {res['error']}", flush=True)
    return res


def main() -> None:
    sizes_full = [(20_000, 100_000), (50_000, 300_000), (100_000, 600_000), (250_000, 1_500_000)]
    mps_res = []
    print("=== Large MPS Benchmarks ===", flush=True)
    for agg_mode, prec in [
        ("scatter_max", "fp32"),
        ("softcap_add", "fp32"),
        ("padded_reducemax", "fp32"),
        ("scatter_max", "bf16_mixed"),
        ("scatter_max", "fp16_mixed"),
    ]:
        mps_res.append(bench_mps_lean("large", agg_mode, prec, sizes_full))

    print("\n=== CoreML EP Benchmarks ===", flush=True)
    coreml_res = []
    for fname, sk, am in [
        ("dfstgsn_small_scatter_max_fp32_dynamo_op18.onnx", "small", "scatter_max"),
        ("dfstgsn_small_softcap_add_fp32_dynamo_op18.onnx", "small", "softcap_add"),
        ("dfstgsn_small_padded_reducemax_fp32_dynamo_op18.onnx", "small", "padded_reducemax"),
    ]:
        coreml_res.append(check_coreml_ep(fname, sk, am))

    OUT_PATH.write_text(json.dumps({"large_mps": mps_res, "coreml_ep": coreml_res}, indent=2))
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
