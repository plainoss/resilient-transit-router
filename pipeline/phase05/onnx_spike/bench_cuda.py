#!/usr/bin/env python3
"""Benchmark PyTorch CUDA (FP32/BF16/FP16) and ONNX Runtime CUDA EP (FP32)
on the exact Phase 0.5 DF-ST-GSN dummy models (L=3,d=128 and L=6,d=256)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import (  # noqa: E402
    DFSTGSN,
    OUTPUT_NAMES,
    SPECS,
    AggMode,
    count_parameters,
    feed_to_torch,
    input_names_for,
    make_synthetic_batch_np,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_torch_cuda(
    spec_key: str,
    agg_mode: AggMode,
    dtype_name: str,
    sizes: list[tuple[int, int, int]],
    warmup: int = 3,
    iters: int = 10,
) -> list[dict[str, Any]]:
    spec = SPECS[spec_key]
    device = torch.device("cuda")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
    model = DFSTGSN(spec, agg_mode=agg_mode, precision="fp32").to(device).eval()
    n_params = count_parameters(model)
    rows: list[dict[str, Any]] = []
    for n_nodes, n_edges, trip_len in sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            feed = make_synthetic_batch_np(
                n_nodes=n_nodes,
                n_edges=n_edges,
                trip_len=trip_len,
                deg_max=10,
                agg_mode=agg_mode,
                seed=42,
                spec=spec,
            )
            cuda_inputs = feed_to_torch(feed, device, agg_mode)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                for _ in range(warmup):
                    _ = model(*cuda_inputs)
                _sync()
                times_ms = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    out = model(*cuda_inputs)
                    _sync()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms, dtype=np.float64)
            peak_vram_gib = float(torch.cuda.max_memory_allocated()) / (1024**3)
            finite = all(bool(torch.isfinite(o).all().item()) for o in out if torch.is_tensor(o))
            row = {
                "runtime": f"torch_cuda_{dtype_name}",
                "cfg": spec.name,
                "params": int(n_params),
                "agg_mode": agg_mode,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "trip_len": trip_len,
                "p50_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(arr.min()), 2),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "all_finite": finite,
            }
            print(f"[cuda_bench] {row}", flush=True)
            rows.append(row)
        except Exception as e:
            row = {
                "runtime": f"torch_cuda_{dtype_name}",
                "cfg": spec.name,
                "agg_mode": agg_mode,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "error": str(e),
            }
            print(f"[cuda_bench][ERR] {row}", flush=True)
            rows.append(row)
    del model
    torch.cuda.empty_cache()
    return rows


def _dynamic_shapes_for(agg_mode: AggMode) -> dict[str, Any]:
    n_dim = torch.export.Dim("n_nodes", min=2)
    t_dim = torch.export.Dim("n_trips", min=1)
    s_dim = torch.export.Dim("trip_len", min=2)
    base: dict[str, Any] = {
        "x_num": {0: n_dim},
        "x_mask": {0: n_dim},
        "x_cat": {0: n_dim},
        "trip_node_idx": {0: t_dim, 1: s_dim},
        "trip_valid": {0: t_dim, 1: s_dim},
    }
    if agg_mode == "padded_reducemax":
        d_dim = torch.export.Dim("deg_max", min=1)
        base.update(
            {
                "nbr_src": {0: n_dim, 1: d_dim},
                "nbr_type": {0: n_dim, 1: d_dim},
                "nbr_attr": {0: n_dim, 1: d_dim},
                "nbr_mask": {0: n_dim, 1: d_dim},
            }
        )
    else:
        e_dim = torch.export.Dim("n_edges", min=1)
        base.update(
            {
                "edge_src": {0: e_dim},
                "edge_dst": {0: e_dim},
                "edge_type": {0: e_dim},
                "edge_attr": {0: e_dim},
            }
        )
    return base


def _bench_ort_cuda(
    spec_key: str,
    agg_mode: AggMode,
    sizes: list[tuple[int, int, int]],
    tmp_dir: Path,
    warmup: int = 3,
    iters: int = 8,
) -> list[dict[str, Any]]:
    spec = SPECS[spec_key]
    try:
        import onnxruntime as ort
    except Exception as e:
        return [{"runtime": "ort_cuda_fp32", "cfg": spec.name, "agg_mode": agg_mode, "error": f"import ort failed: {e}"}]

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return [
            {
                "runtime": "ort_cuda_fp32",
                "cfg": spec.name,
                "agg_mode": agg_mode,
                "error": f"CUDAExecutionProvider missing; available={ort.get_available_providers()}",
            }
        ]

    onnx_path = tmp_dir / f"{spec.name}_{agg_mode}.onnx"
    cpu_model = DFSTGSN(spec, agg_mode=agg_mode, precision="fp32").cpu().eval()
    sample_feed = make_synthetic_batch_np(n_nodes=128, n_edges=640, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=7, spec=spec)
    sample_inputs = feed_to_torch(sample_feed, torch.device("cpu"), agg_mode)
    names = input_names_for(agg_mode)

    print(f"[ort_cuda] Exporting {onnx_path.name} (opset 18, dynamo=True)...", flush=True)
    torch.onnx.export(
        cpu_model,
        sample_inputs,
        str(onnx_path),
        opset_version=18,
        dynamo=True,
        input_names=names,
        output_names=OUTPUT_NAMES,
        dynamic_shapes=_dynamic_shapes_for(agg_mode),
    )
    onnx_mb = onnx_path.stat().st_size / (1024**2)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    active_providers = sess.get_providers()

    with torch.no_grad():
        ref_out = cpu_model(*sample_inputs)
    got_small = sess.run(None, sample_feed)
    max_abs_diff = max(float(np.max(np.abs(r.numpy() - g))) for r, g in zip(ref_out, got_small))

    rows: list[dict[str, Any]] = []
    for n_nodes, n_edges, trip_len in sizes:
        try:
            feed = make_synthetic_batch_np(n_nodes=n_nodes, n_edges=n_edges, trip_len=trip_len, deg_max=10, agg_mode=agg_mode, seed=42, spec=spec)
            for _ in range(warmup):
                _ = sess.run(None, feed)
            times_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                out = sess.run(None, feed)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times_ms, dtype=np.float64)
            finite = all(bool(np.isfinite(o).all()) for o in out)
            row = {
                "runtime": "ort_cuda_fp32",
                "providers": active_providers,
                "cfg": spec.name,
                "agg_mode": agg_mode,
                "onnx_mb": round(onnx_mb, 2),
                "small_max_abs_diff": round(max_abs_diff, 8),
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "trip_len": trip_len,
                "p50_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(arr.min()), 2),
                "all_finite": finite,
            }
            print(f"[ort_cuda] {row}", flush=True)
            rows.append(row)
        except Exception as e:
            row = {
                "runtime": "ort_cuda_fp32",
                "cfg": spec.name,
                "agg_mode": agg_mode,
                "n_nodes": n_nodes,
                "n_edges": n_edges,
                "error": str(e),
            }
            print(f"[ort_cuda][ERR] {row}", flush=True)
            rows.append(row)
    del sess, cpu_model
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/onnx_cuda_bench"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU_SMOKE"
    torch.set_float32_matmul_precision("high")
    sizes = (
        [(128, 640, 16)]
        if args.smoke_test
        else [(20_000, 120_000, 16), (50_000, 300_000, 16), (100_000, 600_000, 16), (250_000, 1_500_000, 16)]
    )
    spec_keys = ["small"] if args.smoke_test else ["small", "large"]
    aggs: list[AggMode] = ["padded_reducemax"] if args.smoke_test else ["padded_reducemax", "scatter_max"]

    all_rows: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for spec_key in spec_keys:
            for agg in aggs:
                for dt in ("fp32", "bf16", "fp16"):
                    all_rows.extend(
                        _bench_torch_cuda(
                            spec_key,
                            agg,
                            dt,
                            sizes,
                            warmup=2 if args.smoke_test else 3,
                            iters=2 if args.smoke_test else 10,
                        )
                    )
                all_rows.extend(
                    _bench_ort_cuda(
                        spec_key,
                        agg,
                        sizes,
                        args.tmp_dir,
                        warmup=2 if args.smoke_test else 3,
                        iters=2 if args.smoke_test else 8,
                    )
                )
    else:
        print("[cuda_bench] No CUDA available; running CPU signature smoke check only.", flush=True)
        spec = SPECS["small"]
        m = DFSTGSN(spec, agg_mode="padded_reducemax", precision="fp32").eval()
        feed = make_synthetic_batch_np(n_nodes=128, n_edges=640, trip_len=16, deg_max=10, agg_mode="padded_reducemax", seed=7, spec=spec)
        inps = feed_to_torch(feed, torch.device("cpu"), "padded_reducemax")
        with torch.no_grad():
            out = m(*inps)
        all_rows.append({"smoke_ok": True, "params": int(count_parameters(m)), "n_outputs": len(out), "all_finite": all(bool(torch.isfinite(o).all()) for o in out)})

    payload = {
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "rows": all_rows,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[cuda_bench] Wrote {args.out_json} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
