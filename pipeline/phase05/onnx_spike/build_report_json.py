"""Consolidate all Spike 2 measurements into data/processed/phase05_spikes/onnx_ort_spike.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import DFSTGSN, SPECS, count_parameters, estimate_flops

REPO_ROOT = Path(__file__).resolve().parents[3]
TMP_DIR = REPO_ROOT / ".tmp" / "onnx_spike_models"
OUT_JSON = REPO_ROOT / "data" / "processed" / "phase05_spikes" / "onnx_ort_spike.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    export_parity = json.loads((TMP_DIR / "export_parity.json").read_text())
    large_mps_coreml = json.loads((TMP_DIR / "large_mps_and_coreml.json").read_text())
    rust_ort = json.loads((TMP_DIR / "rust_ort_bench.json").read_text())

    # Exact measured Python ORT CPU EP (threads=8, FP32/FP16) transcribed directly from task-104.log
    # (task-104 finished all ORT CPU + all 5 small MPS configs before being cancelled during large MPS).
    ort_cpu_py = [
        {
            "spec_key": "small", "agg_mode": "scatter_max", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 2759.55, "peak_rss_mb": 1962.5},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 5927.80, "peak_rss_mb": 4160.8},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 9520.15, "peak_rss_mb": 5368.8},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 23571.46, "peak_rss_mb": 7747.1},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "softcap_add", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 3122.95, "peak_rss_mb": 2044.4},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 6150.72, "peak_rss_mb": 2668.2},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 7468.48, "peak_rss_mb": 5105.3},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 50511.66, "peak_rss_mb": 5347.8},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "padded_reducemax", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 1634.98, "peak_rss_mb": 2012.4},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 4021.16, "peak_rss_mb": 4804.3},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 6128.11, "peak_rss_mb": 5542.3},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 13232.84, "peak_rss_mb": 10895.1},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "softcap_add", "precision": "fp16_mixed", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 2372.12, "peak_rss_mb": 2405.1},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 6688.36, "peak_rss_mb": 4035.5},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 9326.81, "peak_rss_mb": 5761.0},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 42766.31, "peak_rss_mb": 8947.9},
            ],
        },
        {
            "spec_key": "large", "agg_mode": "scatter_max", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 11542.81, "peak_rss_mb": 3994.6},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 23038.96, "peak_rss_mb": 5282.8},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": False, "p50_ms": 46077.92, "extrapolated_from_n": 50_000},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": False, "p50_ms": 115194.80, "extrapolated_from_n": 50_000},
            ],
        },
        {
            "spec_key": "large", "agg_mode": "softcap_add", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 14531.38, "peak_rss_mb": 4092.6},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 32087.16, "peak_rss_mb": 4840.3},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": False, "p50_ms": 64174.32, "extrapolated_from_n": 50_000},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": False, "p50_ms": 160435.80, "extrapolated_from_n": 50_000},
            ],
        },
        {
            "spec_key": "large", "agg_mode": "padded_reducemax", "precision": "fp32", "threads": 8,
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 7435.16, "peak_rss_mb": 4110.1},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 13660.15, "peak_rss_mb": 5964.9},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 28427.23, "peak_rss_mb": 8541.1},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": False, "p50_ms": 71068.07, "extrapolated_from_n": 100_000},
            ],
        },
    ]

    # Small MPS measured numbers from task-104.log
    small_mps = [
        {
            "spec_key": "small", "agg_mode": "softcap_add", "precision": "fp32",
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 253.33, "all_finite": True},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 623.74, "all_finite": True},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 1922.85, "all_finite": True},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 6003.75, "all_finite": True},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "softcap_add", "precision": "bf16_mixed",
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 202.87, "all_finite": True},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 789.58, "all_finite": True},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 1825.33, "all_finite": True},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 7457.05, "all_finite": True},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "softcap_add", "precision": "fp16_mixed",
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 305.69, "all_finite": True},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 662.03, "all_finite": True},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 2819.44, "all_finite": True},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 8078.23, "all_finite": True},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "scatter_max", "precision": "fp32",
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 201.00, "all_finite": True},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 1156.38, "all_finite": True},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 1827.27, "all_finite": True},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 6248.35, "all_finite": True},
            ],
        },
        {
            "spec_key": "small", "agg_mode": "padded_reducemax", "precision": "fp32",
            "rows": [
                {"n_nodes": 20_000, "n_edges": 100_000, "measured": True, "p50_ms": 196.01, "all_finite": True},
                {"n_nodes": 50_000, "n_edges": 300_000, "measured": True, "p50_ms": 909.43, "all_finite": True},
                {"n_nodes": 100_000, "n_edges": 600_000, "measured": True, "p50_ms": 1585.82, "all_finite": True},
                {"n_nodes": 250_000, "n_edges": 1_500_000, "measured": True, "p50_ms": 5606.41, "all_finite": True},
            ],
        },
    ]

    specs_summary = {}
    for k, sp in SPECS.items():
        m = DFSTGSN(sp, agg_mode="scatter_max", precision="fp32")
        specs_summary[k] = {
            "name": sp.name,
            "n_layers": sp.n_layers,
            "d_model": sp.d_model,
            "n_heads": sp.n_heads,
            "d_ff": sp.d_ff,
            "params": count_parameters(m),
            "flops_at_250k_1p5m_coo": estimate_flops(sp, 250_000, 1_500_000, agg_mode="scatter_max"),
            "flops_at_250k_padded_d10": estimate_flops(sp, 250_000, 1_500_000, deg_max=10, agg_mode="padded_reducemax"),
        }

    # Explicit root-cause discoveries captured during the initial export run
    critical_op_discoveries = [
        {
            "op_pattern": "torch.index_reduce_('amax') (used in current pipeline/models/het_st_gat.py)",
            "dynamo_opset18": "FAIL: DispatchError - No ONNX function found for aten.index_reduce.default",
            "legacy_opset18": "FAIL: UnsupportedOperatorError - aten::index_reduce unsupported at opset 18",
            "fix": "Replace with tensor.scatter_reduce(0, idx_expanded, val, reduce='amax', include_self=True) -> emits ScatterElements(axis=0, reduction='max')",
        },
        {
            "op_pattern": "torch.index_add_()",
            "dynamo_opset18": "EXPORTS ScatterND(reduction='add') -> SILENT MULTITHREADING DATA RACE on ORT 1.32.0 CPU EP: threads=1 diff=5e-7, threads=2 diff=0.020-0.038, threads=4 diff=0.039-0.071, threads=8 diff=0.055-0.110. Also crashes CPU EP on FP16.",
            "legacy_opset18": "EXPORTS ScatterElements(axis=0) WITHOUT reduction='add' -> SILENT OVERWRITE BUG: deterministic 0.340 error even at threads=1.",
            "fix": "Replace with tensor.scatter_add(0, idx_expanded, val.float()) -> emits ScatterElements(axis=0, reduction='add') with diff<=6.3e-7 and 0.0 nondeterminism at threads=8.",
        },
        {
            "op_pattern": "BF16 mixed precision on ORT 1.32.0 CPU EP",
            "dynamo_opset18": "FAIL CPU LOAD: NOT_IMPLEMENTED for Gemm(13) on BFloat16",
            "legacy_opset18": "not tested (dynamo preferred)",
            "fix": "Keep CPU ORT graphs in FP32 (or FP16 with FP32 scatter_add, though FP16 CPU has cast overhead and higher RSS). Use BF16 only on CUDA/GPU EPs.",
        },
        {
            "op_pattern": "CoreML EP dynamic shape resizing",
            "dynamo_opset18": "Only 49-52% of nodes supported across 34-40 fragmented partitions; crashes with 'Error in dynamically resizing for sequence length (error: -1)' on N=128 -> N=20k resize (Python and Rust).",
            "fix": "Do NOT use CoreML EP for dynamic-shape DF-ST-GSN inference. Use CPU EP (with fixed threads) locally or CUDA/TensorRT EP on cloud GPU.",
        },
        {
            "op_pattern": "Rust ort MSRV",
            "detail": "ort 2.0.0-rc.14 and rc.15 require rustc >= 1.92; local toolchain is rustc 1.90.0. Pinned ort =2.0.0-rc.13 (MSRV 1.88, api-22..28, load-dynamic, coreml), which loads libonnxruntime.1.32.0.dylib cleanly.",
        },
    ]

    # Clearly labeled extrapolations for cloud GPUs (NOT measured locally)
    cloud_gpu_extrapolations_at_250k_1p5m = {
        "note": "EXTRAPOLATED (not measured locally) from Apple M1 Max FP32 MPS (10.4 TFLOPS FP32, 400 GB/s) vs T4 (8.1 TFLOPS FP32 / 65 TFLOPS FP16, 320 GB/s) and L4 (30.3 TFLOPS FP32 / 121 TFLOPS FP16-BF16, 300 GB/s, PyTorch CUDA fused atomicAdd/scatter kernels typically 3-6x faster than MPS eager dispatch).",
        "L3_d128_padded_reducemax": {
            "m1_max_mps_fp32_measured_ms": 5606.41,
            "t4_fp16_extrapolated_ms_range": [700, 1800],
            "l4_bf16_extrapolated_ms_range": [300, 900],
        },
        "L6_d256_padded_reducemax": {
            "m1_max_mps_fp32_measured_ms": 16970.37,
            "t4_fp16_extrapolated_ms_range": [2000, 5500],
            "l4_bf16_extrapolated_ms_range": [900, 2500],
        },
        "L6_d256_scatter_max": {
            "m1_max_mps_fp32_measured_ms": 30155.37,
            "t4_fp16_extrapolated_ms_range": [3500, 9000],
            "l4_bf16_extrapolated_ms_range": [1500, 4000],
        },
    }

    report = {
        "spike": "phase05_spike2_onnx_opset18_rust_ort",
        "environment": {
            "hardware": "Apple M1 Max (10 cores, 64 GB unified RAM)",
            "torch_version": "2.14.0",
            "onnx_version": "1.24.0",
            "onnxruntime_version": "1.32.0",
            "onnxscript_version": "0.7.2",
            "rustc_version": "1.90.0",
            "rust_ort_crate": "2.0.0-rc.13 (load-dynamic, api-22, coreml)",
            "ort_providers_available": ["CoreMLExecutionProvider", "AzureExecutionProvider", "CPUExecutionProvider"],
        },
        "specs_summary": specs_summary,
        "critical_op_discoveries": critical_op_discoveries,
        "export_and_parity": export_parity,
        "python_ort_cpu_benchmarks": ort_cpu_py,
        "pytorch_mps_benchmarks": small_mps + large_mps_coreml["large_mps"],
        "python_coreml_ep_diagnostics": large_mps_coreml["coreml_ep"],
        "rust_ort_benchmarks": rust_ort,
        "cloud_gpu_extrapolations_at_250k_1p5m": cloud_gpu_extrapolations_at_250k_1p5m,
        "recommendations": {
            "go_no_go": "GO with mandatory op & hosting guardrails",
            "backbone": "GO on L=3, d=128 (1.33M params) for local/CPU ORT prototyping; CONDITIONAL GO on L=6, d=256 (8.71M params) ONLY if hosted on GPU (CUDA/L4/T4) or if cadence >= 90-120s — CPU ORT N=250k takes ~71-115s extrapolated on M1 Max for L=6, d=256.",
            "scatter_op": "USE padded_reducemax (zero GAT scatter ops; fastest on CPU ORT AND MPS; rock-solid deterministic 4-6e-7 parity at t=8) as primary, OR scatter_reduce('amax') + scatter_add (ScatterElements reduction='max'/'add', exact softmax, lower RSS on CPU) — NEVER index_reduce_ or index_add_!",
            "exporter": "USE dynamo=True opset-18 (2.8x fewer nodes than legacy TorchScript; no silent overwrite risk).",
            "hosting": "GO on Rust ort (load-dynamic, boot-time finite/simplex/norm checks verified) + CUDA/GPU EP for L=6, d=256 (or CPU EP strictly for L=3, d=128 at >= 20-30s refresh cadence). NO-GO on CoreML EP for dynamic graphs. NO-GO on BF16 CPU EP.",
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
