"""Export DF-ST-GSN variants to ONNX opset-18 and check op compatibility + dynamic parity."""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (
    DFSTGSN,
    OUTPUT_NAMES,
    SPECS,
    AggMode,
    PrecisionMode,
    count_parameters,
    feed_to_torch,
    input_names_for,
    make_synthetic_batch_np,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / ".tmp" / "onnx_spike_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _dynamic_shapes(agg_mode: AggMode, use_dynamo: bool):
    n_dim = torch.export.Dim("N", min=2)
    t_dim = torch.export.Dim("T", min=1)
    s_dim = torch.export.Dim("S", min=2)
    e_dim = torch.export.Dim("E", min=1)
    d_dim = torch.export.Dim("D", min=1)
    if use_dynamo:
        # Must match explicit forward() arg names (edge_a..edge_d)
        return {
            "x_num": {0: n_dim},
            "x_mask": {0: n_dim},
            "x_cat": {0: n_dim},
            "trip_node_idx": {0: t_dim, 1: s_dim},
            "trip_valid": {0: t_dim, 1: s_dim},
            "edge_a": ({0: n_dim, 1: d_dim} if agg_mode == "padded_reducemax" else {0: e_dim}),
            "edge_b": ({0: n_dim, 1: d_dim} if agg_mode == "padded_reducemax" else {0: e_dim}),
            "edge_c": ({0: n_dim, 1: d_dim} if agg_mode == "padded_reducemax" else {0: e_dim}),
            "edge_d": ({0: n_dim, 1: d_dim} if agg_mode == "padded_reducemax" else {0: e_dim}),
        }
    # Legacy TorchScript dynamic_axes
    axes = {
        "x_num": {0: "N"},
        "x_mask": {0: "N"},
        "x_cat": {0: "N"},
        "trip_node_idx": {0: "T", 1: "S"},
        "trip_valid": {0: "T", 1: "S"},
    }
    if agg_mode == "padded_reducemax":
        axes["nbr_src"] = {0: "N", 1: "D"}
        axes["nbr_type"] = {0: "N", 1: "D"}
        axes["nbr_attr"] = {0: "N", 1: "D"}
        axes["nbr_mask"] = {0: "N", 1: "D"}
    else:
        axes["edge_src"] = {0: "E"}
        axes["edge_dst"] = {0: "E"}
        axes["edge_type"] = {0: "E"}
        axes["edge_attr"] = {0: "E"}
    for name in OUTPUT_NAMES:
        axes[name] = {0: "N"}
    return axes


def inspect_onnx(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    op_counts = Counter(node.op_type for node in model.graph.node)
    scatter_details = []
    for node in model.graph.node:
        if node.op_type in ("ScatterElements", "ScatterND"):
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            scatter_details.append({"op": node.op_type, "attrs": {k: (v.decode() if isinstance(v, bytes) else v) for k, v in attrs.items()}})
    opsets = {op.domain or "ai.onnx": op.version for op in model.opset_import}
    checker_ok = True
    checker_err = None
    try:
        onnx.checker.check_model(str(path))
    except Exception as exc:
        checker_ok = False
        checker_err = f"{type(exc).__name__}: {exc}"
    # Include external data file size if created
    total_bytes = path.stat().st_size
    ext_path = Path(str(path) + ".data")
    if ext_path.exists():
        total_bytes += ext_path.stat().st_size
    return {
        "opsets": opsets,
        "file_mb": round(total_bytes / (1024 * 1024), 3),
        "has_external_data": ext_path.exists(),
        "total_nodes": len(model.graph.node),
        "scatter_details": scatter_details,
        "key_ops": {
            k: op_counts[k]
            for k in (
                "ScatterElements", "ScatterND", "ReduceMax", "ReduceSum",
                "Gather", "GatherElements", "GatherND",
                "Softmax", "Tanh", "Exp", "Sin", "Cos", "LeakyRelu", "Cast", "MatMul", "Gemm",
            )
            if op_counts[k] > 0
        },
        "all_ops_count": len(op_counts),
        "checker_ok": checker_ok,
        "checker_err": checker_err,
    }


def export_variant(
    spec_key: str,
    agg_mode: AggMode,
    precision: PrecisionMode = "fp32",
    use_dynamo: bool = True,
    opset: int = 18,
    save_name: str | None = None,
) -> dict:
    spec = SPECS[spec_key]
    torch.manual_seed(0)
    model = DFSTGSN(spec=spec, agg_mode=agg_mode, precision=precision).eval()
    n_params = count_parameters(model)

    dummy_feed = make_synthetic_batch_np(n_nodes=64, n_edges=384, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=1, spec=spec)
    dummy_args = feed_to_torch(dummy_feed, torch.device("cpu"), agg_mode)
    in_names = input_names_for(agg_mode)

    fname = save_name or f"dfstgsn_{spec_key}_{agg_mode}_{precision}_{'dynamo' if use_dynamo else 'legacy'}_op{opset}.onnx"
    out_path = OUT_DIR / fname
    ext_path = Path(str(out_path) + ".data")
    if out_path.exists():
        out_path.unlink()
    if ext_path.exists():
        ext_path.unlink()

    res: dict = {
        "spec_key": spec_key,
        "spec_name": spec.name,
        "agg_mode": agg_mode,
        "precision": precision,
        "exporter": "dynamo" if use_dynamo else "legacy",
        "opset": opset,
        "n_params": n_params,
        "onnx_path": str(out_path),
    }

    t0 = time.perf_counter()
    caught_warnings: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            with torch.no_grad():
                if use_dynamo:
                    torch.onnx.export(
                        model,
                        dummy_args,
                        str(out_path),
                        input_names=in_names,
                        output_names=OUTPUT_NAMES,
                        opset_version=opset,
                        dynamic_shapes=_dynamic_shapes(agg_mode, use_dynamo=True),
                        dynamo=True,
                        external_data=False,
                    )
                else:
                    torch.onnx.export(
                        model,
                        dummy_args,
                        str(out_path),
                        input_names=in_names,
                        output_names=OUTPUT_NAMES,
                        opset_version=opset,
                        dynamic_axes=_dynamic_shapes(agg_mode, use_dynamo=False),
                        dynamo=False,
                        do_constant_folding=True,
                    )
            caught_warnings = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in ws})
        res["export_ok"] = True
        res["export_sec"] = round(time.perf_counter() - t0, 3)
        res["warning_count"] = len(caught_warnings)
        res["warnings_sample"] = caught_warnings[:8]
    except Exception as exc:
        res["export_ok"] = False
        res["export_sec"] = round(time.perf_counter() - t0, 3)
        res["export_error"] = f"{type(exc).__name__}: {str(exc)[:1800]}"
        return res

    res["onnx_meta"] = inspect_onnx(out_path)

    # Parity check in Python ORT CPU EP at TWO distinct dynamic shapes (different N, E, T, S)
    try:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])
        parity_checks = []
        test_shapes = [
            {"n_nodes": 128, "n_edges": 768, "trip_len": 16, "deg_max": 10},
            {"n_nodes": 550, "n_edges": 3300, "trip_len": 22, "deg_max": 12},
            {"n_nodes": 2000, "n_edges": 12000, "trip_len": 16, "deg_max": 10},
        ]
        for shp in test_shapes:
            feed = make_synthetic_batch_np(**shp, agg_mode=agg_mode, seed=7, spec=spec)
            with torch.no_grad():
                pt_outs = model(*feed_to_torch(feed, torch.device("cpu"), agg_mode))
            pt_np = {name: t.float().numpy() for name, t in zip(OUTPUT_NAMES, pt_outs)}
            ort_raw = sess.run(OUTPUT_NAMES, feed)
            ort_raw_2 = sess.run(OUTPUT_NAMES, feed)
            ort_np = {name: arr for name, arr in zip(OUTPUT_NAMES, ort_raw)}
            det_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ort_raw, ort_raw_2))

            diffs = {}
            finite_ok = True
            for name in OUTPUT_NAMES:
                diff = float(np.max(np.abs(pt_np[name] - ort_np[name])))
                diffs[name] = diff
                if not np.all(np.isfinite(ort_np[name])):
                    finite_ok = False
            w_mix_err = float(np.max(np.abs(ort_np["w_mix"].sum(axis=-1) - 1.0)))
            f_norm_max = float(np.max(np.linalg.norm(ort_np["factors"], axis=-1)))
            parity_checks.append({
                "shape": shp,
                "max_abs_diff": round(max(diffs.values()), 8),
                "repeat_det_diff_t8": round(det_diff, 8),
                "per_output_max_abs_diff": {k: round(v, 8) for k, v in diffs.items()},
                "all_finite": finite_ok,
                "simplex_max_err": round(w_mix_err, 8),
                "factor_norm_max": round(f_norm_max, 6),
                "w0_range": [round(float(ort_np["w0"].min()), 5), round(float(ort_np["w0"].max()), 5)],
                "sigma_min": round(float(ort_np["sigma"].min()), 5),
            })
        res["ort_cpu_load_ok"] = True
        res["parity"] = parity_checks
    except Exception as exc:
        res["ort_cpu_load_ok"] = False
        res["ort_cpu_error"] = f"{type(exc).__name__}: {str(exc)[:600]}"

    # Test CoreML EP load & op coverage on small shape (don't fail run if unsupported)
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        try:
            so_cm = ort.SessionOptions()
            so_cm.log_severity_level = 3
            cm_sess = ort.InferenceSession(
                str(out_path),
                sess_options=so_cm,
                providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
            )
            feed_sm = make_synthetic_batch_np(n_nodes=128, n_edges=768, trip_len=16, deg_max=10, agg_mode=agg_mode, seed=7, spec=spec)
            t_c = time.perf_counter()
            cm_outs = cm_sess.run(OUTPUT_NAMES, feed_sm)
            cm_ms = (time.perf_counter() - t_c) * 1000.0
            cm_finite = all(np.all(np.isfinite(a)) for a in cm_outs)
            res["coreml_ep"] = {
                "load_ok": True,
                "run_ok": True,
                "providers_active": cm_sess.get_providers(),
                "sm_first_run_ms": round(cm_ms, 2),
                "all_finite": cm_finite,
            }
        except Exception as exc:
            res["coreml_ep"] = {
                "load_ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }

    return res


def main() -> None:
    print(f"PyTorch {torch.__version__} | ONNX {onnx.__version__} | ORT {ort.__version__}")
    print(f"ORT providers: {ort.get_available_providers()}")
    results = []

    matrix = [
        # 1. Compare all 3 scatter/aggregation formulations on small FP32 with dynamo exporter
        ("small", "scatter_max", "fp32", True),
        ("small", "softcap_add", "fp32", True),
        ("small", "padded_reducemax", "fp32", True),
        # 2. Check legacy TorchScript exporter on all 3 agg modes (opset-18) for comparison
        ("small", "scatter_max", "fp32", False),
        ("small", "softcap_add", "fp32", False),
        ("small", "padded_reducemax", "fp32", False),
        # 3. Check mixed precision BF16 and FP16 casts on scatter_max & softcap_add
        ("small", "scatter_max", "bf16_mixed", True),
        ("small", "softcap_add", "fp16_mixed", True),
        ("small", "padded_reducemax", "bf16_mixed", True),
        # 4. Large backbone (L=6, d=256) exports
        ("large", "scatter_max", "fp32", True),
        ("large", "softcap_add", "fp32", True),
        ("large", "padded_reducemax", "fp32", True),
    ]

    for spec_key, agg_mode, precision, use_dynamo in matrix:
        tag = f"{spec_key} | {agg_mode} | {precision} | {'dynamo' if use_dynamo else 'legacy'}"
        print(f"\n=== Exporting: {tag} ===", flush=True)
        r = export_variant(spec_key, agg_mode, precision, use_dynamo=use_dynamo, opset=18)
        results.append(r)
        if r.get("export_ok"):
            m = r["onnx_meta"]
            p0 = r.get("parity", [{}])[0].get("max_abs_diff", "ERR")
            p1 = r.get("parity", [{}, {}])[1].get("max_abs_diff", "ERR")
            cm = r.get("coreml_ep", {})
            print(
                f"  OK params={r['n_params']:,} size={m['file_mb']}MB nodes={m['total_nodes']} "
                f"checker={m['checker_ok']} scatter={m['scatter_details']} "
                f"key_ops={m['key_ops']} parity=({p0}, {p1}) coreml_ok={cm.get('run_ok', False)}",
                flush=True,
            )
            if not m["checker_ok"]:
                print(f"  CHECKER ERR: {m['checker_err']}", flush=True)
            if not r.get("ort_cpu_load_ok"):
                print(f"  ORT CPU ERR: {r.get('ort_cpu_error')}", flush=True)
        else:
            print(f"  EXPORT FAILED: {r.get('export_error')}", flush=True)

    out_json = OUT_DIR / "export_parity.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved export/parity results to {out_json}")


if __name__ == "__main__":
    main()
