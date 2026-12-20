"""Isolated $0 local post-training speedup benchmark for `models_v7`.

Replays the exact 12-frame live vault window used in
`data/processed/benchmarks_v7/live_vault_ab_v5_v6_v7.json`, measures per-stage
inference latency inside both the parent CPU process and the isolated PyTorch
MPS `--gnn-worker` subprocess, and computes paired cluster bootstrap deltas
(1,000 resamples) vs baseline `v7`.

Does NOT modify any frozen model directory (`models/`, `models_v4/`,
`models_v5/`, `models_v6/`, `models_v7/`, `benchmarks*/`). Test configs and
truncated booster copies live strictly under `/tmp/` and are cleaned up.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.eval_live_vault_ab import (  # noqa: E402
    AUDIT_DB_PATH,
    DEFAULT_OB40_DIR,
    MODELS_V7_DIR,
    _build_transfer_pairs,
    _compute_marginals_table,
    _ece_10bin,
    _fast_roc_auc,
    _find_causal_ob_snapshot,
    _mc_copula_transfer_probs_torch,
    _paired_cluster_bootstrap,
    _per_row_crps,
    _scan_ob40_archive,
)
from pipeline.models.common import NUM_BINS  # noqa: E402

BASELINE_VAULT_FIRST_TS = 1797596752
BASELINE_VAULT_LAST_TS = 1797782762
BASELINE_EVAL_FRAME_IDS = [
    1347,
    1381,
    1416,
    1450,
    1485,
    1519,
    1554,
    1588,
    1623,
    1657,
    1692,
    1727,
]
DEFAULT_TMP_ROOT = Path("/tmp/v7_speedup_replay")


def _write_worker_wrapper(wrapper_path: Path) -> None:
    """Write an isolated subprocess wrapper around `_run_gnn_worker` with timing/gating/autocast hooks."""
    code = r'''
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["RTRP_BENCH_ROOT"])
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from pipeline import rt_inference_daemon as rtd

timing_log = Path(os.environ["RTRP_WORKER_TIMING_JSONL"])
gate_rv150 = os.environ.get("RTRP_GATE_ITER7_RV150", "0") == "1"
autocast_mode = os.environ.get("RTRP_MPS_AUTOCAST", "").strip().lower()
autocast_targets = {
    s.strip() for s in os.environ.get("RTRP_MPS_AUTOCAST_TARGETS", "iter7,iter9,hurdle_moln,seq_gnn").split(",") if s.strip()
}

def _sync_mps(dev):
    if hasattr(dev, "type") and dev.type == "mps":
        torch.mps.synchronize()

def _make_ac_ctx(dev, name):
    import contextlib
    if not autocast_mode or name not in autocast_targets or not (hasattr(dev, "type") and dev.type == "mps"):
        return contextlib.nullcontext()
    if autocast_mode == "fp16":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    if autocast_mode == "bf16":
        return torch.autocast(device_type="mps", dtype=torch.bfloat16)
    return contextlib.nullcontext()

_orig_het_pred = rtd._HetStGatTier.predict_on_graph
_orig_moln_pred = rtd._HurdleMoLNTier.predict
_orig_seq_pred = rtd._SeqGnnTier.predict_on_graph

_cur_rec = {}

def _slice_induced_subgraph(graph_cpu, keep_mask_np):
    """Build induced subgraph keeping only nodes where keep_mask_np is True."""
    n = len(keep_mask_np)
    keep_idx = np.flatnonzero(keep_mask_np).astype(np.int64)
    old_to_new = np.full(n, -1, dtype=np.int64)
    old_to_new[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
    keep_t = torch.from_numpy(keep_idx)
    old_to_new_t = torch.from_numpy(old_to_new)
    new_ei = {}
    new_ea = {}
    for et, ei in graph_cpu["edge_index_dict"].items():
        ea = graph_cpu["edge_attr_dict"][et]
        if ei.numel() == 0:
            new_ei[et] = ei
            new_ea[et] = ea
            continue
        src = old_to_new_t[ei[0]]
        dst = old_to_new_t[ei[1]]
        m = (src >= 0) & (dst >= 0)
        new_ei[et] = torch.stack([src[m], dst[m]], dim=0)
        new_ea[et] = ea[m]
    sub = {
        "x_num": graph_cpu["x_num"][keep_t],
        "x_mask": graph_cpu["x_mask"][keep_t],
        "x_cat": graph_cpu["x_cat"][keep_t],
        "h_arr_min": graph_cpu["h_arr_min"][keep_t],
        "edge_index_dict": new_ei,
        "edge_attr_dict": new_ea,
    }
    return sub, keep_idx

def _timed_het_pred(self, graph_cpu, prior_logits_np, prior_cancel_np, prior_extra_np, h_arr_raw, is_regional):
    _sync_mps(self.device)
    t0 = time.perf_counter()
    do_gate = gate_rv150 and self.tier_name == "iter7"
    if do_gate:
        reg_b = np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5
        h_f = np.nan_to_num(np.asarray(h_arr_raw, dtype=np.float64), nan=60.0)
        # Keep FV (all horizons) and RV (>150m); skip RV (<=150m)
        keep_mask = (~reg_b) | (h_f > 150.0)
        n = len(keep_mask)
        n_keep = int(np.sum(keep_mask))
        _cur_rec["iter7_n_total"] = n
        _cur_rec["iter7_n_kept"] = n_keep
        if n_keep == 0:
            prior_lp = rtd._log_softmax_np(prior_logits_np).astype(np.float32)
            pmf_p = np.exp(prior_lp.astype(np.float64))
            pmf_p /= np.maximum(pmf_p.sum(axis=1, keepdims=True), 1e-12)
            p_can_p = rtd._sigmoid_np(prior_cancel_np.astype(np.float64))
            lcan_p = np.clip(rtd._logit_np(p_can_p), -15.0, 15.0).astype(np.float32)
            L_p = np.zeros((n, 16), dtype=np.float64)
            _cur_rec["iter7_s"] = time.perf_counter() - t0
            return pmf_p, p_can_p, prior_lp, lcan_p, L_p
        sub_g, keep_idx = _slice_induced_subgraph(graph_cpu, keep_mask)
        with _make_ac_ctx(self.device, self.tier_name):
            pmf_k, pcan_k, lp_k, lcan_k, L_k = _orig_het_pred(
                self, sub_g,
                prior_logits_np[keep_idx],
                prior_cancel_np[keep_idx],
                prior_extra_np[keep_idx],
                h_arr_raw[keep_idx],
                is_regional[keep_idx],
            )
        # Fill skipped rows with prior (PMF weight is 0.0 on RV|<=150m; cancel uses prior/stacker)
        prior_lp = rtd._log_softmax_np(prior_logits_np).astype(np.float32)
        pmf_full = np.exp(prior_lp.astype(np.float64))
        pmf_full /= np.maximum(pmf_full.sum(axis=1, keepdims=True), 1e-12)
        pcan_full = rtd._sigmoid_np(prior_cancel_np.astype(np.float64))
        lcan_full = np.clip(rtd._logit_np(pcan_full), -15.0, 15.0).astype(np.float32)
        L_full = np.zeros((n, L_k.shape[1]), dtype=np.float64)
        pmf_full[keep_idx] = pmf_k
        pcan_full[keep_idx] = pcan_k
        prior_lp[keep_idx] = lp_k
        lcan_full[keep_idx] = lcan_k
        L_full[keep_idx] = L_k
        _sync_mps(self.device)
        _cur_rec["iter7_s"] = time.perf_counter() - t0
        return pmf_full, pcan_full, prior_lp, lcan_full, L_full

    with _make_ac_ctx(self.device, self.tier_name):
        out = _orig_het_pred(self, graph_cpu, prior_logits_np, prior_cancel_np, prior_extra_np, h_arr_raw, is_regional)
    _sync_mps(self.device)
    _cur_rec[f"{self.tier_name}_s"] = time.perf_counter() - t0
    if not np.all(np.isfinite(out[0])) or not np.all(np.isfinite(out[3])):
        _cur_rec[f"{self.tier_name}_nonfinite"] = int(_cur_rec.get(f"{self.tier_name}_nonfinite", 0)) + 1
    return out

def _timed_moln_pred(self, x_num, x_mask, x_cat, batch_size=16384):
    _sync_mps(self.device)
    t0 = time.perf_counter()
    with _make_ac_ctx(self.device, "hurdle_moln"):
        out = _orig_moln_pred(self, x_num, x_mask, x_cat, batch_size=batch_size)
    _sync_mps(self.device)
    _cur_rec["hurdle_moln_s"] = time.perf_counter() - t0
    if not np.all(np.isfinite(out[0])) or not np.all(np.isfinite(out[1])):
        _cur_rec["hurdle_moln_nonfinite"] = int(_cur_rec.get("hurdle_moln_nonfinite", 0)) + 1
    return out

def _timed_seq_pred(self, graph_cpu, prior_logits_np, prior_cancel_np, prior_extra_np):
    _sync_mps(self.device)
    t0 = time.perf_counter()
    with _make_ac_ctx(self.device, "seq_gnn"):
        out = _orig_seq_pred(self, graph_cpu, prior_logits_np, prior_cancel_np, prior_extra_np)
    _sync_mps(self.device)
    _cur_rec["seq_gnn_s"] = time.perf_counter() - t0
    if not np.all(np.isfinite(out[0])) or not np.all(np.isfinite(out[1])):
        _cur_rec["seq_gnn_nonfinite"] = int(_cur_rec.get("seq_gnn_nonfinite", 0)) + 1
    return out

# Patch np.load and np.savez inside _run_gnn_worker cleanly by wrapping via stdout hook?
# Even simpler: wrap _HetStGatTier.predict_on_graph, _HurdleMoLNTier.predict, _SeqGnnTier.predict_on_graph
# and flush _cur_rec whenever _run_gnn_worker prints {"ok": true} to real stdout.
_real_stdout = sys.stdout
class _HookStdout:
    def write(self, s):
        if '{"ok": true}' in s or '"ok": true' in s:
            if _cur_rec:
                with timing_log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(_cur_rec) + "\n")
                _cur_rec.clear()
        return _real_stdout.write(s)
    def flush(self):
        return _real_stdout.flush()

rtd._HetStGatTier.predict_on_graph = _timed_het_pred
rtd._HurdleMoLNTier.predict = _timed_moln_pred
rtd._SeqGnnTier.predict_on_graph = _timed_seq_pred

# Patch numpy load/savez timing only inside gnn_worker loop
_orig_npload = np.load
_orig_npsavez = np.savez
def _timed_npload(*args, **kwargs):
    t0 = time.perf_counter()
    res = _orig_npload(*args, **kwargs)
    _cur_rec["w_load_s"] = _cur_rec.get("w_load_s", 0.0) + (time.perf_counter() - t0)
    return res
def _timed_npsavez(*args, **kwargs):
    t0 = time.perf_counter()
    res = _orig_npsavez(*args, **kwargs)
    _cur_rec["w_save_s"] = _cur_rec.get("w_save_s", 0.0) + (time.perf_counter() - t0)
    return res
rtd.np.load = _timed_npload
rtd.np.savez = _timed_npsavez

# Parse --gnn-worker args matching rt_inference_daemon.py
import argparse
p = argparse.ArgumentParser()
p.add_argument("--gnn-worker", action="store_true")
p.add_argument("--models-dir", type=Path, required=True)
p.add_argument("--scaler-path", type=Path, required=True)
p.add_argument("--scaler-npz-out", type=Path, required=True)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--v2-models-dir", type=Path, default=None)
p.add_argument("--v2-scaler-path", type=Path, default=None)
p.add_argument("--v2-scaler-npz-out", type=Path, default=None)
p.add_argument("--moln-scaler-npz-out", type=Path, default=None)
args, _ = p.parse_known_args()

sys.stdout = _HookStdout()
rtd._run_gnn_worker(
    models_dir=args.models_dir,
    scaler_path=args.scaler_path,
    scaler_npz_out=args.scaler_npz_out,
    n_threads=args.threads,
    v2_models_dir=args.v2_models_dir,
    v2_scaler_path=args.v2_scaler_path,
    v2_scaler_npz_out=args.v2_scaler_npz_out,
    moln_scaler_npz_out=args.moln_scaler_npz_out,
)
'''
    wrapper_path.write_text(code, encoding="utf-8")


def _prepare_exact_via_eval_live_vault_ab(
    *,
    threads: int,
    tmp_root: Path,
) -> tuple[Any, ...]:
    """Reuse `eval_live_vault_ab._prepare_vault_and_gt` directly, pinning the exact 423-frame window and 12 frame_ids."""
    import sqlite3 as _sq
    from pipeline import eval_live_vault_ab as elv

    orig_connect = _sq.connect
    orig_select = elv._select_eval_indices

    class _FilteredCursor:
        def __init__(self, real_cur: Any) -> None:
            self._cur = real_cur

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
            if "FROM frames" in sql and "pb_vault_path IS NOT NULL" in sql and "captured_ts" in sql:
                sql = sql.replace(
                    "WHERE pb_vault_path IS NOT NULL",
                    f"WHERE pb_vault_path IS NOT NULL AND captured_ts >= {BASELINE_VAULT_FIRST_TS} AND captured_ts <= {BASELINE_VAULT_LAST_TS}",
                )
            return self._cur.execute(sql, params) if params else self._cur.execute(sql)

        def fetchall(self) -> Any:
            return self._cur.fetchall()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._cur, name)

    class _FilteredConn:
        def __init__(self, real_con: Any) -> None:
            self._con = real_con

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
            return _FilteredCursor(self._con.cursor()).execute(sql, params)

        def cursor(self) -> Any:
            return _FilteredCursor(self._con.cursor())

        def close(self) -> None:
            return self._con.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._con, name)

    def _patched_connect(database: Any, *args: Any, **kwargs: Any) -> Any:
        con = orig_connect(database, *args, **kwargs)
        if str(AUDIT_DB_PATH) in str(database):
            return _FilteredConn(con)
        return con

    def _patched_select(captured_ts_list: list[int], n_frames: int) -> list[int]:
        con = orig_connect(f"file:{AUDIT_DB_PATH}?mode=ro", uri=True)
        try:
            rows = con.execute(
                """
                SELECT frame_id, captured_ts, pb_vault_path
                FROM frames
                WHERE pb_vault_path IS NOT NULL
                  AND captured_ts >= ?
                  AND captured_ts <= ?
                ORDER BY captured_ts ASC
                """,
                (BASELINE_VAULT_FIRST_TS, BASELINE_VAULT_LAST_TS),
            ).fetchall()
        finally:
            con.close()
        kept = [
            int(r[0])
            for r in rows
            if (Path(r[2]) if Path(r[2]).is_absolute() else (ROOT / r[2])).exists()
        ]
        fid_to_idx = {fid: i for i, fid in enumerate(kept)}
        assert len(kept) == 423, f"Expected 423 baseline frames, got {len(kept)}"
        idxs = [fid_to_idx[fid] for fid in BASELINE_EVAL_FRAME_IDS]
        assert len(idxs) == len(BASELINE_EVAL_FRAME_IDS)
        return idxs

    elv.sqlite3.connect = _patched_connect
    elv._select_eval_indices = _patched_select
    try:
        return elv._prepare_vault_and_gt(n_frames=12, threads=threads, tmp_root=tmp_root)
    finally:
        elv.sqlite3.connect = orig_connect
        elv._select_eval_indices = orig_select


def _make_iter7_gated_models_dir(src_dir: Path, dst_dir: Path) -> None:
    """Create temporary models_v7 copy with iter7 weight zeroed on RV|<=150m in ensemble_config.json."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        if child.name == "iter9_ens":
            continue
        (dst_dir / child.name).symlink_to(child.resolve())
    ens_dst = dst_dir / "iter9_ens"
    ens_dst.mkdir(parents=True, exist_ok=True)
    for child in (src_dir / "iter9_ens").iterdir():
        if child.name == "ensemble_config.json":
            cfg = json.loads(child.read_text(encoding="utf-8"))
            for bkt in ("RV|<=30m", "RV|30_90m", "RV|90_150m"):
                wmap = dict(cfg["weights_by_bucket"][bkt])
                wmap["iter7"] = 0.0
                s = sum(wmap.values())
                cfg["weights_by_bucket"][bkt] = {k: round(v / s, 8) for k, v in wmap.items()}
            (ens_dst / "ensemble_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        else:
            (ens_dst / child.name).symlink_to(child.resolve())


def _make_truncated_models_dir(src_dir: Path, dst_dir: Path, frac: float) -> dict[str, Any]:
    """Create temporary models_v7 copy truncating iter5 delay & iter6 LightGBM trees to `frac`."""
    import lightgbm as lgb

    if dst_dir.exists():
        shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"frac": frac, "iter5": {}, "iter6_count": 0}
    for child in src_dir.iterdir():
        if child.name in ("iter5", "iter6"):
            continue
        (dst_dir / child.name).symlink_to(child.resolve())

    # iter5: truncate fv_delay_lgbm.txt & rv_delay_lgbm.txt, symlink everything else (incl. cancel_lgbm.txt)
    i5_dst = dst_dir / "iter5"
    i5_dst.mkdir(parents=True, exist_ok=True)
    for child in (src_dir / "iter5").iterdir():
        if child.name in ("fv_delay_lgbm.txt", "rv_delay_lgbm.txt"):
            bst = lgb.Booster(model_file=str(child))
            n_iter = int(bst.current_iteration())
            keep_iter = max(1, int(round(n_iter * frac)))
            out_p = i5_dst / child.name
            bst.save_model(str(out_p), num_iteration=keep_iter)
            info["iter5"][child.name] = {"orig_iter": n_iter, "keep_iter": keep_iter}
        else:
            (i5_dst / child.name).symlink_to(child.resolve())

    # iter6: truncate all *_lgb.txt heads
    i6_dst = dst_dir / "iter6"
    i6_dst.mkdir(parents=True, exist_ok=True)
    for child in (src_dir / "iter6").iterdir():
        if child.name.endswith("_lgb.txt"):
            bst = lgb.Booster(model_file=str(child))
            n_iter = int(bst.current_iteration())
            keep_iter = max(1, int(round(n_iter * frac)))
            out_p = i6_dst / child.name
            bst.save_model(str(out_p), num_iteration=keep_iter)
            info["iter6_count"] += 1
        else:
            (i6_dst / child.name).symlink_to(child.resolve())
    return info


def _run_variant_replay(
    *,
    variant: str,
    model_dir: Path,
    eval_indices: list[int],
    gtfs_cache: Any,
    gt_map: dict[str, Any],
    warmup_records: list[dict[str, Any]],
    eval_meta_by_fid: dict[int, dict[str, Any]],
    threads: int,
    tmp_root: Path,
    wrapper_path: Path,
    disable_tl2cgen: bool = False,
    gate_iter7_rv150: bool = False,
    mps_autocast: str = "",
    mps_autocast_targets: str = "iter7,iter9,hurdle_moln,seq_gnn",
) -> tuple[dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]], dict[str, Any]]:
    from pipeline.openboards_poller import OpenBoardsPoller
    from pipeline import rt_inference_daemon as rtd

    env_backup = {}
    set_env = {
        "RTRP_BENCH_ROOT": str(ROOT),
        "RTRP_GATE_ITER7_RV150": "1" if gate_iter7_rv150 else "0",
        "RTRP_MPS_AUTOCAST": mps_autocast,
        "RTRP_MPS_AUTOCAST_TARGETS": mps_autocast_targets,
    }
    if disable_tl2cgen:
        set_env["DISABLE_TL2CGEN"] = "1"
    else:
        set_env["DISABLE_TL2CGEN"] = "0"
    w_timing_path = tmp_root / f"worker_timing_{variant}.jsonl"
    if w_timing_path.exists():
        w_timing_path.unlink()
    set_env["RTRP_WORKER_TIMING_JSONL"] = str(w_timing_path)

    for k, v in set_env.items():
        env_backup[k] = os.environ.get(k)
        os.environ[k] = v

    # Intercept ONLY the gnn-worker Popen call to invoke our timing/gating/autocast wrapper
    orig_popen = subprocess.Popen

    def _patched_popen(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "--gnn-worker" in cmd:
            gi = cmd.index("--gnn-worker")
            new_cmd = [cmd[0], "-u", str(wrapper_path)] + list(cmd[gi:])
            return orig_popen(new_cmd, *args, **kwargs)
        return orig_popen(cmd, *args, **kwargs)

    subprocess.Popen = _patched_popen  # type: ignore[assignment]
    rtd.subprocess.Popen = _patched_popen  # type: ignore[assignment]

    # Parent stage timers
    parent_timings: list[dict[str, float]] = []
    cur_pt: dict[str, float] = {}
    orig_build_g = rtd.build_live_gnn_graph_np
    orig_build_m = rtd.build_moln_inputs_np
    orig_priors = rtd.compute_v2_priors_block
    orig_t5_pred = rtd._Iter5Tier.predict
    orig_t6_pred = rtd._Iter6Tier.predict
    orig_gnn_pred = rtd._GnnWorkerClient.predict
    orig_assemble = rtd.LiveModelEngine._assemble_single_version_outputs
    orig_ens_pred = rtd.LiveModelEngine._predict_iter8_or_iter9_ens

    def _w_build_g(*a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_build_g(*a, **kw)
        cur_pt["graph_np_s"] = cur_pt.get("graph_np_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_build_m(*a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_build_m(*a, **kw)
        cur_pt["moln_np_s"] = cur_pt.get("moln_np_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_priors(*a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_priors(*a, **kw)
        cur_pt["priors_s"] = cur_pt.get("priors_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_t5(self: Any, *a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_t5_pred(self, *a, **kw)
        cur_pt["iter5_s"] = cur_pt.get("iter5_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_t6(self: Any, *a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_t6_pred(self, *a, **kw)
        cur_pt["iter6_s"] = cur_pt.get("iter6_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_gnn(self: Any, *a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_gnn_pred(self, *a, **kw)
        cur_pt["gnn_ipc_wall_s"] = cur_pt.get("gnn_ipc_wall_s", 0.0) + (time.perf_counter() - t)
        return out

    @staticmethod  # type: ignore[misc]
    def _w_assemble(*a: Any, **kw: Any) -> Any:
        t = time.perf_counter()
        out = orig_assemble(*a, **kw)
        cur_pt["assembly_s"] = cur_pt.get("assembly_s", 0.0) + (time.perf_counter() - t)
        return out

    def _w_ens(self: Any, *a: Any, **kw: Any) -> Any:
        cur_pt.clear()
        t = time.perf_counter()
        out = orig_ens_pred(self, *a, **kw)
        cur_pt["model_total_s"] = time.perf_counter() - t
        parent_timings.append(dict(cur_pt))
        return out

    rtd.build_live_gnn_graph_np = _w_build_g
    rtd.build_moln_inputs_np = _w_build_m
    rtd.compute_v2_priors_block = _w_priors
    rtd._Iter5Tier.predict = _w_t5
    rtd._Iter6Tier.predict = _w_t6
    rtd._GnnWorkerClient.predict = _w_gnn
    rtd.LiveModelEngine._assemble_single_version_outputs = _w_assemble
    rtd.LiveModelEngine._predict_iter8_or_iter9_ens = _w_ens

    t0 = time.time()
    eval_idx_set = set(eval_indices)
    max_eval_idx = max(eval_indices)
    ob40_index = _scan_ob40_archive(DEFAULT_OB40_DIR)
    ring_path = tmp_root / f"{variant}_ring.sqlite"
    if ring_path.exists():
        ring_path.unlink()

    ring_buf = rtd.RollingAnomalyRingBuffer(db_path=ring_path)
    state = rtd.DaemonState(ring_buffer=ring_buf)
    engine = rtd.LiveModelEngine(models_dir=model_dir, n_threads=threads)
    ref_stores = rtd.ReferenceStores()
    preds: dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]] = {}
    cycle_secs: list[float] = []

    try:
        tier = engine.load()
        is_v7 = bool(getattr(engine, "is_v7", False))
        is_v6 = is_v7 or bool(getattr(engine, "is_v6", False))
        is_v5 = is_v6 or (engine.schema_version == "5.0") or bool(engine.is_v5)
        ref_stores.load(
            prefer_v2=(tier in ("iter9_ens", "iter8", "iter5")),
            prefer_v5=is_v5,
            prefer_v6=is_v6,
            prefer_v7=is_v7,
        )
        # Inspect how many iter5/iter6 boosters actually loaded via tl2cgen
        n_tl_i5 = 0
        n_tot_i5 = 0
        if engine.tier5 is not None:
            for attr in ("fv_models", "rv_models", "cancel_models"):
                m_dict = getattr(engine.tier5, attr, None)
                if isinstance(m_dict, dict):
                    for m in m_dict.values():
                        n_tot_i5 += 1
                        if getattr(m, "is_tl2cgen", False):
                            n_tl_i5 += 1
        n_tl_i6 = 0
        n_tot_i6 = 0
        if engine.tier6 is not None:
            for rdata in getattr(engine.tier6, "regimes", {}).values():
                for lst_k in ("lgb_heads", "cond_heads"):
                    for m in rdata.get(lst_k, []):
                        n_tot_i6 += 1
                        if getattr(m, "is_tl2cgen", False):
                            n_tl_i6 += 1
        print(
            f"[{variant}] loaded tier={engine.active_tier} tl2cgen iter5={n_tl_i5}/{n_tot_i5} iter6={n_tl_i6}/{n_tot_i6}",
            flush=True,
        )

        pb_cache_dir = tmp_root / "pb_cache"
        rtrp_tmp_dir = tmp_root / "rtrp_tmp"
        rtrp_tmp_dir.mkdir(parents=True, exist_ok=True)
        for rec in warmup_records:
            idx = int(rec["idx"])
            if idx > max_eval_idx:
                break
            cts = int(rec["captured_ts"])
            if rec["ring_obs"]:
                ring_buf.ingest_observations(rec["ring_obs"], int(rec["cur_hour_epoch"]))
            if rec["eva_obs"]:
                ring_buf.ingest_eva_tn_observations(rec["eva_obs"], cur_day_epoch=int(rec["cur_day_epoch"]))
            if idx in eval_idx_set:
                fid = int(rec["frame_id"])
                pb_path = pb_cache_dir / f"frame_{fid}.pb"
                out_rtrp = rtrp_tmp_dir / f"{variant}_f{fid}.rtrp"
                snap_p, _ = _find_causal_ob_snapshot(cts, rec.get("ob_vault_path"), ob40_index, max_age_sec=900)
                if snap_p is not None:
                    ob_poller = OpenBoardsPoller(replay_only=True)
                    ob_loaded = ob_poller.load_replay_snapshot(snap_p.read_bytes(), max_ts=cts, clear_existing=True)
                    state.openboards_poller = ob_poller if ob_loaded > 0 else None
                else:
                    state.openboards_poller = None
                t_c = time.time()
                summary = rtd.run_inference_cycle(
                    out_path=out_rtrp,
                    gtfs_cache=gtfs_cache,
                    ref_stores=ref_stores,
                    model_engine=engine,
                    state=state,
                    gtfs_rt_path=pb_path,
                    reload_url=None,
                    horizon_min=240,
                    lookback_min=15,
                    max_events=150_000,
                    now_utc=datetime.fromtimestamp(cts, tz=timezone.utc),
                    refresh_gtfs_rt=False,
                    fetch_weather=False,
                    enable_db_fchg=False,
                    enable_strecken_info=False,
                    enable_openboards=bool(state.openboards_poller is not None),
                    enable_online_calib=False,
                    openboards_archive_dir=None,
                    promote_ob_real_upstream=False,
                )
                dt_c = time.time() - t_c
                cycle_secs.append(dt_c)
                if out_rtrp.exists():
                    snap = rtd.read_rtrp_snapshot(out_rtrp)
                    out_rtrp.unlink(missing_ok=True)
                    cand_meta = eval_meta_by_fid[fid]
                    kept = 0
                    for tid_key, ev_list in snap.trips.items():
                        for ev in ev_list:
                            rkey = f"{tid_key}|{ev.stop_seq}"
                            c_info = cand_meta.get(rkey)
                            if c_info is None:
                                continue
                            ev_k = c_info[9]
                            if ev_k not in gt_map:
                                continue
                            pmf_f16 = (np.asarray(ev.pmf_q16, dtype=np.float32) / 65535.0).astype(np.float16)
                            L_f16 = (np.asarray(ev.factor_loadings_q8, dtype=np.float32) / 127.0).astype(np.float16)
                            preds[(fid, rkey)] = (pmf_f16, float(ev.p_cancel), L_f16)
                            kept += 1
                    print(
                        f"[{variant}] frame={fid} ({len(cycle_secs)}/{len(eval_indices)}) "
                        f"rtrp_ev={snap.n_events:,} kept_gt={kept:,} inf={summary.get('inference_seconds')}s "
                        f"wall={dt_c:.1f}s",
                        flush=True,
                    )
            else:
                dirty_pairs: list[tuple[str, Any]] = []
                if rec["ris_updates"]:
                    exp_upd = [(rk, rts, dr, p_c) for rk, rts, dr, p_c, is_exp in rec["ris_updates"] if is_exp]
                    imp_upd = [(rk, rts, dr, p_c) for rk, rts, dr, p_c, is_exp in rec["ris_updates"] if not is_exp]
                    if exp_upd:
                        rtd._update_ris_rev_dict(state.ris_revs, exp_upd, cts, explicit_ts=True, dirty_out=dirty_pairs)
                    if imp_upd:
                        rtd._update_ris_rev_dict(state.ris_revs, imp_upd, cts, explicit_ts=False, dirty_out=dirty_pairs)
                    if dirty_pairs:
                        ring_buf.flush_ris_revisions(dirty_pairs, cts)
                if len(state.ris_revs) > 250_000:
                    cutoff_rev = int(cts) - 48 * 3600
                    state.ris_revs = {k: v for k, v in state.ris_revs.items() if v[1] >= cutoff_rev}
        # Aggregate per-stage means
        def _mean_key(recs: list[dict[str, Any]], key: str) -> float | None:
            vals = [float(r[key]) for r in recs if key in r]
            return round(float(np.mean(vals)), 4) if vals else None

        worker_recs: list[dict[str, Any]] = []
        if w_timing_path.exists():
            for line in w_timing_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    worker_recs.append(json.loads(line))
        mean_cycle = float(np.mean(cycle_secs)) if cycle_secs else 0.0
        mean_model = float(np.mean([r.get("model_total_s", 0.0) for r in parent_timings])) if parent_timings else 0.0
        stage_means = {
            "mean_cycle_s": round(mean_cycle, 4),
            "total_replay_s": round(time.time() - t0, 2),
            "model_total_s": round(mean_model, 4),
            "cycle_other_s": round(mean_cycle - mean_model, 4),
            "graph_np_s": _mean_key(parent_timings, "graph_np_s"),
            "moln_np_s": _mean_key(parent_timings, "moln_np_s"),
            "iter5_s": _mean_key(parent_timings, "iter5_s"),
            "iter6_s": _mean_key(parent_timings, "iter6_s"),
            "priors_s": _mean_key(parent_timings, "priors_s"),
            "gnn_ipc_wall_s": _mean_key(parent_timings, "gnn_ipc_wall_s"),
            "assembly_s": _mean_key(parent_timings, "assembly_s"),
            "w_load_s": _mean_key(worker_recs, "w_load_s"),
            "w_iter7_s": _mean_key(worker_recs, "iter7_s"),
            "w_iter9_s": _mean_key(worker_recs, "iter9_s"),
            "w_hurdle_moln_s": _mean_key(worker_recs, "hurdle_moln_s"),
            "w_seq_gnn_s": _mean_key(worker_recs, "seq_gnn_s"),
            "w_save_s": _mean_key(worker_recs, "w_save_s"),
            "iter7_n_kept_mean": _mean_key(worker_recs, "iter7_n_kept"),
            "iter7_n_total_mean": _mean_key(worker_recs, "iter7_n_total"),
            "nonfinite_events": sum(
                int(r.get(k, 0))
                for r in worker_recs
                for k in ("iter7_nonfinite", "iter9_nonfinite", "hurdle_moln_nonfinite", "seq_gnn_nonfinite")
            ),
        }
        meta = {
            "variant": variant,
            "model_dir": str(model_dir),
            "copula_nu": int(engine.copula_nu),
            "copula_alpha_by_regime_pair": dict(getattr(engine, "copula_alpha_by_regime_pair", {})),
            "tl2cgen_iter5": f"{n_tl_i5}/{n_tot_i5}",
            "tl2cgen_iter6": f"{n_tl_i6}/{n_tot_i6}",
            "disable_tl2cgen": disable_tl2cgen,
            "gate_iter7_rv150": gate_iter7_rv150,
            "mps_autocast": mps_autocast or "fp32",
            "n_predictions_kept": len(preds),
            "cycle_secs": [round(x, 4) for x in cycle_secs],
            "timing": stage_means,
        }
        print(f"[{variant}] timing={json.dumps(stage_means)}", flush=True)
        return preds, meta
    finally:
        engine.close()
        ring_buf.close()
        if ring_path.exists():
            ring_path.unlink(missing_ok=True)
        subprocess.Popen = orig_popen  # type: ignore[assignment]
        rtd.subprocess.Popen = orig_popen  # type: ignore[assignment]
        rtd.build_live_gnn_graph_np = orig_build_g
        rtd.build_moln_inputs_np = orig_build_m
        rtd.compute_v2_priors_block = orig_priors
        rtd._Iter5Tier.predict = orig_t5_pred
        rtd._Iter6Tier.predict = orig_t6_pred
        rtd._GnnWorkerClient.predict = orig_gnn_pred
        rtd.LiveModelEngine._assemble_single_version_outputs = orig_assemble
        rtd.LiveModelEngine._predict_iter8_or_iter9_ens = orig_ens_pred
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _score_subprocess(payload_dir: Path, out_path: Path, n_boot: int, seed: int) -> None:
    """Score all variants on MPS + compute exact paired cluster bootstrap deltas vs baseline."""
    import torch

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pmeta = json.loads((payload_dir / "payload_meta.json").read_text(encoding="utf-8"))
    z = np.load(payload_dir / "score_payload.npz", allow_pickle=False)
    y_delay = z["y_delay"].astype(np.float64)
    y_can = z["y_can"].astype(np.int64)
    is_fv = z["is_fv"] >= 0.5
    cluster_id = z["cluster_id"].astype(np.int32)
    u_row = z["tr_u_row"].astype(np.int64)
    v_row = z["tr_v_row"].astype(np.int64)
    sched_buf = z["tr_sched_buf"].astype(np.float64)
    min_tr = z["tr_min_tr"].astype(np.float64)
    caught = z["tr_caught"].astype(np.int64)
    tr_fva = z["tr_is_fv_a"] >= 0.5
    tr_fvb = z["tr_is_fv_b"] >= 0.5
    tr_cluster = z["tr_cluster_id"].astype(np.int32)

    nc_global = (y_can == 0) & np.isfinite(y_delay)
    fv_nc_mask = nc_global & is_fv
    rv_nc_mask = nc_global & (~is_fv)
    tr_slices = {
        "overall": np.ones(len(caught), dtype=bool),
        "FV->RV": tr_fva & (~tr_fvb),
        "FV->FV": tr_fva & tr_fvb,
        "RV->RV": (~tr_fva) & (~tr_fvb),
        "RV->FV": (~tr_fva) & tr_fvb,
    }

    variants = list(pmeta["variants"].keys())
    base_name = pmeta["base_variant"]
    per_crps: dict[str, np.ndarray] = {}
    per_p15: dict[str, np.ndarray] = {}
    per_can: dict[str, np.ndarray] = {}
    per_tr: dict[str, np.ndarray] = {}
    per_tr_macro_by_slice: dict[str, dict[str, np.ndarray]] = {}
    metrics_out: dict[str, Any] = {}

    y_gt15 = (y_delay > 15.5).astype(np.float64)

    for vn in variants:
        vm = pmeta["variants"][vn]
        pmf = np.maximum(z[f"{vn}_pmf"].astype(np.float64), 0.0)
        pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
        p_can = np.clip(z[f"{vn}_pcan"].astype(np.float64), 1e-6, 1.0 - 1e-6)
        L_raw = z[f"{vn}_L"].astype(np.float32)

        crps_all = np.zeros(len(y_delay), dtype=np.float64)
        crps_all[nc_global] = _per_row_crps(pmf[nc_global], y_delay[nc_global])
        per_crps[vn] = crps_all
        p_gt15 = np.sum(pmf[:, 10:], axis=1)
        p15_sq = (p_gt15 - y_gt15) ** 2
        per_p15[vn] = p15_sq
        per_can[vn] = (p_can - y_can.astype(np.float64)) ** 2

        ov_tbl = _compute_marginals_table(pmf, p_can, y_delay, y_can, np.ones(len(y_delay), dtype=bool))
        fv_tbl = _compute_marginals_table(pmf, p_can, y_delay, y_can, is_fv)
        rv_tbl = _compute_marginals_table(pmf, p_can, y_delay, y_can, ~is_fv)

        # Copula transfer probs
        nu = int(vm["copula_nu"])
        La_tr = L_raw[u_row]
        Lb_tr = L_raw[v_row]
        amap = vm.get("copula_alpha_by_regime_pair") or {}
        if any(abs(float(amap.get(k, 1.0)) - 1.0) > 1e-6 for k in ("FV->FV", "FV->RV", "RV->FV", "RV->RV")):
            rp_idx = (2 * (~is_fv[u_row]).astype(np.int8) + (~is_fv[v_row]).astype(np.int8)).astype(np.int8)
            sc_tbl = np.array(
                [math.sqrt(max(0.0, float(amap.get(k, 1.0)))) for k in ("FV->FV", "FV->RV", "RV->FV", "RV->RV")],
                dtype=np.float32,
            )
            sc = sc_tbl[rp_idx][:, None]
            La_s = La_tr * sc
            Lb_s = Lb_tr * sc
            na = np.linalg.norm(La_s, axis=-1, keepdims=True)
            nb = np.linalg.norm(Lb_s, axis=-1, keepdims=True)
            La_tr = np.where(na > 0.98, La_s * (0.98 / np.maximum(na, 1e-8)), La_s).astype(np.float32)
            Lb_tr = np.where(nb > 0.98, Lb_s * (0.98 / np.maximum(nb, 1e-8)), Lb_s).astype(np.float32)
        p_tr = _mc_copula_transfer_probs_torch(
            pmf[u_row], p_can[u_row], La_tr, pmf[v_row], p_can[v_row], Lb_tr,
            sched_buf, min_tr, nu=nu, device=device, n_draws=2000, seed=seed,
        )
        tr_sq = (p_tr - caught.astype(np.float64)) ** 2
        per_tr[vn] = tr_sq
        macro_briers = []
        per_tr_macro_by_slice[vn] = {}
        for ts_name, ts_mask in tr_slices.items():
            if ts_name == "overall":
                continue
            per_tr_macro_by_slice[vn][ts_name] = tr_sq[ts_mask]
            macro_briers.append(float(np.mean(tr_sq[ts_mask])))
        tr_auc = _fast_roc_auc(caught, p_tr)
        metrics_out[vn] = {
            "timing": vm["timing"],
            "tl2cgen_iter5": vm["tl2cgen_iter5"],
            "tl2cgen_iter6": vm["tl2cgen_iter6"],
            "mps_autocast": vm["mps_autocast"],
            "gate_iter7_rv150": vm["gate_iter7_rv150"],
            "crps": ov_tbl["crps"],
            "fv_crps": fv_tbl["crps"],
            "rv_crps": rv_tbl["crps"],
            "p15_br": ov_tbl["brier_gt15"],
            "can_br": ov_tbl["cancel_brier"],
            "can_auc": ov_tbl["cancel_auc"],
            "tr_br": round(float(np.mean(tr_sq)), 6),
            "macro4_br": round(float(np.mean(macro_briers)), 6),
            "tr_ece": round(_ece_10bin(caught, p_tr), 5),
            "tr_auc": round(tr_auc, 5) if tr_auc is not None else None,
        }

    # Exact paired cluster bootstrap deltas vs base_name
    deltas_out: dict[str, Any] = {}
    for vn in variants:
        if vn == base_name:
            continue
        # Macro 4-pair transfer brier paired diff via equal-weighted slice means
        m4_weights = np.zeros(len(caught), dtype=np.float64)
        for ts_name, ts_mask in tr_slices.items():
            if ts_name == "overall":
                continue
            nt = int(np.sum(ts_mask))
            if nt > 0:
                m4_weights[ts_mask] = 0.25 / float(nt)
        w_sum = np.sum(m4_weights)
        if w_sum > 0:
            m4_scaled = (per_tr[vn] - per_tr[base_name]) * (m4_weights * float(len(caught)) / w_sum)
            m4_boot = _paired_cluster_bootstrap(m4_scaled, tr_cluster, n_boot=n_boot, seed=seed + 7)
        else:
            m4_boot = {"delta": None, "ci95": None, "p_value": None, "n_rows": 0, "n_clusters": 0}
        deltas_out[f"{vn}_vs_{base_name}"] = {
            "crps": _paired_cluster_bootstrap(per_crps[vn][nc_global] - per_crps[base_name][nc_global], cluster_id[nc_global], n_boot=n_boot, seed=seed + 1),
            "fv_crps": _paired_cluster_bootstrap(per_crps[vn][fv_nc_mask] - per_crps[base_name][fv_nc_mask], cluster_id[fv_nc_mask], n_boot=n_boot, seed=seed + 2),
            "rv_crps": _paired_cluster_bootstrap(per_crps[vn][rv_nc_mask] - per_crps[base_name][rv_nc_mask], cluster_id[rv_nc_mask], n_boot=n_boot, seed=seed + 3),
            "p15_br": _paired_cluster_bootstrap(per_p15[vn][nc_global] - per_p15[base_name][nc_global], cluster_id[nc_global], n_boot=n_boot, seed=seed + 4),
            "can_br": _paired_cluster_bootstrap(per_can[vn] - per_can[base_name], cluster_id, n_boot=n_boot, seed=seed + 5),
            "tr_br": _paired_cluster_bootstrap(per_tr[vn] - per_tr[base_name], tr_cluster, n_boot=n_boot, seed=seed + 6),
            "macro4_br": m4_boot,
        }

    report = {
        "meta": pmeta["meta"],
        "scoring_device": str(device),
        "n_boot": n_boot,
        "base_variant": base_name,
        "metrics": metrics_out,
        "deltas_vs_base": deltas_out,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        type=str,
        default="baseline,tl2cgen",
        help="Comma-separated variants: baseline,tl2cgen,gate_iter7_rv150,trunc_70,trunc_50,mps_fp16,mps_bf16,mps_fp16_moln_seq,mps_bf16_moln_seq",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_TMP_ROOT / "results.json")
    parser.add_argument("--base-variant", type=str, default="baseline")
    parser.add_argument("--reuse-base-npz", type=Path, default=None, help="Reuse saved baseline arrays from an earlier score_payload.npz")
    parser.add_argument("--reuse-base-meta", type=Path, default=None, help="Reuse saved baseline metadata from an earlier payload_meta.json")
    parser.add_argument("--score-only-dir", type=Path, default=None)
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    if args.score_only_dir is not None:
        _score_subprocess(args.score_only_dir, args.out, args.n_boot, args.seed)
        return

    req = [v.strip() for v in args.variants.split(",") if v.strip()]
    tmp_root = DEFAULT_TMP_ROOT
    tmp_root.mkdir(parents=True, exist_ok=True)
    wrapper_path = tmp_root / "bench_gnn_worker.py"
    _write_worker_wrapper(wrapper_path)

    cache_pkl = tmp_root / "vault_cache.pkl"
    import pickle as _pkl

    if cache_pkl.exists() and (tmp_root / "pb_cache").exists():
        print(f"[vault] Loading cached vault prep from {cache_pkl}...", flush=True)
        with cache_pkl.open("rb") as f:
            rows_sql, eval_indices, gt_map, warmup_records, eval_meta_by_fid = _pkl.load(f)
        from pipeline.rt_inference_daemon import GtfsDayCache

        gtfs_cache = GtfsDayCache()
    else:
        rows_sql, eval_indices, gtfs_cache, gt_map, warmup_records, eval_meta_by_fid, _ = (
            _prepare_exact_via_eval_live_vault_ab(threads=args.threads, tmp_root=tmp_root)
        )
        with cache_pkl.open("wb") as f:
            _pkl.dump((rows_sql, eval_indices, gt_map, warmup_records, eval_meta_by_fid), f, protocol=4)
        print(f"[vault] Cached vault prep -> {cache_pkl}", flush=True)

    temp_model_dirs: list[Path] = []
    var_preds: dict[str, dict[tuple[int, str], tuple[np.ndarray, float, np.ndarray]]] = {}
    var_meta: dict[str, dict[str, Any]] = {}

    try:
        for vn in req:
            mdir = MODELS_V7_DIR
            disable_tl = False
            gate_rv150 = False
            ac = ""
            ac_targets = "iter7,iter9,hurdle_moln,seq_gnn"
            extra_info: dict[str, Any] = {}
            if vn == "baseline":
                disable_tl = True
            elif vn == "tl2cgen":
                disable_tl = False
            elif vn == "gate_iter7_rv150":
                tmp_base = Path(tempfile.mkdtemp(prefix="v7_gate_i7_"))
                temp_model_dirs.append(tmp_base)
                mdir = tmp_base / "models_v7"
                (tmp_base / "benchmarks_v7").symlink_to((ROOT / "data" / "processed" / "benchmarks_v7").resolve())
                _make_iter7_gated_models_dir(MODELS_V7_DIR, mdir)
                gate_rv150 = True
            elif vn == "gate_iter7_rv150_lgb":
                tmp_base = Path(tempfile.mkdtemp(prefix="v7_gate_i7_lgb_"))
                temp_model_dirs.append(tmp_base)
                mdir = tmp_base / "models_v7"
                (tmp_base / "benchmarks_v7").symlink_to((ROOT / "data" / "processed" / "benchmarks_v7").resolve())
                _make_iter7_gated_models_dir(MODELS_V7_DIR, mdir)
                gate_rv150 = True
                disable_tl = True
            elif vn in ("trunc_70", "trunc_50"):
                frac = 0.7 if vn == "trunc_70" else 0.5
                tmp_base = Path(tempfile.mkdtemp(prefix=f"v7_{vn}_"))
                temp_model_dirs.append(tmp_base)
                mdir = tmp_base / "models_v7"
                (tmp_base / "benchmarks_v7").symlink_to((ROOT / "data" / "processed" / "benchmarks_v7").resolve())
                extra_info = _make_truncated_models_dir(MODELS_V7_DIR, mdir, frac=frac)
                disable_tl = True
            elif vn == "mps_fp16":
                ac = "fp16"
            elif vn == "mps_bf16":
                ac = "bf16"
            elif vn == "mps_fp16_moln_seq":
                ac = "fp16"
                ac_targets = "hurdle_moln,seq_gnn"
            elif vn == "mps_bf16_moln_seq":
                ac = "bf16"
                ac_targets = "hurdle_moln,seq_gnn"
            elif vn == "mps_fp16_not_i7":
                ac = "fp16"
                ac_targets = "iter9,hurdle_moln,seq_gnn"
            else:
                raise ValueError(f"Unknown variant: {vn}")

            preds, meta = _run_variant_replay(
                variant=vn,
                model_dir=mdir,
                eval_indices=eval_indices,
                gtfs_cache=gtfs_cache,
                gt_map=gt_map,
                warmup_records=warmup_records,
                eval_meta_by_fid=eval_meta_by_fid,
                threads=args.threads,
                tmp_root=tmp_root,
                wrapper_path=wrapper_path,
                disable_tl2cgen=disable_tl,
                gate_iter7_rv150=gate_rv150,
                mps_autocast=ac,
                mps_autocast_targets=ac_targets,
            )
            if extra_info:
                meta["trunc_info"] = extra_info
            var_preds[vn] = preds
            var_meta[vn] = meta
            gc.collect()

        common_keys = sorted(set.intersection(*(set(var_preds[v].keys()) for v in req)))
        n_common = len(common_keys)
        print(f"[intersect] common={n_common:,}", flush=True)
        key_to_row = {k: i for i, k in enumerate(common_keys)}

        y_delay = np.empty(n_common, dtype=np.float32)
        y_can = np.empty(n_common, dtype=np.int8)
        is_fv = np.empty(n_common, dtype=np.int8)
        trip_cluster_strs: list[str] = []
        for idx, (fid, rkey) in enumerate(common_keys):
            c_m = eval_meta_by_fid[fid][rkey]
            ev_k = c_m[9]
            gt_rec = gt_map[ev_k]
            y_delay[idx] = float(gt_rec[0])
            y_can[idx] = int(gt_rec[1])
            is_fv[idx] = 1 if c_m[7] >= 0.5 else 0
            svc_iso, base_iid, _ = ev_k.rsplit("|", 2)
            trip_cluster_strs.append(f"{svc_iso}|{base_iid}")
        _, cluster_ids = np.unique(np.asarray(trip_cluster_strs, dtype=object), return_inverse=True)

        tr_data = _build_transfer_pairs(common_keys, key_to_row, eval_meta_by_fid, gtfs_cache, rows_sql, gt_map)
        npz_kwargs: dict[str, Any] = {
            "y_delay": y_delay,
            "y_can": y_can,
            "is_fv": is_fv,
            "cluster_id": cluster_ids.astype(np.int32),
            "tr_u_row": tr_data["u_row"],
            "tr_v_row": tr_data["v_row"],
            "tr_sched_buf": tr_data["sched_buf"],
            "tr_min_tr": tr_data["min_tr"],
            "tr_caught": tr_data["caught"],
            "tr_is_fv_a": tr_data["is_fv_a"],
            "tr_is_fv_b": tr_data["is_fv_b"],
            "tr_cluster_id": tr_data["cluster_id"],
        }
        for vn in req:
            pmf_arr = np.empty((n_common, NUM_BINS), dtype=np.float16)
            pcan_arr = np.empty(n_common, dtype=np.float32)
            L_arr = np.empty((n_common, 16), dtype=np.float16)
            pmap = var_preds[vn]
            for idx, k in enumerate(common_keys):
                pf, pc, lf = pmap[k]
                pmf_arr[idx] = pf
                pcan_arr[idx] = pc
                L_arr[idx] = lf
            npz_kwargs[f"{vn}_pmf"] = pmf_arr
            npz_kwargs[f"{vn}_pcan"] = pcan_arr
            npz_kwargs[f"{vn}_L"] = L_arr

        if args.reuse_base_npz is not None and args.reuse_base_meta is not None:
            zb = np.load(args.reuse_base_npz, allow_pickle=False)
            mb = json.loads(args.reuse_base_meta.read_text(encoding="utf-8"))
            bvn = mb["base_variant"]
            if bvn not in req:
                assert len(zb[f"{bvn}_pmf"]) == n_common, f"Baseline length mismatch: {len(zb[f'{bvn}_pmf'])} != {n_common}"
                cur_digest = hashlib.sha256("\n".join(f"{f}|{r}" for f, r in common_keys).encode("utf-8")).hexdigest()[:16]
                saved_digest = mb.get("meta", {}).get("common_keys_sha256_16")
                if saved_digest is not None:
                    assert cur_digest == saved_digest, f"Baseline key digest mismatch: {cur_digest} != {saved_digest}"
                npz_kwargs[f"{bvn}_pmf"] = zb[f"{bvn}_pmf"]
                npz_kwargs[f"{bvn}_pcan"] = zb[f"{bvn}_pcan"]
                npz_kwargs[f"{bvn}_L"] = zb[f"{bvn}_L"]
                var_meta[bvn] = mb["variants"][bvn]
                base_v = bvn
            else:
                base_v = args.base_variant if args.base_variant in req else req[0]
        else:
            base_v = args.base_variant if args.base_variant in req else req[0]

        del var_preds
        gc.collect()

        common_keys_sha = hashlib.sha256("\n".join(f"{f}|{r}" for f, r in common_keys).encode("utf-8")).hexdigest()[:16]
        score_dir = tmp_root / "score_payload_cur"
        score_dir.mkdir(parents=True, exist_ok=True)
        np.savez(score_dir / "score_payload.npz", **npz_kwargs)
        pmeta = {
            "meta": {
                "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
                "vault_total_frames": len(rows_sql),
                "eval_frame_ids": [int(rows_sql[i][0]) for i in eval_indices],
                "n_common_events": n_common,
                "common_keys_sha256_16": common_keys_sha,
                "n_transfers_evaluated": int(len(tr_data["caught"])),
                "threads": args.threads,
            },
            "base_variant": base_v,
            "variants": var_meta,
        }
        (score_dir / "payload_meta.json").write_text(json.dumps(pmeta, indent=2), encoding="utf-8")

        args.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--score-only-dir",
            str(score_dir),
            "--out",
            str(args.out),
            "--n-boot",
            str(args.n_boot),
            "--seed",
            str(args.seed),
        ]
        score_env = os.environ.copy()
        score_env["OMP_NUM_THREADS"] = "1"
        score_env["MKL_NUM_THREADS"] = "1"
        score_env["OPENBLAS_NUM_THREADS"] = "1"
        score_env["VECLIB_MAXIMUM_THREADS"] = "1"
        score_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        subprocess.run(cmd, check=True, env=score_env)
        print(f"[done] Report written -> {args.out}", flush=True)
    finally:
        for td in temp_model_dirs:
            shutil.rmtree(td, ignore_errors=True)
        if not args.keep_tmp:
            shutil.rmtree(tmp_root / "score_payload_cur", ignore_errors=True)


if __name__ == "__main__":
    main()
