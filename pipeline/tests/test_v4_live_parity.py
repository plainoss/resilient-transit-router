"""Act I Phase 2 Parity & Model-Loading Tests for v4 Live Daemon (`models_v4/`)."""

from __future__ import annotations

import io
import json
import math
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import rt_inference_daemon as daemon  # noqa: E402
from pipeline.models.build_features_v4 import (  # noqa: E402
    ALL_COLS,
    NULLABLE_COLS,
    RV_GATED_COLS,
    run_build_v4,
)
from pipeline.test_features_v4_leakage import _make_mini_v4_env  # noqa: E402

BERLIN_TZ = ZoneInfo("Europe/Berlin")


def _pb_varint(v: int) -> bytes:
    v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_field_bytes(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_field_varint(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)


def _build_gtfs_rt_pb(
    feed_ts: int,
    trip_updates: list[dict[str, Any]],
) -> bytes:
    header = _pb_field_bytes(1, b"2.0") + _pb_field_varint(3, feed_ts)
    chunks = [_pb_field_bytes(1, header)]
    for idx, u in enumerate(trip_updates):
        td = _pb_field_bytes(1, str(u["trip_id"]).encode("utf-8")) + _pb_field_bytes(
            3, str(u["start_date"]).encode("utf-8")
        )
        if u.get("canceled"):
            td += _pb_field_varint(4, 3)
        tu = _pb_field_bytes(1, td)
        for seq, sid, arr_sec, dep_sec, skipped in u.get("stops", []):
            stu = _pb_field_varint(1, seq) + _pb_field_bytes(4, sid.encode("utf-8"))
            if skipped:
                stu += _pb_field_varint(5, 1)
            if arr_sec is not None:
                stu += _pb_field_bytes(2, _pb_field_varint(1, arr_sec))
            if dep_sec is not None:
                stu += _pb_field_bytes(3, _pb_field_varint(1, dep_sec))
            tu += _pb_field_bytes(2, stu)
        if u.get("timestamp") is not None:
            tu += _pb_field_varint(4, int(u["timestamp"]))
        ent = _pb_field_bytes(1, f"e{idx}".encode("utf-8")) + _pb_field_bytes(3, tu)
        chunks.append(_pb_field_bytes(2, ent))
    return b"".join(chunks)


def test_live_model_engine_v4_loads_all_7_components_and_predicts() -> None:
    """Verify LiveModelEngine(MODELS_V4_DIR) loads all 7 components, nu=6, valid PMFs/L_16, and tl2cgen <1e-5."""
    assert (daemon.MODELS_V4_DIR / "iter9_ens" / "ensemble_config.json").exists(), "models_v4 missing locally"
    assert (daemon.GNN_CACHE_V4_DIR / "scaler_stats.pt").exists(), "gnn_cache_v4/scaler_stats.pt missing"

    # 1. Verify tl2cgen_cache_v4 manifest parity < 1e-5
    tl_man_path = daemon.DEFAULT_TL2CGEN_V4_DIR / "tl2cgen_manifest.json"
    assert tl_man_path.exists(), f"Expected compiled {tl_man_path}"
    tl_man = json.loads(tl_man_path.read_text(encoding="utf-8"))
    verified_entries = [e for e in (tl_man.get("models") or {}).values() if e.get("verified") is True]
    assert len(verified_entries) >= 50
    for e in verified_entries:
        assert float(e["max_abs_diff"]) < 1e-5, f"tl2cgen parity diff >= 1e-5 for {e.get('source_path')}"

    # 2. Load LiveModelEngine in v4 mode
    engine = daemon.LiveModelEngine(
        models_dir=daemon.MODELS_V4_DIR,
        n_threads=4,
        scaler_path=daemon.GNN_CACHE_V4_DIR / "scaler_stats.pt",
    )
    try:
        tier = engine.load()
        assert tier == "iter9_ens"
        assert engine.schema_version == "4.0"
        assert engine.copula_nu == 6
        assert engine.tier2 is not None, "iter2 fallback delay model must load from models/iter2"
        assert engine.tier5 is not None
        assert engine.tier6 is not None
        assert engine.gnn_worker is not None
        assert "torch" not in sys.modules, "Parent process must never import torch"

        # Verify all 189 active columns from engine's NumPy-extracted scaler metadata (no torch import!)
        assert engine.scaler is not None
        num_cols = [str(c) for c in engine.scaler["num_cols"]]
        cat_cols = [str(c) for c in engine.scaler["cat_cols"]]
        assert len(num_cols) == 186 and cat_cols == ["cat_idx", "owner_idx", "tod_bucket"]
        assert len(num_cols) + len(cat_cols) == 189

        # Build deterministic synthetic feature_dict with both FV & RV rows and nullable NaNs
        rng = np.random.default_rng(123)
        n_rows = 12
        feature_dict: dict[str, np.ndarray] = {}
        means = np.asarray(engine.scaler["mean"], dtype=np.float32)
        stds = np.asarray(engine.scaler["std"], dtype=np.float32)
        for j, col in enumerate(num_cols):
            arr = (means[j] + 0.25 * stds[j] * rng.standard_normal(n_rows)).astype(np.float32)
            feature_dict[col] = arr
        feature_dict["is_regional"] = np.array([0.0] * 6 + [1.0] * 6, dtype=np.float32)
        feature_dict["is_canceled_ris"] = np.zeros(n_rows, dtype=np.float32)
        feature_dict["h_arr_min"] = np.linspace(10.0, 180.0, n_rows, dtype=np.float32)
        feature_dict["h_over_210"] = np.zeros(n_rows, dtype=np.float32)
        feature_dict["h_arr_clamped_210"] = feature_dict["h_arr_min"].copy()
        feature_dict["h_arr_log1p"] = np.log1p(feature_dict["h_arr_min"]).astype(np.float32)
        feature_dict["log1p_h_arr_min"] = feature_dict["h_arr_log1p"].copy()
        feature_dict["sqrt_h_arr_min"] = np.sqrt(feature_dict["h_arr_min"]).astype(np.float32)
        feature_dict["d_obs_upstream"] = np.where(np.arange(n_rows) % 3 == 0, np.nan, 4.0).astype(np.float32)
        feature_dict["wx_temp_c"] = np.where(feature_dict["is_regional"] >= 0.5, np.nan, 5.0).astype(np.float32)
        feature_dict["cat_idx"] = np.array([1, 2, 1, 1, 2, 1, 3, 4, 5, 3, 4, 5], dtype=np.float32)
        feature_dict["owner_idx"] = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2], dtype=np.float32)
        feature_dict["tod_bucket"] = np.array([2] * n_rows, dtype=np.float32)

        # Build synthetic GtfsTripSchedule candidates & umlauf edges for GNN graph construction
        tr_fv = daemon.GtfsTripSchedule(
            internal_id="fv:502",
            raw_trip_id="502",
            feed="fv",
            train_cat="ICE",
            line_clean="ICE42",
            is_regional=False,
            service_day_offset=0,
            stop_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
            parent_ids=["S0", "S1", "S2", "S3", "S4", "S5"],
            gtfs_seqs=[1, 2, 3, 4, 5, 6],
            station_keys=["koeln hbf", "mainz hbf", "frankfurt main hbf", "mannheim hbf", "stuttgart hbf", "muenchen hbf"],
            lats=[50.94, 50.00, 50.107, 49.48, 48.78, 48.14],
            lons=[6.96, 8.26, 8.66, 8.47, 9.18, 11.56],
            arr_mins=[700, 725, 745, 770, 800, 840],
            dep_mins=[702, 727, 750, 772, 802, 840],
        )
        tr_rv = daemon.GtfsTripSchedule(
            internal_id="rv:4010",
            raw_trip_id="4010",
            feed="rv",
            train_cat="RE",
            line_clean="RE1",
            is_regional=True,
            service_day_offset=0,
            stop_ids=["R0", "R1", "R2", "R3", "R4", "R5"],
            parent_ids=["R0", "R1", "R2", "R3", "R4", "R5"],
            gtfs_seqs=[1, 2, 3, 4, 5, 6],
            station_keys=["heidelberg hbf", "mannheim hbf", "ludwigshafen hbf", "neustadt", "kaiserslautern", "saarbruecken"],
            lats=[49.40, 49.48, 49.48, 49.35, 49.44, 49.24],
            lons=[8.67, 8.47, 8.43, 8.14, 7.77, 6.99],
            arr_mins=[705, 720, 735, 755, 775, 805],
            dep_mins=[707, 722, 737, 757, 777, 805],
        )
        cands = [(0, float(k), tr_fv, k) for k in range(6)] + [(1, float(k), tr_rv, k) for k in range(6)]
        umlauf_edges = [(5, 6, 12.0, 0.9, 4.0, 1.0)]

        eb_pmf = np.full((n_rows, daemon.RTRP_NUM_BINS), 1.0 / daemon.RTRP_NUM_BINS, dtype=np.float64)
        eb_can = np.full(n_rows, 0.02, dtype=np.float64)

        pmf_20, p_cancel = engine.predict(
            feature_dict,
            eb_pmf,
            eb_can,
            live_graph_ctx={"candidates": cands, "umlauf_edges": umlauf_edges},
        )
        assert pmf_20.shape == (n_rows, 20)
        assert np.all(np.isfinite(pmf_20))
        assert np.all(pmf_20 >= 0.0)
        assert np.allclose(pmf_20.sum(axis=1), 1.0, atol=1e-5)

        assert p_cancel.shape == (n_rows,)
        assert np.all(np.isfinite(p_cancel))
        assert np.all((p_cancel >= 0.0) & (p_cancel <= 1.0))

        L = engine.last_factor_L
        assert L is not None and L.shape == (n_rows, daemon.RTRP_RANK_R)
        assert np.all(np.isfinite(L))
        l2_max = float(np.max(np.linalg.norm(L, axis=1)))
        assert l2_max <= 0.985 + 1e-5, f"factor_L norm {l2_max} > 0.985"
    finally:
        engine.close()


def test_torch_mps_vs_cpu_parity_v4() -> None:
    """Verify SeqHetSTGATv2 & HurdleMoLNNet parity (< 1e-4) between CPU and MPS in an isolated subprocess."""
    import subprocess

    script = f"""
import math, os, sys
from pathlib import Path
import numpy as np
import torch

if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
    print("SKIP_NO_MPS")
    sys.exit(0)

sys.path.insert(0, {repr(str(ROOT))})
from pipeline import rt_inference_daemon as daemon

scaler = torch.load(daemon.GNN_CACHE_V4_DIR / "scaler_stats.pt", map_location="cpu", weights_only=False)
n_rows = 8
d_num = len(scaler["num_cols"])
d_mask = len(scaler["nullable_cols"])
n_cat = len(scaler["cat_vocab"])
n_own = len(scaler["owner_vocab"])

rng = np.random.default_rng(99)
x_num = rng.normal(0.0, 0.5, size=(n_rows, d_num)).astype(np.float32)
x_mask = (rng.random((n_rows, d_mask)) < 0.1).astype(np.float32)
x_cat = np.column_stack([
    rng.integers(0, n_cat, size=n_rows),
    rng.integers(0, n_own, size=n_rows),
    rng.integers(0, 5, size=n_rows),
]).astype(np.int64)
prior_lp = np.full((n_rows, 20), -math.log(20.0), dtype=np.float32)
prior_can = np.zeros(n_rows, dtype=np.float32)
prior_extra = rng.normal(0.0, 0.5, size=(n_rows, 9)).astype(np.float32)

graph_cpu = {{
    "x_num": torch.from_numpy(x_num),
    "x_mask": torch.from_numpy(x_mask),
    "x_cat": torch.from_numpy(x_cat),
    "h_arr_min": torch.full((n_rows,), 30.0, dtype=torch.float32),
    "edge_index_dict": {{
        "trip_next": torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        "umlauf": torch.tensor([[3], [4]], dtype=torch.long),
        "overtaking_conflict": torch.zeros((2, 0), dtype=torch.long),
        "hub_window": torch.tensor([[1, 4], [4, 1]], dtype=torch.long),
    }},
    "edge_attr_dict": {{
        "trip_next": torch.ones((3, 4), dtype=torch.float32),
        "umlauf": torch.ones((1, 5), dtype=torch.float32),
        "overtaking_conflict": torch.zeros((0, 6), dtype=torch.float32),
        "hub_window": torch.ones((2, 4), dtype=torch.float32),
    }},
}}

os.environ["RTRP_GNN_DEVICE"] = "cpu"
seq_cpu = daemon._SeqGnnTier(daemon.MODELS_V4_DIR / "seq_gnn", scaler=scaler, n_threads=2)
moln_cpu = daemon._HurdleMoLNTier(daemon.MODELS_V4_DIR / "hurdle_moln", n_threads=2)
assert seq_cpu.try_load() and moln_cpu.try_load()

os.environ["RTRP_GNN_DEVICE"] = "mps"
seq_mps = daemon._SeqGnnTier(daemon.MODELS_V4_DIR / "seq_gnn", scaler=scaler, n_threads=2)
moln_mps = daemon._HurdleMoLNTier(daemon.MODELS_V4_DIR / "hurdle_moln", n_threads=2)
assert seq_mps.try_load() and moln_mps.try_load()

pmf_seq_c, can_seq_c, L_seq_c = seq_cpu.predict_on_graph(graph_cpu, prior_lp, prior_can, prior_extra)
pmf_seq_m, can_seq_m, L_seq_m = seq_mps.predict_on_graph(graph_cpu, prior_lp, prior_can, prior_extra)
assert float(np.max(np.abs(pmf_seq_c - pmf_seq_m))) < 1e-4
assert float(np.max(np.abs(can_seq_c - can_seq_m))) < 1e-4
assert float(np.max(np.abs(L_seq_c - L_seq_m))) < 1e-4

raw_num = np.nan_to_num(x_num * scaler["std"].numpy()[None, :] + scaler["mean"].numpy()[None, :], nan=0.0).astype(np.float32)
fdict_moln = {{str(c): raw_num[:, j] for j, c in enumerate(scaler["num_cols"])}}
for j, c in enumerate(scaler["cat_cols"]):
    fdict_moln[str(c)] = x_cat[:, j].astype(np.float32)
xn_m, xm_m, xc_m = daemon.build_moln_inputs_np(fdict_moln, daemon._extract_moln_scaler_meta_np(moln_cpu.scaler), n_rows)
pmf_mc, can_mc = moln_cpu.predict(xn_m, xm_m, xc_m)
pmf_mm, can_mm = moln_mps.predict(xn_m, xm_m, xc_m)
assert float(np.max(np.abs(pmf_mc - pmf_mm))) < 1e-5
assert float(np.max(np.abs(can_mc - can_mm))) < 1e-5
print("MPS_CPU_PARITY_OK", float(np.max(np.abs(pmf_seq_c - pmf_seq_m))), float(np.max(np.abs(pmf_mc - pmf_mm))))
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    if "SKIP_NO_MPS" in proc.stdout:
        pytest.skip("MPS not available on this host")
    assert "MPS_CPU_PARITY_OK" in proc.stdout


def test_offline_v4_vs_live_daemon_feature_parity(tmp_path: Path) -> None:
    """Compare offline `build_features_v4` parquet rows vs live `rt_inference_daemon` feature_dict (< 1e-4 diff)."""
    import pyarrow as pa

    env = _make_mini_v4_env(tmp_path / "off_env", perturb_future=False)
    # Set ICE 502 seq 4 d_ris = 7.0m (within 1m of d_obs_upstream=8.0m) in both offline & live
    # so the live-only >=2m bypass-diversion heuristic does not alter upstream obs on this parity slice.
    for sp_name in ("snapshots_train_v2.parquet", "snapshots_val.parquet"):
        df_s = pq.read_table(env["snap_dir"] / sp_name).to_pandas()
        df_s.loc[df_s["id"] == "-100-2611201100-4", "d_ris"] = np.float32(7.0)
        pq.write_table(pa.Table.from_pandas(df_s, preserve_index=False), env["snap_dir"] / sp_name)

    off_out = tmp_path / "off_out"
    run_build_v4(
        out_dir=off_out,
        snapshots_dir=env["snap_dir"],
        dwd_path=env["dwd_path"],
        proc_files={(2026, 11): env["proc_path"]},
        chg_files={(2026, 11): env["chg_path"]},
        plan_files={(2026, 11): env["plan_path"]},
        iris_files=[env["iris_path"]],
        splits=("train", "val"),
        threads=2,
        memory_limit="2GB",
        check_disk=False,
    )
    df_off = pq.read_table(off_out / "features_val.parquet").to_pandas()
    assert len(df_off) == 2

    # Build matching live GTFS zip + GTFS-RT + weather + ring buffer + fchg poller at 2026-11-20 12:00 UTC (13:00 CET)
    t_now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(t_now.timestamp())
    gtfs_dir = tmp_path / "gtfs"
    gtfs_dir.mkdir()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "agency.txt",
            "agency_id,agency_name,agency_url,agency_timezone\n"
            "FV,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n"
            "RV,DB Regio AG,https://bahn.de,Europe/Berlin\n",
        )
        zf.writestr(
            "routes.txt",
            "route_id,agency_id,route_short_name,route_type\n"
            "RFV42,FV,ICE42,101\n"
            "RFV11,FV,ICE11,101\n"
            "RRV1,RV,RE1,106\n",
        )
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "ALL,1,1,1,1,1,1,1,20261101,20261130\n",
        )
        zf.writestr(
            "stops.txt",
            "stop_id,stop_name,stop_lat,stop_lon,parent_station\n"
            "8000207,Koeln Hbf,50.9430,6.9587,\n"
            "8000240,Mainz Hbf,50.0011,8.2587,\n"
            "8000105,Frankfurt(Main)Hbf,50.1071,8.6638,\n"
            "8000244,Mannheim Hbf,49.4796,8.4694,\n"
            "8000156,Heidelberg Hbf,49.4036,8.6754,\n"
            "8000191,Karlsruhe Hbf,48.9935,8.4022,\n"
            "8000261,Muenchen Hbf,48.1402,11.5583,\n",
        )
        zf.writestr(
            "trips.txt",
            "route_id,service_id,trip_id\n"
            "RFV42,ALL,502\n"
            "RRV1,ALL,4010\n"
            "RFV11,ALL,700\n",
        )
        # CET times (+1h from UTC): t_now = 13:00:00 CET
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "502,12:10:00,12:12:00,8000207,1\n"
            "502,12:22:00,12:24:00,8000240,2\n"
            "502,13:05:00,13:10:00,8000105,3\n"
            "502,13:30:00,13:32:00,8000244,4\n"
            "4010,12:38:00,12:40:00,8000156,1\n"
            "4010,13:25:00,13:27:00,8000244,2\n"
            "700,12:15:00,12:17:00,8000191,1\n"
            "700,12:45:00,12:47:00,8000244,2\n",
        )
    (gtfs_dir / "fv_free.zip").write_bytes(buf.getvalue())

    rt_pb = _build_gtfs_rt_pb(
        now_ts,
        [
            {
                "trip_id": "502",
                "start_date": "20261120",
                "timestamp": now_ts - 180,  # 3.0m RIS age
                "stops": [
                    (1, "8000207", None, None, True),        # seq 1 canceled upstream
                    (2, "8000240", 480, 480, False),         # seq 2 observed +8m -> 12:30/12:32 CET (28m ago)
                    (3, "8000105", None, None, True),        # seq 3 Frankfurt Hbf skipped ahead
                    (4, "8000244", 420, 420, False),         # seq 4 target d_ris=+7m
                ],
            },
            {
                "trip_id": "700",
                "start_date": "20261120",
                "canceled": True,
                "timestamp": now_ts - 120,
            },
        ],
    )
    rt_path = tmp_path / "rt.pb"
    rt_path.write_bytes(rt_pb)

    ring_buf = daemon.RollingAnomalyRingBuffer(tmp_path / "ring.sqlite")
    day_2d = int((t_now - timedelta(days=2)).timestamp() // 86400)
    cur_day = int((now_ts - 90) // 86400)
    ring_buf.ingest_eva_tn_observations([("hist_2d", day_2d, "8000244", "4010", True)], cur_day_epoch=cur_day)

    fchg = daemon.DbTimetablesFchgPoller()
    fchg.hub_msgs["8000244"] = {}
    fchg.rid_msgs_by_id["502"] = {
        "m_past_tech": (now_ts - 600, now_ts - 720, "37", "TECHNISCHES_PROBLEM_FAHRZEUG", "h")
    }

    wx_store = daemon.LiveWeatherStore()
    hr_ep = int(now_ts // 3600) * 3600
    wx_hub = wx_store.nearest_hub(49.4796, 8.4694)
    wx_store._cache[wx_hub] = (float(now_ts), {hr_ep: (3.5, 25.0, 12.0, 0.2, 0.0)})

    captured: dict[str, Any] = {}

    class _CaptureEngine(daemon.LiveModelEngine):
        def load(self) -> str:
            self.schema_version = "4.0"
            self.is_v4 = True
            self.active_tier = "iter9_ens"
            self.copula_nu = 6
            return "iter9_ens"

        def predict(
            self,
            feature_dict: dict[str, np.ndarray],
            eb_pmf_20: np.ndarray,
            eb_p_cancel: np.ndarray,
            live_graph_ctx: dict[str, Any] | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            captured["feature_dict"] = {k: v.copy() for k, v in feature_dict.items()}
            captured["candidates"] = list((live_graph_ctx or {}).get("candidates") or [])
            return eb_pmf_20.copy(), eb_p_cancel.copy()

    gtfs_cache = daemon.GtfsDayCache(gtfs_dir=gtfs_dir)
    ref_stores = daemon.ReferenceStores()
    model_engine = _CaptureEngine(models_dir=daemon.MODELS_V4_DIR, n_threads=1)
    state = daemon.DaemonState(ring_buffer=ring_buf, fchg_poller=fchg)

    try:
        daemon.run_inference_cycle(
            out_path=tmp_path / "live.rtrp",
            gtfs_cache=gtfs_cache,
            ref_stores=ref_stores,
            model_engine=model_engine,
            state=state,
            gtfs_rt_path=rt_path,
            reload_url="",
            horizon_min=45,
            lookback_min=5,
            now_utc=t_now,
            refresh_gtfs_rt=False,
            weather_store=wx_store,
            fetch_weather=False,
            enable_db_fchg=False,
            enable_strecken_info=False,
            enable_openboards=False,
            enable_online_calib=False,
        )
    finally:
        ring_buf.close()

    fdict = captured["feature_dict"]
    cands = captured["candidates"]
    idx_fv = next(i for i, (_pr, _px, tr, pos) in enumerate(cands) if tr.raw_trip_id == "502" and pos == 3)
    idx_rv = next(i for i, (_pr, _px, tr, pos) in enumerate(cands) if tr.raw_trip_id == "4010" and pos == 1)

    # All 189 active columns in v4 schema must exist in live feature_dict
    missing = [c for c in ALL_COLS if c not in fdict]
    assert not missing, f"Missing live v4 columns: {missing}"

    # Verify strict numerical parity (max_abs_diff < 1e-4) across FV and RV rows on all deterministic v4/v3/v2/v1 features
    parity_cols = [
        "d_ris", "d_obs_upstream", "d_obs_arr_last", "d_obs_dep_last",
        "h_arr_min", "log1p_h_arr_min", "sqrt_h_arr_min", "ris_age_min", "obs_age_min",
        "has_ris_snapshot", "has_obs_upstream", "is_canceled_ris",
        "elapsed_stops", "stops_remaining", "stop_seq", "frac_done",
        "tod_sin", "tod_cos", "is_weekend", "dwell_sched_min", "is_regional",
        "cat_idx", "tod_bucket",
        "d_obs_origin", "d_obs_max_so_far", "d_obs_min_so_far", "frac_stops_late",
        "rem_recovery_capacity", "h_arr_log1p", "h_arr_clamped_210", "h_over_210",
        "dow_sin", "dow_cos", "is_friday_pm", "is_sunday_pm",
        "is_public_holiday", "is_bridge_day", "is_ferien_local", "ferien_pop_share",
        "stops_to_terminus", "is_terminus_stop",
        "rem_dwell_slack_ahead_min", "n_upstream_stops_canceled",
        "is_overdue_ghost", "overdue_ghost_min",
        "skipped_stops_ahead", "bypassed_sched_min",
        "ris_vs_obs_diff", "obs_ris_age_diff", "d_obs_decayed",
        "asinh_d_ris", "asinh_d_obs_upstream", "asinh_max_conflict_fv_delay",
        "has_weather", "wx_temp_c", "wx_wind_gust_kmh", "wx_wind_speed_kmh",
        "wx_precip_mm", "wx_snow_flag", "wx_storm_nbs_risk", "wx_switch_freeze_risk", "wx_heat_rail_risk",
        "same_corridor_fv_disrupted", "is_kopfbahnhof_reversal",
        "iris_rid_n_causes", "iris_rid_has_cancel_code", "iris_rid_has_tech_vehicle",
        "iris_rid_has_infra", "iris_rid_latest_age_min",
    ]
    max_diff = 0.0
    # Note: on an unobserved in-progress trip (RE 4010 overdue ghost), live daemon sets
    # `unobserved_inprog_mask[i] = True` and uses scheduled elapsed/rem for EB telemetry fallback,
    # whereas the synthetic snapshots_val stub hardcoded elapsed_stops=0, stops_remaining=2.
    unobs_skip_rv = {
        "elapsed_stops", "stops_remaining", "frac_done", "rem_recovery_capacity",
        "d_obs_origin", "d_obs_max_so_far", "d_obs_min_so_far", "frac_stops_late",
        "rem_dwell_slack_ahead_min",
    }
    for row_off, live_i, label in [(0, idx_fv, "FV"), (1, idx_rv, "RV")]:
        off_row = df_off.iloc[row_off]
        for col in parity_cols:
            if label == "RV" and col in unobs_skip_rv:
                continue
            v_off = float(off_row[col])
            v_live = float(fdict[col][live_i])
            assert math.isnan(v_off) == math.isnan(v_live), (
                f"[{label}] NaN mismatch on {col}: off={v_off}, live={v_live}"
            )
            if not math.isnan(v_off):
                diff = abs(v_off - v_live)
                max_diff = max(max_diff, diff)
                assert diff < 1e-4, f"[{label}] {col} parity diff={diff} (off={v_off}, live={v_live})"

    assert max_diff < 1e-4
    # Explicitly verify RV gating & v4 contracts on live arrays
    assert np.isnan(fdict["wx_temp_c"][idx_rv])
    assert abs(float(fdict["wx_temp_c"][idx_fv]) - 3.5) < 1e-4
    assert float(fdict["dow_sin"][idx_rv]) == 0.0 and float(fdict["dow_cos"][idx_rv]) == 0.0
    assert float(fdict["ferien_pop_share"][idx_rv]) == 0.0
    assert float(fdict["rem_recovery_capacity"][idx_fv]) < 0.0
    assert float(fdict["eva_tn_eb_cancel_rate"][idx_rv]) > float(fdict["eb_p_cancel"][idx_rv])
    # Also check all non-nullable live arrays are finite
    for col in ALL_COLS:
        if col not in NULLABLE_COLS:
            assert np.all(np.isfinite(fdict[col])), f"Live non-nullable {col} has non-finite values"
    assert set(RV_GATED_COLS).issubset(set(ALL_COLS))


def test_owner_cancel_rate_3h_and_shared_ctx_and_quantize_parity(tmp_path: Path) -> None:
    """Verify populated owner_cancel_rate_3h > 0, tier5->tier6 shared_ctx 0.0 diff, and vectorized quantize_pmf_q16_batch."""
    # 1. Vectorized quantize_pmf_q16_batch sum & non-negativity
    rng = np.random.default_rng(7)
    pmf_rand = rng.dirichlet(np.ones(daemon.RTRP_NUM_BINS), size=512)
    q16 = daemon.quantize_pmf_q16_batch(pmf_rand)
    assert q16.shape == (512, daemon.RTRP_NUM_BINS)
    assert np.all(q16.sum(axis=1) == 65535)

    # 2. Tier5 -> Tier6 shared_ctx exact 0.0 parity
    engine = daemon.LiveModelEngine(models_dir=daemon.MODELS_V4_DIR, n_threads=4)
    try:
        engine.load()
        assert engine.tier5 is not None and engine.tier6 is not None
        n = 64
        fd: dict[str, np.ndarray] = {}
        for col in engine.tier5.feature_cols:
            if col == "is_regional":
                arr = np.zeros(n, dtype=np.float32)
                arr[n // 2 :] = 1.0
                fd[col] = arr
            elif col in ("cat_idx", "owner_idx", "tod_bucket"):
                fd[col] = np.zeros(n, dtype=np.float32)
            elif col == "h_arr_min":
                fd[col] = rng.uniform(5.0, 200.0, size=n).astype(np.float32)
            else:
                fd[col] = rng.standard_normal(n).astype(np.float32)
        eb_can = np.full(n, 0.02, dtype=np.float64)
        ctx: dict[str, Any] = {}
        engine.tier5.predict(fd, n, eb_can, shared_ctx_out=ctx)
        p6_shared, lp6_shared = engine.tier6.predict(fd, n, shared_ctx=ctx)
        p6_fresh, lp6_fresh = engine.tier6.predict(fd, n)
        assert float(np.max(np.abs(p6_shared - p6_fresh))) == 0.0
        assert float(np.max(np.abs(lp6_shared - lp6_fresh))) == 0.0
    finally:
        engine.close()

    # 3. Populated owner_cancel_rate_3h > 0 (1 canceled + 1 arrived in last 3h -> 0.5)
    t_now = datetime(2026, 3, 18, 12, 0, tzinfo=BERLIN_TZ).astimezone(timezone.utc)
    gtfs_dir = tmp_path / "gtfs_own"
    gtfs_dir.mkdir()
    _files = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nDB,DB Fernverkehr AG,https://bahn.de,Europe/Berlin\n",
        "routes.txt": (
            "route_id,agency_id,route_short_name,route_type\n"
            "R1,DB,ICE 501,101\n"
            "R2,DB,ICE 502,101\n"
            "R3,DB,ICE 503,101\n"
        ),
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nALL,1,1,1,1,1,1,1,20260301,20260331\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon,parent_station\nSA,Frankfurt(Main)Hbf,50.107,8.663,\nSB,Mannheim Hbf,49.479,8.469,\n",
        "trips.txt": "route_id,service_id,trip_id\nR1,ALL,T_ARR\nR2,ALL,T_CAN\nR3,ALL,T_FUT\n",
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T_ARR,10:30:00,10:32:00,SA,1\n"
            "T_ARR,11:10:00,11:12:00,SB,2\n"
            "T_CAN,10:40:00,10:42:00,SA,1\n"
            "T_CAN,11:20:00,11:22:00,SB,2\n"
            "T_FUT,12:30:00,12:32:00,SA,1\n"
            "T_FUT,13:10:00,13:12:00,SB,2\n"
        ),
    }
    _buf = io.BytesIO()
    with zipfile.ZipFile(_buf, "w") as _zf:
        for _fn, _txt in _files.items():
            _zf.writestr(_fn, _txt)
    (gtfs_dir / "fv_free.zip").write_bytes(_buf.getvalue())
    rt_path = tmp_path / "rt_own.pb"
    rt_path.write_bytes(
        _build_gtfs_rt_pb(
            int(t_now.timestamp()),
            [
                {
                    "trip_id": "T_ARR",
                    "start_date": "20260318",
                    "canceled": False,
                    "stops": [(1, "SA", 0, 0, False), (2, "SB", 0, 0, False)],
                },
                {"trip_id": "T_CAN", "start_date": "20260318", "canceled": True, "stops": []},
                {
                    "trip_id": "T_FUT",
                    "start_date": "20260318",
                    "canceled": False,
                    "stops": [(1, "SA", 120, 120, False)],
                },
            ],
        )
    )
    captured: dict[str, Any] = {}

    class _CapOwn(daemon.LiveModelEngine):
        def load(self) -> str:
            self.active_tier = "eb_fallback"
            return self.active_tier

        def predict(self, feature_dict, eb_pmf_20, eb_p_cancel, live_graph_ctx=None):
            captured["fd"] = {k: v.copy() for k, v in feature_dict.items()}
            captured["cands"] = list((live_graph_ctx or {}).get("candidates") or [])
            return eb_pmf_20.copy(), eb_p_cancel.copy()

    ref_stores = daemon.ReferenceStores()
    # Ensure owner_to_idx maps DB Fernverkehr AG token "80" to non-zero idx
    if "80" not in ref_stores.owner_to_idx:
        ref_stores.owner_to_idx["80"] = 1
    eng_cap = _CapOwn(models_dir=tmp_path / "no_models", n_threads=1)
    daemon.run_inference_cycle(
        out_path=tmp_path / "own.rtrp",
        gtfs_cache=daemon.GtfsDayCache(gtfs_dir=gtfs_dir),
        ref_stores=ref_stores,
        model_engine=eng_cap,
        state=daemon.DaemonState(),
        gtfs_rt_path=rt_path,
        reload_url="",
        now_utc=t_now,
        refresh_gtfs_rt=False,
        fetch_weather=False,
        enable_db_fchg=False,
        enable_strecken_info=False,
        enable_openboards=False,
        enable_online_calib=False,
    )
    idx_fut = next(i for i, (_p, _x, tr, pos) in enumerate(captured["cands"]) if tr.raw_trip_id == "T_FUT" and pos == 0)
    # T_ARR had 2 arrived stops (10:30, 11:10) and T_CAN had 2 canceled stops (10:40, 11:20) in [09:00, 11:58:30] -> 2 / 4 = 0.5
    assert abs(float(captured["fd"]["owner_cancel_rate_3h"][idx_fut]) - 0.5) < 1e-4
