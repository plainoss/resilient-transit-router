"""Phase 4 / F Live Inference Sidecar v2: RTRP v1 Binary Writer + Causal Multi-Tier Inference Daemon.

Generates byte-accurate `RTRP` v1 binary prediction snapshots (`data/live/live_snapshot.rtrp`)
matching `docs/RTRP_SPEC.md` and `engine/src/rtrp.rs`, writes them atomically
(`<out>.tmp.<pid>` -> `fsync` -> `os.replace`), and optionally triggers wait-free hot-reload
in the Rust routing engine via `POST /api/rt/reload_snapshot`.

Supports:
  - Standalone byte-accurate RTRP v1 encoder/decoder/verifier (`write_rtrp_snapshot`,
    `read_rtrp_snapshot`, `encode_rtrp_snapshot`, `decode_rtrp_snapshot`)
  - Pure-Python zero-dependency GTFS-RT v2 protobuf decoder (with optional `gtfs_realtime_pb2`)
  - Multi-tier model auto-discovery (`iter9_ens` -> `iter8` -> `iter5` -> `iter4` -> `iter2` -> `iter1` -> `eb_fallback`)
  - Causal v2 live feature extraction (GTFS-RT trajectory, cross-poll delay velocity, hub/line/corridor
    shocks, live Umlauf turnaround chains, overtaking/FV conflict ETA margin, `poc_eb_causal_v2.json`,
    `corridor_topology.parquet`, live BrightSky DWD weather with 15m cache & graceful fallback)
  - Full 5-family `iter9_ens` inference stack (`iter2`, `iter5`, `iter6`, `iter7` & `iter9` HetSTGATv2)
    exporting learned 16-factor copula loadings (`||L_e||_2 <= 0.985`)
  - `--once`, `--interval-sec N` daemon mode, `--no-weather`, and comprehensive `--smoke-test`
"""

from __future__ import annotations

import argparse
import atexit
import bisect
import concurrent.futures
import csv
import functools
import hashlib
import io
import json
import logging
import math
import os
import pickle
import re
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np

# ---------------------------------------------------------------------------
# Paths & Canonical RTRP v1 Constants (matching docs/RTRP_SPEC.md & engine/src/rtrp.rs)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LIVE_DIR = DATA_DIR / "live"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = PROC_DIR / "models"
MODELS_V3_DIR = PROC_DIR / "models_v3"
MODELS_V4_DIR = PROC_DIR / "models_v4"
MODELS_V5_DIR = PROC_DIR / "models_v5"
MODELS_V6_DIR = PROC_DIR / "models_v6"
MODELS_V7_DIR = PROC_DIR / "models_v7"
BENCH_DIR = PROC_DIR / "benchmarks"
SNAP_V6_DIR = PROC_DIR / "snapshots_v6"
SNAP_V7_DIR = PROC_DIR / "snapshots_v7"
FEAT_DIR = PROC_DIR / "features"
FEAT_V2_DIR = PROC_DIR / "features_v2"
FEAT_V3_DIR = PROC_DIR / "features_v3"
FEAT_V4_DIR = PROC_DIR / "features_v4"
FEAT_V5_DIR = PROC_DIR / "features_v5"
FEAT_V6_DIR = PROC_DIR / "features_v6"
FEAT_V7_DIR = PROC_DIR / "features_v7"
GNN_CACHE_V2_DIR = PROC_DIR / "gnn_cache_v2"
GNN_CACHE_V3_DIR = PROC_DIR / "gnn_cache_v3"
GNN_CACHE_V4_DIR = PROC_DIR / "gnn_cache_v4"
GNN_CACHE_V5_DIR = PROC_DIR / "gnn_cache_v5"
GNN_CACHE_V6_DIR = PROC_DIR / "gnn_cache_v6"
GNN_CACHE_V7_DIR = PROC_DIR / "gnn_cache_v7"
DEFAULT_TL2CGEN_DIR = PROC_DIR / "tl2cgen_cache"
DEFAULT_TL2CGEN_V4_DIR = PROC_DIR / "tl2cgen_cache_v4"
DEFAULT_TL2CGEN_V5_DIR = PROC_DIR / "tl2cgen_cache_v5"
DEFAULT_TL2CGEN_V6_DIR = PROC_DIR / "tl2cgen_cache_v6"
DEFAULT_TL2CGEN_V7_DIR = PROC_DIR / "tl2cgen_cache_v7"

DEFAULT_OUT_PATH = LIVE_DIR / "live_snapshot.rtrp"
DEFAULT_RING_DB_PATH = LIVE_DIR / "rolling_anomaly_v3.sqlite"
DEFAULT_GTFS_RT_URL = "https://realtime.gtfs.de/realtime-free.pb"
BRIGHTSKY_URL = "https://api.brightsky.dev/weather"
DEFAULT_WEATHER_TIMEOUT_SEC = 2.5
WEATHER_CACHE_TTL_SECS = 900
GTFS_RT_MAX_AGE_SECS = 120
BERLIN_TZ = ZoneInfo("Europe/Berlin")

CALIB_N_PIT_BINS = 64
CALIB_SHRINKAGE_N0 = 200.0
CALIB_MIN_H_LEAD_MIN = 20.0
CALIB_SETTLE_LAG_SECS = 120
SHADOW_FINAL_LOCK_LAG_SECS = 1800  # 30m post-actual-arrival revision window before final lock

RTRP_MAGIC = b"RTRP"
RTRP_VERSION = 1
RTRP_VERSION_V2 = 2
RTRP_NUM_BINS = 20
RTRP_RANK_R = 16
RTRP_HEADER_BYTES = 200
RTRP_TRIP_ENTRY_BYTES = 12
RTRP_EVENT_BYTES = 68
RTRP_V2_NUM_COMP = 4
RTRP_V2_EVENT_BYTES = 80
RTRP_D_OBS_MISSING = -32768  # i16::MIN
HEADER_FLAG_MOLN_SHIFT_M1 = 0x0100

FLAG_ARRIVAL = 0x0001
FLAG_DEPARTURE = 0x0002
FLAG_CANCELED = 0x0004
FLAG_HAS_D_OBS = 0x0008
FLAG_HAS_OVERTAKE_LB = 0x0010
FLAG_HAS_UMLAUF_LB = 0x0020
FLAG_TELEMETRY_MISSING = 0x0040

# Canonical 20-bin grid matching pipeline/models/common.py & engine/src/rtrp.rs
RTRP_BIN_EDGES_HI: tuple[float, ...] = (
    0.5,
    1.5,
    2.5,
    3.5,
    4.5,
    6.5,
    8.5,
    11.5,
    15.5,
    20.5,
    26.5,
    35.5,
    45.5,
    60.5,
    75.5,
    95.5,
    120.5,
    150.5,
    180.5,
    float("inf"),
)

RTRP_BIN_CENTERS: tuple[float, ...] = (
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.5,
    7.5,
    10.0,
    13.5,
    18.0,
    23.5,
    31.0,
    40.5,
    53.0,
    68.0,
    85.5,
    108.0,
    135.5,
    165.5,
    210.0,
)

RTRP_BIN_CENTERS_NP = np.array(RTRP_BIN_CENTERS, dtype=np.float64)

# Little-endian wire structs
_HEADER_STRUCT = struct.Struct("<4sHHHHIIIqq20f20f")
_TRIP_ENTRY_STRUCT = struct.Struct("<IHHI")
_EVENT_STRUCT = struct.Struct("<f20H16bHhBBH")
_EVENT_V2_STRUCT = struct.Struct("<ff4f4f4f16bHhBBH")
_CRC_STRUCT = struct.Struct("<I")

assert _HEADER_STRUCT.size == RTRP_HEADER_BYTES
assert _TRIP_ENTRY_STRUCT.size == RTRP_TRIP_ENTRY_BYTES
assert _EVENT_STRUCT.size == RTRP_EVENT_BYTES
assert _EVENT_V2_STRUCT.size == RTRP_V2_EVENT_BYTES
assert _CRC_STRUCT.size == 4

CAT_VOCAB = ("__UNK__", "ICE", "IC", "RE", "RB", "S")
CAT_TO_IDX = {c: i for i, c in enumerate(CAT_VOCAB)}

# DB IRIS / Bahn-Vorhersage v5 message code groups (matching build_snapshots_v5.py)
try:
    from pipeline.build_snapshots_v5 import (
        MSG_CANCELLATION_CODES as _V5_MSG_CAN_TUPLE,
        MSG_DISPATCH_CONGESTION_CODES as _V5_MSG_DISP_TUPLE,
        MSG_INFRA_FAULT_CODES as _V5_MSG_INFRA_TUPLE,
        MSG_ROLLING_STOCK_CODES as _V5_MSG_RS_TUPLE,
        MSG_WEATHER_EXTERNAL_CODES as _V5_MSG_WX_TUPLE,
    )
except Exception:
    _V5_MSG_INFRA_TUPLE = tuple(
        sorted(
            {2, 3, 5, 7, 8, 10, 11, 13, 20, 21, 25, 28, 31, 32, 33, 34, 35, 36, 44, 45, 46, 47, 48}
            | set(range(70, 80))
            | set(range(90, 100))
        )
    )
    _V5_MSG_RS_TUPLE = tuple(sorted({22, 23, 24, 29, 37, 38, 39, 40, 41, 42, 43} | set(range(55, 70))))
    _V5_MSG_DISP_TUPLE = tuple(sorted({4, 6, 9, 12} | set(range(14, 20)) | {26, 27, 30} | set(range(49, 55))))
    _V5_MSG_WX_TUPLE = tuple(sorted(set(range(80, 90)) | {1, 75, 76}))
    _V5_MSG_CAN_TUPLE = tuple(range(90, 100))

V5_MSG_INFRA_CODES: frozenset[int] = frozenset(_V5_MSG_INFRA_TUPLE)
V5_MSG_RS_CODES: frozenset[int] = frozenset(_V5_MSG_RS_TUPLE)
V5_MSG_DISP_CODES: frozenset[int] = frozenset(_V5_MSG_DISP_TUPLE)
V5_MSG_WX_CODES: frozenset[int] = frozenset(_V5_MSG_WX_TUPLE)
V5_MSG_CAN_CODES: frozenset[int] = frozenset(_V5_MSG_CAN_TUPLE)

ITER2_ENGINEERED_COLS = [
    "umlauf_lag_ratio",
    "umlauf_net_delay",
    "overtake_x_ris",
    "freeze_x_turnaround",
    "ris_vs_umlauf_lb",
    "conflict_net_delay",
]

ITER4_HORIZON_NAMES = ("[0,20)", "[20,60)", "[60,120)", "[120,inf)")

# 6 macro German rail spatial hubs for smooth regional copula factor basis (factors 1..6)
_REGIONAL_ANCHORS = np.array(
    [
        [53.55, 10.00],  # North (Hamburg / Hannover)
        [51.22, 6.79],   # West (NRW / Ruhr / Koeln)
        [50.11, 8.67],   # Rhine-Main (Frankfurt / Mannheim)
        [48.78, 9.18],   # South-West (Stuttgart / Karlsruhe / Basel)
        [48.14, 11.56],  # South-East (Muenchen / Nuernberg)
        [52.52, 13.37],  # East (Berlin / Leipzig / Dresden)
    ],
    dtype=np.float64,
)

log = logging.getLogger("rt_inference_daemon")


# ---------------------------------------------------------------------------
# 1. Exact RTRP v1 Binary Codec & Atomic Snapshot Writer
# ---------------------------------------------------------------------------


class RtrpFormatError(ValueError):
    """Raised when RTRP v1 binary encoding or decoding fails validation."""


@dataclass(frozen=True)
class RtrpEventRecord:
    stop_seq: int
    flags: int
    p_cancel: float
    pmf_q16: tuple[int, ...]
    factor_loadings_q8: tuple[int, ...]
    d_obs_min: int = RTRP_D_OBS_MISSING
    overtake_wait_lb_min: int = 0
    umlauf_wait_lb_min: int = 0

    def d_obs(self) -> int | None:
        if (self.flags & FLAG_HAS_D_OBS) != 0 and self.d_obs_min != RTRP_D_OBS_MISSING:
            return int(self.d_obs_min)
        return None


@dataclass(frozen=True)
class RtrpMolnRecord:
    p_ontime: float
    weights: tuple[float, float, float, float]
    mu: tuple[float, float, float, float]
    sigma: tuple[float, float, float, float]


@dataclass(frozen=True)
class RtrpV2EventRecord:
    stop_seq: int
    flags: int
    p_cancel: float
    moln: RtrpMolnRecord
    factor_loadings_q8: tuple[int, ...]
    d_obs_min: int = RTRP_D_OBS_MISSING
    overtake_wait_lb_min: int = 0
    umlauf_wait_lb_min: int = 0


@dataclass
class RtrpSnapshotData:
    snapshot_ts: int
    horizon_end_ts: int
    n_trips: int
    n_events: int
    crc32: int
    bin_edges_hi: tuple[float, ...]
    bin_centers: tuple[float, ...]
    trips: dict[str, list[RtrpEventRecord]]
    header_flags: int = 0
    copula_nu: int = 0
    version: int = RTRP_VERSION
    moln_shift_min: float = 0.0
    moln_trips: dict[str, list[RtrpMolnRecord]] | None = None


def quantize_pmf_q16(pmf: Sequence[float] | np.ndarray) -> tuple[int, ...]:
    """Quantize a 20-bin PMF into `[u16; 20]` summing to exactly `65535` (largest-remainder)."""
    if len(pmf) != RTRP_NUM_BINS:
        raise RtrpFormatError(f"PMF length {len(pmf)} != {RTRP_NUM_BINS}")
    cleaned = [float(v) if (math.isfinite(float(v)) and float(v) > 0.0) else 0.0 for v in pmf]
    total_f = sum(cleaned)
    if total_f <= 0.0:
        return (65535,) + (0,) * (RTRP_NUM_BINS - 1)
    out = [0] * RTRP_NUM_BINS
    rems: list[tuple[float, int]] = []
    total_q = 0
    for b in range(RTRP_NUM_BINS):
        scaled = (cleaned[b] / total_f) * 65535.0
        fv = int(min(65535.0, max(0.0, math.floor(scaled))))
        out[b] = fv
        total_q += fv
        rems.append((scaled - fv, b))
    rems.sort(key=lambda x: (-x[0], x[1]))
    i = 0
    while total_q < 65535 and i < RTRP_NUM_BINS:
        b = rems[i][1]
        if out[b] < 65535:
            out[b] += 1
            total_q += 1
        i += 1
    return tuple(out)


def quantize_pmf_q16_batch(pmf: np.ndarray) -> np.ndarray:
    """Vectorized largest-remainder quantization `[N, 20]` -> `uint16[N, 20]` with exact row sum 65535."""
    arr = np.asarray(pmf, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != RTRP_NUM_BINS:
        raise RtrpFormatError(f"PMF batch shape {arr.shape} != (N, {RTRP_NUM_BINS})")
    n = arr.shape[0]
    if n == 0:
        return np.zeros((0, RTRP_NUM_BINS), dtype=np.uint16)
    cleaned = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    sums = cleaned.sum(axis=1, keepdims=True)
    zero_mask = sums[:, 0] <= 0.0
    if np.any(zero_mask):
        cleaned[zero_mask] = 0.0
        cleaned[zero_mask, 0] = 1.0
        sums[zero_mask] = 1.0
    scaled = (cleaned / sums) * 65535.0
    floored = np.floor(scaled).clip(0.0, 65535.0).astype(np.int32)
    rem = scaled - floored
    deficits = 65535 - floored.sum(axis=1)
    # Sort descending by remainder per row
    order = np.argsort(-rem, axis=1)
    if np.any(deficits > 0):
        ranks = np.empty_like(order)
        ranks[np.arange(n)[:, None], order] = np.arange(RTRP_NUM_BINS, dtype=order.dtype)[None, :]
        floored[ranks < deficits[:, None]] += 1
    return floored.astype(np.uint16)


def quantize_loadings_q8(loadings: Sequence[float] | np.ndarray, max_norm: float = 0.98) -> tuple[int, ...]:
    """Quantize 16 factor loadings to `[i8; 16]` with strict `||q / 127||_2 <= 1.0`."""
    if len(loadings) != RTRP_RANK_R:
        raise RtrpFormatError(f"loadings length {len(loadings)} != {RTRP_RANK_R}")
    vals = [float(v) if math.isfinite(float(v)) else 0.0 for v in loadings]
    norm = math.sqrt(sum(v * v for v in vals))
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        vals = [v * scale for v in vals]
    q = [int(max(-127, min(127, round(v * 127.0)))) for v in vals]
    # Strict post-quantization L2 check so sum((q/127)^2) <= min(1.0, max_norm + 0.0049)^2 (<= 0.985 for max_norm=0.98)
    post_cap = min(1.0, max(0.0, float(max_norm)) + 0.0049)
    max_sq = min(127 * 127, int((127.0 * post_cap) ** 2))
    while sum(x * x for x in q) > max_sq:
        k_max = max(range(RTRP_RANK_R), key=lambda k: abs(q[k]))
        if q[k_max] > 0:
            q[k_max] -= 1
        elif q[k_max] < 0:
            q[k_max] += 1
        else:
            break
    return tuple(q)


def quantize_loadings_q8_batch(loadings: np.ndarray, max_norm: float = 0.98) -> np.ndarray:
    """Vectorized quantization `[N, 16]` -> `int8[N, 16]` with strict `||q / 127||_2 <= 1.0`."""
    arr = np.asarray(loadings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != RTRP_RANK_R:
        raise RtrpFormatError(f"loadings batch shape {arr.shape} != (N, {RTRP_RANK_R})")
    if arr.shape[0] == 0:
        return np.zeros((0, RTRP_RANK_R), dtype=np.int8)
    clean = np.where(np.isfinite(arr), arr, 0.0)
    norms = np.linalg.norm(clean, axis=1, keepdims=True)
    scale = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-12), 1.0)
    scaled = clean * scale
    q = np.rint(scaled * 127.0).clip(-127.0, 127.0).astype(np.int32)
    post_cap = min(1.0, max(0.0, float(max_norm)) + 0.0049)
    max_sq = min(127 * 127, int((127.0 * post_cap) ** 2))
    sq_sums = np.sum(q * q, axis=1)
    bad_rows = np.where(sq_sums > max_sq)[0]
    for r in bad_rows:
        row = q[r]
        while int(np.sum(row * row)) > max_sq:
            k_max = int(np.argmax(np.abs(row)))
            if row[k_max] > 0:
                row[k_max] -= 1
            elif row[k_max] < 0:
                row[k_max] += 1
            else:
                break
    return q.astype(np.int8)


def encode_rtrp_snapshot(
    snapshot_ts: int,
    horizon_end_ts: int,
    trips: Sequence[tuple[str, Sequence[RtrpEventRecord]]] | dict[str, Sequence[RtrpEventRecord]],
    header_flags: int = 0,
) -> bytes:
    """Encode `(trip_id, events)` pairs into canonical little-endian RTRP v1 wire bytes."""
    trip_items = list(trips.items()) if isinstance(trips, dict) else list(trips)

    seen_tids: set[str] = set()
    str_pool = bytearray()
    trip_entries: list[tuple[int, int, int, int]] = []
    all_events: list[RtrpEventRecord] = []

    for trip_id, evs in trip_items:
        if not isinstance(trip_id, str):
            raise RtrpFormatError(f"trip_id must be str, got {type(trip_id).__name__}")
        if trip_id in seen_tids:
            raise RtrpFormatError(f"duplicate trip_id '{trip_id}' in trip index table")
        seen_tids.add(trip_id)

        tid_bytes = trip_id.encode("utf-8")
        if len(tid_bytes) > 0xFFFF:
            raise RtrpFormatError(f"trip_id '{trip_id[:32]}...' exceeds 65535 UTF-8 bytes")
        if len(evs) > 0xFFFF:
            raise RtrpFormatError(f"trip '{trip_id}' has {len(evs)} > 65535 events")

        s_off = len(str_pool)
        str_pool.extend(tid_bytes)
        ev_start = len(all_events)

        sorted_evs = sorted(evs, key=lambda e: (int(e.stop_seq), int(e.flags) & (FLAG_ARRIVAL | FLAG_DEPARTURE)))
        for ev in sorted_evs:
            p_can = float(ev.p_cancel)
            if not math.isfinite(p_can) or not (0.0 <= p_can <= 1.0):
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} invalid p_cancel={p_can}")
            if len(ev.pmf_q16) != RTRP_NUM_BINS:
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} invalid pmf_q16 len={len(ev.pmf_q16)}")
            pmf_sum = 0
            for qv in ev.pmf_q16:
                qi = int(qv)
                if not (0 <= qi <= 65535):
                    raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} pmf_q16 value {qi} out of u16 range")
                pmf_sum += qi
            if pmf_sum <= 0:
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} pmf_q16 sum must be > 0")
            if len(ev.factor_loadings_q8) != RTRP_RANK_R:
                raise RtrpFormatError(
                    f"trip '{trip_id}' stop {ev.stop_seq} invalid factor_loadings_q8 len={len(ev.factor_loadings_q8)}"
                )
            l_sq = 0
            for lv in ev.factor_loadings_q8:
                li = int(lv)
                if not (-127 <= li <= 127):
                    raise RtrpFormatError(
                        f"trip '{trip_id}' stop {ev.stop_seq} factor_loadings_q8 value {li} out of [-127, 127]"
                    )
                l_sq += li * li
            if l_sq > 127 * 127:
                raise RtrpFormatError(
                    f"trip '{trip_id}' stop {ev.stop_seq} ||factor_loadings_q8/127||_2^2={l_sq / (127.0 ** 2):.4f} > 1.0"
                )
            if not (0 <= int(ev.stop_seq) <= 0xFFFF):
                raise RtrpFormatError(f"trip '{trip_id}' stop_seq={ev.stop_seq} out of u16 range")
            d_obs_val = int(ev.d_obs_min)
            if not (-32768 <= d_obs_val <= 32767):
                raise RtrpFormatError(f"trip '{trip_id}' d_obs_min={d_obs_val} out of i16 range")
            ov_lb = int(ev.overtake_wait_lb_min)
            um_lb = int(ev.umlauf_wait_lb_min)
            if not (0 <= ov_lb <= 255) or not (0 <= um_lb <= 255):
                raise RtrpFormatError(f"trip '{trip_id}' wait lower bounds out of u8 range ({ov_lb}, {um_lb})")
            fl = int(ev.flags)
            if not (0 <= fl <= 0xFFFF):
                raise RtrpFormatError(f"trip '{trip_id}' flags={fl} out of u16 range")
            if (fl & FLAG_HAS_D_OBS) != 0 and d_obs_val == RTRP_D_OBS_MISSING:
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} sets FLAG_HAS_D_OBS with i16::MIN")
            all_events.append(ev)

        trip_entries.append((s_off, len(tid_bytes), len(sorted_evs), ev_start))

    n_trips = len(trip_entries)
    n_events = len(all_events)
    str_bytes = len(str_pool)

    total_size = (
        RTRP_HEADER_BYTES
        + str_bytes
        + n_trips * RTRP_TRIP_ENTRY_BYTES
        + n_events * RTRP_EVENT_BYTES
        + 4
    )
    buf = bytearray(total_size)

    # Header (200 bytes)
    _HEADER_STRUCT.pack_into(
        buf,
        0,
        RTRP_MAGIC,
        RTRP_VERSION,
        RTRP_NUM_BINS,
        RTRP_RANK_R,
        int(header_flags) & 0xFFFF,  # header_flags
        n_trips,
        n_events,
        str_bytes,
        int(snapshot_ts),
        int(horizon_end_ts),
        *RTRP_BIN_EDGES_HI,
        *RTRP_BIN_CENTERS,
    )

    # Section 1: String Table
    off = RTRP_HEADER_BYTES
    buf[off : off + str_bytes] = str_pool
    off += str_bytes

    # Section 2: Trip Index Table
    for s_off, s_len, ev_count, ev_start in trip_entries:
        _TRIP_ENTRY_STRUCT.pack_into(buf, off, s_off, s_len, ev_count, ev_start)
        off += RTRP_TRIP_ENTRY_BYTES

    # Section 3: Event Table
    for ev in all_events:
        d_obs_wire = int(ev.d_obs_min) if (int(ev.flags) & FLAG_HAS_D_OBS) != 0 else RTRP_D_OBS_MISSING
        _EVENT_STRUCT.pack_into(
            buf,
            off,
            float(ev.p_cancel),
            *ev.pmf_q16,
            *ev.factor_loadings_q8,
            int(ev.stop_seq),
            d_obs_wire,
            int(ev.overtake_wait_lb_min),
            int(ev.umlauf_wait_lb_min),
            int(ev.flags),
        )
        off += RTRP_EVENT_BYTES

    assert off == total_size - 4
    crc = zlib.crc32(memoryview(buf)[:off]) & 0xFFFFFFFF
    _CRC_STRUCT.pack_into(buf, off, crc)
    return bytes(buf)


def _moln_to_pmf20_single(moln: RtrpMolnRecord, shift_min: float = 0.0) -> list[float]:
    """Exact 20-bin CDF projection of a 4-component Hurdle-MoLN matching engine/src/rtrp.rs."""
    p0 = max(0.0, min(1.0, float(moln.p_ontime)))
    w = [max(0.0, float(x)) if math.isfinite(float(x)) else 0.0 for x in moln.weights]
    wsum = sum(w)
    if wsum > 0.0:
        w = [x / wsum for x in w]
    else:
        w = [1.0, 0.0, 0.0, 0.0]

    def _cdf(d: float) -> float:
        h = p0 if d >= 0.0 else 0.0
        sh = d - float(shift_min)
        if sh <= 1e-9:
            g = 0.0
        else:
            ly = math.log(sh)
            g = 0.0
            for wk, mk, sk in zip(w, moln.mu, moln.sigma):
                if wk > 1e-12:
                    sig = max(1e-6, float(sk))
                    z = (ly - float(mk)) / sig
                    g += wk * 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return max(0.0, min(1.0, h + (1.0 - p0) * g))

    pmf = [0.0] * RTRP_NUM_BINS
    prev = 0.0
    for b in range(RTRP_NUM_BINS - 1):
        c = _cdf(RTRP_BIN_EDGES_HI[b])
        pmf[b] = max(0.0, c - prev)
        prev = c
    pmf[RTRP_NUM_BINS - 1] = max(0.0, 1.0 - prev)
    s = sum(pmf)
    if s > 0.0:
        return [x / s for x in pmf]
    pmf[0] = 1.0
    return pmf


def _erf_np(x: np.ndarray) -> np.ndarray:
    """Fast vectorized Abramowitz-Stegun 7.1.26 erf approximation (max abs error < 1.5e-7)."""
    a = np.asarray(x, dtype=np.float64)
    sign = np.sign(a)
    ax = np.abs(a)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def build_moln4_batch_for_rtrp_v2(
    pmf_20: np.ndarray,
    native_moln_10: np.ndarray | None = None,
    *,
    shift_min: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 4-component shifted Hurdle-MoLN `(p_ontime, w[N,4], mu[N,4], sigma[N,4])` for RTRP v2.

    Uses native continuous Hurdle-MoLN parameters from `SeqHetSTGATv2` when available,
    aligning log-location, log-spread, and exact hurdle mass `p0` to the final calibrated
    ensemble `pmf_20` (solving `p0 + (1 - p0) * G(log(0.5 - shift)) = pmf_20[:, 0]`) so
    continuous sampling preserves both sub-minute smoothness and ensemble/online calibration.
    Falls back to a 4-component moment-matched lognormal mixture with exact hurdle inversion.
    """
    p = np.asarray(pmf_20, dtype=np.float64)
    n = len(p)
    p_ontime = np.zeros(n, dtype=np.float32)
    w_out = np.zeros((n, RTRP_V2_NUM_COMP), dtype=np.float32)
    mu_out = np.zeros((n, RTRP_V2_NUM_COMP), dtype=np.float32)
    sig_out = np.full((n, RTRP_V2_NUM_COMP), 0.5, dtype=np.float32)
    if n == 0:
        return p_ontime, w_out, mu_out, sig_out

    p = np.clip(p, 0.0, 1.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    sh = float(shift_min)
    target_mean = np.maximum(0.0, p @ RTRP_BIN_CENTERS_NP)
    target_p0 = np.clip(p[:, 0], 0.0, 0.999)
    log_e0 = math.log(max(1e-6, 0.5 - sh))
    inv_s2 = 1.0 / math.sqrt(2.0)

    # Positive-side (bins 1..19) log-scale moments for calibrated ensemble/online spread alignment
    p_pos = p[:, 1:]
    mass_pos = np.sum(p_pos, axis=1)
    q_pos = np.where(mass_pos[:, None] > 1e-9, p_pos / np.maximum(mass_pos[:, None], 1e-9), 1.0 / 19.0)
    log_c_pos = np.log(np.maximum(RTRP_BIN_CENTERS_NP[1:] - sh, 0.25))
    m_log_tgt = q_pos @ log_c_pos
    v_log_tgt = np.maximum(0.04, (q_pos @ (log_c_pos ** 2)) - m_log_tgt * m_log_tgt)
    s_log_tgt = np.sqrt(v_log_tgt)

    if native_moln_10 is not None and native_moln_10.shape == (n, 10):
        nm = np.asarray(native_moln_10, dtype=np.float64)
        wm_n = np.maximum(nm[:, 1:4], 1e-6)
        wm_n /= np.maximum(wm_n.sum(axis=1, keepdims=True), 1e-12)
        mu_n = np.clip(nm[:, 4:7], -4.0, 6.0)
        sig_n = np.clip(nm[:, 7:10], 0.05, 2.5)

        # Preserve native 3-component multi-modal shape while aligning log-mean & log-spread to pmf_20
        m_log_nat = np.sum(wm_n * mu_n, axis=1)
        v_log_nat = np.maximum(0.04, np.sum(wm_n * (sig_n * sig_n + (mu_n - m_log_nat[:, None]) ** 2), axis=1))
        s_log_nat = np.sqrt(v_log_nat)
        scale_s = np.clip(s_log_tgt / np.maximum(s_log_nat, 0.15), 0.60, 1.65)

        mu_adj = np.clip(m_log_tgt[:, None] + scale_s[:, None] * (mu_n - m_log_nat[:, None]), -3.5, 6.0)
        sig_adj = np.clip(scale_s[:, None] * sig_n, 0.08, 2.2)

        # Exact hurdle inversion: P(d <= 0.5) = p0 + (1 - p0) * G(log(0.5 - shift)) == target_p0
        g05 = np.sum(wm_n * 0.5 * (1.0 + _erf_np((log_e0 - mu_adj) * inv_s2 / sig_adj)), axis=1)
        p0_exact = np.clip((target_p0 - g05) / np.maximum(1.0 - g05, 1e-3), 0.0, 0.999)

        # Fine mean alignment step for shifted LogNormal clamped at 0
        comp_m = np.exp(np.clip(mu_adj + 0.5 * sig_adj * sig_adj, -6.0, 8.0))
        if sh < -1e-9:
            l_ms = math.log(-sh)
            p_gt0 = 0.5 * (1.0 + _erf_np((mu_adj - l_ms) * inv_s2 / sig_adj))
            p_gt0_t = 0.5 * (1.0 + _erf_np((mu_adj + sig_adj * sig_adj - l_ms) * inv_s2 / sig_adj))
            e_pos_k = np.maximum(0.0, comp_m * p_gt0_t + sh * p_gt0)
        else:
            e_pos_k = comp_m
        cur_mean = (1.0 - p0_exact) * np.sum(wm_n * e_pos_k, axis=1)
        need_corr = (mass_pos > 0.02) & (np.abs(target_mean - cur_mean) > 0.15)
        if np.any(need_corr):
            ratio = np.clip((target_mean[need_corr] + 0.5) / np.maximum(cur_mean[need_corr] + 0.5, 0.25), 0.70, 1.45)
            mu_adj[need_corr] = np.clip(mu_adj[need_corr] + 0.75 * np.log(ratio)[:, None], -3.5, 6.0)
            g05 = np.sum(wm_n * 0.5 * (1.0 + _erf_np((log_e0 - mu_adj) * inv_s2 / sig_adj)), axis=1)
            p0_exact = np.clip((target_p0 - g05) / np.maximum(1.0 - g05, 1e-3), 0.0, 0.999)

        p_ontime = p0_exact.astype(np.float32)
        w_out[:, :3] = wm_n.astype(np.float32)
        w_out[:, 3] = 0.0
        mu_out[:, :3] = mu_adj.astype(np.float32)
        mu_out[:, 3] = 0.0
        sig_out[:, :3] = sig_adj.astype(np.float32)
        sig_out[:, 3] = 0.5
        return p_ontime, w_out, mu_out, sig_out

    # Fallback: 4-component piecewise log-scale moment match across bins 1..4, 5..8, 9..13, 14..19
    groups = ((1, 5), (5, 9), (9, 14), (14, 20))
    log_c = np.log(np.maximum(RTRP_BIN_CENTERS_NP - sh, 0.25))
    for k, (lo, hi) in enumerate(groups):
        pk = p[:, lo:hi]
        wk = np.sum(pk, axis=1)
        pk_norm = np.where(wk[:, None] > 1e-9, pk / np.maximum(wk[:, None], 1e-9), 1.0 / (hi - lo))
        mk = pk_norm @ log_c[lo:hi]
        vk = np.maximum(0.04, (pk_norm @ (log_c[lo:hi] ** 2)) - mk * mk)
        w_out[:, k] = wk.astype(np.float32)
        mu_out[:, k] = np.clip(mk, -3.0, 6.0).astype(np.float32)
        sig_out[:, k] = np.clip(np.sqrt(vk), 0.15, 2.0).astype(np.float32)
    wsum = np.sum(w_out, axis=1, keepdims=True)
    zero_w = wsum[:, 0] <= 1e-7
    if np.any(zero_w):
        w_out[zero_w, 0] = 1.0
        mu_out[zero_w, 0] = 0.2
        sig_out[zero_w, 0] = 0.35
        wsum = np.sum(w_out, axis=1, keepdims=True)
    w_norm = w_out.astype(np.float64) / np.maximum(wsum.astype(np.float64), 1e-12)
    g05_fb = np.sum(
        w_norm * 0.5 * (1.0 + _erf_np((log_e0 - mu_out.astype(np.float64)) * inv_s2 / sig_out.astype(np.float64))),
        axis=1,
    )
    p_ontime = np.clip((target_p0 - g05_fb) / np.maximum(1.0 - g05_fb, 1e-3), 0.0, 0.999).astype(np.float32)
    w_out = w_norm.astype(np.float32)
    return p_ontime, w_out, mu_out, sig_out


def encode_rtrp_v2_snapshot(
    snapshot_ts: int,
    horizon_end_ts: int,
    trips: Sequence[tuple[str, Sequence[RtrpV2EventRecord]]] | dict[str, Sequence[RtrpV2EventRecord]],
    header_flags: int = 0,
    moln_shift_m1: bool = True,
) -> bytes:
    """Encode `(trip_id, v2_events)` into canonical little-endian RTRP v2 wire bytes matching engine/src/rtrp.rs."""
    trip_items = list(trips.items()) if isinstance(trips, dict) else list(trips)
    eff_flags = (int(header_flags) & 0xFFFF) | (HEADER_FLAG_MOLN_SHIFT_M1 if moln_shift_m1 else 0)

    seen_tids: set[str] = set()
    str_pool = bytearray()
    trip_entries: list[tuple[int, int, int, int]] = []
    all_events: list[RtrpV2EventRecord] = []

    for trip_id, evs in trip_items:
        if trip_id in seen_tids:
            raise RtrpFormatError(f"duplicate trip_id '{trip_id}' in trip index table")
        seen_tids.add(trip_id)
        tid_bytes = trip_id.encode("utf-8")
        s_off = len(str_pool)
        str_pool.extend(tid_bytes)
        ev_start = len(all_events)
        sorted_evs = sorted(evs, key=lambda e: (int(e.stop_seq), int(e.flags) & (FLAG_ARRIVAL | FLAG_DEPARTURE)))
        for ev in sorted_evs:
            if not (0.0 <= float(ev.p_cancel) <= 1.0):
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} invalid p_cancel={ev.p_cancel}")
            if not (0.0 <= float(ev.moln.p_ontime) <= 1.0):
                raise RtrpFormatError(f"trip '{trip_id}' stop {ev.stop_seq} invalid p_ontime={ev.moln.p_ontime}")
            all_events.append(ev)
        trip_entries.append((s_off, len(tid_bytes), len(sorted_evs), ev_start))

    n_trips = len(trip_entries)
    n_events = len(all_events)
    str_bytes = len(str_pool)
    total_size = (
        RTRP_HEADER_BYTES
        + str_bytes
        + n_trips * RTRP_TRIP_ENTRY_BYTES
        + n_events * RTRP_V2_EVENT_BYTES
        + 4
    )
    buf = bytearray(total_size)
    _HEADER_STRUCT.pack_into(
        buf,
        0,
        RTRP_MAGIC,
        RTRP_VERSION_V2,
        RTRP_NUM_BINS,
        RTRP_RANK_R,
        eff_flags,
        n_trips,
        n_events,
        str_bytes,
        int(snapshot_ts),
        int(horizon_end_ts),
        *RTRP_BIN_EDGES_HI,
        *RTRP_BIN_CENTERS,
    )
    off = RTRP_HEADER_BYTES
    buf[off : off + str_bytes] = str_pool
    off += str_bytes
    for s_off, s_len, ev_count, ev_start in trip_entries:
        _TRIP_ENTRY_STRUCT.pack_into(buf, off, s_off, s_len, ev_count, ev_start)
        off += RTRP_TRIP_ENTRY_BYTES
    for ev in all_events:
        d_obs_wire = int(ev.d_obs_min) if (int(ev.flags) & FLAG_HAS_D_OBS) != 0 else RTRP_D_OBS_MISSING
        m = ev.moln
        _EVENT_V2_STRUCT.pack_into(
            buf,
            off,
            float(ev.p_cancel),
            float(m.p_ontime),
            *[float(x) for x in m.weights],
            *[float(x) for x in m.mu],
            *[float(x) for x in m.sigma],
            *ev.factor_loadings_q8,
            int(ev.stop_seq),
            d_obs_wire,
            int(ev.overtake_wait_lb_min),
            int(ev.umlauf_wait_lb_min),
            int(ev.flags),
        )
        off += RTRP_V2_EVENT_BYTES
    assert off == total_size - 4
    crc = zlib.crc32(memoryview(buf)[:off]) & 0xFFFFFFFF
    _CRC_STRUCT.pack_into(buf, off, crc)
    return bytes(buf)


def write_rtrp_v2_snapshot(
    out_path: Path | str,
    snapshot_ts: int,
    horizon_end_ts: int,
    trips: Sequence[tuple[str, Sequence[RtrpV2EventRecord]]] | dict[str, Sequence[RtrpV2EventRecord]],
    header_flags: int = 0,
    moln_shift_m1: bool = True,
) -> dict[str, Any]:
    """Atomically write an RTRP v2 continuous Hurdle-MoLN snapshot (`<out>.tmp.<pid>` -> `fsync` -> `os.replace`)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = encode_rtrp_v2_snapshot(
        snapshot_ts, horizon_end_ts, trips, header_flags=header_flags, moln_shift_m1=moln_shift_m1
    )
    (crc_val,) = _CRC_STRUCT.unpack_from(payload, len(payload) - 4)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    try:
        with tmp_p.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
    except Exception:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except OSError:
            pass
        raise
    hdr = _HEADER_STRUCT.unpack_from(payload, 0)
    return {
        "path": str(out_p),
        "version": RTRP_VERSION_V2,
        "bytes": len(payload),
        "n_trips": int(hdr[5]),
        "n_events": int(hdr[6]),
        "crc32": f"0x{crc_val:08x}",
        "snapshot_ts": int(snapshot_ts),
        "horizon_end_ts": int(horizon_end_ts),
    }


def decode_rtrp_snapshot(raw: bytes | bytearray | memoryview) -> RtrpSnapshotData:
    """Decode and strictly validate RTRP v1 or v2 wire bytes matching every invariant in engine/src/rtrp.rs."""
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < RTRP_HEADER_BYTES + 4:
        raise RtrpFormatError(f"RTRP payload too short ({n_bytes} bytes)")

    magic = bytes(mv[:4])
    if magic != RTRP_MAGIC:
        raise RtrpFormatError(f"RTRP bad magic: {magic!r} (expected b'RTRP')")

    # Verify trailing CRC32 over [0 .. len - 4] before trusting header table offsets
    payload_len = n_bytes - 4
    (expected_crc,) = _CRC_STRUCT.unpack_from(mv, payload_len)
    actual_crc = zlib.crc32(mv[:payload_len]) & 0xFFFFFFFF
    if expected_crc != actual_crc:
        raise RtrpFormatError(
            f"RTRP CRC32 mismatch: footer=0x{expected_crc:08x}, computed=0x{actual_crc:08x}"
        )

    hdr = _HEADER_STRUCT.unpack_from(mv, 0)
    version = hdr[1]
    num_bins = hdr[2]
    rank_r = hdr[3]
    header_flags = int(hdr[4])
    n_trips = hdr[5]
    n_events = hdr[6]
    string_table_bytes = hdr[7]
    snapshot_ts = hdr[8]
    horizon_end_ts = hdr[9]
    bin_edges_hi = tuple(float(x) for x in hdr[10:30])
    bin_centers = tuple(float(x) for x in hdr[30:50])

    if version not in (RTRP_VERSION, RTRP_VERSION_V2):
        raise RtrpFormatError(f"RTRP unsupported version {version} (expected 1 or 2)")
    if num_bins != RTRP_NUM_BINS or rank_r != RTRP_RANK_R:
        raise RtrpFormatError(f"RTRP invalid dims num_bins={num_bins} rank_r={rank_r} (expected 20, 16)")
    moln_shift_min = -1.0 if (header_flags & HEADER_FLAG_MOLN_SHIFT_M1) != 0 else 0.0
    event_stride = RTRP_V2_EVENT_BYTES if version == RTRP_VERSION_V2 else RTRP_EVENT_BYTES

    # Validate canonical 20-bin grid (exact mirror of engine/src/rtrp.rs:514-538)
    for i in range(RTRP_NUM_BINS - 1):
        e = bin_edges_hi[i]
        if not math.isfinite(e) or abs(e - RTRP_BIN_EDGES_HI[i]) > 1e-3:
            raise RtrpFormatError(f"bin_edges_hi[{i}]={e} expected {RTRP_BIN_EDGES_HI[i]}")
    last_edge = bin_edges_hi[RTRP_NUM_BINS - 1]
    last_edge_ok = (math.isinf(last_edge) and last_edge > 0.0) or (
        math.isfinite(last_edge) and last_edge > 180.5
    )
    if not last_edge_ok:
        raise RtrpFormatError(f"bin_edges_hi[19]={last_edge} must be +inf or finite >180.5")
    for i in range(RTRP_NUM_BINS):
        c = bin_centers[i]
        if not math.isfinite(c) or abs(c - RTRP_BIN_CENTERS[i]) > 1e-3:
            raise RtrpFormatError(f"bin_centers[{i}]={c} expected {RTRP_BIN_CENTERS[i]}")

    expected_size = (
        RTRP_HEADER_BYTES
        + string_table_bytes
        + n_trips * RTRP_TRIP_ENTRY_BYTES
        + n_events * event_stride
        + 4
    )
    if n_bytes != expected_size:
        raise RtrpFormatError(f"RTRP size mismatch: expected {expected_size} bytes, got {n_bytes}")

    str_start = RTRP_HEADER_BYTES
    trip_start = str_start + string_table_bytes
    event_start = trip_start + n_trips * RTRP_TRIP_ENTRY_BYTES

    str_pool = bytes(mv[str_start:trip_start])
    all_events: list[RtrpEventRecord] = []
    all_molns: list[RtrpMolnRecord] = []
    for idx in range(n_events):
        off = event_start + idx * event_stride
        if version == RTRP_VERSION_V2:
            unpacked = _EVENT_V2_STRUCT.unpack_from(mv, off)
            p_cancel = float(unpacked[0])
            if not math.isfinite(p_cancel) or not (0.0 <= p_cancel <= 1.0):
                raise RtrpFormatError(f"event {idx} p_cancel={p_cancel} out of [0,1]")
            p_ontime = float(unpacked[1])
            if not math.isfinite(p_ontime) or not (0.0 <= p_ontime <= 1.0):
                raise RtrpFormatError(f"v2 event {idx} p_ontime={p_ontime} out of [0,1]")
            weights = tuple(float(x) for x in unpacked[2:6])
            mu = tuple(float(x) for x in unpacked[6:10])
            sigma = tuple(float(x) for x in unpacked[10:14])
            moln = RtrpMolnRecord(p_ontime=p_ontime, weights=weights, mu=mu, sigma=sigma)  # type: ignore[arg-type]
            all_molns.append(moln)
            pmf_q16 = quantize_pmf_q16(_moln_to_pmf20_single(moln, shift_min=moln_shift_min))
            factor_loadings_q8 = tuple(int(x) for x in unpacked[14:30])
            stop_seq = int(unpacked[30])
            d_obs_min = int(unpacked[31])
            overtake_lb = int(unpacked[32])
            umlauf_lb = int(unpacked[33])
            flags = int(unpacked[34])
        else:
            unpacked = _EVENT_STRUCT.unpack_from(mv, off)
            p_cancel = float(unpacked[0])
            if not math.isfinite(p_cancel) or not (0.0 <= p_cancel <= 1.0):
                raise RtrpFormatError(f"event {idx} p_cancel={p_cancel} out of [0,1]")
            pmf_q16 = tuple(int(x) for x in unpacked[1:21])
            factor_loadings_q8 = tuple(int(x) for x in unpacked[21:37])
            stop_seq = int(unpacked[37])
            d_obs_min = int(unpacked[38])
            overtake_lb = int(unpacked[39])
            umlauf_lb = int(unpacked[40])
            flags = int(unpacked[41])
        all_events.append(
            RtrpEventRecord(
                stop_seq=stop_seq,
                flags=flags,
                p_cancel=p_cancel,
                pmf_q16=pmf_q16,
                factor_loadings_q8=factor_loadings_q8,
                d_obs_min=d_obs_min,
                overtake_wait_lb_min=overtake_lb,
                umlauf_wait_lb_min=umlauf_lb,
            )
        )

    trips: dict[str, list[RtrpEventRecord]] = {}
    moln_trips: dict[str, list[RtrpMolnRecord]] | None = {} if version == RTRP_VERSION_V2 else None
    for t in range(n_trips):
        off = trip_start + t * RTRP_TRIP_ENTRY_BYTES
        s_off, s_len, ev_count, ev_start = _TRIP_ENTRY_STRUCT.unpack_from(mv, off)
        s_end = s_off + s_len
        if s_end > len(str_pool):
            raise RtrpFormatError(f"trip {t} string slice [{s_off}..{s_end}] exceeds pool {len(str_pool)}")
        try:
            trip_id = str_pool[s_off:s_end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RtrpFormatError("RTRP invalid UTF-8 in trip string table") from exc

        ev_end = ev_start + ev_count
        if ev_end > n_events:
            raise RtrpFormatError(f"trip {t} event slice [{ev_start}..{ev_end}] exceeds n_events {n_events}")
        ev_slice = all_events[ev_start:ev_end]
        for i in range(len(ev_slice) - 1):
            if ev_slice[i].stop_seq > ev_slice[i + 1].stop_seq:
                raise RtrpFormatError(
                    f"trip '{trip_id}' events not sorted by stop_seq ({ev_slice[i].stop_seq} > {ev_slice[i + 1].stop_seq})"
                )
        if trip_id in trips:
            raise RtrpFormatError(f"duplicate trip_id '{trip_id}' in trip index table")
        trips[trip_id] = ev_slice
        if moln_trips is not None:
            moln_trips[trip_id] = all_molns[ev_start:ev_end]

    return RtrpSnapshotData(
        snapshot_ts=snapshot_ts,
        horizon_end_ts=horizon_end_ts,
        n_trips=n_trips,
        n_events=n_events,
        crc32=actual_crc,
        bin_edges_hi=bin_edges_hi,
        bin_centers=bin_centers,
        trips=trips,
        header_flags=header_flags,
        copula_nu=header_flags & 0xFF,
        version=version,
        moln_shift_min=moln_shift_min,
        moln_trips=moln_trips,
    )


def write_rtrp_snapshot(
    out_path: Path | str,
    snapshot_ts: int,
    horizon_end_ts: int,
    trips: Sequence[tuple[str, Sequence[RtrpEventRecord]]] | dict[str, Sequence[RtrpEventRecord]],
    header_flags: int = 0,
) -> dict[str, Any]:
    """Atomically write an RTRP v1 snapshot (`<out>.tmp.<pid>` -> `fsync` -> `os.replace`)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = encode_rtrp_snapshot(snapshot_ts, horizon_end_ts, trips, header_flags=header_flags)
    (crc_val,) = _CRC_STRUCT.unpack_from(payload, len(payload) - 4)

    tmp_p = out_p.with_name(f"{out_p.name}.tmp.{os.getpid()}")
    try:
        with tmp_p.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_p)
    except Exception:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except OSError:
            pass
        raise

    hdr = _HEADER_STRUCT.unpack_from(payload, 0)
    n_trips = int(hdr[5])
    n_events = int(hdr[6])
    return {
        "path": str(out_p),
        "bytes": len(payload),
        "n_trips": n_trips,
        "n_events": n_events,
        "crc32": f"0x{crc_val:08x}",
        "snapshot_ts": int(snapshot_ts),
        "horizon_end_ts": int(horizon_end_ts),
    }


def read_rtrp_snapshot(path: Path | str) -> RtrpSnapshotData:
    """Read and validate an RTRP v1 binary snapshot file."""
    raw = Path(path).read_bytes()
    return decode_rtrp_snapshot(raw)


def trigger_reload_snapshot(
    reload_url: str,
    timeout_sec: float = 5.0,
    auth_token: str | None = None,
) -> tuple[bool, int | None, str]:
    """POST to the Rust engine's admin reload endpoint using stdlib `urllib.request`."""
    from urllib.parse import urlparse

    headers = {"Content-Length": "0", "User-Agent": "rtrp-inference-daemon/1.0"}
    tok = (auth_token if auth_token is not None else os.environ.get("ADMIN_TOKEN", "")).strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    req = urllib.request.Request(
        reload_url,
        data=b"",
        method="POST",
        headers=headers,
    )
    host = (urlparse(reload_url).hostname or "").lower()
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if is_loopback
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            status = int(resp.getcode() or 200)
            body = resp.read().decode("utf-8", errors="replace").strip()
            return (200 <= status < 300), status, body
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        log.warning("HTTP hot-reload %s failed: HTTP %s %s", reload_url, exc.code, body)
        return False, int(exc.code), body or str(exc)
    except Exception as exc:
        log.warning("HTTP hot-reload %s failed: %s", reload_url, exc)
        return False, None, str(exc)


# ---------------------------------------------------------------------------
# 2. Pure-Python Zero-Dependency GTFS-RT v2 Decoder (+ optional gtfs_realtime_pb2)
# ---------------------------------------------------------------------------


@dataclass
class GtfsRtTripUpdate:
    raw_trip_id: str
    start_date: str | None = None
    canceled: bool = False
    trip_delay_min: int | None = None
    timestamp: int | None = None
    stop_arr_delays: dict[str, int] = field(default_factory=dict)
    stop_dep_delays: dict[str, int] = field(default_factory=dict)
    seq_arr_delays: dict[int, int] = field(default_factory=dict)
    seq_dep_delays: dict[int, int] = field(default_factory=dict)
    skipped_stops: set[str] = field(default_factory=set)
    skipped_seqs: set[int] = field(default_factory=set)


@dataclass
class GtfsRtFeed:
    timestamp: int | None
    total_entities: int
    updates_by_raw_trip: dict[str, GtfsRtTripUpdate]
    updates_by_date_trip: dict[tuple[str | None, str], GtfsRtTripUpdate] = field(default_factory=dict)


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Protobuf varint overflow")
    raise ValueError("Truncated protobuf varint")


def _skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("Truncated protobuf 64-bit field")
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos, end)
        if pos + length > end:
            raise ValueError("Truncated protobuf length-delimited field")
        return pos + length
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("Truncated protobuf 32-bit field")
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _read_len_slice(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    length, pos = _read_varint(buf, pos, end)
    slice_end = pos + length
    if slice_end > end:
        raise ValueError(f"Truncated protobuf length-delimited field ({slice_end} > {end})")
    return pos, slice_end


def _to_i32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _decode_stop_time_event_pb(buf: memoryview, pos: int, end: int) -> int | None:
    delay_sec: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 0:
            raw_v, pos = _read_varint(buf, pos, end)
            delay_sec = _to_i32(raw_v)
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return delay_sec


def _decode_stop_time_update_pb(
    buf: memoryview, pos: int, end: int
) -> tuple[int | None, str | None, int | None, int | None, int | None]:
    stop_seq: int | None = None
    stop_id: str | None = None
    arr_sec: int | None = None
    dep_sec: int | None = None
    sched_rel: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 0:
            v, pos = _read_varint(buf, pos, end)
            stop_seq = int(v)
        elif field_num == 2 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            arr_sec = _decode_stop_time_event_pb(buf, s_pos, s_end)
            pos = s_end
        elif field_num == 3 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            dep_sec = _decode_stop_time_event_pb(buf, s_pos, s_end)
            pos = s_end
        elif field_num == 4 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            stop_id = bytes(buf[s_pos:s_end]).decode("utf-8", errors="replace")
            pos = s_end
        elif field_num == 5 and wire_type == 0:
            v, pos = _read_varint(buf, pos, end)
            sched_rel = _to_i32(v)
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return stop_seq, stop_id, arr_sec, dep_sec, sched_rel


def _decode_trip_descriptor_pb(buf: memoryview, pos: int, end: int) -> tuple[str | None, str | None, int | None]:
    trip_id: str | None = None
    start_date: str | None = None
    sched_rel: int | None = None
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            trip_id = bytes(buf[s_pos:s_end]).decode("utf-8", errors="replace")
            pos = s_end
        elif field_num == 3 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            start_date = bytes(buf[s_pos:s_end]).decode("utf-8", errors="replace")
            pos = s_end
        elif field_num == 4 and wire_type == 0:
            v, pos = _read_varint(buf, pos, end)
            sched_rel = _to_i32(v)
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return trip_id, start_date, sched_rel


def _decode_trip_update_pb(
    buf: memoryview,
    pos: int,
    end: int,
    valid_raw_trip_ids: set[str] | None = None,
    feed_yyyymmdd: str | None = None,
    allowed_yyyymmdd: set[str] | None = None,
) -> GtfsRtTripUpdate | None:
    trip_id: str | None = None
    start_date: str | None = None
    sched_rel: int | None = None
    tu_ts: int | None = None
    tu_delay_sec: int | None = None
    stus: list[tuple[int | None, str | None, int | None, int | None, int | None]] = []

    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            trip_id, start_date, sched_rel = _decode_trip_descriptor_pb(buf, s_pos, s_end)
            pos = s_end
            # Fast early exit: skip decoding StopTimeUpdates for irrelevant trips/dates
            if valid_raw_trip_ids is not None and (not trip_id or trip_id not in valid_raw_trip_ids):
                return None
            if start_date:
                if allowed_yyyymmdd is not None:
                    if start_date not in allowed_yyyymmdd:
                        return None
                elif feed_yyyymmdd and start_date != feed_yyyymmdd:
                    return None
        elif field_num == 2 and wire_type == 2:
            s_pos, s_end = _read_len_slice(buf, pos, end)
            stus.append(_decode_stop_time_update_pb(buf, s_pos, s_end))
            pos = s_end
        elif field_num == 4 and wire_type == 0:
            v, pos = _read_varint(buf, pos, end)
            tu_ts = int(v)
        elif field_num == 5 and wire_type == 0:
            v, pos = _read_varint(buf, pos, end)
            tu_delay_sec = _to_i32(v)
        else:
            pos = _skip_field(buf, pos, end, wire_type)

    if not trip_id:
        return None
    if valid_raw_trip_ids is not None and trip_id not in valid_raw_trip_ids:
        return None
    upd = GtfsRtTripUpdate(
        raw_trip_id=trip_id,
        start_date=start_date,
        canceled=(sched_rel == 3),
        trip_delay_min=(int(round(tu_delay_sec / 60.0)) if tu_delay_sec is not None else None),
        timestamp=tu_ts,
    )
    for stop_seq, stop_id, arr_sec, dep_sec, stu_rel in stus:
        if stu_rel == 1:
            if stop_id:
                upd.skipped_stops.add(stop_id)
            if stop_seq is not None:
                upd.skipped_seqs.add(stop_seq)
        if arr_sec is not None:
            dm = int(round(arr_sec / 60.0))
            if stop_id:
                upd.stop_arr_delays[stop_id] = dm
            if stop_seq is not None:
                upd.seq_arr_delays[stop_seq] = dm
        if dep_sec is not None:
            dm = int(round(dep_sec / 60.0))
            if stop_id:
                upd.stop_dep_delays[stop_id] = dm
            if stop_seq is not None:
                upd.seq_dep_delays[stop_seq] = dm
    return upd


def decode_gtfs_rt_pb(
    raw_bytes: bytes,
    target_yyyymmdd: str | None = None,
    valid_raw_trip_ids: set[str] | None = None,
    extra_yyyymmdd: set[str] | None = None,
) -> GtfsRtFeed:
    """Decode a GTFS-Realtime protobuf payload using `gtfs_realtime_pb2` if installed, else pure Python."""
    try:
        from google.transit import gtfs_realtime_pb2  # type: ignore

        feed_msg = gtfs_realtime_pb2.FeedMessage()
        feed_msg.ParseFromString(raw_bytes)
        feed_ts = int(feed_msg.header.timestamp) if feed_msg.header.HasField("timestamp") else None
        feed_yyyymmdd = (
            target_yyyymmdd
            if target_yyyymmdd
            else (
                datetime.fromtimestamp(feed_ts, tz=timezone.utc).astimezone(BERLIN_TZ).strftime("%Y%m%d")
                if feed_ts
                else None
            )
        )
        allowed_dates: set[str] | None = None
        if feed_yyyymmdd or extra_yyyymmdd:
            allowed_dates = set(extra_yyyymmdd or ())
            if feed_yyyymmdd:
                allowed_dates.add(feed_yyyymmdd)
        updates: dict[str, GtfsRtTripUpdate] = {}
        updates_by_dt: dict[tuple[str | None, str], GtfsRtTripUpdate] = {}
        for ent in feed_msg.entity:
            if ent.is_deleted or not ent.HasField("trip_update"):
                continue
            tu = ent.trip_update
            tid = tu.trip.trip_id
            if not tid or (valid_raw_trip_ids is not None and tid not in valid_raw_trip_ids):
                continue
            sd = tu.trip.start_date if tu.trip.HasField("start_date") else None
            if sd and allowed_dates is not None and sd not in allowed_dates:
                continue
            upd = GtfsRtTripUpdate(
                raw_trip_id=tid,
                start_date=sd,
                canceled=(tu.trip.schedule_relationship == 3),
                trip_delay_min=(int(round(tu.delay / 60.0)) if tu.HasField("delay") else None),
                timestamp=(int(tu.timestamp) if tu.HasField("timestamp") else None),
            )
            for stu in tu.stop_time_update:
                sid = stu.stop_id if stu.HasField("stop_id") else None
                sseq = int(stu.stop_sequence) if stu.HasField("stop_sequence") else None
                if stu.schedule_relationship == 1:
                    if sid:
                        upd.skipped_stops.add(sid)
                    if sseq is not None:
                        upd.skipped_seqs.add(sseq)
                if stu.HasField("arrival") and stu.arrival.HasField("delay"):
                    dm = int(round(stu.arrival.delay / 60.0))
                    if sid:
                        upd.stop_arr_delays[sid] = dm
                    if sseq is not None:
                        upd.seq_arr_delays[sseq] = dm
                if stu.HasField("departure") and stu.departure.HasField("delay"):
                    dm = int(round(stu.departure.delay / 60.0))
                    if sid:
                        upd.stop_dep_delays[sid] = dm
                    if sseq is not None:
                        upd.seq_dep_delays[sseq] = dm
            updates_by_dt[(sd, tid)] = upd
            if (not feed_yyyymmdd or not sd or sd == feed_yyyymmdd) and (
                tid not in updates or (feed_yyyymmdd and sd == feed_yyyymmdd)
            ):
                updates[tid] = upd
        return GtfsRtFeed(
            timestamp=feed_ts,
            total_entities=len(feed_msg.entity),
            updates_by_raw_trip=updates,
            updates_by_date_trip=updates_by_dt,
        )
    except ImportError:
        pass

    # Pure-Python wire decoder matching engine/src/realtime.rs
    mv = memoryview(raw_bytes)
    n = len(mv)
    pos = 0
    feed_ts: int | None = None
    feed_yyyymmdd: str | None = target_yyyymmdd
    allowed_dates_py: set[str] | None = set(extra_yyyymmdd or ()) if extra_yyyymmdd else None
    if allowed_dates_py is not None and feed_yyyymmdd:
        allowed_dates_py.add(feed_yyyymmdd)
    total_entities = 0
    raw_updates: list[GtfsRtTripUpdate] = []

    while pos < n:
        tag, pos = _read_varint(mv, pos, n)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            h_pos, h_end = _read_len_slice(mv, pos, n)
            while h_pos < h_end:
                h_tag, h_pos = _read_varint(mv, h_pos, h_end)
                h_fn = h_tag >> 3
                h_wt = h_tag & 0x07
                if h_fn == 3 and h_wt == 0:
                    v, h_pos = _read_varint(mv, h_pos, h_end)
                    feed_ts = int(v)
                    if not target_yyyymmdd:
                        feed_yyyymmdd = (
                            datetime.fromtimestamp(feed_ts, tz=timezone.utc)
                            .astimezone(BERLIN_TZ)
                            .strftime("%Y%m%d")
                        )
                        if allowed_dates_py is not None and feed_yyyymmdd:
                            allowed_dates_py.add(feed_yyyymmdd)
                else:
                    h_pos = _skip_field(mv, h_pos, h_end, h_wt)
            pos = h_end
        elif field_num == 2 and wire_type == 2:
            e_pos, e_end = _read_len_slice(mv, pos, n)
            total_entities += 1
            is_del = False
            tu_slice: tuple[int, int] | None = None
            while e_pos < e_end:
                e_tag, e_pos = _read_varint(mv, e_pos, e_end)
                e_fn = e_tag >> 3
                e_wt = e_tag & 0x07
                if e_fn == 2 and e_wt == 0:
                    v, e_pos = _read_varint(mv, e_pos, e_end)
                    is_del = v != 0
                elif e_fn == 3 and e_wt == 2:
                    t_pos, t_end = _read_len_slice(mv, e_pos, e_end)
                    tu_slice = (t_pos, t_end)
                    e_pos = t_end
                else:
                    e_pos = _skip_field(mv, e_pos, e_end, e_wt)
            if not is_del and tu_slice is not None:
                upd = _decode_trip_update_pb(
                    mv,
                    tu_slice[0],
                    tu_slice[1],
                    valid_raw_trip_ids=valid_raw_trip_ids,
                    feed_yyyymmdd=feed_yyyymmdd,
                    allowed_yyyymmdd=allowed_dates_py,
                )
                if upd is not None:
                    raw_updates.append(upd)
            pos = e_end
        else:
            pos = _skip_field(mv, pos, n, wire_type)

    updates_by_tid: dict[str, GtfsRtTripUpdate] = {}
    updates_by_dt_py: dict[tuple[str | None, str], GtfsRtTripUpdate] = {}
    for upd in raw_updates:
        if upd.start_date:
            if allowed_dates_py is not None:
                if upd.start_date not in allowed_dates_py:
                    continue
            elif feed_yyyymmdd and upd.start_date != feed_yyyymmdd:
                continue
        updates_by_dt_py[(upd.start_date, upd.raw_trip_id)] = upd
        if (not feed_yyyymmdd or not upd.start_date or upd.start_date == feed_yyyymmdd) and (
            upd.raw_trip_id not in updates_by_tid or (feed_yyyymmdd and upd.start_date == feed_yyyymmdd)
        ):
            updates_by_tid[upd.raw_trip_id] = upd
    return GtfsRtFeed(
        timestamp=feed_ts,
        total_entities=total_entities,
        updates_by_raw_trip=updates_by_tid,
        updates_by_date_trip=updates_by_dt_py,
    )


# ---------------------------------------------------------------------------
# 3. GTFS Timetable Loader (100% aligned with engine/src/gtfs.rs internal_id & stop_seq)
# ---------------------------------------------------------------------------


def norm_station(name: str | None) -> str:
    """Normalize German station names identically to pipeline/models/build_features.py."""
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"^(s\+u|s|u)\s+", "", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\bbahnhof\b|\bbhf\.?\b|\bbf\.?\b", "", s)
    s = re.sub(r"\s*\(tief\)|\s+tief\b", "", s)
    s = re.sub(r"\s*\(gl\.\s*[^)]+\)", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = re.sub(r"(nord|sued|ost|west)bahnhof\b", r"\1", s)
    s = re.sub(r"\bbusbf\b", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def classify_route(feed: str, route_short: str) -> tuple[str, str, bool]:
    """Classify GTFS route identically to engine/src/gtfs.rs::classify_route."""
    upper = route_short.strip().upper()
    line_clean = "".join(ch for ch in upper if not ch.isspace())
    if upper.startswith(("ICE", "ECE", "TGV", "RJ", "ES")):
        cat = "ICE"
    elif upper.startswith(("IC", "EC", "FLX", "NJ", "EN", "BTE")):
        cat = "IC"
    elif upper.startswith(("RE", "IRE", "MEX", "FEX", "RRX")):
        cat = "RE"
    elif upper.startswith("S") and len(upper) > 1 and (upper[1].isdigit() or upper[1] == " "):
        cat = "S"
    elif upper.startswith("RB"):
        cat = "RB"
    elif feed == "fv":
        cat = "IC"
    else:
        cat = "RB"
    is_ld = cat in ("ICE", "IC") or (feed == "fv" and cat not in ("RE", "RB", "S"))
    return cat, line_clean, is_ld


def _parse_gtfs_time_min(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    parts = s.split(":")
    if len(parts) < 2:
        return None
    try:
        h = int(parts[0])
        m = int(parts[1])
        sec = int(parts[2]) if len(parts) >= 3 and parts[2] else 0
    except ValueError:
        return None
    return h * 60 + m + (1 if sec >= 30 else 0)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


@dataclass
class GtfsStopInfo:
    stop_id: str
    parent_id: str
    name: str
    station_key: str
    lat: float
    lon: float


@dataclass
class GtfsTripSchedule:
    internal_id: str
    raw_trip_id: str
    feed: str
    train_cat: str
    line_clean: str
    is_regional: bool
    service_day_offset: int
    stop_ids: list[str]
    parent_ids: list[str]
    gtfs_seqs: list[int]
    station_keys: list[str]
    lats: list[float]
    lons: list[float]
    arr_mins: list[int]
    dep_mins: list[int]
    agency_name: str = ""
    route_type_token: str = ""
    cum_dist_km: list[float] | None = None
    hop_bearings: list[float] | None = None

    def ensure_geometry(self) -> tuple[list[float], list[float]]:
        """Lazily compute cumulative distance traveled (km) and hop bearings (deg)."""
        if self.cum_dist_km is not None and self.hop_bearings is not None:
            return self.cum_dist_km, self.hop_bearings
        n = len(self.lats)
        cum = [0.0] * n
        brg = [0.0] * n
        acc = 0.0
        for i in range(1, n):
            lat0, lon0 = self.lats[i - 1], self.lons[i - 1]
            lat1, lon1 = self.lats[i], self.lons[i]
            if (lat0 != 0.0 or lon0 != 0.0) and (lat1 != 0.0 or lon1 != 0.0):
                acc += _haversine_km(lat0, lon0, lat1, lon1)
                brg[i] = _bearing_deg(lat0, lon0, lat1, lon1)
            cum[i] = acc
        if n >= 2:
            brg[0] = brg[1]
        self.cum_dist_km = cum
        self.hop_bearings = brg
        return cum, brg


def _active_services_for_date(zf: zipfile.ZipFile, target_date: date) -> tuple[set[str], date | None, date | None]:
    """Return active service_ids for `target_date` plus `(min_date, max_date)` bounds."""
    date_int = target_date.year * 10000 + target_date.month * 100 + target_date.day
    day_names = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    wd_col = day_names[target_date.weekday()]
    active: set[str] = set()
    min_d: date | None = None
    max_d: date | None = None

    def _upd_bounds(d_str: str) -> None:
        nonlocal min_d, max_d
        if len(d_str) == 8 and d_str.isdigit():
            try:
                d = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
                if min_d is None or d < min_d:
                    min_d = d
                if max_d is None or d > max_d:
                    max_d = d
            except ValueError:
                pass

    names = set(zf.namelist())
    if "calendar.txt" in names:
        with zf.open("calendar.txt") as raw_f:
            rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
            for row in rdr:
                sid = (row.get("service_id") or "").strip()
                if not sid:
                    continue
                s_str = (row.get("start_date") or "").strip()
                e_str = (row.get("end_date") or "").strip()
                _upd_bounds(s_str)
                _upd_bounds(e_str)
                start_i = int(s_str) if s_str.isdigit() else 0
                end_i = int(e_str) if e_str.isdigit() else 99999999
                if (row.get(wd_col) or "").strip() == "1" and start_i <= date_int <= end_i:
                    active.add(sid)

    if "calendar_dates.txt" in names:
        with zf.open("calendar_dates.txt") as raw_f:
            rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
            for row in rdr:
                d_str = (row.get("date") or "").strip()
                exc = (row.get("exception_type") or "").strip()
                if exc == "1":
                    _upd_bounds(d_str)
                if not d_str.isdigit() or int(d_str) != date_int:
                    continue
                sid = (row.get("service_id") or "").strip()
                if exc == "1":
                    active.add(sid)
                elif exc == "2":
                    active.discard(sid)
    return active, min_d, max_d


def _resolve_gtfs_zips(gtfs_dir: Path | None) -> list[tuple[str, Path]]:
    """Find available GTFS zip files (`fv_free.zip`, `rv_free.zip`, or any `*.zip`)."""
    search_dirs: list[Path] = []
    if gtfs_dir is not None:
        search_dirs.append(gtfs_dir)
    else:
        search_dirs.extend([RAW_DIR, DATA_DIR / "gtfs"])

    for d in search_dirs:
        if not d.is_dir():
            continue
        found: list[tuple[str, Path]] = []
        fv = d / "fv_free.zip"
        rv = d / "rv_free.zip"
        if fv.exists():
            found.append(("fv", fv))
        if rv.exists():
            found.append(("rv", rv))
        if found:
            return found
        # Generic fallback: any *.zip in directory (avoid duplicate feed tags if >2 zips)
        used_tags: set[str] = set()
        for idx_z, zp in enumerate(sorted(d.glob("*.zip"))):
            base_tag = "fv" if "fv" in zp.stem.lower() else "rv"
            tag = base_tag if base_tag not in used_tags else f"{base_tag}{idx_z}"
            used_tags.add(tag)
            found.append((tag, zp))
        if found:
            return found
    return []


class GtfsDayCache:
    """In-memory per-service-date GTFS timetable cache so daemon cycles complete in <2s."""

    def __init__(self, gtfs_dir: Path | None = None) -> None:
        self.gtfs_dir = gtfs_dir
        self._cache_key: tuple[str, tuple[tuple[str, int, int, int], ...]] | None = None
        self.trips: list[GtfsTripSchedule] = []
        self.stops: dict[str, GtfsStopInfo] = {}
        self.service_date: date | None = None
        self.effective_gtfs_date: date | None = None

    def ensure_loaded(
        self,
        service_date: date,
        need_next_day: bool = False,
        need_prev_day: bool = False,
    ) -> list[GtfsTripSchedule]:
        from contextlib import ExitStack

        zips = _resolve_gtfs_zips(self.gtfs_dir)
        if not zips:
            log.warning("No GTFS zip files found under %s", self.gtfs_dir or "data/raw or data/gtfs")
            self.trips = []
            self._cache_key = None
            return self.trips

        try:
            fingerprints = tuple(
                (str(p), st.st_size, st.st_mtime_ns, st.st_ino)
                for _, p in zips
                for st in (p.stat(),)
            )
        except OSError as exc:
            log.warning("GTFS zip stat failed (%s); keeping previous cached timetable", exc)
            return self.trips

        key = (f"{service_date.isoformat()}|prev={int(need_prev_day)}|next={int(need_next_day)}", fingerprints)
        if self._cache_key == key and self.trips:
            return self.trips

        t0 = time.time()
        stops: dict[str, GtfsStopInfo] = {}
        trips_out: list[GtfsTripSchedule] = []
        eff_date = service_date

        try:
            with ExitStack() as stack:
                open_zips: list[tuple[str, Path, zipfile.ZipFile]] = [
                    (feed_tag, zpath, stack.enter_context(zipfile.ZipFile(zpath, "r")))
                    for feed_tag, zpath in zips
                ]
                # Pass 1: Read stops.txt across feeds (same open inode as Pass 2)
                for _tag, _zpath, zf in open_zips:
                    if "stops.txt" not in zf.namelist():
                        continue
                    with zf.open("stops.txt") as raw_f:
                        rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
                        for row in rdr:
                            sid = (row.get("stop_id") or "").strip()
                            if not sid or sid in stops:
                                continue
                            sname = (row.get("stop_name") or "").strip()
                            parent = (row.get("parent_station") or "").strip()
                            try:
                                lat = float(row.get("stop_lat") or 0.0)
                                lon = float(row.get("stop_lon") or 0.0)
                            except ValueError:
                                lat, lon = 0.0, 0.0
                            stops[sid] = GtfsStopInfo(
                                stop_id=sid,
                                parent_id=parent or sid,
                                name=sname,
                                station_key=norm_station(sname),
                                lat=lat,
                                lon=lon,
                            )
                # Resolve child station_key / coords from parent when missing
                for st in stops.values():
                    if st.parent_id != st.stop_id and st.parent_id in stops:
                        par = stops[st.parent_id]
                        if not st.station_key:
                            st.station_key = par.station_key
                        if st.lat == 0.0 and st.lon == 0.0:
                            st.lat, st.lon = par.lat, par.lon

                # Pass 2: Read routes, calendar, trips, stop_times from the exact same open ZipFile handles
                for feed_tag, zpath, zf in open_zips:
                    active_today, min_d, max_d = _active_services_for_date(zf, service_date)
                    if not active_today and min_d is not None and max_d is not None:
                        # Fallback to matching weekday inside GTFS feed bounds if static zip aged out
                        cand = min_d
                        while cand <= max_d and cand.weekday() != service_date.weekday():
                            cand += timedelta(days=1)
                        if cand > max_d:
                            cand = min_d
                        active_today, _, _ = _active_services_for_date(zf, cand)
                        eff_date = cand
                        log.warning(
                            "GTFS %s has no active services for %s (bounds %s..%s); falling back to %s",
                            zpath.name,
                            service_date,
                            min_d,
                            max_d,
                            cand,
                        )

                    active_next: set[str] = set()
                    if need_next_day:
                        active_next, _, _ = _active_services_for_date(zf, eff_date + timedelta(days=1))

                    active_prev: set[str] = set()
                    if need_prev_day:
                        active_prev, _, _ = _active_services_for_date(zf, eff_date - timedelta(days=1))

                    if not active_today and not active_next and not active_prev:
                        continue

                    agency_names: dict[str, str] = {}
                    if "agency.txt" in zf.namelist():
                        with zf.open("agency.txt") as raw_f:
                            rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
                            for row in rdr:
                                aid = (row.get("agency_id") or "").strip()
                                aname = (row.get("agency_name") or "").strip()
                                if aid:
                                    agency_names[aid] = aname

                    route_info: dict[str, tuple[str, str, bool, str, str]] = {}
                    with zf.open("routes.txt") as raw_f:
                        rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
                        for row in rdr:
                            rid = (row.get("route_id") or "").strip()
                            rshort = (row.get("route_short_name") or "").strip() or (
                                row.get("route_long_name") or ""
                            ).strip()
                            aid = (row.get("agency_id") or "").strip()
                            aname = agency_names.get(aid, "")
                            rtok = rshort.strip().upper().split()[0] if rshort.strip() else ""
                            cat, line_clean, is_ld = classify_route(feed_tag, rshort)
                            route_info[rid] = (cat, line_clean, is_ld, aname, rtok)

                    active_trip_meta: dict[str, tuple[str, str, bool, bool, bool, bool, str, str]] = {}
                    with zf.open("trips.txt") as raw_f:
                        rdr = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
                        for row in rdr:
                            sid = (row.get("service_id") or "").strip()
                            run_today = sid in active_today
                            run_next = sid in active_next
                            run_prev = sid in active_prev
                            if not run_today and not run_next and not run_prev:
                                continue
                            rid = (row.get("route_id") or "").strip()
                            tid = (row.get("trip_id") or "").strip()
                            rinfo = route_info.get(rid)
                            if rinfo is not None and tid:
                                cat, line_clean, is_ld, aname, rtok = rinfo
                                active_trip_meta[tid] = (cat, line_clean, not is_ld, run_today, run_next, run_prev, aname, rtok)

                    # Fast CSV index parsing for stop_times.txt (avoids DictReader overhead on 44MB RV file)
                    trip_rows: dict[str, list[tuple[int, str, int, int]]] = {}
                    with zf.open("stop_times.txt") as raw_f:
                        rdr = csv.reader(io.TextIOWrapper(raw_f, encoding="utf-8-sig"))
                        header = next(rdr, None)
                        if not header:
                            continue
                        idx_map = {h.strip(): i for i, h in enumerate(header)}
                        i_tid = idx_map["trip_id"]
                        i_arr = idx_map["arrival_time"]
                        i_dep = idx_map["departure_time"]
                        i_sid = idx_map["stop_id"]
                        i_seq = idx_map["stop_sequence"]

                        for row in rdr:
                            tid = row[i_tid].strip()
                            if tid not in active_trip_meta:
                                continue
                            sid = row[i_sid].strip()
                            if sid not in stops:
                                continue
                            arr_m = _parse_gtfs_time_min(row[i_arr])
                            dep_m = _parse_gtfs_time_min(row[i_dep])
                            if arr_m is not None and dep_m is not None:
                                if dep_m < arr_m:
                                    dep_m = arr_m
                            elif arr_m is not None:
                                dep_m = arr_m
                            elif dep_m is not None:
                                arr_m = dep_m
                            else:
                                continue
                            try:
                                seq = int(row[i_seq])
                            except ValueError:
                                seq = 0
                            lst = trip_rows.get(tid)
                            if lst is None:
                                trip_rows[tid] = [(seq, sid, arr_m, dep_m)]
                            else:
                                lst.append((seq, sid, arr_m, dep_m))

                    # Build trips matching engine/src/gtfs.rs:1345-1428
                    for tid, rows in trip_rows.items():
                        if len(rows) < 2:
                            continue
                        rows.sort(key=lambda x: x[0])
                        cat, line_clean, is_reg, run_today, run_next, run_prev, aname, rtok = active_trip_meta[tid]
                        day_specs = [(0, 2000, run_today)]
                        if need_next_day:
                            day_specs.append((1440, 300, run_next))
                        if need_prev_day and rows[-1][2] >= 1200:
                            day_specs.append((-1440, 2000, run_prev))
                        for day_offset, max_first_dep, active_flag in day_specs:
                            if not active_flag or rows[0][3] > max_first_dep:
                                continue
                            stop_ids: list[str] = []
                            parent_ids: list[str] = []
                            gtfs_seqs: list[int] = []
                            skeys: list[str] = []
                            lats: list[float] = []
                            lons: list[float] = []
                            arr_mins: list[int] = []
                            dep_mins: list[int] = []
                            for seq, sid, am0, dm0 in rows:
                                am = am0 + day_offset
                                dm = dm0 + day_offset
                                if day_offset > 0 and am > 1800:
                                    break
                                st = stops[sid]
                                # Collapse consecutive identical parent stations (matching gtfs.rs:1377)
                                if parent_ids and parent_ids[-1] == st.parent_id:
                                    if dm > dep_mins[-1]:
                                        dep_mins[-1] = dm
                                    continue
                                stop_ids.append(sid)
                                parent_ids.append(st.parent_id)
                                gtfs_seqs.append(seq)
                                skeys.append(st.station_key)
                                lats.append(st.lat)
                                lons.append(st.lon)
                                arr_mins.append(am)
                                dep_mins.append(dm)
                            if len(stop_ids) < 2:
                                continue
                            suffix = "" if day_offset == 0 else ("+1" if day_offset > 0 else "-1")
                            trips_out.append(
                                GtfsTripSchedule(
                                    internal_id=f"{feed_tag}:{tid}{suffix}",
                                    raw_trip_id=tid,
                                    feed=feed_tag,
                                    train_cat=cat,
                                    line_clean=line_clean,
                                    is_regional=is_reg,
                                    service_day_offset=day_offset,
                                    stop_ids=stop_ids,
                                    parent_ids=parent_ids,
                                    gtfs_seqs=gtfs_seqs,
                                    station_keys=skeys,
                                    lats=lats,
                                    lons=lons,
                                    arr_mins=arr_mins,
                                    dep_mins=dep_mins,
                                    agency_name=aname,
                                    route_type_token=rtok,
                                )
                            )

        except (zipfile.BadZipFile, OSError, EOFError, zlib.error, KeyError, csv.Error) as exc:
            log.warning("Failed reloading GTFS zips (%s); retaining previous cached timetable (%d trips)", exc, len(self.trips))
            return self.trips

        # Guard against concurrent swap while reading: leave _cache_key stale if path fingerprints moved
        try:
            post_fp = tuple(
                (str(p), st.st_size, st.st_mtime_ns, st.st_ino)
                for _, p in zips
                for st in (p.stat(),)
            )
            stable = post_fp == fingerprints
        except OSError:
            stable = False

        self.trips = trips_out
        self.stops = stops
        self.service_date = service_date
        self.effective_gtfs_date = eff_date
        self._cache_key = key if stable else None
        log.info(
            "Loaded GTFS day timetable (%s): %d active trips, %d stops in %.2fs",
            service_date.isoformat(),
            len(trips_out),
            len(stops),
            time.time() - t0,
        )
        return self.trips


# ---------------------------------------------------------------------------
# 4. Reference Stores & Live BrightSky Weather Cache
# ---------------------------------------------------------------------------

_DEFAULT_WEATHER_HUBS: tuple[tuple[str, float, float], ...] = (
    ("berlin", 52.5251, 13.3694),
    ("hamburg", 53.5528, 10.0067),
    ("muenchen", 48.1402, 11.5583),
    ("koeln", 50.9432, 6.9587),
    ("frankfurt", 50.1071, 8.6638),
    ("stuttgart", 48.7840, 9.1816),
    ("duesseldorf", 51.2199, 6.7943),
    ("dortmund", 51.5179, 7.4592),
    ("hannover", 52.3768, 9.7410),
    ("leipzig", 51.3455, 12.3821),
    ("nuernberg", 49.4456, 11.0829),
    ("mannheim", 49.4796, 8.4698),
    ("kassel", 51.3127, 9.4468),
    ("fulda", 50.5547, 9.6836),
    ("erfurt", 50.9722, 11.0378),
    ("karlsruhe", 48.9935, 8.4009),
    ("freiburg", 47.9977, 7.8414),
    ("bremen", 53.0835, 8.8138),
    ("dresden", 51.0406, 13.7320),
    ("rostock", 54.0782, 12.1310),
    ("kiel", 54.3150, 10.1319),
    ("magdeburg", 52.1306, 11.6270),
    ("wuerzburg", 49.8018, 9.9357),
    ("augsburg", 48.3654, 10.8856),
    ("regensburg", 49.0116, 12.0996),
    ("ingolstadt", 48.7445, 11.4373),
    ("ulm", 48.3994, 9.9822),
    ("offenburg", 48.4765, 7.9467),
    ("koblenz", 50.3510, 7.5887),
    ("mainz", 50.0011, 8.2587),
    ("saarbruecken", 49.2411, 6.9910),
    ("muenster", 51.9566, 7.6358),
    ("bielefeld", 52.0292, 8.5327),
    ("braunschweig", 52.2524, 10.5403),
    ("passau", 48.5736, 13.4508),
)


def _load_weather_hubs() -> tuple[tuple[str, float, float], ...]:
    try:
        from fetch_dwd_weather import WEATHER_HUBS

        return tuple((h.node_id, float(h.lat), float(h.lon)) for h in WEATHER_HUBS)
    except Exception:
        return _DEFAULT_WEATHER_HUBS


class LiveWeatherStore:
    """Short-timeout (`<= 3s`) BrightSky DWD live weather fetcher with 15m per-hub cache & fallback."""

    def __init__(
        self,
        ttl_secs: int = WEATHER_CACHE_TTL_SECS,
        timeout_sec: float = DEFAULT_WEATHER_TIMEOUT_SEC,
        brightsky_url: str = BRIGHTSKY_URL,
    ) -> None:
        self.ttl_secs = max(60, int(ttl_secs))
        self.timeout_sec = min(3.0, max(0.2, float(timeout_sec)))
        self.brightsky_url = brightsky_url
        self.hubs = _load_weather_hubs()
        self._hub_coords = {nid: (lat, lon) for nid, lat, lon in self.hubs}
        self._hub_ids = [nid for nid, _, _ in self.hubs]
        self._hub_lats = np.array([lat for _, lat, _ in self.hubs], dtype=np.float64)
        self._hub_lons = np.array([lon for _, _, lon in self.hubs], dtype=np.float64)
        self._nearest_cache: dict[tuple[float, float], str] = {}
        # node_id -> (fetched_epoch, {hour_utc_epoch: (temp_c, gust_kmh, speed_kmh, precip_mm, snow_flag)})
        self._cache: dict[str, tuple[float, dict[int, tuple[float | None, float | None, float | None, float | None, float]]]] = {}
        self._lock = threading.Lock()
        self.last_fetch_stats: dict[str, Any] = {"enabled": False, "fetched": 0, "cached": 0, "failed": 0}

    def nearest_hub(self, lat: float, lon: float) -> str:
        if not self._hub_ids or (abs(lat) < 1.0 and abs(lon) < 1.0):
            return "frankfurt"
        key = (round(float(lat), 2), round(float(lon), 2))
        cached = self._nearest_cache.get(key)
        if cached is not None:
            return cached
        cos_lat = math.cos(math.radians(key[0]))
        dlat = self._hub_lats - key[0]
        dlon = (self._hub_lons - key[1]) * cos_lat
        idx = int(np.argmin(dlat * dlat + dlon * dlon))
        nid = self._hub_ids[idx]
        self._nearest_cache[key] = nid
        return nid

    @staticmethod
    def _parse_brightsky_payload(
        payload: dict[str, Any],
    ) -> dict[int, tuple[float | None, float | None, float | None, float | None, float]]:
        out: dict[int, tuple[float | None, float | None, float | None, float | None, float]] = {}
        for rec in payload.get("weather") or []:
            ts_raw = rec.get("timestamp")
            if not ts_raw:
                continue
            try:
                ts_norm = str(ts_raw).replace("Z", "+00:00")
                dt = datetime.fromisoformat(ts_norm).astimezone(timezone.utc)
            except ValueError:
                continue
            hour_ep = int(dt.timestamp() // 3600) * 3600
            temp = rec.get("temperature")
            gust = rec.get("wind_gust_speed")
            wspd = rec.get("wind_speed")
            prec = rec.get("precipitation")
            cond = str(rec.get("condition") or "").lower()
            t_f = float(temp) if temp is not None and math.isfinite(float(temp)) else None
            g_f = float(gust) if gust is not None and math.isfinite(float(gust)) else None
            s_f = float(wspd) if wspd is not None and math.isfinite(float(wspd)) else None
            p_f = float(prec) if prec is not None and math.isfinite(float(prec)) else None
            snow = 1.0 if (cond in ("snow", "sleet", "hail") or (t_f is not None and t_f <= 1.5 and (p_f or 0.0) > 0.0)) else 0.0
            out[hour_ep] = (t_f, g_f, s_f, p_f, snow)
        return out

    def _fetch_one_hub(self, node_id: str, date_str: str, next_date_str: str) -> tuple[str, dict[int, Any] | None]:
        from urllib.parse import urlparse

        lat, lon = self._hub_coords[node_id]
        url = (
            f"{self.brightsky_url}?lat={lat:.4f}&lon={lon:.4f}"
            f"&date={date_str}T00:00:00Z&last_date={next_date_str}T23:00:00Z&tz=UTC&units=dwd"
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "resilient-transit-router/2.0 (live-weather-sidecar)"},
        )
        host = (urlparse(url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=self.timeout_sec) as resp:
                if int(getattr(resp, "status", 200)) >= 400:
                    return node_id, None
                raw = resp.read()
            payload = json.loads(raw.decode("utf-8"))
            return node_id, self._parse_brightsky_payload(payload)
        except Exception:
            return node_id, None

    def refresh_hubs(
        self,
        hub_ids: Sequence[str],
        dt_utc: datetime,
        enabled: bool = True,
        max_workers: int = 10,
    ) -> dict[str, Any]:
        if not enabled:
            self.last_fetch_stats = {"enabled": False, "fetched": 0, "cached": 0, "failed": 0}
            return self.last_fetch_stats
        now_ep = time.time()
        uniq = sorted({h for h in hub_ids if h in self._hub_coords})
        to_fetch: list[str] = []
        n_cached = 0
        with self._lock:
            for nid in uniq:
                entry = self._cache.get(nid)
                if entry is not None and (now_ep - entry[0]) < self.ttl_secs:
                    n_cached += 1
                else:
                    to_fetch.append(nid)

        n_fetched = 0
        n_failed = 0
        if to_fetch:
            d0 = dt_utc.date().isoformat()
            d1 = (dt_utc.date() + timedelta(days=1)).isoformat()
            # Probe first hub briefly when cache is cold so total offline fallback fails fast (<3s)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(to_fetch))) as pool:
                futs = {pool.submit(self._fetch_one_hub, nid, d0, d1): nid for nid in to_fetch}
                try:
                    for fut in concurrent.futures.as_completed(futs, timeout=max(3.5, self.timeout_sec + 1.5)):
                        try:
                            nid, parsed = fut.result()
                            if parsed is not None:
                                with self._lock:
                                    self._cache[nid] = (time.time(), parsed)
                                n_fetched += 1
                            else:
                                n_failed += 1
                        except Exception:
                            n_failed += 1
                except concurrent.futures.TimeoutError:
                    n_failed += max(0, len(to_fetch) - n_fetched - n_failed)

        self.last_fetch_stats = {
            "enabled": True,
            "fetched": n_fetched,
            "cached": n_cached,
            "failed": n_failed,
        }
        return self.last_fetch_stats

    def lookup(
        self,
        hub_id: str,
        hour_epoch_utc: int,
    ) -> tuple[float | None, float | None, float | None, float | None, float] | None:
        with self._lock:
            entry = self._cache.get(hub_id)
        if entry is None:
            return None
        hourly = entry[1]
        rec = hourly.get(hour_epoch_utc)
        if rec is None:
            rec = hourly.get(hour_epoch_utc - 3600) or hourly.get(hour_epoch_utc + 3600)
        return rec


_TRACK_NUM_RE = re.compile(r"^\s*([0-9]+)")


def _extract_track_num_py(raw: str | None) -> int | None:
    if not raw:
        return None
    m = _TRACK_NUM_RE.match(str(raw).strip())
    return int(m.group(1)) if m else None


class RollingAnomalyRingBuffer:
    """168h SQLite WAL rolling hourly anomaly + online calibration ring buffer (<5 ms/cycle, cold-boot smooth)."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None
        # hour_epoch -> dict[key, [sum_delay_or_anom, n_obs, sum_can, n_tot]]
        self.line_buckets: dict[int, dict[tuple[str, ...], list[float]]] = {}
        self.cat_buckets: dict[int, dict[tuple[str, str], list[float]]] = {}
        self.seen_events: dict[str, int] = {}
        # day_epoch -> (eva_clean, train_num) -> [n_can, n_tot]
        self.eva_tn_buckets: dict[int, dict[tuple[str, str], list[float]]] = {}
        self.seen_eva_tn_events: dict[str, int] = {}
        # Online calibration state:
        # hour_epoch -> regime ("FV" | "RV") -> {"n": int, "sum_err": float, "sum_sq_err": float, "sum_pit": float, "cov90_hits": float, "pit_hist": list[float]}
        self.calib_buckets: dict[int, dict[str, dict[str, Any]]] = {}
        # event_key -> (created_ts, sched_arr_ts, regime, h_lead_min, pred_mean_raw, q90_raw, pmf20_tuple)
        self.pending_calib: dict[str, tuple[int, int, str, float, float, float, tuple[float, ...]]] = {}
        self.seen_calib_events: dict[str, int] = {}
        # v5 RIS revision history:
        # rev_key -> (upd_count, last_ris_ts, last_d_ris, prev_d_ris, prev_ris_ts, last_plat_changed)
        self.ris_rev_history: dict[str, tuple[int, int, float, float | None, int | None, int]] = {}
        self._loaded = False
        self._last_prune_ts: dict[str, int] = {}

    def _prune_due(self, key: str, now_ts: int, interval_secs: int = 900) -> bool:
        last = self._last_prune_ts.get(key)
        if last is None or now_ts - last >= interval_secs or now_ts < last:
            self._last_prune_ts[key] = now_ts
            return True
        return False

    def _ensure_open(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.db_path is None:
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_events (
                    event_key TEXT PRIMARY KEY,
                    hour_epoch INTEGER NOT NULL
                )
                """
            )
            cur_lcols = [r[1] for r in conn.execute("PRAGMA table_info(line_hourly)")]
            if cur_lcols and "train_cat" not in cur_lcols:
                conn.execute("DROP TABLE line_hourly")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS line_hourly (
                    hour_epoch INTEGER NOT NULL,
                    train_cat TEXT NOT NULL,
                    line_clean TEXT NOT NULL,
                    station_key TEXT NOT NULL,
                    sum_d REAL NOT NULL,
                    n_obs INTEGER NOT NULL,
                    sum_can REAL NOT NULL,
                    n_tot INTEGER NOT NULL,
                    PRIMARY KEY (hour_epoch, train_cat, line_clean, station_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cat_hourly (
                    hour_epoch INTEGER NOT NULL,
                    train_cat TEXT NOT NULL,
                    station_key TEXT NOT NULL,
                    sum_d REAL NOT NULL,
                    n_obs INTEGER NOT NULL,
                    sum_can REAL NOT NULL,
                    n_tot INTEGER NOT NULL,
                    PRIMARY KEY (hour_epoch, train_cat, station_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pred_calib_hourly (
                    hour_epoch INTEGER NOT NULL,
                    regime TEXT NOT NULL,
                    n_settled INTEGER NOT NULL,
                    sum_err REAL NOT NULL,
                    sum_sq_err REAL NOT NULL,
                    sum_pit REAL NOT NULL,
                    cov90_hits REAL NOT NULL,
                    pit_hist_json TEXT NOT NULL,
                    sum_pred_var REAL NOT NULL DEFAULT 0.0,
                    n_can_tot INTEGER NOT NULL DEFAULT 0,
                    sum_can_actual REAL NOT NULL DEFAULT 0.0,
                    sum_can_pred REAL NOT NULL DEFAULT 0.0,
                    n_can_obs_tot INTEGER NOT NULL DEFAULT 0,
                    sum_can_obs_actual REAL NOT NULL DEFAULT 0.0,
                    sum_can_obs_pred REAL NOT NULL DEFAULT 0.0,
                    n_can_unobs_tot INTEGER NOT NULL DEFAULT 0,
                    sum_can_unobs_actual REAL NOT NULL DEFAULT 0.0,
                    sum_can_unobs_pred REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (hour_epoch, regime)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_calib_preds (
                    event_key TEXT PRIMARY KEY,
                    created_ts INTEGER NOT NULL,
                    sched_arr_ts INTEGER NOT NULL,
                    regime TEXT NOT NULL,
                    h_lead_min REAL NOT NULL,
                    pred_mean REAL NOT NULL,
                    q90_pred REAL NOT NULL,
                    pmf20_json TEXT NOT NULL,
                    pred_var REAL NOT NULL DEFAULT 0.0,
                    p_cancel_raw REAL NOT NULL DEFAULT -1.0,
                    has_obs_upstream INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Idempotent schema migrations for pre-existing ring_buffer.sqlite files
            pch_cols = {r[1] for r in conn.execute("PRAGMA table_info(pred_calib_hourly)").fetchall()}
            for col_name, col_def in (
                ("sum_pred_var", "REAL NOT NULL DEFAULT 0.0"),
                ("n_can_tot", "INTEGER NOT NULL DEFAULT 0"),
                ("sum_can_actual", "REAL NOT NULL DEFAULT 0.0"),
                ("sum_can_pred", "REAL NOT NULL DEFAULT 0.0"),
                ("n_can_obs_tot", "INTEGER NOT NULL DEFAULT 0"),
                ("sum_can_obs_actual", "REAL NOT NULL DEFAULT 0.0"),
                ("sum_can_obs_pred", "REAL NOT NULL DEFAULT 0.0"),
                ("n_can_unobs_tot", "INTEGER NOT NULL DEFAULT 0"),
                ("sum_can_unobs_actual", "REAL NOT NULL DEFAULT 0.0"),
                ("sum_can_unobs_pred", "REAL NOT NULL DEFAULT 0.0"),
            ):
                if col_name not in pch_cols:
                    conn.execute(f"ALTER TABLE pred_calib_hourly ADD COLUMN {col_name} {col_def}")
            pcp_cols = {r[1] for r in conn.execute("PRAGMA table_info(pending_calib_preds)").fetchall()}
            for col_name, col_def in (
                ("pred_var", "REAL NOT NULL DEFAULT 0.0"),
                ("p_cancel_raw", "REAL NOT NULL DEFAULT -1.0"),
                ("has_obs_upstream", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in pcp_cols:
                    conn.execute(f"ALTER TABLE pending_calib_preds ADD COLUMN {col_name} {col_def}")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_calib_events (
                    event_key TEXT PRIMARY KEY,
                    hour_epoch INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eva_tn_daily (
                    day_epoch INTEGER NOT NULL,
                    eva_clean TEXT NOT NULL,
                    train_num TEXT NOT NULL,
                    n_can INTEGER NOT NULL,
                    n_tot INTEGER NOT NULL,
                    PRIMARY KEY (day_epoch, eva_clean, train_num)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_eva_tn_events (
                    event_key TEXT PRIMARY KEY,
                    day_epoch INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shadow_openboards_ab (
                    cycle_ts INTEGER NOT NULL,
                    event_id TEXT NOT NULL,
                    eva TEXT NOT NULL,
                    cat TEXT NOT NULL,
                    is_fv INTEGER NOT NULL,
                    sched_ts INTEGER NOT NULL,
                    h_lead_min REAL NOT NULL,
                    slice_tag TEXT NOT NULL,
                    arm_a_pmf_json TEXT NOT NULL,
                    arm_a_p_cancel REAL NOT NULL,
                    arm_b_pmf_json TEXT NOT NULL,
                    arm_b_p_cancel REAL NOT NULL,
                    y_delay_min REAL,
                    y_canceled INTEGER,
                    settled_ts INTEGER,
                    PRIMARY KEY (cycle_ts, event_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_shadow_ob_settle
                ON shadow_openboards_ab (settled_ts, sched_ts)
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_seen_events_hr ON seen_events (hour_epoch)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_seen_calib_hr ON seen_calib_events (hour_epoch)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_seen_eva_tn_day ON seen_eva_tn_events (day_epoch)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pending_calib_created ON pending_calib_preds (created_ts)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ris_rev_history (
                    event_key TEXT PRIMARY KEY,
                    upd_count INTEGER NOT NULL,
                    last_ris_ts INTEGER NOT NULL,
                    last_d_ris REAL NOT NULL,
                    prev_d_ris REAL,
                    prev_ris_ts INTEGER,
                    last_plat_changed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ris_rev_last_ts ON ris_rev_history (last_ris_ts)")
            now_open_ts = int(time.time())
            cutoff_hr = int(now_open_ts // 3600) - 168
            cutoff_seen_hr = int(now_open_ts // 3600) - 48
            cutoff_day = int(now_open_ts // 86400) - 91
            cutoff_seen_day = int(now_open_ts // 86400) - 3
            cutoff_pend_ts = now_open_ts - 48 * 3600
            cutoff_shadow_ts = now_open_ts - 48 * 3600
            conn.execute("DELETE FROM seen_events WHERE hour_epoch < ?", (cutoff_seen_hr,))
            conn.execute("DELETE FROM line_hourly WHERE hour_epoch < ?", (cutoff_hr,))
            conn.execute("DELETE FROM cat_hourly WHERE hour_epoch < ?", (cutoff_hr,))
            conn.execute("DELETE FROM pred_calib_hourly WHERE hour_epoch < ?", (cutoff_hr,))
            conn.execute("DELETE FROM pending_calib_preds WHERE created_ts < ?", (cutoff_pend_ts,))
            conn.execute("DELETE FROM seen_calib_events WHERE hour_epoch < ?", (cutoff_seen_hr,))
            conn.execute("DELETE FROM eva_tn_daily WHERE day_epoch < ?", (cutoff_day,))
            conn.execute("DELETE FROM seen_eva_tn_events WHERE day_epoch < ?", (cutoff_seen_day,))
            conn.execute("DELETE FROM shadow_openboards_ab WHERE cycle_ts < ?", (cutoff_shadow_ts,))
            conn.execute("DELETE FROM ris_rev_history WHERE last_ris_ts < ?", (cutoff_pend_ts,))
            conn.commit()
            for ek, hr in conn.execute("SELECT event_key, hour_epoch FROM seen_events"):
                self.seen_events[str(ek)] = int(hr)
            for hr, tc, lc, sk, sd, no, sc, nt in conn.execute(
                "SELECT hour_epoch, train_cat, line_clean, station_key, sum_d, n_obs, sum_can, n_tot FROM line_hourly"
            ):
                self.line_buckets.setdefault(int(hr), {})[(str(tc), str(lc), str(sk))] = [
                    float(sd), float(no), float(sc), float(nt)
                ]
            for hr, tc, sk, sd, no, sc, nt in conn.execute(
                "SELECT hour_epoch, train_cat, station_key, sum_d, n_obs, sum_can, n_tot FROM cat_hourly"
            ):
                self.cat_buckets.setdefault(int(hr), {})[(str(tc), str(sk))] = [
                    float(sd), float(no), float(sc), float(nt)
                ]
            for (
                hr, reg, ns, se, sse, sp, ch, ph_json,
                spv, nct, sca, scp, nco, scoa, scop, ncu, scua, scup,
            ) in conn.execute(
                """
                SELECT hour_epoch, regime, n_settled, sum_err, sum_sq_err, sum_pit, cov90_hits, pit_hist_json,
                       sum_pred_var, n_can_tot, sum_can_actual, sum_can_pred,
                       n_can_obs_tot, sum_can_obs_actual, sum_can_obs_pred,
                       n_can_unobs_tot, sum_can_unobs_actual, sum_can_unobs_pred
                FROM pred_calib_hourly
                """
            ):
                try:
                    ph = [float(x) for x in json.loads(ph_json)]
                    if len(ph) != CALIB_N_PIT_BINS:
                        ph = [0.0] * CALIB_N_PIT_BINS
                except Exception:
                    ph = [0.0] * CALIB_N_PIT_BINS
                self.calib_buckets.setdefault(int(hr), {})[str(reg)] = {
                    "n": int(ns),
                    "sum_err": float(se),
                    "sum_sq_err": float(sse),
                    "sum_pit": float(sp),
                    "cov90_hits": float(ch),
                    "pit_hist": ph,
                    "sum_pred_var": float(spv or 0.0),
                    "n_can_tot": int(nct or 0),
                    "sum_can_actual": float(sca or 0.0),
                    "sum_can_pred": float(scp or 0.0),
                    "n_can_obs_tot": int(nco or 0),
                    "sum_can_obs_actual": float(scoa or 0.0),
                    "sum_can_obs_pred": float(scop or 0.0),
                    "n_can_unobs_tot": int(ncu or 0),
                    "sum_can_unobs_actual": float(scua or 0.0),
                    "sum_can_unobs_pred": float(scup or 0.0),
                }
            for ek, cts, sats, reg, hl, pm, q90, pmf_j, pvar, pcan_r, hobs in conn.execute(
                """
                SELECT event_key, created_ts, sched_arr_ts, regime, h_lead_min, pred_mean, q90_pred,
                       pmf20_json, pred_var, p_cancel_raw, has_obs_upstream
                FROM pending_calib_preds
                """
            ):
                try:
                    pmf_t = tuple(float(x) for x in json.loads(pmf_j))
                    if len(pmf_t) == RTRP_NUM_BINS:
                        pvar_f = float(pvar or 0.0)
                        if pvar_f <= 0.0:
                            m_c = sum(p_b * c_b for p_b, c_b in zip(pmf_t, RTRP_BIN_CENTERS))
                            pvar_f = max(
                                0.0,
                                sum(p_b * c_b * c_b for p_b, c_b in zip(pmf_t, RTRP_BIN_CENTERS)) - m_c * m_c,
                            )
                        # Pre-migration rows had p_cancel_raw = 0.0 (or NULL); treat <= 1e-7 as missing sentinel -1.0
                        pcan_f = float(pcan_r) if (pcan_r is not None and float(pcan_r) > 1e-7) else -1.0
                        self.pending_calib[str(ek)] = (
                            int(cts), int(sats), str(reg), float(hl), float(pm), float(q90), pmf_t,
                            pvar_f, pcan_f, int(hobs or 0),
                        )
                except Exception:
                    pass
            for ek, hr in conn.execute("SELECT event_key, hour_epoch FROM seen_calib_events"):
                self.seen_calib_events[str(ek)] = int(hr)
            for de, ev_c, tn_s, nc, nt in conn.execute(
                "SELECT day_epoch, eva_clean, train_num, n_can, n_tot FROM eva_tn_daily"
            ):
                self.eva_tn_buckets.setdefault(int(de), {})[(str(ev_c), str(tn_s))] = [float(nc), float(nt)]
            for ek, de in conn.execute("SELECT event_key, day_epoch FROM seen_eva_tn_events"):
                self.seen_eva_tn_events[str(ek)] = int(de)
            for ek, uc, lts, ldr, pdr, pts, lpc in conn.execute(
                "SELECT event_key, upd_count, last_ris_ts, last_d_ris, prev_d_ris, prev_ris_ts, last_plat_changed FROM ris_rev_history"
            ):
                self.ris_rev_history[str(ek)] = (
                    int(uc),
                    int(lts),
                    float(ldr),
                    (None if pdr is None else float(pdr)),
                    (None if pts is None else int(pts)),
                    int(lpc),
                )
            self._conn = conn
        except Exception as exc:
            log.warning("RollingAnomalyRingBuffer fallback to in-memory (%s): %s", self.db_path, exc)
            self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def ingest_observations(
        self,
        observations: Sequence[tuple[str, int, str, str, str, float | None, bool]],
        cur_hour_epoch: int,
    ) -> None:
        """Record settled (arr_act <= t_now - 90s) events and prune >168h history.

        Each item: (event_key, hour_epoch, train_cat, line_clean, station_key, arr_delay_min_or_none, is_canceled).
        """
        self._ensure_open()
        cutoff_hr = cur_hour_epoch - 168
        cutoff_seen = cur_hour_epoch - 48
        prune_now = self._prune_due("seen_events", cur_hour_epoch * 3600)
        if prune_now:
            for hr in [h for h in self.line_buckets if h < cutoff_hr]:
                self.line_buckets.pop(hr, None)
            for hr in [h for h in self.cat_buckets if h < cutoff_hr]:
                self.cat_buckets.pop(hr, None)
            if len(self.seen_events) > 100_000:
                self.seen_events = {k: h for k, h in self.seen_events.items() if h >= cutoff_seen}

        new_seen: list[tuple[str, int]] = []
        dirty_line: set[tuple[int, str, str, str]] = set()
        dirty_cat: set[tuple[int, str, str]] = set()
        for ek, hr, tc, lc, sk, d_val, is_can in observations:
            if not sk or hr < cutoff_hr or ek in self.seen_events:
                continue
            self.seen_events[ek] = hr
            new_seen.append((ek, hr))
            d_add = max(-15.0, min(240.0, float(d_val))) if (not is_can and d_val is not None) else 0.0
            no_add = 1.0 if (not is_can and d_val is not None) else 0.0
            sc_add = 1.0 if is_can else 0.0

            if lc:
                lk = (tc, lc, sk)
                lb = self.line_buckets.setdefault(hr, {})
                rec = lb.get(lk)
                if rec is None:
                    lb[lk] = [d_add, no_add, sc_add, 1.0]
                else:
                    rec[0] += d_add
                    rec[1] += no_add
                    rec[2] += sc_add
                    rec[3] += 1.0
                dirty_line.add((hr, tc, lc, sk))

            if tc:
                ck = (tc, sk)
                cb = self.cat_buckets.setdefault(hr, {})
                rec = cb.get(ck)
                if rec is None:
                    cb[ck] = [d_add, no_add, sc_add, 1.0]
                else:
                    rec[0] += d_add
                    rec[1] += no_add
                    rec[2] += sc_add
                    rec[3] += 1.0
                dirty_cat.add((hr, tc, sk))

        if self._conn is not None and (new_seen or dirty_line or dirty_cat):
            prune_db = self._prune_due("db:seen_events", cur_hour_epoch * 3600)
            try:
                cur = self._conn.cursor()
                if prune_db:
                    cur.execute("DELETE FROM seen_events WHERE hour_epoch < ?", (cutoff_seen,))
                    cur.execute("DELETE FROM line_hourly WHERE hour_epoch < ?", (cutoff_hr,))
                    cur.execute("DELETE FROM cat_hourly WHERE hour_epoch < ?", (cutoff_hr,))
                if new_seen:
                    cur.executemany("INSERT OR IGNORE INTO seen_events (event_key, hour_epoch) VALUES (?, ?)", new_seen)
                if dirty_line:
                    cur.executemany(
                        """
                        INSERT INTO line_hourly (hour_epoch, train_cat, line_clean, station_key, sum_d, n_obs, sum_can, n_tot)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(hour_epoch, train_cat, line_clean, station_key) DO UPDATE SET
                            sum_d=excluded.sum_d, n_obs=excluded.n_obs,
                            sum_can=excluded.sum_can, n_tot=excluded.n_tot
                        """,
                        [(hr, tc, lc, sk, *self.line_buckets[hr][(tc, lc, sk)]) for hr, tc, lc, sk in dirty_line],
                    )
                if dirty_cat:
                    cur.executemany(
                        """
                        INSERT INTO cat_hourly (hour_epoch, train_cat, station_key, sum_d, n_obs, sum_can, n_tot)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(hour_epoch, train_cat, station_key) DO UPDATE SET
                            sum_d=excluded.sum_d, n_obs=excluded.n_obs,
                            sum_can=excluded.sum_can, n_tot=excluded.n_tot
                        """,
                        [(hr, tc, sk, *self.cat_buckets[hr][(tc, sk)]) for hr, tc, sk in dirty_cat],
                    )
                self._conn.commit()
            except Exception as exc:
                log.warning("RollingAnomalyRingBuffer write failed: %s", exc)

    def update_ris_revisions(
        self,
        updates: Sequence[tuple[str, int, float, int]],
        now_ts: int,
    ) -> dict[str, tuple[int, int, float, float | None, int | None, int]]:
        """Persist causal RIS revisions `(rev_key, ris_ts, d_ris, plat_changed)` and return updated records."""
        self._ensure_open()
        cutoff_ts = int(now_ts) - 48 * 3600
        prune_now = self._prune_due("ris_rev_history", int(now_ts))
        if prune_now and len(self.ris_rev_history) > 250_000:
            self.ris_rev_history = {k: v for k, v in self.ris_rev_history.items() if v[1] >= cutoff_ts}
        dirty: list[tuple[str, int, int, float, float | None, int | None, int]] = []
        out: dict[str, tuple[int, int, float, float | None, int | None, int]] = {}
        for rkey, rts, dr, p_chg in updates:
            if not rkey or rts <= 0 or rts > now_ts:
                continue
            p_i = 1 if int(p_chg) else 0
            cur = self.ris_rev_history.get(rkey)
            if cur is None:
                rec = (1, int(rts), float(dr), None, None, p_i)
                self.ris_rev_history[rkey] = rec
                dirty.append((rkey, *rec))
            elif int(rts) > cur[1]:
                rec = (cur[0] + 1, int(rts), float(dr), cur[2], cur[1], p_i)
                self.ris_rev_history[rkey] = rec
                dirty.append((rkey, *rec))
            elif int(rts) == cur[1] and (abs(float(dr) - cur[2]) > 1e-6 or p_i != cur[5]):
                rec = (cur[0], cur[1], float(dr), cur[3], cur[4], p_i)
                self.ris_rev_history[rkey] = rec
                dirty.append((rkey, *rec))
            out[rkey] = self.ris_rev_history[rkey]

        if self._conn is not None and dirty:
            prune_db = self._prune_due("db:ris_rev_history", int(now_ts))
            try:
                cur_db = self._conn.cursor()
                if prune_db:
                    cur_db.execute("DELETE FROM ris_rev_history WHERE last_ris_ts < ?", (cutoff_ts,))
                cur_db.executemany(
                    """
                    INSERT INTO ris_rev_history (
                        event_key, upd_count, last_ris_ts, last_d_ris, prev_d_ris, prev_ris_ts, last_plat_changed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_key) DO UPDATE SET
                        upd_count=excluded.upd_count,
                        last_ris_ts=excluded.last_ris_ts,
                        last_d_ris=excluded.last_d_ris,
                        prev_d_ris=excluded.prev_d_ris,
                        prev_ris_ts=excluded.prev_ris_ts,
                        last_plat_changed=excluded.last_plat_changed
                    """,
                    dirty,
                )
                self._conn.commit()
            except Exception as exc:
                log.debug("RollingAnomalyRingBuffer ris_rev_history write skipped: %s", exc)
        return out

    def get_ris_revision(self, rev_key: str) -> tuple[int, int, float, float | None, int | None, int] | None:
        self._ensure_open()
        return self.ris_rev_history.get(rev_key)

    def flush_ris_revisions(
        self,
        dirty: Sequence[tuple[str, tuple[int, int, float, float | None, int | None, int]]],
        now_ts: int,
    ) -> None:
        """Persist pre-updated in-memory `ris_rev_history` entries to SQLite in one transaction."""
        self._ensure_open()
        cutoff_ts = int(now_ts) - 48 * 3600
        prune_now = self._prune_due("ris_rev_history", int(now_ts))
        if prune_now and len(self.ris_rev_history) > 250_000:
            self.ris_rev_history = {k: v for k, v in self.ris_rev_history.items() if v[1] >= cutoff_ts}
        if self._conn is None or not dirty:
            return
        rows = [(rkey, *rec) for rkey, rec in dirty]
        prune_db = self._prune_due("db:ris_rev_history", int(now_ts))
        try:
            cur_db = self._conn.cursor()
            if prune_db:
                cur_db.execute("DELETE FROM ris_rev_history WHERE last_ris_ts < ?", (cutoff_ts,))
            cur_db.executemany(
                """
                INSERT INTO ris_rev_history (
                    event_key, upd_count, last_ris_ts, last_d_ris, prev_d_ris, prev_ris_ts, last_plat_changed
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_key) DO UPDATE SET
                    upd_count=excluded.upd_count,
                    last_ris_ts=excluded.last_ris_ts,
                    last_d_ris=excluded.last_d_ris,
                    prev_d_ris=excluded.prev_d_ris,
                    prev_ris_ts=excluded.prev_ris_ts,
                    last_plat_changed=excluded.last_plat_changed
                """,
                rows,
            )
            self._conn.commit()
        except Exception as exc:
            log.debug("RollingAnomalyRingBuffer ris_rev_history flush skipped: %s", exc)

    def build_window_lookup(
        self, cur_hour_epoch: int
    ) -> tuple[dict[tuple[str, ...], tuple[float, ...]], dict[tuple[str, str], tuple[float, ...]]]:
        """Aggregate causal completed hours [cur_hr-168 .. cur_hr-1] for fast O(1) per-event EB query."""
        self._ensure_open()
        l_agg: dict[tuple[str, ...], list[float]] = {}
        c_agg: dict[tuple[str, str], list[float]] = {}
        for hr, bmap in self.line_buckets.items():
            diff = cur_hour_epoch - hr
            if diff <= 0 or diff > 168:
                continue
            for lk, v in bmap.items():
                keys_to_upd = (lk, (lk[1], lk[2])) if len(lk) == 3 else (lk,)
                for out_k in keys_to_upd:
                    acc = l_agg.get(out_k)
                    if acc is None:
                        acc = [0.0] * 10
                        l_agg[out_k] = acc
                    acc[8] += v[0]
                    acc[9] += v[1]
                    if diff <= 72:
                        acc[4] += v[0]
                        acc[5] += v[1]
                        acc[6] += v[2]
                        acc[7] += v[3]
                    if diff <= 24:
                        acc[0] += v[0]
                        acc[1] += v[1]
                        acc[2] += v[2]
                        acc[3] += v[3]
        for hr, bmap in self.cat_buckets.items():
            diff = cur_hour_epoch - hr
            if diff <= 0 or diff > 168:
                continue
            for ck, v in bmap.items():
                acc = c_agg.get(ck)
                if acc is None:
                    acc = [0.0] * 10
                    c_agg[ck] = acc
                acc[8] += v[0]
                acc[9] += v[1]
                if diff <= 72:
                    acc[4] += v[0]
                    acc[5] += v[1]
                    acc[6] += v[2]
                    acc[7] += v[3]
                if diff <= 24:
                    acc[0] += v[0]
                    acc[1] += v[1]
                    acc[2] += v[2]
                    acc[3] += v[3]
        return ({k: tuple(v) for k, v in l_agg.items()}, {k: tuple(v) for k, v in c_agg.items()})

    def ingest_eva_tn_observations(
        self,
        observations: Sequence[tuple[str, int, str, str, bool]],
        cur_day_epoch: int,
    ) -> None:
        """Record settled (eva_clean, train_num, is_canceled) daily counts for `eva_tn_eb_cancel_rate`."""
        self._ensure_open()
        cutoff_day = cur_day_epoch - 91
        prune_now = self._prune_due("seen_eva_tn_events", cur_day_epoch * 86400)
        if prune_now:
            for d in [day for day in self.eva_tn_buckets if day < cutoff_day]:
                self.eva_tn_buckets.pop(d, None)
            if len(self.seen_eva_tn_events) > 150_000:
                self.seen_eva_tn_events = {k: d for k, d in self.seen_eva_tn_events.items() if d >= cur_day_epoch - 3}

        new_seen: list[tuple[str, int]] = []
        dirty_cells: set[tuple[int, str, str]] = set()
        for ek, day_ep, eva_c, tnum_s, is_can in observations:
            if not eva_c or not tnum_s or day_ep < cutoff_day or ek in self.seen_eva_tn_events:
                continue
            self.seen_eva_tn_events[ek] = int(day_ep)
            new_seen.append((ek, int(day_ep)))
            dmap = self.eva_tn_buckets.setdefault(int(day_ep), {})
            cell = dmap.get((eva_c, tnum_s))
            c_add = 1.0 if is_can else 0.0
            if cell is None:
                dmap[(eva_c, tnum_s)] = [c_add, 1.0]
            else:
                cell[0] += c_add
                cell[1] += 1.0
            dirty_cells.add((int(day_ep), eva_c, tnum_s))

        if self._conn is not None and (new_seen or dirty_cells):
            prune_db = self._prune_due("db:seen_eva_tn_events", cur_day_epoch * 86400)
            try:
                cur = self._conn.cursor()
                if prune_db:
                    cur.execute("DELETE FROM seen_eva_tn_events WHERE day_epoch < ?", (cur_day_epoch - 3,))
                    cur.execute("DELETE FROM eva_tn_daily WHERE day_epoch < ?", (cutoff_day,))
                if new_seen:
                    cur.executemany(
                        "INSERT OR IGNORE INTO seen_eva_tn_events (event_key, day_epoch) VALUES (?, ?)",
                        new_seen,
                    )
                if dirty_cells:
                    cur.executemany(
                        """
                        INSERT INTO eva_tn_daily (day_epoch, eva_clean, train_num, n_can, n_tot)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(day_epoch, eva_clean, train_num) DO UPDATE SET
                            n_can=excluded.n_can, n_tot=excluded.n_tot
                        """,
                        [
                            (de, ev_c, tn_s, int(self.eva_tn_buckets[de][(ev_c, tn_s)][0]), int(self.eva_tn_buckets[de][(ev_c, tn_s)][1]))
                            for de, ev_c, tn_s in dirty_cells
                        ],
                    )
                self._conn.commit()
            except Exception as exc:
                log.warning("RollingAnomalyRingBuffer eva_tn_daily write failed: %s", exc)

    def build_eva_tn_lookup(self, end_day_1d: int) -> dict[tuple[str, str], tuple[float, float]]:
        """Aggregate causal 90d `(can_1d, tot_1d)` over `[end_day_1d - 89 .. end_day_1d]` (<= t_now - 1d)."""
        self._ensure_open()
        out: dict[tuple[str, str], list[float]] = {}
        min_day = end_day_1d - 89
        for de, dmap in self.eva_tn_buckets.items():
            if de < min_day or de > end_day_1d:
                continue
            for key, vals in dmap.items():
                acc = out.get(key)
                if acc is None:
                    out[key] = [vals[0], vals[1]]
                else:
                    acc[0] += vals[0]
                    acc[1] += vals[1]
        return {k: (v[0], v[1]) for k, v in out.items()}

    def ingest_calib_outcomes(
        self,
        outcomes: Sequence[tuple[str, int, int, int, str, float, float, float, float, float, float]],
        cur_hour_epoch: int,
    ) -> int:
        """Ingest settled causal calibration outcomes into `pred_calib_hourly`.

        Each item:
          `(event_key, settle_hr_epoch, arr_act_ts, t_now_ts, regime, h_lead_min,
            y_actual_min, pred_mean_raw, pit_lo, pit_hi, cov90_hit)`
        Strictly gated at `h_lead_min >= 20.0` and `arr_act_ts <= t_now_ts - 120`.
        """
        self._ensure_open()
        cutoff_hr = cur_hour_epoch - 168
        cutoff_seen = cur_hour_epoch - 48
        prune_now = self._prune_due("seen_calib_events", cur_hour_epoch * 3600)
        if prune_now:
            for hr in [h for h in self.calib_buckets if h < cutoff_hr]:
                self.calib_buckets.pop(hr, None)
            if len(self.seen_calib_events) > 120_000:
                self.seen_calib_events = {k: h for k, h in self.seen_calib_events.items() if h >= cutoff_seen}

        new_seen: list[tuple[str, int]] = []
        dirty_cells: set[tuple[int, str]] = set()
        n_ing = 0
        for item in outcomes:
            if len(item) >= 15:
                ek, hr_ep, arr_act_ts, t_now_ts, reg, h_lead, y_act, p_mean, p_lo, p_hi, c90, p_var, y_can, p_can_r, h_obs = item[:15]
            else:
                ek, hr_ep, arr_act_ts, t_now_ts, reg, h_lead, y_act, p_mean, p_lo, p_hi, c90 = item[:11]
                p_var, y_can, p_can_r, h_obs = 0.0, 0, -1.0, 0
            if float(h_lead) < CALIB_MIN_H_LEAD_MIN:
                continue
            if int(arr_act_ts) > int(t_now_ts) - CALIB_SETTLE_LAG_SECS:
                continue
            if reg not in ("FV", "RV"):
                continue
            if hr_ep < cutoff_hr or ek in self.seen_calib_events:
                continue

            self.seen_calib_events[ek] = int(hr_ep)
            new_seen.append((ek, int(hr_ep)))
            hmap = self.calib_buckets.setdefault(int(hr_ep), {})
            cell = hmap.get(reg)
            if cell is None:
                cell = {
                    "n": 0,
                    "sum_err": 0.0,
                    "sum_sq_err": 0.0,
                    "sum_pit": 0.0,
                    "cov90_hits": 0.0,
                    "pit_hist": [0.0] * CALIB_N_PIT_BINS,
                    "sum_pred_var": 0.0,
                    "n_can_tot": 0,
                    "sum_can_actual": 0.0,
                    "sum_can_pred": 0.0,
                    "n_can_obs_tot": 0,
                    "sum_can_obs_actual": 0.0,
                    "sum_can_obs_pred": 0.0,
                    "n_can_unobs_tot": 0,
                    "sum_can_unobs_actual": 0.0,
                    "sum_can_unobs_pred": 0.0,
                }
                hmap[reg] = cell

            yc_i = int(y_can)
            if float(p_can_r) > 1e-7:
                pc_c = max(1e-6, min(1.0 - 1e-6, float(p_can_r)))
                cell["n_can_tot"] = int(cell.get("n_can_tot", 0)) + 1
                cell["sum_can_actual"] = float(cell.get("sum_can_actual", 0.0)) + (1.0 if yc_i > 0 else 0.0)
                cell["sum_can_pred"] = float(cell.get("sum_can_pred", 0.0)) + pc_c
                if int(h_obs) > 0:
                    cell["n_can_obs_tot"] = int(cell.get("n_can_obs_tot", 0)) + 1
                    cell["sum_can_obs_actual"] = float(cell.get("sum_can_obs_actual", 0.0)) + (1.0 if yc_i > 0 else 0.0)
                    cell["sum_can_obs_pred"] = float(cell.get("sum_can_obs_pred", 0.0)) + pc_c
                else:
                    cell["n_can_unobs_tot"] = int(cell.get("n_can_unobs_tot", 0)) + 1
                    cell["sum_can_unobs_actual"] = float(cell.get("sum_can_unobs_actual", 0.0)) + (1.0 if yc_i > 0 else 0.0)
                    cell["sum_can_unobs_pred"] = float(cell.get("sum_can_unobs_pred", 0.0)) + pc_c

            if yc_i == 0:
                err = max(-60.0, min(120.0, float(y_act) - float(p_mean)))
                u_lo = max(0.0, min(1.0, float(p_lo)))
                u_hi = max(u_lo, min(1.0, float(p_hi)))
                u_mid = 0.5 * (u_lo + u_hi)
                cell["n"] += 1
                cell["sum_err"] += err
                cell["sum_sq_err"] += err * err
                cell["sum_pred_var"] = float(cell.get("sum_pred_var", 0.0)) + max(0.0, min(14400.0, float(p_var)))
                cell["sum_pit"] += u_mid
                cell["cov90_hits"] += 1.0 if float(c90) >= 0.5 else 0.0
                ph = cell["pit_hist"]
                if u_hi - u_lo <= 1e-6:
                    b = min(CALIB_N_PIT_BINS - 1, max(0, int(u_mid * CALIB_N_PIT_BINS)))
                    ph[b] += 1.0
                else:
                    span = u_hi - u_lo
                    b0 = max(0, min(CALIB_N_PIT_BINS - 1, int(u_lo * CALIB_N_PIT_BINS)))
                    b1 = max(0, min(CALIB_N_PIT_BINS - 1, int(u_hi * CALIB_N_PIT_BINS)))
                    for b in range(b0, b1 + 1):
                        bl = b / CALIB_N_PIT_BINS
                        bh = (b + 1) / CALIB_N_PIT_BINS
                        ov = max(0.0, min(u_hi, bh) - max(u_lo, bl))
                        if ov > 0.0:
                            ph[b] += ov / span
            dirty_cells.add((int(hr_ep), reg))
            n_ing += 1

        if self._conn is not None and (new_seen or dirty_cells):
            prune_db = self._prune_due("db:seen_calib_events", cur_hour_epoch * 3600)
            try:
                cur = self._conn.cursor()
                if prune_db:
                    cur.execute("DELETE FROM seen_calib_events WHERE hour_epoch < ?", (cutoff_seen,))
                    cur.execute("DELETE FROM pred_calib_hourly WHERE hour_epoch < ?", (cutoff_hr,))
                if new_seen:
                    cur.executemany(
                        "INSERT OR IGNORE INTO seen_calib_events (event_key, hour_epoch) VALUES (?, ?)",
                        new_seen,
                    )
                if dirty_cells:
                    cur.executemany(
                        """
                        INSERT INTO pred_calib_hourly
                            (hour_epoch, regime, n_settled, sum_err, sum_sq_err, sum_pit, cov90_hits, pit_hist_json,
                             sum_pred_var, n_can_tot, sum_can_actual, sum_can_pred,
                             n_can_obs_tot, sum_can_obs_actual, sum_can_obs_pred,
                             n_can_unobs_tot, sum_can_unobs_actual, sum_can_unobs_pred)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(hour_epoch, regime) DO UPDATE SET
                            n_settled=excluded.n_settled,
                            sum_err=excluded.sum_err,
                            sum_sq_err=excluded.sum_sq_err,
                            sum_pit=excluded.sum_pit,
                            cov90_hits=excluded.cov90_hits,
                            pit_hist_json=excluded.pit_hist_json,
                            sum_pred_var=excluded.sum_pred_var,
                            n_can_tot=excluded.n_can_tot,
                            sum_can_actual=excluded.sum_can_actual,
                            sum_can_pred=excluded.sum_can_pred,
                            n_can_obs_tot=excluded.n_can_obs_tot,
                            sum_can_obs_actual=excluded.sum_can_obs_actual,
                            sum_can_obs_pred=excluded.sum_can_obs_pred,
                            n_can_unobs_tot=excluded.n_can_unobs_tot,
                            sum_can_unobs_actual=excluded.sum_can_unobs_actual,
                            sum_can_unobs_pred=excluded.sum_can_unobs_pred
                        """,
                        [
                            (
                                hr_ep,
                                reg,
                                int(self.calib_buckets[hr_ep][reg]["n"]),
                                float(self.calib_buckets[hr_ep][reg]["sum_err"]),
                                float(self.calib_buckets[hr_ep][reg]["sum_sq_err"]),
                                float(self.calib_buckets[hr_ep][reg]["sum_pit"]),
                                float(self.calib_buckets[hr_ep][reg]["cov90_hits"]),
                                json.dumps(self.calib_buckets[hr_ep][reg]["pit_hist"]),
                                float(self.calib_buckets[hr_ep][reg].get("sum_pred_var", 0.0)),
                                int(self.calib_buckets[hr_ep][reg].get("n_can_tot", 0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_actual", 0.0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_pred", 0.0)),
                                int(self.calib_buckets[hr_ep][reg].get("n_can_obs_tot", 0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_obs_actual", 0.0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_obs_pred", 0.0)),
                                int(self.calib_buckets[hr_ep][reg].get("n_can_unobs_tot", 0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_unobs_actual", 0.0)),
                                float(self.calib_buckets[hr_ep][reg].get("sum_can_unobs_pred", 0.0)),
                            )
                            for hr_ep, reg in dirty_cells
                        ],
                    )
                self._conn.commit()
            except Exception as exc:
                log.warning("RollingAnomalyRingBuffer pred_calib_hourly write failed: %s", exc)
        return n_ing

    def record_pending_calib_preds(
        self,
        records: Sequence[tuple[Any, ...]],
        now_ts: int,
    ) -> int:
        """Persist raw predictions with `h_lead >= 20m` for future causal settlement."""
        self._ensure_open()
        cutoff_ts = int(now_ts) - 48 * 3600
        prune_now = self._prune_due("pending_calib_preds", int(now_ts))
        if prune_now and len(self.pending_calib) > 80_000:
            self.pending_calib = {k: v for k, v in self.pending_calib.items() if v[0] >= cutoff_ts}
        inserted: list[tuple[str, int, int, str, float, float, float, str, float, float, int]] = []
        for rec in records:
            if len(rec) >= 11:
                ek, cts, sats, reg, hl, pmean, q90, pmf20, pvar, pcan_r, hobs = rec[:11]
            else:
                ek, cts, sats, reg, hl, pmean, q90, pmf20 = rec[:8]
                pmf_np = np.asarray(pmf20, dtype=np.float64)
                m_c = float(pmf_np @ RTRP_BIN_CENTERS_NP)
                pvar = max(0.0, float(pmf_np @ (RTRP_BIN_CENTERS_NP ** 2)) - m_c * m_c)
                pcan_r = -1.0
                hobs = 0
            if float(hl) < CALIB_MIN_H_LEAD_MIN or reg not in ("FV", "RV"):
                continue
            if ek in self.pending_calib or ek in self.seen_calib_events:
                continue
            pmf_t = tuple(float(x) for x in pmf20)
            self.pending_calib[ek] = (
                int(cts), int(sats), reg, float(hl), float(pmean), float(q90), pmf_t,
                float(pvar), float(pcan_r), int(hobs),
            )
            inserted.append(
                (
                    ek, int(cts), int(sats), reg, float(hl), float(pmean), float(q90),
                    json.dumps(pmf_t), float(pvar), float(pcan_r), int(hobs),
                )
            )
        if self._conn is not None and inserted:
            prune_db = self._prune_due("db:pending_calib_preds", int(now_ts))
            try:
                cur = self._conn.cursor()
                if prune_db:
                    cur.execute("DELETE FROM pending_calib_preds WHERE created_ts < ?", (cutoff_ts,))
                cur.executemany(
                    """
                    INSERT OR IGNORE INTO pending_calib_preds
                        (event_key, created_ts, sched_arr_ts, regime, h_lead_min, pred_mean, q90_pred,
                         pmf20_json, pred_var, p_cancel_raw, has_obs_upstream)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    inserted,
                )
                self._conn.commit()
            except Exception as exc:
                log.warning("RollingAnomalyRingBuffer pending_calib write failed: %s", exc)
        return len(inserted)

    def settle_calib_observations(
        self,
        settled_items: Sequence[tuple[Any, ...]],
        now_ts: int,
        cur_hour_epoch: int,
        ewma_shift_by_regime: dict[str, float] | None = None,
    ) -> int:
        """Join settled arrivals/cancellations `(event_key, arr_delay_min, arr_act_ts[, y_canceled])` with pending raw predictions."""
        del ewma_shift_by_regime  # PIT histogram must track raw (unwarped) predictions to match apply_online_calib_to_pmf
        self._ensure_open()
        if not settled_items or not self.pending_calib:
            return 0
        outcomes: list[tuple[Any, ...]] = []
        resolved_keys: list[str] = []
        for item in settled_items:
            if len(item) >= 4:
                ek, y_act, arr_act_ts, y_can = item[:4]
            else:
                ek, y_act, arr_act_ts = item[:3]
                y_can = 0
            if int(arr_act_ts) > int(now_ts) - CALIB_SETTLE_LAG_SECS:
                continue
            pend = self.pending_calib.get(ek)
            if pend is None:
                continue
            if len(pend) >= 10:
                _cts, _sats, reg, hl, pmean, _q90, pmf_t, pvar, pcan_r, hobs = pend[:10]
                if float(pvar) <= 0.0:
                    pmf_np = np.asarray(pmf_t, dtype=np.float64)
                    m_c = float(pmf_np @ RTRP_BIN_CENTERS_NP)
                    pvar = max(0.0, float(pmf_np @ (RTRP_BIN_CENTERS_NP ** 2)) - m_c * m_c)
                if float(pcan_r) <= 1e-7:
                    pcan_r = -1.0
            else:
                _cts, _sats, reg, hl, pmean, _q90, pmf_t = pend[:7]
                pmf_np = np.asarray(pmf_t, dtype=np.float64)
                m_c = float(pmf_np @ RTRP_BIN_CENTERS_NP)
                pvar = max(0.0, float(pmf_np @ (RTRP_BIN_CENTERS_NP ** 2)) - m_c * m_c)
                pcan_r, hobs = -1.0, 0
            yc_i = int(y_can)
            if yc_i == 0:
                pmf_arr = np.asarray(pmf_t, dtype=np.float64)[None, :]
                p_lo, p_hi, c90 = compute_pmf20_pit_and_cov90(pmf_arr, np.array([float(y_act)], dtype=np.float64))
                plo0, phi0, c900 = float(p_lo[0]), float(p_hi[0]), float(c90[0])
            else:
                plo0, phi0, c900 = 0.5, 0.5, 1.0
            settle_hr = int(arr_act_ts // 3600)
            outcomes.append(
                (
                    ek, settle_hr, int(arr_act_ts), int(now_ts), reg, float(hl), float(y_act),
                    float(pmean), plo0, phi0, c900, float(pvar), yc_i, float(pcan_r), int(hobs),
                )
            )
            resolved_keys.append(ek)
        for ek in resolved_keys:
            self.pending_calib.pop(ek, None)
        if self._conn is not None and resolved_keys:
            try:
                cur = self._conn.cursor()
                cur.executemany("DELETE FROM pending_calib_preds WHERE event_key = ?", [(k,) for k in resolved_keys])
                self._conn.commit()
            except Exception:
                pass
        return self.ingest_calib_outcomes(outcomes, cur_hour_epoch)

    def record_shadow_openboards(
        self,
        records: Sequence[tuple[int, str, str, str, int, int, float, str, Sequence[float] | str, float, Sequence[float] | str, float]],
        now_ts: int,
    ) -> int:
        """Persist prospective Shadow A/B (Arm A: GTFS-RT only vs Arm B: +OpenBoards) pairs."""
        self._ensure_open()
        if not records or self._conn is None:
            return 0
        cutoff_7d = int(now_ts) - 7 * 86400
        rows_sql: list[tuple[int, str, str, str, int, int, float, str, str, float, str, float]] = []
        for rec in records:
            c_ts, ev_id, eva_s, cat_s, is_fv, s_ts, h_lead, sl_tag, pa, ca, pb, cb = rec
            if int(c_ts) < cutoff_7d or float(h_lead) < CALIB_MIN_H_LEAD_MIN:
                continue
            pa_j = pa if isinstance(pa, str) else json.dumps([round(float(x), 7) for x in pa])
            pb_j = pb if isinstance(pb, str) else json.dumps([round(float(x), 7) for x in pb])
            rows_sql.append(
                (
                    int(c_ts),
                    str(ev_id),
                    str(eva_s or ""),
                    str(cat_s or ""),
                    int(is_fv),
                    int(s_ts),
                    float(h_lead),
                    str(sl_tag),
                    pa_j,
                    float(ca),
                    pb_j,
                    float(cb),
                )
            )
        if not rows_sql:
            return 0
        try:
            cur = self._conn.cursor()
            if self._prune_due("shadow_openboards_ab", int(now_ts), interval_secs=1800):
                cur.execute("DELETE FROM shadow_openboards_ab WHERE cycle_ts < ?", (int(now_ts) - 48 * 3600,))
            before_chg = self._conn.total_changes
            cur.executemany(
                """
                INSERT OR IGNORE INTO shadow_openboards_ab (
                    cycle_ts, event_id, eva, cat, is_fv, sched_ts, h_lead_min, slice_tag,
                    arm_a_pmf_json, arm_a_p_cancel, arm_b_pmf_json, arm_b_p_cancel
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_sql,
            )
            inserted = max(0, self._conn.total_changes - before_chg)
            self._conn.commit()
            return inserted
        except Exception as exc:
            log.warning("RollingAnomalyRingBuffer shadow_openboards_ab write failed: %s", exc)
            return 0

    def settle_shadow_openboards(
        self,
        gtfs_settled: dict[str, tuple[float, int]] | Sequence[tuple[str, float, int]],
        now_ts: int,
        openboards_poller: Any = None,
        final_lock_lag_secs: int = SHADOW_FINAL_LOCK_LAG_SECS,
    ) -> int:
        """Settle eligible pending shadow_openboards_ab rows and revise provisional settlements inside the grace window.

        Avoids premature permanent locking: rows settled provisionally at `T + 2m` remain revisable
        until `sched_ts + max(0, y_delay_min)*60 + final_lock_lag_secs` (default 30m), preferring
        authoritative OpenBoards `REAL`/canceled truth over provisional GTFS-RT whenever available.
        """
        self._ensure_open()
        if self._conn is None:
            return 0
        if isinstance(gtfs_settled, dict):
            gtfs_map = gtfs_settled
        else:
            gtfs_map = {str(ek): (float(yd), int(yc)) for ek, yd, yc in gtfs_settled}
        now_i = int(now_ts)
        lock_lag = max(CALIB_SETTLE_LAG_SECS, int(final_lock_lag_secs))
        settle_cutoff = now_i - CALIB_SETTLE_LAG_SECS
        unsettled_floor = now_i - 24 * 3600
        rev_floor = now_i - max(lock_lag, 12 * 3600)
        cutoff_ret = now_i - 48 * 3600
        try:
            cur = self._conn.cursor()
            if self._prune_due("shadow_openboards_ab", now_i, interval_secs=1800):
                cur.execute("DELETE FROM shadow_openboards_ab WHERE cycle_ts < ?", (cutoff_ret,))
            # Two index-backed queries using idx_shadow_ob_settle (settled_ts, sched_ts) instead of an OR scan:
            # 1) Unsettled rows within the active 12h lookback window
            cand_unsettled = cur.execute(
                """
                SELECT cycle_ts, event_id, eva, cat, sched_ts, y_delay_min, y_canceled, settled_ts
                FROM shadow_openboards_ab
                WHERE settled_ts IS NULL
                  AND sched_ts BETWEEN ? AND ?
                """,
                (unsettled_floor, settle_cutoff),
            ).fetchall()
            # 2) Provisionally-settled rows still inside the revision grace window
            cand_revisable = cur.execute(
                """
                SELECT cycle_ts, event_id, eva, cat, sched_ts, y_delay_min, y_canceled, settled_ts
                FROM shadow_openboards_ab
                WHERE settled_ts >= ?
                  AND sched_ts <= ?
                """,
                (rev_floor, settle_cutoff),
            ).fetchall()
            candidates = [
                row
                for row in cand_unsettled
            ] + [
                row
                for row in cand_revisable
                if (int(row[4]) + int(max(0.0, float(row[5] if row[5] is not None else 0.0)) * 60.0) + lock_lag) > now_i
            ]
            if not candidates:
                self._conn.commit()
                return 0
            updates: list[tuple[float, int, int, int, str]] = []
            for c_ts, ev_id, eva_s, cat_s, s_ts, old_y, old_c, old_settled_ts in candidates:
                ev_str = str(ev_id)
                s_i = int(s_ts)
                # Prefer authoritative OpenBoards REAL/canceled when available, else fall back to GTFS-RT
                ob_res: tuple[float, int] | None = None
                if openboards_poller is not None and eva_s:
                    dt_s = datetime.fromtimestamp(s_i, tz=BERLIN_TZ)
                    sched_min = (dt_s.hour * 60 + dt_s.minute) % 1440
                    tnum_hint = ""
                    parts = ev_str.split("|")
                    if len(parts) >= 2:
                        raw_tok = parts[1].split(":", 1)[-1]
                        if raw_tok.endswith("+1") or raw_tok.endswith("-1"):
                            raw_tok = raw_tok[:-2]
                        tn = _extract_train_num(raw_tok)
                        if tn is not None:
                            tnum_hint = str(tn)
                    try:
                        ob_res = openboards_poller.lookup_realized_delay(
                            str(eva_s), str(cat_s), sched_min, tnum_hint=tnum_hint, now_ts=now_i
                        )
                    except TypeError:
                        ob_res = openboards_poller.lookup_realized_delay(
                            str(eva_s), str(cat_s), sched_min, tnum_hint=tnum_hint
                        )
                new_obs: tuple[float, int] | None = None
                if ob_res is not None:
                    new_obs = (float(ob_res[0]), int(ob_res[1]))
                else:
                    hit = gtfs_map.get(ev_str)
                    if hit is not None:
                        hy, hc = float(hit[0]), int(hit[1])
                        # Guard against settling on a future GTFS-RT delay forecast before arrival + lag
                        if hc == 1 or (s_i + int(max(0.0, hy) * 60.0)) <= now_i - CALIB_SETTLE_LAG_SECS:
                            new_obs = (hy, hc)
                if new_obs is None:
                    continue
                ny, nc = new_obs
                if old_settled_ts is None:
                    updates.append((ny, nc, now_i, int(c_ts), ev_str))
                else:
                    # Only write revision if outcome materially changed (cancel flip or >0.25m delay shift)
                    if int(old_c if old_c is not None else 0) != nc or abs(float(old_y if old_y is not None else 0.0) - ny) > 0.25:
                        updates.append((ny, nc, now_i, int(c_ts), ev_str))
            if updates:
                cur.executemany(
                    """
                    UPDATE shadow_openboards_ab
                    SET y_delay_min = ?, y_canceled = ?, settled_ts = ?
                    WHERE cycle_ts = ? AND event_id = ?
                    """,
                    updates,
                )
            self._conn.commit()
            return len(updates)
        except Exception as exc:
            log.warning("RollingAnomalyRingBuffer shadow_openboards_ab settle failed: %s", exc)
            return 0

    def compute_online_calib_params(
        self,
        cur_hour_epoch: int,
        n0: float = CALIB_SHRINKAGE_N0,
    ) -> dict[str, Any]:
        """Compute causal EWMA shift, regime-shift indicator, and conformal PIT knots per regime.

        Strictly reads completed hours `hr <= cur_hour_epoch - 1` (zero future leakage)
        with Bayesian shrinkage `n_eff / (n_eff + N_0)` (`N_0 = 200`).
        """
        self._ensure_open()
        knots_x = np.linspace(0.0, 1.0, CALIB_N_PIT_BINS + 1, dtype=np.float64)
        out: dict[str, Any] = {}

        for reg in ("FV", "RV"):
            fast_w = 0.0
            fast_err = 0.0
            fast_sq = 0.0
            slow_w = 0.0
            slow_err = 0.0
            slow_sq = 0.0

            rows_for_reg: list[tuple[int, dict[str, Any]]] = []
            for hr, rmap in self.calib_buckets.items():
                diff = cur_hour_epoch - hr
                if diff <= 0 or diff > 168:
                    continue
                cell = rmap.get(reg)
                if cell is None or int(cell["n"]) <= 0:
                    continue
                rows_for_reg.append((diff, cell))
                n_c = float(cell["n"])
                if diff <= 12:
                    wf = math.exp(-math.log(2.0) * (diff - 1) / 3.0)
                    fast_w += wf * n_c
                    fast_err += wf * float(cell["sum_err"])
                    fast_sq += wf * float(cell["sum_sq_err"])
                if diff <= 96:
                    ws = math.exp(-math.log(2.0) * (diff - 1) / 24.0)
                    slow_w += ws * n_c
                    slow_err += ws * float(cell["sum_err"])
                    slow_sq += ws * float(cell["sum_sq_err"])

            mu_fast = (fast_err / fast_w) if fast_w > 0.0 else 0.0
            mu_slow = (slow_err / slow_w) if slow_w > 0.0 else 0.0
            var_fast = max(4.0, (fast_sq / fast_w) - mu_fast * mu_fast) if fast_w > 1.0 else 16.0
            var_slow = max(4.0, (slow_sq / slow_w) - mu_slow * mu_slow) if slow_w > 1.0 else 16.0

            z_shift = (mu_fast - mu_slow) / math.sqrt(var_slow / max(fast_w, 1.0) + var_slow / max(slow_w, 1.0) + 0.5)
            z_zero = mu_fast / math.sqrt(var_fast / max(fast_w, 1.0) + 0.25)
            regime_shift = bool(fast_w >= 60.0 and (abs(z_shift) >= 2.5 or abs(z_zero) >= 4.0))

            tau_h = 3.5 if regime_shift else 20.0
            max_h = 24 if regime_shift else 96
            n_eff = 0.0
            sum_err_w = 0.0
            sum_cov90_w = 0.0
            pit_hist_w = np.zeros(CALIB_N_PIT_BINS, dtype=np.float64)

            for diff, cell in rows_for_reg:
                if diff > max_h:
                    continue
                w_h = math.exp(-math.log(2.0) * (diff - 1) / tau_h)
                n_eff += w_h * float(cell["n"])
                sum_err_w += w_h * float(cell["sum_err"])
                sum_cov90_w += w_h * float(cell["cov90_hits"])
                pit_hist_w += w_h * np.asarray(cell["pit_hist"], dtype=np.float64)

            shrink = n_eff / (n_eff + float(n0)) if n_eff > 0.0 else 0.0
            raw_shift = (sum_err_w / n_eff) if n_eff > 0.0 else 0.0
            ewma_shift_min = max(-4.0, min(6.0, shrink * raw_shift))

            hist_tot = float(np.sum(pit_hist_w))
            if hist_tot > 0.0:
                emp_cdf = np.concatenate([[0.0], np.cumsum(pit_hist_w) / hist_tot])
                emp_cdf[-1] = 1.0
            else:
                emp_cdf = knots_x.copy()
            # Adaptive warp strength: minimal (0.08) under stationary conditions to preserve empirical Cov90
            # inside [0.895, 0.905] and avoid fitting hourly noise, stepping up (0.45 / 0.85) on shifts.
            if regime_shift:
                warp_gain = 0.85
            elif fast_w >= 60.0 and (abs(z_shift) >= 2.0 or abs(z_zero) >= 3.0):
                warp_gain = 0.45
            else:
                warp_gain = 0.08
            warp_eff = warp_gain * shrink
            knots_y = warp_eff * emp_cdf + (1.0 - warp_eff) * knots_x
            knots_y = np.maximum.accumulate(np.clip(knots_y, 0.0, 1.0))
            knots_y[0] = 0.0
            knots_y[-1] = 1.0

            # Causal 24h rolling delay spread/scale ratio & cancel base-rate odds ratio (strictly hr <= cur_hour_epoch - 1)
            sp_n_w = 0.0
            sp_sq_err_w = 0.0
            sp_err_w = 0.0
            sp_pvar_w = 0.0
            can_w = 0.0
            can_act_w = 0.0
            can_pred_w = 0.0
            can_obs_w = 0.0
            can_obs_act_w = 0.0
            can_obs_pred_w = 0.0
            can_unobs_w = 0.0
            can_unobs_act_w = 0.0
            can_unobs_pred_w = 0.0
            for hr, rmap in self.calib_buckets.items():
                diff = cur_hour_epoch - hr
                if diff <= 0 or diff > 24:
                    continue
                cell = rmap.get(reg)
                if cell is None:
                    continue
                w24 = math.exp(-math.log(2.0) * (diff - 1) / 12.0)
                nc_d = float(cell.get("n", 0))
                pvar_c = float(cell.get("sum_pred_var", 0.0))
                # Require valid per-event mean variance >= 0.25 min^2 to ignore legacy/partial transition hours
                if nc_d > 0.0 and pvar_c >= 0.25 * nc_d:
                    sp_n_w += w24 * nc_d
                    sp_sq_err_w += w24 * float(cell["sum_sq_err"])
                    sp_err_w += w24 * float(cell["sum_err"])
                    sp_pvar_w += w24 * pvar_c
                n_ct = float(cell.get("n_can_tot", 0))
                scp_c = float(cell.get("sum_can_pred", 0.0))
                if n_ct > 0.0 and scp_c > 1e-4 * n_ct:
                    can_w += w24 * n_ct
                    can_act_w += w24 * float(cell.get("sum_can_actual", 0.0))
                    can_pred_w += w24 * scp_c
                n_co = float(cell.get("n_can_obs_tot", 0))
                scop_c = float(cell.get("sum_can_obs_pred", 0.0))
                if n_co > 0.0 and scop_c > 1e-4 * n_co:
                    can_obs_w += w24 * n_co
                    can_obs_act_w += w24 * float(cell.get("sum_can_obs_actual", 0.0))
                    can_obs_pred_w += w24 * scop_c
                n_cu = float(cell.get("n_can_unobs_tot", 0))
                scup_c = float(cell.get("sum_can_unobs_pred", 0.0))
                if n_cu > 0.0 and scup_c > 1e-4 * n_cu:
                    can_unobs_w += w24 * n_cu
                    can_unobs_act_w += w24 * float(cell.get("sum_can_unobs_actual", 0.0))
                    can_unobs_pred_w += w24 * scup_c

            if sp_n_w >= 50.0 and sp_pvar_w > 0.0:
                mean_e24 = sp_err_w / sp_n_w
                obs_var24 = max(1.0, (sp_sq_err_w / sp_n_w) - mean_e24 * mean_e24)
                pred_var24 = max(1.0, sp_pvar_w / sp_n_w)
                raw_sp_ratio = max(0.70, min(1.50, math.sqrt(obs_var24 / pred_var24)))
                shrink_sp = sp_n_w / (sp_n_w + float(n0))
                spread_scale = 1.0 + shrink_sp * (raw_sp_ratio - 1.0)
                spread_temp = max(0.85, min(1.35, spread_scale ** 0.75))
            else:
                spread_scale = 1.0
                spread_temp = 1.0

            def _odds_ratio_shift(n_w: float, act_w: float, pred_w: float, n0_c: float) -> tuple[float, float]:
                if n_w < 30.0 or pred_w <= 1e-4 * n_w:
                    return 0.0, 1.0
                p_a = max(1e-5, min(0.5, (act_w + 0.5) / (n_w + 20.0)))
                p_p = max(1e-5, min(0.5, (pred_w + 0.5) / (n_w + 20.0)))
                l_diff = math.log(p_a / (1.0 - p_a)) - math.log(p_p / (1.0 - p_p))
                shr = n_w / (n_w + n0_c)
                d_lgt = max(-2.0, min(2.5, shr * l_diff))
                return d_lgt, math.exp(d_lgt)

            can_shift_all, can_or_all = _odds_ratio_shift(can_w, can_act_w, can_pred_w, max(250.0, float(n0)))
            can_shift_obs, can_or_obs = _odds_ratio_shift(can_obs_w, can_obs_act_w, can_obs_pred_w, max(150.0, 0.75 * float(n0)))
            can_shift_unobs, can_or_unobs = _odds_ratio_shift(can_unobs_w, can_unobs_act_w, can_unobs_pred_w, max(250.0, float(n0)))

            emp_cov90 = (sum_cov90_w / n_eff) if n_eff > 0.0 else 0.90
            out[reg] = {
                "n_eff": round(n_eff, 2),
                "shrink": round(shrink, 4),
                "ewma_shift_min": round(ewma_shift_min, 4),
                "raw_shift_min": round(raw_shift, 4),
                "z_shift": round(z_shift, 3),
                "regime_shift": regime_shift,
                "emp_cov90": round(emp_cov90, 4),
                "knots_y": knots_y,
                "spread_scale": round(spread_scale, 4),
                "spread_temp": round(spread_temp, 4),
                "n_eff_spread_24h": round(sp_n_w, 2),
                "cancel_logit_shift": round(can_shift_all, 4),
                "cancel_odds_ratio": round(can_or_all, 4),
                "cancel_logit_shift_obs": round(can_shift_obs, 4),
                "cancel_odds_ratio_obs": round(can_or_obs, 4),
                "cancel_logit_shift_unobs": round(can_shift_unobs, 4),
                "cancel_odds_ratio_unobs": round(can_or_unobs, 4),
                "n_eff_cancel_24h": round(can_w, 2),
                "n_eff_cancel_obs_24h": round(can_obs_w, 2),
            }
        return out


class DbTimetablesFchgPoller:
    """Credential-gated asynchronous DB Timetables `fchg/{eva}` poller (<= 55 req/min).

    Gracefully returns empty results without making HTTP calls when DB API credentials are absent.
    When credentials (`DB_TIMETABLES_CLIENT_ID`/`DB_TIMETABLES_API_KEY` or `DB_API_CLIENT_ID`/`DB_API_SECRET`)
    are set, polls up to `max_hubs=40` stations within rate limits and extracts IRIS `<m>` causes + live platforms.
    """

    FCHG_URL_TMPL = "https://apis.deutschebahn.com/db-api-marketplace/apis/timetables/v1/fchg/{eva}"
    KEEP_M_TYPES = frozenset({"h", "f", "d", "q"})
    INFRA_CODES = frozenset(
        {"1", "10", "14", "15", "18", "22", "26", "28", "30", "32", "33", "34", "35", "38",
         "40", "41", "42", "43", "45", "47", "50", "54", "55", "57", "58", "64", "78", "80", "88", "90", "92"}
    )
    CONST_CODES = frozenset({"31"})
    POLICE_CODES = frozenset({"2", "3", "7", "8", "9", "25", "67", "99"})
    TECH_CODES = frozenset(
        {"5", "17", "36", "37", "44", "49", "51", "61", "62", "63", "73", "74", "77",
         "82", "83", "84", "85", "91", "93", "95", "96", "97"}
    )
    TURN_CODES = frozenset({"48"})
    WAIT_CODES = frozenset({"21", "24"})
    WX_CODES = frozenset({"11", "12", "13", "68", "69"})
    CANCEL_CODES = frozenset({"35", "37", "49", "50", "78"})

    def __init__(self, max_hubs: int = 45, max_req_per_min: int = 55) -> None:
        self.max_hubs = max_hubs
        self.min_interval_sec = 60.0 / max(1, min(55, max_req_per_min))
        # eva_clean -> dict[m_id, (snap_ts, m_ts_epoch, code, cat, m_t)]
        self.hub_msgs: dict[str, dict[str, tuple[int, int, str, str, str]]] = {}
        # (eva_clean, cat, num, pt_min) -> (pp_str, cp_str, snap_ts)
        self.platform_changes: dict[tuple[str, str, str, int], tuple[str, str, int]] = {}
        # (eva_clean, cat, pt_min) -> dict[num, (pp_str, cp_str, snap_ts)]
        self.platform_changes_by_slot: dict[tuple[str, str, int], dict[str, tuple[str, str, int]]] = {}
        # (eva_clean, cat, num, pt_min) -> list[(m_ts_epoch, code, cat, m_t)]
        self.ride_msgs: dict[tuple[str, str, str, int], list[tuple[int, str, str, str]]] = {}
        # (eva_clean, cat, pt_min) -> dict[num, list[(m_ts_epoch, code, cat, m_t)]]
        self.ride_msgs_by_slot: dict[tuple[str, str, int], dict[str, list[tuple[int, str, str, str]]]] = {}
        # (cat, num) -> dict[m_id, (snap_ts, m_ts_epoch, code, cat, m_t)] for ride_instance-level IRIS
        self.rid_msgs_by_cat_num: dict[tuple[str, str], dict[str, tuple[int, int, str, str, str]]] = {}
        self.rid_msgs_by_id: dict[str, dict[str, tuple[int, int, str, str, str]]] = {}
        self._last_poll_mono: dict[str, float] = {}
        self._cursor: int = 0
        self._lock = threading.Lock()
        self._auth_disabled: bool = False
        self.disabled_reason: str | None = None
        self._warned_auth_disabled: bool = False

    @staticmethod
    def get_credentials() -> tuple[str, str] | None:
        cid = (
            os.environ.get("DB_TIMETABLES_CLIENT_ID")
            or os.environ.get("DB_CLIENT_ID")
            or os.environ.get("DB_API_CLIENT_ID")
            or ""
        ).strip()
        sec = (
            os.environ.get("DB_TIMETABLES_API_KEY")
            or os.environ.get("DB_API_KEY")
            or os.environ.get("DB_API_SECRET")
            or os.environ.get("DB_CLIENT_SECRET")
            or ""
        ).strip()
        return (cid, sec) if (cid and sec) else None

    @staticmethod
    def _norm_cat(raw: str) -> str:
        c = raw.strip().upper()
        if c in ("ICE", "ECE", "TGV", "EST", "RJ", "RJX"):
            return "ICE"
        if c in ("IC", "EC", "EN", "NJ", "FLX", "D", "ICN"):
            return "IC"
        if c in ("RE", "IRE", "MEX", "FEX", "RRX"):
            return "RE"
        if c in ("S", "BSB", "STB"):
            return "S"
        return c

    @staticmethod
    def _norm_mcat(raw: str) -> str:
        s = raw.strip().lower()
        if not s:
            return ""
        if "bauarbeit" in s:
            return "BAUARBEITEN"
        if "großstörung" in s or "grossstoerung" in s or "störung" in s or "stoerung" in s:
            return "STOERUNG"
        if "streik" in s:
            return "STREIK"
        if "information" in s:
            return "INFO"
        if "witterung" in s or "unwetter" in s or "wetter" in s:
            return "WETTER"
        return raw.strip().upper()

    @staticmethod
    def _parse_db_ts(raw: str | None, default_ts: int) -> int:
        if not raw:
            return default_ts
        s = raw.strip()
        if len(s) == 10 and s.isdigit():
            try:
                dt = datetime.strptime("20" + s, "%Y%m%d%H%M").replace(tzinfo=BERLIN_TZ)
                return int(dt.timestamp())
            except Exception:
                return default_ts
        return default_ts

    @staticmethod
    def _parse_db_local_min(raw: str | None) -> int | None:
        if not raw:
            return None
        s = raw.strip()
        if len(s) == 10 and s.isdigit():
            try:
                hh = int(s[6:8])
                mm = int(s[8:10])
                return hh * 60 + mm
            except Exception:
                return None
        return None

    def ingest_fchg_xml(self, eva_raw: str, xml_str: str, now_ts: int) -> int:
        if not xml_str or "<" not in xml_str:
            return 0
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError:
            return 0
        eva_clean = (root.attrib.get("eva") or eva_raw).strip().lstrip("0")
        count = 0
        with self._lock:
            hub_map = self.hub_msgs.setdefault(eva_clean, {})
            for s_el in root.findall("s"):
                tl = s_el.find("tl")
                tcat = self._norm_cat((tl.attrib.get("c") if tl is not None else "") or "")
                tnum = (tl.attrib.get("n") if tl is not None else "") or ""
                s_id_raw = (s_el.attrib.get("id") or "").strip()
                s_rid = s_id_raw.rsplit("-", 1)[0] if "-" in s_id_raw else ""
                s_msgs: list[tuple[int, str, str, str]] = []
                s_msgs_with_id: list[tuple[str, int, str, str, str]] = []
                pt_cands: list[int] = []
                for child in s_el:
                    tag = child.tag
                    if tag == "m":
                        mt = child.attrib.get("t", "")
                        if mt in self.KEEP_M_TYPES:
                            mid = child.attrib.get("id") or f"{eva_clean}:{len(hub_map)}:{mt}"
                            mc = (child.attrib.get("c") or "").strip()
                            mcat = self._norm_mcat(child.attrib.get("cat") or "")
                            mts = self._parse_db_ts(child.attrib.get("ts"), now_ts)
                            hub_map[mid] = (now_ts, mts, mc, mcat, mt)
                            s_msgs.append((mts, mc, mcat, mt))
                            s_msgs_with_id.append((mid, mts, mc, mcat, mt))
                            count += 1
                    elif tag in ("ar", "dp"):
                        pt_m = self._parse_db_local_min(child.attrib.get("pt"))
                        if pt_m is not None:
                            pt_cands.append(pt_m)
                        pp = (child.attrib.get("pp") or "").strip()
                        cp = (child.attrib.get("cp") or "").strip()
                        if pp and cp and tcat and pt_m is not None:
                            tn_s = tnum.strip()
                            if pp != cp:
                                pc_val = (pp, cp, now_ts)
                                if tn_s:
                                    self.platform_changes[(eva_clean, tcat, tn_s, pt_m)] = pc_val
                                self.platform_changes_by_slot.setdefault((eva_clean, tcat, pt_m), {})[tn_s] = pc_val
                            else:
                                if tn_s:
                                    self.platform_changes.pop((eva_clean, tcat, tn_s, pt_m), None)
                                slot_pc = self.platform_changes_by_slot.get((eva_clean, tcat, pt_m))
                                if slot_pc is not None:
                                    slot_pc.pop(tn_s, None)
                                    if not slot_pc:
                                        del self.platform_changes_by_slot[(eva_clean, tcat, pt_m)]
                        for m_el in child:
                            if m_el.tag != "m":
                                continue
                            mt = m_el.attrib.get("t", "")
                            if mt in self.KEEP_M_TYPES:
                                mid = m_el.attrib.get("id") or f"{eva_clean}:{len(hub_map)}:{mt}"
                                mc = (m_el.attrib.get("c") or "").strip()
                                mcat = self._norm_mcat(m_el.attrib.get("cat") or "")
                                mts = self._parse_db_ts(m_el.attrib.get("ts"), now_ts)
                                hub_map[mid] = (now_ts, mts, mc, mcat, mt)
                                s_msgs.append((mts, mc, mcat, mt))
                                s_msgs_with_id.append((mid, mts, mc, mcat, mt))
                                count += 1
                if s_msgs and tcat:
                    tn_s = tnum.strip()
                    for pm in pt_cands:
                        if tn_s:
                            self.ride_msgs[(eva_clean, tcat, tn_s, pm)] = s_msgs
                        self.ride_msgs_by_slot.setdefault((eva_clean, tcat, pm), {})[tn_s] = s_msgs
                    if tn_s:
                        rmap = self.rid_msgs_by_cat_num.setdefault((tcat, tn_s), {})
                        for mid, mts, mc, mcat, mt in s_msgs_with_id:
                            rmap[mid] = (now_ts, mts, mc, mcat, mt)
                    if s_rid:
                        rmap_id = self.rid_msgs_by_id.setdefault(s_rid, {})
                        for mid, mts, mc, mcat, mt in s_msgs_with_id:
                            rmap_id[mid] = (now_ts, mts, mc, mcat, mt)
            # Prune messages older than 24h
            cutoff_24h = now_ts - 86400
            for ek in list(self.hub_msgs.keys()):
                stale = [k for k, v in self.hub_msgs[ek].items() if v[0] < cutoff_24h]
                for k in stale:
                    del self.hub_msgs[ek][k]
            for rk in list(self.rid_msgs_by_cat_num.keys()):
                stale_r = [k for k, v in self.rid_msgs_by_cat_num[rk].items() if v[0] < cutoff_24h]
                for k in stale_r:
                    del self.rid_msgs_by_cat_num[rk][k]
                if not self.rid_msgs_by_cat_num[rk]:
                    del self.rid_msgs_by_cat_num[rk]
            for rid_k in list(self.rid_msgs_by_id.keys()):
                stale_ri = [k for k, v in self.rid_msgs_by_id[rid_k].items() if v[0] < cutoff_24h]
                for k in stale_ri:
                    del self.rid_msgs_by_id[rid_k][k]
                if not self.rid_msgs_by_id[rid_k]:
                    del self.rid_msgs_by_id[rid_k]
            stale_pc = [k for k, v in self.platform_changes.items() if v[2] < now_ts - 21600]
            for k in stale_pc:
                del self.platform_changes[k]
            for sk_pc in list(self.platform_changes_by_slot.keys()):
                sm_pc = self.platform_changes_by_slot[sk_pc]
                for tn_k in [k for k, v in sm_pc.items() if v[2] < now_ts - 21600]:
                    del sm_pc[tn_k]
                if not sm_pc:
                    del self.platform_changes_by_slot[sk_pc]
        return count

    def poll_due_hubs(self, hub_evas: Sequence[str], now_ts: int, max_requests: int = 8) -> bool:
        """Poll a bounded slice of top hubs asynchronously if DB API credentials are present."""
        if self._auth_disabled:
            return False
        creds = self.get_credentials()
        if creds is None or not hub_evas:
            return False
        cid, sec = creds
        evas = list(hub_evas)[: self.max_hubs]
        if not evas:
            return False
        to_fetch: list[str] = []
        now_m = time.monotonic()
        for offset in range(len(evas)):
            ev = evas[(self._cursor + offset) % len(evas)]
            if now_m - self._last_poll_mono.get(ev, 0.0) >= 60.0:
                to_fetch.append(ev)
            if len(to_fetch) >= max_requests:
                break
        self._cursor = (self._cursor + max(1, len(to_fetch))) % len(evas)
        if not to_fetch:
            return True

        def _trip_auth_breaker(status_code: int, body_snippet: str) -> None:
            with self._lock:
                self._auth_disabled = True
                reason = f"HTTP {status_code}"
                if "cannot find valid subscription" in body_snippet.lower():
                    reason = f"HTTP {status_code} (Cannot find valid subscription)"
                self.disabled_reason = reason
                should_warn = not self._warned_auth_disabled
                self._warned_auth_disabled = True
            if should_warn:
                log.warning(
                    "Disabling DB Timetables fchg polling for this process after %s — "
                    "subscribe to Timetables v1 in DB API Marketplace or pass --no-db-fchg.",
                    self.disabled_reason,
                )

        def _fetch_one(eva_raw: str) -> None:
            if self._auth_disabled:
                return
            eva8 = eva_raw.strip().lstrip("0").zfill(8)
            url = self.FCHG_URL_TMPL.format(eva=eva8)
            req = urllib.request.Request(
                url,
                headers={
                    "DB-Client-Id": cid,
                    "DB-Api-Key": sec,
                    "Accept": "application/xml",
                    "User-Agent": "resilient-transit-router/3.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    if 200 <= resp.status < 300:
                        xml_str = resp.read().decode("utf-8", errors="replace")
                        self.ingest_fchg_xml(eva8, xml_str, now_ts)
                        self._last_poll_mono[eva_raw] = time.monotonic()
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    try:
                        body = exc.read(512).decode("utf-8", errors="replace")
                    except Exception:
                        body = ""
                    _trip_auth_breaker(int(exc.code), body)
                    return
                log.debug("DB Timetables fchg poll HTTP %s for %s", exc.code, eva8)
            except Exception as exc:
                log.debug("DB Timetables fchg poll skipped for %s: %s", eva8, exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_fetch))) as ex:
            list(ex.map(_fetch_one, to_fetch))
        return not self._auth_disabled

    def summarize_hub(self, eva_clean: str, now_ts: int) -> tuple[int, int, int, int, int, int, int, int, int, int, int]:
        """Return (c60, c120, infra, const_24h, police, tech, turn, wait, wx, stoerung, info) matching v3."""
        with self._lock:
            msgs = list(self.hub_msgs.get(eva_clean, {}).values())
        if not msgs:
            return (0,) * 11
        c60 = c120 = infra = const24 = police = tech = turn = wait = wx = stoer = info = 0
        for snap_ts, m_ts, mc, mcat, mt in msgs:
            if m_ts > now_ts:
                continue
            age = now_ts - snap_ts
            in24 = 0 <= age <= 86400
            in120 = 0 <= age <= 7200
            in60 = 0 <= age <= 3600
            if in60:
                c60 += 1
            if in120:
                c120 += 1
                if mcat == "TECHNISCHES_PROBLEM_STRECKE" or mc in self.INFRA_CODES:
                    infra += 1
                if mcat in ("POLIZEIEINSATZ", "MEDIZINISCHER_NOTFALL", "DEMONSTRATION", "UNFALL") or mc in self.POLICE_CODES:
                    police += 1
                if mcat in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE") or mc in self.TECH_CODES:
                    tech += 1
                if mc in self.TURN_CODES:
                    turn += 1
                if mc in self.WAIT_CODES:
                    wait += 1
                if mcat == "WETTER" or mc in self.WX_CODES:
                    wx += 1
                if mcat == "STOERUNG":
                    stoer += 1
                if mcat == "INFO":
                    info += 1
            if in24 and (mcat == "BAUARBEITEN" or mc in self.CONST_CODES):
                const24 += 1
        return (c60, c120, infra, const24, police, tech, turn, wait, wx, stoer, info)

    def _summarize_ride_msgs(
        self, msgs: Sequence[tuple[int, str, str, str]], now_ts: int
    ) -> tuple[Any, ...] | None:
        if not msgs:
            return None
        n_c = 0
        latest_mts = 0
        has_d = has_q = has_h = has_can = 0
        infra = const = police = tech = turn = wait = wx = stoer = streik = info = 0
        d_inf = d_con = d_pol = d_tec = d_tur = d_wai = d_wx = d_sto = 0.0
        for mts, mc, mcat, mt in msgs:
            if mts > now_ts:
                continue
            n_c += 1
            latest_mts = max(latest_mts, mts)
            age_m = max(0.0, (now_ts - mts) / 60.0)
            dec = math.exp(-age_m / 90.0)
            if mt == "d":
                has_d = 1
            elif mt == "q":
                has_q = 1
            elif mt == "h":
                has_h = 1
            if mc in self.CANCEL_CODES:
                has_can = 1
            if mcat == "TECHNISCHES_PROBLEM_STRECKE" or mc in self.INFRA_CODES:
                infra = 1
                d_inf = max(d_inf, dec)
            if mcat == "BAUARBEITEN" or mc in self.CONST_CODES:
                const = 1
                d_con = max(d_con, dec)
            if mcat in ("POLIZEIEINSATZ", "MEDIZINISCHER_NOTFALL", "DEMONSTRATION", "UNFALL") or mc in self.POLICE_CODES:
                police = 1
                d_pol = max(d_pol, dec)
            if mcat in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE") or mc in self.TECH_CODES:
                tech = 1
                d_tec = max(d_tec, dec)
            if mc in self.TURN_CODES:
                turn = 1
                d_tur = max(d_tur, dec)
            if mc in self.WAIT_CODES:
                wait = 1
                d_wai = max(d_wai, dec)
            if mcat == "WETTER" or mc in self.WX_CODES:
                wx = 1
                d_wx = max(d_wx, dec)
            if mcat == "STOERUNG":
                stoer = 1
                d_sto = max(d_sto, dec)
            if mcat == "STREIK":
                streik = 1
            if mcat == "INFO":
                info = 1
        if n_c == 0:
            return None
        age_latest = max(0.0, (now_ts - latest_mts) / 60.0) if latest_mts > 0 else math.nan
        return (
            n_c, has_d, has_q, has_h, has_can, age_latest,
            infra, const, police, tech, turn, wait, wx, stoer, streik, info,
            d_inf, d_con, d_pol, d_tec, d_tur, d_wai, d_wx, d_sto,
        )

    def summarize_ride(self, eva_clean: str, cat: str, tnum: str, sched_min: int, now_ts: int) -> tuple[Any, ...] | None:
        with self._lock:
            msgs = self.ride_msgs.get((eva_clean, cat.upper(), tnum, sched_min % 1440))
        return self._summarize_ride_msgs(msgs, now_ts) if msgs else None

    def summarize_ride_for_stop(
        self,
        eva_clean: str,
        cat: str,
        sched_arr_min: int,
        sched_dep_min: int,
        now_ts: int,
        tnum_hint: str = "",
    ) -> tuple[Any, ...] | None:
        """Join IRIS ride messages by `(eva, cat, sched_min)` with optional train-number disambiguation."""
        cat_u = self._norm_cat(cat)
        cands_min = (sched_arr_min % 1440,) if (sched_arr_min % 1440 == sched_dep_min % 1440) else (sched_arr_min % 1440, sched_dep_min % 1440)
        chosen: list[tuple[int, str, str, str]] | None = None
        with self._lock:
            for sm in cands_min:
                slot = self.ride_msgs_by_slot.get((eva_clean, cat_u, sm))
                if not slot:
                    continue
                if tnum_hint and tnum_hint in slot:
                    chosen = slot[tnum_hint]
                    break
                if len(slot) == 1:
                    chosen = next(iter(slot.values()))
                    break
        return self._summarize_ride_msgs(chosen, now_ts) if chosen else None

    def lookup_platform_change_for_stop(
        self,
        eva_clean: str,
        cat: str,
        sched_arr_min: int,
        sched_dep_min: int,
        tnum_hint: str = "",
    ) -> tuple[str, str, int] | None:
        """Join IRIS platform changes by `(eva, cat, sched_min)` with optional train-number disambiguation."""
        cat_u = self._norm_cat(cat)
        cands_min = (sched_arr_min % 1440,) if (sched_arr_min % 1440 == sched_dep_min % 1440) else (sched_arr_min % 1440, sched_dep_min % 1440)
        with self._lock:
            for sm in cands_min:
                slot = self.platform_changes_by_slot.get((eva_clean, cat_u, sm))
                if not slot:
                    continue
                if tnum_hint and tnum_hint in slot:
                    return slot[tnum_hint]
                if len(slot) == 1:
                    return next(iter(slot.values()))
        return None

    def summarize_ride_instance(
        self,
        cat: str,
        tnum: str,
        now_ts: int,
        rid_hint: str = "",
    ) -> tuple[int, int, int, int, float] | None:
        """Aggregate ride_instance-level IRIS causes (`iris_rid_*`) across all stops of a ride."""
        cat_u = self._norm_cat(cat)
        with self._lock:
            msg_map = self.rid_msgs_by_id.get(rid_hint) if rid_hint else None
            if not msg_map and tnum:
                msg_map = self.rid_msgs_by_cat_num.get((cat_u, tnum))
            msgs = list(msg_map.values()) if msg_map else []
        if not msgs:
            return None
        n_c = 0
        has_can = has_tech = has_inf = 0
        latest_mts = 0
        for snap_ts, mts, mc, mcat, _mt in msgs:
            if snap_ts > now_ts or mts > now_ts:
                continue
            n_c += 1
            latest_mts = max(latest_mts, mts)
            if mc in self.CANCEL_CODES:
                has_can = 1
            if mcat in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE") or mc in self.TECH_CODES:
                has_tech = 1
            if mcat == "TECHNISCHES_PROBLEM_STRECKE" or mc in self.INFRA_CODES:
                has_inf = 1
        if n_c == 0:
            return None
        age_min = max(0.0, (now_ts - latest_mts) / 60.0) if latest_mts > 0 else math.nan
        return (n_c, has_can, has_tech, has_inf, age_min)

    def get_ride_msg_codes_for_stop(
        self,
        eva_clean: str,
        cat: str,
        sched_arr_min: int,
        sched_dep_min: int,
        now_ts: int,
        tnum_hint: str = "",
    ) -> tuple[bool, list[int]]:
        """Return `(found_stop_slot, causal_positive_int_codes)` for a stop in `ride_msgs_by_slot`."""
        cat_u = self._norm_cat(cat)
        cands_min = (
            (sched_arr_min % 1440,)
            if (sched_arr_min % 1440 == sched_dep_min % 1440)
            else (sched_arr_min % 1440, sched_dep_min % 1440)
        )
        chosen: list[tuple[int, str, str, str]] | None = None
        with self._lock:
            for sm in cands_min:
                slot = self.ride_msgs_by_slot.get((eva_clean, cat_u, sm))
                if not slot:
                    continue
                if tnum_hint and tnum_hint in slot:
                    chosen = slot[tnum_hint]
                    break
                if len(slot) == 1:
                    chosen = next(iter(slot.values()))
                    break
        if chosen is None:
            return (False, [])
        codes: list[int] = []
        for mts, mc, _mcat, _mt in chosen:
            if mts > now_ts:
                continue
            mc_s = str(mc).strip()
            if mc_s.isdigit():
                ci = int(mc_s)
                if ci > 0:
                    codes.append(ci)
        return (True, codes)

    def get_ride_instance_msg_codes(
        self,
        cat: str,
        tnum: str,
        now_ts: int,
        rid_hint: str = "",
    ) -> list[int]:
        """Fallback positive integer IRIS codes across ride_instance maps when stop slots absent."""
        cat_u = self._norm_cat(cat)
        with self._lock:
            msg_map = self.rid_msgs_by_id.get(rid_hint) if rid_hint else None
            if not msg_map and tnum:
                msg_map = self.rid_msgs_by_cat_num.get((cat_u, tnum))
            msgs = list(msg_map.values()) if msg_map else []
        codes: list[int] = []
        for snap_ts, mts, mc, _mcat, _mt in msgs:
            if snap_ts > now_ts or mts > now_ts:
                continue
            mc_s = str(mc).strip()
            if mc_s.isdigit():
                ci = int(mc_s)
                if ci > 0:
                    codes.append(ci)
        return codes


class ReferenceStores:
    """Lazy-loaded static reference tables (EB v2/v1 priors, corridor topology, v3 calendar/cross-border)."""

    def __init__(
        self,
        eb_path: Path | None = None,
        topo_path: Path | None = None,
        manifest_path: Path | None = None,
        owner_line_path: Path | None = None,
    ) -> None:
        self._eb_explicit = eb_path is not None
        if eb_path is not None:
            self.eb_path = eb_path
        else:
            eb_v2 = BENCH_DIR / "poc_eb_causal_v2.json"
            self.eb_path = eb_v2 if eb_v2.exists() else (BENCH_DIR / "poc_eb_causal.json")
        self.topo_path = topo_path or (PROC_DIR / "corridor_topology.parquet")
        self._manifest_explicit = manifest_path is not None
        if manifest_path is not None:
            self.manifest_path = manifest_path
        else:
            mf_v2 = FEAT_V2_DIR / "feature_manifest_v2.json"
            self.manifest_path = mf_v2 if mf_v2.exists() else (FEAT_DIR / "feature_manifest.json")
        self.owner_line_path = owner_line_path or (BENCH_DIR / "causal_owner_line.parquet")

        self.eb_model: dict[str, Any] | None = None
        self.eb_centers_15: np.ndarray | None = None
        self.eb_centers_15_sq: np.ndarray | None = None
        self.cat_avg_recovery: dict[str, float] = {}
        self.line_avg_recovery: dict[str, float] = {}
        self._eb_cache: dict[tuple, tuple[np.ndarray, float, tuple[float, ...]]] = {}

        self.seg_topo: dict[tuple[str, str], tuple[float, ...]] = {}
        self.hub_topo: dict[str, tuple[float, ...]] = {}
        self.owner_to_idx: dict[str, int] = {"__UNK__": 0}
        self.type_line_to_owner_idx: dict[tuple[str, str], int] = {}
        self.line_to_owner_idx: dict[str, int] = {}
        self._owner_cache: dict[tuple[str, str, str, str], int] = {}

        # v3 reference tables
        self.cal_nat_holidays: set[str] = set()
        self.cal_bridge_days: set[str] = set()
        self.cal_state_holidays: dict[str, set[str]] = {}
        self.cal_ferien_ranges: dict[str, list[tuple[str, str]]] = {}
        self.cal_state_pop: dict[str, float] = {}
        self.foreign_station_country: dict[str, int] = {}
        self.kopfbahnhof_keys: set[str] = set()
        self.basel_pofalla_keys: set[str] = set()
        self.station_state_map: dict[str, str] = {}
        self.station_eva_map: dict[str, str] = {}
        self.top_hub_evas: list[str] = []

        self._loaded = False
        self._loaded_prefer_v2: bool | None = None
        self._loaded_prefer_v5: bool | None = None
        self._loaded_prefer_v6: bool | None = None
        self._loaded_prefer_v7: bool | None = None

    def load(
        self,
        prefer_v2: bool = True,
        prefer_v5: bool = False,
        prefer_v6: bool = False,
        prefer_v7: bool = False,
    ) -> None:
        if (
            self._loaded
            and (
                (
                    self._loaded_prefer_v2 == prefer_v2
                    and self._loaded_prefer_v5 == prefer_v5
                    and self._loaded_prefer_v6 == prefer_v6
                    and self._loaded_prefer_v7 == prefer_v7
                )
                or self._eb_explicit
            )
        ):
            return
        already_loaded_static = self._loaded
        self._loaded = True
        self._loaded_prefer_v2 = prefer_v2
        self._loaded_prefer_v5 = prefer_v5
        self._loaded_prefer_v6 = prefer_v6
        self._loaded_prefer_v7 = prefer_v7

        if not self._eb_explicit:
            eb_v7 = SNAP_V7_DIR / "poc_eb_causal_v7.json"
            eb_v6 = SNAP_V6_DIR / "poc_eb_causal_v6.json"
            eb_v5 = BENCH_DIR / "poc_eb_causal_v5.json"
            eb_v2 = BENCH_DIR / "poc_eb_causal_v2.json"
            eb_v1 = BENCH_DIR / "poc_eb_causal.json"
            if prefer_v7 and eb_v7.exists():
                target_eb = eb_v7
            elif (prefer_v6 or prefer_v7) and eb_v6.exists():
                target_eb = eb_v6
            elif (prefer_v5 or prefer_v6 or prefer_v7) and eb_v5.exists():
                target_eb = eb_v5
            elif prefer_v2 and eb_v2.exists():
                target_eb = eb_v2
            else:
                target_eb = eb_v1 if eb_v1.exists() else eb_v2
            if already_loaded_static and target_eb != self.eb_path:
                self.eb_model = None
                self._eb_cache.clear()
            self.eb_path = target_eb
        if not self._manifest_explicit:
            mf_v7 = FEAT_V7_DIR / "feature_manifest_v5.json"
            mf_v6 = FEAT_V6_DIR / "feature_manifest_v5.json"
            mf_v5 = FEAT_V5_DIR / "feature_manifest_v5.json"
            mf_v4 = FEAT_V4_DIR / "feature_manifest_v4.json"
            mf_v3 = FEAT_V3_DIR / "feature_manifest_v3.json"
            mf_v2 = FEAT_V2_DIR / "feature_manifest_v2.json"
            mf_v1 = FEAT_DIR / "feature_manifest.json"
            if prefer_v7 and mf_v7.exists():
                self.manifest_path = mf_v7
            elif (prefer_v6 or prefer_v7) and mf_v6.exists():
                self.manifest_path = mf_v6
            elif (prefer_v5 or prefer_v6 or prefer_v7) and mf_v5.exists():
                self.manifest_path = mf_v5
            elif prefer_v2 and mf_v4.exists():
                self.manifest_path = mf_v4
            elif prefer_v2 and mf_v3.exists():
                self.manifest_path = mf_v3
            elif prefer_v2 and mf_v2.exists():
                self.manifest_path = mf_v2
            else:
                self.manifest_path = mf_v1 if mf_v1.exists() else mf_v2

        # 1. Feature manifest vocabularies & causal owner-line priors
        if (not already_loaded_static) and self.manifest_path.exists():
            try:
                with self.manifest_path.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
                owner_vocab = manifest.get("categorical_vocabs", {}).get("owner_vocab", [])
                self.owner_to_idx = {name: i for i, name in enumerate(owner_vocab)} or {"__UNK__": 0}
            except Exception as exc:
                log.warning("Failed to load feature manifest (%s): %s", self.manifest_path, exc)

        if (not already_loaded_static) and self.owner_line_path.exists() and len(self.owner_to_idx) > 1:
            try:
                import pyarrow.parquet as pq

                tbl = pq.read_table(self.owner_line_path, columns=["train_type", "line_clean", "train_owner"])
                d_ol = tbl.to_pydict()
                for tt, lc, ow in zip(d_ol["train_type"], d_ol["line_clean"], d_ol["train_owner"]):
                    oidx = self.owner_to_idx.get(str(ow or ""))
                    if oidx is None or oidx == 0:
                        continue
                    lc_u = str(lc or "").strip().upper()
                    tt_u = str(tt or "").strip().upper()
                    if lc_u:
                        if tt_u:
                            self.type_line_to_owner_idx[(tt_u, lc_u)] = oidx
                        self.line_to_owner_idx.setdefault(lc_u, oidx)
            except Exception as exc:
                log.warning("Failed to load causal_owner_line.parquet (%s): %s", self.owner_line_path, exc)

        # 2. Causal EB prior table (poc_eb_causal_v2.json or poc_eb_causal.json)
        if self.eb_path.exists():
            try:
                t0 = time.time()
                with self.eb_path.open("r", encoding="utf-8") as f:
                    self.eb_model = json.load(f)
                self.eb_centers_15 = np.asarray(self.eb_model["meta"]["bin_centers"], dtype=np.float64)
                self.eb_centers_15_sq = self.eb_centers_15 ** 2
                self.cat_avg_recovery = {
                    str(k): float(v)
                    for k, v in (self.eb_model.get("cat_avg_recovery_per_stop") or {}).items()
                }
                self.line_avg_recovery = {
                    str(k): float(v)
                    for k, v in (self.eb_model.get("line_avg_recovery_per_stop") or {}).items()
                }
                log.info("Loaded %s in %.2fs", self.eb_path.name, time.time() - t0)
            except Exception as exc:
                log.warning("Failed to load %s: %s", self.eb_path, exc)
                self.eb_model = None

        # 3. Corridor topology (corridor_topology.parquet)
        if (not already_loaded_static) and self.topo_path.exists():
            try:
                import pyarrow.parquet as pq

                t0 = time.time()
                cols = [
                    "from_station_key",
                    "to_station_key",
                    "n_daily_runs",
                    "tracks",
                    "single_track_proxy",
                    "has_passing_loop",
                    "has_nonstop_overtaking_traffic",
                    "is_highspeed_nbs",
                    "has_mixed_traffic",
                    "sched_reserve_min",
                    "sched_reserve_pct",
                    "haversine_km",
                    "maxspeed",
                    "to_in_deg",
                    "to_out_deg",
                    "to_n_platforms",
                    "to_has_sbahn_and_fv",
                ]
                tbl = pq.read_table(self.topo_path, columns=cols)
                d = tbl.to_pydict()
                best_seg_runs: dict[tuple[str, str], float] = {}
                hub_acc: dict[str, list[Any]] = {}
                n_rows = tbl.num_rows
                for i in range(n_rows):
                    fsk = d["from_station_key"][i]
                    tsk = d["to_station_key"][i]
                    if not tsk:
                        continue
                    runs = float(d["n_daily_runs"][i] or 0.0)
                    tracks = float(d["tracks"][i] if d["tracks"][i] is not None else 2.0)
                    single_t = 1.0 if d["single_track_proxy"][i] else 0.0
                    pass_lp = 1.0 if d["has_passing_loop"][i] else 0.0
                    nonstop_ov = 1.0 if d["has_nonstop_overtaking_traffic"][i] else 0.0
                    is_nbs = 1.0 if d["is_highspeed_nbs"][i] else 0.0
                    mixed = 1.0 if d["has_mixed_traffic"][i] else 0.0
                    res_m = float(d["sched_reserve_min"][i] or 0.0)
                    res_p = float(d["sched_reserve_pct"][i] or 0.0)
                    hav_km = float(d["haversine_km"][i] or 0.0)
                    maxsp = float(d["maxspeed"][i] if d["maxspeed"][i] is not None else 120.0)
                    if fsk:
                        key = (fsk, tsk)
                        if runs >= best_seg_runs.get(key, -1.0):
                            best_seg_runs[key] = runs
                            self.seg_topo[key] = (
                                tracks,
                                single_t,
                                pass_lp,
                                nonstop_ov,
                                is_nbs,
                                mixed,
                                res_m,
                                res_p,
                                hav_km,
                                maxsp,
                            )
                    in_deg = float(d["to_in_deg"][i] or 0.0)
                    out_deg = float(d["to_out_deg"][i] or 0.0)
                    n_plat = float(d["to_n_platforms"][i] or 2.0)
                    sb_fv = 1.0 if d["to_has_sbahn_and_fv"][i] else 0.0
                    acc = hub_acc.get(tsk)
                    if acc is None:
                        hub_acc[tsk] = [
                            in_deg,
                            out_deg,
                            n_plat,
                            sb_fv,
                            tracks,
                            single_t,
                            pass_lp,
                            nonstop_ov,
                            is_nbs,
                            mixed,
                            res_m,
                            res_p,
                            hav_km,
                            maxsp,
                            1,
                        ]
                    else:
                        acc[0] = max(acc[0], in_deg)
                        acc[1] = max(acc[1], out_deg)
                        acc[2] = max(acc[2], n_plat)
                        acc[3] = max(acc[3], sb_fv)
                        acc[4] += tracks
                        acc[5] += single_t
                        acc[6] = max(acc[6], pass_lp)
                        acc[7] = max(acc[7], nonstop_ov)
                        acc[8] = max(acc[8], is_nbs)
                        acc[9] = max(acc[9], mixed)
                        acc[10] += res_m
                        acc[11] += res_p
                        acc[12] += hav_km
                        acc[13] += maxsp
                        acc[14] += 1
                for tsk, acc in hub_acc.items():
                    cnt = float(acc[14])
                    self.hub_topo[tsk] = (
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                        acc[4] / cnt,
                        1.0 if (acc[5] / cnt) >= 0.5 else 0.0,
                        acc[6],
                        acc[7],
                        acc[8],
                        acc[9],
                        acc[10] / cnt,
                        acc[11] / cnt,
                        acc[12] / cnt,
                        acc[13] / cnt,
                    )
                log.info(
                    "Loaded corridor_topology.parquet (%d segments, %d hubs) in %.2fs",
                    len(self.seg_topo),
                    len(self.hub_topo),
                    time.time() - t0,
                )
            except Exception as exc:
                log.warning("Failed to load corridor_topology.parquet (%s): %s", self.topo_path, exc)

        # 4. v3 static tables (calendar_ferien_de.json, cross_border_stations.json, db_stations_2026_11.parquet)
        if not already_loaded_static:
            cal_p = DATA_DIR / "calendar_ferien_de.json"
            if cal_p.exists():
                try:
                    cal = json.loads(cal_p.read_text(encoding="utf-8"))
                    self.cal_nat_holidays = set(cal.get("national_holidays", []))
                    self.cal_bridge_days = set(cal.get("bridge_days", []))
                    self.cal_state_holidays = {
                        d: set(sts) for d, sts in cal.get("state_holidays", {}).items()
                    }
                    self.cal_ferien_ranges = {
                        st: [(r[0], r[1]) for r in rngs]
                        for st, rngs in cal.get("ferien_ranges", {}).items()
                    }
                    self.cal_state_pop = {
                        k: float(v) for k, v in cal.get("state_pop_share", {}).items()
                    }
                except Exception as exc:
                    log.warning("Failed to load %s: %s", cal_p, exc)

            cb_p = DATA_DIR / "cross_border_stations.json"
            if cb_p.exists():
                try:
                    cb = json.loads(cb_p.read_text(encoding="utf-8"))
                    vocab = cb.get("country_vocab", ["DE"])
                    cc_to_i = {cc: i for i, cc in enumerate(vocab)}
                    self.foreign_station_country = {
                        sk: int(cc_to_i.get(cc, 0))
                        for sk, cc in cb.get("foreign_station_country", {}).items()
                        if cc in cc_to_i
                    }
                    self.kopfbahnhof_keys = set(cb.get("kopfbahnhof_keys", []))
                    self.basel_pofalla_keys = set(cb.get("basel_pofalla_keys", []))
                except Exception as exc:
                    log.warning("Failed to load %s: %s", cb_p, exc)

            db_st_p = PROC_DIR / "db_stations_2026_11.parquet"
            if db_st_p.exists():
                try:
                    import pyarrow.parquet as pq

                    tbl = pq.read_table(db_st_p, columns=["eva", "name", "federal_state_code"])
                    d_st = tbl.to_pydict()
                    for ev, nm, fc in zip(d_st["eva"], d_st["name"], d_st["federal_state_code"]):
                        ev_c = str(ev or "").strip().lstrip("0")
                        sk = norm_station(nm)
                        if sk and ev_c:
                            self.station_eva_map.setdefault(sk, ev_c)
                        if sk and fc:
                            self.station_state_map.setdefault(sk, str(fc).strip())
                except Exception as exc:
                    log.warning("Failed to load %s: %s", db_st_p, exc)

            hubs_seen: list[str] = []
            hp_p = DATA_DIR / "hub_platforms.json"
            if hp_p.exists():
                try:
                    hp = json.loads(hp_p.read_text(encoding="utf-8"))
                    for info in hp.get("child_platforms", {}).values():
                        hb = str(info.get("hub", ""))
                        if hb and hb in self.station_eva_map:
                            ev = self.station_eva_map[hb]
                            if ev not in hubs_seen:
                                hubs_seen.append(ev)
                except Exception:
                    pass
            sys_p = DATA_DIR / "systemanschluss_holds.json"
            if sys_p.exists():
                try:
                    sys_cfg = json.loads(sys_p.read_text(encoding="utf-8"))
                    for hb in sys_cfg.get("tier1_station_keys", []):
                        ev = self.station_eva_map.get(str(hb))
                        if ev and ev not in hubs_seen:
                            hubs_seen.append(ev)
                except Exception:
                    pass
            self.top_hub_evas = hubs_seen[:80]
            if not self.top_hub_evas and self.station_eva_map:
                self.top_hub_evas = [
                    self.station_eva_map[sk]
                    for sk in (
                        "frankfurt main hbf", "koeln hbf", "hamburg hbf", "muenchen hbf",
                        "berlin hbf", "stuttgart hbf", "hannover hbf", "mannheim hbf",
                        "duesseldorf hbf", "dortmund hbf", "nuernberg hbf", "leipzig hbf",
                        "karlsruhe hbf", "kassel-wilhelmshoehe", "fulda", "erfurt hbf",
                        "wuerzburg hbf", "ulm hbf", "bremen hbf", "dresden hbf",
                    )
                    if sk in self.station_eva_map
                ]

    def calendar_features_for_local_dt(
        self, local_dt: datetime, station_key: str
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Return (dow_sin, dow_cos, is_friday_pm, is_sunday_pm, is_public_holiday, is_bridge_day, is_ferien_local, ferien_pop_share)."""
        isodow = local_dt.isoweekday()
        ang = 2.0 * math.pi * (float(isodow - 1) / 7.0)
        dsin = math.sin(ang)
        dcos = math.cos(ang)
        hr = local_dt.hour
        fri_pm = 1.0 if (isodow == 5 and 13 <= hr <= 20) else 0.0
        sun_pm = 1.0 if (isodow == 7 and 15 <= hr <= 22) else 0.0
        ds = local_dt.date().isoformat()
        st_code = self.station_state_map.get(station_key, "")
        is_nat = 1.0 if ds in self.cal_nat_holidays else 0.0
        is_st_hol = 1.0 if (st_code and st_code in self.cal_state_holidays.get(ds, ())) else 0.0
        is_pub = max(is_nat, is_st_hol)
        is_br = 1.0 if ds in self.cal_bridge_days else 0.0
        is_fer = 0.0
        pop_sum = 0.0
        for sc, rngs in self.cal_ferien_ranges.items():
            in_rng = any(a <= ds <= b for a, b in rngs)
            if in_rng:
                pop_sum += self.cal_state_pop.get(sc, 0.0)
                if sc == st_code:
                    is_fer = 1.0
        return dsin, dcos, fri_pm, sun_pm, is_pub, is_br, is_fer, min(1.0, pop_sum)

    def lookup_eb(
        self,
        station_key: str,
        train_cat: str,
        tod_bucket: int,
        is_weekend: int,
        stop_seq: int,
        line_clean: str,
    ) -> tuple[np.ndarray, float, tuple[float, ...]]:
        """Hierarchical EB prior lookup matching pipeline/models/build_features.py:compute_eb_prior_table.

        Returns `(pmf_15, p_cancel, summary_11)` where `summary_11` is
        `(eb_mean, eb_std, eb_p_gt6, eb_p_gt15, eb_p_cancel, b0, b1_2, b3_6, b6_13, b13_35, b35p)`.
        """
        if self.eb_model is None or self.eb_centers_15 is None or self.eb_centers_15_sq is None:
            pmf_def = np.zeros(15, dtype=np.float64)
            pmf_def[0] = 0.55
            pmf_def[1] = 0.20
            pmf_def[2] = 0.10
            pmf_def[3] = 0.08
            pmf_def[4] = 0.04
            pmf_def[5] = 0.02
            pmf_def[6] = 0.01
            summ = (1.6, 2.5, 0.03, 0.005, 0.02, 0.55, 0.30, 0.12, 0.03, 0.0, 0.0)
            return pmf_def, 0.02, summ

        prog = 0 if stop_seq <= 2 else (1 if stop_seq <= 8 else (2 if stop_seq <= 15 else 3))
        ck = (station_key, train_cat, tod_bucket, is_weekend, prog, line_clean)
        cached = self._eb_cache.get(ck)
        if cached is not None:
            return cached

        eb = self.eb_model
        use_mult = True
        entry = None
        if station_key:
            if line_clean:
                entry = eb["line_station"].get(f"{station_key}|{train_cat}|{line_clean}")
            if entry is None:
                entry = eb["station_cat_tod"].get(f"{station_key}|{train_cat}|{tod_bucket}")
            if entry is None:
                entry = eb["station_cat"].get(f"{station_key}|{train_cat}")
        if entry is None:
            entry = eb["cat_prog"].get(f"{train_cat}|{tod_bucket}|{prog}")
            if entry is not None:
                use_mult = False
        if entry is None:
            entry = eb["cat_tod"].get(f"{train_cat}|{tod_bucket}|{is_weekend}")
        if entry is None:
            entry = eb["cat"].get(train_cat)
        if entry is None:
            pmf = np.asarray(eb["global"]["pmf"], dtype=np.float64).copy()
            p_can = float(eb["global"]["p_cancel"])
        else:
            pmf = np.asarray(entry["pmf"], dtype=np.float64).copy()
            p_can = float(entry["p_cancel"])

        if use_mult:
            mult = float(eb["prog_mult"].get(f"{train_cat}|{prog}", 1.0))
            if is_weekend == 1:
                mult *= 0.90
            if abs(mult - 1.0) > 0.05:
                if mult <= 1.0:
                    alpha = max(0.65, mult)
                    out = pmf * alpha
                    out[0] += max(0.0, 1.0 - float(out.sum()))
                    pmf = out
                else:
                    shift = min(0.35, (mult - 1.0) * 0.5)
                    out = pmf * (1.0 - shift)
                    out[1:] += pmf[:-1] * shift
                    out[-1] += pmf[-1] * shift
                    pmf = out

        s = float(pmf.sum())
        if s > 0.0:
            pmf /= s
        else:
            pmf[:] = 0.0
            pmf[0] = 1.0

        mu = float(np.dot(pmf, self.eb_centers_15))
        var = max(0.0, float(np.dot(pmf, self.eb_centers_15_sq)) - mu * mu)
        summary = (
            mu,
            math.sqrt(var),
            float(pmf[5:].sum()),
            float(pmf[7:].sum()),
            p_can,
            float(pmf[0]),
            float(pmf[1:3].sum()),
            float(pmf[3:5].sum()),
            float(pmf[5:7].sum()),
            float(pmf[7:10].sum()),
            float(pmf[10:].sum()),
        )
        res = (pmf, p_can, summary)
        self._eb_cache[ck] = res
        return res

    def resolve_owner_idx(
        self,
        agency_name: str,
        train_cat: str,
        route_type_token: str,
        line_clean: str,
    ) -> int:
        """Map live GTFS agency/line metadata onto Train-fitted `owner_idx` vocabulary."""
        ck = (agency_name, train_cat, route_type_token, line_clean)
        cached = self._owner_cache.get(ck)
        if cached is not None:
            return cached

        oidx = 0
        if agency_name:
            tok = agency_name.split()[0]
            oidx = self.owner_to_idx.get(tok, 0)
        if oidx == 0 and line_clean:
            lc = line_clean.upper()
            oidx = (
                self.type_line_to_owner_idx.get((route_type_token.upper(), lc), 0)
                or self.type_line_to_owner_idx.get((train_cat.upper(), lc), 0)
                or self.line_to_owner_idx.get(lc, 0)
            )
        if oidx == 0:
            alow = agency_name.lower()
            lc = line_clean.upper()
            if "flix" in alow or lc.startswith("FLX"):
                oidx = self.owner_to_idx.get("FLX10", 0)
            elif "sbb" in alow or "schweizerische" in alow:
                oidx = self.owner_to_idx.get("85", 0)
            elif "öbb" in alow or "oebb" in alow or "österreichische" in alow:
                oidx = self.owner_to_idx.get("81", 0)
            elif "sncf" in alow or "französische" in alow:
                oidx = self.owner_to_idx.get("87", 0)
            elif "niederländische" in alow or "ns " in alow:
                oidx = self.owner_to_idx.get("84", 0)
            elif "dänische" in alow or "dsb" in alow:
                oidx = self.owner_to_idx.get("86", 0)
            elif "tschechische" in alow or "čd" in alow:
                oidx = self.owner_to_idx.get("54", 0)
            elif "polnische" in alow or "pkp" in alow:
                oidx = self.owner_to_idx.get("51", 0)
            elif "db fernverkehr" in alow or train_cat in ("ICE", "IC"):
                oidx = self.owner_to_idx.get("80", 0)

        self._owner_cache[ck] = oidx
        return oidx

    def lookup_recovery_per_stop(self, train_cat: str, line_clean: str) -> float:
        """Lookup train-fitted per-stop recovery slope from poc_eb_causal_v2.json."""
        if line_clean:
            v = self.line_avg_recovery.get(f"{train_cat}|{line_clean}")
            if v is not None:
                return v
        return float(self.cat_avg_recovery.get(train_cat, 0.0))


# ---------------------------------------------------------------------------
# 5. Multi-Tier ML Inference Engine
#    (iter9_ens -> iter8 -> iter5 -> iter4 -> iter2 -> iter1 -> eb_fallback)
# ---------------------------------------------------------------------------


COPULA_HORIZON_NAMES: tuple[str, ...] = ("le30m", "30_75m", "75_135m", "gt135m")
ITER8_HORIZON_NAMES: tuple[str, ...] = ("<=30m", "30_90m", "90_150m", ">150m")
ITER6_THRESHOLDS: np.ndarray = np.array(
    [0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 8.5, 11.5, 15.5, 20.5, 26.5, 35.5, 45.5, 60.5, 75.5, 95.5, 120.5, 150.5, 180.5],
    dtype=np.float64,
)
ITER6_LOG_THRESH_U: np.ndarray = np.log1p(ITER6_THRESHOLDS) / np.log1p(ITER6_THRESHOLDS[-1])
ITER6_ALT_THRESH_INDICES: tuple[int, ...] = (0, 2, 4, 5, 7, 8, 10, 12)
ITER6_TAIL_COND_START: int = 13
PRIOR_EXTRA_COLS: tuple[str, ...] = (
    "prior_i5_exp",
    "prior_i6_exp",
    "prior_i6_minus_i5_exp",
    "prior_blend_exp",
    "prior_blend_std",
    "prior_blend_entropy",
    "prior_p_gt6",
    "prior_p_gt15",
    "prior_i5_i6_tvd",
)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    xm = np.max(x, axis=1, keepdims=True)
    ex = np.exp(x - xm)
    lse = xm + np.log(np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30))
    return x - lse


def _copula_horizon_bucket_indices(h_arr_min: np.ndarray) -> np.ndarray:
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float32), nan=60.0)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h <= 135.0] = 2
    b[h <= 75.0] = 1
    b[h <= 30.0] = 0
    return b


def _scale_factor_L_by_horizon(
    L: np.ndarray,
    h_arr_min: np.ndarray,
    alpha_by_h: dict[str, float],
    max_norm: float = 0.98,
) -> np.ndarray:
    L_arr = np.asarray(L, dtype=np.float64).copy()
    hb = _copula_horizon_bucket_indices(h_arr_min)
    scales = np.array(
        [math.sqrt(max(0.0, float(alpha_by_h.get(nm, 1.0)))) for nm in COPULA_HORIZON_NAMES],
        dtype=np.float64,
    )
    L_arr *= scales[hb][:, None]
    norms = np.linalg.norm(L_arr, axis=1, keepdims=True)
    proj = np.where(norms > max_norm, max_norm / np.maximum(norms, 1e-12), 1.0)
    return L_arr * proj


def _iter8_horizon_4_bucket(h_arr_min: np.ndarray) -> np.ndarray:
    """0: <=30m, 1: (30, 90]m, 2: (90, 150]m, 3: >150m."""
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float32), nan=60.0)
    b = np.full(len(h), 3, dtype=np.int8)
    b[h <= 150.0] = 2
    b[h <= 90.0] = 1
    b[h <= 30.0] = 0
    return b


def _pava_nonincreasing(S: np.ndarray) -> np.ndarray:
    """Exact L2 isotonic projection onto {1 >= S_0 >= ... >= S_{K-1} >= 0} via suffix-min DP."""
    arr = np.asarray(S, dtype=np.float64)
    n, k = arr.shape
    if n == 0:
        return arr.copy()
    F = 1.0 - np.clip(arr, 0.0, 1.0)
    P = np.zeros((n, k + 1), dtype=np.float64)
    np.cumsum(F, axis=1, out=P[:, 1:])
    F_iso = np.full((n, k), -np.inf, dtype=np.float64)
    for a in range(k):
        b_lens = np.arange(1, k - a + 1, dtype=np.float64)[None, :]
        s_ab = (P[:, a + 1 :] - P[:, a : a + 1]) / b_lens
        suf_min = np.minimum.accumulate(s_ab[:, ::-1], axis=1)[:, ::-1]
        np.maximum(F_iso[:, a:], suf_min, out=F_iso[:, a:])
    return np.clip(1.0 - F_iso, 0.0, 1.0)


def _survival_to_pmf(S_mono: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    n, k = S_mono.shape
    pmf = np.empty((n, k + 1), dtype=np.float64)
    pmf[:, 0] = 1.0 - S_mono[:, 0]
    if k > 1:
        pmf[:, 1:k] = S_mono[:, :-1] - S_mono[:, 1:]
    pmf[:, k] = S_mono[:, -1]
    np.maximum(pmf, eps, out=pmf)
    pmf /= np.sum(pmf, axis=1, keepdims=True)
    return pmf


def _assemble_v2_matrix(
    feature_cols: list[str],
    feature_dict: dict[str, np.ndarray],
    n_rows: int,
) -> np.ndarray:
    X = np.empty((n_rows, len(feature_cols)), dtype=np.float32)
    for j, col in enumerate(feature_cols):
        arr = feature_dict.get(col)
        if arr is not None:
            X[:, j] = arr
        else:
            X[:, j] = np.nan if col.endswith("_age_min") or col.startswith("wx_") else 0.0
    return X


def _clip_horizon_matrix_cols(X: np.ndarray, feature_cols: Sequence[str]) -> None:
    """Clip `h_arr_min` to [5, 210] and recompute derived horizon columns for train/serve parity."""
    if "h_arr_min" not in feature_cols:
        return
    i_h = feature_cols.index("h_arr_min")
    h_c = np.clip(np.nan_to_num(X[:, i_h], nan=5.0), np.float32(5.0), np.float32(210.0))
    X[:, i_h] = h_c
    if "log1p_h_arr_min" in feature_cols:
        X[:, feature_cols.index("log1p_h_arr_min")] = np.log1p(h_c).astype(np.float32)
    if "sqrt_h_arr_min" in feature_cols:
        X[:, feature_cols.index("sqrt_h_arr_min")] = np.sqrt(h_c).astype(np.float32)
    if "h_arr_log1p" in feature_cols:
        X[:, feature_cols.index("h_arr_log1p")] = np.log1p(h_c).astype(np.float32)
    if "h_arr_clamped_210" in feature_cols:
        X[:, feature_cols.index("h_arr_clamped_210")] = h_c
    if "h_over_210" in feature_cols:
        X[:, feature_cols.index("h_over_210")] = np.float32(0.0)


class _Tl2cgenLgbBooster:
    """Drop-in `lgb.Booster` wrapper backed by parity-verified ARM64 `tl2cgen` `.dylib`."""

    def __init__(
        self,
        tl_pred: Any,
        lgb_fallback: Any = None,
        out_cols: int = 1,
        txt_path: Path | None = None,
        full_iter: int | None = None,
    ) -> None:
        self.tl_pred = tl_pred
        self.lgb_fallback = lgb_fallback
        self.out_cols = int(out_cols)
        self._txt_path = txt_path
        self.full_iter = int(full_iter) if full_iter is not None else None
        self.is_tl2cgen = True

    def _get_fallback(self) -> Any:
        if self.lgb_fallback is None and self._txt_path is not None:
            import lightgbm as lgb

            self.lgb_fallback = lgb.Booster(model_file=str(self._txt_path))
        return self.lgb_fallback

    def predict(
        self,
        X: np.ndarray,
        raw_score: bool = True,
        num_iteration: int | None = None,
        num_threads: int = 8,
        predict_disable_shape_check: bool = True,
        tl_dmat: Any = None,
    ) -> np.ndarray:
        if raw_score and (
            num_iteration is None or (self.full_iter is not None and int(num_iteration) == self.full_iter)
        ):
            try:
                import tl2cgen

                dm = (
                    tl_dmat
                    if tl_dmat is not None
                    else tl2cgen.DMatrix(np.ascontiguousarray(X, dtype=np.float32), dtype="float32")
                )
                out = np.asarray(self.tl_pred.predict(dm, pred_margin=True), dtype=np.float64)
                n = len(X)
                return out.reshape((n,)) if self.out_cols == 1 else out.reshape((n, self.out_cols))
            except Exception as exc:
                log.debug("tl2cgen predict failed, falling back to LightGBM C++: %s", exc)
        return self._get_fallback().predict(
            X,
            raw_score=raw_score,
            num_iteration=num_iteration,
            num_threads=num_threads,
            predict_disable_shape_check=predict_disable_shape_check,
        )


def _load_tl2cgen_manifest(cache_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return mapping `resolved_source_path -> manifest_entry` for parity-verified `.dylib`s."""
    raw_dir = os.environ.get("TL2CGEN_CACHE_DIR", "").strip()
    if raw_dir:
        cdir = Path(raw_dir)
    elif cache_dir is not None and (cache_dir / "tl2cgen_manifest.json").exists():
        cdir = cache_dir
    else:
        cdir = DEFAULT_TL2CGEN_DIR
    m_path = cdir / "tl2cgen_manifest.json"
    if not m_path.exists():
        return {}
    try:
        data = json.loads(m_path.read_text(encoding="utf-8"))
        by_src: dict[str, dict[str, Any]] = {}
        for entry in (data.get("models") or {}).values():
            if not isinstance(entry, dict) or entry.get("verified") is not True:
                continue
            if float(entry.get("max_abs_diff", 1.0)) >= 1e-5:
                continue
            if float(entry.get("speedup", 1.0)) < 0.95:
                continue
            dp = entry.get("dylib_path")
            sp = entry.get("source_path")
            if dp and sp:
                dp_p = Path(dp) if Path(dp).is_absolute() else (ROOT / dp)
                sp_p = Path(sp) if Path(sp).is_absolute() else (ROOT / sp)
                if dp_p.exists():
                    norm_entry = dict(entry)
                    norm_entry["dylib_path"] = str(dp_p.resolve())
                    norm_entry["source_path"] = str(sp_p.resolve())
                    by_src[str(sp_p.resolve())] = norm_entry
        return by_src
    except Exception as exc:
        log.debug("Failed loading tl2cgen_manifest.json: %s", exc)
        return {}


def _load_lgb_predictor(
    txt_path: Path,
    n_threads: int,
    tl_manifest: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Load parity-verified `tl2cgen` `.dylib` lazily if available, else LightGBM C++ Booster."""
    if tl_manifest and os.environ.get("DISABLE_TL2CGEN", "").strip() not in ("1", "true", "yes"):
        entry = tl_manifest.get(str(txt_path.resolve()))
        if entry is not None:
            try:
                import tl2cgen

                dylib_p = Path(entry["dylib_path"])
                req_nt = max(1, int(n_threads))
                eff_nt = req_nt
                raw_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
                if raw_omp:
                    try:
                        omp_lim = int(raw_omp)
                        if omp_lim > 0:
                            eff_nt = min(eff_nt, omp_lim)
                    except ValueError:
                        pass
                est_speedup = float(entry.get("speedup", 1.0)) * (eff_nt / float(req_nt))
                if eff_nt < req_nt and est_speedup < 1.0:
                    log.debug(
                        "Skipping tl2cgen for %s under OMP_NUM_THREADS=%s (clamped %d->%d threads, est_speedup=%.2fx < 1.0x vs LightGBM C++ nt=%d)",
                        txt_path.name,
                        raw_omp,
                        req_nt,
                        eff_nt,
                        est_speedup,
                        req_nt,
                    )
                    raise RuntimeError("OMP_NUM_THREADS clamp makes tl2cgen slower than multi-threaded LightGBM C++")
                pred = tl2cgen.Predictor(str(dylib_p), nthread=eff_nt)
                out_cols = int(entry.get("n_classes", 1))
                n_trees = entry.get("n_trees")
                full_iter = (int(n_trees) // max(1, out_cols)) if n_trees is not None else None
                return _Tl2cgenLgbBooster(
                    pred,
                    lgb_fallback=None,
                    out_cols=out_cols,
                    txt_path=txt_path,
                    full_iter=full_iter,
                )
            except Exception as exc:
                log.debug("tl2cgen Predictor load failed for %s (using LightGBM C++): %s", txt_path, exc)
    import lightgbm as lgb

    return lgb.Booster(model_file=str(txt_path))


def _model_num_features(m: Any) -> int | None:
    if hasattr(m, "tl_pred") and hasattr(m.tl_pred, "num_feature"):
        nf = m.tl_pred.num_feature
        return int(nf() if callable(nf) else nf)
    if hasattr(m, "num_feature") and callable(m.num_feature):
        return int(m.num_feature())
    if hasattr(m, "num_features") and callable(m.num_features):
        return int(m.num_features())
    return None


def _resolve_rv_col_mask(
    feature_cols: Sequence[str],
    models: Sequence[Any],
    meta: dict[str, Any],
) -> np.ndarray | None:
    n_all = len(feature_cols)
    rv_n_feat: int | None = None
    for m in models:
        nf = _model_num_features(m)
        if nf is not None and 0 < nf < n_all:
            rv_n_feat = nf
            break
    if rv_n_feat is None:
        return None
    gated_cols = tuple(
        meta.get("rv_gated_cols")
        or ("wx_temp_c", "ferien_pop_share", "dow_sin", "dow_cos")
    )
    gated_set = frozenset(gated_cols)
    mask = np.array([c not in gated_set for c in feature_cols], dtype=bool)
    if int(mask.sum()) == rv_n_feat:
        return mask
    return None


class _Iter5Tier:
    """Iter 5 FV/RV regime-routed GBDT delay specialists + 3-family cancel stacker."""

    def __init__(self, model_dir: Path, n_threads: int = 4) -> None:
        self.model_dir = model_dir
        self.n_threads = n_threads
        self.meta: dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = ["cat_idx", "owner_idx", "tod_bucket"]
        self.fv_models: dict[str, Any] = {}
        self.rv_models: dict[str, Any] = {}
        self.fv_blend_cfg: dict[str, Any] = {}
        self.rv_blend_cfg: dict[str, Any] = {}
        self.cancel_models: dict[str, Any] = {}
        self.cancel_stacker_obj: dict[str, Any] | None = None
        self.rv_col_mask: np.ndarray | None = None
        self._loaded = False

    def try_load(self, tl_manifest: dict[str, dict[str, Any]] | None = None) -> bool:
        meta_p = self.model_dir / "model_meta.json"
        if not meta_p.exists():
            return False
        try:
            with meta_p.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            self.feature_cols = list(self.meta.get("feature_cols") or [])
            self.cat_cols = list(self.meta.get("cat_cols") or ["cat_idx", "owner_idx", "tod_bucket"])
            if not self.feature_cols:
                return False

            vm = self.meta.get("val_metrics", {})
            self.fv_blend_cfg = dict(vm.get("fv_val") or {})
            self.rv_blend_cfg = dict(vm.get("rv_val") or {})

            fv_w = self.fv_blend_cfg.get("weights_dict") or {"fv_lgb": 1.0}
            rv_w = self.rv_blend_cfg.get("weights_dict") or {"rv_lgb": 1.0}

            def _load_lgb(path: Path) -> Any:
                return _load_lgb_predictor(path, self.n_threads, tl_manifest=tl_manifest)

            def _load_xgb(path: Path) -> Any:
                import xgboost as xgb

                bst = xgb.Booster()
                bst.load_model(str(path))
                bst.set_param({"nthread": self.n_threads})
                return bst

            def _load_cb(path: Path) -> Any:
                from catboost import CatBoostClassifier

                cb = CatBoostClassifier()
                cb.load_model(str(path))
                return cb

            if not (self.model_dir / "fv_delay_lgbm.txt").exists() or not (self.model_dir / "rv_delay_lgbm.txt").exists():
                return False

            if float(fv_w.get("fv_lgb", 0.0)) > 0.0:
                self.fv_models["fv_lgb"] = _load_lgb(self.model_dir / "fv_delay_lgbm.txt")
            if float(fv_w.get("fv_xgb", 0.0)) > 0.0 and (self.model_dir / "fv_delay_xgb.ubj").exists():
                self.fv_models["fv_xgb"] = _load_xgb(self.model_dir / "fv_delay_xgb.ubj")
            if float(fv_w.get("fv_cb", 0.0)) > 0.0 and (self.model_dir / "fv_delay_catboost.cbm").exists():
                self.fv_models["fv_cb"] = _load_cb(self.model_dir / "fv_delay_catboost.cbm")

            if float(rv_w.get("rv_lgb", 0.0)) > 0.0:
                self.rv_models["rv_lgb"] = _load_lgb(self.model_dir / "rv_delay_lgbm.txt")
            if float(rv_w.get("rv_xgb", 0.0)) > 0.0 and (self.model_dir / "rv_delay_xgb.ubj").exists():
                self.rv_models["rv_xgb"] = _load_xgb(self.model_dir / "rv_delay_xgb.ubj")

            if not self.fv_models or not self.rv_models:
                return False

            cs_p = self.model_dir / "cancel_stacker_cal.pkl"
            if cs_p.exists():
                with cs_p.open("rb") as f:
                    self.cancel_stacker_obj = pickle.load(f)
                needed_can = set(self.cancel_stacker_obj.get("model_names") or ["lgb", "xgb", "cb"])
                if "lgb" in needed_can and (self.model_dir / "cancel_lgbm.txt").exists():
                    self.cancel_models["lgb"] = _load_lgb(self.model_dir / "cancel_lgbm.txt")
                if "xgb" in needed_can and (self.model_dir / "cancel_xgb.ubj").exists():
                    self.cancel_models["xgb"] = _load_xgb(self.model_dir / "cancel_xgb.ubj")
                if "cb" in needed_can and (self.model_dir / "cancel_catboost.cbm").exists():
                    self.cancel_models["cb"] = _load_cb(self.model_dir / "cancel_catboost.cbm")
            elif (self.model_dir / "cancel_lgbm.txt").exists():
                self.cancel_models["lgb"] = _load_lgb(self.model_dir / "cancel_lgbm.txt")

            self.rv_col_mask = _resolve_rv_col_mask(
                self.feature_cols,
                list(self.rv_models.values()),
                self.meta,
            )
            self._loaded = True
            return True
        except Exception as exc:
            log.warning("Failed to load iter5 from %s: %s", self.model_dir, exc)
            return False

    def _to_cb_df(self, X: np.ndarray) -> Any:
        import pandas as pd

        cat_set = set(self.cat_cols)
        return pd.DataFrame(
            {
                col: (
                    np.nan_to_num(X[:, j], nan=0.0).astype(np.int32)
                    if col in cat_set
                    else X[:, j]
                )
                for j, col in enumerate(self.feature_cols)
            }
        )

    def _predict_regime_delay_lp(
        self,
        X_sub: np.ndarray,
        models: dict[str, Any],
        blend_cfg: dict[str, Any],
        tl_dm: Any = None,
        return_tl_dm: bool = False,
    ) -> Any:
        n_sub = len(X_sub)
        if n_sub == 0:
            empty = np.empty((0, RTRP_NUM_BINS), dtype=np.float32)
            return (empty, None) if return_tl_dm else empty
        names = list(blend_cfg.get("models") or models.keys())
        temps_dict = blend_cfg.get("temps_dict") or {}
        weights_dict = blend_cfg.get("weights_dict") or {}
        post_temp = float(blend_cfg.get("post_temp", 1.0))

        acc = np.zeros((n_sub, RTRP_NUM_BINS), dtype=np.float64)
        w_sum = 0.0
        if tl_dm is None and any(
            getattr(models.get(nm), "is_tl2cgen", False)
            for nm in names
            if float(weights_dict.get(nm, 0.0)) > 0.0
        ):
            try:
                import tl2cgen

                tl_dm = tl2cgen.DMatrix(np.ascontiguousarray(X_sub, dtype=np.float32), dtype="float32")
            except Exception:
                tl_dm = None
        for nm in names:
            w_m = float(weights_dict.get(nm, 0.0))
            m = models.get(nm)
            if w_m <= 0.0 or m is None:
                continue
            t_m = max(1e-4, float(temps_dict.get(nm, 1.0)))
            if nm.endswith("_lgb"):
                if getattr(m, "is_tl2cgen", False) and tl_dm is not None:
                    raw = m.predict(X_sub, raw_score=True, tl_dmat=tl_dm)
                else:
                    raw = m.predict(
                        X_sub, raw_score=True, num_threads=self.n_threads, predict_disable_shape_check=True
                    )
            elif nm.endswith("_xgb"):
                raw = m.inplace_predict(X_sub, predict_type="margin")
            else:
                raw = m.predict(self._to_cb_df(X_sub), prediction_type="RawFormulaVal")
            lp = _log_softmax_np(np.asarray(raw, dtype=np.float64) / t_m)
            acc += w_m * lp
            w_sum += w_m
        if w_sum > 0.0 and abs(w_sum - 1.0) > 1e-6:
            acc /= w_sum
        out = _log_softmax_np(acc / max(1e-4, post_temp))
        res = np.clip(out, -25.0, 0.0).astype(np.float32)
        return (res, tl_dm) if return_tl_dm else res

    def predict(
        self,
        feature_dict: dict[str, np.ndarray],
        n_rows: int,
        eb_p_cancel: np.ndarray,
        shared_ctx_out: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pmf_20, p_cancel, delay_log_probs, cancel_logits)`."""
        X = _assemble_v2_matrix(self.feature_cols, feature_dict, n_rows)
        _clip_horizon_matrix_cols(X, self.feature_cols)
        reg_idx = self.feature_cols.index("is_regional")
        reg_mask = np.nan_to_num(X[:, reg_idx], nan=0.0) >= 0.5
        fv_mask = ~reg_mask

        delay_lp = np.empty((n_rows, RTRP_NUM_BINS), dtype=np.float32)
        X_fv: np.ndarray | None = None
        X_rv: np.ndarray | None = None
        tl_dm_fv: Any = None
        tl_dm_rv: Any = None
        if np.any(fv_mask):
            X_fv = np.ascontiguousarray(X[fv_mask], dtype=np.float32)
            delay_lp[fv_mask], tl_dm_fv = self._predict_regime_delay_lp(
                X_fv, self.fv_models, self.fv_blend_cfg, return_tl_dm=True
            )
        if np.any(reg_mask):
            X_rv = (
                np.ascontiguousarray(X[reg_mask][:, self.rv_col_mask], dtype=np.float32)
                if self.rv_col_mask is not None
                else np.ascontiguousarray(X[reg_mask], dtype=np.float32)
            )
            delay_lp[reg_mask], tl_dm_rv = self._predict_regime_delay_lp(
                X_rv, self.rv_models, self.rv_blend_cfg, return_tl_dm=True
            )
        if shared_ctx_out is not None:
            shared_ctx_out.update(
                {
                    "feature_cols": self.feature_cols,
                    "rv_col_mask": self.rv_col_mask,
                    "X": X,
                    "fv_mask": fv_mask,
                    "reg_mask": reg_mask,
                    "X_fv": X_fv,
                    "X_rv": X_rv,
                    "tl_dm_fv": tl_dm_fv,
                    "tl_dm_rv": tl_dm_rv,
                }
            )
        pmf = np.exp(delay_lp.astype(np.float64))
        pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)

        z_dict: dict[str, np.ndarray] = {}
        if "lgb" in self.cancel_models:
            c_lgb = self.cancel_models["lgb"]
            tl_dm_all = None
            if getattr(c_lgb, "is_tl2cgen", False):
                try:
                    import tl2cgen

                    tl_dm_all = tl2cgen.DMatrix(np.ascontiguousarray(X, dtype=np.float32), dtype="float32")
                except Exception:
                    tl_dm_all = None
            z_dict["lgb"] = np.asarray(
                c_lgb.predict(
                    X,
                    raw_score=True,
                    num_threads=self.n_threads,
                    predict_disable_shape_check=True,
                    tl_dmat=tl_dm_all,
                )
                if tl_dm_all is not None
                else c_lgb.predict(
                    X, raw_score=True, num_threads=self.n_threads, predict_disable_shape_check=True
                ),
                dtype=np.float64,
            )
        if "xgb" in self.cancel_models:
            z_dict["xgb"] = np.asarray(
                self.cancel_models["xgb"].inplace_predict(X, predict_type="margin"),
                dtype=np.float64,
            )
        if "cb" in self.cancel_models:
            probs_cb = np.clip(
                np.asarray(self.cancel_models["cb"].predict_proba(self._to_cb_df(X), thread_count=self.n_threads)[:, 1], dtype=np.float64),
                1e-6,
                1.0 - 1e-6,
            )
            z_dict["cb"] = _logit_np(probs_cb)

        if self.cancel_stacker_obj is not None:
            m_names = list(self.cancel_stacker_obj.get("model_names") or [])
            if m_names and all(nm in z_dict for nm in m_names):
                Z = np.column_stack([np.clip(z_dict[nm], -15.0, 15.0) for nm in m_names]).astype(np.float64)
                p_meta = np.clip(self.cancel_stacker_obj["stacker"].predict_proba(Z)[:, 1], 1e-6, 1.0 - 1e-6)
                cal_wrap = {
                    "method": self.cancel_stacker_obj.get("cal_method", "raw"),
                    "calibrator": self.cancel_stacker_obj.get("calibrator"),
                }
                p_can = _apply_cancel_calibrator(p_meta, cal_wrap)
            else:
                z_fb = z_dict.get("lgb", z_dict.get("xgb", z_dict.get("cb")))
                p_can = _sigmoid_np(z_fb) if z_fb is not None else np.clip(eb_p_cancel.astype(np.float64), 1e-5, 0.99)
        elif "lgb" in z_dict:
            p_can = np.clip(_sigmoid_np(z_dict["lgb"]), 1e-6, 1.0 - 1e-6)
        else:
            p_can = np.clip(eb_p_cancel.astype(np.float64), 1e-5, 0.99)

        cancel_lgt = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float32)
        return pmf, p_can, delay_lp, cancel_lgt


class _Iter6Tier:
    """Iter 6 Ordinal Survival + PAVA CRPS GBDTs (FV/RV specialists)."""

    def __init__(self, model_dir: Path, n_threads: int = 4) -> None:
        self.model_dir = model_dir
        self.n_threads = n_threads
        self.meta: dict[str, Any] = {}
        self.cal_cfg: dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.regimes: dict[str, dict[str, Any]] = {}
        self.rv_col_mask: np.ndarray | None = None

    def try_load(self, tl_manifest: dict[str, dict[str, Any]] | None = None) -> bool:
        meta_p = self.model_dir / "model_meta.json"
        cal_p = self.model_dir / "calibration_config.json"
        if not meta_p.exists() or not cal_p.exists():
            return False
        try:
            with meta_p.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            with cal_p.open("r", encoding="utf-8") as f:
                self.cal_cfg = json.load(f)
            self.feature_cols = list(self.meta.get("feature_cols") or [])
            if not self.feature_cols:
                return False

            xgb_mod = None
            for pfx in ("fv", "rv"):
                rcfg = self.cal_cfg[pfx]
                lgb_heads: list[Any] = []
                for k in range(len(ITER6_THRESHOLDS)):
                    p_txt = self.model_dir / f"{pfx}_k{k:02d}_lgb.txt"
                    if not p_txt.exists():
                        return False
                    lgb_heads.append(_load_lgb_predictor(p_txt, self.n_threads, tl_manifest=tl_manifest))

                alphas = [float(a) for a in rcfg["alphas"]]
                alt_heads: dict[int, Any] = {}
                for pos, k in enumerate(ITER6_ALT_THRESH_INDICES):
                    if alphas[pos] > 0.0:
                        p_xgb = self.model_dir / f"{pfx}_k{k:02d}_xgb.ubj"
                        if p_xgb.exists():
                            if xgb_mod is None:
                                import xgboost as xgb_mod  # type: ignore[assignment]
                            bst = xgb_mod.Booster()
                            bst.load_model(str(p_xgb))
                            bst.set_param({"nthread": self.n_threads})
                            alt_heads[pos] = bst

                beta = float(rcfg.get("best_beta_cond_tail", 0.0))
                cond_heads: list[Any] = []
                if beta > 0.0:
                    for k in range(ITER6_TAIL_COND_START, len(ITER6_THRESHOLDS)):
                        p_c = self.model_dir / f"{pfx}_k{k:02d}_cond_lgb.txt"
                        if p_c.exists():
                            cond_heads.append(_load_lgb_predictor(p_c, self.n_threads, tl_manifest=tl_manifest))
                        else:
                            cond_heads = []
                            beta = 0.0
                            break

                self.regimes[pfx] = {
                    "lgb_heads": lgb_heads,
                    "alt_heads": alt_heads,
                    "alphas": alphas,
                    "beta_cond_tail": beta,
                    "cond_heads": cond_heads,
                    "cal_params": dict(rcfg["cal_params"]),
                }
            rv_mods = list(self.regimes["rv"]["lgb_heads"]) + list(self.regimes["rv"]["alt_heads"].values())
            self.rv_col_mask = _resolve_rv_col_mask(self.feature_cols, rv_mods, self.meta)
            return True
        except Exception as exc:
            log.warning("Failed to load iter6 from %s: %s", self.model_dir, exc)
            return False

    def _predict_regime_pmf(self, X_sub: np.ndarray, rdata: dict[str, Any], tl_dm: Any = None) -> np.ndarray:
        n_sub = len(X_sub)
        if n_sub == 0:
            return np.empty((0, RTRP_NUM_BINS), dtype=np.float64)
        n_th = len(ITER6_THRESHOLDS)
        S = np.empty((n_sub, n_th), dtype=np.float64)
        if tl_dm is None and (
            any(getattr(h, "is_tl2cgen", False) for h in rdata["lgb_heads"])
            or any(getattr(h, "is_tl2cgen", False) for h in rdata["cond_heads"])
        ):
            try:
                import tl2cgen

                tl_dm = tl2cgen.DMatrix(np.ascontiguousarray(X_sub, dtype=np.float32), dtype="float32")
            except Exception:
                tl_dm = None
        for k, bst in enumerate(rdata["lgb_heads"]):
            if getattr(bst, "is_tl2cgen", False) and tl_dm is not None:
                z_k = bst.predict(X_sub, raw_score=True, tl_dmat=tl_dm)
            else:
                z_k = bst.predict(
                    X_sub, raw_score=True, num_threads=self.n_threads, predict_disable_shape_check=True
                )
            S[:, k] = _sigmoid_np(z_k)

        alphas = rdata["alphas"]
        for pos, bst_a in rdata["alt_heads"].items():
            k = ITER6_ALT_THRESH_INDICES[pos]
            ak = alphas[pos]
            z_a = bst_a.inplace_predict(X_sub, predict_type="margin")
            S[:, k] = (1.0 - ak) * S[:, k] + ak * _sigmoid_np(z_a)

        beta = rdata["beta_cond_tail"]
        cond_heads = rdata["cond_heads"]
        if cond_heads and beta > 0.0:
            S_cond = S[:, ITER6_TAIL_COND_START - 1].copy()
            for ci, bst_c in enumerate(cond_heads):
                k = ITER6_TAIL_COND_START + ci
                if getattr(bst_c, "is_tl2cgen", False) and tl_dm is not None:
                    z_c = bst_c.predict(X_sub, raw_score=True, tl_dmat=tl_dm)
                else:
                    z_c = bst_c.predict(
                        X_sub, raw_score=True, num_threads=self.n_threads, predict_disable_shape_check=True
                    )
                S_cond = S_cond * _sigmoid_np(z_c)
                S[:, k] = (1.0 - beta) * S[:, k] + beta * S_cond

        cp = rdata["cal_params"]
        a_s = float(cp["a_surv"])
        b_s = float(cp["b_surv"])
        c_t = float(cp["c_tail"])
        t_pmf = float(cp["t_pmf"])
        if abs(a_s - 1.0) > 1e-6 or abs(b_s) > 1e-6 or abs(c_t) > 1e-6:
            z_cal = a_s * _logit_np(S) + b_s + c_t * ITER6_LOG_THRESH_U[None, :]
            S = _sigmoid_np(z_cal)

        S_mono = _pava_nonincreasing(S)
        pmf = _survival_to_pmf(S_mono, eps=1e-7)
        if abs(t_pmf - 1.0) > 1e-6:
            pmf = _softmax_temperature(np.log(np.clip(pmf, 1e-7, 1.0)), t_pmf)
            np.maximum(pmf, 1e-7, out=pmf)
            pmf /= np.sum(pmf, axis=1, keepdims=True)
        return pmf

    def predict(
        self,
        feature_dict: dict[str, np.ndarray],
        n_rows: int,
        shared_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(pmf_20, delay_log_probs)`."""
        can_reuse_all = bool(
            shared_ctx is not None and shared_ctx.get("feature_cols") == self.feature_cols
        )
        if can_reuse_all and shared_ctx is not None:
            X = shared_ctx["X"]
            fv_mask = shared_ctx["fv_mask"]
            reg_mask = shared_ctx["reg_mask"]
            X_fv = shared_ctx.get("X_fv")
            tl_dm_fv = shared_ctx.get("tl_dm_fv")
            ctx_rv_mask = shared_ctx.get("rv_col_mask")
            same_rv_mask = (self.rv_col_mask is None and ctx_rv_mask is None) or (
                self.rv_col_mask is not None
                and ctx_rv_mask is not None
                and np.array_equal(self.rv_col_mask, ctx_rv_mask)
            )
            X_rv = shared_ctx.get("X_rv") if same_rv_mask else None
            tl_dm_rv = shared_ctx.get("tl_dm_rv") if same_rv_mask else None
        else:
            X = _assemble_v2_matrix(self.feature_cols, feature_dict, n_rows)
            _clip_horizon_matrix_cols(X, self.feature_cols)
            reg_idx = self.feature_cols.index("is_regional")
            reg_mask = np.nan_to_num(X[:, reg_idx], nan=0.0) >= 0.5
            fv_mask = ~reg_mask
            X_fv = None
            tl_dm_fv = None
            X_rv = None
            tl_dm_rv = None

        pmf = np.empty((n_rows, RTRP_NUM_BINS), dtype=np.float64)
        if np.any(fv_mask):
            if X_fv is None:
                X_fv = np.ascontiguousarray(X[fv_mask], dtype=np.float32)
            pmf[fv_mask] = self._predict_regime_pmf(X_fv, self.regimes["fv"], tl_dm=tl_dm_fv)
        if np.any(reg_mask):
            if X_rv is None:
                X_rv = (
                    np.ascontiguousarray(X[reg_mask][:, self.rv_col_mask], dtype=np.float32)
                    if self.rv_col_mask is not None
                    else np.ascontiguousarray(X[reg_mask], dtype=np.float32)
                )
            pmf[reg_mask] = self._predict_regime_pmf(X_rv, self.regimes["rv"], tl_dm=tl_dm_rv)
        lp = np.clip(np.log(np.clip(pmf, 1e-7, 1.0)), -25.0, 0.0).astype(np.float32)
        return pmf, lp


def compute_v2_priors_block(
    lp_iter5: np.ndarray,
    lp_iter6: np.ndarray,
    cancel_logit_iter5: np.ndarray,
    prior_extra_mean: np.ndarray,
    prior_extra_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 50/50 Iter5+Iter6 prior delay logits, cancel logit, and standardized extra features."""
    p5 = np.exp(_log_softmax_np(lp_iter5))
    p6 = np.exp(_log_softmax_np(lp_iter6))
    p_b = 0.5 * p5 + 0.5 * p6
    p_clamp = np.clip(p_b, 1e-7, 1.0)
    prior_delay_logits = np.log(p_clamp).astype(np.float32)

    centers = RTRP_BIN_CENTERS_NP.astype(np.float64)
    centers_sq = centers * centers
    exp5 = p5 @ centers
    exp6 = p6 @ centers
    exp_b = p_b @ centers
    var_b = np.maximum(0.0, (p_b @ centers_sq) - exp_b * exp_b)
    std_b = np.sqrt(var_b)
    entropy_b = -np.sum(p_b * np.log(p_clamp), axis=1)
    p_gt6 = np.sum(p_b[:, 6:], axis=1)
    p_gt15 = np.sum(p_b[:, 9:], axis=1)
    tvd = 0.5 * np.sum(np.abs(p6 - p5), axis=1)

    extra = np.stack(
        [exp5, exp6, exp6 - exp5, exp_b, std_b, entropy_b, p_gt6, p_gt15, tvd],
        axis=1,
    ).astype(np.float32)
    extra_std = np.clip(
        (extra - prior_extra_mean[None, :]) / np.maximum(prior_extra_std[None, :], 1e-4),
        -20.0,
        20.0,
    ).astype(np.float32)
    can_lgt = np.asarray(cancel_logit_iter5, dtype=np.float32)
    return prior_delay_logits, can_lgt, extra_std


def _extract_scaler_meta_np(scaler: dict[str, Any]) -> dict[str, Any]:
    """Convert a torch-loaded `scaler_stats.pt` dictionary into pure NumPy/Python metadata."""
    def _to_np(val: Any, dtype: Any) -> np.ndarray:
        if hasattr(val, "detach"):
            return val.detach().cpu().numpy().astype(dtype, copy=True)
        return np.asarray(val, dtype=dtype).copy()

    return {
        "num_cols": np.asarray(list(scaler["num_cols"]), dtype=str),
        "nullable_cols": np.asarray(list(scaler["nullable_cols"]), dtype=str),
        "cat_cols": np.asarray(list(scaler.get("cat_cols") or ["cat_idx", "owner_idx", "tod_bucket"]), dtype=str),
        "mean": _to_np(scaler["mean"], np.float32),
        "std": _to_np(scaler["std"], np.float32),
        "impute_vals": _to_np(scaler["impute_vals"], np.float32),
        "prior_extra_mean": _to_np(scaler["prior_extra_mean"], np.float32),
        "prior_extra_std": _to_np(scaler["prior_extra_std"], np.float32),
        "n_cat_vocab": np.array([len(scaler.get("cat_vocab") or ["__UNK__", "ICE", "IC", "RE", "RB", "S"])], dtype=np.int64),
        "n_owner_vocab": np.array([len(scaler.get("owner_vocab") or ["__UNK__"])], dtype=np.int64),
    }


def build_live_gnn_graph_np(
    feature_dict: dict[str, np.ndarray],
    scaler: dict[str, Any],
    candidates: Sequence[tuple[int, float, GtfsTripSchedule, int]] | None,
    umlauf_edges: Sequence[tuple[int, int, float, float, float, float]] | None,
    n_rows: int,
    *,
    zero_const_offline_cols: bool | None = None,
) -> dict[str, Any]:
    """Pure-NumPy builder for standardized node arrays & 4 heterogeneous edge types (zero torch import)."""
    num_cols = [str(c) for c in scaler["num_cols"]]
    nullable_cols = [str(c) for c in scaler["nullable_cols"]]
    cat_cols = [str(c) for c in (scaler.get("cat_cols") if "cat_cols" in scaler else ["cat_idx", "owner_idx", "tod_bucket"])]

    def _as_f32(v: Any) -> np.ndarray:
        return v.detach().cpu().numpy().astype(np.float32, copy=False) if hasattr(v, "detach") else np.asarray(v, dtype=np.float32)

    means = _as_f32(scaler["mean"])
    stds = _as_f32(scaler["std"])
    impute_vals = _as_f32(scaler["impute_vals"])
    if "n_cat_vocab" in scaler:
        n_cat_vocab = int(np.asarray(scaler["n_cat_vocab"]).flat[0])
    else:
        n_cat_vocab = len(scaler.get("cat_vocab") or ["__UNK__", "ICE", "IC", "RE", "RB", "S"])
    if "n_owner_vocab" in scaler:
        n_owner_vocab = int(np.asarray(scaler["n_owner_vocab"]).flat[0])
    else:
        n_owner_vocab = len(scaler.get("owner_vocab") or ["__UNK__"])

    raw_num = np.empty((n_rows, len(num_cols)), dtype=np.float32)
    for j, col in enumerate(num_cols):
        arr = feature_dict.get(col)
        if arr is not None:
            raw_num[:, j] = arr
        else:
            raw_num[:, j] = (
                np.nan
                if (col.endswith("_age_min") or col.startswith("wx_") or col in ("d_ris_vel_per_h", "ris_fresh_x_obs"))
                else 0.0
            )

    col_pos = {c: j for j, c in enumerate(num_cols)}
    x_mask = np.zeros((n_rows, len(nullable_cols)), dtype=np.float32)
    for mj, col in enumerate(nullable_cols):
        rj = col_pos.get(col)
        if rj is not None:
            x_mask[:, mj] = (~np.isfinite(raw_num[:, rj])).astype(np.float32)

    bad = ~np.isfinite(raw_num)
    if np.any(bad):
        _, col_i = np.where(bad)
        raw_num[bad] = impute_vals[col_i]
    x_num = (raw_num - means[None, :]) / np.maximum(stds[None, :], 1e-4)
    zero_const = (
        bool(zero_const_offline_cols)
        if zero_const_offline_cols is not None
        else (os.environ.get("RTRP_ZERO_CONST_OFFLINE_COLS", "").strip() == "1")
    )
    if zero_const:
        const_mask = stds < 1e-3
        if np.any(const_mask):
            x_num[:, const_mask] = 0.0

    # Exact OOD [5m, 210m] horizon clamping matching training horizon window
    if "h_over_210" in col_pos:
        x_num[:, col_pos["h_over_210"]] = 0.0
    if "h_arr_min" in col_pos:
        idx = col_pos["h_arr_min"]
        x_num[:, idx] = np.clip(
            x_num[:, idx],
            np.float32((5.0 - means[idx]) / stds[idx]),
            np.float32((210.0 - means[idx]) / stds[idx]),
        )
    if "sqrt_h_arr_min" in col_pos:
        idx = col_pos["sqrt_h_arr_min"]
        x_num[:, idx] = np.clip(
            x_num[:, idx],
            np.float32((math.sqrt(5.0) - means[idx]) / stds[idx]),
            np.float32((math.sqrt(210.0) - means[idx]) / stds[idx]),
        )
    for lc in ("h_arr_log1p", "log1p_h_arr_min"):
        if lc in col_pos:
            idx = col_pos[lc]
            x_num[:, idx] = np.clip(
                x_num[:, idx],
                np.float32((math.log1p(5.0) - means[idx]) / stds[idx]),
                np.float32((math.log1p(210.0) - means[idx]) / stds[idx]),
            )

    x_cat = np.zeros((n_rows, len(cat_cols)), dtype=np.int64)
    voc_caps = [n_cat_vocab - 1, n_owner_vocab - 1, 4]
    for cj, col in enumerate(cat_cols):
        arr = feature_dict.get(col)
        if arr is not None:
            x_cat[:, cj] = np.clip(np.nan_to_num(arr, nan=0.0).astype(np.int64), 0, max(0, voc_caps[cj]))

    h_arr_clamped = np.clip(
        np.nan_to_num(feature_dict["h_arr_min"], nan=5.0).astype(np.float32),
        5.0,
        210.0,
    )

    # Build 4 typed edge sets matching build_gnn_graphs_v2.py
    src_trip: list[int] = []
    dst_trip: list[int] = []
    att_trip: list[list[float]] = []

    src_um: list[int] = []
    dst_um: list[int] = []
    att_um: list[list[float]] = []

    src_ov: list[int] = []
    dst_ov: list[int] = []
    att_ov: list[list[float]] = []

    src_hub: list[int] = []
    dst_hub: list[int] = []
    att_hub: list[list[float]] = []

    if candidates is not None and len(candidates) == n_rows and n_rows > 0:
        seg_res = feature_dict["seg_sched_reserve_min"]
        seg_trk = feature_dict["seg_tracks"]
        seg_nov = feature_dict["seg_has_nonstop_overtaking"]
        seg_sgl = feature_dict["seg_single_track"]
        d_obs_u = feature_dict["d_obs_upstream"]
        hub_in = feature_dict["hub_in_deg"]
        hub_lr = feature_dict["hub_late_rate_at_tnow"]

        # 1. trip_next: consecutive candidates along same ride
        by_trip: dict[str, list[tuple[int, int, int]]] = {}
        by_station: dict[str, list[tuple[int, int, str, str, str]]] = {}
        for i, (_pr, _px, tr, pos) in enumerate(candidates):
            by_trip.setdefault(tr.internal_id, []).append((pos, tr.arr_mins[pos], i))
            sk = tr.station_keys[pos]
            if sk:
                prev_sk = tr.station_keys[pos - 1] if pos > 0 else ""
                by_station.setdefault(sk, []).append((tr.arr_mins[pos], i, tr.internal_id, tr.train_cat, prev_sk))

        for lst in by_trip.values():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda x: (x[0], x[2]))
            for k in range(len(lst) - 1):
                _, arr_u, u_i = lst[k]
                _, arr_v, v_i = lst[k + 1]
                dt_uv = max(-60.0, min(240.0, float(arr_v - arr_u)))
                rm = float(seg_res[v_i]) if math.isfinite(float(seg_res[v_i])) else 0.0
                tk = float(seg_trk[v_i]) if math.isfinite(float(seg_trk[v_i])) else 2.0
                src_trip.extend((u_i, v_i))
                dst_trip.extend((v_i, u_i))
                att_trip.extend(([dt_uv, rm, tk, 1.0], [-dt_uv, rm, tk, -1.0]))

        # 2. umlauf: bidirectional edges across matched turnarounds
        if umlauf_edges:
            for a_i, b_i, dwell_m, sc, d_obs_a, has_obs_a in umlauf_edges:
                d_obs_b = float(d_obs_u[b_i]) if math.isfinite(float(d_obs_u[b_i])) else 0.0
                has_obs_b = 1.0 if math.isfinite(float(d_obs_u[b_i])) else 0.0
                src_um.extend((a_i, b_i))
                dst_um.extend((b_i, a_i))
                att_um.extend(
                    (
                        [dwell_m, sc, d_obs_a, has_obs_a, 1.0],
                        [dwell_m, sc, d_obs_b, has_obs_b, -1.0],
                    )
                )

        # 3 & 4. overtaking_conflict (|dt|<=20m FV<->RV) + hub_window (|dt|<=15m, top-16)
        for st_nodes in by_station.values():
            m = len(st_nodes)
            if m < 2:
                continue
            st_nodes.sort(key=lambda x: (x[0], x[1]))
            arr_list = [x[0] for x in st_nodes]
            for a_pos in range(m):
                arr_a, idx_a, iid_a, cat_a, prev_a = st_nodes[a_pos]
                lo = bisect.bisect_left(arr_list, arr_a - 20)
                hi = bisect.bisect_right(arr_list, arr_a + 20)
                is_fv_a = cat_a in ("ICE", "IC")
                is_reg_a = cat_a in ("RE", "RB", "S")
                hub_cands: list[tuple[int, int, int, str]] = []
                for b_pos in range(lo, hi):
                    if b_pos == a_pos:
                        continue
                    arr_b, idx_b, iid_b, cat_b, prev_b = st_nodes[b_pos]
                    if iid_a == iid_b:
                        continue
                    dt_m = arr_b - arr_a
                    abs_dt = abs(dt_m)
                    if abs_dt <= 15:
                        hub_cands.append((abs_dt, idx_b, dt_m, cat_b))
                    if is_fv_a and cat_b in ("RE", "RB", "S"):
                        nov = max(float(seg_nov[idx_a]), float(seg_nov[idx_b]))
                        sgl = max(float(seg_sgl[idx_a]), float(seg_sgl[idx_b]))
                        same_p = 1.0 if (prev_a and prev_a == prev_b) else 0.0
                        da = float(d_obs_u[idx_a]) if math.isfinite(float(d_obs_u[idx_a])) else 0.0
                        db = float(d_obs_u[idx_b]) if math.isfinite(float(d_obs_u[idx_b])) else 0.0
                        src_ov.extend((idx_a, idx_b))
                        dst_ov.extend((idx_b, idx_a))
                        att_ov.extend(
                            (
                                [float(dt_m), 1.0, nov, sgl, same_p, da],
                                [float(-dt_m), 0.0, nov, sgl, same_p, db],
                            )
                        )
                    elif is_reg_a and cat_b in ("ICE", "IC"):
                        pass  # added symmetrically from FV side
                if hub_cands:
                    if len(hub_cands) > 16:
                        hub_cands.sort(key=lambda x: (x[0], x[1]))
                        hub_cands = hub_cands[:16]
                    hlr_a = float(hub_lr[idx_a])
                    for _, idx_b, dt_m, cat_b in hub_cands:
                        src_hub.append(idx_a)
                        dst_hub.append(idx_b)
                        att_hub.append(
                            [
                                float(dt_m),
                                1.0 if cat_a == cat_b else 0.0,
                                float(hub_in[idx_b]),
                                hlr_a,
                            ]
                        )

    def _pack_edges_np(srcs: list[int], dsts: list[int], attrs: list[list[float]], dim: int) -> tuple[np.ndarray, np.ndarray]:
        if not srcs:
            return (
                np.zeros((2, 0), dtype=np.int64),
                np.zeros((0, dim), dtype=np.float32),
            )
        ei = np.asarray([srcs, dsts], dtype=np.int64)
        ea_np = np.nan_to_num(np.asarray(attrs, dtype=np.float32), nan=0.0, posinf=240.0, neginf=-240.0)
        return ei, ea_np

    ei_trip, ea_trip = _pack_edges_np(src_trip, dst_trip, att_trip, 4)
    ei_um, ea_um = _pack_edges_np(src_um, dst_um, att_um, 5)
    ei_ov, ea_ov = _pack_edges_np(src_ov, dst_ov, att_ov, 6)
    ei_hub, ea_hub = _pack_edges_np(src_hub, dst_hub, att_hub, 4)

    return {
        "x_num": x_num.astype(np.float32, copy=False),
        "x_mask": x_mask.astype(np.float32, copy=False),
        "x_cat": x_cat,
        "h_arr_min": h_arr_clamped,
        "edge_index_dict": {
            "trip_next": ei_trip,
            "umlauf": ei_um,
            "overtaking_conflict": ei_ov,
            "hub_window": ei_hub,
        },
        "edge_attr_dict": {
            "trip_next": ea_trip,
            "umlauf": ea_um,
            "overtaking_conflict": ea_ov,
            "hub_window": ea_hub,
        },
    }


def build_live_gnn_graph(
    feature_dict: dict[str, np.ndarray],
    scaler: dict[str, Any],
    candidates: Sequence[tuple[int, float, GtfsTripSchedule, int]] | None,
    umlauf_edges: Sequence[tuple[int, int, float, float, float, float]] | None,
    n_rows: int,
) -> dict[str, Any]:
    """Build standardized torch node tensors & 4 heterogeneous edge types for HetSTGATv2."""
    import torch

    np_g = build_live_gnn_graph_np(feature_dict, scaler, candidates, umlauf_edges, n_rows)
    return {
        "x_num": torch.from_numpy(np_g["x_num"]),
        "x_mask": torch.from_numpy(np_g["x_mask"]),
        "x_cat": torch.from_numpy(np_g["x_cat"]),
        "h_arr_min": torch.from_numpy(np_g["h_arr_min"]),
        "edge_index_dict": {k: torch.from_numpy(v) for k, v in np_g["edge_index_dict"].items()},
        "edge_attr_dict": {k: torch.from_numpy(v) for k, v in np_g["edge_attr_dict"].items()},
    }


class _HetStGatTier:
    """HetSTGATv2 inference tier for Iter 7 and Iter 9 (Delay PMF + Cancel + 16-Factor L)."""

    def __init__(self, tier_name: str, model_dir: Path, scaler: dict[str, Any], n_threads: int = 4) -> None:
        self.tier_name = tier_name
        self.model_dir = model_dir
        self.scaler = scaler
        self.n_threads = n_threads
        self.meta: dict[str, Any] = {}
        self.model: Any = None
        self.device: Any = None
        self.blend_cfg: dict[str, Any] = {"mode": "pure_gnn"}
        self.best_temperature: float = 1.0
        self.alpha_cancel: float = 0.75
        self.cancel_cal: dict[str, Any] | None = None
        self.copula_alpha_by_horizon: dict[str, float] = {k: 1.0 for k in COPULA_HORIZON_NAMES}

    def try_load(self) -> bool:
        ckpt_p = self.model_dir / f"{self.tier_name}_best_ema.pt"
        meta_p = self.model_dir / "model_meta.json"
        if not ckpt_p.exists() or not meta_p.exists():
            return False
        try:
            import torch

            root_str = str(ROOT)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            models_pkg_dir = Path(__file__).resolve().parent
            if str(models_pkg_dir) not in sys.path:
                sys.path.insert(0, str(models_pkg_dir))
            try:
                from pipeline.models.het_st_gat import HetSTGATv2
            except ImportError:
                from models.het_st_gat import HetSTGATv2

            torch.set_num_threads(max(1, int(self.n_threads)))
            with meta_p.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            mcfg = dict(ckpt["model_config"])
            model = HetSTGATv2(
                n_num_features=int(mcfg["n_num_features"]),
                n_mask_features=int(mcfg["n_mask_features"]),
                n_cat_vocab=int(mcfg["n_cat_vocab"]),
                n_owner_vocab=int(mcfg["n_owner_vocab"]),
                d_model=int(mcfg["d_model"]),
                n_heads=int(mcfg["n_heads"]),
                n_layers=int(mcfg["n_layers"]),
                d_ff=int(mcfg["d_ff"]),
                factor_dim=int(mcfg.get("factor_dim", RTRP_RANK_R)),
                n_bins=int(mcfg.get("n_bins", RTRP_NUM_BINS)),
                n_prior_extra=int(mcfg.get("n_prior_extra", 0)),
                dropout=0.0,
                max_factor_norm=float(mcfg.get("max_factor_norm", 0.98)),
            )
            model.load_state_dict(ckpt["state_dict"])
            # MPS on Apple Silicon can accelerate dense GATv2 projections on 12k-15k nodes cleanly;
            # fall back to CPU automatically if MPS is unavailable or disabled.
            use_mps = (
                os.environ.get("RTRP_GNN_DEVICE", "").lower() != "cpu"
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
            self.device = torch.device("mps" if use_mps else "cpu")
            model.to(self.device)
            model.eval()
            self.model = model

            self.blend_cfg = dict(ckpt.get("blend_cfg") or {"mode": "pure_gnn"})
            self.best_temperature = float(ckpt.get("best_temperature", 1.0))
            self.alpha_cancel = float(ckpt.get("alpha_cancel", 0.75))
            self.copula_alpha_by_horizon = dict(
                ckpt.get("copula_alpha_by_horizon") or {k: 1.0 for k in COPULA_HORIZON_NAMES}
            )
            cal_p = self.model_dir / "cancel_calibrator.pkl"
            if cal_p.exists():
                with cal_p.open("rb") as f:
                    self.cancel_cal = pickle.load(f)
            return True
        except Exception as exc:
            log.warning("Failed to load HetSTGATv2 %s from %s: %s", self.tier_name, self.model_dir, exc)
            return False

    def predict_on_graph(
        self,
        graph_cpu: dict[str, Any],
        prior_logits_np: np.ndarray,
        prior_cancel_np: np.ndarray,
        prior_extra_np: np.ndarray,
        h_arr_raw: np.ndarray,
        is_regional: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pmf_20, p_cancel, delay_lp, cancel_lgt, raw_factor_L)`."""
        import torch

        dev = self.device
        with torch.no_grad():
            x_num = graph_cpu["x_num"].to(dev)
            x_mask = graph_cpu["x_mask"].to(dev)
            x_cat = graph_cpu["x_cat"].to(dev)
            h_in = graph_cpu["h_arr_min"].to(dev)
            ei = {k: v.to(dev) for k, v in graph_cpu["edge_index_dict"].items()}
            ea = {k: v.to(dev) for k, v in graph_cpu["edge_attr_dict"].items()}
            p_lgt_t = torch.from_numpy(prior_logits_np).to(dev)
            p_can_t = torch.from_numpy(prior_cancel_np).to(dev)
            p_ext_t = torch.from_numpy(prior_extra_np).to(dev)

            out = self.model(
                x_num,
                x_mask,
                x_cat,
                h_in,
                ei,
                ea,
                prior_logits=p_lgt_t,
                prior_logit_cancel=p_can_t,
                prior_extra=p_ext_t,
            )
            gnn_logits = out["logits"].detach().cpu().numpy().astype(np.float64)
            gnn_lcan = out["logit_cancel"].detach().cpu().numpy().astype(np.float64)
            L_raw = out["L"].detach().cpu().numpy().astype(np.float64)

        gnn_lp = _log_softmax_np(gnn_logits)
        prior_lp = _log_softmax_np(prior_logits_np)
        mode = self.blend_cfg.get("mode", "pure_gnn")
        if mode == "pure_gnn":
            blended = gnn_lp
        elif mode == "global":
            w = float(self.blend_cfg["w"])
            blended = (1.0 - w) * prior_lp + w * gnn_lp
        else:
            hb_v2 = _copula_horizon_bucket_indices(h_arr_raw).astype(np.int8)
            reg_v2 = (np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5).astype(np.int8)
            b8 = (2 * hb_v2 + reg_v2).astype(np.int8)
            ws = np.asarray(self.blend_cfg["w_by_bucket8"], dtype=np.float64)
            w_row = ws[b8][:, None]
            blended = (1.0 - w_row) * prior_lp + w_row * gnn_lp

        lp_cal = np.clip(_log_softmax_np(blended / max(1e-4, self.best_temperature)), -25.0, 0.0).astype(np.float32)
        pmf_cal = np.exp(lp_cal.astype(np.float64))
        pmf_cal /= np.maximum(pmf_cal.sum(axis=1, keepdims=True), 1e-12)

        p_can_raw = _sigmoid_np((1.0 - self.alpha_cancel) * prior_cancel_np.astype(np.float64) + self.alpha_cancel * gnn_lcan)
        p_can_cal = _apply_cancel_calibrator(p_can_raw, self.cancel_cal)
        lcan_cal = np.clip(_logit_np(p_can_cal), -15.0, 15.0).astype(np.float32)
        return pmf_cal, p_can_cal, lp_cal, lcan_cal, L_raw


def _apply_iter8_stratified_blend(
    comp_pmfs: dict[str, np.ndarray],
    active_names: list[str],
    cfg: dict[str, Any],
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    has_obs_upstream: np.ndarray | None = None,
) -> np.ndarray:
    """Apply exact S2/S1/S0 linear PMF or logit_pool weights + regime temperature + optional PIT."""
    n = len(h_arr_min)
    blend_mode = str(cfg.get("blend_mode", "linear_pmf"))
    strat_lvl = str(cfg.get("stratification_level", "S1"))
    w_by_bkt = cfg.get("weights_by_bucket") or {}

    reg_i = (np.nan_to_num(is_regional, nan=0.0) >= 0.5).astype(np.int16)
    if strat_lvl == "S0":
        keys = reg_i
        labels = {0: "FV", 1: "RV"}
    elif strat_lvl == "S2":
        hb = _iter8_horizon_4_bucket(h_arr_min).astype(np.int16)
        obs_i = (
            (np.nan_to_num(has_obs_upstream, nan=0.0) >= 0.5).astype(np.int16)
            if has_obs_upstream is not None
            else np.zeros(n, dtype=np.int16)
        )
        keys = 8 * reg_i + 2 * hb + obs_i
        labels = {
            8 * r + 2 * h + o: f"{'RV' if r else 'FV'}|{ITER8_HORIZON_NAMES[h]}|obs={o}"
            for r in (0, 1)
            for h in range(4)
            for o in (0, 1)
        }
    else:
        hb = _iter8_horizon_4_bucket(h_arr_min).astype(np.int16)
        keys = 4 * reg_i + hb
        labels = {
            4 * r + h: f"{'RV' if r else 'FV'}|{ITER8_HORIZON_NAMES[h]}"
            for r in (0, 1)
            for h in range(4)
        }

    pmf = np.empty((n, RTRP_NUM_BINS), dtype=np.float64)
    for b_id, lbl in labels.items():
        mask = keys == b_id
        if not np.any(mask):
            continue
        w_map = w_by_bkt.get(lbl, {})
        raw_w = np.array([max(0.0, float(w_map.get(nm, 0.0))) for nm in active_names], dtype=np.float64)
        if raw_w.sum() <= 1e-12:
            raw_w[-1] = 1.0
        w = raw_w / raw_w.sum()
        if blend_mode == "logit_pool":
            acc = np.zeros((int(mask.sum()), RTRP_NUM_BINS), dtype=np.float64)
            for wi, nm in zip(w, active_names):
                if wi > 0.0:
                    acc += wi * np.log(np.clip(comp_pmfs[nm][mask], 1e-7, 1.0))
            pmf[mask] = _softmax_temperature(acc, 1.0)
        else:
            acc = np.zeros((int(mask.sum()), RTRP_NUM_BINS), dtype=np.float64)
            for wi, nm in zip(w, active_names):
                if wi > 0.0:
                    acc += wi * comp_pmfs[nm][mask]
            pmf[mask] = acc / np.maximum(acc.sum(axis=1, keepdims=True), 1e-12)

    temp_by_reg = cfg.get("temperature_by_regime") or {}
    for r_val, r_key in ((0, "FV"), (1, "RV")):
        mr = reg_i == r_val
        t_r = float(temp_by_reg.get(r_key, 1.0))
        if np.any(mr) and abs(t_r - 1.0) > 1e-6:
            pmf[mr] = _softmax_temperature(np.log(np.clip(pmf[mr], 1e-7, 1.0)), t_r)

    pit = cfg.get("pit_calibration") or {}
    apply_by_r = pit.get("apply_by_regime") or {}
    knots_by_r = pit.get("knots_by_regime") or {}
    n_pit_bins = int(pit.get("n_pit_bins", 64))
    knots_x = np.linspace(0.0, 1.0, n_pit_bins + 1, dtype=np.float64)
    for r_val, r_key in ((0, "FV"), (1, "RV")):
        if not bool(apply_by_r.get(r_key, False)) or r_key not in knots_by_r:
            continue
        mr = reg_i == r_val
        if not np.any(mr):
            continue
        ky = np.asarray(knots_by_r[r_key], dtype=np.float64)
        p_sub = pmf[mr]
        cdf = np.cumsum(p_sub, axis=1)
        cdf[:, -1] = 1.0
        cdf_full = np.concatenate([np.zeros((len(p_sub), 1), dtype=np.float64), cdf], axis=1)
        warped = np.interp(cdf_full, knots_x, ky)
        warped[:, 0] = 0.0
        warped[:, -1] = 1.0
        p_new = np.maximum(np.diff(warped, axis=1), 0.0)
        rs = np.sum(p_new, axis=1, keepdims=True)
        pmf[mr] = np.where(rs > 1e-12, p_new / np.maximum(rs, 1e-12), p_sub)

    return pmf


def _apply_iter8_cancel_stacker(
    comp_cancel_logits: dict[str, np.ndarray],
    stacker_obj: dict[str, Any] | None,
    feature_dict: dict[str, np.ndarray],
    fallback_p_cancel: np.ndarray,
) -> np.ndarray:
    if stacker_obj is None:
        return fallback_p_cancel
    # Support non-negative logit pool (strictly Val-fit, zero collinear negative weights)
    if stacker_obj.get("method") == "nn_logit_pool":
        active_comps = list(stacker_obj.get("active_components") or [])
        weights = stacker_obj.get("weights")
        if not active_comps or weights is None or not all(nm in comp_cancel_logits for nm in active_comps):
            return fallback_p_cancel
        w = np.asarray(weights, dtype=np.float64)
        bias = float(stacker_obj.get("intercept", 0.0))
        z = np.full(len(fallback_p_cancel), bias, dtype=np.float64)
        for wi, nm in zip(w, active_comps):
            if abs(float(wi)) > 1e-12:
                z += float(wi) * np.clip(np.asarray(comp_cancel_logits[nm], dtype=np.float64), -15.0, 15.0)
        if bool(stacker_obj.get("include_obs_shift", False)):
            has_obs = (np.nan_to_num(feature_dict.get("has_obs_upstream", 0.0), nan=0.0) >= 0.5).astype(np.float64)
            z += float(stacker_obj.get("obs_upstream_logit_shift", 0.0)) * has_obs
        p_meta = np.clip(_sigmoid_np(z), 1e-6, 1.0 - 1e-6)
        cal_wrap = {
            "method": stacker_obj.get("calibrator_method", "raw"),
            "calibrator": stacker_obj.get("calibrator"),
        }
        return _apply_cancel_calibrator(p_meta, cal_wrap)
    if stacker_obj.get("stacker") is None:
        return fallback_p_cancel
    active_comps = list(stacker_obj.get("active_components") or [])
    if not active_comps or not all(nm in comp_cancel_logits for nm in active_comps):
        return fallback_p_cancel
    cols = [np.clip(np.asarray(comp_cancel_logits[nm], dtype=np.float64), -15.0, 15.0) for nm in active_comps]
    if bool(stacker_obj.get("include_regime", False)):
        h_cl = np.clip(np.nan_to_num(feature_dict["h_arr_min"], nan=60.0).astype(np.float64), 0.0, 210.0)
        cols.extend(
            [
                (np.nan_to_num(feature_dict["is_regional"], nan=0.0) >= 0.5).astype(np.float64),
                (np.nan_to_num(feature_dict["has_obs_upstream"], nan=0.0) >= 0.5).astype(np.float64),
                np.log1p(h_cl) / math.log1p(210.0),
            ]
        )
    X_can = np.column_stack(cols)
    p_meta = np.clip(stacker_obj["stacker"].predict_proba(X_can)[:, 1], 1e-6, 1.0 - 1e-6)
    cal_wrap = {
        "method": stacker_obj.get("calibrator_method", "raw"),
        "calibrator": stacker_obj.get("calibrator"),
    }
    return _apply_cancel_calibrator(p_meta, cal_wrap)


def _logit_np(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(1e-4, float(temperature))
    scaled = np.asarray(logits, dtype=np.float64) / t
    scaled -= np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _bucket_8_keys(h_arr_min: np.ndarray, is_regional: np.ndarray) -> np.ndarray:
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float64), nan=60.0)
    hb = np.full(len(h), 3, dtype=np.int8)
    hb[h < 120.0] = 2
    hb[h < 60.0] = 1
    hb[h < 20.0] = 0
    reg = (np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5).astype(np.int8)
    return (2 * hb + reg).astype(np.int8)


def _bucket_8_label(b_id: int) -> str:
    return f"{ITER4_HORIZON_NAMES[b_id // 2]}|{'regional' if (b_id % 2) == 1 else 'long_distance'}"


def apply_pit_warp_to_pmf(
    pmf: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    knots_by_bucket: dict[int, np.ndarray],
    n_pit_bins: int = 64,
) -> np.ndarray:
    """Apply Iter 4 monotone piecewise-linear Conformal PIT CDF warp to 20-bin PMF."""
    n = len(pmf)
    if n == 0:
        return pmf
    b_ids = _bucket_8_keys(h_arr_min, is_regional)
    knots_x = np.linspace(0.0, 1.0, n_pit_bins + 1, dtype=np.float64)
    p = np.asarray(pmf, dtype=np.float64)
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    cdf_full = np.concatenate([np.zeros((n, 1), dtype=np.float64), cdf], axis=1)
    warped_cdf = np.empty_like(cdf_full)
    for b_id in range(8):
        m = b_ids == b_id
        if np.any(m):
            knots_y = knots_by_bucket.get(b_id, knots_x)
            warped_cdf[m] = np.interp(cdf_full[m], knots_x, knots_y)
    warped_cdf[:, 0] = 0.0
    warped_cdf[:, -1] = 1.0
    p_new = np.maximum(np.diff(warped_cdf, axis=1), 0.0)
    row_s = np.sum(p_new, axis=1, keepdims=True)
    return np.where(row_s > 1e-12, p_new / np.maximum(row_s, 1e-12), p)


_RTRP_BIN_EDGES_FINITE = np.array(RTRP_BIN_EDGES_HI[:-1], dtype=np.float64)
_RTRP_BIN_LO = np.array([0.0] + list(RTRP_BIN_EDGES_HI[:-1]), dtype=np.float64)
_RTRP_BIN_HI = np.array(list(RTRP_BIN_EDGES_HI[:-1]) + [239.5], dtype=np.float64)


def _build_pmf20_shift_matrix(shift_min: float) -> np.ndarray:
    if abs(float(shift_min)) < 1e-6:
        return np.eye(RTRP_NUM_BINS, dtype=np.float64)
    centers = RTRP_BIN_CENTERS_NP
    M = np.zeros((RTRP_NUM_BINS, RTRP_NUM_BINS), dtype=np.float64)
    for b in range(RTRP_NUM_BINS):
        c_s = float(centers[b]) + float(shift_min)
        if c_s <= float(centers[0]):
            M[b, 0] = 1.0
        elif c_s >= float(centers[-1]):
            M[b, -1] = 1.0
        else:
            hi = int(np.searchsorted(centers, c_s, side="right"))
            hi = max(1, min(RTRP_NUM_BINS - 1, hi))
            lo = hi - 1
            span = max(1e-9, float(centers[hi] - centers[lo]))
            w_hi = max(0.0, min(1.0, (c_s - float(centers[lo])) / span))
            M[b, lo] = 1.0 - w_hi
            M[b, hi] = w_hi
    return M


def _shift_pmf20_signed_batch(pmf_sub: np.ndarray, shift_min: float) -> np.ndarray:
    """Fast signed mean-preserving linear shift of 20-bin PMF rows."""
    if len(pmf_sub) == 0 or abs(float(shift_min)) < 1e-6:
        return pmf_sub
    M = _build_pmf20_shift_matrix(float(shift_min))
    out = np.asarray(pmf_sub, dtype=np.float64) @ M
    rs = out.sum(axis=1, keepdims=True)
    return np.where(rs > 1e-12, out / np.maximum(rs, 1e-12), pmf_sub)


def compute_pmf20_pit_and_cov90(
    pmf_20: np.ndarray,
    y_actual: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(pit_lo, pit_hi, cov90_hit)` for a batch of 20-bin PMFs and realized delays."""
    p = np.asarray(pmf_20, dtype=np.float64)
    y = np.asarray(y_actual, dtype=np.float64)
    n = len(y)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    cdf = np.cumsum(p, axis=1)
    cdf[:, -1] = 1.0
    cdf_full = np.concatenate([np.zeros((n, 1), dtype=np.float64), cdf], axis=1)
    b = np.searchsorted(_RTRP_BIN_EDGES_FINITE, y, side="right")
    rows = np.arange(n)
    c_lo = cdf_full[rows, b]
    c_hi = cdf_full[rows, b + 1]
    # For discrete bin 0 (y <= 0.5), return full interval [0, cdf_hi] so empirical PIT spreads uniformly;
    # for continuous bins b >= 1, locate inside [c_lo, c_hi] linearly by position within bin bounds.
    span_y = np.maximum(1e-6, _RTRP_BIN_HI[b] - _RTRP_BIN_LO[b])
    frac = np.clip((y - _RTRP_BIN_LO[b]) / span_y, 0.0, 1.0)
    u_cont = c_lo + frac * (c_hi - c_lo)
    pit_lo = np.where(b == 0, 0.0, u_cont)
    pit_hi = np.where(b == 0, c_hi, u_cont)

    # Discrete bin-center q90 coverage (`y <= RTRP_BIN_CENTERS[argmax(cdf >= 0.90)]`)
    q90_idx = np.argmax(cdf >= 0.90, axis=1)
    q90_val = RTRP_BIN_CENTERS_NP[q90_idx]
    cov90_hit = (y <= q90_val).astype(np.float64)
    return pit_lo, pit_hi, cov90_hit


def apply_online_calib_to_pmf(
    pmf_20: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    calib_params: dict[str, Any] | None,
) -> np.ndarray:
    """Apply causal EWMA shift + conformal PIT warp (`apply_pit_warp_to_pmf`) strictly on `h >= 20m`."""
    if not calib_params or len(pmf_20) == 0:
        return pmf_20
    out = np.asarray(pmf_20, dtype=np.float64).copy()
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float64), nan=0.0)
    reg = np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5
    gate = h >= CALIB_MIN_H_LEAD_MIN
    if not np.any(gate):
        return out

    knots_x = np.linspace(0.0, 1.0, CALIB_N_PIT_BINS + 1, dtype=np.float64)
    for is_r, reg_name in ((False, "FV"), (True, "RV")):
        m = gate & (reg if is_r else (~reg))
        if not np.any(m):
            continue
        rp = calib_params.get(reg_name)
        if not rp:
            continue
        sub = out[m]
        sp_temp = float(rp.get("spread_temp", 1.0))
        if abs(sp_temp - 1.0) > 0.015:
            sub = _softmax_temperature(np.log(np.clip(sub, 1e-7, 1.0)), sp_temp)
        knots_y = rp.get("knots_y")
        if knots_y is not None:
            ky = np.asarray(knots_y, dtype=np.float64)
            # Apply Conformal PIT warp only on h >= 20m buckets (b_id = 2*hb + reg_int, hb in {1,2,3});
            # preserves zero-inflated bin-0 hurdle mass coherently without blind additive shifts.
            reg_int = 1 if is_r else 0
            kb: dict[int, np.ndarray] = {2 * hb + reg_int: ky for hb in (1, 2, 3)}
            kb[reg_int] = knots_x
            sub = apply_pit_warp_to_pmf(
                sub,
                h[m],
                np.full(int(np.sum(m)), 1.0 if is_r else 0.0, dtype=np.float32),
                kb,
                n_pit_bins=CALIB_N_PIT_BINS,
            )
        out[m] = sub
    return out


def apply_online_calib_to_cancel(
    p_cancel: np.ndarray,
    h_arr_min: np.ndarray,
    is_regional: np.ndarray,
    has_obs_upstream: np.ndarray,
    is_canceled_ris: np.ndarray,
    calib_params: dict[str, Any] | None,
) -> np.ndarray:
    """Apply causal 24h rolling cancel base-rate odds-ratio logit shift strictly on `h >= 20m`."""
    if not calib_params or len(p_cancel) == 0:
        return p_cancel
    out = np.asarray(p_cancel, dtype=np.float64).copy()
    h = np.nan_to_num(np.asarray(h_arr_min, dtype=np.float64), nan=0.0)
    reg = np.nan_to_num(np.asarray(is_regional, dtype=np.float64), nan=0.0) >= 0.5
    obs = np.nan_to_num(np.asarray(has_obs_upstream, dtype=np.float64), nan=0.0) >= 0.5
    ris_can = np.nan_to_num(np.asarray(is_canceled_ris, dtype=np.float64), nan=0.0) >= 0.5
    gate = (h >= CALIB_MIN_H_LEAD_MIN) & (~ris_can)
    if not np.any(gate):
        return out

    for is_r, reg_name in ((False, "FV"), (True, "RV")):
        rp = calib_params.get(reg_name)
        if not rp:
            continue
        m_reg = gate & (reg if is_r else (~reg))
        if not np.any(m_reg):
            continue
        d_all = float(rp.get("cancel_logit_shift", 0.0))
        d_obs = float(rp.get("cancel_logit_shift_obs", d_all))
        d_unobs = float(rp.get("cancel_logit_shift_unobs", d_all))
        n_obs_24 = float(rp.get("n_eff_cancel_obs_24h", 0.0))
        n_all_24 = float(rp.get("n_eff_cancel_24h", 0.0))
        # Fall back to regime-wide odds shift if stratified obs_upstream sample is not yet warm
        eff_obs = d_obs if n_obs_24 >= 30.0 else d_all
        eff_unobs = d_unobs if (n_all_24 - n_obs_24) >= 30.0 else d_all

        m_o = m_reg & obs
        if np.any(m_o) and abs(eff_obs) > 1e-4:
            out[m_o] = np.clip(_sigmoid_np(_logit_np(out[m_o]) + eff_obs), 1e-6, 0.99)
        m_u = m_reg & (~obs)
        if np.any(m_u) and abs(eff_unobs) > 1e-4:
            out[m_u] = np.clip(_sigmoid_np(_logit_np(out[m_u]) + eff_unobs), 1e-6, 0.99)
    return out


def _apply_cancel_calibrator(p_raw: np.ndarray, cal_obj: dict[str, Any] | None) -> np.ndarray:
    if not cal_obj:
        return np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    method = cal_obj.get("method", "raw")
    cal = cal_obj.get("calibrator")
    if method == "platt" and cal is not None:
        return np.clip(cal.predict_proba(_logit_np(p_raw)[:, None])[:, 1], 1e-6, 1.0 - 1e-6)
    if method == "isotonic" and cal is not None:
        return np.clip(cal.predict(p_raw), 1e-6, 1.0 - 1e-6)
    return np.clip(p_raw, 1e-6, 1.0 - 1e-6)


@functools.lru_cache(maxsize=8)
def _eb15_to_rtrp20_matrix(upper_15: tuple[float, ...]) -> np.ndarray:
    bounds_15: list[tuple[float, float]] = [(0.0, 0.0)]
    prev_hi = 0.5
    for b in range(1, len(upper_15) - 1):
        hi = float(upper_15[b]) + 0.5
        bounds_15.append((prev_hi, hi))
        prev_hi = hi
    bounds_15.append((prev_hi, 239.5))

    bounds_20: list[tuple[float, float]] = [(0.0, 0.0)]
    prev20 = 0.5
    for b in range(1, RTRP_NUM_BINS - 1):
        hi20 = float(RTRP_BIN_EDGES_HI[b])
        bounds_20.append((prev20, hi20))
        prev20 = hi20
    bounds_20.append((180.5, 239.5))

    mat = np.zeros((len(bounds_15), RTRP_NUM_BINS), dtype=np.float64)
    mat[0, 0] = 1.0
    for b15 in range(1, len(bounds_15)):
        lo15, hi15 = bounds_15[b15]
        span15 = max(1e-6, hi15 - lo15)
        for b20 in range(1, RTRP_NUM_BINS):
            lo20, hi20 = bounds_20[b20]
            ov = max(0.0, min(hi15, hi20) - max(lo15, lo20))
            if ov > 0.0:
                mat[b15, b20] = ov / span15
    return mat


def _project_eb15_to_rtrp20(pmf_15: np.ndarray, eb_bin_upper_15: Sequence[float] | None = None) -> np.ndarray:
    """Project a 15-bin EB PMF onto the canonical 20-bin RTRP grid by interval overlap."""
    upper_15 = tuple(float(x) for x in eb_bin_upper_15) if eb_bin_upper_15 else (0.0, 1.0, 2.0, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0, 35.0, 50.0, 70.0, 95.0, 130.0, 999.0)
    mat = _eb15_to_rtrp20_matrix(upper_15)
    out = np.asarray(pmf_15, dtype=np.float64) @ mat
    s = float(out.sum())
    if s > 0.0:
        out /= s
    else:
        out[0] = 1.0
    return out


class _SingleGbdtTier:
    """Loaded LightGBM (+ optional XGBoost) delay model and CatBoost cancellation model."""

    def __init__(
        self,
        tier_name: str,
        model_dir: Path,
        n_threads: int = 8,
        load_cancel_cb: bool = True,
    ) -> None:
        self.tier_name = tier_name
        self.model_dir = model_dir
        self.n_threads = n_threads
        self.load_cancel_cb = bool(load_cancel_cb)
        self.meta: dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.lgb_booster: Any = None
        self.lgb_best_iter: int | None = None
        self.delay_temp: float = 1.0
        self.xgb_booster: Any = None
        self.xgb_iter_range: tuple[int, int] | None = None
        self.blend_cfg: dict[str, Any] = {}
        self.cb_cancel: Any = None
        self.cancel_cal: dict[str, Any] | None = None

    def try_load(self, tl_manifest: dict[str, dict[str, Any]] | None = None) -> bool:
        meta_p = self.model_dir / "model_meta.json"
        lgb_p = self.model_dir / "delay_lgbm.txt"
        if not meta_p.exists() or not lgb_p.exists():
            return False
        try:
            with meta_p.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
            self.feature_cols = list(self.meta.get("feature_cols") or [])
            self.cat_cols = list(self.meta.get("cat_cols") or ["cat_idx", "owner_idx", "tod_bucket"])
            if not self.feature_cols:
                return False

            self.lgb_booster = _load_lgb_predictor(lgb_p, self.n_threads, tl_manifest=tl_manifest)
            best_it = self.meta.get("lgb_best_iteration", self.meta.get("delay_best_iteration"))
            self.lgb_best_iter = int(best_it) if best_it is not None else None
            self.blend_cfg = dict(self.meta.get("blend_config") or {})
            self.delay_temp = float(
                self.blend_cfg.get("t_a", self.meta.get("delay_temperature", 1.0))
            )

            # Optional XGBoost companion model (Iter 2)
            xgb_p = self.model_dir / "delay_xgb.ubj"
            if xgb_p.exists():
                try:
                    import xgboost as xgb

                    bst = xgb.Booster()
                    bst.load_model(str(xgb_p))
                    bst.set_param({"nthread": self.n_threads})
                    self.xgb_booster = bst
                    xb = self.meta.get("xgb_best_iteration")
                    if xb is not None:
                        self.xgb_iter_range = (0, int(xb))
                    else:
                        self.xgb_iter_range = (0, int(bst.num_boosted_rounds()))
                except Exception as exc:
                    log.warning("Optional XGBoost model %s failed to load: %s", xgb_p, exc)

            # Optional CatBoost cancellation model (skipped when superensemble cancel stacker omits iter2)
            cb_p = self.model_dir / "cancel_catboost.cbm"
            if self.load_cancel_cb and cb_p.exists():
                try:
                    from catboost import CatBoostClassifier

                    cb = CatBoostClassifier()
                    cb.load_model(str(cb_p))
                    self.cb_cancel = cb
                except Exception as exc:
                    log.warning("Optional CatBoost cancel model %s failed to load: %s", cb_p, exc)

            cal_p = self.model_dir / "cancel_calibrator.pkl"
            if cal_p.exists():
                try:
                    with cal_p.open("rb") as f:
                        self.cancel_cal = pickle.load(f)
                except Exception as exc:
                    log.warning("Optional cancel_calibrator.pkl %s failed to load: %s", cal_p, exc)

            return True
        except Exception as exc:
            log.warning("Failed to load tier %s from %s: %s", self.tier_name, self.model_dir, exc)
            return False

    def _assemble_matrix(self, feature_dict: dict[str, np.ndarray], n_rows: int) -> np.ndarray:
        X = np.empty((n_rows, len(self.feature_cols)), dtype=np.float32)
        for j, col in enumerate(self.feature_cols):
            arr = feature_dict.get(col)
            if arr is not None:
                X[:, j] = arr
            else:
                X[:, j] = 0.0
        return X

    def predict(
        self,
        feature_dict: dict[str, np.ndarray],
        n_rows: int,
        eb_p_cancel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Return `(pmf_20, p_cancel, component_pmfs)` for `n_rows` active events."""
        X = self._assemble_matrix(feature_dict, n_rows)
        _clip_horizon_matrix_cols(X, self.feature_cols)

        raw_lgb = self.lgb_booster.predict(
            X,
            raw_score=True,
            num_iteration=self.lgb_best_iter,
            num_threads=self.n_threads,
            predict_disable_shape_check=True,
        )
        pmf_lgb = _softmax_temperature(raw_lgb, self.delay_temp)
        comp_pmfs: dict[str, np.ndarray] = {}
        if self.tier_name == "iter1":
            comp_pmfs["iter1"] = pmf_lgb
            pmf_out = pmf_lgb
        else:
            comp_pmfs["iter2_lgb"] = pmf_lgb
            if self.xgb_booster is not None:
                raw_xgb = self.xgb_booster.inplace_predict(
                    X, predict_type="margin", iteration_range=self.xgb_iter_range
                )
                t_b = float(self.blend_cfg.get("t_b", 1.0))
                b_alpha = float(self.blend_cfg.get("best_alpha", 0.5))
                b_mode = str(self.blend_cfg.get("best_mode", "prob_mix"))
                pmf_xgb = _softmax_temperature(raw_xgb, t_b)
                comp_pmfs["iter2_xgb"] = pmf_xgb
                if b_mode == "prob_mix":
                    pmf_out = b_alpha * pmf_lgb + (1.0 - b_alpha) * pmf_xgb
                    pmf_out /= np.maximum(pmf_out.sum(axis=1, keepdims=True), 1e-12)
                else:
                    lp = b_alpha * np.log(np.clip(pmf_lgb, 1e-12, 1.0)) + (1.0 - b_alpha) * np.log(
                        np.clip(pmf_xgb, 1e-12, 1.0)
                    )
                    pmf_out = _softmax_temperature(lp, 1.0)
                if not self.meta.get("mlp_used", False):
                    final_t = float(self.meta.get("final_temperature", 1.0))
                    if abs(final_t - 1.0) > 1e-6:
                        pmf_out = _softmax_temperature(np.log(np.clip(pmf_out, 1e-12, 1.0)), final_t)
                comp_pmfs["iter2_blend"] = pmf_out
            else:
                pmf_out = pmf_lgb
                if not self.meta.get("mlp_used", False):
                    final_t = float(self.meta.get("final_temperature", 1.0))
                    if abs(final_t - 1.0) > 1e-6:
                        pmf_out = _softmax_temperature(np.log(np.clip(pmf_out, 1e-12, 1.0)), final_t)
                comp_pmfs["iter2_blend"] = pmf_out

        if self.cb_cancel is not None:
            import pandas as pd

            cat_set = set(self.cat_cols)
            df_cb = pd.DataFrame(
                {
                    col: (
                        np.nan_to_num(X[:, j], nan=0.0).astype(np.int32)
                        if col in cat_set
                        else X[:, j]
                    )
                    for j, col in enumerate(self.feature_cols)
                }
            )
            p_can_raw = np.asarray(self.cb_cancel.predict_proba(df_cb, thread_count=self.n_threads)[:, 1], dtype=np.float64)
            p_can = _apply_cancel_calibrator(p_can_raw, self.cancel_cal)
        else:
            p_can = np.clip(eb_p_cancel.astype(np.float64), 1e-5, 0.99)

        return pmf_out, p_can, comp_pmfs


def _extract_moln_scaler_meta_np(scaler: dict[str, Any]) -> dict[str, Any]:
    """Convert HurdleMoLNNet's bundled scaler dictionary into pure NumPy metadata."""
    cat_cols = list(scaler.get("cat_cols") or ["cat_idx", "owner_idx", "tod_bucket"])
    cat_vocab = dict(scaler.get("cat_vocab") or {})
    cat_caps = np.array([int(cat_vocab.get(c, 16)) for c in cat_cols], dtype=np.int64)
    return {
        "num_cols": np.asarray(list(scaler["num_cols"]), dtype=str),
        "nullable_cols": np.asarray(list(scaler["nullable_cols"]), dtype=str),
        "cat_cols": np.asarray(cat_cols, dtype=str),
        "mean": np.asarray(scaler["mean"], dtype=np.float32).copy(),
        "std": np.asarray(scaler["std"], dtype=np.float32).copy(),
        "cat_caps": cat_caps,
    }


def build_moln_inputs_np(
    feature_dict: dict[str, np.ndarray],
    moln_scaler_meta: dict[str, Any],
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy builder matching `train_hurdle_moln.py:load_scaled_tabular_arrays` (zero torch import)."""
    num_cols = [str(c) for c in moln_scaler_meta["num_cols"]]
    mask_cols = [str(c) for c in moln_scaler_meta["nullable_cols"]]
    cat_cols = [str(c) for c in moln_scaler_meta["cat_cols"]]
    mean = np.asarray(moln_scaler_meta["mean"], dtype=np.float32)
    std = np.maximum(np.asarray(moln_scaler_meta["std"], dtype=np.float32), np.float32(1e-4))
    cat_caps = np.asarray(moln_scaler_meta["cat_caps"], dtype=np.int64)

    x_num = np.empty((n_rows, len(num_cols)), dtype=np.float32)
    x_mask = np.empty((n_rows, len(mask_cols)), dtype=np.float32)
    x_cat = np.empty((n_rows, len(cat_cols)), dtype=np.int64)

    mask_idx_map = {c: i for i, c in enumerate(mask_cols)}
    for j, col in enumerate(num_cols):
        raw = feature_dict.get(col)
        if raw is None:
            arr = np.full(
                n_rows,
                np.nan
                if (col.endswith("_age_min") or col.startswith("wx_") or col in ("d_ris_vel_per_h", "ris_fresh_x_obs"))
                else 0.0,
                dtype=np.float32,
            )
        else:
            arr = np.asarray(raw, dtype=np.float32)
        isnan = ~np.isfinite(arr)
        if col in mask_idx_map:
            x_mask[:, mask_idx_map[col]] = isnan.astype(np.float32)
        arr_clean = np.where(isnan, mean[j], arr)
        x_num[:, j] = np.clip((arr_clean - mean[j]) / std[j], np.float32(-10.0), np.float32(10.0))

    for j, col in enumerate(cat_cols):
        raw_c = feature_dict.get(col)
        arr_c = np.zeros(n_rows, dtype=np.int64) if raw_c is None else np.nan_to_num(raw_c, nan=0.0).astype(np.int64)
        cap = max(1, int(cat_caps[j]))
        x_cat[:, j] = np.clip(arr_c, 0, cap - 1)

    return x_num, x_mask, x_cat


class _HurdleMoLNTier:
    """Hurdle-MoLN inference tier (runs exclusively inside isolated PyTorch worker)."""

    def __init__(self, model_dir: Path, n_threads: int = 8) -> None:
        self.model_dir = model_dir
        self.n_threads = max(1, int(n_threads))
        self.model: Any = None
        self.device: Any = None
        self.scaler: dict[str, Any] | None = None
        self.platt_coef: float = 1.0
        self.platt_intercept: float = 0.0
        self.has_platt: bool = False
        self.shift_min: float = -1.0
        self.hurdle_pos: float = 0.0
        self._to_20bin_fn: Any = None

    def try_load(self) -> bool:
        ckpt_p = self.model_dir / "hurdle_moln_best.pt"
        if not ckpt_p.exists():
            return False
        try:
            import torch

            root_str = str(ROOT)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            try:
                from pipeline.models.train_hurdle_moln import (
                    DEFAULT_HURDLE_POS,
                    DEFAULT_SHIFT_MIN,
                    HurdleMoLNNet,
                    hurdle_moln_to_20bin_pmf,
                )
            except ImportError:
                from models.train_hurdle_moln import (
                    DEFAULT_HURDLE_POS,
                    DEFAULT_SHIFT_MIN,
                    HurdleMoLNNet,
                    hurdle_moln_to_20bin_pmf,
                )

            torch.set_num_threads(self.n_threads)
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            scaler = dict(ckpt["scaler"])
            m_args = dict(ckpt.get("args") or {})
            cat_cols = list(scaler["cat_cols"])
            cat_vocabs = [int(scaler["cat_vocab"][c]) for c in cat_cols]
            model = HurdleMoLNNet(
                n_num=len(scaler["num_cols"]),
                n_mask=len(scaler["nullable_cols"]),
                cat_vocabs=cat_vocabs,
                d_model=int(m_args.get("d_model", 256)),
                n_blocks=int(m_args.get("n_blocks", 4)),
                n_components=int(m_args.get("n_components", 3)),
                dropout=0.0,
            )
            model.load_state_dict(ckpt["state_dict"])
            use_mps = (
                os.environ.get("RTRP_GNN_DEVICE", "").lower() != "cpu"
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
            self.device = torch.device("mps" if use_mps else "cpu")
            model.to(self.device)
            model.eval()
            self.model = model
            self.scaler = scaler
            self._to_20bin_fn = hurdle_moln_to_20bin_pmf

            spec_p = self.model_dir / "moln_rtrp_v2_spec.json"
            if spec_p.exists():
                try:
                    spec = json.loads(spec_p.read_text(encoding="utf-8"))
                    self.shift_min = float(spec.get("shift_min", DEFAULT_SHIFT_MIN))
                    self.hurdle_pos = float(spec.get("hurdle_pos_min", DEFAULT_HURDLE_POS))
                except Exception:
                    self.shift_min = float(DEFAULT_SHIFT_MIN)
                    self.hurdle_pos = float(DEFAULT_HURDLE_POS)
            else:
                self.shift_min = float(DEFAULT_SHIFT_MIN)
                self.hurdle_pos = float(DEFAULT_HURDLE_POS)

            platt_p = self.model_dir / "cancel_platt.pkl"
            if platt_p.exists():
                with platt_p.open("rb") as f:
                    platt = pickle.load(f)
                self.platt_coef = float(np.asarray(platt.coef_).flat[0])
                self.platt_intercept = float(np.asarray(platt.intercept_).flat[0])
                self.has_platt = True
            return True
        except Exception as exc:
            log.warning("Failed to load HurdleMoLNNet from %s: %s", self.model_dir, exc)
            return False

    def predict(
        self,
        x_num: np.ndarray,
        x_mask: np.ndarray,
        x_cat: np.ndarray,
        batch_size: int = 16_384,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        n = len(x_num)
        pmf_out = np.empty((n, RTRP_NUM_BINS), dtype=np.float64)
        can_raw = np.empty(n, dtype=np.float64)
        dev = self.device
        with torch.no_grad():
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                xn = torch.from_numpy(x_num[s:e]).to(dev)
                xm = torch.from_numpy(x_mask[s:e]).to(dev)
                xc = torch.from_numpy(x_cat[s:e]).to(dev)
                out = self.model(xn, xm, xc)
                pmf_b = self._to_20bin_fn(
                    out["w0"],
                    out["w_mix"],
                    out["mu"],
                    out["sigma"],
                    shift=self.shift_min,
                    hurdle_pos=self.hurdle_pos,
                )
                pmf_out[s:e] = pmf_b.detach().cpu().numpy().astype(np.float64)
                can_raw[s:e] = out["cancel_logit"].detach().cpu().numpy().astype(np.float64)

        pmf_out = np.maximum(pmf_out, 1e-7)
        pmf_out /= np.maximum(pmf_out.sum(axis=1, keepdims=True), 1e-12)
        z_raw = np.clip(can_raw, -15.0, 15.0)
        if self.has_platt:
            p_can = np.clip(_sigmoid_np(self.platt_coef * z_raw + self.platt_intercept), 1e-6, 1.0 - 1e-6)
        else:
            p_can = np.clip(_sigmoid_np(z_raw), 1e-6, 1.0 - 1e-6)
        clgt = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float32)
        return pmf_out, clgt


class _SeqGnnTier:
    """SeqHetSTGATv2 inference tier (runs exclusively inside isolated PyTorch worker)."""

    def __init__(self, model_dir: Path, scaler: dict[str, Any], n_threads: int = 8) -> None:
        self.model_dir = model_dir
        self.scaler = scaler
        self.n_threads = max(1, int(n_threads))
        self.model: Any = None
        self.device: Any = None
        self.alpha_cancel: float = 0.25
        self._rewire_fn: Any = None
        self._to_20bin_fn: Any = None
        self._build_traj_fn: Any = None

    def try_load(self) -> bool:
        ckpt_p = self.model_dir / "seq_gnn_best.pt"
        if not ckpt_p.exists():
            return False
        try:
            import torch

            root_str = str(ROOT)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            try:
                from pipeline.models.train_hurdle_moln import hurdle_moln_to_20bin_pmf
                from pipeline.models.train_seq_gnn import (
                    SeqHetSTGATv2,
                    _rewire_moonshot_edges,
                    build_causal_traj_fallback_from_store,
                )
            except ImportError:
                from models.train_hurdle_moln import hurdle_moln_to_20bin_pmf
                from models.train_seq_gnn import (
                    SeqHetSTGATv2,
                    _rewire_moonshot_edges,
                    build_causal_traj_fallback_from_store,
                )

            torch.set_num_threads(self.n_threads)
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            s_args = dict(ckpt.get("args") or {})
            d_model = int(s_args.get("d_model", 192))
            model = SeqHetSTGATv2(
                n_num_features=len(self.scaler["num_cols"]),
                n_mask_features=len(self.scaler["nullable_cols"]),
                n_cat_vocab=len(self.scaler["cat_vocab"]),
                n_owner_vocab=len(self.scaler["owner_vocab"]),
                d_model=d_model,
                d_seq=int(s_args.get("d_seq", 64)),
                n_heads=int(s_args.get("n_heads", 6)),
                n_layers=int(s_args.get("n_layers", 4)),
                d_ff=d_model * 2,
                factor_dim=16,
                n_prior_extra=len(PRIOR_EXTRA_COLS),
                dropout=0.0,
                use_hurdle_moln_head=bool(s_args.get("hurdle_moln_head", True)),
            )
            model.load_state_dict(ckpt["state_dict"])
            use_mps = (
                os.environ.get("RTRP_GNN_DEVICE", "").lower() != "cpu"
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
            self.device = torch.device("mps" if use_mps else "cpu")
            model.to(self.device)
            model.eval()
            self.model = model
            self._rewire_fn = _rewire_moonshot_edges
            self._to_20bin_fn = hurdle_moln_to_20bin_pmf
            self._build_traj_fn = build_causal_traj_fallback_from_store

            # Load val-calibrated alpha_cancel from version-matching benchmarks*/seq_gnn_results.json if available
            p_name = self.model_dir.parent.name
            if p_name == "models_v7":
                res_cands = (
                    self.model_dir.parent.parent / "benchmarks_v7" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks_v6" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks_v5" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks" / "seq_gnn_results.json",
                )
            elif p_name == "models_v6":
                res_cands = (
                    self.model_dir.parent.parent / "benchmarks_v6" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks_v5" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks" / "seq_gnn_results.json",
                )
            elif p_name == "models_v5":
                res_cands = (
                    self.model_dir.parent.parent / "benchmarks_v5" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks" / "seq_gnn_results.json",
                )
            else:
                res_cands = (
                    self.model_dir.parent.parent / "benchmarks_v4" / "seq_gnn_results.json",
                    self.model_dir.parent.parent / "benchmarks" / "seq_gnn_results.json",
                )
            for res_cand in res_cands:
                if res_cand.exists():
                    try:
                        res_j = json.loads(res_cand.read_text(encoding="utf-8"))
                        cc = (res_j.get("val_metrics") or {}).get("cancel_calibration") or {}
                        if cc.get("selected_alpha_cancel") is not None:
                            self.alpha_cancel = float(cc["selected_alpha_cancel"])
                            break
                    except Exception:
                        pass
            return True
        except Exception as exc:
            log.warning("Failed to load SeqHetSTGATv2 from %s: %s", self.model_dir, exc)
            return False

    def predict_on_graph(
        self,
        graph_cpu: dict[str, Any],
        prior_logits_np: np.ndarray,
        prior_cancel_np: np.ndarray,
        prior_extra_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pmf_20, cancel_lgt, L_raw)` matching `train_seq_gnn.py`."""
        import torch
        import torch.nn.functional as F

        class _StoreWrap:
            def __init__(self, x_num_t: Any) -> None:
                self.x_num = x_num_t

        traj_cpu = self._build_traj_fn(_StoreWrap(graph_cpu["x_num"]), list(self.scaler["num_cols"]))
        ei_rw, ea_rw = self._rewire_fn(
            {
                "x_num": graph_cpu["x_num"],
                "edge_index": graph_cpu["edge_index_dict"],
                "edge_attr": graph_cpu["edge_attr_dict"],
            }
        )

        dev = self.device
        with torch.no_grad():
            x_num = graph_cpu["x_num"].to(dev)
            x_mask = graph_cpu["x_mask"].to(dev)
            x_cat = graph_cpu["x_cat"].to(dev)
            h_in = graph_cpu["h_arr_min"].to(dev)
            traj_d = traj_cpu.to(dev)
            ei_d = {k: v.to(dev) for k, v in ei_rw.items()}
            ea_d = {k: v.to(dev) for k, v in ea_rw.items()}
            p_lgt_t = torch.from_numpy(prior_logits_np).to(dev)
            p_can_t = torch.from_numpy(prior_cancel_np).to(dev)
            p_ext_t = torch.from_numpy(prior_extra_np).to(dev)

            out = self.model(
                x_num,
                x_mask,
                x_cat,
                h_in,
                traj_d,
                ei_d,
                ea_d,
                prior_logits=p_lgt_t,
                prior_logit_cancel=p_can_t,
                prior_extra=p_ext_t,
            )
            moln_10: np.ndarray | None = None
            if self.model.use_hurdle_moln_head:
                pmf_m = self._to_20bin_fn(
                    out["moln_w0"], out["moln_w_mix"], out["moln_mu"], out["moln_sigma"]
                )
                lgt_t = 0.7 * F.log_softmax(out["logits"].float(), dim=-1) + 0.3 * torch.log(pmf_m.clamp(min=1e-7))
                if int(out["moln_w_mix"].shape[-1]) == 3:
                    moln_10 = torch.cat(
                        [
                            out["moln_w0"].float().unsqueeze(-1),
                            out["moln_w_mix"].float(),
                            out["moln_mu"].float(),
                            out["moln_sigma"].float(),
                        ],
                        dim=-1,
                    ).detach().cpu().numpy().astype(np.float32)
            else:
                lgt_t = out["logits"].float()
            lgt_np = lgt_t.detach().cpu().numpy().astype(np.float64)
            seq_lcan = out["cancel_logit"].detach().cpu().numpy().astype(np.float64)
            L_raw = out["L"].detach().cpu().numpy().astype(np.float64)

        lp = _log_softmax_np(lgt_np)
        pmf_seq = np.exp(lp)
        pmf_seq /= np.maximum(pmf_seq.sum(axis=1, keepdims=True), 1e-12)
        p_can = np.clip(
            _sigmoid_np((1.0 - self.alpha_cancel) * prior_cancel_np.astype(np.float64) + self.alpha_cancel * seq_lcan),
            1e-6,
            1.0 - 1e-6,
        )
        clgt_seq = np.clip(_logit_np(p_can), -15.0, 15.0).astype(np.float32)
        self.last_moln_10 = moln_10
        return pmf_seq, clgt_seq, L_raw


class _GnnWorkerClient:
    """Isolated subprocess client running PyTorch HetSTGATv2 (`iter7` & `iter9`), `SeqHetSTGATv2`, and `HurdleMoLNNet`.

    Keeps `torch` (`torch/lib/libomp.dylib`) completely out of the parent GBDT
    (`lightgbm`/`xgboost`/`catboost`) process so dual-libomp OpenMP deadlocks on macOS
    are structurally impossible.
    """

    def __init__(
        self,
        models_dir: Path,
        scaler_path: Path,
        n_threads: int = 8,
        v2_models_dir: Path | None = None,
        v2_scaler_path: Path | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.scaler_path = scaler_path
        self.v2_models_dir = v2_models_dir
        self.v2_scaler_path = v2_scaler_path
        self.n_threads = max(1, int(n_threads))
        self._proc: subprocess.Popen[str] | None = None
        self._ipc_dir: tempfile.TemporaryDirectory[str] | None = None
        self._seq: int = 0
        self.has_iter7: bool = False
        self.has_iter9: bool = False
        self.has_hurdle_moln: bool = False
        self.has_seq_gnn: bool = False
        self.has_v2_iter7: bool = False
        self.has_v2_iter9: bool = False
        self.scaler_meta: dict[str, Any] | None = None
        self.moln_scaler_meta: dict[str, Any] | None = None
        self.v2_scaler_meta: dict[str, Any] | None = None
        self._ipc_lock = threading.Lock()
        self._closed: bool = False
        atexit.register(self.close)

    def start(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return self.has_iter7
        self.close()
        self._closed = False
        self._ipc_dir = tempfile.TemporaryDirectory(prefix="rtrp_gnn_ipc_")
        ipc_path = Path(self._ipc_dir.name)
        scaler_npz = ipc_path / "scaler_meta.npz"
        moln_scaler_npz = ipc_path / "moln_scaler_meta.npz"
        v2_scaler_npz = ipc_path / "v2_scaler_meta.npz"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--gnn-worker",
            "--models-dir",
            str(self.models_dir),
            "--scaler-path",
            str(self.scaler_path),
            "--scaler-npz-out",
            str(scaler_npz),
            "--moln-scaler-npz-out",
            str(moln_scaler_npz),
            "--threads",
            str(self.n_threads),
        ]
        if self.v2_models_dir is not None and self.v2_scaler_path is not None:
            cmd.extend(
                [
                    "--v2-models-dir",
                    str(self.v2_models_dir),
                    "--v2-scaler-path",
                    str(self.v2_scaler_path),
                    "--v2-scaler-npz-out",
                    str(v2_scaler_npz),
                ]
            )
        env = os.environ.copy()
        env.pop("KMP_DUPLICATE_LIB_OK", None)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                bufsize=1,
                env=env,
            )
            assert self._proc.stdout is not None
            ready_line = self._proc.stdout.readline()
            if not ready_line:
                log.warning("GNN worker exited before sending ready handshake")
                self.close()
                return False
            info = json.loads(ready_line)
            if not info.get("ready"):
                log.warning("GNN worker failed to initialize: %s", info)
                self.close()
                return False
            self.has_iter7 = bool(info.get("has_iter7", False))
            self.has_iter9 = bool(info.get("has_iter9", False))
            self.has_hurdle_moln = bool(info.get("has_hurdle_moln", False))
            self.has_seq_gnn = bool(info.get("has_seq_gnn", False))
            self.has_v2_iter7 = bool(info.get("has_v2_iter7", False))
            self.has_v2_iter9 = bool(info.get("has_v2_iter9", False))
            if not self.has_iter7 or not scaler_npz.exists():
                self.close()
                return False
            with np.load(scaler_npz, allow_pickle=False) as z:
                self.scaler_meta = {k: z[k].copy() for k in z.files}
            scaler_npz.unlink(missing_ok=True)
            if self.has_hurdle_moln and moln_scaler_npz.exists():
                with np.load(moln_scaler_npz, allow_pickle=False) as zm:
                    self.moln_scaler_meta = {k: zm[k].copy() for k in zm.files}
                moln_scaler_npz.unlink(missing_ok=True)
            if v2_scaler_npz.exists():
                with np.load(v2_scaler_npz, allow_pickle=False) as z2:
                    self.v2_scaler_meta = {k: z2[k].copy() for k in z2.files}
                v2_scaler_npz.unlink(missing_ok=True)
            return True
        except Exception as exc:
            log.warning("Failed to start isolated GNN worker: %s", exc)
            self.close()
            return False

    def predict(
        self,
        graph_np: dict[str, Any],
        prior_lgt: np.ndarray,
        prior_lcan: np.ndarray,
        prior_ext: np.ndarray,
        h_arr: np.ndarray,
        is_reg: np.ndarray,
        use_iter9: bool,
        version: str = "primary",
        moln_inputs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        use_seq_gnn: bool = True,
    ) -> dict[str, np.ndarray]:
        with self._ipc_lock:
            if self._proc is None or self._proc.poll() is not None:
                if not self.start():
                    raise RuntimeError("Isolated GNN worker failed to start")
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            assert self._ipc_dir is not None

            self._seq += 1
            ipc_path = Path(self._ipc_dir.name)
            in_npz = ipc_path / f"in_{self._seq}.npz"
            out_npz = ipc_path / f"out_{self._seq}.npz"
            ver = "v2" if version == "v2" else "primary"
            has_9 = self.has_v2_iter9 if ver == "v2" else self.has_iter9
            use_moln = bool(ver == "primary" and self.has_hurdle_moln and moln_inputs is not None)
            use_seq = bool(ver == "primary" and self.has_seq_gnn and use_seq_gnn)

            ei = graph_np["edge_index_dict"]
            ea = graph_np["edge_attr_dict"]
            try:
                save_kw: dict[str, Any] = {
                    "x_num": graph_np["x_num"],
                    "x_mask": graph_np["x_mask"],
                    "x_cat": graph_np["x_cat"],
                    "h_arr_min": graph_np["h_arr_min"],
                    "ei_trip": ei["trip_next"],
                    "ea_trip": ea["trip_next"],
                    "ei_um": ei["umlauf"],
                    "ea_um": ea["umlauf"],
                    "ei_ov": ei["overtaking_conflict"],
                    "ea_ov": ea["overtaking_conflict"],
                    "ei_hub": ei["hub_window"],
                    "ea_hub": ea["hub_window"],
                    "prior_lgt": prior_lgt,
                    "prior_lcan": prior_lcan,
                    "prior_ext": prior_ext,
                    "h_arr": h_arr,
                    "is_reg": is_reg,
                }
                if use_moln and moln_inputs is not None:
                    save_kw["moln_x_num"] = moln_inputs[0]
                    save_kw["moln_x_mask"] = moln_inputs[1]
                    save_kw["moln_x_cat"] = moln_inputs[2]
                np.savez(in_npz, **save_kw)
                req = json.dumps(
                    {
                        "cmd": "predict",
                        "version": ver,
                        "in_npz": str(in_npz),
                        "out_npz": str(out_npz),
                        "use_iter9": bool(use_iter9 and has_9),
                        "use_hurdle_moln": use_moln,
                        "use_seq_gnn": use_seq,
                    }
                )
                self._proc.stdin.write(req + "\n")
                self._proc.stdin.flush()
                resp_line = self._proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError("Isolated GNN worker closed stdout unexpectedly during predict")
                resp = json.loads(resp_line)
                if not resp.get("ok"):
                    raise RuntimeError(f"Isolated GNN worker error: {resp.get('error', 'unknown')}")
                with np.load(out_npz, allow_pickle=False) as z:
                    return {k: z[k].copy() for k in z.files}
            finally:
                in_npz.unlink(missing_ok=True)
                out_npz.unlink(missing_ok=True)

    def predict_moln(
        self,
        moln_inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Fast row-wise HurdleMoLNNet-only subset prediction (<20ms on MPS)."""
        if not self.has_hurdle_moln:
            return {}
        with self._ipc_lock:
            if self._proc is None or self._proc.poll() is not None:
                if not self.start():
                    raise RuntimeError("Isolated GNN worker failed to start")
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            assert self._ipc_dir is not None
            self._seq += 1
            ipc_path = Path(self._ipc_dir.name)
            in_npz = ipc_path / f"in_moln_{self._seq}.npz"
            out_npz = ipc_path / f"out_moln_{self._seq}.npz"
            try:
                np.savez(
                    in_npz,
                    moln_x_num=moln_inputs[0],
                    moln_x_mask=moln_inputs[1],
                    moln_x_cat=moln_inputs[2],
                )
                req = json.dumps(
                    {
                        "cmd": "predict_moln",
                        "in_npz": str(in_npz),
                        "out_npz": str(out_npz),
                    }
                )
                self._proc.stdin.write(req + "\n")
                self._proc.stdin.flush()
                resp_line = self._proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError("Isolated GNN worker closed stdout unexpectedly during predict_moln")
                resp = json.loads(resp_line)
                if not resp.get("ok"):
                    raise RuntimeError(f"Isolated GNN worker error: {resp.get('error', 'unknown')}")
                with np.load(out_npz, allow_pickle=False) as z:
                    return {k: z[k].copy() for k in z.files}
            finally:
                in_npz.unlink(missing_ok=True)
                out_npz.unlink(missing_ok=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.write('{"cmd": "quit"}\n')
                            proc.stdin.flush()
                            proc.stdin.close()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=1.0)
            except Exception:
                pass
        if self._ipc_dir is not None:
            try:
                self._ipc_dir.cleanup()
            except Exception:
                pass
            self._ipc_dir = None


def _run_gnn_worker(
    models_dir: Path,
    scaler_path: Path,
    scaler_npz_out: Path,
    n_threads: int = 8,
    v2_models_dir: Path | None = None,
    v2_scaler_path: Path | None = None,
    v2_scaler_npz_out: Path | None = None,
    moln_scaler_npz_out: Path | None = None,
) -> None:
    """Subprocess entrypoint that loads PyTorch + HetSTGATv2 (`iter7`, `iter9`), `SeqHetSTGATv2`, and `HurdleMoLNNet` exclusively."""
    # Ensure stdout stays strictly reserved for JSON protocol lines; logs go to stderr.
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] gnn_worker: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    try:
        import torch

        torch.set_num_threads(max(1, int(n_threads)))
        if not scaler_path.exists():
            print(json.dumps({"ready": False, "error": f"Missing scaler {scaler_path}"}), flush=True)
            return

        def _load_ver(
            m_dir: Path, s_path: Path, out_npz: Path
        ) -> tuple[bool, bool, _HetStGatTier | None, _HetStGatTier | None, dict[str, Any] | None]:
            sc = torch.load(s_path, map_location="cpu", weights_only=False)
            np.savez(out_npz, **_extract_scaler_meta_np(sc))
            t7_m = _HetStGatTier("iter7", m_dir / "iter7", sc, n_threads=n_threads)
            h7 = t7_m.try_load()
            t9_m: _HetStGatTier | None = None
            h9 = False
            if h7 and (
                (m_dir / "iter9_ens" / "ensemble_config.json").exists()
                or (m_dir / "iter9" / "iter9_best_ema.pt").exists()
            ):
                cand9 = _HetStGatTier("iter9", m_dir / "iter9", sc, n_threads=n_threads)
                if cand9.try_load():
                    t9_m = cand9
                    h9 = True
            return h7, h9, (t7_m if h7 else None), t9_m, sc

        has_iter7, has_iter9, t7, t9, primary_sc = _load_ver(models_dir, scaler_path, scaler_npz_out)
        runners: dict[str, tuple[_HetStGatTier, _HetStGatTier | None]] = {}
        if t7 is not None:
            runners["primary"] = (t7, t9)

        moln_tier: _HurdleMoLNTier | None = None
        has_hurdle_moln = False
        if (models_dir / "hurdle_moln" / "hurdle_moln_best.pt").exists():
            cand_m = _HurdleMoLNTier(models_dir / "hurdle_moln", n_threads=n_threads)
            if cand_m.try_load() and cand_m.scaler is not None:
                moln_tier = cand_m
                has_hurdle_moln = True
                if moln_scaler_npz_out is not None:
                    np.savez(moln_scaler_npz_out, **_extract_moln_scaler_meta_np(cand_m.scaler))

        seq_tier: _SeqGnnTier | None = None
        has_seq_gnn = False
        if primary_sc is not None and (models_dir / "seq_gnn" / "seq_gnn_best.pt").exists():
            cand_s = _SeqGnnTier(models_dir / "seq_gnn", primary_sc, n_threads=n_threads)
            if cand_s.try_load():
                seq_tier = cand_s
                has_seq_gnn = True

        has_v2_iter7 = False
        has_v2_iter9 = False
        if (
            v2_models_dir is not None
            and v2_scaler_path is not None
            and v2_scaler_npz_out is not None
            and v2_scaler_path.exists()
            and (v2_models_dir / "iter7" / "iter7_best_ema.pt").exists()
        ):
            has_v2_iter7, has_v2_iter9, v2_t7, v2_t9, _ = _load_ver(v2_models_dir, v2_scaler_path, v2_scaler_npz_out)
            if v2_t7 is not None:
                runners["v2"] = (v2_t7, v2_t9)

        print(
            json.dumps(
                {
                    "ready": True,
                    "has_iter7": has_iter7,
                    "has_iter9": has_iter9,
                    "has_hurdle_moln": has_hurdle_moln,
                    "has_seq_gnn": has_seq_gnn,
                    "has_v2_iter7": has_v2_iter7,
                    "has_v2_iter9": has_v2_iter9,
                }
            ),
            flush=True,
        )
        if not has_iter7:
            return

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"invalid json: {exc}"}), flush=True)
                continue
            cmd = msg.get("cmd")
            if cmd == "quit":
                break
            if cmd == "predict":
                try:
                    ver = str(msg.get("version") or "primary")
                    if ver not in runners:
                        raise RuntimeError(f"Requested GNN version {ver!r} not loaded")
                    rt7, rt9 = runners[ver]
                    in_npz = Path(msg["in_npz"])
                    out_npz = Path(msg["out_npz"])
                    use_iter9 = bool(msg.get("use_iter9", False))
                    use_moln = bool(msg.get("use_hurdle_moln", False))
                    use_seq = bool(msg.get("use_seq_gnn", False))
                    with np.load(in_npz, allow_pickle=False) as z:
                        graph_cpu = {
                            "x_num": torch.from_numpy(z["x_num"].copy()),
                            "x_mask": torch.from_numpy(z["x_mask"].copy()),
                            "x_cat": torch.from_numpy(z["x_cat"].copy()),
                            "h_arr_min": torch.from_numpy(z["h_arr_min"].copy()),
                            "edge_index_dict": {
                                "trip_next": torch.from_numpy(z["ei_trip"].copy()),
                                "umlauf": torch.from_numpy(z["ei_um"].copy()),
                                "overtaking_conflict": torch.from_numpy(z["ei_ov"].copy()),
                                "hub_window": torch.from_numpy(z["ei_hub"].copy()),
                            },
                            "edge_attr_dict": {
                                "trip_next": torch.from_numpy(z["ea_trip"].copy()),
                                "umlauf": torch.from_numpy(z["ea_um"].copy()),
                                "overtaking_conflict": torch.from_numpy(z["ea_ov"].copy()),
                                "hub_window": torch.from_numpy(z["ea_hub"].copy()),
                            },
                        }
                        prior_lgt = z["prior_lgt"].copy()
                        prior_lcan = z["prior_lcan"].copy()
                        prior_ext = z["prior_ext"].copy()
                        h_arr = z["h_arr"].copy()
                        is_reg = z["is_reg"].copy()
                        moln_x = (
                            (z["moln_x_num"].copy(), z["moln_x_mask"].copy(), z["moln_x_cat"].copy())
                            if ("moln_x_num" in z.files)
                            else None
                        )

                    p7, c7, lp7, clgt7, L7_raw = rt7.predict_on_graph(
                        graph_cpu, prior_lgt, prior_lcan, prior_ext, h_arr, is_reg
                    )
                    out_arrays: dict[str, np.ndarray] = {
                        "p7": p7,
                        "c7": c7,
                        "lp7": lp7,
                        "clgt7": clgt7,
                        "L7_raw": L7_raw,
                    }
                    if use_iter9 and rt9 is not None:
                        p9, c9, lp9, clgt9, L9_raw = rt9.predict_on_graph(
                            graph_cpu, prior_lgt, prior_lcan, prior_ext, h_arr, is_reg
                        )
                        out_arrays.update(
                            {
                                "p9": p9,
                                "c9": c9,
                                "lp9": lp9,
                                "clgt9": clgt9,
                                "L9_raw": L9_raw,
                            }
                        )
                    if ver == "primary" and use_moln and moln_tier is not None and moln_x is not None:
                        p_moln, clgt_moln = moln_tier.predict(moln_x[0], moln_x[1], moln_x[2])
                        out_arrays["p_moln"] = p_moln
                        out_arrays["clgt_moln"] = clgt_moln
                    if ver == "primary" and use_seq and seq_tier is not None:
                        p_seq, clgt_seq, L_seq = seq_tier.predict_on_graph(
                            graph_cpu, prior_lgt, prior_lcan, prior_ext
                        )
                        out_arrays["p_seq"] = p_seq
                        out_arrays["clgt_seq"] = clgt_seq
                        out_arrays["L_seq"] = L_seq
                        seq_m10 = getattr(seq_tier, "last_moln_10", None)
                        if seq_m10 is not None:
                            out_arrays["seq_moln_10"] = seq_m10
                    np.savez(out_npz, **out_arrays)
                    print(json.dumps({"ok": True}), flush=True)
                except Exception as exc:
                    print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
            elif cmd == "predict_moln":
                try:
                    in_npz = Path(msg["in_npz"])
                    out_npz = Path(msg["out_npz"])
                    if moln_tier is None:
                        raise RuntimeError("HurdleMoLNNet not loaded in gnn_worker")
                    with np.load(in_npz, allow_pickle=False) as z:
                        mx_n = z["moln_x_num"].copy()
                        mx_m = z["moln_x_mask"].copy()
                        mx_c = z["moln_x_cat"].copy()
                    p_moln, clgt_moln = moln_tier.predict(mx_n, mx_m, mx_c)
                    np.savez(out_npz, p_moln=p_moln, clgt_moln=clgt_moln)
                    print(json.dumps({"ok": True}), flush=True)
                except Exception as exc:
                    print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
            else:
                print(json.dumps({"ok": False, "error": f"unknown cmd: {cmd}"}), flush=True)
    except Exception as exc:
        print(json.dumps({"ready": False, "error": str(exc)}), flush=True)


class LiveModelEngine:
    """Auto-detects and runs highest available tier:
    `iter9_ens` -> `iter8` -> `iter5` -> `iter4` -> `iter2` -> `iter1` -> `eb_fallback`.
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        n_threads: int = 8,
        scaler_path: Path | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.n_threads = n_threads
        if scaler_path is not None:
            self.scaler_path = scaler_path
        elif models_dir == MODELS_V7_DIR or models_dir.name == "models_v7":
            self.scaler_path = GNN_CACHE_V7_DIR / "scaler_stats.pt"
        elif models_dir == MODELS_V6_DIR or models_dir.name == "models_v6":
            self.scaler_path = GNN_CACHE_V6_DIR / "scaler_stats.pt"
        elif models_dir == MODELS_V5_DIR or models_dir.name == "models_v5":
            self.scaler_path = GNN_CACHE_V5_DIR / "scaler_stats.pt"
        elif models_dir == MODELS_V4_DIR or models_dir.name == "models_v4":
            self.scaler_path = GNN_CACHE_V4_DIR / "scaler_stats.pt"
        elif models_dir == MODELS_V3_DIR or models_dir.name == "models_v3":
            self.scaler_path = GNN_CACHE_V3_DIR / "scaler_stats.pt"
        else:
            self.scaler_path = GNN_CACHE_V2_DIR / "scaler_stats.pt"
        self.active_tier: str = "eb_fallback"
        self.is_v7: bool = bool(
            models_dir == MODELS_V7_DIR
            or models_dir.name == "models_v7"
            or self.scaler_path.parent.name == "gnn_cache_v7"
        )
        self.is_v6: bool = bool(
            self.is_v7
            or models_dir == MODELS_V6_DIR
            or models_dir.name == "models_v6"
            or self.scaler_path.parent.name == "gnn_cache_v6"
        )
        self.is_v5: bool = bool(
            self.is_v6
            or models_dir == MODELS_V5_DIR
            or models_dir.name == "models_v5"
            or self.scaler_path.parent.name == "gnn_cache_v5"
        )
        self.is_v4: bool = bool(
            self.is_v5
            or models_dir == MODELS_V4_DIR
            or models_dir.name == "models_v4"
            or (models_dir / "hurdle_moln" / "hurdle_moln_best.pt").exists()
        )
        self.schema_version: str = "5.0" if self.is_v5 else ("4.0" if self.is_v4 else "2.0")
        self.tier1: _SingleGbdtTier | None = None
        self.tier2: _SingleGbdtTier | None = None
        self.iter4_cfg: dict[str, Any] | None = None
        self.iter4_pit_knots: dict[int, np.ndarray] = {}
        self.iter4_apply_pit: bool = False
        self.iter4_cancel_stacker: dict[str, Any] | None = None

        self.scaler: dict[str, Any] | None = None
        self.moln_scaler: dict[str, Any] | None = None
        self.tier5: _Iter5Tier | None = None
        self.tier6: _Iter6Tier | None = None
        self.gnn_worker: _GnnWorkerClient | None = None
        self.has_iter7: bool = False
        self.has_iter9: bool = False
        self.has_hurdle_moln: bool = False
        self.has_seq_gnn: bool = False
        self.iter8_cfg: dict[str, Any] | None = None
        self.iter8_cancel_stacker: dict[str, Any] | None = None
        self.iter9_ens_cfg: dict[str, Any] | None = None
        self.iter9_ens_cancel_stacker: dict[str, Any] | None = None

        # Optional cross-version Exp 1 v2 + v3 regime-weighted blend state
        self.exp1_blend_cfg: dict[str, Any] | None = None
        self.v2_scaler: dict[str, Any] | None = None
        self.v2_tier5: _Iter5Tier | None = None
        self.v2_tier6: _Iter6Tier | None = None
        self.v2_iter9_cfg: dict[str, Any] | None = None
        self.v2_iter9_cancel_stacker: dict[str, Any] | None = None
        self.has_v2_blend: bool = False

        self.copula_alpha: float = 1.0
        self.copula_nu: int = 0
        self.last_factor_L: np.ndarray | None = None
        self._last_gnn_out: dict[str, np.ndarray] | None = None
        self._last_v2_gnn_out: dict[str, np.ndarray] | None = None
        self._last_n_rows: int = 0
        self._loaded = False

    def close(self) -> None:
        if self.gnn_worker is not None:
            self.gnn_worker.close()
            self.gnn_worker = None

    def load(self) -> str:
        if self._loaded:
            return self.active_tier
        self._loaded = True

        cfg9_p = self.models_dir / "iter9_ens" / "ensemble_config.json"
        cfg8_p = self.models_dir / "iter8" / "ensemble_config.json"
        exp1_p = self.models_dir / "iter9_ens" / "exp1_v2v3_blend.json"
        has_v2_gnn_ens = cfg9_p.exists() or cfg8_p.exists()
        gbdt_threads = max(1, int(self.n_threads))

        # Check whether Exp 1 v2 + v3 blend is configured and needs v2 artifacts
        is_v7_dir = (
            self.is_v7
            or self.models_dir == MODELS_V7_DIR
            or self.models_dir.name == "models_v7"
            or self.scaler_path.parent.name == "gnn_cache_v7"
        )
        self.is_v7 = bool(is_v7_dir)
        is_v6_dir = (
            self.is_v6
            or is_v7_dir
            or self.models_dir == MODELS_V6_DIR
            or self.models_dir.name == "models_v6"
            or self.scaler_path.parent.name == "gnn_cache_v6"
        )
        self.is_v6 = bool(is_v6_dir)
        is_v5_dir = (
            self.is_v5
            or is_v6_dir
            or self.models_dir == MODELS_V5_DIR
            or self.models_dir.name == "models_v5"
            or self.scaler_path.parent.name == "gnn_cache_v5"
        )
        self.is_v5 = bool(is_v5_dir)
        is_v3_dir = self.models_dir == MODELS_V3_DIR or self.models_dir.name == "models_v3"
        is_v4_dir = (
            self.is_v5
            or self.models_dir == MODELS_V4_DIR
            or self.models_dir.name == "models_v4"
            or (self.models_dir / "hurdle_moln" / "hurdle_moln_best.pt").exists()
        )
        self.is_v4 = bool(is_v4_dir)
        v2_cfg_p = MODELS_DIR / "iter9_ens" / "ensemble_config.json"
        v2_scaler_p = GNN_CACHE_V2_DIR / "scaler_stats.pt"
        cand_exp1_cfg: dict[str, Any] | None = None
        need_v2_blend = False
        if is_v3_dir and cfg9_p.exists() and exp1_p.exists() and v2_cfg_p.exists() and v2_scaler_p.exists():
            try:
                with exp1_p.open("r", encoding="utf-8") as f:
                    cand_exp1_cfg = json.load(f)
                w_d_maps = list((cand_exp1_cfg.get("weights_by_bucket") or {}).values()) + list(
                    (cand_exp1_cfg.get("weights_by_regime") or {}).values()
                )
                need_v2_d = any(float(m.get("v2", 0.0)) > 1e-6 for m in w_d_maps)
                need_v2_c = float((cand_exp1_cfg.get("cancel_blend") or {}).get("w_v2", 0.0)) > 1e-6
                need_v2_l = float((cand_exp1_cfg.get("copula_factor_source") or {}).get("w_v2_L", 0.0)) > 1e-6
                need_v2_blend = bool(need_v2_d or need_v2_c or need_v2_l)
            except Exception as exc:
                log.warning("Failed to parse exp1_v2v3_blend.json (%s): %s", exp1_p, exc)
                cand_exp1_cfg = None
                need_v2_blend = False

        # Peek at superensemble cancel stackers so we skip loading/running unused iter2 CatBoost cancel
        need_tier2_cancel_cb = True
        if cfg9_p.exists():
            cs9_peek = self.models_dir / "iter9_ens" / "cancel_stacker.pkl"
            if cs9_peek.exists():
                try:
                    with cs9_peek.open("rb") as f:
                        cs9_obj = pickle.load(f)
                    comps_p = list(cs9_obj.get("active_components") or [])
                    if comps_p and "iter2" not in comps_p:
                        need_tier2_cancel_cb = False
                except Exception:
                    pass
        if need_v2_blend and not need_tier2_cancel_cb:
            v2_cs9_peek = MODELS_DIR / "iter9_ens" / "cancel_stacker.pkl"
            if v2_cs9_peek.exists():
                try:
                    with v2_cs9_peek.open("rb") as f:
                        v2_cs9_obj = pickle.load(f)
                    v2_comps_p = list(v2_cs9_obj.get("active_components") or [])
                    if v2_comps_p and "iter2" in v2_comps_p:
                        need_tier2_cancel_cb = True
                except Exception:
                    need_tier2_cancel_cb = True

        # Spawn isolated PyTorch GNN worker subprocess when GNN artifacts exist
        # so torch and lightgbm/xgboost/catboost NEVER share the same process.
        if (has_v2_gnn_ens or is_v5_dir) and self.scaler_path.exists() and (self.models_dir / "iter7" / "iter7_best_ema.pt").exists():
            worker = _GnnWorkerClient(
                self.models_dir,
                self.scaler_path,
                n_threads=self.n_threads,
                v2_models_dir=(MODELS_DIR if need_v2_blend else None),
                v2_scaler_path=(v2_scaler_p if need_v2_blend else None),
            )
            if worker.start():
                self.gnn_worker = worker
                self.scaler = worker.scaler_meta
                self.moln_scaler = worker.moln_scaler_meta
                self.v2_scaler = worker.v2_scaler_meta
                self.has_iter7 = worker.has_iter7
                self.has_iter9 = worker.has_iter9
                self.has_hurdle_moln = worker.has_hurdle_moln
                self.has_seq_gnn = worker.has_seq_gnn
            else:
                worker.close()

        # Load base v1/v2 tabular tiers in parent process (zero torch imports here)
        tl_cache_pref: Path | None = None
        if is_v7_dir and (DEFAULT_TL2CGEN_V7_DIR / "tl2cgen_manifest.json").exists():
            tl_cache_pref = DEFAULT_TL2CGEN_V7_DIR
        elif is_v6_dir and (DEFAULT_TL2CGEN_V6_DIR / "tl2cgen_manifest.json").exists():
            tl_cache_pref = DEFAULT_TL2CGEN_V6_DIR
        elif is_v5_dir and (DEFAULT_TL2CGEN_V5_DIR / "tl2cgen_manifest.json").exists():
            tl_cache_pref = DEFAULT_TL2CGEN_V5_DIR
        elif is_v4_dir and (DEFAULT_TL2CGEN_V4_DIR / "tl2cgen_manifest.json").exists():
            tl_cache_pref = DEFAULT_TL2CGEN_V4_DIR
        tl_manifest = _load_tl2cgen_manifest(cache_dir=tl_cache_pref)
        if is_v5_dir and tl_cache_pref in (DEFAULT_TL2CGEN_V7_DIR, DEFAULT_TL2CGEN_V6_DIR, DEFAULT_TL2CGEN_V5_DIR):
            for extra_cache in (DEFAULT_TL2CGEN_V6_DIR, DEFAULT_TL2CGEN_V5_DIR, DEFAULT_TL2CGEN_V4_DIR, DEFAULT_TL2CGEN_DIR):
                if extra_cache != tl_cache_pref and (extra_cache / "tl2cgen_manifest.json").exists():
                    for sp_k, sp_v in _load_tl2cgen_manifest(cache_dir=extra_cache).items():
                        tl_manifest.setdefault(sp_k, sp_v)
        t2_dir = self.models_dir / "iter2"
        if not t2_dir.exists() and (is_v3_dir or is_v4_dir) and (MODELS_DIR / "iter2").exists():
            t2_dir = MODELS_DIR / "iter2"
        t2 = _SingleGbdtTier("iter2", t2_dir, n_threads=gbdt_threads, load_cancel_cb=need_tier2_cancel_cb)
        if t2.try_load(tl_manifest=tl_manifest):
            self.tier2 = t2

        t1 = _SingleGbdtTier("iter1", self.models_dir / "iter1", n_threads=gbdt_threads)
        if t1.try_load(tl_manifest=tl_manifest):
            self.tier1 = t1

        # Load primary tabular tiers: iter5, iter6
        t5 = _Iter5Tier(self.models_dir / "iter5", n_threads=gbdt_threads)
        if t5.try_load(tl_manifest=tl_manifest):
            self.tier5 = t5

        if (has_v2_gnn_ens or is_v5_dir) and self.tier5 is not None:
            t6 = _Iter6Tier(self.models_dir / "iter6", n_threads=gbdt_threads)
            if t6.try_load(tl_manifest=tl_manifest):
                self.tier6 = t6

        # Try iter9_ens first
        if (
            cfg9_p.exists()
            and self.tier5 is not None
            and self.tier6 is not None
            and self.has_iter7
            and self.has_iter9
        ):
            try:
                with cfg9_p.open("r", encoding="utf-8") as f:
                    self.iter9_ens_cfg = json.load(f)
                cs9 = self.models_dir / "iter9_ens" / "cancel_stacker.pkl"
                if cs9.exists():
                    with cs9.open("rb") as f:
                        self.iter9_ens_cancel_stacker = pickle.load(f)
                self.active_tier = "iter9_ens"
            except Exception as exc:
                log.warning("Failed to load iter9_ens: %s", exc)
                self.iter9_ens_cfg = None

        # Wire Exp 1 v2 + v3 cross-version blend when primary iter9_ens & v2 artifacts are available
        if (
            self.active_tier == "iter9_ens"
            and need_v2_blend
            and cand_exp1_cfg is not None
            and self.gnn_worker is not None
            and self.gnn_worker.has_v2_iter7
            and self.gnn_worker.has_v2_iter9
            and self.v2_scaler is not None
        ):
            try:
                v2_t5 = _Iter5Tier(MODELS_DIR / "iter5", n_threads=gbdt_threads)
                v2_t6 = _Iter6Tier(MODELS_DIR / "iter6", n_threads=gbdt_threads)
                if v2_t5.try_load(tl_manifest=tl_manifest) and v2_t6.try_load(tl_manifest=tl_manifest):
                    with v2_cfg_p.open("r", encoding="utf-8") as f:
                        self.v2_iter9_cfg = json.load(f)
                    v2_cs9 = MODELS_DIR / "iter9_ens" / "cancel_stacker.pkl"
                    if v2_cs9.exists():
                        with v2_cs9.open("rb") as f:
                            self.v2_iter9_cancel_stacker = pickle.load(f)
                    self.v2_tier5 = v2_t5
                    self.v2_tier6 = v2_t6
                    self.exp1_blend_cfg = cand_exp1_cfg
                    self.has_v2_blend = True
            except Exception as exc:
                log.warning("Exp 1 v2+v3 blend init failed, running pure primary iter9_ens: %s", exc)
                self.v2_tier5 = None
                self.v2_tier6 = None
                self.v2_iter9_cfg = None
                self.exp1_blend_cfg = None
                self.has_v2_blend = False

        # Next try iter8
        if self.active_tier == "eb_fallback" and cfg8_p.exists() and self.tier5 is not None and self.tier6 is not None and self.has_iter7:
            try:
                with cfg8_p.open("r", encoding="utf-8") as f:
                    self.iter8_cfg = json.load(f)
                cs8 = self.models_dir / "iter8" / "cancel_stacker.pkl"
                if cs8.exists():
                    with cs8.open("rb") as f:
                        self.iter8_cancel_stacker = pickle.load(f)
                self.active_tier = "iter8"
            except Exception as exc:
                log.warning("Failed to load iter8: %s", exc)
                self.iter8_cfg = None

        # If we aren't using an ensemble tier that needs GNNs, shut down worker cleanly
        if self.active_tier not in ("iter9_ens", "iter8"):
            self.close()

        # Next try iter5
        if self.active_tier == "eb_fallback" and self.tier5 is not None:
            self.active_tier = "iter5"

        # Next try iter4
        cfg4_p = self.models_dir / "iter4" / "ensemble_config.json"
        if self.active_tier == "eb_fallback" and cfg4_p.exists() and (self.tier2 is not None or self.tier1 is not None):
            try:
                with cfg4_p.open("r", encoding="utf-8") as f:
                    self.iter4_cfg = json.load(f)
                pit = self.iter4_cfg.get("pit_calibration", {})
                self.iter4_apply_pit = bool(pit.get("apply_pit_warping", False))
                raw_knots = pit.get("knots_by_bucket", {})
                for b_id in range(8):
                    lbl = _bucket_8_label(b_id)
                    if lbl in raw_knots:
                        self.iter4_pit_knots[b_id] = np.asarray(raw_knots[lbl], dtype=np.float64)
                cop = self.iter4_cfg.get("copula_tuning", {})
                self.copula_alpha = float(cop.get("selected_alpha", 1.0))
                cs_p = self.models_dir / "iter4" / "cancel_stacker.pkl"
                if cs_p.exists():
                    try:
                        with cs_p.open("rb") as f:
                            self.iter4_cancel_stacker = pickle.load(f)
                    except Exception as exc:
                        log.warning("Optional iter4/cancel_stacker.pkl failed to load: %s", exc)
                self.active_tier = "iter4"
            except Exception as exc:
                log.warning("Failed to load iter4/ensemble_config.json: %s", exc)
                self.iter4_cfg = None

        if self.active_tier == "eb_fallback":
            if self.tier2 is not None:
                self.active_tier = "iter2"
            elif self.tier1 is not None:
                self.active_tier = "iter1"
            else:
                self.active_tier = "eb_fallback"

        self.copula_nu = 0
        self.copula_alpha_by_regime_pair: dict[str, float] = {
            "FV->FV": 1.0,
            "FV->RV": 1.0,
            "RV->FV": 1.0,
            "RV->RV": 1.0,
        }
        env_nu = os.environ.get("RTRP_COPULA_NU", "").strip()
        if env_nu.isdigit():
            self.copula_nu = max(0, min(255, int(env_nu)))
        for st_cfg_p in (
            self.models_dir / "iter9_ens" / "student_t_copula_params.json",
            self.models_dir / "student_t_copula_params.json",
        ):
            if st_cfg_p.exists():
                try:
                    st_cfg = json.loads(st_cfg_p.read_text(encoding="utf-8"))
                    if not env_nu.isdigit():
                        nu_val = st_cfg.get("nu") if st_cfg.get("nu") is not None else st_cfg.get("copula_nu")
                        if nu_val is not None:
                            self.copula_nu = max(0, min(255, int(nu_val)))
                    raw_ap = st_cfg.get("alpha_by_regime_pair") or st_cfg.get("regime_pair_alpha")
                    if isinstance(raw_ap, dict):
                        for k in ("FV->FV", "FV->RV", "RV->FV", "RV->RV"):
                            if k in raw_ap and raw_ap[k] is not None:
                                self.copula_alpha_by_regime_pair[k] = float(np.clip(float(raw_ap[k]), 0.0, 2.0))
                    break
                except Exception:
                    pass

        if is_v5_dir or (
            self.tier5 is not None and "d_ris_vel_per_h" in self.tier5.feature_cols
        ):
            self.is_v5 = True
            self.is_v4 = True
            self.schema_version = "5.0"
        elif is_v4_dir or self.has_seq_gnn or self.has_hurdle_moln or (
            self.tier5 is not None and "rem_dwell_slack_ahead_min" in self.tier5.feature_cols
        ):
            self.is_v4 = True
            self.schema_version = "4.0"
        elif is_v3_dir:
            self.schema_version = "3.0"
        else:
            self.schema_version = "2.0"

        log.info(
            "Model engine initialized: active_tier=%s (schema=%s, exp1_v2v3=%s, seq_gnn=%s, hurdle_moln=%s, iter9=%s, iter7=%s, iter6=%s, iter5=%s, iter4=%s, tier2=%s, tier1=%s, copula_nu=%d, gnn_isolated=%s)",
            self.active_tier,
            self.schema_version,
            self.has_v2_blend,
            self.has_seq_gnn,
            self.has_hurdle_moln,
            self.has_iter9,
            self.has_iter7,
            self.tier6 is not None,
            self.tier5 is not None,
            self.iter4_cfg is not None,
            self.tier2 is not None,
            self.tier1 is not None,
            self.copula_nu,
            self.gnn_worker is not None,
        )
        return self.active_tier

    @staticmethod
    def _assemble_single_version_outputs(
        cfg: dict[str, Any],
        cancel_stacker: dict[str, Any] | None,
        comp_pmfs: dict[str, np.ndarray],
        comp_cancel_logits: dict[str, np.ndarray],
        gnn_out: dict[str, np.ndarray],
        feature_dict: dict[str, np.ndarray],
        h_arr: np.ndarray,
        is_reg: np.ndarray,
        use_iter9: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pmfs = dict(comp_pmfs)
        clgts = dict(comp_cancel_logits)
        pmfs["iter7"] = gnn_out["p7"]
        clgts["iter7"] = gnn_out["clgt7"]
        c7 = gnn_out["c7"]
        L7_raw = gnn_out["L7_raw"]
        L9_raw = L7_raw
        if use_iter9 and "p9" in gnn_out:
            pmfs["iter9"] = gnn_out["p9"]
            clgts["iter9"] = gnn_out["clgt9"]
            c9 = gnn_out["c9"]
            L9_raw = gnn_out["L9_raw"]
        else:
            c9 = c7
        if "p_moln" in gnn_out:
            pmfs["hurdle_moln"] = gnn_out["p_moln"]
            clgts["hurdle_moln"] = gnn_out["clgt_moln"]
        if "p_seq" in gnn_out:
            pmfs["seq_gnn"] = gnn_out["p_seq"]
            clgts["seq_gnn"] = gnn_out["clgt_seq"]

        active_comps = list(cfg.get("active_components") or [])
        avail_comps = [nm for nm in active_comps if nm in pmfs]
        if not avail_comps:
            avail_comps = list(pmfs.keys())
        pmf = _apply_iter8_stratified_blend(
            pmfs,
            avail_comps,
            cfg,
            h_arr,
            is_reg,
            has_obs_upstream=feature_dict.get("has_obs_upstream"),
        )
        fb_can = c9 if (use_iter9 and "p9" in gnn_out) else c7
        p_can = _apply_iter8_cancel_stacker(clgts, cancel_stacker, feature_dict, fb_can)

        cop_src = cfg.get("copula_factor_source") or {}
        w_seq = float(cop_src.get("w_seq_gnn", 0.0))
        w7 = float(cop_src.get("w_iter7", 0.0 if (use_iter9 or w_seq > 1e-9) else 1.0))
        w9 = float(cop_src.get("w_iter9", 0.0 if w_seq > 1e-9 else (1.0 if use_iter9 else 0.0)))
        if w_seq > 1e-9 and "L_seq" in gnn_out:
            L_seq_raw = gnn_out["L_seq"]
            if abs(w7) > 1e-9 or abs(w9) > 1e-9 or abs(w_seq - 1.0) > 1e-9:
                L_mix = w_seq * L_seq_raw + w9 * L9_raw + w7 * L7_raw
            else:
                L_mix = L_seq_raw
        else:
            L_mix = w9 * L9_raw + w7 * L7_raw if abs(w7) > 1e-9 or abs(w9 - 1.0) > 1e-9 else L9_raw
        alpha_by_h = cfg.get("copula_alpha_by_horizon") or {k: 1.0 for k in COPULA_HORIZON_NAMES}
        L_scaled = _scale_factor_L_by_horizon(L_mix, h_arr, alpha_by_h, max_norm=0.98)
        return pmf, p_can, L_scaled

    def _predict_iter8_or_iter9_ens(
        self,
        cfg: dict[str, Any],
        cancel_stacker: dict[str, Any] | None,
        feature_dict: dict[str, np.ndarray],
        n: int,
        eb_p_cancel: np.ndarray,
        live_graph_ctx: dict[str, Any] | None,
        use_iter9: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.tier5 is not None and self.tier6 is not None and self.gnn_worker is not None and self.scaler is not None
        h_arr = np.nan_to_num(feature_dict["h_arr_min"], nan=60.0).astype(np.float32)
        is_reg = (np.nan_to_num(feature_dict["is_regional"], nan=0.0) >= 0.5).astype(np.int8)
        cands = live_graph_ctx.get("candidates") if live_graph_ctx else None
        um_edges = live_graph_ctx.get("umlauf_edges") if live_graph_ctx else None

        active_comps = list(cfg.get("active_components") or [])
        need_v2 = bool(use_iter9 and self.has_v2_blend and self.exp1_blend_cfg is not None and self.v2_iter9_cfg is not None and self.v2_tier5 is not None and self.v2_tier6 is not None and self.v2_scaler is not None)
        v2_active = list(self.v2_iter9_cfg.get("active_components") or []) if (need_v2 and self.v2_iter9_cfg) else []
        need_iter2 = self.tier2 is not None and ("iter2" in active_comps or "iter2" in v2_active)
        need_moln = bool(self.has_hurdle_moln and self.moln_scaler is not None and "hurdle_moln" in active_comps)
        use_seq = bool(self.has_seq_gnn and "seq_gnn" in active_comps)

        # 1. Overlap GNN graph/MoLN numpy assembly with iter5 + iter6 (C++ GBDTs release GIL)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            graph_fut = pool.submit(build_live_gnn_graph_np, feature_dict, self.scaler, cands, um_edges, n)
            moln_fut = (
                pool.submit(build_moln_inputs_np, feature_dict, self.moln_scaler, n)
                if need_moln
                else None
            )
            shared_ctx5: dict[str, Any] = {}
            p5, _c5, lp5, clgt5 = self.tier5.predict(feature_dict, n, eb_p_cancel, shared_ctx_out=shared_ctx5)
            p6, lp6 = self.tier6.predict(feature_dict, n, shared_ctx=shared_ctx5)
            shared_ctx5.clear()
            pe_mean = np.asarray(self.scaler["prior_extra_mean"], dtype=np.float32)
            pe_std = np.asarray(self.scaler["prior_extra_std"], dtype=np.float32)
            prior_lgt, prior_lcan, prior_ext = compute_v2_priors_block(lp5, lp6, clgt5, pe_mean, pe_std)

            eb_clgt = np.clip(_logit_np(eb_p_cancel), -15.0, 15.0)
            comp_pmfs: dict[str, np.ndarray] = {"iter5": p5, "iter6": p6}
            comp_cancel_logits: dict[str, np.ndarray] = {"iter5": clgt5, "iter6": eb_clgt}

            graph_np = graph_fut.result()
            moln_inputs = moln_fut.result() if moln_fut is not None else None

            # 2. Overlap primary MPS GNN execution with v2 iter5/iter6 (or tier2 when single-version),
            #    then overlap v2 MPS GNN execution with CPU tier2 + primary ensemble assembly.
            v2_comp_pmfs: dict[str, np.ndarray] = {}
            v2_comp_clgts: dict[str, np.ndarray] = {}
            v2_priors: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
            v2_gnn_out: dict[str, np.ndarray] | None = None

            gnn_fut = pool.submit(
                self.gnn_worker.predict,
                graph_np,
                prior_lgt,
                prior_lcan,
                prior_ext,
                h_arr,
                is_reg,
                use_iter9=use_iter9,
                version="primary",
                moln_inputs=moln_inputs,
                use_seq_gnn=use_seq,
            )
            if need_v2 and self.v2_tier5 is not None and self.v2_tier6 is not None and self.v2_scaler is not None:
                v2_p5, _v2_c5, v2_lp5, v2_clgt5 = self.v2_tier5.predict(feature_dict, n, eb_p_cancel)
                v2_p6, v2_lp6 = self.v2_tier6.predict(feature_dict, n)
                v2_comp_pmfs["iter5"] = v2_p5
                v2_comp_pmfs["iter6"] = v2_p6
                v2_comp_clgts["iter5"] = v2_clgt5
                v2_comp_clgts["iter6"] = eb_clgt
                v2_pe_mean = np.asarray(self.v2_scaler["prior_extra_mean"], dtype=np.float32)
                v2_pe_std = np.asarray(self.v2_scaler["prior_extra_std"], dtype=np.float32)
                v2_plgt, v2_plcan, v2_pext = compute_v2_priors_block(v2_lp5, v2_lp6, v2_clgt5, v2_pe_mean, v2_pe_std)
                v2_graph = build_live_gnn_graph_np(feature_dict, self.v2_scaler, cands, um_edges, n)
                v2_priors = (v2_plgt, v2_plcan, v2_pext, v2_graph)
            elif need_iter2 and self.tier2 is not None:
                p2, c2, _ = self.tier2.predict(feature_dict, n, eb_p_cancel)
                c2_lgt = np.clip(_logit_np(c2), -15.0, 15.0)
                if "iter2" in active_comps:
                    comp_pmfs["iter2"] = p2
                    comp_cancel_logits["iter2"] = c2_lgt
            gnn_out = gnn_fut.result()

            if need_v2 and v2_priors is not None and self.exp1_blend_cfg is not None and self.v2_iter9_cfg is not None:
                v2_plgt, v2_plcan, v2_pext, v2_graph = v2_priors
                v2_gnn_fut = pool.submit(
                    self.gnn_worker.predict,
                    v2_graph,
                    v2_plgt,
                    v2_plcan,
                    v2_pext,
                    h_arr,
                    is_reg,
                    use_iter9=True,
                    version="v2",
                )
                if need_iter2 and self.tier2 is not None:
                    p2, c2, _ = self.tier2.predict(feature_dict, n, eb_p_cancel)
                    c2_lgt = np.clip(_logit_np(c2), -15.0, 15.0)
                    if "iter2" in active_comps:
                        comp_pmfs["iter2"] = p2
                        comp_cancel_logits["iter2"] = c2_lgt
                    if "iter2" in v2_active:
                        v2_comp_pmfs["iter2"] = p2
                        v2_comp_clgts["iter2"] = c2_lgt
                pmf, p_can, L_scaled = self._assemble_single_version_outputs(
                    cfg, cancel_stacker, comp_pmfs, comp_cancel_logits, gnn_out, feature_dict, h_arr, is_reg, use_iter9
                )
                v2_gnn_out = v2_gnn_fut.result()
            else:
                pmf, p_can, L_scaled = self._assemble_single_version_outputs(
                    cfg, cancel_stacker, comp_pmfs, comp_cancel_logits, gnn_out, feature_dict, h_arr, is_reg, use_iter9
                )

        if v2_gnn_out is not None and self.exp1_blend_cfg is not None and self.v2_iter9_cfg is not None:
            pmf_v2, p_can_v2, L_v2 = self._assemble_single_version_outputs(
                self.v2_iter9_cfg,
                self.v2_iter9_cancel_stacker,
                v2_comp_pmfs,
                v2_comp_clgts,
                v2_gnn_out,
                feature_dict,
                h_arr,
                is_reg,
                use_iter9=True,
            )
            pmf, p_can, L_scaled = _apply_exp1_v2v3_blend_arrays(
                pmf_v2=pmf_v2,
                p_can_v2=p_can_v2,
                L_v2=L_v2,
                pmf_v3=pmf,
                p_can_v3=p_can,
                L_v3=L_scaled,
                is_reg=is_reg,
                h_arr_min=h_arr,
                cfg=self.exp1_blend_cfg,
            )

        self.last_factor_L = L_scaled
        self._last_gnn_out = gnn_out
        self._last_v2_gnn_out = v2_gnn_out
        self._last_n_rows = int(n)
        return pmf, p_can

    def predict_subset(
        self,
        feature_dict: dict[str, np.ndarray],
        eb_pmf_20: np.ndarray,
        eb_p_cancel: np.ndarray,
        subset_indices: Sequence[int] | np.ndarray,
        live_graph_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast Arm-A subset inference keeping Arm-B graph GNN logits unchanged & re-scoring tabular + MoLN."""
        self.load()
        sub_idx = np.asarray(subset_indices, dtype=np.int64)
        m = len(sub_idx)
        if m == 0:
            return np.zeros((0, RTRP_NUM_BINS), dtype=np.float64), np.zeros(0, dtype=np.float64)

        any_col = next(iter(feature_dict.values()))
        sub_fdict = feature_dict if len(any_col) == m else {k: v[sub_idx] for k, v in feature_dict.items()}
        sub_eb_pmf = eb_pmf_20 if len(eb_pmf_20) == m else eb_pmf_20[sub_idx]
        sub_eb_can = eb_p_cancel if len(eb_p_cancel) == m else eb_p_cancel[sub_idx]

        saved_L = self.last_factor_L
        saved_gnn = self._last_gnn_out
        saved_v2_gnn = self._last_v2_gnn_out
        saved_n = self._last_n_rows
        try:
            if (
                self.active_tier in ("iter9_ens", "iter8")
                and self.tier5 is not None
                and self.tier6 is not None
                and self.gnn_worker is not None
                and self._last_gnn_out is not None
                and self._last_n_rows > 0
                and int(np.max(sub_idx)) < self._last_n_rows
            ):
                use_iter9 = self.active_tier == "iter9_ens"
                cfg = self.iter9_ens_cfg if use_iter9 else self.iter8_cfg
                cancel_stacker = self.iter9_ens_cancel_stacker if use_iter9 else self.iter8_cancel_stacker
                assert cfg is not None
                h_arr = np.nan_to_num(sub_fdict["h_arr_min"], nan=60.0).astype(np.float32)
                is_reg = (np.nan_to_num(sub_fdict["is_regional"], nan=0.0) >= 0.5).astype(np.int8)
                active_comps = list(cfg.get("active_components") or [])
                need_v2 = bool(
                    use_iter9
                    and self.has_v2_blend
                    and self.exp1_blend_cfg is not None
                    and self.v2_iter9_cfg is not None
                    and self.v2_tier5 is not None
                    and self.v2_tier6 is not None
                    and self._last_v2_gnn_out is not None
                )
                v2_active = (
                    list(self.v2_iter9_cfg.get("active_components") or [])
                    if (need_v2 and self.v2_iter9_cfg)
                    else []
                )
                need_iter2 = self.tier2 is not None and ("iter2" in active_comps or "iter2" in v2_active)
                need_moln = bool(
                    self.has_hurdle_moln and self.moln_scaler is not None and "hurdle_moln" in active_comps
                )

                p5, _c5, _lp5, clgt5 = self.tier5.predict(sub_fdict, m, sub_eb_can)
                p6, _lp6 = self.tier6.predict(sub_fdict, m)
                eb_clgt = np.clip(_logit_np(sub_eb_can), -15.0, 15.0)
                sub_comp_pmfs: dict[str, np.ndarray] = {"iter5": p5, "iter6": p6}
                sub_comp_clgts: dict[str, np.ndarray] = {"iter5": clgt5, "iter6": eb_clgt}

                if need_iter2 and self.tier2 is not None:
                    p2, c2, _ = self.tier2.predict(sub_fdict, m, sub_eb_can)
                    c2_lgt = np.clip(_logit_np(c2), -15.0, 15.0)
                    if "iter2" in active_comps:
                        sub_comp_pmfs["iter2"] = p2
                        sub_comp_clgts["iter2"] = c2_lgt
                else:
                    p2 = c2_lgt = None

                sub_gnn_out = {k: v[sub_idx] for k, v in self._last_gnn_out.items()}
                if need_moln and self.moln_scaler is not None:
                    moln_in = build_moln_inputs_np(sub_fdict, self.moln_scaler, m)
                    moln_res = self.gnn_worker.predict_moln(moln_in)
                    if "p_moln" in moln_res:
                        sub_gnn_out["p_moln"] = moln_res["p_moln"]
                    if "clgt_moln" in moln_res:
                        sub_gnn_out["clgt_moln"] = moln_res["clgt_moln"]

                pmf, p_can, L_scaled = self._assemble_single_version_outputs(
                    cfg,
                    cancel_stacker,
                    sub_comp_pmfs,
                    sub_comp_clgts,
                    sub_gnn_out,
                    sub_fdict,
                    h_arr,
                    is_reg,
                    use_iter9,
                )

                if (
                    need_v2
                    and self.exp1_blend_cfg is not None
                    and self.v2_iter9_cfg is not None
                    and self.v2_tier5 is not None
                    and self.v2_tier6 is not None
                    and self._last_v2_gnn_out is not None
                ):
                    v2_p5, _v2_c5, _v2_lp5, v2_clgt5 = self.v2_tier5.predict(sub_fdict, m, sub_eb_can)
                    v2_p6, _v2_lp6 = self.v2_tier6.predict(sub_fdict, m)
                    v2_comp_pmfs: dict[str, np.ndarray] = {"iter5": v2_p5, "iter6": v2_p6}
                    v2_comp_clgts: dict[str, np.ndarray] = {"iter5": v2_clgt5, "iter6": eb_clgt}
                    if "iter2" in v2_active and p2 is not None and c2_lgt is not None:
                        v2_comp_pmfs["iter2"] = p2
                        v2_comp_clgts["iter2"] = c2_lgt
                    sub_v2_gnn = {k: v[sub_idx] for k, v in self._last_v2_gnn_out.items()}
                    pmf_v2, p_can_v2, L_v2 = self._assemble_single_version_outputs(
                        self.v2_iter9_cfg,
                        self.v2_iter9_cancel_stacker,
                        v2_comp_pmfs,
                        v2_comp_clgts,
                        sub_v2_gnn,
                        sub_fdict,
                        h_arr,
                        is_reg,
                        use_iter9=True,
                    )
                    pmf, p_can, _ = _apply_exp1_v2v3_blend_arrays(
                        pmf_v2=pmf_v2,
                        p_can_v2=p_can_v2,
                        L_v2=L_v2,
                        pmf_v3=pmf,
                        p_can_v3=p_can,
                        L_v3=L_scaled,
                        is_reg=is_reg,
                        h_arr_min=h_arr,
                        cfg=self.exp1_blend_cfg,
                    )

                is_can_live = sub_fdict["is_canceled_ris"] >= 0.5
                p_can = np.clip(np.where(is_can_live, 1.0, p_can), 0.0, 1.0)
                pmf = np.maximum(np.where(np.isfinite(pmf), pmf, 0.0), 0.0)
                row_s = pmf.sum(axis=1, keepdims=True)
                bad = row_s[:, 0] <= 0.0
                if np.any(bad):
                    pmf[bad] = 0.0
                    pmf[bad, 0] = 1.0
                    row_s[bad] = 1.0
                pmf /= row_s
                return pmf, p_can

            return self.predict(sub_fdict, sub_eb_pmf, sub_eb_can, live_graph_ctx=live_graph_ctx)
        finally:
            self.last_factor_L = saved_L
            self._last_gnn_out = saved_gnn
            self._last_v2_gnn_out = saved_v2_gnn
            self._last_n_rows = saved_n

    def predict(
        self,
        feature_dict: dict[str, np.ndarray],
        eb_pmf_20: np.ndarray,
        eb_p_cancel: np.ndarray,
        live_graph_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict calibrated `(pmf_20 [N, 20], p_cancel [N])` using the highest loaded tier."""
        self.load()
        self.last_factor_L = None
        self._last_gnn_out = None
        self._last_v2_gnn_out = None
        self._last_n_rows = 0
        n = len(eb_p_cancel)
        if n == 0:
            return np.zeros((0, RTRP_NUM_BINS), dtype=np.float64), np.zeros(0, dtype=np.float64)

        if self.active_tier == "eb_fallback":
            return _condition_eb_pmf_on_live_delay(
                eb_pmf_20,
                eb_p_cancel,
                feature_dict["d_obs_upstream"],
                feature_dict["h_arr_min"],
                feature_dict["is_canceled_ris"],
                ris_age_min=feature_dict.get("ris_age_min"),
                d_ris=feature_dict.get("d_ris"),
                has_ris_snapshot=feature_dict.get("has_ris_snapshot"),
            )

        if self.active_tier == "iter9_ens" and self.iter9_ens_cfg is not None:
            pmf, p_can = self._predict_iter8_or_iter9_ens(
                self.iter9_ens_cfg,
                self.iter9_ens_cancel_stacker,
                feature_dict,
                n,
                eb_p_cancel,
                live_graph_ctx,
                use_iter9=True,
            )
        elif self.active_tier == "iter8" and self.iter8_cfg is not None:
            pmf, p_can = self._predict_iter8_or_iter9_ens(
                self.iter8_cfg,
                self.iter8_cancel_stacker,
                feature_dict,
                n,
                eb_p_cancel,
                live_graph_ctx,
                use_iter9=False,
            )
        elif self.active_tier == "iter5" and self.tier5 is not None:
            pmf, p_can, _, _ = self.tier5.predict(feature_dict, n, eb_p_cancel)
        elif self.active_tier == "iter1" and self.tier1 is not None:
            pmf, p_can, _ = self.tier1.predict(feature_dict, n, eb_p_cancel)
        elif self.active_tier == "iter2" and self.tier2 is not None:
            pmf, p_can, _ = self.tier2.predict(feature_dict, n, eb_p_cancel)
        elif self.active_tier == "iter4" and self.iter4_cfg is not None:
            comp_pmfs: dict[str, np.ndarray] = {}
            comp_cancels: dict[str, np.ndarray] = {}
            if self.tier1 is not None:
                p1, c1, m1 = self.tier1.predict(feature_dict, n, eb_p_cancel)
                comp_pmfs.update(m1)
                comp_cancels["iter1"] = c1
            if self.tier2 is not None:
                p2, c2, m2 = self.tier2.predict(feature_dict, n, eb_p_cancel)
                comp_pmfs.update(m2)
                # Alias iter2_mlp / iter2_stack to live iter2 GBDT blend so Iter 4 configs trained
                # with MLP/stack logits do not silently drop Iter 2 weight in favor of Iter 1.
                comp_pmfs.setdefault("iter2_blend", p2)
                comp_pmfs.setdefault("iter2_mlp", p2)
                comp_pmfs.setdefault("iter2_stack", p2)
                comp_cancels["iter2_blend"] = c2
                comp_cancels["iter2_mlp"] = c2
                comp_cancels["iter2_stack"] = c2
                comp_cancels["iter2_lgb"] = c2
                comp_cancels["iter2_xgb"] = c2

            # Horizon-conditioned blend over available live components using iter4 weights_by_bucket
            blend_mode = str(self.iter4_cfg.get("blend_mode", "weighted_pmf"))
            weights_by_b_cfg = self.iter4_cfg.get("weights_by_bucket", {})
            h_arr = feature_dict["h_arr_min"]
            is_reg = feature_dict["is_regional"]
            b8 = _bucket_8_keys(h_arr, is_reg)
            avail_names = list(comp_pmfs.keys())
            pmf = np.empty((n, RTRP_NUM_BINS), dtype=np.float64)
            for b_id in range(8):
                mask = b8 == b_id
                if not np.any(mask):
                    continue
                w_map = weights_by_b_cfg.get(_bucket_8_label(b_id), {})
                raw_w = np.array([max(0.0, float(w_map.get(nm, 0.0))) for nm in avail_names], dtype=np.float64)
                if raw_w.sum() <= 1e-9:
                    # Prefer iter2_blend > iter2_lgb > iter1
                    pref_idx = 0
                    for pref in ("iter2_blend", "iter2_lgb", "iter1"):
                        if pref in avail_names:
                            pref_idx = avail_names.index(pref)
                            break
                    raw_w[pref_idx] = 1.0
                w = raw_w / raw_w.sum()
                if blend_mode == "logit_pool":
                    acc = np.zeros((int(mask.sum()), RTRP_NUM_BINS), dtype=np.float64)
                    for wi, nm in zip(w, avail_names):
                        if wi > 0.0:
                            acc += wi * np.log(np.clip(comp_pmfs[nm][mask], 1e-12, 1.0))
                    pmf[mask] = _softmax_temperature(acc, 1.0)
                else:
                    acc = np.zeros((int(mask.sum()), RTRP_NUM_BINS), dtype=np.float64)
                    for wi, nm in zip(w, avail_names):
                        if wi > 0.0:
                            acc += wi * comp_pmfs[nm][mask]
                    pmf[mask] = acc / np.maximum(acc.sum(axis=1, keepdims=True), 1e-12)

            if self.iter4_apply_pit and self.iter4_pit_knots:
                n_pit_bins = int(self.iter4_cfg.get("pit_calibration", {}).get("n_pit_bins", 64))
                pmf = apply_pit_warp_to_pmf(pmf, h_arr, is_reg, self.iter4_pit_knots, n_pit_bins=n_pit_bins)

            # Cancel prediction: use iter4 cancel_stacker when all active components are live, else tier2/tier1
            p_can = None
            if self.iter4_cancel_stacker is not None:
                stacker = self.iter4_cancel_stacker.get("stacker")
                act_names = list(self.iter4_cancel_stacker.get("active_components") or [])
                if stacker is not None and act_names and all(nm in comp_cancels for nm in act_names):
                    try:
                        X_can = np.column_stack([_logit_np(comp_cancels[nm]) for nm in act_names])
                        p_can = np.clip(stacker.predict_proba(X_can)[:, 1], 1e-6, 1.0 - 1e-6)
                    except Exception as exc:
                        log.warning("iter4 cancel_stacker apply failed, falling back: %s", exc)
            if p_can is None:
                p_can = comp_cancels.get("iter2_blend", comp_cancels.get("iter1", eb_p_cancel))
        else:
            pmf, p_can = _condition_eb_pmf_on_live_delay(
                eb_pmf_20,
                eb_p_cancel,
                feature_dict["d_obs_upstream"],
                feature_dict["h_arr_min"],
                feature_dict["is_canceled_ris"],
                ris_age_min=feature_dict.get("ris_age_min"),
                d_ris=feature_dict.get("d_ris"),
                has_ris_snapshot=feature_dict.get("has_ris_snapshot"),
            )

        # Enforce live GTFS-RT cancellations deterministically
        is_can_live = feature_dict["is_canceled_ris"] >= 0.5
        p_can = np.clip(np.where(is_can_live, 1.0, p_can), 0.0, 1.0)
        pmf = np.maximum(np.where(np.isfinite(pmf), pmf, 0.0), 0.0)
        row_s = pmf.sum(axis=1, keepdims=True)
        bad = row_s[:, 0] <= 0.0
        if np.any(bad):
            pmf[bad] = 0.0
            pmf[bad, 0] = 1.0
            row_s[bad] = 1.0
        pmf /= row_s
        return pmf, p_can


def _apply_exp1_v2v3_blend_arrays(
    *,
    pmf_v2: np.ndarray,
    p_can_v2: np.ndarray,
    L_v2: np.ndarray,
    pmf_v3: np.ndarray,
    p_can_v3: np.ndarray,
    L_v3: np.ndarray,
    is_reg: np.ndarray,
    h_arr_min: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine v2 and v3 predictions using Val-fitted `exp1_v2v3_blend.json`."""
    n = len(pmf_v3)
    strat = str(cfg.get("stratification_level", "S0"))
    bmode = str(cfg.get("blend_mode", "linear_pmf"))
    temps = cfg.get("temperature_by_regime") or {"FV": 1.0, "RV": 1.0}
    reg_i = (np.asarray(is_reg, dtype=np.int8) >= 0.5).astype(np.int8)
    pmf_out = np.empty((n, RTRP_NUM_BINS), dtype=np.float64)

    if strat == "S1" and "weights_by_bucket" in cfg:
        hb = _iter8_horizon_4_bucket(h_arr_min)
        wb = cfg["weights_by_bucket"]
        for r_i, rn in ((0, "FV"), (1, "RV")):
            mr = reg_i == r_i
            if not np.any(mr):
                continue
            t_r = float(temps.get(rn, 1.0))
            for h_i, hn in enumerate(ITER8_HORIZON_NAMES):
                mh = mr & (hb == h_i)
                if not np.any(mh):
                    continue
                w = wb[f"{rn}|{hn}"]
                w2, w3 = float(w["v2"]), float(w["v3"])
                if bmode == "logit_pool":
                    acc = w2 * np.log(np.clip(pmf_v2[mh], 1e-7, 1.0)) + w3 * np.log(np.clip(pmf_v3[mh], 1e-7, 1.0))
                    pm = _softmax_temperature(acc, t_r)
                else:
                    pm = w2 * pmf_v2[mh] + w3 * pmf_v3[mh]
                    if abs(t_r - 1.0) > 1e-6:
                        pm = _softmax_temperature(np.log(np.clip(pm, 1e-7, 1.0)), t_r)
                pmf_out[mh] = pm
    else:
        wr = cfg["weights_by_regime"]
        for r_i, rn in ((0, "FV"), (1, "RV")):
            mr = reg_i == r_i
            if not np.any(mr):
                continue
            w2, w3 = float(wr[rn]["v2"]), float(wr[rn]["v3"])
            t_r = float(temps.get(rn, 1.0))
            if bmode == "logit_pool":
                acc = w2 * np.log(np.clip(pmf_v2[mr], 1e-7, 1.0)) + w3 * np.log(np.clip(pmf_v3[mr], 1e-7, 1.0))
                pm = _softmax_temperature(acc, t_r)
            else:
                pm = w2 * pmf_v2[mr] + w3 * pmf_v3[mr]
                if abs(t_r - 1.0) > 1e-6:
                    pm = _softmax_temperature(np.log(np.clip(pm, 1e-7, 1.0)), t_r)
            pmf_out[mr] = pm

    pmf_out = np.maximum(pmf_out, 0.0)
    pmf_out /= np.maximum(pmf_out.sum(axis=1, keepdims=True), 1e-12)

    cb = cfg.get("cancel_blend") or {}
    cw2, cw3 = float(cb.get("w_v2", 0.0)), float(cb.get("w_v3", 1.0))
    if str(cb.get("mode", "prob")) == "prob":
        p_can_out = cw2 * p_can_v2 + cw3 * p_can_v3
    else:
        c_lgt = cw2 * _logit_np(np.clip(p_can_v2, 1e-6, 1.0 - 1e-6)) + cw3 * _logit_np(
            np.clip(p_can_v3, 1e-6, 1.0 - 1e-6)
        )
        p_can_out = _sigmoid_np(c_lgt)
    p_can_out = np.clip(p_can_out, 1e-6, 1.0 - 1e-6)

    cop_src = cfg.get("copula_factor_source") or {}
    w2_L = float(cop_src.get("w_v2_L", 0.0))
    w3_L = float(cop_src.get("w_v3_L", 1.0))
    if w2_L <= 0.0:
        L_raw = L_v3
    elif w3_L <= 0.0:
        L_raw = L_v2
    else:
        L_raw = w2_L * L_v2 + w3_L * L_v3
    alpha_by_h = cfg.get("copula_alpha_by_horizon") or {k: 1.0 for k in COPULA_HORIZON_NAMES}
    L_out = _scale_factor_L_by_horizon(L_raw, h_arr_min, alpha_by_h, max_norm=0.98)
    return pmf_out, p_can_out, L_out


def _condition_eb_pmf_on_live_delay(
    eb_pmf_20: np.ndarray,
    eb_p_cancel: np.ndarray,
    d_obs_upstream: np.ndarray,
    h_arr_min: np.ndarray,
    is_canceled_ris: np.ndarray,
    ris_age_min: np.ndarray | None = None,
    d_ris: np.ndarray | None = None,
    has_ris_snapshot: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizon- and RIS-age-aware fallback conditioning when no GBDT artifacts exist on disk."""
    pmf = eb_pmf_20.copy()
    p_can = np.clip(eb_p_cancel.astype(np.float64), 0.0, 1.0)
    if d_ris is not None and has_ris_snapshot is not None:
        d_live_src = np.where(
            np.isfinite(d_obs_upstream),
            d_obs_upstream,
            np.where(has_ris_snapshot >= 0.5, d_ris, np.nan),
        )
    else:
        d_live_src = d_obs_upstream
    obs_mask = np.isfinite(d_live_src)
    if np.any(obs_mask):
        idx = np.where(obs_mask)[0]
        d_obs = np.maximum(0.0, d_live_src[idx].astype(np.float64))
        h = np.clip(np.nan_to_num(h_arr_min[idx].astype(np.float64), nan=30.0), 0.0, 240.0)
        r_age = (
            np.clip(np.nan_to_num(ris_age_min[idx].astype(np.float64), nan=1.0), 0.0, 720.0)
            if ris_age_min is not None
            else np.ones(len(idx), dtype=np.float64)
        )
        sigma = np.clip(1.8 + 0.45 * np.sqrt(h) + 0.05 * np.minimum(d_obs, 60.0) + 0.15 * np.sqrt(r_age), 1.5, 20.0)
        logits = -0.5 * ((RTRP_BIN_CENTERS_NP[None, :] - d_obs[:, None]) / sigma[:, None]) ** 2
        cond = _softmax_temperature(logits, 1.0)
        w_live = np.clip((1.0 - h / 180.0) * np.exp(-r_age / 45.0), 0.15, 0.92)[:, None]
        blended = w_live * cond + (1.0 - w_live) * pmf[idx]
        pmf[idx] = blended / np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
        # Slightly elevate cancel probability on large delays
        p_can[idx] = np.clip(np.maximum(p_can[idx], 0.01 + 0.002 * np.maximum(0.0, d_obs - 15.0)), 0.0, 0.95)
    p_can = np.where(is_canceled_ris >= 0.5, 1.0, p_can)
    return pmf, p_can


# ---------------------------------------------------------------------------
# 6. Structured 16-Factor Gaussian Copula Loadings Generator
# ---------------------------------------------------------------------------


def _hash_signed_unit_4(key: str) -> tuple[float, float, float, float]:
    """Deterministic signed unit-ish 4-vector from a hub/corridor key via Blake2b."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    vals = []
    for i in range(4):
        raw = int.from_bytes(digest[i * 2 : i * 2 + 2], "little")
        vals.append((raw / 32767.5) - 1.0)  # [-1, +1]
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return (vals[0] / norm, vals[1] / norm, vals[2] / norm, vals[3] / norm)


def compute_factor_loadings_batch(
    lats: np.ndarray,
    lons: np.ndarray,
    cat_idx: np.ndarray,
    is_regional: np.ndarray,
    h_arr_min: np.ndarray,
    d_obs_upstream: np.ndarray,
    hub_late_rate: np.ndarray,
    n_conflict_fv_late: np.ndarray,
    seg_mixed: np.ndarray,
    station_keys: Sequence[str],
    corridor_keys: Sequence[str],
    copula_alpha: float = 1.0,
) -> np.ndarray:
    """Build structured 16-factor loadings `L_e in R^16` (`||L_e||_2 <= 0.92`) for Rust Stage-3 MC.

    Factor semantics:
      - `k = 0`: national macro rail disruption mode (stronger for long-distance & longer horizon)
      - `k = 1..6`: 6 smooth German regional spatial RBF modes (co-located hub transfers align strongly)
      - `k = 7..10`: train-category & mixed-traffic corridor regime modes (ICE/IC, RE, RB/S, mixed-traffic)
      - `k = 11..14`: deterministic hub & corridor modes (amplified under live hub congestion / FV conflict)
      - `k = 15`: live disruption / severe-delay tail mode
    """
    n = len(lats)
    L = np.zeros((n, RTRP_RANK_R), dtype=np.float64)
    if n == 0:
        return L

    h_norm = np.clip(np.nan_to_num(h_arr_min, nan=30.0) / 120.0, 0.0, 1.0)
    is_ld = 1.0 - np.clip(is_regional, 0.0, 1.0)
    hlr = np.clip(np.nan_to_num(hub_late_rate, nan=0.0), 0.0, 1.0)
    d_pos = np.maximum(0.0, np.nan_to_num(d_obs_upstream, nan=0.0))
    fv_conf = np.clip(np.nan_to_num(n_conflict_fv_late, nan=0.0) / 3.0, 0.0, 1.0)

    # Factor 0: National macro mode
    L[:, 0] = 0.16 + 0.08 * is_ld + 0.06 * h_norm + 0.08 * hlr

    # Factors 1..6: Spatial RBF kernels around 6 major German rail hubs (sigma ~ 1.6 deg ~ 150km)
    valid_geo = (np.abs(lats) > 1.0) & (np.abs(lons) > 1.0)
    dlat = lats[:, None] - _REGIONAL_ANCHORS[None, :, 0]
    dlon = (lons[:, None] - _REGIONAL_ANCHORS[None, :, 1]) * 0.65  # cos(~50 deg) longitude scaling
    dist_sq = dlat * dlat + dlon * dlon
    rbf = np.exp(-0.5 * dist_sq / (1.55 ** 2))
    rbf_norm = np.linalg.norm(rbf, axis=1, keepdims=True)
    rbf_unit = np.where(rbf_norm > 1e-8, rbf / np.maximum(rbf_norm, 1e-8), 1.0 / math.sqrt(6.0))
    spatial_strength = np.where(valid_geo, 0.36 + 0.10 * hlr, 0.10)[:, None]
    L[:, 1:7] = spatial_strength * rbf_unit

    # Factors 7..10: Category & mixed-traffic regime
    c_i = np.asarray(cat_idx, dtype=np.int32)
    L[:, 7] = np.where((c_i == 1) | (c_i == 2), 0.24, 0.0)   # ICE / IC
    L[:, 8] = np.where(c_i == 3, 0.22, 0.0)                   # RE
    L[:, 9] = np.where((c_i == 4) | (c_i == 5), 0.22, 0.0)   # RB / S
    L[:, 10] = 0.12 * np.clip(seg_mixed, 0.0, 1.0) + 0.16 * fv_conf

    # Factors 11..14: Hub & corridor local shock alignment (cached per distinct key)
    hub_hash_cache: dict[str, tuple[float, float, float, float]] = {}
    corr_hash_cache: dict[str, tuple[float, float, float, float]] = {}
    hub_amp = 0.26 + 0.18 * hlr + 0.08 * fv_conf
    corr_amp = 0.16 + 0.10 * fv_conf
    for i in range(n):
        sk = station_keys[i]
        if sk:
            hv = hub_hash_cache.get(sk)
            if hv is None:
                hv = _hash_signed_unit_4(f"hub:{sk}")
                hub_hash_cache[sk] = hv
            ha = float(hub_amp[i])
            L[i, 11] += ha * hv[0]
            L[i, 12] += ha * hv[1]
            L[i, 13] += ha * hv[2]
            L[i, 14] += ha * hv[3]
        ck = corridor_keys[i]
        if ck:
            cv = corr_hash_cache.get(ck)
            if cv is None:
                cv = _hash_signed_unit_4(f"cor:{ck}")
                corr_hash_cache[ck] = cv
            ca = float(corr_amp[i])
            L[i, 11] += ca * cv[0]
            L[i, 12] += ca * cv[1]
            L[i, 13] += ca * cv[2]
            L[i, 14] += ca * cv[3]

    # Factor 15: Live disruption / severe delay tail mode
    L[:, 15] = np.clip(0.08 + 0.24 * np.tanh(d_pos / 20.0) + 0.18 * hlr, 0.0, 0.42)

    # Apply Iter-4 Val-tuned copula scale sqrt(alpha)
    if copula_alpha > 0.0 and abs(copula_alpha - 1.0) > 1e-6:
        L *= math.sqrt(copula_alpha)

    # Project cleanly inside ||L_e||_2 <= 0.92 (leaving genuine idiosyncratic noise >= 0.39)
    norms = np.linalg.norm(L, axis=1, keepdims=True)
    scale = np.where(norms > 0.92, 0.92 / np.maximum(norms, 1e-12), 1.0)
    return L * scale


# ---------------------------------------------------------------------------
# 7. Live Inference Cycle Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class DaemonState:
    prev_poll_ts: int | None = None
    prev_trip_delays: dict[tuple[str, int], float] = field(default_factory=dict)
    ring_buffer: RollingAnomalyRingBuffer | None = None
    fchg_poller: DbTimetablesFchgPoller | None = None
    strecken_poller: Any = None
    openboards_poller: Any = None
    ris_revs: dict[str, tuple[int, int, float, float | None, int | None, int]] = field(default_factory=dict)


def _resolve_gtfs_rt_path(gtfs_rt_path: Path | None) -> Path | None:
    if gtfs_rt_path is not None:
        return gtfs_rt_path if gtfs_rt_path.exists() else None
    for cand in (RAW_DIR / "realtime-free.pb", LIVE_DIR / "realtime-free.pb"):
        if cand.exists():
            return cand
    return None


def _is_managed_gtfs_rt_path(gtfs_rt_path: Path | None) -> bool:
    if gtfs_rt_path is None:
        return True
    try:
        resolved = gtfs_rt_path.resolve()
        return resolved in (
            (RAW_DIR / "realtime-free.pb").resolve(),
            (LIVE_DIR / "realtime-free.pb").resolve(),
        )
    except OSError:
        return False


def _derive_rt_refresh_url(reload_url: str | None) -> str | None:
    if not reload_url:
        return None
    clean = reload_url.strip().rstrip("/")
    if clean.endswith("/api/rt/reload_snapshot"):
        return clean[: -len("/api/rt/reload_snapshot")] + "/api/rt/refresh"
    if "/api/rt/reload_snapshot" in clean:
        return clean.replace("/api/rt/reload_snapshot", "/api/rt/refresh", 1)
    return None


def _read_gtfs_rt_header_timestamp(raw_bytes: bytes) -> int | None:
    """Fast protobuf wire parser returning `FeedHeader.timestamp` without decoding entities."""
    if not raw_bytes:
        return None
    n = len(raw_bytes)
    pos = 0
    while pos < n:
        tag = 0
        shift = 0
        while True:
            if pos >= n or shift > 63:
                return None
            b = raw_bytes[pos]
            pos += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            # FeedHeader length-delimited submessage
            hdr_len = 0
            shift = 0
            while True:
                if pos >= n or shift > 35:
                    return None
                b = raw_bytes[pos]
                pos += 1
                hdr_len |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            end = pos + hdr_len
            if end > n:
                return None
            while pos < end:
                htag = 0
                shift = 0
                while True:
                    if pos >= end or shift > 63:
                        return None
                    b = raw_bytes[pos]
                    pos += 1
                    htag |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                hfield = htag >> 3
                hwire = htag & 0x07
                if hfield == 3 and hwire == 0:
                    ts = 0
                    shift = 0
                    while True:
                        if pos >= end or shift > 63:
                            return None
                        b = raw_bytes[pos]
                        pos += 1
                        ts |= (b & 0x7F) << shift
                        if not (b & 0x80):
                            break
                        shift += 7
                    return int(ts) if ts > 0 else None
                if hwire == 0:
                    while pos < end and (raw_bytes[pos] & 0x80):
                        pos += 1
                    pos += 1
                elif hwire == 1:
                    pos += 8
                elif hwire == 2:
                    slen = 0
                    shift = 0
                    while True:
                        if pos >= end or shift > 35:
                            return None
                        b = raw_bytes[pos]
                        pos += 1
                        slen |= (b & 0x7F) << shift
                        if not (b & 0x80):
                            break
                        shift += 7
                    pos += slen
                elif hwire == 5:
                    pos += 4
                else:
                    return None
            return None
        if wire_type == 0:
            while pos < n and (raw_bytes[pos] & 0x80):
                pos += 1
            pos += 1
        elif wire_type == 1:
            pos += 8
        elif wire_type == 2:
            slen = 0
            shift = 0
            while True:
                if pos >= n or shift > 35:
                    return None
                b = raw_bytes[pos]
                pos += 1
                slen |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            pos += slen
        elif wire_type == 5:
            pos += 4
        else:
            return None
    return None


def _is_gtfs_rt_stale(
    rt_file: Path | None,
    max_age_secs: int = GTFS_RT_MAX_AGE_SECS,
    *,
    now_ts: float | None = None,
) -> bool:
    """Check GTFS-RT freshness using PB `header.timestamp` (falling back to mtime only if header omits it)."""
    if rt_file is None or not rt_file.exists():
        return True
    ref_now = time.time() if now_ts is None else float(now_ts)
    try:
        raw = rt_file.read_bytes()
    except OSError:
        return True
    if not raw:
        return True
    pb_ts = _read_gtfs_rt_header_timestamp(raw)
    if pb_ts is not None and 1_000_000_000 <= pb_ts <= ref_now + 300.0:
        return (ref_now - float(pb_ts)) > float(max_age_secs)
    try:
        age = ref_now - rt_file.stat().st_mtime
        return age > float(max_age_secs)
    except OSError:
        return True


_GTFS_RT_HTTP_VALIDATORS: dict[str, tuple[str, str | None, str | None]] = {}


def fetch_gtfs_rt_to_path(
    target_path: Path,
    gtfs_rt_url: str = DEFAULT_GTFS_RT_URL,
    timeout_sec: float = 10.0,
) -> bool:
    """Download GTFS-RT protobuf (DELFI-Realtime primary when configured, gzip + conditional GET),
    validate decoding, and atomically replace `target_path`."""
    import gzip as _gzip
    from urllib.parse import urlparse

    raw_bytes: bytes | None = None
    used_source = gtfs_rt_url
    cache_key = str(target_path.resolve())
    have_local = target_path.exists() and target_path.stat().st_size > 0
    prev_val = _GTFS_RT_HTTP_VALIDATORS.get(cache_key) if have_local else None
    prev_src, prev_etag, prev_lm = prev_val if prev_val else (None, None, None)
    new_etag: str | None = None
    new_lm: str | None = None

    # Prefer pluggable Mobilithek DELFI-Realtime connector when MOBILITHEK_DELFI_RT_URL is set.
    if (os.environ.get("MOBILITHEK_DELFI_RT_URL") or "").strip():
        try:
            try:
                from pipeline.delfi_rt_connector import fetch_gtfs_rt_conditional
            except ImportError:
                from delfi_rt_connector import fetch_gtfs_rt_conditional

            fr = fetch_gtfs_rt_conditional(
                timeout_sec=timeout_sec,
                allow_fallback=True,
                etag=prev_etag,
                last_modified=prev_lm,
                validator_source=prev_src,
            )
            if fr.status == 304 and have_local:
                log.debug("GTFS-RT %s returned 304 Not Modified", fr.source)
                return True
            raw_bytes = fr.data
            used_source = fr.source
            new_etag = fr.etag
            new_lm = fr.last_modified
        except Exception as exc:
            log.warning("DELFI connector fetch failed (%s); falling back to %s", exc, gtfs_rt_url)

    if raw_bytes is None:
        headers = {
            "User-Agent": "rtrp-inference-daemon/1.0",
            "Accept-Encoding": "gzip",
        }
        if prev_src == gtfs_rt_url:
            if prev_etag:
                headers["If-None-Match"] = prev_etag
            if prev_lm:
                headers["If-Modified-Since"] = prev_lm
        req = urllib.request.Request(gtfs_rt_url, method="GET", headers=headers)
        host = (urlparse(gtfs_rt_url).hostname or "").lower()
        is_loopback = host in ("127.0.0.1", "localhost", "::1")
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_loopback
            else urllib.request.build_opener()
        )
        try:
            with opener.open(req, timeout=timeout_sec) as resp:
                status = int(resp.getcode() or 200)
                if status == 304 and have_local:
                    log.debug("GTFS-RT %s returned 304 Not Modified", gtfs_rt_url)
                    return True
                if not (200 <= status < 300):
                    log.warning("GTFS-RT fetch %s returned HTTP %s", gtfs_rt_url, status)
                    return False
                body = resp.read()
                enc = (resp.headers.get("Content-Encoding") or "").lower()
                if "gzip" in enc:
                    body = _gzip.decompress(body)
                elif body[:2] == b"\x1f\x8b":
                    try:
                        body = _gzip.decompress(body)
                    except OSError:
                        pass
                raw_bytes = body
                new_etag = resp.headers.get("ETag")
                new_lm = resp.headers.get("Last-Modified")
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and have_local:
                log.debug("GTFS-RT %s returned 304 Not Modified", gtfs_rt_url)
                return True
            log.warning("GTFS-RT fetch %s failed (falling back to cached feed): %s", gtfs_rt_url, exc)
            return False
        except Exception as exc:
            log.warning("GTFS-RT fetch %s failed (falling back to cached feed): %s", gtfs_rt_url, exc)
            return False

    if not raw_bytes:
        log.warning("GTFS-RT fetch %s returned empty body (falling back to cached feed)", used_source)
        return False

    try:
        decode_gtfs_rt_pb(raw_bytes, valid_raw_trip_ids=set())
    except Exception as exc:
        log.warning("Downloaded GTFS-RT from %s failed protobuf validation: %s", used_source, exc)
        return False

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as f:
            f.write(raw_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        _GTFS_RT_HTTP_VALIDATORS[cache_key] = (used_source, new_etag, new_lm)
        log.info("Refreshed GTFS-RT %s (%.1f KiB from %s)", target_path, len(raw_bytes) / 1024.0, used_source)
        return True
    except Exception as exc:
        log.warning("Atomic write of GTFS-RT %s failed: %s", target_path, exc)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _ensure_fresh_gtfs_rt(
    gtfs_rt_path: Path | None,
    reload_url: str | None = None,
    gtfs_rt_url: str = DEFAULT_GTFS_RT_URL,
    max_age_secs: int = GTFS_RT_MAX_AGE_SECS,
    timeout_sec: float = 10.0,
) -> Path | None:
    """Ensure managed GTFS-RT cache is fresh (<= `max_age_secs`), with safe fallback to cached file."""
    rt_file = _resolve_gtfs_rt_path(gtfs_rt_path)
    if not _is_managed_gtfs_rt_path(gtfs_rt_path):
        return rt_file
    if not _is_gtfs_rt_stale(rt_file, max_age_secs=max_age_secs):
        return rt_file

    refresh_url = _derive_rt_refresh_url(reload_url)
    if refresh_url is not None:
        ok, _, _ = trigger_reload_snapshot(refresh_url, timeout_sec=timeout_sec, auth_token="")
        if ok:
            rt_file = _resolve_gtfs_rt_path(gtfs_rt_path)
            if not _is_gtfs_rt_stale(rt_file, max_age_secs=max_age_secs):
                return rt_file

    target_path = (
        gtfs_rt_path
        if gtfs_rt_path is not None
        else (rt_file if rt_file is not None else (LIVE_DIR / "realtime-free.pb"))
    )
    fetch_gtfs_rt_to_path(target_path, gtfs_rt_url=gtfs_rt_url, timeout_sec=timeout_sec)
    return _resolve_gtfs_rt_path(gtfs_rt_path) or (target_path if target_path.exists() else None)


@dataclass
class _TripRtState:
    is_canceled: list[bool]
    d_ris: list[float | None]
    d_obs_up: list[float | None]
    d_obs_arr: list[float | None]
    d_obs_dep: list[float | None]
    dwell_rec: list[float | None]
    obs_age: list[float | None]
    v_delay_intra: list[float | None]
    elapsed: list[int]
    stops_rem: list[int]
    d_obs_origin: list[float | None]
    d_obs_max_so_far: list[float | None]
    d_obs_min_so_far: list[float | None]
    d_obs_delta_3stops: list[float | None]
    n_stops_gained_delay: list[int]
    frac_stops_late: list[float | None]
    last_obs_delay: float | None
    first_obs_delay: float | None = None
    first_obs_ts: float | None = None
    last_obs_ts: float | None = None
    last_obs_pos: list[int | None] | None = None
    n_upstream_canceled: list[int] | None = None
    rem_dwell_slack_ahead: list[float] | None = None
    skipped_stops_ahead: list[int] | None = None
    bypassed_sched_min: list[float] | None = None
    has_direct_obs: list[bool] | None = None
    has_downstream_direct: bool = False


def _scheduled_elapsed_and_rem(
    trip: GtfsTripSchedule,
    pos: int,
    now_min: float,
    delay_offset_min: float = 0.0,
) -> tuple[int, int]:
    """Return `(sched_elapsed, stops_remaining)` from schedule prior to `pos`."""
    sched_elap = 0
    sched_last_p = -1
    cutoff = now_min - 1.5
    for p in range(pos):
        if (trip.dep_mins[p] + delay_offset_min) <= cutoff:
            sched_elap += 1
            sched_last_p = p
    if sched_elap > 0:
        return sched_elap, pos - sched_last_p
    return 0, pos + 1


def _clamp_live_delay(val: float) -> float:
    return max(-5.0, min(240.0, float(val)))


def _build_trip_rt_state(
    upd: GtfsRtTripUpdate,
    trip: GtfsTripSchedule,
    now_min: float,
) -> _TripRtState:
    """Compute exact causal upstream-vs-forecast GTFS-RT state & trajectory along all stops of `trip`."""
    n_st = len(trip.stop_ids)
    cutoff_min = now_min - 1.5
    if upd.canceled:
        n_up_can: list[int] = [0] * n_st
        rem_dw_can: list[float] = [0.0] * n_st
        skip_cnt_can: list[int] = [0] * n_st
        byp_min_can: list[float] = [0.0] * n_st
        acc_can = 0
        acc_dw = 0.0
        acc_byp = 0.0
        for p in range(n_st):
            n_up_can[p] = acc_can
            rem_dw_can[p] = acc_dw
            skip_cnt_can[p] = p
            byp_min_can[p] = acc_byp
            if float(trip.dep_mins[p]) <= cutoff_min:
                acc_can += 1
            acc_dw += max(0.0, float(trip.dep_mins[p] - trip.arr_mins[p]) - 1.0)
            if p + 1 < n_st:
                acc_byp += max(0.0, float(trip.arr_mins[p + 1] - trip.arr_mins[p]))
        return _TripRtState(
            is_canceled=[True] * n_st,
            d_ris=[0.0] * n_st,
            d_obs_up=[None] * n_st,
            d_obs_arr=[None] * n_st,
            d_obs_dep=[None] * n_st,
            dwell_rec=[None] * n_st,
            obs_age=[None] * n_st,
            v_delay_intra=[None] * n_st,
            elapsed=[0] * n_st,
            stops_rem=[p + 1 for p in range(n_st)],
            d_obs_origin=[None] * n_st,
            d_obs_max_so_far=[None] * n_st,
            d_obs_min_so_far=[None] * n_st,
            d_obs_delta_3stops=[None] * n_st,
            n_stops_gained_delay=[0] * n_st,
            frac_stops_late=[None] * n_st,
            last_obs_delay=None,
            last_obs_pos=[None] * n_st,
            n_upstream_canceled=n_up_can,
            rem_dwell_slack_ahead=rem_dw_can,
            skipped_stops_ahead=skip_cnt_can,
            bypassed_sched_min=byp_min_can,
        )

    is_can_l: list[bool] = [False] * n_st
    d_ris_l: list[float | None] = [None] * n_st
    d_up_l: list[float | None] = [None] * n_st
    d_arr_l: list[float | None] = [None] * n_st
    d_dep_l: list[float | None] = [None] * n_st
    dw_rec_l: list[float | None] = [None] * n_st
    obs_age_l: list[float | None] = [None] * n_st
    v_intra_l: list[float | None] = [None] * n_st
    elap_l: list[int] = [0] * n_st
    srem_l: list[int] = [0] * n_st
    traj_orig_l: list[float | None] = [None] * n_st
    traj_max_l: list[float | None] = [None] * n_st
    traj_min_l: list[float | None] = [None] * n_st
    traj_d3_l: list[float | None] = [None] * n_st
    traj_gain_l: list[int] = [0] * n_st
    traj_flate_l: list[float | None] = [None] * n_st
    last_obs_pos_l: list[int | None] = [None] * n_st
    n_up_can_l: list[int] = [0] * n_st
    rem_dw_l: list[float] = [0.0] * n_st
    skip_ahead_l: list[int] = [0] * n_st
    byp_min_l: list[float] = [0.0] * n_st

    run_elapsed = 0
    run_last_pos: int | None = None
    run_last_ts: float | None = None
    run_first_ts: float | None = None
    run_first_d: float | None = None
    run_d_up: float | None = None
    run_d_arr: float | None = None
    run_d_dep: float | None = None
    run_dwell_rec: float | None = None
    last_any_delay: float | None = None
    obs_hist: list[float] = []
    run_max_d: float | None = None
    run_min_d: float | None = None
    run_gained = 0
    run_late_cnt = 0
    s_arr_map = upd.stop_arr_delays
    s_dep_map = upd.stop_dep_delays
    q_arr_map = upd.seq_arr_delays
    q_dep_map = upd.seq_dep_delays
    skip_s = upd.skipped_stops
    skip_q = upd.skipped_seqs

    # Precompute nearest downstream explicit GTFS-RT delay to backfill pruned past stops
    direct_d: list[float | None] = [None] * n_st
    is_skip_pre: list[bool] = [False] * n_st
    for p in range(n_st):
        sid = trip.stop_ids[p]
        par = trip.parent_ids[p]
        gseq = trip.gtfs_seqs[p]
        if (sid in skip_s) or (par in skip_s) or (gseq in skip_q):
            is_skip_pre[p] = True
            continue
        ad_raw = (
            s_arr_map[sid]
            if sid in s_arr_map
            else (s_arr_map[par] if par in s_arr_map else q_arr_map.get(gseq))
        )
        dd_raw = (
            s_dep_map[sid]
            if sid in s_dep_map
            else (s_dep_map[par] if par in s_dep_map else q_dep_map.get(gseq))
        )
        if ad_raw is not None:
            direct_d[p] = _clamp_live_delay(ad_raw)
        elif dd_raw is not None:
            direct_d[p] = _clamp_live_delay(dd_raw)

    has_direct_obs_l = [d is not None for d in direct_d]
    has_downstream_direct_b = any(has_direct_obs_l[1:])
    next_explicit_d: list[float | None] = [None] * n_st
    nxt_d: float | None = None
    for p in range(n_st - 1, -1, -1):
        if direct_d[p] is not None:
            nxt_d = direct_d[p]
        elif not is_skip_pre[p]:
            next_explicit_d[p] = nxt_d

    for p in range(n_st):
        sid = trip.stop_ids[p]
        par = trip.parent_ids[p]
        gseq = trip.gtfs_seqs[p]
        skipped = is_skip_pre[p]
        is_can_l[p] = skipped

        if skipped:
            d_ris_l[p] = 0.0
            continue

        arr_d_raw = (
            s_arr_map[sid]
            if sid in s_arr_map
            else (s_arr_map[par] if par in s_arr_map else q_arr_map.get(gseq))
        )
        dep_d_raw = (
            s_dep_map[sid]
            if sid in s_dep_map
            else (s_dep_map[par] if par in s_dep_map else q_dep_map.get(gseq))
        )
        arr_d = _clamp_live_delay(arr_d_raw) if arr_d_raw is not None else None
        dep_d = _clamp_live_delay(dep_d_raw) if dep_d_raw is not None else None

        # Target-stop forecast delay d_ris (direct -> upstream passed -> preceding forecast -> downstream backfill -> trip delay)
        backfill_d: float | None = None
        if arr_d is not None:
            d_ris_l[p] = arr_d
            last_any_delay = arr_d
        elif dep_d is not None:
            d_ris_l[p] = dep_d
            last_any_delay = dep_d
        elif run_d_up is not None:
            d_ris_l[p] = run_d_up
        elif last_any_delay is not None:
            d_ris_l[p] = last_any_delay
        elif next_explicit_d[p] is not None:
            backfill_d = next_explicit_d[p]
            d_ris_l[p] = backfill_d
        elif upd.trip_delay_min is not None:
            d_ris_l[p] = _clamp_live_delay(upd.trip_delay_min)

        # Bypass diversion anchor: if intermediate stops were SKIPPED (>=10m, >=2 skips, or >=18m bypass span)
        # and DB's post-bypass d_ris[p] is meaningfully lower than stale pre-bypass d_obs_upstream,
        # reset the post-bypass upstream delay state cleanly onto d_ris[p].
        if run_last_pos is not None and run_d_up is not None and d_ris_l[p] is not None:
            max_consec_skip = 0
            cur_consec = 0
            bypassed_sched_min = 0.0
            skip_blk_start: int | None = None
            non_can_between = 0
            for q in range(run_last_pos + 1, p):
                if is_can_l[q]:
                    cur_consec += 1
                    if cur_consec > max_consec_skip:
                        max_consec_skip = cur_consec
                    if skip_blk_start is None:
                        skip_blk_start = q
                else:
                    non_can_between += 1
                    if skip_blk_start is not None:
                        bypassed_sched_min += max(0.0, float(trip.dep_mins[q - 1] - trip.arr_mins[skip_blk_start]))
                        skip_blk_start = None
                    cur_consec = 0
            if skip_blk_start is not None:
                bypassed_sched_min += max(0.0, float(trip.dep_mins[p - 1] - trip.arr_mins[skip_blk_start]))
            bypass_span_min = (
                max(0.0, float(trip.arr_mins[p] - trip.dep_mins[run_last_pos]))
                if max_consec_skip >= 1
                else 0.0
            )
            has_major_bypass = bypassed_sched_min >= 10.0 or max_consec_skip >= 2 or bypass_span_min >= 18.0
            d_ris_val = float(d_ris_l[p])
            should_anchor = (has_major_bypass and d_ris_val <= (run_d_up - 5.0)) or (
                max(bypassed_sched_min, bypass_span_min) >= 20.0 and d_ris_val <= (run_d_up - 2.0)
            )
            if should_anchor:
                anchored_d = d_ris_val
                run_d_up = anchored_d
                run_d_arr = anchored_d
                run_d_dep = anchored_d
                run_dwell_rec = 0.0
                obs_hist = [anchored_d]
                run_max_d = anchored_d
                run_min_d = anchored_d
                run_gained = 0
                run_late_cnt = 1 if anchored_d >= 6.0 else 0
                run_first_d = anchored_d
                run_first_ts = now_min
                run_last_ts = now_min
                obs_age_l[p] = 0.0
                v_intra_l[p] = 0.0

        # Record strictly upstream (< p) passed-stop state BEFORE updating stop p
        last_obs_pos_l[p] = run_last_pos
        start_q = (run_last_pos + 1) if run_last_pos is not None else 0
        n_up_c = 0
        for q in range(p):
            if is_can_l[q] and float(trip.dep_mins[q]) <= cutoff_min:
                n_up_c += 1
        n_up_can_l[p] = n_up_c
        rem_dw = 0.0
        sk_cnt = 0
        byp_m = 0.0
        for q in range(start_q, p):
            rem_dw += max(0.0, float(trip.dep_mins[q] - trip.arr_mins[q]) - 1.0)
            if is_can_l[q]:
                sk_cnt += 1
                byp_m += max(0.0, float(trip.arr_mins[q + 1] - trip.arr_mins[q]))
        rem_dw_l[p] = rem_dw
        skip_ahead_l[p] = sk_cnt
        byp_min_l[p] = byp_m
        elap_l[p] = run_elapsed
        if run_last_pos is not None:
            srem_l[p] = max(1, sum(1 for q in range(run_last_pos + 1, p + 1) if not is_can_l[q]))
        else:
            srem_l[p] = p + 1
        d_up_l[p] = run_d_up
        d_arr_l[p] = run_d_arr
        d_dep_l[p] = run_d_dep
        dw_rec_l[p] = run_dwell_rec
        n_obs = len(obs_hist)
        if n_obs > 0:
            traj_orig_l[p] = obs_hist[0]
            traj_max_l[p] = run_max_d
            traj_min_l[p] = run_min_d
            if n_obs >= 2:
                traj_d3_l[p] = obs_hist[-1] - obs_hist[-min(4, n_obs)]
            traj_gain_l[p] = run_gained
            traj_flate_l[p] = float(run_late_cnt) / float(n_obs)

        if run_last_ts is not None:
            obs_age_l[p] = max(0.0, now_min - run_last_ts)
            if (
                run_first_ts is not None
                and run_first_d is not None
                and run_d_up is not None
                and (run_last_ts - run_first_ts) >= 5.0
            ):
                v_intra_l[p] = float(
                    max(-0.5, min(0.5, (run_d_up - run_first_d) / (run_last_ts - run_first_ts)))
                )

        # Update causal upstream passed-stop state if stop p has already occurred (<= now_min - 90s).
        fallback_d = (
            backfill_d
            if backfill_d is not None
            else (last_any_delay if last_any_delay is not None else run_d_up)
        )
        eff_arr_d = arr_d if arr_d is not None else (fallback_d if dep_d is None else None)
        eff_dep_d = dep_d if dep_d is not None else (fallback_d if arr_d is None else None)
        u_arr_ts = (
            float(trip.arr_mins[p] + eff_arr_d)
            if (eff_arr_d is not None and (trip.arr_mins[p] + eff_arr_d) <= cutoff_min)
            else None
        )
        u_dep_ts = (
            float(trip.dep_mins[p] + eff_dep_d)
            if (eff_dep_d is not None and (trip.dep_mins[p] + eff_dep_d) <= cutoff_min)
            else None
        )
        if u_arr_ts is not None or u_dep_ts is not None:
            obs_ts = u_dep_ts if u_dep_ts is not None else u_arr_ts
            obs_d = float(eff_dep_d) if u_dep_ts is not None else float(eff_arr_d)  # type: ignore[arg-type]
            if obs_hist and obs_d > obs_hist[-1]:
                run_gained += 1
            obs_hist.append(obs_d)
            run_max_d = obs_d if run_max_d is None else max(run_max_d, obs_d)
            run_min_d = obs_d if run_min_d is None else min(run_min_d, obs_d)
            if obs_d >= 6.0:
                run_late_cnt += 1
            run_elapsed += 1
            run_last_pos = p
            run_last_ts = obs_ts
            run_d_up = obs_d
            if run_first_ts is None:
                run_first_ts = obs_ts
                run_first_d = obs_d
            if u_arr_ts is not None:
                run_d_arr = float(eff_arr_d)  # type: ignore[arg-type]
            if u_dep_ts is not None:
                run_d_dep = float(eff_dep_d)  # type: ignore[arg-type]
            if arr_d is not None and dep_d is not None and u_arr_ts is not None and u_dep_ts is not None:
                run_dwell_rec = float(arr_d - dep_d)

    return _TripRtState(
        is_canceled=is_can_l,
        d_ris=d_ris_l,
        d_obs_up=d_up_l,
        d_obs_arr=d_arr_l,
        d_obs_dep=d_dep_l,
        dwell_rec=dw_rec_l,
        obs_age=obs_age_l,
        v_delay_intra=v_intra_l,
        elapsed=elap_l,
        stops_rem=srem_l,
        d_obs_origin=traj_orig_l,
        d_obs_max_so_far=traj_max_l,
        d_obs_min_so_far=traj_min_l,
        d_obs_delta_3stops=traj_d3_l,
        n_stops_gained_delay=traj_gain_l,
        frac_stops_late=traj_flate_l,
        last_obs_delay=run_d_up if run_d_up is not None else last_any_delay,
        first_obs_delay=run_first_d,
        first_obs_ts=run_first_ts,
        last_obs_ts=run_last_ts,
        last_obs_pos=last_obs_pos_l,
        n_upstream_canceled=n_up_can_l,
        rem_dwell_slack_ahead=rem_dw_l,
        skipped_stops_ahead=skip_ahead_l,
        bypassed_sched_min=byp_min_l,
        has_direct_obs=has_direct_obs_l,
        has_downstream_direct=has_downstream_direct_b,
    )


def _resolve_rt_delay_for_stop(
    upd: GtfsRtTripUpdate,
    trip: GtfsTripSchedule,
    stop_pos: int,
    now_min: float | None = None,
) -> tuple[float | None, float | None, float | None, float | None, bool]:
    """Convenience wrapper returning `(d_ris, d_obs_upstream, d_obs_arr_last, d_obs_dep_last, is_canceled)`."""
    st = _build_trip_rt_state(
        upd,
        trip,
        now_min if now_min is not None else float(trip.arr_mins[stop_pos]),
    )
    return (
        st.d_ris[stop_pos],
        st.d_obs_up[stop_pos],
        st.d_obs_arr[stop_pos],
        st.d_obs_dep[stop_pos],
        st.is_canceled[stop_pos],
    )


def _extract_train_num(line_clean: str) -> int | None:
    m = re.search(r"(\d+)$", line_clean or "")
    return int(m.group(1)) if m else None


def _build_live_umlauf_chains(
    trips: Sequence[GtfsTripSchedule],
) -> dict[str, tuple[GtfsTripSchedule, float, float]]:
    """Build 1-to-1 planned Umlauf turnaround chains `b.internal_id -> (a_trip, dwell_min, score)`."""
    a_by_key: dict[tuple[str, str], list[tuple[GtfsTripSchedule, int | None, int]]] = {}
    b_by_key: dict[tuple[str, str], list[tuple[GtfsTripSchedule, int | None, int]]] = {}
    for tr in trips:
        if not tr.station_keys:
            continue
        tn = _extract_train_num(tr.line_clean)
        sk_first = tr.station_keys[0]
        sk_last = tr.station_keys[-1]
        if sk_last:
            a_by_key.setdefault((sk_last, tr.train_cat), []).append((tr, tn, tr.arr_mins[-1]))
        if sk_first:
            b_by_key.setdefault((sk_first, tr.train_cat), []).append((tr, tn, tr.dep_mins[0]))

    cands: list[tuple[float, float, GtfsTripSchedule, GtfsTripSchedule, float]] = []
    for key, b_list in b_by_key.items():
        a_list = a_by_key.get(key)
        if not a_list:
            continue
        a_list.sort(key=lambda x: x[2])
        a_arrs = [x[2] for x in a_list]
        for b_tr, b_tn, b_dep in b_list:
            lo = bisect.bisect_left(a_arrs, b_dep - 65)
            hi = bisect.bisect_right(a_arrs, b_dep - 3)
            for idx in range(lo, hi):
                a_tr, a_tn, a_arr = a_list[idx]
                if a_tr.internal_id == b_tr.internal_id:
                    continue
                if a_tr.agency_name and b_tr.agency_name and a_tr.agency_name != b_tr.agency_name:
                    continue
                dwell_m = float(b_dep - a_arr)
                tn_adj = (a_tn is not None and b_tn is not None and abs(a_tn - b_tn) == 1)
                same_ln = bool(a_tr.line_clean and a_tr.line_clean == b_tr.line_clean)
                same_ow = bool(a_tr.agency_name and a_tr.agency_name == b_tr.agency_name and 5.0 <= dwell_m <= 45.0)
                if not (tn_adj or same_ln or same_ow):
                    continue
                sc = 1.0
                if tn_adj:
                    sc += 4.0
                if same_ln:
                    sc += 2.0
                if a_tn is not None and b_tn is not None and (a_tn % 2) != (b_tn % 2):
                    sc += 1.0
                if a_tr.agency_name and a_tr.agency_name == b_tr.agency_name:
                    sc += 1.0
                sc -= abs(dwell_m - 20.0) / 100.0
                cands.append((sc, -abs(dwell_m - 20.0), a_tr, b_tr, dwell_m))

    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    used_a: set[str] = set()
    used_b: set[str] = set()
    out: dict[str, tuple[GtfsTripSchedule, float, float]] = {}
    for sc, _, a_tr, b_tr, dwell_m in cands:
        if a_tr.internal_id not in used_a and b_tr.internal_id not in used_b:
            used_a.add(a_tr.internal_id)
            used_b.add(b_tr.internal_id)
            out[b_tr.internal_id] = (a_tr, dwell_m, float(sc))
    return out


def _build_live_wing_partners(trips: Sequence[GtfsTripSchedule]) -> dict[str, GtfsTripSchedule]:
    """Identify Fluegelung wing-partner trips sharing >=2 identical (station_key, arr, dep) stops."""
    stop_sig_trips: dict[tuple[str, str, int, int], list[GtfsTripSchedule]] = {}
    for tr in trips:
        for pos in range(len(tr.stop_ids)):
            sk = tr.station_keys[pos]
            if sk:
                stop_sig_trips.setdefault((tr.feed, sk, tr.arr_mins[pos], tr.dep_mins[pos]), []).append(tr)
    pair_cnt: dict[tuple[str, str], tuple[int, GtfsTripSchedule]] = {}
    for lst in stop_sig_trips.values():
        if len(lst) < 2 or len(lst) > 6:
            continue
        for i in range(len(lst)):
            for j in range(len(lst)):
                if i == j or lst[i].internal_id == lst[j].internal_id:
                    continue
                k = (lst[i].internal_id, lst[j].internal_id)
                prev = pair_cnt.get(k)
                pair_cnt[k] = (1 if prev is None else prev[0] + 1, lst[j])
    partners: dict[str, GtfsTripSchedule] = {}
    for (iid_a, _iid_b), (cnt, tr_b) in pair_cnt.items():
        if cnt >= 2 and iid_a not in partners:
            partners[iid_a] = tr_b
    return partners


def _shift_pmf20_rightward(pmf_row: np.ndarray, shift_min: float) -> np.ndarray:
    """Shift a 20-bin delay PMF rightward by `shift_min` minutes via linear interpolation on centers."""
    if shift_min <= 0.0:
        return pmf_row
    centers = RTRP_BIN_CENTERS_NP
    out = np.zeros(RTRP_NUM_BINS, dtype=np.float64)
    for b in range(RTRP_NUM_BINS):
        p = float(pmf_row[b])
        if p <= 0.0:
            continue
        c_s = float(centers[b]) + shift_min
        if c_s >= float(centers[-1]):
            out[-1] += p
            continue
        hi = int(np.searchsorted(centers, c_s, side="right"))
        hi = max(1, min(RTRP_NUM_BINS - 1, hi))
        lo = hi - 1
        span = max(1e-9, float(centers[hi] - centers[lo]))
        w_hi = max(0.0, min(1.0, (c_s - float(centers[lo])) / span))
        out[lo] += p * (1.0 - w_hi)
        out[hi] += p * w_hi
    s = float(out.sum())
    return out / s if s > 0.0 else pmf_row


def _shift_pmf20_rightward_batch(pmf_sub: np.ndarray, shift_arr: np.ndarray) -> np.ndarray:
    """Vectorized batch rightward shift of 20-bin delay PMFs via linear interpolation on centers."""
    m = len(pmf_sub)
    if m == 0:
        return pmf_sub
    centers = RTRP_BIN_CENTERS_NP
    c_shifted = centers[None, :] + shift_arr[:, None]  # [M, 20]
    out = np.zeros_like(pmf_sub, dtype=np.float64)
    sat = c_shifted >= float(centers[-1])
    hi = np.clip(np.searchsorted(centers, c_shifted, side="right"), 1, RTRP_NUM_BINS - 1)
    lo = hi - 1
    c_lo = centers[lo]
    c_hi = centers[hi]
    w_hi = np.clip((c_shifted - c_lo) / np.maximum(1e-9, c_hi - c_lo), 0.0, 1.0)
    rows = np.arange(m)[:, None]
    np.add.at(out, (rows, lo), np.where(sat, 0.0, pmf_sub * (1.0 - w_hi)))
    np.add.at(out, (rows, hi), np.where(sat, 0.0, pmf_sub * w_hi))
    out[:, -1] += np.sum(np.where(sat, pmf_sub, 0.0), axis=1)
    rs = out.sum(axis=1, keepdims=True)
    return np.where(rs > 0.0, out / np.maximum(rs, 1e-12), pmf_sub)


def _apply_post_prediction_guards(
    pmf_20: np.ndarray,
    p_cancel: np.ndarray,
    feature_dict: dict[str, np.ndarray],
    unobserved_inprog_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply continuous w_live(h, ris_age) physical guards for dwell recovery (Rank 4) and severe delays (Rank 6)."""
    pmf = np.asarray(pmf_20, dtype=np.float64).copy()
    p_can = np.asarray(p_cancel, dtype=np.float64).copy()
    n = len(pmf)
    if n == 0:
        return pmf, p_can

    is_can = np.nan_to_num(feature_dict["is_canceled_ris"], nan=0.0) >= 0.5
    has_ris = np.nan_to_num(feature_dict["has_ris_snapshot"], nan=0.0) >= 0.5
    d_ris = np.nan_to_num(feature_dict["d_ris"], nan=0.0).astype(np.float64)
    d_up = feature_dict["d_obs_upstream"].astype(np.float64)
    h_arr = np.clip(np.nan_to_num(feature_dict["h_arr_min"], nan=30.0).astype(np.float64), 5.0, 210.0)
    ris_age_raw = feature_dict.get("ris_age_min")
    ris_age = (
        np.clip(np.nan_to_num(ris_age_raw, nan=1.0).astype(np.float64), 0.0, 720.0)
        if ris_age_raw is not None
        else np.zeros(n, dtype=np.float64)
    )
    active = (~is_can) & (~unobserved_inprog_mask) & has_ris
    w_live = np.clip(np.exp(-h_arr / 150.0) * np.exp(-ris_age / 90.0), 0.25, 0.85)

    # Rank 4: Active planned dwell recovery without skip — continuous horizon/RIS-age blend to prevent upward blowup
    rec_mask = active & np.isfinite(d_up) & (d_up >= 25.0) & (d_ris <= (d_up - 8.0))
    if np.any(rec_mask):
        means = pmf @ RTRP_BIN_CENTERS_NP
        viol = rec_mask & (means > d_up + 3.0)
        if np.any(viol):
            idx = np.where(viol)[0]
            anchor = np.maximum(0.0, 0.6 * d_up[idx] + 0.4 * np.maximum(0.0, d_ris[idx]))
            sigma = np.maximum(4.0, 0.25 * np.sqrt(h_arr[idx]))
            g_logits = -0.5 * ((RTRP_BIN_CENTERS_NP[None, :] - anchor[:, None]) / sigma[:, None]) ** 2
            g_logits -= np.max(g_logits, axis=1, keepdims=True)
            g_pmf = np.exp(g_logits)
            g_pmf /= np.maximum(g_pmf.sum(axis=1, keepdims=True), 1e-12)
            wl = np.maximum(0.55, w_live[idx])[:, None]
            blended = (1.0 - wl) * pmf[idx] + wl * g_pmf
            pmf[idx] = blended / np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)

    # Rank 6: Explicit severe live delay (d_ris >= 15m) — continuous freshness-scaled lower floor
    sev_mask = active & (d_ris >= 15.0)
    if np.any(sev_mask):
        means = pmf @ RTRP_BIN_CENTERS_NP
        fresh_mult = 0.85 * np.clip(np.exp(-np.maximum(0.0, ris_age - 30.0) / 180.0), 0.5, 1.0)
        target_floor = np.minimum(209.0, fresh_mult * d_ris)
        viol = sev_mask & (means < target_floor)
        if np.any(viol):
            idx = np.where(viol)[0]
            cur_mean = means[idx]
            shift = np.maximum(target_floor[idx] - cur_mean, 0.90 * d_ris[idx] - cur_mean)
            shifted = _shift_pmf20_rightward_batch(pmf[idx], shift)
            new_mean = shifted @ RTRP_BIN_CENTERS_NP
            top_center = float(RTRP_BIN_CENTERS_NP[-1])
            need_top = (new_mean < target_floor[idx]) & (new_mean < top_center - 1e-6)
            if np.any(need_top):
                w_top = np.clip(
                    (target_floor[idx][need_top] - new_mean[need_top]) / np.maximum(1e-6, top_center - new_mean[need_top]),
                    0.0,
                    1.0,
                )
                sub = shifted[need_top] * (1.0 - w_top[:, None])
                sub[:, -1] += w_top
                shifted[need_top] = sub / np.maximum(sub.sum(axis=1, keepdims=True), 1e-12)
            pmf[idx] = shifted

    return pmf, p_can


def _apply_per_trip_mrt_smoothing(
    pmf_20: np.ndarray,
    candidates: Sequence[tuple[int, float, GtfsTripSchedule, int]],
    feature_dict: dict[str, np.ndarray],
    trip_rt_states: dict[str, _TripRtState],
    elapsed_pruned_mask: np.ndarray | None = None,
) -> np.ndarray:
    """O(N) vectorized per-trip MRT / dwell-floor smoothing clamping impossible negative recovery jumps > r_max."""
    n = len(pmf_20)
    if n < 2:
        return pmf_20
    pmf = pmf_20
    is_can = np.nan_to_num(feature_dict["is_canceled_ris"], nan=0.0) >= 0.5
    d_ris = np.nan_to_num(feature_dict["d_ris"], nan=0.0).astype(np.float64)
    has_ris = np.nan_to_num(feature_dict["has_ris_snapshot"], nan=0.0) >= 0.5
    seg_res = np.maximum(0.0, np.nan_to_num(feature_dict["seg_sched_reserve_min"], nan=0.0).astype(np.float64))
    means = pmf @ RTRP_BIN_CENTERS_NP

    prev_tid = ""
    prev_i = -1
    prev_pos = -1
    prev_trip: GtfsTripSchedule | None = None

    shift_rows: list[int] = []
    shift_vals: list[float] = []

    for i, (_prio, _prox, trip, pos) in enumerate(candidates):
        if is_can[i]:
            continue
        tid = trip.internal_id
        if tid == prev_tid and prev_trip is trip and pos > prev_pos:
            rt_st = trip_rt_states.get(tid)
            # Bypass stops allow delay jump resets; don't enforce pre-bypass MRT ceiling across skipped blocks
            has_skip = rt_st is not None and any(rt_st.is_canceled[q] for q in range(prev_pos + 1, pos))
            prev_is_pruned_elapsed = elapsed_pruned_mask is not None and bool(elapsed_pruned_mask[prev_i])
            if not has_skip and not prev_is_pruned_elapsed:
                inter_dwell = 0.0
                rec_dwell = 0.0
                for q in range(prev_pos + 1, pos):
                    dw = max(0.0, float(trip.dep_mins[q] - trip.arr_mins[q]))
                    inter_dwell += dw
                    rec_dwell += max(0.0, dw - 2.0)
                t_run = max(1.0, float(trip.arr_mins[pos] - trip.dep_mins[prev_pos]) - inter_dwell)
                r_max_phys = max(2.0, 0.12 * t_run) + rec_dwell + float(seg_res[i]) * float(pos - prev_pos) + 1.0
                if has_ris[prev_i] and has_ris[i]:
                    r_max = max(r_max_phys, max(0.0, float(d_ris[prev_i]) - float(d_ris[i])) + 1.0)
                else:
                    r_max = r_max_phys
                floor_mu = float(means[prev_i]) - r_max
                if means[i] < floor_mu - 0.5:
                    delta = floor_mu - float(means[i])
                    shift_rows.append(i)
                    shift_vals.append(delta)
                    means[i] = min(float(RTRP_BIN_CENTERS_NP[-1]), float(means[i]) + delta)
        prev_tid = tid
        prev_i = i
        prev_pos = pos
        prev_trip = trip

    if shift_rows:
        idx = np.asarray(shift_rows, dtype=np.int64)
        sh = np.asarray(shift_vals, dtype=np.float64)
        pmf = pmf.copy()
        pmf[idx] = _shift_pmf20_rightward_batch(pmf[idx], sh)
    return pmf


def _trip_ris_rev_key(service_date: date, trip: GtfsTripSchedule, seq: int) -> str:
    day_off = int(round(float(trip.service_day_offset) / 1440.0))
    trip_date_iso = (service_date + timedelta(days=day_off)).isoformat()
    return f"{trip_date_iso}|{trip.feed}:{trip.raw_trip_id}|{seq}|1"


def _update_ris_rev_dict(
    store: dict[str, tuple[int, int, float, float | None, int | None, int]],
    updates: Sequence[tuple[str, int, float, int]],
    now_ts: int,
    *,
    explicit_ts: bool = True,
    dirty_out: list[tuple[str, tuple[int, int, float, float | None, int | None, int]]] | None = None,
) -> dict[str, tuple[int, int, float, float | None, int | None, int]]:
    out: dict[str, tuple[int, int, float, float | None, int | None, int]] = {}
    for rkey, rts, dr, p_chg in updates:
        if not rkey or rts <= 0 or rts > now_ts:
            continue
        p_i = 1 if int(p_chg) else 0
        cur = store.get(rkey)
        changed = False
        if cur is None:
            store[rkey] = (1, int(rts), float(dr), None, None, p_i)
            changed = True
        elif int(rts) > cur[1]:
            if explicit_ts or abs(float(dr) - cur[2]) > 1e-6 or p_i != cur[5]:
                store[rkey] = (cur[0] + 1, int(rts), float(dr), cur[2], cur[1], p_i)
                changed = True
        elif int(rts) == cur[1] and (abs(float(dr) - cur[2]) > 1e-6 or p_i != cur[5]):
            store[rkey] = (cur[0], cur[1], float(dr), cur[3], cur[4], p_i)
            changed = True
        out[rkey] = store[rkey]
        if changed and dirty_out is not None:
            dirty_out.append((rkey, store[rkey]))
    return out


def _compute_ris_vel_from_rec(rec: tuple[int, int, float, float | None, int | None, int] | None) -> float:
    if rec is None:
        return math.nan
    upd_cnt, last_ts, last_d, prev_d, prev_ts, _ = rec
    if upd_cnt < 2 or prev_d is None or prev_ts is None:
        return math.nan
    dt_h = max((int(last_ts) - int(prev_ts)) / 3600.0, 1.0 / 60.0)
    vel = (float(last_d) - float(prev_d)) / dt_h
    return float(max(-120.0, min(120.0, vel)))


def _apply_msg_codes_to_arrays(
    idx: int,
    codes: Iterable[int],
    is_canceled_flag: bool,
    has_msg_code: np.ndarray,
    n_msg_codes: np.ndarray,
    msg_infra_fault: np.ndarray,
    msg_rolling_stock: np.ndarray,
    msg_dispatch_congestion: np.ndarray,
    msg_weather_external: np.ndarray,
    msg_cancellation_notice: np.ndarray,
) -> None:
    uniq = {int(c) for c in codes if int(c) > 0}
    if uniq:
        has_msg_code[idx] = 1.0
        n_msg_codes[idx] = float(len(uniq))
        msg_infra_fault[idx] = 1.0 if any(c in V5_MSG_INFRA_CODES for c in uniq) else 0.0
        msg_rolling_stock[idx] = 1.0 if any(c in V5_MSG_RS_CODES for c in uniq) else 0.0
        msg_dispatch_congestion[idx] = 1.0 if any(c in V5_MSG_DISP_CODES for c in uniq) else 0.0
        msg_weather_external[idx] = 1.0 if any(c in V5_MSG_WX_CODES for c in uniq) else 0.0
    else:
        has_msg_code[idx] = 0.0
        n_msg_codes[idx] = 0.0
        msg_infra_fault[idx] = 0.0
        msg_rolling_stock[idx] = 0.0
        msg_dispatch_congestion[idx] = 0.0
        msg_weather_external[idx] = 0.0
    msg_cancellation_notice[idx] = (
        1.0 if (is_canceled_flag or any(c in V5_MSG_CAN_CODES for c in uniq)) else 0.0
    )


def _plat_diff_str_or_num(pp_s: str, cp_s: str) -> bool:
    pp_c = pp_s.strip()
    cp_c = cp_s.strip()
    if not pp_c or not cp_c:
        return False
    pp_n = _extract_track_num_py(pp_c)
    cp_n = _extract_track_num_py(cp_c)
    if pp_n is not None and cp_n is not None:
        return pp_n != cp_n
    return pp_c != cp_c


def _build_v5_pre_ob_trip_prefix(
    trip: GtfsTripSchedule,
    tnum_hint: str,
    snapshot_ts: int,
    service_date: date,
    ref_stores: ReferenceStores,
    fchg_poller: DbTimetablesFchgPoller | None,
    ris_rev_map: dict[str, tuple[int, int, float, float | None, int | None, int]],
) -> tuple[list[bool], list[frozenset[int]]]:
    """Compute per-stop causal `(plat_changed_upstream, fchg_msg_codes_prefix)` for `trip`."""
    n_st = len(trip.stop_ids)
    plat_up_prefix: list[bool] = [False] * n_st
    stop_slots: list[tuple[bool, list[int]]] = [(False, [])] * n_st
    any_stop_slot = False
    has_up_plat = False

    for q in range(n_st):
        plat_up_prefix[q] = has_up_plat
        q_sk = trip.station_keys[q]
        q_eva = ref_stores.station_eva_map.get(q_sk, "") if q_sk else ""
        q_plat_chg = False
        fchg_has_eva = fchg_poller is not None and bool(q_eva) and (q_eva in fchg_poller.hub_msgs)
        if fchg_poller is not None and q_eva:
            pc_q = fchg_poller.lookup_platform_change_for_stop(
                q_eva,
                trip.train_cat,
                trip.arr_mins[q],
                trip.dep_mins[q],
                tnum_hint=tnum_hint,
            )
            if pc_q is not None and pc_q[2] <= snapshot_ts and _plat_diff_str_or_num(pc_q[0], pc_q[1]):
                q_plat_chg = True
            found_q, codes_q = fchg_poller.get_ride_msg_codes_for_stop(
                q_eva,
                trip.train_cat,
                trip.arr_mins[q],
                trip.dep_mins[q],
                snapshot_ts,
                tnum_hint=tnum_hint,
            )
            stop_slots[q] = (found_q, codes_q)
            if found_q:
                any_stop_slot = True
        if not q_plat_chg and not fchg_has_eva:
            r_rec = ris_rev_map.get(_trip_ris_rev_key(service_date, trip, trip.gtfs_seqs[q]))
            if r_rec is not None and r_rec[1] <= snapshot_ts and r_rec[5] == 1:
                q_plat_chg = True
        if q_plat_chg:
            has_up_plat = True

    codes_prefix: list[frozenset[int]] = []
    if any_stop_slot:
        cum_codes: set[int] = set()
        for q in range(n_st):
            for c_val in stop_slots[q][1]:
                if c_val > 0:
                    cum_codes.add(int(c_val))
            codes_prefix.append(frozenset(cum_codes))
    elif fchg_poller is not None:
        rid_codes = frozenset(
            c for c in fchg_poller.get_ride_instance_msg_codes(trip.train_cat, tnum_hint, snapshot_ts, rid_hint=trip.raw_trip_id) if c > 0
        )
        codes_prefix = [rid_codes] * n_st
    else:
        codes_prefix = [frozenset()] * n_st
    return plat_up_prefix, codes_prefix


def _build_v5_ob_trip_prefix(
    trip: GtfsTripSchedule,
    tnum_hint: str,
    snapshot_ts: int,
    ref_stores: ReferenceStores,
    openboards_poller: Any,
) -> tuple[list[bool], list[frozenset[int]]]:
    """Compute per-stop causal OpenBoards `(plat_changed_upstream, ris_codes_prefix)` for `trip`."""
    n_st = len(trip.stop_ids)
    ob_plat_up: list[bool] = [False] * n_st
    ob_codes_prefix: list[frozenset[int]] = []
    has_up_plat = False
    cum_codes: set[int] = set()
    for q in range(n_st):
        ob_plat_up[q] = has_up_plat
        q_sk = trip.station_keys[q]
        q_eva = ref_stores.station_eva_map.get(q_sk, "") if q_sk else ""
        upd_q = (
            openboards_poller.lookup_for_stop(
                q_eva,
                trip.train_cat,
                trip.arr_mins[q],
                trip.dep_mins[q],
                tnum_hint=tnum_hint,
            )
            if (q_eva and openboards_poller is not None)
            else None
        )
        if upd_q is not None and upd_q.updated_ts <= snapshot_ts:
            if upd_q.platform_planned and upd_q.platform_actual and _plat_diff_str_or_num(
                upd_q.platform_planned, upd_q.platform_actual
            ):
                has_up_plat = True
            for rc in (upd_q.ris_codes or ()):
                if int(rc) > 0:
                    cum_codes.add(int(rc))
        ob_codes_prefix.append(frozenset(cum_codes))
    return ob_plat_up, ob_codes_prefix


def run_inference_cycle(
    out_path: Path,
    gtfs_cache: GtfsDayCache,
    ref_stores: ReferenceStores,
    model_engine: LiveModelEngine,
    state: DaemonState,
    gtfs_rt_path: Path | None = None,
    reload_url: str | None = None,
    reload_timeout: float = 5.0,
    horizon_min: int = 240,
    lookback_min: int = 15,
    max_events: int = 150_000,
    now_utc: datetime | None = None,
    refresh_gtfs_rt: bool = True,
    gtfs_rt_url: str = DEFAULT_GTFS_RT_URL,
    gtfs_rt_max_age_secs: int = GTFS_RT_MAX_AGE_SECS,
    gtfs_rt_timeout: float = 10.0,
    weather_store: LiveWeatherStore | None = None,
    fetch_weather: bool = True,
    enable_db_fchg: bool = True,
    enable_strecken_info: bool = True,
    enable_openboards: bool = True,
    enable_online_calib: bool = True,
    enable_shadow_ab: bool = True,
    rtrp_version: int = RTRP_VERSION,
    openboards_archive_dir: Path | None = None,
    promote_ob_real_upstream: bool = False,
) -> dict[str, Any]:
    """Run one complete live causal v2 inference + RTRP v1 snapshot + optional HTTP hot-reload cycle."""
    t_cycle = time.time()
    tier = model_engine.load()
    is_v7 = bool(getattr(model_engine, "is_v7", False))
    is_v6 = is_v7 or bool(getattr(model_engine, "is_v6", False))
    is_v5 = is_v6 or (model_engine.schema_version == "5.0") or bool(getattr(model_engine, "is_v5", False))
    is_v4 = is_v5 or (model_engine.schema_version == "4.0") or model_engine.is_v4
    ref_stores.load(
        prefer_v2=(tier in ("iter9_ens", "iter8", "iter5")),
        prefer_v5=is_v5,
        prefer_v6=is_v6,
        prefer_v7=is_v7,
    )

    dt_utc = now_utc or datetime.now(tz=timezone.utc)
    dt_berlin = dt_utc.astimezone(BERLIN_TZ)
    service_date = dt_berlin.date()
    prev_service_date = service_date - timedelta(days=1)
    prev_date_iso = prev_service_date.isoformat()
    cur_yyyymmdd = service_date.strftime("%Y%m%d")
    prev_yyyymmdd = prev_service_date.strftime("%Y%m%d")
    next_yyyymmdd = (service_date + timedelta(days=1)).strftime("%Y%m%d")
    now_min = dt_berlin.hour * 60 + dt_berlin.minute + dt_berlin.second / 60.0
    is_weekend = 1 if service_date.weekday() >= 5 else 0
    snapshot_ts = int(dt_utc.timestamp())

    win_lo = now_min - float(lookback_min)
    win_hi = now_min + float(horizon_min)
    need_next_day = win_hi >= 1440.0
    need_prev_day = (now_min < 240.0) or (win_lo < 240.0)

    # 1. Load GTFS active day schedule (cached across polls; include D-1 when near/past midnight for calibration settlement)
    t_stage_gtfs = time.time()
    import inspect as _inspect

    _el_params = _inspect.signature(gtfs_cache.ensure_loaded).parameters
    _accepts_prev = ("need_prev_day" in _el_params) or any(
        p.kind == _inspect.Parameter.VAR_KEYWORD for p in _el_params.values()
    )
    if _accepts_prev and need_prev_day:
        trips = gtfs_cache.ensure_loaded(
            service_date,
            need_next_day=need_next_day,
            need_prev_day=True,
        )
    else:
        trips = gtfs_cache.ensure_loaded(service_date, need_next_day=need_next_day)
    gtfs_load_s = time.time() - t_stage_gtfs
    active_raw_tids = {t.raw_trip_id for t in trips if t.service_day_offset <= 0}
    extra_dates: set[str] = set()
    if need_prev_day:
        extra_dates.add(prev_yyyymmdd)
    if need_next_day:
        extra_dates.add(next_yyyymmdd)

    # 2. Refresh (if stale & managed) and decode live GTFS-RT feed (graceful fallback if missing/corrupt)
    t_stage_rt = time.time()
    if refresh_gtfs_rt:
        rt_file = _ensure_fresh_gtfs_rt(
            gtfs_rt_path=gtfs_rt_path,
            reload_url=reload_url,
            gtfs_rt_url=gtfs_rt_url,
            max_age_secs=gtfs_rt_max_age_secs,
            timeout_sec=gtfs_rt_timeout,
        )
    else:
        rt_file = _resolve_gtfs_rt_path(gtfs_rt_path)
    rt_feed: GtfsRtFeed | None = None
    if rt_file is not None:
        try:
            t_rt = time.time()
            rt_feed = decode_gtfs_rt_pb(
                rt_file.read_bytes(),
                target_yyyymmdd=cur_yyyymmdd,
                valid_raw_trip_ids=active_raw_tids if active_raw_tids else None,
                extra_yyyymmdd=extra_dates if extra_dates else None,
            )
            log.info(
                "Decoded GTFS-RT %s: %d entities, %d matched rail trip updates in %.2fs",
                rt_file.name,
                rt_feed.total_entities,
                len(rt_feed.updates_by_raw_trip),
                time.time() - t_rt,
            )
        except Exception as exc:
            log.warning("Failed to decode GTFS-RT %s (continuing without live overlay): %s", rt_file, exc)
            rt_feed = None
    else:
        log.info("No realtime-free.pb found; running schedule + prior/ML inference without GTFS-RT overlay")
    rt_fetch_decode_s = time.time() - t_stage_rt

    # Stamp RTRP honestly with the decoded PB header.timestamp (when sane); keep cycle_start_ts for causal ages.
    pb_feed_ts: int | None = (
        int(rt_feed.timestamp)
        if (rt_feed is not None and rt_feed.timestamp is not None and int(rt_feed.timestamp) >= 1_000_000_000)
        else None
    )
    cycle_start_ts = snapshot_ts
    rtrp_snapshot_ts = (
        pb_feed_ts
        if (pb_feed_ts is not None and pb_feed_ts <= cycle_start_ts + 300)
        else cycle_start_ts
    )
    rtrp_horizon_end_ts = rtrp_snapshot_ts + int(horizon_min) * 60

    t_stage_cand = time.time()

    rt_updates = rt_feed.updates_by_raw_trip if rt_feed is not None else {}
    rt_updates_by_dt = rt_feed.updates_by_date_trip if rt_feed is not None else {}

    def _lookup_rt_upd(tr: GtfsTripSchedule) -> GtfsRtTripUpdate | None:
        if tr.service_day_offset == 0:
            return (
                rt_updates_by_dt.get((cur_yyyymmdd, tr.raw_trip_id))
                or rt_updates_by_dt.get((None, tr.raw_trip_id))
                or rt_updates.get(tr.raw_trip_id)
            )
        if tr.service_day_offset < 0:
            return (
                rt_updates_by_dt.get((prev_yyyymmdd, tr.raw_trip_id))
                or rt_updates_by_dt.get((None, tr.raw_trip_id))
            )
        return None

    rt_feed_age_min = (
        min(720.0, max(0.0, (snapshot_ts - rt_feed.timestamp) / 60.0))
        if (rt_feed is not None and rt_feed.timestamp is not None)
        else 1.0
    )

    # 3. Collect active trip-stop candidates inside [now_min - lookback, now_min + horizon],
    # plus causal hub/line/corridor shock histories (<= now_min - 90s) and late FV conflicts (>= 10m).
    trip_groups: list[tuple[int, float, str, list[tuple[float, GtfsTripSchedule, int]]]] = []
    hub_tot_cnt: dict[str, int] = {}
    hub_late_cnt: dict[str, int] = {}
    hub_arr_hist: dict[str, list[tuple[float, float]]] = {}
    hub_can_60: dict[str, int] = {}
    line_arr_60: dict[tuple[str, str], list[float]] = {}
    line_can_60: dict[tuple[str, str], int] = {}
    seg_arr_60: dict[tuple[str, str], list[float]] = {}
    fv_station_conflicts: dict[str, list[tuple[int, float, str]]] = {}
    fv_disrupted_by_sk: dict[str, list[tuple[int, str, str, str]]] = {}
    st_arr_by_seg: dict[tuple[str, str], list[tuple[int, float, float, str]]] = {}
    ring_observations: list[tuple[str, int, str, str, str, float | None, bool]] = []
    eva_tn_observations: list[tuple[str, int, str, str, bool]] = []
    owner_can_3h: dict[int, int] = {}
    owner_tot_3h: dict[int, int] = {}
    calib_settled_obs: list[tuple[str, float, int]] = []
    shadow_settled_map: dict[str, tuple[float, int]] = {}
    trip_rt_states: dict[str, _TripRtState] = {}
    matched_rt_trips = 0
    cutoff_min = now_min - 1.5
    cur_hour_epoch = int((snapshot_ts - 90) // 3600)
    cur_day_epoch = int((snapshot_ts - 90) // 86400)
    end_day_1d = int((snapshot_ts - 86400) // 86400) - 1
    svc_day_midnight_epoch = int(
        datetime(service_date.year, service_date.month, service_date.day, tzinfo=BERLIN_TZ).timestamp()
    )
    svc_date_iso = service_date.isoformat()

    for trip in trips:
        upd = _lookup_rt_upd(trip)
        rt_st: _TripRtState | None = None
        n_st = len(trip.stop_ids)
        trip_svc_iso = svc_date_iso if trip.service_day_offset >= 0 else prev_date_iso
        trip_base_iid = (
            trip.internal_id[:-2]
            if (trip.service_day_offset < 0 and trip.internal_id.endswith("-1"))
            else trip.internal_id
        )
        if upd is not None:
            matched_rt_trips += 1
            rt_st = _build_trip_rt_state(upd, trip, now_min)
            trip_rt_states[trip.internal_id] = rt_st

            s_arr_map = upd.stop_arr_delays
            q_arr_map = upd.seq_arr_delays
            s_dep_map = upd.stop_dep_delays
            q_dep_map = upd.seq_dep_delays
            ln_key = (trip.train_cat, trip.line_clean)
            own_i = ref_stores.resolve_owner_idx(
                trip.agency_name, trip.train_cat, trip.route_type_token, trip.line_clean
            )
            tnum_trip = _extract_train_num(trip.raw_trip_id) or (
                None if trip.is_regional else _extract_train_num(trip.line_clean)
            )
            tnum_trip_s = str(tnum_trip) if tnum_trip is not None else ""
            for pos in range(n_st):
                sk = trip.station_keys[pos]
                prev_sk = trip.station_keys[pos - 1] if pos > 0 else ""
                next_sk = trip.station_keys[pos + 1] if (pos + 1) < n_st else ""
                am = trip.arr_mins[pos]
                dm = trip.dep_mins[pos]
                eva_pos = ref_stores.station_eva_map.get(sk, "") if sk else ""
                if upd.canceled or rt_st.is_canceled[pos]:
                    if (now_min - 60.0) <= am <= cutoff_min:
                        if sk:
                            hub_can_60[sk] = hub_can_60.get(sk, 0) + 1
                        if trip.line_clean:
                            line_can_60[ln_key] = line_can_60.get(ln_key, 0) + 1
                    if own_i > 0 and (now_min - 180.0) <= am <= cutoff_min:
                        owner_can_3h[own_i] = owner_can_3h.get(own_i, 0) + 1
                        owner_tot_3h[own_i] = owner_tot_3h.get(own_i, 0) + 1
                    if am <= cutoff_min:
                        ev_k = f"{trip_svc_iso}|{trip_base_iid}|{pos}"
                        sched_ts_can = int(svc_day_midnight_epoch + am * 60)
                        if sched_ts_can <= snapshot_ts - CALIB_SETTLE_LAG_SECS:
                            calib_settled_obs.append((ev_k, 0.0, sched_ts_can, 1))
                            shadow_settled_map[ev_k] = (0.0, 1)
                            if need_prev_day and trip.service_day_offset == 0 and trip.dep_mins[0] <= 300:
                                alt_can_k = f"{prev_date_iso}|{trip.internal_id}+1|{pos}"
                                calib_settled_obs.append((alt_can_k, 0.0, sched_ts_can, 1))
                                shadow_settled_map[alt_can_k] = (0.0, 1)
                        if sk:
                            hr_ep = int((svc_day_midnight_epoch + am * 60) // 3600)
                            ring_observations.append((ev_k, hr_ep, trip.train_cat, trip.line_clean, sk, None, True))
                            if eva_pos and tnum_trip_s:
                                d_ep = int((svc_day_midnight_epoch + am * 60.0) // 86400)
                                eva_tn_observations.append((ev_k, d_ep, eva_pos, tnum_trip_s, True))
                    if not trip.is_regional and sk and am <= cutoff_min:
                        fv_disrupted_by_sk.setdefault(sk, []).append((dm, prev_sk, next_sk, trip.internal_id))
                    continue
                sid = trip.stop_ids[pos]
                par = trip.parent_ids[pos]
                gseq = trip.gtfs_seqs[pos]
                ad = (
                    s_arr_map[sid]
                    if sid in s_arr_map
                    else (s_arr_map[par] if par in s_arr_map else q_arr_map.get(gseq))
                )
                dd = (
                    s_dep_map[sid]
                    if sid in s_dep_map
                    else (s_dep_map[par] if par in s_dep_map else q_dep_map.get(gseq))
                )
                st_obs_d: float | None = None
                if dd is not None and (float(dm) + float(dd)) <= cutoff_min:
                    st_obs_d = float(dd)
                elif ad is not None and (float(am) + float(ad)) <= cutoff_min:
                    st_obs_d = float(ad)
                if prev_sk and sk and st_obs_d is not None:
                    st_arr_by_seg.setdefault((prev_sk, sk), []).append((am, st_obs_d, float(am) + st_obs_d, trip.internal_id))
                if ad is not None:
                    arr_act = float(am) + float(ad)
                    ad_c = max(-15.0, min(240.0, float(ad)))
                    if own_i > 0 and (now_min - 180.0) <= arr_act <= cutoff_min:
                        owner_tot_3h[own_i] = owner_tot_3h.get(own_i, 0) + 1
                    if arr_act <= cutoff_min and sk:
                        hr_ep = int((svc_day_midnight_epoch + arr_act * 60.0) // 3600)
                        ev_k = f"{trip_svc_iso}|{trip_base_iid}|{pos}"
                        ring_observations.append((ev_k, hr_ep, trip.train_cat, trip.line_clean, sk, ad_c, False))
                        if eva_pos and tnum_trip_s:
                            d_ep = int((svc_day_midnight_epoch + arr_act * 60.0) // 86400)
                            eva_tn_observations.append((ev_k, d_ep, eva_pos, tnum_trip_s, False))
                        arr_act_ts = int(svc_day_midnight_epoch + arr_act * 60.0)
                        if arr_act_ts <= snapshot_ts - CALIB_SETTLE_LAG_SECS:
                            calib_settled_obs.append((ev_k, ad_c, arr_act_ts, 0))
                            shadow_settled_map[ev_k] = (ad_c, 0)
                            if need_prev_day and trip.service_day_offset == 0 and trip.dep_mins[0] <= 300:
                                alt_k = f"{prev_date_iso}|{trip.internal_id}+1|{pos}"
                                calib_settled_obs.append((alt_k, ad_c, arr_act_ts, 0))
                                shadow_settled_map[alt_k] = (ad_c, 0)
                    if not trip.is_regional and sk and ad >= 30.0 and arr_act <= cutoff_min:
                        fv_disrupted_by_sk.setdefault(sk, []).append((dm, prev_sk, next_sk, trip.internal_id))
                    if (now_min - 180.0) <= arr_act <= cutoff_min and sk:
                        hub_arr_hist.setdefault(sk, []).append((arr_act, ad_c))
                    if (now_min - 60.0) <= arr_act <= now_min:
                        if sk:
                            hub_tot_cnt[sk] = hub_tot_cnt.get(sk, 0) + 1
                            if ad >= 6:
                                hub_late_cnt[sk] = hub_late_cnt.get(sk, 0) + 1
                        if arr_act <= cutoff_min:
                            if trip.line_clean:
                                line_arr_60.setdefault(ln_key, []).append(ad_c)
                            if prev_sk and sk:
                                seg_arr_60.setdefault((prev_sk, sk), []).append(ad_c)

            # Late FV (ICE/IC >= 10m late) conflict index matching build_snapshots.py:620-664
            if not trip.is_regional and not upd.canceled and rt_st.last_obs_delay is not None and rt_st.last_obs_delay >= 10.0:
                fv_d = float(rt_st.last_obs_delay)
                for pos in range(n_st):
                    am = trip.arr_mins[pos]
                    if (now_min - 30.0) <= am <= (now_min + 210.0):
                        sk = trip.station_keys[pos]
                        if sk:
                            fv_station_conflicts.setdefault(sk, []).append((am, fv_d, trip.internal_id))

        if trip.service_day_offset < 0:
            continue

        is_started_fv = (
            not trip.is_regional
            and trip.service_day_offset == 0
            and n_st > 0
            and trip.dep_mins[0] <= (now_min + 15.0)
            and trip.arr_mins[-1] >= win_lo
        )
        trip_win_hi = max(win_hi, min(float(trip.arr_mins[-1]), now_min + 360.0)) if is_started_fv else win_hi
        trip_cands: list[tuple[float, GtfsTripSchedule, int]] = []
        min_prox = math.inf
        for pos in range(n_st):
            am = trip.arr_mins[pos]
            dm = trip.dep_mins[pos]
            eff_d = 0.0
            if rt_st is not None and not rt_st.is_canceled[pos]:
                d_est = rt_st.d_ris[pos] if rt_st.d_ris[pos] is not None else rt_st.d_obs_up[pos]
                if d_est is not None and d_est > 0.0:
                    eff_d = float(d_est)
            if (dm + eff_d) < win_lo or am > trip_win_hi:
                continue
            prox = abs(float(am) + eff_d - now_min)
            if prox < min_prox:
                min_prox = prox
            trip_cands.append((prox, trip, pos))

        if trip_cands:
            is_active_rt = upd is not None and (
                upd.canceled
                or bool(upd.skipped_stops)
                or bool(upd.skipped_seqs)
                or (trip.dep_mins[0] <= now_min <= trip.arr_mins[-1] + 30.0)
                or (rt_st is not None and (rt_st.last_obs_delay or 0.0) >= 3.0)
            )
            prio = 0 if not trip.is_regional else (1 if is_active_rt else (2 if upd is not None else 3))
            trip_groups.append((prio, min_prox, trip.internal_id, trip_cands))

    # Select whole trips in priority order so active/long-distance trips are never chopped mid-route.
    trip_groups.sort(key=lambda x: (x[0], x[1], x[2]))
    candidates: list[tuple[int, float, GtfsTripSchedule, int]] = []
    for prio, _mprox, _iid, tc in trip_groups:
        if len(candidates) + len(tc) <= max_events:
            for prox, tr, pos in tc:
                candidates.append((prio, prox, tr, pos))
        elif len(candidates) == 0:
            for prox, tr, pos in tc[:max_events]:
                candidates.append((prio, prox, tr, pos))
            break

    if state.ring_buffer is not None:
        state.ring_buffer.ingest_observations(ring_observations, cur_hour_epoch)
        state.ring_buffer.ingest_eva_tn_observations(eva_tn_observations, cur_day_epoch=cur_day_epoch)
        calib_cur_hr = int(snapshot_ts // 3600)
        state.ring_buffer.settle_calib_observations(
            calib_settled_obs,
            now_ts=snapshot_ts,
            cur_hour_epoch=calib_cur_hr,
        )

    n_ev = len(candidates)
    if n_ev == 0:
        if enable_shadow_ab and state.ring_buffer is not None and shadow_settled_map:
            state.ring_buffer.settle_shadow_openboards(
                shadow_settled_map,
                now_ts=snapshot_ts,
                openboards_poller=(state.openboards_poller if enable_openboards else None),
            )
        write_info = write_rtrp_snapshot(out_path, rtrp_snapshot_ts, rtrp_horizon_end_ts, [])
        return {
            **write_info,
            "pb_feed_ts": pb_feed_ts,
            "cycle_start_ts": cycle_start_ts,
            "active_tier": model_engine.active_tier,
            "matched_rt_trips": matched_rt_trips,
            "ob_backfill_cnt": 0,
            "ob_cause_cnt": 0,
            "ob_plat_cnt": 0,
            "reload": None,
            "elapsed_seconds": round(time.time() - t_cycle, 3),
        }

    # Precompute causal hub/line/corridor shock summaries & live Umlauf chains
    hub_shock_map: dict[str, tuple[float, float, float, float, float, float]] = {}
    for sk, arrs in hub_arr_hist.items():
        d15 = [d for t, d in arrs if t >= (now_min - 15.0)]
        d60 = [d for t, d in arrs if t >= (now_min - 60.0)]
        d180 = [d for _, d in arrs]
        can60 = hub_can_60.get(sk, 0)
        l15 = (sum(1 for d in d15 if d >= 6.0) / float(len(d15))) if d15 else math.nan
        l60 = (sum(1 for d in d60 if d >= 6.0) / float(len(d60))) if d60 else math.nan
        l180 = (sum(1 for d in d180 if d >= 6.0) / float(len(d180))) if d180 else math.nan
        trend = (l15 - l60) if (not math.isnan(l15) and not math.isnan(l60)) else math.nan
        p90 = float(np.quantile(d60, 0.90)) if d60 else math.nan
        tot60 = len(d60) + can60
        crate = (float(can60) / float(tot60)) if tot60 > 0 else math.nan
        hub_shock_map[sk] = (l15, l60, l180, trend, p90, crate)
    for sk, can60 in hub_can_60.items():
        if sk not in hub_shock_map and can60 > 0:
            hub_shock_map[sk] = (math.nan, math.nan, math.nan, math.nan, math.nan, 1.0)

    line_shock_map: dict[tuple[str, str], tuple[float, float]] = {}
    for lk in set(line_arr_60.keys()) | set(line_can_60.keys()):
        d60 = line_arr_60.get(lk, [])
        can60 = line_can_60.get(lk, 0)
        llate = (sum(1 for d in d60 if d >= 6.0) / float(len(d60))) if d60 else math.nan
        tot60 = len(d60) + can60
        lcan = (float(can60) / float(tot60)) if tot60 > 0 else math.nan
        line_shock_map[lk] = (lcan, llate)

    seg_late_map: dict[tuple[str, str], float] = {
        sk_pair: (sum(1 for d in ds if d >= 6.0) / float(len(ds)))
        for sk_pair, ds in seg_arr_60.items()
        if ds
    }

    fwd_trips = [t for t in trips if t.service_day_offset >= 0]
    umlauf_chains = _build_live_umlauf_chains(fwd_trips)
    wing_partners = _build_live_wing_partners(fwd_trips)

    if state.ring_buffer is not None:
        l_roll_win, c_roll_win = state.ring_buffer.build_window_lookup(cur_hour_epoch)
        eva_tn_win = state.ring_buffer.build_eva_tn_lookup(end_day_1d)
        online_calib_params = state.ring_buffer.compute_online_calib_params(calib_cur_hr)
    else:
        l_roll_win, c_roll_win = {}, {}
        eva_tn_win = {}
        online_calib_params = None

    candidates_s = time.time() - t_stage_cand
    t_stage_ext = time.time()
    if enable_db_fchg and state.fchg_poller is not None:
        state.fchg_poller.poll_due_hubs(ref_stores.top_hub_evas, snapshot_ts)
    if enable_strecken_info and state.strecken_poller is not None:
        state.strecken_poller.poll_if_due(now_ts=snapshot_ts, enabled=True)
    if enable_openboards and state.openboards_poller is not None:
        state.openboards_poller.poll_due_hubs(ref_stores.top_hub_evas, snapshot_ts)
        if (
            openboards_archive_dir is not None
            and not getattr(state.openboards_poller, "replay_only", False)
            and hasattr(state.openboards_poller, "save_replay_snapshot")
        ):
            try:
                state.openboards_poller.save_replay_snapshot(openboards_archive_dir, now_ts=snapshot_ts)
            except Exception as exc:
                log.debug("Failed to archive OpenBoards 40-hub snapshot (non-fatal): %s", exc)
    if enable_shadow_ab and state.ring_buffer is not None:
        state.ring_buffer.settle_shadow_openboards(
            shadow_settled_map,
            now_ts=snapshot_ts,
            openboards_poller=(state.openboards_poller if enable_openboards else None),
        )

    # Refresh live BrightSky DWD weather (cached 15m, <=3s timeout, graceful fallback)
    w_store = weather_store if weather_store is not None else LiveWeatherStore()
    needed_wx_hubs = {
        w_store.nearest_hub(trip.lats[pos], trip.lons[pos])
        for _, _, trip, pos in candidates
    }
    w_store.refresh_hubs(list(needed_wx_hubs), dt_utc, enabled=fetch_weather)
    hour_epoch_utc = int(dt_utc.timestamp() // 3600) * 3600

    # 4. Vectorized Causal v2 Feature Extraction
    external_poll_s = time.time() - t_stage_ext
    t_stage_feat = time.time()
    d_ris = np.zeros(n_ev, dtype=np.float32)
    d_obs_upstream = np.full(n_ev, np.nan, dtype=np.float32)
    d_obs_arr_last = np.full(n_ev, np.nan, dtype=np.float32)
    d_obs_dep_last = np.full(n_ev, np.nan, dtype=np.float32)
    v_delay = np.zeros(n_ev, dtype=np.float32)
    dwell_recovery_min = np.full(n_ev, np.nan, dtype=np.float32)
    h_arr_min = np.zeros(n_ev, dtype=np.float32)
    ris_age_min = np.full(n_ev, np.nan, dtype=np.float32)
    obs_age_min = np.full(n_ev, np.nan, dtype=np.float32)
    has_ris_snapshot = np.zeros(n_ev, dtype=np.float32)
    has_obs_upstream = np.zeros(n_ev, dtype=np.float32)
    is_canceled_ris = np.zeros(n_ev, dtype=np.float32)
    hub_late_rate_arr = np.zeros(n_ev, dtype=np.float32)
    elapsed_stops = np.zeros(n_ev, dtype=np.float32)
    stops_remaining = np.zeros(n_ev, dtype=np.float32)
    stop_seq_arr = np.zeros(n_ev, dtype=np.float32)
    frac_done = np.zeros(n_ev, dtype=np.float32)
    tod_sin = np.zeros(n_ev, dtype=np.float32)
    tod_cos = np.zeros(n_ev, dtype=np.float32)
    is_weekend_arr = np.full(n_ev, float(is_weekend), dtype=np.float32)
    lat_arr = np.zeros(n_ev, dtype=np.float32)
    lon_arr = np.zeros(n_ev, dtype=np.float32)
    dist_km = np.zeros(n_ev, dtype=np.float32)
    bearing = np.zeros(n_ev, dtype=np.float32)
    dwell_sched_min = np.zeros(n_ev, dtype=np.float32)
    is_regional_arr = np.zeros(n_ev, dtype=np.float32)
    cat_idx_arr = np.zeros(n_ev, dtype=np.float32)
    owner_idx_arr = np.zeros(n_ev, dtype=np.float32)
    tod_bucket_arr = np.zeros(n_ev, dtype=np.float32)

    eb_mean = np.zeros(n_ev, dtype=np.float32)
    eb_std = np.zeros(n_ev, dtype=np.float32)
    eb_p_gt6 = np.zeros(n_ev, dtype=np.float32)
    eb_p_gt15 = np.zeros(n_ev, dtype=np.float32)
    eb_p_cancel = np.zeros(n_ev, dtype=np.float32)
    eb_p_b0 = np.zeros(n_ev, dtype=np.float32)
    eb_p_b1_2 = np.zeros(n_ev, dtype=np.float32)
    eb_p_b3_6 = np.zeros(n_ev, dtype=np.float32)
    eb_p_b6_13 = np.zeros(n_ev, dtype=np.float32)
    eb_p_b13_35 = np.zeros(n_ev, dtype=np.float32)
    eb_p_b35p = np.zeros(n_ev, dtype=np.float32)

    # Tier 2 corridor & conflict features
    seg_tracks = np.full(n_ev, 2.0, dtype=np.float32)
    seg_single_track = np.zeros(n_ev, dtype=np.float32)
    seg_has_passing_loop = np.zeros(n_ev, dtype=np.float32)
    seg_has_nonstop_ov = np.zeros(n_ev, dtype=np.float32)
    seg_is_nbs = np.zeros(n_ev, dtype=np.float32)
    seg_has_mixed = np.zeros(n_ev, dtype=np.float32)
    seg_sched_reserve_min = np.zeros(n_ev, dtype=np.float32)
    seg_sched_reserve_pct = np.zeros(n_ev, dtype=np.float32)
    seg_haversine_km = np.zeros(n_ev, dtype=np.float32)
    seg_maxspeed = np.full(n_ev, 120.0, dtype=np.float32)
    hub_in_deg = np.full(n_ev, 2.0, dtype=np.float32)
    hub_out_deg = np.full(n_ev, 2.0, dtype=np.float32)
    hub_n_platforms = np.full(n_ev, 2.0, dtype=np.float32)
    hub_has_sbahn_and_fv = np.zeros(n_ev, dtype=np.float32)
    rem_reserve_est = np.zeros(n_ev, dtype=np.float32)
    n_conflict_fv_late = np.zeros(n_ev, dtype=np.float32)
    max_conflict_fv_delay = np.zeros(n_ev, dtype=np.float32)
    knockon_upstream_ice = np.zeros(n_ev, dtype=np.float32)
    overtake_vuln = np.zeros(n_ev, dtype=np.float32)

    overtake_lb_arr = np.zeros(n_ev, dtype=np.uint8)
    umlauf_lb_arr = np.zeros(n_ev, dtype=np.uint8)
    unobserved_inprog_mask = np.zeros(n_ev, dtype=bool)
    elapsed_pruned_mask = np.zeros(n_ev, dtype=bool)

    # v2 Tier 1 + Tier 2 arrays
    d_obs_origin = np.full(n_ev, np.nan, dtype=np.float32)
    d_obs_max_so_far = np.full(n_ev, np.nan, dtype=np.float32)
    d_obs_min_so_far = np.full(n_ev, np.nan, dtype=np.float32)
    d_obs_delta_3stops = np.full(n_ev, np.nan, dtype=np.float32)
    n_stops_gained_delay = np.zeros(n_ev, dtype=np.float32)
    frac_stops_late = np.full(n_ev, np.nan, dtype=np.float32)
    rem_recovery_capacity = np.zeros(n_ev, dtype=np.float32)

    hub_late_15m = np.full(n_ev, np.nan, dtype=np.float32)
    hub_late_60m = np.full(n_ev, np.nan, dtype=np.float32)
    hub_late_180m = np.full(n_ev, np.nan, dtype=np.float32)
    hub_shock_trend = np.full(n_ev, np.nan, dtype=np.float32)
    hub_p90_delay_60m = np.full(n_ev, np.nan, dtype=np.float32)
    hub_cancel_rate_60m = np.full(n_ev, np.nan, dtype=np.float32)
    line_cancel_rate_60m = np.full(n_ev, np.nan, dtype=np.float32)
    corridor_late_60m = np.full(n_ev, np.nan, dtype=np.float32)

    umlauf_matched = np.zeros(n_ev, dtype=np.float32)
    umlauf_score = np.zeros(n_ev, dtype=np.float32)
    umlauf_dwell = np.zeros(n_ev, dtype=np.float32)
    umlauf_d_obs = np.full(n_ev, np.nan, dtype=np.float32)
    umlauf_d_ris = np.zeros(n_ev, dtype=np.float32)
    umlauf_is_can_ris = np.zeros(n_ev, dtype=np.float32)
    umlauf_inh_lb = np.zeros(n_ev, dtype=np.float32)
    umlauf_short_turn = np.zeros(n_ev, dtype=np.float32)
    umlauf_v_delay = np.full(n_ev, np.nan, dtype=np.float32)
    umlauf_pred_overrun = np.full(n_ev, np.nan, dtype=np.float32)

    fv_conflict_eta_margin = np.full(n_ev, np.nan, dtype=np.float32)

    has_weather_arr = np.zeros(n_ev, dtype=np.float32)
    wx_temp_c = np.full(n_ev, np.nan, dtype=np.float32)
    wx_wind_gust = np.full(n_ev, np.nan, dtype=np.float32)
    wx_wind_speed = np.full(n_ev, np.nan, dtype=np.float32)
    wx_precip = np.full(n_ev, np.nan, dtype=np.float32)
    wx_snow_flag = np.zeros(n_ev, dtype=np.float32)
    wx_storm_nbs = np.zeros(n_ev, dtype=np.float32)
    wx_switch_freeze = np.zeros(n_ev, dtype=np.float32)
    wx_heat_rail = np.zeros(n_ev, dtype=np.float32)

    # v3 Tier 1 & Tier 2 arrays + live DB fchg IRIS/platform arrays
    is_platform_changed_arr = np.zeros(n_ev, dtype=np.float32)
    platform_delta_tracks_arr = np.zeros(n_ev, dtype=np.float32)
    roll_delay_anom_24h = np.zeros(n_ev, dtype=np.float32)
    roll_delay_anom_72h = np.zeros(n_ev, dtype=np.float32)
    roll_delay_anom_7d = np.zeros(n_ev, dtype=np.float32)
    roll_cancel_anom_24h = np.zeros(n_ev, dtype=np.float32)
    roll_cancel_anom_72h = np.zeros(n_ev, dtype=np.float32)
    log1p_roll_n_24h = np.zeros(n_ev, dtype=np.float32)
    dow_sin_arr = np.zeros(n_ev, dtype=np.float32)
    dow_cos_arr = np.zeros(n_ev, dtype=np.float32)
    is_friday_pm_arr = np.zeros(n_ev, dtype=np.float32)
    is_sunday_pm_arr = np.zeros(n_ev, dtype=np.float32)
    is_public_holiday_arr = np.zeros(n_ev, dtype=np.float32)
    is_bridge_day_arr = np.zeros(n_ev, dtype=np.float32)
    is_ferien_local_arr = np.zeros(n_ev, dtype=np.float32)
    ferien_pop_share_arr = np.zeros(n_ev, dtype=np.float32)
    stops_to_terminus_arr = np.zeros(n_ev, dtype=np.float32)
    is_terminus_stop_arr = np.zeros(n_ev, dtype=np.float32)

    same_corridor_fv_disrupted = np.zeros(n_ev, dtype=np.float32)
    is_inbound_crossborder = np.zeros(n_ev, dtype=np.float32)
    is_outbound_crossborder = np.zeros(n_ev, dtype=np.float32)
    border_country_arr = np.zeros(n_ev, dtype=np.float32)
    has_foreign_blindspot = np.zeros(n_ev, dtype=np.float32)
    is_basel_sbb_pofalla_risk = np.zeros(n_ev, dtype=np.float32)
    oncoming_st_max_delay = np.zeros(n_ev, dtype=np.float32)
    oncoming_st_ge5m = np.zeros(n_ev, dtype=np.float32)
    oncoming_st_ge15m = np.zeros(n_ev, dtype=np.float32)
    is_fluegelung_arr = np.zeros(n_ev, dtype=np.float32)
    wing_partner_delay_arr = np.full(n_ev, np.nan, dtype=np.float32)
    is_kopfbahnhof_reversal_arr = np.zeros(n_ev, dtype=np.float32)

    has_iris_feed_arr = np.zeros(n_ev, dtype=np.float32)
    iris_n_causes_ride = np.zeros(n_ev, dtype=np.float32)
    iris_has_d_code = np.zeros(n_ev, dtype=np.float32)
    iris_has_q_code = np.zeros(n_ev, dtype=np.float32)
    iris_has_h_code = np.zeros(n_ev, dtype=np.float32)
    iris_has_cancel_code = np.zeros(n_ev, dtype=np.float32)
    iris_latest_age_min = np.full(n_ev, np.nan, dtype=np.float32)
    iris_hub_active_causes_60m = np.zeros(n_ev, dtype=np.float32)
    iris_hub_active_causes_120m = np.zeros(n_ev, dtype=np.float32)
    iris_ride_infra = np.zeros(n_ev, dtype=np.float32)
    iris_ride_construction = np.zeros(n_ev, dtype=np.float32)
    iris_ride_police_med = np.zeros(n_ev, dtype=np.float32)
    iris_ride_tech_vehicle = np.zeros(n_ev, dtype=np.float32)
    iris_ride_turnaround = np.zeros(n_ev, dtype=np.float32)
    iris_ride_wait_conn = np.zeros(n_ev, dtype=np.float32)
    iris_ride_weather = np.zeros(n_ev, dtype=np.float32)
    iris_ride_stoerung = np.zeros(n_ev, dtype=np.float32)
    iris_ride_streik = np.zeros(n_ev, dtype=np.float32)
    iris_ride_info = np.zeros(n_ev, dtype=np.float32)
    iris_ride_infra_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_construction_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_police_med_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_tech_vehicle_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_turnaround_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_wait_conn_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_weather_decay = np.zeros(n_ev, dtype=np.float32)
    iris_ride_stoerung_decay = np.zeros(n_ev, dtype=np.float32)
    iris_hub_infra_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_construction_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_police_med_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_tech_vehicle_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_turnaround_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_wait_conn_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_weather_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_stoerung_cnt = np.zeros(n_ev, dtype=np.float32)
    iris_hub_info_cnt = np.zeros(n_ev, dtype=np.float32)

    # v4 Tier 1 + Tier 2 arrays
    rem_dwell_slack_ahead_min = np.zeros(n_ev, dtype=np.float32)
    n_upstream_stops_canceled = np.zeros(n_ev, dtype=np.float32)
    is_overdue_ghost = np.zeros(n_ev, dtype=np.float32)
    overdue_ghost_min = np.zeros(n_ev, dtype=np.float32)
    eva_tn_eb_cancel_rate = np.zeros(n_ev, dtype=np.float32)
    owner_cancel_rate_3h = np.full(n_ev, np.nan, dtype=np.float32)
    skipped_stops_ahead = np.zeros(n_ev, dtype=np.float32)
    bypassed_sched_min = np.zeros(n_ev, dtype=np.float32)
    iris_rid_n_causes = np.zeros(n_ev, dtype=np.float32)
    iris_rid_has_cancel_code = np.zeros(n_ev, dtype=np.float32)
    iris_rid_has_tech_vehicle = np.zeros(n_ev, dtype=np.float32)
    iris_rid_has_infra = np.zeros(n_ev, dtype=np.float32)
    iris_rid_latest_age_min = np.full(n_ev, np.nan, dtype=np.float32)
    # v5 Tier 1 additions
    d_ris_vel_per_h = np.full(n_ev, np.nan, dtype=np.float32)
    d_ris_update_count = np.zeros(n_ev, dtype=np.float32)
    ris_fresh_x_obs = np.full(n_ev, np.nan, dtype=np.float32)
    platform_changed_upstream = np.zeros(n_ev, dtype=np.float32)
    has_msg_code = np.zeros(n_ev, dtype=np.float32)
    n_msg_codes = np.zeros(n_ev, dtype=np.float32)
    msg_infra_fault = np.zeros(n_ev, dtype=np.float32)
    msg_rolling_stock = np.zeros(n_ev, dtype=np.float32)
    msg_dispatch_congestion = np.zeros(n_ev, dtype=np.float32)
    msg_weather_external = np.zeros(n_ev, dtype=np.float32)
    msg_cancellation_notice = np.zeros(n_ev, dtype=np.float32)
    if state.ring_buffer is not None:
        state.ring_buffer._ensure_open()
        ris_rev_map = state.ring_buffer.ris_rev_history
    else:
        ris_rev_map = state.ris_revs
    ris_rev_dirty: list[tuple[str, tuple[int, int, float, float | None, int | None, int]]] = []
    trip_v5_pre_ob_cache: dict[str, tuple[list[bool], list[frozenset[int]]]] = {}
    trip_v5_ob_cache: dict[str, tuple[list[bool], list[frozenset[int]]]] = {}
    cal_cache: dict[tuple[date, str], tuple[float, ...]] = {}

    trip_first_cand: dict[str, tuple[int, int]] = {}
    trip_last_cand: dict[str, tuple[int, int]] = {}

    eb_pmf_20 = np.zeros((n_ev, RTRP_NUM_BINS), dtype=np.float64)
    eb_bin_upper = ref_stores.eb_model["meta"]["bin_upper"] if ref_stores.eb_model else None
    eb20_cache: dict[tuple, np.ndarray] = {}

    station_keys_list: list[str] = [""] * n_ev
    corridor_keys_list: list[str] = [""] * n_ev

    dt_poll_min = (
        max(0.25, (snapshot_ts - state.prev_poll_ts) / 60.0)
        if state.prev_poll_ts is not None
        else None
    )
    new_poll_delays: dict[tuple[str, int], float] = {}
    ob_backfill_cnt = 0
    ob_cause_cnt = 0
    ob_plat_cnt = 0
    ob_rid_cache: dict[tuple[str, str, str, int], tuple[float, float, float, float, float] | None] = {}
    ob_hub_cache: dict[str, tuple[float, float, float, float, float, float, float, float, float, float, float]] = {}
    ob_shadow_pre: dict[int, tuple[str, dict[str, float], bool]] = {}
    ob_touched_arrays: dict[str, np.ndarray] = {
        "d_ris": d_ris,
        "has_ris_snapshot": has_ris_snapshot,
        "ris_age_min": ris_age_min,
        "is_canceled_ris": is_canceled_ris,
        "is_platform_changed": is_platform_changed_arr,
        "platform_delta_tracks": platform_delta_tracks_arr,
        "has_iris_feed": has_iris_feed_arr,
        "iris_n_causes_ride": iris_n_causes_ride,
        "iris_has_cancel_code": iris_has_cancel_code,
        "iris_latest_age_min": iris_latest_age_min,
        "iris_hub_active_causes_60m": iris_hub_active_causes_60m,
        "iris_hub_active_causes_120m": iris_hub_active_causes_120m,
        "iris_ride_infra": iris_ride_infra,
        "iris_ride_construction": iris_ride_construction,
        "iris_ride_police_med": iris_ride_police_med,
        "iris_ride_tech_vehicle": iris_ride_tech_vehicle,
        "iris_ride_turnaround": iris_ride_turnaround,
        "iris_ride_wait_conn": iris_ride_wait_conn,
        "iris_ride_weather": iris_ride_weather,
        "iris_ride_stoerung": iris_ride_stoerung,
        "iris_ride_streik": iris_ride_streik,
        "iris_ride_info": iris_ride_info,
        "iris_ride_infra_decay": iris_ride_infra_decay,
        "iris_ride_construction_decay": iris_ride_construction_decay,
        "iris_ride_police_med_decay": iris_ride_police_med_decay,
        "iris_ride_tech_vehicle_decay": iris_ride_tech_vehicle_decay,
        "iris_ride_turnaround_decay": iris_ride_turnaround_decay,
        "iris_ride_wait_conn_decay": iris_ride_wait_conn_decay,
        "iris_ride_weather_decay": iris_ride_weather_decay,
        "iris_ride_stoerung_decay": iris_ride_stoerung_decay,
        "iris_hub_infra_cnt": iris_hub_infra_cnt,
        "iris_hub_construction_cnt": iris_hub_construction_cnt,
        "iris_hub_police_med_cnt": iris_hub_police_med_cnt,
        "iris_hub_tech_vehicle_cnt": iris_hub_tech_vehicle_cnt,
        "iris_hub_turnaround_cnt": iris_hub_turnaround_cnt,
        "iris_hub_wait_conn_cnt": iris_hub_wait_conn_cnt,
        "iris_hub_weather_cnt": iris_hub_weather_cnt,
        "iris_hub_stoerung_cnt": iris_hub_stoerung_cnt,
        "iris_hub_info_cnt": iris_hub_info_cnt,
        "iris_rid_n_causes": iris_rid_n_causes,
        "iris_rid_has_cancel_code": iris_rid_has_cancel_code,
        "iris_rid_has_tech_vehicle": iris_rid_has_tech_vehicle,
        "iris_rid_has_infra": iris_rid_has_infra,
        "iris_rid_latest_age_min": iris_rid_latest_age_min,
        "d_ris_vel_per_h": d_ris_vel_per_h,
        "d_ris_update_count": d_ris_update_count,
        "platform_changed_upstream": platform_changed_upstream,
        "has_msg_code": has_msg_code,
        "n_msg_codes": n_msg_codes,
        "msg_infra_fault": msg_infra_fault,
        "msg_rolling_stock": msg_rolling_stock,
        "msg_dispatch_congestion": msg_dispatch_congestion,
        "msg_weather_external": msg_weather_external,
        "msg_cancellation_notice": msg_cancellation_notice,
        "d_obs_upstream": d_obs_upstream,
        "has_obs_upstream": has_obs_upstream,
        "obs_age_min": obs_age_min,
    }

    for i, (_prio, _prox, trip, pos) in enumerate(candidates):
        n_st = len(trip.stop_ids)
        am = trip.arr_mins[pos]
        dm = trip.dep_mins[pos]
        sk = trip.station_keys[pos]
        prev_sk = trip.station_keys[pos - 1] if pos > 0 else ""
        next_sk = trip.station_keys[pos + 1] if (pos + 1) < n_st else ""
        station_keys_list[i] = sk
        corridor_keys_list[i] = f"{min(prev_sk, sk)}|{max(prev_sk, sk)}" if (prev_sk and sk) else ""

        h_m = max(5.0, min(210.0, float(am) - now_min))
        h_arr_min[i] = h_m
        # ML feature `stop_seq` is 1-based (matching train_line_station_num); RTRP wire `stop_seq` uses 0-based `pos`
        stop_seq_arr[i] = float(pos + 1)
        elap = 0
        srem = pos + 1

        tod_min = float(am % 1440)
        angle = 2.0 * math.pi * (tod_min / 1440.0)
        tod_sin[i] = math.sin(angle)
        tod_cos[i] = math.cos(angle)
        hr = int(tod_min // 60)
        tod_b = 0 if hr < 6 else (1 if hr < 10 else (2 if hr < 15 else (3 if hr < 20 else 4)))
        tod_bucket_arr[i] = float(tod_b)

        lat = trip.lats[pos]
        lon = trip.lons[pos]
        lat_arr[i] = lat
        lon_arr[i] = lon
        dwell_sched_min[i] = float(max(0, dm - am))
        is_regional_arr[i] = 1.0 if trip.is_regional else 0.0
        cat_idx_arr[i] = float(CAT_TO_IDX.get(trip.train_cat, 0))
        owner_idx_arr[i] = float(
            ref_stores.resolve_owner_idx(trip.agency_name, trip.train_cat, trip.route_type_token, trip.line_clean)
        )

        cum_km, hop_brgs = trip.ensure_geometry()
        dist_km[i] = cum_km[pos]
        bearing[i] = hop_brgs[pos]
        if pos > 0:
            seg_haversine_km[i] = max(0.0, cum_km[pos] - cum_km[pos - 1])
        elif n_st >= 2:
            seg_haversine_km[i] = cum_km[1]

        # Live GTFS-RT causal state
        rt_st = trip_rt_states.get(trip.internal_id)
        trip_upd = _lookup_rt_upd(trip)
        trip_ris_age_min = (
            min(720.0, max(0.0, (snapshot_ts - trip_upd.timestamp) / 60.0))
            if (trip_upd is not None and trip_upd.timestamp is not None and trip_upd.timestamp >= 1_000_000_000)
            else rt_feed_age_min
        )
        if rt_st is not None:
            elap = rt_st.elapsed[pos]
            srem = rt_st.stops_rem[pos]
            is_c = rt_st.is_canceled[pos]
            dr = rt_st.d_ris[pos]
            du = rt_st.d_obs_up[pos]
            da = rt_st.d_obs_arr[pos]
            dd = rt_st.d_obs_dep[pos]
            dw_rec = rt_st.dwell_rec[pos]
            o_age = rt_st.obs_age[pos]
            v_intra = rt_st.v_delay_intra[pos]

            if is_c:
                is_canceled_ris[i] = 1.0
                has_ris_snapshot[i] = 1.0
                ris_age_min[i] = trip_ris_age_min
            elif dr is not None:
                dr_clamped = _clamp_live_delay(dr)
                d_ris[i] = dr_clamped
                # In training (DB RIS change feed), has_ris_snapshot=1 indicates an actual
                # published change/delay rather than an unchanged on-time 0m heartbeat.
                # In v5 (BV 2025), direct StopTimeUpdate rows (including d_ris == 0) are RIS revisions.
                has_direct_pos_pre = bool(rt_st.has_direct_obs[pos]) if rt_st.has_direct_obs is not None else False
                if (abs(dr_clamped) >= 1.0) or (
                    is_v5
                    and (
                        has_direct_pos_pre
                        or (trip_upd is not None and trip_upd.trip_delay_min is not None)
                    )
                ):
                    has_ris_snapshot[i] = 1.0
                    ris_age_min[i] = trip_ris_age_min

            # If a non-canceled RT trip is already mid-journey by (sched + live delay) but
            # GTFS-RT pruned past stops, carry the live reported delay as upstream obs so
            # GBDTs trained on complete actuals do not misclassify it as a ghost cancellation.
            # Also handle pos == 0 when GTFS-RT pruned the already-departed origin while
            # downstream stops (pos >= 1) already have direct live updates.
            has_direct_pos = bool(rt_st.has_direct_obs[pos]) if rt_st.has_direct_obs is not None else False
            if (
                not is_c
                and dr is not None
                and not has_direct_pos
                and (float(trip.dep_mins[pos]) + max(0.0, _clamp_live_delay(dr))) <= cutoff_min
            ):
                elapsed_pruned_mask[i] = True
            if not is_c and du is None and dr is not None and (
                pos > 0
                or (
                    pos == 0
                    and not has_direct_pos
                    and rt_st.has_downstream_direct
                    and float(trip.dep_mins[0]) <= cutoff_min
                )
            ):
                eff_d_pos = max(0.0, _clamp_live_delay(dr))
                sched_elap, sched_srem = _scheduled_elapsed_and_rem(trip, pos, now_min, eff_d_pos)
                if sched_elap > 0 or pos == 0:
                    if sched_elap > 0:
                        elap = sched_elap
                        srem = sched_srem
                    du = _clamp_live_delay(dr)
                    da = du
                    dd = du
                    o_age = trip_ris_age_min
            elif not is_c and du is None and dr is None and pos > 0 and trip.dep_mins[0] <= (now_min - 1.5):
                # Skip-only or empty TripUpdate on an already-started trip has no delay telemetry;
                # treat identically to missing live telemetry so EB prior prevents ghost cancel spikes.
                unobserved_inprog_mask[i] = True
                sched_elap, sched_srem = _scheduled_elapsed_and_rem(trip, pos, now_min)
                if sched_elap > 0:
                    elap = sched_elap
                    srem = sched_srem

            if du is not None:
                du_clamped = _clamp_live_delay(du)
                d_obs_upstream[i] = du_clamped
                has_obs_upstream[i] = 1.0
                obs_age_min[i] = float(o_age) if o_age is not None else trip_ris_age_min
                if da is not None:
                    d_obs_arr_last[i] = _clamp_live_delay(da)
                if dd is not None:
                    d_obs_dep_last[i] = _clamp_live_delay(dd)
                if dw_rec is not None:
                    dwell_recovery_min[i] = float(dw_rec)
            if v_intra is not None:
                v_delay[i] = max(-0.5, min(0.5, float(v_intra)))

            # Track live delay across polls for cross-poll velocity fallback
            d_track = _clamp_live_delay(du) if du is not None else (_clamp_live_delay(dr) if (dr is not None and not is_c) else None)
            if d_track is not None:
                key_poll = (trip.internal_id, pos)
                new_poll_delays[key_poll] = float(d_track)
                if v_intra is None and dt_poll_min is not None and key_poll in state.prev_trip_delays:
                    v_delay[i] = float(
                        np.clip((float(d_track) - state.prev_trip_delays[key_poll]) / dt_poll_min, -0.5, 0.5)
                    )

            # v2 Trajectory features from passed stops (strictly < pos, <= now_min - 1.5m)
            if rt_st.d_obs_origin[pos] is not None:
                d_obs_origin[i] = float(rt_st.d_obs_origin[pos])  # type: ignore[arg-type]
                d_obs_max_so_far[i] = float(rt_st.d_obs_max_so_far[pos])  # type: ignore[arg-type]
                d_obs_min_so_far[i] = float(rt_st.d_obs_min_so_far[pos])  # type: ignore[arg-type]
                frac_stops_late[i] = float(rt_st.frac_stops_late[pos])  # type: ignore[arg-type]
            if rt_st.d_obs_delta_3stops[pos] is not None:
                d_obs_delta_3stops[i] = float(rt_st.d_obs_delta_3stops[pos])  # type: ignore[arg-type]
            n_stops_gained_delay[i] = float(rt_st.n_stops_gained_delay[pos])
            if rt_st.n_upstream_canceled is not None:
                n_upstream_stops_canceled[i] = float(rt_st.n_upstream_canceled[pos])
            if rt_st.rem_dwell_slack_ahead is not None:
                rem_dwell_slack_ahead_min[i] = float(rt_st.rem_dwell_slack_ahead[pos])
            if rt_st.skipped_stops_ahead is not None:
                skipped_stops_ahead[i] = float(rt_st.skipped_stops_ahead[pos])
            if rt_st.bypassed_sched_min is not None:
                bypassed_sched_min[i] = float(rt_st.bypassed_sched_min[pos])
        else:
            rem_dwell_slack_ahead_min[i] = float(
                sum(max(0.0, float(trip.dep_mins[q] - trip.arr_mins[q]) - 1.0) for q in range(pos))
            )
            if pos > 0 and trip.dep_mins[0] <= (now_min - 1.5):
                # Trip has already started according to static schedule but has NO entity in the
                # free GTFS-RT feed (telemetry unavailable, NOT confirmed missing/canceled).
                # Use unbiased hierarchical EB prior instead of triggering GBDT ghost-train artifacts.
                unobserved_inprog_mask[i] = True
                sched_elap, sched_srem = _scheduled_elapsed_and_rem(trip, pos, now_min)
                if sched_elap > 0:
                    elap = sched_elap
                    srem = sched_srem

        if has_obs_upstream[i] < 0.5 and float(trip.dep_mins[0]) <= cutoff_min:
            is_overdue_ghost[i] = 1.0
            overdue_ghost_min[i] = max(0.0, float(now_min - float(trip.dep_mins[0])))

        elapsed_stops[i] = float(elap)
        stops_remaining[i] = float(srem)
        frac_done[i] = float(elap) / float(max(1, elap + srem))
        stops_to_terminus_arr[i] = float(max(0, (n_st - 1) - pos))
        is_terminus_stop_arr[i] = 1.0 if pos >= (n_st - 1) else 0.0

        # Rank 3: Kopfbahnhof reversal between last_obs and target pos
        last_obs_pos = (
            rt_st.last_obs_pos[pos]
            if (rt_st is not None and rt_st.last_obs_pos is not None and rt_st.last_obs_pos[pos] is not None)
            else (pos - srem)
        )
        kopf_rev = False
        if ref_stores.kopfbahnhof_keys:
            for kp in range(max(1, last_obs_pos + 1), min(n_st - 1, pos + 1)):
                if trip.station_keys[kp] in ref_stores.kopfbahnhof_keys:
                    kopf_rev = True
                    break
        is_kopfbahnhof_reversal_arr[i] = 1.0 if kopf_rev else 0.0
        rem_cap_raw = float(srem) * ref_stores.lookup_recovery_per_stop(trip.train_cat, trip.line_clean)
        rem_cap_val = rem_cap_raw - (4.5 if kopf_rev else 0.0)
        rem_recovery_capacity[i] = rem_cap_val if is_v4 else max(0.0, rem_cap_val)

        # Rank 1: Fine calendar & Ferien features (RV-gated in v4 for dow_sin/dow_cos/ferien_pop_share)
        local_dt = datetime.fromtimestamp(svc_day_midnight_epoch + am * 60, tz=BERLIN_TZ)
        cal_k = (local_dt.date(), ref_stores.station_state_map.get(sk, ""))
        cal_vals = cal_cache.get(cal_k)
        if cal_vals is None:
            cal_vals = ref_stores.calendar_features_for_local_dt(local_dt, sk)
            cal_cache[cal_k] = cal_vals
        (
            d_sin_v, d_cos_v, is_friday_pm_arr[i], is_sunday_pm_arr[i],
            is_public_holiday_arr[i], is_bridge_day_arr[i], is_ferien_local_arr[i], f_pop_v,
        ) = cal_vals
        if is_v4 and trip.is_regional:
            dow_sin_arr[i] = 0.0
            dow_cos_arr[i] = 0.0
            ferien_pop_share_arr[i] = 0.0
        else:
            dow_sin_arr[i] = d_sin_v
            dow_cos_arr[i] = d_cos_v
            ferien_pop_share_arr[i] = f_pop_v

        # Rank 3: Cross-border flags & Fluegelung wing partner delay (exact parity with build_features_v3.py)
        f_orig = ref_stores.foreign_station_country.get(trip.station_keys[0], 0)
        f_dest = ref_stores.foreign_station_country.get(trip.station_keys[-1], 0)
        first_cb_pos: int | None = None
        last_cb_pos: int | None = None
        any_cb_idx = 0
        ride_pof = False
        for q_pos, sk_q in enumerate(trip.station_keys):
            c_q = ref_stores.foreign_station_country.get(sk_q, 0)
            if c_q > 0:
                if first_cb_pos is None:
                    first_cb_pos = q_pos
                last_cb_pos = q_pos
                if any_cb_idx == 0:
                    any_cb_idx = c_q
            if not ride_pof and sk_q in ref_stores.basel_pofalla_keys:
                ride_pof = True
        in_cb = 1.0 if (f_orig > 0 or (first_cb_pos is not None and first_cb_pos < pos)) else 0.0
        out_cb = 1.0 if (f_dest > 0 or (last_cb_pos is not None and last_cb_pos > pos)) else 0.0
        is_inbound_crossborder[i] = in_cb
        is_outbound_crossborder[i] = out_cb
        border_country_arr[i] = float(f_orig if f_orig > 0 else (f_dest if f_dest > 0 else any_cb_idx))
        has_foreign_blindspot[i] = 1.0 if (in_cb >= 0.5 and has_obs_upstream[i] < 0.5) else 0.0
        is_basel_sbb_pofalla_risk[i] = (
            1.0
            if (
                ride_pof
                and sk
                in (
                    "basel bad",
                    "freiburg breisgau hbf",
                    "offenburg",
                    "karlsruhe hbf",
                    "mannheim hbf",
                    "basel sbb",
                )
            )
            else 0.0
        )
        w_partner = wing_partners.get(trip.internal_id)
        if w_partner is not None:
            is_fluegelung_arr[i] = 1.0
            wp_rt = trip_rt_states.get(w_partner.internal_id)
            if wp_rt is None:
                wp_upd = _lookup_rt_upd(w_partner)
                if wp_upd is not None:
                    wp_rt = _build_trip_rt_state(wp_upd, w_partner, now_min)
                    trip_rt_states[w_partner.internal_id] = wp_rt
            if wp_rt is not None and wp_rt.last_obs_ts is not None and wp_rt.last_obs_ts <= cutoff_min and wp_rt.last_obs_delay is not None:
                wing_partner_delay_arr[i] = float(wp_rt.last_obs_delay)

        # Rank 2: Same-corridor disrupted FV (v4 RV fix matches target OR prev station)
        if is_v4 and trip.is_regional:
            for check_sk in ((sk, prev_sk) if (prev_sk and prev_sk != sk) else (sk,)):
                if check_sk and check_sk in fv_disrupted_by_sk:
                    for fv_sched, _fv_prev, _fv_next, fv_iid in fv_disrupted_by_sk[check_sk]:
                        if fv_iid != trip.internal_id and (am - 75) <= fv_sched <= (am - 5):
                            same_corridor_fv_disrupted[i] = 1.0
                            break
                if same_corridor_fv_disrupted[i] >= 0.5:
                    break
        elif sk and sk in fv_disrupted_by_sk:
            for fv_sched, fv_prev, fv_next, fv_iid in fv_disrupted_by_sk[sk]:
                if fv_iid == trip.internal_id:
                    continue
                if (am - 75) <= fv_sched <= (am - 5):
                    if (prev_sk and fv_prev == prev_sk) or (next_sk and fv_next == next_sk) or (not prev_sk and not next_sk):
                        same_corridor_fv_disrupted[i] = 1.0
                        break

        # Track earliest/latest candidate index per trip for Umlauf GNN edges
        fc = trip_first_cand.get(trip.internal_id)
        if fc is None or pos < fc[0]:
            trip_first_cand[trip.internal_id] = (pos, i)
        lc = trip_last_cand.get(trip.internal_id)
        if lc is None or pos > lc[0]:
            trip_last_cand[trip.internal_id] = (pos, i)

        # Live hub congestion rate & v2 hub/line/corridor shock metrics
        if sk and sk in hub_tot_cnt:
            hub_late_rate_arr[i] = float(hub_late_cnt.get(sk, 0)) / float(max(1, hub_tot_cnt[sk]))
        hs_rec = hub_shock_map.get(sk) if sk else None
        if hs_rec is not None:
            hub_late_15m[i], hub_late_60m[i], hub_late_180m[i], hub_shock_trend[i], hub_p90_delay_60m[i], hub_cancel_rate_60m[i] = hs_rec
        ls_rec = line_shock_map.get((trip.train_cat, trip.line_clean)) if trip.line_clean else None
        if ls_rec is not None:
            line_cancel_rate_60m[i] = ls_rec[0]
        seg_l = seg_late_map.get((prev_sk, sk)) if (prev_sk and sk) else None
        if seg_l is not None:
            corridor_late_60m[i] = seg_l
        elif ls_rec is not None and not math.isnan(ls_rec[1]):
            corridor_late_60m[i] = ls_rec[1]

        # EB causal prior lookup (1-based stop_seq matches build_features.py)
        seq_1based = pos + 1
        pmf15, p_can_eb, summ = ref_stores.lookup_eb(
            sk, trip.train_cat, tod_b, is_weekend, seq_1based, trip.line_clean
        )
        eb_mean[i] = summ[0]
        eb_std[i] = summ[1]
        eb_p_gt6[i] = summ[2]
        eb_p_gt15[i] = summ[3]
        eb_p_cancel[i] = summ[4]
        eb_p_b0[i] = summ[5]
        eb_p_b1_2[i] = summ[6]
        eb_p_b3_6[i] = summ[7]
        eb_p_b6_13[i] = summ[8]
        eb_p_b13_35[i] = summ[9]
        eb_p_b35p[i] = summ[10]

        # Rank 1: 168h Causal Rolling Anomaly (EB-shrunk against eb_mean / eb_p_cancel; 0.0 on cold boot)
        if sk:
            l_acc = l_roll_win.get((trip.train_cat, trip.line_clean, sk)) if trip.line_clean else None
            c_acc = c_roll_win.get((trip.train_cat, sk))
            lsd24, lno24, lsc24, lnt24, lsd72, lno72, lsc72, lnt72, lsd7d, lno7d = l_acc if l_acc is not None else (0.0,) * 10
            csd24, cno24, csc24, cnt24, csd72, cno72, csc72, cnt72, csd7d, cno7d = c_acc if c_acc is not None else (0.0,) * 10
            ebm = eb_mean[i]
            ebpc = eb_p_cancel[i]
            roll_delay_anom_24h[i] = float(((lsd24 - lno24 * ebm) + 10.0 * ((csd24 - cno24 * ebm) / (cno24 + 20.0))) / (lno24 + 10.0))
            roll_delay_anom_72h[i] = float(((lsd72 - lno72 * ebm) + 10.0 * ((csd72 - cno72 * ebm) / (cno72 + 20.0))) / (lno72 + 10.0))
            roll_delay_anom_7d[i] = float(((lsd7d - lno7d * ebm) + 10.0 * ((csd7d - cno7d * ebm) / (cno7d + 20.0))) / (lno7d + 10.0))
            roll_cancel_anom_24h[i] = float(((lsc24 - lnt24 * ebpc) + 15.0 * ((csc24 - cnt24 * ebpc) / (cnt24 + 30.0))) / (lnt24 + 15.0))
            roll_cancel_anom_72h[i] = float(((lsc72 - lnt72 * ebpc) + 15.0 * ((csc72 - cnt72 * ebpc) / (cnt72 + 30.0))) / (lnt72 + 15.0))
            log1p_roll_n_24h[i] = float(math.log1p(max(0.0, lno24)))

        # v4 causal (eva, train_number) EB cancel rate & owner 3h cancel rate
        eva_cand = ref_stores.station_eva_map.get(sk, "") if sk else ""
        tnum_cand = _extract_train_num(trip.raw_trip_id) or (
            None if trip.is_regional else _extract_train_num(trip.line_clean)
        )
        tnum_cand_s = str(tnum_cand) if tnum_cand is not None else ""
        et_can, et_tot = (
            eva_tn_win.get((eva_cand, tnum_cand_s), (0.0, 0.0))
            if (eva_cand and tnum_cand_s)
            else (0.0, 0.0)
        )
        eva_tn_eb_cancel_rate[i] = float((et_can + 10.0 * eb_p_cancel[i]) / (et_tot + 10.0))
        own_k = int(owner_idx_arr[i])
        if own_k > 0 and owner_tot_3h.get(own_k, 0) > 0:
            owner_cancel_rate_3h[i] = float(owner_can_3h.get(own_k, 0)) / float(owner_tot_3h[own_k])

        # Rank 5: DB Timetables fchg/{eva} live IRIS causes (incl. 24h construction) & clean platform changes
        if state.fchg_poller is not None:
            rid_sum = state.fchg_poller.summarize_ride_instance(
                trip.train_cat,
                tnum_cand_s,
                snapshot_ts,
                rid_hint=trip.raw_trip_id,
            )
            if rid_sum is not None:
                (
                    iris_rid_n_causes[i],
                    iris_rid_has_cancel_code[i],
                    iris_rid_has_tech_vehicle[i],
                    iris_rid_has_infra[i],
                    iris_rid_latest_age_min[i],
                ) = rid_sum
        if state.fchg_poller is not None and sk:
            eva_c = ref_stores.station_eva_map.get(sk, "")
            if eva_c and eva_c in state.fchg_poller.hub_msgs:
                has_iris_feed_arr[i] = 1.0
                c60, c120, h_inf, h_con, h_pol, h_tec, h_tur, h_wai, h_wx, h_sto, h_info = state.fchg_poller.summarize_hub(eva_c, snapshot_ts)
                iris_hub_active_causes_60m[i] = float(c60)
                iris_hub_active_causes_120m[i] = float(c120)
                iris_hub_infra_cnt[i] = float(h_inf)
                iris_hub_construction_cnt[i] = float(h_con)
                iris_hub_police_med_cnt[i] = float(h_pol)
                iris_hub_tech_vehicle_cnt[i] = float(h_tec)
                iris_hub_turnaround_cnt[i] = float(h_tur)
                iris_hub_wait_conn_cnt[i] = float(h_wai)
                iris_hub_weather_cnt[i] = float(h_wx)
                iris_hub_stoerung_cnt[i] = float(h_sto)
                iris_hub_info_cnt[i] = float(h_info)
                tnum_v = _extract_train_num(trip.raw_trip_id)
                tnum_s = str(tnum_v) if tnum_v is not None else ""
                r_sum = state.fchg_poller.summarize_ride_for_stop(
                    eva_c, trip.train_cat, am, dm, snapshot_ts, tnum_hint=tnum_s
                )
                if r_sum is not None:
                    (
                        iris_n_causes_ride[i], iris_has_d_code[i], iris_has_q_code[i], iris_has_h_code[i],
                        iris_has_cancel_code[i], iris_latest_age_min[i],
                        iris_ride_infra[i], iris_ride_construction[i], iris_ride_police_med[i],
                        iris_ride_tech_vehicle[i], iris_ride_turnaround[i], iris_ride_wait_conn[i],
                        iris_ride_weather[i], iris_ride_stoerung[i], iris_ride_streik[i], iris_ride_info[i],
                        iris_ride_infra_decay[i], iris_ride_construction_decay[i],
                        iris_ride_police_med_decay[i], iris_ride_tech_vehicle_decay[i],
                        iris_ride_turnaround_decay[i], iris_ride_wait_conn_decay[i],
                        iris_ride_weather_decay[i], iris_ride_stoerung_decay[i],
                    ) = r_sum
                pc_rec = state.fchg_poller.lookup_platform_change_for_stop(
                    eva_c, trip.train_cat, am, dm, tnum_hint=tnum_s
                )
                if pc_rec is not None:
                    pp_s, cp_s, _ = pc_rec
                    pp_n = _extract_track_num_py(pp_s)
                    cp_n = _extract_track_num_py(cp_s)
                    if pp_n is not None and cp_n is not None and pp_n != cp_n:
                        is_platform_changed_arr[i] = 1.0
                        platform_delta_tracks_arr[i] = float(abs(cp_n - pp_n))

        # Optional DB InfraGO strecken-info Baustelle/Störung enrichment (applied before OpenBoards so Arm A includes it)
        if enable_strecken_info and state.strecken_poller is not None and sk:
            si_sum = (
                state.strecken_poller.summarize_corridor(prev_sk, sk)
                if prev_sk
                else state.strecken_poller.summarize_station(sk)
            )
            if si_sum.n_events > 0:
                has_iris_feed_arr[i] = 1.0
                if si_sum.has_baustelle:
                    iris_hub_construction_cnt[i] = max(iris_hub_construction_cnt[i], float(si_sum.n_events))
                if si_sum.has_stoerung:
                    iris_hub_stoerung_cnt[i] = max(iris_hub_stoerung_cnt[i], float(si_sum.n_events))
                if si_sum.is_closure:
                    iris_hub_infra_cnt[i] = max(iris_hub_infra_cnt[i], float(si_sum.n_events))
                    iris_ride_infra[i] = 1.0

        # v5 pre-OpenBoards causal RIS revision tracking, upstream platform changes, & IRIS message codes
        # (Keep OpenBoards out of persistent `ris_rev_map` so shadow A/B Arm A stays uncontaminated.)
        eva_c_ob = ref_stores.station_eva_map.get(sk, "") if sk else ""
        fchg_codes_pos: frozenset[int] = frozenset()
        if is_v5:
            if trip.internal_id not in trip_v5_pre_ob_cache:
                trip_v5_pre_ob_cache[trip.internal_id] = _build_v5_pre_ob_trip_prefix(
                    trip,
                    tnum_cand_s,
                    snapshot_ts,
                    service_date,
                    ref_stores,
                    state.fchg_poller,
                    ris_rev_map,
                )
            fchg_plat_up_l, fchg_codes_l = trip_v5_pre_ob_cache[trip.internal_id]
            if fchg_plat_up_l[pos]:
                platform_changed_upstream[i] = 1.0
            fchg_codes_pos = fchg_codes_l[pos]
            _apply_msg_codes_to_arrays(
                i,
                fchg_codes_pos,
                bool(is_canceled_ris[i] >= 0.5),
                has_msg_code,
                n_msg_codes,
                msg_infra_fault,
                msg_rolling_stock,
                msg_dispatch_congestion,
                msg_weather_external,
                msg_cancellation_notice,
            )
            if rt_st is not None and has_ris_snapshot[i] >= 0.5:
                has_explicit_trip_ts = (
                    trip_upd is not None
                    and trip_upd.timestamp is not None
                    and trip_upd.timestamp >= 1_000_000_000
                )
                trip_ris_ts = (
                    int(trip_upd.timestamp)
                    if has_explicit_trip_ts
                    else (
                        int(rt_feed.timestamp)
                        if (rt_feed is not None and rt_feed.timestamp is not None and rt_feed.timestamp >= 1_000_000_000)
                        else snapshot_ts
                    )
                )
                rev_key = _trip_ris_rev_key(service_date, trip, trip.gtfs_seqs[pos])
                plat_chg_pre = 1 if is_platform_changed_arr[i] >= 0.5 else 0
                upd_recs = _update_ris_rev_dict(
                    ris_rev_map,
                    [(rev_key, trip_ris_ts, float(d_ris[i]), plat_chg_pre)],
                    snapshot_ts,
                    explicit_ts=has_explicit_trip_ts,
                    dirty_out=ris_rev_dirty,
                )
                rec = upd_recs.get(rev_key)
                if rec is not None:
                    d_ris_update_count[i] = float(rec[0])
                    vel_v = _compute_ris_vel_from_rec(rec)
                    if not math.isnan(vel_v):
                        d_ris_vel_per_h[i] = np.float32(vel_v)

        # Optional DB OpenBoards enrichment (Gap 1: missing GTFS-RT d_ris/cancel backfill;
        # Gap 2: v4 iris_rid_*, tech_vehicle/turnaround/wait_conn, & hub_*_cnt; Gap 3: telemetry)
        if enable_openboards and state.openboards_poller is not None:
            ob_upd = (
                state.openboards_poller.lookup_for_stop(
                    eva_c_ob, trip.train_cat, am, dm, tnum_hint=tnum_cand_s
                )
                if eva_c_ob
                else None
            )
            ob_plat_up_q = False
            ob_codes_q: frozenset[int] = frozenset()
            if is_v5:
                if trip.internal_id not in trip_v5_ob_cache:
                    trip_v5_ob_cache[trip.internal_id] = _build_v5_ob_trip_prefix(
                        trip,
                        tnum_cand_s,
                        snapshot_ts,
                        ref_stores,
                        state.openboards_poller,
                    )
                ob_plat_up_l, ob_codes_l = trip_v5_ob_cache[trip.internal_id]
                ob_plat_up_q = ob_plat_up_l[pos]
                ob_codes_q = ob_codes_l[pos]
            ob_rid = None
            if iris_rid_n_causes[i] < 0.5 and tnum_cand_s:
                ob_rid_k = (trip.train_cat, tnum_cand_s, eva_c_ob, am % 1440)
                if ob_rid_k not in ob_rid_cache:
                    try:
                        ob_rid_cache[ob_rid_k] = state.openboards_poller.summarize_ride(
                            trip.train_cat,
                            tnum_cand_s,
                            snapshot_ts,
                            stop_eva=eva_c_ob or None,
                            stop_sched_min=am % 1440,
                        )
                    except TypeError:
                        ob_rid_cache[ob_rid_k] = state.openboards_poller.summarize_ride(
                            trip.train_cat, tnum_cand_s, snapshot_ts
                        )
                ob_rid = ob_rid_cache[ob_rid_k]
            ob_hub = None
            if eva_c_ob and (state.fchg_poller is None or eva_c_ob not in state.fchg_poller.hub_msgs):
                if eva_c_ob not in ob_hub_cache:
                    ob_hub_cache[eva_c_ob] = state.openboards_poller.summarize_hub(eva_c_ob, snapshot_ts)
                ob_hub = ob_hub_cache[eva_c_ob]
            has_ob_hub = bool(ob_hub is not None and (ob_hub[0] > 0.0 or ob_hub[1] > 0.0 or ob_hub[3] > 0.0))
            ob_real_up_hit: tuple[float, int] | None = None
            if promote_ob_real_upstream and has_obs_upstream[i] < 0.5:
                for q_up in range(pos - 1, -1, -1):
                    q_sk_u = trip.station_keys[q_up]
                    q_eva_u = ref_stores.station_eva_map.get(q_sk_u, "") if q_sk_u else ""
                    if not q_eva_u:
                        continue
                    u_up = state.openboards_poller.lookup_for_stop(
                        q_eva_u, trip.train_cat, trip.arr_mins[q_up], trip.dep_mins[q_up], tnum_hint=tnum_cand_s
                    )
                    if (
                        u_up is not None
                        and u_up.time_type == "REAL"
                        and (not u_up.is_canceled)
                        and u_up.delay_min is not None
                        and u_up.updated_ts <= snapshot_ts
                    ):
                        ob_real_up_hit = (float(u_up.delay_min), int(u_up.updated_ts))
                        break
            has_target_ob = bool(
                ob_upd is not None or ob_rid is not None or has_ob_hub or (is_v5 and (ob_plat_up_q or bool(ob_codes_q)))
            )
            if has_target_ob or ob_real_up_hit is not None:
                track_shadow = bool(
                    enable_shadow_ab
                    and state.ring_buffer is not None
                    and float(h_arr_min[i]) >= CALIB_MIN_H_LEAD_MIN
                )
                pre_vals = (
                    {k: float(arr[i]) for k, arr in ob_touched_arrays.items()}
                    if track_shadow
                    else {}
                )
                pre_unobs = bool(unobserved_inprog_mask[i]) if track_shadow else False
                pre_has_ris = float(has_ris_snapshot[i])

                did_bf = False
                did_plat = False
                did_cause = False

                # Gap 1: Missing-GTFS-RT d_ris & cancel backfill
                if ob_upd is not None and has_ris_snapshot[i] < 0.5:
                    if ob_upd.delay_min is not None or ob_upd.is_canceled:
                        has_ris_snapshot[i] = 1.0
                        d_ris[i] = (
                            _clamp_live_delay(float(ob_upd.delay_min))
                            if ob_upd.delay_min is not None
                            else 0.0
                        )
                        ris_age_min[i] = min(720.0, max(0.0, (snapshot_ts - ob_upd.updated_ts) / 60.0))
                        if ob_upd.is_canceled:
                            is_canceled_ris[i] = 1.0
                            if is_v5:
                                msg_cancellation_notice[i] = 1.0
                        if is_v5:
                            d_ris_update_count[i] = max(d_ris_update_count[i], 1.0)
                        unobserved_inprog_mask[i] = False
                        did_bf = True
                        ob_backfill_cnt += 1

                # Gap 2a: Platform change fallback
                if ob_upd is not None and is_platform_changed_arr[i] < 0.5 and ob_upd.platform_planned and ob_upd.platform_actual:
                    pp_n = _extract_track_num_py(ob_upd.platform_planned)
                    cp_n = _extract_track_num_py(ob_upd.platform_actual)
                    if pp_n is not None and cp_n is not None and pp_n != cp_n:
                        is_platform_changed_arr[i] = 1.0
                        platform_delta_tracks_arr[i] = float(abs(cp_n - pp_n))
                        did_plat = True
                        ob_plat_cnt += 1

                # Gap 2b: Stop-level ride causes (including tech_vehicle, turnaround, wait_conn, streik, info)
                if ob_upd is not None and iris_n_causes_ride[i] < 0.5 and (ob_upd.causes or ob_upd.ris_codes):
                    eff_c = (
                        state.openboards_poller._effective_causes(ob_upd)
                        if hasattr(state.openboards_poller, "_effective_causes")
                        else ob_upd.causes
                    )
                    if eff_c or ob_upd.ris_codes:
                        has_iris_feed_arr[i] = 1.0
                        iris_n_causes_ride[i] = float(len(eff_c) if eff_c else len(ob_upd.ris_codes))
                        age_ob = max(0.0, (snapshot_ts - ob_upd.updated_ts) / 60.0)
                        dec_ob = math.exp(-age_ob / 90.0)
                        iris_latest_age_min[i] = age_ob
                        if ob_upd.is_canceled or any(rc in (35, 37, 49, 50, 78) for rc in ob_upd.ris_codes):
                            iris_has_cancel_code[i] = 1.0
                        for c_raw in eff_c:
                            cu = str(c_raw).strip().upper()
                            if cu == "BAUARBEITEN":
                                iris_ride_construction[i] = 1.0
                                iris_ride_construction_decay[i] = max(float(iris_ride_construction_decay[i]), dec_ob)
                            elif cu == "TECHNISCHES_PROBLEM_STRECKE":
                                iris_ride_infra[i] = 1.0
                                iris_ride_infra_decay[i] = max(float(iris_ride_infra_decay[i]), dec_ob)
                            elif cu in ("POLIZEIEINSATZ", "MEDIZINISCHER_NOTFALL", "DEMONSTRATION", "UNFALL"):
                                iris_ride_police_med[i] = 1.0
                                iris_ride_police_med_decay[i] = max(float(iris_ride_police_med_decay[i]), dec_ob)
                            elif cu in ("TECHNISCHES_PROBLEM_FAHRZEUG", "TECHNISCHES_PROBLEM_ANDERE") or "BEREITSTELLUNG" in cu:
                                iris_ride_tech_vehicle[i] = 1.0
                                iris_ride_tech_vehicle_decay[i] = max(float(iris_ride_tech_vehicle_decay[i]), dec_ob)
                            elif cu == "VORHERIGE_FAHRT" or "VORAUSFAHREND" in cu:
                                iris_ride_turnaround[i] = 1.0
                                iris_ride_turnaround_decay[i] = max(float(iris_ride_turnaround_decay[i]), dec_ob)
                            elif cu == "ANSCHLUSS":
                                iris_ride_wait_conn[i] = 1.0
                                iris_ride_wait_conn_decay[i] = max(float(iris_ride_wait_conn_decay[i]), dec_ob)
                            elif cu == "WETTER":
                                iris_ride_weather[i] = 1.0
                                iris_ride_weather_decay[i] = max(float(iris_ride_weather_decay[i]), dec_ob)
                            elif cu == "STOERUNG":
                                iris_ride_stoerung[i] = 1.0
                                iris_ride_stoerung_decay[i] = max(float(iris_ride_stoerung_decay[i]), dec_ob)
                            elif cu == "STREIK":
                                iris_ride_streik[i] = 1.0
                            elif cu == "INFO" or cu.startswith("INFORMATION"):
                                iris_ride_info[i] = 1.0
                        did_cause = True

                # Gap 2c: Hub-level IRIS fallback when fchg_poller lacked hub_msgs for eva_c
                if has_ob_hub and ob_hub is not None:
                    c60, c120, h_inf, h_con, h_pol, h_tec, h_tur, h_wai, h_wx, h_sto, h_info = ob_hub
                    has_iris_feed_arr[i] = 1.0
                    iris_hub_active_causes_60m[i] = max(float(iris_hub_active_causes_60m[i]), float(c60))
                    iris_hub_active_causes_120m[i] = max(float(iris_hub_active_causes_120m[i]), float(c120))
                    iris_hub_infra_cnt[i] = max(float(iris_hub_infra_cnt[i]), float(h_inf))
                    iris_hub_construction_cnt[i] = max(float(iris_hub_construction_cnt[i]), float(h_con))
                    iris_hub_police_med_cnt[i] = max(float(iris_hub_police_med_cnt[i]), float(h_pol))
                    iris_hub_tech_vehicle_cnt[i] = max(float(iris_hub_tech_vehicle_cnt[i]), float(h_tec))
                    iris_hub_turnaround_cnt[i] = max(float(iris_hub_turnaround_cnt[i]), float(h_tur))
                    iris_hub_wait_conn_cnt[i] = max(float(iris_hub_wait_conn_cnt[i]), float(h_wai))
                    iris_hub_weather_cnt[i] = max(float(iris_hub_weather_cnt[i]), float(h_wx))
                    iris_hub_stoerung_cnt[i] = max(float(iris_hub_stoerung_cnt[i]), float(h_sto))
                    iris_hub_info_cnt[i] = max(float(iris_hub_info_cnt[i]), float(h_info))
                    did_cause = True

                # Gap 2d: v4 ride-instance IRIS fallback (iris_rid_*)
                if ob_rid is not None and iris_rid_n_causes[i] < 0.5:
                    (
                        iris_rid_n_causes[i],
                        iris_rid_has_cancel_code[i],
                        iris_rid_has_tech_vehicle[i],
                        iris_rid_has_infra[i],
                        iris_rid_latest_age_min[i],
                    ) = ob_rid
                    did_cause = True

                # Gap 2e: v5 causal OpenBoards upstream platform change & stop-scoped RIS message codes
                if is_v5:
                    if ob_plat_up_q and platform_changed_upstream[i] < 0.5:
                        platform_changed_upstream[i] = 1.0
                        did_plat = True
                    if ob_codes_q:
                        _apply_msg_codes_to_arrays(
                            i,
                            fchg_codes_pos | ob_codes_q,
                            bool(is_canceled_ris[i] >= 0.5),
                            has_msg_code,
                            n_msg_codes,
                            msg_infra_fault,
                            msg_rolling_stock,
                            msg_dispatch_congestion,
                            msg_weather_external,
                            msg_cancellation_notice,
                        )
                        did_cause = True

                if did_cause:
                    ob_cause_cnt += 1

                # Optional strictly upstream OpenBoards tt=="REAL" promotion into d_obs_upstream
                if ob_real_up_hit is not None:
                    d_u_ob = _clamp_live_delay(ob_real_up_hit[0])
                    age_u_ob = min(720.0, max(0.0, (snapshot_ts - ob_real_up_hit[1]) / 60.0))
                    d_obs_upstream[i] = d_u_ob
                    has_obs_upstream[i] = 1.0
                    obs_age_min[i] = age_u_ob
                    unobserved_inprog_mask[i] = False
                    did_bf = True

                if track_shadow and (did_bf or did_plat or did_cause):
                    changed = bool(unobserved_inprog_mask[i]) != pre_unobs
                    if not changed:
                        for k, arr in ob_touched_arrays.items():
                            old_v = pre_vals[k]
                            new_v = float(arr[i])
                            if (math.isnan(old_v) != math.isnan(new_v)) or (not math.isnan(new_v) and old_v != new_v):
                                changed = True
                                break
                    if changed:
                        sl_tag = (
                            "missing_gtfsrt_backfill"
                            if (pre_has_ris < 0.5 and has_ris_snapshot[i] >= 0.5)
                            else ("ob_real_upstream" if (ob_real_up_hit is not None and not has_target_ob) else "cause_or_plat")
                        )
                        ob_shadow_pre[i] = (sl_tag, pre_vals, pre_unobs)

        prog = 0 if seq_1based <= 2 else (1 if seq_1based <= 8 else (2 if seq_1based <= 15 else 3))
        eb20_key = (sk, trip.train_cat, tod_b, is_weekend, prog, trip.line_clean)
        p20 = eb20_cache.get(eb20_key)
        if p20 is None:
            p20 = _project_eb15_to_rtrp20(pmf15, eb_bin_upper)
            eb20_cache[eb20_key] = p20
        eb_pmf_20[i] = p20

        # Corridor topology lookup: incoming (prev->sk), else outgoing at origin (sk->next), else hub fallback
        ht = ref_stores.hub_topo.get(sk)
        if ht is not None:
            hub_in_deg[i] = ht[0]
            hub_out_deg[i] = ht[1]
            hub_n_platforms[i] = ht[2]
            hub_has_sbahn_and_fv[i] = ht[3]
        st_rec = ref_stores.seg_topo.get((prev_sk, sk)) if (prev_sk and sk) else None
        if st_rec is None and not prev_sk and sk and next_sk:
            st_rec = ref_stores.seg_topo.get((sk, next_sk))
        if st_rec is not None:
            seg_tracks[i] = st_rec[0]
            seg_single_track[i] = st_rec[1]
            seg_has_passing_loop[i] = st_rec[2]
            seg_has_nonstop_ov[i] = st_rec[3]
            seg_is_nbs[i] = st_rec[4]
            seg_has_mixed[i] = st_rec[5]
            seg_sched_reserve_min[i] = st_rec[6]
            seg_sched_reserve_pct[i] = st_rec[7]
            if st_rec[8] > 0.0:
                seg_haversine_km[i] = st_rec[8]
            seg_maxspeed[i] = st_rec[9]
        elif ht is not None:
            seg_tracks[i] = ht[4]
            seg_single_track[i] = ht[5]
            seg_has_passing_loop[i] = ht[6]
            seg_has_nonstop_ov[i] = ht[7]
            seg_is_nbs[i] = ht[8]
            seg_has_mixed[i] = ht[9]
            seg_sched_reserve_min[i] = ht[10]
            seg_sched_reserve_pct[i] = ht[11]
            if ht[12] > 0.0:
                seg_haversine_km[i] = ht[12]
            seg_maxspeed[i] = ht[13]

        rem_reserve_est[i] = float(srem) * seg_sched_reserve_min[i]

        # Rank 3: Causal oncoming single-track Zugkreuzung delay
        if seg_single_track[i] >= 0.5 and prev_sk and sk:
            opp_list = st_arr_by_seg.get((sk, prev_sk))
            if opp_list:
                mx_opp = 0.0
                ge5_rids: set[str] = set()
                ge15_rids: set[str] = set()
                any_opp = False
                for opp_sched, opp_d, _opp_act, opp_rid in opp_list:
                    if opp_rid != trip.internal_id and (am - 25) <= opp_sched <= (am + 15):
                        any_opp = True
                        if opp_d > mx_opp:
                            mx_opp = opp_d
                        if opp_d >= 5.0:
                            ge5_rids.add(opp_rid)
                        if opp_d >= 15.0:
                            ge15_rids.add(opp_rid)
                if any_opp:
                    oncoming_st_max_delay[i] = float(max(0.0, mx_opp))
                    oncoming_st_ge5m[i] = float(len(ge5_rids))
                    oncoming_st_ge15m[i] = float(len(ge15_rids))

        # Live FV overtaking conflict matching build_snapshots.py:650-665 & build_features.py:1527-1532
        if trip.is_regional and sk and sk in fv_station_conflicts:
            seen_fv: set[str] = set()
            max_fv_d = 0.0
            for fv_am, fv_d, fv_iid in fv_station_conflicts[sk]:
                if (am - 25) <= fv_am <= (am + 10) and fv_iid != trip.internal_id:
                    seen_fv.add(fv_iid)
                    if fv_d > max_fv_d:
                        max_fv_d = fv_d
            if seen_fv:
                n_conf = float(len(seen_fv))
                n_conflict_fv_late[i] = n_conf
                max_conflict_fv_delay[i] = float(max_fv_d)
                knockon_upstream_ice[i] = 1.0
                overtake_vuln[i] = float(
                    seg_has_nonstop_ov[i] * n_conf * (1.0 + seg_single_track[i])
                )
                # Conservative physical overtaking wait lower bound on severe mixed-traffic conflicts
                if seg_has_mixed[i] > 0.5 and max_fv_d >= 12.0 and seg_has_passing_loop[i] < 0.5:
                    overtake_lb_arr[i] = int(min(15, max(2, round(0.18 * max_fv_d))))
                # Live fv_conflict_eta_margin across upcoming/current trip stops
                best_eta_abs = math.inf
                best_eta = math.nan
                for mp in range(pos + 1):
                    m_sk = trip.station_keys[mp]
                    if not m_sk or m_sk not in fv_station_conflicts:
                        continue
                    m_sched = trip.arr_mins[mp]
                    if m_sched < (now_min - 10.0) or m_sched > am:
                        continue
                    for fv_am, fv_d, fv_iid in fv_station_conflicts[m_sk]:
                        if fv_iid != trip.internal_id and (m_sched - 25) <= fv_am <= (m_sched + 10) and (now_min - 30.0) <= fv_am <= am:
                            eta_m = float(fv_am - m_sched) + float(fv_d)
                            if abs(eta_m) < best_eta_abs:
                                best_eta_abs = abs(eta_m)
                                best_eta = eta_m
                if not math.isnan(best_eta):
                    fv_conflict_eta_margin[i] = best_eta

        # Live causal Umlauf features
        um_entry = umlauf_chains.get(trip.internal_id)
        if um_entry is not None:
            a_tr, u_dw, u_sc = um_entry
            umlauf_matched[i] = 1.0
            umlauf_score[i] = u_sc
            umlauf_dwell[i] = u_dw
            a_rt = trip_rt_states.get(a_tr.internal_id)
            if a_rt is None:
                a_upd = _lookup_rt_upd(a_tr)
                if a_upd is not None:
                    a_rt = _build_trip_rt_state(a_upd, a_tr, now_min)
                    trip_rt_states[a_tr.internal_id] = a_rt
            a_d_obs: float | None = None
            a_d_ris = 0.0
            a_can_ris = 0.0
            a_v_d: float | None = None
            a_obs_max_ts = now_min
            if a_rt is not None:
                a_last_p = len(a_tr.stop_ids) - 1
                a_can_ris = 1.0 if a_rt.is_canceled[a_last_p] else 0.0
                if a_rt.d_ris[a_last_p] is not None:
                    a_d_ris = float(a_rt.d_ris[a_last_p])  # type: ignore[arg-type]
                if a_rt.last_obs_ts is not None and a_rt.last_obs_ts <= cutoff_min and a_rt.last_obs_delay is not None:
                    a_d_obs = float(a_rt.last_obs_delay)
                    a_obs_max_ts = float(a_rt.last_obs_ts)
                    if a_rt.first_obs_ts is not None and a_rt.first_obs_delay is not None and (a_rt.last_obs_ts - a_rt.first_obs_ts) >= 5.0:
                        a_v_d = max(-2.0, min(2.0, (a_d_obs - float(a_rt.first_obs_delay)) / (a_rt.last_obs_ts - a_rt.first_obs_ts)))
                    else:
                        a_v_d = 0.0
            if a_d_obs is not None:
                umlauf_d_obs[i] = a_d_obs
            umlauf_d_ris[i] = a_d_ris
            umlauf_is_can_ris[i] = a_can_ris
            if a_v_d is not None:
                umlauf_v_delay[i] = a_v_d
            base_um_d = a_d_obs if a_d_obs is not None else a_d_ris
            inh_lb = max(0.0, base_um_d - max(5.0, 0.4 * u_dw))
            umlauf_inh_lb[i] = inh_lb
            umlauf_short_turn[i] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (base_um_d - u_dw + 4.0) / 3.0))))
            rem_a_min = min(60.0, max(0.0, float(a_tr.arr_mins[-1]) - a_obs_max_ts))
            umlauf_pred_overrun[i] = base_um_d + (a_v_d or 0.0) * rem_a_min * 0.5 + 4.0 - u_dw
            if inh_lb >= 1.5 and u_sc >= 3.0:
                cur_obs_d: float | None = None
                if du is not None and math.isfinite(float(du)):
                    cur_obs_d = float(du)
                elif rt_st is not None and rt_st.last_obs_delay is not None and math.isfinite(float(rt_st.last_obs_delay)):
                    cur_obs_d = float(rt_st.last_obs_delay)
                elif dr is not None and math.isfinite(float(dr)) and float(trip.dep_mins[0]) <= now_min:
                    cur_obs_d = float(dr)
                if cur_obs_d is None or (max(0.0, cur_obs_d) + 4.0) >= inh_lb:
                    umlauf_lb_arr[i] = int(min(120, round(inh_lb)))

        # Live BrightSky DWD weather lookup + hazard interaction features
        wx_hub = w_store.nearest_hub(lat, lon)
        wx_rec = w_store.lookup(wx_hub, hour_epoch_utc)
        if wx_rec is not None:
            has_weather_arr[i] = 1.0
            t_c, g_kmh, s_kmh, p_mm, sn_f = wx_rec
            if t_c is not None:
                if not (is_v4 and trip.is_regional):
                    wx_temp_c[i] = t_c
                if t_c <= 2.0:
                    wx_switch_freeze[i] = (2.0 - t_c) * (1.0 + 2.0 * sn_f + min(p_mm or 0.0, 5.0))
                if t_c > 28.0:
                    wx_heat_rail[i] = t_c - 28.0
            if g_kmh is not None:
                wx_wind_gust[i] = g_kmh
                if g_kmh > 55.0:
                    wx_storm_nbs[i] = (g_kmh - 55.0) * seg_is_nbs[i]
            if s_kmh is not None:
                wx_wind_speed[i] = s_kmh
            if p_mm is not None:
                wx_precip[i] = p_mm
            wx_snow_flag[i] = sn_f

    state.prev_poll_ts = snapshot_ts
    state.prev_trip_delays = new_poll_delays
    if is_v5 and state.ring_buffer is not None:
        state.ring_buffer.flush_ris_revisions(ris_rev_dirty, snapshot_ts)
    elif is_v5 and len(state.ris_revs) > 250_000:
        cutoff_rev = int(snapshot_ts) - 48 * 3600
        state.ris_revs = {k: v for k, v in state.ris_revs.items() if v[1] >= cutoff_rev}

    ris_fresh_x_obs = np.where(
        np.isfinite(ris_age_min) & np.isfinite(d_ris) & np.isfinite(d_obs_upstream),
        np.exp(-np.maximum(np.float32(0.0), ris_age_min) / np.float32(20.0)) * (d_ris - d_obs_upstream),
        np.nan,
    ).astype(np.float32)

    # Build live Umlauf GNN edges connecting inbound last candidate -> outbound first candidate
    umlauf_edges: list[tuple[int, int, float, float, float, float]] = []
    for b_iid, (a_tr, u_dw, u_sc) in umlauf_chains.items():
        b_fc = trip_first_cand.get(b_iid)
        a_lc = trip_last_cand.get(a_tr.internal_id)
        if b_fc is not None and a_lc is not None and a_lc[1] != b_fc[1]:
            a_i = a_lc[1]
            b_i = b_fc[1]
            d_a = float(d_obs_upstream[a_i]) if math.isfinite(float(d_obs_upstream[a_i])) else 0.0
            ho_a = 1.0 if math.isfinite(float(d_obs_upstream[a_i])) else 0.0
            umlauf_edges.append((a_i, b_i, u_dw, u_sc, d_a, ho_a))

    # Assemble complete 189-feature v4 (+ v3/v2/Iter2) dictionary (exact column names)
    h_cl_210 = np.minimum(np.float32(210.0), np.maximum(np.float32(0.0), h_arr_min)).astype(np.float32)
    h_ov_210 = np.maximum(np.float32(0.0), h_arr_min - np.float32(210.0)).astype(np.float32)
    h_log1p_210 = np.log1p(np.minimum(np.float32(720.0), np.maximum(np.float32(0.0), h_arr_min))).astype(np.float32)
    ris_vs_obs_diff = np.where(np.isfinite(d_obs_upstream), d_ris - d_obs_upstream, np.nan).astype(np.float32)
    obs_ris_age_diff = np.where(
        np.isfinite(obs_age_min) & np.isfinite(ris_age_min),
        obs_age_min - ris_age_min,
        np.nan,
    ).astype(np.float32)
    d_obs_decayed = np.where(
        np.isfinite(d_obs_upstream),
        d_obs_upstream * np.exp(-np.maximum(0.0, np.where(np.isfinite(obs_age_min), obs_age_min, 0.0)) / 60.0),
        np.nan,
    ).astype(np.float32)
    asinh_d_ris = np.arcsinh(d_ris / np.float32(10.0)).astype(np.float32)
    asinh_d_obs_upstream = np.where(
        np.isfinite(d_obs_upstream),
        np.arcsinh(d_obs_upstream / np.float32(10.0)),
        np.nan,
    ).astype(np.float32)
    asinh_umlauf_d_obs = np.where(
        np.isfinite(umlauf_d_obs),
        np.arcsinh(umlauf_d_obs / np.float32(10.0)),
        np.nan,
    ).astype(np.float32)
    asinh_max_conflict_fv_delay = np.arcsinh(
        np.where(np.isfinite(max_conflict_fv_delay), max_conflict_fv_delay, np.float32(0.0)) / np.float32(10.0)
    ).astype(np.float32)

    feature_dict: dict[str, np.ndarray] = {
        # v1 Tier 1
        "d_ris": d_ris,
        "d_obs_upstream": d_obs_upstream,
        "d_obs_arr_last": d_obs_arr_last,
        "d_obs_dep_last": d_obs_dep_last,
        "v_delay": v_delay,
        "dwell_recovery_min": dwell_recovery_min,
        "h_arr_min": h_arr_min,
        "log1p_h_arr_min": np.log1p(np.maximum(0.0, h_arr_min)).astype(np.float32),
        "sqrt_h_arr_min": np.sqrt(np.maximum(0.0, h_arr_min)).astype(np.float32),
        "ris_age_min": ris_age_min,
        "obs_age_min": obs_age_min,
        "has_ris_snapshot": has_ris_snapshot,
        "has_obs_upstream": has_obs_upstream,
        "is_platform_changed": is_platform_changed_arr,
        "is_canceled_ris": is_canceled_ris,
        "hub_late_rate_at_tnow": hub_late_rate_arr,
        "elapsed_stops": elapsed_stops,
        "stops_remaining": stops_remaining,
        "stop_seq": stop_seq_arr,
        "frac_done": frac_done,
        "tod_sin": tod_sin,
        "tod_cos": tod_cos,
        "is_weekend": is_weekend_arr,
        "lat": lat_arr,
        "lon": lon_arr,
        "hist_sep_mean_delay": eb_mean,
        "hist_sep_gt6_rate": eb_p_gt6,
        "hist_sep_cancel_rate": eb_p_cancel,
        "dist_km": dist_km,
        "bearing": bearing,
        "dwell_sched_min": dwell_sched_min,
        "is_regional": is_regional_arr,
        "cat_idx": cat_idx_arr,
        "owner_idx": owner_idx_arr,
        "tod_bucket": tod_bucket_arr,
        "eb_mean_delay": eb_mean,
        "eb_std_delay": eb_std,
        "eb_p_gt6": eb_p_gt6,
        "eb_p_gt15": eb_p_gt15,
        "eb_p_cancel": eb_p_cancel,
        "eb_p_b0": eb_p_b0,
        "eb_p_b1_2": eb_p_b1_2,
        "eb_p_b3_6": eb_p_b3_6,
        "eb_p_b6_13": eb_p_b6_13,
        "eb_p_b13_35": eb_p_b13_35,
        "eb_p_b35p": eb_p_b35p,
        "ris_minus_eb": (d_ris - eb_mean).astype(np.float32),
        # IRIS (live DB fchg when credentials configured, else clean 0 / NaN fallback)
        "has_iris_feed": has_iris_feed_arr,
        "iris_n_causes_ride": iris_n_causes_ride,
        "iris_has_d_code": iris_has_d_code,
        "iris_has_q_code": iris_has_q_code,
        "iris_has_h_code": iris_has_h_code,
        "iris_has_cancel_code": iris_has_cancel_code,
        "iris_latest_age_min": iris_latest_age_min,
        "iris_hub_active_causes_60m": iris_hub_active_causes_60m,
        "iris_hub_active_causes_120m": iris_hub_active_causes_120m,
        "iris_ride_infra": iris_ride_infra,
        "iris_ride_construction": iris_ride_construction,
        "iris_ride_police_med": iris_ride_police_med,
        "iris_ride_tech_vehicle": iris_ride_tech_vehicle,
        "iris_ride_turnaround": iris_ride_turnaround,
        "iris_ride_wait_conn": iris_ride_wait_conn,
        "iris_ride_weather": iris_ride_weather,
        "iris_ride_infra_decay": iris_ride_infra_decay,
        "iris_ride_construction_decay": iris_ride_construction_decay,
        "iris_ride_police_med_decay": iris_ride_police_med_decay,
        "iris_ride_tech_vehicle_decay": iris_ride_tech_vehicle_decay,
        "iris_ride_turnaround_decay": iris_ride_turnaround_decay,
        "iris_ride_wait_conn_decay": iris_ride_wait_conn_decay,
        "iris_ride_weather_decay": iris_ride_weather_decay,
        "iris_hub_infra_cnt": iris_hub_infra_cnt,
        "iris_hub_construction_cnt": iris_hub_construction_cnt,
        "iris_hub_police_med_cnt": iris_hub_police_med_cnt,
        "iris_hub_tech_vehicle_cnt": iris_hub_tech_vehicle_cnt,
        "iris_hub_turnaround_cnt": iris_hub_turnaround_cnt,
        "iris_hub_wait_conn_cnt": iris_hub_wait_conn_cnt,
        "iris_hub_weather_cnt": iris_hub_weather_cnt,
        # v2 Tier 1 additions
        "d_obs_origin": d_obs_origin,
        "d_obs_max_so_far": d_obs_max_so_far,
        "d_obs_min_so_far": d_obs_min_so_far,
        "d_obs_delta_3stops": d_obs_delta_3stops,
        "n_stops_gained_delay": n_stops_gained_delay,
        "frac_stops_late": frac_stops_late,
        "rem_recovery_capacity": rem_recovery_capacity,
        "h_arr_log1p": h_log1p_210,
        "h_arr_clamped_210": h_cl_210,
        "h_over_210": h_ov_210,
        "iris_ride_stoerung": iris_ride_stoerung,
        "iris_ride_streik": iris_ride_streik,
        "iris_ride_info": iris_ride_info,
        "iris_ride_stoerung_decay": iris_ride_stoerung_decay,
        "iris_hub_stoerung_cnt": iris_hub_stoerung_cnt,
        "iris_hub_info_cnt": iris_hub_info_cnt,
        "hub_late_15m": hub_late_15m,
        "hub_late_60m": hub_late_60m,
        "hub_late_180m": hub_late_180m,
        "hub_shock_trend": hub_shock_trend,
        "hub_p90_delay_60m": hub_p90_delay_60m,
        "hub_cancel_rate_60m": hub_cancel_rate_60m,
        "line_cancel_rate_60m": line_cancel_rate_60m,
        "corridor_late_60m": corridor_late_60m,
        # v3 Tier 1 additions
        "roll_delay_anom_24h": roll_delay_anom_24h,
        "roll_delay_anom_72h": roll_delay_anom_72h,
        "roll_delay_anom_7d": roll_delay_anom_7d,
        "roll_cancel_anom_24h": roll_cancel_anom_24h,
        "roll_cancel_anom_72h": roll_cancel_anom_72h,
        "log1p_roll_n_24h": log1p_roll_n_24h,
        "dow_sin": dow_sin_arr,
        "dow_cos": dow_cos_arr,
        "is_friday_pm": is_friday_pm_arr,
        "is_sunday_pm": is_sunday_pm_arr,
        "is_public_holiday": is_public_holiday_arr,
        "is_bridge_day": is_bridge_day_arr,
        "is_ferien_local": is_ferien_local_arr,
        "ferien_pop_share": ferien_pop_share_arr,
        "stops_to_terminus": stops_to_terminus_arr,
        "is_terminus_stop": is_terminus_stop_arr,
        "platform_delta_tracks": platform_delta_tracks_arr,
        # v4 Tier 1 additions
        "rem_dwell_slack_ahead_min": rem_dwell_slack_ahead_min,
        "n_upstream_stops_canceled": n_upstream_stops_canceled,
        "is_overdue_ghost": is_overdue_ghost,
        "overdue_ghost_min": overdue_ghost_min,
        "eva_tn_eb_cancel_rate": eva_tn_eb_cancel_rate,
        "owner_cancel_rate_3h": owner_cancel_rate_3h,
        "skipped_stops_ahead": skipped_stops_ahead,
        "bypassed_sched_min": bypassed_sched_min,
        "ris_vs_obs_diff": ris_vs_obs_diff,
        "obs_ris_age_diff": obs_ris_age_diff,
        "d_obs_decayed": d_obs_decayed,
        "asinh_d_ris": asinh_d_ris,
        "asinh_d_obs_upstream": asinh_d_obs_upstream,
        "asinh_umlauf_d_obs": asinh_umlauf_d_obs,
        "asinh_max_conflict_fv_delay": asinh_max_conflict_fv_delay,
        # Tier 2
        "umlauf_matched": umlauf_matched,
        "umlauf_score": umlauf_score,
        "umlauf_dwell_min": umlauf_dwell,
        "umlauf_d_obs": umlauf_d_obs,
        "umlauf_d_ris": umlauf_d_ris,
        "umlauf_is_canceled_ris": umlauf_is_can_ris,
        "umlauf_inherited_lb": umlauf_inh_lb,
        "umlauf_short_turn_risk": umlauf_short_turn,
        "seg_tracks": seg_tracks,
        "seg_single_track": seg_single_track,
        "seg_has_passing_loop": seg_has_passing_loop,
        "seg_has_nonstop_overtaking": seg_has_nonstop_ov,
        "seg_is_nbs": seg_is_nbs,
        "seg_has_mixed_traffic": seg_has_mixed,
        "seg_sched_reserve_min": seg_sched_reserve_min,
        "seg_sched_reserve_pct": seg_sched_reserve_pct,
        "seg_haversine_km": seg_haversine_km,
        "seg_maxspeed": seg_maxspeed,
        "hub_in_deg": hub_in_deg,
        "hub_out_deg": hub_out_deg,
        "hub_n_platforms": hub_n_platforms,
        "hub_has_sbahn_and_fv": hub_has_sbahn_and_fv,
        "rem_reserve_est": rem_reserve_est,
        "n_conflict_fv_late": n_conflict_fv_late,
        "max_conflict_fv_delay": max_conflict_fv_delay,
        "knockon_upstream_ice_late": knockon_upstream_ice,
        "overtake_vulnerability": overtake_vuln,
        "has_weather": has_weather_arr,
        "wx_temp_c": wx_temp_c,
        "wx_wind_gust_kmh": wx_wind_gust,
        "wx_wind_speed_kmh": wx_wind_speed,
        "wx_precip_mm": wx_precip,
        "wx_snow_flag": wx_snow_flag,
        "wx_storm_nbs_risk": wx_storm_nbs,
        "wx_switch_freeze_risk": wx_switch_freeze,
        "wx_heat_rail_risk": wx_heat_rail,
        # v2 Tier 2 additions
        "fv_conflict_eta_margin": fv_conflict_eta_margin,
        "umlauf_v_delay": umlauf_v_delay,
        "umlauf_pred_overrun_min": umlauf_pred_overrun,
        # v3 Tier 2 additions
        "same_corridor_fv_disrupted": same_corridor_fv_disrupted,
        "is_inbound_crossborder": is_inbound_crossborder,
        "is_outbound_crossborder": is_outbound_crossborder,
        "border_country": border_country_arr,
        "has_foreign_blindspot": has_foreign_blindspot,
        "is_basel_sbb_pofalla_risk": is_basel_sbb_pofalla_risk,
        "oncoming_st_max_delay": oncoming_st_max_delay,
        "oncoming_st_ge5m": oncoming_st_ge5m,
        "oncoming_st_ge15m": oncoming_st_ge15m,
        "is_fluegelung": is_fluegelung_arr,
        "wing_partner_delay": wing_partner_delay_arr,
        "is_kopfbahnhof_reversal": is_kopfbahnhof_reversal_arr,
        # v4 Tier 2 additions (rid-level IRIS)
        "iris_rid_n_causes": iris_rid_n_causes,
        "iris_rid_has_cancel_code": iris_rid_has_cancel_code,
        "iris_rid_has_tech_vehicle": iris_rid_has_tech_vehicle,
        "iris_rid_has_infra": iris_rid_has_infra,
        "iris_rid_latest_age_min": iris_rid_latest_age_min,
        # v5 Tier 1 additions
        "d_ris_vel_per_h": d_ris_vel_per_h,
        "d_ris_update_count": d_ris_update_count,
        "ris_fresh_x_obs": ris_fresh_x_obs,
        "platform_changed_upstream": platform_changed_upstream,
        "has_msg_code": has_msg_code,
        "n_msg_codes": n_msg_codes,
        "msg_infra_fault": msg_infra_fault,
        "msg_rolling_stock": msg_rolling_stock,
        "msg_dispatch_congestion": msg_dispatch_congestion,
        "msg_weather_external": msg_weather_external,
        "msg_cancellation_notice": msg_cancellation_notice,
        # Iter 2 engineered interactions (identical to train_iter2.py)
        "umlauf_lag_ratio": (umlauf_d_obs / np.maximum(np.float32(5.0), umlauf_dwell)).astype(np.float32),
        "umlauf_net_delay": (umlauf_d_obs - np.maximum(np.float32(0.0), umlauf_dwell - np.float32(5.0))).astype(np.float32),
        "overtake_x_ris": (overtake_vuln * (np.float32(1.0) + np.maximum(np.float32(0.0), d_ris))).astype(np.float32),
        "freeze_x_turnaround": (wx_switch_freeze * umlauf_short_turn).astype(np.float32),
        "ris_vs_umlauf_lb": np.maximum(d_ris, umlauf_inh_lb).astype(np.float32),
        "conflict_net_delay": (max_conflict_fv_delay - np.maximum(np.float32(0.0), rem_reserve_est)).astype(np.float32),
    }

    # 5. Predict 20-bin PMF + p_cancel via highest available model tier
    features_s = time.time() - t_stage_feat
    t_inf = time.time()
    pmf_20, p_cancel = model_engine.predict(
        feature_dict,
        eb_pmf_20,
        eb_p_cancel,
        live_graph_ctx={"candidates": candidates, "umlauf_edges": umlauf_edges},
    )
    if np.any(unobserved_inprog_mask):
        pmf_20[unobserved_inprog_mask] = eb_pmf_20[unobserved_inprog_mask]
        p_cancel[unobserved_inprog_mask] = np.clip(eb_p_cancel[unobserved_inprog_mask].astype(np.float64), 0.0, 1.0)
    pmf_20, p_cancel = _apply_post_prediction_guards(
        pmf_20, p_cancel, feature_dict, unobserved_inprog_mask
    )
    pmf_20 = _apply_per_trip_mrt_smoothing(
        pmf_20, candidates, feature_dict, trip_rt_states, elapsed_pruned_mask=elapsed_pruned_mask
    )
    if state.ring_buffer is not None:
        # Record raw (pre-online-calib) predictions for h_lead >= 20m to prevent self-poisoning
        pend_rows: list[tuple[Any, ...]] = []
        raw_means = pmf_20 @ RTRP_BIN_CENTERS_NP
        raw_vars = np.maximum(0.0, (pmf_20 @ (RTRP_BIN_CENTERS_NP ** 2)) - raw_means * raw_means)
        raw_cdfs = np.cumsum(pmf_20, axis=1)
        raw_cdfs[:, -1] = 1.0
        raw_q90s = RTRP_BIN_CENTERS_NP[np.argmax(raw_cdfs >= 0.90, axis=1)]
        step_rv = max(1, n_ev // 2000) if n_ev > 2000 else 1
        n_fv_pend = 0
        n_rv_pend = 0
        for i in range(n_ev):
            if float(h_arr_min[i]) < CALIB_MIN_H_LEAD_MIN or is_canceled_ris[i] >= 0.5:
                continue
            is_reg_i = is_regional_arr[i] >= 0.5
            if is_reg_i:
                if n_rv_pend >= 2000 or (i % step_rv) != 0:
                    continue
                n_rv_pend += 1
            else:
                if n_fv_pend >= 2000:
                    continue
                n_fv_pend += 1
            _, _, tr_i, pos_i = candidates[i]
            ek_i = f"{svc_date_iso}|{tr_i.internal_id}|{pos_i}"
            sats_i = int(svc_day_midnight_epoch + tr_i.arr_mins[pos_i] * 60)
            reg_i = "RV" if is_reg_i else "FV"
            pend_rows.append(
                (
                    ek_i,
                    snapshot_ts,
                    sats_i,
                    reg_i,
                    float(h_arr_min[i]),
                    float(raw_means[i]),
                    float(raw_q90s[i]),
                    pmf_20[i].tolist(),
                    float(raw_vars[i]),
                    float(p_cancel[i]),
                    1 if float(has_obs_upstream[i]) >= 0.5 else 0,
                )
            )
            if n_fv_pend >= 2000 and n_rv_pend >= 2000:
                break
        if pend_rows:
            state.ring_buffer.record_pending_calib_preds(pend_rows, now_ts=snapshot_ts)

    if enable_online_calib and online_calib_params is not None:
        pmf_20 = apply_online_calib_to_pmf(pmf_20, h_arr_min, is_regional_arr, online_calib_params)
        p_cancel = apply_online_calib_to_cancel(
            p_cancel, h_arr_min, is_regional_arr, has_obs_upstream, is_canceled_ris, online_calib_params
        )

    # Lightweight Prospective Shadow A/B (Arm A: GTFS-RT only vs Arm B: +OpenBoards)
    if enable_shadow_ab and state.ring_buffer is not None and ob_shadow_pre:
        max_shadow_rows = 2500
        bf_indices = [idx for idx, (sl_tag, _, _) in ob_shadow_pre.items() if sl_tag == "missing_gtfsrt_backfill"]
        other_indices = [idx for idx, (sl_tag, _, _) in ob_shadow_pre.items() if sl_tag != "missing_gtfsrt_backfill"]
        bf_indices.sort()
        other_indices.sort()
        if len(bf_indices) >= max_shadow_rows:
            sub_idx_list = bf_indices[:max_shadow_rows]
        else:
            rem_cap = max_shadow_rows - len(bf_indices)
            if len(other_indices) > rem_cap:
                step_ob = max(1, len(other_indices) // rem_cap)
                other_sel = other_indices[::step_ob][:rem_cap]
            else:
                other_sel = other_indices
            sub_idx_list = sorted(bf_indices + other_sel)
        if sub_idx_list:
            sub_idx_arr = np.asarray(sub_idx_list, dtype=np.int64)
            m_sub = len(sub_idx_arr)
            touched_keys = set(ob_touched_arrays.keys())
            arm_a_fdict: dict[str, np.ndarray] = {}
            for k, arr in feature_dict.items():
                arm_a_fdict[k] = arr[sub_idx_arr].copy() if k in touched_keys else arr[sub_idx_arr]
            arm_a_unobs = unobserved_inprog_mask[sub_idx_arr].copy()
            for row_j, orig_i in enumerate(sub_idx_list):
                _, p_vals, p_unobs = ob_shadow_pre[orig_i]
                arm_a_unobs[row_j] = p_unobs
                for k, val in p_vals.items():
                    if k in arm_a_fdict:
                        arm_a_fdict[k][row_j] = np.float32(val)

            # Recompute derived RIS features for Arm A
            a_d_ris = arm_a_fdict["d_ris"]
            a_d_obs = arm_a_fdict["d_obs_upstream"]
            a_obs_age = arm_a_fdict["obs_age_min"]
            a_ris_age = arm_a_fdict["ris_age_min"]
            arm_a_fdict["ris_vs_obs_diff"] = np.where(
                np.isfinite(a_d_obs), a_d_ris - a_d_obs, np.nan
            ).astype(np.float32)
            arm_a_fdict["ris_fresh_x_obs"] = np.where(
                np.isfinite(a_ris_age) & np.isfinite(a_d_ris) & np.isfinite(a_d_obs),
                np.exp(-np.maximum(np.float32(0.0), a_ris_age) / np.float32(20.0)) * (a_d_ris - a_d_obs),
                np.nan,
            ).astype(np.float32)
            arm_a_fdict["obs_ris_age_diff"] = np.where(
                np.isfinite(a_obs_age) & np.isfinite(a_ris_age), a_obs_age - a_ris_age, np.nan
            ).astype(np.float32)
            arm_a_fdict["asinh_d_ris"] = np.arcsinh(a_d_ris / np.float32(10.0)).astype(np.float32)
            arm_a_fdict["ris_minus_eb"] = (a_d_ris - arm_a_fdict["eb_mean_delay"]).astype(np.float32)
            arm_a_fdict["overtake_x_ris"] = (
                arm_a_fdict["overtake_vulnerability"] * (np.float32(1.0) + np.maximum(np.float32(0.0), a_d_ris))
            ).astype(np.float32)
            arm_a_fdict["ris_vs_umlauf_lb"] = np.maximum(
                a_d_ris, arm_a_fdict["umlauf_inherited_lb"]
            ).astype(np.float32)

            sub_eb_pmf = eb_pmf_20[sub_idx_arr]
            sub_eb_can = eb_p_cancel[sub_idx_arr]
            sub_cands = [candidates[orig_i] for orig_i in sub_idx_list]
            arm_a_pmf, arm_a_pcan = model_engine.predict_subset(
                arm_a_fdict,
                sub_eb_pmf,
                sub_eb_can,
                sub_idx_arr,
                live_graph_ctx={"candidates": sub_cands, "umlauf_edges": None},
            )
            if np.any(arm_a_unobs):
                arm_a_pmf[arm_a_unobs] = sub_eb_pmf[arm_a_unobs]
                arm_a_pcan[arm_a_unobs] = np.clip(sub_eb_can[arm_a_unobs].astype(np.float64), 0.0, 1.0)
            arm_a_pmf, arm_a_pcan = _apply_post_prediction_guards(
                arm_a_pmf, arm_a_pcan, arm_a_fdict, arm_a_unobs
            )
            arm_a_pmf = _apply_per_trip_mrt_smoothing(
                arm_a_pmf,
                sub_cands,
                arm_a_fdict,
                trip_rt_states,
                elapsed_pruned_mask=elapsed_pruned_mask[sub_idx_arr],
            )
            if enable_online_calib and online_calib_params is not None:
                arm_a_pmf = apply_online_calib_to_pmf(
                    arm_a_pmf, arm_a_fdict["h_arr_min"], arm_a_fdict["is_regional"], online_calib_params
                )
                arm_a_pcan = apply_online_calib_to_cancel(
                    arm_a_pcan,
                    arm_a_fdict["h_arr_min"],
                    arm_a_fdict["is_regional"],
                    arm_a_fdict["has_obs_upstream"],
                    arm_a_fdict["is_canceled_ris"],
                    online_calib_params,
                )

            shadow_recs = []
            for row_j, orig_i in enumerate(sub_idx_list):
                _, _, tr_i, pos_i = candidates[orig_i]
                sk_i = tr_i.station_keys[pos_i]
                eva_i = ref_stores.station_eva_map.get(sk_i, "") if sk_i else ""
                ev_id_i = f"{svc_date_iso}|{tr_i.internal_id}|{pos_i}"
                sats_i = int(svc_day_midnight_epoch + tr_i.arr_mins[pos_i] * 60)
                is_fv_i = 0 if tr_i.is_regional else 1
                sl_tag_i = ob_shadow_pre[orig_i][0]
                shadow_recs.append(
                    (
                        snapshot_ts,
                        ev_id_i,
                        eva_i,
                        tr_i.train_cat,
                        is_fv_i,
                        sats_i,
                        float(h_arr_min[orig_i]),
                        sl_tag_i,
                        arm_a_pmf[row_j].tolist(),
                        float(arm_a_pcan[row_j]),
                        pmf_20[orig_i].tolist(),
                        float(p_cancel[orig_i]),
                    )
                )
            if shadow_recs and m_sub > 0:
                state.ring_buffer.record_shadow_openboards(shadow_recs, now_ts=snapshot_ts)

    inf_sec = time.time() - t_inf

    # 6. 16-factor latent Gaussian copula loadings (prefer learned iter9/iter7 GNN L_e when active)
    if model_engine.last_factor_L is not None and model_engine.last_factor_L.shape == (n_ev, RTRP_RANK_R):
        L_16 = model_engine.last_factor_L.astype(np.float64, copy=True)
        norms_l = np.linalg.norm(L_16, axis=1, keepdims=True)
        L_16 = np.where(norms_l > 0.985, L_16 * (0.985 / np.maximum(norms_l, 1e-12)), L_16)
    else:
        d_live_for_copula = np.where(
            np.isfinite(d_obs_upstream),
            d_obs_upstream,
            np.where(has_ris_snapshot >= 0.5, d_ris, np.nan),
        )
        L_16 = compute_factor_loadings_batch(
            lats=lat_arr.astype(np.float64),
            lons=lon_arr.astype(np.float64),
            cat_idx=cat_idx_arr,
            is_regional=is_regional_arr,
            h_arr_min=h_arr_min.astype(np.float64),
            d_obs_upstream=d_live_for_copula.astype(np.float64),
            hub_late_rate=hub_late_rate_arr.astype(np.float64),
            n_conflict_fv_late=n_conflict_fv_late.astype(np.float64),
            seg_mixed=seg_has_mixed.astype(np.float64),
            station_keys=station_keys_list,
            corridor_keys=corridor_keys_list,
            copula_alpha=model_engine.copula_alpha,
        )

    # 7. Vectorized quantization & group into per-trip RtrpEventRecord lists
    pmf_q16_mat = quantize_pmf_q16_batch(pmf_20)
    loadings_q8_mat = quantize_loadings_q8_batch(L_16, max_norm=0.98)
    pmf_q16_rows = pmf_q16_mat.tolist()
    loadings_q8_rows = loadings_q8_mat.tolist()

    trips_map: dict[str, list[RtrpEventRecord]] = {}
    for i, (_prio, _prox, trip, pos) in enumerate(candidates):
        fl = FLAG_ARRIVAL | FLAG_DEPARTURE
        if is_canceled_ris[i] >= 0.5:
            fl |= FLAG_CANCELED
        if unobserved_inprog_mask[i]:
            fl |= FLAG_TELEMETRY_MISSING
        rt_st = trip_rt_states.get(trip.internal_id)
        d_rt_wire = rt_st.d_ris[pos] if (rt_st is not None and not rt_st.is_canceled[pos]) else None
        if d_rt_wire is not None and math.isfinite(float(d_rt_wire)):
            d_obs_int = int(round(_clamp_live_delay(float(d_rt_wire))))
            fl |= FLAG_HAS_D_OBS
        elif has_obs_upstream[i] >= 0.5 and math.isfinite(float(d_obs_upstream[i])):
            d_obs_int = int(round(_clamp_live_delay(float(d_obs_upstream[i]))))
            fl |= FLAG_HAS_D_OBS
        elif has_ris_snapshot[i] >= 0.5 and is_canceled_ris[i] < 0.5 and math.isfinite(float(d_ris[i])):
            d_obs_int = int(round(_clamp_live_delay(float(d_ris[i]))))
            fl |= FLAG_HAS_D_OBS
        else:
            d_obs_int = RTRP_D_OBS_MISSING
        ov_lb = int(overtake_lb_arr[i])
        um_lb = int(umlauf_lb_arr[i])
        if ov_lb > 0:
            fl |= FLAG_HAS_OVERTAKE_LB
        if um_lb > 0:
            fl |= FLAG_HAS_UMLAUF_LB

        rec = RtrpEventRecord(
            stop_seq=int(pos),
            flags=fl,
            p_cancel=float(p_cancel[i]),
            pmf_q16=tuple(pmf_q16_rows[i]),
            factor_loadings_q8=tuple(loadings_q8_rows[i]),
            d_obs_min=d_obs_int,
            overtake_wait_lb_min=ov_lb,
            umlauf_wait_lb_min=um_lb,
        )
        lst = trips_map.get(trip.internal_id)
        if lst is None:
            trips_map[trip.internal_id] = [rec]
        else:
            lst.append(rec)

    # 8. Atomic write (supports both RTRP v1 discrete 20-bin and RTRP v2 continuous Hurdle-MoLN)
    t_stage_write = time.time()
    if int(rtrp_version) == RTRP_VERSION_V2:
        native_m10 = (
            model_engine._last_gnn_out.get("seq_moln_10")
            if isinstance(getattr(model_engine, "_last_gnn_out", None), dict)
            else None
        )
        p_ontime_arr, w4_arr, mu4_arr, sig4_arr = build_moln4_batch_for_rtrp_v2(
            pmf_20, native_moln_10=native_m10, shift_min=-1.0
        )
        trips_v2_map: dict[str, list[RtrpV2EventRecord]] = {}
        # Build v2 trips directly in candidate order so indices align 1:1 with pmf_20 & native_m10
        for i, (_prio, _prox, trip, pos) in enumerate(candidates):
            fl = FLAG_ARRIVAL | FLAG_DEPARTURE
            if is_canceled_ris[i] >= 0.5:
                fl |= FLAG_CANCELED
            if unobserved_inprog_mask[i]:
                fl |= FLAG_TELEMETRY_MISSING
            rt_st = trip_rt_states.get(trip.internal_id)
            d_rt_wire = rt_st.d_ris[pos] if (rt_st is not None and not rt_st.is_canceled[pos]) else None
            if d_rt_wire is not None and math.isfinite(float(d_rt_wire)):
                d_obs_int = int(round(_clamp_live_delay(float(d_rt_wire))))
                fl |= FLAG_HAS_D_OBS
            elif has_obs_upstream[i] >= 0.5 and math.isfinite(float(d_obs_upstream[i])):
                d_obs_int = int(round(_clamp_live_delay(float(d_obs_upstream[i]))))
                fl |= FLAG_HAS_D_OBS
            elif has_ris_snapshot[i] >= 0.5 and is_canceled_ris[i] < 0.5 and math.isfinite(float(d_ris[i])):
                d_obs_int = int(round(_clamp_live_delay(float(d_ris[i]))))
                fl |= FLAG_HAS_D_OBS
            else:
                d_obs_int = RTRP_D_OBS_MISSING
            ov_lb = int(overtake_lb_arr[i])
            um_lb = int(umlauf_lb_arr[i])
            if ov_lb > 0:
                fl |= FLAG_HAS_OVERTAKE_LB
            if um_lb > 0:
                fl |= FLAG_HAS_UMLAUF_LB
            moln_rec = RtrpMolnRecord(
                p_ontime=float(p_ontime_arr[i]),
                weights=tuple(float(x) for x in w4_arr[i]),  # type: ignore[arg-type]
                mu=tuple(float(x) for x in mu4_arr[i]),  # type: ignore[arg-type]
                sigma=tuple(float(x) for x in sig4_arr[i]),  # type: ignore[arg-type]
            )
            v2_rec = RtrpV2EventRecord(
                stop_seq=int(pos),
                flags=fl,
                p_cancel=float(p_cancel[i]),
                moln=moln_rec,
                factor_loadings_q8=tuple(loadings_q8_rows[i]),
                d_obs_min=d_obs_int,
                overtake_wait_lb_min=ov_lb,
                umlauf_wait_lb_min=um_lb,
            )
            trips_v2_map.setdefault(trip.internal_id, []).append(v2_rec)
        write_info = write_rtrp_v2_snapshot(
            out_path,
            rtrp_snapshot_ts,
            rtrp_horizon_end_ts,
            trips_v2_map,
            header_flags=(int(model_engine.copula_nu) & 0xFF),
            moln_shift_m1=True,
        )
    else:
        write_info = write_rtrp_snapshot(
            out_path,
            rtrp_snapshot_ts,
            rtrp_horizon_end_ts,
            trips_map,
            header_flags=(int(model_engine.copula_nu) & 0xFF),
        )
    write_rtrp_s = time.time() - t_stage_write

    # 9. Optional HTTP hot-reload
    t_stage_reload = time.time()
    reload_info = None
    if reload_url:
        ok, status, body = trigger_reload_snapshot(reload_url, timeout_sec=reload_timeout)
        reload_info = {"url": reload_url, "ok": ok, "status": status, "body": body}
    reload_s = time.time() - t_stage_reload
    total_s = time.time() - t_cycle

    stage_seconds = {
        "gtfs_load_s": round(gtfs_load_s, 3),
        "rt_fetch_decode_s": round(rt_fetch_decode_s, 3),
        "candidates_s": round(candidates_s, 3),
        "external_poll_s": round(external_poll_s, 3),
        "features_s": round(features_s, 3),
        "inference_s": round(inf_sec, 3),
        "write_rtrp_s": round(write_rtrp_s, 3),
        "reload_s": round(reload_s, 3),
        "total_s": round(total_s, 3),
    }
    summary = {
        **write_info,
        "pb_feed_ts": pb_feed_ts,
        "cycle_start_ts": cycle_start_ts,
        "service_date_berlin": service_date.isoformat(),
        "schema_version": model_engine.schema_version,
        "copula_nu": model_engine.copula_nu,
        "active_tier": model_engine.active_tier,
        "matched_rt_trips": matched_rt_trips,
        "ob_backfill_cnt": ob_backfill_cnt,
        "ob_cause_cnt": ob_cause_cnt,
        "ob_plat_cnt": ob_plat_cnt,
        "mean_pred_delay_min": round(float(np.mean(pmf_20 @ RTRP_BIN_CENTERS_NP)), 3),
        "mean_p_cancel": round(float(np.mean(p_cancel)), 5),
        "inference_seconds": round(inf_sec, 3),
        "elapsed_seconds": round(total_s, 3),
        "stage_seconds": stage_seconds,
        "reload": reload_info,
    }
    log.info(
        "Wrote RTRP snapshot %s (%d trips, %d events, %.1f KiB, tier=%s, pb_ts=%s, "
        "stages[gtfs=%.2fs rt=%.2fs cand=%.2fs ext=%.2fs feat=%.2fs inf=%.2fs write=%.2fs reload=%.2fs total=%.2fs], "
        "ob_bf=%d, ob_cause=%d, ob_plat=%d)",
        out_path,
        summary["n_trips"],
        summary["n_events"],
        summary["bytes"] / 1024.0,
        summary["active_tier"],
        pb_feed_ts,
        gtfs_load_s,
        rt_fetch_decode_s,
        candidates_s,
        external_poll_s,
        features_s,
        inf_sec,
        write_rtrp_s,
        reload_s,
        total_s,
        ob_backfill_cnt,
        ob_cause_cnt,
        ob_plat_cnt,
    )
    return summary


# ---------------------------------------------------------------------------
# 8. Comprehensive Self-Verification Suite (--smoke-test)
# ---------------------------------------------------------------------------


def run_smoke_test() -> dict[str, Any]:
    """Verify RTRP v1 binary codec, edge cases, atomic write, HTTP reload, and live inference."""
    t0 = time.time()
    smoke_path = Path("/tmp/rtrp_smoke.rtrp")

    # 1. Synthetic round-trip with unsorted events, negative d_obs, over-unit loadings, split arr/dep
    pmf1 = np.zeros(RTRP_NUM_BINS, dtype=np.float64)
    pmf1[0] = 0.55
    pmf1[5] = 0.30
    pmf1[10] = 0.15
    q_pmf1 = quantize_pmf_q16(pmf1)
    assert sum(q_pmf1) == 65535, f"pmf_q16 sum {sum(q_pmf1)} != 65535"

    # Over-unit loadings must be projected so ||q/127||_2 <= 1.0 strictly
    over_l = [0.95, 0.95, 0.50] + [0.0] * 13
    q_over = quantize_loadings_q8(over_l)
    l2_sq = sum((x / 127.0) ** 2 for x in q_over)
    assert l2_sq <= 1.0 + 1e-12, f"quantized loading L2^2 {l2_sq} > 1.0"

    # Batch quantization invariants
    rng = np.random.default_rng(42)
    rand_pmfs = rng.dirichlet(np.ones(RTRP_NUM_BINS), size=128)
    rand_pmfs[0] = 0.0  # all-zero edge case -> bin 0 = 65535
    q_batch = quantize_pmf_q16_batch(rand_pmfs)
    assert np.all(q_batch.sum(axis=1) == 65535), "Batch pmf_q16 sum invariant failed"
    assert int(q_batch[0, 0]) == 65535

    rand_L = rng.normal(0.0, 1.5, size=(128, RTRP_RANK_R))
    q_L_batch = quantize_loadings_q8_batch(rand_L)
    l2_batch = np.sum((q_L_batch.astype(np.float64) / 127.0) ** 2, axis=1)
    assert np.all(l2_batch <= 1.0 + 1e-12), f"Batch loading L2 norm exceeded 1.0: max={l2_batch.max()}"

    now_ts = int(time.time())
    hor_ts = now_ts + 4 * 3600

    ev_arr = RtrpEventRecord(
        stop_seq=4,
        flags=FLAG_ARRIVAL | FLAG_HAS_D_OBS | FLAG_HAS_OVERTAKE_LB,
        p_cancel=0.04,
        pmf_q16=q_pmf1,
        factor_loadings_q8=q_over,
        d_obs_min=7,
        overtake_wait_lb_min=3,
        umlauf_wait_lb_min=0,
    )
    ev_dep = RtrpEventRecord(
        stop_seq=4,
        flags=FLAG_DEPARTURE | FLAG_HAS_UMLAUF_LB,
        p_cancel=0.02,
        pmf_q16=q_pmf1,
        factor_loadings_q8=q_over,
        d_obs_min=RTRP_D_OBS_MISSING,
        overtake_wait_lb_min=0,
        umlauf_wait_lb_min=5,
    )
    ev_neg = RtrpEventRecord(
        stop_seq=1,
        flags=FLAG_ARRIVAL | FLAG_DEPARTURE | FLAG_HAS_D_OBS,
        p_cancel=0.0,
        pmf_q16=quantize_pmf_q16([1.0] + [0.0] * 19),
        factor_loadings_q8=(0,) * RTRP_RANK_R,
        d_obs_min=-2,
        overtake_wait_lb_min=0,
        umlauf_wait_lb_min=0,
    )
    ev_can = RtrpEventRecord(
        stop_seq=0,
        flags=FLAG_ARRIVAL | FLAG_DEPARTURE | FLAG_CANCELED,
        p_cancel=1.0,
        pmf_q16=q_pmf1,
        factor_loadings_q8=(0,) * RTRP_RANK_R,
        d_obs_min=RTRP_D_OBS_MISSING,
        overtake_wait_lb_min=0,
        umlauf_wait_lb_min=0,
    )

    # Deliberately supply unsorted events to verify encoder sorting by (stop_seq, kind)
    w_info = write_rtrp_snapshot(
        smoke_path,
        now_ts,
        hor_ts,
        [
            ("fv:ICE101", [ev_dep, ev_arr, ev_neg]),
            ("rv:RE2", [ev_can]),
        ],
    )
    tmp_leftover = smoke_path.with_name(f"{smoke_path.name}.tmp.{os.getpid()}")
    assert not tmp_leftover.exists(), "Atomic write left behind temp file"

    expected_bytes = (
        RTRP_HEADER_BYTES
        + len(b"fv:ICE101")
        + len(b"rv:RE2")
        + 2 * RTRP_TRIP_ENTRY_BYTES
        + 4 * RTRP_EVENT_BYTES
        + 4
    )
    assert w_info["bytes"] == expected_bytes, f"Size mismatch {w_info['bytes']} != {expected_bytes}"

    snap = read_rtrp_snapshot(smoke_path)
    assert snap.snapshot_ts == now_ts and snap.horizon_end_ts == hor_ts
    assert snap.n_trips == 2 and snap.n_events == 4
    assert math.isinf(snap.bin_edges_hi[19]) and snap.bin_edges_hi[19] > 0.0
    assert [e.stop_seq for e in snap.trips["fv:ICE101"]] == [1, 4, 4]
    assert (snap.trips["fv:ICE101"][1].flags & FLAG_ARRIVAL) != 0
    assert (snap.trips["fv:ICE101"][2].flags & FLAG_DEPARTURE) != 0
    assert snap.trips["fv:ICE101"][0].d_obs() == -2
    assert snap.trips["fv:ICE101"][1].d_obs() == 7
    assert snap.trips["fv:ICE101"][2].d_obs() is None

    # 2. Edge cases & rejection checks matching engine/src/rtrp.rs
    raw_ok = smoke_path.read_bytes()

    # Empty snapshot (0 trips, 0 events)
    empty_bytes = encode_rtrp_snapshot(now_ts, hor_ts, [])
    assert len(empty_bytes) == RTRP_HEADER_BYTES + 4
    empty_snap = decode_rtrp_snapshot(empty_bytes)
    assert empty_snap.n_trips == 0 and empty_snap.n_events == 0

    # Duplicate trip_id rejection
    try:
        encode_rtrp_snapshot(now_ts, hor_ts, [("fv:DUP", [ev_can]), ("fv:DUP", [ev_can])])
        raise AssertionError("Duplicate trip_id was not rejected")
    except RtrpFormatError:
        pass

    # Bad magic
    bad_magic = bytearray(raw_ok)
    bad_magic[0] = ord("X")
    try:
        decode_rtrp_snapshot(bad_magic)
        raise AssertionError("Bad magic was not rejected")
    except RtrpFormatError:
        pass

    # Flipped payload byte -> CRC32 rejection
    bad_crc = bytearray(raw_ok)
    bad_crc[RTRP_HEADER_BYTES + 5] ^= 0x01
    try:
        decode_rtrp_snapshot(bad_crc)
        raise AssertionError("CRC32 mismatch was not rejected")
    except RtrpFormatError:
        pass

    # NaN in bin_edges_hi[19] (with valid CRC32) -> rejected
    bad_nan = bytearray(raw_ok)
    struct.pack_into("<f", bad_nan, 0x28 + 19 * 4, float("nan"))
    new_crc = zlib.crc32(memoryview(bad_nan)[:-4]) & 0xFFFFFFFF
    struct.pack_into("<I", bad_nan, len(bad_nan) - 4, new_crc)
    try:
        decode_rtrp_snapshot(bad_nan)
        raise AssertionError("NaN bin_edges_hi[19] was not rejected")
    except RtrpFormatError:
        pass

    # Truncated file
    try:
        decode_rtrp_snapshot(raw_ok[:100])
        raise AssertionError("Truncated payload was not rejected")
    except RtrpFormatError:
        pass

    # Encoder rejects all-zero pmf_q16, out-of-range pmf_q16, and ||L_q8/127||_2 > 1.0
    for label, bad_ev in (
        ("zero_pmf", RtrpEventRecord(stop_seq=0, flags=3, p_cancel=0.0, pmf_q16=(0,) * 20, factor_loadings_q8=(0,) * 16)),
        ("oob_pmf", RtrpEventRecord(stop_seq=0, flags=3, p_cancel=0.0, pmf_q16=(70000,) + (0,) * 19, factor_loadings_q8=(0,) * 16)),
        ("over_norm_L", RtrpEventRecord(stop_seq=0, flags=3, p_cancel=0.0, pmf_q16=q_pmf1, factor_loadings_q8=(127, 127) + (0,) * 14)),
    ):
        try:
            encode_rtrp_snapshot(now_ts, hor_ts, [("fv:BAD", [bad_ev])])
            raise AssertionError(f"Encoder did not reject {label}")
        except RtrpFormatError:
            pass

    # Corrupt protobuf length overflow raises ValueError cleanly (never IndexError)
    try:
        decode_gtfs_rt_pb(b"\x12\xff\xff\x3f\x00")
        raise AssertionError("Truncated protobuf length field was not rejected")
    except ValueError:
        pass

    # Causal RT prefix state: past passed stops populate d_obs_upstream & elapsed_stops;
    # future stops leave d_obs_upstream=None before departure while populating d_ris.
    synth_trip = GtfsTripSchedule(
        internal_id="fv:SYNTH1",
        raw_trip_id="SYNTH1",
        feed="fv",
        train_cat="ICE",
        line_clean="ICE100",
        is_regional=False,
        service_day_offset=0,
        stop_ids=["S0", "S1", "S2"],
        parent_ids=["S0", "S1", "S2"],
        gtfs_seqs=[1, 2, 3],
        station_keys=["hamburg hbf", "hannover hbf", "frankfurt main hbf"],
        lats=[53.553, 52.377, 50.107],
        lons=[10.007, 9.741, 8.663],
        arr_mins=[600, 660, 780],
        dep_mins=[600, 662, 780],
    )
    cum_s, brg_s = synth_trip.ensure_geometry()
    assert cum_s[0] == 0.0 and cum_s[2] > cum_s[1] > 100.0 and brg_s[0] == brg_s[1]
    synth_upd = GtfsRtTripUpdate(
        raw_trip_id="SYNTH1",
        stop_arr_delays={"S0": 4, "S1": 10, "S2": 14},
        stop_dep_delays={"S0": 5, "S1": 8, "S2": 14},
        skipped_seqs={99},
    )
    rt_before_dep = _build_trip_rt_state(synth_upd, synth_trip, now_min=590.0)
    assert rt_before_dep.elapsed == [0, 0, 0] and rt_before_dep.d_obs_up == [None, None, None]
    assert rt_before_dep.d_ris == [4.0, 10.0, 14.0] and rt_before_dep.stops_rem == [1, 2, 3]
    rt_mid = _build_trip_rt_state(synth_upd, synth_trip, now_min=690.0)
    assert rt_mid.elapsed[2] == 2 and rt_mid.stops_rem[2] == 1
    assert rt_mid.d_obs_up[2] == 8.0 and rt_mid.dwell_rec[2] == 2.0
    assert rt_mid.v_delay_intra[2] is not None and rt_mid.v_delay_intra[2] > 0.0

    # 2b. Synthetic Iter 1 + Iter 2 (LGB+XGB+final_temp+wx drop) + Iter 4 (iter2_mlp alias + PIT + stacker)
    with tempfile.TemporaryDirectory(prefix="rtrp_m4_") as mtmp:
        mdir = Path(mtmp)
        (mdir / "iter1").mkdir()
        (mdir / "iter2").mkdir()
        (mdir / "iter4").mkdir()
        import lightgbm as lgb
        import xgboost as xgb
        from sklearn.linear_model import LogisticRegression

        cols1 = ["d_ris", "d_obs_upstream", "h_arr_min", "is_regional", "cat_idx", "owner_idx", "tod_bucket"]
        cols2 = cols1 + ["umlauf_dwell_min", "overtake_vulnerability", "umlauf_lag_ratio"]
        rng_m = np.random.default_rng(7)
        Xm1 = rng_m.normal(0.0, 1.0, size=(120, len(cols1))).astype(np.float32)
        Xm1[:, 3] = rng_m.integers(0, 2, size=120)
        Xm1[:, 4] = rng_m.integers(0, 6, size=120)
        Xm1[:, 5] = rng_m.integers(0, 4, size=120)
        Xm1[:, 6] = rng_m.integers(0, 5, size=120)
        Xm2 = np.hstack([Xm1, rng_m.normal(0.0, 1.0, size=(120, 3)).astype(np.float32)])
        ym1 = np.zeros(120, dtype=np.int32)
        ym1[:20] = np.arange(20)
        ym2 = np.full(120, 10, dtype=np.int32)
        ym2[:20] = np.arange(20)

        gbm1 = lgb.train({"objective": "multiclass", "num_class": 20, "verbose": -1, "n_jobs": 1}, lgb.Dataset(Xm1, label=ym1), num_boost_round=4)
        gbm1.save_model(str(mdir / "iter1" / "delay_lgbm.txt"))
        with (mdir / "iter1" / "model_meta.json").open("w", encoding="utf-8") as f:
            json.dump({"feature_cols": cols1, "cat_cols": ["cat_idx", "owner_idx", "tod_bucket"], "delay_temperature": 1.0}, f)

        gbm2 = lgb.train({"objective": "multiclass", "num_class": 20, "verbose": -1, "n_jobs": 1}, lgb.Dataset(Xm2, label=ym2), num_boost_round=4)
        gbm2.save_model(str(mdir / "iter2" / "delay_lgbm.txt"))
        bst2 = xgb.train({"objective": "multi:softprob", "num_class": 20, "max_depth": 3, "nthread": 1}, xgb.DMatrix(Xm2, label=ym2), num_boost_round=4)
        bst2.save_model(str(mdir / "iter2" / "delay_xgb.ubj"))
        with (mdir / "iter2" / "model_meta.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "feature_cols": cols2,
                    "cat_cols": ["cat_idx", "owner_idx", "tod_bucket"],
                    "blend_config": {"t_a": 1.0, "t_b": 1.0, "best_alpha": 0.6, "best_mode": "prob_mix"},
                    "final_temperature": 1.15,
                    "mlp_used": True,
                },
                f,
            )

        # Non-identity monotone 64-bin PIT warp & iter2_mlp weight alias
        kx = np.linspace(0.0, 1.0, 65, dtype=np.float64)
        ky_warp = (0.7 * kx + 0.3 * (kx ** 1.4)).tolist()
        ky_warp[0], ky_warp[-1] = 0.0, 1.0
        with (mdir / "iter4" / "ensemble_config.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "blend_mode": "weighted_pmf",
                    "weights_by_bucket": {_bucket_8_label(b): {"iter1": 0.10, "iter2_mlp": 0.70, "iter3_gnn": 0.20} for b in range(8)},
                    "pit_calibration": {
                        "apply_pit_warping": True,
                        "n_pit_bins": 64,
                        "knots_by_bucket": {_bucket_8_label(b): ky_warp for b in range(8)},
                    },
                    "copula_tuning": {"selected_alpha": 1.15},
                },
                f,
            )
        lr_st = LogisticRegression().fit(np.array([[-3.0, -2.0], [1.0, 2.0], [-2.0, -3.0], [2.0, 1.0]]), np.array([0, 1, 0, 1]))
        with (mdir / "iter4" / "cancel_stacker.pkl").open("wb") as f:
            pickle.dump({"active_components": ["iter1", "iter2_mlp"], "stacker": lr_st}, f)

        eng4 = LiveModelEngine(models_dir=mdir, n_threads=1)
        assert eng4.load() == "iter4" and abs(eng4.copula_alpha - 1.15) < 1e-9
        fdict_m = {c: Xm2[:8, j] for j, c in enumerate(cols2)}
        fdict_m["is_canceled_ris"] = np.zeros(8, dtype=np.float32)
        eb_pmf_m = np.full((8, 20), 0.05, dtype=np.float64)
        eb_can_m = np.full(8, 0.02, dtype=np.float64)
        p1_m, _, _ = eng4.tier1.predict(fdict_m, 8, eb_can_m)
        p2_m, _, _ = eng4.tier2.predict(fdict_m, 8, eb_can_m)
        p4_m, c4_m = eng4.predict(fdict_m, eb_pmf_m, eb_can_m)
        m1_d = float((p1_m @ RTRP_BIN_CENTERS_NP).mean())
        m2_d = float((p2_m @ RTRP_BIN_CENTERS_NP).mean())
        m4_d = float((p4_m @ RTRP_BIN_CENTERS_NP).mean())
        assert m4_d > m1_d + 5.0 and m4_d < m2_d + 5.0, (
            f"Iter 4 failed to blend iter2_mlp alias: m1={m1_d:.2f}, m2={m2_d:.2f}, m4={m4_d:.2f}"
        )
        assert not np.allclose(c4_m, eb_can_m, atol=1e-4), "Iter 4 cancel_stacker.pkl was bypassed!"

    # 3. HTTP hot-reload test against ephemeral local mock server
    reload_hits: list[str] = []

    class _ReloadHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            reload_hits.append(self.path)
            body = json.dumps({"status": "reloaded", "n_trips": 2}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    srv = HTTPServer(("127.0.0.1", 0), _ReloadHandler)
    port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.handle_request, daemon=True)
    srv_thread.start()
    ok_rl, status_rl, body_rl = trigger_reload_snapshot(f"http://127.0.0.1:{port}/api/rt/reload_snapshot")
    srv_thread.join(timeout=2.0)
    srv.server_close()
    assert ok_rl and status_rl == 200 and reload_hits == ["/api/rt/reload_snapshot"], (
        f"Mock reload failed: ok={ok_rl}, status={status_rl}, body={body_rl}"
    )

    # 3b. Factor loadings spatial/hub correlation & Conformal PIT warp checks
    L_test = compute_factor_loadings_batch(
        lats=np.array([50.107, 50.107, 53.553, 48.140], dtype=np.float64),
        lons=np.array([8.663, 8.663, 10.007, 11.558], dtype=np.float64),
        cat_idx=np.array([1, 3, 1, 4], dtype=np.float32),
        is_regional=np.array([0, 1, 0, 1], dtype=np.float32),
        h_arr_min=np.array([30.0, 40.0, 30.0, 30.0], dtype=np.float64),
        d_obs_upstream=np.array([8.0, 4.0, 0.0, 0.0], dtype=np.float64),
        hub_late_rate=np.array([0.30, 0.30, 0.05, 0.05], dtype=np.float64),
        n_conflict_fv_late=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64),
        seg_mixed=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64),
        station_keys=["frankfurt main hbf", "frankfurt main hbf", "hamburg hbf", "muenchen hbf"],
        corridor_keys=["frankfurt main hbf|mannheim hbf", "frankfurt main hbf|mannheim hbf", "", ""],
        copula_alpha=1.1,
    )
    rho_same_hub = float(np.dot(L_test[0], L_test[1]))
    rho_far_hub = float(np.dot(L_test[2], L_test[3]))
    assert rho_same_hub > 0.35 and rho_same_hub > rho_far_hub + 0.20, (
        f"Expected strong same-hub copula correlation: same={rho_same_hub:.3f}, far={rho_far_hub:.3f}"
    )
    assert float(np.max(np.linalg.norm(L_test, axis=1))) <= 0.92 + 1e-9

    id_knots = {b: np.linspace(0.0, 1.0, 65, dtype=np.float64) for b in range(8)}
    pmf_test_in = np.vstack([pmf1, pmf1])
    pmf_warped_id = apply_pit_warp_to_pmf(
        pmf_test_in, np.array([15.0, 90.0]), np.array([0, 1]), id_knots
    )
    assert np.allclose(pmf_test_in, pmf_warped_id, atol=1e-12), "Identity PIT warp must preserve PMF exactly"

    # 4. Graceful fallback test with missing GTFS-RT & missing model directory
    with tempfile.TemporaryDirectory(prefix="rtrp_fb_") as tmpd:
        fb_out = Path(tmpd) / "fallback.rtrp"
        fb_engine = LiveModelEngine(models_dir=Path(tmpd) / "no_models", n_threads=1)
        fb_refs = ReferenceStores(
            eb_path=Path(tmpd) / "no_eb.json",
            topo_path=Path(tmpd) / "no_topo.parquet",
            manifest_path=Path(tmpd) / "no_manifest.json",
        )
        fb_cache = GtfsDayCache(gtfs_dir=Path(tmpd) / "no_gtfs")
        fb_res = run_inference_cycle(
            out_path=fb_out,
            gtfs_cache=fb_cache,
            ref_stores=fb_refs,
            model_engine=fb_engine,
            state=DaemonState(),
            gtfs_rt_path=Path(tmpd) / "no_rt.pb",
        )
        assert fb_res["active_tier"] == "eb_fallback"
        assert read_rtrp_snapshot(fb_out).n_events == 0

    # 4b. Atomic GTFS-RT fetch + graceful fallback on 502 error
    with tempfile.TemporaryDirectory(prefix="rtrp_gtfsrt_") as tmpd:
        def _pb_varint(v: int) -> bytes:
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

        rt_target = Path(tmpd) / "realtime-free.pb"
        pb_valid = (
            _pb_field_bytes(1, _pb_field_bytes(1, b"2.0") + _pb_field_varint(3, int(time.time())))
            + _pb_field_bytes(2, _pb_field_bytes(1, b"e1") + _pb_field_bytes(3, _pb_field_bytes(1, _pb_field_bytes(1, b"T1"))))
        )

        class _GtfsRtMockHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/ok.pb":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-protobuf")
                    self.send_header("Content-Length", str(len(pb_valid)))
                    self.end_headers()
                    self.wfile.write(pb_valid)
                else:
                    self.send_response(502)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        rt_srv = HTTPServer(("127.0.0.1", 0), _GtfsRtMockHandler)
        rt_port = rt_srv.server_address[1]
        t_ok = threading.Thread(target=rt_srv.handle_request, daemon=True)
        t_ok.start()
        assert fetch_gtfs_rt_to_path(rt_target, gtfs_rt_url=f"http://127.0.0.1:{rt_port}/ok.pb", timeout_sec=3.0)
        t_ok.join(timeout=2.0)
        assert rt_target.exists() and rt_target.read_bytes() == pb_valid
        assert not (Path(tmpd) / f"realtime-free.pb.tmp.{os.getpid()}").exists()

        # On 502 failure, existing cached file must remain intact and function returns False
        t_err = threading.Thread(target=rt_srv.handle_request, daemon=True)
        t_err.start()
        assert not fetch_gtfs_rt_to_path(rt_target, gtfs_rt_url=f"http://127.0.0.1:{rt_port}/err.pb", timeout_sec=3.0)
        t_err.join(timeout=2.0)
        assert rt_target.read_bytes() == pb_valid

        # Also verify _derive_rt_refresh_url, _is_managed_gtfs_rt_path, and _ensure_fresh_gtfs_rt fallback
        assert _derive_rt_refresh_url("http://127.0.0.1:8080/api/rt/reload_snapshot") == "http://127.0.0.1:8080/api/rt/refresh"
        assert _derive_rt_refresh_url("http://127.0.0.1:8080/api/rt/reload_snapshot/") == "http://127.0.0.1:8080/api/rt/refresh"
        assert _is_managed_gtfs_rt_path(None)
        assert _is_managed_gtfs_rt_path(LIVE_DIR / "realtime-free.pb")
        assert _is_managed_gtfs_rt_path(RAW_DIR / "realtime-free.pb")
        assert not _is_managed_gtfs_rt_path(rt_target)

        # Custom read-only path is never overwritten even if stale
        old_ts = time.time() - 600.0
        os.utime(rt_target, (old_ts, old_ts))
        assert _ensure_fresh_gtfs_rt(
            rt_target,
            reload_url=f"http://127.0.0.1:{rt_port}/api/rt/reload_snapshot",
            gtfs_rt_url=f"http://127.0.0.1:{rt_port}/err.pb",
            max_age_secs=120,
            timeout_sec=3.0,
        ) == rt_target
        assert rt_target.read_bytes() == pb_valid
        rt_srv.server_close()

    # 5. Live end-to-end inference dry run into /tmp/rtrp_live_smoke.rtrp (if GTFS exists)
    live_summary = None
    live_smoke_path = Path("/tmp/rtrp_live_smoke.rtrp")
    if _resolve_gtfs_zips(None):
        gtfs_cache = GtfsDayCache()
        ref_stores = ReferenceStores()
        model_engine = LiveModelEngine(models_dir=MODELS_DIR, n_threads=4)
        try:
            live_summary = run_inference_cycle(
                out_path=live_smoke_path,
                gtfs_cache=gtfs_cache,
                ref_stores=ref_stores,
                model_engine=model_engine,
                state=DaemonState(),
                max_events=12_000,
                refresh_gtfs_rt=False,
                fetch_weather=False,
            )
            assert model_engine.gnn_worker is not None, "iter9_ens must run GNNs via isolated --gnn-worker"
        finally:
            model_engine.close()
        live_snap = read_rtrp_snapshot(live_smoke_path)
        assert live_snap.n_trips == live_summary["n_trips"]
        assert live_snap.n_events == live_summary["n_events"]
        if (MODELS_DIR / "iter9_ens" / "ensemble_config.json").exists():
            assert live_summary["active_tier"] == "iter9_ens", f"Expected iter9_ens, got {live_summary['active_tier']}"
        # Verify every event record's PMF sum and loading norm <= 0.985^2 (with q8 quant margin)
        for tid, evs in live_snap.trips.items():
            for ev in evs:
                assert sum(ev.pmf_q16) == 65535, f"trip {tid} stop {ev.stop_seq} pmf_q16 sum != 65535"
                l2 = math.sqrt(sum((q / 127.0) ** 2 for q in ev.factor_loadings_q8))
                assert l2 <= 0.985 + 1e-6, f"trip {tid} stop {ev.stop_seq} ||L||_2={l2} > 0.985"
        live_smoke_path.unlink(missing_ok=True)
    smoke_path.unlink(missing_ok=True)

    result = {
        "smoke_snapshot": str(smoke_path),
        "synthetic_roundtrip": w_info,
        "edge_cases_verified": [
            "empty_snapshot",
            "duplicate_trip_id_rejected",
            "bad_magic_rejected",
            "crc32_bitflip_rejected",
            "nan_bin_edge_19_rejected",
            "truncation_rejected",
            "over_unit_loadings_projected",
            "pmf_q16_sum_65535",
            "invalid_pmf_and_loadings_rejected",
            "corrupt_protobuf_length_rejected",
            "causal_rt_prefix_and_geometry",
            "iter2_and_iter4_alias_pit_stacker",
            "atomic_write_no_tmp_leftover",
            "http_reload_mock_200",
            "missing_feeds_graceful_fallback",
        ],
        "live_smoke": live_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[rtrp][smoke PASSED] {json.dumps(result, indent=2)}", flush=True)
    return result


# ---------------------------------------------------------------------------
# 9. CLI Entrypoint
# ---------------------------------------------------------------------------


def _load_dotenv_if_present(dotenv_path: Path | None = None) -> int:
    """Load simple KEY=VALUE lines from gitignored `.env` into env without overriding shell vars."""
    p = Path(dotenv_path) if dotenv_path is not None else (ROOT / ".env")
    if not p.is_file():
        return 0
    loaded = 0
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export ") :].strip()
        v = v.strip().strip('"').strip("'")
        if k:
            os.environ.setdefault(k, v)
            loaded += 1
    return loaded


def resolve_default_models_dir(
    models_v5_dir: Path = MODELS_V5_DIR,
    gnn_cache_v5_dir: Path = GNN_CACHE_V5_DIR,
    models_v4_dir: Path = MODELS_V4_DIR,
    models_v3_dir: Path = MODELS_V3_DIR,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Auto-select newest ready model suite (`models_v5` -> `models_v4` -> `models_v3` -> `models`)."""
    if (
        models_v5_dir.exists()
        and (gnn_cache_v5_dir / "scaler_stats.pt").exists()
        and (
            (models_v5_dir / "iter9_ens" / "ensemble_config.json").exists()
            or (models_v5_dir / "iter5" / "model_meta.json").exists()
        )
    ):
        return models_v5_dir
    if (models_v4_dir / "iter9_ens" / "ensemble_config.json").exists():
        return models_v4_dir
    if (models_v3_dir / "iter9_ens" / "ensemble_config.json").exists():
        return models_v3_dir
    return models_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output .rtrp snapshot path")
    parser.add_argument("--gtfs-dir", type=Path, default=None, help="Directory with fv_free.zip & rv_free.zip")
    parser.add_argument("--gtfs-rt", type=Path, default=None, help="Path to GTFS-RT realtime-free.pb")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Root models directory (auto-detects models_v5 -> models_v4 -> models_v3 -> data/processed/models)",
    )
    parser.add_argument(
        "--ring-db",
        type=Path,
        default=DEFAULT_RING_DB_PATH,
        help="SQLite 168h rolling anomaly ring buffer path",
    )
    parser.add_argument(
        "--no-db-fchg",
        action="store_true",
        help="Disable optional credential-gated DB Timetables fchg/{eva} polling",
    )
    parser.add_argument(
        "--no-strecken-info",
        action="store_true",
        help="Disable optional DB InfraGO strecken-info.de disruption/construction polling",
    )
    parser.add_argument(
        "--no-openboards",
        action="store_true",
        help="Disable optional credential-gated DB OpenBoards polling",
    )
    parser.add_argument(
        "--enable-online-calib",
        dest="enable_online_calib",
        action="store_true",
        default=True,
        help="Enable causal online EWMA + conformal PIT recalibration (default: enabled)",
    )
    parser.add_argument(
        "--no-online-calib",
        dest="enable_online_calib",
        action="store_false",
        help="Disable causal online EWMA + conformal PIT recalibration",
    )
    parser.add_argument(
        "--no-shadow-ab",
        dest="enable_shadow_ab",
        action="store_false",
        default=True,
        help="Disable prospective shadow_openboards_ab logging & Arm-A re-scoring (recommended in production)",
    )
    parser.add_argument(
        "--no-openboards-archive",
        action="store_true",
        help="Disable continuous writing of ob40_*.json.zlib archive snapshots to data/live/audit_vault",
    )
    parser.add_argument(
        "--promote-ob-real-upstream",
        action="store_true",
        default=False,
        help="Promote fresh OpenBoards REAL upstream stop observations when GTFS-RT lacks upstream obs",
    )
    parser.add_argument(
        "--reload-url",
        type=str,
        default=None,
        help="Optional Rust engine reload endpoint (e.g. http://127.0.0.1:8080/api/rt/reload_snapshot)",
    )
    parser.add_argument("--reload-timeout", type=float, default=5.0, help="HTTP reload timeout in seconds")
    parser.add_argument("--horizon-min", type=int, default=240, help="Lookahead horizon in minutes (default: 240)")
    parser.add_argument("--lookback-min", type=int, default=15, help="Lookback window in minutes (default: 15)")
    parser.add_argument("--max-events", type=int, default=150_000, help="Max trip-stop events per snapshot")
    parser.add_argument("--rtrp-version", type=int, default=1, choices=[1, 2], help="RTRP wire format version (1=20-bin PMF, 2=continuous Hurdle-MoLN)")
    parser.add_argument("--threads", type=int, default=8, help="Inference CPU threads (default: 8)")
    parser.add_argument("--no-weather", action="store_true", help="Disable live BrightSky DWD weather fetches")
    parser.add_argument("--once", action="store_true", help="Run a single inference cycle and exit")
    parser.add_argument("--interval-sec", type=float, default=30.0, help="Daemon poll interval in seconds")
    parser.add_argument("--smoke-test", action="store_true", help="Run self-verification suite in /tmp and exit")
    parser.add_argument("--gnn-worker", action="store_true", help="Internal isolated PyTorch HetSTGATv2 worker")
    parser.add_argument("--scaler-path", type=Path, default=None, help="Path to scaler_stats.pt for --gnn-worker")
    parser.add_argument("--scaler-npz-out", type=Path, default=None, help="Output .npz path for --gnn-worker scaler metadata")
    parser.add_argument("--moln-scaler-npz-out", type=Path, default=None, help="Output .npz path for --gnn-worker Hurdle-MoLN scaler metadata")
    parser.add_argument("--v2-models-dir", type=Path, default=None, help="Optional v2 models_dir for Exp 1 blend worker")
    parser.add_argument("--v2-scaler-path", type=Path, default=None, help="Optional v2 scaler_stats.pt for Exp 1 blend worker")
    parser.add_argument("--v2-scaler-npz-out", type=Path, default=None, help="Optional v2 scaler metadata .npz output")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args()

    resolved_models_dir = args.models_dir
    if resolved_models_dir is None:
        resolved_models_dir = resolve_default_models_dir()

    resolved_scaler_path = args.scaler_path
    if resolved_scaler_path is None:
        if resolved_models_dir == MODELS_V7_DIR or resolved_models_dir.name == "models_v7":
            resolved_scaler_path = GNN_CACHE_V7_DIR / "scaler_stats.pt"
        elif resolved_models_dir == MODELS_V6_DIR or resolved_models_dir.name == "models_v6":
            resolved_scaler_path = GNN_CACHE_V6_DIR / "scaler_stats.pt"
        elif resolved_models_dir == MODELS_V5_DIR or resolved_models_dir.name == "models_v5":
            resolved_scaler_path = GNN_CACHE_V5_DIR / "scaler_stats.pt"
        elif resolved_models_dir == MODELS_V4_DIR or resolved_models_dir.name == "models_v4":
            resolved_scaler_path = GNN_CACHE_V4_DIR / "scaler_stats.pt"
        elif resolved_models_dir == MODELS_V3_DIR or resolved_models_dir.name == "models_v3":
            resolved_scaler_path = GNN_CACHE_V3_DIR / "scaler_stats.pt"
        else:
            resolved_scaler_path = GNN_CACHE_V2_DIR / "scaler_stats.pt"

    if args.gnn_worker:
        assert args.scaler_npz_out is not None
        _run_gnn_worker(
            models_dir=resolved_models_dir,
            scaler_path=resolved_scaler_path,
            scaler_npz_out=args.scaler_npz_out,
            n_threads=max(1, args.threads),
            v2_models_dir=args.v2_models_dir,
            v2_scaler_path=args.v2_scaler_path,
            v2_scaler_npz_out=args.v2_scaler_npz_out,
            moln_scaler_npz_out=args.moln_scaler_npz_out,
        )
        return

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.smoke_test:
        run_smoke_test()
        return

    n_dotenv = _load_dotenv_if_present(ROOT / ".env")
    if n_dotenv > 0:
        log.info("Loaded %d entries from %s", n_dotenv, ROOT / ".env")

    gtfs_cache = GtfsDayCache(gtfs_dir=args.gtfs_dir)
    ref_stores = ReferenceStores()
    weather_store = LiveWeatherStore()
    model_engine = LiveModelEngine(
        models_dir=resolved_models_dir,
        n_threads=max(1, args.threads),
        scaler_path=resolved_scaler_path,
    )
    ring_buf = RollingAnomalyRingBuffer(args.ring_db)
    fchg_poller = DbTimetablesFchgPoller()
    strecken_poller = None
    if not args.no_strecken_info:
        try:
            try:
                from pipeline.strecken_info_poller import StreckenInfoPoller
            except ImportError:
                from strecken_info_poller import StreckenInfoPoller
            strecken_poller = StreckenInfoPoller()
        except Exception as exc:
            log.debug("StreckenInfoPoller unavailable (no-op): %s", exc)
    openboards_poller = None
    if not args.no_openboards:
        try:
            try:
                from pipeline.openboards_poller import OpenBoardsPoller
            except ImportError:
                from openboards_poller import OpenBoardsPoller
            openboards_poller = OpenBoardsPoller()
        except Exception as exc:
            log.debug("OpenBoardsPoller unavailable (no-op): %s", exc)
    state = DaemonState(
        ring_buffer=ring_buf,
        fchg_poller=fchg_poller,
        strecken_poller=strecken_poller,
        openboards_poller=openboards_poller,
    )

    ob_archive_dir = (
        (ROOT / "data" / "live" / "audit_vault" / "openboards_40hub")
        if (not args.no_openboards and not args.no_openboards_archive)
        else None
    )

    if args.once:
        try:
            res = run_inference_cycle(
                out_path=args.out,
                gtfs_cache=gtfs_cache,
                ref_stores=ref_stores,
                model_engine=model_engine,
                state=state,
                gtfs_rt_path=args.gtfs_rt,
                reload_url=args.reload_url,
                reload_timeout=args.reload_timeout,
                horizon_min=args.horizon_min,
                lookback_min=args.lookback_min,
                max_events=args.max_events,
                weather_store=weather_store,
                fetch_weather=not args.no_weather,
                enable_db_fchg=not args.no_db_fchg,
                enable_strecken_info=not args.no_strecken_info,
                enable_openboards=not args.no_openboards,
                enable_online_calib=args.enable_online_calib,
                enable_shadow_ab=args.enable_shadow_ab,
                rtrp_version=int(args.rtrp_version),
                openboards_archive_dir=ob_archive_dir,
                promote_ob_real_upstream=bool(args.promote_ob_real_upstream),
            )
            print(json.dumps(res, indent=2), flush=True)
        finally:
            ring_buf.close()
            model_engine.close()
        return

    stop_event = threading.Event()

    def _handle_sig(signum: int, _frame: Any) -> None:
        log.info("Received signal %d; shutting down cleanly...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    log.info(
        "Starting RTRP live inference daemon -> %s (interval=%.1fs, horizon=%dm, reload_url=%s)",
        args.out,
        args.interval_sec,
        args.horizon_min,
        args.reload_url or "disabled",
    )
    try:
        while not stop_event.is_set():
            t_start = time.time()
            try:
                run_inference_cycle(
                    out_path=args.out,
                    gtfs_cache=gtfs_cache,
                    ref_stores=ref_stores,
                    model_engine=model_engine,
                    state=state,
                    gtfs_rt_path=args.gtfs_rt,
                    reload_url=args.reload_url,
                    reload_timeout=args.reload_timeout,
                    horizon_min=args.horizon_min,
                    lookback_min=args.lookback_min,
                    max_events=args.max_events,
                    weather_store=weather_store,
                    fetch_weather=not args.no_weather,
                    enable_db_fchg=not args.no_db_fchg,
                    enable_strecken_info=not args.no_strecken_info,
                    enable_openboards=not args.no_openboards,
                    enable_online_calib=args.enable_online_calib,
                    enable_shadow_ab=args.enable_shadow_ab,
                    rtrp_version=int(args.rtrp_version),
                    openboards_archive_dir=ob_archive_dir,
                    promote_ob_real_upstream=bool(args.promote_ob_real_upstream),
                )
            except Exception:
                log.exception("Inference cycle failed; will retry on next interval")
            elapsed = time.time() - t_start
            sleep_s = max(0.5, float(args.interval_sec) - elapsed)
            stop_event.wait(timeout=sleep_s)
    finally:
        ring_buf.close()
        model_engine.close()


if __name__ == "__main__":
    main()
