"""Zero-LLM live audit collector daemon and Layer-1 anomaly detector for Resilient Transit Router.

Monitors the live `:8080` server via edge-triggered `/api/health` polling, captures
content-deduplicated GTFS-RT `.pb`, `.rtrp`, and `/api/rt/overlay_snapshot` frames into
a zlib-compressed audit vault with hard disk caps (2 GB rolling FIFO + 1 GB pinned,
max 3 exemplars per fingerprint per 24h), queries a stratified multi-leg portfolio
with Horvitz-Thompson weights, evaluates 15 deduplicated Layer-1 detectors, and
settles historical predictions under a 4-tier right-censoring-safe scheme.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import os
import signal
import sqlite3
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

try:
    from pipeline import live_audit_gt as gt
    from pipeline import live_audit_schema as schema
except ImportError:  # running directly inside pipeline/
    import live_audit_gt as gt  # type: ignore[no-redef]
    import live_audit_schema as schema  # type: ignore[no-redef]

log = logging.getLogger("live_audit_collector")

ROOT = Path(__file__).resolve().parent.parent
BERLIN_TZ = ZoneInfo("Europe/Berlin")

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_ROLLING_CAP_BYTES = 12 * 1024 * 1024 * 1024  # 12 GB (supports 7-day Gate 2 vault)
DEFAULT_PINNED_CAP_BYTES = 1 * 1024 * 1024 * 1024   # 1 GB
DEFAULT_EDGE_TIMEOUT_SEC = 180.0
DEFAULT_SETTLE_GRACE_SEC = 30 * 60
DEFAULT_SETTLE_RECHECK_WINDOW_SEC = 2 * 3600
DEFAULT_T2_NEAR_ARR_WINDOW_MIN = 45.0
DEFAULT_T1_POST_ARR_LAG_SEC = 120

RTRP_MAGIC = b"RTRP"
RTRP_HEADER_BYTES = 200
RTRP_TRIP_ENTRY_BYTES = 12
RTRP_EVENT_BYTES_V1 = 68
RTRP_EVENT_BYTES_V2 = 80
RTRP_NUM_BINS = 20
RTRP_D_OBS_MISSING = -32768
RTRP_FLAG_CANCELED = 0x0004
RTRP_FLAG_HAS_D_OBS = 0x0008
RTRP_FLAG_TELEMETRY_MISSING = 0x0040
RTRP_BIN_CENTERS: tuple[float, ...] = (
    0.0, 1.0, 2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.5, 18.0,
    23.5, 31.0, 40.5, 53.0, 68.0, 85.5, 108.0, 135.5, 165.5, 210.0,
)

ENGINE_BIN_CANDIDATES: tuple[Path, ...] = (
    ROOT / "engine" / "target-replay" / "release" / "resilient-transit-router",
    ROOT / "engine" / "target" / "release" / "resilient-transit-router",
)


# ---------------------------------------------------------------------------
# Portfolio specification (5 strata, Horvitz-Thompson weights)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioTemplate:
    stratum: str
    origin_name: str
    dest_name: str
    mode: str = "flex"
    risk_profile: str = "balanced"
    walk_pace: str = "normal"
    walk_offset_min: int = 0
    extra_params: tuple[tuple[str, str], ...] = ()
    bottleneck_hubs: tuple[str, ...] = ()


STRATUM_POOLS: dict[str, tuple[PortfolioTemplate, ...]] = {
    "fv_fv_hub": (
        PortfolioTemplate("fv_fv_hub", "Frankfurt (Main) Hbf", "München Hbf"),
        PortfolioTemplate("fv_fv_hub", "Berlin Hbf", "Köln Hbf"),
        PortfolioTemplate("fv_fv_hub", "Hamburg Hbf", "München Hbf"),
        PortfolioTemplate("fv_fv_hub", "Hannover Hbf", "Frankfurt (Main) Hbf"),
    ),
    "mixed_fv_rv": (
        PortfolioTemplate("mixed_fv_rv", "Freiburg (Breisgau) Hbf", "Frankfurt (Main) Hbf"),
        PortfolioTemplate("mixed_fv_rv", "Mannheim Hbf", "Stuttgart Hbf"),
        PortfolioTemplate("mixed_fv_rv", "Stuttgart Hbf", "Ulm Hbf"),
        PortfolioTemplate("mixed_fv_rv", "Frankfurt (Main) Hbf", "Stuttgart Hbf"),
    ),
    "disrupted_corridor": (
        PortfolioTemplate(
            "disrupted_corridor",
            "Berlin Hbf",
            "Köln Hbf",
            bottleneck_hubs=("Köln", "Dortmund", "Düsseldorf", "Hamm"),
        ),
        PortfolioTemplate(
            "disrupted_corridor",
            "Frankfurt (Main) Hbf",
            "Köln Hbf",
            bottleneck_hubs=("Frankfurt", "Köln", "Mannheim", "Mainz"),
        ),
        PortfolioTemplate(
            "disrupted_corridor",
            "Hamburg Hbf",
            "Frankfurt (Main) Hbf",
            bottleneck_hubs=("Hamburg", "Hannover", "Kassel", "Göttingen"),
        ),
        PortfolioTemplate(
            "disrupted_corridor",
            "Mannheim Hbf",
            "München Hbf",
            bottleneck_hubs=("Mannheim", "Stuttgart", "Ulm", "Augsburg"),
        ),
    ),
    "regional_only": (
        PortfolioTemplate("regional_only", "Frankfurt (Main) Hbf", "Mainz Hbf", mode="regional"),
        PortfolioTemplate("regional_only", "München Hbf", "Augsburg Hbf", mode="regional"),
        PortfolioTemplate("regional_only", "Köln Hbf", "Düsseldorf Hbf", mode="regional"),
        PortfolioTemplate("regional_only", "Hannover Hbf", "Hamburg Hbf", mode="regional"),
    ),
    "param_sweep_control": (
        PortfolioTemplate(
            "param_sweep_control",
            "Berlin Hbf",
            "Köln Hbf",
            risk_profile="p90",
            walk_pace="relaxed3",
            walk_offset_min=4,
            extra_params=(("theta", "0.075"), ("miss_penalty", "25")),
        ),
        PortfolioTemplate(
            "param_sweep_control",
            "Frankfurt (Main) Hbf",
            "München Hbf",
            risk_profile="mean",
            walk_pace="fast",
            walk_offset_min=0,
            extra_params=(("theta", "0.0"), ("miss_penalty", "0")),
        ),
    ),
}


def compute_query_window(now_ts: int) -> tuple[str, str, str]:
    """Return deterministic `(service_date, min_dep, max_dep)` window in Berlin time."""
    dt = datetime.fromtimestamp(now_ts, tz=BERLIN_TZ)
    service_date = dt.date().isoformat()
    now_min = dt.hour * 60 + dt.minute
    # Snap start to 30-min block so queries remain stable across ticks in the same window.
    block_start = max(0, ((now_min - 15) // 30) * 30)
    if block_start >= 22 * 60:
        block_start = 20 * 60
    block_end = min(23 * 60 + 55, block_start + 240)
    min_dep = f"{block_start // 60:02d}:{block_start % 60:02d}"
    max_dep = f"{block_end // 60:02d}:{block_end % 60:02d}"
    return service_date, min_dep, max_dep


def build_stratified_portfolio(
    *,
    active_queries: int,
    service_date: str,
    min_dep: str,
    max_dep: str,
    bottleneck_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Select up to `active_queries` queries across all 5 strata with HT weights."""
    n_target = max(1, int(active_queries))
    strata_order = [
        "fv_fv_hub",
        "mixed_fv_rv",
        "disrupted_corridor",
        "regional_only",
        "param_sweep_control",
    ]
    bn_low = " ".join(bottleneck_names).lower()

    ordered_pools: dict[str, list[PortfolioTemplate]] = {}
    for st in strata_order:
        items = list(STRATUM_POOLS[st])
        if st == "disrupted_corridor" and bn_low:
            items.sort(
                key=lambda t: (
                    -sum(1 for h in t.bottleneck_hubs if h.lower() in bn_low),
                    t.origin_name,
                )
            )
        ordered_pools[st] = items

    selected: list[PortfolioTemplate] = []
    idx_by_stratum = {st: 0 for st in strata_order}
    while len(selected) < n_target:
        added_any = False
        for st in strata_order:
            if len(selected) >= n_target:
                break
            pool = ordered_pools[st]
            idx = idx_by_stratum[st]
            if idx < len(pool):
                selected.append(pool[idx])
                idx_by_stratum[st] = idx + 1
                added_any = True
        if not added_any:
            break

    counts_per_stratum: dict[str, int] = {}
    for tpl in selected:
        counts_per_stratum[tpl.stratum] = counts_per_stratum.get(tpl.stratum, 0) + 1

    queries: list[dict[str, Any]] = []
    for tpl in selected:
        pool_n = len(STRATUM_POOLS[tpl.stratum])
        sel_n = max(1, counts_per_stratum[tpl.stratum])
        ht_weight = round(pool_n / float(sel_n), 4)
        params = {
            "from": tpl.origin_name,
            "to": tpl.dest_name,
            "date": service_date,
            "min_dep": min_dep,
            "max_dep": max_dep,
            "mode": tpl.mode,
            "risk": tpl.risk_profile,
            "walk_pace": tpl.walk_pace,
            "walk_offset": str(tpl.walk_offset_min),
        }
        for k, v in tpl.extra_params:
            params[k] = v
        sig = json.dumps(
            {
                "stratum": tpl.stratum,
                "params": params,
            },
            sort_keys=True,
        )
        qid = f"{tpl.stratum}:{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"
        queries.append(
            {
                "query_id": qid,
                "origin_name": tpl.origin_name,
                "dest_name": tpl.dest_name,
                "sampling_stratum": tpl.stratum,
                "ht_weight": ht_weight,
                "service_date": service_date,
                "min_dep": min_dep,
                "max_dep": max_dep,
                "mode": tpl.mode,
                "risk_profile": tpl.risk_profile,
                "walk_pace": tpl.walk_pace,
                "walk_offset_min": tpl.walk_offset_min,
                "params": params,
            }
        )
    return queries


# ---------------------------------------------------------------------------
# Pure-Python RTRP binary reader (v1 & v2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RtrpEventInfo:
    stop_seq: int
    d_obs_min: int | None
    p_cancel: float
    is_canceled: bool
    is_telemetry_missing: bool
    expected_delay_min: float


@dataclass
class RtrpParsedSnapshot:
    version: int
    copula_nu: int
    snapshot_ts: int
    horizon_end_ts: int
    n_trips: int
    n_events: int
    model_tag: str
    events_by_trip: dict[str, dict[int, RtrpEventInfo]]


def parse_rtrp_bytes(raw: bytes) -> RtrpParsedSnapshot | None:
    """Parse an RTRP v1/v2 binary snapshot in pure Python, returning None if invalid."""
    if len(raw) < RTRP_HEADER_BYTES + 4 or raw[:4] != RTRP_MAGIC:
        return None
    payload_len = len(raw) - 4
    exp_crc = struct.unpack_from("<I", raw, payload_len)[0]
    if (zlib.crc32(raw[:payload_len]) & 0xFFFFFFFF) != exp_crc:
        return None

    ver, num_bins, rank_r, header_flags, n_trips, n_events, str_len, snap_ts, hor_ts = (
        struct.unpack_from("<HHHHIIIqq", raw, 4)
    )
    if ver not in (1, 2) or num_bins != RTRP_NUM_BINS:
        return None
    copula_nu = header_flags & 0x00FF
    stride = RTRP_EVENT_BYTES_V2 if ver == 2 else RTRP_EVENT_BYTES_V1
    str_start = RTRP_HEADER_BYTES
    trip_start = str_start + str_len
    event_start = trip_start + n_trips * RTRP_TRIP_ENTRY_BYTES
    if event_start + n_events * stride + 4 != len(raw):
        return None

    str_pool = raw[str_start:trip_start]
    events_list: list[RtrpEventInfo] = []
    for idx in range(n_events):
        off = event_start + idx * stride
        p_cancel = struct.unpack_from("<f", raw, off)[0]
        if ver == 2:
            p_ontime = struct.unpack_from("<f", raw, off + 0x04)[0]
            weights = struct.unpack_from("<4f", raw, off + 0x08)
            mus = struct.unpack_from("<4f", raw, off + 0x18)
            sigmas = struct.unpack_from("<4f", raw, off + 0x28)
            stop_seq, d_obs_raw, ov_lb, um_lb, flags = struct.unpack_from("<HhBBH", raw, off + 0x48)
            w_sum = sum(weights)
            cond_mean = 0.0
            moln_shift = -1.0 if (header_flags & 0x0100) != 0 else 0.0
            if w_sum > 0:
                import math

                for wk, mk, sk in zip(weights, mus, sigmas):
                    if wk > 0:
                        cond_mean += (wk / w_sum) * max(0.0, math.exp(mk + 0.5 * sk * sk) + moln_shift)
            exp_d = max(float(ov_lb), float(um_lb), (1.0 - p_ontime) * cond_mean)
        else:
            pmf_q16 = struct.unpack_from("<20H", raw, off + 0x04)
            stop_seq, d_obs_raw, ov_lb, um_lb, flags = struct.unpack_from("<HhBBH", raw, off + 0x3C)
            qsum = sum(pmf_q16)
            if qsum > 0:
                exp_d = sum((q / qsum) * c for q, c in zip(pmf_q16, RTRP_BIN_CENTERS))
            else:
                exp_d = 0.0
            exp_d = max(float(ov_lb), float(um_lb), exp_d)

        has_d = (flags & RTRP_FLAG_HAS_D_OBS) != 0 and d_obs_raw != RTRP_D_OBS_MISSING
        events_list.append(
            RtrpEventInfo(
                stop_seq=int(stop_seq),
                d_obs_min=int(d_obs_raw) if has_d else None,
                p_cancel=float(p_cancel),
                is_canceled=bool((flags & RTRP_FLAG_CANCELED) != 0 or p_cancel >= 1.0 - 1e-6),
                is_telemetry_missing=bool((flags & RTRP_FLAG_TELEMETRY_MISSING) != 0),
                expected_delay_min=round(exp_d, 2),
            )
        )

    by_trip: dict[str, dict[int, RtrpEventInfo]] = {}
    for t in range(n_trips):
        off = trip_start + t * RTRP_TRIP_ENTRY_BYTES
        s_off, s_len, ev_cnt, ev_start = struct.unpack_from("<IHHI", raw, off)
        if s_off + s_len > len(str_pool) or ev_start + ev_cnt > len(events_list):
            continue
        tid = str_pool[s_off : s_off + s_len].decode("utf-8", errors="replace")
        ev_map = {ev.stop_seq: ev for ev in events_list[ev_start : ev_start + ev_cnt]}
        by_trip[tid] = ev_map

    return RtrpParsedSnapshot(
        version=ver,
        copula_nu=copula_nu,
        snapshot_ts=int(snap_ts),
        horizon_end_ts=int(hor_ts),
        n_trips=int(n_trips),
        n_events=int(n_events),
        model_tag=f"rtrp-v{ver}-nu{copula_nu}",
        events_by_trip=by_trip,
    )


# ---------------------------------------------------------------------------
# HTTP helpers (always ProxyHandler({}) for 127.0.0.1 / localhost)
# ---------------------------------------------------------------------------


class LocalHttpClient:
    """HTTP client enforcing `ProxyHandler({})` on local engine endpoints."""

    def __init__(self, base_url: str, timeout_sec: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

    def get_bytes(self, path: str) -> tuple[int, bytes | None, float]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET", headers={"Accept-Encoding": "gzip"})
        t0 = time.perf_counter()
        try:
            with self._opener.open(req, timeout=self.timeout_sec) as resp:
                raw = resp.read()
                ms = (time.perf_counter() - t0) * 1000.0
                enc = (resp.headers.get("Content-Encoding") or "").lower()
                if "gzip" in enc or raw[:2] == b"\x1f\x8b":
                    try:
                        raw = gzip.decompress(raw)
                    except OSError:
                        pass
                return int(resp.status), raw, ms
        except urllib.error.HTTPError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return int(exc.code), None, ms
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            log.debug("HTTP GET %s failed: %s", path, type(exc).__name__)
            return 0, None, ms

    def get_json(self, path: str) -> tuple[int, Any, float]:
        status, raw, ms = self.get_bytes(path)
        if raw is None:
            return status, None, ms
        try:
            return status, json.loads(raw.decode("utf-8")), ms
        except Exception:
            return status, None, ms


# ---------------------------------------------------------------------------
# Zlib Vault with hard disk caps (2 GB rolling + 1 GB pinned)
# ---------------------------------------------------------------------------


def enforce_vault_caps(
    conn: sqlite3.Connection,
    *,
    rolling_cap_bytes: int = DEFAULT_ROLLING_CAP_BYTES,
    pinned_cap_bytes: int = DEFAULT_PINNED_CAP_BYTES,
) -> dict[str, int]:
    """Enforce FIFO eviction on unpinned vault frames to keep rolling <= `rolling_cap_bytes`."""
    evicted_frames = 0
    evicted_bytes = 0
    usage = schema.get_vault_usage(conn)
    rolling = usage["rolling_bytes"]

    if rolling > rolling_cap_bytes:
        rows = conn.execute(
            """
            SELECT frame_id, pb_vault_path, rtrp_vault_path, overlay_vault_path, ob_vault_path, vault_bytes
            FROM frames
            WHERE is_pinned = 0 AND vault_bytes > 0
            ORDER BY captured_ts ASC, frame_id ASC
            """
        ).fetchall()
        for r in rows:
            if rolling <= rolling_cap_bytes:
                break
            for col in ("pb_vault_path", "rtrp_vault_path", "overlay_vault_path", "ob_vault_path"):
                vp = r[col]
                if vp:
                    p = Path(vp)
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            b = int(r["vault_bytes"] or 0)
            conn.execute(
                """
                UPDATE frames
                SET pb_vault_path = NULL,
                    rtrp_vault_path = NULL,
                    overlay_vault_path = NULL,
                    ob_vault_path = NULL,
                    vault_bytes = 0
                WHERE frame_id = ?
                """,
                (int(r["frame_id"]),),
            )
            rolling -= b
            evicted_frames += 1
            evicted_bytes += b
        conn.commit()

    return {
        "evicted_frames": evicted_frames,
        "evicted_bytes": evicted_bytes,
        "rolling_bytes": max(0, rolling),
        "pinned_bytes": usage["pinned_bytes"],
        "pinned_cap_bytes": int(pinned_cap_bytes),
    }


def write_frame_to_vault(
    vault_dir: Path,
    *,
    captured_ts: int,
    feed_timestamp: int,
    pb_sha256: str = "",
    rtrp_snapshot_ts: int = -1,
    rtrp_sha256: str = "",
    pb_bytes: bytes | None,
    rtrp_bytes: bytes | None,
    overlay_bytes: bytes | None,
) -> tuple[str | None, str | None, str | None, int]:
    """Compress frame payloads with stdlib zlib using content-addressed filenames."""
    vault_dir.mkdir(parents=True, exist_ok=True)
    pb_tag = pb_sha256[:12] if pb_sha256 else "nopb"
    rt_tag = rtrp_sha256[:12] if rtrp_sha256 else "nortrp"
    tag = f"frame_{feed_timestamp}_{pb_tag}_{rtrp_snapshot_ts}_{rt_tag}"
    if pb_tag == "nopb" and rt_tag == "nortrp":
        tag = f"frame_{captured_ts}_{feed_timestamp}"
    total = 0
    pb_path: str | None = None
    rtrp_path: str | None = None
    ov_path: str | None = None

    def _write_zlib(suffix: str, data: bytes) -> tuple[str, int]:
        out_p = vault_dir / f"{tag}{suffix}"
        if not out_p.exists():
            comp = zlib.compress(data, level=6)
            tmp_p = vault_dir / f".{tag}{suffix}.{os.getpid()}.tmp"
            tmp_p.write_bytes(comp)
            tmp_p.replace(out_p)
            return str(out_p), len(comp)
        return str(out_p), out_p.stat().st_size

    if pb_bytes is not None:
        pb_path, n = _write_zlib(".pb.zlib", pb_bytes)
        total += n
    if rtrp_bytes is not None:
        rtrp_path, n = _write_zlib(".rtrp.zlib", rtrp_bytes)
        total += n
    if overlay_bytes is not None:
        ov_path, n = _write_zlib(".overlay.json.zlib", overlay_bytes)
        total += n
    return pb_path, rtrp_path, ov_path, total


def write_openboards_to_vault(
    vault_dir: Path,
    *,
    captured_ts: int,
    feed_timestamp: int,
    pb_sha256: str = "",
    rtrp_snapshot_ts: int = -1,
    rtrp_sha256: str = "",
    ob_bytes: bytes | None,
) -> tuple[str | None, int]:
    """Compress a compact OpenBoards cause/backfill JSON snapshot into the audit vault."""
    if not ob_bytes:
        return None, 0
    vault_dir.mkdir(parents=True, exist_ok=True)
    pb_tag = pb_sha256[:12] if pb_sha256 else "nopb"
    rt_tag = rtrp_sha256[:12] if rtrp_sha256 else "nortrp"
    tag = f"frame_{feed_timestamp}_{pb_tag}_{rtrp_snapshot_ts}_{rt_tag}"
    if pb_tag == "nopb" and rt_tag == "nortrp":
        tag = f"frame_{captured_ts}_{feed_timestamp}"
    out_p = vault_dir / f"{tag}.openboards.json.zlib"
    if not out_p.exists():
        comp = zlib.compress(ob_bytes, level=6)
        tmp_p = vault_dir / f".{tag}.openboards.json.zlib.{os.getpid()}.tmp"
        tmp_p.write_bytes(comp)
        tmp_p.replace(out_p)
        return str(out_p), len(comp)
    return str(out_p), out_p.stat().st_size


# ---------------------------------------------------------------------------
# Layer-1 Detectors (15 detectors, fingerprint-deduplicated)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectedAnomaly:
    detector: str
    severity: str
    root_cause_bucket: str
    train_cat: str
    has_rtrp: bool
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    query_id: str | None = None
    trip_id: str | None = None
    extra_fingerprint: str = ""


def _delay_bin_centers_from_upper(bin_upper: Sequence[int]) -> list[float]:
    if not bin_upper or len(bin_upper) < 2:
        return [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.5, 43.0, 60.5, 83.0, 113.0, 165.0]
    centers = [0.0]
    for i in range(1, len(bin_upper) - 1):
        centers.append(0.5 * ((float(bin_upper[i - 1]) + 1.0) + float(bin_upper[i])))
    centers.append(float(bin_upper[-2]) + 35.0)
    return centers


def detect_gtfs_rt_engine_parity(
    *,
    frame_meta: dict[str, Any],
    leg_row: dict[str, Any] | None = None,
) -> list[DetectedAnomaly]:
    """Detector 1: `gtfs_rt_engine_parity` (PB vs engine live delay/cancel counts)."""
    out: list[DetectedAnomaly] = []
    if leg_row is not None:
        cat = str(leg_row.get("train_cat") or "")
        has_rtrp = bool(leg_row.get("has_rtrp"))
        qid = leg_row.get("query_id")
        tid = leg_row.get("trip_id")
        pb_can = bool(leg_row.get("raw_pb_trip_canceled"))
        eng_can = bool(leg_row.get("eng_live_canceled"))
        if pb_can and not eng_can:
            out.append(
                DetectedAnomaly(
                    detector="gtfs_rt_engine_parity",
                    severity="error",
                    root_cause_bucket="cancel_mismatch",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: raw PB trip_canceled=True but eng_live_canceled=False",
                    details={"pb_canceled": True, "eng_canceled": False},
                )
            )
            return out

        pb_arr = leg_row.get("raw_pb_clamped_arr_delay_min")
        eng_arr = leg_row.get("eng_live_arr_delay_min")
        if pb_arr is not None and eng_arr is not None and abs(float(pb_arr) - float(eng_arr)) > 2.0:
            out.append(
                DetectedAnomaly(
                    detector="gtfs_rt_engine_parity",
                    severity="warn",
                    root_cause_bucket="delay_mismatch",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: PB arr delay {pb_arr}m vs engine {eng_arr}m",
                    details={"pb_arr": pb_arr, "eng_arr": eng_arr},
                )
            )
        elif (
            pb_arr is not None
            and float(pb_arr) >= 2.0
            and eng_arr is None
            and not pb_can
            and not eng_can
            and not leg_row.get("raw_pb_all_stops_skipped")
            and not leg_row.get("raw_pb_board_stop_skipped")
            and not leg_row.get("raw_pb_alight_stop_skipped")
        ):
            out.append(
                DetectedAnomaly(
                    detector="gtfs_rt_engine_parity",
                    severity="warn",
                    root_cause_bucket="missing_engine_live",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: PB arr delay {pb_arr}m dropped by engine (None)",
                    details={"pb_arr": pb_arr, "eng_arr": None},
                )
            )
        return out

    pb_can_n = frame_meta.get("pb_canceled_trips") or 0
    eng_can_n = frame_meta.get("eng_canceled_trips") or 0
    if pb_can_n >= 5 and eng_can_n == 0:
        out.append(
            DetectedAnomaly(
                detector="gtfs_rt_engine_parity",
                severity="warn",
                root_cause_bucket="feed_cancel_count_zero",
                train_cat="ALL",
                has_rtrp=bool(frame_meta.get("rtrp_n_events")),
                summary=f"PB has {pb_can_n} canceled trips but engine /api/health reports 0",
                details={"pb_canceled_trips": pb_can_n, "eng_canceled_trips": eng_can_n},
            )
        )
    return out


def detect_cancel_skip_blindness(
    *,
    leg_row: dict[str, Any] | None = None,
    itinerary: dict[str, Any] | None = None,
    pb_feed: gt.PbFeed | None = None,
    static_gtfs: gt.StaticGtfsCache | None = None,
    service_date: str = "",
    query_id: str | None = None,
) -> list[DetectedAnomaly]:
    """Detector 2: `cancel_skip_blindness` on active legs, `fallback_legs`, and `origin_cancel_fallbacks`."""
    out: list[DetectedAnomaly] = []
    if leg_row is not None:
        cat = str(leg_row.get("train_cat") or "")
        has_rtrp = bool(leg_row.get("has_rtrp"))
        qid = leg_row.get("query_id") or query_id
        tid = leg_row.get("trip_id")
        eng_can = bool(leg_row.get("eng_live_canceled"))
        for flag, bucket in (
            ("raw_pb_trip_canceled", "trip_canceled_blind"),
            ("raw_pb_all_stops_skipped", "all_stops_skipped"),
            ("raw_pb_board_stop_skipped", "board_stop_skipped"),
            ("raw_pb_alight_stop_skipped", "alight_stop_skipped"),
        ):
            if leg_row.get(flag) and not eng_can:
                out.append(
                    DetectedAnomaly(
                        detector="cancel_skip_blindness",
                        severity="error",
                        root_cause_bucket=bucket,
                        train_cat=cat,
                        has_rtrp=has_rtrp,
                        query_id=qid,
                        trip_id=tid,
                        summary=f"{tid}: {flag}=True yet eng_live_canceled=False",
                        details={"flag": flag},
                    )
                )
                break

    if itinerary is not None and pb_feed is not None and service_date:
        def _check_fb_list(fbs: Sequence[dict[str, Any]], bucket: str) -> None:
            for fb in fbs:
                for fl in fb.get("fallback_legs") or []:
                    ftid = str(fl.get("trip_id") or "")
                    _, raw_ftid, _ = gt.StaticGtfsCache.parse_trip_id(ftid)
                    if not raw_ftid:
                        continue
                    fid = str(fl.get("from_id") or "")
                    toid = str(fl.get("to_id") or "")
                    dmin = fl.get("dep_min")
                    amin = fl.get("arr_min")
                    f_base, _ = gt.strip_zone_suffix(fid)
                    t_base, _ = gt.strip_zone_suffix(toid)
                    res = (
                        static_gtfs.resolve_leg(ftid, fid, toid, dmin, amin, service_date)
                        if static_gtfs is not None
                        else None
                    )
                    pb_tr = gt.resolve_leg_pb_truth(
                        pb_feed,
                        raw_trip_id=raw_ftid,
                        service_date=service_date,
                        sched_dep_min=dmin,
                        sched_arr_min=amin,
                        board_gtfs_seq=res.board.gtfs_stop_sequence if res else None,
                        alight_gtfs_seq=res.alight.gtfs_stop_sequence if res else None,
                        board_stop_ids=res.board.sibling_child_ids if res else (f_base,),
                        alight_stop_ids=res.alight.sibling_child_ids if res else (t_base,),
                        trip_service_date=res.service_date if res else service_date,
                        total_static_stops=res.total_stops if res else None,
                    )
                    if pb_tr.trip_canceled or pb_tr.all_stops_skipped or pb_tr.board_stop_skipped or pb_tr.alight_stop_skipped:
                        out.append(
                            DetectedAnomaly(
                                detector="cancel_skip_blindness",
                                severity="error",
                                root_cause_bucket=bucket,
                                train_cat="",
                                has_rtrp=False,
                                query_id=query_id,
                                trip_id=ftid,
                                summary=f"Recommended fallback leg {ftid} is canceled/skipped in PB",
                                details={
                                    "bucket": bucket,
                                    "next_trip_id": fb.get("next_trip_id"),
                                    "pb_trip_canceled": pb_tr.trip_canceled,
                                    "pb_all_skipped": pb_tr.all_stops_skipped,
                                },
                            )
                        )
                        return

        for tn in itinerary.get("transfer_nodes") or []:
            _check_fb_list(tn.get("fallbacks") or [], "transfer_fallback_canceled")
        _check_fb_list(itinerary.get("origin_cancel_fallbacks") or [], "origin_cancel_fallback_canceled")
    return out


def detect_gtfs_rt_vs_openboards_gap(
    leg_row: dict[str, Any],
    *,
    pb_timestamp: int | None,
) -> list[DetectedAnomaly]:
    """Detector 3: `gtfs_rt_vs_openboards_gap` (`unique`/`disambiguated` & `|ob.updated_ts - pb.timestamp| <= 120s`)."""
    ob_ts = leg_row.get("ob_updated_ts")
    if pb_timestamp is None or ob_ts is None:
        return []
    if abs(int(ob_ts) - int(pb_timestamp)) > 120:
        return []

    out: list[DetectedAnomaly] = []
    cat = str(leg_row.get("train_cat") or "")
    has_rtrp = bool(leg_row.get("has_rtrp"))
    qid = leg_row.get("query_id")
    tid = leg_row.get("trip_id")
    valid_statuses = ("unique", "disambiguated")

    for side, st_col, ob_can_col, ob_d_col, pb_can_col, pb_d_col in (
        ("dep", "ob_dep_match_status", "ob_dep_canceled", "ob_dep_delay_min", "raw_pb_trip_canceled", "raw_pb_clamped_dep_delay_min"),
        ("arr", "ob_arr_match_status", "ob_arr_canceled", "ob_arr_delay_min", "raw_pb_trip_canceled", "raw_pb_clamped_arr_delay_min"),
    ):
        if leg_row.get(st_col) not in valid_statuses:
            continue
        ob_can = bool(leg_row.get(ob_can_col))
        pb_can = bool(leg_row.get(pb_can_col)) or bool(leg_row.get("raw_pb_all_stops_skipped"))
        if ob_can and not pb_can:
            out.append(
                DetectedAnomaly(
                    detector="gtfs_rt_vs_openboards_gap",
                    severity="error",
                    root_cause_bucket=f"ob_{side}_cancel_pb_missing",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: OpenBoards {side} canceled within 120s of PB, PB not canceled",
                    details={"side": side, "ob_ts": ob_ts, "pb_ts": pb_timestamp},
                )
            )
            continue
        ob_d = leg_row.get(ob_d_col)
        pb_d = leg_row.get(pb_d_col)
        if ob_d is not None and pb_d is not None and abs(float(ob_d) - float(pb_d)) >= 4.0:
            out.append(
                DetectedAnomaly(
                    detector="gtfs_rt_vs_openboards_gap",
                    severity="warn",
                    root_cause_bucket=f"ob_pb_{side}_delay_gap",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: OB {side} delay {ob_d}m vs PB {pb_d}m",
                    details={"side": side, "ob_delay": ob_d, "pb_delay": pb_d},
                )
            )
    return out


def detect_route_vs_trip_consistency(
    leg_row: dict[str, Any],
    *,
    frame_split: bool | int = 0,
) -> list[DetectedAnomaly]:
    """Detector 4: `route_vs_trip_consistency` (`/api/route` vs `/api/trip` on unsplit frame)."""
    if frame_split:
        return []
    trip_can = leg_row.get("trip_api_canceled")
    if trip_can is None and leg_row.get("trip_api_arr_delay_min") is None:
        return []

    out: list[DetectedAnomaly] = []
    cat = str(leg_row.get("train_cat") or "")
    has_rtrp = bool(leg_row.get("has_rtrp"))
    qid = leg_row.get("query_id")
    tid = leg_row.get("trip_id")
    eng_can = bool(leg_row.get("eng_live_canceled"))

    if trip_can is not None and bool(trip_can) != eng_can:
        out.append(
            DetectedAnomaly(
                detector="route_vs_trip_consistency",
                severity="error",
                root_cause_bucket="cancel_disagreement",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: /api/route live_canceled={eng_can} vs /api/trip {bool(trip_can)}",
                details={"route_canceled": eng_can, "trip_canceled": bool(trip_can)},
            )
        )

    r_arr = leg_row.get("eng_live_arr_delay_min")
    t_arr = leg_row.get("trip_api_arr_delay_min")
    if r_arr is not None and t_arr is not None and abs(float(r_arr) - float(t_arr)) > 1.5:
        out.append(
            DetectedAnomaly(
                detector="route_vs_trip_consistency",
                severity="warn",
                root_cause_bucket="delay_disagreement",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: /api/route live_arr={r_arr}m vs /api/trip {t_arr}m",
                details={"route_arr": r_arr, "trip_arr": t_arr},
            )
        )

    r_exp = leg_row.get("est_arr_delay_min")
    t_exp = leg_row.get("trip_api_exp_arr_delay_min")
    if not eng_can and r_exp is not None and t_exp is not None and abs(float(r_exp) - float(t_exp)) > 2.5:
        out.append(
            DetectedAnomaly(
                detector="route_vs_trip_consistency",
                severity="warn",
                root_cause_bucket="expected_delay_disagreement",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: /api/route exp_arr={r_exp}m vs /api/trip {t_exp}m",
                details={"route_exp": r_exp, "trip_exp": t_exp},
            )
        )
    return out


def detect_rtrp_live_divergence(
    leg_row: dict[str, Any],
    *,
    rtrp_ev: RtrpEventInfo | None,
) -> list[DetectedAnomaly]:
    """Detector 5: `rtrp_live_divergence` (RTRP baked `d_obs` vs current live PB)."""
    if not leg_row.get("has_rtrp") or rtrp_ev is None:
        return []
    cat = str(leg_row.get("train_cat") or "")
    qid = leg_row.get("query_id")
    tid = leg_row.get("trip_id")
    pb_arr = leg_row.get("raw_pb_clamped_arr_delay_min")
    # rtrp_ev is the arrival-stop RTRP record, so compare against arrival-side PB cancellation
    # (board-only stop skip keeps the arrival stop non-canceled in RTRP while engine cancels the leg).
    alight_pb_can = bool(
        leg_row.get("raw_pb_trip_canceled")
        or leg_row.get("raw_pb_all_stops_skipped")
        or leg_row.get("raw_pb_alight_stop_skipped")
    )

    if rtrp_ev.is_canceled != alight_pb_can:
        return [
            DetectedAnomaly(
                detector="rtrp_live_divergence",
                severity="warn",
                root_cause_bucket="rtrp_cancel_contradiction",
                train_cat=cat,
                has_rtrp=True,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: RTRP canceled={rtrp_ev.is_canceled} vs PB canceled={alight_pb_can}",
                details={"rtrp_canceled": rtrp_ev.is_canceled, "pb_canceled": alight_pb_can},
            )
        ]

    if rtrp_ev.d_obs_min is not None and pb_arr is not None:
        # Compare signed-vs-signed when available, else clamped RTRP d_obs against clamped PB delay.
        pb_signed = leg_row.get("raw_pb_signed_arr_delay_min")
        if rtrp_ev.d_obs_min < 0 and pb_signed is not None:
            rtrp_cmp = float(rtrp_ev.d_obs_min)
            pb_cmp = float(pb_signed)
        else:
            rtrp_cmp = max(0.0, float(rtrp_ev.d_obs_min))
            pb_cmp = float(pb_arr)
        diff = abs(rtrp_cmp - pb_cmp)
        if diff >= 4.0:
            est = leg_row.get("est_arr_delay_min")
            # Engine applies rtrp_live_shift_min when 4 <= |d_live - d_snap| < 45 and d_live > 0;
            # suppress only when the engine estimate moved into agreement with PB along the shift direction.
            if est is not None and float(pb_arr) > 0 and diff < 45.0:
                est_f = float(est)
                pb_f = float(pb_arr)
                if (pb_cmp >= rtrp_cmp and est_f >= pb_f - 2.0) or (
                    pb_cmp < rtrp_cmp and abs(est_f - pb_f) <= 3.0
                ):
                    return []
            bucket = (
                "rtrp_stale_override"
                if est is not None and abs(float(est) - float(pb_arr)) >= 4.0
                else "rtrp_pb_contradiction"
            )
            return [
                DetectedAnomaly(
                    detector="rtrp_live_divergence",
                    severity="warn",
                    root_cause_bucket=bucket,
                    train_cat=cat,
                    has_rtrp=True,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: RTRP d_obs={rtrp_ev.d_obs_min}m vs PB={pb_arr}m (est={est}m)",
                    details={"rtrp_d_obs": rtrp_ev.d_obs_min, "pb_arr": pb_arr, "est_arr": est},
                )
            ]
    return []


def detect_rtrp_cap_saturation(frame_meta: dict[str, Any]) -> list[DetectedAnomaly]:
    """Detector 6: `rtrp_cap_saturation` (75k legacy cap or 150k cap + `rtrp_leg_coverage_pct`)."""
    n_ev = frame_meta.get("rtrp_n_events")
    cov = frame_meta.get("rtrp_leg_coverage_pct")
    if n_ev is None:
        return []
    n_ev_i = int(n_ev)
    if n_ev_i != 75000 and n_ev_i < 150000:
        return []
    cap_tag = "150k" if n_ev_i >= 150000 else "75k"
    bucket = f"cap_{cap_tag}_low_coverage" if (cov is not None and float(cov) < 70.0) else f"cap_{cap_tag}_saturated"
    sev = "error" if bucket.endswith("_low_coverage") else "warn"
    return [
        DetectedAnomaly(
            detector="rtrp_cap_saturation",
            severity=sev,
            root_cause_bucket=bucket,
            train_cat="ALL",
            has_rtrp=True,
            summary=f"RTRP hit {cap_tag} event cap (n_events={n_ev}, leg_coverage={cov}%)",
            details={"rtrp_n_events": n_ev, "rtrp_leg_coverage_pct": cov},
        )
    ]


def detect_rtrp_staleness(health: dict[str, Any], *, captured_ts: int) -> list[DetectedAnomaly]:
    """Detector 7: `rtrp_staleness`."""
    loaded = bool(health.get("rtrp_loaded"))
    fresh = bool(health.get("rtrp_fresh"))
    snap_ts = health.get("rtrp_snapshot_ts")
    feed_ts = (health.get("live") or {}).get("feed_timestamp")
    if not loaded:
        return [
            DetectedAnomaly(
                detector="rtrp_staleness",
                severity="warn",
                root_cause_bucket="rtrp_unloaded",
                train_cat="ALL",
                has_rtrp=False,
                summary="RTRP snapshot not loaded on engine /api/health",
                details={"rtrp_loaded": False},
            )
        ]
    age_cap = (captured_ts - int(snap_ts)) if snap_ts is not None else None
    age_feed = (int(feed_ts) - int(snap_ts)) if (snap_ts is not None and feed_ts is not None) else None
    if not fresh or (age_cap is not None and age_cap > 900) or (age_feed is not None and age_feed > 900):
        return [
            DetectedAnomaly(
                detector="rtrp_staleness",
                severity="warn",
                root_cause_bucket="rtrp_expired_gt_900s",
                train_cat="ALL",
                has_rtrp=True,
                summary=f"RTRP stale (fresh={fresh}, age_cap={age_cap}s, age_vs_feed={age_feed}s)",
                details={"rtrp_fresh": fresh, "age_cap_s": age_cap, "age_feed_s": age_feed},
            )
        ]
    return []


def detect_temporal_and_rtrp_whiplash(
    prev_leg: dict[str, Any] | None,
    curr_leg: dict[str, Any],
    *,
    now_min: int,
    frame_split: bool | int = 0,
) -> list[DetectedAnomaly]:
    """Detectors 8 & 9: `temporal_whiplash` and `rtrp_eviction_whiplash`."""
    if prev_leg is None or frame_split:
        return []
    if int(curr_leg.get("dep_min") or 0) <= now_min:
        return []
    p_est = prev_leg.get("est_arr_delay_min")
    c_est = curr_leg.get("est_arr_delay_min")
    if p_est is None or c_est is None:
        return []

    out: list[DetectedAnomaly] = []
    delta_est = float(c_est) - float(p_est)
    cat = str(curr_leg.get("train_cat") or "")
    has_rtrp = bool(curr_leg.get("has_rtrp"))
    qid = curr_leg.get("query_id")
    tid = curr_leg.get("trip_id")

    p_rtrp = bool(prev_leg.get("has_rtrp"))
    c_rtrp = bool(curr_leg.get("has_rtrp"))
    if p_rtrp != c_rtrp and abs(delta_est) >= 5.0:
        bucket = "rtrp_drop_snapback" if p_rtrp and not c_rtrp else "rtrp_entry_jump"
        out.append(
            DetectedAnomaly(
                detector="rtrp_eviction_whiplash",
                severity="warn",
                root_cause_bucket=bucket,
                train_cat=cat,
                has_rtrp=c_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: has_rtrp {int(p_rtrp)}->{int(c_rtrp)} shifted est_arr {p_est}m->{c_est}m",
                details={"prev_has_rtrp": p_rtrp, "curr_has_rtrp": c_rtrp, "prev_est": p_est, "curr_est": c_est},
            )
        )

    p_pb = prev_leg.get("raw_pb_clamped_arr_delay_min")
    c_pb = curr_leg.get("raw_pb_clamped_arr_delay_min")
    pb_delta = abs(float(c_pb) - float(p_pb)) if (p_pb is not None and c_pb is not None) else 0.0
    if abs(delta_est) >= 10.0 and pb_delta <= 2.0:
        out.append(
            DetectedAnomaly(
                detector="temporal_whiplash",
                severity="warn",
                root_cause_bucket="unexplained_delay_jump",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: est_arr jumped {p_est}m->{c_est}m while PB delta={pb_delta:.1f}m",
                details={"prev_est": p_est, "curr_est": c_est, "pb_delta": pb_delta},
            )
        )
    return out


def detect_post_passage_drift(
    prev_leg: dict[str, Any] | None,
    curr_leg: dict[str, Any],
    *,
    now_min: int,
) -> list[DetectedAnomaly]:
    """Detector 10: `post_passage_drift` (post-arrival forecast drift or live disagreement)."""
    arr_min = int(curr_leg.get("arr_min") or 0)
    if now_min <= arr_min + 5:
        return []
    cat = str(curr_leg.get("train_cat") or "")
    has_rtrp = bool(curr_leg.get("has_rtrp"))
    qid = curr_leg.get("query_id")
    tid = curr_leg.get("trip_id")
    c_est = curr_leg.get("est_arr_delay_min")
    live_arr = curr_leg.get("raw_pb_clamped_arr_delay_min")
    if live_arr is None:
        live_arr = curr_leg.get("eng_live_arr_delay_min")

    if c_est is not None and live_arr is not None and abs(float(c_est) - float(live_arr)) >= 4.0:
        return [
            DetectedAnomaly(
                detector="post_passage_drift",
                severity="warn",
                root_cause_bucket="post_arr_est_mismatch",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"{tid}: post-arrival est={c_est}m vs live={live_arr}m at now={now_min}>arr={arr_min}",
                details={"est_arr": c_est, "live_arr": live_arr, "arr_min": arr_min, "now_min": now_min},
            )
        ]

    if prev_leg is not None:
        p_est = prev_leg.get("est_arr_delay_min")
        if p_est is not None and c_est is not None and abs(float(c_est) - float(p_est)) >= 3.0:
            return [
                DetectedAnomaly(
                    detector="post_passage_drift",
                    severity="warn",
                    root_cause_bucket="post_arr_drift",
                    train_cat=cat,
                    has_rtrp=has_rtrp,
                    query_id=qid,
                    trip_id=tid,
                    summary=f"{tid}: post-arrival est drifted {p_est}m->{c_est}m",
                    details={"prev_est": p_est, "curr_est": c_est, "arr_min": arr_min, "now_min": now_min},
                )
            ]
    return []


def detect_broken_transfer_blindness(
    itinerary: dict[str, Any],
    leg_rows: Sequence[dict[str, Any]],
    *,
    query_id: str | None = None,
) -> list[DetectedAnomaly]:
    """Detector 11: `broken_transfer_blindness`."""
    tns = itinerary.get("transfer_nodes") or []
    if not tns or len(leg_rows) < 2:
        return []
    out: list[DetectedAnomaly] = []
    is_can = bool(itinerary.get("is_canceled"))
    p_no_miss = float((itinerary.get("metrics") or {}).get("prob_no_missed_transfer") or 0.0)

    for idx, tn in enumerate(tns):
        if idx + 1 >= len(leg_rows):
            break
        in_leg = leg_rows[idx]
        out_leg = leg_rows[idx + 1]
        in_can = bool(in_leg.get("raw_pb_trip_canceled") or in_leg.get("eng_live_canceled"))
        out_can = bool(out_leg.get("raw_pb_trip_canceled") or out_leg.get("eng_live_canceled"))
        catch_p = float(tn.get("catch_prob") if tn.get("catch_prob") is not None else 1.0)
        if (in_can or out_can) and not is_can and catch_p > 0.25:
            out.append(
                DetectedAnomaly(
                    detector="broken_transfer_blindness",
                    severity="error",
                    root_cause_bucket="canceled_leg_transfer_unflagged",
                    train_cat=str(in_leg.get("train_cat") or ""),
                    has_rtrp=bool(in_leg.get("has_rtrp") or out_leg.get("has_rtrp")),
                    query_id=query_id,
                    trip_id=str(in_leg.get("trip_id") or ""),
                    summary=f"Transfer {idx} involves canceled leg yet catch_prob={catch_p:.2f} & is_canceled=False",
                    details={"transfer_idx": idx, "catch_prob": catch_p},
                )
            )
            continue

        d_in = in_leg.get("raw_pb_clamped_arr_delay_min")
        if d_in is None:
            d_in = in_leg.get("eng_live_arr_delay_min")
        d_out = out_leg.get("raw_pb_clamped_dep_delay_min")
        if d_out is None:
            d_out = out_leg.get("eng_live_dep_delay_min")
        if d_in is not None:
            walk_m = float(tn.get("walk_min_bound") or tn.get("min_transfer_min") or 5.0)
            eff_in = float(in_leg["arr_min"]) + float(d_in) + walk_m
            eff_out = float(out_leg["dep_min"]) + float(d_out or 0.0)
            exp_out_d = float(
                out_leg.get("est_dep_delay_min")
                if out_leg.get("est_dep_delay_min") is not None
                else (d_out or 0.0)
            )
            dep_sigma = float(out_leg.get("live_dep_sigma_min") or 0.0)
            eff_out_upper = float(out_leg["dep_min"]) + max(float(d_out or 0.0), exp_out_d) + 2.0 * dep_sigma
            if eff_in - eff_out_upper > 1.0 and catch_p > 0.25 and p_no_miss > 0.25:
                out.append(
                    DetectedAnomaly(
                        detector="broken_transfer_blindness",
                        severity="error",
                        root_cause_bucket="missed_transfer_high_catch_prob",
                        train_cat=str(in_leg.get("train_cat") or ""),
                        has_rtrp=bool(in_leg.get("has_rtrp") or out_leg.get("has_rtrp")),
                        query_id=query_id,
                        trip_id=str(in_leg.get("trip_id") or ""),
                        summary=(
                            f"Transfer {idx} deterministically missed (ready={eff_in:.1f} > dep={eff_out:.1f}) "
                            f"but catch_prob={catch_p:.2f}"
                        ),
                        details={"transfer_idx": idx, "ready_min": eff_in, "dep_min": eff_out, "catch_prob": catch_p},
                    )
                )
    return out


def detect_metric_coherence(
    itinerary: dict[str, Any],
    *,
    delay_bin_upper: Sequence[int] = (),
    query_id: str | None = None,
) -> list[DetectedAnomaly]:
    """Detector 12: `metric_coherence` (separate canceled contract, `p90 <= cvar90`, PMF consistency)."""
    m = itinerary.get("metrics") or {}
    legs = itinerary.get("legs") or []
    cat0 = str(legs[0].get("train_cat") or "") if legs else "ALL"
    has_rtrp = any(bool(leg.get("is_ml_forecast")) for leg in legs)
    tid0 = str(legs[0].get("trip_id") or "") if legs else None

    if itinerary.get("is_canceled"):
        sched_dur = float(itinerary.get("scheduled_duration_min") or 0.0)
        bad = (
            abs(float(m.get("p90_duration_min") or 0.0) - sched_dur) > 0.5
            or abs(float(m.get("cvar90_duration_min") or 0.0) - sched_dur) > 0.5
            or float(m.get("prob_no_missed_transfer") or 0.0) > 1e-3
            or float(m.get("prob_zugbindung_lifted_20m") or 0.0) < 0.999
        )
        if bad:
            return [
                DetectedAnomaly(
                    detector="metric_coherence",
                    severity="error",
                    root_cause_bucket="canceled_contract_violation",
                    train_cat=cat0,
                    has_rtrp=has_rtrp,
                    query_id=query_id,
                    trip_id=tid0,
                    summary=f"Canceled itinerary {itinerary.get('id')} violated canceled metrics contract",
                    details={"scheduled_duration_min": sched_dur, "metrics": m},
                )
            ]
        return []

    # Non-canceled contract
    p10 = float(m.get("p10_duration_min") or 0.0)
    p50 = float(m.get("p50_duration_min") or 0.0)
    p80 = float(m.get("p80_duration_min") or 0.0)
    p90 = float(m.get("p90_duration_min") or 0.0)
    p95 = float(m.get("p95_duration_min") or 0.0)
    cvar90 = float(m.get("cvar90_duration_min") or 0.0)
    if p90 > cvar90 + 0.25 or p10 > p50 + 0.25 or p50 > p80 + 0.25 or p80 > p90 + 0.25 or p90 > p95 + 0.25:
        return [
            DetectedAnomaly(
                detector="metric_coherence",
                severity="error",
                root_cause_bucket="quantile_inversion",
                train_cat=cat0,
                has_rtrp=has_rtrp,
                query_id=query_id,
                trip_id=tid0,
                summary=f"Quantile inversion on {itinerary.get('id')}: p90={p90}, cvar90={cvar90}",
                details={"p10": p10, "p50": p50, "p80": p80, "p90": p90, "p95": p95, "cvar90": cvar90},
            )
        ]

    for pk in ("prob_on_time_10m", "prob_on_time_15m", "prob_no_missed_transfer", "prob_within_fastest_20m"):
        v = m.get(pk)
        if v is not None and (float(v) < -1e-6 or float(v) > 1.0 + 1e-6):
            return [
                DetectedAnomaly(
                    detector="metric_coherence",
                    severity="error",
                    root_cause_bucket="prob_out_of_bounds",
                    train_cat=cat0,
                    has_rtrp=has_rtrp,
                    query_id=query_id,
                    trip_id=tid0,
                    summary=f"{pk}={v} out of [0,1] on {itinerary.get('id')}",
                    details={"metric": pk, "value": v},
                )
            ]

    centers = _delay_bin_centers_from_upper(delay_bin_upper)
    for leg in legs:
        pmf = leg.get("arr_delay_pmf")
        if not isinstance(pmf, list) or not pmf:
            continue
        pmf_sum = sum(float(x) for x in pmf)
        if abs(pmf_sum - 1.0) > 0.02:
            return [
                DetectedAnomaly(
                    detector="metric_coherence",
                    severity="error",
                    root_cause_bucket="pmf_unnormalized",
                    train_cat=str(leg.get("train_cat") or cat0),
                    has_rtrp=bool(leg.get("is_ml_forecast")),
                    query_id=query_id,
                    trip_id=str(leg.get("trip_id") or tid0),
                    summary=f"PMF sum={pmf_sum:.4f} on {leg.get('trip_id')}",
                    details={"pmf_sum": pmf_sum},
                )
            ]
        if len(pmf) == len(centers):
            pmf_mean = sum(float(p) * c for p, c in zip(pmf, centers))
            exp_arr = float(leg.get("expected_arr_delay_min") or 0.0)
            tol = max(3.5, 0.2 * exp_arr)
            if abs(pmf_mean - exp_arr) > tol:
                return [
                    DetectedAnomaly(
                        detector="metric_coherence",
                        severity="warn",
                        root_cause_bucket="pmf_scalar_mismatch",
                        train_cat=str(leg.get("train_cat") or cat0),
                        has_rtrp=bool(leg.get("is_ml_forecast")),
                        query_id=query_id,
                        trip_id=str(leg.get("trip_id") or tid0),
                        summary=f"PMF mean {pmf_mean:.1f}m vs expected_arr_delay_min {exp_arr:.1f}m",
                        details={"pmf_mean": pmf_mean, "expected_arr_delay_min": exp_arr},
                    )
                ]
    return []


def detect_itinerary_flicker(
    *,
    query_id: str,
    prev_itins: Sequence[dict[str, Any]],
    curr_itins: Sequence[dict[str, Any]],
    history_best_ids: Sequence[str],
    now_min: int,
    frame_split: bool | int = 0,
) -> list[DetectedAnomaly]:
    """Detector 13: `itinerary_flicker` (`dep_min > now_min + 15` disappearance or A->B->A)."""
    if frame_split or not prev_itins:
        return []
    curr_ids = {str(it.get("id") or "") for it in curr_itins}
    out: list[DetectedAnomaly] = []

    for pit in prev_itins:
        if not pit.get("is_best_tradeoff") and not pit.get("is_best_reliable"):
            continue
        dep_m = int(pit.get("dep_min") or 0)
        pid = str(pit.get("id") or "")
        if dep_m > now_min + 15 and pid and pid not in curr_ids and not pit.get("is_canceled"):
            out.append(
                DetectedAnomaly(
                    detector="itinerary_flicker",
                    severity="warn",
                    root_cause_bucket="future_best_disappeared",
                    train_cat="ALL",
                    has_rtrp=False,
                    query_id=query_id,
                    trip_id=pid,
                    summary=f"Future best itinerary {pid} (dep={dep_m} > {now_min}+15) disappeared",
                    details={"itinerary_id": pid, "dep_min": dep_m, "now_min": now_min},
                )
            )
            break

    if len(history_best_ids) >= 3:
        a, b, c = history_best_ids[-3], history_best_ids[-2], history_best_ids[-1]
        if a and b and a == c and a != b:
            out.append(
                DetectedAnomaly(
                    detector="itinerary_flicker",
                    severity="warn",
                    root_cause_bucket="aba_oscillation",
                    train_cat="ALL",
                    has_rtrp=False,
                    query_id=query_id,
                    trip_id=a,
                    summary=f"best_tradeoff oscillated A->B->A: {a} -> {b} -> {c}",
                    details={"sequence": [a, b, c]},
                )
            )
    return out


def detect_http_empty_latency(
    *,
    endpoint: str,
    query_id: str | None,
    http_status: int,
    latency_ms: float,
    n_itineraries: int | None = None,
    trip_id: str | None = None,
) -> list[DetectedAnomaly]:
    """Detector 14: `http_empty_latency`."""
    if http_status != 200:
        return [
            DetectedAnomaly(
                detector="http_empty_latency",
                severity="error",
                root_cause_bucket="http_error",
                train_cat="ALL",
                has_rtrp=False,
                query_id=query_id,
                trip_id=trip_id,
                summary=f"{endpoint} returned HTTP {http_status}",
                details={"endpoint": endpoint, "http_status": http_status, "latency_ms": latency_ms},
            )
        ]
    if n_itineraries is not None and n_itineraries == 0:
        return [
            DetectedAnomaly(
                detector="http_empty_latency",
                severity="warn",
                root_cause_bucket="empty_itineraries",
                train_cat="ALL",
                has_rtrp=False,
                query_id=query_id,
                summary=f"{endpoint} returned 0 itineraries",
                details={"endpoint": endpoint, "latency_ms": latency_ms},
            )
        ]
    if latency_ms > 2000.0:
        return [
            DetectedAnomaly(
                detector="http_empty_latency",
                severity="warn",
                root_cause_bucket="high_latency_gt_2000ms",
                train_cat="ALL",
                has_rtrp=False,
                query_id=query_id,
                trip_id=trip_id,
                summary=f"{endpoint} latency {latency_ms:.0f}ms > 2000ms",
                details={"endpoint": endpoint, "latency_ms": latency_ms},
            )
        ]
    return []


def detect_midnight_rollover_drop(
    leg_row: dict[str, Any],
    *,
    trip_api_status: int | None = None,
) -> list[DetectedAnomaly]:
    """Detector 15: `midnight_rollover_drop`."""
    if not leg_row.get("crosses_midnight"):
        return []
    cat = str(leg_row.get("train_cat") or "")
    has_rtrp = bool(leg_row.get("has_rtrp"))
    qid = leg_row.get("query_id")
    tid = leg_row.get("trip_id")

    if trip_api_status is not None and trip_api_status == 404:
        return [
            DetectedAnomaly(
                detector="midnight_rollover_drop",
                severity="error",
                root_cause_bucket="overnight_trip_api_404",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"Overnight leg {tid} returned 404 on /api/trip",
                details={"dep_min": leg_row.get("dep_min"), "arr_min": leg_row.get("arr_min")},
            )
        ]

    pb_arr = leg_row.get("raw_pb_clamped_arr_delay_min")
    eng_arr = leg_row.get("eng_live_arr_delay_min")
    if pb_arr is not None and eng_arr is None:
        return [
            DetectedAnomaly(
                detector="midnight_rollover_drop",
                severity="warn",
                root_cause_bucket="overnight_pb_drop",
                train_cat=cat,
                has_rtrp=has_rtrp,
                query_id=qid,
                trip_id=tid,
                summary=f"Overnight leg {tid} has PB delay {pb_arr}m but engine live is None",
                details={"pb_arr": pb_arr, "dep_min": leg_row.get("dep_min"), "arr_min": leg_row.get("arr_min")},
            )
        ]
    return []


# ---------------------------------------------------------------------------
# 4-tier right-censoring-safe settler (legs + itineraries + Plan B)
# ---------------------------------------------------------------------------


def classify_horizon_bucket(horizon_min: float | None) -> str:
    if horizon_min is None:
        return "unknown"
    h = float(horizon_min)
    if h < 0:
        return "post_dep"
    if h < 20:
        return "0_20m"
    if h < 60:
        return "20_60m"
    if h < 120:
        return "60_120m"
    return "120m_plus"


def _pick_leg_truth_from_observations(
    obs_rows: Sequence[sqlite3.Row | dict[str, Any]],
    *,
    sched_arr_epoch: int,
    now_ts: int,
    t1_lag_sec: int = DEFAULT_T1_POST_ARR_LAG_SEC,
    t2_window_min: float = DEFAULT_T2_NEAR_ARR_WINDOW_MIN,
    settle_grace_sec: int = DEFAULT_SETTLE_GRACE_SEC,
) -> dict[str, Any] | None:
    """Resolve 4-tier ground truth for a leg snapshot across its lifecycle observations.

    Returns None if the leg is not yet past the settlement window (still in flight).
    Never imputes `T4_RIGHT_CENSORED_MISSING` as `0m`.
    """
    # Check T3 cancellation/skip first across any observation
    for r in obs_rows:
        if (
            r["raw_pb_trip_canceled"]
            or r["raw_pb_all_stops_skipped"]
            or r["raw_pb_board_stop_skipped"]
            or r["raw_pb_alight_stop_skipped"]
            or r["ob_dep_canceled"]
            or r["ob_arr_canceled"]
            or r["eng_live_canceled"]
            or r["trip_api_canceled"]
        ):
            src = (
                "ob_canceled"
                if (r["ob_dep_canceled"] or r["ob_arr_canceled"])
                else "pb_canceled_or_skipped"
                if (
                    r["raw_pb_trip_canceled"]
                    or r["raw_pb_all_stops_skipped"]
                    or r["raw_pb_board_stop_skipped"]
                    or r["raw_pb_alight_stop_skipped"]
                )
                else "engine_canceled"
            )
            return {
                "tier": "T3_CANCELED_OR_SKIPPED",
                "realized_dep_delay_min": None,
                "realized_arr_delay_min": None,
                "realized_canceled": 1,
                "t2_staleness_min": None,
                "truth_source": src,
            }

    # Wait until at least sched_arr_epoch + t1_lag_sec before attempting non-cancel settlement
    if now_ts < sched_arr_epoch + t1_lag_sec:
        return None

    # Candidate truth extractors ordered by authority (OpenBoards unique/disambig > PB > trip_api/eng)
    def _extract_arr(r: Any) -> tuple[float | None, float | None, str]:
        ob_ok = r["ob_arr_match_status"] in ("unique", "disambiguated")
        if ob_ok and r["ob_arr_delay_min"] is not None:
            dep_d = r["ob_dep_delay_min"] if r["ob_dep_match_status"] in ("unique", "disambiguated") else r["raw_pb_clamped_dep_delay_min"]
            return float(r["ob_arr_delay_min"]), (float(dep_d) if dep_d is not None else None), "openboards"
        if r["raw_pb_clamped_arr_delay_min"] is not None:
            dep_d = r["raw_pb_clamped_dep_delay_min"]
            return float(r["raw_pb_clamped_arr_delay_min"]), (float(dep_d) if dep_d is not None else None), "gtfs_rt_pb"
        if r["trip_api_arr_delay_min"] is not None:
            dep_d = r["trip_api_dep_delay_min"]
            return float(r["trip_api_arr_delay_min"]), (float(dep_d) if dep_d is not None else None), "trip_api"
        if r["eng_live_arr_delay_min"] is not None:
            dep_d = r["eng_live_dep_delay_min"]
            return float(r["eng_live_arr_delay_min"]), (float(dep_d) if dep_d is not None else None), "engine_live"
        return None, None, ""

    # Look for T1 post-arrival observation (obs_ts >= expected realized arrival - 60s, and now_ts >= realized_arr + t1_lag_sec)
    t1_candidates: list[tuple[int, float, float | None, str]] = []
    t2_candidates: list[tuple[float, float, float | None, str]] = []

    for r in obs_rows:
        arr_d, dep_d, src = _extract_arr(r)
        if arr_d is None:
            continue
        obs_ts = int(r["observed_ts"])
        real_arr_epoch = sched_arr_epoch + int(round(max(0.0, arr_d) * 60.0))
        if obs_ts >= real_arr_epoch - 60 and now_ts >= real_arr_epoch + t1_lag_sec:
            t1_candidates.append((obs_ts, arr_d, dep_d, src))
        else:
            staleness_min = (real_arr_epoch - obs_ts) / 60.0
            if 0.0 <= staleness_min <= t2_window_min:
                t2_candidates.append((staleness_min, arr_d, dep_d, src))

    if t1_candidates:
        # Prefer OpenBoards/PB, earliest post-arrival confirmation
        t1_candidates.sort(key=lambda x: (0 if x[3] == "openboards" else 1 if x[3] == "gtfs_rt_pb" else 2, x[0]))
        _, arr_d, dep_d, src = t1_candidates[0]
        return {
            "tier": "T1_SETTLED_POST_ARR",
            "realized_dep_delay_min": dep_d,
            "realized_arr_delay_min": max(0.0, arr_d),
            "realized_canceled": 0,
            "t2_staleness_min": 0.0,
            "truth_source": src,
        }

    # Not yet past grace window -> keep waiting for a T1 observation
    if now_ts < sched_arr_epoch + settle_grace_sec:
        return None

    if t2_candidates:
        t2_candidates.sort(key=lambda x: (x[0], 0 if x[3] == "openboards" else 1 if x[3] == "gtfs_rt_pb" else 2))
        staleness_min, arr_d, dep_d, src = t2_candidates[0]
        return {
            "tier": "T2_LAST_SEEN_NEAR_ARR",
            "realized_dep_delay_min": dep_d,
            "realized_arr_delay_min": max(0.0, arr_d),
            "realized_canceled": 0,
            "t2_staleness_min": round(staleness_min, 2),
            "truth_source": src,
        }

    return {
        "tier": "T4_RIGHT_CENSORED_MISSING",
        "realized_dep_delay_min": None,
        "realized_arr_delay_min": None,
        "realized_canceled": 0,
        "t2_staleness_min": None,
        "truth_source": "missing_right_censored",
    }


def settle_pending_outcomes(
    conn: sqlite3.Connection,
    *,
    now_ts: int,
    t1_lag_sec: int = DEFAULT_T1_POST_ARR_LAG_SEC,
    t2_window_min: float = DEFAULT_T2_NEAR_ARR_WINDOW_MIN,
    settle_grace_sec: int = DEFAULT_SETTLE_GRACE_SEC,
    recheck_window_sec: int = DEFAULT_SETTLE_RECHECK_WINDOW_SEC,
) -> dict[str, int]:
    """Settle eligible leg and itinerary snapshots into the 4-tier tables."""
    recheck_cutoff_ts = int(now_ts) - int(recheck_window_sec)
    # Re-scan unsettled rows plus only recently settled T2/T4 rows still inside recheck_window_sec
    pending_legs = conn.execute(
        """
        SELECT l.*, q.sampling_stratum, q.ht_weight,
               s.tier AS prev_tier,
               s.truth_source AS prev_truth_source,
               s.realized_arr_delay_min AS prev_arr_delay_min,
               s.realized_dep_delay_min AS prev_dep_delay_min,
               s.realized_canceled AS prev_canceled,
               s.t2_staleness_min AS prev_t2_staleness_min
        FROM leg_snapshots l
        JOIN tracked_queries q ON q.query_id = l.query_id
        LEFT JOIN settled_leg_outcomes s ON s.leg_snap_id = l.leg_snap_id
        WHERE s.leg_snap_id IS NULL
           OR (s.tier IN ('T2_LAST_SEEN_NEAR_ARR', 'T4_RIGHT_CENSORED_MISSING') AND s.settled_ts >= ?)
        ORDER BY l.observed_ts ASC, l.leg_snap_id ASC
        """,
        (recheck_cutoff_ts,),
    ).fetchall()

    obs_cache: dict[tuple[str, str, int | None], list[sqlite3.Row]] = {}
    settled_legs = 0
    for leg in pending_legs:
        key = (str(leg["service_date"]), str(leg["raw_trip_id"]), leg["alight_gtfs_seq"])
        if key not in obs_cache:
            if leg["alight_gtfs_seq"] is not None:
                obs_cache[key] = conn.execute(
                    """
                    SELECT * FROM leg_snapshots
                    WHERE service_date = ? AND raw_trip_id = ? AND alight_gtfs_seq = ?
                    ORDER BY observed_ts ASC
                    """,
                    key,
                ).fetchall()
            else:
                obs_cache[key] = conn.execute(
                    """
                    SELECT * FROM leg_snapshots
                    WHERE service_date = ? AND raw_trip_id = ? AND to_id = ?
                    ORDER BY observed_ts ASC
                    """,
                    (str(leg["service_date"]), str(leg["raw_trip_id"]), str(leg["to_id"])),
                ).fetchall()

        sched_arr_epoch = gt.berlin_service_min_to_epoch(str(leg["service_date"]), int(leg["arr_min"]))
        res = _pick_leg_truth_from_observations(
            obs_cache[key],
            sched_arr_epoch=sched_arr_epoch,
            now_ts=now_ts,
            t1_lag_sec=t1_lag_sec,
            t2_window_min=t2_window_min,
            settle_grace_sec=settle_grace_sec,
        )
        if res is None:
            continue

        # Freeze settled_ts on unchanged T2/T4 re-scans so rows age out cleanly after recheck_window_sec
        if leg["prev_tier"] is not None and (
            str(leg["prev_tier"]) == str(res["tier"])
            and str(leg["prev_truth_source"]) == str(res["truth_source"])
            and leg["prev_arr_delay_min"] == res["realized_arr_delay_min"]
            and leg["prev_dep_delay_min"] == res["realized_dep_delay_min"]
            and int(leg["prev_canceled"] or 0) == int(res["realized_canceled"])
            and leg["prev_t2_staleness_min"] == res["t2_staleness_min"]
        ):
            continue

        schema.upsert_settled_leg_outcome(
            conn,
            {
                "leg_snap_id": int(leg["leg_snap_id"]),
                "frame_id": leg["frame_id"],
                "query_id": leg["query_id"],
                "sampling_stratum": leg["sampling_stratum"],
                "ht_weight": float(leg["ht_weight"]),
                "service_date": leg["service_date"],
                "trip_id": leg["trip_id"],
                "raw_trip_id": leg["raw_trip_id"],
                "board_gtfs_seq": leg["board_gtfs_seq"],
                "alight_gtfs_seq": leg["alight_gtfs_seq"],
                "horizon_bucket": leg["horizon_bucket"] or classify_horizon_bucket(leg["horizon_min"]),
                "train_cat": leg["train_cat"],
                "has_rtrp": leg["has_rtrp"],
                "est_arr_delay_min": leg["est_arr_delay_min"],
                "est_p_delay_gt5": leg["est_p_delay_gt5"],
                "est_p_delay_gt15": leg["est_p_delay_gt15"],
                "est_p_cancel": leg["est_p_cancel"],
                "est_arr_pmf_json": leg["est_arr_pmf_json"],
                "tier": res["tier"],
                "realized_dep_delay_min": res["realized_dep_delay_min"],
                "realized_arr_delay_min": res["realized_arr_delay_min"],
                "realized_canceled": res["realized_canceled"],
                "t2_staleness_min": res["t2_staleness_min"],
                "truth_source": res["truth_source"],
                "settled_ts": now_ts,
            },
            commit=False,
        )
        settled_legs += 1

    # Settle tracked itineraries (Plan A + realized Plan B feasibility & arrival)
    itins = conn.execute(
        """
        SELECT ti.*, q.sampling_stratum, q.ht_weight,
               sio.tier AS prev_tier,
               sio.truth_source AS prev_truth_source,
               sio.realized_arr_min AS prev_arr_min,
               sio.realized_delay_min AS prev_delay_min,
               sio.realized_canceled AS prev_canceled,
               sio.missed_transfer_idx AS prev_missed_idx,
               sio.plan_b_feasible AS prev_plan_b_feasible,
               sio.t2_staleness_min AS prev_t2_staleness_min
        FROM tracked_itineraries ti
        JOIN tracked_queries q ON q.query_id = ti.query_id
        LEFT JOIN settled_itinerary_outcomes sio ON sio.itinerary_key = ti.itinerary_key
        WHERE sio.itinerary_key IS NULL
           OR (sio.tier IN ('T2_LAST_SEEN_NEAR_ARR', 'T4_RIGHT_CENSORED_MISSING') AND sio.settled_ts >= ?)
        """,
        (recheck_cutoff_ts,),
    ).fetchall()

    settled_itins = 0
    for ti in itins:
        sched_arr_epoch = gt.berlin_service_min_to_epoch(str(ti["service_date"]), int(ti["scheduled_arr_min"]))
        if now_ts < sched_arr_epoch + t1_lag_sec:
            continue

        snap = conn.execute(
            """
            SELECT * FROM itinerary_snapshots
            WHERE itinerary_key = ?
            ORDER BY observed_ts ASC, itin_snap_id ASC
            LIMIT 1
            """,
            (ti["itinerary_key"],),
        ).fetchone()
        if snap is None:
            continue

        leg_outcomes = conn.execute(
            """
            SELECT l.leg_idx, l.trip_id, l.dep_min, l.arr_min, l.service_date, l.raw_trip_id,
                   s.tier, s.realized_dep_delay_min, s.realized_arr_delay_min,
                   s.realized_canceled, s.t2_staleness_min, s.truth_source
            FROM leg_snapshots l
            JOIN settled_leg_outcomes s ON s.leg_snap_id = l.leg_snap_id
            WHERE l.itin_snap_id = ?
            ORDER BY l.leg_idx ASC
            """,
            (int(snap["itin_snap_id"]),),
        ).fetchall()
        expected_legs = int(
            conn.execute(
                "SELECT COUNT(*) FROM leg_snapshots WHERE itin_snap_id = ?",
                (int(snap["itin_snap_id"]),),
            ).fetchone()[0]
        )
        if not leg_outcomes or len(leg_outcomes) < expected_legs:
            continue

        tiers = [str(x["tier"]) for x in leg_outcomes]
        any_cancel = any(t == "T3_CANCELED_OR_SKIPPED" or int(x["realized_canceled"]) == 1 for t, x in zip(tiers, leg_outcomes))
        any_t4 = any(t == "T4_RIGHT_CENSORED_MISSING" for t in tiers)

        # Check missed transfer & Plan B
        missed_idx: int | None = None
        plan_b_feasible: bool | None = None
        plan_b_arr_min: float | None = None
        plan_b_delay_min: float | None = None
        plan_b_trip_id: str | None = None
        raw_itin: dict[str, Any] = {}
        if snap["raw_itinerary_json"]:
            try:
                raw_itin = json.loads(snap["raw_itinerary_json"])
            except Exception:
                raw_itin = {}
        tns = raw_itin.get("transfer_nodes") or []

        if not any_cancel and not any_t4:
            for idx in range(len(leg_outcomes) - 1):
                in_l = leg_outcomes[idx]
                out_l = leg_outcomes[idx + 1]
                in_d = in_l["realized_arr_delay_min"]
                out_d = out_l["realized_dep_delay_min"]
                if in_d is None:
                    continue
                walk_m = float((tns[idx] if idx < len(tns) else {}).get("min_transfer_min") or 5.0)
                t_ready = float(in_l["arr_min"]) + float(in_d) + walk_m
                t_out = float(out_l["dep_min"]) + float(out_d or 0.0)
                if t_ready > t_out + 0.5:
                    missed_idx = idx
                    # Evaluate stored Plan B fallbacks for transfer idx
                    fbs = (tns[idx] if idx < len(tns) else {}).get("fallbacks") or []
                    for fb in fbs:
                        fb_dep = float(fb.get("next_dep_min") or 0.0)
                        fb_live_dep = fb.get("next_live_dep_delay_min")
                        fb_eff_dep = fb_dep + float(fb_live_dep or 0.0)
                        if fb_eff_dep >= t_ready:
                            plan_b_feasible = True
                            plan_b_trip_id = str(fb.get("next_trip_id") or "")
                            fb_legs = fb.get("fallback_legs") or []
                            if fb_legs:
                                last_fb = fb_legs[-1]
                                fb_arr_d = float(last_fb.get("live_arr_delay_min") or 0.0)
                                plan_b_arr_min = float(last_fb.get("arr_min") or fb.get("scheduled_final_arr_min") or 0.0) + fb_arr_d
                            else:
                                plan_b_arr_min = float(fb.get("scheduled_final_arr_min") or 0.0)
                            plan_b_delay_min = plan_b_arr_min - float(ti["scheduled_arr_min"])
                            break
                    if plan_b_feasible is None:
                        plan_b_feasible = False
                    break

        if any_cancel:
            # Also check origin_cancel_fallbacks if leg 0 canceled
            if int(leg_outcomes[0]["realized_canceled"]) == 1:
                oc_fbs = raw_itin.get("origin_cancel_fallbacks") or []
                if oc_fbs:
                    fb = oc_fbs[0]
                    plan_b_feasible = True
                    plan_b_trip_id = str(fb.get("next_trip_id") or "")
                    plan_b_arr_min = float(fb.get("scheduled_final_arr_min") or 0.0)
                    plan_b_delay_min = plan_b_arr_min - float(ti["scheduled_arr_min"])
            itin_tier = "T3_CANCELED_OR_SKIPPED"
            real_arr = None
            real_delay = None
            t2_stale = None
            src = "leg_canceled"
        elif any_t4:
            itin_tier = "T4_RIGHT_CENSORED_MISSING"
            real_arr = None
            real_delay = None
            t2_stale = None
            src = "missing_right_censored"
        else:
            last_l = leg_outcomes[-1]
            real_delay = float(last_l["realized_arr_delay_min"])
            real_arr = float(ti["scheduled_arr_min"]) + real_delay
            if "T2_LAST_SEEN_NEAR_ARR" in tiers:
                itin_tier = "T2_LAST_SEEN_NEAR_ARR"
                stales = [float(x["t2_staleness_min"]) for x in leg_outcomes if x["t2_staleness_min"] is not None]
                t2_stale = max(stales) if stales else None
            else:
                itin_tier = "T1_SETTLED_POST_ARR"
                t2_stale = 0.0
            src = str(last_l["truth_source"])

        plan_b_feasible_db = int(plan_b_feasible) if plan_b_feasible is not None else None
        if ti["prev_tier"] is not None and (
            str(ti["prev_tier"]) == str(itin_tier)
            and str(ti["prev_truth_source"]) == str(src)
            and ti["prev_arr_min"] == real_arr
            and ti["prev_delay_min"] == real_delay
            and int(ti["prev_canceled"] or 0) == (1 if any_cancel else 0)
            and ti["prev_missed_idx"] == missed_idx
            and ti["prev_plan_b_feasible"] == plan_b_feasible_db
            and ti["prev_t2_staleness_min"] == t2_stale
        ):
            continue

        schema.upsert_settled_itinerary_outcome(
            conn,
            {
                "itinerary_key": ti["itinerary_key"],
                "query_id": ti["query_id"],
                "service_date": ti["service_date"],
                "sampling_stratum": ti["sampling_stratum"],
                "ht_weight": float(ti["ht_weight"]),
                "tier": itin_tier,
                "scheduled_arr_min": int(ti["scheduled_arr_min"]),
                "realized_arr_min": real_arr,
                "realized_delay_min": real_delay,
                "realized_canceled": 1 if any_cancel else 0,
                "missed_transfer_idx": missed_idx,
                "plan_b_feasible": plan_b_feasible,
                "plan_b_arr_min": plan_b_arr_min,
                "plan_b_delay_min": plan_b_delay_min,
                "plan_b_trip_id": plan_b_trip_id,
                "truth_source": src,
                "t2_staleness_min": t2_stale,
                "settled_ts": now_ts,
            },
            commit=False,
        )
        settled_itins += 1

    conn.commit()
    return {"settled_legs": settled_legs, "settled_itins": settled_itins}


# ---------------------------------------------------------------------------
# Collector orchestration
# ---------------------------------------------------------------------------


def _select_tracked_itineraries(route_json: dict[str, Any], limit: int = 8) -> list[dict[str, Any]]:
    itins = route_json.get("itineraries") or []
    if len(itins) <= limit:
        return list(itins)
    best_ids = {
        route_json.get("best_tradeoff_id"),
        route_json.get("best_reliable_id"),
        route_json.get("best_mean_id"),
        route_json.get("best_cvar90_id"),
        route_json.get("best_p90_id"),
    }
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in itins:
        iid = str(it.get("id") or "")
        if iid in best_ids and iid not in seen:
            picked.append(it)
            seen.add(iid)
    for it in itins:
        if len(picked) >= limit:
            break
        iid = str(it.get("id") or "")
        if iid not in seen and (it.get("is_canceled") or len(it.get("legs") or []) >= 2):
            picked.append(it)
            seen.add(iid)
    for it in itins:
        if len(picked) >= limit:
            break
        iid = str(it.get("id") or "")
        if iid not in seen:
            picked.append(it)
            seen.add(iid)
    return picked


def _match_trip_api_stop(
    trip_json: dict[str, Any] | None,
    *,
    station_id: str,
    sched_min: int,
    is_arrival: bool,
) -> dict[str, Any] | None:
    if not isinstance(trip_json, dict):
        return None
    base_id, _ = gt.strip_zone_suffix(station_id)
    stops = trip_json.get("stops") or []
    best: tuple[int, int, dict[str, Any]] | None = None
    for st in stops:
        sid = str(st.get("station_id") or "")
        st_base, _ = gt.strip_zone_suffix(sid)
        if sid == station_id:
            zone_rank = 0
        elif st_base == base_id:
            zone_rank = 1
        else:
            continue
        st_m = int(st.get("arr_min") if is_arrival else st.get("dep_min"))
        diff = abs(st_m - int(sched_min))
        if diff <= 2:
            cand = (zone_rank, diff, st)
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
    if best is not None:
        return best[2]
    for st in stops:
        if str(st.get("station_id") or "") == station_id:
            return st
    for st in stops:
        if gt.strip_zone_suffix(str(st.get("station_id") or ""))[0] == base_id:
            return st
    return None


def _read_pb_validated(
    pb_path: Path,
    *,
    expected_feed_ts: int | None,
    retries: int = 3,
    backoff_sec: float = 0.5,
) -> tuple[bytes | None, gt.PbFeed | None, bool]:
    """Read `realtime-free.pb` with up to `retries` attempts when timestamp lags/mismatches."""
    last_bytes: bytes | None = None
    last_feed: gt.PbFeed | None = None
    for attempt in range(max(1, retries)):
        try:
            raw = pb_path.read_bytes()
            feed = gt.decode_raw_gtfs_rt_pb(raw)
            last_bytes = raw
            last_feed = feed
            if expected_feed_ts is None or expected_feed_ts <= 0 or feed.timestamp == expected_feed_ts:
                return raw, feed, True
        except Exception as exc:
            log.warning("PB read attempt %d failed: %s", attempt + 1, type(exc).__name__)
        if attempt + 1 < retries:
            time.sleep(backoff_sec)
    return last_bytes, last_feed, False


class LiveAuditCollector:
    """Stateful collector coordinating polling, vaulting, detectors, and 4-tier settling."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        db_path: Path,
        vault_dir: Path,
        raw_dir: Path,
        live_dir: Path,
        active_queries: int = 10,
        poll_interval_sec: float = 15.0,
        disable_openboards: bool = False,
        rolling_cap_bytes: int = DEFAULT_ROLLING_CAP_BYTES,
        pinned_cap_bytes: int = DEFAULT_PINNED_CAP_BYTES,
        binary_path: Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.db_path = Path(db_path)
        self.vault_dir = Path(vault_dir)
        self.raw_dir = Path(raw_dir)
        self.live_dir = Path(live_dir)
        self.active_queries = int(active_queries)
        self.poll_interval_sec = max(0.5, float(poll_interval_sec))
        self.disable_openboards = bool(disable_openboards)
        self.rolling_cap_bytes = int(rolling_cap_bytes)
        self.pinned_cap_bytes = int(pinned_cap_bytes)
        self.binary_path = binary_path or next((p for p in ENGINE_BIN_CANDIDATES if p.exists()), None)

        self.http = LocalHttpClient(self.base_url, timeout_sec=15.0)
        self.conn = schema.open_audit_db(self.db_path, init=True)
        self.gtfs_cache = gt.StaticGtfsCache(raw_dir=self.raw_dir)
        self.eva_index = gt.StationEvaIndex(
            stations_csv_path=self.raw_dir / "stations.csv",
            gtfs_cache=self.gtfs_cache,
        )
        self.ob_client: gt.OpenBoardsAuditClient | None = None
        if not self.disable_openboards:
            client = gt.OpenBoardsAuditClient(station_index=self.eva_index)
            if client.is_configured():
                self.ob_client = client
            else:
                log.info("OpenBoards credentials not configured; running without OpenBoards")

        self.run_id: str | None = None
        self.last_feed_timestamp: int | None = None
        self.prev_legs_by_key: dict[tuple[str, str, int | None], dict[str, Any]] = {}
        self.prev_itins_by_query: dict[str, list[dict[str, Any]]] = {}
        self.best_tradeoff_hist: dict[str, list[str]] = {}
        self._stop_requested = False
        self._finalized = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def close(self, *, status: str = "stopped") -> None:
        if self.run_id is not None and not self._finalized:
            try:
                schema.finish_collector_run(self.conn, self.run_id, status=status)
                self._finalized = True
            except Exception:
                pass
        try:
            self.conn.close()
        except Exception:
            pass

    def wait_for_next_edge(self, tick_idx: int) -> dict[str, Any]:
        """Edge-triggered polling on `/api/health` (`live.feed_timestamp` flip with 180s fallback)."""
        status, health, _ = self.http.get_json("/api/health")
        if status != 200 or not isinstance(health, dict):
            raise RuntimeError(f"/api/health unavailable (status={status})")

        if tick_idx == 1 or self.last_feed_timestamp is None:
            time.sleep(1.5)
            status2, health2, _ = self.http.get_json("/api/health")
            return health2 if status2 == 200 and isinstance(health2, dict) else health

        start_mono = time.monotonic()
        while not self._stop_requested:
            curr_fts = (health.get("live") or {}).get("feed_timestamp")
            if curr_fts is not None and curr_fts != self.last_feed_timestamp:
                break
            if time.monotonic() - start_mono >= DEFAULT_EDGE_TIMEOUT_SEC:
                log.info("Edge wait reached 180s fallback timeout; polling now")
                break
            sleep_for = min(self.poll_interval_sec, max(0.5, DEFAULT_EDGE_TIMEOUT_SEC - (time.monotonic() - start_mono)))
            time.sleep(sleep_for)
            status, h_next, _ = self.http.get_json("/api/health")
            if status == 200 and isinstance(h_next, dict):
                health = h_next

        time.sleep(1.5)
        status2, health2, _ = self.http.get_json("/api/health")
        return health2 if status2 == 200 and isinstance(health2, dict) else health

    def _record_anomalies(
        self,
        anomalies: Sequence[DetectedAnomaly],
        *,
        frame_id: int,
        observed_ts: int,
        frame_bytes: int,
    ) -> int:
        pinned_now = False
        usage = schema.get_vault_usage(self.conn)
        pinned_bytes = usage["pinned_bytes"]
        count = 0
        for a in anomalies:
            fp = schema.compute_anomaly_fingerprint(
                a.detector,
                root_cause_bucket=a.root_cause_bucket,
                train_cat=a.train_cat,
                has_rtrp=a.has_rtrp,
                extra=a.extra_fingerprint,
            )
            res = schema.upsert_anomaly(
                self.conn,
                detector=a.detector,
                severity=a.severity,
                root_cause_bucket=a.root_cause_bucket,
                train_cat=a.train_cat,
                has_rtrp=a.has_rtrp,
                frame_id=frame_id,
                query_id=a.query_id,
                trip_id=a.trip_id,
                summary=a.summary,
                details=a.details,
                observed_ts=observed_ts,
                fingerprint=fp,
            )
            count += 1
            if res.should_pin_exemplar and not pinned_now:
                if pinned_bytes + frame_bytes <= self.pinned_cap_bytes:
                    schema.pin_frame(self.conn, frame_id, reason=fp)
                    pinned_now = True
                    pinned_bytes += frame_bytes
        return count

    def run_tick(self, tick_idx: int) -> dict[str, Any]:
        health_pre = self.wait_for_next_edge(tick_idx)
        captured_ts = int(time.time())
        live_pre = health_pre.get("live") or {}
        feed_ts_pre = live_pre.get("feed_timestamp")
        rtrp_ts_pre = health_pre.get("rtrp_snapshot_ts")
        service_date_default = str(health_pre.get("default_date") or datetime.now(BERLIN_TZ).date().isoformat())
        self.gtfs_cache.ensure_window(service_date_default)

        # Read & validate realtime-free.pb
        pb_path = self.raw_dir / "realtime-free.pb"
        pb_bytes, pb_feed, pb_ts_ok = (
            _read_pb_validated(pb_path, expected_feed_ts=feed_ts_pre)
            if pb_path.exists()
            else (None, None, False)
        )
        pb_sha = hashlib.sha256(pb_bytes).hexdigest() if pb_bytes is not None else ""

        # Read live_snapshot.rtrp if present
        rtrp_path = self.live_dir / "live_snapshot.rtrp"
        rtrp_bytes = rtrp_path.read_bytes() if rtrp_path.exists() else None
        rtrp_sha = hashlib.sha256(rtrp_bytes).hexdigest() if rtrp_bytes is not None else ""
        rtrp_parsed = parse_rtrp_bytes(rtrp_bytes) if rtrp_bytes is not None else None

        if self.run_id is None:
            git_sha = str(health_pre.get("git_sha") or "")
            build_id = schema.compute_engine_build_id(health_pre, binary_path=self.binary_path)
            rtrp_tag = rtrp_parsed.model_tag if rtrp_parsed is not None else ""
            self.run_id = schema.start_collector_run(
                self.conn,
                base_url=self.base_url,
                engine_git_sha=git_sha,
                engine_build_id=build_id,
                rtrp_model_tag=rtrp_tag,
                openboards_active=self.ob_client is not None,
                started_ts=captured_ts,
            )

        # Fetch optional /api/rt/overlay_snapshot (404-tolerant and SPA-HTML-fallback-safe)
        ov_status, ov_bytes, _ = self.http.get_bytes("/api/rt/overlay_snapshot")
        is_json_ov = (
            ov_status == 200
            and ov_bytes is not None
            and ov_bytes.lstrip()[:1] == b"{"
        )
        overlay_bytes = ov_bytes if is_json_ov else None
        if overlay_bytes is not None:
            overlay_source = "api_rt_overlay_snapshot"
        elif ov_status == 200:
            overlay_source = "unavailable_non_json"
        else:
            overlay_source = f"unavailable_{ov_status}"

        # Vault compression (content-addressed filenames avoid orphan files on deduped frames)
        pb_vp, rtrp_vp, ov_vp, vault_bytes = write_frame_to_vault(
            self.vault_dir,
            captured_ts=captured_ts,
            feed_timestamp=int(feed_ts_pre or -1),
            pb_sha256=pb_sha,
            rtrp_snapshot_ts=int(rtrp_ts_pre if rtrp_ts_pre is not None else -1),
            rtrp_sha256=rtrp_sha,
            pb_bytes=pb_bytes,
            rtrp_bytes=rtrp_bytes,
            overlay_bytes=overlay_bytes,
        )

        # Fetch bottlenecks to guide disrupted_corridor selection
        bn_status, bn_json, _ = self.http.get_json("/api/bottlenecks?limit=8&min_events=1000")
        bn_names = [str(b.get("name") or "") for b in (bn_json or [])] if bn_status == 200 and isinstance(bn_json, list) else []

        q_date, min_dep, max_dep = compute_query_window(captured_ts)
        portfolio = build_stratified_portfolio(
            active_queries=self.active_queries,
            service_date=service_date_default or q_date,
            min_dep=min_dep,
            max_dep=max_dep,
            bottleneck_names=bn_names,
        )
        for q in portfolio:
            schema.upsert_tracked_query(
                self.conn,
                query_id=q["query_id"],
                origin_name=q["origin_name"],
                dest_name=q["dest_name"],
                sampling_stratum=q["sampling_stratum"],
                ht_weight=q["ht_weight"],
                service_date=q["service_date"],
                min_dep=q["min_dep"],
                max_dep=q["max_dep"],
                mode=q["mode"],
                risk_profile=q["risk_profile"],
                walk_pace=q["walk_pace"],
                walk_offset_min=q["walk_offset_min"],
                params=q["params"],
                created_ts=captured_ts,
            )

        # Execute /api/route batch
        route_results: list[tuple[dict[str, Any], int, dict[str, Any] | None, float]] = []
        unique_trip_queries: dict[tuple[str, str, str, str], tuple[str, str, str, str]] = {}
        for q in portfolio:
            qs = urllib.parse.urlencode(q["params"])
            r_stat, r_json, r_ms = self.http.get_json(f"/api/route?{qs}")
            route_results.append((q, r_stat, r_json if isinstance(r_json, dict) else None, r_ms))
            if r_stat == 200 and isinstance(r_json, dict):
                for it in _select_tracked_itineraries(r_json, limit=8):
                    for leg in it.get("legs") or []:
                        tid = str(leg.get("trip_id") or "")
                        fid = str(leg.get("from_id") or "")
                        toid = str(leg.get("to_id") or "")
                        t_key = (tid, q["service_date"], fid, toid)
                        if tid and t_key not in unique_trip_queries:
                            unique_trip_queries[t_key] = t_key

        # Execute deduplicated /api/trip calls
        trip_responses: dict[tuple[str, str, str, str], tuple[int, dict[str, Any] | None, float]] = {}
        for t_key in unique_trip_queries:
            tid, sdate, fid, toid = t_key
            t_qs = urllib.parse.urlencode({"trip_id": tid, "date": sdate, "from_id": fid, "to_id": toid})
            t_stat, t_json, t_ms = self.http.get_json(f"/api/trip?{t_qs}")
            trip_responses[t_key] = (t_stat, t_json if isinstance(t_json, dict) else None, t_ms)

        # Bracket with health_post and compute frame_split
        p_stat, health_post, _ = self.http.get_json("/api/health")
        live_post = (health_post.get("live") or {}) if (p_stat == 200 and isinstance(health_post, dict)) else live_pre
        feed_ts_post = live_post.get("feed_timestamp")
        rtrp_ts_post = (health_post.get("rtrp_snapshot_ts") if isinstance(health_post, dict) else rtrp_ts_pre)
        frame_split = 1 if (feed_ts_pre, rtrp_ts_pre) != (feed_ts_post, rtrp_ts_post) else 0

        # Resolve EVAs & poll OpenBoards if enabled (prioritize near-term legs [-30m, +75m])
        now_b = datetime.fromtimestamp(captured_ts, tz=BERLIN_TZ)
        now_min_poll = now_b.hour * 60 + now_b.minute
        leg_static_cache: dict[tuple[str, str, str, int, int, str], gt.ResolvedLegStatic | None] = {}
        near_eva_set: set[str] = set()
        fallback_eva_set: set[str] = set()
        for q, r_stat, r_json, _ in route_results:
            if r_stat != 200 or not r_json:
                continue
            for it in _select_tracked_itineraries(r_json, limit=8):
                for leg in it.get("legs") or []:
                    tid = str(leg.get("trip_id") or "")
                    fid = str(leg.get("from_id") or "")
                    toid = str(leg.get("to_id") or "")
                    dmin = int(leg.get("dep_min") or 0)
                    amin = int(leg.get("arr_min") or 0)
                    lkey = (tid, fid, toid, dmin, amin, q["service_date"])
                    if lkey not in leg_static_cache:
                        res = self.gtfs_cache.resolve_leg(tid, fid, toid, dmin, amin, q["service_date"])
                        leg_static_cache[lkey] = res
                    res = leg_static_cache[lkey]
                    b_eva = self.eva_index.resolve_eva(
                        fid,
                        name=str(leg.get("from_name") or ""),
                        lat=res.board.lat if res else None,
                        lon=res.board.lon if res else None,
                    )
                    a_eva = self.eva_index.resolve_eva(
                        toid,
                        name=str(leg.get("to_name") or ""),
                        lat=res.alight.lat if res else None,
                        lon=res.alight.lon if res else None,
                    )
                    if b_eva:
                        fallback_eva_set.add(b_eva)
                        if (now_min_poll - 30) <= dmin <= (now_min_poll + 75):
                            near_eva_set.add(b_eva)
                    if a_eva:
                        fallback_eva_set.add(a_eva)
                        if (now_min_poll - 30) <= amin <= (now_min_poll + 75):
                            near_eva_set.add(a_eva)

        poll_evas = sorted(near_eva_set or fallback_eva_set)[:24]
        ob_vp: str | None = None
        if self.ob_client is not None and poll_evas:
            self.ob_client.poll_boards(
                poll_evas,
                time_start=now_b - timedelta(minutes=20),
                time_end=now_b + timedelta(minutes=70),
                now_ts=captured_ts,
            )
            ob_bytes = self.ob_client.export_compact_snapshot(now_ts=captured_ts, max_age_sec=900)
            if ob_bytes is not None:
                ob_vp, ob_sz = write_openboards_to_vault(
                    self.vault_dir,
                    captured_ts=captured_ts,
                    feed_timestamp=int(feed_ts_pre or -1),
                    pb_sha256=pb_sha,
                    rtrp_snapshot_ts=int(rtrp_ts_pre if rtrp_ts_pre is not None else -1),
                    rtrp_sha256=rtrp_sha,
                    ob_bytes=ob_bytes,
                )
                vault_bytes += ob_sz

        # Insert frame first (content-deduped)
        rtrp_total_legs = 0
        rtrp_covered_legs = 0
        for q, r_stat, r_json, _ in route_results:
            if r_stat != 200 or not r_json:
                continue
            for it in _select_tracked_itineraries(r_json, limit=8):
                for leg in it.get("legs") or []:
                    rtrp_total_legs += 1
                    tid = str(leg.get("trip_id") or "")
                    in_rtrp = rtrp_parsed is not None and tid in rtrp_parsed.events_by_trip
                    if bool(leg.get("is_ml_forecast")) or in_rtrp:
                        rtrp_covered_legs += 1
        rtrp_cov_pct = round(100.0 * rtrp_covered_legs / rtrp_total_legs, 2) if rtrp_total_legs > 0 else None

        frame_id, inserted_new = schema.upsert_frame(
            self.conn,
            run_id=self.run_id,
            captured_ts=captured_ts,
            service_date=service_date_default,
            feed_timestamp=feed_ts_pre,
            pb_sha256=pb_sha,
            rtrp_snapshot_ts=rtrp_ts_pre,
            rtrp_sha256=rtrp_sha,
            frame_split=frame_split,
            pb_total_entities=pb_feed.total_entities if pb_feed else None,
            pb_trip_updates=len(pb_feed.trip_updates_by_raw_id) if pb_feed else None,
            pb_canceled_trips=pb_feed.canceled_trips if pb_feed else None,
            pb_skipped_stops=pb_feed.skipped_stops if pb_feed else None,
            eng_total_entities=live_pre.get("total_entities"),
            eng_matched_trips=live_pre.get("matched_trips"),
            eng_delayed_trips=live_pre.get("delayed_trips"),
            eng_canceled_trips=live_pre.get("canceled_trips"),
            rtrp_n_trips=health_pre.get("rtrp_n_trips"),
            rtrp_n_events=health_pre.get("rtrp_n_events"),
            rtrp_leg_coverage_pct=rtrp_cov_pct,
            overlay_source=overlay_source,
            pb_vault_path=pb_vp,
            rtrp_vault_path=rtrp_vp,
            overlay_vault_path=ov_vp,
            ob_vault_path=ob_vp,
            vault_bytes=vault_bytes,
        )

        frame_meta = schema.get_frame(self.conn, frame_id) or {}
        now_dt = datetime.fromtimestamp(captured_ts, tz=BERLIN_TZ)
        now_min = now_dt.hour * 60 + now_dt.minute

        anomalies: list[DetectedAnomaly] = []
        if not pb_ts_ok and pb_feed is not None and feed_ts_pre is not None:
            anomalies.append(
                DetectedAnomaly(
                    detector="gtfs_rt_engine_parity",
                    severity="warn",
                    root_cause_bucket="pb_header_ts_mismatch",
                    train_cat="ALL",
                    has_rtrp=False,
                    summary=f"PB header.timestamp={pb_feed.timestamp} != health_pre={feed_ts_pre} after 3x retry",
                    details={"pb_ts": pb_feed.timestamp, "health_ts": feed_ts_pre},
                )
            )
        anomalies.extend(detect_gtfs_rt_engine_parity(frame_meta=frame_meta))
        anomalies.extend(detect_rtrp_cap_saturation(frame_meta))
        anomalies.extend(detect_rtrp_staleness(health_pre, captured_ts=captured_ts))

        # Persist itinerary, leg, transfer snapshots + run per-item detectors
        n_itins = 0
        n_legs = 0
        curr_legs_by_key: dict[tuple[str, str, int | None], dict[str, Any]] = {}

        for q, r_stat, r_json, r_ms in route_results:
            qid = q["query_id"]
            anomalies.extend(
                detect_http_empty_latency(
                    endpoint="/api/route",
                    query_id=qid,
                    http_status=r_stat,
                    latency_ms=r_ms,
                    n_itineraries=len(r_json.get("itineraries") or []) if r_json else None,
                )
            )
            if r_stat != 200 or not r_json:
                schema.insert_itinerary_snapshot(
                    self.conn,
                    frame_id=frame_id,
                    query_id=qid,
                    itinerary_key=None,
                    observed_ts=captured_ts,
                    http_status=r_stat,
                    latency_ms=r_ms,
                    frame_split=frame_split,
                    commit=False,
                )
                continue

            delay_bin_upper = r_json.get("delay_bin_upper") or []
            tracked_itins = _select_tracked_itineraries(r_json, limit=8)
            curr_itin_summaries: list[dict[str, Any]] = []

            for it in tracked_itins:
                legs = it.get("legs") or []
                legs_sig = "|".join(f"{leg.get('trip_id')}@{leg.get('dep_min')}" for leg in legs)
                itin_key = f"{qid}:{hashlib.sha256(legs_sig.encode('utf-8')).hexdigest()[:12]}"
                itin_key = schema.upsert_tracked_itinerary(
                    self.conn,
                    itinerary_key=itin_key,
                    query_id=qid,
                    service_date=q["service_date"],
                    itinerary_id=str(it.get("id") or ""),
                    dep_min=int(it.get("dep_min") or 0),
                    scheduled_arr_min=int(it.get("scheduled_arr_min") or 0),
                    transfers=int(it.get("transfers") or 0),
                    legs_signature=legs_sig,
                    seen_ts=captured_ts,
                )

                m = it.get("metrics") or {}
                iid = str(it.get("id") or "")
                is_bt = iid == r_json.get("best_tradeoff_id")
                is_br = iid == r_json.get("best_reliable_id")
                is_bm = iid == r_json.get("best_mean_id")
                is_bc = iid == r_json.get("best_cvar90_id")
                is_bp = iid == r_json.get("best_p90_id")
                sched_dur = float(it.get("scheduled_duration_min") or 0.0)
                exp_dur = m.get("expected_duration_min")
                p50_dur = m.get("p50_duration_min")
                p90_dur = m.get("p90_duration_min")
                cvar90_dur = m.get("cvar90_duration_min")
                p_no_miss = m.get("prob_no_missed_transfer")
                max_p_can = max((float(leg.get("p_cancel") or 0.0) for leg in legs), default=0.0)

                itin_snap_id = schema.insert_itinerary_snapshot(
                    self.conn,
                    frame_id=frame_id,
                    query_id=qid,
                    itinerary_key=itin_key,
                    observed_ts=captured_ts,
                    http_status=r_stat,
                    latency_ms=r_ms,
                    frame_split=frame_split,
                    is_best_tradeoff=is_bt,
                    is_best_reliable=is_br,
                    is_best_mean=is_bm,
                    is_best_cvar90=is_bc,
                    is_best_p90=is_bp,
                    is_canceled=bool(it.get("is_canceled")),
                    dep_min=int(it.get("dep_min") or 0),
                    scheduled_arr_min=int(it.get("scheduled_arr_min") or 0),
                    effective_dep_min=it.get("effective_dep_min"),
                    effective_arr_min=it.get("effective_arr_min"),
                    transfers=int(it.get("transfers") or 0),
                    expected_delay_min=(float(exp_dur) - sched_dur) if exp_dur is not None else None,
                    p50_delay_min=(float(p50_dur) - sched_dur) if p50_dur is not None else None,
                    p90_delay_min=(float(p90_dur) - sched_dur) if p90_dur is not None else None,
                    cvar90_delay_min=(float(cvar90_dur) - sched_dur) if cvar90_dur is not None else None,
                    miss_prob=(1.0 - float(p_no_miss)) if p_no_miss is not None else None,
                    cancel_prob=max_p_can,
                    score=it.get("score"),
                    metrics=m,
                    raw_itinerary=it,
                    commit=False,
                )
                n_itins += 1
                curr_itin_summaries.append(
                    {
                        "id": iid,
                        "dep_min": it.get("dep_min"),
                        "is_best_tradeoff": is_bt,
                        "is_best_reliable": is_br,
                        "is_canceled": bool(it.get("is_canceled")),
                    }
                )

                anomalies.extend(detect_metric_coherence(it, delay_bin_upper=delay_bin_upper, query_id=qid))
                if pb_feed is not None:
                    anomalies.extend(
                        detect_cancel_skip_blindness(
                            itinerary=it,
                            pb_feed=pb_feed,
                            static_gtfs=self.gtfs_cache,
                            service_date=q["service_date"],
                            query_id=qid,
                        )
                    )

                leg_rows_for_itin: list[dict[str, Any]] = []
                for leg_idx, leg in enumerate(legs):
                    tid = str(leg.get("trip_id") or "")
                    _, raw_tid, _ = gt.StaticGtfsCache.parse_trip_id(tid)
                    raw_tid = str(leg.get("raw_trip_id") or raw_tid)
                    fid = str(leg.get("from_id") or "")
                    toid = str(leg.get("to_id") or "")
                    dmin = int(leg.get("dep_min") or 0)
                    amin = int(leg.get("arr_min") or 0)
                    res = leg_static_cache.get((tid, fid, toid, dmin, amin, q["service_date"]))

                    f_base, _ = gt.strip_zone_suffix(fid)
                    t_base, _ = gt.strip_zone_suffix(toid)
                    t_stat, t_json, t_ms = trip_responses.get((tid, q["service_date"], fid, toid), (0, None, 0.0))
                    if t_stat != 0:
                        anomalies.extend(
                            detect_http_empty_latency(
                                endpoint="/api/trip",
                                query_id=qid,
                                http_status=t_stat,
                                latency_ms=t_ms,
                                trip_id=tid,
                            )
                        )

                    b_stop_trip = _match_trip_api_stop(t_json, station_id=fid, sched_min=dmin, is_arrival=False)
                    a_stop_trip = _match_trip_api_stop(t_json, station_id=toid, sched_min=amin, is_arrival=True)

                    b_seq = res.board.gtfs_stop_sequence if res else None
                    a_seq = res.alight.gtfs_stop_sequence if res else None
                    b_sibs = res.board.sibling_child_ids if res else (f_base,)
                    a_sibs = res.alight.sibling_child_ids if res else (t_base,)
                    trip_sdate = res.service_date if res else q["service_date"]

                    pb_tr = (
                        gt.resolve_leg_pb_truth(
                            pb_feed,
                            raw_trip_id=raw_tid,
                            service_date=q["service_date"],
                            sched_dep_min=dmin,
                            sched_arr_min=amin,
                            board_gtfs_seq=b_seq,
                            alight_gtfs_seq=a_seq,
                            board_stop_ids=b_sibs,
                            alight_stop_ids=a_sibs,
                            trip_service_date=trip_sdate,
                            total_static_stops=res.total_stops if res else None,
                        )
                        if pb_feed is not None
                        else None
                    )

                    b_evas = self.eva_index.resolve_evas(
                        fid,
                        name=str(leg.get("from_name") or ""),
                        lat=res.board.lat if res else None,
                        lon=res.board.lon if res else None,
                    )
                    a_evas = self.eva_index.resolve_evas(
                        toid,
                        name=str(leg.get("to_name") or ""),
                        lat=res.alight.lat if res else None,
                        lon=res.alight.lon if res else None,
                    )
                    cat = str(leg.get("train_cat") or (res.train_cat if res else ""))
                    rshort = str(leg.get("route_short") or (res.route_short if res else ""))
                    term_name = res.terminus_name if res else (t_json.get("terminus_name") if t_json else "")

                    ob_dep_res = (
                        self.ob_client.lookup(
                            evas=b_evas,
                            board="departures",
                            service_date=q["service_date"],
                            cat=cat,
                            sched_min=dmin,
                            route_short=rshort,
                            terminus_name=str(term_name or ""),
                        )
                        if self.ob_client is not None
                        else gt.OpenBoardsLookupResult(None, "not_polled" if b_evas else "no_eva")
                    )
                    ob_arr_res = (
                        self.ob_client.lookup(
                            evas=a_evas,
                            board="arrivals",
                            service_date=q["service_date"],
                            cat=cat,
                            sched_min=amin,
                            route_short=rshort,
                            terminus_name=str(term_name or ""),
                        )
                        if self.ob_client is not None
                        else gt.OpenBoardsLookupResult(None, "not_polled" if a_evas else "no_eva")
                    )
                    ob_upd_ts = (
                        ob_arr_res.update.updated_ts
                        if ob_arr_res.update is not None
                        else (ob_dep_res.update.updated_ts if ob_dep_res.update is not None else None)
                    )

                    rtrp_trip_evs = rtrp_parsed.events_by_trip.get(tid) if rtrp_parsed is not None else None
                    rtrp_ev = rtrp_trip_evs.get(a_seq) if (rtrp_trip_evs and a_seq is not None) else None
                    has_rtrp = bool(leg.get("is_ml_forecast")) or (rtrp_trip_evs is not None)
                    horizon_m = float(amin - now_min)
                    crosses_mid = bool(res.crosses_midnight) if res else (amin >= 1440 or dmin >= 1380)

                    row_dict: dict[str, Any] = {
                        "itin_snap_id": itin_snap_id,
                        "frame_id": frame_id,
                        "query_id": qid,
                        "service_date": q["service_date"],
                        "leg_idx": leg_idx,
                        "trip_id": tid,
                        "raw_trip_id": raw_tid,
                        "route_short": rshort,
                        "train_cat": cat,
                        "is_long_distance": 1 if leg.get("is_long_distance") else 0,
                        "from_id": fid,
                        "to_id": toid,
                        "from_name": leg.get("from_name"),
                        "to_name": leg.get("to_name"),
                        "board_pos": res.board.pos if res else None,
                        "alight_pos": res.alight.pos if res else None,
                        "board_gtfs_seq": b_seq,
                        "alight_gtfs_seq": a_seq,
                        "board_child_id": res.board.child_stop_id if res else None,
                        "alight_child_id": res.alight.child_stop_id if res else None,
                        "board_eva": b_evas[0] if b_evas else None,
                        "alight_eva": a_evas[0] if a_evas else None,
                        "dep_min": dmin,
                        "arr_min": amin,
                        "crosses_midnight": 1 if crosses_mid else 0,
                        "horizon_min": horizon_m,
                        "horizon_bucket": classify_horizon_bucket(horizon_m),
                        "has_rtrp": 1 if has_rtrp else 0,
                        "is_ml_forecast": 1 if leg.get("is_ml_forecast") else 0,
                        "is_telemetry_missing": 1 if leg.get("is_telemetry_missing") else 0,
                        "est_dep_delay_min": leg.get("expected_dep_delay_min"),
                        "est_arr_delay_min": leg.get("expected_arr_delay_min"),
                        "est_p_delay_gt5": leg.get("p_delay_gt5"),
                        "est_p_delay_gt15": leg.get("p_delay_gt15"),
                        "est_p_cancel": leg.get("p_cancel"),
                        "est_arr_pmf_json": leg.get("arr_delay_pmf"),
                        "eng_live_dep_delay_min": leg.get("live_dep_delay_min"),
                        "eng_live_arr_delay_min": leg.get("live_delay_min"),
                        "eng_live_canceled": 1 if leg.get("live_canceled") else 0,
                        "trip_api_dep_delay_min": b_stop_trip.get("live_dep_delay_min") if b_stop_trip else None,
                        "trip_api_arr_delay_min": a_stop_trip.get("live_arr_delay_min") if a_stop_trip else None,
                        "trip_api_exp_dep_delay_min": b_stop_trip.get("expected_dep_delay_min") if b_stop_trip else None,
                        "trip_api_exp_arr_delay_min": a_stop_trip.get("expected_arr_delay_min") if a_stop_trip else None,
                        "trip_api_canceled": (1 if t_json.get("live_canceled") else 0) if t_json else None,
                        "raw_pb_signed_dep_delay_min": pb_tr.signed_dep_delay_min if pb_tr else None,
                        "raw_pb_signed_arr_delay_min": pb_tr.signed_arr_delay_min if pb_tr else None,
                        "raw_pb_clamped_dep_delay_min": pb_tr.clamped_dep_delay_min if pb_tr else None,
                        "raw_pb_clamped_arr_delay_min": pb_tr.clamped_arr_delay_min if pb_tr else None,
                        "raw_pb_trip_canceled": (1 if pb_tr.trip_canceled else 0) if pb_tr else None,
                        "raw_pb_all_stops_skipped": (1 if pb_tr.all_stops_skipped else 0) if pb_tr else None,
                        "raw_pb_board_stop_skipped": (1 if pb_tr.board_stop_skipped else 0) if pb_tr else None,
                        "raw_pb_alight_stop_skipped": (1 if pb_tr.alight_stop_skipped else 0) if pb_tr else None,
                        "ob_dep_delay_min": ob_dep_res.update.delay_min if ob_dep_res.update else None,
                        "ob_arr_delay_min": ob_arr_res.update.delay_min if ob_arr_res.update else None,
                        "ob_dep_canceled": (1 if ob_dep_res.update.is_canceled else 0) if ob_dep_res.update else None,
                        "ob_arr_canceled": (1 if ob_arr_res.update.is_canceled else 0) if ob_arr_res.update else None,
                        "ob_dep_platform_planned": ob_dep_res.update.platform_planned if ob_dep_res.update else None,
                        "ob_dep_platform_actual": ob_dep_res.update.platform_actual if ob_dep_res.update else None,
                        "ob_arr_platform_planned": ob_arr_res.update.platform_planned if ob_arr_res.update else None,
                        "ob_arr_platform_actual": ob_arr_res.update.platform_actual if ob_arr_res.update else None,
                        "ob_dep_match_status": ob_dep_res.status,
                        "ob_arr_match_status": ob_arr_res.status,
                        "ob_updated_ts": ob_upd_ts,
                        "observed_ts": captured_ts,
                    }
                    schema.insert_leg_snapshot(self.conn, row_dict, commit=False)
                    n_legs += 1
                    leg_rows_for_itin.append(row_dict)

                    # Leg-level detectors
                    anomalies.extend(detect_gtfs_rt_engine_parity(frame_meta=frame_meta, leg_row=row_dict))
                    anomalies.extend(detect_cancel_skip_blindness(leg_row=row_dict))
                    anomalies.extend(
                        detect_gtfs_rt_vs_openboards_gap(
                            row_dict,
                            pb_timestamp=pb_feed.timestamp if pb_feed else feed_ts_pre,
                        )
                    )
                    anomalies.extend(detect_route_vs_trip_consistency(row_dict, frame_split=frame_split))
                    anomalies.extend(detect_rtrp_live_divergence(row_dict, rtrp_ev=rtrp_ev))
                    anomalies.extend(detect_midnight_rollover_drop(row_dict, trip_api_status=t_stat or None))

                    w_key = (qid, tid, a_seq)
                    prev_leg = self.prev_legs_by_key.get(w_key)
                    anomalies.extend(
                        detect_temporal_and_rtrp_whiplash(
                            prev_leg,
                            row_dict,
                            now_min=now_min,
                            frame_split=frame_split,
                        )
                    )
                    anomalies.extend(detect_post_passage_drift(prev_leg, row_dict, now_min=now_min))
                    curr_legs_by_key[w_key] = row_dict

                anomalies.extend(detect_broken_transfer_blindness(it, leg_rows_for_itin, query_id=qid))

                for xidx, tn in enumerate(it.get("transfer_nodes") or []):
                    from_tid = str(legs[xidx].get("trip_id") or "") if xidx < len(legs) else None
                    to_tid = str(legs[xidx + 1].get("trip_id") or "") if xidx + 1 < len(legs) else None
                    pk = str(tn.get("platform_match_kind") or "")
                    catch_p = tn.get("catch_prob")
                    schema.insert_transfer_snapshot(
                        self.conn,
                        {
                            "itin_snap_id": itin_snap_id,
                            "frame_id": frame_id,
                            "transfer_idx": xidx,
                            "station_id": tn.get("station_id"),
                            "station_name": tn.get("station_name"),
                            "from_trip_id": from_tid,
                            "to_trip_id": to_tid,
                            "sched_buffer_min": tn.get("scheduled_buffer_min"),
                            "walk_min": tn.get("min_transfer_min"),
                            "floor_min": tn.get("floor_walk_min"),
                            "est_miss_prob": (1.0 - float(catch_p)) if catch_p is not None else None,
                            "est_eff_buffer_min": tn.get("effective_buffer_min"),
                            "is_same_platform": pk == "same_platform",
                            "is_same_island": pk in ("same_platform", "cross_island"),
                            "p_platform_swap": None,
                            "fallback_count": len(tn.get("fallbacks") or []),
                            "raw_transfer_json": tn,
                        },
                        commit=False,
                    )

            bt_id = str(r_json.get("best_tradeoff_id") or "")
            if bt_id:
                self.best_tradeoff_hist.setdefault(qid, []).append(bt_id)
                self.best_tradeoff_hist[qid] = self.best_tradeoff_hist[qid][-5:]
            anomalies.extend(
                detect_itinerary_flicker(
                    query_id=qid,
                    prev_itins=self.prev_itins_by_query.get(qid, ()),
                    curr_itins=curr_itin_summaries,
                    history_best_ids=self.best_tradeoff_hist.get(qid, ()),
                    now_min=now_min,
                    frame_split=frame_split,
                )
            )
            self.prev_itins_by_query[qid] = curr_itin_summaries

        self.conn.commit()
        self.prev_legs_by_key.update(curr_legs_by_key)

        n_anom = self._record_anomalies(
            anomalies,
            frame_id=frame_id,
            observed_ts=captured_ts,
            frame_bytes=vault_bytes,
        )
        n_auto_resolved = schema.auto_resolve_stale_anomalies(
            self.conn,
            now_ts=captured_ts,
            latest_frame_id=frame_id,
            stale_sec=3600,
            min_quiet_frames=10,
        )
        vault_res = enforce_vault_caps(
            self.conn,
            rolling_cap_bytes=self.rolling_cap_bytes,
            pinned_cap_bytes=self.pinned_cap_bytes,
        )
        settle_res = settle_pending_outcomes(self.conn, now_ts=captured_ts)

        self.last_feed_timestamp = feed_ts_post if feed_ts_post is not None else feed_ts_pre
        if self.run_id is not None:
            schema.finish_collector_run(
                self.conn,
                self.run_id,
                ticks_completed=tick_idx,
                status="running",
            )

        summary = {
            "tick": tick_idx,
            "frame_id": frame_id,
            "inserted_new_frame": inserted_new,
            "feed_timestamp": feed_ts_pre,
            "rtrp_snapshot_ts": rtrp_ts_pre,
            "frame_split": frame_split,
            "itineraries": n_itins,
            "legs": n_legs,
            "anomalies_evaluated": n_anom,
            "anomalies_auto_resolved": n_auto_resolved,
            "settled_legs": settle_res["settled_legs"],
            "settled_itins": settle_res["settled_itins"],
            "vault_evicted_frames": vault_res["evicted_frames"],
        }
        log.info("tick=%s", json.dumps(summary, sort_keys=True))
        return summary

    def run(self, *, ticks: int = 0) -> int:
        tick_idx = 0
        try:
            while not self._stop_requested:
                tick_idx += 1
                try:
                    self.run_tick(tick_idx)
                except Exception as exc:
                    log.exception("Tick %d failed: %s", tick_idx, exc)
                    if ticks > 0 and tick_idx >= ticks:
                        return 1
                    time.sleep(min(5.0, self.poll_interval_sec))
                if ticks > 0 and tick_idx >= ticks:
                    break
        finally:
            final_status = "stopped" if self._stop_requested else "completed"
            if self.run_id is not None and not self._finalized:
                try:
                    schema.finish_collector_run(
                        self.conn,
                        self.run_id,
                        ticks_completed=tick_idx,
                        status=final_status,
                    )
                    self._finalized = True
                except Exception:
                    pass
            self.close(status=final_status)
        return 0


def _resolve_default_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if not p.parent.exists() and (ROOT / p).parent.exists():
        return ROOT / p
    return p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live audit collector for Resilient Transit Router")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Engine base URL (default: http://127.0.0.1:8080)")
    p.add_argument("--db", default="data/live/eval_audit.sqlite", help="SQLite WAL audit DB path")
    p.add_argument("--vault-dir", default="data/live/audit_vault/frames", help="Zlib frame vault directory")
    p.add_argument("--raw-dir", default="data/raw", help="Raw GTFS / PB directory")
    p.add_argument("--live-dir", default="data/live", help="Live RTRP directory")
    p.add_argument("--active-queries", type=int, default=10, help="Number of active stratified queries")
    p.add_argument("--ticks", type=int, default=0, help="Number of ticks to run (0 = infinite daemon)")
    p.add_argument("--poll-interval-sec", type=float, default=15.0, help="/api/health poll interval (seconds)")
    p.add_argument("--disable-openboards", action="store_true", help="Disable OpenBoards polling")
    p.add_argument("--rolling-cap-bytes", type=int, default=DEFAULT_ROLLING_CAP_BYTES)
    p.add_argument("--pinned-cap-bytes", type=int, default=DEFAULT_PINNED_CAP_BYTES)
    p.add_argument("--binary", default=None, help="Optional engine binary path for build ID")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    collector = LiveAuditCollector(
        base_url=args.base_url,
        db_path=_resolve_default_path(args.db),
        vault_dir=_resolve_default_path(args.vault_dir),
        raw_dir=_resolve_default_path(args.raw_dir),
        live_dir=_resolve_default_path(args.live_dir),
        active_queries=args.active_queries,
        poll_interval_sec=args.poll_interval_sec,
        disable_openboards=args.disable_openboards,
        rolling_cap_bytes=args.rolling_cap_bytes,
        pinned_cap_bytes=args.pinned_cap_bytes,
        binary_path=Path(args.binary) if args.binary else None,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        collector.request_stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    return collector.run(ticks=args.ticks)


if __name__ == "__main__":
    raise SystemExit(main())
