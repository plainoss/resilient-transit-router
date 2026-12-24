"""Phase 3b: Daily Bronze -> Gold (`gold_daily/v2`) compactor with static GTFS join.

Replays a day's lossless Bronze frames (`license=<tag>/feed=<feed_id>/dt=YYYY-MM-DD/hr=*`)
in chronological order to synthesize `stop_outcomes.parquet` (equivalent to
`Bahn-Vorhersage` `is_final` outcomes) plus an atomic `manifest.json`:

  <out_dir>/gold_daily/v2/license=<tag>/feed=<feed_id>/dt=YYYY-MM-DD/
    stop_outcomes.parquet   # zstd-3, keyed by (journey_uid, stop_sequence, event_kind)
    manifest.json           # counts, sha256, cutoff/lag, static source provenance

Strict guarantees:
  - Separate `"arr"` and `"dep"` rows (never collapses arrival into departure).
  - License-lattice guard prevents stricter static sources (e.g. `odbl_1`) from
    contaminating a looser Bronze lane (e.g. `cc_by_4`).
  - `commercial_gated` is rejected unless explicitly opted in.
  - Platform swap flags stay `null` when static/aimed platform is unavailable.
  - Distinguishes true cancellations (`<Cancellation>true`, `SKIPPED`/`CANCELED`,
    or both `noBoarding` + `noAlighting`) from single-sided boarding flags.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - fallback uses zstd CLI / pyarrow codec
    _zstd = None

from .pb_decoder import (
    STOP_REL_NO_DATA,
    STOP_REL_SKIPPED,
    TRIP_REL_ADDED,
    TRIP_REL_CANCELED,
    TRIP_REL_UNSCHEDULED,
    decode_feed_message,
)
from .schema import (
    COMMERCIAL_GATED_TAG,
    compute_delay_mod60_sec,
    license_prefix,
    make_operator_uid,
    normalize_level_tag,
    validate_license_tag,
)
from .siri_et_decoder import parse_siri_et_calls

GOLD_SCHEMA_VERSION = "gold_daily_v2"
DEFAULT_FINAL_LAG_SEC = 7200
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NEW_FRAME_TS_RE = re.compile(r"^(?:raw(?:_(?:5min|\d+s))?|full_hourly|manual)_(\d{9,12})_[0-9a-fA-F]+\.")

# Mirrors `crates/rtr-core/src/license.rs`: stricter rank cannot silently enter looser lane.
_OPEN_LICENSE_RANK: dict[str, int] = {
    "cc0": 0,
    "cc_by_4": 1,
    "odbl_1": 2,
    "cc_by_sa_4": 3,
}

GOLD_STOP_OUTCOME_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("license_tag", pa.string(), nullable=False),
        pa.field("feed_id", pa.string(), nullable=False),
        pa.field("dt", pa.string(), nullable=False),
        pa.field("journey_uid", pa.string(), nullable=False),
        pa.field("raw_trip_id", pa.string(), nullable=True),
        pa.field("operator_uid", pa.string(), nullable=False),
        pa.field("agency_name_raw", pa.string(), nullable=True),
        pa.field("service_class", pa.string(), nullable=False),
        pa.field("line_token", pa.string(), nullable=True),
        pa.field("stop_id_raw", pa.string(), nullable=False),
        pa.field("stop_id_norm", pa.string(), nullable=False),
        pa.field("stop_sequence", pa.int32(), nullable=False),
        pa.field("event_kind", pa.string(), nullable=False),
        pa.field("level_tag", pa.string(), nullable=False),
        pa.field("aimed_ts_sec", pa.int64(), nullable=True),
        pa.field("expected_ts_sec", pa.int64(), nullable=True),
        pa.field("first_obs_ts_ms", pa.int64(), nullable=False),
        pa.field("first_pred_sec", pa.int32(), nullable=True),
        pa.field("last_pre_sched_obs_ts_ms", pa.int64(), nullable=True),
        pa.field("last_pre_sched_pred_sec", pa.int32(), nullable=True),
        pa.field("last_obs_ts_ms", pa.int64(), nullable=False),
        pa.field("last_pred_sec", pa.int32(), nullable=True),
        pa.field("actual_sec", pa.int32(), nullable=True),
        pa.field("delay_mod60_sec", pa.int8(), nullable=True),
        pa.field("is_sub_minute", pa.bool_(), nullable=False),
        pa.field("min_pred_sec", pa.int32(), nullable=True),
        pa.field("max_pred_sec", pa.int32(), nullable=True),
        pa.field("n_updates", pa.int32(), nullable=False),
        pa.field("n_frames_seen", pa.int32(), nullable=False),
        pa.field("is_final", pa.bool_(), nullable=False),
        pa.field("trip_schedule_rel", pa.string(), nullable=False),
        pa.field("stop_schedule_rel_last", pa.string(), nullable=False),
        pa.field("ever_canceled", pa.bool_(), nullable=False),
        pa.field("final_canceled", pa.bool_(), nullable=False),
        pa.field("ever_no_boarding", pa.bool_(), nullable=False),
        pa.field("ever_no_alighting", pa.bool_(), nullable=False),
        pa.field("ever_extra_call", pa.bool_(), nullable=False),
        pa.field("platform_aimed", pa.string(), nullable=True),
        pa.field("platform_expected_last", pa.string(), nullable=True),
        pa.field("ever_platform_changed", pa.bool_(), nullable=True),
    ]
)


def _validate_segment(value: str, *, name: str) -> str:
    s = (value or "").strip()
    if not s or not _SAFE_SEGMENT_RE.match(s) or ".." in s:
        raise ValueError(f"Invalid {name}: {value!r}")
    return s


def _validate_dt(dt_str: str) -> str:
    s = (dt_str or "").strip()
    if not _DT_RE.match(s):
        raise ValueError(f"Invalid dt {dt_str!r}; expected YYYY-MM-DD")
    datetime.strptime(s, "%Y-%m-%d")
    return s


def _check_license_allowed(tag: str, *, allow_commercial_gated: bool) -> str:
    norm = validate_license_tag(tag)
    if norm == COMMERCIAL_GATED_TAG and not allow_commercial_gated:
        raise ValueError(
            "commercial_gated compaction is disabled by default; pass allow_commercial_gated=True to opt in"
        )
    return norm


def _check_static_license_compatible(target_license: str, static_license: str) -> None:
    tgt = validate_license_tag(target_license)
    src = validate_license_tag(static_license)
    if src == COMMERCIAL_GATED_TAG and tgt != COMMERCIAL_GATED_TAG:
        raise ValueError(
            f"Cannot mix {COMMERCIAL_GATED_TAG!r} static source into open lane {tgt!r}"
        )
    if tgt in _OPEN_LICENSE_RANK and src in _OPEN_LICENSE_RANK:
        if _OPEN_LICENSE_RANK[src] > _OPEN_LICENSE_RANK[tgt]:
            raise ValueError(
                f"Static source license {src!r} is stricter than Bronze lane {tgt!r}; "
                "refusing silent Share-Alike promotion"
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def decompress_frame(path: Path) -> bytes:
    """Decompress `.zst`, `.gz`, or plain raw Bronze/static payload bytes."""
    name = path.name.lower()
    if name.endswith(".zst"):
        raw_zst = path.read_bytes()
        if _zstd is not None:
            dctx = _zstd.ZstdDecompressor()
            try:
                return dctx.decompress(raw_zst)
            except _zstd.ZstdError:
                with dctx.stream_reader(io.BytesIO(raw_zst)) as reader:
                    return reader.read()
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            proc = subprocess.run(
                [zstd_bin, "-d", "-q", "-c", str(path)],
                check=True,
                capture_output=True,
                timeout=60,
            )
            return proc.stdout
        return pa.Codec("zstd").decompress(raw_zst)
    if name.endswith(".gz"):
        return gzip.decompress(path.read_bytes())
    return path.read_bytes()


def _infer_service_class(
    route_short_name: str = "",
    trip_short_name: str = "",
    route_type: str = "",
) -> str:
    for raw in (route_short_name, trip_short_name):
        tok = (raw or "").strip().upper()
        if not tok:
            continue
        for prefix, cls in (
            ("ICE", "ICE"),
            ("IC", "IC"),
            ("EC", "IC"),
            ("ECE", "IC"),
            ("NJ", "IC"),
            ("RJ", "IC"),
            ("TGV", "ICE"),
            ("FLX", "IC"),
            ("RE", "RE"),
            ("RB", "RB"),
            ("S", "S"),
        ):
            if tok == prefix or (
                tok.startswith(prefix)
                and (len(tok) == len(prefix) or not tok[len(prefix)].isalpha())
            ):
                return cls
    if route_type in {"101", "102", "103"}:
        return "ICE" if route_type == "101" else "IC"
    if route_type in {"106", "109", "2"}:
        return "RE" if route_type == "106" else "S" if route_type == "109" else "RAIL"
    return "UNK"


@dataclass(frozen=True)
class StaticSourceSpec:
    license_tag: str
    path: Path


@dataclass(frozen=True)
class StaticTripInfo:
    agency_id: str
    agency_name: str
    service_class: str
    line_token: str
    trip_id: str


@dataclass
class StaticGtfsIndex:
    """In-memory static GTFS lookup for `operator_uid`, `service_class`, `line_token`, and platforms."""

    trips: dict[str, StaticTripInfo] = field(default_factory=dict)
    stop_platforms: dict[str, str] = field(default_factory=dict)
    sources_meta: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_archives(
        cls,
        sources: Sequence[StaticSourceSpec],
        *,
        target_license: str,
        include_stop_platforms: bool = True,
    ) -> "StaticGtfsIndex":
        idx = cls()
        for spec in sources:
            lic = validate_license_tag(spec.license_tag)
            _check_static_license_compatible(target_license, lic)
            path = Path(spec.path)
            if not path.exists():
                raise FileNotFoundError(f"Static GTFS archive not found: {path}")
            raw_zip = decompress_frame(path)
            sha256 = hashlib.sha256(raw_zip).hexdigest()
            with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                names = set(zf.namelist())
                agencies: dict[str, str] = {}
                if "agency.txt" in names:
                    with zf.open("agency.txt") as f:
                        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                        for row in reader:
                            aid = (row.get("agency_id") or "").strip()
                            aname = (row.get("agency_name") or "").strip()
                            if aid or aname:
                                agencies[aid or "default"] = aname or aid
                default_agency_id = next(iter(agencies.keys()), "unknown")

                routes: dict[str, tuple[str, str, str]] = {}
                if "routes.txt" in names:
                    with zf.open("routes.txt") as f:
                        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                        for row in reader:
                            rid = (row.get("route_id") or "").strip()
                            if not rid:
                                continue
                            aid = (row.get("agency_id") or "").strip() or default_agency_id
                            rsn = (row.get("route_short_name") or "").strip()
                            rtype = (row.get("route_type") or "").strip()
                            routes[rid] = (aid, rsn, rtype)

                trips_added = 0
                if "trips.txt" in names:
                    with zf.open("trips.txt") as f:
                        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                        for row in reader:
                            tid = (row.get("trip_id") or "").strip()
                            if not tid:
                                continue
                            rid = (row.get("route_id") or "").strip()
                            aid, rsn, rtype = routes.get(rid, (default_agency_id, "", ""))
                            tsn = (row.get("trip_short_name") or "").strip()
                            line_token = rsn or tsn or ""
                            sclass = _infer_service_class(rsn, tsn, rtype)
                            idx.trips[tid] = StaticTripInfo(
                                agency_id=aid,
                                agency_name=agencies.get(aid, aid),
                                service_class=sclass,
                                line_token=line_token,
                                trip_id=tid,
                            )
                            trips_added += 1

                platforms_added = 0
                if include_stop_platforms and "stops.txt" in names:
                    with zf.open("stops.txt") as f:
                        reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                        for row in reader:
                            sid = (row.get("stop_id") or "").strip()
                            plat = (row.get("platform_code") or "").strip()
                            if sid and plat:
                                idx.stop_platforms[sid] = plat
                                platforms_added += 1

            idx.sources_meta.append(
                {
                    "path": str(path),
                    "license_tag": lic,
                    "sha256": sha256,
                    "trips_indexed": trips_added,
                    "stop_platforms_indexed": platforms_added,
                }
            )
        return idx


@dataclass
class _OutcomeState:
    license_tag: str
    feed_id: str
    dt: str
    journey_uid: str
    raw_trip_id: str | None
    operator_uid: str
    agency_name_raw: str | None
    service_class: str
    line_token: str | None
    stop_id_raw: str
    stop_id_norm: str
    stop_sequence: int
    event_kind: str
    level_tag: str
    aimed_ts_sec: int | None
    expected_ts_sec: int | None
    first_obs_ts_ms: int
    first_pred_sec: int | None
    last_pre_sched_obs_ts_ms: int | None
    last_pre_sched_pred_sec: int | None
    last_obs_ts_ms: int
    last_pred_sec: int | None
    actual_sec: int | None
    delay_mod60_sec: int | None
    is_sub_minute: bool
    min_pred_sec: int | None
    max_pred_sec: int | None
    n_updates: int
    n_frames_seen: int
    trip_schedule_rel: str
    stop_schedule_rel_last: str
    ever_canceled: bool
    final_canceled: bool
    ever_no_boarding: bool
    ever_no_alighting: bool
    ever_extra_call: bool
    platform_aimed: str | None
    platform_expected_last: str | None
    ever_platform_changed: bool | None
    _last_sig: tuple[Any, ...] = ()

    def update(
        self,
        *,
        obs_ts_ms: int,
        aimed_ts_sec: int | None,
        expected_ts_sec: int | None,
        pred_sec: int | None,
        actual_sec: int | None,
        trip_schedule_rel: str,
        stop_schedule_rel: str,
        is_canceled: bool,
        no_boarding: bool,
        no_alighting: bool,
        extra_call: bool,
        platform_aimed: str | None,
        platform_expected: str | None,
        platform_swapped: bool | None,
    ) -> None:
        self.n_frames_seen += 1
        if aimed_ts_sec is not None:
            self.aimed_ts_sec = aimed_ts_sec
        if expected_ts_sec is not None:
            self.expected_ts_sec = expected_ts_sec
        if actual_sec is not None:
            self.actual_sec = actual_sec
        if platform_aimed is not None and self.platform_aimed is None:
            self.platform_aimed = platform_aimed

        if pred_sec is not None:
            if self.min_pred_sec is None or pred_sec < self.min_pred_sec:
                self.min_pred_sec = pred_sec
            if self.max_pred_sec is None or pred_sec > self.max_pred_sec:
                self.max_pred_sec = pred_sec
            if pred_sec % 60 != 0:
                self.is_sub_minute = True

        if self.aimed_ts_sec is not None and obs_ts_ms <= self.aimed_ts_sec * 1000:
            if self.last_pre_sched_obs_ts_ms is None or obs_ts_ms >= self.last_pre_sched_obs_ts_ms:
                self.last_pre_sched_obs_ts_ms = obs_ts_ms
                self.last_pre_sched_pred_sec = pred_sec

        self.ever_canceled = self.ever_canceled or is_canceled
        self.ever_no_boarding = self.ever_no_boarding or no_boarding
        self.ever_no_alighting = self.ever_no_alighting or no_alighting
        self.ever_extra_call = self.ever_extra_call or extra_call

        if platform_swapped is not None:
            if self.ever_platform_changed is None:
                self.ever_platform_changed = bool(platform_swapped)
            else:
                self.ever_platform_changed = self.ever_platform_changed or bool(platform_swapped)
        elif self.platform_aimed is not None and platform_expected is not None:
            changed = platform_expected.strip().upper() != self.platform_aimed.strip().upper()
            if self.ever_platform_changed is None:
                self.ever_platform_changed = changed
            else:
                self.ever_platform_changed = self.ever_platform_changed or changed

        sig = (
            pred_sec,
            actual_sec,
            trip_schedule_rel,
            stop_schedule_rel,
            is_canceled,
            no_boarding,
            no_alighting,
            platform_expected,
        )
        if sig != self._last_sig:
            self.n_updates += 1
            self._last_sig = sig

        if obs_ts_ms >= self.last_obs_ts_ms:
            self.last_obs_ts_ms = obs_ts_ms
            self.last_pred_sec = pred_sec
            self.delay_mod60_sec = None if pred_sec is None else compute_delay_mod60_sec(pred_sec)
            self.trip_schedule_rel = trip_schedule_rel
            self.stop_schedule_rel_last = stop_schedule_rel
            self.final_canceled = is_canceled
            if platform_expected is not None:
                self.platform_expected_last = platform_expected

    def to_row(self, *, cutoff_ts_sec: int, final_lag_sec: int) -> dict[str, Any]:
        ref_ts_sec = max(
            t for t in (self.aimed_ts_sec, self.expected_ts_sec) if t is not None
        ) if (self.aimed_ts_sec is not None or self.expected_ts_sec is not None) else None
        is_final = (self.actual_sec is not None) or (
            ref_ts_sec is not None and cutoff_ts_sec >= ref_ts_sec + final_lag_sec
        )
        return {
            "license_tag": self.license_tag,
            "feed_id": self.feed_id,
            "dt": self.dt,
            "journey_uid": self.journey_uid,
            "raw_trip_id": self.raw_trip_id,
            "operator_uid": self.operator_uid,
            "agency_name_raw": self.agency_name_raw,
            "service_class": self.service_class,
            "line_token": self.line_token,
            "stop_id_raw": self.stop_id_raw,
            "stop_id_norm": self.stop_id_norm,
            "stop_sequence": self.stop_sequence,
            "event_kind": self.event_kind,
            "level_tag": self.level_tag,
            "aimed_ts_sec": self.aimed_ts_sec,
            "expected_ts_sec": self.expected_ts_sec,
            "first_obs_ts_ms": self.first_obs_ts_ms,
            "first_pred_sec": self.first_pred_sec,
            "last_pre_sched_obs_ts_ms": self.last_pre_sched_obs_ts_ms,
            "last_pre_sched_pred_sec": self.last_pre_sched_pred_sec,
            "last_obs_ts_ms": self.last_obs_ts_ms,
            "last_pred_sec": self.last_pred_sec,
            "actual_sec": self.actual_sec,
            "delay_mod60_sec": self.delay_mod60_sec,
            "is_sub_minute": self.is_sub_minute,
            "min_pred_sec": self.min_pred_sec,
            "max_pred_sec": self.max_pred_sec,
            "n_updates": self.n_updates,
            "n_frames_seen": self.n_frames_seen,
            "is_final": bool(is_final),
            "trip_schedule_rel": self.trip_schedule_rel,
            "stop_schedule_rel_last": self.stop_schedule_rel_last,
            "ever_canceled": self.ever_canceled,
            "final_canceled": self.final_canceled,
            "ever_no_boarding": self.ever_no_boarding,
            "ever_no_alighting": self.ever_no_alighting,
            "ever_extra_call": self.ever_extra_call,
            "platform_aimed": self.platform_aimed,
            "platform_expected_last": self.platform_expected_last,
            "ever_platform_changed": self.ever_platform_changed,
        }


def _record_obs(
    states: dict[tuple[str, int, str], _OutcomeState],
    *,
    license_tag: str,
    feed_id: str,
    dt: str,
    journey_uid: str,
    raw_trip_id: str | None,
    operator_uid: str,
    agency_name_raw: str | None,
    service_class: str,
    line_token: str | None,
    stop_id_raw: str,
    stop_id_norm: str,
    stop_sequence: int,
    event_kind: str,
    level_tag: str,
    obs_ts_ms: int,
    aimed_ts_sec: int | None,
    expected_ts_sec: int | None,
    pred_sec: int | None,
    actual_sec: int | None,
    trip_schedule_rel: str,
    stop_schedule_rel: str,
    is_canceled: bool,
    no_boarding: bool,
    no_alighting: bool,
    extra_call: bool,
    platform_aimed: str | None,
    platform_expected: str | None,
    platform_swapped: bool | None,
) -> None:
    key = (journey_uid, int(stop_sequence), event_kind)
    st = states.get(key)
    if st is None:
        init_swap: bool | None = None
        if platform_swapped is not None:
            init_swap = bool(platform_swapped)
        elif platform_aimed is not None and platform_expected is not None:
            init_swap = platform_expected.strip().upper() != platform_aimed.strip().upper()
        pre_ts = obs_ts_ms if (aimed_ts_sec is not None and obs_ts_ms <= aimed_ts_sec * 1000) else None
        pre_pred = pred_sec if pre_ts is not None else None
        sig = (
            pred_sec,
            actual_sec,
            trip_schedule_rel,
            stop_schedule_rel,
            is_canceled,
            no_boarding,
            no_alighting,
            platform_expected,
        )
        states[key] = _OutcomeState(
            license_tag=license_tag,
            feed_id=feed_id,
            dt=dt,
            journey_uid=journey_uid,
            raw_trip_id=raw_trip_id,
            operator_uid=operator_uid,
            agency_name_raw=agency_name_raw,
            service_class=service_class,
            line_token=line_token,
            stop_id_raw=stop_id_raw,
            stop_id_norm=stop_id_norm,
            stop_sequence=int(stop_sequence),
            event_kind=event_kind,
            level_tag=level_tag,
            aimed_ts_sec=aimed_ts_sec,
            expected_ts_sec=expected_ts_sec,
            first_obs_ts_ms=obs_ts_ms,
            first_pred_sec=pred_sec,
            last_pre_sched_obs_ts_ms=pre_ts,
            last_pre_sched_pred_sec=pre_pred,
            last_obs_ts_ms=obs_ts_ms,
            last_pred_sec=pred_sec,
            actual_sec=actual_sec,
            delay_mod60_sec=None if pred_sec is None else compute_delay_mod60_sec(pred_sec),
            is_sub_minute=(pred_sec is not None and pred_sec % 60 != 0),
            min_pred_sec=pred_sec,
            max_pred_sec=pred_sec,
            n_updates=1,
            n_frames_seen=1,
            trip_schedule_rel=trip_schedule_rel,
            stop_schedule_rel_last=stop_schedule_rel,
            ever_canceled=is_canceled,
            final_canceled=is_canceled,
            ever_no_boarding=no_boarding,
            ever_no_alighting=no_alighting,
            ever_extra_call=extra_call,
            platform_aimed=platform_aimed,
            platform_expected_last=platform_expected,
            ever_platform_changed=init_swap,
            _last_sig=sig,
        )
        return
    st.update(
        obs_ts_ms=obs_ts_ms,
        aimed_ts_sec=aimed_ts_sec,
        expected_ts_sec=expected_ts_sec,
        pred_sec=pred_sec,
        actual_sec=actual_sec,
        trip_schedule_rel=trip_schedule_rel,
        stop_schedule_rel=stop_schedule_rel,
        is_canceled=is_canceled,
        no_boarding=no_boarding,
        no_alighting=no_alighting,
        extra_call=extra_call,
        platform_aimed=platform_aimed,
        platform_expected=platform_expected,
        platform_swapped=platform_swapped,
    )


def _trip_rel_label(val: int) -> str:
    if val == TRIP_REL_ADDED:
        return "added"
    if val == TRIP_REL_UNSCHEDULED:
        return "unscheduled"
    if val == TRIP_REL_CANCELED:
        return "canceled"
    return "scheduled"


def _stop_rel_label(val: int) -> str:
    if val == STOP_REL_SKIPPED:
        return "skipped"
    if val == STOP_REL_NO_DATA:
        return "no_data"
    return "scheduled"


def _read_sidecar_ts_sec(frame_path: Path) -> int | None:
    meta_path = Path(str(frame_path) + ".meta.json")
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val = meta.get("captured_ts_sec")
        if val is None:
            val = meta.get("captured_ts")
        if val is not None:
            return int(val)
    except Exception:
        return None
    return None


def _frame_sort_ts(frame_path: Path) -> int:
    sidecar_ts = _read_sidecar_ts_sec(frame_path)
    if sidecar_ts is not None:
        return sidecar_ts
    m = _NEW_FRAME_TS_RE.match(frame_path.name)
    if m:
        return int(m.group(1))
    return int(frame_path.stat().st_mtime)


def _frame_format(frame_path: Path) -> str | None:
    low = frame_path.name.lower()
    if low.endswith((".pb.zst", ".pb.gz", ".pb")):
        return "pb"
    if low.endswith((".xml.zst", ".xml.gz", ".xml")):
        return "xml"
    return None


def discover_bronze_day_frames(
    bronze_root: Path,
    *,
    license_tag: str,
    feed_id: str,
    dt: str,
) -> list[tuple[int, Path]]:
    """Discover and chronologically sort Bronze frames for `(license_tag, feed_id, dt)`.

    Refuses symlinks and enforces resolved path containment inside `day_dir` so
    links cannot pull `commercial_gated` or host files into an open lane.
    """
    day_dir = bronze_root / license_prefix(license_tag) / f"feed={feed_id}" / f"dt={dt}"
    if not day_dir.is_dir() or day_dir.is_symlink():
        return []
    day_resolved = day_dir.resolve()
    frames: list[tuple[int, Path]] = []
    for root, dirs, files in os.walk(day_dir, followlinks=False):
        root_p = Path(root)
        dirs[:] = [d for d in sorted(dirs) if not (root_p / d).is_symlink()]
        for fname in sorted(files):
            if fname.endswith((".meta.json", ".tmp", ".lock")) or fname.startswith("."):
                continue
            p = root_p / fname
            if p.is_symlink() or not p.is_file():
                continue
            if _frame_format(p) is None:
                continue
            if not p.resolve().is_relative_to(day_resolved):
                continue
            frames.append((_frame_sort_ts(p), p))
    frames.sort(key=lambda item: (item[0], str(item[1])))
    return frames


def _ingest_pb_frame(
    raw_pb: bytes,
    *,
    states: dict[tuple[str, int, str], _OutcomeState],
    license_tag: str,
    feed_id: str,
    dt: str,
    fallback_ts_sec: int,
    static_idx: StaticGtfsIndex | None,
) -> int:
    feed = decode_feed_message(raw_pb)
    frame_ts_sec = feed.header_timestamp or fallback_ts_sec
    obs_ts_ms = int(frame_ts_sec) * 1000
    for tu in feed.trip_updates:
        raw_tid = tu.trip_id or tu.entity_id
        tinfo = static_idx.trips.get(raw_tid) if static_idx and raw_tid else None
        agency_id = tinfo.agency_id if tinfo else "unknown"
        agency_name = tinfo.agency_name if tinfo else None
        service_class = tinfo.service_class if tinfo else "UNK"
        line_token = (tinfo.line_token if tinfo else None) or (tu.route_id or None)
        operator_uid = make_operator_uid(feed_id, agency_id)
        trip_rel = _trip_rel_label(tu.schedule_relationship)
        trip_canceled = tu.schedule_relationship == TRIP_REL_CANCELED
        j_uid = f"{feed_id}:{raw_tid}:{tu.start_date or dt}"
        for stu in tu.stop_time_updates:
            stop_rel = _stop_rel_label(stu.schedule_relationship)
            is_no_data = stu.schedule_relationship == STOP_REL_NO_DATA
            is_canceled = trip_canceled or (stu.schedule_relationship == STOP_REL_SKIPPED)
            platform_aimed = (
                static_idx.stop_platforms.get(stu.stop_id)
                if static_idx and stu.stop_id
                else None
            )
            lvl = normalize_level_tag(None)
            events: list[tuple[str, int | None, int | None]] = []
            if stu.arr_delay_sec is not None or stu.arr_time_sec is not None:
                events.append(("arr", stu.arr_delay_sec, stu.arr_time_sec))
            if stu.dep_delay_sec is not None or stu.dep_time_sec is not None:
                events.append(("dep", stu.dep_delay_sec, stu.dep_time_sec))
            if not events:
                events.append(("dep", None, None))
            for ev_kind, delay_sec, exp_ts_sec in events:
                pred_sec = None if is_no_data else delay_sec
                aimed_sec = (
                    int(exp_ts_sec) - int(delay_sec)
                    if (exp_ts_sec is not None and delay_sec is not None and not is_no_data)
                    else None
                )
                _record_obs(
                    states,
                    license_tag=license_tag,
                    feed_id=feed_id,
                    dt=dt,
                    journey_uid=j_uid,
                    raw_trip_id=raw_tid or None,
                    operator_uid=operator_uid,
                    agency_name_raw=agency_name,
                    service_class=service_class,
                    line_token=line_token,
                    stop_id_raw=stu.stop_id,
                    stop_id_norm=stu.stop_id,
                    stop_sequence=stu.stop_sequence,
                    event_kind=ev_kind,
                    level_tag=lvl,
                    obs_ts_ms=obs_ts_ms,
                    aimed_ts_sec=aimed_sec,
                    expected_ts_sec=None if is_no_data else exp_ts_sec,
                    pred_sec=pred_sec,
                    actual_sec=None,
                    trip_schedule_rel=trip_rel,
                    stop_schedule_rel=stop_rel,
                    is_canceled=is_canceled,
                    no_boarding=False,
                    no_alighting=False,
                    extra_call=False,
                    platform_aimed=platform_aimed,
                    platform_expected=None,
                    platform_swapped=None,
                )
    return obs_ts_ms


def _ingest_siri_frame(
    raw_xml: bytes,
    *,
    states: dict[tuple[str, int, str], _OutcomeState],
    license_tag: str,
    feed_id: str,
    dt: str,
    fallback_ts_sec: int,
    static_idx: StaticGtfsIndex | None,
) -> int:
    resp_ts_ms, calls = parse_siri_et_calls(raw_xml, frame_ts_sec=fallback_ts_sec)
    for rec in calls:
        op_ref = rec.operator_ref or "unknown"
        operator_uid = make_operator_uid(feed_id, op_ref)
        service_class = _infer_service_class(rec.product_category, rec.line_ref)
        trip_rel = "canceled" if rec.trip_canceled else "scheduled"
        stop_canceled = (
            rec.trip_canceled
            or rec.call_canceled
            or (rec.no_boarding and rec.no_alighting)
        )
        stop_rel = "skipped" if stop_canceled else "scheduled"
        platform_aimed = (
            static_idx.stop_platforms.get(rec.stop_point_norm)
            or static_idx.stop_platforms.get(rec.stop_point_ref)
            if static_idx
            else None
        )
        j_uid = f"{feed_id}:{rec.journey_ref}"
        lvl = normalize_level_tag(None)

        emitted = False
        if rec.aimed_arr_ms is not None or rec.expected_arr_ms is not None:
            emitted = True
            pred_sec = (
                None
                if stop_canceled
                else (
                    int(round((rec.expected_arr_ms - rec.aimed_arr_ms) / 1000.0))
                    if (rec.aimed_arr_ms is not None and rec.expected_arr_ms is not None)
                    else None
                )
            )
            _record_obs(
                states,
                license_tag=license_tag,
                feed_id=feed_id,
                dt=dt,
                journey_uid=j_uid,
                raw_trip_id=rec.journey_ref or None,
                operator_uid=operator_uid,
                agency_name_raw=op_ref if op_ref != "unknown" else None,
                service_class=service_class,
                line_token=rec.line_ref or None,
                stop_id_raw=rec.stop_point_ref,
                stop_id_norm=rec.stop_point_norm,
                stop_sequence=rec.stop_sequence,
                event_kind="arr",
                level_tag=lvl,
                obs_ts_ms=resp_ts_ms,
                aimed_ts_sec=None if rec.aimed_arr_ms is None else rec.aimed_arr_ms // 1000,
                expected_ts_sec=None if rec.expected_arr_ms is None else rec.expected_arr_ms // 1000,
                pred_sec=pred_sec,
                actual_sec=None,
                trip_schedule_rel=trip_rel,
                stop_schedule_rel=stop_rel,
                is_canceled=stop_canceled,
                no_boarding=rec.no_boarding,
                no_alighting=rec.no_alighting,
                extra_call=rec.extra_call,
                platform_aimed=platform_aimed,
                platform_expected=rec.arr_platform,
                platform_swapped=rec.arr_platform_swapped if rec.arr_platform_swapped else None,
            )
        if rec.aimed_dep_ms is not None or rec.expected_dep_ms is not None or not emitted:
            pred_sec = (
                None
                if stop_canceled
                else (
                    int(round((rec.expected_dep_ms - rec.aimed_dep_ms) / 1000.0))
                    if (rec.aimed_dep_ms is not None and rec.expected_dep_ms is not None)
                    else None
                )
            )
            _record_obs(
                states,
                license_tag=license_tag,
                feed_id=feed_id,
                dt=dt,
                journey_uid=j_uid,
                raw_trip_id=rec.journey_ref or None,
                operator_uid=operator_uid,
                agency_name_raw=op_ref if op_ref != "unknown" else None,
                service_class=service_class,
                line_token=rec.line_ref or None,
                stop_id_raw=rec.stop_point_ref,
                stop_id_norm=rec.stop_point_norm,
                stop_sequence=rec.stop_sequence,
                event_kind="dep",
                level_tag=lvl,
                obs_ts_ms=resp_ts_ms,
                aimed_ts_sec=None if rec.aimed_dep_ms is None else rec.aimed_dep_ms // 1000,
                expected_ts_sec=None if rec.expected_dep_ms is None else rec.expected_dep_ms // 1000,
                pred_sec=pred_sec,
                actual_sec=None,
                trip_schedule_rel=trip_rel,
                stop_schedule_rel=stop_rel,
                is_canceled=stop_canceled,
                no_boarding=rec.no_boarding,
                no_alighting=rec.no_alighting,
                extra_call=rec.extra_call,
                platform_aimed=platform_aimed,
                platform_expected=rec.dep_platform,
                platform_swapped=rec.dep_platform_swapped if rec.dep_platform_swapped else None,
            )
    return resp_ts_ms


def compact_bronze_day(
    *,
    bronze_root: Path,
    out_dir: Path,
    license_tag: str,
    feed_id: str,
    dt: str,
    static_sources: Sequence[StaticSourceSpec] = (),
    final_lag_sec: int = DEFAULT_FINAL_LAG_SEC,
    cutoff_ts_sec: int | None = None,
    allow_commercial_gated: bool = False,
    max_frames: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compact one day of Bronze frames into `gold_daily/v2/.../{stop_outcomes.parquet,manifest.json}`."""
    lic = _check_license_allowed(license_tag, allow_commercial_gated=allow_commercial_gated)
    feed = _validate_segment(feed_id, name="feed_id")
    dt_norm = _validate_dt(dt)
    if final_lag_sec < 0:
        raise ValueError(f"final_lag_sec must be >= 0, got {final_lag_sec}")

    static_idx = (
        StaticGtfsIndex.from_archives(static_sources, target_license=lic)
        if static_sources
        else None
    )
    frames = discover_bronze_day_frames(
        Path(bronze_root), license_tag=lic, feed_id=feed, dt=dt_norm
    )
    if max_frames is not None and max_frames > 0:
        frames = frames[:max_frames]

    states: dict[tuple[str, int, str], _OutcomeState] = {}
    errors: list[str] = []
    processed = 0
    first_ts_ms: int | None = None
    last_ts_ms: int | None = None

    for sort_ts, fpath in frames:
        fmt = _frame_format(fpath)
        try:
            raw = decompress_frame(fpath)
            if fmt == "pb":
                ts_ms = _ingest_pb_frame(
                    raw,
                    states=states,
                    license_tag=lic,
                    feed_id=feed,
                    dt=dt_norm,
                    fallback_ts_sec=sort_ts,
                    static_idx=static_idx,
                )
            elif fmt == "xml":
                ts_ms = _ingest_siri_frame(
                    raw,
                    states=states,
                    license_tag=lic,
                    feed_id=feed,
                    dt=dt_norm,
                    fallback_ts_sec=sort_ts,
                    static_idx=static_idx,
                )
            else:
                continue
        except Exception as exc:
            errors.append(f"{fpath.name}:{type(exc).__name__}:{exc}")
            continue
        processed += 1
        first_ts_ms = ts_ms if first_ts_ms is None else min(first_ts_ms, ts_ms)
        last_ts_ms = ts_ms if last_ts_ms is None else max(last_ts_ms, ts_ms)

    resolved_cutoff = int(
        cutoff_ts_sec
        if cutoff_ts_sec is not None
        else ((last_ts_ms // 1000) if last_ts_ms is not None else int(time.time()))
    )
    rows = [
        states[k].to_row(cutoff_ts_sec=resolved_cutoff, final_lag_sec=final_lag_sec)
        for k in sorted(states.keys())
    ]

    dest_dir = Path(out_dir) / "gold_daily" / "v2" / license_prefix(lic) / f"feed={feed}" / f"dt={dt_norm}"
    parquet_path = dest_dir / "stop_outcomes.parquet"
    manifest_path = dest_dir / "manifest.json"

    n_final = sum(1 for r in rows if r["is_final"])
    n_canceled = sum(1 for r in rows if r["final_canceled"])
    n_plat_chg = sum(1 for r in rows if r["ever_platform_changed"] is True)
    n_arr = sum(1 for r in rows if r["event_kind"] == "arr")
    n_dep = sum(1 for r in rows if r["event_kind"] == "dep")

    manifest: dict[str, Any] = {
        "schema_version": GOLD_SCHEMA_VERSION,
        "license_tag": lic,
        "feed_id": feed,
        "dt": dt_norm,
        "n_frames_discovered": len(frames),
        "n_frames_processed": processed,
        "n_frames_skipped_errors": len(errors),
        "n_rows": len(rows),
        "n_arr_rows": n_arr,
        "n_dep_rows": n_dep,
        "n_final_rows": n_final,
        "n_canceled_rows": n_canceled,
        "n_platform_changed_rows": n_plat_chg,
        "first_frame_ts_ms": first_ts_ms,
        "last_frame_ts_ms": last_ts_ms,
        "cutoff_ts_sec": resolved_cutoff,
        "final_lag_sec": int(final_lag_sec),
        "parquet_path": str(parquet_path),
        "parquet_bytes": 0,
        "parquet_sha256": None,
        "static_sources": static_idx.sources_meta if static_idx else [],
        "errors": errors,
        "dry_run": bool(dry_run),
    }

    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(rows, schema=GOLD_STOP_OUTCOME_SCHEMA)
        tmp_pq = parquet_path.with_suffix(".parquet.tmp")
        pq.write_table(
            table,
            tmp_pq,
            compression="zstd",
            compression_level=3,
            use_dictionary=True,
        )
        tmp_pq.replace(parquet_path)
        manifest["parquet_bytes"] = parquet_path.stat().st_size
        manifest["parquet_sha256"] = _sha256_file(parquet_path)

        tmp_mf = manifest_path.with_suffix(".json.tmp")
        tmp_mf.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_mf.replace(manifest_path)

    return manifest


def _parse_static_source(raw: str) -> StaticSourceSpec:
    if ":" not in raw:
        raise argparse.ArgumentTypeError(
            f"Expected <license_tag>:<path> for --static-source, got {raw!r}"
        )
    tag, path_str = raw.split(":", 1)
    return StaticSourceSpec(license_tag=validate_license_tag(tag), path=Path(path_str))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3b daily Bronze -> gold_daily/v2 compactor")
    p.add_argument("--bronze-dir", type=Path, required=True, help="Root bronze/ directory")
    p.add_argument("--out-dir", type=Path, required=True, help="Output root for gold_daily/v2/")
    p.add_argument("--license", dest="license_tag", required=True, help="License tag (e.g. cc_by_4)")
    p.add_argument("--feed", dest="feed_id", required=True, help="Feed id (e.g. siri_hasaname)")
    p.add_argument("--dt", required=True, help="UTC partition date YYYY-MM-DD")
    p.add_argument(
        "--static-source",
        action="append",
        default=[],
        type=_parse_static_source,
        help="Static GTFS archive as <license_tag>:<path> (repeatable; .zip or .zip.zst)",
    )
    p.add_argument(
        "--final-lag-sec",
        type=int,
        default=DEFAULT_FINAL_LAG_SEC,
        help="Seconds past max(aimed, expected) before marking is_final=true (default 7200)",
    )
    p.add_argument("--cutoff-ts", type=int, default=None, help="Override UTC cutoff epoch seconds")
    p.add_argument("--max-frames", type=int, default=None, help="Optional cap on frames replayed")
    p.add_argument("--allow-commercial-gated", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest = compact_bronze_day(
        bronze_root=args.bronze_dir,
        out_dir=args.out_dir,
        license_tag=args.license_tag,
        feed_id=args.feed_id,
        dt=args.dt,
        static_sources=args.static_source,
        final_lag_sec=args.final_lag_sec,
        cutoff_ts_sec=args.cutoff_ts,
        allow_commercial_gated=args.allow_commercial_gated,
        max_frames=args.max_frames,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["n_frames_skipped_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
