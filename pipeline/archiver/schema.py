"""Schema, identity (`journey_uid` v2), lineage, and clique stop clustering.

Reuses core identity and complete-linkage clustering concepts from
`pipeline/phase05/audit_journey_uid_rollover.py`:
  - `journey_uid` v2 hashes ONLY structural fields (NO `round_to_2min` inside hash).
  - Temporal matching uses numeric `±120s` range tolerance with
    `planned_dest_arr_ts_ms` and `stop_count` tie-breakers.
  - `operator_uid` is canonically namespaced as `f"{feed}:{agency_id}"`.
  - `stop_clusters` uses greedy complete-linkage clique clustering (`<= 150.0m`)
    partitioned by `level_tag` (`oben` / `tief` / `surface`) — never union-find.
  - Strict license-tag validation keeping `commercial_gated` isolated.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

import pyarrow as pa

EARTH_R_M = 6_371_000.0
DEFAULT_CLUSTER_RADIUS_M = 150.0
DEFAULT_TIME_TOL_SEC = 120

OPEN_LICENSE_TAGS: frozenset[str] = frozenset({"cc0", "cc_by_sa_4", "cc_by_4", "odbl_1"})
COMMERCIAL_GATED_TAG = "commercial_gated"
LICENSE_TAGS: frozenset[str] = OPEN_LICENSE_TAGS | {COMMERCIAL_GATED_TAG}

VALID_LEVEL_TAGS: frozenset[str] = frozenset({"oben", "tief", "surface"})


class SplitRole(str, Enum):
    """Lineage role for wing-trains (Fluegelung), merges, replacements, and short-turns."""

    NONE = "none"
    SPLIT_CHILD = "split_child"
    MERGE_CHILD = "merge_child"
    REPLACEMENT = "replacement"
    SHORT_TURN_TRUNCATION = "short_turn_truncation"


@dataclass(frozen=True)
class LineageInfo:
    """Optional lineage metadata attached to a journey observation."""

    split_role: SplitRole = SplitRole.NONE
    lineage_parent_uid: str | None = None
    split_group_id: str | None = None


@dataclass(frozen=True)
class JourneyKey:
    """Structural + numeric timing descriptor for `journey_uid` v2 resolution.

    Note: `planned_origin_dep_sec` and `planned_dest_arr_ts_ms` are NEVER rounded
    and NEVER hashed into the base `journey_uid`. They are used solely for
    numeric `±120s` range matching and deterministic tie-breaking.
    """

    operator_uid: str
    service_class: str
    line_token: str
    origin_cluster_id: str
    dest_cluster_id: str
    service_date: str
    planned_origin_dep_sec: int
    planned_dest_arr_ts_ms: int | None = None
    stop_count: int | None = None
    raw_trip_id: str = ""
    disambig: str = ""

    @property
    def base_uid(self) -> str:
        return compute_journey_uid_base(
            operator_uid=self.operator_uid,
            service_class=self.service_class,
            line_token=self.line_token,
            origin_cluster_id=self.origin_cluster_id,
            dest_cluster_id=self.dest_cluster_id,
            service_date=self.service_date,
            disambig=self.disambig,
        )


@dataclass(frozen=True)
class StopPoint:
    """Single stop/platform point fed into clique clustering."""

    stop_id: str
    stop_name: str
    lat: float
    lon: float
    level_tag: str | None = None
    ifopt_id: str | None = None


@dataclass(frozen=True)
class ClusterResult:
    """Output and diameter audit of `build_stop_clusters`."""

    stop_to_cluster: dict[str, str]
    cluster_to_stops: dict[str, list[str]]
    cluster_level: dict[str, str]
    radius_m: float
    max_diameter_m: float
    n_points: int
    n_clusters: int
    singletons: int
    chained_diam_gt_r: int
    by_level: dict[str, dict[str, float | int]]


# Strict PyArrow schema for Silver hourly delta-encoded `rt_deltas` Parquet (zstd-3).
# 18 columns matching Rust `rtr-archive::SilverRecord` (17 canonical + nullable `source_id`).
SILVER_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("pred_sec", pa.int32(), nullable=True),
        pa.field("actual_sec", pa.int32(), nullable=True),
        pa.field("delay_mod60_sec", pa.int8(), nullable=True),
        pa.field("obs_age_sec", pa.int32(), nullable=False),
        pa.field("is_no_data", pa.bool_(), nullable=False),
        pa.field("journey_uid", pa.string(), nullable=False),
        pa.field("operator_uid", pa.string(), nullable=False),
        pa.field("split_role", pa.string(), nullable=False),
        pa.field("lineage_parent_uid", pa.string(), nullable=True),
        pa.field("split_group_id", pa.string(), nullable=True),
        pa.field("level_tag", pa.string(), nullable=False),
        pa.field("stop_cluster_id", pa.string(), nullable=False),
        pa.field("ifopt_id", pa.string(), nullable=True),
        pa.field("license_tag", pa.string(), nullable=False),
        pa.field("source_frame_ts_ms", pa.int64(), nullable=False),
        pa.field("stop_sequence", pa.int32(), nullable=False),
        pa.field("event_kind", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=True),
    ]
)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = rlat2 - rlat1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2.0) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_R_M * math.asin(min(1.0, math.sqrt(a)))


def _sha16(parts: Sequence[str]) -> str:
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def validate_license_tag(license_tag: str) -> str:
    """Validate and normalize a license tag. Rejects unknown tags."""
    tag = (license_tag or "").strip().lower()
    if tag not in LICENSE_TAGS:
        raise ValueError(
            f"Unsupported license_tag {license_tag!r}; expected one of {sorted(LICENSE_TAGS)}"
        )
    return tag


def license_prefix(license_tag: str) -> str:
    """Return the Hive partition prefix `license=<tag>` for a validated license tag."""
    return f"license={validate_license_tag(license_tag)}"


def make_operator_uid(feed: str, agency_id: str | None) -> str:
    """Build canonical namespaced `operator_uid` as `f\"{feed}:{agency_id}\"`."""
    feed_norm = (feed or "").strip().lower()
    if not feed_norm or ":" in feed_norm:
        raise ValueError(f"Invalid feed identifier for operator_uid: {feed!r}")
    agency_norm = (agency_id or "").strip() or "unknown"
    return f"{feed_norm}:{agency_norm}"


def compute_delay_mod60_sec(delay_sec: int | None) -> int | None:
    """Return signed-safe modulo-60 residual delay in `[0, 59]` as `int8`-compatible int."""
    if delay_sec is None:
        return None
    return int(delay_sec) % 60


def norm_line_token(route_short: str | None, train_cat: str | None = None) -> str:
    raw = (route_short or train_cat or "").strip().upper()
    return re.sub(r"\s+", "", raw)


def normalize_level_tag(stop_name: str | None, explicit_level: str | None = None) -> str:
    """Normalize station vertical level tag into `oben`, `tief`, or `surface`."""
    if explicit_level:
        lv = explicit_level.strip().lower()
        if lv in VALID_LEVEL_TAGS:
            return lv
        if "tief" in lv or lv in {"underground", "subsurface", "-1", "-2", "u"}:
            return "tief"
        if "oben" in lv or lv in {"upper", "elevated", "1", "2"}:
            return "oben"
    name = (stop_name or "").strip().lower()
    if re.search(r"\b\(?\s*tief\s*\)?\b", name) or "untergrund" in name or name.startswith("u-bahn"):
        return "tief"
    if re.search(r"\b\(?\s*oben\s*\)?\b", name) or "hochbahn" in name:
        return "oben"
    return "surface"


def compute_journey_uid_base(
    *,
    operator_uid: str,
    service_class: str,
    line_token: str,
    origin_cluster_id: str,
    dest_cluster_id: str,
    service_date: str,
    disambig: str = "",
) -> str:
    """Deterministic `journey_uid` v2 base hash.

    Intentionally excludes any `round_to_2min` or raw departure/arrival timestamp
    so minor schedule jitter (`±1s` .. `±120s`) never flips the hash.
    """
    if ":" not in operator_uid:
        raise ValueError(f"operator_uid must be namespaced 'feed:agency_id', got {operator_uid!r}")
    parts = (
        "jv2",
        operator_uid.strip(),
        (service_class or "").strip().upper(),
        norm_line_token(line_token),
        (origin_cluster_id or "").strip(),
        (dest_cluster_id or "").strip(),
        (service_date or "").strip(),
        (disambig or "").strip(),
    )
    return f"jv2_{_sha16(parts)}"


def match_journey_uid_v2(
    query: JourneyKey,
    candidates: Sequence[JourneyKey],
    *,
    tol_sec: int = DEFAULT_TIME_TOL_SEC,
) -> tuple[str | None, JourneyKey | None]:
    """Match `query` against `candidates` using numeric `±tol_sec` tolerance.

    No `round_to_2min` bucketing is performed. Matching steps:
      1. Exact match on structural key (`operator_uid`, `service_class`,
         `line_token`, `origin_cluster_id`, `dest_cluster_id`, `service_date`).
      2. Numeric filter `abs(cand.planned_origin_dep_sec - query.planned_origin_dep_sec) <= tol_sec`.
      3. Deterministic tie-breaker:
         - `planned_dest_arr_ts_ms` absolute delta (when both present)
         - `stop_count` absolute delta (when both present)
         - `planned_origin_dep_sec` absolute delta
         - lexicographic `raw_trip_id`
    """
    q_line = norm_line_token(query.line_token)
    q_cls = (query.service_class or "").strip().upper()
    matches: list[tuple[tuple[int, int, int, int, int, str], JourneyKey]] = []

    for cand in candidates:
        if cand.operator_uid != query.operator_uid:
            continue
        if (cand.service_class or "").strip().upper() != q_cls:
            continue
        if norm_line_token(cand.line_token) != q_line:
            continue
        if cand.origin_cluster_id != query.origin_cluster_id:
            continue
        if cand.dest_cluster_id != query.dest_cluster_id:
            continue
        if cand.service_date != query.service_date:
            continue
        dep_diff = abs(int(cand.planned_origin_dep_sec) - int(query.planned_origin_dep_sec))
        if dep_diff > tol_sec:
            continue

        if query.planned_dest_arr_ts_ms is not None and cand.planned_dest_arr_ts_ms is not None:
            dest_missing = 0
            dest_diff = abs(int(cand.planned_dest_arr_ts_ms) - int(query.planned_dest_arr_ts_ms))
        else:
            dest_missing = 1
            dest_diff = 0

        if query.stop_count is not None and cand.stop_count is not None:
            sc_missing = 0
            sc_diff = abs(int(cand.stop_count) - int(query.stop_count))
        else:
            sc_missing = 1
            sc_diff = 0

        rank = (dest_missing, dest_diff, sc_missing, sc_diff, dep_diff, cand.raw_trip_id)
        matches.append((rank, cand))

    if not matches:
        return None, None
    matches.sort(key=lambda item: item[0])
    winner = matches[0][1]
    return winner.base_uid, winner


def _build_level_cliques(
    pts: list[tuple[str, str, float, float]],
    level_tag: str,
    radius_m: float,
) -> tuple[dict[str, str], dict[str, list[str]], float, int]:
    """Greedy complete-linkage clique clustering within a single `level_tag`.

    Every member added to a cluster must satisfy `haversine_m(new, m) <= radius_m`
    for ALL existing members `m` — guaranteeing cluster diameter `<= radius_m`
    with zero transitive chaining.
    """
    ordered = sorted(pts, key=lambda x: (x[1], x[0]))
    grid_lat_deg = max(radius_m, 10.0) / 111_000.0 * 1.6
    # Scale longitude cell width for the highest-latitude point so east-west neighbors
    # within `radius_m` are always in the 3x3 cell neighborhood (e.g. >51.3°N in DE).
    min_cos_lat = min(
        (max(math.cos(math.radians(p[2])), 1e-3) for p in ordered),
        default=1.0,
    )
    grid_lon_deg = grid_lat_deg / min_cos_lat
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    members: list[list[int]] = []

    for i, (_sid, _nm, lat, lon) in enumerate(ordered):
        gx = int(math.floor(lat / grid_lat_deg))
        gy = int(math.floor(lon / grid_lon_deg))
        placed = False
        seen_c: set[int] = set()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cid in grid.get((gx + dx, gy + dy), ()):
                    if cid in seen_c:
                        continue
                    seen_c.add(cid)
                    if all(
                        haversine_m(lat, lon, ordered[m][2], ordered[m][3]) <= radius_m
                        for m in members[cid]
                    ):
                        members[cid].append(i)
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            cid = len(members)
            members.append([i])
            grid[(gx, gy)].append(cid)

    stop_to_cluster: dict[str, str] = {}
    cluster_to_stops: dict[str, list[str]] = {}
    max_diam = 0.0
    chained = 0

    for grp in members:
        sids = sorted(ordered[idx][0] for idx in grp)
        cid_str = f"sc_{level_tag}_{_sha16(sids)}"
        cluster_to_stops[cid_str] = sids
        for sid in sids:
            stop_to_cluster[sid] = cid_str
        if len(grp) >= 2:
            grp_max = 0.0
            for a in range(len(grp)):
                la, loa = ordered[grp[a]][2], ordered[grp[a]][3]
                for b in range(a + 1, len(grp)):
                    d = haversine_m(la, loa, ordered[grp[b]][2], ordered[grp[b]][3])
                    if d > grp_max:
                        grp_max = d
            if grp_max > radius_m + 1e-6:
                chained += 1
            if grp_max > max_diam:
                max_diam = grp_max

    return stop_to_cluster, cluster_to_stops, max_diam, chained


def build_stop_clusters(
    stops: Iterable[StopPoint],
    *,
    radius_m: float = DEFAULT_CLUSTER_RADIUS_M,
) -> ClusterResult:
    """Build complete-linkage clique stop clusters partitioned by `level_tag`.

    Guarantees:
      - Points with different `level_tag` (`oben` / `tief` / `surface`) are NEVER clustered together.
      - Every cluster has pairwise max diameter `<= radius_m` (default `150.0m`).
    """
    by_level_pts: dict[str, list[tuple[str, str, float, float]]] = defaultdict(list)
    for sp in stops:
        lvl = normalize_level_tag(sp.stop_name, sp.level_tag)
        by_level_pts[lvl].append((sp.stop_id, sp.stop_name, float(sp.lat), float(sp.lon)))

    stop_to_cluster: dict[str, str] = {}
    cluster_to_stops: dict[str, list[str]] = {}
    cluster_level: dict[str, str] = {}
    by_level_metrics: dict[str, dict[str, float | int]] = {}
    global_max_diam = 0.0
    total_chained = 0
    total_points = 0
    total_singletons = 0

    for lvl in sorted(by_level_pts.keys()):
        pts = by_level_pts[lvl]
        s2c, c2s, max_d, chained = _build_level_cliques(pts, lvl, radius_m)
        stop_to_cluster.update(s2c)
        cluster_to_stops.update(c2s)
        for cid in c2s:
            cluster_level[cid] = lvl
        sing = sum(1 for g in c2s.values() if len(g) == 1)
        by_level_metrics[lvl] = {
            "n_points": len(pts),
            "n_clusters": len(c2s),
            "singletons": sing,
            "max_diameter_m": round(max_d, 2),
            "chained_diam_gt_r": chained,
        }
        total_points += len(pts)
        total_singletons += sing
        total_chained += chained
        if max_d > global_max_diam:
            global_max_diam = max_d

    if total_chained > 0:
        raise AssertionError(
            f"Clique clustering invariant violated: {total_chained} clusters exceeded {radius_m}m"
        )

    return ClusterResult(
        stop_to_cluster=stop_to_cluster,
        cluster_to_stops=cluster_to_stops,
        cluster_level=cluster_level,
        radius_m=radius_m,
        max_diameter_m=round(global_max_diam, 2),
        n_points=total_points,
        n_clusters=len(cluster_to_stops),
        singletons=total_singletons,
        chained_diam_gt_r=total_chained,
        by_level=by_level_metrics,
    )
