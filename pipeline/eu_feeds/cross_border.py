"""Cross-border 50-100 km basin stitcher and strict CH+AT zero-shot holdout splitter.

Offline Silver stitching rules:
  - Matches arriving/departing legs across **distinct namespaced `operator_uid`s**
    inside a canonical `clique <= 150m` `stop_cluster_id` partitioned by `level_tag`
    (`oben` / `tief` / `surface`) from `pipeline.archiver.schema`.
  - Dwell constraint: `0 <= dwell_min <= 20`. Negative dwell and excessive dwell
    are strictly rejected.
  - Identity strictly uses `journey_uid` v2 (structural hash) — never raw `trip_id`.
  - License isolation: refuses to stitch `commercial_gated` legs with open-license legs;
    Share-Alike (`cc_by_sa_4`, `odbl_1`) propagates conservatively.

Zero-shot holdout rules:
  - **CH** and **AT** are strictly held out from the DE pre-training split.
  - Supports the 3-stage transfer curriculum:
      1. `zero_shot_eval`: pure DE model evaluated untouched on CH + AT.
      2. `adapter_tune`: `<10k`-param FiLM/bias adapter tuned on bounded CH/AT
         calibration rows while keeping an untouched evaluation tail.
      3. `joint_finetune`: DE + CH/AT calibration rows with strictly disjoint eval tail.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from pipeline.archiver.schema import (
    COMMERCIAL_GATED_TAG,
    DEFAULT_CLUSTER_RADIUS_M,
    StopPoint,
    build_stop_clusters,
    haversine_m,
    normalize_level_tag,
    validate_license_tag,
)
from pipeline.eu_feeds.registry import ZERO_SHOT_HOLDOUT_COUNTRIES

MIN_DWELL_MIN = 0.0
MAX_DWELL_MIN = 20.0
MAX_ADAPTER_PARAMS = 9_999
SHARE_ALIKE_PRIORITY: dict[str, int] = {
    "cc_by_4": 1,
    "odbl_1": 2,
    "cc_by_sa_4": 3,
}


@dataclass(frozen=True)
class CrossBorderBasin:
    """Metadata for a 50-100 km European cross-border rail basin."""

    basin_id: str
    name: str
    countries: tuple[str, ...]
    center_lat: float
    center_lon: float
    radius_km: float
    anchor_stops: tuple[str, ...]


BASINS: tuple[CrossBorderBasin, ...] = (
    CrossBorderBasin(
        basin_id="basel",
        name="Basel (DE-CH-FR)",
        countries=("DE", "CH", "FR"),
        center_lat=47.5596,
        center_lon=7.5886,
        radius_km=60.0,
        anchor_stops=("Basel Bad Bf", "Basel SBB", "Saint-Louis"),
    ),
    CrossBorderBasin(
        basin_id="konstanz",
        name="Konstanz (DE-CH)",
        countries=("DE", "CH"),
        center_lat=47.6603,
        center_lon=9.1758,
        radius_km=55.0,
        anchor_stops=("Konstanz", "Kreuzlingen"),
    ),
    CrossBorderBasin(
        basin_id="salzburg",
        name="Salzburg (DE-AT)",
        countries=("DE", "AT"),
        center_lat=47.8129,
        center_lon=13.0459,
        radius_km=65.0,
        anchor_stops=("Freilassing", "Salzburg Hbf"),
    ),
    CrossBorderBasin(
        basin_id="passau",
        name="Passau (DE-AT)",
        countries=("DE", "AT"),
        center_lat=48.5734,
        center_lon=13.4508,
        radius_km=60.0,
        anchor_stops=("Passau Hbf", "Schärding"),
    ),
    CrossBorderBasin(
        basin_id="venlo_arnhem",
        name="Venlo / Arnhem (DE-NL)",
        countries=("DE", "NL"),
        center_lat=51.6750,
        center_lon=6.0400,
        radius_km=85.0,
        anchor_stops=("Kaldenkirchen", "Venlo", "Emmerich", "Arnhem Centraal"),
    ),
    CrossBorderBasin(
        basin_id="aachen_liege",
        name="Aachen / Liège (DE-BE)",
        countries=("DE", "BE"),
        center_lat=50.7000,
        center_lon=5.8200,
        radius_km=75.0,
        anchor_stops=("Aachen Hbf", "Welkenraedt", "Liège-Guillemins"),
    ),
    CrossBorderBasin(
        basin_id="saarbruecken_strasbourg",
        name="Saarbrücken / Strasbourg (DE-FR)",
        countries=("DE", "FR"),
        center_lat=48.9200,
        center_lon=7.3800,
        radius_km=95.0,
        anchor_stops=("Saarbrücken Hbf", "Forbach", "Kehl", "Strasbourg"),
    ),
    CrossBorderBasin(
        basin_id="flensburg",
        name="Flensburg (DE-DK)",
        countries=("DE", "DK"),
        center_lat=54.7836,
        center_lon=9.4367,
        radius_km=60.0,
        anchor_stops=("Flensburg", "Padborg"),
    ),
    CrossBorderBasin(
        basin_id="bad_schandau_decin",
        name="Bad Schandau / Děčín (DE-CZ)",
        countries=("DE", "CZ"),
        center_lat=50.8480,
        center_lon=14.1850,
        radius_km=60.0,
        anchor_stops=("Bad Schandau", "Děčín hl.n."),
    ),
    CrossBorderBasin(
        basin_id="frankfurt_oder_slubice",
        name="Frankfurt (Oder) / Słubice (DE-PL)",
        countries=("DE", "PL"),
        center_lat=52.3400,
        center_lon=14.5500,
        radius_km=65.0,
        anchor_stops=("Frankfurt (Oder)", "Słubice", "Rzepin"),
    ),
)

_BASIN_BY_ID: dict[str, CrossBorderBasin] = {b.basin_id: b for b in BASINS}


def get_basin(basin_id: str) -> CrossBorderBasin:
    """Look up a cross-border basin by ID."""
    if basin_id not in _BASIN_BY_ID:
        raise KeyError(f"Unknown basin_id: {basin_id!r}")
    return _BASIN_BY_ID[basin_id]


def assign_basin(lat: float, lon: float, *, basins: Sequence[CrossBorderBasin] = BASINS) -> str | None:
    """Assign a coordinate to the nearest basin within its `radius_km`, or `None`."""
    best_id: str | None = None
    best_dist_km = float("inf")
    for b in basins:
        dist_km = haversine_m(lat, lon, b.center_lat, b.center_lon) / 1000.0
        if dist_km <= b.radius_km and dist_km < best_dist_km:
            best_dist_km = dist_km
            best_id = b.basin_id
    return best_id


@dataclass(frozen=True)
class CrossBorderLeg:
    """Offline Silver leg endpoint eligible for cross-border basin stitching.

    `direction` is `"inbound"` (arriving at border station) or `"outbound"`
    (departing from border station). `journey_uid` MUST be a `journey_uid` v2
    structural hash (prefixed `jv2_`), never a raw `trip_id`.
    """

    journey_uid: str
    operator_uid: str
    country: str
    direction: str  # "inbound" | "outbound"
    stop_id: str
    stop_name: str
    lat: float
    lon: float
    level_tag: str | None
    event_ts_sec: int
    license_tag: str
    line_token: str = ""
    raw_trip_id: str = ""  # diagnostic only — NEVER hashed into stitched UID


@dataclass(frozen=True)
class StitchedCrossing:
    """Verified cross-border stitch linking two `journey_uid` v2 legs."""

    stitched_uid: str
    basin_id: str
    stop_cluster_id: str
    level_tag: str
    inbound_journey_uid: str
    outbound_journey_uid: str
    inbound_operator_uid: str
    outbound_operator_uid: str
    countries: tuple[str, str]
    dwell_min: float
    license_tag: str


def _propagate_license_tag(tag_a: str, tag_b: str) -> str:
    norm_a = validate_license_tag(tag_a)
    norm_b = validate_license_tag(tag_b)
    if (norm_a == COMMERCIAL_GATED_TAG) != (norm_b == COMMERCIAL_GATED_TAG):
        raise ValueError(
            f"Refusing to stitch commercial_gated leg with open-license leg: "
            f"{norm_a!r} vs {norm_b!r}"
        )
    if norm_a == COMMERCIAL_GATED_TAG:
        return COMMERCIAL_GATED_TAG
    return norm_a if SHARE_ALIKE_PRIORITY[norm_a] >= SHARE_ALIKE_PRIORITY[norm_b] else norm_b


def _validate_leg(leg: CrossBorderLeg) -> str:
    if not leg.journey_uid.startswith("jv2_"):
        raise ValueError(
            f"Cross-border stitching requires journey_uid v2 ('jv2_...'), got {leg.journey_uid!r}"
        )
    if ":" not in leg.operator_uid:
        raise ValueError(
            f"Cross-border stitching requires namespaced operator_uid ('prefix:agency'), "
            f"got {leg.operator_uid!r}"
        )
    if leg.direction not in {"inbound", "outbound"}:
        raise ValueError(f"Invalid direction {leg.direction!r}; expected 'inbound' or 'outbound'")
    return validate_license_tag(leg.license_tag)


def _compute_stitched_uid(
    *,
    basin_id: str,
    stop_cluster_id: str,
    level_tag: str,
    inbound_uid: str,
    outbound_uid: str,
) -> str:
    payload = "|".join(("cbv1", basin_id, stop_cluster_id, level_tag, inbound_uid, outbound_uid))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"cbv1_{digest}"


def stitch_cross_border_legs(
    legs: Sequence[CrossBorderLeg],
    *,
    cluster_radius_m: float = DEFAULT_CLUSTER_RADIUS_M,
    min_dwell_min: float = MIN_DWELL_MIN,
    max_dwell_min: float = MAX_DWELL_MIN,
    basins: Sequence[CrossBorderBasin] = BASINS,
) -> list[StitchedCrossing]:
    """Stitch inbound and outbound Silver legs across EU cross-border basins.

    Invariants enforced:
      - `cluster_radius_m <= 150.0` complete-linkage clique clustering (never union-find).
      - Partitioned by `level_tag` (`oben` / `tief` / `surface`).
      - Distinct namespaced `operator_uid` (`in_leg.operator_uid != out_leg.operator_uid`).
      - `min_dwell_min <= dwell_min <= max_dwell_min` (default `0 <= dwell_min <= 20`).
      - Uses `journey_uid` v2 exclusively — `raw_trip_id` is ignored in matching and hashing.
      - Refuses to stitch `commercial_gated` with open-license legs.
    """
    if cluster_radius_m > DEFAULT_CLUSTER_RADIUS_M:
        raise ValueError(
            f"cluster_radius_m must be <= {DEFAULT_CLUSTER_RADIUS_M}m, got {cluster_radius_m}"
        )
    if min_dwell_min < 0.0 or max_dwell_min < min_dwell_min:
        raise ValueError(f"Invalid dwell bounds: [{min_dwell_min}, {max_dwell_min}]")

    if not legs:
        return []

    stop_points: list[StopPoint] = []
    leg_basin: list[str | None] = []
    leg_level: list[str] = []

    for leg in legs:
        _validate_leg(leg)
        lvl = normalize_level_tag(leg.stop_name, leg.level_tag)
        leg_level.append(lvl)
        leg_basin.append(assign_basin(leg.lat, leg.lon, basins=basins))
        stop_points.append(
            StopPoint(
                stop_id=leg.stop_id,
                stop_name=leg.stop_name,
                lat=leg.lat,
                lon=leg.lon,
                level_tag=lvl,
            )
        )

    clusters = build_stop_clusters(stop_points, radius_m=cluster_radius_m)

    inbound_by_key: dict[tuple[str, str, str], list[CrossBorderLeg]] = defaultdict(list)
    outbound_by_key: dict[tuple[str, str, str], list[CrossBorderLeg]] = defaultdict(list)

    for leg, basin_id, lvl in zip(legs, leg_basin, leg_level):
        if basin_id is None:
            continue
        cid = clusters.stop_to_cluster[leg.stop_id]
        key = (basin_id, cid, lvl)
        if leg.direction == "inbound":
            inbound_by_key[key].append(leg)
        else:
            outbound_by_key[key].append(leg)

    stitched: list[StitchedCrossing] = []
    used_outbound: set[str] = set()

    for key in sorted(inbound_by_key.keys()):
        basin_id, cid, lvl = key
        in_legs = sorted(inbound_by_key[key], key=lambda x: (x.event_ts_sec, x.journey_uid))
        out_legs = sorted(outbound_by_key.get(key, ()), key=lambda x: (x.event_ts_sec, x.journey_uid))

        for in_leg in in_legs:
            candidates: list[tuple[tuple[float, int, str], CrossBorderLeg, float, str]] = []
            for out_leg in out_legs:
                if out_leg.journey_uid in used_outbound:
                    continue
                if out_leg.operator_uid == in_leg.operator_uid:
                    continue
                dwell_min = (out_leg.event_ts_sec - in_leg.event_ts_sec) / 60.0
                if dwell_min < min_dwell_min or dwell_min > max_dwell_min:
                    continue
                merged_license = _propagate_license_tag(in_leg.license_tag, out_leg.license_tag)
                line_mismatch = (
                    0
                    if (
                        in_leg.line_token
                        and out_leg.line_token
                        and in_leg.line_token.strip().upper()
                        == out_leg.line_token.strip().upper()
                    )
                    else 1
                )
                rank = (dwell_min, line_mismatch, out_leg.journey_uid)
                candidates.append((rank, out_leg, dwell_min, merged_license))

            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0])
            _, best_out, dwell_min, merged_license = candidates[0]
            used_outbound.add(best_out.journey_uid)

            stitched_uid = _compute_stitched_uid(
                basin_id=basin_id,
                stop_cluster_id=cid,
                level_tag=lvl,
                inbound_uid=in_leg.journey_uid,
                outbound_uid=best_out.journey_uid,
            )
            stitched.append(
                StitchedCrossing(
                    stitched_uid=stitched_uid,
                    basin_id=basin_id,
                    stop_cluster_id=cid,
                    level_tag=lvl,
                    inbound_journey_uid=in_leg.journey_uid,
                    outbound_journey_uid=best_out.journey_uid,
                    inbound_operator_uid=in_leg.operator_uid,
                    outbound_operator_uid=best_out.operator_uid,
                    countries=(in_leg.country.upper(), best_out.country.upper()),
                    dwell_min=round(dwell_min, 4),
                    license_tag=merged_license,
                )
            )

    return stitched


@dataclass(frozen=True)
class ZeroShotSplit:
    """Strict 3-stage transfer curriculum split keeping CH + AT zero-shot held out."""

    stage0_de_pretrain: tuple[dict[str, object], ...]
    stage1_adapter_tune: tuple[dict[str, object], ...]
    stage2_joint_train: tuple[dict[str, object], ...]
    eval_holdout: tuple[dict[str, object], ...]
    adapter_param_budget: int
    holdout_countries: frozenset[str]


def _record_countries(rec: dict[str, object]) -> set[str]:
    countries: set[str] = set()
    c = rec.get("country")
    if isinstance(c, str) and c.strip():
        countries.add(c.strip().upper())
    cs = rec.get("countries")
    if isinstance(cs, (list, tuple, set)):
        for item in cs:
            if isinstance(item, str) and item.strip():
                countries.add(item.strip().upper())
    return countries


def _record_uid(rec: dict[str, object]) -> str:
    uid = rec.get("journey_uid") or rec.get("stitched_uid")
    if not isinstance(uid, str) or not uid:
        raise ValueError(f"Holdout split record missing journey_uid/stitched_uid: {rec!r}")
    return uid


def _deterministic_bucket(uid: str, mod: int = 100) -> int:
    digest = hashlib.sha256(uid.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod


def assert_no_holdout_leakage(
    split: ZeroShotSplit,
    *,
    holdout_countries: frozenset[str] = ZERO_SHOT_HOLDOUT_COUNTRIES,
) -> None:
    """Raise `ValueError` if any CH/AT holdout record leaks into DE pretrain or eval overlaps."""
    for rec in split.stage0_de_pretrain:
        overlap = _record_countries(rec) & holdout_countries
        if overlap:
            raise ValueError(
                f"Zero-shot leakage: record {_record_uid(rec)} touching {sorted(overlap)} "
                "entered stage0_de_pretrain"
            )

    eval_uids = {_record_uid(r) for r in split.eval_holdout}
    pretrain_uids = {_record_uid(r) for r in split.stage0_de_pretrain}
    adapter_uids = {_record_uid(r) for r in split.stage1_adapter_tune}
    joint_uids = {_record_uid(r) for r in split.stage2_joint_train}

    if eval_uids & pretrain_uids:
        raise ValueError("Leakage: eval_holdout overlaps stage0_de_pretrain")
    if eval_uids & adapter_uids:
        raise ValueError("Leakage: eval_holdout overlaps stage1_adapter_tune")
    if eval_uids & joint_uids:
        raise ValueError("Leakage: eval_holdout overlaps stage2_joint_train")

    if not (0 < split.adapter_param_budget <= MAX_ADAPTER_PARAMS):
        raise ValueError(
            f"FiLM/bias adapter budget must be in [1, {MAX_ADAPTER_PARAMS}] (<10k params), "
            f"got {split.adapter_param_budget}"
        )


def split_zero_shot_holdout(
    records: Iterable[dict[str, object]],
    *,
    holdout_countries: frozenset[str] = ZERO_SHOT_HOLDOUT_COUNTRIES,
    adapter_tune_fraction: float = 0.25,
    adapter_param_budget: int = 8_192,
) -> ZeroShotSplit:
    """Partition records into strict CH+AT zero-shot holdout and transfer-tuning stages.

    Stage flow:
      - `stage0_de_pretrain`: records touching NO holdout country (pure DE / non-holdout).
      - `stage1_adapter_tune`: deterministic `adapter_tune_fraction` slice of CH+AT rows
        used ONLY after zero-shot evaluation to tune a `<10k`-param FiLM/bias adapter.
      - `stage2_joint_train`: union of `stage0_de_pretrain` + `stage1_adapter_tune`.
      - `eval_holdout`: untouched CH+AT evaluation rows (disjoint from all train stages).
    """
    if not (0.0 < adapter_tune_fraction < 1.0):
        raise ValueError(f"adapter_tune_fraction must be in (0, 1), got {adapter_tune_fraction}")
    if not (0 < adapter_param_budget <= MAX_ADAPTER_PARAMS):
        raise ValueError(
            f"adapter_param_budget must be in [1, {MAX_ADAPTER_PARAMS}] (<10k params), "
            f"got {adapter_param_budget}"
        )

    pretrain: list[dict[str, object]] = []
    adapter_tune: list[dict[str, object]] = []
    eval_holdout: list[dict[str, object]] = []

    cutoff = int(round(adapter_tune_fraction * 100))
    for rec in records:
        uid = _record_uid(rec)
        countries = _record_countries(rec)
        if not countries:
            raise ValueError(f"Record {uid} missing country/countries metadata")
        if countries & holdout_countries:
            if _deterministic_bucket(uid) < cutoff:
                adapter_tune.append(rec)
            else:
                eval_holdout.append(rec)
        else:
            pretrain.append(rec)

    split = ZeroShotSplit(
        stage0_de_pretrain=tuple(pretrain),
        stage1_adapter_tune=tuple(adapter_tune),
        stage2_joint_train=tuple(pretrain + adapter_tune),
        eval_holdout=tuple(eval_holdout),
        adapter_param_budget=adapter_param_budget,
        holdout_countries=holdout_countries,
    )
    assert_no_holdout_leakage(split, holdout_countries=holdout_countries)
    return split
