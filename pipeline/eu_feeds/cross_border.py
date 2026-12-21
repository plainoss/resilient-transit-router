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
import math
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
from pipeline.eu_feeds.registry import EU_FEEDS, ZERO_SHOT_HOLDOUT_COUNTRIES

_OPERATOR_PREFIX_TO_COUNTRY: dict[str, str] = {
    entry.operator_uid_prefix.lower(): entry.country.upper() for entry in EU_FEEDS
}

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
    license_tags: tuple[str, ...] = ()


def _propagate_license_tags(tag_a: str, tag_b: str) -> tuple[str, tuple[str, ...]]:
    norm_a = validate_license_tag(tag_a)
    norm_b = validate_license_tag(tag_b)
    if (norm_a == COMMERCIAL_GATED_TAG) != (norm_b == COMMERCIAL_GATED_TAG):
        raise ValueError(
            f"Refusing to stitch commercial_gated leg with open-license leg: "
            f"{norm_a!r} vs {norm_b!r}"
        )
    if norm_a == COMMERCIAL_GATED_TAG:
        return COMMERCIAL_GATED_TAG, (COMMERCIAL_GATED_TAG,)
    primary = norm_a if SHARE_ALIKE_PRIORITY[norm_a] >= SHARE_ALIKE_PRIORITY[norm_b] else norm_b
    merged_tags = tuple(sorted({norm_a, norm_b}, key=lambda t: (-SHARE_ALIKE_PRIORITY[t], t)))
    return primary, merged_tags


def _validate_leg(leg: CrossBorderLeg) -> str:
    if not leg.journey_uid.startswith("jv2_") or not leg.journey_uid[4:].strip():
        raise ValueError(
            f"Cross-border stitching requires non-empty journey_uid v2 ('jv2_<hash>'), "
            f"got {leg.journey_uid!r}"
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
    if not (math.isfinite(cluster_radius_m) and 0.0 < cluster_radius_m <= DEFAULT_CLUSTER_RADIUS_M):
        raise ValueError(
            f"cluster_radius_m must be finite in (0, {DEFAULT_CLUSTER_RADIUS_M}]m, "
            f"got {cluster_radius_m!r}"
        )
    if (
        not math.isfinite(min_dwell_min)
        or not math.isfinite(max_dwell_min)
        or min_dwell_min < 0.0
        or max_dwell_min < min_dwell_min
    ):
        raise ValueError(f"Invalid dwell bounds: [{min_dwell_min!r}, {max_dwell_min!r}]")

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

    basin_countries_by_id = {b.basin_id: frozenset(c.upper() for c in b.countries) for b in basins}
    stitched: list[StitchedCrossing] = []
    used_outbound: set[str] = set()

    for key in sorted(inbound_by_key.keys()):
        basin_id, cid, lvl = key
        allowed_countries = basin_countries_by_id[basin_id]
        in_legs = sorted(inbound_by_key[key], key=lambda x: (x.event_ts_sec, x.journey_uid))
        out_legs = sorted(outbound_by_key.get(key, ()), key=lambda x: (x.event_ts_sec, x.journey_uid))

        for in_leg in in_legs:
            in_country = in_leg.country.strip().upper()
            if in_country not in allowed_countries:
                continue
            candidates: list[
                tuple[tuple[int, float, str], CrossBorderLeg, float, str, tuple[str, ...]]
            ] = []
            for out_leg in out_legs:
                if out_leg.journey_uid in used_outbound:
                    continue
                if out_leg.operator_uid == in_leg.operator_uid:
                    continue
                out_country = out_leg.country.strip().upper()
                if out_country == in_country or out_country not in allowed_countries:
                    continue
                dwell_min = (out_leg.event_ts_sec - in_leg.event_ts_sec) / 60.0
                if dwell_min < min_dwell_min or dwell_min > max_dwell_min:
                    continue
                merged_license, merged_tags = _propagate_license_tags(
                    in_leg.license_tag, out_leg.license_tag
                )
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
                rank = (line_mismatch, dwell_min, out_leg.journey_uid)
                candidates.append((rank, out_leg, dwell_min, merged_license, merged_tags))

            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0])
            _, best_out, dwell_min, merged_license, merged_tags = candidates[0]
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
                    countries=(in_country, best_out.country.strip().upper()),
                    dwell_min=round(dwell_min, 4),
                    license_tag=merged_license,
                    license_tags=merged_tags,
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
    # Defense-in-depth: cross-check namespaced operator_uid prefixes against EU_FEEDS.
    for key in ("operator_uid", "inbound_operator_uid", "outbound_operator_uid"):
        op = rec.get(key)
        if isinstance(op, str) and ":" in op:
            prefix = f"{op.split(':', 1)[0].strip().lower()}:"
            mapped = _OPERATOR_PREFIX_TO_COUNTRY.get(prefix)
            if mapped:
                countries.add(mapped)
    return countries


def _record_uid(rec: dict[str, object]) -> str:
    uid = rec.get("journey_uid") or rec.get("stitched_uid")
    if not isinstance(uid, str) or not uid:
        raise ValueError(f"Holdout split record missing journey_uid/stitched_uid: {rec!r}")
    return uid


def _record_link_uids(rec: dict[str, object]) -> tuple[str, ...]:
    linked: list[str] = []
    for key in ("journey_uid", "stitched_uid", "inbound_journey_uid", "outbound_journey_uid"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            linked.append(val.strip())
    return tuple(dict.fromkeys(linked))


def _deterministic_bucket(uid: str, mod: int = 100) -> int:
    digest = hashlib.sha256(uid.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod


def assert_no_holdout_leakage(
    split: ZeroShotSplit,
    *,
    holdout_countries: frozenset[str] = ZERO_SHOT_HOLDOUT_COUNTRIES,
) -> None:
    """Raise `ValueError` if any CH/AT holdout record leaks, country is missing, or splits overlap."""
    for stage_name, stage_recs in (
        ("stage0_de_pretrain", split.stage0_de_pretrain),
        ("stage1_adapter_tune", split.stage1_adapter_tune),
        ("stage2_joint_train", split.stage2_joint_train),
        ("eval_holdout", split.eval_holdout),
    ):
        for rec in stage_recs:
            countries = _record_countries(rec)
            if not countries:
                raise ValueError(
                    f"Missing country metadata in {stage_name} record {_record_uid(rec)}"
                )
            if stage_name == "stage0_de_pretrain":
                overlap = countries & holdout_countries
                if overlap:
                    raise ValueError(
                        f"Zero-shot leakage: record {_record_uid(rec)} touching {sorted(overlap)} "
                        "entered stage0_de_pretrain"
                    )

    eval_uids = {u for r in split.eval_holdout for u in _record_link_uids(r)}
    pretrain_uids = {u for r in split.stage0_de_pretrain for u in _record_link_uids(r)}
    adapter_uids = {u for r in split.stage1_adapter_tune for u in _record_link_uids(r)}
    joint_uids = {u for r in split.stage2_joint_train for u in _record_link_uids(r)}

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

    Records referencing shared `journey_uid` / `stitched_uid` / `inbound_journey_uid` /
    `outbound_journey_uid` are grouped together (connected components) so a CH/AT leg
    and any stitched crossing referencing it never split across `stage1_adapter_tune`
    and `eval_holdout` (or between pretrain and holdout).
    """
    if not (math.isfinite(adapter_tune_fraction) and 0.0 < adapter_tune_fraction < 1.0):
        raise ValueError(
            f"adapter_tune_fraction must be finite in (0, 1), got {adapter_tune_fraction!r}"
        )
    if not (0 < adapter_param_budget <= MAX_ADAPTER_PARAMS):
        raise ValueError(
            f"adapter_param_budget must be in [1, {MAX_ADAPTER_PARAMS}] (<10k params), "
            f"got {adapter_param_budget}"
        )

    rec_list = list(records)
    parent = list(range(len(rec_list)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    uid_owner: dict[str, int] = {}
    rec_countries_list: list[set[str]] = []
    for idx, rec in enumerate(rec_list):
        uid = _record_uid(rec)
        countries = _record_countries(rec)
        if not countries:
            raise ValueError(f"Record {uid} missing country/countries metadata")
        rec_countries_list.append(countries)
        for link_uid in _record_link_uids(rec):
            prev = uid_owner.get(link_uid)
            if prev is None:
                uid_owner[link_uid] = idx
            else:
                _union(prev, idx)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(rec_list)):
        groups[_find(idx)].append(idx)

    pretrain: list[dict[str, object]] = []
    adapter_tune: list[dict[str, object]] = []
    eval_holdout: list[dict[str, object]] = []

    cutoff = max(1, min(99, int(round(adapter_tune_fraction * 100))))
    for members in groups.values():
        group_countries: set[str] = set()
        for m in members:
            group_countries.update(rec_countries_list[m])
        if group_countries & holdout_countries:
            canonical_group_key = min(
                u for m in members for u in _record_link_uids(rec_list[m])
            )
            dest = adapter_tune if _deterministic_bucket(canonical_group_key) < cutoff else eval_holdout
            for m in members:
                dest.append(rec_list[m])
        else:
            for m in members:
                pretrain.append(rec_list[m])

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
