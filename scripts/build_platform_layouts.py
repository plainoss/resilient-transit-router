#!/usr/bin/env python3
"""Deterministic builder and validator for ``data/platform_layouts.json``.

Fuses curated factual 1D station/platform layouts with optional local upstream
snapshots following the strict license-aware precedence:

    curated > openstation_netex (cc0) > osm (odbl_1) > delfi_pathways (cc_by_4)

All station and track records carry explicit ``provenance`` and ``license_tag``
fields so mixed-source outputs remain auditable and compatible with
``rtr-core::license::OpenLicense`` (``cc0``, ``cc_by_4``, ``odbl_1``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "platform_layouts.json"
DEFAULT_OPENBOARDS_HUBS = REPO_ROOT / "data" / "openboards_hubs.json"
DEFAULT_CROSS_BORDER = REPO_ROOT / "data" / "cross_border_stations.json"
DEFAULT_HUB_PLATFORMS = REPO_ROOT / "data" / "hub_platforms.json"

PROVENANCE_PRECEDENCE = {
    "curated": 4,
    "openstation_netex": 3,
    "osm": 2,
    "delfi_pathways": 1,
}

PROVENANCE_LICENSE = {
    "curated": "curated",
    "openstation_netex": "cc0",
    "osm": "odbl_1",
    "delfi_pathways": "cc_by_4",
}

VALID_PROVENANCES = frozenset(PROVENANCE_PRECEDENCE.keys())
VALID_LICENSE_TAGS = frozenset(PROVENANCE_LICENSE.values())
VALID_LEVELS = frozenset({"surface", "tief", "oben"})
VALID_PORTAL_KINDS = frozenset(
    {
        "ConcourseHead",
        "Underpass",
        "Overpass",
        "Stairs",
        "Escalator",
        "Elevator",
        "Ramp",
        "LevelExit",
    }
)
DATE_RE = re.compile(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$")


def normalize_track_base(raw: str) -> str:
    """Normalize a platform/track token into a canonical base track string."""
    s = raw.strip()
    if s.endswith("_G"):
        s = s[:-2].strip()
    if s.count(":") >= 2:
        parts = [p for p in s.split(":") if p]
        if len(parts) >= 5:
            s = parts[-1]
    elif ":" in s:
        left, right = s.split(":", 1)
        if left.strip() and right.strip():
            s = right.strip()
    low = s.lower()
    for prefix in ("gleis ", "gl. ", "gl ", "bstg. ", "bstg "):
        if low.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    # Strip trailing sector ranges like "6D-F" or "101a-c"
    m = re.match(r"^(\d+[a-z]?)(?:[A-Z]-[A-Z]|[a-z]-[a-z])$", s)
    if m:
        s = m.group(1)
    elif re.match(r"^\d+[A-Z]$", s):
        s = s[:-1]
    return s


def track_sort_key(track: str) -> tuple[int, int, str]:
    m = re.match(r"^(\d+)(.*)$", track)
    if m:
        return (0, int(m.group(1)), m.group(2))
    return (1, 0, track)


def parse_validity_bound(raw: str, is_end: bool) -> dt.date:
    m = DATE_RE.match(raw.strip())
    if not m:
        raise ValueError(f"invalid validity date {raw!r}; expected YYYY-MM or YYYY-MM-DD")
    year = int(m.group(1))
    month = int(m.group(2))
    day_str = m.group(3)
    if day_str is not None:
        return dt.date(year, month, int(day_str))
    if not is_end:
        return dt.date(year, month, 1)
    if month == 12:
        return dt.date(year, 12, 31)
    return dt.date(year, month + 1, 1) - dt.timedelta(days=1)


def std_ne5_boards(
    length_m: float,
    *,
    is_stub_end: bool,
    buffer_stop_s_m: float | None = None,
    captions: tuple[int, ...] = (100, 145, 160, 200, 250, 300, 350, 400),
) -> list[dict[str, Any]]:
    """Generate realistic Ril 301 Ne 5 stopping-board placements along [0, L]."""
    boards: list[dict[str, Any]] = []
    if is_stub_end:
        bs = 0.0 if buffer_stop_s_m is None else buffer_stop_s_m
        toward_bs_increasing = bs > length_m / 2.0
        # Arriving train stops at buffer-stop Ne 5 (uncaptioned H).
        boards.append(
            {
                "s_m": round(bs, 1),
                "caption_m": None,
                "toward_increasing_s": toward_bs_increasing,
            }
        )
        # Departing trains stop at length-captioned Ne 5 boards measured from buffer stop.
        for cap in captions:
            if cap <= length_m - 8.0:
                pos = bs + cap if bs < length_m / 2.0 else bs - cap
                boards.append(
                    {
                        "s_m": round(max(0.0, min(length_m, pos)), 1),
                        "caption_m": cap,
                        "toward_increasing_s": not toward_bs_increasing,
                    }
                )
        end_pos = length_m - 5.0 if bs < length_m / 2.0 else 5.0
        boards.append(
            {
                "s_m": round(max(0.0, min(length_m, end_pos)), 1),
                "caption_m": None,
                "toward_increasing_s": not toward_bs_increasing,
            }
        )
        return boards

    for direction in (True, False):
        for cap in captions:
            if cap <= length_m - 8.0:
                # For a train of length `cap` centered/anchored nicely on platform:
                # place stopping board at `min(length_m - 5, max(cap, (length_m + cap) / 2))`
                # so the train fits symmetrically around portals when possible, or
                # directly at `cap` on shorter regional platforms.
                offset = min(length_m - 5.0, max(float(cap), (length_m + cap) / 2.0))
                s_m = offset if direction else (length_m - offset)
                boards.append(
                    {
                        "s_m": round(max(0.0, min(length_m, s_m)), 1),
                        "caption_m": cap,
                        "toward_increasing_s": direction,
                    }
                )
        end_s = length_m - 5.0 if direction else 5.0
        boards.append(
            {
                "s_m": round(max(0.0, min(length_m, end_s)), 1),
                "caption_m": None,
                "toward_increasing_s": direction,
            }
        )
    return boards


def make_track(
    track: str,
    *,
    length_m: float,
    level: str = "surface",
    zone: str = "main",
    island_group: str | None = None,
    ifopt_prefixes: list[str] | None = None,
    is_stub_end: bool = False,
    buffer_stop_s_m: float | None = None,
    axis_bearing_deg: float | None = None,
    portals: list[dict[str, Any]] | None = None,
    ne5_boards: list[dict[str, Any]] | None = None,
    sectors: list[dict[str, Any]] | None = None,
    provenance: str = "curated",
    license_tag: str = "curated",
    valid_from: str | None = None,
    valid_until: str | None = None,
) -> dict[str, Any]:
    if is_stub_end and buffer_stop_s_m is None:
        buffer_stop_s_m = 0.0
    if not is_stub_end:
        buffer_stop_s_m = None
    if portals is None:
        if is_stub_end:
            bs = buffer_stop_s_m if buffer_stop_s_m is not None else 0.0
            portals = [
                {
                    "s_m": round(bs, 1),
                    "kind": "ConcourseHead",
                    "connects_zones": [zone],
                    "connects_tracks": [],
                    "step_free": True,
                    "weight": 1.0,
                }
            ]
        else:
            portals = [
                {
                    "s_m": round(length_m * 0.5, 1),
                    "kind": "Underpass",
                    "connects_zones": [zone],
                    "connects_tracks": [],
                    "step_free": True,
                    "weight": 1.0,
                }
            ]
    if ne5_boards is None:
        caps = (70, 100, 145, 160, 200) if length_m <= 240.0 else (100, 145, 160, 200, 250, 300, 350, 400)
        ne5_boards = std_ne5_boards(
            length_m,
            is_stub_end=is_stub_end,
            buffer_stop_s_m=buffer_stop_s_m,
            captions=caps,
        )
    return {
        "track": track,
        "ifopt_prefixes": list(ifopt_prefixes or []),
        "level": level,
        "zone": zone,
        "island_group": island_group,
        "length_m": float(length_m),
        "is_stub_end": bool(is_stub_end),
        "buffer_stop_s_m": buffer_stop_s_m,
        "axis_bearing_deg": axis_bearing_deg,
        "portals": portals,
        "ne5_boards": ne5_boards,
        "sectors": list(sectors or []),
        "provenance": provenance,
        "license_tag": license_tag,
        "valid_from": valid_from,
        "valid_until": valid_until,
    }


def island_map_from_groups(groups: list[list[str]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for g in groups:
        ig = "_".join(g)
        for t in g:
            out[t] = ig
    return out


def build_curated_stations(hub_platforms: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic curated factual layouts for all Tier-1, Kopfbahnhof, and corridor stations."""
    hub_islands: dict[str, list[list[str]]] = hub_platforms.get("hub_islands", {})
    stations: list[dict[str, Any]] = []

    def add_station(
        *,
        eva: str,
        ifopt_prefixes: list[str],
        name: str,
        hub_key: str | None,
        tracks: list[dict[str, Any]],
        valid_from: str | None = None,
        valid_until: str | None = None,
    ) -> None:
        stations.append(
            {
                "eva": eva,
                "ifopt_prefixes": ifopt_prefixes,
                "name": name,
                "hub_key": hub_key,
                "valid_from": valid_from,
                "valid_until": valid_until,
                "provenance": "curated",
                "license_tag": "curated",
                "tracks": sorted(tracks, key=lambda t: (t["level"], track_sort_key(t["track"]))),
            }
        )

    # 1. Stuttgart Hbf (surface Kopfbahnhof Gl.1..16 valid until S21 cutover 2027-12 + tief Gl.101..102)
    str_islands = island_map_from_groups(hub_islands.get("stuttgart hbf", []))
    str_lengths = {
        "1": 380.0,
        "2": 380.0,
        "3": 410.0,
        "4": 410.0,
        "5": 426.0,
        "6": 426.0,
        "7": 420.0,
        "8": 420.0,
        "9": 420.0,
        "10": 420.0,
        "11": 425.0,
        "12": 425.0,
        "13": 425.0,
        "14": 425.0,
        "15": 437.0,
        "16": 437.0,
    }
    str_tracks = []
    for t_num in range(1, 17):
        t = str(t_num)
        L = str_lengths[t]
        str_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=str_islands.get(t),
                ifopt_prefixes=["de:08111:6115"],
                is_stub_end=True,
                buffer_stop_s_m=0.0,
                axis_bearing_deg=44.0,
                portals=[
                    {
                        "s_m": 0.0,
                        "kind": "ConcourseHead",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 1.0,
                    }
                ],
                valid_until="2027-12",
            )
        )
    for t in ("101", "102"):
        str_tracks.append(
            make_track(
                t,
                length_m=210.0,
                level="tief",
                zone="tief",
                island_group="101_102",
                ifopt_prefixes=["de:08111:6118"],
                is_stub_end=False,
                axis_bearing_deg=34.0,
                portals=[
                    {
                        "s_m": 105.0,
                        "kind": "Escalator",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.7,
                    },
                    {
                        "s_m": 35.0,
                        "kind": "Stairs",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": False,
                        "weight": 0.3,
                    },
                ],
            )
        )
    add_station(
        eva="8000096",
        ifopt_prefixes=["de:08111:6115", "de:08111:6118"],
        name="Stuttgart Hbf",
        hub_key="stuttgart hbf",
        tracks=str_tracks,
    )

    # 2. Mannheim Hbf (through station with central underpass at L/2)
    man_islands = island_map_from_groups(hub_islands.get("mannheim hbf", []))
    man_tracks = []
    for t in ("1", "2", "3", "4", "5", "7", "8", "9", "10", "11", "12"):
        L = 320.0 if t in ("11", "12") else 400.0
        man_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=man_islands.get(t),
                ifopt_prefixes=["de:08222:2417"],
                is_stub_end=False,
                axis_bearing_deg=131.0,
                portals=[
                    {
                        "s_m": round(L * 0.50, 1),
                        "kind": "Underpass",
                        "connects_zones": ["main"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.85,
                    },
                    {
                        "s_m": round(L * 0.45, 1),
                        "kind": "Elevator",
                        "connects_zones": ["main"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.15,
                    },
                ],
            )
        )
    add_station(
        eva="8000244",
        ifopt_prefixes=["de:08222:2417"],
        name="Mannheim Hbf",
        hub_key="mannheim hbf",
        tracks=man_tracks,
    )

    # 3. Schifferstadt (reference corridor)
    sch_tracks = [
        make_track(
            t,
            length_m=210.0,
            level="surface",
            zone="main",
            island_group="1" if t == "1" else "2_3",
            ifopt_prefixes=["de:07338:3430"],
            is_stub_end=False,
            axis_bearing_deg=26.0,
        )
        for t in ("1", "2", "3")
    ]
    add_station(
        eva="8000326",
        ifopt_prefixes=["de:07338:3430"],
        name="Schifferstadt",
        hub_key="schifferstadt",
        tracks=sch_tracks,
    )

    # 4. Bondorf (b Herrenberg) (reference corridor)
    bon_tracks = [
        make_track(
            t,
            length_m=210.0,
            level="surface",
            zone="main",
            island_group="1" if t == "1" else "2_3",
            ifopt_prefixes=["de:08115:4510"],
            is_stub_end=False,
            axis_bearing_deg=25.0,
        )
        for t in ("1", "2", "3")
    ]
    add_station(
        eva="8001080",
        ifopt_prefixes=["de:08115:4510"],
        name="Bondorf (b Herrenberg)",
        hub_key="bondorf b herrenberg",
        tracks=bon_tracks,
    )

    # 5. Frankfurt (Main) Hbf (surface Kopfbahnhof 1..24 + tief 101..104)
    fra_islands = island_map_from_groups(hub_islands.get("frankfurt main hbf", []))
    fra_tracks = []
    for t_num in range(1, 25):
        t = str(t_num)
        L = 330.0 if t_num in (1, 22, 23, 24) else 410.0
        fra_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=fra_islands.get(t),
                ifopt_prefixes=["de:06412:10"],
                is_stub_end=True,
                buffer_stop_s_m=0.0,
                axis_bearing_deg=249.0,
                portals=[
                    {
                        "s_m": 0.0,
                        "kind": "ConcourseHead",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.85,
                    },
                    {
                        "s_m": 45.0,
                        "kind": "Underpass",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.15,
                    },
                ],
            )
        )
    for t in ("101", "102", "103", "104"):
        fra_tracks.append(
            make_track(
                t,
                length_m=210.0,
                level="tief",
                zone="tief",
                island_group=fra_islands.get(t),
                ifopt_prefixes=["de:06412:20"],
                is_stub_end=False,
                axis_bearing_deg=249.0,
            )
        )
    add_station(
        eva="8000105",
        ifopt_prefixes=["de:06412:10", "de:06412:20"],
        name="Frankfurt (Main) Hbf",
        hub_key="frankfurt main hbf",
        tracks=fra_tracks,
    )

    # 6. München Hbf (surface Kopfbahnhof 5..36 + tief 1..2)
    muc_islands = island_map_from_groups(hub_islands.get("muenchen hbf", []))
    muc_tracks = []
    for t_num in range(5, 37):
        t = str(t_num)
        if t_num <= 10:
            zone, L = "Gl.5-10", 340.0
        elif t_num <= 26:
            zone, L = "main", 410.0
        else:
            zone, L = "Gl.27-36", 340.0
        muc_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone=zone,
                island_group=muc_islands.get(t),
                ifopt_prefixes=["de:09162:100"],
                is_stub_end=True,
                buffer_stop_s_m=0.0,
                axis_bearing_deg=278.0,
                portals=[
                    {
                        "s_m": 0.0,
                        "kind": "ConcourseHead",
                        "connects_zones": [zone, "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.85,
                    },
                    {
                        "s_m": 55.0,
                        "kind": "Underpass",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.15,
                    },
                ],
            )
        )
    for t in ("1", "2"):
        muc_tracks.append(
            make_track(
                t,
                length_m=210.0,
                level="tief",
                zone="tief",
                island_group="1_2",
                ifopt_prefixes=["de:09162:100"],
                is_stub_end=False,
                axis_bearing_deg=117.0,
            )
        )
    add_station(
        eva="8000261",
        ifopt_prefixes=["de:09162:100"],
        name="München Hbf",
        hub_key="muenchen hbf",
        tracks=muc_tracks,
    )

    # 7. Leipzig Hbf (surface Kopfbahnhof 3..23 + City-Tunnel tief 1..2)
    lej_islands = island_map_from_groups(hub_islands.get("leipzig hbf", []))
    lej_tracks = []
    for t_num in range(3, 24):
        t = str(t_num)
        L = 330.0 if t_num <= 5 or t_num >= 22 else 410.0
        lej_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=lej_islands.get(t),
                ifopt_prefixes=["de:14713:8010205"],
                is_stub_end=True,
                buffer_stop_s_m=0.0,
                axis_bearing_deg=354.0,
                portals=[
                    {
                        "s_m": 0.0,
                        "kind": "ConcourseHead",
                        "connects_zones": ["main", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 1.0,
                    }
                ],
            )
        )
    for t in ("1", "2"):
        lej_tracks.append(
            make_track(
                t,
                length_m=210.0,
                level="tief",
                zone="tief",
                island_group="1_2",
                ifopt_prefixes=["de:14713:8098205"],
                is_stub_end=False,
                axis_bearing_deg=182.0,
            )
        )
    add_station(
        eva="8010205",
        ifopt_prefixes=["de:14713:8010205", "de:14713:8098205"],
        name="Leipzig Hbf",
        hub_key="leipzig hbf",
        tracks=lej_tracks,
    )

    # 8. Hamburg Hbf (all through tracks, Wandelhalle + Südsteg overpasses)
    ham_islands = island_map_from_groups(hub_islands.get("hamburg hbf", []))
    ham_tracks = []
    for t in ("5", "6", "7", "8", "11", "12", "13", "14"):
        L = 410.0
        ham_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=ham_islands.get(t),
                ifopt_prefixes=["de:02000:10950"],
                is_stub_end=False,
                axis_bearing_deg=170.0,
                portals=[
                    {
                        "s_m": 95.0,
                        "kind": "Overpass",
                        "connects_zones": ["main", "S-Bahn"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.55,
                    },
                    {
                        "s_m": 310.0,
                        "kind": "Overpass",
                        "connects_zones": ["main", "S-Bahn"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.45,
                    },
                ],
            )
        )
    for t in ("1", "2", "3", "4"):
        lvl = "tief" if t in ("1", "2") else "surface"
        ham_tracks.append(
            make_track(
                t,
                length_m=210.0,
                level=lvl,
                zone="S-Bahn",
                island_group=ham_islands.get(t),
                ifopt_prefixes=["de:02000:10950"],
                is_stub_end=False,
                axis_bearing_deg=170.0,
                portals=[
                    {
                        "s_m": 105.0,
                        "kind": "Underpass" if lvl == "tief" else "Overpass",
                        "connects_zones": ["main", "S-Bahn"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 1.0,
                    }
                ],
            )
        )
    add_station(
        eva="8002549",
        ifopt_prefixes=["de:02000:10950"],
        name="Hamburg Hbf",
        hub_key="hamburg hbf",
        tracks=ham_tracks,
    )

    # 9. Berlin Hbf (oben Stadtbahn 11..16 + tief Tiergartentunnel 1..8)
    ber_islands = island_map_from_groups(hub_islands.get("berlin hbf", []))
    ber_tracks = []
    for t in ("11", "12", "13", "14", "15", "16"):
        L = 410.0 if t in ("11", "12", "13", "14") else 210.0
        ber_tracks.append(
            make_track(
                t,
                length_m=L,
                level="oben",
                zone="oben",
                island_group=ber_islands.get(t),
                ifopt_prefixes=["de:11000:900003201"],
                is_stub_end=False,
                axis_bearing_deg=82.0,
                portals=[
                    {
                        "s_m": round(L * 0.50, 1),
                        "kind": "Escalator",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.70,
                    },
                    {
                        "s_m": round(L * 0.25, 1),
                        "kind": "Elevator",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.15,
                    },
                    {
                        "s_m": round(L * 0.75, 1),
                        "kind": "Stairs",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": False,
                        "weight": 0.15,
                    },
                ],
            )
        )
    for t in ("1", "2", "3", "4", "5", "6", "7", "8"):
        L = 410.0
        ber_tracks.append(
            make_track(
                t,
                length_m=L,
                level="tief",
                zone="tief",
                island_group=ber_islands.get(t),
                ifopt_prefixes=["de:11000:900003201"],
                is_stub_end=False,
                axis_bearing_deg=174.0,
                portals=[
                    {
                        "s_m": 205.0,
                        "kind": "Escalator",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.70,
                    },
                    {
                        "s_m": 120.0,
                        "kind": "Elevator",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.15,
                    },
                    {
                        "s_m": 290.0,
                        "kind": "Stairs",
                        "connects_zones": ["oben", "tief"],
                        "connects_tracks": [],
                        "step_free": False,
                        "weight": 0.15,
                    },
                ],
            )
        )
    add_station(
        eva="8011160",
        ifopt_prefixes=["de:11000:900003201"],
        name="Berlin Hbf",
        hub_key="berlin hbf",
        tracks=ber_tracks,
    )

    # 10. Köln Hbf
    kln_islands = island_map_from_groups(hub_islands.get("koeln hbf", []))
    kln_tracks = []
    for t_num in range(1, 12):
        t = str(t_num)
        L = 210.0 if t_num >= 10 else 410.0
        kln_tracks.append(
            make_track(
                t,
                length_m=L,
                level="surface",
                zone="main",
                island_group=kln_islands.get(t),
                ifopt_prefixes=["de:05315:11201"],
                is_stub_end=False,
                axis_bearing_deg=85.0,
                portals=[
                    {
                        "s_m": round(L * 0.45, 1),
                        "kind": "Underpass",
                        "connects_zones": ["main"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.70,
                    },
                    {
                        "s_m": round(L * 0.25, 1),
                        "kind": "Underpass",
                        "connects_zones": ["main"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 0.30,
                    },
                ],
            )
        )
    add_station(
        eva="8000207",
        ifopt_prefixes=["de:05315:11201"],
        name="Köln Hbf",
        hub_key="koeln hbf",
        tracks=kln_tracks,
    )

    # 11. Köln Messe/Deutz (upper 1..10 + lower Gl.11-12)
    kmd_islands = island_map_from_groups(hub_islands.get("koeln messe deutz", []))
    kmd_tracks = []
    for t in ("1", "2", "4", "5", "7", "8", "9", "10"):
        kmd_tracks.append(
            make_track(
                t,
                length_m=320.0 if t in ("4", "5", "7", "8") else 210.0,
                level="oben",
                zone="main",
                island_group=kmd_islands.get(t),
                ifopt_prefixes=["de:05315:11901"],
                is_stub_end=False,
                axis_bearing_deg=85.0,
                portals=[
                    {
                        "s_m": 160.0 if t in ("4", "5", "7", "8") else 105.0,
                        "kind": "Underpass",
                        "connects_zones": ["main", "Gl.11-12"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 1.0,
                    }
                ],
            )
        )
    for t in ("11", "12"):
        kmd_tracks.append(
            make_track(
                t,
                length_m=410.0,
                level="tief",
                zone="Gl.11-12",
                island_group="11_12",
                ifopt_prefixes=["de:05315:11901"],
                is_stub_end=False,
                axis_bearing_deg=145.0,
                portals=[
                    {
                        "s_m": 205.0,
                        "kind": "Underpass",
                        "connects_zones": ["main", "Gl.11-12"],
                        "connects_tracks": [],
                        "step_free": True,
                        "weight": 1.0,
                    }
                ],
            )
        )
    add_station(
        eva="8003368",
        ifopt_prefixes=["de:05315:11901"],
        name="Köln Messe/Deutz",
        hub_key="koeln messe deutz",
        tracks=kmd_tracks,
    )

    # 12. Remaining Tier-1 hubs (through stations + Dresden hybrid)
    tier1_through_specs: list[tuple[str, str, str, str, float, list[tuple[str, float, str, str]]]] = [
        (
            "8011162",
            "de:11000:900120003",
            "Berlin Ostkreuz",
            "berlin ostkreuz",
            291.0,
            [(str(t), 210.0, "oben" if t >= 11 else "surface", "main") for t in (1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14)],
        ),
        (
            "8011113",
            "de:11000:900058101",
            "Berlin Südkreuz",
            "berlin suedkreuz",
            11.0,
            [(str(t), 400.0 if 3 <= t <= 8 else 210.0, "oben" if t >= 11 else "surface", "main") for t in (1, 2, 3, 4, 5, 6, 7, 8, 11, 12)],
        ),
        (
            "8000050",
            "de:04011:13927",
            "Bremen Hbf",
            "bremen hbf",
            319.0,
            [(str(t), 380.0 if t <= 9 else 240.0, "surface", "main") for t in (1, 2, 3, 5, 6, 7, 8, 9, 10)],
        ),
        (
            "8000080",
            "de:05913:131",
            "Dortmund Hbf",
            "dortmund hbf",
            255.0,
            [(str(t), 400.0 if t in (8, 10, 11, 16, 18, 20, 21, 23) else 250.0, "surface", "main") for t in (2, 3, 4, 5, 6, 7, 8, 10, 11, 16, 18, 20, 21, 23, 26, 31)],
        ),
        (
            "8000085",
            "de:05111:18235",
            "Düsseldorf Hbf",
            "duesseldorf hbf",
            0.0,
            [(str(t), 400.0 if 9 <= t <= 20 else 250.0, "surface", "main") for t in (4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)],
        ),
        (
            "8010101",
            "de:16051:8010101",
            "Erfurt Hbf",
            "erfurt hbf",
            84.0,
            [(str(t), 400.0 if t <= 8 else 280.0, "surface", "main") for t in range(1, 11)],
        ),
        (
            "8000098",
            "de:05113:9289",
            "Essen Hbf",
            "essen hbf",
            78.0,
            [(str(t), 400.0 if t in (1, 2, 4, 6, 7, 9) else 250.0, "surface", "main") for t in (1, 2, 4, 6, 7, 9, 10, 12, 21, 22)],
        ),
        (
            "8070003",
            "de:06412:11511",
            "Frankfurt (M) Flughafen Fernbf",
            "frankfurt am main flughafen fernbahnhof",
            34.0,
            [(str(t), 410.0, "surface", "main") for t in (4, 5, 6, 7)],
        ),
        (
            "8000152",
            "de:03241:31",
            "Hannover Hbf",
            "hannover hbf",
            90.0,
            [(str(t), 410.0 if t <= 12 else 300.0, "surface", "main") for t in (1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14)],
        ),
        (
            "8000191",
            "de:08212:90",
            "Karlsruhe Hbf",
            "karlsruhe hbf",
            78.0,
            [(str(t), 410.0 if t <= 14 else 210.0, "surface", "main" if t <= 14 else "Vorplatz") for t in (*range(1, 15), 101, 102)],
        ),
        (
            "8000240",
            "de:07315:9037",
            "Mainz Hbf",
            "mainz hbf",
            122.0,
            [(str(t), 400.0 if t <= 8 else 240.0, "surface", "main") for t in (1, 2, 3, 4, 5, 6, 8, 11)],
        ),
        (
            "8000263",
            "de:05515:41000",
            "Münster (Westf) Hbf",
            "muenster westf hbf",
            172.0,
            [(str(t), 400.0 if t in (2, 3, 4, 8, 9, 12) else 280.0, "surface", "main") for t in (2, 3, 4, 8, 9, 12, 14, 17)],
        ),
        (
            "8000284",
            "de:09564:510",
            "Nürnberg Hbf",
            "nuernberg hbf",
            292.0,
            [(str(t), 410.0 if 4 <= t <= 19 else 280.0, "surface", "main") for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)],
        ),
        (
            "8000170",
            "de:08421:1008",
            "Ulm Hbf",
            "ulm hbf",
            113.0,
            [(str(t), 400.0 if t <= 7 else 250.0, "surface", "main") for t in range(1, 9)],
        ),
        (
            "8000260",
            "de:09663:177",
            "Würzburg Hbf",
            "wuerzburg hbf",
            99.0,
            [(str(t), 400.0 if t <= 9 else 280.0, "surface", "main") for t in range(1, 12)],
        ),
    ]
    for eva, ifopt, name, hk, bearing, track_specs in tier1_through_specs:
        imap = island_map_from_groups(hub_islands.get(hk, []))
        tracks = [
            make_track(
                t,
                length_m=L,
                level=lvl,
                zone=zone,
                island_group=imap.get(t),
                ifopt_prefixes=[ifopt],
                is_stub_end=False,
                axis_bearing_deg=bearing,
            )
            for (t, L, lvl, zone) in track_specs
        ]
        add_station(eva=eva, ifopt_prefixes=[ifopt], name=name, hub_key=hk, tracks=tracks)

    # Dresden Hbf (hybrid: center hall bay tracks 1..3 + outer through tracks 8..14)
    drs_islands = island_map_from_groups(hub_islands.get("dresden hbf", []))
    drs_tracks = []
    for t in ("1", "2", "3"):
        drs_tracks.append(
            make_track(
                t,
                length_m=320.0,
                level="surface",
                zone="main",
                island_group=drs_islands.get(t),
                ifopt_prefixes=["de:14612:28"],
                is_stub_end=True,
                buffer_stop_s_m=0.0,
                axis_bearing_deg=13.0,
            )
        )
    for t in ("8", "9", "10", "11", "12", "13", "14"):
        drs_tracks.append(
            make_track(
                t,
                length_m=400.0,
                level="surface",
                zone="main",
                island_group=drs_islands.get(t),
                ifopt_prefixes=["de:14612:28"],
                is_stub_end=False,
                axis_bearing_deg=13.0,
            )
        )
    add_station(
        eva="8010085",
        ifopt_prefixes=["de:14612:28"],
        name="Dresden Hbf",
        hub_key="dresden hbf",
        tracks=drs_tracks,
    )

    # 13. Remaining 10 Kopfbahnhof stations from cross_border_stations.json
    kopfbahnhof_specs: list[tuple[str, str, str, str, float, list[tuple[str, float, str, bool, str | None]]]] = [
        (
            "8000028",
            "de:09462:22000",
            "Bayreuth Hbf",
            "bayreuth hbf",
            26.0,
            [(str(t), 240.0, "surface", True, None) for t in range(1, 6)],
        ),
        (
            "8000110",
            "de:08237:1050",
            "Freudenstadt Hbf",
            "freudenstadt hbf",
            302.0,
            [(str(t), 210.0, "surface", True, "2_3" if t >= 2 else "1") for t in range(1, 4)],
        ),
        (
            "8002553",
            "de:02000:8002553",
            "Hamburg-Altona",
            "hamburg altona",
            44.0,
            [
                *[(str(t), 210.0, "tief", False, "1_2" if t <= 2 else "3_4") for t in range(1, 5)],
                *[(str(t), 410.0, "surface", True, f"{5 + 2*((t-5)//2)}_{6 + 2*((t-5)//2)}") for t in range(5, 13)],
            ],
        ),
        (
            "8002924",
            "de:09464:19",
            "Hof Hbf",
            "hof hbf",
            172.0,
            [(str(t), 300.0, "surface", True, None) for t in range(1, 11)],
        ),
        (
            "8000193",
            "de:06611:200001",
            "Kassel Hbf",
            "kassel hbf",
            259.0,
            [
                *[(str(t), 160.0, "tief", False, "1_2") for t in (1, 2)],
                *[(str(t), 320.0, "surface", True, None) for t in range(4, 13)],
            ],
        ),
        (
            "8000199",
            "de:01002:49079",
            "Kiel Hbf",
            "kiel hbf",
            134.0,
            [(str(t), 360.0 if t <= 6 else 240.0, "surface", True, f"{1 + 2*((t-1)//2)}_{2 + 2*((t-1)//2)}") for t in range(1, 9)],
        ),
        (
            "8000230",
            "de:09776:1546",
            "Lindau-Insel",
            "lindau insel",
            63.0,
            [(str(t), 260.0, "surface", True, f"{1 + 2*((t-1)//2)}_{2 + 2*((t-1)//2)}") for t in range(1, 9)],
        ),
        (
            "8003778",
            "de:01003:58104",
            "Lübeck-Travemünde Strand",
            "luebeck travemuende strand",
            223.0,
            [(str(t), 210.0, "surface", True, "1_2") for t in (1, 2)],
        ),
        (
            "8010338",
            "de:13073:10401",
            "Stralsund Hbf",
            "stralsund hbf",
            60.0,
            [(str(t), 340.0, "surface", True, None) for t in range(1, 7)],
        ),
        (
            "8000250",
            "de:06414:6907",
            "Wiesbaden Hbf",
            "wiesbaden hbf",
            165.0,
            [(str(t), 360.0 if t <= 8 else 240.0, "surface", True, None) for t in range(1, 12)],
        ),
    ]
    for eva, ifopt, name, hk, bearing, track_specs in kopfbahnhof_specs:
        tracks = [
            make_track(
                t,
                length_m=L,
                level=lvl,
                zone="tief" if lvl == "tief" else "main",
                island_group=ig,
                ifopt_prefixes=[ifopt],
                is_stub_end=stub,
                buffer_stop_s_m=0.0 if stub else None,
                axis_bearing_deg=bearing,
            )
            for (t, L, lvl, stub, ig) in track_specs
        ]
        add_station(eva=eva, ifopt_prefixes=[ifopt], name=name, hub_key=hk, tracks=tracks)

    return stations


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def load_openstation_netex(path: Path) -> dict[str, dict[str, Any]]:
    """Parse optional DB InfraGO OpenStation NeTEx XML/ZIP (CC0) into station/quay overrides."""
    xml_docs: list[bytes] = []
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for member in sorted(zf.namelist()):
                if member.lower().endswith(".xml"):
                    xml_docs.append(zf.read(member))
    else:
        xml_docs.append(path.read_bytes())

    extracted: dict[str, dict[str, Any]] = {}
    for raw_xml in xml_docs:
        root = ET.fromstring(raw_xml)
        for sp in root.iter():
            if _strip_ns(sp.tag) != "StopPlace":
                continue
            sp_name = ""
            ifopt_prefix = None
            quays: list[dict[str, Any]] = []
            for child in sp:
                ctag = _strip_ns(child.tag)
                if ctag == "Name" and child.text:
                    sp_name = child.text.strip()
                elif ctag == "PrivateCode" and child.text:
                    val = child.text.strip()
                    if val.count(":") >= 2:
                        ifopt_prefix = ":".join(val.split(":")[:3])
                elif ctag == "quays":
                    for q in child:
                        if _strip_ns(q.tag) != "Quay":
                            continue
                        q_name = ""
                        q_len = None
                        for qc in q:
                            qct = _strip_ns(qc.tag)
                            if qct in ("PublicCode", "Name") and qc.text and not q_name:
                                q_name = qc.text.strip()
                            elif qct == "Length" and qc.text:
                                try:
                                    q_len = float(qc.text.strip())
                                except ValueError:
                                    pass
                        t_base = normalize_track_base(q_name)
                        if t_base and q_len and q_len > 0:
                            quays.append(
                                make_track(
                                    t_base,
                                    length_m=q_len,
                                    ifopt_prefixes=[ifopt_prefix] if ifopt_prefix else [],
                                    provenance="openstation_netex",
                                    license_tag="cc0",
                                )
                            )
            if ifopt_prefix and quays:
                extracted[ifopt_prefix] = {
                    "name": sp_name or ifopt_prefix,
                    "ifopt_prefixes": [ifopt_prefix],
                    "provenance": "openstation_netex",
                    "license_tag": "cc0",
                    "tracks": quays,
                }
    return extracted


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return round((math.degrees(math.atan2(y, x)) + 360.0) % 360.0, 1)


def _polyline_length_m(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    return sum(_haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:]))


def _project_point_onto_polyline(
    lat: float,
    lon: float,
    pts: list[tuple[float, float]],
) -> tuple[float, float]:
    """Return `(along_s_m, perp_dist_m)` of `(lat, lon)` projected onto polyline `pts`."""
    if not pts:
        return (0.0, float("inf"))
    if len(pts) == 1:
        return (0.0, _haversine_m(lat, lon, pts[0][0], pts[0][1]))
    ref_lat = math.radians(sum(p[0] for p in pts) / len(pts))
    m_per_lat = 111_320.0
    m_per_lon = 111_320.0 * max(0.1, math.cos(ref_lat))

    def to_xy(la: float, lo: float) -> tuple[float, float]:
        return ((lo - pts[0][1]) * m_per_lon, (la - pts[0][0]) * m_per_lat)

    px, py = to_xy(lat, lon)
    best_dist = float("inf")
    best_s = 0.0
    cum_s = 0.0
    for a, b in zip(pts, pts[1:]):
        ax, ay = to_xy(a[0], a[1])
        bx, by = to_xy(b[0], b[1])
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        seg_len = math.sqrt(seg_len_sq)
        if seg_len_sq <= 1e-9:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
        cx, cy = ax + t * dx, ay + t * dy
        d = math.hypot(px - cx, py - cy)
        if d < best_dist:
            best_dist = d
            best_s = cum_s + t * seg_len
        cum_s += seg_len
    return (best_s, best_dist)


def _default_station_anchors() -> list[tuple[str, float, float]]:
    anchors: list[tuple[str, float, float]] = [
        ("de:07338:3430", 49.392911, 8.364948),   # Schifferstadt
        ("de:08115:4510", 48.523555, 8.827658),   # Bondorf (b Herrenberg)
        ("de:08111:6118", 48.783002, 9.179811),   # Stuttgart Hbf (tief)
        ("de:06412:2930", 50.051218, 8.571250),   # Frankfurt Flughafen Regionalbf
        ("de:09462:22000", 49.949613, 11.579985), # Bayreuth Hbf
        ("de:08237:1050", 48.460325, 8.428807),   # Freudenstadt Hbf
        ("de:09464:19", 50.307743, 11.923067),    # Hof Hbf
        ("de:06611:200001", 51.318257, 9.489498), # Kassel Hbf
        ("de:09776:1546", 47.544738, 9.680303),   # Lindau-Insel
        ("de:01003:58104", 53.964636, 10.875931), # Lübeck-Travemünde Strand
        ("de:13073:10401", 54.308626, 13.077318), # Stralsund Hbf
        ("de:06414:6907", 50.070788, 8.243728),   # Wiesbaden Hbf
    ]
    if DEFAULT_OPENBOARDS_HUBS.is_file():
        ob = json.loads(DEFAULT_OPENBOARDS_HUBS.read_text(encoding="utf-8"))
        for h in ob.get("hubs", []):
            pfx = h.get("ifopt_prefix")
            lat, lon = h.get("lat"), h.get("lon")
            if pfx and isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
                anchors.append((pfx, float(lat), float(lon)))
    return anchors


def _parse_osm_level(tags: dict[str, str]) -> str:
    raw = (tags.get("level") or tags.get("layer") or "").strip().split(";", 1)[0]
    try:
        val = float(raw)
        if val < 0:
            return "tief"
        if val >= 2:
            return "oben"
    except ValueError:
        pass
    return "surface"


def _parse_osm_track_tokens(tags: dict[str, str]) -> list[str]:
    raw = (
        tags.get("ref")
        or tags.get("local_ref")
        or tags.get("railway:track_ref")
        or tags.get("platform")
        or ""
    )
    out: list[str] = []
    for part in re.split(r"[;/,]", raw):
        norm = normalize_track_base(part)
        if norm and re.match(r"^\d+[a-zA-Z]?$", norm) and norm not in out:
            out.append(norm)
    return out


def _parse_osm_ne5_caption(tags: dict[str, str]) -> int | None:
    raw = (
        tags.get("railway:signal:stop:caption")
        or tags.get("railway:signal:stop:height")
        or tags.get("caption")
        or ""
    ).strip()
    m = re.search(r"(\d+)", raw)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return None


def _osm_portal_spec(tags: dict[str, str]) -> tuple[str, bool, float] | None:
    conveying = (tags.get("conveying") or "").strip().lower()
    if conveying and conveying not in ("no", "false", "0"):
        return ("Escalator", True, 0.5)
    hw = (tags.get("highway") or "").strip().lower()
    if hw == "elevator":
        return ("Elevator", True, 0.3)
    if hw == "steps":
        return ("Stairs", False, 0.4)
    if (tags.get("ramp") or "").strip().lower() in ("yes", "true", "1"):
        return ("Ramp", True, 0.4)
    if (tags.get("bridge") or "").strip().lower() in ("yes", "viaduct"):
        return ("Overpass", True, 0.6)
    if (tags.get("tunnel") or "").strip().lower() in ("yes", "building_passage"):
        return ("Underpass", True, 0.6)
    if (tags.get("railway") or "").strip().lower() == "subway_entrance":
        return ("Underpass", True, 0.5)
    return None


def _ifopt_prefix_from_tags(tags: dict[str, str]) -> str | None:
    for k in ("ref:IFOPT", "ifopt", "ref:station"):
        v = (tags.get(k) or "").strip()
        parts = [p for p in v.split(":") if p]
        if len(parts) >= 3:
            return ":".join(parts[:3])
    return None


def _elements_from_geojson(fc: dict[str, Any]) -> list[dict[str, Any]]:
    elements: list[dict[str, Any]] = []
    for feat in fc.get("features", []):
        props = dict(feat.get("properties") or {})
        tags = {str(k): str(v) for k, v in props.items() if v is not None and not str(k).startswith("@")}
        if not tags:
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        if gtype == "Point" and len(coords) >= 2:
            elements.append({"type": "node", "lat": float(coords[1]), "lon": float(coords[0]), "tags": tags})
        elif gtype == "LineString":
            pts = [{"lat": float(c[1]), "lon": float(c[0])} for c in coords if len(c) >= 2]
            if pts:
                elements.append({"type": "way", "geometry": pts, "tags": tags})
        elif gtype == "Polygon" and coords:
            ring = coords[0]
            pts = [{"lat": float(c[1]), "lon": float(c[0])} for c in ring if len(c) >= 2]
            if pts:
                elements.append({"type": "way", "geometry": pts, "tags": tags})
        elif gtype == "MultiLineString" and coords:
            for line in coords:
                pts = [{"lat": float(c[1]), "lon": float(c[0])} for c in line if len(c) >= 2]
                if pts:
                    elements.append({"type": "way", "geometry": pts, "tags": tags})
    return elements


def _elements_from_osm_xml(raw_xml: bytes) -> list[dict[str, Any]]:
    root = ET.fromstring(raw_xml)
    node_coords: dict[str, tuple[float, float]] = {}
    elements: list[dict[str, Any]] = []
    for el in root:
        if el.tag == "node" and "id" in el.attrib and "lat" in el.attrib and "lon" in el.attrib:
            lat = float(el.attrib["lat"])
            lon = float(el.attrib["lon"])
            node_coords[el.attrib["id"]] = (lat, lon)
            tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag") if "k" in t.attrib and "v" in t.attrib}
            if tags:
                elements.append({"type": "node", "lat": lat, "lon": lon, "tags": tags})
        elif el.tag == "way":
            tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag") if "k" in t.attrib and "v" in t.attrib}
            if not tags:
                continue
            pts = []
            for nd in el.findall("nd"):
                ref = nd.attrib.get("ref")
                if ref and ref in node_coords:
                    la, lo = node_coords[ref]
                    pts.append({"lat": la, "lon": lo})
            if pts:
                elements.append({"type": "way", "geometry": pts, "tags": tags})
    return elements


def load_osm_input(
    path: Path,
    *,
    station_anchors: list[tuple[str, float, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse optional OSM Overpass JSON, GeoJSON, XML, or .osm.pbf (via osmium) under ODbL v1.0."""
    suffix = path.suffix.lower()
    data: dict[str, Any] | None = None
    if suffix in (".json", ".geojson"):
        data = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".pbf":
        osmium_bin = shutil.which("osmium")
        if osmium_bin is None:
            print(
                f"note: skipping binary .osm.pbf ({path}) because 'osmium' CLI is not installed; "
                "pass an Overpass/osmium GeoJSON/JSON extract to fuse OSM data.",
                file=sys.stderr,
            )
            return {}
        res = subprocess.run(
            [osmium_bin, "export", str(path), "-f", "geojson"],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
    elif suffix in (".osm", ".xml"):
        data = {"elements": _elements_from_osm_xml(path.read_bytes())}

    if not data:
        return {}
    if "stations" in data and isinstance(data["stations"], dict):
        return data["stations"]

    if data.get("type") == "FeatureCollection":
        elements = _elements_from_geojson(data)
    else:
        elements = list(data.get("elements") or [])
    if not elements:
        return {}

    anchors = station_anchors if station_anchors is not None else _default_station_anchors()

    def match_station_prefix(tags: dict[str, str], lat: float | None, lon: float | None) -> str | None:
        explicit = _ifopt_prefix_from_tags(tags)
        if explicit:
            return explicit
        if lat is None or lon is None or not anchors:
            return None
        best_pfx = None
        best_d = 450.0
        for pfx, ala, alo in anchors:
            d = _haversine_m(lat, lon, ala, alo)
            if d < best_d:
                best_d = d
                best_pfx = pfx
        return best_pfx

    def element_points(el: dict[str, Any]) -> list[tuple[float, float]]:
        if isinstance(el.get("geometry"), list) and el["geometry"]:
            return [(float(p["lat"]), float(p["lon"])) for p in el["geometry"] if "lat" in p and "lon" in p]
        if "lat" in el and "lon" in el:
            return [(float(el["lat"]), float(el["lon"]))]
        if isinstance(el.get("center"), dict) and "lat" in el["center"] and "lon" in el["center"]:
            return [(float(el["center"]["lat"]), float(el["center"]["lon"]))]
        return []

    # Pass 1: Collect platform geometries per station IFOPT prefix.
    platforms_by_pfx: dict[str, list[dict[str, Any]]] = {}
    aux_elements: list[tuple[str, dict[str, str], list[tuple[float, float]]]] = []

    for el in elements:
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        pts = element_points(el)
        if not pts:
            continue
        clat = sum(p[0] for p in pts) / len(pts)
        clon = sum(p[1] for p in pts) / len(pts)
        pfx = match_station_prefix(tags, clat, clon)
        if not pfx:
            continue

        rw = (tags.get("railway") or "").strip().lower()
        pt = (tags.get("public_transport") or "").strip().lower()
        if rw in ("platform", "platform_edge") or (pt == "platform" and tags.get("train") != "no"):
            tracks = _parse_osm_track_tokens(tags)
            if not tracks:
                continue
            # If polygon ring (closed), compute axis across farthest span or half-perimeter.
            if len(pts) >= 4 and _haversine_m(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1]) < 2.0:
                # Closed polygon: find pair of vertices with maximum separation for platform axis.
                best_pair = (pts[0], pts[len(pts) // 2])
                best_len = 0.0
                for i in range(len(pts)):
                    for j in range(i + 1, len(pts)):
                        d = _haversine_m(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
                        if d > best_len:
                            best_len = d
                            best_pair = (pts[i], pts[j])
                axis_pts = [best_pair[0], best_pair[1]]
                length_m = round(best_len, 1)
            else:
                axis_pts = pts
                length_m = round(_polyline_length_m(axis_pts), 1)
            if length_m < 10.0:
                try:
                    length_m = float(tags.get("length", "210.0"))
                except ValueError:
                    length_m = 210.0
            bearing = _bearing_deg(axis_pts[0][0], axis_pts[0][1], axis_pts[-1][0], axis_pts[-1][1]) if len(axis_pts) >= 2 else None
            level = _parse_osm_level(tags)
            island_group = "_".join(sorted(tracks, key=track_sort_key)) if len(tracks) >= 2 else None
            platforms_by_pfx.setdefault(pfx, []).append(
                {
                    "tracks": tracks,
                    "level": level,
                    "island_group": island_group,
                    "axis_pts": axis_pts,
                    "length_m": max(10.0, length_m),
                    "bearing": bearing,
                    "is_stub_end": False,
                    "buffer_stop_s_m": None,
                    "portals": [],
                    "ne5_boards": [],
                    "sectors": [],
                }
            )
        else:
            aux_elements.append((pfx, tags, pts))

    # Pass 2: Attach buffer_stop, Ne 5 boards, portals, and platform sections onto platforms.
    for pfx, tags, pts in aux_elements:
        plats = platforms_by_pfx.get(pfx)
        if not plats:
            continue
        rw = (tags.get("railway") or "").strip().lower()
        sig_stop = (tags.get("railway:signal:stop") or "").strip().upper()
        sec_tag = (tags.get("railway:platform:section") or "").strip()
        portal_spec = _osm_portal_spec(tags)

        mid_lat = sum(p[0] for p in pts) / len(pts)
        mid_lon = sum(p[1] for p in pts) / len(pts)

        if rw == "buffer_stop":
            for plat in plats:
                L = plat["length_m"]
                s_proj, perp = _project_point_onto_polyline(mid_lat, mid_lon, plat["axis_pts"])
                if perp <= 35.0 and (s_proj <= 35.0 or (L - s_proj) <= 35.0):
                    plat["is_stub_end"] = True
                    plat["buffer_stop_s_m"] = 0.0 if s_proj <= L / 2.0 else round(L, 1)
        elif sig_stop == "DE-ESO:NE5":
            cap = _parse_osm_ne5_caption(tags)
            dir_tag = (tags.get("railway:signal:direction") or "").strip().lower()
            for plat in plats:
                L = plat["length_m"]
                s_proj, perp = _project_point_onto_polyline(mid_lat, mid_lon, plat["axis_pts"])
                if perp <= 25.0:
                    s_clamped = round(max(0.0, min(L, s_proj)), 1)
                    if dir_tag == "backward":
                        toward_inc = False
                    elif dir_tag == "forward":
                        toward_inc = True
                    else:
                        toward_inc = s_clamped >= L / 2.0
                    plat["ne5_boards"].append(
                        {"s_m": s_clamped, "caption_m": cap, "toward_increasing_s": toward_inc}
                    )
        elif rw == "platform_section" or sec_tag:
            label = (tags.get("ref") or sec_tag or "").strip().upper()
            if label:
                for plat in plats:
                    L = plat["length_m"]
                    if len(pts) >= 2:
                        s0, d0 = _project_point_onto_polyline(pts[0][0], pts[0][1], plat["axis_pts"])
                        s1, d1 = _project_point_onto_polyline(pts[-1][0], pts[-1][1], plat["axis_pts"])
                        if min(d0, d1) <= 25.0:
                            lo, hi = round(max(0.0, min(s0, s1)), 1), round(min(L, max(s0, s1)), 1)
                            if hi - lo >= 5.0:
                                plat["sectors"].append({"label": label, "s_start_m": lo, "s_end_m": hi})
                    else:
                        s_proj, perp = _project_point_onto_polyline(mid_lat, mid_lon, plat["axis_pts"])
                        if perp <= 25.0:
                            lo = round(max(0.0, s_proj - 25.0), 1)
                            hi = round(min(L, s_proj + 25.0), 1)
                            if hi - lo >= 5.0:
                                plat["sectors"].append({"label": label, "s_start_m": lo, "s_end_m": hi})
        elif portal_spec is not None:
            kind, step_free, weight = portal_spec
            for plat in plats:
                L = plat["length_m"]
                s_proj, perp = _project_point_onto_polyline(mid_lat, mid_lon, plat["axis_pts"])
                if perp <= 25.0:
                    plat["portals"].append(
                        {
                            "s_m": round(max(0.0, min(L, s_proj)), 1),
                            "kind": kind,
                            "connects_zones": ["tief" if plat["level"] == "tief" else "main"],
                            "connects_tracks": [],
                            "step_free": step_free,
                            "weight": weight,
                        }
                    )

    extracted: dict[str, dict[str, Any]] = {}
    for pfx, plats in platforms_by_pfx.items():
        track_objs: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for plat in plats:
            portals = plat["portals"] or None
            ne5 = plat["ne5_boards"] or None
            sectors = sorted(plat["sectors"], key=lambda s: (s["s_start_m"], s["label"]))
            for t in plat["tracks"]:
                key = (t, plat["level"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                track_objs.append(
                    make_track(
                        t,
                        length_m=plat["length_m"],
                        level=plat["level"],
                        zone="tief" if plat["level"] == "tief" else "main",
                        island_group=plat["island_group"],
                        ifopt_prefixes=[pfx],
                        is_stub_end=plat["is_stub_end"],
                        buffer_stop_s_m=plat["buffer_stop_s_m"],
                        axis_bearing_deg=plat["bearing"],
                        portals=portals,
                        ne5_boards=ne5,
                        sectors=sectors,
                        provenance="osm",
                        license_tag="odbl_1",
                    )
                )
        if track_objs:
            extracted[pfx] = {
                "ifopt_prefixes": [pfx],
                "provenance": "osm",
                "license_tag": "odbl_1",
                "tracks": track_objs,
            }
    return extracted


def load_delfi_gtfs(path: Path) -> dict[str, dict[str, Any]]:
    """Extract track codes, levels, and coordinates from DELFI GTFS (CC BY 4.0)."""
    level_index_by_id: dict[str, int] = {}
    stops_rows: list[dict[str, str]] = []

    def read_csv_from_handle(handle: io.TextIOBase) -> list[dict[str, str]]:
        return list(csv.DictReader(handle))

    if path.is_dir():
        lvl_file = path / "levels.txt"
        if lvl_file.is_file():
            with lvl_file.open("r", encoding="utf-8-sig") as f:
                for row in read_csv_from_handle(f):
                    try:
                        level_index_by_id[row["level_id"].strip()] = int(row["level_index"].strip())
                    except (KeyError, ValueError):
                        pass
        stops_file = path / "stops.txt"
        if stops_file.is_file():
            with stops_file.open("r", encoding="utf-8-sig") as f:
                stops_rows = read_csv_from_handle(f)
    else:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if "levels.txt" in names:
                with zf.open("levels.txt") as f:
                    for row in read_csv_from_handle(io.TextIOWrapper(f, "utf-8-sig")):
                        try:
                            level_index_by_id[row["level_id"].strip()] = int(row["level_index"].strip())
                        except (KeyError, ValueError):
                            pass
            if "stops.txt" in names:
                with zf.open("stops.txt") as f:
                    stops_rows = read_csv_from_handle(io.TextIOWrapper(f, "utf-8-sig"))

    by_prefix: dict[str, dict[str, Any]] = {}
    for row in stops_rows:
        lt = (row.get("location_type") or "").strip()
        if lt not in ("", "0"):
            continue
        sid = (row.get("stop_id") or "").strip()
        if sid.endswith("_G"):
            sid = sid[:-2]
        parts = [p for p in sid.split(":") if p]
        if len(parts) < 3:
            continue
        pfx = ":".join(parts[:3])
        pcode = (row.get("platform_code") or "").strip()
        t_base = normalize_track_base(pcode) if pcode else normalize_track_base(sid)
        if not t_base or not re.match(r"^\d+[a-zA-Z]?$", t_base):
            continue
        lid = (row.get("level_id") or "").strip()
        lvl_idx = level_index_by_id.get(lid, 0)
        level = "tief" if lvl_idx < 0 else ("oben" if lvl_idx > 1 else "surface")
        entry = by_prefix.setdefault(
            pfx,
            {
                "ifopt_prefixes": [pfx],
                "provenance": "delfi_pathways",
                "license_tag": "cc_by_4",
                "tracks": {},
            },
        )
        key = (t_base, level)
        if key not in entry["tracks"]:
            entry["tracks"][key] = make_track(
                t_base,
                length_m=210.0,
                level=level,
                zone="tief" if level == "tief" else "main",
                ifopt_prefixes=[pfx],
                is_stub_end=False,
                provenance="delfi_pathways",
                license_tag="cc_by_4",
            )
    for entry in by_prefix.values():
        entry["tracks"] = list(entry["tracks"].values())
    return by_prefix


def fuse_sources(
    curated: list[dict[str, Any]],
    *,
    netex: dict[str, dict[str, Any]],
    osm: dict[str, dict[str, Any]],
    delfi: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fuse optional upstream extracts into curated stations by strict precedence."""
    # Higher rank wins per (ifopt_prefix, track, level).
    merged_stations = [json.loads(json.dumps(st)) for st in curated]

    def apply_layer(layer: dict[str, dict[str, Any]], prov: str) -> None:
        if not layer:
            return
        rank = PROVENANCE_PRECEDENCE[prov]
        lic = PROVENANCE_LICENSE[prov]
        for st in merged_stations:
            st_pfxs = set(st.get("ifopt_prefixes", []))
            matched_pfxs = [p for p in st_pfxs if p in layer]
            if not matched_pfxs:
                continue
            existing_by_key = {(tr["track"], tr["level"]): i for i, tr in enumerate(st["tracks"])}
            for pfx in matched_pfxs:
                for new_tr in layer[pfx].get("tracks", []):
                    key = (new_tr["track"], new_tr["level"])
                    if key not in existing_by_key:
                        tr_copy = json.loads(json.dumps(new_tr))
                        tr_copy["provenance"] = prov
                        tr_copy["license_tag"] = lic
                        st["tracks"].append(tr_copy)
                        existing_by_key[key] = len(st["tracks"]) - 1
                    else:
                        idx = existing_by_key[key]
                        cur_tr = st["tracks"][idx]
                        cur_prov = cur_tr.get("provenance") or st["provenance"]
                        if rank > PROVENANCE_PRECEDENCE.get(cur_prov, 0):
                            tr_copy = json.loads(json.dumps(new_tr))
                            tr_copy["provenance"] = prov
                            tr_copy["license_tag"] = lic
                            st["tracks"][idx] = tr_copy
            st["tracks"].sort(key=lambda t: (t["level"], track_sort_key(t["track"])))

    apply_layer(netex, "openstation_netex")
    apply_layer(osm, "osm")
    apply_layer(delfi, "delfi_pathways")

    merged_stations.sort(key=lambda s: ((s.get("hub_key") or s["name"]).lower(), s["name"]))
    return merged_stations


def validate_layouts(
    doc: dict[str, Any],
    *,
    openboards_path: Path | None = None,
    cross_border_path: Path | None = None,
) -> list[str]:
    """Validate schema, geometric invariants, and hub/corridor coverage. Returns list of errors."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be a JSON object"]
    for req in ("version", "description", "stations"):
        if req not in doc:
            errors.append(f"missing root key {req!r}")
    stations = doc.get("stations")
    if not isinstance(stations, list) or not stations:
        errors.append("stations must be a non-empty list")
        return errors

    seen_hub_keys: set[str] = set()
    seen_names: set[str] = set()

    for idx, st in enumerate(stations):
        ctx = f"stations[{idx}] ({st.get('name', '?')})"
        if not st.get("name"):
            errors.append(f"{ctx}: empty name")
        else:
            seen_names.add(st["name"].strip().lower())
        if st.get("hub_key"):
            seen_hub_keys.add(st["hub_key"].strip().lower())
        prov = st.get("provenance")
        if prov not in VALID_PROVENANCES:
            errors.append(f"{ctx}: invalid provenance {prov!r}")
        lic = st.get("license_tag")
        if lic not in VALID_LICENSE_TAGS:
            errors.append(f"{ctx}: invalid license_tag {lic!r}")
        if not isinstance(st.get("ifopt_prefixes"), list) or not st["ifopt_prefixes"]:
            errors.append(f"{ctx}: ifopt_prefixes must be non-empty list")
        vf, vu = st.get("valid_from"), st.get("valid_until")
        try:
            d_vf = parse_validity_bound(vf, False) if vf else None
            d_vu = parse_validity_bound(vu, True) if vu else None
            if d_vf and d_vu and d_vf > d_vu:
                errors.append(f"{ctx}: valid_from {vf} > valid_until {vu}")
        except ValueError as e:
            errors.append(f"{ctx}: {e}")

        tracks = st.get("tracks")
        if not isinstance(tracks, list) or not tracks:
            errors.append(f"{ctx}: tracks must be a non-empty list")
            continue

        seen_track_keys: set[tuple[str, str]] = set()
        for tidx, tr in enumerate(tracks):
            tctx = f"{ctx}.tracks[{tidx}] ({tr.get('track', '?')})"
            tname = tr.get("track")
            lvl = tr.get("level")
            if not tname or not isinstance(tname, str):
                errors.append(f"{tctx}: missing track")
            if lvl not in VALID_LEVELS:
                errors.append(f"{tctx}: invalid level {lvl!r}")
            if isinstance(tname, str) and isinstance(lvl, str):
                tk = (tname, lvl)
                if tk in seen_track_keys:
                    errors.append(f"{tctx}: duplicate (track, level) {tk}")
                seen_track_keys.add(tk)
            if not tr.get("zone"):
                errors.append(f"{tctx}: missing zone")
            L = tr.get("length_m")
            if not isinstance(L, (int, float)) or not math.isfinite(L) or L <= 0.0:
                errors.append(f"{tctx}: length_m must be > 0, got {L!r}")
                continue
            is_stub = tr.get("is_stub_end")
            if not isinstance(is_stub, bool):
                errors.append(f"{tctx}: is_stub_end must be bool")
            bs = tr.get("buffer_stop_s_m")
            if bs is not None:
                if not isinstance(bs, (int, float)) or not (0.0 <= bs <= L):
                    errors.append(f"{tctx}: buffer_stop_s_m {bs} out of [0, {L}]")
            elif is_stub:
                errors.append(f"{tctx}: is_stub_end=true requires buffer_stop_s_m")
            brg = tr.get("axis_bearing_deg")
            if brg is not None:
                if not isinstance(brg, (int, float)) or not math.isfinite(brg) or not (0.0 <= brg < 360.0):
                    errors.append(f"{tctx}: axis_bearing_deg {brg} out of [0, 360)")

            t_prov = tr.get("provenance")
            if t_prov is not None and t_prov not in VALID_PROVENANCES:
                errors.append(f"{tctx}: invalid provenance {t_prov!r}")
            t_lic = tr.get("license_tag")
            if t_lic is not None and t_lic not in VALID_LICENSE_TAGS:
                errors.append(f"{tctx}: invalid license_tag {t_lic!r}")
            t_vf, t_vu = tr.get("valid_from"), tr.get("valid_until")
            try:
                dt_vf = parse_validity_bound(t_vf, False) if t_vf else None
                dt_vu = parse_validity_bound(t_vu, True) if t_vu else None
                if dt_vf and dt_vu and dt_vf > dt_vu:
                    errors.append(f"{tctx}: valid_from {t_vf} > valid_until {t_vu}")
            except ValueError as e:
                errors.append(f"{tctx}: {e}")

            for pidx, portal in enumerate(tr.get("portals", [])):
                sm = portal.get("s_m")
                if not isinstance(sm, (int, float)) or not (0.0 <= sm <= L):
                    errors.append(f"{tctx}.portals[{pidx}]: s_m {sm} out of [0, {L}]")
                if portal.get("kind") not in VALID_PORTAL_KINDS:
                    errors.append(f"{tctx}.portals[{pidx}]: invalid kind {portal.get('kind')!r}")
                wt = portal.get("weight")
                if not isinstance(wt, (int, float)) or not math.isfinite(wt) or wt <= 0.0:
                    errors.append(f"{tctx}.portals[{pidx}]: weight must be > 0, got {wt!r}")
                if not isinstance(portal.get("step_free"), bool):
                    errors.append(f"{tctx}.portals[{pidx}]: step_free must be bool")

            for nidx, ne5 in enumerate(tr.get("ne5_boards", [])):
                sm = ne5.get("s_m")
                if not isinstance(sm, (int, float)) or not (0.0 <= sm <= L):
                    errors.append(f"{tctx}.ne5_boards[{nidx}]: s_m {sm} out of [0, {L}]")
                cap = ne5.get("caption_m")
                if cap is not None and (not isinstance(cap, int) or cap <= 0):
                    errors.append(f"{tctx}.ne5_boards[{nidx}]: invalid caption_m {cap!r}")
                if not isinstance(ne5.get("toward_increasing_s"), bool):
                    errors.append(f"{tctx}.ne5_boards[{nidx}]: toward_increasing_s must be bool")

            for sidx, sec in enumerate(tr.get("sectors", [])):
                s0, s1 = sec.get("s_start_m"), sec.get("s_end_m")
                if (
                    not isinstance(s0, (int, float))
                    or not isinstance(s1, (int, float))
                    or not (0.0 <= s0 < s1 <= L)
                ):
                    errors.append(f"{tctx}.sectors[{sidx}]: invalid span [{s0}, {s1}] for L={L}")
                if not sec.get("label"):
                    errors.append(f"{tctx}.sectors[{sidx}]: missing label")

    # Coverage checks against repo reference catalogs.
    if openboards_path and openboards_path.is_file():
        ob = json.loads(openboards_path.read_text(encoding="utf-8"))
        for h in ob.get("hubs", []):
            if h.get("tier") == 1:
                hk = (h.get("hub_key") or "").strip().lower()
                if hk not in seen_hub_keys:
                    errors.append(f"missing Tier-1 openboards hub_key {hk!r}")

    if cross_border_path and cross_border_path.is_file():
        cb = json.loads(cross_border_path.read_text(encoding="utf-8"))
        for kk in cb.get("kopfbahnhof_keys", []):
            if kk.strip().lower() not in seen_hub_keys:
                errors.append(f"missing kopfbahnhof_key {kk!r}")

    for ref_stop in ("schifferstadt", "mannheim hbf", "stuttgart hbf", "bondorf (b herrenberg)"):
        if ref_stop not in seen_names and ref_stop not in seen_hub_keys:
            errors.append(f"missing reference corridor stop {ref_stop!r}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Validate output file without overwriting")
    parser.add_argument("--openstation-netex", type=Path, default=None)
    parser.add_argument("--osm-pbf", type=Path, default=None)
    parser.add_argument("--delfi-gtfs", type=Path, default=None)
    parser.add_argument("--openboards-hubs", type=Path, default=DEFAULT_OPENBOARDS_HUBS)
    parser.add_argument("--cross-border", type=Path, default=DEFAULT_CROSS_BORDER)
    parser.add_argument("--hub-platforms", type=Path, default=DEFAULT_HUB_PLATFORMS)
    args = parser.parse_args(argv)

    if args.check:
        if not args.output.is_file():
            print(f"error: {args.output} does not exist", file=sys.stderr)
            return 1
        doc = json.loads(args.output.read_text(encoding="utf-8"))
        errors = validate_layouts(
            doc,
            openboards_path=args.openboards_hubs,
            cross_border_path=args.cross_border,
        )
        if errors:
            for e in errors:
                print(f"validation error: {e}", file=sys.stderr)
            return 1
        total_tracks = sum(len(s.get("tracks", [])) for s in doc["stations"])
        print(f"OK: {args.output} valid ({len(doc['stations'])} stations, {total_tracks} tracks)")
        return 0

    hub_platforms = (
        json.loads(args.hub_platforms.read_text(encoding="utf-8"))
        if args.hub_platforms.is_file()
        else {}
    )
    curated = build_curated_stations(hub_platforms)
    netex = load_openstation_netex(args.openstation_netex) if args.openstation_netex else {}
    osm = load_osm_input(args.osm_pbf) if args.osm_pbf else {}
    delfi = load_delfi_gtfs(args.delfi_gtfs) if args.delfi_gtfs else {}

    stations = fuse_sources(curated, netex=netex, osm=osm, delfi=delfi)
    doc = {
        "version": "1.0",
        "description": (
            "1D station platform, portal, Ne 5 stopping-board, and Kopfbahnhof stub-end "
            "layouts covering Tier-1 hubs, Kopfbahnhoefe, and reference corridor stations."
        ),
        "stations": stations,
    }
    errors = validate_layouts(
        doc,
        openboards_path=args.openboards_hubs,
        cross_border_path=args.cross_border,
    )
    if errors:
        for e in errors:
            print(f"validation error: {e}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total_tracks = sum(len(s["tracks"]) for s in stations)
    print(f"Wrote {args.output} ({len(stations)} stations, {total_tracks} tracks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
