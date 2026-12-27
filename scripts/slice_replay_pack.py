#!/usr/bin/env python3
"""Deterministic Replay Pack Slicer & License Scrubber.

Extracts compact, deterministic, corridor-sliced RT frames exclusively from
open Bronze directories (`license=cc_by_4/feed=siri_hasaname` and
`license=cc_by_sa_4/feed=gtfs_de_rt`) and emits `LICENSE_MANIFEST.json` +
`NOTICE.md` under `fixtures/replay/`.

Hard-fails (exit code 2) if ANY input path, sidecar `.meta.json`, or payload
contains commercial-gated / DB OpenBoards markers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORBIDDEN_TOKENS = (
    "commercial_gated",
    "openboards",
    "open-boards",
    "apis.deutschebahn.com",
    "db-api-key",
    "db-client-id",
)

ALLOWED_FEED_REL_PREFIXES = (
    "license=cc_by_4/feed=siri_hasaname",
    "license=cc_by_sa_4/feed=gtfs_de_rt",
)

LICENSE_META: dict[str, dict[str, str]] = {
    "siri_hasaname": {
        "license_tag": "cc_by_4",
        "open_license": "CcBy4",
        "upstream_feed": "siri_hasaname",
        "source_url": "https://www.has-a-name.de / DELFI SIRI-ET open realtime feed",
        "attribution": "Contains open transit realtime data licensed under CC BY 4.0 (siri_hasaname).",
    },
    "gtfs_de_rt": {
        "license_tag": "cc_by_sa_4",
        "open_license": "CcBySa4",
        "upstream_feed": "gtfs_de_rt",
        "source_url": "https://realtime.gtfs.de/realtime-free.pb",
        "attribution": "Contains open GTFS-RT data from gtfs.de licensed under CC BY-SA 4.0.",
    },
}


class LicenseViolationError(RuntimeError):
    """Raised when a forbidden commercial-gated token or disallowed path is seen."""


def check_license_clean(path: Path, payload: bytes | None = None) -> None:
    low_path = path.as_posix().lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low_path:
            raise LicenseViolationError(f"forbidden token {tok!r} in path: {path}")
    if payload is not None:
        low_bytes = payload.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok.encode("ascii") in low_bytes:
                raise LicenseViolationError(f"forbidden token {tok!r} in payload of {path}")
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    if meta_path.is_file():
        meta_low = meta_path.read_text(encoding="utf-8", errors="replace").lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in meta_low:
                raise LicenseViolationError(f"forbidden token {tok!r} in sidecar {meta_path}")


def zstd_decompress(src: Path) -> bytes:
    return subprocess.check_output(["zstd", "-dc", str(src)])


def zstd_compress(data: bytes, level: int = 19) -> bytes:
    proc = subprocess.run(
        ["zstd", f"-{level}", "-c", "-q"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# Pure-Python wire-level GTFS-RT FeedMessage parser & deterministic slicer
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _encode_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, bytes | int]]:
    fields: list[tuple[int, int, bytes | int]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fnum = tag >> 3
        wtype = tag & 7
        if wtype == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((fnum, wtype, val))
        elif wtype == 1:
            val_b = buf[pos : pos + 8]
            pos += 8
            fields.append((fnum, wtype, val_b))
        elif wtype == 2:
            ln, pos = _read_varint(buf, pos)
            val_b = buf[pos : pos + ln]
            pos += ln
            fields.append((fnum, wtype, val_b))
        elif wtype == 5:
            val_b = buf[pos : pos + 4]
            pos += 4
            fields.append((fnum, wtype, val_b))
        else:
            raise ValueError(f"unsupported wire type {wtype}")
    return fields


def _signed32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _score_gtfs_rt_entity(raw_entity: bytes, corridor_evas: set[str]) -> tuple[int, str]:
    """Scores an encoded FeedEntity for interestingness & returns (score, entity_id)."""
    eid = ""
    score = 0
    for fnum, wtype, val in _iter_pb_fields(raw_entity):
        if fnum == 1 and wtype == 2 and isinstance(val, bytes):
            eid = val.decode("utf-8", "replace")
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            # TripUpdate
            for tf, tw, tv in _iter_pb_fields(val):
                if tf == 1 and tw == 2 and isinstance(tv, bytes):
                    # TripDescriptor
                    for df, dw, dv in _iter_pb_fields(tv):
                        if df == 4 and dw == 0 and isinstance(dv, int):
                            # schedule_relationship: 1=ADDED, 3=CANCELED, 5/6=DUPLICATED/REPLACEMENT
                            if dv in (1, 3, 5, 6):
                                score += 50
                        elif df == 2 and dw == 2 and isinstance(dv, bytes):
                            # start_time >= 24:00:00
                            st = dv.decode("utf-8", "replace")
                            if st >= "24:00:00":
                                score += 40
                elif tf == 2 and tw == 2 and isinstance(tv, bytes):
                    # StopTimeUpdate
                    for sf, sw, sv in _iter_pb_fields(tv):
                        if sf == 4 and sw == 2 and isinstance(sv, bytes):
                            sid = sv.decode("utf-8", "replace")
                            if any(eva in sid for eva in corridor_evas):
                                score += 20
                        elif sf in (2, 3) and sw == 2 and isinstance(sv, bytes):
                            # StopTimeEvent (arrival / departure)
                            for ef, ew, ev in _iter_pb_fields(sv):
                                if ef == 1 and ew == 0 and isinstance(ev, int):
                                    delay = _signed32(ev)
                                    if delay < -120:
                                        score += 45  # early RT!
                                    elif delay >= 1200:
                                        score += 35  # heavy delay!
                        elif sf == 5 and sw == 0 and isinstance(sv, int):
                            if sv == 1:  # SKIPPED
                                score += 45
    return score, eid


def slice_gtfs_rt_pb(raw_pb: bytes, corridor_evas: set[str], max_entities: int = 80) -> tuple[bytes, int]:
    header_raw: bytes | None = None
    scored_entities: list[tuple[int, str, bytes]] = []
    for fnum, wtype, val in _iter_pb_fields(raw_pb):
        if fnum == 1 and wtype == 2 and isinstance(val, bytes):
            header_raw = val
        elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
            sc, eid = _score_gtfs_rt_entity(val, corridor_evas)
            scored_entities.append((sc, eid, val))

    # Pick top `max_entities` by (-score, id), then sort deterministically by `id`
    scored_entities.sort(key=lambda item: (-item[0], item[1]))
    kept = scored_entities[:max_entities]
    kept.sort(key=lambda item: item[1])

    out = bytearray()
    if header_raw is not None:
        out.extend(_encode_varint((1 << 3) | 2))
        out.extend(_encode_varint(len(header_raw)))
        out.extend(header_raw)
    for _, _, raw_ent in kept:
        out.extend(_encode_varint((2 << 3) | 2))
        out.extend(_encode_varint(len(raw_ent)))
        out.extend(raw_ent)
    return bytes(out), len(kept)


def _score_siri_evj(el: ET.Element, corridor_evas: set[str]) -> tuple[int, str]:
    txt = ET.tostring(el, encoding="unicode")
    score = 0
    if "Cancellation" in txt or "<Cancelled>true" in txt or "cancellation>true" in txt.lower():
        score += 50
    if "PlatformName" in txt or "QuayName" in txt:
        score += 15
    if any(eva in txt for eva in corridor_evas):
        score += 25
    if "ICE" in txt or "NJ" in txt or "IC" in txt or "EC" in txt:
        score += 20
    # Deterministic sort key from DatedVehicleJourneyRef or LineRef
    key = ""
    for child in el.iter():
        tag = child.tag.split("}")[-1]
        if tag in ("DatedVehicleJourneyRef", "VehicleJourneyName", "LineRef") and child.text:
            key += child.text.strip() + "|"
    return score, key


def slice_siri_xml(raw_xml: bytes, corridor_evas: set[str], max_journeys: int = 60) -> tuple[bytes, int]:
    # Preserve default namespace if present
    m_ns = re.search(rb'xmlns="([^"]+)"', raw_xml[:512])
    if m_ns:
        ET.register_namespace("", m_ns.group(1).decode("utf-8"))
    root = ET.fromstring(raw_xml)
    # Locate parent containing EstimatedVehicleJourney nodes
    parents: dict[ET.Element, list[ET.Element]] = {}
    for parent in root.iter():
        evjs = [c for c in list(parent) if c.tag.endswith("EstimatedVehicleJourney")]
        if evjs:
            parents[parent] = evjs

    kept_total = 0
    for parent, evjs in parents.items():
        scored = [(_score_siri_evj(e, corridor_evas), e) for e in evjs]
        scored.sort(key=lambda item: (-item[0][0], item[0][1]))
        kept_sorted = sorted(scored[:max_journeys], key=lambda item: item[0][1])
        for e in evjs:
            parent.remove(e)
        for _, e in kept_sorted:
            parent.append(e)
            kept_total += 1
    out = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return out, kept_total


def pick_representative_frames(feed_dir: Path, suffix: str) -> list[tuple[str, Path]]:
    """Picks 3 deterministic frames: midnight (hr=00), morning peak (hr=08), evening (hr=17)."""
    files = sorted(feed_dir.rglob(f"*{suffix}"))
    by_hr: dict[str, list[Path]] = {}
    for f in files:
        for part in f.parts:
            if part.startswith("hr="):
                by_hr.setdefault(part, []).append(f)
                break
    selected: list[tuple[str, Path]] = []
    targets = [
        ("midnight_rollover", "hr=00"),
        ("peak_morning", "hr=08"),
        ("peak_evening", "hr=17"),
    ]
    used: set[Path] = set()
    for slug, hr in targets:
        cand = next((p for p in by_hr.get(hr, []) if p not in used), None)
        if cand is None:
            cand = next((p for p in files if p not in used), None)
        if cand is not None:
            used.add(cand)
            selected.append((slug, cand))
    return selected


def extract_utc_from_filename(path: Path) -> str:
    m = re.search(r"_(\d{10})_", path.name)
    if m:
        ts = int(m.group(1))
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return "unknown"


def run_slicer(
    archive_dir: Path,
    out_dir: Path,
    corridor_evas: set[str],
    max_gtfs_entities: int = 80,
    max_siri_journeys: int = 60,
    explicit_files: list[Path] | None = None,
) -> dict[str, Any]:
    check_license_clean(archive_dir)

    if explicit_files:
        for f in explicit_files:
            check_license_clean(f)
            rel_ok = any(pref in f.as_posix() for pref in ALLOWED_FEED_REL_PREFIXES)
            if not rel_ok:
                raise LicenseViolationError(
                    f"input path {f} is outside allowed open feed prefixes {ALLOWED_FEED_REL_PREFIXES}"
                )

    siri_dir = archive_dir / "license=cc_by_4/feed=siri_hasaname"
    gtfs_dir = archive_dir / "license=cc_by_sa_4/feed=gtfs_de_rt"

    out_siri = out_dir / "cc_by_4/siri_hasaname"
    out_gtfs = out_dir / "cc_by_sa_4/gtfs_de_rt"
    out_siri.mkdir(parents=True, exist_ok=True)
    out_gtfs.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []

    if siri_dir.is_dir():
        for slug, src in pick_representative_frames(siri_dir, ".xml.zst"):
            raw = zstd_decompress(src)
            check_license_clean(src, raw)
            sliced, count = slice_siri_xml(raw, corridor_evas, max_journeys=max_siri_journeys)
            comp = zstd_compress(sliced, level=19)
            rel_dst = f"cc_by_4/siri_hasaname/{slug}.xml.zst"
            dst = out_dir / rel_dst
            dst.write_bytes(comp)
            meta = LICENSE_META["siri_hasaname"]
            manifest_entries.append({
                "file": rel_dst,
                "license_tag": meta["license_tag"],
                "open_license": meta["open_license"],
                "upstream_feed": meta["upstream_feed"],
                "source_url": meta["source_url"],
                "captured_utc": extract_utc_from_filename(src),
                "entity_count": count,
                "compressed_bytes": len(comp),
                "sha256": hashlib.sha256(comp).hexdigest(),
                "attribution": meta["attribution"],
            })

    if gtfs_dir.is_dir():
        for slug, src in pick_representative_frames(gtfs_dir, ".pb.zst"):
            raw = zstd_decompress(src)
            check_license_clean(src, raw)
            sliced, count = slice_gtfs_rt_pb(raw, corridor_evas, max_entities=max_gtfs_entities)
            comp = zstd_compress(sliced, level=19)
            rel_dst = f"cc_by_sa_4/gtfs_de_rt/{slug}.pb.zst"
            dst = out_dir / rel_dst
            dst.write_bytes(comp)
            meta = LICENSE_META["gtfs_de_rt"]
            manifest_entries.append({
                "file": rel_dst,
                "license_tag": meta["license_tag"],
                "open_license": meta["open_license"],
                "upstream_feed": meta["upstream_feed"],
                "source_url": meta["source_url"],
                "captured_utc": extract_utc_from_filename(src),
                "entity_count": count,
                "compressed_bytes": len(comp),
                "sha256": hashlib.sha256(comp).hexdigest(),
                "attribution": meta["attribution"],
            })

    manifest = {
        "version": 1,
        "generated_by": "scripts/slice_replay_pack.py",
        "corridor_evas": sorted(corridor_evas),
        "entries": manifest_entries,
    }
    (out_dir / "LICENSE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    (out_dir / "NOTICE.md").write_text(
        """# Third-Party Open Transit Replay Fixtures (`fixtures/replay/`)

All recorded realtime slices in this directory were extracted exclusively from
open-licensed feeds using `scripts/slice_replay_pack.py` with strict license
scrubbing enforced by `crates/rtr-archive/tests/license_guard.rs`.

**Zero commercial-gated or DB OpenBoards payloads are present in this directory.**

## Attributions

1. **`cc_by_4/siri_hasaname/` — CC BY 4.0**
   - Source: DELFI / `siri_hasaname` open SIRI-ET realtime feed.
   - License: Creative Commons Attribution 4.0 International (CC BY 4.0).
   - Modifications: Corridor-sliced to `<= 60` `EstimatedVehicleJourney` records per frame and compressed with Zstandard.

2. **`cc_by_sa_4/gtfs_de_rt/` — CC BY-SA 4.0**
   - Source: `https://realtime.gtfs.de/realtime-free.pb` (`gtfs.de`).
   - License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
   - Modifications: Corridor-sliced to `<= 80` `FeedEntity` records per frame, deterministically sorted by entity ID, and compressed with Zstandard.
""",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic license-safe replay slicer.")
    ap.add_argument("--archive-dir", type=Path, required=True, help="Path to open Bronze archive directory")
    ap.add_argument("--corridor-evas", default="8000105,8000284,8000261,8000096", help="Comma-separated EVA allowlist")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (e.g. fixtures/replay)")
    ap.add_argument("--max-gtfs-entities", type=int, default=80)
    ap.add_argument("--max-siri-journeys", type=int, default=60)
    ap.add_argument("--input-file", type=Path, action="append", default=[], help="Optional explicit input files to scrub-check")
    args = ap.parse_args(argv)

    evas = {e.strip() for e in args.corridor_evas.split(",") if e.strip()}
    try:
        manifest = run_slicer(
            archive_dir=args.archive_dir,
            out_dir=args.out,
            corridor_evas=evas,
            max_gtfs_entities=args.max_gtfs_entities,
            max_siri_journeys=args.max_siri_journeys,
            explicit_files=args.input_file,
        )
    except LicenseViolationError as exc:
        print(f"LICENSE GUARD REJECTED INPUT: {exc}", file=sys.stderr)
        return 2
    total_b = sum(e["compressed_bytes"] for e in manifest["entries"])
    print(f"Wrote {len(manifest['entries'])} replay slices ({total_b / 1024:.1f} KB total) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
