"""Phase 1A Backfill & Parity Verifier.

Reads clean `COALESCE(frame_split, 0) = 0` frames strictly read-only from
`data/live/eval_audit.sqlite` (`file:...?mode=ro`, `uri=True`), archives a
bounded sample slice of `.pb.zlib` and `.openboards.json.zlib` frames into
Bronze (`.zst`) and Silver (delta-encoded `zstd-3` Parquet) under a temp
directory (no `.rtrp.zlib`), and verifies Gate 1 thresholds:

  - 100% sha256 checksum parity on sampled Bronze frames
  - 0.0% `journey_uid` v2 flip rate under synthetic `±1s` jitter
  - `clique` max diameter `<= 150.0m` with `level_tag` isolation
  - `license=commercial_gated/` strictly isolated from open prefixes
  - Projected Stage 1 R2 `< 1.2 GB/day` and `<= 2` Parquet files/hr per license
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .archiver import (
    DEFAULT_SILVER_ZSTD_LEVEL,
    DEFAULT_ZSTD_LEVEL,
    BronzeWriter,
    SilverDeltaEncoder,
    _parse_zstd_level_arg,
    decompress_zst,
    sha256_hex,
    validate_zstd_level,
)
from .pb_decoder import STOP_REL_NO_DATA, decode_feed_message
from .schema import (
    COMMERCIAL_GATED_TAG,
    OPEN_LICENSE_TAGS,
    JourneyKey,
    SplitRole,
    StopPoint,
    build_stop_clusters,
    compute_delay_mod60_sec,
    make_operator_uid,
    match_journey_uid_v2,
    normalize_level_tag,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_DB = REPO_ROOT / "data/live/eval_audit.sqlite"
DEFAULT_MAX_FRAMES = 6
FRAMES_PER_DAY_5MIN = 288
HOURS_PER_DAY = 24
GATE1_MAX_GB_PER_DAY = 1.2
GATE1_MAX_PARQUET_PER_HR = 2


def open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    encoded = urllib.parse.quote(str(db_path), safe="/:")
    conn = sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _resolve_vault_path(rel_or_abs: str, repo_root: Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return repo_root / p


def _extract_silver_rows_from_pb(
    raw_pb: bytes,
    *,
    license_tag: str,
    frame_ts_sec: int,
    max_trips: int | None = None,
    max_stus_per_trip: int | None = None,
) -> tuple[list[dict[str, Any]], list[JourneyKey]]:
    """Decode GTFS-RT trip updates (full un-truncated feed by default) into Silver rows + `JourneyKey`s."""
    feed = decode_feed_message(raw_pb, max_trips=max_trips, max_stus_per_trip=max_stus_per_trip)
    op_uid = make_operator_uid("gtfs_rt", "delfi_free")
    src_ts_ms = int(frame_ts_sec) * 1000
    rows: list[dict[str, Any]] = []
    jkeys: list[JourneyKey] = []

    for tu in feed.trip_updates:
        if not tu.stop_time_updates:
            continue
        first_stu = tu.stop_time_updates[0]
        last_stu = tu.stop_time_updates[-1]
        origin_stop = first_stu.stop_id or "unknown_orig"
        dest_stop = last_stu.stop_id or "unknown_dest"
        dep_sec = int(first_stu.dep_time_sec or first_stu.arr_time_sec or frame_ts_sec)
        dest_arr_ts_ms = (
            int(last_stu.arr_time_sec) * 1000 if last_stu.arr_time_sec is not None else None
        )
        jk = JourneyKey(
            operator_uid=op_uid,
            service_class="RAIL",
            line_token=tu.route_id or tu.trip_id,
            origin_cluster_id=f"sc_surface_{origin_stop}",
            dest_cluster_id=f"sc_surface_{dest_stop}",
            service_date=tu.start_date or "unknown",
            planned_origin_dep_sec=dep_sec,
            planned_dest_arr_ts_ms=dest_arr_ts_ms,
            stop_count=len(tu.stop_time_updates),
            raw_trip_id=tu.trip_id,
        )
        jkeys.append(jk)
        j_uid = jk.base_uid

        for stu in tu.stop_time_updates:
            is_no_data = stu.schedule_relationship == STOP_REL_NO_DATA
            pred_sec = stu.dep_delay_sec if stu.dep_delay_sec is not None else stu.arr_delay_sec
            obs_ts = stu.dep_time_sec if stu.dep_time_sec is not None else stu.arr_time_sec
            obs_age_sec = max(0, int(frame_ts_sec) - int(obs_ts)) if obs_ts is not None else 0
            lvl = normalize_level_tag(stu.stop_id)
            rows.append(
                {
                    "pred_sec": None if is_no_data else pred_sec,
                    "actual_sec": None,
                    "delay_mod60_sec": None if is_no_data else compute_delay_mod60_sec(pred_sec),
                    "obs_age_sec": obs_age_sec,
                    "is_no_data": is_no_data,
                    "journey_uid": j_uid,
                    "operator_uid": op_uid,
                    "split_role": SplitRole.NONE.value,
                    "lineage_parent_uid": None,
                    "split_group_id": None,
                    "level_tag": lvl,
                    "stop_cluster_id": f"sc_{lvl}_{stu.stop_id or 'unk'}",
                    "ifopt_id": None,
                    "license_tag": license_tag,
                    "source_frame_ts_ms": src_ts_ms,
                    "stop_sequence": stu.stop_sequence,
                    "event_kind": "dep",
                }
            )
    return rows, jkeys


def _extract_silver_rows_from_ob(
    raw_json: bytes,
    *,
    frame_ts_sec: int,
) -> list[dict[str, Any]]:
    """Convert OpenBoards JSON payload into strictly `commercial_gated` Silver rows."""
    doc = json.loads(raw_json.decode("utf-8"))
    records = doc.get("records", []) if isinstance(doc, dict) else []
    op_uid = make_operator_uid("openboards", "db_iris")
    src_ts_ms = int(frame_ts_sec) * 1000
    rows: list[dict[str, Any]] = []

    for rec in records:
        eva = str(rec.get("eva", "unknown"))
        ln = str(rec.get("ln") or rec.get("tn") or "unk")
        cat = str(rec.get("cat") or "RAIL")
        dt = str(rec.get("dt") or "unknown")
        sm = int(rec.get("sm", 0)) * 60
        dm = rec.get("dm")
        delay_sec = int(round(float(dm) * 60.0)) if dm is not None else None
        is_no_data = dm is None
        jk = JourneyKey(
            operator_uid=op_uid,
            service_class=cat,
            line_token=ln,
            origin_cluster_id=f"sc_surface_{eva}",
            dest_cluster_id=f"sc_surface_{eva}",
            service_date=dt,
            planned_origin_dep_sec=sm,
            raw_trip_id=str(rec.get("tn", ln)),
        )
        rows.append(
            {
                "pred_sec": None if is_no_data else delay_sec,
                "actual_sec": None,
                "delay_mod60_sec": None if is_no_data else compute_delay_mod60_sec(delay_sec),
                "obs_age_sec": max(0, int(frame_ts_sec) - int(rec.get("ts", frame_ts_sec))),
                "is_no_data": is_no_data,
                "journey_uid": jk.base_uid,
                "operator_uid": op_uid,
                "split_role": SplitRole.NONE.value,
                "lineage_parent_uid": None,
                "split_group_id": None,
                "level_tag": "surface",
                "stop_cluster_id": f"sc_surface_{eva}",
                "ifopt_id": None,
                "license_tag": COMMERCIAL_GATED_TAG,
                "source_frame_ts_ms": src_ts_ms,
                "stop_sequence": 0,
                "event_kind": str(rec.get("b", "d")),
            }
        )
    return rows


def _verify_jitter_invariance(jkeys: list[JourneyKey]) -> float:
    """Return flip rate under synthetic ±1s jitter across `jkeys`."""
    if not jkeys:
        return 0.0
    flips = 0
    total = 0
    sample = jkeys[:500]
    for jk in sample:
        for delta in (-1, 1):
            jittered = JourneyKey(
                operator_uid=jk.operator_uid,
                service_class=jk.service_class,
                line_token=jk.line_token,
                origin_cluster_id=jk.origin_cluster_id,
                dest_cluster_id=jk.dest_cluster_id,
                service_date=jk.service_date,
                planned_origin_dep_sec=jk.planned_origin_dep_sec + delta,
                planned_dest_arr_ts_ms=(
                    jk.planned_dest_arr_ts_ms + delta * 1000
                    if jk.planned_dest_arr_ts_ms is not None
                    else None
                ),
                stop_count=jk.stop_count,
                raw_trip_id=jk.raw_trip_id,
            )
            uid, _ = match_journey_uid_v2(jittered, [jk], tol_sec=120)
            total += 1
            if uid != jk.base_uid:
                flips += 1
    return flips / total if total else 0.0


def _verify_clique_invariants() -> dict[str, Any]:
    """Verify complete-linkage clique clustering diameter <= 150m & level_tag separation."""
    stops = [
        # Berlin Hbf (oben/surface) vs Berlin Hbf (tief) ~31.6m apart
        StopPoint("de:11000:900003201:oben", "Berlin Hbf (oben)", 52.525589, 13.369548, "oben"),
        StopPoint("de:11000:900003201:tief", "Berlin Hbf (tief)", 52.525305, 13.369548, "tief"),
        # Frankfurt 4-stop 100m chain (300m end-to-end)
        StopPoint("ffm:0", "Frankfurt Hbf", 50.107100, 8.663700, "surface"),
        StopPoint("ffm:1", "Frankfurt Hbf", 50.107100, 8.665100, "surface"),
        StopPoint("ffm:2", "Frankfurt Hbf", 50.107100, 8.666500, "surface"),
        StopPoint("ffm:3", "Frankfurt Hbf", 50.107100, 8.667900, "surface"),
    ]
    res = build_stop_clusters(stops, radius_m=150.0)
    berlin_separated = (
        res.stop_to_cluster["de:11000:900003201:oben"]
        != res.stop_to_cluster["de:11000:900003201:tief"]
    )
    return {
        "max_diameter_m": res.max_diameter_m,
        "chained_diam_gt_r": res.chained_diam_gt_r,
        "berlin_level_separated": berlin_separated,
        "passed": res.max_diameter_m <= 150.0 and res.chained_diam_gt_r == 0 and berlin_separated,
    }


def _looks_like_openboards_json(path: Path) -> bool:
    """Inspect decompressed `.json.zst` payload shape to detect OpenBoards data regardless of filename."""
    try:
        doc = json.loads(decompress_zst(path.read_bytes()).decode("utf-8"))
    except Exception:
        return False
    if not isinstance(doc, dict):
        return False
    if "polled_evas" in doc:
        return True
    recs = doc.get("records")
    if isinstance(recs, list) and recs and isinstance(recs[0], dict):
        return {"eva", "dm"}.issubset(recs[0].keys())
    return False


def _verify_license_isolation(root_dir: Path) -> dict[str, Any]:
    """Ensure no `commercial_gated` artifacts leak into open license prefixes and vice versa."""
    violations: list[str] = []
    counts: dict[str, int] = {}
    for layer in ("bronze", "silver"):
        layer_dir = root_dir / layer
        if not layer_dir.exists():
            continue
        for lic_dir in sorted(layer_dir.iterdir()):
            if not lic_dir.is_dir() or not lic_dir.name.startswith("license="):
                continue
            tag = lic_dir.name.split("=", 1)[1]
            files = [p for p in lic_dir.rglob("*") if p.is_file()]
            counts[f"{layer}/{lic_dir.name}"] = len(files)
            for p in files:
                if ".rtrp" in p.name:
                    violations.append(f"forbidden_rtrp:{p}")
                if layer == "bronze" and tag in OPEN_LICENSE_TAGS:
                    if "openboards" in p.name.lower():
                        violations.append(f"ob_name_in_open:{p}")
                    elif p.name.endswith(".json.zst") and _looks_like_openboards_json(p):
                        violations.append(f"ob_payload_in_open:{p}")
                if layer == "silver" and p.name.endswith(".parquet"):
                    tbl = pq.read_table(p, columns=["license_tag", "operator_uid"])
                    lic_vals = set(tbl.column("license_tag").to_pylist())
                    if any(v != tag for v in lic_vals):
                        violations.append(f"silver_license_mismatch:{p}:{sorted(lic_vals)}")
                    if tag in OPEN_LICENSE_TAGS:
                        op_vals = set(tbl.column("operator_uid").to_pylist())
                        if any(str(v).startswith("openboards:") for v in op_vals):
                            violations.append(f"silver_ob_operator_in_open:{p}")
    return {"counts": counts, "violations": violations, "passed": len(violations) == 0}


def run_backfill_verify(
    *,
    db_path: Path = DEFAULT_EVAL_DB,
    repo_root: Path | None = None,
    out_dir: Path | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    include_ob: bool = True,
    keep_out: bool = False,
    dry_run: bool = False,
    spread_sample: bool = True,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    silver_zstd_level: int = DEFAULT_SILVER_ZSTD_LEVEL,
) -> dict[str, Any]:
    """Run bounded backfill and parity verification strictly read-only against `eval_audit.sqlite`."""
    bronze_zstd = validate_zstd_level(zstd_level)
    silver_zstd = validate_zstd_level(silver_zstd_level)
    resolved_root = repo_root or (db_path.parents[2] if len(db_path.parents) >= 3 else REPO_ROOT)
    created_tmp = out_dir is None
    work_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="rtr_p1a_verify_"))

    try:
        conn = open_sqlite_ro(db_path)
        try:
            clean_total = int(
                conn.execute("SELECT count(*) FROM frames WHERE COALESCE(frame_split, 0) = 0").fetchone()[0]
            )
            all_rows = conn.execute(
                """
                SELECT frame_id, captured_ts, feed_timestamp, pb_vault_path, ob_vault_path
                FROM frames
                WHERE COALESCE(frame_split, 0) = 0 AND pb_vault_path IS NOT NULL
                ORDER BY frame_id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        limit = max(1, int(max_frames))
        if spread_sample and len(all_rows) > limit:
            step = (len(all_rows) - 1) / max(1, limit - 1)
            rows = [all_rows[int(round(i * step))] for i in range(limit)]
        else:
            rows = all_rows[-limit:]
        bronze = BronzeWriter(work_dir, zstd_level=bronze_zstd, dry_run=dry_run)
        silver = SilverDeltaEncoder(work_dir, zstd_level=silver_zstd, dry_run=dry_run)

        pb_checked = 0
        pb_matched = 0
        pb_comp_sizes: list[int] = []
        ob_checked = 0
        ob_matched = 0
        ob_comp_sizes: list[int] = []
        all_jkeys: list[JourneyKey] = []

        for _frame_id, captured_ts, feed_ts, pb_rel, ob_rel in rows:
            ts_sec = int(feed_ts if feed_ts and feed_ts > 0 else captured_ts)
            pb_path = _resolve_vault_path(pb_rel, resolved_root)
            if pb_path.exists():
                raw_pb = zlib.decompress(pb_path.read_bytes())
                orig_sha = sha256_hex(raw_pb)
                bres = bronze.write_frame(
                    payload=raw_pb,
                    license_tag="cc_by_sa_4",
                    fmt="pb",
                    captured_ts=ts_sec,
                    source_key=pb_path.name,
                )
                pb_checked += 1
                if bres.compressed_bytes:
                    pb_comp_sizes.append(bres.compressed_bytes)
                if not dry_run and bres.path is not None and bres.path.exists():
                    rt_sha = sha256_hex(decompress_zst(bres.path.read_bytes()))
                    if rt_sha == orig_sha:
                        pb_matched += 1
                elif bres.sha256 == orig_sha:
                    pb_matched += 1

                srows, jks = _extract_silver_rows_from_pb(
                    raw_pb, license_tag="cc_by_sa_4", frame_ts_sec=ts_sec
                )
                all_jkeys.extend(jks)
                silver.ingest_rows(srows, bucket_ts_sec=ts_sec)

            if include_ob and ob_rel:
                ob_path = _resolve_vault_path(ob_rel, resolved_root)
                if ob_path.exists():
                    raw_ob = zlib.decompress(ob_path.read_bytes())
                    orig_ob_sha = sha256_hex(raw_ob)
                    ob_res = bronze.write_frame(
                        payload=raw_ob,
                        license_tag=COMMERCIAL_GATED_TAG,
                        fmt="json",
                        captured_ts=ts_sec,
                        source_key=ob_path.name,
                    )
                    ob_checked += 1
                    if ob_res.compressed_bytes:
                        ob_comp_sizes.append(ob_res.compressed_bytes)
                    if not dry_run and ob_res.path is not None and ob_res.path.exists():
                        rt_ob_sha = sha256_hex(decompress_zst(ob_res.path.read_bytes()))
                        if rt_ob_sha == orig_ob_sha:
                            ob_matched += 1
                    elif ob_res.sha256 == orig_ob_sha:
                        ob_matched += 1

                    ob_srows = _extract_silver_rows_from_ob(raw_ob, frame_ts_sec=ts_sec)
                    silver.ingest_rows(ob_srows, bucket_ts_sec=ts_sec)

        silver_files = silver.flush_all()
        silver_bytes = sum(p.stat().st_size for p in silver_files if p.exists())
        avg_pb_zst = (sum(pb_comp_sizes) / len(pb_comp_sizes)) if pb_comp_sizes else 0.0
        avg_ob_zst = (sum(ob_comp_sizes) / len(ob_comp_sizes)) if ob_comp_sizes else 0.0
        n_frames = max(1, pb_checked)
        projected_bronze_bytes_day = (avg_pb_zst + avg_ob_zst) * FRAMES_PER_DAY_5MIN
        projected_silver_bytes_day = (silver_bytes / n_frames) * FRAMES_PER_DAY_5MIN
        projected_gb_day = (projected_bronze_bytes_day + projected_silver_bytes_day) / (1024 ** 3)

        checksum_parity_pct = (
            100.0 * (pb_matched + ob_matched) / (pb_checked + ob_checked)
            if (pb_checked + ob_checked) > 0
            else 0.0
        )
        jitter_flip_rate = _verify_jitter_invariance(all_jkeys)
        clique_check = _verify_clique_invariants()
        isolation_check = _verify_license_isolation(work_dir)
        max_pq_per_hr = silver.max_files_per_hour()

        all_passed = (
            checksum_parity_pct == 100.0
            and jitter_flip_rate == 0.0
            and clique_check["passed"]
            and isolation_check["passed"]
            and projected_gb_day < GATE1_MAX_GB_PER_DAY
            and max_pq_per_hr <= GATE1_MAX_PARQUET_PER_HR
        )

        return {
            "clean_frames_in_db": clean_total,
            "sampled_pb_frames": pb_checked,
            "sampled_ob_frames": ob_checked,
            "checksum_parity_pct": round(checksum_parity_pct, 2),
            "journey_uid_v2_jitter_flip_rate": round(jitter_flip_rate, 6),
            "journey_uid_v2_sample_keys": min(len(all_jkeys), 500),
            "silver_total_seen_rows": silver.total_seen_rows,
            "silver_total_emitted_rows": silver.total_emitted_rows,
            "silver_delta_ratio": round(
                silver.total_emitted_rows / max(1, silver.total_seen_rows), 4
            ),
            "avg_pb_zst_mb": round(avg_pb_zst / (1024 * 1024), 3),
            "avg_ob_zst_mb": round(avg_ob_zst / (1024 * 1024), 4),
            "bronze_zstd_level": bronze_zstd,
            "silver_zstd_level": silver_zstd,
            "projected_r2_gb_per_day": round(projected_gb_day, 3),
            "projected_bronze_gb_per_day": round(projected_bronze_bytes_day / (1024 ** 3), 3),
            "projected_silver_gb_per_day": round(projected_silver_bytes_day / (1024 ** 3), 3),
            "max_parquet_files_per_hr": max_pq_per_hr,
            "clique_check": clique_check,
            "isolation_check": isolation_check,
            "gate1_thresholds": {
                "max_r2_gb_per_day": GATE1_MAX_GB_PER_DAY,
                "max_parquet_files_per_hr": GATE1_MAX_PARQUET_PER_HR,
                "max_clique_diameter_m": 150.0,
                "expected_checksum_parity_pct": 100.0,
                "expected_jitter_flip_rate": 0.0,
            },
            "all_checks_passed": all_passed,
        }
    finally:
        if created_tmp and not keep_out and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 1A Backfill & Parity Verifier")
    p.add_argument("--db", type=Path, default=DEFAULT_EVAL_DB)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    p.add_argument("--zstd-level", type=_parse_zstd_level_arg, default=DEFAULT_ZSTD_LEVEL)
    p.add_argument("--no-spread", action="store_true", help="Sample consecutive recent frames instead of spread-sampling")
    p.add_argument("--no-ob", action="store_true")
    p.add_argument("--keep-out", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    report = run_backfill_verify(
        db_path=args.db,
        out_dir=args.out_dir,
        max_frames=args.max_frames,
        include_ob=not args.no_ob,
        keep_out=args.keep_out,
        dry_run=args.dry_run,
        spread_sample=not args.no_spread,
        zstd_level=args.zstd_level,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
