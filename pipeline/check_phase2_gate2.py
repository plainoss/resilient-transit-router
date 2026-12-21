"""Phase 2 live vault readiness checker & Gate 2 stratified evaluation launcher.

Inspects `data/live/eval_audit.sqlite` and `data/live/audit_vault/openboards_40hub/`
to report exact coverage across weekday/weekend time-of-day buckets, OpenBoards
hydration %, disk headroom, and rolling cap status. Never boots cloud VMs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
BERLIN_TZ = ZoneInfo("Europe/Berlin")
DEFAULT_AUDIT_DB = ROOT / "data" / "live" / "eval_audit.sqlite"
DEFAULT_OB40_DIR = ROOT / "data" / "live" / "audit_vault" / "openboards_40hub"
DEFAULT_OUT_JSON = ROOT / "data" / "processed" / "phase1_experiments" / "gate2_24frame_v5_v6.json"


def _bucket_name(dt: datetime) -> str:
    prefix = "weekend_" if dt.weekday() >= 5 else "weekday_"
    hr = dt.hour
    if 5 <= hr < 9:
        return prefix + "AM_rush_05_09"
    if 9 <= hr < 15:
        return prefix + "midday_09_15"
    if 15 <= hr < 20:
        return prefix + "PM_rush_15_20"
    return prefix + "evening_night_20_05"


def evaluate_readiness(
    *,
    audit_db: Path = DEFAULT_AUDIT_DB,
    ob40_dir: Path = DEFAULT_OB40_DIR,
    min_frame_id: int = 626,
    max_age_sec: int = 1800,
    min_days: float = 7.0,
    min_frames: int = 24,
    min_ob_pct: float = 95.0,
    min_weekday_am: int = 1,
    min_weekday_pm: int = 1,
    min_weekend: int = 1,
) -> dict:
    if not audit_db.exists():
        return {"ready": False, "error": f"Missing audit DB: {audit_db}"}

    ob_ts = sorted(
        int(p.name[5:].split(".", 1)[0])
        for p in ob40_dir.glob("ob40_*.json.zlib")
        if p.name[5:].split(".", 1)[0].isdigit()
    ) if ob40_dir.exists() else []

    con = sqlite3.connect(f"file:{audit_db}?mode=ro", uri=True)
    try:
        cols = {str(c[1]) for c in con.execute("PRAGMA table_info(frames)").fetchall()}
        has_split = "frame_split" in cols
        if has_split:
            all_rows = con.execute(
                "SELECT frame_id, captured_ts, pb_vault_path, frame_split FROM frames "
                "WHERE pb_vault_path IS NOT NULL ORDER BY captured_ts ASC"
            ).fetchall()
        else:
            all_rows = [
                (*r, 0)
                for r in con.execute(
                    "SELECT frame_id, captured_ts, pb_vault_path FROM frames "
                    "WHERE pb_vault_path IS NOT NULL ORDER BY captured_ts ASC"
                ).fetchall()
            ]
    finally:
        con.close()

    rows_on_disk = []
    rows_min_fid = []
    n_torn_excluded = 0
    for fid, cts, pb_p, fsplit in all_rows:
        p = Path(pb_p) if Path(pb_p).is_absolute() else (ROOT / pb_p)
        if not p.exists():
            continue
        if int(fsplit or 0) != 0:
            if int(fid) >= int(min_frame_id):
                n_torn_excluded += 1
            continue
        rows_on_disk.append((int(fid), int(cts)))
        if int(fid) >= int(min_frame_id):
            rows_min_fid.append((int(fid), int(cts)))

    if not rows_on_disk:
        return {"ready": False, "error": "No vaulted frames exist on disk"}

    if not rows_min_fid:
        span_days = 0.0
        span_hours = 0.0
        first_ts_str = datetime.fromtimestamp(rows_on_disk[0][1], tz=BERLIN_TZ).isoformat()
        last_ts_str = datetime.fromtimestamp(rows_on_disk[-1][1], tz=BERLIN_TZ).isoformat()
    else:
        span_days = (rows_min_fid[-1][1] - rows_min_fid[0][1]) / 86400.0
        span_hours = (rows_min_fid[-1][1] - rows_min_fid[0][1]) / 3600.0
        first_ts_str = datetime.fromtimestamp(rows_min_fid[0][1], tz=BERLIN_TZ).isoformat()
        last_ts_str = datetime.fromtimestamp(rows_min_fid[-1][1], tz=BERLIN_TZ).isoformat()
    span_days_all = (rows_on_disk[-1][1] - rows_on_disk[0][1]) / 86400.0
    buckets: Counter[str] = Counter()
    dates: Counter[str] = Counter()
    ob_hit = 0
    for _fid, cts in rows_min_fid:
        dt = datetime.fromtimestamp(cts, tz=BERLIN_TZ)
        dates[dt.strftime("%Y-%m-%d (%a)")] += 1
        buckets[_bucket_name(dt)] += 1
        if any(0 <= cts - t <= max_age_sec for t in ob_ts):
            ob_hit += 1

    ob_pct = (100.0 * ob_hit / len(rows_min_fid)) if rows_min_fid else 0.0
    n_wd_am = buckets.get("weekday_AM_rush_05_09", 0)
    n_wd_pm = buckets.get("weekday_PM_rush_15_20", 0)
    n_wknd = sum(v for k, v in buckets.items() if k.startswith("weekend_"))

    disk = shutil.disk_usage(ROOT)
    free_gib = disk.free / (1024.0 ** 3)

    checks = {
        "span_days": {"value": round(span_days, 2), "min": min_days, "ok": span_days >= min_days},
        "n_frames_ge_min_fid": {"value": len(rows_min_fid), "min": min_frames, "ok": len(rows_min_fid) >= min_frames},
        "ob40_hydration_pct": {"value": round(ob_pct, 1), "min": min_ob_pct, "ok": ob_pct >= min_ob_pct},
        "weekday_am_rush_frames": {"value": n_wd_am, "min": min_weekday_am, "ok": n_wd_am >= min_weekday_am},
        "weekday_pm_rush_frames": {"value": n_wd_pm, "min": min_weekday_pm, "ok": n_wd_pm >= min_weekday_pm},
        "weekend_frames": {"value": n_wknd, "min": min_weekend, "ok": n_wknd >= min_weekend},
    }
    ready = all(c["ok"] for c in checks.values())

    gens_arg = "v5,v6,v7" if (ROOT / "data" / "processed" / "models_v7" / "iter9_ens" / "ensemble_config.json").exists() else "v5,v6"
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "pipeline" / "eval_live_vault_ab.py"),
        "--gens",
        gens_arg,
        "--n-frames",
        "24",
        "--min-frame-id",
        str(min_frame_id),
        "--max-age-sec",
        str(max_age_sec),
        "--threads",
        "4",
        "--out",
        str(DEFAULT_OUT_JSON),
    ]
    return {
        "ready": ready,
        "audit_db": str(audit_db),
        "n_frames_on_disk": len(rows_on_disk),
        "n_frames_ge_min_fid": len(rows_min_fid),
        "n_torn_frames_excluded": n_torn_excluded,
        "min_frame_id": min_frame_id,
        "span_hours": round(span_hours, 2),
        "span_days": round(span_days, 2),
        "span_days_all_on_disk": round(span_days_all, 2),
        "first_ts_berlin": first_ts_str,
        "last_ts_berlin": last_ts_str,
        "ob40_files": len(ob_ts),
        "free_disk_gib": round(free_gib, 2),
        "dates": dict(sorted(dates.items())),
        "buckets": dict(sorted(buckets.items())),
        "checks": checks,
        "gate2_argv": cmd,
        "gate2_command": " ".join(cmd),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Phase 2 live vault readiness for Gate 2.")
    ap.add_argument("--min-frame-id", type=int, default=626)
    ap.add_argument("--max-age-sec", type=int, default=1800)
    ap.add_argument("--min-days", type=float, default=7.0)
    ap.add_argument("--min-frames", type=int, default=24)
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    ap.add_argument("--run-gate2", action="store_true", help="Launch Gate 2 eval if ready")
    ap.add_argument("--force", action="store_true", help="Allow --run-gate2 even if checks fail")
    args = ap.parse_args()

    res = evaluate_readiness(
        min_frame_id=args.min_frame_id,
        max_age_sec=args.max_age_sec,
        min_days=args.min_days,
        min_frames=args.min_frames,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "READY" if res.get("ready") else "NOT READY"
        print(f"=== Phase 2 Gate 2 Status: {status} ===")
        if "error" in res:
            print(f"  Error: {res['error']}")
            return 1
        print(
            f"  Vault: {res['n_frames_on_disk']} clean frames on disk "
            f"({res['n_frames_ge_min_fid']} with frame_id>={res['min_frame_id']}, "
            f"{res.get('n_torn_frames_excluded', 0)} torn frame_split!=0 excluded), "
            f"span={res['span_days']}d ({res['span_hours']}h) [{res['first_ts_berlin']} .. {res['last_ts_berlin']}]"
        )
        print(f"  OB40 files: {res['ob40_files']} | Free disk: {res['free_disk_gib']} GiB")
        if res["free_disk_gib"] < 10.0:
            print("  WARNING: Free disk < 10 GiB; do not raise --rolling-cap-bytes until space is freed.")
        print("  Checks:")
        for k, v in res["checks"].items():
            mark = "PASS" if v["ok"] else "MISS"
            print(f"    [{mark}] {k:24s}: {v['value']} (req >= {v['min']})")
        print(f"  Buckets: {res['buckets']}")
        print(f"  Gate 2 cmd: {res['gate2_command']}")

    if args.run_gate2:
        if not res.get("ready") and not args.force:
            print("Refusing to launch Gate 2: criteria not yet met (pass --force to override).", file=sys.stderr)
            return 2
        env = os.environ.copy()
        env.update(
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "KMP_DUPLICATE_LIB_OK": "TRUE",
            }
        )
        subprocess.run(res["gate2_argv"], env=env, check=True)
    return 0 if res.get("ready") else 1


if __name__ == "__main__":
    raise SystemExit(main())
