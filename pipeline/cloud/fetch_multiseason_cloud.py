"""Moonshot Cloud Data Fetcher: Multi-Season Public Rail + Weather + Optional Mobilithek Drop-In.

Downloads cleanly onto the cloud VM (never modifying frozen Nov 24-30 test splits):
  1. Public HuggingFace ``piebro/deutsche-bahn-data`` (``2025-11..2026-06`` monthly processed,
     change, and plan parquets, plus ``2026-07..2026-11``).
  2. Public ``mirror.traines.eu`` (``2026-07..2026-11`` regional/supplemental parquet mirror
     where published; non-fatal graceful skip on 404/unavailable months).
  3. Extended DWD/BrightSky hourly weather covering ``2025-11-01..2026-12-16`` via
     ``pipeline.fetch_dwd_weather``.
  4. Optional pre-staged ``--mobilithek-dir`` drop-in (Bahn-Vorhersage ``Parsed Delays``
     with ``update_timestamp`` and ``is_final``, zero auth bypass).

Verifies frozen ``Nov 24-30`` test splits remain untouched and exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from pipeline.models.common import PROC_DIR, ROOT

HF_DATASET = "piebro/deutsche-bahn-data"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
TRAIN_ES_MIRROR_BASE = "https://mirror.traines.eu/deutsche-bahn-data"

EXTENDED_MONTHS: tuple[str, ...] = (
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
)
CORE_MONTHS: tuple[str, ...] = (
    "2026-07",
    "2026-08",
    "2026-09",
    "2026-10",
    "2026-11",
)
FROZEN_TEST_SPLITS: dict[str, int] = {
    "snapshots_test.parquet": 2_048_458,
    "knockon_slice_test.parquet": 1_267_903,
    "transfers_test.parquet": 305_341,
    "sample_routes_test.parquet": 600,
}

MIN_FREE_BYTES = 12 * 1024**3


def build_hf_multiseason_urls(include_core: bool = True) -> list[tuple[str, str]]:
    """Return list of (rel_path, url) for piebro/deutsche-bahn-data 2025-11..2026-06 (+ core)."""
    months = EXTENDED_MONTHS + (CORE_MONTHS if include_core else ())
    out: list[tuple[str, str]] = []
    for ym in months:
        for subdir in (
            "monthly_processed_data",
            "monthly_processed_data_change",
            "monthly_processed_data_plan",
        ):
            rel = f"{subdir}/data-{ym}.parquet"
            out.append((rel, f"{HF_RESOLVE_BASE}/{rel}"))
    return out


def build_traines_mirror_urls() -> list[tuple[str, str]]:
    """Return candidate mirror.traines.eu URLs for 2026-07..11 RV/supplemental archives."""
    out: list[tuple[str, str]] = []
    for ym in CORE_MONTHS:
        rel = f"monthly_processed_data_rv/data-{ym}.parquet"
        out.append((rel, f"{TRAIN_ES_MIRROR_BASE}/{rel}"))
    return out


def verify_frozen_test_splits(snap_dir: Path | None = None) -> dict[str, Any]:
    """Assert frozen Nov 24-30 test splits exist and match exact expected row counts."""
    sdir = snap_dir or (PROC_DIR / "snapshots_v2")
    report: dict[str, Any] = {"snap_dir": str(sdir), "splits": {}}
    if not sdir.exists():
        raise FileNotFoundError(f"Frozen snapshots dir not found: {sdir}")
    for fname, exp_rows in FROZEN_TEST_SPLITS.items():
        fpath = sdir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing frozen test split: {fpath}")
        n_rows = pq.ParquetFile(fpath).metadata.num_rows
        if n_rows != exp_rows:
            raise AssertionError(f"Frozen split {fname} row count {n_rows} != expected {exp_rows}")
        report["splits"][fname] = {"rows": int(n_rows), "status": "verified"}
    return report


def normalize_mobilithek_dropin(mobilithek_dir: Path, out_parquet: Path) -> dict[str, Any]:
    """Normalize optional pre-staged Mobilithek Parsed Delays files (update_timestamp, is_final)."""
    if not mobilithek_dir.exists():
        return {"present": False, "rows": 0}
    files = sorted(list(mobilithek_dir.glob("*.parquet")))
    if not files:
        return {"present": False, "rows": 0, "reason": "no_parquet_files"}

    con = duckdb.connect()
    try:
        sql_list = ", ".join("'" + str(p).replace("'", "''") + "'" for p in files)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"""
            COPY (
                SELECT
                    *,
                    TRY_CAST(update_timestamp AS TIMESTAMP) AS update_ts_utc,
                    COALESCE(TRY_CAST(is_final AS BOOLEAN), FALSE) AS is_final_flag
                FROM read_parquet([{sql_list}], union_by_name=true)
            ) TO '{str(out_parquet).replace("'", "''")}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        n_rows = pq.ParquetFile(out_parquet).metadata.num_rows
    finally:
        con.close()
    return {"present": True, "files": len(files), "rows": int(n_rows), "out_parquet": str(out_parquet)}


def _download_with_resume(url: str, dest: Path, *, timeout_sec: int = 120, required: bool = True) -> dict[str, Any]:
    if dest.exists() and dest.stat().st_size > 0:
        return {"path": str(dest), "status": "cached", "bytes": dest.stat().st_size}

    free_b = shutil.disk_usage(dest.parent if dest.parent.exists() else ROOT).free
    if free_b < MIN_FREE_BYTES:
        raise RuntimeError(f"Low disk ({free_b / 1024**3:.1f} GiB < 12 GiB) before {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=timeout_sec) as r:
                if r.status_code == 404 and not required:
                    return {"path": str(dest), "status": "not_found_skipped", "http_status": 404}
                r.raise_for_status()
                h = hashlib.sha256()
                total = 0
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            h.update(chunk)
                            total += len(chunk)
                tmp.replace(dest)
                return {"path": str(dest), "status": "downloaded", "bytes": total, "sha256": h.hexdigest()[:16]}
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 3:
                if not required:
                    return {"path": str(dest), "status": "skipped_error", "error": str(exc)}
                raise
            time.sleep(2.0 * attempt)
    return {"path": str(dest), "status": "unknown"}


def run_smoke_test(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    print("[fetch_multiseason_cloud][smoke] Verifying URLs, frozen test splits & optional Mobilithek drop-in...", flush=True)
    hf_urls = build_hf_multiseason_urls(include_core=True)
    es_urls = build_traines_mirror_urls()
    assert len(hf_urls) == 39, f"Expected 39 HF monthly URLs (13 months x 3), got {len(hf_urls)}"
    assert len(es_urls) == 5, f"Expected 5 traines mirror URLs, got {len(es_urls)}"

    frozen_rep = verify_frozen_test_splits()

    # Synthetic optional Mobilithek drop-in normalization check
    sm_dir = Path("/tmp/fetch_multiseason_smoke")
    shutil.rmtree(sm_dir, ignore_errors=True)
    mob_dir = sm_dir / "mobilithek"
    mob_dir.mkdir(parents=True, exist_ok=True)
    df_mob = pd.DataFrame(
        [
            {
                "id": "-100-2611201100-2",
                "eva": "8000240",
                "update_timestamp": "2026-11-20T11:30:00Z",
                "is_final": True,
                "delay_min": 8.0,
            }
        ]
    )
    pq.write_table(pa.Table.from_pandas(df_mob, preserve_index=False), mob_dir / "parsed_sample.parquet")
    mob_rep = normalize_mobilithek_dropin(mob_dir, sm_dir / "mobilithek_normalized.parquet")
    assert mob_rep["present"] is True and mob_rep["rows"] == 1
    shutil.rmtree(sm_dir, ignore_errors=True)

    summary = {
        "n_hf_urls": len(hf_urls),
        "n_traines_urls": len(es_urls),
        "frozen_test_splits": frozen_rep["splits"],
        "mobilithek_dropin_test_rows": mob_rep["rows"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    print(f"[fetch_multiseason_cloud][smoke PASSED] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--mobilithek-dir", type=Path, default=None, help="Optional pre-staged Mobilithek Parsed Delays dir")
    parser.add_argument("--skip-weather", action="store_true")
    parser.add_argument("--weather-start", default="2025-11-01")
    parser.add_argument("--weather-end", default="2026-12-16")
    parser.add_argument("--manifest-out", type=Path, default=PROC_DIR / "multiseason_fetch_manifest.json")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test(args)
        return

    t0 = time.time()
    frozen_before = verify_frozen_test_splits()
    hf_dir = args.raw_dir / "hf"
    mirror_dir = args.raw_dir / "traines_mirror"

    hf_results = []
    for rel, url in build_hf_multiseason_urls(include_core=True):
        # Skip monthly_processed_data/data-2026-11.parquet if stored in raw/data-2026-11.parquet
        if rel == "monthly_processed_data/data-2026-11.parquet" and (args.raw_dir / "data-2026-11.parquet").exists():
            hf_results.append({"rel": rel, "status": "cached_local_nov"})
            continue
        ym_str = rel.split("data-", 1)[1][:7]
        is_req = ym_str in CORE_MONTHS and not rel.startswith("monthly_processed_data_plan/")
        res = _download_with_resume(url, hf_dir / rel, required=is_req)
        hf_results.append({"rel": rel, **res})
        print(f"[fetch][hf] {rel}: {res['status']}", flush=True)

    mirror_results = []
    for rel, url in build_traines_mirror_urls():
        res = _download_with_resume(url, mirror_dir / rel, required=False)
        mirror_results.append({"rel": rel, **res})
        print(f"[fetch][traines] {rel}: {res['status']}", flush=True)

    weather_status: dict[str, Any] = {"skipped": True}
    if not args.skip_weather:
        wx_out = PROC_DIR / "dwd_weather_multiseason.parquet"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pipeline.fetch_dwd_weather",
                "--start-date",
                args.weather_start,
                "--end-date",
                args.weather_end,
                "--output",
                str(wx_out),
            ],
            check=True,
        )
        weather_status = {"skipped": False, "out_path": str(wx_out)}

    mob_status = {"present": False, "rows": 0}
    if args.mobilithek_dir is not None:
        mob_status = normalize_mobilithek_dropin(args.mobilithek_dir, PROC_DIR / "mobilithek_parsed_delays.parquet")

    frozen_after = verify_frozen_test_splits()
    assert frozen_before["splits"] == frozen_after["splits"]

    manifest = {
        "hf_files": hf_results,
        "traines_mirror_files": mirror_results,
        "weather": weather_status,
        "mobilithek": mob_status,
        "frozen_test_splits": frozen_after,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[fetch_multiseason_cloud] Complete in {time.time() - t0:.1f}s -> {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
