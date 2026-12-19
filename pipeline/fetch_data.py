"""Fetch Germany static GTFS, live GTFS-RT, and historical DB delay data."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

SOURCES = {
    "fv_free.zip": "https://download.gtfs.de/germany/fv_free/latest.zip",
    "rv_free.zip": "https://download.gtfs.de/germany/rv_free/latest.zip",
    "realtime-free.pb": "https://realtime.gtfs.de/realtime-free.pb",
    "stations.csv": (
        "https://raw.githubusercontent.com/trainline-eu/stations/master/stations.csv"
    ),
    "data-2026-11.parquet": (
        "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/"
        "monthly_processed_data/data-2026-11.parquet"
    ),
}


def download_file(name: str, url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[skip] {name} already exists ({size_mb:.2f} MiB)")
        return

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] {name} <- {url}")
    t0 = time.time()
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        next_report = 25 * 1024 * 1024
        with tmp_dest.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                if total and downloaded >= next_report:
                    pct = 100.0 * downloaded / total
                    print(f"  ... {downloaded / (1024*1024):.1f} / {total / (1024*1024):.1f} MiB ({pct:.0f}%)")
                    next_report += 25 * 1024 * 1024
    tmp_dest.replace(dest)
    dt = time.time() - t0
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[ok]   {name} ({size_mb:.2f} MiB) in {dt:.1f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument(
        "--only",
        nargs="*",
        choices=list(SOURCES.keys()),
        help="Optional subset of files to download",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    targets = args.only if args.only else list(SOURCES.keys())
    for name in targets:
        download_file(name, SOURCES[name], RAW_DIR / name, force=args.force)

    print("\nSummary of data/raw/:")
    for name in SOURCES:
        p = RAW_DIR / name
        if p.exists():
            print(f"  {name:24s} {p.stat().st_size:12,d} bytes")
        else:
            print(f"  {name:24s} MISSING")
    return 0


if __name__ == "__main__":
    sys.exit(main())
