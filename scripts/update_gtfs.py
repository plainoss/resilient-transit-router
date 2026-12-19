#!/usr/bin/env python3
"""Conditionally fetch, validate, atomically swap, and hot-reload Germany static GTFS feeds.

Uses stdlib only so it can run safely from a systemd timer or cron without a heavy venv.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

log = logging.getLogger("update_gtfs")
BERLIN_TZ = ZoneInfo("Europe/Berlin")
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FEEDS: dict[str, tuple[str, int]] = {
    "fv_free.zip": ("https://download.gtfs.de/germany/fv_free/latest.zip", 100),
    "rv_free.zip": ("https://download.gtfs.de/germany/rv_free/latest.zip", 1_000),
}
REQUIRED_GTFS_FILES = ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt")


def _load_dotenv_if_present(path: Path) -> None:
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        log.warning("Could not read dotenv %s: %s", path, exc)


def _parse_yyyymmdd(raw: str) -> date | None:
    s = raw.strip()
    if len(s) != 8 or not s.isdigit():
        return None
    try:
        return date(int(s[0:4]), int(s[4:6]), int(s[6:8]))
    except ValueError:
        return None


def validate_gtfs_zip(path: Path, min_trips: int, reference_date: date | None = None) -> dict[str, object]:
    """Validate zip integrity, required GTFS CSVs, trip count floor, and calendar coverage."""
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"{path} missing or empty")

    ref_date = reference_date or datetime.now(tz=BERLIN_TZ).date()
    min_d: date | None = None
    max_d: date | None = None
    trip_count = 0

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        missing = [fn for fn in REQUIRED_GTFS_FILES if fn not in names]
        if missing:
            raise ValueError(f"{path.name} missing required GTFS files: {missing}")
        if "calendar.txt" not in names and "calendar_dates.txt" not in names:
            raise ValueError(f"{path.name} missing both calendar.txt and calendar_dates.txt")
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"{path.name} failed CRC integrity check on member: {bad_member}")

        # Count trips quickly (header + non-empty lines)
        with zf.open("trips.txt") as f:
            reader = io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace")
            header = reader.readline()
            if "trip_id" not in header:
                raise ValueError(f"{path.name} trips.txt missing trip_id header")
            for line in reader:
                if line.strip():
                    trip_count += 1
        if trip_count < min_trips:
            raise ValueError(f"{path.name} has only {trip_count} trips (minimum {min_trips})")

        def _upd(d: date | None) -> None:
            nonlocal min_d, max_d
            if d is None:
                return
            min_d = d if min_d is None else min(min_d, d)
            max_d = d if max_d is None else max(max_d, d)

        if "calendar.txt" in names:
            with zf.open("calendar.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace")):
                    _upd(_parse_yyyymmdd(row.get("start_date") or ""))
                    _upd(_parse_yyyymmdd(row.get("end_date") or ""))
        if "calendar_dates.txt" in names:
            with zf.open("calendar_dates.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace")):
                    if (row.get("exception_type") or "").strip() == "1":
                        _upd(_parse_yyyymmdd(row.get("date") or ""))

    if min_d is None or max_d is None:
        raise ValueError(f"{path.name} contains no valid calendar service dates")
    if max_d < ref_date:
        raise ValueError(f"{path.name} expired (max_date={max_d.isoformat()} < today={ref_date.isoformat()})")

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "trips": trip_count,
        "min_date": min_d.isoformat(),
        "max_date": max_d.isoformat(),
        "sha256": h.hexdigest(),
    }


def _load_meta(meta_path: Path) -> dict[str, dict[str, str]]:
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_meta(meta_path: Path, meta: dict[str, dict[str, str]]) -> None:
    tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, meta_path)


def _fetch_conditional(
    url: str,
    dest_part: Path,
    etag: str | None,
    last_modified: str | None,
    timeout_sec: float,
    force: bool,
) -> tuple[bool, dict[str, str]]:
    headers = {"User-Agent": "resilient-transit-router-gtfs-updater/1.0"}
    if not force:
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            tmp_dir = dest_part.parent
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with dest_part.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            new_meta = {
                "etag": (resp.headers.get("ETag") or "").strip(),
                "last_modified": (resp.headers.get("Last-Modified") or "").strip(),
                "fetched_at_utc": datetime.now(tz=timezone.utc).isoformat(),
            }
            return True, new_meta
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return False, {}
        raise


def _post_reload(reload_url: str, admin_token: str | None, timeout_sec: float) -> tuple[bool, int | None, str]:
    headers = {"Content-Length": "0", "User-Agent": "resilient-transit-router-gtfs-updater/1.0"}
    if admin_token:
        headers["Authorization"] = f"Bearer {admin_token}"
    req = urllib.request.Request(reload_url, data=b"", method="POST", headers=headers)
    host = (urllib.parse.urlparse(reload_url).hostname or "").lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("127.0.0.1", "localhost", "::1")
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace").strip()
            status = int(resp.getcode() or 200)
            return 200 <= status < 300, status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        return False, int(exc.code), body
    except Exception as exc:
        return False, None, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw", help="Directory containing fv_free.zip & rv_free.zip")
    parser.add_argument("--reload-url", type=str, default=None, help="Optional engine reload URL (e.g. http://127.0.0.1:8081/api/admin/reload_feeds)")
    parser.add_argument("--reload-timeout", type=float, default=60.0, help="HTTP reload timeout in seconds")
    parser.add_argument("--fetch-timeout", type=float, default=120.0, help="HTTP download timeout in seconds")
    parser.add_argument("--force", action="store_true", help="Ignore cached ETag / Last-Modified headers")
    parser.add_argument("--dry-run", action="store_true", help="Validate downloaded zips without swapping or reloading")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    _load_dotenv_if_present(REPO_ROOT / ".env")
    admin_token = os.environ.get("ADMIN_TOKEN", "").strip() or None

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / ".gtfs_update_meta.json"
    meta = _load_meta(meta_path)

    swapped: list[tuple[Path, Path | None]] = []
    staged: list[tuple[str, Path, Path, dict[str, str], dict[str, object]]] = []

    def _rollback() -> None:
        for dest, prev_bak in reversed(swapped):
            if prev_bak is not None and prev_bak.exists():
                os.replace(prev_bak, dest)
                log.warning("[rollback] restored %s from %s", dest, prev_bak)
            elif prev_bak is None:
                dest.unlink(missing_ok=True)
                log.warning("[rollback] removed newly created %s", dest)

    try:
        for fname, (url, min_trips) in DEFAULT_FEEDS.items():
            dest = raw_dir / fname
            part = raw_dir / f".{fname}.part.{os.getpid()}"
            prev_meta = meta.get(fname, {})
            updated, new_meta = _fetch_conditional(
                url,
                part,
                prev_meta.get("etag") if dest.exists() else None,
                prev_meta.get("last_modified") if dest.exists() else None,
                timeout_sec=args.fetch_timeout,
                force=args.force or not dest.exists(),
            )
            if not updated:
                log.info("[304] %s unchanged", fname)
                continue
            info = validate_gtfs_zip(part, min_trips=min_trips)
            log.info(
                "[valid] %s: %d bytes, %d trips, bounds %s..%s, sha256=%s",
                fname,
                info["bytes"],
                info["trips"],
                info["min_date"],
                info["max_date"],
                str(info["sha256"])[:12],
            )
            if prev_meta.get("sha256") == info["sha256"] and dest.exists() and not args.force:
                log.info("[skip] %s content identical to active file (sha256 match)", fname)
                part.unlink(missing_ok=True)
                meta[fname] = {**prev_meta, **new_meta}
                continue
            if args.dry_run:
                part.unlink(missing_ok=True)
                continue
            staged.append((fname, part, dest, new_meta, info))

        if not staged:
            if not args.dry_run:
                _save_meta(meta_path, meta)
            log.info("No GTFS feed updates to apply.")
            return 0

        # Backup active files as *.prev.zip, then atomically swap all updated feeds
        for fname, part, dest, new_meta, info in staged:
            prev_bak: Path | None = None
            if dest.exists():
                prev_bak = raw_dir / f"{fname}.prev"
                tmp_bak = raw_dir / f".{fname}.prev.tmp.{os.getpid()}"
                shutil.copy2(dest, tmp_bak)
                os.replace(tmp_bak, prev_bak)
            os.replace(part, dest)
            swapped.append((dest, prev_bak))
            meta[fname] = {**new_meta, "sha256": str(info["sha256"]), "max_date": str(info["max_date"])}
            log.info("[swapped] %s -> %s", fname, dest)

        if args.reload_url:
            ok, status, body = _post_reload(args.reload_url, admin_token, timeout_sec=args.reload_timeout)
            if not ok:
                log.error("Engine reload failed (%s %s); rolling back swapped GTFS feeds!", status, body)
                _rollback()
                return 1
            log.info("[reloaded] %s HTTP %s: %s", args.reload_url, status, body)

        _save_meta(meta_path, meta)
        return 0
    except Exception as exc:
        log.error("GTFS update aborted: %s", exc)
        if swapped:
            _rollback()
        for _fname, part, _dest, _m, _i in staged:
            part.unlink(missing_ok=True)
        for pattern in (f".*.part.{os.getpid()}", f".*.prev.tmp.{os.getpid()}"):
            for p in raw_dir.glob(pattern):
                p.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
