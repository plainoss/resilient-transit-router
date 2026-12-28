#!/usr/bin/env python3
"""Conditionally fetch, validate, atomically swap, and hot-reload Germany static GTFS feeds.

Uses stdlib only so it can run safely from a systemd timer or cron without a heavy venv.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import http.cookiejar
import io
import json
import logging
import os
from pathlib import Path
import shutil
import ssl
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
DEFAULT_SINGLE_NAME = "delfi_static.zip"
DEFAULT_SINGLE_MIN_TRIPS = 1_000
DEFAULT_SINGLE_MIN_FREE_MB = 1_500
DEFAULT_SPLIT_MIN_FREE_MB = 200
REQUIRED_GTFS_FILES = ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt")
CALENDAR_EXPIRY_WARN_DAYS = 7
RELOAD_STATE_KEY = "_reload_state"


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

    days_remaining = (max_d - ref_date).days
    calendar_expiring_soon = days_remaining < CALENDAR_EXPIRY_WARN_DAYS
    if calendar_expiring_soon:
        log.warning(
            "[expiry] %s calendar expires soon: max_date=%s (%d days remaining < %d-day threshold)",
            path.name,
            max_d.isoformat(),
            days_remaining,
            CALENDAR_EXPIRY_WARN_DAYS,
        )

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
        "days_remaining": days_remaining,
        "calendar_expiring_soon": calendar_expiring_soon,
        "sha256": h.hexdigest(),
    }


def berlin_today() -> date:
    return datetime.now(tz=BERLIN_TZ).date()


def should_reload_for_new_berlin_day(meta: dict[str, dict[str, str]], today_berlin: date) -> bool:
    """Return True if the Europe/Berlin date differs from the last recorded reload date."""
    state = meta.get(RELOAD_STATE_KEY)
    last_reload = state.get("last_reload_date_berlin") if isinstance(state, dict) else None
    return last_reload != today_berlin.isoformat()


def record_reload_date_berlin(meta: dict[str, dict[str, str]], today_berlin: date) -> None:
    state = meta.get(RELOAD_STATE_KEY)
    if not isinstance(state, dict):
        state = {}
        meta[RELOAD_STATE_KEY] = state
    state["last_reload_date_berlin"] = today_berlin.isoformat()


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


def _validate_single_name(raw: str) -> str:
    name = raw.strip()
    if (
        not name
        or name != Path(name).name
        or "/" in name
        or "\\" in name
        or name.startswith(".")
        or ".." in name
        or not name.lower().endswith(".zip")
    ):
        raise ValueError(f"invalid --single-name {raw!r}: expected a plain *.zip filename")
    return name


def _is_mobilithek_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").rstrip(".").lower()
    return host == "mobilithek.info" or host.endswith(".mobilithek.info")


def _resolve_client_identity(
    url: str,
    explicit_cert: Path | None,
    explicit_key: Path | None,
) -> tuple[Path | None, Path | None]:
    if explicit_cert is not None or explicit_key is not None:
        return explicit_cert, explicit_key
    if _is_mobilithek_url(url):
        env_cert = os.environ.get("MOBILITHEK_CERT_PATH", "").strip()
        env_key = os.environ.get("MOBILITHEK_KEY_PATH", "").strip()
        return (Path(env_cert) if env_cert else None, Path(env_key) if env_key else None)
    return None, None


def _within_quota_interval(
    prev_meta: dict[str, str],
    min_interval_hours: float,
    now_utc: datetime | None = None,
) -> tuple[bool, float]:
    """Return (should_skip, hours_since_last_fetch) for quota-limited feeds."""
    if min_interval_hours <= 0:
        return False, 0.0
    raw = str(prev_meta.get("fetched_at_utc") or "").strip()
    if not raw:
        return False, 0.0
    try:
        last_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return False, 0.0
    ref = now_utc or datetime.now(tz=timezone.utc)
    elapsed_hours = max(0.0, (ref - last_dt).total_seconds() / 3600.0)
    return elapsed_hours < min_interval_hours, elapsed_hours


def _check_disk_space(target_dir: Path, min_free_mb: int) -> None:
    if min_free_mb <= 0:
        return
    usage = shutil.disk_usage(target_dir)
    free_mb = usage.free // (1024 * 1024)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"insufficient disk space in {target_dir}: {free_mb} MiB free < {min_free_mb} MiB required"
        )


def _build_ssl_context(client_cert: Path | None, client_key: Path | None) -> ssl.SSLContext | None:
    if client_cert is None and client_key is None:
        return None
    if client_cert is None or client_key is None:
        raise ValueError("--client-cert and --client-key must be provided together")
    if not client_cert.is_file():
        raise ValueError(f"client certificate file not found: {client_cert}")
    if not client_key.is_file():
        raise ValueError(f"client key file not found: {client_key}")
    ctx = ssl.create_default_context()
    try:
        ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
    except (ssl.SSLError, OSError) as exc:
        # Never echo key contents or passphrases into logs/errors.
        raise ValueError(f"failed to load mTLS client cert/key ({type(exc).__name__})") from None
    return ctx


def _redact_url(url: str) -> str:
    """Return scheme://host[:port]/path without userinfo, query tokens, or fragments."""
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        return "<invalid-url>"
    scheme = (parsed.scheme or "").lower()
    hostname = parsed.hostname or ""
    if scheme not in ("http", "https", "ftp") or not hostname:
        return f"{scheme}:<redacted>" if scheme else "<redacted>"
    netloc = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urllib.parse.urlunsplit((scheme, netloc, parsed.path, "", ""))


def _close_quietly(fp) -> None:
    if fp is None:
        return
    try:
        fp.close()
    except OSError:
        pass


class _NoHttpsDowngradeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects that downgrade https:// to http:// or any non-https scheme."""

    def _validate_redirect(self, old_url: str, new_url: str, fp=None) -> str:
        try:
            resolved_newurl = urllib.parse.urljoin(old_url, new_url)
            old_scheme = (urllib.parse.urlsplit(old_url).scheme or "").lower()
            new_scheme = (urllib.parse.urlsplit(resolved_newurl).scheme or "").lower()
        except ValueError:
            _close_quietly(fp)
            raise urllib.error.URLError(
                f"Refusing malformed redirect: {_redact_url(old_url)} -> <invalid-url>"
            ) from None
        if old_scheme == "https" and new_scheme != "https":
            _close_quietly(fp)
            raise urllib.error.URLError(
                f"Refusing insecure redirect downgrade ({old_scheme} -> {new_scheme or 'unknown'}): "
                f"{_redact_url(old_url)} -> {_redact_url(resolved_newurl)}"
            )
        return resolved_newurl

    def http_error_302(self, req, fp, code, msg, headers):
        newurl = headers.get("location") or headers.get("uri")
        if newurl is not None:
            self._validate_redirect(req.full_url, newurl, fp=fp)
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_newurl = self._validate_redirect(req.full_url, newurl, fp=fp)
        return super().redirect_request(req, fp, code, msg, headers, resolved_newurl)


def _build_fetch_opener(
    ssl_context: ssl.SSLContext | None = None,
    extra_handlers: tuple[urllib.request.BaseHandler, ...] = (),
) -> tuple[urllib.request.OpenerDirector, http.cookiejar.CookieJar]:
    """Build a urllib opener with an isolated CookieJar and https-downgrade protection."""
    cookie_jar = http.cookiejar.CookieJar()
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.HTTPCookieProcessor(cookie_jar),
        _NoHttpsDowngradeRedirectHandler(),
    ]
    if ssl_context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=ssl_context))
    handlers.extend(extra_handlers)
    return urllib.request.build_opener(*handlers), cookie_jar


def _fetch_conditional(
    url: str,
    dest_part: Path,
    etag: str | None,
    last_modified: str | None,
    timeout_sec: float,
    force: bool,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[bool, dict[str, str]]:
    parsed = urllib.parse.urlparse(url)
    if ssl_context is not None and parsed.scheme.lower() != "https":
        raise ValueError("mTLS client certificate requires an https:// URL")
    headers = {"User-Agent": "resilient-transit-router-gtfs-updater/1.0"}
    if not force:
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

    opener, _cookie_jar = _build_fetch_opener(ssl_context=ssl_context)
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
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
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "raw", help="Directory containing fv_free.zip & rv_free.zip (or single unified zip)")
    parser.add_argument("--single-url", type=str, default=None, help="Optional single unified GTFS zip URL (e.g. Mobilithek DELFI static) instead of fv_free/rv_free")
    parser.add_argument("--single-name", type=str, default=DEFAULT_SINGLE_NAME, help=f"Destination filename inside --raw-dir for --single-url (default: {DEFAULT_SINGLE_NAME})")
    parser.add_argument("--delfi-url", type=str, default=None, help="Optional secondary official DELFI static GTFS zip URL fetched alongside fv_free/rv_free (hybrid horizon mode)")
    parser.add_argument("--delfi-dir", type=Path, default=REPO_ROOT / "data" / "raw_delfi", help="Destination directory for --delfi-url (default: data/raw_delfi)")
    parser.add_argument("--min-interval-hours", type=float, default=0.0, help="Skip quota-limited single/DELFI downloads if fetched within this many hours (recommended: 48 for DELFI's 5/week quota)")
    parser.add_argument("--min-free-mb", type=int, default=None, help="Abort download if target filesystem has less than this many MiB free")
    parser.add_argument("--client-cert", type=Path, default=None, help="Optional PEM client certificate path for mTLS --single-url/--delfi-url fetches")
    parser.add_argument("--client-key", type=Path, default=None, help="Optional PEM client private key path for mTLS --single-url/--delfi-url fetches")
    parser.add_argument("--reload-url", type=str, default=None, help="Optional engine reload URL (e.g. http://127.0.0.1:8081/api/admin/reload_feeds)")
    parser.add_argument("--reload-timeout", type=float, default=60.0, help="HTTP reload timeout in seconds")
    parser.add_argument("--fetch-timeout", type=float, default=120.0, help="HTTP download timeout in seconds")
    parser.add_argument("--force", action="store_true", help="Ignore cached ETag / Last-Modified headers")
    parser.add_argument("--dry-run", action="store_true", help="Validate downloaded zips without swapping or reloading")
    parser.add_argument(
        "--archive-r2",
        action="store_true",
        help="Archive dated static snapshots to R2 (also enabled by RTR_STATIC_ARCHIVE_R2=true)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    _load_dotenv_if_present(REPO_ROOT / ".env")
    admin_token = (
        os.environ.get("ADMIN_TOKEN", "").strip()
        or os.environ.get("RTR_ADMIN_TOKEN", "").strip()
        or None
    )

    single_url = args.single_url.strip() if args.single_url else None
    if single_url == "":
        single_url = None
    delfi_url = args.delfi_url.strip() if args.delfi_url else None
    if delfi_url == "":
        delfi_url = None
    if single_url is not None and delfi_url is not None:
        log.error("--single-url and --delfi-url are mutually exclusive")
        return 1
    if (args.client_cert is not None or args.client_key is not None) and single_url is None and delfi_url is None:
        log.error("--client-cert and --client-key require --single-url or --delfi-url")
        return 1
    if args.min_interval_hours < 0:
        log.error("--min-interval-hours must be >= 0")
        return 1
    if args.min_free_mb is not None and args.min_free_mb < 0:
        log.error("--min-free-mb must be >= 0")
        return 1
    try:
        cert_url = single_url or delfi_url or ""
        resolved_cert, resolved_key = _resolve_client_identity(cert_url, args.client_cert, args.client_key)
        ssl_context = _build_ssl_context(resolved_cert, resolved_key) if cert_url else None
        if single_url is not None:
            single_name = _validate_single_name(args.single_name)
            feeds: dict[str, tuple[str, int]] = {
                single_name: (single_url, DEFAULT_SINGLE_MIN_TRIPS)
            }
        else:
            if delfi_url is not None:
                _validate_single_name(args.single_name)
            feeds = DEFAULT_FEEDS
    except ValueError as exc:
        log.error("Invalid arguments: %s", exc)
        return 1

    min_free_mb = args.min_free_mb
    if min_free_mb is None:
        min_free_mb = DEFAULT_SINGLE_MIN_FREE_MB if (single_url or delfi_url) else DEFAULT_SPLIT_MIN_FREE_MB

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / ".gtfs_update_meta.json"
    meta = _load_meta(meta_path)
    today_berlin = berlin_today()

    swapped: list[tuple[Path, Path | None]] = []
    staged: list[tuple[str, Path, Path, dict[str, str], dict[str, object]]] = []
    validated_infos: list[dict[str, object]] = []

    def _emit_summary(*, reloaded: bool, reload_reason: str) -> None:
        days_list = [int(i["days_remaining"]) for i in validated_infos if "days_remaining" in i]
        # Also include persisted max_date from unchanged/304 feeds for visibility.
        for fname in feeds:
            if any(i.get("file") == fname for i in validated_infos):
                continue
            saved_max = _parse_yyyymmdd(str(meta.get(fname, {}).get("max_date") or "").replace("-", ""))
            if saved_max is not None:
                rem = (saved_max - today_berlin).days
                days_list.append(rem)
                if rem < CALENDAR_EXPIRY_WARN_DAYS:
                    log.warning(
                        "[expiry] %s cached calendar expires soon: max_date=%s (%d days remaining < %d-day threshold)",
                        fname,
                        saved_max.isoformat(),
                        rem,
                        CALENDAR_EXPIRY_WARN_DAYS,
                    )
        min_days_remaining = min(days_list) if days_list else None
        expiring_soon = (
            min_days_remaining is not None and min_days_remaining < CALENDAR_EXPIRY_WARN_DAYS
        )
        state = meta.get(RELOAD_STATE_KEY, {})
        summary = {
            "reloaded": reloaded,
            "reload_reason": reload_reason,
            "last_reload_date_berlin": state.get("last_reload_date_berlin"),
            "calendar_expiring_soon": expiring_soon,
            "days_remaining": min_days_remaining,
            "feeds": [
                {
                    "file": i["file"],
                    "min_date": i.get("min_date"),
                    "max_date": i["max_date"],
                    "days_remaining": i["days_remaining"],
                    "calendar_expiring_soon": i["calendar_expiring_soon"],
                }
                for i in validated_infos
            ],
        }
        if delfi_summary is not None:
            summary["delfi"] = delfi_summary
        print(json.dumps(summary, sort_keys=True), flush=True)

    delfi_summary: dict[str, object] | None = None
    delfi_updated = False
    delfi_pending_meta: tuple[Path, dict[str, dict[str, str]]] | None = None

    def _run_secondary_delfi() -> None:
        nonlocal delfi_summary, delfi_updated, delfi_pending_meta
        if delfi_url is None:
            return
        delfi_dir: Path = args.delfi_dir
        delfi_dir.mkdir(parents=True, exist_ok=True)
        delfi_meta_path = delfi_dir / ".gtfs_update_meta.json"
        delfi_meta = _load_meta(delfi_meta_path)
        fname = _validate_single_name(args.single_name)
        dest = delfi_dir / fname
        prev = delfi_meta.get(fname, {})
        if not args.force and dest.exists():
            skip, elapsed_h = _within_quota_interval(prev, args.min_interval_hours)
            if skip:
                log.info(
                    "[quota-skip] %s fetched %.1fh ago (< %.1fh min interval)",
                    fname,
                    elapsed_h,
                    args.min_interval_hours,
                )
                delfi_summary = {
                    "file": fname,
                    "status": "quota_skipped",
                    "min_date": prev.get("min_date"),
                    "max_date": prev.get("max_date"),
                    "hours_since_fetch": round(elapsed_h, 2),
                }
                return
        _check_disk_space(delfi_dir, min_free_mb)
        part = delfi_dir / f".{fname}.part.{os.getpid()}"
        try:
            updated, new_meta = _fetch_conditional(
                delfi_url,
                part,
                prev.get("etag") if dest.exists() else None,
                prev.get("last_modified") if dest.exists() else None,
                timeout_sec=max(args.fetch_timeout, 300.0),
                force=args.force or not dest.exists(),
                ssl_context=ssl_context,
            )
            if not updated:
                log.info("[304] %s unchanged", fname)
                delfi_summary = {
                    "file": fname,
                    "status": "unchanged",
                    "min_date": prev.get("min_date"),
                    "max_date": prev.get("max_date"),
                }
                return
            info = validate_gtfs_zip(part, min_trips=DEFAULT_SINGLE_MIN_TRIPS, reference_date=today_berlin)
            log.info(
                "[valid] %s: %d bytes, %d trips, bounds %s..%s (%d days left), sha256=%s",
                fname,
                info["bytes"],
                info["trips"],
                info["min_date"],
                info["max_date"],
                info["days_remaining"],
                str(info["sha256"])[:12],
            )
            if prev.get("sha256") == info["sha256"] and dest.exists() and not args.force:
                part.unlink(missing_ok=True)
                delfi_meta[fname] = {
                    **prev,
                    **new_meta,
                    "min_date": str(info["min_date"]),
                    "max_date": str(info["max_date"]),
                }
                if not args.dry_run:
                    _save_meta(delfi_meta_path, delfi_meta)
                delfi_summary = {
                    "file": fname,
                    "status": "sha256_match",
                    "min_date": info["min_date"],
                    "max_date": info["max_date"],
                }
                return
            if args.dry_run:
                part.unlink(missing_ok=True)
                delfi_summary = {
                    "file": fname,
                    "status": "dry_run_valid",
                    "min_date": info["min_date"],
                    "max_date": info["max_date"],
                }
                return
            prev_bak: Path | None = None
            if dest.exists():
                prev_bak = delfi_dir / f"{fname}.prev"
                tmp_bak = delfi_dir / f".{fname}.prev.tmp.{os.getpid()}"
                shutil.copy2(dest, tmp_bak)
                os.replace(tmp_bak, prev_bak)
            os.replace(part, dest)
            swapped.append((dest, prev_bak))
            delfi_meta[fname] = {
                **new_meta,
                "sha256": str(info["sha256"]),
                "min_date": str(info["min_date"]),
                "max_date": str(info["max_date"]),
            }
            delfi_pending_meta = (delfi_meta_path, delfi_meta)
            delfi_updated = True
            delfi_summary = {
                "file": fname,
                "status": "updated",
                "min_date": info["min_date"],
                "max_date": info["max_date"],
            }
        finally:
            part.unlink(missing_ok=True)

    def _rollback() -> None:
        for dest, prev_bak in reversed(swapped):
            if prev_bak is not None and prev_bak.exists():
                os.replace(prev_bak, dest)
                log.warning("[rollback] restored %s from %s", dest, prev_bak)
            elif prev_bak is None:
                dest.unlink(missing_ok=True)
                log.warning("[rollback] removed newly created %s", dest)

    try:
        for fname, (url, min_trips) in feeds.items():
            dest = raw_dir / fname
            part = raw_dir / f".{fname}.part.{os.getpid()}"
            prev_meta = meta.get(fname, {})
            if single_url is not None and not args.force and dest.exists():
                skip, elapsed_h = _within_quota_interval(prev_meta, args.min_interval_hours)
                if skip:
                    log.info(
                        "[quota-skip] %s fetched %.1fh ago (< %.1fh min interval)",
                        fname,
                        elapsed_h,
                        args.min_interval_hours,
                    )
                    continue
            _check_disk_space(raw_dir, min_free_mb)
            updated, new_meta = _fetch_conditional(
                url,
                part,
                prev_meta.get("etag") if dest.exists() else None,
                prev_meta.get("last_modified") if dest.exists() else None,
                timeout_sec=args.fetch_timeout,
                force=args.force or not dest.exists(),
                ssl_context=ssl_context if single_url is not None else None,
            )
            if not updated:
                log.info("[304] %s unchanged", fname)
                continue
            info = validate_gtfs_zip(part, min_trips=min_trips, reference_date=today_berlin)
            validated_infos.append(info)
            log.info(
                "[valid] %s: %d bytes, %d trips, bounds %s..%s (%d days left), sha256=%s",
                fname,
                info["bytes"],
                info["trips"],
                info["min_date"],
                info["max_date"],
                info["days_remaining"],
                str(info["sha256"])[:12],
            )
            if prev_meta.get("sha256") == info["sha256"] and dest.exists() and not args.force:
                log.info("[skip] %s content identical to active file (sha256 match)", fname)
                part.unlink(missing_ok=True)
                meta[fname] = {
                    **prev_meta,
                    **new_meta,
                    "min_date": str(info["min_date"]),
                    "max_date": str(info["max_date"]),
                }
                continue
            if args.dry_run:
                part.unlink(missing_ok=True)
                continue
            staged.append((fname, part, dest, new_meta, info))

        if delfi_url is not None:
            _run_secondary_delfi()

        if not staged and not delfi_updated:
            reloaded = False
            reload_reason = "none"
            if (
                args.reload_url
                and not args.dry_run
                and should_reload_for_new_berlin_day(meta, today_berlin)
            ):
                log.info(
                    "[daily-reload] Europe/Berlin date rolled over to %s; reloading %s despite unchanged zips",
                    today_berlin.isoformat(),
                    args.reload_url,
                )
                ok, status, body = _post_reload(
                    args.reload_url, admin_token, timeout_sec=args.reload_timeout
                )
                if not ok:
                    log.error("Daily rollover reload failed (%s %s)", status, body)
                    return 1
                record_reload_date_berlin(meta, today_berlin)
                reloaded = True
                reload_reason = "new_berlin_day"
                log.info("[reloaded] %s HTTP %s: %s", args.reload_url, status, body)
            if not args.dry_run:
                _save_meta(meta_path, meta)
            log.info("No GTFS feed updates to apply.")
            _emit_summary(reloaded=reloaded, reload_reason=reload_reason)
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
            meta[fname] = {
                **new_meta,
                "sha256": str(info["sha256"]),
                "min_date": str(info["min_date"]),
                "max_date": str(info["max_date"]),
            }
            log.info("[swapped] %s -> %s", fname, dest)

        reloaded = False
        reload_reason = "none"
        if args.reload_url:
            ok, status, body = _post_reload(args.reload_url, admin_token, timeout_sec=args.reload_timeout)
            if not ok:
                log.error("Engine reload failed (%s %s); rolling back swapped GTFS feeds!", status, body)
                _rollback()
                return 1
            record_reload_date_berlin(meta, today_berlin)
            reloaded = True
            reload_reason = "feed_updated"
            log.info("[reloaded] %s HTTP %s: %s", args.reload_url, status, body)

        _save_meta(meta_path, meta)
        if delfi_pending_meta is not None:
            _save_meta(delfi_pending_meta[0], delfi_pending_meta[1])
        archive_r2 = args.archive_r2 or os.environ.get("RTR_STATIC_ARCHIVE_R2", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if archive_r2 and not args.dry_run:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
            try:
                from sync_bronze_r2 import sync_static_dir_to_r2

                _load_dotenv_if_present(REPO_ROOT / ".env")
            except Exception as exc:
                log.warning("[static-r2] failed to load sync_bronze_r2 helper: %s", exc)
                sync_static_dir_to_r2 = None
            r2_remote = os.environ.get("RTR_R2_REMOTE", "").strip()
            r2_bucket = (os.environ.get("RTR_R2_BUCKET") or os.environ.get("R2_BUCKET") or "").strip()
            if sync_static_dir_to_r2 is not None and r2_remote and r2_bucket:
                dirs_to_archive: list[Path] = [raw_dir]
                if (
                    delfi_url is not None
                    and args.delfi_dir.is_dir()
                    and args.delfi_dir.resolve() != raw_dir.resolve()
                ):
                    dirs_to_archive.append(args.delfi_dir)
                for static_dir in dirs_to_archive:
                    try:
                        archived = sync_static_dir_to_r2(
                            static_dir, remote=r2_remote, bucket=r2_bucket
                        )
                        log.info(
                            "[static-r2] archived snapshots from %s: %s",
                            static_dir,
                            json.dumps(archived),
                        )
                    except Exception as exc:
                        # Never roll back a healthy GTFS swap on a transient R2 error.
                        log.warning(
                            "[static-r2] archive upload failed for %s (non-fatal): %s",
                            static_dir,
                            exc,
                        )
            elif sync_static_dir_to_r2 is not None:
                log.info("[static-r2] RTR_R2_REMOTE or RTR_R2_BUCKET unset; skipping static archive")
        _emit_summary(reloaded=reloaded, reload_reason=reload_reason)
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
            if delfi_url is not None and args.delfi_dir.is_dir():
                for p in args.delfi_dir.glob(pattern):
                    p.unlink(missing_ok=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
