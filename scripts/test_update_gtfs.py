"""Unit tests for scripts/update_gtfs.py cookie handling and HTTPS downgrade guards."""

from __future__ import annotations

from datetime import datetime, timezone
from email.message import Message
import hashlib
import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import update_gtfs


def _make_response(
    url: str,
    status: int,
    headers: list[tuple[str, str]],
    body: bytes = b"",
) -> urllib.response.addinfourl:
    msg = Message()
    for k, v in headers:
        msg.add_header(k, v)
    resp = urllib.response.addinfourl(io.BytesIO(body), msg, url, code=status)
    resp.msg = http.client.responses.get(status, "")
    return resp


class _MockHttpsRedirectHandler(urllib.request.HTTPSHandler):
    """In-memory HTTPS handler that simulates redirects without any network I/O."""

    def __init__(self, routes: dict[str, tuple[int, list[tuple[str, str]], bytes]]) -> None:
        super().__init__()
        self.routes = routes
        self.seen_requests: list[tuple[str, str | None]] = []

    def https_open(self, req: urllib.request.Request):
        self.seen_requests.append((req.full_url, req.get_header("Cookie")))
        status, headers, body = self.routes[req.full_url]
        return _make_response(req.full_url, status, headers, body)


class _FailIfCalledHttpHandler(urllib.request.HTTPHandler):
    def __init__(self) -> None:
        super().__init__()
        self.called = False

    def http_open(self, req: urllib.request.Request):
        self.called = True
        raise AssertionError(f"Plain HTTP handler must never be called: {req.full_url}")


class _TrackingStream:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class UpdateGtfsSecurityTests(unittest.TestCase):
    def test_cookie_preserved_across_https_redirect(self) -> None:
        start_url = "https://opendata-oepnv.de/download/start?token=abc"
        final_url = "https://opendata-oepnv.de/download/delfi_static.zip"
        mock_https = _MockHttpsRedirectHandler(
            {
                start_url: (
                    302,
                    [
                        ("Location", final_url),
                        ("Set-Cookie", "SESSIONID=xyz789; Path=/; Secure; HttpOnly"),
                    ],
                    b"",
                ),
                final_url: (
                    200,
                    [("ETag", '"v1"')],
                    b"PK-mock-zip",
                ),
            }
        )
        opener, cookie_jar = update_gtfs._build_fetch_opener(extra_handlers=(mock_https,))
        with opener.open(urllib.request.Request(start_url), timeout=5) as resp:
            payload = resp.read()
            self.assertEqual(payload, b"PK-mock-zip")
            self.assertEqual(resp.headers.get("ETag"), '"v1"')

        self.assertEqual(len(mock_https.seen_requests), 2)
        self.assertEqual(mock_https.seen_requests[0], (start_url, None))
        self.assertEqual(mock_https.seen_requests[1][0], final_url)
        self.assertIn("SESSIONID=xyz789", mock_https.seen_requests[1][1] or "")
        self.assertTrue(any(c.name == "SESSIONID" and c.value == "xyz789" for c in cookie_jar))

    def test_https_to_http_redirect_rejected_without_leaking_tokens(self) -> None:
        start_secret = "SUPER_SECRET_START_TOKEN"
        target_secret = "SUPER_SECRET_TARGET_SIG"
        cred_secret = "SUPER_SECRET_PASS"
        start_url = f"https://user:{cred_secret}@opendata-oepnv.de/download?token={start_secret}#frag1"
        downgrade_url = f"http://cdn.opendata-oepnv.de/file.zip?sig={target_secret}#frag2"

        mock_https = _MockHttpsRedirectHandler(
            {
                start_url: (
                    302,
                    [("Location", downgrade_url)],
                    b"",
                ),
            }
        )
        fail_http = _FailIfCalledHttpHandler()
        opener, _ = update_gtfs._build_fetch_opener(extra_handlers=(mock_https, fail_http))

        with self.assertRaises(urllib.error.URLError) as ctx:
            opener.open(urllib.request.Request(start_url), timeout=5)

        err_msg = str(ctx.exception)
        self.assertFalse(fail_http.called, "HTTP request must not be issued on downgrade")
        self.assertIn("https -> http", err_msg)
        self.assertIn("https://opendata-oepnv.de/download", err_msg)
        self.assertIn("http://cdn.opendata-oepnv.de/file.zip", err_msg)
        for secret in (start_secret, target_secret, cred_secret, "user:", "frag1", "frag2"):
            self.assertNotIn(secret, err_msg)

    def test_http_error_302_and_aliases_reject_file_and_data_redirects_and_close_fp(self) -> None:
        handler = update_gtfs._NoHttpsDowngradeRedirectHandler()
        for code in (301, 302, 303, 307, 308):
            meth = getattr(handler, f"http_error_{code}")
            self.assertIs(meth.__func__, update_gtfs._NoHttpsDowngradeRedirectHandler.http_error_302)

        for scheme_target, leak_token, expected in (
            ("file:///etc/passwd?secret=xyz", "etc/passwd", "file:<redacted>"),
            ("data:text/plain;base64,VE9QX1NFQ1JFVA==", "VE9QX1NFQ1JFVA", "data:<redacted>"),
            ("javascript:alert('TOP_SECRET')", "TOP_SECRET", "javascript:<redacted>"),
        ):
            fp = _TrackingStream()
            headers = Message()
            headers.add_header("Location", scheme_target)
            req = urllib.request.Request("https://example.com/start.zip?tok=start_secret")
            with self.assertRaises(urllib.error.URLError) as ctx:
                handler.http_error_302(req, fp, 302, "Found", headers)
            err_msg = str(ctx.exception)
            self.assertTrue(fp.closed, f"fp must be closed for {scheme_target}")
            self.assertIn(expected, err_msg)
            self.assertNotIn(leak_token, err_msg)
            self.assertNotIn("start_secret", err_msg)

    def test_redirect_request_closes_fp_and_rejects_non_https_scheme(self) -> None:
        handler = update_gtfs._NoHttpsDowngradeRedirectHandler()
        fp = _TrackingStream()
        req = urllib.request.Request("https://example.com/feed.zip?key=secret")
        with self.assertRaises(urllib.error.URLError) as ctx:
            handler.redirect_request(
                req, fp, 302, "Found", Message(), "ftp://example.com/feed.zip?key=other"
            )
        err_msg = str(ctx.exception)
        self.assertTrue(fp.closed)
        self.assertIn("https -> ftp", err_msg)
        self.assertNotIn("secret", err_msg)
        self.assertNotIn("other", err_msg)

    def test_relative_redirect_with_query_token_stays_https(self) -> None:
        handler = update_gtfs._NoHttpsDowngradeRedirectHandler()
        req = urllib.request.Request("https://example.com/a/start.zip")
        new_req = handler.redirect_request(
            req, None, 302, "Found", Message(), "/next?tok=secret"
        )
        self.assertIsNotNone(new_req)
        self.assertEqual(new_req.full_url, "https://example.com/next?tok=secret")

    def test_redact_url_handles_ipv6_opaque_and_malformed_urls(self) -> None:
        self.assertEqual(
            update_gtfs._redact_url("https://alice:pw@[::1]:8443/gtfs.zip?api_key=123#top"),
            "https://[::1]:8443/gtfs.zip",
        )
        self.assertEqual(
            update_gtfs._redact_url("data:text/plain;base64,SECRET"),
            "data:<redacted>",
        )
        self.assertEqual(
            update_gtfs._redact_url("mailto:alice@example.com?subject=secret"),
            "mailto:<redacted>",
        )
        self.assertEqual(
            update_gtfs._redact_url("file:///etc/shadow"),
            "file:<redacted>",
        )
        for bad in (
            "https://example.com:abc/gtfs.zip",
            "https://example.com:99999/gtfs.zip",
            "https://[::1/foo",
        ):
            self.assertEqual(update_gtfs._redact_url(bad), "<invalid-url>", f"bad={bad!r}")

    def test_mobilithek_url_and_client_identity_fallback(self) -> None:
        self.assertTrue(update_gtfs._is_mobilithek_url("https://mobilithek.info/api/v1/feed.zip"))
        self.assertTrue(update_gtfs._is_mobilithek_url("https://data.mobilithek.info/delfi.zip"))
        self.assertFalse(update_gtfs._is_mobilithek_url("https://download.gtfs.de/latest.zip"))
        self.assertFalse(update_gtfs._is_mobilithek_url("https://evil-mobilithek.info/feed.zip"))

        with mock.patch.dict(
            os.environ,
            {"MOBILITHEK_CERT_PATH": "/tmp/m.crt", "MOBILITHEK_KEY_PATH": "/tmp/m.key"},
            clear=False,
        ):
            c, k = update_gtfs._resolve_client_identity(
                "https://mobilithek.info/api/delfi.zip", None, None
            )
            self.assertEqual(c, Path("/tmp/m.crt"))
            self.assertEqual(k, Path("/tmp/m.key"))
            c2, k2 = update_gtfs._resolve_client_identity(
                "https://download.gtfs.de/latest.zip", None, None
            )
            self.assertIsNone(c2)
            self.assertIsNone(k2)
            c3, k3 = update_gtfs._resolve_client_identity(
                "https://mobilithek.info/api/delfi.zip", Path("/tmp/e.crt"), Path("/tmp/e.key")
            )
            self.assertEqual(c3, Path("/tmp/e.crt"))
            self.assertEqual(k3, Path("/tmp/e.key"))

    def test_within_quota_interval(self) -> None:
        now = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
        skip, elapsed = update_gtfs._within_quota_interval(
            {"fetched_at_utc": "2026-12-26T12:00:00+00:00"}, 48.0, now_utc=now
        )
        self.assertTrue(skip)
        self.assertAlmostEqual(elapsed, 24.0, places=2)

        skip2, elapsed2 = update_gtfs._within_quota_interval(
            {"fetched_at_utc": "2026-12-25T11:00:00+00:00"}, 48.0, now_utc=now
        )
        self.assertFalse(skip2)
        self.assertAlmostEqual(elapsed2, 49.0, places=2)

        skip3, _ = update_gtfs._within_quota_interval(
            {"fetched_at_utc": "2026-12-27T11:59:00Z"}, 0.0, now_utc=now
        )
        self.assertFalse(skip3)

        skip4, _ = update_gtfs._within_quota_interval(
            {"fetched_at_utc": "not-a-timestamp"}, 48.0, now_utc=now
        )
        self.assertFalse(skip4)

    def test_check_disk_space(self) -> None:
        fake_usage = shutil._ntuple_diskusage(total=10**10, used=9 * 10**9, free=500 * 1024 * 1024)
        with mock.patch("shutil.disk_usage", return_value=fake_usage):
            update_gtfs._check_disk_space(Path("."), 400)
            with self.assertRaises(RuntimeError):
                update_gtfs._check_disk_space(Path("."), 1500)


class UpdateGtfsHybridEndToEndTests(unittest.TestCase):
    @staticmethod
    def _make_gtfs_zip(min_d: str, max_d: str, trips: int, tag: str) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("stops.txt", "stop_id,stop_name,stop_lat,stop_lon\ns1,A,50,8\ns2,B,51,9\n")
            zf.writestr("routes.txt", f"route_id,route_short_name,route_type\nr1,ICE {tag},2\n")
            zf.writestr(
                "calendar.txt",
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                f"d1,1,1,1,1,1,1,1,{min_d},{max_d}\n",
            )
            trows = ["route_id,service_id,trip_id"] + [f"r1,d1,{tag}_{i}" for i in range(trips)]
            zf.writestr("trips.txt", "\n".join(trows) + "\n")
            zf.writestr(
                "stop_times.txt",
                f"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                f"{tag}_0,10:00:00,10:00:00,s1,1\n{tag}_0,11:00:00,11:00:00,s2,2\n",
            )
        return buf.getvalue()

    def _run_with_server(
        self,
        responses: dict[str, tuple[int, bytes, str]],
        reload_status: int,
        argv_extra: list[str],
        raw_dir: Path,
        delfi_dir: Path,
        *,
        captured_auth: list[str | None] | None = None,
    ) -> tuple[int, list[str]]:
        reloads: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                entry = responses.get(self.path)
                if entry is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                code, body, etag = entry
                self.send_response(code)
                if etag:
                    self.send_header("ETag", etag)
                self.end_headers()
                if code == 200:
                    self.wfile.write(body)

            def do_POST(self) -> None:
                reloads.append(self.path)
                if captured_auth is not None:
                    captured_auth.append(self.headers.get("Authorization"))
                self.send_response(reload_status)
                self.end_headers()
                self.wfile.write(b'{"ok":true}' if 200 <= reload_status < 300 else b'{"err":"boom"}')

            def log_message(self, format: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            fake_feeds = {
                "fv_free.zip": (f"http://127.0.0.1:{port}/fv.zip", 100),
                "rv_free.zip": (f"http://127.0.0.1:{port}/rv.zip", 1000),
            }
            argv = [
                "update_gtfs.py",
                "--raw-dir",
                str(raw_dir),
                "--delfi-url",
                f"http://127.0.0.1:{port}/delfi.zip",
                "--delfi-dir",
                str(delfi_dir),
                "--reload-url",
                f"http://127.0.0.1:{port}/admin/reload",
                "--min-free-mb",
                "0",
                *argv_extra,
            ]
            with (
                mock.patch.object(update_gtfs, "DEFAULT_FEEDS", fake_feeds),
                mock.patch.object(sys, "argv", argv),
            ):
                rc = update_gtfs.main()
            return rc, reloads
        finally:
            srv.shutdown()
            srv.server_close()

    def test_hybrid_no_updates_skips_reload_and_returns_zero(self) -> None:
        today = update_gtfs.berlin_today().isoformat()
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            (raw / "fv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 120, "fv"))
            (raw / "rv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 1020, "rv"))
            (delfi / "delfi_static.zip").write_bytes(self._make_gtfs_zip("20261205", "20270331", 1020, "d1"))
            (raw / ".gtfs_update_meta.json").write_text(
                json.dumps({"_reload_state": {"last_reload_date_berlin": today}}), encoding="utf-8"
            )
            rc, reloads = self._run_with_server(
                {"/fv.zip": (304, b"", ""), "/rv.zip": (304, b"", ""), "/delfi.zip": (304, b"", "")},
                200,
                [],
                raw,
                delfi,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(reloads, [])

    def test_hybrid_delfi_only_update_swaps_reloads_and_persists_meta(self) -> None:
        today = update_gtfs.berlin_today().isoformat()
        z_delfi = self._make_gtfs_zip("20261205", "20270331", 1020, "d2")
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            (raw / "fv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 120, "fv"))
            (raw / "rv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 1020, "rv"))
            (raw / ".gtfs_update_meta.json").write_text(
                json.dumps({"_reload_state": {"last_reload_date_berlin": today}}), encoding="utf-8"
            )
            rc, reloads = self._run_with_server(
                {
                    "/fv.zip": (304, b"", ""),
                    "/rv.zip": (304, b"", ""),
                    "/delfi.zip": (200, z_delfi, '"etag-d2"'),
                },
                200,
                [],
                raw,
                delfi,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(reloads, ["/admin/reload"])
            self.assertEqual((delfi / "delfi_static.zip").read_bytes(), z_delfi)
            meta = json.loads((delfi / ".gtfs_update_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["delfi_static.zip"]["sha256"], hashlib.sha256(z_delfi).hexdigest())
            self.assertEqual(meta["delfi_static.zip"]["max_date"], "2027-03-31")

    def test_hybrid_reload_failure_rolls_back_both_and_skips_meta(self) -> None:
        z_fv_old = self._make_gtfs_zip("20261220", "20270118", 120, "fvold")
        z_fv_new = self._make_gtfs_zip("20261220", "20270125", 120, "fvnew")
        z_delfi_old = self._make_gtfs_zip("20261205", "20270331", 1020, "dold")
        z_delfi_new = self._make_gtfs_zip("20261205", "20270415", 1020, "dnew")
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            (raw / "fv_free.zip").write_bytes(z_fv_old)
            (raw / "rv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 1020, "rv"))
            (delfi / "delfi_static.zip").write_bytes(z_delfi_old)
            rc, reloads = self._run_with_server(
                {
                    "/fv.zip": (200, z_fv_new, '"fv-new"'),
                    "/rv.zip": (304, b"", ""),
                    "/delfi.zip": (200, z_delfi_new, '"d-new"'),
                },
                500,
                [],
                raw,
                delfi,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(reloads, ["/admin/reload"])
            self.assertEqual((raw / "fv_free.zip").read_bytes(), z_fv_old)
            self.assertEqual((delfi / "delfi_static.zip").read_bytes(), z_delfi_old)
            self.assertFalse((delfi / ".gtfs_update_meta.json").exists())

    def test_hybrid_invalid_single_name_rejected_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            rc, reloads = self._run_with_server(
                {"/fv.zip": (500, b"", ""), "/rv.zip": (500, b"", ""), "/delfi.zip": (500, b"", "")},
                200,
                ["--single-name", "../evil.zip"],
                raw,
                delfi,
            )
            self.assertEqual(rc, 1)
            self.assertEqual(reloads, [])

    def test_rtr_admin_token_fallback_and_precedence(self) -> None:
        today = update_gtfs.berlin_today().isoformat()
        z_delfi = self._make_gtfs_zip("20261205", "20270331", 1020, "d_tok")
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            (raw / "fv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 120, "fv"))
            (raw / "rv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 1020, "rv"))
            (raw / ".gtfs_update_meta.json").write_text(
                json.dumps({"_reload_state": {"last_reload_date_berlin": today}}), encoding="utf-8"
            )
            # Fallback to RTR_ADMIN_TOKEN when ADMIN_TOKEN is unset.
            auths: list[str | None] = []
            env_fallback = {k: v for k, v in os.environ.items() if k != "ADMIN_TOKEN"}
            env_fallback["RTR_ADMIN_TOKEN"] = "rtr-secret-fallback"
            with (
                mock.patch.dict(os.environ, env_fallback, clear=True),
                mock.patch.object(update_gtfs, "_load_dotenv_if_present"),
            ):
                rc, reloads = self._run_with_server(
                    {
                        "/fv.zip": (304, b"", ""),
                        "/rv.zip": (304, b"", ""),
                        "/delfi.zip": (200, z_delfi, '"etag-tok1"'),
                    },
                    200,
                    [],
                    raw,
                    delfi,
                    captured_auth=auths,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(reloads, ["/admin/reload"])
            self.assertEqual(auths, ["Bearer rtr-secret-fallback"])

            # ADMIN_TOKEN takes precedence over RTR_ADMIN_TOKEN.
            auths2: list[str | None] = []
            z_delfi2 = self._make_gtfs_zip("20261205", "20270401", 1020, "d_tok2")
            with (
                mock.patch.dict(
                    os.environ,
                    {"ADMIN_TOKEN": "primary-token", "RTR_ADMIN_TOKEN": "secondary-token"},
                    clear=False,
                ),
                mock.patch.object(update_gtfs, "_load_dotenv_if_present"),
            ):
                rc2, reloads2 = self._run_with_server(
                    {
                        "/fv.zip": (304, b"", ""),
                        "/rv.zip": (304, b"", ""),
                        "/delfi.zip": (200, z_delfi2, '"etag-tok2"'),
                    },
                    200,
                    [],
                    raw,
                    delfi,
                    captured_auth=auths2,
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(reloads2, ["/admin/reload"])
            self.assertEqual(auths2, ["Bearer primary-token"])

    def test_archive_r2_archives_raw_and_delfi_dirs_and_is_non_fatal(self) -> None:
        today = update_gtfs.berlin_today().isoformat()
        z_delfi = self._make_gtfs_zip("20261205", "20270331", 1020, "d_arch")
        with tempfile.TemporaryDirectory() as td:
            raw, delfi = Path(td) / "raw", Path(td) / "delfi"
            raw.mkdir()
            delfi.mkdir()
            (raw / "fv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 120, "fv"))
            (raw / "rv_free.zip").write_bytes(self._make_gtfs_zip("20261220", "20270118", 1020, "rv"))
            (raw / ".gtfs_update_meta.json").write_text(
                json.dumps({"_reload_state": {"last_reload_date_berlin": today}}), encoding="utf-8"
            )
            archived_dirs: list[Path] = []

            def fake_sync(static_dir: Path, *, remote: str, bucket: str):
                archived_dirs.append(static_dir)
                if static_dir == raw:
                    raise RuntimeError("transient R2 failure on raw")
                return [{"file": "delfi_static.zip", "status": "uploaded"}]

            fake_sync_mod = mock.MagicMock()
            fake_sync_mod.sync_static_dir_to_r2 = fake_sync
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "RTR_STATIC_ARCHIVE_R2": "true",
                        "RTR_R2_REMOTE": "r2",
                        "RTR_R2_BUCKET": "bkt",
                    },
                    clear=False,
                ),
                mock.patch.dict(sys.modules, {"sync_bronze_r2": fake_sync_mod}),
                mock.patch.object(update_gtfs, "_load_dotenv_if_present"),
            ):
                rc, reloads = self._run_with_server(
                    {
                        "/fv.zip": (304, b"", ""),
                        "/rv.zip": (304, b"", ""),
                        "/delfi.zip": (200, z_delfi, '"etag-arch"'),
                    },
                    200,
                    [],
                    raw,
                    delfi,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(reloads, ["/admin/reload"])
            self.assertEqual(archived_dirs, [raw, delfi])
            self.assertEqual((delfi / "delfi_static.zip").read_bytes(), z_delfi)


if __name__ == "__main__":
    unittest.main()
