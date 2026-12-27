"""Unit tests for scripts/update_gtfs.py cookie handling and HTTPS downgrade guards."""

from __future__ import annotations

from datetime import datetime, timezone
from email.message import Message
import http.client
import io
import os
import shutil
import sys
from pathlib import Path
import unittest
from unittest import mock
import urllib.error
import urllib.request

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


if __name__ == "__main__":
    unittest.main()
