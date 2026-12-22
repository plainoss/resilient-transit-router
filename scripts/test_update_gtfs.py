"""Unit tests for scripts/update_gtfs.py cookie handling and HTTPS downgrade guards."""

from __future__ import annotations

from email.message import Message
import http.client
import io
import sys
from pathlib import Path
import unittest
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

    def test_https_to_non_http_scheme_downgrade_rejected(self) -> None:
        handler = update_gtfs._NoHttpsDowngradeRedirectHandler()
        req = urllib.request.Request("https://example.com/feed.zip?key=secret")
        with self.assertRaises(urllib.error.URLError) as ctx:
            handler.redirect_request(
                req, None, 302, "Found", Message(), "ftp://example.com/feed.zip?key=other"
            )
        err_msg = str(ctx.exception)
        self.assertIn("https -> ftp", err_msg)
        self.assertNotIn("secret", err_msg)
        self.assertNotIn("other", err_msg)

    def test_relative_redirect_stays_https(self) -> None:
        handler = update_gtfs._NoHttpsDowngradeRedirectHandler()
        req = urllib.request.Request("https://example.com/a/start.zip")
        new_req = handler.redirect_request(
            req, None, 302, "Found", Message(), "/b/final.zip"
        )
        self.assertIsNotNone(new_req)
        self.assertEqual(new_req.full_url, "https://example.com/b/final.zip")

    def test_redact_url_handles_ipv6_and_port(self) -> None:
        self.assertEqual(
            update_gtfs._redact_url("https://alice:pw@[::1]:8443/gtfs.zip?api_key=123#top"),
            "https://[::1]:8443/gtfs.zip",
        )


if __name__ == "__main__":
    unittest.main()
