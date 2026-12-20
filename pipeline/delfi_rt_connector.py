"""DELFI-Realtime GTFS-RT (Mobilithek offer 858688352316981248) & Strecken-Info readiness connector.

Provides a credential-gated, TLS-client-cert / subscription-header capable GTFS-RT fetcher for the
official German national DELFI-Realtime feed on Mobilithek (`offer_id = 858688352316981248`), with:
  - `Accept-Encoding: gzip` + transparent gzip decompression
  - Conditional GET (`If-None-Match` / `If-Modified-Since`) returning `None` on HTTP 304
  - Automatic fallback to `https://realtime.gtfs.de/realtime-free.pb` when Mobilithek credentials
    are unset or the primary endpoint fails.

Environment variables (NEVER commit `.env` or secrets):
  - `MOBILITHEK_DELFI_RT_URL`: Direct Mobilithek subscription pull URL for offer 858688352316981248
  - `MOBILITHEK_CERT_PATH` / `MOBILITHEK_KEY_PATH`: Optional mTLS client cert/key PEM paths
  - `MOBILITHEK_API_KEY`: Optional bearer/subscription header key
  - `MOBILITHEK_HEADER_NAME`: Optional custom header name (defaults to `Authorization: Bearer <key>`)
  - `GTFS_RT_FALLBACK_URL`: Optional override for fallback GTFS-RT URL
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MOBILITHEK_DELFI_OFFER_ID = "858688352316981248"
DEFAULT_FALLBACK_GTFS_RT_URL = "https://realtime.gtfs.de/realtime-free.pb"
DEFAULT_TIMEOUT_SEC = 10.0


@dataclass(frozen=True)
class DelfiFeedConfig:
    offer_id: str
    primary_url: str | None
    fallback_url: str
    cert_path: Path | None
    key_path: Path | None
    has_api_key: bool
    header_name: str | None = None

    @property
    def is_delfi_configured(self) -> bool:
        return bool(self.primary_url)


@dataclass
class ConditionalFetchResult:
    """Result of a conditional GTFS-RT HTTP GET."""

    data: bytes | None  # None indicates HTTP 304 Not Modified
    source: str
    status: int
    etag: str | None = None
    last_modified: str | None = None
    was_gzip: bool = False


def resolve_delfi_config() -> DelfiFeedConfig:
    """Resolve credential-gated DELFI-Realtime GTFS-RT configuration from environment variables."""
    primary_url = (os.environ.get("MOBILITHEK_DELFI_RT_URL") or "").strip() or None
    fallback_url = (os.environ.get("GTFS_RT_FALLBACK_URL") or DEFAULT_FALLBACK_GTFS_RT_URL).strip()
    cert_s = (os.environ.get("MOBILITHEK_CERT_PATH") or "").strip()
    key_s = (os.environ.get("MOBILITHEK_KEY_PATH") or "").strip()
    cert_p = Path(cert_s) if cert_s else None
    key_p = Path(key_s) if key_s else None
    has_key = bool((os.environ.get("MOBILITHEK_API_KEY") or "").strip())
    header_name = (os.environ.get("MOBILITHEK_HEADER_NAME") or "").strip() or None
    return DelfiFeedConfig(
        offer_id=MOBILITHEK_DELFI_OFFER_ID,
        primary_url=primary_url,
        fallback_url=fallback_url,
        cert_path=cert_p,
        key_path=key_p,
        has_api_key=has_key,
        header_name=header_name,
    )


def _build_ssl_context(cfg: DelfiFeedConfig) -> ssl.SSLContext | None:
    if cfg.cert_path is None:
        return None
    if not cfg.cert_path.exists():
        raise FileNotFoundError(f"Mobilithek mTLS cert not found: {cfg.cert_path}")
    ctx = ssl.create_default_context()
    ctx.load_cert_chain(
        certfile=str(cfg.cert_path),
        keyfile=str(cfg.key_path) if (cfg.key_path and cfg.key_path.exists()) else None,
    )
    return ctx


def _maybe_gunzip(raw: bytes, content_encoding: str | None) -> tuple[bytes, bool]:
    enc = (content_encoding or "").lower()
    if "gzip" in enc:
        return gzip.decompress(raw), True
    if raw[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(raw), True
        except OSError:
            pass
    return raw, False


def _do_conditional_get(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float,
    ctx: ssl.SSLContext | None = None,
    etag: str | None = None,
    last_modified: str | None = None,
    source_tag: str,
) -> ConditionalFetchResult:
    req_headers = dict(headers)
    req_headers.setdefault("Accept-Encoding", "gzip")
    if etag:
        req_headers["If-None-Match"] = etag
    if last_modified:
        req_headers["If-Modified-Since"] = last_modified
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec, context=ctx) as resp:
            status = int(resp.getcode() or 200)
            if status == 304:
                return ConditionalFetchResult(
                    data=None,
                    source=source_tag,
                    status=304,
                    etag=etag,
                    last_modified=last_modified,
                )
            if not (200 <= status < 300):
                raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
            raw = resp.read()
            decoded, was_gz = _maybe_gunzip(raw, resp.headers.get("Content-Encoding"))
            return ConditionalFetchResult(
                data=decoded,
                source=source_tag,
                status=status,
                etag=resp.headers.get("ETag"),
                last_modified=resp.headers.get("Last-Modified"),
                was_gzip=was_gz,
            )
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return ConditionalFetchResult(
                data=None,
                source=source_tag,
                status=304,
                etag=etag,
                last_modified=last_modified,
            )
        raise


def fetch_gtfs_rt_conditional(
    *,
    cfg: DelfiFeedConfig | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    allow_fallback: bool = True,
    etag: str | None = None,
    last_modified: str | None = None,
    validator_source: str | None = None,
) -> ConditionalFetchResult:
    """Fetch GTFS-RT bytes with gzip + conditional GET, falling back to `realtime.gtfs.de`."""
    c = cfg or resolve_delfi_config()
    api_key = (os.environ.get("MOBILITHEK_API_KEY") or "").strip()

    if c.primary_url:
        headers = {"User-Agent": "resilient-transit-router/v6-delfi-connector"}
        if api_key:
            if c.header_name:
                headers[c.header_name] = api_key
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        primary_tag = f"mobilithek:delfi:{c.offer_id}"
        use_etag = etag if validator_source in (None, primary_tag, c.primary_url) else None
        use_lm = last_modified if validator_source in (None, primary_tag, c.primary_url) else None
        try:
            ctx = _build_ssl_context(c)
            res = _do_conditional_get(
                c.primary_url,
                headers=headers,
                timeout_sec=timeout_sec,
                ctx=ctx,
                etag=use_etag,
                last_modified=use_lm,
                source_tag=primary_tag,
            )
            if res.status == 304 or (res.data is not None and len(res.data) >= 16):
                return res
            if not allow_fallback:
                raise RuntimeError(
                    f"DELFI-Realtime (offer {c.offer_id}) returned truncated body ({len(res.data or b'')} bytes)"
                )
        except Exception:
            if not allow_fallback:
                raise

    if not allow_fallback:
        raise RuntimeError(
            f"DELFI-Realtime (offer {c.offer_id}) not configured (set MOBILITHEK_DELFI_RT_URL) and fallback disabled"
        )

    fb_tag = "fallback:realtime.gtfs.de"
    # Never forward unattributed or primary-origin validators to fallback.
    use_fb_etag = etag if (validator_source in (fb_tag, c.fallback_url) or (not c.primary_url and validator_source is None)) else None
    use_fb_lm = last_modified if (validator_source in (fb_tag, c.fallback_url) or (not c.primary_url and validator_source is None)) else None
    return _do_conditional_get(
        c.fallback_url,
        headers={"User-Agent": "resilient-transit-router/v6-delfi-connector"},
        timeout_sec=timeout_sec,
        etag=use_fb_etag,
        last_modified=use_fb_lm,
        source_tag=fb_tag,
    )


def fetch_gtfs_rt_bytes(
    *,
    cfg: DelfiFeedConfig | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    allow_fallback: bool = True,
) -> tuple[bytes, str]:
    """Fetch raw GTFS-RT protobuf bytes from DELFI-Realtime (offer 858688352316981248) or fallback.

    Returns `(raw_pb_bytes, source_tag)`.
    """
    res = fetch_gtfs_rt_conditional(
        cfg=cfg,
        timeout_sec=timeout_sec,
        allow_fallback=allow_fallback,
    )
    return (res.data or b""), res.source


def check_integration_readiness(*, probe_live: bool = False) -> dict[str, Any]:
    """Verify DELFI-Realtime (offer 858688352316981248) + StreckenInfoPoller integration readiness."""
    cfg = resolve_delfi_config()
    strecken_ok = False
    strecken_err = None
    try:
        from pipeline.strecken_info_poller import StreckenInfoPoller

        sp = StreckenInfoPoller()
        strecken_ok = hasattr(sp, "poll_if_due") and hasattr(sp, "summarize_for_candidate_batch")
    except Exception as exc:
        strecken_err = str(exc)

    res: dict[str, Any] = {
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "delfi_offer_id": cfg.offer_id,
        "delfi_configured": cfg.is_delfi_configured,
        "delfi_mtls_cert_present": bool(cfg.cert_path and cfg.cert_path.exists()),
        "delfi_api_key_present": cfg.has_api_key,
        "delfi_custom_header_set": bool(cfg.header_name),
        "fallback_url": cfg.fallback_url,
        "strecken_info_poller_ready": strecken_ok,
        "strecken_info_error": strecken_err,
    }
    if probe_live:
        t0 = time.time()
        try:
            fr = fetch_gtfs_rt_conditional(cfg=cfg, timeout_sec=8.0, allow_fallback=True)
            res["live_probe"] = {
                "ok": True,
                "source": fr.source,
                "status": fr.status,
                "bytes": len(fr.data or b""),
                "was_gzip": fr.was_gzip,
                "has_etag": bool(fr.etag),
                "has_last_modified": bool(fr.last_modified),
                "elapsed_sec": round(time.time() - t0, 3),
            }
        except Exception as exc:
            res["live_probe"] = {"ok": False, "error": str(exc)}
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-readiness", action="store_true", help="Print DELFI-Realtime + Strecken-Info readiness JSON")
    parser.add_argument("--probe-live", action="store_true", help="Also probe live GTFS-RT endpoint")
    args = parser.parse_args()
    if args.check_readiness:
        print(json.dumps(check_integration_readiness(probe_live=args.probe_live), indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
