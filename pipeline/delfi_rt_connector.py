"""DELFI-Realtime GTFS-RT (Mobilithek offer 858688352316981248) & Strecken-Info readiness connector.

Provides a credential-gated, TLS-client-cert / subscription-header capable GTFS-RT fetcher for the
official German national DELFI-Realtime feed on Mobilithek (`offer_id = 858688352316981248`), with
automatic fallback to `https://realtime.gtfs.de/realtime-free.pb` when Mobilithek MDM credentials
are not configured in the environment.

Environment variables (NEVER commit `.env` or secrets):
  - `MOBILITHEK_DELFI_RT_URL`: Direct Mobilithek subscription pull URL for offer 858688352316981248
  - `MOBILITHEK_CERT_PATH` / `MOBILITHEK_KEY_PATH`: Optional mTLS client cert/key PEM paths
  - `MOBILITHEK_API_KEY`: Optional bearer/subscription header key
"""

from __future__ import annotations

import argparse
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

    @property
    def is_delfi_configured(self) -> bool:
        return bool(self.primary_url)


def resolve_delfi_config() -> DelfiFeedConfig:
    """Resolve credential-gated DELFI-Realtime GTFS-RT configuration from environment variables."""
    primary_url = (os.environ.get("MOBILITHEK_DELFI_RT_URL") or "").strip() or None
    fallback_url = (os.environ.get("GTFS_RT_FALLBACK_URL") or DEFAULT_FALLBACK_GTFS_RT_URL).strip()
    cert_s = (os.environ.get("MOBILITHEK_CERT_PATH") or "").strip()
    key_s = (os.environ.get("MOBILITHEK_KEY_PATH") or "").strip()
    cert_p = Path(cert_s) if cert_s else None
    key_p = Path(key_s) if key_s else None
    has_key = bool((os.environ.get("MOBILITHEK_API_KEY") or "").strip())
    return DelfiFeedConfig(
        offer_id=MOBILITHEK_DELFI_OFFER_ID,
        primary_url=primary_url,
        fallback_url=fallback_url,
        cert_path=cert_p,
        key_path=key_p,
        has_api_key=has_key,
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


def fetch_gtfs_rt_bytes(
    *,
    cfg: DelfiFeedConfig | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    allow_fallback: bool = True,
) -> tuple[bytes, str]:
    """Fetch raw GTFS-RT protobuf bytes from DELFI-Realtime (offer 858688352316981248) or fallback.

    Returns `(raw_pb_bytes, source_tag)`.
    """
    c = cfg or resolve_delfi_config()
    api_key = (os.environ.get("MOBILITHEK_API_KEY") or "").strip()

    if c.primary_url:
        headers = {"User-Agent": "resilient-transit-router/v6-delfi-connector"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(c.primary_url, headers=headers, method="GET")
        ctx = _build_ssl_context(c)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec, context=ctx) as resp:
                if 200 <= resp.status < 300:
                    data = resp.read()
                    if len(data) >= 16:
                        return data, f"mobilithek:delfi:{c.offer_id}"
        except Exception:
            if not allow_fallback:
                raise

    if not allow_fallback:
        raise RuntimeError(
            f"DELFI-Realtime (offer {c.offer_id}) not configured (set MOBILITHEK_DELFI_RT_URL) and fallback disabled"
        )

    req_fb = urllib.request.Request(
        c.fallback_url,
        headers={"User-Agent": "resilient-transit-router/v6-delfi-connector"},
        method="GET",
    )
    with urllib.request.urlopen(req_fb, timeout=timeout_sec) as resp:
        data = resp.read()
    return data, "fallback:realtime.gtfs.de"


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
        "fallback_url": cfg.fallback_url,
        "strecken_info_poller_ready": strecken_ok,
        "strecken_info_error": strecken_err,
    }
    if probe_live:
        t0 = time.time()
        try:
            pb_bytes, src = fetch_gtfs_rt_bytes(cfg=cfg, timeout_sec=8.0, allow_fallback=True)
            res["live_probe"] = {
                "ok": True,
                "source": src,
                "bytes": len(pb_bytes),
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
