#!/usr/bin/env python3
"""Prepare a standalone .rtrm release bundle directory.

Ready for upload to GitHub Releases or Hugging Face Hub. Keeps repository
source code under MIT and packages `.rtrm` weights + derived tables under
`CC BY-SA 4.0 / ODbL v1.0` with generated:
  - LICENSE
  - ATTRIBUTION.md
  - MODEL_CARD.md
  - BUNDLE_MANIFEST.json (SHA-256 checksums, sizes, license split)

Safety guards:
  - Refuses to bundle paths containing `commercial_gated`, `.env`, private
    bucket references, or raw/silver archives.
  - Never writes host-absolute `/Users/...` paths into generated manifests or
    cards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

FORBIDDEN_PATH_TOKENS = (
    "commercial_gated",
    ".env",
    "r2_private",
    "silver",
    "bronze",
    "raw_archive",
)

TEXT_SANITIZE_SUFFIXES = frozenset({".json", ".csv", ".txt", ".md"})
TEXT_SANITIZE_MAX_BYTES = 16 * 1024 * 1024  # 16 MiB cap for content scanning

FORBIDDEN_CONTENT_PATTERNS = (
    re.compile(r"/Users/[^\s\"']+"),
    re.compile(r"AWS_SECRET_ACCESS_KEY"),
    re.compile(r"CLOUDFLARE_API_TOKEN"),
)

BUNDLE_LICENSE_TEXT = """# Resilient Transit Router Model Bundle License

This release bundle contains trained model weights (`.rtrm`), manifests, and
derived static lookup tables produced by `resilient-transit-router`.

- **Repository source code:** MIT License (see upstream repository `LICENSE`).
- **`.rtrm` model weights & derived tables in this bundle:** dual-governed
  under **CC BY-SA 4.0** (https://creativecommons.org/licenses/by-sa/4.0/) and
  **ODbL v1.0** (https://opendatacommons.org/licenses/odbl/1-0/) where derived
  from OpenStreetMap data.

## Upstream Data Attribution

- **DELFI e.V.** — Deutschland-wide GTFS / GTFS-RT transit feeds
- **Deutsche Bahn AG** — timetable and disruption metadata
- **Bahn-Vorhersage** — historical rail delay statistics
- **Trainline** — rail station & route reference datasets
- **DWD (Deutscher Wetterdienst)** — meteorological observations & warnings
- **© OpenStreetMap contributors** — rail corridor topology (ODbL v1.0)

## Non-Redistribution Notice

- Raw and silver archival snapshots stored in private object storage remain
  private and are NOT included in this bundle.
- OpenBoards `commercial_gated/` payloads are NEVER redistributed and are
  strictly excluded by packaging guards.
"""

ATTRIBUTION_MD = """# Upstream Attribution

| Source | Role | License / Terms |
|---|---|---|
| DELFI e.V. | National GTFS / GTFS-RT transit feeds | CC BY 4.0 |
| Deutsche Bahn AG | Timetable & operational reference metadata | CC BY 4.0 |
| Bahn-Vorhersage | Historical German rail delay records | CC BY-SA 4.0 / upstream terms |
| Trainline | Station & route reference mappings | Upstream open data terms |
| DWD (Deutscher Wetterdienst) | Weather observations & alerts | Open Data / CC BY 4.0 |
| © OpenStreetMap contributors | Corridor topology & geometry features | ODbL v1.0 |

> **Exclusions:** Raw/silver R2 archives remain private. OpenBoards
> `commercial_gated/` payloads are never included or redistributed in public
> release bundles.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_candidate_path(rel_posix: str) -> None:
    lower = rel_posix.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in lower:
            raise ValueError(
                f"refusing to bundle forbidden path matching '{tok}': {rel_posix}"
            )


def sanitize_check_text(name: str, text: str) -> None:
    for pat in FORBIDDEN_CONTENT_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(
                f"forbidden pattern '{pat.pattern}' found in generated {name}"
            )


def render_model_card(
    version: str,
    bundle_name: str,
    files: List[Dict[str, object]],
    created_utc: str,
) -> str:
    total_bytes = sum(int(f["bytes"]) for f in files)
    file_rows = "\n".join(
        f"| `{f['path']}` | {f['bytes']} | `{str(f['sha256'])[:12]}…` |"
        for f in files
    ) or "| *(none — dry-run / empty staging)* | 0 | — |"
    return f"""---
license: cc-by-sa-4.0
tags:
  - transit
  - rail-delay
  - resilient-routing
  - rtrm
  - onnx
---

# {bundle_name} ({version})

Standalone `.rtrm` release bundle for **Resilient Transit Router**.

- **Bundle Version:** `{version}`
- **Created (UTC):** `{created_utc}`
- **Code License (repo):** `MIT`
- **Weights & Derived Tables License (bundle):** `CC BY-SA 4.0 / ODbL v1.0`
- **Total Packaged Size:** `{total_bytes}` bytes (`{len(files)}` files)

## Contents

| Relative Path | Size (bytes) | SHA-256 (prefix) |
|---|---:|---|
{file_rows}

## Upstream Attribution

DELFI e.V., Deutsche Bahn AG, Bahn-Vorhersage, Trainline, DWD, and
© OpenStreetMap contributors. See `ATTRIBUTION.md` and `LICENSE` for details.

## Governance & Exclusions

- Raw and silver R2 archives remain private and are excluded.
- OpenBoards `commercial_gated/` payloads are NEVER redistributed.
- Do not commit host-local paths, secrets, or private bucket names.
"""


def collect_bundle_files(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    resolved_root = input_dir.resolve()
    selected: List[Path] = []
    allowed_suffixes = {".rtrm", ".json", ".onnx", ".parquet", ".csv", ".txt"}
    for p in sorted(input_dir.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"refusing to bundle symlink: {p.relative_to(input_dir).as_posix()}")
        if not p.is_file():
            continue
        rel = p.relative_to(input_dir).as_posix()
        validate_candidate_path(rel)
        resolved = p.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ValueError(f"refusing to bundle file escaping input_dir: {rel}")
        validate_candidate_path(resolved.relative_to(resolved_root).as_posix())
        if p.suffix.lower() in allowed_suffixes:
            if (
                p.suffix.lower() in TEXT_SANITIZE_SUFFIXES
                and p.stat().st_size <= TEXT_SANITIZE_MAX_BYTES
            ):
                sanitize_check_text(rel, p.read_text(encoding="utf-8", errors="replace"))
            selected.append(p)
    return selected


def build_bundle(
    input_dir: Optional[Path],
    output_dir: Path,
    version: str,
    bundle_name: str,
    dry_run: bool,
) -> Dict[str, object]:
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    staged_entries: List[Dict[str, object]] = []
    source_files: List[Path] = []

    if input_dir is not None:
        source_files = collect_bundle_files(input_dir)
        for src in source_files:
            rel = src.relative_to(input_dir).as_posix()
            staged_entries.append(
                {
                    "path": f"artifacts/{rel}",
                    "bytes": src.stat().st_size,
                    "sha256": sha256_file(src),
                }
            )

    model_card = render_model_card(version, bundle_name, staged_entries, created_utc)
    manifest: Dict[str, object] = {
        "schema_version": "1.0",
        "bundle_name": bundle_name,
        "version": version,
        "created_utc": created_utc,
        "code_license": "MIT",
        "weights_and_tables_license": "CC BY-SA 4.0 / ODbL v1.0",
        "upstream_attribution": [
            "DELFI e.V.",
            "Deutsche Bahn AG",
            "Bahn-Vorhersage",
            "Trainline",
            "DWD",
            "© OpenStreetMap contributors",
        ],
        "exclusions": [
            "raw_and_silver_r2_archives_private",
            "openboards_commercial_gated_never_redistributed",
        ],
        "files": staged_entries,
    }
    manifest_json = json.dumps(manifest, indent=2) + "\n"

    sanitize_check_text("LICENSE", BUNDLE_LICENSE_TEXT)
    sanitize_check_text("ATTRIBUTION.md", ATTRIBUTION_MD)
    sanitize_check_text("MODEL_CARD.md", model_card)
    sanitize_check_text("BUNDLE_MANIFEST.json", manifest_json)

    if not dry_run:
        artifacts_dir = output_dir / "artifacts"
        output_dir.mkdir(parents=True, exist_ok=True)
        if input_dir is not None:
            for src in source_files:
                rel = src.relative_to(input_dir)
                dst = artifacts_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        (output_dir / "LICENSE").write_text(BUNDLE_LICENSE_TEXT, encoding="utf-8")
        (output_dir / "ATTRIBUTION.md").write_text(ATTRIBUTION_MD, encoding="utf-8")
        (output_dir / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")
        (output_dir / "BUNDLE_MANIFEST.json").write_text(manifest_json, encoding="utf-8")

    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional directory containing .rtrm weights and derived tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the standalone release bundle.",
    )
    parser.add_argument(
        "--version",
        default="v0.1.0",
        help="Release version tag (e.g. v1.0.0).",
    )
    parser.add_argument(
        "--bundle-name",
        default="rtr-rtrm-bundle",
        help="Bundle identifier used in MODEL_CARD.md and BUNDLE_MANIFEST.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print manifest summary without writing files.",
    )
    args = parser.parse_args(argv)

    try:
        manifest = build_bundle(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            version=args.version,
            bundle_name=args.bundle_name,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    mode = "DRY-RUN" if args.dry_run else "WROTE"
    print(
        f"{mode} bundle '{manifest['bundle_name']}' ({manifest['version']}) "
        f"with {len(manifest['files'])} artifact(s) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
