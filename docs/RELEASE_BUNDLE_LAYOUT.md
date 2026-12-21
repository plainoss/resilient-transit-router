# Release Bundle Layout (`.rtrm`)

This document defines the standalone release bundle format produced by
[`pipeline/release/package_rtrm.py`](../pipeline/release/package_rtrm.py) for
publishing **Resilient Transit Router** model weights and derived tables to
GitHub Releases or Hugging Face Hub.

## Dual-Licensing Split

| Component | License |
|---|---|
| Repository source code (Rust, C++, Python, docs) | **MIT** |
| `.rtrm` model weights & derived lookup tables | **CC BY-SA 4.0 / ODbL v1.0** |

The separation keeps the routing and inference codebase permissively licensed
while honoring share-alike and database-license obligations for trained weights
and derived tables built on open transit and OpenStreetMap data.

## Directory Layout

```text
rtr-rtrm-bundle-<version>/
├── LICENSE                 # Dual-license statement + non-redistribution notice
├── ATTRIBUTION.md          # Full upstream source attribution table
├── MODEL_CARD.md           # Hugging Face Hub compatible model card (YAML + summary)
├── BUNDLE_MANIFEST.json    # Schema v1.0 manifest with SHA-256 checksums & sizes
└── artifacts/
    ├── *.rtrm              # Packaged model weights
    ├── *.onnx              # Optional validated ONNX sub-models (CI gate passed)
    └── *.json / *.parquet  # Derived static tables & calibration metadata
```

## Upstream Attribution

Every release bundle MUST credit:

- **DELFI e.V.** — Deutschland-wide GTFS / GTFS-RT transit feeds
- **Deutsche Bahn AG** — timetable and operational reference metadata
- **Bahn-Vorhersage** — historical rail delay statistics
- **Trainline** — station and route reference datasets
- **DWD (Deutscher Wetterdienst)** — meteorological observations and alerts
- **© OpenStreetMap contributors** — rail corridor topology (ODbL v1.0)

## Explicit Exclusions (Never Redistribute)

1. **Raw and silver object-storage archives** stay private in internal cloud
   storage and are never uploaded to GitHub Releases or Hugging Face Hub.
2. **OpenBoards `commercial_gated/` payloads** are NEVER redistributed. The
   packager enforces a hard allow/deny check and aborts on forbidden paths.
3. **Secrets, `.env*` files, private bucket names, and host-local absolute paths**
   are blocked before writing any bundle metadata.

## Usage

```bash
# Dry-run validation without writing files
python3 pipeline/release/package_rtrm.py \
  --input-dir path/to/staged_rtrm \
  --output-dir dist/rtr-rtrm-bundle-v0.1.0 \
  --version v0.1.0 \
  --dry-run

# Produce standalone bundle directory
python3 pipeline/release/package_rtrm.py \
  --input-dir path/to/staged_rtrm \
  --output-dir dist/rtr-rtrm-bundle-v0.1.0 \
  --version v0.1.0
```
