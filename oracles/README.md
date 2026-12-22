# Offline Differential CI Oracles

These containers exist **solely for offline differential verification and nightly fuzzing**.
They are **never** linked into or shipped with the production `bins/rtr` binary.

## Oracles

| Oracle | Path | Pinned Reference | Usage |
| :--- | :--- | :--- | :--- |
| `nigiri` | `oracles/nigiri/Dockerfile` | `motis-project/nigiri @ 6606beada78f4ab8d69c6987002aaa59da9566aa` | Routing/GTFS/GTFS-RT differential checks (nightly / release tags / labeled PRs). Always pass `fv_free + rv_free`, normalize `NO_DATA`/track-change callbacks, and assert **superset recall** (retaining slower-but-safer direct options such as `ICE 11` is intentional). |
| `pytorch-ort` | `oracles/pytorch-ort/Dockerfile` | Pin PyTorch + `onnxruntime` + `numpy` via hash-locked requirements | `.rtrm` v2 numerical parity (`max_abs < 1e-4`, `p99 <= 1e-5`, `t=1` vs `t=N <= 1e-6`). |

## GHCR Digest-Pinning Policy

1. Build each oracle image once and push to GHCR.
2. Record the immutable `@sha256:...` manifest digest in CI workflows — never use `:latest` or floating tags.
3. For `nigiri`, avoid downloading unpinned `motis-project/pkg/releases/latest` at build time: lock the `pkg` binary SHA-256 and archive/pin the resolved `deps/` commits so rebuilds are deterministic.
4. Keep `oracles/*` excluded from the Rust root workspace (`exclude` in `/Cargo.toml`).

## Recorded `nigiri` Itinerary Fixture Schema (v1)

`rtr-routing::oracle` consumes recorded `nigiri` fixtures as UTF-8 JSON matching
`schema_version: 1`:

```json
{
  "schema_version": 1,
  "oracle_commit": "<40-char nigiri git SHA>",
  "origin_cluster": "e1:2or8",
  "dest_cluster": "e1:11vv",
  "min_dep_utc": 1766397600,
  "max_dep_utc": 1766408400,
  "mode": "flex",
  "itineraries": [
    {
      "label": "human-readable description",
      "legs": [
        {
          "mode": "WALK | FOOTPATH | TRANSFER | TRANSIT",
          "line": "ICE 40",
          "from_stop": "2or8_pl4",
          "to_stop": "11vv_pl18",
          "sched_dep_utc": 1766401020,
          "sched_arr_utc": 1766412420,
          "rt_status": "NO_DATA | SCHEDULED | CANCELLED | ADDED | DUPLICATED | SKIPPED | TRACK_CHANGED",
          "track_changed": false
        }
      ]
    }
  ]
}
```

Normalization & recall rules:
- `WALK` / `FOOTPATH` / `TRANSFER` legs are stripped before comparison.
- `from_stop` / `to_stop` are mapped from parent or child stop IDs to canonical
  `ClusterId::canonical_key()` values; intra-cluster hops are stripped.
- `NO_DATA` and `track_changed: true` quirks are normalized to `RealtimeState`.
- `CANCELLED` / `SKIPPED` itineraries are excluded from the recall requirement.
- Grading asserts **superset recall**: every valid normalized `nigiri` itinerary
  must appear in `rtr-routing` output, while extra slower-but-safer direct
  services (such as `ICE 11`) are permitted and never penalized.
