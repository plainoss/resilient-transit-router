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
