# RFC 05: Opt-In CPU-Only `TransferPolicy` Template Parameter on `raptor.h` *(Design RFC)*

## Context (`nigiri @ 6606beada78f`)

`nigiri::routing::raptor` (`include/nigiri/routing/raptor/raptor.h:35-39`)
currently hard-codes calls to `adjusted_transfer_time(transfer_time_settings_, ...)`
at active routing lines **176, 600, and 653**, plus trace-logging lines
**674, 692, and 710**. For research and risk-aware routing extensions (e.g.,
per-station transfer buffers or hub-level dynamic penalties), consumers need an
opt-in hook without inflating label size or affecting CUDA kernels.

## ABI & CUDA Safety Guarantees

- **16-bit `mc_fields` ABI preserved untouched:** `include/nigiri/routing/mc_criteria.h:17-33`
  keeps `sizeof(mc_fields) == sizeof(stored_criteria_t)` (16 bits). No new fields
  are added to `mc_fields`, `raptor_state`, `timetable`, or `rt_timetable`.
- **Zero cost for default callers:** `TransferPolicy` defaults to
  `default_transfer_policy`, whose `adjust(...)` forwards inline to
  `adjusted_transfer_time(settings, duration)`.
- **CPU-only opt-in:** CUDA `gpu_raptor` instantiations (`pong.cc` / `src/*.cu`)
  are untouched and continue using `adjusted_transfer_time` directly.

## Proposed Change

See [`05-raptor-transfer-policy.patch`](05-raptor-transfer-policy.patch).
All **three active routing sites** (`raptor.h:176`, `600`, `653`) are routed
through `TransferPolicy::adjust(...)`. Trace-only log lines `674`, `692`, and
`710` can be routed identically once upstream confirms the policy API shape.

## Open Design Question for Upstream

Should `TransferPolicy::adjust(...)` be a `static` function (zero state, zero
constructor change) or accept a `TransferPolicy const&` member stored on
`raptor` (allowing runtime-loaded per-station tables without global state)?
This RFC starts with the zero-ABI-impact static hook for minimal diff and invites
maintainer preference before filing a full PR.
