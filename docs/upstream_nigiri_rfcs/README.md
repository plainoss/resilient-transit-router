# Upstream `motis-project/nigiri` RFC Drafts (Phase C)

All patches in this directory are **standalone, copy-paste-ready drafts** targeted
against `motis-project/nigiri` commit `6606beada78f4ab8d69c6987002aaa59da9566aa`.
No local modifications have been made to the `nigiri` checkout.

## Submission Order & Summary

| # | Patch | Target File(s) | Scope | Risk |
|---|---|---|---|---|
| 01 | [`01-gtfsrt-update-delay-return.patch`](01-gtfsrt-update-delay-return.patch) | `src/rt/gtfsrt_update.cc:135` | Bugfix: return effective `{t, t - static_time}` from `update_delay` matching `update_event` | Minimal |
| 02 | [`02-gtfsrt-dispatch-stop-change-stale.patch`](02-gtfsrt-dispatch-stop-change-stale.patch) | `src/rt/gtfsrt_update.cc:479-481` | Bugfix: pass updated `stop` value with `target` location to `dispatch_stop_change` instead of stale `stop{stp}` | Low |
| 03 | [`03-cmake-install-export.patch`](03-cmake-install-export.patch) | `CMakeLists.txt`, `cmake/nigiriConfig.cmake.in` | Packaging: add `install()`/`export()` targets and `nigiriConfig.cmake` | Low |
| 04 | [`04-gtfs-stop-ifopt-hook.patch`](04-gtfs-stop-ifopt-hook.patch) | `include/nigiri/loader/gtfs/stop.h`, `src/loader/gtfs/stop.cc` | Extension: optional zero-cost IFOPT normalization hook during GTFS stop ingestion | Low |
| 05 | [`05-raptor-transfer-policy.patch`](05-raptor-transfer-policy.patch) | `include/nigiri/routing/raptor/raptor.h` | Extension: opt-in CPU-only `TransferPolicy` template param preserving 16-bit `mc_fields` ABI | Medium (API discussion) |

## Verification Checklist Before Filing Upstream PRs

1. Apply each patch independently on a clean branch of `motis-project/nigiri` (`git apply --check <patch>`).
2. Confirm `nigiri-test` passes for both default CPU and (for RFC 05) `-DNIGIRI_CUDA=ON` where available.
3. Verify `static_assert(sizeof(mc_fields) == sizeof(stored_criteria_t))` (16-bit ABI in `include/nigiri/routing/mc_criteria.h:24-33`) remains untouched.
4. Keep PRs strictly single-topic (do not bundle RFC 01–05 into one PR).
