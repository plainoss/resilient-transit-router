# RFC 01: Fix `update_delay` Returned Propagated Delay (`src/rt/gtfsrt_update.cc:135`)

## Context (`nigiri @ 6606beada78f`)

In `src/rt/gtfsrt_update.cc`, `update_delay()` applies lower-bound clamping via
`lower_bounded_new_time = std::max(*min, new_time)` (lines 126–127) and dispatches
`lower_bounded_new_time - static_time` (lines 132–133), **but returns the unclamped
raw `delay` parameter** on line 135:

```cpp
return {rtt.unix_event_time(r.rt_, stop_idx, ev_type), delay};
```

By contrast, `update_event()` directly below it (lines 165–166) returns the
effective clamped delay:

```cpp
auto const t = rtt.unix_event_time(r.rt_, stop_idx, ev_type);
return {t, t - static_time};
```

## Impact

When a GTFS-RT `StopTimeUpdate` supplies `delay` (without `time`) and monotonicity
clamping bumps `new_time` up to `min` (`rt_data_state::kInconsistent`), downstream
stops inherit the stale, smaller `delay` instead of the effective `t - static_time`.
In `delay_propagation`, this can cause artificial backward/flat propagation on
subsequent stops without explicit RT predictions.

## Proposed Change

See [`01-gtfsrt-update-delay-return.patch`](01-gtfsrt-update-delay-return.patch).
Matches `update_event()` verbatim with zero ABI or performance cost.
