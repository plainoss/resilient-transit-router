# RFC 02: Avoid Stale Stop Argument in `dispatch_stop_change` (`src/rt/gtfsrt_update.cc:479-481`)

## Context (`nigiri @ 6606beada78f`)

In `src/rt/gtfsrt_update.cc:479-481`:

```cpp
// The stop's scheduled flags: a track change revokes a skip.
stp = location_seq[stop_idx];
rtt.update_stop_location(r.rt_, stop_idx, target);
rtt.dispatch_stop_change(r, stop_idx, stop{stp});
```

Inspecting `src/rt/rt_timetable.cc:194-211`:
- `rt_timetable::update_stop_location(rt_t, stop_idx, l)` overwrites
  `rt_transport_location_seq_[rt_t][stop_idx]` with `static_location(l)` (NOT `l`
  when `is_rt_location(l)` is true — the RT virtual location is stored separately in
  `rt_transport_stop_virts_[rt_t][stop_idx]`).
- Therefore, passing `stop{stp}` passes a reference into `rt_transport_location_seq_`
  containing the stripped `static_location(target)` rather than the actual `target`
  location (and risks confusion whenever `target` is an RT virtual location).

## Note on `dispatch_stop_change`

In `include/nigiri/rt/rt_timetable.h:205-212`, `dispatch_stop_change(r, stop_idx, stop s)`
currently calls `base(s.location_idx())`, which resolves both RT virtual and static
locations to the parent base station. Constructing
`stop{location_seq[stop_idx]}.with_location(target)` explicitly guarantees that:
1. `s.location_idx()` is the actual updated `target` (static or RT virtual).
2. `s.in_allowed()` / `s.out_allowed()` match the scheduled flags (revoking any prior skip).
3. No reliance on the `stp` reference remaining unmutated across `update_stop_location`.

## Proposed Change

See [`02-gtfsrt-dispatch-stop-change-stale.patch`](02-gtfsrt-dispatch-stop-change-stale.patch).
