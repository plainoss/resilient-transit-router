# `nigiri-gateway` Phase A HTTP-JSON / UDS API Contract

Default listener: `http://127.0.0.1:8090` (or Unix domain socket via
`NIGIRI_GATEWAY_SOCKET=/run/nigiri-gateway.sock`).

## Endpoints

### `GET /health`
Returns `200 OK` when a timetable is loaded (or stub mode is active), `503`
otherwise.

```json
{
  "ok": true,
  "backend": "nigiri-6606beada78f",
  "timetable_generation": 1,
  "rt_feed_timestamp": 1766311200,
  "sweep_k": 4
}
```

### `POST /route`
Runs the **K=4 `transfer_time_settings` sweep** (`default`, `min=8m`,
`min=12m + 5m × 1.2`, `min=15m + 10m × 1.5`) via
`nigiri::routing::raptor_search<void, raptor_state>`, plus optional direct
single-leg `leg_alternatives` and a static pass for canceled/partial trips.
Deduplicates journeys by exact `run_enter_exit` sequence and emits legs keyed by
**`journey_uid` v2** (namespaced `operator_uid`, numeric `±120s` match range,
NO `round_to_2min` inside hash).

Request body:
```json
{
  "from": "8000105",
  "to": "8000261",
  "date": "2026-12-21",
  "dep_epoch_sec": 1766311200,
  "window_min": 120,
  "max_transfers": 4,
  "include_static_pass": true,
  "include_leg_alternatives": true
}
```

Response body:
```json
{
  "ok": true,
  "error": "",
  "backend": "nigiri-6606beada78f",
  "from": "8000105",
  "to": "8000261",
  "query_ms": 4.215,
  "raw_candidates": 18,
  "deduped_candidates": 9,
  "static_pass_added": 1,
  "leg_alt_added": 3,
  "profiles_run": ["default", "min8", "min12_a5_f1.2", "min15_a10_f1.5", "leg_alt_direct", "static_pass"],
  "candidates": [
    {
      "id": "j_0",
      "source_profile": "default",
      "from_static_pass": false,
      "is_direct_alt": false,
      "has_canceled_leg": false,
      "transfers": 0,
      "dep_epoch_sec": 1766311500,
      "arr_epoch_sec": 1766323500,
      "dep_min": 605,
      "arr_min": 805,
      "duration_min": 200,
      "matched_profiles": ["default", "min8"],
      "legs": [
        {
          "operator_uid": "DE:DB",
          "journey_uid": "v2:DE:DB:0123456789abcdef",
          "rtrp_match_status": "unmatched",
          "route_short": "ICE 512",
          "train_cat": "ICE",
          "is_long_distance": true,
          "is_footpath": false,
          "is_canceled": false,
          "is_partial_cancel": false,
          "from_static_pass": false,
          "from_id": "8000105",
          "from_name": "Frankfurt (Main) Hbf",
          "to_id": "8000261",
          "to_name": "München Hbf",
          "stop_enter": 0,
          "stop_exit": 5,
          "dep_track": "7",
          "arr_track": "18",
          "sched_dep_epoch_sec": 1766311500,
          "sched_arr_epoch_sec": 1766323500,
          "rt_dep_epoch_sec": 1766311500,
          "rt_arr_epoch_sec": 1766323500,
          "dep_min": 605,
          "arr_min": 805,
          "live_dep_delay_min": 0,
          "live_arr_delay_min": 0
        }
      ]
    }
  ],
  "leg_alternatives": []
}
```

### `POST /reload`
Atomically reloads the compiled `nigiri::timetable` and optional GTFS-RT
protobuf overlay.

```json
{
  "timetable_path": "/data/tt.bin",
  "gtfsrt_path": "/data/gtfsrt.pb"
}
```

## Rust Engine Opt-In Integration (`RTR_NIGIRI_GATEWAY_URL`)

The Rust engine (`engine/`) remains untouched on `:8080`. When running a shadow
router on `:8082`, set:

```bash
export RTR_NIGIRI_GATEWAY_URL="http://127.0.0.1:8090"
```

Mapping back to `RtrpSnapshot` (`engine/src/rtrp.rs`) and `montecarlo.rs`:
1. Parse `candidates[].legs[]`.
2. Match each non-footpath leg using `(operator_uid, journey_uid)` plus numeric
   `|leg.sched_dep_epoch_sec - ref.sched_dep_epoch_sec| <= 120` (NO `round_to_2min`
   inside hash; never fall back to raw `trip_id`).
3. Feed `dep_min`, `arr_min`, `live_dep_delay_min`, `live_arr_delay_min`, and
   `is_canceled` directly into `LegEvalSpec` / `rescore_itinerary_with_rtrp`.
