# Per-request transfer-walk overrides (`hub_walks`)

`GET /api/route?...&hub_walks=<key>=<minutes>[,<key>=<minutes>...]` lets the SPA's
"edit walk" chip re-plan with a user-chosen transfer walk (e.g. `mannheim hbf=3`).
`POST /api/route` does not accept overrides (strict typed `QueryRequest`).

## Keys

`transfer_nodes[i].override_key` is the stable key to send back:

| cluster | `override_key` |
|---|---|
| matched by a `data/transfer_times.json` hub rule | normalized hub key (`normalize_hub_name`), e.g. `mannheim hbf` |
| any other cluster | the cluster **anchor stop id** |

`override_key` is emitted only for transfers inside one cluster (an override can only apply
there). The server also resolves, in order: hub key (also without the ` hbf` suffix, e.g.
`mannheim`), any plain stop id of the cluster (the SPA's `station_id` fallback), the
canonical `e<epoch>:<anchor>` cluster id, and unique normalized cluster display name (e.g.
`erfurt hbf` or `ulm hauptbahnhof`; ambiguous names shared by multiple clusters are ignored).
Unknown keys are ignored. An override applies to
every same-cluster transfer of that cluster/hub (all zone pairs).

## Parsing (`crates/rtr-serve/src/query.rs::parse_hub_walks`)

Whitespace tolerated; entries without `=`/with empty key ignored; non-numeric / negative /
non-finite minutes -> `400`; minutes clamped to `[1, 60]`; more than 32 entries -> `400`.

## Routing semantics

* `UserHubWalks` (rtr-routing) is a per-request overlay (`ClusterIdx -> base seconds`)
  consulted by `TimetableRtView` (`override_hub_walk_sec`, `base_transfer_sec`) on top of the
  timetable-wide `CompiledHubTransfers`; nothing shared is mutated or recompiled.
* The user's minutes are the **base** walk; `WalkPace` / K-sweep scaling is applied by RAPTOR
  exactly as for other base walks (`min_transfer_min` in the API is the pace-scaled value).
* MC: legs flagged `is_user_override` (`CandidateTransitLeg`/`LegSummary`) use the copula's
  `is_user_override` branch (deliberate walk, no platform-delta inflation) with pace applied
  once to the user's base walk.

## Corridor admissibility / caches

The cached `StaticCorridorGraph` is built without overrides, so a LOWER override would make
its footpath edges inadmissible. With overrides present:

1. `CorridorCache` is bypassed entirely (not read, not written) — it is keyed by
   `(destination, mode)` only;
2. the bound is built with `compute_backward_corridor_bound_with_static` on the
   override-aware view, which re-adds the overridden clusters' footpath edges
   (`min(0.35 * walk, min_policy)`) into the RT layer (Dijkstra takes the min over both
   layers); `min_policy_transfer_sec` of the view is also lowered to the smallest override
   for the non-cached fallback path;
3. the shadow challenger comparison is skipped.

## Replay / determinism

The replay manifest stamps snapshot-level inputs (feeds, forecast bundle, clock, WAL offset,
configs, RNG, ISA) and, like every other query parameter, does **not** include request
inputs; identical `(stamp, request incl. hub_walks)` yields an identical response (MC seeds
derive from the itinerary id, so overrides use common random numbers). The response echoes
the applied overrides in `active_hub_walks` (`override_key -> minutes`) so replays are
self-describing.
