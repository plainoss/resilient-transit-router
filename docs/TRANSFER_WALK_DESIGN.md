# Transfer Walk Duration Architecture & Design Decisions

This document describes how Resilient Rail models hub-specific transfer walking durations, multi-level/wing rail hubs, stochastic walk uncertainty, and traveler pace/override customization — **and explicitly records every alternative option considered and why it was not chosen at this time.**

---

## 1. Motivation & Problem Statement

Before this architecture, the legacy v1 GTFS loader (`crates/rtr-ingest/src/gtfs.rs` / `crates/rtr-timetable/src/builder.rs` in v2) merged all co-located parent stops sharing a canonical `station_key` within `450 m` into a single node and assigned a uniform hub-size heuristic (`4 min` small, `5 min` medium, `6 min` Hbf / $\ge 250$ departures/day). That created five concrete modeling failures on real German rail hubs:

1. **Severely underestimated multi-level & wing walks:** At Stuttgart Hbf (Stuttgart 21 interim concourse), transferring between surface ICE/RE tracks and the underground S-Bahn (`tief`) takes **12 min** official MUZ, not 6 min. At München Hbf, crossing between the Starnberger (`Gl. 27–36`) and Holzkirchner (`Gl. 5–10`) wing stations takes **14 min**. At Berlin Hbf (`oben` $\leftrightarrow$ `tief`), Frankfurt Hbf (`main` $\leftrightarrow$ `tief`), Hamburg Hbf, Leipzig Hbf, and Frankfurt Flughafen (`Fernbf` $\leftrightarrow$ `Regionalbf`), official transfer times are **9–12 min**.
2. **Spurious merges & self-loop legs:** Naive 450 m same-key collapsing merged nearby street/Stadtbahn stops (e.g. Karlsruhe `Vorplatz`, `Albtalbahnhof`, `Poststraße`) into the main rail station, producing >1,800 self-loop legs (`from_stop == to_stop`) in `rv_free.zip`.
3. **Excess-wait double penalization:** Stage 2 penalized `(next_dep - arr_min - 12).max(0)` as excess idle wait regardless of walk length, penalizing healthy cross-level transfers (e.g. 12 m walk + 6 m buffer = 18 m) as idle standing time.
4. **Deterministic walk cliff:** A hard step threshold `actual_arr + min_transfer_min <= eff_next_dep` ignored coach-position variance on 400 m ICE trains ($\pm 2\text{--}3$ min), escalator congestion, and luggage/crowding right-skew.
5. **No traveler flexibility:** Official DB *Mindestumsteigezeiten* (MUZ) are conservative averages; experienced commuters who know exact coach boarding positions and hub shortcuts can reliably transfer faster (down to a physical sprint floor), while travelers with heavy luggage or mobility needs require relaxed buffers.

---

## 2. Data Source Options Considered

### Option (a): OpenStreetMap (OSM) Indoor Graphs / `osr` Pedestrian Routing — **Not Chosen at This Time**
- **Concept:** Extract station concourses, stairs, escalators, elevators, and platform polygons from OSM (`indoor=*`, `level=*`, `railway=platform`) and compute shortest pedestrian paths via `osr` / Valhalla / GraphHopper.
- **Why not chosen at this time:**
  - **Incomplete indoor tagging across Germany:** While a handful of flagship stations have partial OSM indoor mapping, vertical-transition penalties (escalator queuing, lift waits, mezzanine level changes) and platform-track linkages are inconsistently tagged across the 8,000+ German rail stops.
  - **Construction & congestion blind spots:** Temporary construction detours (most prominently the Stuttgart 21 ~450 m interim concourse walk valid through late 2027) and peak-hour bottleneck crowding (e.g. Hamburg Hbf Wandelhalle / Südsteg official 11–12 min MUZ) are poorly captured by raw geometric shortest paths.
  - **Heavy build/runtime footprint:** Maintaining a Germany-wide pedestrian routing graph and conflating OSM platform ways to `gtfs.de` `stop_id`s adds significant operational complexity for marginal gain over official MUZ data.

### Option (b): Direct DELFI / Mobilithek / VBB / MobiData BW `transfers.txt` & DB `RIS::Stations` API — **Not Chosen at This Time**
- **Concept:** Ingest GTFS `transfers.txt` from regional transit associations (VBB, VVS, MVV, RMV, HVV, MobiData BW) and/or synchronize platform-pair walk matrices from Deutsche Bahn's `RIS::Stations` API.
- **Why not chosen at this time:**
  - **Missing in `gtfs.de` free rail feeds:** Neither `fv_free.zip` nor `rv_free.zip` ships a `transfers.txt` file.
  - **API credentials & licensing constraints:** DB `RIS::Stations` requires commercial API keys, onboarding, and rate-limited synchronization that would break zero-key local reproducibility.
  - **Cross-feed stop-ID fragmentation:** Regional GTFS feeds use heterogeneous DHID/IFOPT and agency-local `stop_id` schemes that do not join 1:1 with `gtfs.de` synthetic short IDs without building and maintaining a dedicated conflation pipeline.
  - **Future upgrade path:** Once a stable DHID/IFOPT bridge or `RIS::Stations` access is in place, `data/transfer_times.json` can be generated or augmented directly from that pipeline without changing any router or UI structures.

### Option (b2): Europäisches Fahrplanzentrum (EFZ) HRDF `UMSTEIGB` / `METABHF` Tables — **Referenced for Calibration, Raw Feed Not Redistributed**
- **Concept:** Official DB/VBB/bahn.expert planners source their hub-specific *Mindestumsteigezeiten* (including footpath lengths and `valid_until` construction intervals such as Stuttgart Hbf 14 min) from Europäisches Fahrplanzentrum (EFZ) / HAFAS HRDF files (`UMSTEIGB`, `METABHF`, `BFKOORD`).
- **Why not ingested raw at build time:** Raw EFZ HRDF tables are proprietary / not bundled in open DELFI `fv_free.zip` / `rv_free.zip` GTFS feeds (and DB explicitly notes EFZ MUZs are intentionally generous conservative buffers). Instead, our curated values in `data/transfer_times.json` incorporate public official DB/EFZ MUZ figures (while distinguishing passenger walk speed from dispatcher holding under `Fast` / custom overrides).

### Option (c): Curated `data/transfer_times.json` + Parametric Fallback — **Chosen**
- **Design:**
  - `data/transfer_times.json` encodes official DB/VVS/MVV/RMV/HVV/VBB *Mindestumsteigezeiten* (MUZ), physical sprint floors (`floor_min`), human-readable notes, and validity annotations (e.g. Stuttgart 21 `valid_until: "2027-12"`) for major German hubs:
    - `Stuttgart Hbf`: `main ↔ main = 7m`, `main ↔ tief = 12m` (floor `7m`, S21 until `2027-12`)
    - `München Hbf`: `main ↔ main = 8m`, `main ↔ Gl.5-10 = 10m`, `main ↔ Gl.27-36 = 10m`, `Gl.27-36 ↔ Gl.5-10 = 14m` (floor `9m`), `main ↔ tief = 10m`, wings `↔ tief = 12m`
    - `Frankfurt (Main) Hbf`: `main ↔ main = 9m`, `main ↔ tief = 10m`
    - `Hamburg Hbf`: `main ↔ main = 11m`, `main ↔ S-Bahn = 12m`
    - `Berlin Hbf`: `oben ↔ oben = 6m`, `tief ↔ tief = 6m`, `oben ↔ tief = 9m`
    - `Leipzig Hbf`: `main ↔ main = 8m`, `main ↔ tief = 9m`
    - `Köln Hbf`: `9m`; `Köln Messe/Deutz`: `main ↔ Gl.11-12 = 8m`
    - `Hannover Hbf`, `Nürnberg Hbf`, `Düsseldorf Hbf`, `Dortmund Hbf`: `8m`; `Mannheim Hbf`, `Dresden Hbf`, `Essen Hbf`: `7m`
    - `Karlsruhe Hbf`: `main ↔ Vorplatz = 6m`, `main ↔ Albtalbahnhof = 9m`
    - `Frankfurt Flughafen`: cross-key twin `Fernbf ↔ Regionalbf = 10m` (floor `6m`)
  - **Parametric fallback** for all non-curated footpaths:
    $$w_{\text{param}}(u, v) = \left\lceil \text{base} + \frac{1.3 \cdot d_{\text{haversine}}(u, v)}{60\text{ m/min}} + \text{level\_penalty} \right\rceil$$
    with $\text{base} = 2.0\text{ min}$, detour factor $1.3$, luggage-adjusted walk speed $60\text{ m/min}$ ($1.0\text{ m/s}$), $\text{level\_penalty} = 2.0\text{ min}$ across surface/underground transitions, and physical floor $w_{\text{floor}} = \max(2, \lceil 0.55 \cdot w \rceil)$.
- **Why chosen:** Zero external runtime credentials, deterministic, auditable in git, directly encodes S21 construction overrides, and degrades gracefully across all 8,200+ German stops.

---

## 3. Graph & Routing Architecture Options Considered

### Option 1: Unconstrained Full Split (Every GTFS Parent / Platform as a Separate Node) — **Not Chosen at This Time**
- **Concept:** Never merge co-located parents and/or materialize every platform child in `stops.txt` (~45,000 stops) as a routing graph node with an $O(P^2)$ intra-station footpath clique.
- **Why not chosen at this time:**
  - **Splits FV/RV centroid-jitter duplicates:** Stops like `Bremen Hauptbahnhof` (FV/RV) and `Bremen Hbf` (FlixTrain, 172 m offset) or `Leipzig Hbf` and `Leipzig Central Station (FlixTrain)` would become artificial separate nodes with fake footpath walks.
  - **Graph & DP bloat:** Expanding 8,200 stations to 45,000 platform nodes and $O(P^2)$ footpath cliques (e.g. 84 children at München Hbf = 7,056 footpaths for one hub) degrades Stage 2 profile memory/latency and breaks `<300 ms` 24h whole-day queries.
  - **Unnecessary precision for static schedules:** In GTFS static feeds, platform assignments change frequently day-of-operation; splitting individual tracks inside the same concourse hall adds false precision to Stage 2 DP.

### Option 2: Unified Single Hub Node + `(from_zone, to_zone)` Walk Matrix Inside Stage 2 DP — **Not Chosen (Violates Bellman Optimality)**
- **Concept:** Keep one single graph node per hub (e.g. one `Stuttgart Hbf` node) and look up `walk_matrix[incoming_zone][outgoing_zone]` when evaluating transfers in Stage 2.
- **Why not chosen — Mathematical Counterexample (Bellman Optimality Violation):**
  - Stage 2 maintains a scalar departure-arrival Pareto profile `stop_profiles[r][v]` per node `v`, discarding an earlier departure $e_1$ whenever a later departure $e_2$ has strictly better expected/entropic arrival.
  - Consider **Stuttgart Hbf** where a unified hub node has two onward options:
    - $e_1$: `RE 1` from `oben` departing `09:10`, arriving destination `09:50`.
    - $e_2$: `S 1` from `tief` departing `09:08`, arriving destination `09:30`.
    - $e_3$: `S 2` from `tief` departing `09:15`, arriving destination `09:37`.
  - Suppose a train arrives at **`09:00`**:
    - If arriving at **`tief`** (`tief ↔ tief = 3m`): `09:00 + 3 ≤ 09:08` $\Rightarrow$ **`S 1` (09:08 → 09:30)** is optimal.
    - If arriving at **`oben`** (`oben ↔ tief = 12m`, `oben ↔ oben = 7m`): `S 1` (`09:08`) is **unreachable** (`09:00 + 12 = 09:12 > 09:08`), while **`RE 1` (`09:10`)** and **`S 2` (`09:15 → 09:37`)** are reachable.
  - Under a single unified hub profile `stop_profiles[r][Stuttgart]`, `S 2` (`09:15 → 09:37`) dominates `RE 1` (`09:10 → 09:50`) by departure time (`09:15 > 09:10`) and arrival time (`09:37 < 09:50`). Worse, if `RE 1` departed at `09:09` and arrived `09:35`, `S 1` (`09:08`, `tief`) vs `RE 1` (`09:09`, `oben`) have **different effective cutoff times** depending on whether the arriving train is on `oben` or `tief`! A single profile keyed by `dep_min` cannot simultaneously represent the valid Pareto frontier for both arrival zones without expanding the DP state space to `(node, zone)` — which *is* a sub-hub node split.

### Option 3: Hybrid Selective Structural Sub-Hub Split + `alight_profiles` + Stage 3 Platform-Coordinate Refinement — **Chosen**
- **Design:**
  1. **Selective Structural Split (3 Patterns + Functional-Token Guard):**
     - **Pattern A (separate-parent sub-hubs):** Keep co-located same-key parents distinct when they carry distinct functional tokens (`tief`, `S-Bahn`, `Vorplatz`, `Albtalbahnhof`, `Kirchenallee`, `HSB`, etc.), while merging true centroid-jitter / FlixTrain / single-track duplicates (`Bremen Hauptbahnhof` + `Bremen Hbf`, `Leipzig Hbf` + `Leipzig Central Station (FlixTrain)`, `Schwerin Hbf Gl. 1..4`) via `identity_norm`.
     - **Pattern B (single-parent child-name zones):** Split single-parent multi-level/wing hubs whose children carry `(tief)` or multi-track wing ranges (`Gl.5-10`, `Gl.27-36`, `Gl.11-12`): `Berlin Hbf` (`oben` / `tief`), `München Hbf` (`main` / `Gl.5-10` / `Gl.27-36`, plus Pattern A `tief`), `Köln Messe/Deutz` (`main` / `Gl.11-12`).
     - **Pattern C (cross-key twins):** Add curated bidirectional footpaths across distinct `station_key`s (`Frankfurt Flughafen Fernbf ↔ Regionalbf = 10m`).
     - **Self-loop elimination:** Collapse consecutive identical stops during trip materialization and filter `from_stop == to_stop` when building connections (0 self-loop legs across 613k+ connections).
     - **Zero delay-model retraining:** Every sub-hub preserves its parent station identity, so forecast lookups (now `.rtrm` v2 in `crates/rtr-ml/`) remain unchanged.
  2. **Hub-Level Autocomplete & Multi-Node Queries + GTFS-RT `hub_id` Fallback:**
     - `tt.hubs` aggregates member sub-hubs for deduplicated autocomplete (`/api/stations`) and multi-source Stage 1 Dijkstra (`origin_nodes` / `dest_nodes`), so searching `"Stuttgart Hbf"` discovers both surface ICEs and underground S-Bahns at 0 transfers.
     - The RT overlay (`crates/rtr-ingest/src/gtfs_rt.rs` / `crates/rtr-timetable/src/rt_overlay.rs`) falls back across `hub.member_stations` when a GTFS-RT `StopTimeUpdate` specifies only a parent `stop_id` on a split hub.
  3. **End-of-Round `alight_profiles[r][v]` & Precomputed Stage 1 Adjacency:**
     - Because only ~30–60 of 8,266 stations have outgoing footpaths, materializing `alight_profiles[r][v]` (merging `stop_profiles[r][v]` shifted by $w(v,v)$ with neighbor `stop_profiles[r][w]` shifted by $w(v,w)$, indexed by `latest_arr = dep_min - w`) adds `<0.5 ms` overhead, preserves **exact Bellman optimality** in $O(\log K)$ per lookup, and with precomputed `static_fwd`/`static_bwd` adjacency keeps 24h Germany queries at **118–260 ms** (`<300 ms`).
  4. **Stage 3 Platform-Coordinate Refinement:**
     - For same-hall transfers (`u == v`), `Trip::stop_coords` retains exact child platform `(lat, lon)` from `stops.txt` and refines walk mode by $\Delta_{\text{plat}} = \text{clamp}(1.3 \cdot (d_{\text{plat}} - 100\text{ m}) / 60, -1.5, +2.5)\text{ min}$ without splitting same-hall platforms in Stage 2.

---

## 4. Stochastic Walk & Holding Modeling Options Considered

### Option A: Deterministic Walk Cliff (`actual_arr + w <= eff_next_dep`) — **Not Chosen**
- **Why not chosen:** Produces an unrealistic binary jump in catch probability around `Puf +Xm` and ignores real-world coach-position variance (front vs. rear of a 400 m ICE) and crowd/escalator queuing.

### Option B: Truncated Normal (`TruncNormal`) Walk Distribution — **Not Chosen**
- **Why not chosen:** Symmetric around its mode (underestimates the right-skewed tail of getting stuck behind crowds, slow escalators, or alighting at the wrong end of a long train) and requires rejection sampling or `erfinv` inside the 1,000-trial MC hot loop.

### Option C: Right-Skewed Asymmetric `Triangular(w_min, w_mode, w_max)` + Physical Floor + Separated Dispatcher `Wartezeitregelung` — **Chosen**
- **Design:**
  - Exact closed-form inverse-CDF sampling in $O(1)$ per Monte Carlo trial.
  - Lower-bounded strictly by physical sprint floor $w_{\text{floor}}(u, v)$ (never teleports across Stuttgart Hbf in 1 minute).
  - Right-skewed spread under `Normal` / `Relaxed` (`down ≈ 22%`, `up ≈ 42%`), narrowed under `Fast / Experienced` (`down ≈ 15%`, `up ≈ 25%`) to reflect coach-position knowledge, and tightened further when user-calibrated via a custom per-hub override (`down ≈ 12%`, `up ≈ 20%`).
  - **Separated Dispatcher Holding (`Wartezeitregelung`):** DB dispatchers decide whether to hold the connecting train based on official MUZ (`train_deficit = actual_arr + w_official - eff_next_dep`), independent of the passenger's personal walking speed. The passenger then clears the physical door gate iff `actual_arr + walk_sample <= eff_next_dep + hold_ext`. Thus:
    - Experienced/fast travelers can catch tight doors even when the train is not held.
    - Setting a custom personal walk override never artificially inflates DB's train-holding probability.
    - Slow walk draws on a crowded concourse can still miss a barely-held train.

---

## 5. Traveler Flexibility & Override Model

- **Global Pace Presets (`walk_pace`):**
  - `Fast` (*Experienced*): scales defaults by `~0.70×` clamped at physical floor $w_{\text{floor}}(u, v)$, plus narrowed coach-position spread.
  - `Normal`: official curated MUZ / parametric defaults.
  - `Relaxed +3m` / `Relaxed +5m`: additive comfort margins for luggage, families, or reduced mobility.
- **Per-Hub / Per-Zone-Pair Overrides (`hub_walks`):**
  - Persisted in browser `localStorage` (`resilient_rail_hub_walks_v1`) and sent to `/api/route` (e.g. `hub_walks=stuttgart_hbf:main~tief=7`), recomputing Stage 2 `alight_profiles`, Stage 3 MC (with tightened user-calibrated spread), and Plan B/C fallback pruning end-to-end.
  - Editable inline right on each transfer row in connection details (`−` / `+` / `Reset to default`) and manageable from the compact active-overrides chip bar in the Options drawer.
