# OpenBoards & SIRI-ET Integration Status (Phase 0)

Date: 2026-12-23
Branch: `feat/phase0-probe`

This document captures the read-only live Phase 0 probe results, verified API/feed schemas, hub catalog summary, fixture inventory, and the active `rtr` PID `1223` runtime snapshot needed for Stage 5 cutover parity.

---

## 1. DB OpenBoards v1 Live Probe

- **Endpoints:** `POST https://apis.deutschebahn.com/db-api-marketplace/apis/open-boards/v1/{departures,arrivals}`
- **Auth headers:** `DB-Client-Id` (`DB_OPENBOARDS_CLIENT_ID`), `DB-Api-Key` (`DB_OPENBOARDS_API_KEY`) — loaded from local `.env`, never logged or committed.
- **License isolation:** `commercial_gated` (`GatedPayload<T>` only; never routed to open Silver archives or edge-replicated open overlays).

### Request Parameter Verification
- `stopPlaceOrStation.evaNumbers` (**plural array**, not `evaNumber`): required alongside `stada` or `dhids`.
- `stopPlaceOrStation.boardConfigurations`: must be placed inside `stopPlaceOrStation`. Allowed values returned by API: `NONE`, `DIRECT`, `WALK`, `LONG_WALK`.
- **Critical discovery — `NONE` vs `DIRECT` at multi-level hubs:**
  - Berlin Hbf (`8011160`): `bc=["NONE"]` returned only **8** departures (all `REGIONAL_TRAIN`, **0 ICE/IC/S-Bahn**). `bc=["DIRECT"]` returned **39** departures across `['8011160', '8089021', '8089522', '8098160']` (20 `CITY_TRAIN`, 14 `REGIONAL_TRAIN`, 2 `HIGH_SPEED_TRAIN`, 3 `INTERCITY_TRAIN`).
  - Frankfurt (Main) Hbf (`8000105`): `bc=["NONE"]` returned **21** departures (only 2 `CITY_TRAIN`). `bc=["DIRECT"]` returned **41** departures across `['8000105', '8098105']` (22 `CITY_TRAIN`, 10 `REGIONAL_TRAIN`, 9 `HIGH_SPEED_TRAIN`).
  - `bc=["WALK"]` matched `bc=["NONE"]` on both hubs.
  - **Recommendation:** poll major multi-level hubs with `boardConfigurations: ["DIRECT"]` and deduplicate by `(journeyId, evaNumber, timeSchedule)`.
- **Multi-hub batching & `boardConfigurations` constraint (follow-up verified):**
  - `bc=["DIRECT"]` with 2 hubs (`["8000105", "8011160"]`) → **HTTP 400**: `"'evaNumbers' must contain only one value unless 'boardConfigurations' is 'NONE' (given: 2 values)"`. Multi-hub batching works **only** with `bc=["NONE"]`; `bc=["DIRECT"]` is strictly **1 hub per POST**.
  - A 3-hub `bc=["NONE"]` 90 m request (`["8000105", "8011160", "8002549"]`) returned HTTP 200, `n=86` (`HIGH_SPEED_TRAIN: 28`, `REGIONAL_TRAIN: 50` [capped], `CITY_TRAIN: 4`, `INTERCITY_TRAIN: 2`, `INTER_REGIONAL_TRAIN: 2`). Because the cap of `50` is **per request per transport type** (shared across all EVAs in the batch), batching hubs risks starving high-volume regional/S-Bahn entries across the batch.
- **Hard cap on `maxEntriesPerTransportType`:** **50** (`m=50` → HTTP 200; `m=51, 60, 64, 70, 75, 99, 100` → HTTP 400 `'maxEntriesPerTransportType' exceeds the allowed maximum`).
- **Rate limit header:** `x-ratelimit-limit: name=Default burst-limit,10;` (`x-ratelimit-remaining` decrements per call).
- **`timeWindow` schema verified (follow-up):**
  - **Correct field names:** `timeWindow: {"timeStart": "<ISO8601>", "timeEnd": "<ISO8601>"}` (sending `{start, end}` or `duration` is silently ignored and falls back to the ~25–30 min default horizon).
  - 90 m (`20:30..22:00+01:00`) with `bc=["DIRECT"]`, `maxEntriesPerTransportType: 50`:
    - Frankfurt (`8000105`): **HTTP 200, `n=97`** (`CITY_TRAIN: 50` [capped], `REGIONAL_TRAIN: 32`, `HIGH_SPEED_TRAIN: 15`), range `20:08:00..21:55:00` (includes delayed trains).
    - Berlin (`8011160`): **HTTP 200, `n=97`** (`CITY_TRAIN: 50` [capped], `REGIONAL_TRAIN: 38`, `HIGH_SPEED_TRAIN: 6`, `INTERCITY_TRAIN: 3`), range `19:59:00..22:00:00`.
  - **Implication:** Prefer **1 hub per POST with `bc=["DIRECT"]`** + explicit `timeWindow: {timeStart, timeEnd}`; keep window to 45–60 min if avoiding `CITY_TRAIN` cap truncation at major hubs.

### Transport-Type Group Split Check (`maxEntriesPerTransportType: 50`, `bc=["NONE"]`, ~20:35 CET)

| Hub | EVA | `NO_FILTER` | `LD_ONLY` | `REG_ONLY` | New from Split |
| --- | --- | ---: | ---: | ---: | ---: |
| Frankfurt Hbf | `8000105` | 22 (9 HS, 11 REG, 2 CITY) | 9 (9 HS) | 13 (11 REG, 2 CITY) | 0 |
| Berlin Hbf | `8011160` | 8 (8 REG) | 0 | 8 (8 REG) | 0 |
| Hamburg Hbf | `8002549` | 14 (5 HS, 2 IC, 1 IR, 6 REG) | 8 (5 HS, 2 IC, 1 IR) | 6 (6 REG) | 0 |
| München Hbf | `8000261` | 6 (3 HS, 3 REG) | 3 (3 HS) | 3 (3 REG) | 0 |

At late-evening load none of the 4 hubs reached the 50-per-transport-type cap, so splitting `LD` vs `REG` yielded 100% overlap (`0` new entries). Because the cap applies per transport type, a single `bc=["DIRECT"]` call already gives up to 50 entries per transport type without extra burst-limit spend; daytime peak verification can re-check whether multi-hub batching hits any global entry cap.

### Volatile Fields Check (Back-to-Back Identical Requests)
- Two identical `POST /departures` calls for Frankfurt (`8000105`) 200 ms apart returned **0 JSON body diffs**.
- Differing HTTP headers only: `set-cookie`, `x-ratelimit-remaining`, `x-global-transaction-id`.
- **Conclusion:** SHA-256 content-hashing the raw JSON response body is safe for anti-freeze detection.

### Observed Response Schema Notes
- Top-level keys: `meta`, `departures` (or `arrivals`), `messages`, `stations`, `stopPlaces`, `administrations`.
- `stations`, `stopPlaces`, and `administrations` are **JSON arrays** (not maps).
- `messages` is a **`dict[category, list[object]]`** with observed keys: `attributes`, `disruptions`, `notes`, `risCauseCodes`, `risQualityDeviations`. Each item carries an integer `messageID` referenced by `entry.messages[]`.
- `entry` keys (departures): `departureId`, `evaNumber`, `futureDisruptions`, `journeyId`, `journeyInfo`, `messages`, `platform`, `platformSchedule`, `time`, `timeSchedule`, `timeType`, `transport`, `vehicleSequenceAvailable`, plus optional `cancelled`, `travelsWith`, `continuationFor`.
- `entry` keys (arrivals): same shape with `arrivalId` instead of `departureId` (no `futureDisruptions` observed in sample).
- `timeType` observed values: `REAL` (arrivals), `PREVIEW`, `SCHEDULE`.
- `journeyInfo` keys: `destination`, `differingOrigin`, `headerAdministrationId`, `headerJourneyNumber`, `journeyCancelled`, `origin`, `scheduledStartTime`, `transportAtStart`, `type` (`REGULAR` | `EXTRA`).
- `transport` keys: `administrationId`, `category`, `categoryInternal`, `dfid`, `direction`, `dtid`, `journeyDescription`, `journeyNumber`, `line`, `operationalJourneyNumber`, `type`, `via`.
- **Live edge cases confirmed present:**
  - Cancellations: `cancelled: true` (**double-`l`**) and `journeyInfo.journeyCancelled: true`.
  - Platform swaps: `platform: {ifopt, name}` vs `platformSchedule: {ifopt, name}` (12 swaps in sampled departures across 4 hubs).
  - Coupling: `travelsWith` (10 occurrences) and `continuationFor` (1 occurrence). **Casing quirk:** top-level uses `journeyId`, whereas nested `travelsWith[]` / `continuationFor[]` use `journeyID`.

---

## 2. IPv6 Connectivity & `has-a.name` SIRI-ET Feed Probe

- **Host IPv6:** Available (`en0` global IPv6 address present). DNS resolves the `has-a.name` host to IPv6 (`AF_INET6`) port `80` (HTTP-only).
- **HTTP status & caching:** `HTTP 200`, `Content-Type: text/xml`, `Content-Encoding: gzip`, `Vary: Accept-Encoding`, `ETag` (weak), and `Last-Modified` present.
- **Size & latency:**
  - Wire (gzip): **800,135 bytes** (~781 KiB)
  - Raw XML: **8,477,648 bytes** (~8.1 MiB) — **10.60x** compression ratio
  - Single-fetch latency: **19,139 ms** (~19.1 s) — HTTP client timeout should be >= 30 s and send `Accept-Encoding: gzip` + `If-None-Match`.
- **Feed volume:** 1,479 `EstimatedVehicleJourney` records, 15,080 `EstimatedCall` elements.
- **Product categories (`ProductCategoryRef`):** `ICE` (904), `IC` (230), `EC` (88), `RJ` (58), `FLX` (44), `ECE` (43), `NJ` (39), `RJX` (20), `TGV` (20), `WB` (17), `EN` (13), `ES` (3).

### Schema Differences vs Assumptions (Important for Parser)
- `<RecordedAtTime>`: **ABSENT** (0 occurrences). Use `<ResponseTimestamp>` for feed-level freshness (and HTTP `Last-Modified` / `ETag`).
- `<DepartureStatus>` / `<ArrivalStatus>`: **ABSENT** (0 occurrences). Uses **`<DepartureBoardingActivity>noBoarding</DepartureBoardingActivity>`** (717) and **`<ArrivalBoardingActivity>noAlighting</ArrivalBoardingActivity>`** (761).
- `<AimedQuayName>` / `<ExpectedQuayName>`: **ABSENT** (0 occurrences). Uses **`<DeparturePlatformName>`** (12,615) and **`<ArrivalPlatformName>`** (12,357). Platform-swap detection must compare against static GTFS schedule platform.
- `<Cancellation>true</Cancellation>`: **PRESENT** (340 occurrences).
- `<ExtraCall>true</ExtraCall>`: **PRESENT** (571 occurrences).
- `<IsCompleteStopSequence>`: **PRESENT** (`true`: 1,045, `false`: 434).
- `<PublishedLineName>`: present on 98 journeys; `<LineRef>` on all 1,479.
- **`<StopPointRef>` formats:**
  - German IFOPT with optional `_G` suffix, e.g. `de:06412:10_G`, `de:09162:10`.
  - Cross-border IFOPT prefixes: `at:` (842), `ch:` (537), `pl:` (127), `it:` (50), `nl:` (30), `fr:` (30), `be:` (25).
  - **12-digit zero-padded EVA/UIC refs** (1,316 occurrences), e.g. `000008100009` → `8100009`, `000005100071` → `5100071`, `000008400058` → `8400058`.
- `<DatedVehicleJourneyRef>` format: `<signed-64-hash>-<ISO8601-start-time>`, e.g. `-2320340282101811304-2026-12-22T19:45:00+00:00`.

---

## 3. Hub Catalog (`data/openboards_hubs.json`)

- **Total hubs:** **63** (`tier1`: **25**, `tier2`: **38**).
- **Tier 1 alignment:** Exact 25/25 match with `data/hub_platforms.json` (`p_swap_by_hub_cat` keys).
- **Join key:** Strictly **`stations.csv:db_id`** (NOT `uic` — e.g., `uic=8011160` resolves to Offenbach (Main) Ost, whereas `db_id=8011160` resolves to Berlin Hbf).
- **Canonical verification:** `8000105` Frankfurt (Main) Hbf, `8000261` München Hbf, `8000207` Köln Hbf, `8011160` Berlin Hbf, `8002549` Hamburg Hbf, `8000096` Stuttgart Hbf, `8000244` Mannheim Hbf, `8000085` Düsseldorf Hbf — all verified exact.
- **IFOPT prefixes:** 47 of 63 hubs populated with live-verified station-level `ifopt_prefix` values harvested from OpenBoards `stopPlaces` (stripped to 3 colon segments, e.g. `de:06412:10`).

---

## 4. Redacted Fixtures Added

- `crates/rtr-ingest/tests/fixtures/openboards/departures_sample.json` — 7 departures covering normal, delayed, cancelled, platform swap, `travelsWith`, `continuationFor`, and `EXTRA` journey; operator phone fields stripped.
- `crates/rtr-ingest/tests/fixtures/openboards/arrivals_sample.json` — 3 arrivals including live `timeType: "REAL"`, delayed, and platform swap; operator phone fields stripped.
- `crates/rtr-ingest/tests/fixtures/siri/has_a_name_sample.xml` — 6 journeys covering normal, delayed, cancelled, `noBoarding`/`noAlighting`, `ExtraCall`, and zero-padded foreign EVA `StopPointRef` (`00000...`).

---

## 5. Active `rtr` PID `1223` Snapshot (Stage 5 Cutover Baseline)

Captured via `ps -ww -p 1223` and `ps eww -p 1223` (env var **names only**, zero secret values, scratch absolute prefixes redacted as `<scratch>`).

- **Binary:** `./target-v2/release/rtr` (started `2026-12-23 20:02:08` local)
- **CLI flags:**
  - `--role monolith`
  - `--bind 0.0.0.0:8084`
  - `--admin-bind 127.0.0.1:8085`
  - `--gtfs-dir data/raw`
  - `--rail-only`
  - `--rt-url https://realtime.gtfs.de/realtime-free.pb`
  - `--rt-etag-file <scratch>/gtfsde_etag.json`
  - `--data-dir data`
  - `--web-dist web-app/dist`
  - `--audit-jsonl <scratch>/rtr_audit_prod.jsonl`
  - `--rtrm-bundle <scratch>/s2_l4_can_only_v2.rtrm`
  - `--rtrm-pubkey <scratch>/test_rtrm.pk`
  - `--rtrm-challenger-bundle <scratch>/s3_l4_live_only_v1.rtrm`
  - `--rtrm-challenger-pubkey <scratch>/test_rtrm.pk`
  - `--ml-threads 4`
  - `--ml-interval-secs 180`
  - `--wal-dir <scratch>/rtr_wal`
  - `--archive-dir <scratch>/rtr_archive`
  - `--archive-max-mb 2048`
  - `--archive-retention-hours 48`
  - `--service-days-ahead 2`
  - `--enable-recalibrator true`
  - `--rt-poll-secs 30`
- **Relevant env var names present:** `RTR_ADMIN_TOKEN` (no `DB_OPENBOARDS_*`, `MOBILITHEK_*`, `DELFI_*`, or `SIRI_*` vars set in the running process environment).

---

## 6. Stage 2 — Integration & Automated Test Gate (`feat/hybrid-rt-e2e`)

Merged approved branches (`6a44098`, `6780259`, `6c60496`, `d0e8d88`, `102afd5`, `49e7721`) via octopus merge `526eed0`, applied `cargo fmt --all` (`bde4166`), and received independent final review approval (`main...bde4166`).

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass (0 warnings) |
| `cargo test --workspace` | **389 passed, 0 failed, 4 ignored** (`rtr`: 31, `rtr-archive`: 5+1 doc, `rtr-cli`: 32, `rtr-core`: 29+1 doc, `rtr-ingest`: 70+6 int, `rtr-ml`: 18+3 int, `rtr-routing`: 47+22 int, `rtr-serve`: 33+60 int, `rtr-timetable`: 31) |
| `cargo test -p rtr-ingest --features "eu-xml,http,openboards"` | **70 unit + 6 integration passed (1 ignored), 0 failed** |
| `cargo check -p rtr --no-default-features --features edge` | Pass |
| `quick-xml 0.42.0` license | Confirmed **`MIT`** in cargo registry cache (`cargo-deny` not installed) |
| `web-app` (`tsc --noEmit` + `vite build`) | Pass (JS `473.05 kB`, CSS `67.41 kB`, built in `1.04 s`) |
| Diff hygiene (`main...bde4166`) | 0 secrets, 0 `/Users/...` paths, 0 `unsafe`, 0 prod `unwrap`/`expect`/`panic` |

---

## 7. Stage 4 — Live 3-Mode Shadow Verification (`127.0.0.1:28084` / `:28085`)

Built release binary `cargo build --release -p rtr` (`4m 13s`). Ran all 3 modes (plus rollback drill) against live DB OpenBoards v1, live IPv6 `has-a.name` SIRI-ET, and live `https://realtime.gtfs.de/realtime-free.pb` using isolated temp storage (removed after capture), a fresh random in-process `RTR_ADMIN_TOKEN`, and read-only main-checkout data + `<scratch>` model bundles. PID `1223` (`:8084`/`:8085`) was untouched throughout.

### Mode Summary vs `:8084` Baseline

| Metric | `:8084` Baseline (`gtfs-rt` only) | Mode 1 (3-Source Layered) | Mode 2 (2-Source Layered) | Mode 3a (SIRI Degraded Drill) | Mode 3b (Open-Only Rollback) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `/readyz` HTTP | `200` | **`200`** | **`200`** | **`200`** | **`200`** |
| `degraded` / `degraded_flags` | `false` / `[]` | `false` / `[]` | `false` / `[]` | `false` / `["rt_siri_degraded"]` | `false` / `[]` |
| `active_sources` | `["gtfs-rt"]` | `["openboards","siri","gtfs-rt"]` | `["openboards","gtfs-rt"]` | `["gtfs-rt"]` | `["gtfs-rt"]` |
| `primary_source` | `gtfs-rt` | `openboards` | `openboards` | `gtfs-rt` | `gtfs-rt` |
| `commercial_gated_active` | — | **`true`** | **`true`** | `false` | **`false`** |
| `rtr_rt_entity_count` | `51,360` | **`54,722`** (`51,360`+`1,843`+`1,519`) | `53,247` (`51,379`+`1,868`) | `51,303` | `49,765` |
| `rtr_rt_matched_trips` | `7,464` | **`8,086`** (peak `8,187`, **`+622` / `+8.3%`**) | **`8,060`** (peak `8,070`) | `7,454` | `7,369` |
| `active_delayed_trips` | `1,474` | **`1,580`** (`+106`) | `1,491` | `1,396` | `1,377` |
| `rtr_openboards_requests_total` | — | `164` (`0` err, **`0` 429**, **`0` circuit**) | `112` (`0` err, **`0` 429**, **`0` circuit**) | `0` | `0` |
| `rtr_openboards_truncations_total` | — | `6` (`CITY_TRAIN` on `8011162`) | `5` (`CITY_TRAIN` on `8011162`, `8000261`) | `0` | `0` |
| `rtr_openboards_matched_trips` | — | **`602`** (`18` swaps, `12` cancels) | **`601`** (`24` swaps, `10` cancels) | `0` | `0` |
| `rtr_openboards_poll_duration_ms` | — | `40,165 ms` | `41,521 ms` | `0` | `0` |
| `rtr_siri_requests_total` | — | `4` (`0` err, **`0` degraded**) | `0` | `2` (`2` err, **`1` degraded**) | `0` |
| `rtr_siri_matched_trips` | — | `20` | `0` | `0` | `0` |
| `rtr_rt_failures_total` | — | `0` | `0` | `0` | `0` |

Note on `live_overlay.last_refresh_source`: mapped directly from `active_sources` by `live_refresh_source_label` (`api.rs:114-136`): Mode 1 -> `"live:openboards+siri+gtfs-rt"`, Mode 2 -> `"live:openboards+gtfs-rt"`, Modes 3a/3b -> `"live:gtfs-rt"`.

### Sample Route Coverage & Latency (Mode 1 vs `:8084` Baseline)

| OD Pair (`2026-12-23 21:20`) | Baseline `:8084` | Mode 1 `:28084` |
| --- | --- | --- |
| `Schifferstadt -> Bondorf` (`e1:bmf0 -> e1:c7b`) | HTTP `200`, `40` itins, `4,790.4 ms` | HTTP `200`, `40` itins, `7,844.8 ms` |
| `Frankfurt (Main) Hbf -> Berlin Hbf` (`e1:1ok1 -> e1:4030`) | HTTP `200`, `40` itins, `759.3 ms` | HTTP `200`, `40` itins, `895.3 ms` |
| `Köln Hbf -> München Hbf` (`e1:1zgn -> e1:11vv`) | HTTP `200`, `40` itins, `1,272.8 ms` | HTTP `200`, `40` itins, `832.4 ms` |

### Bronze License Isolation Proof (Mode 1 `archive/bronze/`)

- `license=cc_by_4/`: **2 files**, **100% `.xml.zst`** (SIRI-ET)
- `license=cc_by_sa_4/`: **9 files**, **100% `.pb.zst`** (`realtime.gtfs.de`)
- License partition violations: **`0`**
- `openboards` / `commercial_gated` files anywhere in `bronze/` (and `silver/` absent): **`0`**

### Operational Follow-Ups Observed
- **Opaque `gtfs.de` `fv_free.zip` LD trip matching (`match_by_stops` + `match_by_single_stop_and_endpoints`) — FIXED:**
  - `fv_free.zip` lacks `trip_short_name` in `trips.txt` and stores line numbers (`ICE 11`) instead of train numbers (`990`) in `routes.txt`, while `stations.csv` has no `ifopt` column.
  - Wired optional `stations.csv` (`db_id` join, **`29,364`** stations loaded) into both `siri_rt.rs` and `openboards_rt.rs`, plus added strict unambiguous `TripMatcher::match_by_stops` (`>= 2` chronological calls within `±60 s`, compatible `cat_family`, zero ties) in `eu_xml.rs` and `TripMatcher::match_by_single_stop_and_endpoints` (exact-endpoint priority + sub-path containment, zero ties) + `transport.direction` fallback in `openboards.rs`.
  - **Live Mode 1 BEFORE vs AFTER (single OB cycle, `0` errors, `0` 429s):**
    - `rtr_siri_matched_trips`: `20` -> **`1,009`** (**50.5x**, `matched_calls`: `30` -> **`6,140`**, `unmatched_journeys`: `1,350` -> **`345`**, `cancelled_trips`: `0` -> **`3`**)
    - `rtr_openboards_matched_trips`: `602` -> **`793`** (`+31.7%`; `platform_swaps`: `18` -> **`38`**, `cancels`: `12` -> **`25`**)
    - `rtr_rt_matched_trips` (combined): `8,086` (vs `7,464` `:8084` baseline) -> **`9,056`** (**`+1,592` / `+21.3%`** over `:8084` baseline!)
- **OpenBoards `CITY_TRAIN` truncations:** `6` warnings in Mode 1 (all `8011162` Berlin S-Bahn) and `5` in Mode 2 (`8011162`, `8000261`) with `0` HTTP `429`s — consider a shorter `lookahead_min` (e.g., `30`) or separate S-Bahn handling if S-Bahn completeness beyond 50 entries matters.

### Teardown Verification
- All shadow `rtr` processes terminated cleanly; ports `28084` and `28085` verified closed (`open=False`).
- `/tmp/rtr-shadow-e2e` deleted after capturing JSON summary.
- PID `1223` (`./target-v2/release/rtr`) verified running and untouched (`ELAPSED 01:19:39`).

---

## 8. Stage 5 Cutover Command (Ready to Run)

Preserves every flag from the PID `1223` baseline (Section 5) with OpenBoards + `has-a.name` SIRI-ET layered on top. Load `RTR_ADMIN_TOKEN`, `DB_OPENBOARDS_API_KEY`, and `DB_OPENBOARDS_CLIENT_ID` strictly from `.env` (never pass credentials as CLI flags):

```bash
set -a && source .env && set +a
./target-v2/release/rtr \
  --role monolith \
  --bind 0.0.0.0:8084 \
  --admin-bind 127.0.0.1:8085 \
  --gtfs-dir data/raw \
  --rail-only \
  --rt-url https://realtime.gtfs.de/realtime-free.pb \
  --rt-etag-file <scratch>/gtfsde_etag.json \
  --data-dir data \
  --web-dist web-app/dist \
  --audit-jsonl <scratch>/rtr_audit_prod.jsonl \
  --rtrm-bundle <scratch>/s2_l4_can_only_v2.rtrm \
  --rtrm-pubkey <scratch>/test_rtrm.pk \
  --rtrm-challenger-bundle <scratch>/s3_l4_live_only_v1.rtrm \
  --rtrm-challenger-pubkey <scratch>/test_rtrm.pk \
  --ml-threads 4 \
  --ml-interval-secs 180 \
  --wal-dir <scratch>/rtr_wal \
  --archive-dir <scratch>/rtr_archive \
  --archive-max-mb 2048 \
  --archive-retention-hours 48 \
  --service-days-ahead 2 \
  --enable-recalibrator true \
  --rt-poll-secs 30 \
  --openboards-enabled \
  --openboards-stations-file data/openboards_hubs.json \
  --openboards-merge-mode layered \
  --openboards-tier1-poll-secs 75 \
  --openboards-tier2-poll-secs 240 \
  --openboards-max-rpm 40 \
  --openboards-burst 5 \
  --openboards-lookahead-min 45 \
  --rt-siri-url http://2a00-12d8-700e-0-9a12-3eb4-e927-3d9a.has-a.name/feed/siri/feed.xml \
  --rt-siri-allow-http-host 2a00-12d8-700e-0-9a12-3eb4-e927-3d9a.has-a.name \
  --rt-siri-poll-secs 60
```

**Instant rollback:** set `RTR_OPENBOARDS_ENABLED=false` (and optionally omit `--rt-siri-url`) and restart; `/readyz` returns `200` with `commercial_gated_active: false` in open-only `gtfs-rt` mode (verified in Mode 3b).

---

## 9. Wave-2 Follow-Ups Integration & Live Verification (`feat/wave2-followups`)

Combined `origin/main` (`30ec676`: `fix/swarm-web-ux`, `fix/swarm-control-ml`, `fix/swarm-routing-math`), `4d479c7` (adaptive `CITY_TRAIN` split, `platformSchedule` swap precedence, `gtfs_rt.rs` interior bogus-dip repair), `f6f223b` (repeated `_G` IFOPT stripping, `FV` LD fallback), `fa8c7ed` (16/16 live-verified hub `ifopt_prefix` backfill -> **63/63** unique), plus `96f7d8f` & `4391a0d` (`ch:1:sloid` 4-segment prefix isolation, border-hub DE EVA Tier-(b) fallback, updated catalog test).

### Automated Test Gate (`4391a0d`)

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass (0 warnings) |
| `cargo test --workspace` | **415 passed, 0 failed, 4 ignored** (`rtr`: 34, `rtr-archive`: 5+1 doc, `rtr-cli`: 32, `rtr-core`: 29+1 doc, `rtr-ingest`: 78+6 int, `rtr-ml`: 18+3 int, `rtr-routing`: 57+22 int, `rtr-serve`: 37+60 int, `rtr-timetable`: 32) |
| `cargo test -p rtr-ingest --features "eu-xml,http,openboards"` | **78 unit + 6 int passed (1 ignored), 0 failed** |
| `cargo check -p rtr --no-default-features --features edge` | Pass (`2.39 s`) |
| `web-app` (`node --test`, `tsc --noEmit`, `vite build`) | Pass (`16/16` unit tests, JS `482.70 kB`, CSS `68.59 kB`) |
| Diff hygiene (`30ec676..4391a0d`) | 0 secrets, 0 `/Users/...` paths, 0 `unsafe`, 0 prod `unwrap`/`expect`/`panic` |

### Live Mode 1 Shadow Check (`:28084`/`:28085`, BEFORE `75de980`/PID `16685` vs AFTER `4391a0d`)

| Metric | BEFORE (`75de980` / PID `16685`) | AFTER (`4391a0d` Shadow) | Notes |
| --- | ---: | ---: | --- |
| `/readyz` HTTP | `200` | **`200`** | `degraded: false`, `active_sources: ["openboards","siri","gtfs-rt"]` |
| `rtr_siri_matched_trips` | `1,009` | **`1,052`** | **`+43`** LD journeys |
| `matched_calls` (SIRI) | `6,140` | **`7,394`** | **`+1,254` (+20.4%)** |
| `unmatched_journeys` / `unmatched_calls` | `345` / `6,344` | **`329` / `5,181`** | **`-1,163` (-18.3%)** unmatched calls |
| `foreign_calls_skipped` (SIRI) | `3,059` | **`2,963`** | **`-96`** (border-hub `ch:1:sloid:90` -> `8000026`) |
| `cancelled_trips` (SIRI) | `3` | **`5`** | `+2` live LD cancels |
| `rtr_openboards_matched_trips` | `807` | `754` | late-evening taper (15 min later) |
| `rtr_openboards_platform_swaps` | `38` | **`42`** | **`+4`** via `platformSchedule` precedence |
| `rtr_openboards_cancels` | `25` | `24` | `0` err, **`0` 429**, **`0` circuit_open** |
| `rtr_openboards_truncations_total` | `2` | `2` | `8011162` `CITY_TRAIN`; adaptive split active |
| `rtr_openboards_poll_duration_ms` | `41,931 ms` | **`38,741 ms`** | faster cycle |
| `rtr_rt_entity_count` / `unmatched_ratio` | `51,352` / `0.8494` | `47,891` / **`0.8426`** | improved match ratio (`-3,461` late-evening entities) |
| `rtr_rt_matched_trips` | `9,037` | `8,829` | reflects `-3,461` fewer `gtfs.de` entities |
| Bronze isolation (`cc_by_4` / `cc_by_sa_4` / gated) | `1` `.xml.zst` / `460` `.pb.zst` / `0` | **`1` `.xml.zst` / `2` `.pb.zst` / `0`** | `gated_hits: []` |

Teardown verified: `:28084`/`:28085` closed, `/tmp/rtr-shadow-w2` removed, live PID `16685` untouched.
