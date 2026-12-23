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
