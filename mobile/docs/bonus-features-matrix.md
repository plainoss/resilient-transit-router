# Phase B Bonus Feature Selection Matrix (`mobile/`)

**Status:** Gate Document (Pre-Implementation Selection)  
**Prerequisite:** Phase A (`web-app/` parity + core GPS + Rust tests + KMP unit/Compose UI tests + live `android-36` AVD E2E) verified 100% GREEN.  
**Purpose:** Systematically evaluate **36 genuinely distinct, non-parity bonus candidates** across **3 problem-space slots** (**12 per slot**: 10 viable candidates + 2 explicitly audited hard-disqualifier traps per slot) using a transparent weighted rubric before writing any Phase B (`M4`) code.

---

## 1. Scoring Rubric & Hard Disqualifiers

### Weighted Criteria (`1–5` scale per axis; max total `5.00`)

| Code | Criterion | Weight | Anchors |
| :--- | :--- | :---: | :--- |
| **`V`** | **Real commuter value in German rail disruptions** | **30%** | `5` = directly rescues a stranded/rushed commuter during delays, missed transfers, or *Zugbindung* decisions; `3` = useful convenience; `1` = cosmetic |
| **`M`** | **Mobile-native Android leverage** | **20%** | `5` = uses Android FGS/notifications, dynamic app shortcuts, Share Sheet, local GPS/haptics, or offline persistence; `1` = static web-like card |
| **`D`** | **Data & license feasibility on current `rtr` API** | **20%** | `5` = uses 100% existing `rtr-serve` endpoints/fields & compliant licenses (`DATA_LICENSES.md`/`NOTICE`), zero fake data; `1` = missing/proprietary data |
| **`E`** | **Inverse implementation/maintenance effort & blast radius** | **15%** | `5` = self-contained within `shared-*`/`androidApp`, zero backend edits, zero new heavy deps; `1` = invasive refactor or server rewrite |
| **`P`** | **Privacy, battery & reliability safety** | **15%** | `5` = zero GPS upload, zero background location, negligible battery/network overhead, graceful offline degradation; `1` = battery drain or privacy violation |

**Formula:**

$$\text{Total} = 0.30\,V + 0.20\,M + 0.20\,D + 0.15\,E + 0.15\,P$$

### Hard Disqualifiers (Auto-Reject Regardless of Score)

Every candidate is explicitly audited against all six gates:

- **`DQ-1` Parity / Phase A Overlap:** Already implemented in `web-app/` parity scope or Phase A `mobile/` (`SPEC.md` M1–M3).
- **`DQ-2` Unavailable Data / Commercial APIs:** Requires unavailable data or closed commercial services (e.g., live coach occupancy/seat availability, `Wagenreihung`, GTFS `shapes.txt`, DB Navigator ticket wallet, Firebase/FCM push server, commercial map tiles).
- **`DQ-3` Background Location:** Requires `ACCESS_BACKGROUND_LOCATION` or passive location polling outside an explicit user-started Foreground Service.
- **`DQ-4` GPS Upload / Tracking Log:** Uploads, transmits, or persists raw user GPS coordinates remotely or logs PII traces.
- **`DQ-5` Unsafe Server Ports / Restarts:** Touches admin `:8085` or triggers unapproved live `:8084` restarts.
- **`DQ-6` Fabricated Fields:** Invents or fakes missing fields (e.g., treating `rho: 0.0` / `is_bottleneck_hub: false` in `/api/trip` as real scores, inventing coach layouts or occupancy estimates).

---

## 2. Phase A & `web-app/` Baseline Exclusion Audit

Verified against `web-app/src/` and `mobile/` (`RtrAppController.kt`, `PlannerScreen.kt`, `ConnectionDetailScreen.kt`, `TripTrajectoryScreen.kt`, `HotspotsPage`/`HotspotsScreen.kt`, `SettingsPrivacyScreen.kt`, `OfflineSnapshotCache.kt`, `UserPreferences.kt`, `TripTrackingForegroundService.kt`, `MainActivity.kt`):

- **Already in Phase A (excluded from bonus candidates):**
  - Planner autocomplete, GPS **Nearest** station quick-pick (`/api/stations/nearby`), up to 3 unlabelled `recentSearches` chips + `POPULAR_ROUTES`, swap (`triggerHapticClick`), `date`/`time`/`Now`/Dep-Arr, `TicketMode`/`WalkPace`/`StylePreset`/`maxTransfers`/Pareto/Shadows/BoardingTips/`theta`/`missPenaltyMin`, `ResilienceChart`, `ItineraryRowCard` + `OverviewTimeline`, Earlier/Later paging, pull-to-refresh, sticky active-trip mini-card.
  - Connection Detail KPI cards, raw percentage badges (`20m+ Zugb.` / `60m+ FGR` at `>= 1%` without rule explanation, threshold status, or export), bottleneck warnings, `Track this trip`, What-if drawer (`+15m`, `+30m`, `Cancel leg`), `DB|Est` leg ledger, `BoardingPositionSuggestion`, `portionWarning`, inline `/api/trip` stop list, interactive transfer nodes (`isTier1Systemanschluss`, `likelyHoldMaxMin`, `platformWalkLabel`, `guidedCatchProb`, hub walk stepper), `CascadeSection`, `UnifiedHistograms`.
  - Trip Trajectory multi-leg tabs, cancel/diversion banners, `upstream`/`ridden`/`onward` stop lists, `LiveGpsOverlayPanel`, 1-line `TransferRiskAlert` (`fallbackSummary` text only) + `rtr_transfer_alerts` notification, `OFF_ROUTE` + Mode B train picker (`/api/departures`).
  - Hotspots list (`/api/bottlenecks?limit=50&auto_threshold=true`), umlaut-folded filter, 4-way sort.
  - Settings diagnostics (`/readyz`, `/api/health`), endpoint HTTPS policy, theme, default walk pace, boarding tips toggle, saved hub walks, redacted diagnostic logs, privacy/attributions (`DATA_LICENSES.md` / `NOTICE`).
  - Data layer: single `route_snapshot.json` overwrite, LRU-50 trips cache, single `bottlenecks_snapshot.json`, `stations_cache.json`.

---

## 3. Slot 1: On-Trip Disruption Resilience (12 Candidates)

| Rank | ID | Candidate Name | `V` | `M` | `D` | `E` | `P` | Total | DQ Audit | Decision |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`S1-01`** | **Live Missed-Connection Recovery Sheet & Hub Departure Board** | 5 | 5 | 5 | 4 | 5 | **4.85** | Pass (all 6) | **SELECTED WINNER (Slot 1)** |
| 2 | `S1-02` | Track-Change & Sudden-Cancellation Push Diff Alerts While Tracking | 5 | 5 | 5 | 4 | 4 | **4.70** | Pass (all 6) | **Deferred** |
| 3 | `S1-03` | Guided "Sprint vs. Wait" Platform Transfer Pacing Card (`TransferNode` + GPS ETA) | 4 | 5 | 5 | 4 | 5 | **4.55** | Pass (all 6) | **Deferred** |
| 4 | `S1-04` | On-Demand Hub Live Departure Board Drawer (`GET /api/departures`) | 4 | 4 | 5 | 5 | 5 | **4.50** | Pass (all 6) | **Deferred** |
| 5 | `S1-05` | "Continue From Next / Nearest Stop" One-Tap Bail-Out Reroute | 4 | 4 | 5 | 5 | 5 | **4.50** | Pass (all 6) | **Deferred** |
| 6 | `S1-06` | Earlier-Delayed Train Catch Opportunity Alert (`is_delayed_earlier_catch`) | 4 | 4 | 5 | 4 | 5 | **4.35** | Pass (all 6) | **Deferred** |
| 7 | `S1-07` | Alighting Stop Proximity Chime (`<= 1500m` / Final Approach Notification) | 4 | 5 | 4 | 4 | 4 | **4.20** | Pass (all 6) | **Deferred** |
| 8 | `S1-08` | Live What-If Escalation Sync ("Stress-Test +10m/+20m From Live NOW") | 4 | 3 | 5 | 4 | 5 | **4.15** | Pass (all 6) | **Deferred** |
| 9 | `S1-09` | Portion-Split & Coupling Checklist Banner (`portion_warning` / `portion_note`) | 3 | 3 | 5 | 5 | 5 | **4.00** | Pass (all 6) | **Deferred** |
| 10 | `S1-10` | Upstream Origin Delay Radar Mini-Strip on Tracked Leg | 3 | 3 | 5 | 5 | 5 | **4.00** | Pass (all 6) | **Deferred** |
| — | `S1-11` | Background Geofence Auto-Tracking at Home/Work Stations | 4 | 5 | 4 | 2 | 1 | **3.45** | **FAIL (`DQ-3`)** | **Rejected (Disqualified)** |
| — | `S1-12` | Live Coach Occupancy & Seat Map Guidance (`Wagenreihung`) | 4 | 4 | 1 | 2 | 5 | **3.25** | **FAIL (`DQ-2`, `DQ-6`)** | **Rejected (Disqualified)** |

### Candidate Notes (Slot 1)

- **`S1-01` Live Missed-Connection Recovery Sheet & Hub Departure Board (`4.85`, Winner):**  
  Phase A only shows a plain 1-line `fallbackSummary` text string in `TransferRiskAlert` (`TripTrajectoryScreen.kt`) and static fallback rows on `ConnectionDetailScreen`. `S1-01` adds an interactive **Recovery Sheet** accessible from `TransferRiskAlert` ("Explore Recovery Options"), any `TransferNode` in `ConnectionDetail`, or a dedicated **"Missed / Need Alternative"** action bar inside `TripTrajectory`. It fuses two real server sources: (a) the itinerary's server-computed `TransferNode.fallbacks` / `originCancelFallbacks` (`FallbackOption` with `nextTripId`, `nextRouteShort`, `nextEffDepMin`, `laterThanPlanMin`, `jointProb`, `isRecoveryFallback`, `isCrowdedFallback`, `fallbackLegs`), and (b) live `GET /api/departures?station=<hub_id>&window_min=120` at that transfer hub (showing real `track`, `trackChanged`, `liveCanceled`, `depDelayMin`, `terminusName`). Users can **inspect any fallback/departure leg directly via `/api/trip`**, **re-plan from that hub to final destination**, or **switch active tracking to the recovery train** in one tap. Zero fake fields, zero backend changes.
- **`S1-02` Track-Change & Sudden-Cancellation Push Diff Alerts (`4.70`, Deferred):** Diffs consecutive `TripTrajectoryResponse` polls on `pinnedTrip` to notify on `trackChanged` or `liveCanceled`. High value; deferred in favor of `S1-01`'s actionable recovery flow (can compose cleanly after M4).
- **`S1-03` Guided "Sprint vs. Wait" Platform Transfer Pacing Card (`4.55`, Deferred):** Combines `TransferNode.likelyHoldMaxMin`, `floorWalkMin`, `platformWalkLabel`, `boardingSuggestion`, and on-device GPS ETA within 3 km of a transfer stop. Deferred to avoid overloading `LiveGpsOverlayPanel` while keeping `S1-01` focused on actual missed connections.
- **`S1-04` On-Demand Hub Live Departure Board Drawer (`4.50`, Deferred):** Standalone `/api/departures` browser from Planner/Hotspots; partially covered inside `S1-01`'s transfer-hub context where disruption need is highest.
- **`S1-05` "Continue From Next / Nearest Stop" One-Tap Bail-Out Reroute (`4.50`, Deferred):** Sets `from` = `nextStopName`/nearest station and `to` = pinned destination directly from `TripTrajectory`. Useful, though narrower than `S1-01`'s pre-ranked fallback + live departures sheet.
- **`S1-06` Earlier-Delayed Train Catch Opportunity Alert (`4.35`, Deferred):** Highlights `isDelayedEarlierCatch` flags on `LegInfo`/`FallbackOption`. Too situational for Slot 1 primary winner.
- **`S1-07` Alighting Stop Proximity Chime (`4.20`, Deferred):** Fires local notification/vibration at `remainingDistanceM <= 1500m` to destination stop. Helpful, lower disruption leverage than missed-transfer recovery.
- **`S1-08` Live What-If Escalation Sync (`4.15`, Deferred):** One-tap `+10m`/`+20m` stress-test anchored to current live delay and `cascadeScenarios`.
- **`S1-09` Portion-Split & Coupling Checklist Banner (`4.00`, Deferred):** Interactive acknowledgment banner for `portionWarning` / `portionNote` on Flügelzüge.
- **`S1-10` Upstream Origin Delay Radar Mini-Strip (`4.00`, Deferred):** Summarizes delay accumulation across `TripStopSegment.UPSTREAM` before boarding.
- **`S1-11` Background Geofence Auto-Tracking (`3.45`, Rejected `DQ-3`):** Requires `ACCESS_BACKGROUND_LOCATION`. Auto-rejected.
- **`S1-12` Live Coach Occupancy & Seat Map Guidance (`3.25`, Rejected `DQ-2`, `DQ-6`):** Requires unavailable `Wagenreihung`/occupancy telemetry or fabricated coach counts. Auto-rejected.

---

## 4. Slot 2: Commute & Quick-Access Ergonomics (12 Candidates)

| Rank | ID | Candidate Name | `V` | `M` | `D` | `E` | `P` | Total | DQ Audit | Decision |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`S2-01`** | **Saved Commute Corridors, Return Toggle & Dynamic Android App Shortcuts** | 5 | 5 | 5 | 4 | 5 | **4.85** | Pass (all 6) | **SELECTED WINNER (Slot 2)** |
| 2 | `S2-02` | Time-of-Day Morning/Evening Corridor Auto-Highlight (Local Clock) | 4 | 4 | 5 | 5 | 5 | **4.50** | Pass (all 6) | **Deferred** |
| 3 | `S2-03` | Companion Plan Share Card & `rtr://` Route Deep-Link (`Intent.ACTION_SEND`) | 4 | 4 | 5 | 5 | 5 | **4.50** | Pass (all 6) | **Deferred** |
| 4 | `S2-04` | Favorite Stations Pin Strip in Autocomplete (Up to 5 Hubs) | 4 | 3 | 5 | 5 | 5 | **4.30** | Pass (all 6) | **Deferred** |
| 5 | `S2-05` | Android Home-Screen Glance/AppWidget for Pinned Trip / Top Corridor | 4 | 5 | 5 | 3 | 4 | **4.25** | Pass (all 6) | **Deferred** |
| 6 | `S2-06` | One-Handed Client-Side Results Filter & Sort Bottom Sheet | 4 | 3 | 5 | 4 | 5 | **4.15** | Pass (all 6) | **Deferred** |
| 7 | `S2-07` | Side-by-Side Two-Itinerary Trade-Off Comparison Sheet | 4 | 3 | 5 | 4 | 5 | **4.15** | Pass (all 6) | **Deferred** |
| 8 | `S2-08` | Quick "Plan Return Trip" Floating Action on Connection Detail | 3 | 3 | 5 | 5 | 5 | **4.00** | Pass (all 6) | **Deferred** |
| 9 | `S2-09` | One-Tap Hub Walk Preset Prompt (`Standard` vs `+3m Careful`) on Pinning | 3 | 3 | 5 | 5 | 5 | **4.00** | Pass (all 6) | **Deferred** |
| 10 | `S2-10` | Static App-Icon Shortcut for "GPS Nearest Station Departures" | 3 | 4 | 5 | 4 | 4 | **3.90** | Pass (all 6) | **Deferred** |
| — | `S2-11` | DB Navigator QR Ticket Import & Automatic `TicketMode` Sync | 5 | 5 | 1 | 1 | 4 | **3.45** | **FAIL (`DQ-2`)** | **Rejected (Disqualified)** |
| — | `S2-12` | Passive Background-GPS Home/Work Commute Pattern Learner | 3 | 4 | 4 | 2 | 1 | **2.95** | **FAIL (`DQ-3`, `DQ-4`)** | **Rejected (Disqualified)** |

### Candidate Notes (Slot 2)

- **`S2-01` Saved Commute Corridors, Return Toggle & Dynamic Android App Shortcuts (`4.85`, Winner):**  
  Phase A only persists one flat `lastSearch` and 3 unlabelled `(from, to)` pairs inside `recentSearches` with zero preferred settings or OS integration. `S2-01` lets daily commuters save up to 6 **Named Commute Corridors** (e.g., `"Home ↔ Work"`, `"Uni"`, custom label, `from`, `to`, preferred `TicketMode`, `WalkPace`, `StylePreset`, `maxTransfers`) in `UserPreferences` (`DataStore`). On `PlannerScreen`, saved corridors render as a compact 1-tap horizontal strip with a **"⇄ Reverse" chip** (swaps `from`/`to` and queries immediately) and a **"Save this commute"** toggle right in the search header. Simultaneously, `androidApp` syncs the top saved corridors (max 4, reserving 1 slot if a live `pinnedTrip` exists) to **Android Dynamic App Shortcuts** via native `ShortcutManager` (`minSdk = 26`, zero extra dependencies) and handles launcher/deep-link intent extras (`EXTRA_CORRIDOR_ID` / `rtr://corridor?id=...`) in `MainActivity.onCreate`/`onNewIntent` so long-pressing the launcher icon jumps straight into a live search for that corridor (or resumes the active pinned trip). Zero background location, zero network overhead when idle.
- **`S2-02` Time-of-Day Morning/Evening Corridor Auto-Highlight (`4.50`, Deferred):** Uses local wall clock (`< 12:00` vs `>= 12:00`) to highlight outbound vs return corridor. Easy future enhancement atop `S2-01`'s corridor model.
- **`S2-03` Companion Plan Share Card & `rtr://` Deep-Link (`4.50`, Deferred):** Shares a planned itinerary summary to companions via `Intent.ACTION_SEND`. Deferred so Slot 2 targets recurring commute launch speed, while Slot 3's winner handles Android `Intent.ACTION_SEND` for delay evidence claims.
- **`S2-04` Favorite Stations Pin Strip (`4.30`, Deferred):** Pins up to 5 favorite stations in autocomplete; partially superseded by saving full corridors in `S2-01`.
- **`S2-05` Android Home-Screen Glance/AppWidget (`4.25`, Deferred):** Requires adding Glance dependencies and managing `AppWidgetProvider` refresh/serialization budgets (`E=3`); `S2-01` Dynamic App Shortcuts deliver faster 1-tap launch with smaller blast radius.
- **`S2-06` One-Handed Client-Side Results Filter & Sort Sheet (`4.15`, Deferred):** Local filter (`Direct only`, `>= 85% on-time 15m`, `Sort by P90`).
- **`S2-07` Side-by-Side Two-Itinerary Comparison Sheet (`4.15`, Deferred):** Compares two `ItineraryRowCard` options in a modal table.
- **`S2-08` Quick "Plan Return Trip" Floating Action (`4.00`, Deferred):** One-off swap + `+60m` button on `ConnectionDetail`; less durable than `S2-01`'s saved corridor reverse action.
- **`S2-09` One-Tap Hub Walk Preset Prompt on Pinning (`4.00`, Deferred):** Quick `+3m` override prompt when tracking begins.
- **`S2-10` Static App-Icon Shortcut for GPS Nearest Departures (`3.90`, Deferred):** Single static shortcut; `S2-01` provides dynamic user-personalized corridors instead.
- **`S2-11` DB Navigator QR Ticket Import (`3.45`, Rejected `DQ-2`):** Requires proprietary DB ticket barcode keys / unavailable wallet API. Auto-rejected.
- **`S2-12` Passive Background-GPS Commute Learner (`2.95`, Rejected `DQ-3`, `DQ-4`):** Requires `ACCESS_BACKGROUND_LOCATION` and persistent GPS history logging. Auto-rejected.

---

## 5. Slot 3: Offline / Passenger-Rights / Situational Clarity (12 Candidates)

| Rank | ID | Candidate Name | `V` | `M` | `D` | `E` | `P` | Total | DQ Audit | Decision |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`S3-01`** | **Passenger-Rights (`Zugbindung` & `Fahrgastrechte`) Advisor, Offline Evidence Locker & Share Export** | 5 | 4 | 5 | 5 | 5 | **4.80** | Pass (all 6) | **SELECTED WINNER (Slot 3)** |
| 2 | `S3-02` | Calendar Event (`.ics` / `CalendarContract`) Journey Export Intent | 4 | 5 | 5 | 4 | 5 | **4.55** | Pass (all 6) | **Deferred** |
| 3 | `S3-03` | Multi-Corridor Offline Route Briefcase (LRU-10 Keyed Route Store) | 4 | 4 | 5 | 4 | 5 | **4.35** | Pass (all 6) | **Deferred** |
| 4 | `S3-04` | Plain-Language Probabilistic Risk Explainer ("Why This Route Wins") | 4 | 3 | 5 | 5 | 5 | **4.30** | Pass (all 6) | **Deferred** |
| 5 | `S3-05` | TalkBack Chart & Arrival-Density Semantic Audio/Text Summaries | 3 | 5 | 5 | 4 | 5 | **4.25** | Pass (all 6) | **Deferred** |
| 6 | `S3-06` | Transfer-Hub Fragility Mini-Heatmap Strip on `ItineraryRowCard` | 4 | 3 | 5 | 4 | 5 | **4.15** | Pass (all 6) | **Deferred** |
| 7 | `S3-07` | Device-Only Personal Reliability Journal (Observed Trip History) | 3 | 4 | 5 | 4 | 5 | **4.05** | Pass (all 6) | **Deferred** |
| 8 | `S3-08` | Telemetry-Gap & Forecast-Window Blind-Spot Clarity Drawer | 3 | 3 | 5 | 5 | 5 | **4.00** | Pass (all 6) | **Deferred** |
| 9 | `S3-09` | In-App `DE` / `EN` Language Switch & German Rail Glossary | 3 | 3 | 5 | 4 | 5 | **3.85** | Pass (all 6) | **Deferred** |
| 10 | `S3-10` | Pre-Seeded Offline Top-Hub Station Directory from `/api/bottlenecks` | 3 | 3 | 4 | 5 | 5 | **3.80** | Pass (all 6) | **Deferred** |
| — | `S3-11` | Geographic Map Track Polyline Using GTFS `shapes.txt` | 3 | 4 | 1 | 2 | 4 | **2.80** | **FAIL (`DQ-2`)** | **Rejected (Disqualified)** |
| — | `S3-12` | Automated DB Online Compensation Claim Auto-Submission | 4 | 4 | 1 | 1 | 1 | **2.50** | **FAIL (`DQ-2`, `DQ-4`)** | **Rejected (Disqualified)** |

### Candidate Notes (Slot 3)

- **`S3-01` Passenger-Rights (`Zugbindung` & `Fahrgastrechte`) Advisor, Offline Evidence Locker & Share Export (`4.80`, Winner):**  
  `web-app/` and Phase A only render raw `probZugbindungLifted20m` and `probFahrgastrechte60m` numbers (`ConnectionDetailScreen.kt:508-527`) with no explanation of what triggers statutory rights *right now*, no distinction between *Sparpreis* (`TicketMode.SAVINGS`) vs *Flexpreis*, and no way to preserve delay proof once live feeds rotate. `S3-01` adds:  
  1. **Deterministic Passenger-Rights Evaluator (`shared-domain`)** driven strictly by existing server fields (`TicketMode`, `scheduledArrMin`, `effectiveArrMin`, `expectedArrMin`, `liveDelayMin`/`liveArrDelayMin`, `liveCanceled`/`isCanceled`, `probZugbindungLifted20m`, `probFahrgastrechte60m`, `probNoMissedTransfer`): classifies live/projected status into clear situational tiers — **Zugbindung Lifted Now** (`liveCanceled`, missed connection, or projected/effective destination delay `>= 20 min` on `SAVINGS`), **Likely Zugbindung Lift** (`probZugbindungLifted20m >= 0.35`), **25% Fare Refund Tier (`>= 60 min`)**, and **50% Fare Refund Tier (`>= 120 min`)**, paired with a clear non-legal-advice informational notice.  
  2. **Offline Delay Evidence Locker (`shared-data`, Okio JSON LRU-25):** When a user taps **"Save delay proof"** on `ConnectionDetail`/`TripTrajectory` (or automatically snapshots when an actively tracked `pinnedTrip` records `>= 20 min` delay or `liveCanceled == true`), stores an immutable timestamped receipt (`EvidenceRecord`: route, date, leg train numbers, scheduled vs live/expected times, feed timestamp, telemetry source, platform/cancel status — **zero GPS data**). Receipts remain viewable offline inside a **"Saved Delay Evidence"** sheet (accessible from `SettingsPrivacyScreen` & `ConnectionDetail`/`TripTrajectory`).  
  3. **Android Share Export (`Intent.ACTION_SEND`):** One-tap export of a clean plain-text delay evidence summary (for DB Servicecenter / travel expense / agency reimbursement) via native Android Share Sheet, usable online or offline.
- **`S3-02` Calendar Event Export Intent (`4.55`, Deferred):** Generates Android `CalendarContract.Events` insert intent without `WRITE_CALENDAR` permission. Clean mobile feature, lower disruption impact than `S3-01`.
- **`S3-03` Multi-Corridor Offline Route Briefcase (`4.35`, Deferred):** LRU-10 route snapshots with staleness badges; Phase A's active snapshot + LRU-50 trip cache already covers immediate single-route tunnel loss, whereas `S3-01` solves both offline evidence preservation and passenger-rights clarity.
- **`S3-04` Plain-Language Probabilistic Risk Explainer (`4.30`, Deferred):** Translates `CVaR90`/`FSD`/miss probability into 3 English prose bullets.
- **`S3-05` TalkBack Chart & Density Audio/Text Summaries (`4.25`, Deferred):** Accessibility semantic descriptions for Canvas charts.
- **`S3-06` Transfer-Hub Fragility Mini-Heatmap Strip (`4.15`, Deferred):** Inline per-transfer buffer severity strip on `ItineraryRowCard`.
- **`S3-07` Device-Only Personal Reliability Journal (`4.05`, Deferred):** Stores every completed trip locally; narrower commuter utility than `S3-01`'s targeted compensation/Zugbindung evidence locker.
- **`S3-08` Telemetry-Gap & Forecast-Window Blind-Spot Drawer (`4.00`, Deferred):** Explains `isTelemetryMissing` and `forecastStatus == CLOSED`.
- **`S3-09` In-App `DE` / `EN` Toggle & Rail Glossary (`3.85`, Deferred):** Language toggle + glossary modal.
- **`S3-10` Pre-Seeded Offline Top-Hub Directory (`3.80`, Deferred):** Populates offline autocomplete from `/api/bottlenecks`.
- **`S3-11` Geographic Map Polyline via `shapes.txt` (`2.80`, Rejected `DQ-2`):** GTFS `shapes.txt` and map tile services are absent in `rtr`. Auto-rejected.
- **`S3-12` Automated DB Claim Auto-Submission (`2.50`, Rejected `DQ-2`, `DQ-4`):** No public DB submission API; uploading user GPS traces violates zero-GPS-upload rule. Auto-rejected.

---

## 6. Top 3 Selected Winners & M4 Execution Plan

| Slot | Winner ID | Feature | Weighted Score | New Gradle Deps? | Backend Edits? |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **1: On-Trip Disruption Resilience** | **`S1-01`** | **Live Missed-Connection Recovery Sheet & Hub Departure Board** | **4.85 / 5.00** | None | None (uses M1 `/api/departures`, `/api/trip`, `FallbackOption`) |
| **2: Commute & Quick-Access Ergonomics** | **`S2-01`** | **Saved Commute Corridors, Return Toggle & Dynamic Android App Shortcuts** | **4.85 / 5.00** | None (`ShortcutManager` built into API 26+) | None |
| **3: Offline / Passenger Rights / Clarity** | **`S3-01`** | **Passenger-Rights (`Zugbindung` & `Fahrgastrechte`) Advisor, Offline Evidence Locker & Share Export** | **4.80 / 5.00** | None (`Intent.ACTION_SEND` built into Android) | None |

### Architectural Scope & Exact Touched Modules (Zero `android.*` in `commonMain`)

1. **`S1-01` — Live Missed-Connection Recovery Sheet & Hub Departure Board**
   - **`shared-domain`:** Pure helper `TransferRecoveryMerge` mapping `TransferNode.fallbacks` / `originCancelFallbacks` + live `DeparturesResponse.departures` into ranked recovery choices (`RecoveryCandidate`: server-verified fallback vs live station departure, deduplicated by `tripId`, tagged with `laterThanPlanMin`, `jointProb`, `track`, `trackChanged`, `liveCanceled`, `depDelayMin`, `isCrowdedFallback`).
   - **`shared-ui`:**
     - `RtrAppController`: `openRecoverySheet(stationId, stationName, scheduledTransferDepMin, fallbacks)`, loads `GET /api/departures`, handles `inspectRecoveryTrip(tripId, date)` -> `/api/trip`, `rerouteFromRecoveryHub(stationName)` -> `/api/route`, and `switchActiveLegToRecovery(...)`.
     - `RecoverySheet.kt` (new modal bottom sheet) wired into `TripTrajectoryScreen` (on `TransferRiskAlert` CTA + "Missed / Reroute" button) and `ConnectionDetailScreen` (on `TransferNode` cards).
   - **Tests:** Domain unit tests for fallback+departure merge/dedup & cancellation prioritization; controller/network fixture test verifying `/api/departures` -> `/api/trip` drill-down; Compose UI + live AVD E2E test opening the recovery sheet from `ConnectionDetail`/`TripTrajectory` against live server `/api/departures`.

2. **`S2-01` — Saved Commute Corridors, Return Toggle & Dynamic Android App Shortcuts**
   - **`shared-data`:** Extend `UserPreferences` (`UserPreferences.kt`) with `savedCorridors: List<SavedCorridor>` (`id`, `label`, `fromName`, `toName`, `mode`, `walkPace`, `preset`, `maxTransfers`, max 6, atomic JSON persistence).
   - **`shared-ui`:**
     - `PlatformServices`: add `syncDynamicShortcuts(corridors: List<SavedCorridor>)` (no-op in common/test fakes, implemented in `androidApp`).
     - `RtrAppController`: `saveCurrentCorridor(label)`, `deleteCorridor(id)`, `launchCorridor(corridor, reverse: Boolean)` + startup deep-link dispatch `openCorridorById(id)`.
     - `PlannerScreen`: horizontal **Saved Commutes** strip with 1-tap search, **"⇄ Reverse"** pill, and **"Save"** chip when active search isn't yet pinned; management/delete affordance in `SettingsPrivacyScreen` or inline dialog.
   - **`androidApp`:**
     - `AndroidPlatformServices`: sync top corridors (max 4) via `android.content.pm.ShortcutManager` (`ShortcutInfo.Builder`) targeting `MainActivity` with `ACTION_VIEW` + `EXTRA_CORRIDOR_ID`.
     - `MainActivity`: handle `intent` in `onCreate` and `onNewIntent` (`launchMode="singleTop"` in `AndroidManifest.xml`) to trigger `controller.openCorridorById(...)`.
   - **Tests:** DataStore persistence round-trip test for `savedCorridors`; controller unit test for `saveCurrentCorridor`, `launchCorridor(reverse = true)`, and shortcut sync invocation; Compose UI test creating/reversing/deleting a corridor; AVD E2E test verifying saving a corridor, reverse-direction search against live server, and `ShortcutManager` shortcut launch via `adb shell am start` with `EXTRA_CORRIDOR_ID`.

3. **`S3-01` — Passenger-Rights (`Zugbindung` & `Fahrgastrechte`) Advisor, Offline Evidence Locker & Share Export**
   - **`shared-domain`:** Pure deterministic evaluator `PassengerRightsEvaluator.evaluate(itinerary, mode, trackedTrajectory?)` producing `PassengerRightsAssessment`:
     - `zugbindungStatus`: `LIFTED_NOW` / `LIKELY` / `RISK` / `NOT_APPLICABLE_FLEX` (strictly using `TicketMode`, `liveCanceled`, `effectiveArrMin - scheduledArrMin >= 20.0`, `expectedArrMin - scheduledArrMin >= 20.0`, `probZugbindungLifted20m`, missed transfer state)
     - `compensationTier`: `NONE` / `LIKELY_25_PCT` / `REFUND_25_PCT_60M` / `REFUND_50_PCT_120M` (`>= 60 min` vs `>= 120 min`, `probFahrgastrechte60m`)
     - `projectedDelayMin`, `reasons: List<String>`, `disclaimer` ("Informational summary based on EU/German rail statutory thresholds; non-binding.").
     - `DelayEvidenceRecord` model + plain-text claim formatter `formatEvidenceSummary(record)` (zero GPS fields).
   - **`shared-data`:** `OfflineSnapshotCache` atomic Okio store `evidence/` (LRU-25 `DelayEvidenceRecord` JSON files) so delay evidence survives feed rotation and offline tunnels.
   - **`shared-ui` + `androidApp`:**
     - `PlatformServices.sharePlainText(subject: String, text: String)` implemented via Android `Intent.ACTION_SEND` chooser in `AndroidPlatformServices` (no extra permissions).
     - `PassengerRightsCard` expandable advisor + **"Save delay proof"** & **"Share claim summary"** actions on `ConnectionDetailScreen` and `TripTrajectoryScreen`; auto-archive hook in `RtrAppController` when actively tracked `pinnedTrip` reaches `>= 20 min` delay or cancellation; **"Saved Delay Evidence (Offline)"** sheet in `SettingsPrivacyScreen`.
   - **Tests:** Exhaustive unit tests in `shared-domain` covering `SAVINGS` vs `FLEX`, `>=20m` Zugbindung, `>=60m` 25%, `>=120m` 50%, cancellation, and zero-GPS redaction in `formatEvidenceSummary`; Okio persistence test in `shared-data`; Compose UI test toggling advisor + saving/viewing offline evidence + verifying `sharePlainText` payload; AVD E2E test verifying saving & viewing an offline delay evidence record and invoking Share Export cleanly.

---

## 7. Complete Disposition Summary (All 36 Candidates)

- **Selected for Phase B (`M4` Implementation — 3 Winners):**
  - `S1-01` (**4.85**) — Live Missed-Connection Recovery Sheet & Hub Departure Board *(Slot 1)*
  - `S2-01` (**4.85**) — Saved Commute Corridors, Return Toggle & Dynamic Android App Shortcuts *(Slot 2)*
  - `S3-01` (**4.80**) — Passenger-Rights (`Zugbindung` & `Fahrgastrechte`) Advisor, Offline Evidence Locker & Share Export *(Slot 3)*
- **Deferred (27 Viable Candidates):**
  - Slot 1: `S1-02` (4.70), `S1-03` (4.55), `S1-04` (4.50), `S1-05` (4.50), `S1-06` (4.35), `S1-07` (4.20), `S1-08` (4.15), `S1-09` (4.00), `S1-10` (4.00)
  - Slot 2: `S2-02` (4.50), `S2-03` (4.50), `S2-04` (4.30), `S2-05` (4.25), `S2-06` (4.15), `S2-07` (4.15), `S2-08` (4.00), `S2-09` (4.00), `S2-10` (3.90)
  - Slot 3: `S3-02` (4.55), `S3-03` (4.35), `S3-04` (4.30), `S3-05` (4.25), `S3-06` (4.15), `S3-07` (4.05), `S3-08` (4.00), `S3-09` (3.85), `S3-10` (3.80)
- **Rejected — Disqualified (6 Hard-Disqualifier Traps Caught):**
  - `S1-11` (`DQ-3`: `ACCESS_BACKGROUND_LOCATION`)
  - `S1-12` (`DQ-2`, `DQ-6`: unavailable coach occupancy / fabricated `Wagenreihung`)
  - `S2-11` (`DQ-2`: unavailable DB Navigator ticket API)
  - `S2-12` (`DQ-3`, `DQ-4`: background location + GPS pattern logging)
  - `S3-11` (`DQ-2`: missing GTFS `shapes.txt` & commercial map tiles)
  - `S3-12` (`DQ-2`, `DQ-4`: unavailable DB claim submission API + GPS trace upload)
