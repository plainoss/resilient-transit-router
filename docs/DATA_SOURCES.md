# German & European Rail Data Sources Survey

Engineering notes summarizing evaluated static, real-time, station-infrastructure, and coach-formation data sources for `resilient-transit-router` (as observed in **December 2026**). For license obligations and redistribution rules, see [`DATA_LICENSES.md`](../DATA_LICENSES.md).

> **Disclaimer:** Observations, coverage benchmarks, and third-party API terms reflect point-in-time checks from December 2026 and are not formal legal advice. Verify current upstream terms, schemas, and availability before production or commercial use.

---

## 1. Static Timetables, Station Master Data & Infrastructure

| Source | Format / Access | License | Key Observations |
| :--- | :--- | :--- | :--- |
| **`DELFI-Timetable GTFS`** (`delfi_static.zip`) | ~637 MB zip / ~5.6 GB unzipped (`5 downloads/week` quota) | **CC BY 4.0** (DELFI e.V.) | Full DE schedule + `pathways.txt` (23.8 MB; `0` rows with `length > 0` at Stuttgart/Mannheim), `transfers.txt` (59.5 MB), `shapes.txt` (329 MB; `100%` of DB FV rail trips have `shape_id`). Only **`35.51%`** (`58,918/165,930`) of DB FV `stop_times.txt` have `platform_code` (Hamburg, Köln, Leipzig, Hannover, Nürnberg empty in the `2026-12-19` export). FV `trip_short_name`: **`95.16%`** (`4,678/4,916`; `ICE/IC/EC/ECE/NJ/EN/THA` `100%`, `FLX` `0/238`). Regional rail (`RE/RB/S`): `100%` numeric. |
| **`gtfs.de`** (`fv_free.zip`, `rv_free.zip`) | Public split GTFS zips | **CC BY 4.0** | Free, no download quota. Omits `platform_code`, `trip_short_name`, `transfers.txt`, and `pathways.txt`. Incompatible `trip_id` namespace with `DELFI-RT` — do not mix static and RT across them (pair `gtfs.de` with `realtime.gtfs.de`, and `DELFI-Timetable GTFS` with Mobilithek `DELFI-RT`). |
| **`DB InfraGO OpenStation NeTEx`** (Mobilithek [`879076212433727488`](https://mobilithek.info/offers/879076212433727488)) | 297 MB XML snapshot (bulk / pull) | **CC0** | Snapshot `2026-12-23T02:19Z`: `5,664` `StopPlace`, `5,715` `EVA`, `5,959` `RIL`/DS100, `9,593` `railIslandPlatform`, `12,226/12,226` `railPlatform` entries with `<PlateCode>` and `<ParentQuayRef>` (`12,178` with `<Length>`), `66,240` `SitePathLink`s, lifts/stairs/escalators. **`0`** `BoardingPosition`, **`0`** named sectors `A–G` (all `647` `railPlatformSector` entries are `quay:platformHeight` segments only), **`0`** track polygons/lines. Useful for platform-island grouping & transfer graphs, not coach order. |
| **`Bahn-Vorhersage: Gesammelte Stationsdaten`** (Mobilithek [`940263406913355776`](https://mobilithek.info/offers/940263406913355776)) | `stations.parquet` (529 KB), `stops.parquet` (878 KB), public | **ODbL v1.0** | `stops.parquet` (`41,371` rows, `12,356/12,356` parent join) has `16,767` non-empty `platform_code` values, including hubs missing in DELFI (Hamburg `34/39`, Köln `37/39`, Leipzig `31/34`, Stuttgart `31/34`, Nürnberg `45/48`, Hannover `37/39`) and static sub-platform labels (e.g., `1A`, `4 A-C`, `8 D-F`, `12 A-C`). |
| **`Infrastrukturdaten DB InfraGO`** (Mobilithek [`922109165921083392`](https://mobilithek.info/offers/922109165921083392)) | `Infrastrukturdaten.csv.zip` (34 MB) / `.gpkg.zip` (22.4 MB) | **CC BY 4.0** | `M1 Betriebsstellen.csv` (DS100, coordinates; no EVA/sectors) and `M1 Streckennetz.csv` (WGS84 track `LINESTRING`s). |
| **`trainline-eu/stations`** (`stations.csv`) | Public CSV (`data/cross_border_stations.json` derivative) | **ODbL v1.0** | `uic` and `db_id` are distinct columns and diverge at major hubs (e.g., Berlin Hbf `uic=8065969` vs `db_id=8011160`; Frankfurt Hbf `uic=8011068` vs `db_id=8000105`). Always use **`db_id`** for DB API / EVA lookups. City rows (`is_city=t`) carry `flixbus_id`. |
| **`DELFI ZHV`** (Mobilithek [`631185048592105472`](https://mobilithek.info/offers/631185048592105472)) | XML, public | **CC BY 4.0** | Nationwide stop directory (`DHID`/`IFOPT`, coordinates); no coach formations. |
| **`DB StaDa`** (DB API Marketplace `stada`) | REST JSON (`10 req/s`) | Free (`Free4All`) | Station master data; largely overlaps OpenStation and ZHV. |
| **`MobiData BW Barrierefreiheit`** (Mobilithek [`-4548699958676863876`](https://mobilithek.info/offers/-4548699958676863876)) | CSV / ZIP, public | **DL-DE-BY-2.0** | Regional scope (1,087 BW + 12 DB-CH stations); includes `BFRK_Bahnsteigelement.csv` (static platform sections). |
| **`DB RIS::Stations`** ([`ris-stations`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/ris-stations)) | REST JSON (DB API Marketplace) | Commercial (`Testzugang` 2 mo, then paid `Paket XS`–`XL`) | Largely overlaps OpenStation/StaDa/ZHV. Unique additions: **named platform sectors (`A–G`, meter bounds)** and **authoritative `UMSTEIGB` minimum transfer times**. |
| **`EFZ HRDF`** (`UMSTEIGB`, `METABHF`) | Proprietary clearinghouse (DB Systel / InfraGO) | Proprietary | Master source behind DB Navigator, `RIS::Stations`, and DELFI MUZs. Not redistributed raw; public figures inform [`data/transfer_times.json`](../data/transfer_times.json). |
| **`OpenStreetMap`** (Geofabrik `.osm.pbf`) | Offline extract preferred (Overpass rate-limits) | **ODbL v1.0** | `railway=buffer_stop`, `steps`, `conveying=*` (escalators), `elevator`, `Ne 5` (*Haltetafel* + `:caption`), partial `railway:platform:section`, and OpenRailwayMap track attributes. |

*(Legacy DB `Stationsdaten`/`Bahnsteigdaten` CSVs on `data.deutschebahn.com` were deprecated in March 2024.)*

---

## 2. Live Real-Time Feeds (Delays, Cancellations, Platform Swaps)

### Point-in-Time Benchmark — DB `ICE` (`N=229`, 26 major hubs, Dec 23, 2026 `19:00–20:30 CET`)

Measured against a one-off Dec 23 DB IRIS evaluation baseline (not ingested or scraped by this repo; `6` cancellations, `14` platform changes, `3` fresh `<5m` delay jumps). Results reflect a single evening snapshot window and will vary over time as volunteer and operator feeds evolve.

| Source | Format / License | Feed Age & Precision | Cov (any) | Cov (delay) | MAE | Cancels | Plat Chg | Fresh `<5m` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| **`has-a.name` SIRI ET** *(Transitous)* | SIRI ET / **CC BY 4.0** | `53.5 s`, `:00` only, no `RecordedAtTime` | **100.0%** | **94.8%** | **0.134 m** | 5/6 tag (`6/6` w/ `noBoarding`) | **14/14** | 2/3 |
| **`gtfs.spline.de` OpenBoards SIRI ET** | SIRI ET / **DB Web Bahnhofstafel Terms (non-comm.)** | **4.0 s**, `64.3%` sub-min | 96.1%\* | **94.8%** | **0.133 m** | 0/6 tag (`noBoarding`/`noAlighting`) | 0/14 | **3/3** |
| **`realtime.gtfs.de/realtime-free.pb`** | GTFS-RT / **CC BY-SA 4.0** | `31.0 s`, delays + `SKIPPED` only, `0` `vehicle` entities | 65.5% | 45.4% | 2.90 m | 5/6 (`SKIPPED`) | 0/14 | 0/3 |
| **`germany.motis-project.org/gtfsrt`** | GTFS-RT / **CC BY-SA 4.0** | `8.7 s` (`135k` TUs) | 1.7% | 0.0% | n/a | 0/6 | 0/14 | 0/3 |
| **Mobilithek `DELFI-RT`** (`858688352316981248`) | GTFS-RT / **CC BY-SA 4.0** (mTLS) | `60–101 s` | 0.0% | 0.0% | n/a | 0/6 | 0/14 | 0/3 |
| **Mobilithek `DELFI SIRI Bahndaten`** (`832259263033151488`) | SIRI ET / **CC BY-SA 4.0** | live (40.5 MB mirror) | 0.0% | 0.0% | n/a | 0/6 | 0/14 | 0/3 |
| **`DELFI ServiceAlerts`** (`747118037921857536`) | GTFS-RT SA / **CC BY-SA 4.0** | live (Alerts feed; `0` TUs) | `0` ICE alerts | n/a | n/a | 0 | n/a | n/a |

*\*All 9 `spline` misses carried `hi="1"` (alighting-only) in IRIS. `has-a.name` is **IPv6-only (`AAAA`)**, HTTP-only, and transferred in `7.25 s` TTFB / `21.2 s` total gzipped in that check. Non-ICE long-distance (`IC/EC/ECE/RJ/NJ/TGV/FLX`): `has-a.name` achieved `100%` coverage (`MAE 0.00–0.08 m`, `4/4` platform changes/cancels) in the same snapshot. Public `DELFI-RT` primarily covers regional/local transit (`SPNV`/`ÖPNV`).*

### DB API Marketplace & Other Official / Community Feeds

| Source | Access / Terms (Dec 2026 observation) | Notes |
| :--- | :--- | :--- |
| **`DB OpenBoards`** ([`open-boards`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/open-boards)) | Free non-commercial tier (`10 req/s` burst); **Web Bahnhofstafel Terms** (summarized Dec 2026: restrict commercial use, redistribution, and certain automated extraction without written DB consent — verify exact API scope in upstream terms) | Per-station `POST /departures` & `/arrivals` (`open-boards/v1`). Returns sub-minute delays, live + scheduled `platform` & IFOPT, `category`/`journeyNumber`, `travelsWith` (*Flügelzüge*), `vehicleSequenceAvailable` bool, and disruption notes/attributes. No coach order or sector lists; `via` has no downstream predicted times; `/departures` omits `hi=1` alighting-only calls. **Set-cover analysis (`fv_free.zip` / `rv_free.zip`, Dec 2026):** `40` hubs cover `100%` of LD trip presence (`638` for all LD stop calls); full RV stop coverage requires a bulk feed (`8,072` stations). Currently stubbed behind `GatedPayload<T>` — not active in `bins/rtr`. |
| **`openboards.bahnvorhersage.de:1883`** | MQTT (credentials on request, no TLS); **Web Bahnhofstafel Terms** | Near-1:1 Brotli OpenBoards passthrough for long-distance rail (`1/5/15 min` adaptive interval, ~8 h ahead). |
| **`DB RIS::GTFS` (`gtfs-datenstroeme`)** ([`ris-gtfs`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/ris-gtfs)) | Onboarding via `ris-gtfs@deutschebahn.com` | Official DB Fernverkehr + DB Regio GTFS + GTFS-RT (`20 s` refresh, ETag). Companion stream: **RiFahrt** (RabbitMQ / Protobuf). |
| **`DB RIS::Journeys`** ([`ris-journeys-netz`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/ris-journeys-netz), [`ris-journeys-transporteure`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/ris-journeys-transporteure)) | Paid tiers (`Paket XS`–`XL`, price on request); `ris-api@deutschebahn.com` | Also referenced by Mobilithek [`932068795128438784`](https://mobilithek.info/offers/932068795128438784) (*Mobilitätsdaten DB Fernverkehr AG*). Provides `GET /find`, `GET /{journeyID}`, and `POST /batch` (up to 500). |
| **`DB RIS::Boards` / `Connections` / `Disruptions`** | Paid / restricted (`Transporteure` variants limited to DB sales partners) | Marketplace slugs: `ris-boards-{netz,transporteure}`, `ris-connections-{netz,transporteure}`, `ris-disruptions-transporteure`. |
| **`DB Timetables` (`timetables/v1`)** | Deprecated / removed from catalog | Superseded by `OpenBoards`. |
| **`DB Baufplo API V2`** | Free tier (`50 req/min`, approval required) | Construction schedules. |
| **`strecken-info.de/api/map`** | Undocumented web endpoint | Disabled in greenfield v2. |
| **DWD CDC / Bright Sky** | **GeoNutzV / CC BY 4.0** | Retired optional weather connector. |

---

## 3. Coach Formation (*Wagenstandsanzeige*), Platform Sectors & Boarding Position

- **No open, redistribution-safe live *Wagenreihung* API exists in Germany** (nor on Mobilithek; `realtime-free.pb` contains `0` `vehicle` entities).
- **Official source:** **`DB RIS::Transports`** ([`ris-transports`](https://developers.deutschebahn.com/db-api-marketplace/apis/product/ris-transports)) — coach order, UIC IDs, wagon numbers, class, amenities, split/join groups, sectors, and occupancy. Access is restricted to **EVUs (licensed railway undertakings)** and vetted third parties acting verifiably on their behalf under bilateral contracts.
- **Unofficial sources:** `bahn.de`'s internal web endpoints are undocumented, ToS-restricted, and bot-protected; this repository does not scrape or proxy them. Libraries such as `Travel::Status::DE::DBRIS` wrap those consumer endpoints rather than the Marketplace RIS APIs.
- **Outbound deep-link option:** `bahn.expert` (closed-source / issues-only on GitHub, no SLA or public API) accepts `https://bahn.expert/details/<TRAIN_NAME>/<YYMMDD>` (no stop name or hash required; verify behavior on ambiguous train categories). `bahn.de` does not expose a direct public *Wagenreihung* deep-link from `(train number, stop, date)`.
- **Open benchmark (Switzerland only):** **`opentransportdata.swiss` Train Formation v2** (`/formation/v2/formations_{stop_based,vehicle_based,full}`, free Bearer token, open with attribution) — suitable for prototyping a `FormationProvider` trait (`OpenPayload` for CH / `GatedPayload` for future licensed DE).
- **Static transfer-position guidance (open DE alternative):** Combining OSM (`railway=buffer_stop`, `steps`, `conveying=*`, `elevator`, `Ne 5` stopping boards, partial `railway:platform:section`) with `OpenStation NeTEx` platform-island groupings, typical fleet lengths, and curated *Kopfbahnhof* reversals yields reliable **`front / middle / back`** transfer-walk tips — **without** claiming exact coach numbers or live reversed formations.

---

## 4. Historical Training Archives

| Source | Size / Coverage | License | Notes |
| :--- | :--- | :--- | :--- |
| **`Bahn-Vorhersage` parsed archives** (Mobilithek [`938616012299546624`](https://mobilithek.info/offers/938616012299546624)) | `2021–2025.tar` (`1.8`–`20.6 GB`; `2024`+`2025` = `40.53 GB`, `728` Parquet files) | **ODbL v1.0** | Includes `update_timestamp`, `is_final`, `message_codes`, and `platform_id_real`. Review Share-Alike obligations before publishing derived weights. |
| **`Bahn-Vorhersage` raw archives** (Mobilithek [`938859748233478144`](https://mobilithek.info/offers/938859748233478144), [`938849406229053440`](https://mobilithek.info/offers/938849406229053440)) | `2021–2024.tar` (`2.5–25.5 GB`) | **ODbL v1.0** | Raw realtime and timetable dumps; requires provider approval on Mobilithek. |
| **`piebro/deutsche-bahn-data`** (Hugging Face) | Monthly Parquets (`data-2026-11.parquet` = `14.42M` rows) | **CC BY 4.0** | Used for initial Empirical-Bayes priors, `hub_platforms.json` swap rates, and `systemanschluss_holds.json`. |

---

## 5. Deep-Links & EU Open-Feed Tiers

- **Ticketing deep-links (web):** Standard prefill links are feasible for **DB** (`bahn.de/buchung/fahrplan/suche#...` with IBNR-encoded `soid`/`zoid`), **FlixTrain/FlixBus** (`shop.flixbus.de/search` using `flixbus_id` from `stations.csv` city rows — `FLX10/20/30` are not sold on `bahn.de`), **NS**, and **SBB**. Integrated in-app ticket checkout requires B2B reseller contracts (e.g., Distribusion, Trainline Partner Solutions, Omio B2B, or DB OSDM accreditation) and EU Reg. 2021/782 Art. 12 compliance.
- **EU open-feed tiers (future expansion):**
  - **Tier 1 (open):** DE (`DELFI`/`gtfs.de`), CH (`opentransportdata.swiss`), AT (`ÖBB`/`VAO`), NL (`NS`/`OVapi`), NO (`Entur` NeTEx + SIRI-ET), SE (`Trafiklab`), DK (`Rejseplanen`), UK (`Darwin`).
  - **Tier 2 (verify coverage/freshness):** FR (`SNCF`), BE (`NMBS`/`SNCB`), PL (`PKP`), CZ (`ČD`).
  - **Deferred (no open live GTFS-RT/archives):** IT (`Trenitalia`), ES (`Renfe`), `FlixBus`.
  - *(No open pan-EU coach-sequence feed exists beyond Switzerland.)*

---

## 6. Architecture & License Guardrails

- **Compile-time license isolation:** `crates/rtr-core/src/license.rs` separates `OpenPayload<T>` from `GatedPayload<T>` so commercial-restricted feeds (e.g., `OpenBoards`, or any future `RIS::Transports` integration) cannot leak into open datasets, cross-border stitching, or open releases. *(Note: `OpenLicense` currently has no `Cc0` variant — add one before ingesting `OpenStation NeTEx` directly into Rust.)*
- **Station ID discipline:** Always use `db_id` — not `uic` — from `stations.csv` when joining to DB APIs or EVA-keyed feeds.
- **Share-Alike posture:** `realtime.gtfs.de` (`CC BY-SA 4.0`) and `Bahn-Vorhersage` / `trainline-eu` / `OSM` (`ODbL v1.0`) require Share-Alike review before publishing adapted datasets or trained model weights.
