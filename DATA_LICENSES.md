# Data Sources, Provenance & Licensing

This repository's **source code** is licensed under the [MIT License](LICENSE).
The **datasets and derived data files** listed below are **not** covered by MIT
and remain subject to their respective upstream licenses and terms of use.

> **Disclaimer:** This document summarizes publicly documented licenses for
> engineering transparency and is not formal legal advice. Verify current
> upstream terms before any commercial deployment or public redistribution.
> For technical feed observations, coverage benchmarks, and evaluated
> alternatives, see [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

---

## Committed Reference Files (`data/`)

| File | Provenance | Applicable License / Notes |
| :--- | :--- | :--- |
| `data/cross_border_stations.json` | Derived from `trainline-eu/stations` (`stations.csv`) | **ODbL v1.0** (Share-Alike; © Trainline & upstream contributors) |
| `data/hub_platforms.json` | Station platform geometry notes (OSM/DB) + Nov 2026 empirical swap rates from `piebro/deutsche-bahn-data` | **ODbL v1.0** (OSM-derived metadata) & **CC BY 4.0** (DB/piebro stats) |
| `data/systemanschluss_holds.json` | Empirical connection-hold probabilities derived from `piebro/deutsche-bahn-data` | **CC BY 4.0** (piebro/deutsche-bahn-data & Deutsche Bahn AG) |
| `data/transfer_times.json` | Manually curated hub walk times informed by public station layouts & official minimum transfer time info | Factual station reference parameters; no proprietary raw HRDF/EFZ tables redistributed |
| `data/platform_layouts.json` | Curated factual 1D station/platform layouts (`curated`), optionally fused via `scripts/build_platform_layouts.py` with DB InfraGO `OpenStation NeTEx` (`CC0`), OpenStreetMap (`ODbL v1.0`), and DELFI `pathways.txt`/`levels.txt` (`CC BY 4.0`) | Per-station and per-track `provenance` & `license_tag` (`"curated"`, `"cc0"`, `"odbl_1"`, `"cc_by_4"`). Committed default entries are curated factual station parameters; automated OSM/NeTEx/DELFI fusion preserves upstream license tags separately |
| `data/calendar_ferien_de.json` | German statutory holidays & KMK school holiday dates | Public factual calendar data |

---

## External Data Sources & APIs

| Source | Referenced In | License / Terms | Key Obligations |
| :--- | :--- | :--- | :--- |
| `download.gtfs.de` (`fv_free.zip`, `rv_free.zip`) & official DELFI static (`stops.txt`, `levels.txt`, `pathways.txt`) | `scripts/update_gtfs.py`, `scripts/build_platform_layouts.py`, `crates/rtr-ingest/` (`gtfs.rs`) | **CC BY 4.0** (`cc_by_4`, DELFI e.V.) | Attribute DELFI e.V. & data providers; no warranty. `levels.txt` & contracted `pathways.txt` stay on the `cc_by_4` lane |
| `realtime.gtfs.de/realtime-free.pb` & Mobilithek DELFI-Realtime | `crates/rtr-ingest/`, `bins/rtr` | **CC BY-SA 4.0** (`cc_by_sa_4`, DELFI e.V.) | Attribute + **Share-Alike** on redistributed adapted material |
| `has-a.name` SIRI-ET feed | `crates/rtr-ingest/` (`eu-xml`), `bins/rtr` (`rt_siri_url` config) | **CC BY 4.0** (`cc_by_4`) | Attribute upstream provider; kept on open `cc_by_4` lane (separate from `cc_by_sa_4` GTFS-RT and `commercial_gated` OpenBoards) |
| `opentransportdata.swiss` (GTFS / live train formation / consist adapter) | `crates/rtr-routing/src/boarding.rs` (`FormationProvider` adapter boundary) | **CC BY 4.0** (`cc_by_4`, SBB / opentransportdata.swiss) | Attribute `opentransportdata.swiss`; strictly typed behind `OpenPayload` (`OpenLicense::CcBy4`, `"cc_by_4"`), kept separate from `commercial_gated` feeds (e.g. `open-boards/v1` / future `RIS::Transports`) |
| `piebro/deutsche-bahn-data` (Hugging Face) | `pipeline/fetch_hf_data.py` | **CC BY 4.0** | Attribute `piebro/deutsche-bahn-data` & Deutsche Bahn AG |
| `trainline-eu/stations` (`stations.csv`) | `data/cross_border_stations.json`, `data/openboards_hubs.json`, `crates/rtr-ingest/src/crosswalk.rs`, `pipeline/` (`STATIONS_CSV`) | **ODbL v1.0** | Attribute Trainline + upstream; **Share-Alike** for derivative DBs; **ID note:** use `db_id` (not `uic`) for DB API / EVA lookups. Crosswalk note: joining `ODbL v1.0` (`stations.csv`) station IDs with `CC BY-SA 4.0` (`realtime.gtfs.de`) feeds creates a Share-Alike obligation for redistributed adapted databases |
| `data/raw/mobilithek/stops.parquet` & `data/raw/mobilithek/stations.parquet` | `pipeline/eval_harness.py`, `pipeline/build_snapshots_v5.py`, `pipeline/models/build_features_v2.py` (**NOT used** by `rtr` v2 / `crosswalk.rs`) | **ODbL v1.0** (Mobilithek [`940263406913355776`](https://mobilithek.info/offers/940263406913355776)) | Upstream: *Bahn-Vorhersage: Gesammelte Stationsdaten*; credit *Bahn-Vorhersage, Deutsche Bahn, Derf, Trainline, DELFI* + ODbL notice; excluded from live `crosswalk.rs` |
| `data/raw/mobilithek/Infrastrukturdaten.csv.zip` (DB InfraGO) | Offline rail infrastructure reference | **CC BY 4.0** (Mobilithek [`922109165921083392`](https://mobilithek.info/offers/922109165921083392)) | Credit *DB InfraGO*; contains track network (`Streckennetz`) & `Betriebsstellen` (DS100, coords) |
| DB InfraGO `OpenStation NeTEx` | `scripts/build_platform_layouts.py` (`--openstation-netex`), evaluated station/platform reference | **CC0** (`OpenLicense::Cc0`, `"cc0"`, Mobilithek [`879076212433727488`](https://mobilithek.info/offers/879076212433727488)) | Public domain dedication (`requires_share_alike() == false`); static `StopPlace`/`Quay` platforms, lengths, lifts/stairs & `SitePathLink`s (no coach order or named sectors `A–G` yet) |
| Mobilithek `Bahn-Vorhersage` (`2024.tar`, `2025.tar`) | `pipeline/build_snapshots_v5.py`, `docs/RESILIENT_RAIL_RESEARCH_REPORT_V2.html` | **ODbL v1.0** | Credit *Bahn-Vorhersage, Deutsche Bahn, Trainline, DELFI* + ODbL notice |
| DB Timetables API (`timetables/v1/fchg`) | Retired (see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md)) | **CC BY 4.0** + DB API Marketplace Terms | API key required; respect free-tier rate limits; credit Deutsche Bahn AG |
| DB OpenBoards API (`open-boards/v1`) | Optional default-OFF poller (`crates/rtr-ingest/src/openboards.rs`, `bins/rtr/src/openboards_rt.rs`) | **Web Bahnhofstafel Terms (WBT)** + DB API Marketplace Terms (**`commercial_gated`**) | **Commercial use requires written DB permission.** Strictly non-ML isolated inside `GatedPayload<T>`: never written to `BronzeObserver`/archive, and excluded from ML features, WAL, recalibration, and live scoring unless explicitly opted in via `--openboards-allow-ml-features` |
| DB InfraGO `strecken-info.de/api/map` | Retired optional poller (see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md)) | Undocumented web endpoint / website terms | Disabled / not used in greenfield `rtr` v2 |
| DWD CDC / Bright Sky (`opendata.dwd.de`, `api.brightsky.dev`) | Retired optional weather connector (see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md)) | **GeoNutzV / CC BY 4.0** | Credit *Deutscher Wetterdienst (DWD)* |
| OpenStreetMap / Geofabrik `.osm.pbf` | `data/hub_platforms.json`, `scripts/build_platform_layouts.py` (`--osm-pbf`) | **ODbL v1.0** (`odbl_1`) | Credit *© OpenStreetMap contributors*; **Share-Alike** for derivative databases (`requires_share_alike() == true`) |
| `mirror.traines.eu/deutsche-bahn-data` | Historical mirror (retired script; see [`docs/LEGACY_APPROACHES.md`](docs/LEGACY_APPROACHES.md)) | Community mirror (inherits upstream license) | Prefer primary upstream sources; avoid aggressive bulk pulls |

---

## Archive, Training & Redistribution Posture (Phase 0 Audit)

Before archiving third-party live feeds long-term (e.g., Cloudflare R2) or redistributing trained model bundles (`.rtrm`), separate datasets by license obligation using `rtr-core::license` (`OpenLicense` lattice `CcBySa4 > Odbl1 > CcBy4 > Cc0` vs. `GatedPayload<T>` / `commercial_gated`):

- **Open-license tag separation (`crates/rtr-core/src/license.rs`):**
  - `OpenLicense::Cc0` (`"cc0"`, `requires_share_alike() == false`): `DB InfraGO OpenStation NeTEx`.
  - `OpenLicense::CcBy4` (`"cc_by_4"`, `requires_share_alike() == false`): `download.gtfs.de`, DELFI static (`pathways.txt`, `levels.txt`), `has-a.name` SIRI-ET, `opentransportdata.swiss`, `piebro/deutsche-bahn-data`.
  - `OpenLicense::Odbl1` (`"odbl_1"`, `requires_share_alike() == true`): OpenStreetMap `.osm.pbf`, `trainline-eu/stations`, `Bahn-Vorhersage`.
  - `OpenLicense::CcBySa4` (`"cc_by_sa_4"`, `requires_share_alike() == true`): `realtime.gtfs.de`.
  - `GatedPayload<T>` (`"commercial_gated"`): DB `open-boards/v1` (WBT Terms). Type-enforced isolation prevents unwrapping into `OpenPayload<T>` or leaking `platform_ifopt_overrides` / `coupling_hints` into open Bronze/Silver archives or ML features.
- **Internal R&D / non-commercial prototyping:** Existing open feeds (`download.gtfs.de`, `realtime.gtfs.de`, `piebro/deutsche-bahn-data`, `Bahn-Vorhersage`, `OSM`, `DWD`) permit download and experimentation with proper attribution. Keep raw/silver archives in **private** object storage and attach a `license_tag` column when mixing sources in future greenfield pipelines.
- **Share-Alike review required before publishing weights or adapted datasets:** `realtime.gtfs.de` (**CC BY-SA 4.0**) and `Bahn-Vorhersage` / `trainline-eu` / `OSM` (**ODbL v1.0**) carry Share-Alike obligations for redistributed adapted material/derivative databases. Confirm legal counsel posture before shipping public `.rtrm` weights trained on those archives.
- **Commercial restriction — DB OpenBoards:** `open-boards/v1` explicitly states **commercial use requires written DB permission**. Keep OpenBoards isolated/opt-in via env vars and exclude it from commercial model training until permission is obtained.
- **Station ID note (`stations.csv` `db_id` vs `uic`):** In `trainline-eu/stations` (`stations.csv`), `db_id` and `uic` are distinct fields and may diverge (especially at cross-border/foreign stations). Always use `db_id`—not `uic`—for Deutsche Bahn API / DB EVA lookups.
- **Europe expansion scope boundary:** Open live rail feeds are strong in **DE, CH, NL, AT, UK, and NO/SE/DK** (partial in **FR/BE/PL/CZ** — verify per operator). **IT (Trenitalia), ES (Renfe AVE/Avlo), and FlixBus** currently lack open free live GTFS-RT feeds and multi-year public delay archives; defer them until commercial licenses exist.

---

## Non-Affiliation Notice

Resilient Transit Router is an independent project and is not affiliated with,
endorsed by, or sponsored by Deutsche Bahn AG, DB InfraGO AG, DELFI e.V., or
any rail operator. Delay estimates, connection probabilities, and passenger
rights thresholds are probabilistic software outputs provided without warranty.
