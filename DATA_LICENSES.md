# Data Sources, Provenance & Licensing

This repository's **source code** is licensed under the [MIT License](LICENSE).
The **datasets and derived data files** listed below are **not** covered by MIT
and remain subject to their respective upstream licenses and terms of use.

> **Disclaimer:** This document summarizes publicly documented licenses for
> engineering transparency and is not formal legal advice. Verify current
> upstream terms before any commercial deployment or public redistribution.

---

## Committed Reference Files (`data/`)

| File | Provenance | Applicable License / Notes |
| :--- | :--- | :--- |
| `data/cross_border_stations.json` | Derived from `trainline-eu/stations` (`stations.csv`) via `pipeline/build_static_tables.py` | **ODbL v1.0** (Share-Alike; © Trainline & upstream contributors) |
| `data/hub_platforms.json` | Station platform geometry notes (OSM/DB) + Nov 2026 empirical swap rates from `piebro/deutsche-bahn-data` | **ODbL v1.0** (OSM-derived metadata) & **CC BY 4.0** (DB/piebro stats) |
| `data/systemanschluss_holds.json` | Empirical connection-hold probabilities derived from `piebro/deutsche-bahn-data` | **CC BY 4.0** (piebro/deutsche-bahn-data & Deutsche Bahn AG) |
| `data/transfer_times.json` | Manually curated hub walk times informed by public station layouts & official minimum transfer time info | Factual station reference parameters; no proprietary raw HRDF/EFZ tables redistributed |
| `data/calendar_ferien_de.json` | German statutory holidays & KMK school holiday dates | Public factual calendar data |

---

## External Data Sources & APIs

| Source | Referenced In | License / Terms | Key Obligations |
| :--- | :--- | :--- | :--- |
| `download.gtfs.de` (`fv_free.zip`, `rv_free.zip`) | `pipeline/fetch_data.py`, `scripts/update_gtfs.py` | **CC BY 4.0** (DELFI e.V.) | Attribute DELFI e.V. & data providers; no warranty |
| `realtime.gtfs.de/realtime-free.pb` | `engine/src/main.rs`, `pipeline/fetch_data.py`, `pipeline/delfi_rt_connector.py` | **CC BY-SA 4.0** (DELFI e.V.) | Attribute + **Share-Alike** on redistributed adapted material |
| `piebro/deutsche-bahn-data` (Hugging Face) | `pipeline/fetch_data.py`, `pipeline/fetch_hf_data.py` | **CC BY 4.0** | Attribute `piebro/deutsche-bahn-data` & Deutsche Bahn AG |
| `trainline-eu/stations` (`stations.csv`) | `pipeline/fetch_data.py`, `pipeline/build_static_tables.py` | **ODbL v1.0** | Attribute Trainline + upstream; **Share-Alike** for derivative DBs |
| Mobilithek `Bahn-Vorhersage` (`2024.tar`, `2025.tar`) | `pipeline/build_snapshots_v5.py`, `docs/RESEARCH_REPORT.html` | **ODbL v1.0** | Credit *Bahn-Vorhersage, Deutsche Bahn, Trainline, DELFI* + ODbL notice |
| DB Timetables API (`timetables/v1/fchg`) | `pipeline/rt_inference_daemon.py` | **CC BY 4.0** + DB API Marketplace Terms | API key required; respect free-tier rate limits; credit Deutsche Bahn AG |
| DB OpenBoards API (`open-boards/v1`) | `pipeline/openboards_poller.py`, `pipeline/live_audit_gt.py` | **Web Bahnhofstafel Terms** + DB API Marketplace Terms | Opt-in via env vars; **commercial use requires written DB permission** |
| DB InfraGO `strecken-info.de/api/map` | `pipeline/strecken_info_poller.py` | Undocumented web endpoint / website terms | **Disabled by default** (`STRECKEN_INFO_ENABLED=0`); opt-in only |
| DWD CDC / Bright Sky (`opendata.dwd.de`, `api.brightsky.dev`) | `pipeline/fetch_dwd_weather.py`, `pipeline/rt_inference_daemon.py` | **GeoNutzV / CC BY 4.0** | Credit *Deutscher Wetterdienst (DWD)* |
| OpenStreetMap / Geofabrik `.osm.pbf` | `pipeline/osm_corridor_topology.py` | **ODbL v1.0** | Credit *© OpenStreetMap contributors*; automated scraping of public ORM/Overpass instances is disabled |
| `mirror.traines.eu/deutsche-bahn-data` | `pipeline/cloud/fetch_multiseason_cloud.py` | Community mirror (inherits upstream license) | Prefer primary upstream sources; avoid aggressive bulk pulls |

---

## Archive, Training & Redistribution Posture (Phase 0 Audit)

Before archiving third-party live feeds long-term (e.g., Cloudflare R2) or redistributing trained model bundles (`.rtrm`), separate datasets by license obligation:

- **Internal R&D / non-commercial prototyping:** Existing open feeds (`download.gtfs.de`, `realtime.gtfs.de`, `piebro/deutsche-bahn-data`, `Bahn-Vorhersage`, `OSM`, `DWD`) permit download and experimentation with proper attribution. Keep raw/silver archives in **private** object storage and attach a `license_tag` column when mixing sources in future greenfield pipelines.
- **Share-Alike review required before publishing weights or adapted datasets:** `realtime.gtfs.de` (**CC BY-SA 4.0**) and `Bahn-Vorhersage` / `trainline-eu` / `OSM` (**ODbL v1.0**) carry Share-Alike obligations for redistributed adapted material/derivative databases. Confirm legal counsel posture before shipping public `.rtrm` weights trained on those archives.
- **Commercial restriction — DB OpenBoards:** `open-boards/v1` explicitly states **commercial use requires written DB permission**. Keep OpenBoards isolated/opt-in via env vars and exclude it from commercial model training until permission is obtained.
- **Europe expansion scope boundary:** Open live rail feeds are strong in **DE, CH, NL, AT, UK, and NO/SE/DK** (partial in **FR/BE/PL/CZ** — verify per operator). **IT (Trenitalia), ES (Renfe AVE/Avlo), and FlixBus** currently lack open free live GTFS-RT feeds and multi-year public delay archives; defer them until commercial licenses exist.

---

## Non-Affiliation Notice

Resilient Transit Router is an independent project and is not affiliated with,
endorsed by, or sponsored by Deutsche Bahn AG, DB InfraGO AG, DELFI e.V., or
any rail operator. Delay estimates, connection probabilities, and passenger
rights thresholds are probabilistic software outputs provided without warranty.
