"""Build empirically grounded static JSON tables (Nov 1-23 only, zero test leakage):
  1. data/cross_border_stations.json (Rank 3)
  2. data/systemanschluss_holds.json  (Rank 2, <50 KB)
  3. data/hub_platforms.json          (Rank 4)
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
import zipfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"


def norm_station(name: str | None) -> str:
    if not name:
        return ""
    s = name.strip().lower()
    s = re.sub(r"^(s\+u|s|u)\s+", "", s)
    s = re.sub(r"\bhauptbahnhof\b", "hbf", s)
    s = re.sub(r"\bbahnhof\b|\bbhf\.?\b|\bbf\.?\b", "", s)
    s = re.sub(r"\s*\(tief\)|\s+tief\b", "", s)
    s = re.sub(r"\s*\(gl\.\s*[^)]+\)", "", s)
    s = s.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    s = re.sub(r"(nord|sued|ost|west)bahnhof\b", r"\1", s)
    s = re.sub(r"\bbusbf\b", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return " ".join(parts)


def build_cross_border_json(con: duckdb.DuckDBPyConnection) -> Path:
    neighbor_countries = {"CH", "AT", "FR", "NL", "BE", "CZ", "PL", "DK", "LU", "IT"}
    foreign_by_norm: dict[str, str] = {}
    with (RAW_DIR / "stations.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            cc = (r.get("country") or "").strip().upper()
            if cc in neighbor_countries:
                nk = norm_station(r.get("name"))
                if nk and len(nk) >= 3:
                    foreign_by_norm.setdefault(nk, cc)

    gtfs_foreign: dict[str, str] = {}
    for zp in (RAW_DIR / "fv_free.zip", RAW_DIR / "rv_free.zip"):
        with zipfile.ZipFile(zp) as zf:
            with zf.open("stops.txt") as f:
                for r in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                    nk = norm_station(r["stop_name"])
                    if nk in ("basel bad", "basel bad flixtrain"):
                        continue
                    if nk in foreign_by_norm:
                        gtfs_foreign[nk] = foreign_by_norm[nk]

    hf_ends = con.execute(
        f"""
        SELECT DISTINCT s FROM (
            SELECT final_destination_station AS s FROM '{RAW_DIR / "data-2026-11.parquet"}' WHERE final_destination_station IS NOT NULL
            UNION ALL
            SELECT arrival_planned_distant_endpoint AS s FROM '{RAW_DIR / "hf" / "monthly_processed_data_plan" / "data-2026-11.parquet"}' WHERE arrival_planned_distant_endpoint IS NOT NULL
            UNION ALL
            SELECT departure_planned_distant_endpoint AS s FROM '{RAW_DIR / "hf" / "monthly_processed_data_plan" / "data-2026-11.parquet"}' WHERE departure_planned_distant_endpoint IS NOT NULL
        )
        """
    ).fetchall()
    for (s,) in hf_ends:
        nk = norm_station(s)
        if nk in ("basel bad", "basel bad flixtrain"):
            continue
        if nk in foreign_by_norm:
            gtfs_foreign[nk] = foreign_by_norm[nk]

    de_keys = {
        norm_station(r[0])
        for r in con.execute(f"SELECT name FROM '{PROC_DIR / 'db_stations_2026_11.parquet'}'").fetchall()
    }
    for dk in list(gtfs_foreign.keys()):
        if dk in de_keys and dk not in ("basel sbb", "schaffhausen", "salzburg hbf"):
            del gtfs_foreign[dk]

    canonical_foreign = {
        "basel sbb": "CH",
        "zuerich hb": "CH",
        "zuerich flughafen": "CH",
        "bern": "CH",
        "chur": "CH",
        "interlaken ost": "CH",
        "interlaken west": "CH",
        "geneve": "CH",
        "brig": "CH",
        "lugano": "CH",
        "st gallen": "CH",
        "winterthur": "CH",
        "schaffhausen": "CH",
        "kreuzlingen": "CH",
        "salzburg hbf": "AT",
        "wien hbf": "AT",
        "wien westbahnhof": "AT",
        "wien meidling": "AT",
        "flughafen wien": "AT",
        "innsbruck hbf": "AT",
        "innsbruck westbahnhof": "AT",
        "linz donau hbf": "AT",
        "linz hbf": "AT",
        "graz hbf": "AT",
        "klagenfurt hbf": "AT",
        "bregenz": "AT",
        "kufstein": "AT",
        "st poelten hbf": "AT",
        "feldkirch": "AT",
        "paris est": "FR",
        "paris nord": "FR",
        "strasbourg": "FR",
        "forbach": "FR",
        "metz ville": "FR",
        "mulhouse ville": "FR",
        "colmar": "FR",
        "lyon part dieu": "FR",
        "marseille st charles": "FR",
        "amsterdam centraal": "NL",
        "arnhem centraal": "NL",
        "utrecht centraal": "NL",
        "venlo": "NL",
        "maastricht": "NL",
        "eijsden": "NL",
        "enschede": "NL",
        "hengelo": "NL",
        "heerlen": "NL",
        "bruxelles midi": "BE",
        "bruxelles nord": "BE",
        "liege guillemins": "BE",
        "antwerpen centraal": "BE",
        "praha hl n": "CZ",
        "praha holesovice": "CZ",
        "decin hl n": "CZ",
        "cheb": "CZ",
        "plzen hl n": "CZ",
        "warszawa centralna": "PL",
        "warszawa wschodnia": "PL",
        "poznan glowny": "PL",
        "rzepin": "PL",
        "koebenhavn h": "DK",
        "padborg": "DK",
        "kolding": "DK",
        "odense": "DK",
        "ringsted": "DK",
        "luxembourg": "LU",
        "wasserbillig": "LU",
        "bettembourg": "LU",
        "bologna centrale": "IT",
        "milano centrale": "IT",
        "verona porta nuova": "IT",
        "bolzano bozen": "IT",
    }
    gtfs_foreign.update(canonical_foreign)

    country_vocab = ["NONE", "CH", "AT", "FR", "NL", "BE", "CZ", "PL", "DK", "LU", "IT"]
    kopfbahnhof_keys = [
        "frankfurt main hbf",
        "muenchen hbf",
        "stuttgart hbf",
        "leipzig hbf",
        "wiesbaden hbf",
        "kassel hbf",
        "kiel hbf",
        "hamburg altona",
        "lindau insel",
        "luebeck travemuende strand",
        "freudenstadt hbf",
        "bayreuth hbf",
        "hof hbf",
        "stralsund hbf",
    ]
    basel_pofalla_keys = [
        "basel bad",
        "basel sbb",
        "zuerich hb",
        "zuerich flughafen",
        "bern",
        "interlaken ost",
        "interlaken west",
        "chur",
        "brig",
        "lugano",
    ]

    payload = {
        "version": "1.0",
        "country_vocab": country_vocab,
        "kopfbahnhof_keys": sorted(set(kopfbahnhof_keys)),
        "basel_pofalla_keys": sorted(set(basel_pofalla_keys)),
        "foreign_station_country": dict(sorted(gtfs_foreign.items())),
    }
    out_path = DATA_DIR / "cross_border_stations.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[cross_border] wrote {out_path} ({out_path.stat().st_size} bytes, {len(gtfs_foreign)} foreign keys)")
    return out_path


def build_systemanschluss_holds_json(con: duckdb.DuckDBPyConnection) -> Path:
    tier1_raw = [
        "Frankfurt (Main) Hbf", "München Hbf", "Köln Hbf", "Hamburg Hbf", "Hannover Hbf",
        "Mannheim Hbf", "Stuttgart Hbf", "Berlin Hauptbahnhof", "Berlin Hbf", "Nürnberg Hbf",
        "Würzburg Hbf", "Göttingen", "Kassel-Wilhelmshöhe", "Fulda", "Erfurt Hbf",
        "Halle(Saale)Hbf", "Leipzig Hbf", "Dresden Hbf", "Dortmund Hbf", "Essen Hbf",
        "Duisburg Hbf", "Düsseldorf Hbf", "Koblenz Hbf", "Mainz Hbf", "Karlsruhe Hbf",
        "Offenburg", "Freiburg(Breisgau)Hbf", "Ulm Hbf", "Augsburg Hbf", "Regensburg Hbf",
        "Bremen Hbf", "Osnabrück Hbf", "Münster(Westf)Hbf", "Bielefeld Hbf", "Hamm(Westf)Hbf",
        "Berlin Südkreuz", "Berlin-Spandau", "Magdeburg Hbf", "Braunschweig Hbf", "Bamberg",
        "Ingolstadt Hbf", "Rosenheim", "Frankfurt am Main Flughafen Fernbahnhof",
        "Köln Messe/Deutz", "Aschaffenburg Hbf", "Paderborn Hbf", "Gießen", "Siegen Hbf",
        "Kaiserslautern Hbf", "Saarbrücken Hbf", "Trier Hbf", "Basel Bad Bf",
    ]
    tier1_keys = sorted({norm_station(x) for x in tier1_raw if norm_station(x)})
    t1_sql = ", ".join(repr(x) for x in tier1_raw)

    # Measure empirical excess holding on Nov 1-23 (Wendezug excluded), contrasting late-incoming (arr_d_A in [4, 25])
    # vs on-time-incoming baseline (arr_d_A <= 0) at same (regime_B, hub_tier, gap_bucket) to separate
    # genuine dispatcher holding from organic departure jitter!
    rows = con.execute(
        f"""
        WITH nov AS (
            SELECT
                id,
                regexp_extract(id, '^(-?[0-9]+-[0-9]{{10}})-[0-9]+$', 1) AS rid,
                station_name,
                ltrim(eva, '0') AS eva_clean,
                CASE
                    WHEN train_type IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
                    WHEN train_type IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
                    WHEN train_type IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
                    WHEN train_type IN ('S', 'BSB', 'STB') THEN 'S'
                    ELSE 'RB'
                END AS train_cat,
                UPPER(REGEXP_REPLACE(COALESCE(line_number, ''), '\\s+', '', 'g')) AS line_clean,
                TRY_CAST(train_number AS BIGINT) AS tn,
                final_destination_station,
                arrival_planned_time AS arr_plan,
                arrival_change_time AS arr_act,
                departure_planned_time AS dep_plan,
                departure_change_time AS dep_act,
                COALESCE(arrival_is_canceled, false) AS arr_can,
                COALESCE(departure_is_canceled, false) AS dep_can
            FROM '{RAW_DIR / "data-2026-11.parquet"}'
            WHERE train_type != 'Bus'
              AND NOT COALESCE(is_additional_stop, false)
              AND time >= TIMESTAMP '2026-11-01 00:00:00'
              AND time < TIMESTAMP '2026-11-24 00:00:00'
        ),
        arrs AS (
            SELECT id AS id_A, rid AS rid_A, eva_clean, station_name, train_cat AS cat_A, line_clean AS line_A, tn AS tn_A,
                   arr_plan, arr_act,
                   EXTRACT(EPOCH FROM (arr_act - arr_plan)) / 60.0 AS arr_d_A
            FROM nov
            WHERE NOT arr_can AND arr_plan IS NOT NULL AND arr_act IS NOT NULL
              AND (EXTRACT(EPOCH FROM (arr_act - arr_plan)) / 60.0 BETWEEN 3.0 AND 25.0
                   OR EXTRACT(EPOCH FROM (arr_act - arr_plan)) / 60.0 <= 0.5)
        ),
        deps_with_gap AS (
            SELECT id AS id_B, rid AS rid_B, eva_clean, station_name, train_cat AS cat_B, line_clean AS line_B, tn AS tn_B,
                   arr_plan AS arr_plan_B, dep_plan, dep_act,
                   EXTRACT(EPOCH FROM (dep_act - dep_plan)) / 60.0 AS dep_d_B,
                   COALESCE(EXTRACT(EPOCH FROM (arr_act - arr_plan)) / 60.0, 0.0) AS arr_d_B,
                   EXTRACT(EPOCH FROM (LEAD(dep_plan) OVER (PARTITION BY eva_clean, line_clean, final_destination_station ORDER BY dep_plan) - dep_plan)) / 60.0 AS next_gap_min,
                   EXTRACT(HOUR FROM dep_plan) AS dep_hour
            FROM nov
            WHERE NOT dep_can AND dep_plan IS NOT NULL AND dep_act IS NOT NULL
        ),
        iris_wait AS (
            SELECT DISTINCT id, 1 AS has_wait
            FROM '{PROC_DIR / "iris_causes_2026_11.parquet"}'
            WHERE m_c IN ('21', '24')
              AND snapshot_ts >= TIMESTAMP '2026-11-01 00:00:00'
              AND snapshot_ts < TIMESTAMP '2026-11-24 00:00:00'
        ),
        pairs AS (
            SELECT
                CASE WHEN b.cat_B IN ('ICE', 'IC') THEN 'FV' ELSE 'RV' END AS regime_B,
                CASE WHEN b.station_name IN ({t1_sql}) THEN 'tier1' ELSE 'other' END AS hub_tier,
                CASE
                    WHEN b.dep_hour >= 22 OR b.dep_hour < 5 OR COALESCE(b.next_gap_min, 999.0) >= 180.0 THEN 'latenight_ge180m'
                    WHEN b.next_gap_min >= 90.0 THEN '90_179m'
                    WHEN b.next_gap_min >= 45.0 THEN '45_89m'
                    ELSE 'non_system_daytime'
                END AS gap_bkt,
                CASE WHEN a.arr_d_A >= 3.0 THEN 1 ELSE 0 END AS is_late_A,
                EXTRACT(EPOCH FROM (a.arr_act - b.dep_plan)) / 60.0 + 4.0 AS deficit_m,
                b.dep_d_B,
                COALESCE(iw.has_wait, 0) AS has_wait,
                CASE WHEN b.arr_plan_B IS NULL AND (b.line_B = a.line_A OR (a.tn_A IS NOT NULL AND b.tn_B IS NOT NULL AND abs(a.tn_A - b.tn_B) <= 2)) THEN 1 ELSE 0 END AS is_wendezug
            FROM arrs a
            JOIN deps_with_gap b
              ON a.eva_clean = b.eva_clean
             AND a.rid_A != b.rid_B
             AND b.dep_plan BETWEEN a.arr_plan + INTERVAL '4 minutes' AND a.arr_plan + INTERVAL '15 minutes'
            LEFT JOIN iris_wait iw ON b.id_B = iw.id
            WHERE b.arr_d_B <= 1.0
        )
        SELECT
            regime_B, hub_tier, gap_bkt,
            SUM(CASE WHEN is_late_A = 1 AND deficit_m BETWEEN 0.1 AND 10.0 THEN 1 ELSE 0 END) AS n_late_pairs,
            AVG(CASE WHEN is_late_A = 1 AND deficit_m BETWEEN 0.1 AND 10.0 THEN has_wait END) AS iris_wait_rate,
            AVG(CASE WHEN is_late_A = 1 AND deficit_m > 0.0 AND deficit_m <= 2.0 THEN CASE WHEN dep_d_B >= deficit_m THEN 1.0 ELSE 0.0 END END) AS p_le2,
            AVG(CASE WHEN is_late_A = 1 AND deficit_m > 2.0 AND deficit_m <= 5.0 THEN CASE WHEN dep_d_B >= deficit_m THEN 1.0 ELSE 0.0 END END) AS p_2_5,
            AVG(CASE WHEN is_late_A = 1 AND deficit_m > 5.0 AND deficit_m <= 8.0 THEN CASE WHEN dep_d_B >= deficit_m THEN 1.0 ELSE 0.0 END END) AS p_5_8,
            AVG(CASE WHEN is_late_A = 1 AND deficit_m > 8.0 AND deficit_m <= 10.0 THEN CASE WHEN dep_d_B >= deficit_m THEN 1.0 ELSE 0.0 END END) AS p_8_10,
            AVG(CASE WHEN is_late_A = 0 THEN CASE WHEN dep_d_B >= 2.0 THEN 1.0 ELSE 0.0 END END) AS base_ge2,
            AVG(CASE WHEN is_late_A = 0 THEN CASE WHEN dep_d_B >= 5.0 THEN 1.0 ELSE 0.0 END END) AS base_ge5
        FROM pairs
        WHERE is_wendezug = 0
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).fetchall()

    policies: dict[str, dict] = {}
    for reg, tier, gbkt, n_lp, iw_rate, p_le2, p_2_5, p_5_8, p_8_10, b_ge2, b_ge5 in rows:
        key = f"{reg}|{tier}|{gbkt}"
        if gbkt == "non_system_daytime":
            # Empirically 0% intentional holding on Non-System frequent daytime service
            policies[key] = {
                "n_pairs": int(n_lp or 0),
                "iris_wait_rate": round(float(iw_rate or 0.0), 5),
                "max_hold_min": 0.0,
                "p_le2": 0.0,
                "p_2_5": 0.0,
                "p_5_8": 0.0,
                "p_8_10": 0.0,
                "label": None,
            }
            continue

        # Excess holding over organic baseline, monotonically smoothed
        ex_le2 = max(0.0, float(p_le2 or 0.0) - float(b_ge2 or 0.0) * 0.5)
        ex_2_5 = max(0.0, float(p_2_5 or 0.0) - float(b_ge2 or 0.0) * 0.35)
        ex_5_8 = max(0.0, float(p_5_8 or 0.0) - float(b_ge5 or 0.0) * 0.5)
        ex_8_10 = max(0.0, float(p_8_10 or 0.0) - float(b_ge5 or 0.0) * 0.4)

        # Tier-1 + 90-179m RV / LateNight >=180m allow up to 10m hold; others capped lower
        if tier == "tier1" and (gbkt == "latenight_ge180m" or (reg == "RV" and gbkt == "90_179m")):
            max_hold = 10.0
            lbl = "Tagesrandlage" if gbkt == "latenight_ge180m" else "Tier-1 Systemanschluss"
        elif tier == "tier1" or gbkt == "latenight_ge180m" or (reg == "RV" and gbkt == "90_179m"):
            max_hold = 8.0
            lbl = "Tagesrandlage" if gbkt == "latenight_ge180m" else ("Systemanschluss" if reg == "RV" else "Tier-1 Systemanschluss")
        else:
            max_hold = 5.0
            ex_5_8 = 0.0
            ex_8_10 = 0.0
            lbl = None

        # Enforce monotone non-increasing with deficit and sensible bounds
        c_le2 = round(min(0.65, max(0.05, ex_le2)), 4)
        c_2_5 = round(min(c_le2, max(0.02, ex_2_5)), 4)
        c_5_8 = round(min(c_2_5, ex_5_8), 4) if max_hold >= 8.0 else 0.0
        c_8_10 = round(min(c_5_8, ex_8_10), 4) if max_hold >= 10.0 else 0.0

        policies[key] = {
            "n_pairs": int(n_lp or 0),
            "iris_wait_rate": round(float(iw_rate or 0.0), 5),
            "max_hold_min": max_hold,
            "p_le2": c_le2,
            "p_2_5": c_2_5,
            "p_5_8": c_5_8,
            "p_8_10": c_8_10,
            "label": lbl,
        }

    payload = {
        "version": "1.0",
        "description": "Empirically calibrated DB Anschlussaufnahme holding policies (Nov 1-23, excluding Wendezug turnarounds).",
        "late_night_start_min": 22 * 60,
        "late_night_end_min": 5 * 60,
        "non_system_max_gap_min": 45,
        "tier1_station_keys": tier1_keys,
        "policies": policies,
    }
    out_path = DATA_DIR / "systemanschluss_holds.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[systemanschluss] wrote {out_path} ({out_path.stat().st_size} bytes, {len(policies)} policies)")
    return out_path


def build_hub_platforms_json(con: duckdb.DuckDBPyConnection) -> Path:
    # Top 25 German rail hubs with physical island-platform track groupings (OSM/DB station geometry)
    # Each hub maps norm_station(name) -> list of island groups (tracks sharing the same physical island platform)
    hub_islands_spec: dict[str, tuple[list[str], list[list[str]]]] = {
        "koeln hbf": (["Köln Hbf"], [["1"], ["2", "3"], ["4", "5"], ["6", "7"], ["8", "9"], ["10", "11"]]),
        "frankfurt main hbf": (
            ["Frankfurt (Main) Hbf", "Frankfurt(Main)Hbf"],
            [["1"], ["2", "3"], ["4", "5"], ["6", "7"], ["8", "9"], ["10", "11"], ["12", "13"], ["14", "15"], ["16", "17"], ["18", "19"], ["20", "21"], ["22", "23"], ["24"], ["101", "102"], ["103", "104"]],
        ),
        "hamburg hbf": (["Hamburg Hbf"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["11", "12"], ["13", "14"]]),
        "muenchen hbf": (
            ["München Hbf"],
            [["1", "2"], ["5", "6"], ["7", "8"], ["9", "10"], ["11", "12"], ["13", "14"], ["15", "16"], ["17", "18"], ["19", "20"], ["21", "22"], ["23", "24"], ["25", "26"], ["27", "28"], ["29", "30"], ["31", "32"], ["33", "34"], ["35", "36"]],
        ),
        "stuttgart hbf": (["Stuttgart Hbf"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["9", "10"], ["11", "12"], ["13", "14"], ["15", "16"], ["101", "102"]]),
        "berlin hbf": (["Berlin Hauptbahnhof", "Berlin Hbf"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["11", "12"], ["13", "14"], ["15", "16"]]),
        "hannover hbf": (["Hannover Hbf"], [["1", "2"], ["3", "4"], ["7", "8"], ["9", "10"], ["11", "12"], ["13", "14"]]),
        "duesseldorf hbf": (["Düsseldorf Hbf"], [["4", "5"], ["6", "7"], ["9", "10"], ["11", "12"], ["13", "14"], ["15", "16"], ["17", "18"], ["19", "20"]]),
        "nuernberg hbf": (["Nürnberg Hbf"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["9"], ["12", "13"], ["14", "15"], ["16", "17"], ["18", "19"], ["20", "21"], ["22", "23"]]),
        "dortmund hbf": (["Dortmund Hbf"], [["2", "3"], ["4", "5"], ["6", "7"], ["8", "10"], ["11", "16"], ["18", "20"], ["21", "23"], ["26", "31"]]),
        "essen hbf": (["Essen Hbf"], [["1", "2"], ["4", "6"], ["7", "9"], ["10", "12"], ["21", "22"]]),
        "leipzig hbf": (["Leipzig Hbf"], [["1", "2"], ["6", "7"], ["8", "9"], ["10", "11"], ["12", "13"], ["14", "15"], ["16", "17"], ["18", "19"], ["20", "21"], ["22", "23"]]),
        "karlsruhe hbf": (["Karlsruhe Hbf"], [["1"], ["2", "3"], ["4", "5"], ["6", "7"], ["8", "9"], ["10", "11"], ["12", "13"], ["14"], ["101", "102"]]),
        "mannheim hbf": (["Mannheim Hbf"], [["1"], ["2", "3"], ["4", "5"], ["7", "8"], ["9", "10"], ["11", "12"]]),
        "erfurt hbf": (["Erfurt Hbf"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["9", "10"]]),
        "bremen hbf": (["Bremen Hbf"], [["1", "2"], ["3", "5"], ["6", "7"], ["8", "9"], ["10"]]),
        "dresden hbf": (["Dresden Hbf"], [["1", "2"], ["3"], ["8", "9"], ["10", "11"], ["12", "13"], ["14"]]),
        "wuerzburg hbf": (["Würzburg Hbf"], [["1"], ["2", "3"], ["4", "5"], ["6", "7"], ["8", "9"], ["10", "11"]]),
        "ulm hbf": (["Ulm Hbf"], [["1"], ["2", "3"], ["4", "5"], ["6", "7"], ["8"]]),
        "mainz hbf": (["Mainz Hbf"], [["1"], ["2", "3"], ["4", "5"], ["6", "8"], ["11"]]),
        "koeln messe deutz": (["Köln Messe/Deutz"], [["1", "2"], ["4", "5"], ["7", "8"], ["9", "10"], ["11", "12"]]),
        "frankfurt am main flughafen fernbahnhof": (["Frankfurt am Main Flughafen Fernbahnhof"], [["4", "5"], ["6", "7"]]),
        "berlin suedkreuz": (["Berlin Südkreuz"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["11", "12"]]),
        "berlin ostkreuz": (["Berlin Ostkreuz"], [["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"], ["11", "12"], ["13", "14"]]),
        "muenster westf hbf": (["Münster (Westf) Hbf", "Münster(Westf)Hbf"], [["2", "3"], ["4", "8"], ["9", "12"], ["14", "17"]]),
    }

    all_hf_names = sorted({n for names, _ in hub_islands_spec.values() for n in names})
    hf_names_sql = ", ".join(repr(x) for x in all_hf_names)

    # 1. Empirical p_swap(hub, cat) from Nov 1-23
    swap_rows = con.execute(
        f"""
        WITH p AS (
            SELECT id, station_name,
                   CASE
                       WHEN train_type IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
                       WHEN train_type IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
                       WHEN train_type IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
                       WHEN train_type IN ('S', 'BSB', 'STB') THEN 'S'
                       ELSE 'RB'
                   END AS train_cat,
                   regexp_extract(arrival_planned_platform, '^([0-9]+)', 1) AS arr_pp,
                   regexp_extract(departure_planned_platform, '^([0-9]+)', 1) AS dep_pp
            FROM '{RAW_DIR / "hf" / "monthly_processed_data_plan" / "data-2026-11.parquet"}'
            WHERE snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'
              AND snapshot_timestamp < TIMESTAMP '2026-11-24 00:00:00'
              AND train_type != 'Bus'
              AND station_name IN ({hf_names_sql})
        ),
        c AS (
            SELECT id,
                   regexp_extract(ARG_MAX(arrival_change_platform, snapshot_timestamp), '^([0-9]+)', 1) AS arr_cp,
                   regexp_extract(ARG_MAX(departure_change_platform, snapshot_timestamp), '^([0-9]+)', 1) AS dep_cp
            FROM '{RAW_DIR / "hf" / "monthly_processed_data_change" / "data-2026-11.parquet"}'
            WHERE snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'
              AND snapshot_timestamp < TIMESTAMP '2026-11-24 00:00:00'
              AND (arrival_change_platform IS NOT NULL OR departure_change_platform IS NOT NULL)
            GROUP BY 1
        )
        SELECT
            p.station_name,
            p.train_cat,
            count(*) as n,
            AVG(CASE WHEN (c.arr_cp IS NOT NULL AND c.arr_cp != '' AND p.arr_pp IS NOT NULL AND p.arr_pp != '' AND c.arr_cp != p.arr_pp)
                       OR (c.dep_cp IS NOT NULL AND c.dep_cp != '' AND p.dep_pp IS NOT NULL AND p.dep_pp != '' AND c.dep_cp != p.dep_pp)
                     THEN 1.0 ELSE 0.0 END) AS p_swap
        FROM p
        LEFT JOIN c ON p.id = c.id
        GROUP BY 1, 2
        """
    ).fetchall()

    p_swap_map: dict[str, dict[str, float]] = {}
    for sname, tcat, n_tot, p_sw in swap_rows:
        sk = norm_station(sname)
        p_swap_map.setdefault(sk, {})[tcat] = round(float(p_sw or 0.0), 4)

    # 2. Planned schedule lookup (station_key, cat, hh:mm) -> mode track from Nov 1-23
    plan_rows = con.execute(
        f"""
        SELECT station_name,
               CASE
                   WHEN train_type IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
                   WHEN train_type IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
                   WHEN train_type IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
                   WHEN train_type IN ('S', 'BSB', 'STB') THEN 'S'
                   ELSE 'RB'
               END AS cat,
               strftime(COALESCE(departure_planned_time, arrival_planned_time), '%H:%M') AS hm,
               MODE(regexp_extract(COALESCE(departure_planned_platform, arrival_planned_platform), '^([0-9]+)', 1)) AS track
        FROM '{RAW_DIR / "hf" / "monthly_processed_data_plan" / "data-2026-11.parquet"}'
        WHERE snapshot_timestamp >= TIMESTAMP '2026-11-01 00:00:00'
          AND snapshot_timestamp < TIMESTAMP '2026-11-24 00:00:00'
          AND train_type != 'Bus'
          AND station_name IN ({hf_names_sql})
          AND COALESCE(departure_planned_platform, arrival_planned_platform) IS NOT NULL
          AND COALESCE(departure_planned_time, arrival_planned_time) IS NOT NULL
        GROUP BY 1, 2, 3
        """
    ).fetchall()
    plan_track_map: dict[tuple[str, str, str], str] = {}
    for sname, cat, hm, tr in plan_rows:
        if tr:
            plan_track_map[(norm_station(sname), cat, hm)] = tr

    # Build track -> island_id lookup per hub
    track_to_island: dict[str, dict[str, str]] = {}
    for sk, (_names, groups) in hub_islands_spec.items():
        tmap: dict[str, str] = {}
        for g_idx, grp in enumerate(groups):
            isl_name = f"island_{g_idx}:{'/'.join(grp)}"
            for tr in grp:
                tmap[tr] = isl_name
        track_to_island[sk] = tmap

    # 3. Map GTFS child_stop_id -> {hub, track, island} across fv_free.zip + rv_free.zip
    target_hubs = set(hub_islands_spec.keys())
    kid_votes: dict[str, tuple[str, dict[str, int]]] = {}
    for zp, feed in ((RAW_DIR / "fv_free.zip", "fv"), (RAW_DIR / "rv_free.zip", "rv")):
        with zipfile.ZipFile(zp) as zf:
            kid_hub: dict[str, str] = {}
            with zf.open("stops.txt") as f:
                for r in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                    if not r.get("parent_station"):
                        continue
                    sk = norm_station(r["stop_name"])
                    if sk in target_hubs:
                        kid_hub[r["stop_id"]] = sk
            with zf.open("routes.txt") as f:
                routes = {r["route_id"]: r["route_short_name"] for r in csv.DictReader(io.TextIOWrapper(f, "utf-8"))}
            with zf.open("trips.txt") as f:
                trips = {r["trip_id"]: routes.get(r["route_id"], "") for r in csv.DictReader(io.TextIOWrapper(f, "utf-8"))}
            with zf.open("stop_times.txt") as f:
                for r in csv.DictReader(io.TextIOWrapper(f, "utf-8")):
                    sid = r["stop_id"]
                    hub_sk = kid_hub.get(sid)
                    if not hub_sk:
                        continue
                    rs = trips.get(r["trip_id"], "").upper()
                    cat = (
                        "ICE"
                        if "ICE" in rs
                        else ("IC" if rs.startswith(("IC", "EC")) else ("RE" if "RE" in rs else ("S" if rs.startswith("S") else "RB")))
                    )
                    if feed == "fv" and cat not in ("ICE", "IC"):
                        cat = "ICE"
                    t_str = r["departure_time"] or r["arrival_time"]
                    if len(t_str) >= 5:
                        hh_raw = int(t_str[:2]) % 24
                        hm = f"{hh_raw:02d}:{t_str[3:5]}"
                        tr = plan_track_map.get((hub_sk, cat, hm))
                        if tr:
                            if sid not in kid_votes:
                                kid_votes[sid] = (hub_sk, {})
                            kid_votes[sid][1][tr] = kid_votes[sid][1].get(tr, 0) + 1

    child_platforms: dict[str, dict[str, str]] = {}
    for sid, (hub_sk, counts) in kid_votes.items():
        if not counts:
            continue
        best_tr, _ = max(counts.items(), key=lambda x: x[1])
        isl = track_to_island.get(hub_sk, {}).get(best_tr, f"track_{best_tr}")
        child_platforms[sid] = {"hub": hub_sk, "track": best_tr, "island": isl}

    payload = {
        "version": "1.0",
        "description": "Top-25 hub platform & island-parity table (GTFS child_stop_id -> track/island) + Nov 1-23 empirical p_swap.",
        "same_platform_walk_min": 2,
        "same_platform_floor_min": 1,
        "same_island_walk_min": 2,
        "same_island_floor_min": 2,
        "platform_swap_penalty_min": 3.0,
        "p_swap_by_hub_cat": dict(sorted(p_swap_map.items())),
        "hub_islands": {sk: groups for sk, (_, groups) in sorted(hub_islands_spec.items())},
        "child_platforms": dict(sorted(child_platforms.items())),
    }
    out_path = DATA_DIR / "hub_platforms.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[hub_platforms] wrote {out_path} ({out_path.stat().st_size} bytes, "
        f"{len(child_platforms)} child stops across {len(hub_islands_spec)} hubs)"
    )
    return out_path


def main() -> None:
    con = duckdb.connect()
    try:
        build_cross_border_json(con)
        build_systemanschluss_holds_json(con)
        build_hub_platforms_json(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()
