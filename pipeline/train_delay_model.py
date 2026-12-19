"""Train and evaluate a hierarchical Empirical-Bayes distributional delay model from Nov 2026 DB Parquet data."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

# 15 arrival delay bins (minutes): bin 0 = <=0, bin 1 = 1, ..., bin 14 = >130
BIN_UPPER = [0, 1, 2, 4, 6, 9, 13, 18, 25, 35, 50, 70, 95, 130, 10000]
BIN_DEFAULT_CENTERS = [0.0, 1.0, 2.0, 3.5, 5.5, 8.0, 11.5, 16.0, 22.0, 30.0, 42.0, 60.0, 82.0, 110.0, 155.0]
BIN_LABELS = [
    "<=0m", "1m", "2m", "3-4m", "5-6m", "7-9m", "10-13m", "14-18m",
    "19-25m", "26-35m", "36-50m", "51-70m", "71-95m", "96-130m", ">130m",
]

# Time-of-day buckets: 0=night(0-5), 1=am_peak(6-9), 2=midday(10-14), 3=pm_peak(15-19), 4=evening(20-23)
TOD_NAMES = ["night", "am_peak", "midday", "pm_peak", "evening"]
PROG_NAMES = ["origin_0_2", "mid_3_8", "long_9_15", "xlong_16p"]

# Shrinkage pseudo-counts
M_CAT = 25.0
M_CAT_TOD = 25.0
M_CAT_PROG = 25.0
M_STATION_CAT = 20.0
M_STATION_CAT_TOD = 18.0
M_LINE_STATION = 20.0


def norm_station(name: str) -> str:
    """Normalize German station names identically across Python and Rust."""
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
    # Deduplicate repeated leading city token e.g. "hamburg hamburg hbf" -> "hamburg hbf"
    parts = s.split()
    if len(parts) >= 2 and parts[0] == parts[1]:
        parts = parts[1:]
    # Move trailing "(berlin)" style city if already stripped; handle "suedkreuz berlin"
    return " ".join(parts)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def map_train_cat_sql(col: str = "train_type") -> str:
    return f"""
    CASE
        WHEN {col} IN ('ICE', 'ECE', 'TGV', 'EST', 'RJ', 'RJX') THEN 'ICE'
        WHEN {col} IN ('IC', 'EC', 'EN', 'NJ', 'FLX', 'D', 'ICN') THEN 'IC'
        WHEN {col} IN ('RE', 'IRE', 'MEX', 'FEX', 'RRX') THEN 'RE'
        WHEN {col} IN ('S', 'BSB', 'STB') THEN 'S'
        WHEN {col} = 'Bus' THEN 'BUS'
        ELSE 'RB'
    END
    """


def delay_bin_sql(col: str = "delay_in_min") -> str:
    cases = []
    for idx, upper in enumerate(BIN_UPPER[:-1]):
        cases.append(f"WHEN {col} <= {upper} THEN {idx}")
    return f"CASE {' '.join(cases)} ELSE {len(BIN_UPPER) - 1} END"


def tod_sql(col: str = "arrival_planned_time") -> str:
    return f"""
    CASE
        WHEN EXTRACT(HOUR FROM {col}) < 6 THEN 0
        WHEN EXTRACT(HOUR FROM {col}) < 10 THEN 1
        WHEN EXTRACT(HOUR FROM {col}) < 15 THEN 2
        WHEN EXTRACT(HOUR FROM {col}) < 20 THEN 3
        ELSE 4
    END
    """


def prog_sql(col: str = "train_line_station_num") -> str:
    return f"""
    CASE
        WHEN {col} IS NULL OR {col} <= 2 THEN 0
        WHEN {col} <= 8 THEN 1
        WHEN {col} <= 15 THEN 2
        ELSE 3
    END
    """


def build_station_index(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """Build canonical station_key mapping from Parquet EVAs + trainline stations.csv + GTFS parent stations."""
    eva_coords: dict[str, tuple[float, float]] = {}
    stations_csv = RAW_DIR / "stations.csv"
    if stations_csv.exists():
        with stations_csv.open(encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                lat, lon = row.get("latitude"), row.get("longitude")
                if not lat or not lon:
                    continue
                # Prefer German DB stations / 80xxxxx EVAs to avoid cross-country ID collisions
                db_id = (row.get("db_id") or "").strip().lstrip("0")
                uic = (row.get("uic") or "").strip().lstrip("0")
                for key in (db_id, uic):
                    if key and key.startswith("80"):
                        eva_coords.setdefault(key, (float(lat), float(lon)))

    pq_rows = con.execute(
        f"""
        SELECT ltrim(eva, '0') AS eva_clean,
               any_value(COALESCE(station_name, xml_station_name)) AS sname,
               COUNT(*) AS cnt
        FROM '{parquet_path}'
        WHERE eva IS NOT NULL
        GROUP BY 1
        """
    ).fetchall()

    # Canonical station_key = normalized Parquet station name (merged if same norm)
    eva_to_key: dict[str, str] = {}
    station_meta: dict[str, dict] = {}
    grid: dict[tuple[int, int], list[tuple[str, str, int, float, float]]] = defaultdict(list)

    for eva_clean, sname, cnt in pq_rows:
        skey = norm_station(sname)
        if not skey:
            continue
        eva_to_key[eva_clean] = skey
        coords = eva_coords.get(eva_clean)
        if skey not in station_meta:
            station_meta[skey] = {
                "canonical_name": sname,
                "count": int(cnt),
                "lat": coords[0] if coords else None,
                "lon": coords[1] if coords else None,
            }
        else:
            station_meta[skey]["count"] += int(cnt)
            if station_meta[skey]["lat"] is None and coords:
                station_meta[skey]["lat"], station_meta[skey]["lon"] = coords
        if coords:
            gx, gy = int(coords[0] * 20), int(coords[1] * 20)
            grid[(gx, gy)].append((skey, sname, int(cnt), coords[0], coords[1]))

    # Map GTFS parent station IDs & normalized names -> canonical Parquet station_key
    gtfs_norm_to_key: dict[str, str] = {}
    gtfs_id_to_key: dict[str, str] = {}
    for zip_name in ("fv_free.zip", "rv_free.zip"):
        zp = RAW_DIR / zip_name
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            stops = list(csv.DictReader(io.StringIO(z.read("stops.txt").decode("utf-8"))))
            for s in stops:
                if s.get("location_type") == "1" or not s.get("parent_station"):
                    sid = s["stop_id"]
                    gname = s["stop_name"]
                    gnorm = norm_station(gname)
                    if not gnorm:
                        continue
                    if gnorm in station_meta:
                        gtfs_norm_to_key[gnorm] = gnorm
                        gtfs_id_to_key[sid] = gnorm
                        continue
                    # Also try rotated city token ("ostbahnhof berlin" -> "berlin ostbahnhof")
                    toks = gnorm.split()
                    if len(toks) >= 2:
                        rot = " ".join([toks[-1]] + toks[:-1])
                        if rot in station_meta:
                            gtfs_norm_to_key[gnorm] = rot
                            gtfs_id_to_key[sid] = rot
                            continue
                        rot_hbf = rot.replace(" hbf", "")
                        for cand in (rot + " hbf", rot_hbf):
                            if cand in station_meta:
                                gtfs_norm_to_key[gnorm] = cand
                                gtfs_id_to_key[sid] = cand
                                break
                        if sid in gtfs_id_to_key:
                            continue
                    # Try spatial proximity + bonus for token overlap
                    try:
                        lat, lon = float(s["stop_lat"]), float(s["stop_lon"])
                    except (TypeError, ValueError):
                        continue
                    gx, gy = int(lat * 20), int(lon * 20)
                    best = None
                    g_tokens = set(gnorm.split())
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for skey, sname, pcnt, elat, elon in grid[(gx + dx, gy + dy)]:
                                d = haversine_m(lat, lon, elat, elon)
                                if d <= 900.0:
                                    s_tokens = set(skey.split())
                                    overlap = len(g_tokens & s_tokens)
                                    score = d - 250.0 * overlap - min(pcnt, 50000) * 0.004
                                    if best is None or score < best[0]:
                                        best = (score, skey)
                    if best is not None:
                        gtfs_norm_to_key.setdefault(gnorm, best[1])
                        gtfs_id_to_key[sid] = best[1]

    return eva_to_key, {
        "station_meta": station_meta,
        "gtfs_norm_to_key": gtfs_norm_to_key,
        "gtfs_id_to_key": gtfs_id_to_key,
    }


def fit_hierarchy(con: duckdb.DuckDBPyConnection, parquet_path: Path, eva_to_key: dict[str, str], where_clause: str) -> dict:
    """Compute hierarchical empirical-Bayes PMFs + cancellation probs from DuckDB."""
    # Register eva -> station_key lookup table in DuckDB
    con.execute("CREATE OR REPLACE TEMP TABLE eva_map (eva_clean VARCHAR, station_key VARCHAR)")
    con.executemany("INSERT INTO eva_map VALUES (?, ?)", list(eva_to_key.items()))

    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT
            m.station_key,
            {map_train_cat_sql('p.train_type')} AS cat,
            UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
            {tod_sql('p.arrival_planned_time')} AS tod,
            CASE WHEN EXTRACT(ISODOW FROM p.arrival_planned_time) >= 6 THEN 1 ELSE 0 END AS is_wknd,
            {prog_sql('p.train_line_station_num')} AS prog,
            CAST(p.arrival_is_canceled AS INTEGER) AS canceled,
            {delay_bin_sql('p.delay_in_min')} AS bin,
            GREATEST(0, LEAST(180, p.delay_in_min)) AS delay_clamped,
            p.delay_in_min AS delay_raw,
            p.arrival_planned_time AS planned_ts,
            p.train_line_ride_id AS ride_id,
            p.train_line_station_num AS st_num
        FROM '{parquet_path}' p
        JOIN eva_map m ON ltrim(p.eva, '0') = m.eva_clean
        WHERE p.arrival_planned_time IS NOT NULL
          AND p.train_type != 'Bus'
          AND ({where_clause})
        """
    )

    n_events = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def fetch_agg(group_cols: list[str]) -> dict[tuple, tuple[float, np.ndarray, float]]:
        cols_sel = ", ".join(group_cols)
        grp = ", ".join(str(i + 1) for i in range(len(group_cols)))
        bin_cols = ", ".join(f"SUM(CASE WHEN canceled = 0 AND bin = {b} THEN 1 ELSE 0 END)" for b in range(15))
        sql = f"""
            SELECT {cols_sel + ',' if cols_sel else ''}
                   COUNT(*) AS n_tot,
                   SUM(canceled) AS n_can,
                   {bin_cols}
            FROM events
            {f'GROUP BY {grp}' if grp else ''}
        """
        out = {}
        for row in con.execute(sql).fetchall():
            k = tuple(row[: len(group_cols)])
            n_tot = float(row[len(group_cols)])
            n_can = float(row[len(group_cols) + 1])
            counts = np.array(row[len(group_cols) + 2 :], dtype=np.float64)
            out[k] = (n_tot, counts, n_can)
        return out

    def shrink(n_tot: float, counts: np.ndarray, n_can: float, parent_pmf: np.ndarray, parent_can: float, m: float):
        n_noncan = counts.sum()
        emp_can = n_can / n_tot if n_tot > 0 else parent_can
        p_can = (n_tot * emp_can + m * parent_can) / (n_tot + m)
        if n_noncan > 0:
            emp_pmf = counts / n_noncan
            pmf = (n_noncan * emp_pmf + m * parent_pmf) / (n_noncan + m)
        else:
            pmf = parent_pmf.copy()
        pmf = pmf / pmf.sum()
        return pmf, float(p_can)

    # Empirical bin centers from training set
    centers_rows = con.execute(
        "SELECT bin, AVG(delay_clamped) FROM events WHERE canceled = 0 GROUP BY 1 ORDER BY 1"
    ).fetchall()
    bin_centers = list(BIN_DEFAULT_CENTERS)
    for b, avg_d in centers_rows:
        if avg_d is not None:
            bin_centers[int(b)] = round(float(avg_d), 3)

    # Level 0: Global
    g_tot, g_cnt, g_can = fetch_agg([])[()]
    global_pmf = g_cnt / g_cnt.sum()
    global_can = g_can / g_tot

    # Level 1: cat
    cat_probs: dict[str, tuple[np.ndarray, float, float]] = {}
    for (cat,), (n, cnt, n_can) in fetch_agg(["cat"]).items():
        pmf, pc = shrink(n, cnt, n_can, global_pmf, global_can, M_CAT)
        cat_probs[cat] = (pmf, pc, n)

    # Level 2: (cat, tod, is_wknd)
    cat_tod_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (cat, tod, wknd), (n, cnt, n_can) in fetch_agg(["cat", "tod", "is_wknd"]).items():
        p_pmf, p_can, _ = cat_probs[cat]
        pmf, pc = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_TOD)
        cat_tod_probs[(cat, int(tod), int(wknd))] = (pmf, pc)

    # Level 3: (cat, tod, prog)
    cat_prog_probs: dict[tuple, tuple[np.ndarray, float]] = {}
    for (cat, tod, prog), (n, cnt, n_can) in fetch_agg(["cat", "tod", "prog"]).items():
        # Parent is average over wknd for (cat, tod), fallback to cat
        p_pmf, p_can, _ = cat_probs[cat]
        pmf, pc = shrink(n, cnt, n_can, p_pmf, p_can, M_CAT_PROG)
        cat_prog_probs[(cat, int(tod), int(prog))] = (pmf, pc)

    # Level 4: (station_key, cat)
    station_cat_probs: dict[tuple, tuple[np.ndarray, float, int]] = {}
    for (sk, cat), (n, cnt, n_can) in fetch_agg(["station_key", "cat"]).items():
        if n < 5:
            continue
        p_pmf, p_can, _ = cat_probs[cat]
        pmf, pc = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT)
        station_cat_probs[(sk, cat)] = (pmf, pc, int(n))

    # Level 5: (station_key, cat, tod)
    station_cat_tod_probs: dict[tuple, tuple[np.ndarray, float, int]] = {}
    for (sk, cat, tod), (n, cnt, n_can) in fetch_agg(["station_key", "cat", "tod"]).items():
        if n < 10 or (sk, cat) not in station_cat_probs:
            continue
        p_pmf, p_can, _ = station_cat_probs[(sk, cat)]
        pmf, pc = shrink(n, cnt, n_can, p_pmf, p_can, M_STATION_CAT_TOD)
        station_cat_tod_probs[(sk, cat, int(tod))] = (pmf, pc, int(n))

    # Level 6: (station_key, cat, line_clean) for high-sample lines
    line_station_probs: dict[tuple, tuple[np.ndarray, float, int]] = {}
    for (sk, cat, line), (n, cnt, n_can) in fetch_agg(["station_key", "cat", "line_clean"]).items():
        if not line or n < 20 or (sk, cat) not in station_cat_probs:
            continue
        p_pmf, p_can, _ = station_cat_probs[(sk, cat)]
        pmf, pc = shrink(n, cnt, n_can, p_pmf, p_can, M_LINE_STATION)
        line_station_probs[(sk, cat, line)] = (pmf, pc, int(n))

    # Progress multiplier relative to overall cat mean (used to adjust station_cat_tod by upstream length!)
    prog_mult: dict[tuple[str, int], float] = {}
    for cat in cat_probs:
        c_mean = float(np.dot(cat_probs[cat][0], bin_centers))
        for p in range(4):
            # Average across tod
            p_vals = [float(np.dot(cat_prog_probs[(cat, t, p)][0], bin_centers)) for t in range(5) if (cat, t, p) in cat_prog_probs]
            prog_mult[(cat, p)] = (sum(p_vals) / len(p_vals)) / max(0.5, c_mean) if p_vals else 1.0

    return {
        "n_events": int(n_events),
        "bin_centers": bin_centers,
        "global": (global_pmf, float(global_can)),
        "cat": cat_probs,
        "cat_tod": cat_tod_probs,
        "cat_prog": cat_prog_probs,
        "station_cat": station_cat_probs,
        "station_cat_tod": station_cat_tod_probs,
        "line_station": line_station_probs,
        "prog_mult": prog_mult,
    }


def predict_pmf(model: dict, station_key: str, cat: str, tod: int, wknd: int, prog: int, line_clean: str = "") -> tuple[np.ndarray, float]:
    """Hierarchical lookup matching what Rust will execute."""
    if (station_key, cat, line_clean) in model["line_station"]:
        pmf, p_can, _ = model["line_station"][(station_key, cat, line_clean)]
    elif (station_key, cat, tod) in model["station_cat_tod"]:
        pmf, p_can, _ = model["station_cat_tod"][(station_key, cat, tod)]
    elif (station_key, cat) in model["station_cat"]:
        pmf, p_can, _ = model["station_cat"][(station_key, cat)]
    elif (cat, tod, prog) in model["cat_prog"]:
        pmf, p_can = model["cat_prog"][(cat, tod, prog)]
        return pmf, p_can
    elif (cat, tod, wknd) in model["cat_tod"]:
        pmf, p_can = model["cat_tod"][(cat, tod, wknd)]
    elif cat in model["cat"]:
        pmf, p_can, _ = model["cat"][cat]
    else:
        pmf, p_can = model["global"]

    # Light weekend attenuation + upstream progress shift when using station-level PMFs
    mult = model["prog_mult"].get((cat, prog), 1.0)
    if wknd == 1:
        mult *= 0.90
    if abs(mult - 1.0) > 0.05:
        pmf = shift_pmf_scale(pmf, mult, model["bin_centers"])
    return pmf, p_can


def shift_pmf_scale(pmf: np.ndarray, mult: float, centers: list[float]) -> np.ndarray:
    """Smoothly rescale mean delay of discrete PMF by shifting mass between adjacent bins."""
    if mult <= 1.0:
        # Shrink tail smoothly toward bin 0
        alpha = max(0.65, mult)
        out = pmf * alpha
        out[0] += 1.0 - out.sum()
        return out
    else:
        # Push tiny fraction of each bin upward
        shift = min(0.35, (mult - 1.0) * 0.5)
        out = pmf * (1.0 - shift)
        out[1:] += pmf[:-1] * shift
        out[-1] += pmf[-1] * shift
        return out / out.sum()


def compute_bottlenecks_and_correlations(con: duckdb.DuckDBPyConnection) -> dict:
    """Compute per-station incremental delay bottlenecks, hub correlations, and live recovery kernel."""
    # Incremental delay added arriving at station k relative to station k-1 of same ride_id
    bottlenecks = con.execute(
        """
        WITH ordered AS (
            SELECT
                station_key,
                cat,
                ride_id,
                st_num,
                delay_clamped,
                canceled,
                LAG(delay_clamped) OVER (PARTITION BY ride_id ORDER BY st_num) AS prev_delay,
                LAG(canceled) OVER (PARTITION BY ride_id ORDER BY st_num) AS prev_canceled
            FROM events
            WHERE ride_id IS NOT NULL AND st_num IS NOT NULL
        )
        SELECT
            station_key,
            COUNT(*) AS n_events,
            AVG(canceled) AS cancel_rate,
            AVG(CASE WHEN canceled = 0 THEN delay_clamped END) AS avg_delay,
            AVG(CASE WHEN canceled = 0 THEN CAST(delay_clamped > 5 AS DOUBLE) END) AS p_gt5,
            AVG(CASE WHEN canceled = 0 THEN CAST(delay_clamped > 15 AS DOUBLE) END) AS p_gt15,
            COUNT(CASE WHEN canceled = 0 AND prev_canceled = 0 AND prev_delay IS NOT NULL THEN 1 END) AS n_delta,
            AVG(CASE WHEN canceled = 0 AND prev_canceled = 0 AND prev_delay IS NOT NULL
                     THEN delay_clamped - prev_delay END) AS avg_added_delay,
            AVG(CASE WHEN canceled = 0 AND prev_canceled = 0 AND prev_delay IS NOT NULL
                     THEN CAST((delay_clamped - prev_delay) > 5 AS DOUBLE) END) AS p_added_gt5
        FROM ordered
        GROUP BY 1
        HAVING COUNT(*) >= 100
        ORDER BY avg_added_delay DESC NULLS LAST
        """
    ).fetchall()

    bottleneck_dict = {}
    for row in bottlenecks:
        sk, n_ev, p_can, avg_d, p5, p15, n_delta, avg_add, p_add5 = row
        bottleneck_dict[sk] = {
            "n_events": int(n_ev),
            "cancel_rate": round(float(p_can or 0.0), 4),
            "avg_delay": round(float(avg_d or 0.0), 2),
            "p_gt5": round(float(p5 or 0.0), 4),
            "p_gt15": round(float(p15 or 0.0), 4),
            "n_delta": int(n_delta or 0),
            "avg_added_delay": round(float(avg_add or 0.0), 3),
            "p_added_gt5": round(float(p_add5 or 0.0), 4),
        }

    # Same-station temporal correlation (intra-class correlation across 30-min time windows at top hubs)
    corr_rows = con.execute(
        """
        WITH win AS (
            SELECT
                station_key,
                date_trunc('hour', planned_ts) + INTERVAL '30 minutes' * FLOOR(EXTRACT(MINUTE FROM planned_ts) / 30) AS w,
                COUNT(*) AS m,
                AVG(delay_clamped) AS w_mean,
                VAR_SAMP(delay_clamped) AS w_var
            FROM events
            WHERE canceled = 0 AND cat IN ('ICE', 'IC', 'RE', 'RB')
            GROUP BY 1, 2
            HAVING COUNT(*) >= 3
        ),
        st_stats AS (
            SELECT
                station_key,
                COUNT(*) AS n_win,
                VAR_SAMP(w_mean) AS between_var,
                AVG(w_var) AS within_var
            FROM win
            GROUP BY 1
            HAVING COUNT(*) >= 20
        )
        SELECT
            station_key,
            GREATEST(0.05, LEAST(0.65, COALESCE(between_var / NULLIF(between_var + within_var, 0), 0.25))) AS rho
        FROM st_stats
        """
    ).fetchall()
    station_rho = {sk: round(float(rho), 3) for sk, rho in corr_rows}

    # Live incremental recovery / propagation kernel:
    # Given current observed delay_i and remaining stops delta_k = j - i, what is mean(delay_j - delay_i) and std?
    kernel_rows = con.execute(
        """
        WITH legs AS (
            SELECT
                ride_id,
                cat,
                st_num,
                delay_clamped
            FROM events
            WHERE canceled = 0 AND ride_id IS NOT NULL AND st_num IS NOT NULL
              AND cat IN ('ICE', 'IC', 'RE', 'RB')
        ),
        pairs AS (
            SELECT
                a.cat,
                CASE
                    WHEN a.delay_clamped <= 2 THEN 0
                    WHEN a.delay_clamped <= 7 THEN 1
                    WHEN a.delay_clamped <= 15 THEN 2
                    WHEN a.delay_clamped <= 30 THEN 3
                    ELSE 4
                END AS d_bin,
                CASE
                    WHEN (b.st_num - a.st_num) <= 2 THEN 0
                    WHEN (b.st_num - a.st_num) <= 5 THEN 1
                    WHEN (b.st_num - a.st_num) <= 10 THEN 2
                    ELSE 3
                END AS hop_bin,
                (b.delay_clamped - a.delay_clamped) AS diff
            FROM legs a
            JOIN legs b ON a.ride_id = b.ride_id
             AND b.st_num > a.st_num
             AND (b.st_num - a.st_num) <= 18
        )
        SELECT
            cat, d_bin, hop_bin,
            COUNT(*) AS n,
            AVG(diff) AS mean_diff,
            STDDEV_SAMP(diff) AS std_diff
        FROM pairs
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
        """
    ).fetchall()
    recovery_kernel = {}
    for cat, d_bin, hop_bin, n, mean_d, std_d in kernel_rows:
        recovery_kernel[f"{cat}|{d_bin}|{hop_bin}"] = {
            "n": int(n),
            "mean_diff": round(float(mean_d or 0.0), 2),
            "std_diff": round(float(std_d or 4.0), 2),
        }

    return {
        "bottlenecks": bottleneck_dict,
        "station_rho": station_rho,
        "recovery_kernel": recovery_kernel,
    }


def evaluate_temporal(con: duckdb.DuckDBPyConnection, parquet_path: Path, eva_to_key: dict[str, str], train_model: dict) -> dict:
    """Strict out-of-time evaluation on Nov 24-30, 2026."""
    con.execute("CREATE OR REPLACE TEMP TABLE eva_map (eva_clean VARCHAR, station_key VARCHAR)")
    con.executemany("INSERT INTO eva_map VALUES (?, ?)", list(eva_to_key.items()))

    test_rows = con.execute(
        f"""
        SELECT
            m.station_key,
            {map_train_cat_sql('p.train_type')} AS cat,
            UPPER(REGEXP_REPLACE(COALESCE(p.line_number, ''), '\\s+', '', 'g')) AS line_clean,
            {tod_sql('p.arrival_planned_time')} AS tod,
            CASE WHEN EXTRACT(ISODOW FROM p.arrival_planned_time) >= 6 THEN 1 ELSE 0 END AS is_wknd,
            {prog_sql('p.train_line_station_num')} AS prog,
            CAST(p.arrival_is_canceled AS INTEGER) AS canceled,
            GREATEST(0, LEAST(180, p.delay_in_min)) AS delay_clamped
        FROM '{parquet_path}' p
        JOIN eva_map m ON ltrim(p.eva, '0') = m.eva_clean
        WHERE p.arrival_planned_time >= TIMESTAMP '2026-11-24 00:00:00'
          AND p.train_type != 'Bus'
        USING SAMPLE 250000 ROWS (reservoir, 42)
        """
    ).fetchall()

    centers = np.array(train_model["bin_centers"], dtype=np.float64)
    g_pmf, g_can = train_model["global"]
    g_mean = float(np.dot(g_pmf, centers))

    # Precompute CRPS weight matrix |c_i - c_j|
    diff_mat = np.abs(centers[:, None] - centers[None, :])

    def crps_discrete(pmf: np.ndarray, y: float) -> float:
        term1 = float(np.dot(pmf, np.abs(centers - y)))
        term2 = 0.5 * float(pmf @ diff_mat @ pmf)
        return term1 - term2

    g_spread = 0.5 * float(g_pmf @ diff_mat @ g_pmf)
    g_p_gt6 = float(g_pmf[5:].sum())
    g_p_gt15 = float(g_pmf[7:].sum())

    # Cache predictions by tuple key for super fast eval
    pred_cache: dict[tuple, tuple[float, float, float, float, float]] = {}

    n_all = len(test_rows)
    n_noncan = 0
    brier_can_model = 0.0
    brier_can_global = 0.0
    crps_det = 0.0
    crps_global = 0.0
    crps_model = 0.0
    mae_det = 0.0
    mae_global = 0.0
    mae_model = 0.0
    brier6_det = brier6_glob = brier6_mod = 0.0
    brier15_det = brier15_glob = brier15_mod = 0.0

    for sk, cat, line_clean, tod, wknd, prog, canceled, y in test_rows:
        key = (sk, cat, line_clean, tod, wknd, prog)
        cached = pred_cache.get(key)
        if cached is None:
            pmf, p_can = predict_pmf(train_model, sk, cat, tod, wknd, prog, line_clean)
            mean_d = float(np.dot(pmf, centers))
            spread = 0.5 * float(pmf @ diff_mat @ pmf)
            p_gt6 = float(pmf[5:].sum())
            p_gt15 = float(pmf[7:].sum())
            cached = (pmf, p_can, mean_d, spread, p_gt6, p_gt15)
            pred_cache[key] = cached
        pmf, p_can, mean_d, spread, p_gt6, p_gt15 = cached

        brier_can_model += (p_can - canceled) ** 2
        brier_can_global += (g_can - canceled) ** 2

        if canceled == 0:
            n_noncan += 1
            yf = float(y)
            crps_det += yf  # deterministic predicts 0 delay with point mass
            crps_global += float(np.dot(g_pmf, np.abs(centers - yf))) - g_spread
            crps_model += float(np.dot(pmf, np.abs(centers - yf))) - spread

            mae_det += yf
            mae_global += abs(g_mean - yf)
            mae_model += abs(mean_d - yf)

            ind6 = 1.0 if yf > 6.0 else 0.0
            ind15 = 1.0 if yf > 15.0 else 0.0
            brier6_det += (0.0 - ind6) ** 2
            brier6_glob += (g_p_gt6 - ind6) ** 2
            brier6_mod += (p_gt6 - ind6) ** 2
            brier15_det += (0.0 - ind15) ** 2
            brier15_glob += (g_p_gt15 - ind15) ** 2
            brier15_mod += (p_gt15 - ind15) ** 2

    return {
        "n_test_total": n_all,
        "n_test_noncanceled": n_noncan,
        "brier_cancel_global": round(brier_can_global / n_all, 5),
        "brier_cancel_model": round(brier_can_model / n_all, 5),
        "crps_deterministic": round(crps_det / n_noncan, 4),
        "crps_global_prior": round(crps_global / n_noncan, 4),
        "crps_model": round(crps_model / n_noncan, 4),
        "mae_deterministic": round(mae_det / n_noncan, 4),
        "mae_global_prior": round(mae_global / n_noncan, 4),
        "mae_model": round(mae_model / n_noncan, 4),
        "brier_gt6_deterministic": round(brier6_det / n_noncan, 5),
        "brier_gt6_global": round(brier6_glob / n_noncan, 5),
        "brier_gt6_model": round(brier6_mod / n_noncan, 5),
        "brier_gt15_deterministic": round(brier15_det / n_noncan, 5),
        "brier_gt15_global": round(brier15_glob / n_noncan, 5),
        "brier_gt15_model": round(brier15_mod / n_noncan, 5),
    }


def export_model_json(full_model: dict, station_info: dict, extra: dict, eval_metrics: dict, out_path: Path) -> None:
    def encode_pmf(pmf: np.ndarray, p_can: float) -> dict:
        return {
            "pmf": [round(float(x), 6) for x in pmf],
            "p_cancel": round(float(p_can), 5),
        }

    payload = {
        "meta": {
            "source": "piebro/deutsche-bahn-data data-2026-11.parquet",
            "n_events": full_model["n_events"],
            "bin_upper": BIN_UPPER,
            "bin_centers": full_model["bin_centers"],
            "bin_labels": BIN_LABELS,
            "tod_names": TOD_NAMES,
            "prog_names": PROG_NAMES,
            "evaluation_nov24_30": eval_metrics,
        },
        "global": encode_pmf(*full_model["global"]),
        "cat": {k: encode_pmf(v[0], v[1]) for k, v in full_model["cat"].items()},
        "cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode_pmf(*v) for k, v in full_model["cat_tod"].items()},
        "cat_prog": {f"{k[0]}|{k[1]}|{k[2]}": encode_pmf(*v) for k, v in full_model["cat_prog"].items()},
        "station_cat": {f"{k[0]}|{k[1]}": encode_pmf(v[0], v[1]) for k, v in full_model["station_cat"].items()},
        "station_cat_tod": {f"{k[0]}|{k[1]}|{k[2]}": encode_pmf(v[0], v[1]) for k, v in full_model["station_cat_tod"].items()},
        "line_station": {f"{k[0]}|{k[1]}|{k[2]}": encode_pmf(v[0], v[1]) for k, v in full_model["line_station"].items()},
        "prog_mult": {f"{k[0]}|{k[1]}": round(float(v), 4) for k, v in full_model["prog_mult"].items()},
        "station_meta": station_info["station_meta"],
        "gtfs_norm_to_key": station_info["gtfs_norm_to_key"],
        "gtfs_id_to_key": station_info["gtfs_id_to_key"],
        "bottlenecks": extra["bottlenecks"],
        "station_rho": extra["station_rho"],
        "recovery_kernel": extra["recovery_kernel"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"[ok] Exported delay model JSON -> {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MiB)")


def write_eval_doc(eval_metrics: dict, full_model: dict, extra: dict, station_info: dict, out_path: Path) -> None:
    top_bn = sorted(
        [(k, v) for k, v in extra["bottlenecks"].items() if v["n_events"] >= 1000],
        key=lambda kv: kv[1]["avg_added_delay"],
        reverse=True,
    )[:15]
    lines = [
        "# Delay Model Evaluation Report (Nov 2026 DB Operational History)",
        "",
        "## Dataset & Temporal Split",
        f"- **Source:** `piebro/deutsche-bahn-data/monthly_processed_data/data-2026-11.parquet` (CC BY 4.0 / DB IRIS)",
        f"- **Total modeled rail arrival events:** {full_model['n_events']:,}",
        f"- **Train split:** 2026-11-01 to 2026-11-23",
        f"- **Held-out test split:** 2026-11-24 to 2026-11-30 ({eval_metrics['n_test_total']:,} sampled events; {eval_metrics['n_test_noncanceled']:,} non-canceled)",
        f"- **GTFS Parent Stations Matched:** {len(station_info['gtfs_norm_to_key']):,} normalized GTFS station names mapped to Parquet EVA stations",
        "",
        "## Held-Out Calibration & Accuracy Metrics",
        "",
        "| Metric | Deterministic (0 min) | Global Empirical Prior | Hierarchical Empirical-Bayes PMF |",
        "| :--- | ---: | ---: | ---: |",
        f"| **CRPS (min, lower is better)** | {eval_metrics['crps_deterministic']:.4f} | {eval_metrics['crps_global_prior']:.4f} | **{eval_metrics['crps_model']:.4f}** |",
        f"| **MAE (min, lower is better)** | {eval_metrics['mae_deterministic']:.4f} | {eval_metrics['mae_global_prior']:.4f} | **{eval_metrics['mae_model']:.4f}** |",
        f"| **Brier Score (>6 min delay)** | {eval_metrics['brier_gt6_deterministic']:.5f} | {eval_metrics['brier_gt6_global']:.5f} | **{eval_metrics['brier_gt6_model']:.5f}** |",
        f"| **Brier Score (>15 min delay)** | {eval_metrics['brier_gt15_deterministic']:.5f} | {eval_metrics['brier_gt15_global']:.5f} | **{eval_metrics['brier_gt15_model']:.5f}** |",
        f"| **Brier Score (Cancellation)** | — | {eval_metrics['brier_cancel_global']:.5f} | **{eval_metrics['brier_cancel_model']:.5f}** |",
        "",
        "## Top Delay-Inflicting Stations (n >= 1,000 arrivals, sorted by empirical incremental delay added)",
        "",
        "| Station | Canonical Name | Arrivals | Avg Delay (m) | Added Delay (m) | P(>5m) | Cancel % |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk, v in top_bn:
        cname = station_info["station_meta"].get(sk, {}).get("canonical_name", sk)
        lines.append(
            f"| `{sk}` | {cname} | {v['n_events']:,} | {v['avg_delay']:.2f} | +{v['avg_added_delay']:.2f} | {100*v['p_gt5']:.1f}% | {100*v['cancel_rate']:.2f}% |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] Wrote evaluation report -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=RAW_DIR / "data-2026-11.parquet")
    parser.add_argument("--out", type=Path, default=PROC_DIR / "delay_model.json")
    args = parser.parse_args()

    t0 = time.time()
    con = duckdb.connect()
    print("[1/5] Building station & spatial EVA index...")
    eva_to_key, station_info = build_station_index(con, args.parquet)
    print(f"      Mapped {len(eva_to_key)} EVAs -> {len(station_info['station_meta'])} canonical stations; {len(station_info['gtfs_norm_to_key'])} GTFS names matched.")

    print("[2/5] Fitting train split (2026-11-01 .. 2026-11-23)...")
    train_model = fit_hierarchy(con, args.parquet, eva_to_key, "p.arrival_planned_time < TIMESTAMP '2026-11-24 00:00:00'")
    print(f"      Train events: {train_model['n_events']:,}")

    print("[3/5] Evaluating on held-out week (2026-11-24 .. 2026-11-30)...")
    eval_metrics = evaluate_temporal(con, args.parquet, eva_to_key, train_model)
    print("      Eval metrics:", eval_metrics)

    print("[4/5] Refitting on full Nov 2026 dataset + bottlenecks/correlations/recovery...")
    full_model = fit_hierarchy(con, args.parquet, eva_to_key, "TRUE")
    extra = compute_bottlenecks_and_correlations(con)
    print(f"      Bottlenecks: {len(extra['bottlenecks'])}, Station rhos: {len(extra['station_rho'])}, Kernel cells: {len(extra['recovery_kernel'])}")

    print("[5/5] Exporting model JSON & evaluation markdown...")
    export_model_json(full_model, station_info, extra, eval_metrics, args.out)
    write_eval_doc(eval_metrics, full_model, extra, station_info, args.out.parent / "MODEL_EVALUATION.md")
    print(f"[done] Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
