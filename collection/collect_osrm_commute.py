"""
INF 304 Final Project — Topic C1 (Student Housing)
Real-Road Commute Time Collector via Open Source Routing Machine (OSRM) Public API.

Computes real road distances (km) and driving commute durations (minutes) from each
unique listing coordinate to:
  1) Its nearest university campus (and all 12 Almaty campuses for Almaty listings),
  2) All 12 Almaty Metro Line 1 stations (including Kalkaman, opened Dec 1, 2026).

Uses OSRM Table API (/table/v1/driving) in polite batches (<=35 origins per request,
1.05s delay, academic User-Agent) and caches results to data/raw/osrm_commute_cache.csv
so downstream cleaning/notebook/dashboard runs work 100% offline.
"""
from __future__ import annotations

import math
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
CACHE_PATH = RAW_DIR / "osrm_commute_cache.csv"

OSRM_TABLE_URL = "https://router.project-osrm.org/table/v1/driving/{coords}"
HEADERS = {
    "User-Agent": "SDU-INF304-StudentHousing-Research/1.0 (Academic Project; polite-batch)"
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def query_osrm_table(
    origins: list[tuple[float, float]],
    destinations: list[tuple[float, float]],
    timeout: int = 20,
) -> tuple[list[list[float | None]] | None, list[list[float | None]] | None]:
    """Query OSRM Table API returning (durations_sec, distances_m) matrices."""
    all_pts = origins + destinations
    coords_str = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in all_pts)
    src_idx = ";".join(str(i) for i in range(len(origins)))
    dst_idx = ";".join(str(len(origins) + j) for j in range(len(destinations)))
    url = OSRM_TABLE_URL.format(coords=coords_str)
    params = {
        "sources": src_idx,
        "destinations": dst_idx,
        "annotations": "duration,distance",
    }
    for attempt in range(2):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                js = resp.json()
                if js.get("code") == "Ok":
                    return js.get("durations"), js.get("distances")
            elif resp.status_code == 429:
                time.sleep(2.0)
        except requests.RequestException:
            time.sleep(1.0)
    return None, None


def collect_osrm_commutes(force: bool = False) -> pd.DataFrame:
    if CACHE_PATH.exists() and not force:
        cached = pd.read_csv(CACHE_PATH)
        if len(cached) > 0 and "osrm_drive_uni_min" in cached.columns:
            print(f"Loaded existing OSRM commute cache: {len(cached)} unique coords ({CACHE_PATH.name})")
            return cached

    df = pd.read_csv(CLEAN_DIR / "listings_clean.csv")
    with sqlite3.connect(BASE_DIR / "data" / "student_housing.sqlite") as conn:
        unis = pd.read_sql_query("SELECT * FROM universities", conn)
        metro = pd.read_sql_query("SELECT * FROM almaty_metro", conn)

    uni_lookup = {
        row["short_name"]: (float(row["lat"]), float(row["lon"]))
        for _, row in unis.iterrows()
    }
    almaty_unis = unis[unis["city"].str.contains("Алматы")].reset_index(drop=True)  # incl. 'Алматы (Каскелен)' = SDU
    almaty_uni_pts = [(float(r["lat"]), float(r["lon"])) for _, r in almaty_unis.iterrows()]
    almaty_uni_names = almaty_unis["short_name"].tolist()

    metro_pts = [(float(r["lat"]), float(r["lon"])) for _, r in metro.iterrows()]
    metro_names = metro["station"].tolist()

    # Deduplicate by (lat_r, lon_r, nearest_uni_short, is_almaty).
    # Only REAL listing pins are routed: district-centroid coordinates are not the flat's location.
    df = df[df["coord_precision"] == "exact_gps"].copy()
    df["lat_r"] = df["lat"].round(4)
    df["lon_r"] = df["lon"].round(4)
    uniq = (
        df[["lat_r", "lon_r", "is_almaty", "nearest_uni_short"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"Querying OSRM Table API for {len(uniq)} unique exact-GPS coordinates (from {len(df)} exact-GPS listings)...")

    records: list[dict] = []
    api_ok = 0
    fallback_n = 0

    # 1) Almaty coordinates: batch against all 12 Almaty universities + 12 Metro stations
    alm = uniq[uniq["is_almaty"].astype(bool)].reset_index(drop=True)
    batch_size = 35
    for start in range(0, len(alm), batch_size):
        chunk = alm.iloc[start : start + batch_size]
        origins = [(float(r["lat_r"]), float(r["lon_r"])) for _, r in chunk.iterrows()]

        durs_u, dists_u = query_osrm_table(origins, almaty_uni_pts)
        time.sleep(1.05)
        durs_m, dists_m = query_osrm_table(origins, metro_pts)
        time.sleep(1.05)

        for i, (_, r) in enumerate(chunk.iterrows()):
            lat, lon = float(r["lat_r"]), float(r["lon_r"])
            u_short = str(r["nearest_uni_short"])
            u_idx = almaty_uni_names.index(u_short)  # no silent fallback: unknown campus must raise

            # University commute (pick minimum driving time or nearest_uni_short)
            if durs_u is not None and dists_u is not None and durs_u[i][u_idx] is not None:
                drive_u_min = round(float(durs_u[i][u_idx]) / 60.0, 2)
                road_u_km = round(float(dists_u[i][u_idx]) / 1000.0, 3)
                # Also find fastest-to-reach Almaty campus
                valid_u = [(j, durs_u[i][j]) for j in range(len(almaty_uni_names)) if durs_u[i][j] is not None]
                if valid_u:
                    best_j, best_sec = min(valid_u, key=lambda x: x[1])
                    fastest_uni = almaty_uni_names[best_j]
                    fastest_uni_min = round(float(best_sec) / 60.0, 2)
                else:
                    fastest_uni, fastest_uni_min = u_short, drive_u_min
                src_flag = "osrm_api"
                api_ok += 1
            else:
                ulat, ulon = uni_lookup.get(u_short, almaty_uni_pts[0])
                h_km = haversine_km(lat, lon, ulat, ulon)
                road_u_km = round(h_km * 1.32, 3)
                drive_u_min = round(road_u_km / 28.0 * 60.0, 2)
                fastest_uni, fastest_uni_min = u_short, drive_u_min
                src_flag = "haversine_fallback"
                fallback_n += 1

            # Nearest metro by road duration
            if durs_m is not None and dists_m is not None:
                valid_m = [
                    (j, durs_m[i][j], dists_m[i][j])
                    for j in range(len(metro_names))
                    if durs_m[i][j] is not None and dists_m[i][j] is not None
                ]
                if valid_m:
                    mj, msec, mdist = min(valid_m, key=lambda x: x[1])
                    drive_m_min = round(float(msec) / 60.0, 2)
                    road_m_km = round(float(mdist) / 1000.0, 3)
                    walk_m_min = round(road_m_km / 4.8 * 60.0, 1)  # 4.8 km/h average walking speed
                else:
                    drive_m_min = np.nan
                    road_m_km = np.nan
                    walk_m_min = np.nan
            else:
                dists_h = [haversine_km(lat, lon, mlat, mlon) for mlat, mlon in metro_pts]
                road_m_km = round(min(dists_h) * 1.30, 3)
                drive_m_min = round(road_m_km / 28.0 * 60.0, 2)
                walk_m_min = round(road_m_km / 4.8 * 60.0, 1)

            records.append(
                {
                    "lat_r": lat,
                    "lon_r": lon,
                    "nearest_uni_short": u_short,
                    "osrm_drive_uni_min": drive_u_min,
                    "osrm_road_uni_km": road_u_km,
                    "osrm_fastest_uni": fastest_uni,
                    "osrm_fastest_uni_min": fastest_uni_min,
                    "osrm_drive_metro_min": drive_m_min,
                    "osrm_road_metro_km": road_m_km,
                    "est_walk_metro_min": walk_m_min,
                    "commute_source": src_flag,
                }
            )

    # 2) Non-Almaty coordinates: group by nearest_uni_short and batch to that campus
    non_alm = uniq[~uniq["is_almaty"].astype(bool)].reset_index(drop=True)
    for u_short, grp in non_alm.groupby("nearest_uni_short"):
        u_pt = uni_lookup.get(str(u_short))
        grp_list = grp.reset_index(drop=True)
        for start in range(0, len(grp_list), batch_size):
            chunk = grp_list.iloc[start : start + batch_size]
            origins = [(float(r["lat_r"]), float(r["lon_r"])) for _, r in chunk.iterrows()]
            durs_u, dists_u = (None, None)
            if u_pt is not None:
                durs_u, dists_u = query_osrm_table(origins, [u_pt])
                time.sleep(1.05)

            for i, (_, r) in enumerate(chunk.iterrows()):
                lat, lon = float(r["lat_r"]), float(r["lon_r"])
                if durs_u is not None and dists_u is not None and durs_u[i][0] is not None:
                    drive_u_min = round(float(durs_u[i][0]) / 60.0, 2)
                    road_u_km = round(float(dists_u[i][0]) / 1000.0, 3)
                    src_flag = "osrm_api"
                    api_ok += 1
                else:
                    h_km = haversine_km(lat, lon, u_pt[0], u_pt[1]) if u_pt else 5.0
                    road_u_km = round(h_km * 1.32, 3)
                    drive_u_min = round(road_u_km / 28.0 * 60.0, 2)
                    src_flag = "haversine_fallback"
                    fallback_n += 1

                records.append(
                    {
                        "lat_r": lat,
                        "lon_r": lon,
                        "nearest_uni_short": str(u_short),
                        "osrm_drive_uni_min": drive_u_min,
                        "osrm_road_uni_km": road_u_km,
                        "osrm_fastest_uni": str(u_short),
                        "osrm_fastest_uni_min": drive_u_min,
                        "osrm_drive_metro_min": np.nan,
                        "osrm_road_metro_km": np.nan,
                        "est_walk_metro_min": np.nan,
                        "commute_source": src_flag,
                    }
                )

    out_df = pd.DataFrame(records).drop_duplicates(subset=["lat_r", "lon_r", "nearest_uni_short"])
    out_df.to_csv(CACHE_PATH, index=False, encoding="utf-8-sig")
    print(
        f"Saved OSRM commute cache: {len(out_df)} unique coords "
        f"(osrm_api={api_ok}, haversine_fallback={fallback_n}) -> {CACHE_PATH}"
    )
    return out_df


if __name__ == "__main__":
    collect_osrm_commutes(force=True)
