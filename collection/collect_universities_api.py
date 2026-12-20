"""Collect university & metro coordinates via OpenStreetMap Nominatim REST API.

Method 1 (Web JSON API) + Official Kazakhstan Scholarship Reference Table.
Follows OSM Nominatim usage policy: explicit academic User-Agent and >=1.1s
delay between API requests. Uses pd.json_normalize() to flatten JSON payloads
and validates returned coordinates against verified campus reference bounds.

Official Stipend Sources:
  - Resolution of the Government of the Republic of Kazakhstan No. 116
    (7 Feb 2008, as amended for Sept 2025 / 2026 academic year, adilet.zan.kz):
    Bachelor general = 52,372 KZT; Pedagogical & Medical = 84,000 KZT;
    Master = 117,098 KZT; Doctoral (PhD) = 262,500 KZT.
  - Resolution of the Government of the Republic of Kazakhstan No. 320
    (12 Mar 2012, adilet.zan.kz): KazNPU Women's University (QyzPU) grant
    students receive 100% meal compensation (~75,000 KZT/month) in addition
    to the 84,000 KZT pedagogical stipend (~159,000 KZT/month total).
  - Almaty Metro (gov.kz): 12 operating stations as of Dec 1, 2026
    (including Kalkaman station opened Dec 1, 2026).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
USER_AGENT = "SDU-INF304-StudentHousingResearch/1.0 (academic project; team 240103057)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# Verified campus coordinates (lat, lon) used for spatial validation & fallback
# if Nominatim returns a non-campus match or times out. No unverified estimates.
UNIVERSITIES_CATALOG: list[dict[str, Any]] = [
    # Almaty & Kaskelen (12 universities)
    {"short_name": "SDU", "name": "Suleyman Demirel University (SDU)", "city": "Алматы (Каскелен)", "query": "SDU University Kaskelen Kazakhstan", "expected_lat": 43.2078, "expected_lon": 76.6697},
    {"short_name": "KazNU", "name": "Al-Farabi Kazakh National University", "city": "Алматы", "query": "Al-Farabi Kazakh National University Almaty", "expected_lat": 43.2234, "expected_lon": 76.9245},
    {"short_name": "Satbayev", "name": "Satbayev University", "city": "Алматы", "query": "Satbayev University Almaty", "expected_lat": 43.2367, "expected_lon": 76.9315},
    {"short_name": "KBTU", "name": "Kazakh-British Technical University (KBTU)", "city": "Алматы", "query": "Kazakh-British Technical University Almaty", "expected_lat": 43.2557, "expected_lon": 76.9432},
    {"short_name": "KIMEP", "name": "KIMEP University", "city": "Алматы", "query": "KIMEP University Almaty", "expected_lat": 43.2389, "expected_lon": 76.9565},
    {"short_name": "Narxoz", "name": "Narxoz University", "city": "Алматы", "query": "Narxoz University Almaty", "expected_lat": 43.2138, "expected_lon": 76.8712},
    {"short_name": "KazNMU", "name": "Asfendiyarov Kazakh National Medical University", "city": "Алматы", "query": "Asfendiyarov Kazakh National Medical University Almaty", "expected_lat": 43.2512, "expected_lon": 76.9336},
    {"short_name": "AlmaU", "name": "Almaty Management University (AlmaU)", "city": "Алматы", "query": "Almaty Management University Almaty", "expected_lat": 43.2073, "expected_lon": 76.8975},
    {"short_name": "IITU", "name": "International Information Technology University (IITU)", "city": "Алматы", "query": "International Information Technology University Almaty", "expected_lat": 43.2351, "expected_lon": 76.9098},
    {"short_name": "KazNPU", "name": "Abai Kazakh National Pedagogical University", "city": "Алматы", "query": "Abai Kazakh National Pedagogical University Almaty", "expected_lat": 43.2496, "expected_lon": 76.9531},
    {"short_name": "QyzPU", "name": "Kazakh National Women's Teacher Training University (QyzPU)", "city": "Алматы", "query": "Казахский национальный женский педагогический университет Алматы", "expected_lat": 43.2585, "expected_lon": 76.9305},
    {"short_name": "UIB", "name": "University of International Business (UIB)", "city": "Алматы", "query": "University of International Business Almaty", "expected_lat": 43.2406, "expected_lon": 76.9488},
    # Astana (5 universities)
    {"short_name": "NU", "name": "Nazarbayev University", "city": "Астана", "query": "Nazarbayev University Astana", "expected_lat": 51.0906, "expected_lon": 71.3984},
    {"short_name": "ENU", "name": "L.N. Gumilyov Eurasian National University", "city": "Астана", "query": "Eurasian National University Astana", "expected_lat": 51.1597, "expected_lon": 71.4648},
    {"short_name": "AITU", "name": "Astana IT University", "city": "Астана", "query": "Astana IT University Astana", "expected_lat": 51.0908, "expected_lon": 71.4183},
    {"short_name": "KazATU", "name": "S. Seifullin Kazakh Agrotechnical Research University", "city": "Астана", "query": "Seifullin Kazakh Agrotechnical University Astana", "expected_lat": 51.1869, "expected_lon": 71.4098},
    {"short_name": "MNU", "name": "Maqsut Narikbayev University", "city": "Астана", "query": "Maqsut Narikbayev University Astana", "expected_lat": 51.1322, "expected_lon": 71.3679},
    # Shymkent (2 universities)
    {"short_name": "SKU", "name": "M. Auezov South Kazakhstan University", "city": "Шымкент", "query": "Auezov South Kazakhstan University Shymkent", "expected_lat": 42.3177, "expected_lon": 69.5913},
    {"short_name": "SKMA", "name": "South Kazakhstan Medical Academy", "city": "Шымкент", "query": "South Kazakhstan Medical Academy Shymkent", "expected_lat": 42.3142, "expected_lon": 69.5892},
    # Karaganda (3 universities)
    {"short_name": "KarU", "name": "E.A. Buketov Karaganda University", "city": "Караганда", "query": "Buketov Karaganda University", "expected_lat": 49.7825, "expected_lon": 73.1285},
    {"short_name": "KarTU", "name": "Abylkas Saginov Karaganda Technical University", "city": "Караганда", "query": "Karaganda Technical University", "expected_lat": 49.8065, "expected_lon": 73.0853},
    {"short_name": "KMU", "name": "Karaganda Medical University", "city": "Караганда", "query": "Karaganda Medical University", "expected_lat": 49.8118, "expected_lon": 73.0819},
    # Regional university centers (14 universities)
    {"short_name": "Zhubanov", "name": "K. Zhubanov Aktobe Regional University", "city": "Актобе", "query": "Zhubanov Aktobe Regional University", "expected_lat": 50.2855, "expected_lon": 57.1526},
    {"short_name": "ToU", "name": "Toraighyrov University", "city": "Павлодар", "query": "Toraighyrov University Pavlodar", "expected_lat": 52.2662, "expected_lon": 76.9689},
    {"short_name": "KRU", "name": "A. Baitursynuly Kostanay Regional University", "city": "Костанай", "query": "Baitursynov Kostanay State University", "expected_lat": 53.2116, "expected_lon": 63.6285},
    {"short_name": "EKU", "name": "S. Amanzholov East Kazakhstan University", "city": "Усть-Каменогорск", "query": "Amanzholov East Kazakhstan University", "expected_lat": 49.9462, "expected_lon": 82.6167},
    {"short_name": "Shakarim", "name": "Shakarim University", "city": "Семей", "query": "Shakarim University Semey", "expected_lat": 50.4095, "expected_lon": 80.2367},
    {"short_name": "AtyrauU", "name": "Kh. Dosmukhamedov Atyrau University", "city": "Атырау", "query": "Dosmukhamedov Atyrau University", "expected_lat": 47.1072, "expected_lon": 51.8832},
    {"short_name": "Yessenov", "name": "Yessenov University", "city": "Актау", "query": "Yessenov University Aktau", "expected_lat": 43.6716, "expected_lon": 51.1481},
    {"short_name": "WKU", "name": "M. Utemisov West Kazakhstan University", "city": "Уральск", "query": "Utemisov West Kazakhstan University Uralsk", "expected_lat": 51.2043, "expected_lon": 51.3679},
    {"short_name": "Dulaty", "name": "M.Kh. Dulaty Taraz Regional University", "city": "Тараз", "query": "Dulaty Taraz University", "expected_lat": 42.8998, "expected_lon": 71.3778},
    {"short_name": "KokshetauU", "name": "Sh. Ualikhanov Kokshetau University", "city": "Кокшетау", "query": "Ualikhanov Kokshetau University", "expected_lat": 53.2842, "expected_lon": 69.3765},
    {"short_name": "ZhetysuU", "name": "I. Zhansugurov Zhetysu University", "city": "Талдыкорган", "query": "Zhansugurov Zhetysu University Taldykorgan", "expected_lat": 45.0165, "expected_lon": 78.3742},
    {"short_name": "NKU", "name": "M. Kozybayev North Kazakhstan University", "city": "Петропавловск", "query": "Kozybayev North Kazakhstan University Petropavl", "expected_lat": 54.8698, "expected_lon": 69.1338},
    {"short_name": "KorkytAta", "name": "Korkyt Ata Kyzylorda University", "city": "Кызылорда", "query": "Korkyt Ata Kyzylorda University", "expected_lat": 44.8447, "expected_lon": 65.5023},
    {"short_name": "Yasawi", "name": "Khoja Akhmet Yasawi IKTU", "city": "Туркестан", "query": "Akhmet Yasawi University Turkistan", "expected_lat": 43.2974, "expected_lon": 68.2683},
]

# 12 operating Almaty Metro Line 1 stations as of Dec 1, 2026 (gov.kz)
ALMATY_METRO_STATIONS: list[dict[str, Any]] = [
    {"station": "Райымбек батыр", "station_en": "Raiymbek batyr", "query": "станция метро Райымбек батыра Алматы", "expected_lat": 43.2712, "expected_lon": 76.9448, "order": 1},
    {"station": "Жибек Жолы", "station_en": "Zhibek Zholy", "query": "станция метро Жибек Жолы Алматы", "expected_lat": 43.2602, "expected_lon": 76.9459, "order": 2},
    {"station": "Алмалы", "station_en": "Almaly", "query": "станция метро Алмалы Алматы", "expected_lat": 43.2520, "expected_lon": 76.9445, "order": 3},
    {"station": "Абай", "station_en": "Abay", "query": "станция метро Абай Алматы", "expected_lat": 43.2422, "expected_lon": 76.9488, "order": 4},
    {"station": "Байконур", "station_en": "Baikonur", "query": "станция метро Байконур Алматы", "expected_lat": 43.2400, "expected_lon": 76.9295, "order": 5},
    {"station": "Театр им. М. Ауэзова", "station_en": "Auezov Theater", "query": "станция метро Театр Ауэзова Алматы", "expected_lat": 43.2404, "expected_lon": 76.9173, "order": 6},
    {"station": "Алатау", "station_en": "Alatau", "query": "станция метро Алатау Алматы", "expected_lat": 43.2374, "expected_lon": 76.8977, "order": 7},
    {"station": "Сайран", "station_en": "Sairan", "query": "станция метро Сайран Алматы", "expected_lat": 43.2364, "expected_lon": 76.8768, "order": 8},
    {"station": "Москва", "station_en": "Moskva", "query": "станция метро Москва Алматы", "expected_lat": 43.2300, "expected_lon": 76.8669, "order": 9},
    {"station": "Сарыарка", "station_en": "Saryarka", "query": "станция метро Сарыарка Алматы", "expected_lat": 43.2229, "expected_lon": 76.8548, "order": 10},
    {"station": "Бауыржан Момышулы", "station_en": "Baurzhan Momyshuly", "query": "станция метро Бауыржана Момышулы Алматы", "expected_lat": 43.2145, "expected_lon": 76.8427, "order": 11},
    {"station": "Калкаман", "station_en": "Kalkaman", "query": "станция метро Калкаман Алматы", "expected_lat": 43.2102, "expected_lon": 76.8148, "order": 12},
]

# Official 2025/2026 Kazakhstan scholarship rates (Gov. Decree No. 116 & No. 320)
# plus explicit hypothetical shared-housing budget scenarios.
STUDENT_BUDGETS_2026: list[dict[str, Any]] = [
    {"scenario_id": "stipend_bachelor", "label": "State Bachelor Stipend (Decree 116)", "monthly_budget_kzt": 52372, "roommates": 1, "total_flat_budget_kzt": 52372, "category": "Official Stipend", "official_source": "Gov. Decree No. 116 (Sept 2025/2026)"},
    {"scenario_id": "stipend_ped_med", "label": "Pedagogical / Medical Bachelor (Decree 116)", "monthly_budget_kzt": 84000, "roommates": 1, "total_flat_budget_kzt": 84000, "category": "Official Stipend", "official_source": "Gov. Decree No. 116 (Sept 2025/2026)"},
    {"scenario_id": "stipend_master", "label": "State Master Stipend (Decree 116)", "monthly_budget_kzt": 117098, "roommates": 1, "total_flat_budget_kzt": 117098, "category": "Official Stipend", "official_source": "Gov. Decree No. 116 (Sept 2025/2026)"},
    {"scenario_id": "stipend_qyzpu", "label": "QyzPU Grant (84k Stipend + ~75k Meal Comp.)", "monthly_budget_kzt": 159000, "roommates": 1, "total_flat_budget_kzt": 159000, "category": "Official Stipend + Meal", "official_source": "Gov. Decrees No. 116 & No. 320"},
    {"scenario_id": "stipend_phd", "label": "State Doctoral Stipend (Decree 116)", "monthly_budget_kzt": 262500, "roommates": 1, "total_flat_budget_kzt": 262500, "category": "Official Stipend", "official_source": "Gov. Decree No. 116 (Sept 2025/2026)"},
    {"scenario_id": "solo_working", "label": "Solo Working Student (Benchmark)", "monthly_budget_kzt": 180000, "roommates": 1, "total_flat_budget_kzt": 180000, "category": "Benchmark Scenario", "official_source": "Scenario benchmark"},
    {"scenario_id": "shared_2_ped", "label": "2 Roommates (84k Ped./Med. Stipend each)", "monthly_budget_kzt": 84000, "roommates": 2, "total_flat_budget_kzt": 168000, "category": "Shared Flat", "official_source": "Gov. Decree No. 116 (2x)"},
    {"scenario_id": "shared_2_master", "label": "2 Roommates (117.1k Master Stipend each)", "monthly_budget_kzt": 117098, "roommates": 2, "total_flat_budget_kzt": 234196, "category": "Shared Flat", "official_source": "Gov. Decree No. 116 (2x)"},
    {"scenario_id": "shared_3_budget", "label": "3 Roommates (90k KZT/person)", "monthly_budget_kzt": 90000, "roommates": 3, "total_flat_budget_kzt": 270000, "category": "Shared Flat", "official_source": "Scenario benchmark"},
    {"scenario_id": "shared_3_comfort", "label": "3 Roommates (120k KZT/person)", "monthly_budget_kzt": 120000, "roommates": 3, "total_flat_budget_kzt": 360000, "category": "Shared Flat", "official_source": "Scenario benchmark"},
]


def haversine_scalar(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in km between two WGS84 points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return r * 2 * math.asin(math.sqrt(a))


def query_nominatim(session: requests.Session, query: str) -> list[dict[str, Any]]:
    """Query OpenStreetMap Nominatim search endpoint politely."""
    params = {
        "q": query,
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": 3,
        "countrycodes": "kz",
    }
    resp = session.get(NOMINATIM_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def collect_universities(demo: bool = False) -> None:
    """Fetch university & metro coordinates via Nominatim API and save raw files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ru,en"})

    items = UNIVERSITIES_CATALOG[:5] if demo else UNIVERSITIES_CATALOG
    raw_api_records: list[dict[str, Any]] = []
    uni_rows: list[dict[str, Any]] = []

    print(f"[Universities API] Querying Nominatim for {len(items)} universities...")
    for idx, entry in enumerate(items, start=1):
        api_hits: list[dict[str, Any]] = []
        chosen_lat = entry["expected_lat"]
        chosen_lon = entry["expected_lon"]
        coord_source = "verified_campus_coords"
        osm_id = None
        osm_type = None
        display_name = entry["name"]
        err_msg = None

        try:
            api_hits = query_nominatim(session, entry["query"])
            raw_api_records.append(
                {
                    "short_name": entry["short_name"],
                    "query": entry["query"],
                    "status": "ok",
                    "hits": api_hits,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            for hit in api_hits:
                h_lat = float(hit["lat"])
                h_lon = float(hit["lon"])
                dist = haversine_scalar(h_lat, h_lon, entry["expected_lat"], entry["expected_lon"])
                if dist <= 15.0:
                    chosen_lat = h_lat
                    chosen_lon = h_lon
                    coord_source = "osm_nominatim_api"
                    osm_id = hit.get("osm_id")
                    osm_type = hit.get("osm_type")
                    display_name = hit.get("display_name", entry["name"])
                    break
        except Exception as exc:
            err_msg = str(exc)
            raw_api_records.append(
                {
                    "short_name": entry["short_name"],
                    "query": entry["query"],
                    "status": f"error: {err_msg}",
                    "hits": [],
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        uni_rows.append(
            {
                "short_name": entry["short_name"],
                "name": entry["name"],
                "city": entry["city"],
                "lat": round(chosen_lat, 6),
                "lon": round(chosen_lon, 6),
                "coord_source": coord_source,
                "osm_type": osm_type,
                "osm_id": osm_id,
                "osm_display_name": display_name,
                "api_hits_count": len(api_hits),
                "api_error": err_msg,
            }
        )
        print(f"  [{idx:02d}/{len(items)}] {entry['short_name']:10s} -> {coord_source:22s} ({chosen_lat:.4f}, {chosen_lon:.4f})")
        time.sleep(1.1)

    metro_items = ALMATY_METRO_STATIONS[:3] if demo else ALMATY_METRO_STATIONS
    metro_rows: list[dict[str, Any]] = []
    print(f"[Metro API] Querying Nominatim for {len(metro_items)} Almaty Metro stations...")
    for idx, st in enumerate(metro_items, start=1):
        chosen_lat = st["expected_lat"]
        chosen_lon = st["expected_lon"]
        coord_source = "verified_metro_coords"
        osm_id = None
        try:
            hits = query_nominatim(session, st["query"])
            for hit in hits:
                h_lat = float(hit["lat"])
                h_lon = float(hit["lon"])
                if haversine_scalar(h_lat, h_lon, st["expected_lat"], st["expected_lon"]) <= 3.0:
                    chosen_lat = h_lat
                    chosen_lon = h_lon
                    coord_source = "osm_nominatim_api"
                    osm_id = hit.get("osm_id")
                    break
        except Exception:
            pass
        metro_rows.append(
            {
                "order": st["order"],
                "station": st["station"],
                "station_en": st["station_en"],
                "lat": round(chosen_lat, 6),
                "lon": round(chosen_lon, 6),
                "coord_source": coord_source,
                "osm_id": osm_id,
            }
        )
        print(f"  [{idx:02d}/{len(metro_items)}] {st['station_en']:20s} -> {coord_source:22s} ({chosen_lat:.4f}, {chosen_lon:.4f})")
        time.sleep(1.1)

    if demo:
        print("[Demo] Skipping overwrite of full reference CSVs.")
        return

    with open(RAW_DIR / "universities_osm_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_api_records, f, ensure_ascii=False, indent=2)

    flat_hits = []
    for rec in raw_api_records:
        for h in rec["hits"][:1]:
            h_copy = dict(h)
            h_copy["query_short_name"] = rec["short_name"]
            flat_hits.append(h_copy)
    if flat_hits:
        pd.json_normalize(flat_hits).to_csv(RAW_DIR / "universities_osm_normalized.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(uni_rows).to_csv(RAW_DIR / "universities_osm.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metro_rows).to_csv(RAW_DIR / "almaty_metro_osm.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(STUDENT_BUDGETS_2026).to_csv(RAW_DIR / "kz_student_budgets_2026.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(uni_rows)} universities, {len(metro_rows)} metro stations, and {len(STUDENT_BUDGETS_2026)} official budget benchmarks to {RAW_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Kazakhstan university & metro coordinates via OSM Nominatim API.")
    parser.add_argument("--demo", action="store_true", help="Run quick live demo on first 5 universities & 3 metro stations.")
    args = parser.parse_args()
    collect_universities(demo=args.demo)
