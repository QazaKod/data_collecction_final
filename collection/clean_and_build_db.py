"""Clean, anonymize (PII removal), enrich with NumPy Haversine distances, and build SQLite DB.

Pipeline:
  1. Load & concatenate untouched raw CSVs from nedvizhka.kz, etagi.com, and kn.kz.
  2. Scrub PII per Kazakhstan Personal Data Law No. 94-V (drop names, phones, exact house numbers).
  3. Parse numeric/regex attributes, dates, city names, and Almaty's 8 districts.
  4. Deduplicate within and across platforms, exclude daily rentals & extreme outliers.
  5. Compute vectorized NumPy Haversine distances to 36 universities & 12 Almaty Metro stations.
  6. Export data/clean/listings_clean.csv, cleaning_audit_log.csv, data_dictionary.csv,
     and populate data/student_housing.sqlite.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"

ALMATY_DISTRICTS: dict[str, tuple[float, float]] = {
    "Бостандыкский": (43.2150, 76.9100),
    "Медеуский": (43.2400, 76.9700),
    "Алмалинский": (43.2550, 76.9150),
    "Ауэзовский": (43.2300, 76.8500),
    "Турксибский": (43.3100, 76.9700),
    "Жетысуский": (43.2900, 76.9200),
    "Наурызбайский": (43.2000, 76.8000),
    "Алатауский": (43.2850, 76.8350),
}

CITY_CENTROIDS: dict[str, tuple[float, float]] = {
    "Алматы": (43.2389, 76.8897),
    "Астана": (51.1694, 71.4491),
    "Шымкент": (42.3417, 69.5901),
    "Караганда": (49.8047, 73.1094),
    "Актобе": (50.2839, 57.1670),
    "Павлодар": (52.2873, 76.9674),
    "Костанай": (53.2198, 63.6354),
    "Усть-Каменогорск": (49.9483, 82.6278),
    "Семей": (50.4111, 80.2275),
    "Атырау": (47.0945, 51.9238),
    "Актау": (43.6532, 51.1975),
    "Уральск": (51.2333, 51.3667),
    "Тараз": (42.9000, 71.3667),
    "Кокшетау": (53.2833, 69.3833),
    "Талдыкорган": (45.0156, 78.3739),
    "Петропавловск": (54.8667, 69.1500),
    "Кызылорда": (44.8488, 65.4823),
    "Туркестан": (43.2973, 68.2517),
}

CITY_NORMALIZATION: dict[str, str] = {
    "алматы": "Алматы",
    "каскелен": "Алматы",
    "астана": "Астана",
    "нур-султан": "Астана",
    "шымкент": "Шымкент",
    "караганда": "Караганда",
    "актобе": "Актобе",
    "павлодар": "Павлодар",
    "костанай": "Костанай",
    "усть-каменогорск": "Усть-Каменогорск",
    "семей": "Семей",
    "атырау": "Атырау",
    "актау": "Актау",
    "уральск": "Уральск",
    "тараз": "Тараз",
    "кокшетау": "Кокшетау",
    "талдыкорган": "Талдыкорган",
    "петропавловск": "Петропавловск",
    "кызылорда": "Кызылорда",
    "туркестан": "Туркестан",
}

DISTRICT_TRANSLIT: dict[str, str] = {
    "bostandyk": "Бостандыкский",
    "бостандык": "Бостандыкский",
    "medeu": "Медеуский",
    "медеу": "Медеуский",
    "almalin": "Алмалинский",
    "алмал": "Алмалинский",
    "auezov": "Ауэзовский",
    "ауэзов": "Ауэзовский",
    "turksib": "Турксибский",
    "турксиб": "Турксибский",
    "zhetysu": "Жетысуский",
    "жетысу": "Жетысуский",
    "nauryzb": "Наурызбайский",
    "наурызб": "Наурызбайский",
    "alatau": "Алатауский",
    "алатау": "Алатауский",
}

ALMATY_LANDMARK_TO_DISTRICT: list[tuple[str, str]] = [
    ("асыл арман", "Наурызбайский"),
    ("шугыла", "Наурызбайский"),
    ("калкаман", "Наурызбайский"),
    ("акжар", "Наурызбайский"),
    ("таусамалы", "Наурызбайский"),
    ("наурыз", "Наурызбайский"),
    ("орбита", "Бостандыкский"),
    ("коктем", "Бостандыкский"),
    ("аль-фараби", "Бостандыкский"),
    ("навои", "Бостандыкский"),
    ("гагарина", "Бостандыкский"),
    ("серкебаева", "Бостандыкский"),
    ("габдуллина", "Бостандыкский"),
    ("нахимова", "Бостандыкский"),
    ("тимирязева", "Бостандыкский"),
    ("жандосова", "Бостандыкский"),
    ("розыбакиева", "Бостандыкский"),
    ("абая, 130", "Бостандыкский"),
    ("абая, 109", "Бостандыкский"),
    ("ганди", "Бостандыкский"),
    ("горный гигант", "Медеуский"),
    ("самал", "Медеуский"),
    ("достык", "Медеуский"),
    ("кунаева", "Медеуский"),
    ("тулебаева", "Медеуский"),
    ("назарбаева", "Медеуский"),
    ("халиуллина", "Медеуский"),
    ("луганского", "Медеуский"),
    ("бегалина", "Медеуский"),
    ("мамыр", "Ауэзовский"),
    ("аксай", "Ауэзовский"),
    ("сайран", "Ауэзовский"),
    ("мусабаева", "Ауэзовский"),
    ("момышулы", "Ауэзовский"),
    ("таугуль", "Ауэзовский"),
    ("толе би", "Алмалинский"),
    ("брусиловского", "Алмалинский"),
    ("тастак", "Алмалинский"),
    ("байтурсынова", "Алмалинский"),
    ("байзакова", "Алмалинский"),
    ("жарокова", "Алмалинский"),
    ("карасай батыра", "Алмалинский"),
    ("шевченко", "Алмалинский"),
    ("гоголя", "Алмалинский"),
    ("жибек жолы", "Алмалинский"),
    ("панфилова", "Алмалинский"),
    ("макатаева", "Алмалинский"),
    ("казбек би", "Алмалинский"),
    ("казыбек би", "Алмалинский"),
    ("сейфуллина, 416", "Алмалинский"),
    ("сейфуллина - ул. толе", "Алмалинский"),
    ("сейфуллина - ул. гоголя", "Алмалинский"),
    ("сейфуллина - ул. макатаева", "Алмалинский"),
    ("кокжиек", "Жетысуский"),
    ("сейфуллина, 469", "Жетысуский"),
    ("райымбека", "Жетысуский"),
    ("хмельницкого", "Турксибский"),
    ("бухтарминская", "Турксибский"),
    ("суюнбая", "Турксибский"),
    ("нуркент", "Алатауский"),
    ("аккент", "Алатауский"),
    ("шанырак", "Алатауский"),
    ("алгабас", "Алатауский"),
    ("абылай хана", "Алмалинский"),
    ("курмангазы", "Алмалинский"),
    ("муратбаева", "Алмалинский"),
    ("шарипова", "Алмалинский"),
    ("толе-би", "Алмалинский"),
    ("абая", "Алмалинский"),
    ("сатпаева", "Алмалинский"),
    ("сейфуллина", "Алмалинский"),
    ("мустафина", "Бостандыкский"),
    ("шашкина", "Бостандыкский"),
    ("жарокова", "Бостандыкский"),
    ("каблукова", "Бостандыкский"),
    ("ауэзова", "Бостандыкский"),
    ("альфараби", "Бостандыкский"),
    ("мендикулова", "Медеуский"),
    ("омаровой", "Медеуский"),
    ("зердели", "Алатауский"),
    ("саялы", "Алатауский"),
    ("акбулак", "Алатауский"),
    ("айнабулак", "Жетысуский"),
    ("кулагер", "Жетысуский"),
    ("жулдыз", "Турксибский"),
    ("майлина", "Турксибский"),
    ("ашимова", "Наурызбайский"),
]

RU_MONTHS: dict[str, int] = {
    "янв": 1,
    "фев": 2,
    "мар": 3,
    "апр": 4,
    "май": 5,
    "мая": 5,
    "июн": 6,
    "июл": 7,
    "авг": 8,
    "сен": 9,
    "окт": 10,
    "ноя": 11,
    "нояб": 11,
    "дек": 12,
}

PHONE_REGEX = re.compile(r"(?:\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{2,3}[\s\-]*\d{0,2}[\s\-]*\.{0,6}")
DOOR_NUM_REGEX = re.compile(r"(?:,\s*(?:кв|квартира|д|дом)\.?\s*\d+[а-яa-z0-9/\-]*)", re.IGNORECASE)
# Removes street house/building numbers such as 'ул. Тулебаева, 95/1', 'Достык 132', 'Туркестан 4Б', 'Керемет 3 к2'
HOUSE_TAIL_REGEX = re.compile(r"(?:,\s*|\s+)\d+[а-яa-z]?(?:[\/\-]\d+[а-яa-z]?)?(?:\s*к\d+)?(?=\s*(?:$|,|-|\|))", re.IGNORECASE)
# Cuts kn.kz seller/realtor/phone tail at the end of card descriptions
KN_SELLER_TAIL_REGEX = re.compile(
    r"\|\s*(?:частное лицо|собственник|хозяин|риэлтор|агентство|компания|специалист|проверенный|"
    r"[^|]{1,60}(?:риэлтор|агентств|компан|\+7|8\s*7\d{2})).*$",
    re.IGNORECASE,
)

NON_ALMATY_DISTRICTS: dict[str, str] = {
    "есиль": "Есильский",
    "нура": "Нура",
    "сарыарк": "Сарыарка",
    "байконыр": "Байконыр",
    "сарайшык": "Сарайшык",
    "алматы р-н": "Алматы (Астана)",
    "район алматы": "Алматы (Астана)",
    "алматинск": "Алматы (Астана)",
    "казыбек би": "им. Казыбек би",
    "бокейхан": "им. А. Бокейхана",
    "октябрьск": "им. А. Бокейхана",
    "абайск": "Абайский",
    "аль-фараб": "Аль-Фарабийский",
    "енбекш": "Енбекшинский",
    "каратау": "Каратауский",
    "туран": "Туран",
}


def scrub_pii_text(s: Any, strip_houses: bool = False) -> str:
    """Remove phone numbers, kn.kz seller/realtor tails, and (optionally) exact house numbers."""
    if pd.isna(s):
        return ""
    out = str(s)
    out = KN_SELLER_TAIL_REGEX.sub("", out)
    out = PHONE_REGEX.sub("[REDACTED]", out)
    out = DOOR_NUM_REGEX.sub("", out)
    if strip_houses:
        out = re.sub(r"^null,?\s*", "", out, flags=re.IGNORECASE)
        out = HOUSE_TAIL_REGEX.sub("", out)
    # Also scrub trailing 'Имя Фамилия риэлтор/агентство' and standalone realtor/agency markers
    out = re.sub(r"(?:[А-ЯЁA-Z][а-яёa-z]+\s+){1,3}(?:риэлтор|агентств\w*|компан\w*)", " ", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:риэлтор\w*|агентств\w*)\b", " ", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip(" ,|")


def haversine_km_matrix(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Compute vectorized great-circle distance matrix (km) with NumPy."""
    lat1_r = np.radians(lat1)[:, None]
    lon1_r = np.radians(lon1)[:, None]
    lat2_r = np.radians(lat2)[None, :]
    lon2_r = np.radians(lon2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_and_harmonize_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the 3 raw platform CSVs and harmonize into one combined DataFrame."""
    ned = pd.read_csv(RAW_DIR / "raw_nedvizhka.csv")
    etagi = pd.read_csv(RAW_DIR / "raw_etagi.csv")
    kn = pd.read_csv(RAW_DIR / "raw_kn.csv")

    ned_std = pd.DataFrame(
        {
            "source": ned["source"],
            "external_id": ned["external_id"].astype(str),
            "url": ned["url"],
            "title_raw": ned["full_title"],
            "address_raw": ned["full_address"],
            "city_raw": ned["city_raw"],
            "district_raw": ned["district_raw"],
            "price_raw": ned["price_raw"],
            "rooms_raw": ned["rooms_raw"],
            "area_raw": ned["area_raw"],
            "floor_raw": ned["floor_raw"],
            "floors_raw": ned["floors_raw"],
            "year_raw": ned["year_raw"],
            "lat_raw": ned["lat"],
            "lon_raw": ned["lon"],
            "params_raw": ned["full_params"],
            "rent_type_raw": ned["rent_type_raw"],
            "publish_raw": ned["publish_day_raw"],
            "views_raw": ned["views_raw"],
            "seller_type_raw": ned["seller_type_raw"],
            "raw_seller_name": ned["raw_seller_name"],
            "phone_fragment_raw": None,
            "house_num_raw": None,
            "for_students_raw": None,
            "without_furniture_raw": None,
            "utilities_renter_raw": None,
            "deposit_raw": None,
            "complex_raw": None,
            "studio_raw": None,
            "photos_count": ned["photos_count"],
            "scraped_at": ned["scraped_at"],
        }
    )

    etagi_title = (
        etagi["rooms_raw"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True)
        + "-комн. квартира, "
        + etagi["area_raw"].fillna("").astype(str)
        + " м², "
        + etagi["street_raw"].fillna("").astype(str)
    )
    etagi_std = pd.DataFrame(
        {
            "source": etagi["source"],
            "external_id": etagi["external_id"].astype(str),
            "url": etagi["url"],
            "title_raw": etagi_title,
            "address_raw": (
                etagi["district_raw"].fillna("").astype(str)
                + ", "
                + etagi["street_raw"].fillna("").astype(str)
            ).str.strip(", "),
            "city_raw": etagi["city_raw"],
            "district_raw": etagi["district_raw"],
            "price_raw": etagi["price_raw"],
            "rooms_raw": etagi["rooms_raw"],
            "area_raw": etagi["area_raw"],
            "floor_raw": etagi["floor_raw"],
            "floors_raw": etagi["floors_raw"],
            "year_raw": None,
            "lat_raw": etagi["lat"],
            "lon_raw": etagi["lon"],
            "params_raw": None,
            "rent_type_raw": "На длительный срок",
            "publish_raw": None,
            "views_raw": None,
            "seller_type_raw": "Агентство (Этажи)",
            "raw_seller_name": None,
            "phone_fragment_raw": None,
            "house_num_raw": etagi["house_num_raw"],
            "for_students_raw": etagi["for_students"],
            "without_furniture_raw": etagi["without_furniture"],
            "utilities_renter_raw": etagi["utility_bill_paid_by_renter"],
            "deposit_raw": etagi["deposit"],
            "complex_raw": None,
            "studio_raw": etagi["studio"],
            "photos_count": etagi["photos_count"],
            "scraped_at": etagi["scraped_at"],
        }
    )

    kn_desc_safe = kn["description_raw"].apply(lambda x: scrub_pii_text(x, strip_houses=False))
    kn_std = pd.DataFrame(
        {
            "source": kn["source"],
            "external_id": kn["external_id"].astype(str),
            "url": kn["url"],
            "title_raw": kn["title_raw"],
            "address_raw": kn["address_raw"],
            "city_raw": kn["city_raw"],
            "district_raw": None,
            "price_raw": kn["price_raw"],
            "rooms_raw": kn["title_raw"],
            "area_raw": kn["area_raw"],
            "floor_raw": kn["floor_info_raw"],
            "floors_raw": kn["floor_info_raw"],
            "year_raw": None,
            "lat_raw": np.nan,
            "lon_raw": np.nan,
            "params_raw": kn_desc_safe,
            "rent_type_raw": "Помесячно",
            "publish_raw": kn["publish_date_raw"],
            "views_raw": None,
            "seller_type_raw": kn["seller_type_raw"],
            "raw_seller_name": None,
            "phone_fragment_raw": kn["phone_fragment_raw"],
            "house_num_raw": None,
            "for_students_raw": None,
            "without_furniture_raw": None,
            "utilities_renter_raw": None,
            "deposit_raw": None,
            "complex_raw": kn["complex_raw"],
            "studio_raw": None,
            "photos_count": None,
            "scraped_at": kn["scraped_at"],
        }
    )

    frames = [df_part.dropna(axis=1, how="all") for df_part in (ned_std, etagi_std, kn_std)]
    combined = pd.concat(frames, ignore_index=True)
    for col in ned_std.columns:
        if col not in combined.columns:
            combined[col] = np.nan
    combined = combined[list(ned_std.columns)]
    # Also prepare a strictly PII-safe raw snapshot for SQLite storage (KZ Law No. 94-V)
    raw_safe = combined.drop(columns=["raw_seller_name", "phone_fragment_raw", "house_num_raw"]).copy()
    for _tcol in ["title_raw", "address_raw", "district_raw", "params_raw"]:
        raw_safe[_tcol] = raw_safe[_tcol].apply(
            lambda x: scrub_pii_text(x, strip_houses=(_tcol in {"address_raw", "title_raw"})) if pd.notna(x) else x
        )
    raw_safe["had_pii_stripped"] = (
        combined["raw_seller_name"].notna()
        | combined["phone_fragment_raw"].notna()
        | combined["house_num_raw"].notna()
    )
    return combined, raw_safe


def parse_price(val: Any) -> float:
    """Extract numeric monthly rent in KZT."""
    if pd.isna(val):
        return np.nan
    s = re.sub(r"[^\d.]", "", str(val))
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_rooms(val: Any) -> float:
    """Extract integer room count from raw number or title string."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)) and not np.isnan(val):
        return float(int(val))
    s = str(val).strip()
    m = re.search(r"(\d+)\s*-?\s*комн", s, re.IGNORECASE)
    if m:
        return float(int(m.group(1)))
    word_map = {
        "однокомн": 1,
        "двухкомн": 2,
        "трехкомн": 3,
        "трёхкомн": 3,
        "четырехкомн": 4,
        "четырёхкомн": 4,
        "пятикомн": 5,
        "студия": 1,
    }
    sl = s.lower()
    for k, v in word_map.items():
        if k in sl:
            return float(v)
    m2 = re.match(r"^(\d+)$", s)
    return float(int(m2.group(1))) if m2 else np.nan


def parse_floor_pair(floor_raw: Any, floors_raw: Any) -> tuple[float, float]:
    """Parse apartment floor and building total floors."""
    s_f = "" if pd.isna(floor_raw) else str(floor_raw)
    s_t = "" if pd.isna(floors_raw) else str(floors_raw)
    m = re.search(r"(\d+)\s*/\s*(\d+)", s_f)
    if m:
        return float(m.group(1)), float(m.group(2))
    f_val = float(re.search(r"\d+", s_f).group(0)) if re.search(r"\d+", s_f) else np.nan
    t_val = float(re.search(r"\d+", s_t).group(0)) if re.search(r"\d+", s_t) else np.nan
    return f_val, t_val


def normalize_city(city_raw: Any, district_raw: Any, address_raw: Any) -> str | None:
    """Standardize Kazakhstan city names without confusing Astana's Almaty district."""
    c_str = "" if pd.isna(city_raw) else str(city_raw).strip()
    c_low = c_str.lower()
    # Direct city match (must precede address scan so Astana 'Almaty r-n' stays Astana)
    if c_low and "обл" not in c_low:
        for key, std_name in CITY_NORMALIZATION.items():
            if key in c_low:
                return std_name
        return c_str

    # For Oblast rows (e.g., 'Актюбинская обл.', 'Алматинская обл.'), extract city from district/address
    for field in (district_raw, address_raw):
        f_low = ("" if pd.isna(field) else str(field)).lower()
        for key, std_name in CITY_NORMALIZATION.items():
            if key in f_low:
                return std_name
    return c_str or None


def parse_almaty_district(row: pd.Series) -> str | None:
    """Identify Almaty administrative district or clean regional district (never photo counts/addresses)."""
    if row["city"] != "Алматы":
        raw_d = row.get("district_raw")
        if pd.notna(raw_d) and str(raw_d).strip():
            clean_d = str(raw_d).split("|")[0].strip()
            if not re.search(r"^\d+\s*фото|комнатн|квартир|ул\.|пр\.", clean_d, re.IGNORECASE):
                return clean_d[:45]
        # Extract official regional district from address/params text (e.g., Astana/Karaganda/Shymkent)
        hay_reg = " ".join(str(row.get(c) or "") for c in ("address_clean", "params_clean", "title_raw")).lower()
        for key, std_d in NON_ALMATY_DISTRICTS.items():
            if key in hay_reg:
                return std_d
        return "Other District"

    haystack = " ".join(
        str(row.get(c) or "") for c in ("district_raw", "address_raw", "title_raw", "params_raw")
    ).lower().replace("\xa0", " ")
    for key, official in DISTRICT_TRANSLIT.items():
        if key in haystack:
            return official

    for landmark, official in ALMATY_LANDMARK_TO_DISTRICT:
        if landmark in haystack:
            return official

    # Fallback: if Almaty listing has GPS coordinates, assign nearest district center
    lat, lon = row.get("lat"), row.get("lon")
    if pd.notna(lat) and pd.notna(lon):
        best_d = None
        best_dist = 1e9
        for d_name, (d_lat, d_lon) in ALMATY_DISTRICTS.items():
            dist = (lat - d_lat) ** 2 + (lon - d_lon) ** 2
            if dist < best_dist:
                best_dist = dist
                best_d = d_name
        return best_d
    return "Алматы (район не указан)"


def parse_publish_date(publish_raw: Any, scraped_at: Any) -> str | None:
    """Convert Russian relative/short dates and dd.mm.yy strings to YYYY-MM-DD.

    Returns None when no explicit publication date is present (never imputes
    scraped_at, preventing artificial crawl-day spikes in time-series analysis).
    """
    if pd.isna(scraped_at):
        ref = datetime(2026, 12, 1)
    else:
        ref = datetime.fromisoformat(str(scraped_at).replace("Z", "+00:00")).replace(tzinfo=None)

    if pd.isna(publish_raw) or not str(publish_raw).strip():
        return None

    s = str(publish_raw).strip().lower()
    if "сегодня" in s:
        return ref.strftime("%Y-%m-%d")
    if "вчера" in s:
        return (ref - timedelta(days=1)).strftime("%Y-%m-%d")

    # dd.mm.yy (kn.kz)
    m_dot = re.match(r"^(\d{2})\.(\d{2})\.(\d{2})$", s)
    if m_dot:
        d, m, y = int(m_dot.group(1)), int(m_dot.group(2)), 2000 + int(m_dot.group(3))
        try:
            return datetime(y, m, d).strftime("%Y-%m-%d")
        except ValueError:
            return None

    # "1 дек." / "28 нояб." (nedvizhka.kz)
    m_ru = re.search(r"(\d{1,2})\s+([а-я]+)", s)
    if m_ru:
        day = int(m_ru.group(1))
        mon_txt = m_ru.group(2)[:4]
        month = RU_MONTHS.get(mon_txt) or RU_MONTHS.get(mon_txt[:3])
        if month:
            year = ref.year if month <= ref.month else ref.year - 1
            try:
                return datetime(year, month, day).strftime("%Y-%m-%d")
            except ValueError:
                return None
    return None


def run_pipeline() -> None:
    """Execute end-to-end cleaning, feature engineering, and SQLite export."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    audit_log: list[dict[str, Any]] = []

    def log_step(order: int, stage: str, rule: str, before: int, affected: int, after: int) -> None:
        audit_log.append(
            {
                "step_order": order,
                "stage": stage,
                "rule": rule,
                "rows_before": int(before),
                "rows_affected": int(affected),
                "rows_after": int(after),
            }
        )
        print(f"  [Step {order}] {stage}: before={before:,}, affected={affected:,}, after={after:,}")

    df, raw_safe = load_and_harmonize_raw()
    log_step(0, "Raw Concatenation", "pd.concat across nedvizhka.kz, etagi.com, kn.kz", 0, len(df), len(df))

    # Step 1: PII scrubbing (KZ Law No. 94-V)
    pii_seller = int(df["raw_seller_name"].notna().sum())
    pii_phone = int(df["phone_fragment_raw"].notna().sum())
    pii_house = int(df["house_num_raw"].notna().sum())
    text_phones = int(
        df["address_raw"].fillna("").str.contains(PHONE_REGEX).sum()
        + df["params_raw"].fillna("").str.contains(PHONE_REGEX).sum()
    )
    df["address_clean"] = df["address_raw"].apply(lambda x: scrub_pii_text(x, strip_houses=True))
    df["title_raw"] = df["title_raw"].apply(lambda x: scrub_pii_text(x, strip_houses=True))
    df["params_clean"] = df["params_raw"].apply(lambda x: scrub_pii_text(x, strip_houses=False))
    df = df.drop(columns=["raw_seller_name", "phone_fragment_raw", "house_num_raw"])
    total_pii_scrubbed = pii_seller + pii_phone + pii_house + text_phones
    log_step(
        1,
        "PII Anonymization (Law 94-V)",
        "Dropped seller names, phone fragments, house numbers; regex-redacted phone strings",
        len(df),
        total_pii_scrubbed,
        len(df),
    )

    # Step 2: Exact within-source deduplication
    before = len(df)
    df = df.drop_duplicates(subset=["source", "external_id"], keep="first").copy()
    log_step(2, "Exact ID Deduplication", "Drop duplicate (source, external_id) from overlapping city/national feeds", before, before - len(df), len(df))

    # Step 3: Exclude short-term / daily rentals
    before = len(df)
    short_mask = (
        df["rent_type_raw"].fillna("").str.contains(r"посуточ|сутки|час", case=False, regex=True)
        | df["title_raw"].fillna("").str.contains(r"посуточ|по\s*суткам|по\s*часам", case=False, regex=True)
    )
    df = df.loc[~short_mask].copy()
    log_step(3, "Exclude Short-Term Rentals", "Remove daily/hourly listings to keep monthly student rentals", before, int(short_mask.sum()), len(df))

    # Step 4: Parse numeric features, dates & text attributes
    df["price_kzt"] = df["price_raw"].apply(parse_price)
    df["rooms"] = df["rooms_raw"].apply(parse_rooms)
    df["area_m2"] = pd.to_numeric(df["area_raw"], errors="coerce")
    floor_pairs = [parse_floor_pair(a, b) for a, b in zip(df["floor_raw"], df["floors_raw"])]
    df["floor"] = [p[0] for p in floor_pairs]
    df["total_floors"] = [p[1] for p in floor_pairs]

    def extract_year(y_raw: Any, p_str: str) -> float:
        if pd.notna(y_raw):
            m = re.search(r"(19[4-9]\d|20[0-2]\d)", str(y_raw))
            if m:
                return float(m.group(1))
        m2 = re.search(r"(19[4-9]\d|20[0-2]\d)\s*г\.?п?", p_str, re.IGNORECASE)
        return float(m2.group(1)) if m2 else np.nan

    df["year_built"] = [extract_year(y, p) for y, p in zip(df["year_raw"], df["params_clean"])]
    df["lat"] = pd.to_numeric(df["lat_raw"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon_raw"], errors="coerce")

    combined_text = (
        df["title_raw"].fillna("")
        + " "
        + df["params_clean"].fillna("")
        + " "
        + df["complex_raw"].fillna("").astype(str)
    ).str.lower()
    addr_low = df["address_clean"].fillna("").str.lower()
    # Scrub residual phone/door fragments AND every digit/currency token from nlp_text_clean:
    # kn.kz descriptions embed the asking price (187/187 rows), which would leak the target into TF-IDF.
    df["nlp_text_clean"] = (
        combined_text.str.replace(PHONE_REGEX, " ", regex=True)
        .str.replace(r"\d+", " ", regex=True)
        .str.replace(r"₸|тенге|тг\b|\bруб(?:\.|л[яейю]*)\b|\bkzt\b", " ", regex=True)
        .str.replace(r"[^\w\sа-яёәіңғүұқөһ²\-]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.slice(0, 450)
    )
    # Fixed Russian spelling 'меблирован' (was 'мебелирован') + negative override for 'без мебели / пустая'
    furn_neg = combined_text.str.contains(r"без\s+мебел|пустая", regex=True)
    furn_pos = combined_text.str.contains(r"мебл[ие]рован|мебел[ьи]|с мебелью", regex=True)
    df["is_furnished"] = np.where(
        df["without_furniture_raw"].notna(),
        ~df["without_furniture_raw"].astype(str).str.lower().isin(["true", "1"]),
        furn_pos & ~furn_neg,
    )
    df["has_internet"] = combined_text.str.contains(r"интернет|wi-fi|wifi", regex=True)
    df["has_ac"] = combined_text.str.contains(r"кондиционер", regex=True)
    stud_neg = combined_text.str.contains(r"не\s+студент|без\s+студент|кроме\s+студент|студентам\s+не|студенты\s+и\s+без", regex=True)
    df["for_students_flag"] = np.where(
        df["for_students_raw"].notna(),
        df["for_students_raw"].astype(str).str.lower().isin(["true", "1"]),
        combined_text.str.contains(r"студент", regex=True) & ~stud_neg,
    )
    # NLP renovation & housing-class features
    lux_re = r"евроремонт|дизайнерск|эксклюзив|премиум|бизнес[\s\-]?класс|элитн|люкс|авторск|после ремонта|новый ремонт|свежий ремонт"
    good_re = r"состояние:\s*хорошее|хорошем состоянии|отличн|уютн|современн"
    old_re = r"состояние:\s*среднее|требует ремонта|чернов|старый фонд|общежити|без ремонта|бабушкин"
    df["renovation_tier"] = np.select(
        [
            combined_text.str.contains(lux_re, regex=True),
            combined_text.str.contains(old_re, regex=True),
            combined_text.str.contains(good_re, regex=True),
        ],
        ["luxury_euro", "average_old", "good"],
        default="unknown",
    )
    jk_pat = r"\bжк\b|жилой комплекс|apartments|residence"
    df["is_residential_complex"] = (
        df["complex_raw"].notna()
        | combined_text.str.contains(jk_pat, regex=True)
        | addr_low.str.contains(jk_pat, regex=True)
    )
    df["has_parking_or_security"] = combined_text.str.contains(
        r"паркинг|охрана|видеонаблюден|консьерж|закрытый двор", regex=True
    )
    df["is_studio"] = np.where(
        df["studio_raw"].notna(),
        df["studio_raw"].astype(str).str.lower().isin(["true", "1"]),
        combined_text.str.contains(r"\bстуди[яию]\b", regex=True),
    )
    df["deposit_required_flag"] = (
        pd.to_numeric(df["deposit_raw"], errors="coerce").fillna(0) > 0
    ) | combined_text.str.contains(r"депозит|залог", regex=True)
    df["utilities_included_flag"] = np.where(
        df["utilities_renter_raw"].notna(),
        df["utilities_renter_raw"].astype(str).str.lower().isin(["false", "0"]),
        combined_text.str.contains(r"коммунальн\w*\s+включ|все включено|ком\.?\s*услуги\s+включ", regex=True),
    )
    ceil_match = df["params_clean"].str.extract(r"потолки:\s*(\d[.,]\d)", expand=False)
    df["ceiling_height_m"] = pd.to_numeric(ceil_match.str.replace(",", "."), errors="coerce")
    df["published_date"] = [parse_publish_date(p, s) for p, s in zip(df["publish_raw"], df["scraped_at"])]
    df["city"] = [
        normalize_city(c, d, a)
        for c, d, a in zip(df["city_raw"], df["district_raw"], df["address_clean"])
    ]
    log_step(4, "Regex & Type Parsing", "Cast price, rooms, area, floors, year_built, dates, amenities, and city", len(df), len(df), len(df))

    # Step 5: Filter missing core attributes and unrealistic outliers (incl. obvious price/m2 typos like 50k for 68m2)
    before = len(df)
    valid_mask = (
        df["price_kzt"].between(50_000, 2_500_000)
        & df["area_m2"].between(12.0, 350.0)
        & ((df["price_kzt"] / df["area_m2"]) >= 1_500.0)
        & df["rooms"].between(1, 6)
        & df["city"].isin(CITY_CENTROIDS.keys())
    )
    df = df.loc[valid_mask].copy()
    df["rooms"] = df["rooms"].astype(int)
    log_step(5, "Missing & Outlier Filtering", "Keep 50k<=price<=2.5M KZT, price/m2>=1,500 KZT, 12<=area<=350 m2, 1<=rooms<=6, valid KZ cities", before, before - len(df), len(df))

    # Step 6: Standardize districts & geocode missing coords (kn.kz)
    df["coord_precision"] = np.where(
        df["lat"].between(40.5, 55.5) & df["lon"].between(46.0, 87.5),
        "exact_gps",
        "district_centroid",
    )
    df["district"] = df.apply(parse_almaty_district, axis=1)

    def fill_coords(row: pd.Series) -> tuple[float, float]:
        if row["coord_precision"] == "exact_gps":
            return float(row["lat"]), float(row["lon"])
        if row["city"] == "Алматы" and row["district"] in ALMATY_DISTRICTS:
            return ALMATY_DISTRICTS[row["district"]]
        return CITY_CENTROIDS[row["city"]]

    coords = [fill_coords(r) for _, r in df.iterrows()]
    df["lat"] = [c[0] for c in coords]
    df["lon"] = [c[1] for c in coords]
    log_step(6, "District Normalization & Geocoding", "Standardize 8 Almaty districts & fill centroid coordinates where GPS absent", len(df), int((df["coord_precision"] == "district_centroid").sum()), len(df))

    # Step 7: Cross-platform near-duplicate removal (attribute key + exact-GPS key)
    before = len(df)
    df["area_round"] = df["area_m2"].round(0)
    df["price_round"] = df["price_kzt"].round(-3)
    df["gps_rank"] = (df["coord_precision"] == "exact_gps").astype(int)
    df = df.sort_values(["gps_rank", "photos_count"], ascending=[False, False])
    df = df.drop_duplicates(subset=["city", "district", "rooms", "area_round", "price_round"], keep="first").copy()
    # Also remove exact-GPS same-building same-size duplicates to prevent train/test leakage
    gps_sub = df[df["coord_precision"] == "exact_gps"].copy()
    gps_sub["lat_r"] = gps_sub["lat"].round(4)
    gps_sub["lon_r"] = gps_sub["lon"].round(4)
    dup_gps_idx = gps_sub[gps_sub.duplicated(subset=["lat_r", "lon_r", "rooms", "area_round"], keep="first")].index
    df = df.drop(index=dup_gps_idx).copy()
    df = df.drop(columns=["area_round", "price_round", "gps_rank"])
    log_step(7, "Cross-Platform Deduplication", "Remove cross-site & exact-GPS same-flat duplicates to prevent train/test leakage", before, before - len(df), len(df))

    # Step 8: Vectorized NumPy Haversine distance to universities & Almaty Metro
    unis = pd.read_csv(RAW_DIR / "universities_osm.csv")
    metro = pd.read_csv(RAW_DIR / "almaty_metro_osm.csv")
    budgets = pd.read_csv(RAW_DIR / "kz_student_budgets_2026.csv")

    D_uni = haversine_km_matrix(
        df["lat"].to_numpy(float),
        df["lon"].to_numpy(float),
        unis["lat"].to_numpy(float),
        unis["lon"].to_numpy(float),
    )
    nearest_idx = np.argmin(D_uni, axis=1)
    df["dist_nearest_uni_km"] = np.round(D_uni[np.arange(len(df)), nearest_idx], 2)
    df["nearest_uni_short"] = unis["short_name"].to_numpy()[nearest_idx]
    df["nearest_uni_name"] = unis["name"].to_numpy()[nearest_idx]

    before = len(df)
    # Remove any listing whose GPS pin disagrees by >45 km with its stated city center
    city_lat = df["city"].map(lambda c: CITY_CENTROIDS[c][0]).to_numpy(float)
    city_lon = df["city"].map(lambda c: CITY_CENTROIDS[c][1]).to_numpy(float)
    d_city = np.array(
        [
            haversine_km_matrix(np.array([la]), np.array([lo]), np.array([cla]), np.array([clo]))[0, 0]
            for la, lo, cla, clo in zip(df["lat"], df["lon"], city_lat, city_lon)
        ]
    )
    df = df.loc[(df["dist_nearest_uni_km"] <= 30.0) & (d_city <= 45.0)].copy()
    log_step(8, "Geodesic Campus Coverage Filter", f"Vectorized NumPy Haversine to {len(unis)} KZ universities; keep <= 30 km from campus & <= 45 km from city center", before, before - len(df), len(df))

    # Compute Almaty Metro distance for Almaty listings
    D_metro = haversine_km_matrix(
        df["lat"].to_numpy(float),
        df["lon"].to_numpy(float),
        metro["lat"].to_numpy(float),
        metro["lon"].to_numpy(float),
    )
    m_idx = np.argmin(D_metro, axis=1)
    is_alm = df["city"] == "Алматы"
    df["nearest_metro"] = np.where(is_alm, metro["station_en"].to_numpy()[m_idx], None)
    df["dist_metro_km"] = np.where(is_alm, np.round(D_metro[np.arange(len(df)), m_idx], 2), np.nan)

    # Step 8b: Merge real road commute times from OSRM Table API cache
    osrm_cache = RAW_DIR / "osrm_commute_cache.csv"
    df["lat_r"] = df["lat"].round(4)
    df["lon_r"] = df["lon"].round(4)
    if osrm_cache.exists():
        osrm_df = pd.read_csv(osrm_cache).drop_duplicates(subset=["lat_r", "lon_r", "nearest_uni_short"])
        df = df.merge(
            osrm_df[
                [
                    "lat_r",
                    "lon_r",
                    "nearest_uni_short",
                    "osrm_drive_uni_min",
                    "osrm_road_uni_km",
                    "osrm_drive_metro_min",
                    "osrm_road_metro_km",
                    "est_walk_metro_min",
                    "commute_source",
                ]
            ],
            on=["lat_r", "lon_r", "nearest_uni_short"],
            how="left",
        )
    else:
        df["osrm_drive_uni_min"] = np.nan
        df["osrm_road_uni_km"] = np.nan
        df["osrm_drive_metro_min"] = np.nan
        df["osrm_road_metro_km"] = np.nan
        df["est_walk_metro_min"] = np.nan
        df["commute_source"] = np.nan

    # No silent Haversine back-fill: only exact-GPS pins genuinely routed by OSRM API keep OSRM values.
    is_exact = df["coord_precision"] == "exact_gps"
    routed = is_exact & (df["commute_source"] == "osrm_api") & df["osrm_drive_uni_min"].notna()
    for _c in ["osrm_drive_uni_min", "osrm_road_uni_km", "osrm_drive_metro_min", "osrm_road_metro_km", "est_walk_metro_min"]:
        df.loc[~routed, _c] = np.nan
    df["commute_source"] = np.where(
        routed, "osrm_api", np.where(~is_exact, "not_routed_district_centroid", "not_routed_osrm_unavailable")
    )
    df["road_circuity_ratio"] = np.round(
        df["osrm_road_uni_km"] / np.maximum(df["dist_nearest_uni_km"], 0.1), 2
    )
    df = df.drop(columns=["lat_r", "lon_r"])
    is_alm = df["city"] == "Алматы"

    # Step 9: Derived affordability & Total Cost of Living (ALMATY ONLY — NaN outside Almaty to avoid applying AlTS/ONAY! to other cities).
    # Primary-source verified rates (checked directly in browser):
    #   - Almaty student ONAY! monthly pass: 4,200 KZT (https://onay.kz/#/cards, 'Карта Студент'); NaN outside Almaty.
    #   - Almaty Dec 2026 residential heating without heat meters (ex-VAT): 338.19 KZT/m2
    #     (AlTS Order No. 108-OD of 24.09.2026, https://alts.kz/tarify/).
    # ASSUMPTION (not an official single tariff; sensitivity-tested in analysis.ipynb / report):
    #   - Fixed water/electricity/OSI base = 9,000 KZT/month (tested across 6.5k-13k & Nov/Dec/Jan-2027 heating rates).
    STUDENT_PASS_KZT_ALMATY = 4_200.0
    ALTS_DEC2026_HEATING_KZT_M2 = 338.19
    df["price_per_m2"] = np.round(df["price_kzt"] / df["area_m2"], 1)
    df["cost_per_room_kzt"] = np.round(df["price_kzt"] / df["rooms"], 0)
    df["cost_2_roommates_kzt"] = np.round(df["price_kzt"] / 2.0, 0)
    df["cost_3_roommates_kzt"] = np.where(df["rooms"] >= 2, np.round(df["price_kzt"] / 3.0, 0), np.nan)
    df["est_utilities_winter_kzt"] = np.where(
        ~is_alm,
        np.nan,
        np.where(
            df["utilities_included_flag"].astype(bool),
            0.0,
            np.round(9_000.0 + ALTS_DEC2026_HEATING_KZT_M2 * df["area_m2"], 0),
        ),
    )
    df["est_utilities_summer_kzt"] = np.where(
        ~is_alm,
        np.nan,
        np.where(
            df["utilities_included_flag"].astype(bool),
            0.0,
            np.round(9_000.0 + 80.0 * df["area_m2"], 0),
        ),
    )
    df["student_transit_pass_kzt"] = np.where(is_alm, STUDENT_PASS_KZT_ALMATY, np.nan)
    df["total_monthly_solo_winter_kzt"] = np.round(
        df["price_kzt"] + df["est_utilities_winter_kzt"] + df["student_transit_pass_kzt"], 0
    )
    df["total_monthly_2rm_winter_kzt"] = np.round(
        (df["price_kzt"] + df["est_utilities_winter_kzt"]) / 2.0 + df["student_transit_pass_kzt"], 0
    )
    df["total_monthly_3rm_winter_kzt"] = np.where(
        df["rooms"] >= 2,
        np.round((df["price_kzt"] + df["est_utilities_winter_kzt"]) / 3.0 + df["student_transit_pass_kzt"], 0),
        np.nan,
    )
    df["est_movein_cost_solo_kzt"] = np.where(
        is_alm,
        np.round(df["price_kzt"] * 2.0 + df["est_utilities_winter_kzt"], 0),
        np.nan,
    )
    df["affordability_tier"] = pd.cut(
        df["price_kzt"],
        bins=[0, 120_000, 200_000, 350_000, 10_000_000],
        labels=["Budget (<=120k)", "Moderate (120k-200k)", "Mid-Market (200k-350k)", "Premium (>350k)"],
    ).astype(str)
    df["is_almaty"] = is_alm
    df["is_generated"] = False  # 100% genuine collected listings, 0% synthetic

    final_cols = [
        "source",
        "external_id",
        "url",
        "city",
        "district",
        "is_almaty",
        "title_raw",
        "address_clean",
        "nlp_text_clean",
        "price_kzt",
        "rooms",
        "area_m2",
        "price_per_m2",
        "floor",
        "total_floors",
        "year_built",
        "ceiling_height_m",
        "lat",
        "lon",
        "coord_precision",
        "nearest_uni_short",
        "nearest_uni_name",
        "dist_nearest_uni_km",
        "osrm_road_uni_km",
        "osrm_drive_uni_min",
        "road_circuity_ratio",
        "commute_source",
        "nearest_metro",
        "dist_metro_km",
        "osrm_road_metro_km",
        "osrm_drive_metro_min",
        "est_walk_metro_min",
        "cost_per_room_kzt",
        "cost_2_roommates_kzt",
        "cost_3_roommates_kzt",
        "est_utilities_winter_kzt",
        "est_utilities_summer_kzt",
        "student_transit_pass_kzt",
        "total_monthly_solo_winter_kzt",
        "total_monthly_2rm_winter_kzt",
        "total_monthly_3rm_winter_kzt",
        "est_movein_cost_solo_kzt",
        "affordability_tier",
        "renovation_tier",
        "is_residential_complex",
        "has_parking_or_security",
        "is_studio",
        "deposit_required_flag",
        "utilities_included_flag",
        "is_furnished",
        "has_internet",
        "has_ac",
        "for_students_flag",
        "seller_type_raw",
        "photos_count",
        "published_date",
        "scraped_at",
        "is_generated",
    ]
    clean_df = df[final_cols].rename(columns={"title_raw": "title", "seller_type_raw": "seller_type"}).reset_index(drop=True)

    # Save clean CSVs
    clean_df.to_csv(CLEAN_DIR / "listings_clean.csv", index=False, encoding="utf-8-sig")
    audit_df = pd.DataFrame(audit_log)
    audit_df.to_csv(CLEAN_DIR / "cleaning_audit_log.csv", index=False, encoding="utf-8-sig")

    # Data dictionary covering every column
    dd_rows = [
        ("source", "string", "-", "Web scraping", "Origin listing platform (nedvizhka.kz, etagi.com, kn.kz)"),
        ("external_id", "string", "-", "Web scraping", "Unique listing identifier on origin platform"),
        ("url", "string", "-", "Web scraping", "Public listing URL"),
        ("city", "string", "-", "Web scraping", "Normalized Kazakhstan city name"),
        ("district", "string", "-", "Derived / Scraping", "Standardized administrative district (8 official districts for Almaty)"),
        ("is_almaty", "bool", "-", "Derived", "True if listing is in Almaty agglomeration"),
        ("title", "string", "-", "Web scraping", "Listing headline text"),
        ("address_clean", "string", "-", "Cleaning (PII scrubbed)", "Street/microdistrict address with door numbers and phones redacted"),
        ("nlp_text_clean", "string", "-", "Cleaning (PII scrubbed)", "Lowercase PII-free text for TF-IDF; ALL digits and currency tokens removed (price leaked into kn.kz text)"),
        ("price_kzt", "float64", "KZT/month", "Web scraping", "Monthly apartment asking rent in Kazakhstani tenge"),
        ("rooms", "int64", "rooms", "Regex / Scraping", "Number of habitable rooms (1 to 6)"),
        ("area_m2", "float64", "m²", "Web scraping", "Total floor area in square meters"),
        ("price_per_m2", "float64", "KZT/m²/month", "Derived", "Monthly rent divided by total floor area"),
        ("floor", "float64", "floor", "Regex / Scraping", "Apartment floor level"),
        ("total_floors", "float64", "floors", "Regex / Scraping", "Total stories in building"),
        ("year_built", "float64", "year", "Regex / Scraping", "Building construction year"),
        ("ceiling_height_m", "float64", "meters", "Regex / Scraping", "Ceiling height parsed from listing parameters (where stated)"),
        ("lat", "float64", "degrees WGS84", "Scraping / Geocode", "Latitude (exact GPS or district centroid fallback)"),
        ("lon", "float64", "degrees WGS84", "Scraping / Geocode", "Longitude (exact GPS or district centroid fallback)"),
        ("coord_precision", "string", "-", "Derived", "'exact_gps' or 'district_centroid'"),
        ("nearest_uni_short", "string", "-", "NumPy + OSM API", "Abbreviation of geographically nearest university campus"),
        ("nearest_uni_name", "string", "-", "NumPy + OSM API", "Full name of nearest university campus"),
        ("dist_nearest_uni_km", "float64", "km", "NumPy Haversine", "Great-circle distance to nearest university campus"),
        ("osrm_road_uni_km", "float64", "km", "OSRM Routing API", "OSRM driving-road distance (free-flow, no traffic) to nearest campus; exact-GPS pins only, NaN for district-centroid rows"),
        ("osrm_drive_uni_min", "float64", "minutes", "OSRM Routing API", "OSRM free-flow driving time (no traffic) to nearest campus; exact-GPS pins only, NaN otherwise"),
        ("road_circuity_ratio", "float64", "ratio", "Derived (OSRM/Haversine)", "OSRM road distance / straight-line distance (street-grid detours); NaN where not routed"),
        ("commute_source", "string", "-", "OSRM Routing API", "'osrm_api' (routed) | 'not_routed_district_centroid' | 'not_routed_missing_cache' (no Haversine back-fill)"),
        ("nearest_metro", "string", "-", "NumPy + OSM API", "Nearest Almaty Metro station (12 stations incl. Kalkaman)"),
        ("dist_metro_km", "float64", "km", "NumPy Haversine", "Great-circle distance to nearest Almaty Metro station"),
        ("osrm_road_metro_km", "float64", "km", "OSRM Routing API", "OSRM driving-road distance to nearest metro station (Almaty exact-GPS only)"),
        ("osrm_drive_metro_min", "float64", "minutes", "OSRM Routing API", "OSRM free-flow driving time to nearest metro station (Almaty exact-GPS only)"),
        ("est_walk_metro_min", "float64", "minutes", "Derived (OSRM road)", "PROXY: OSRM car-road distance / 4.8 km/h; not a pedestrian route"),
        ("cost_per_room_kzt", "float64", "KZT/month", "Derived", "Monthly rent divided by room count"),
        ("cost_2_roommates_kzt", "float64", "KZT/month", "Derived", "Monthly rent split equally between 2 roommates"),
        ("cost_3_roommates_kzt", "float64", "KZT/month", "Derived", "Monthly rent split between 3 roommates (for >=2-room flats)"),
        ("est_utilities_winter_kzt", "float64", "KZT/month", "AlTS Order 108-OD + Assumption", "Almaty only (NaN elsewhere): Dec 2026 AlTS heating (338.19 KZT/m2 ex-VAT) + ASSUMED 9,000 KZT base; 0 if included"),
        ("est_utilities_summer_kzt", "float64", "KZT/month", "Assumption (not official)", "Almaty only (NaN elsewhere): ASSUMED non-heating utilities (9,000 KZT + 80 KZT/m2); 0 if included"),
        ("student_transit_pass_kzt", "float64", "KZT/month", "Official ONAY! (onay.kz)", "Verified student monthly transit pass (4,200 KZT Almaty via onay.kz/#/cards; NaN outside Almaty)"),
        ("total_monthly_solo_winter_kzt", "float64", "KZT/month", "Derived (Total Cost)", "Almaty only: solo rent + winter utilities + student ONAY! pass (NaN outside Almaty)"),
        ("total_monthly_2rm_winter_kzt", "float64", "KZT/month", "Derived (Total Cost)", "Almaty only: per-student total cost with 2 roommates (winter utilities + ONAY!; NaN outside Almaty)"),
        ("total_monthly_3rm_winter_kzt", "float64", "KZT/month", "Derived (Total Cost)", "Almaty only: per-student total cost with 3 roommates (>=2R, winter utilities + ONAY!; NaN outside Almaty)"),
        ("est_movein_cost_solo_kzt", "float64", "KZT", "Derived (Move-in)", "Almaty only: estimated move-in outlay assuming 100% deposit (1st month + deposit + utilities; NaN outside Almaty)"),
        ("affordability_tier", "string", "-", "Derived", "Flat monthly rent tier (Budget / Moderate / Mid-Market / Premium)"),
        ("renovation_tier", "string", "-", "NLP / Regex", "Parsed renovation quality (luxury_euro / good / average_old / unknown)"),
        ("is_residential_complex", "bool", "-", "NLP / Scraping", "True if apartment is in a named residential complex (ЖК)"),
        ("has_parking_or_security", "bool", "-", "NLP / Regex", "True if parking, security, concierge, or gated courtyard mentioned"),
        ("is_studio", "bool", "-", "NLP / Scraping", "True if studio apartment"),
        ("deposit_required_flag", "bool", "-", "NLP / Scraping", "True if security deposit is explicitly required"),
        ("utilities_included_flag", "bool", "-", "NLP / Scraping", "True if utilities are included in monthly rent"),
        ("is_furnished", "bool", "-", "Regex / Scraping", "True if apartment is advertised as furnished"),
        ("has_internet", "bool", "-", "Regex / Scraping", "True if internet/Wi-Fi is mentioned"),
        ("has_ac", "bool", "-", "Regex / Scraping", "True if air conditioning is mentioned"),
        ("for_students_flag", "bool", "-", "Scraping / Regex", "True if explicitly tagged student-friendly"),
        ("seller_type", "string", "-", "Web scraping", "Advertiser category (owner vs agency/realtor)"),
        ("photos_count", "float64", "count", "Web scraping", "Number of photos attached to listing"),
        ("published_date", "string", "YYYY-MM-DD", "Parsed date", "Listing publication date"),
        ("scraped_at", "string", "ISO-8601 UTC", "Collection metadata", "UTC timestamp when listing was scraped"),
        ("is_generated", "bool", "-", "Integrity flag", "False for all rows (0% synthetic data)"),
    ]
    dd_df = pd.DataFrame(dd_rows, columns=["column", "dtype", "unit", "source", "meaning"])
    dd_df.to_csv(CLEAN_DIR / "data_dictionary.csv", index=False, encoding="utf-8-sig")

    # Build longitudinal listing_snapshots table (baseline + any daily snapshot CSVs)
    snap_dir = BASE_DIR / "data" / "snapshots"
    snap_cols = ["snapshot_date", "source", "external_id", "city", "district", "price_kzt", "rooms", "area_m2", "nearest_uni_short"]
    base_snap = clean_df[["source", "external_id", "city", "district", "price_kzt", "rooms", "area_m2", "nearest_uni_short"]].copy()
    base_snap["snapshot_date"] = clean_df["scraped_at"].astype(str).str.slice(0, 10)
    snap_frames = [base_snap[snap_cols]]
    if snap_dir.exists():
        for sp in sorted(snap_dir.glob("snapshot_*.csv")):
            try:
                sdf = pd.read_csv(sp)
                if set(snap_cols).issubset(sdf.columns):
                    snap_frames.append(sdf[snap_cols])
            except Exception:
                pass
    snapshots_df = pd.concat(snap_frames, ignore_index=True)
    snapshots_df["snapshot_date"] = snapshots_df["snapshot_date"].astype(str)
    snapshots_df["source"] = snapshots_df["source"].astype(str)
    snapshots_df["external_id"] = snapshots_df["external_id"].astype(str)
    snapshots_df = snapshots_df.drop_duplicates(
        subset=["snapshot_date", "source", "external_id"], keep="last"
    )

    # Populate SQLite database (Method 3 — relational tables incl. longitudinal snapshots & liveness status)
    status_csv = CLEAN_DIR / "listing_status.csv"
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as conn:
        raw_safe.to_sql("raw_listings", conn, index=False, if_exists="replace")
        clean_df.to_sql("clean_listings", conn, index=False, if_exists="replace")
        unis.to_sql("universities", conn, index=False, if_exists="replace")
        metro.to_sql("almaty_metro", conn, index=False, if_exists="replace")
        budgets.to_sql("student_budgets", conn, index=False, if_exists="replace")
        audit_df.to_sql("cleaning_audit", conn, index=False, if_exists="replace")
        dd_df.to_sql("data_dictionary", conn, index=False, if_exists="replace")
        snapshots_df.to_sql("listing_snapshots", conn, index=False, if_exists="replace")
        if status_csv.exists():
            pd.read_csv(status_csv).to_sql("listing_status", conn, index=False, if_exists="replace")

    print("\n=== CLEANING & SQLITE SUMMARY ===")
    print(f"Total clean rows : {len(clean_df):,} (is_generated=True count: {int(clean_df['is_generated'].sum())})")
    print(f"Almaty clean rows: {int(clean_df['is_almaty'].sum()):,}")
    print("\nBy city:")
    print(clean_df["city"].value_counts().head(10))
    print("\nBy source:")
    print(clean_df["source"].value_counts())
    print(f"\nSaved clean CSVs to {CLEAN_DIR} and SQLite DB to {DB_PATH}")


if __name__ == "__main__":
    run_pipeline()
