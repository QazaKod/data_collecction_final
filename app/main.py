"""FastAPI backend serving the interactive Student Housing Explorer & ML Rent Calculator."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import (
    HealthResponse,
    ListingRecommendation,
    MetaResponse,
    MetroStationItem,
    PredictRequest,
    PredictResponse,
    RecommendRequest,
    RecommendResponse,
    StipendPreset,
    UniversityItem,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
MODEL_PATH = BASE_DIR / "models" / "rent_predictor.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

ALTS_DEC2026_HEATING_KZT_M2 = 338.19
ASSUMED_FIXED_UTILITIES_KZT = 9_000.0
ALMATY_ONAY_STUDENT_PASS_KZT = 4_200.0

METRO_LINE1_ORDER = [
    "Райымбек батыр",
    "Жибек Жолы",
    "Алмалы",
    "Абай",
    "Байконур",
    "Театр им. М. Ауэзова",
    "Алатау",
    "Сайран",
    "Москва",
    "Сарыарка",
    "Бауыржан Момышулы",
    "Калкаман",
]

STIPEND_PRESETS: list[StipendPreset] = [
    StipendPreset(
        id="bachelor",
        label="Бакалавр (52,372 ₸)",
        amount_kzt=52_372,
        source="ПП РК № 116 (2025/2026)",
        recommended_roommates=3,
    ),
    StipendPreset(
        id="ped_med",
        label="Пед./Мед. (84,000 ₸)",
        amount_kzt=84_000,
        source="ПП РК № 116 (2025/2026)",
        recommended_roommates=3,
    ),
    StipendPreset(
        id="master",
        label="Магистр (117,098 ₸)",
        amount_kzt=117_098,
        source="ПП РК № 116 (2025/2026)",
        recommended_roommates=2,
    ),
    StipendPreset(
        id="qyzpu",
        label="QyzPU + питание (~159k ₸)",
        amount_kzt=159_000,
        source="ПП РК № 116 + № 320",
        recommended_roommates=2,
    ),
    StipendPreset(
        id="working",
        label="Подработка (180,000 ₸)",
        amount_kzt=180_000,
        source="Бенчмарк студента",
        recommended_roommates=2,
    ),
    StipendPreset(
        id="phd",
        label="PhD (262,500 ₸)",
        amount_kzt=262_500,
        source="ПП РК № 116 (2025/2026)",
        recommended_roommates=1,
    ),
]


def haversine_km_vec(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = math.radians(lat2)
    lon2_r = math.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * math.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _clean_opt_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return float(val)


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s else None


class AppState:
    def __init__(self) -> None:
        if not DB_PATH.exists():
            raise RuntimeError(f"SQLite database missing: {DB_PATH}")
        if not MODEL_PATH.exists() or not META_PATH.exists():
            raise RuntimeError(f"Model artifacts missing under {MODEL_PATH.parent}")

        with sqlite3.connect(DB_PATH) as conn:
            self.sqlite_tables = [
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            ]
            self.listings = pd.read_sql_query("SELECT * FROM clean_listings", conn)
            self.universities = pd.read_sql_query("SELECT * FROM universities", conn)
            self.metro = pd.read_sql_query("SELECT * FROM almaty_metro", conn)
            if "listing_status" in self.sqlite_tables:
                st_df = pd.read_sql_query("SELECT source, external_id, status AS listing_status FROM listing_status", conn)
                self.listings["source"] = self.listings["source"].astype(str)
                self.listings["external_id"] = self.listings["external_id"].astype(str)
                st_df["source"] = st_df["source"].astype(str)
                st_df["external_id"] = st_df["external_id"].astype(str)
                self.listings = self.listings.merge(st_df, on=["source", "external_id"], how="left")
            if "listing_status" not in self.listings.columns:
                self.listings["listing_status"] = "unchecked"
            self.listings["listing_status"] = self.listings["listing_status"].fillna("unchecked")

        for bcol in ["is_almaty", "is_furnished", "utilities_included_flag", "is_generated"]:
            if bcol in self.listings.columns:
                self.listings[bcol] = self.listings[bcol].astype(bool)

        self.artifact = joblib.load(MODEL_PATH)
        self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.oof_valuations: dict[str, dict[str, float]] = self.artifact["oof_valuations"]
        self.major_cities: set[str] = set(self.artifact["major_cities"])

        # Build ordered Metro Line 1 list (east-to-west from Raiymbek Batyr to Kalkaman)
        order_idx = {name: i for i, name in enumerate(METRO_LINE1_ORDER)}
        self.metro["_ord"] = self.metro["station"].map(lambda s: order_idx.get(str(s).strip(), 99))
        self.metro_sorted = self.metro.sort_values(["_ord", "lon"], ascending=[True, False]).drop(columns=["_ord"])


STATE = AppState()

app = FastAPI(
    title="INF 304 Topic C1 — Student Housing Affordability API",
    version="1.0.0",
    description="Interactive campus housing recommender & ML rent calculator backed by SQLite and serialized HGB/Quantile models.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=FileResponse)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        clean_listings_count=int(len(STATE.listings)),
        almaty_listings_count=int(STATE.listings["is_almaty"].sum()),
        sqlite_tables=STATE.sqlite_tables,
        model_version=str(STATE.metadata["model_version"]),
        heldout_test_mae_kzt=STATE.metadata.get("heldout_test_mae_kzt"),
        heldout_test_mape_pct=STATE.metadata.get("heldout_test_mape_pct"),
        oof_mae_kzt=float(STATE.metadata["oof_mae_kzt"]),
    )


@app.get("/api/meta", response_model=MetaResponse)
def meta() -> MetaResponse:
    uni_items = [
        UniversityItem(
            short_name=str(r["short_name"]),
            name=str(r["name"]),
            city=str(r["city"]),
            is_almaty="Алматы" in str(r["city"]),
            lat=float(r["lat"]),
            lon=float(r["lon"]),
            coord_source=str(r["coord_source"]),
        )
        for _, r in STATE.universities.iterrows()
    ]
    uni_items.sort(key=lambda u: (not u.is_almaty, u.city, u.short_name))

    metro_items = [
        MetroStationItem(
            station=str(r["station"]),
            station_en=str(r["station_en"]),
            lat=float(r["lat"]),
            lon=float(r["lon"]),
        )
        for _, r in STATE.metro_sorted.iterrows()
    ]

    return MetaResponse(
        universities=uni_items,
        almaty_metro=metro_items,
        stipend_presets=STIPEND_PRESETS,
        almaty_districts=sorted(STATE.artifact["almaty_districts"]),
        cities=sorted(STATE.listings["city"].dropna().unique().tolist()),
    )


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    u_match = STATE.universities[STATE.universities["short_name"] == req.university_short]
    if u_match.empty:
        raise HTTPException(status_code=404, detail=f"Unknown university code: {req.university_short}")

    u_row = u_match.iloc[0]
    u_city = str(u_row["city"])
    u_is_almaty = "Алматы" in u_city
    if req.include_winter_total and not u_is_almaty:
        raise HTTPException(
            status_code=400,
            detail=(
                "Total winter cost (AlTS 338.19 KZT/m² + 9,000 KZT assumed base + ONAY! 4,200 KZT) "
                "is verified for Almaty campuses only. Disable winter total for regional cities."
            ),
        )

    target_uni = UniversityItem(
        short_name=str(u_row["short_name"]),
        name=str(u_row["name"]),
        city=u_city,
        is_almaty=u_is_almaty,
        lat=float(u_row["lat"]),
        lon=float(u_row["lon"]),
        coord_source=str(u_row["coord_source"]),
    )

    cand = STATE.listings.copy()
    cand["dist_to_target_km"] = np.round(
        haversine_km_vec(
            cand["lat"].to_numpy(float),
            cand["lon"].to_numpy(float),
            target_uni.lat,
            target_uni.lon,
        ),
        2,
    )
    cand["your_rent_kzt"] = np.round(cand["price_kzt"] / float(req.roommates), 0)
    cand["your_total_winter_kzt"] = np.where(
        cand["is_almaty"],
        np.round(
            (cand["price_kzt"] + cand["est_utilities_winter_kzt"]) / float(req.roommates)
            + cand["student_transit_pass_kzt"],
            0,
        ),
        np.nan,
    )

    # Filter nearby pool meeting room-sharing, distance, furniture, and GPS criteria
    min_rooms = min(req.roommates, 2) if req.roommates >= 2 else 1
    nearby_mask = (cand["dist_to_target_km"] <= req.max_dist_km) & (cand["rooms"] >= min_rooms)
    if req.furnished_only:
        nearby_mask &= cand["is_furnished"]
    if req.exact_gps_only:
        nearby_mask &= cand["coord_precision"] == "exact_gps"
    if req.active_only:
        nearby_mask &= cand["listing_status"] == "active"
    nearby = cand.loc[nearby_mask].copy()
    total_nearby = int(len(nearby))

    cost_col = "your_total_winter_kzt" if req.include_winter_total else "your_rent_kzt"
    elig = nearby.loc[nearby[cost_col] <= req.budget_per_person_kzt].copy()
    eligible_count = int(len(elig))
    affordable_share = round((eligible_count / total_nearby * 100.0) if total_nearby > 0 else 0.0, 1)
    median_your_cost = round(float(elig[cost_col].median()), 0) if eligible_count > 0 else None

    if eligible_count == 0:
        return RecommendResponse(
            target_university=target_uni,
            roommates=req.roommates,
            budget_per_person_kzt=req.budget_per_person_kzt,
            include_winter_total=req.include_winter_total,
            total_nearby_count=total_nearby,
            eligible_count=0,
            affordable_share_pct=0.0,
            median_your_cost_kzt=None,
            items=[],
        )

    # Attach 5-fold Out-of-Fold ML valuations (zero in-sample memorization bias)
    preds, q25s, q75s, diffs, labels = [], [], [], [], []
    for _, r in elig.iterrows():
        key = f"{r['source']}::{r['external_id']}"
        val = STATE.oof_valuations.get(key)
        fair = float(val["oof_pred_kzt"]) if val else float(r["price_kzt"])
        q25 = float(val["oof_q25_kzt"]) if val else fair * 0.85
        q75 = float(val["oof_q75_kzt"]) if val else fair * 1.15
        diff_pct = round((float(r["price_kzt"]) - fair) / fair * 100.0, 1) if fair > 0 else 0.0
        if diff_pct <= -12.0:
            lbl = "underpriced"
        elif diff_pct >= 15.0:
            lbl = "overpriced"
        else:
            lbl = "fair"
        preds.append(fair)
        q25s.append(q25)
        q75s.append(q75)
        diffs.append(diff_pct)
        labels.append(lbl)

    elig["ml_fair_rent_kzt"] = preds
    elig["ml_q25_kzt"] = q25s
    elig["ml_q75_kzt"] = q75s
    elig["valuation_diff_pct"] = diffs
    elig["valuation_label"] = labels

    if req.sort_by == "nearest":
        elig = elig.sort_values(["dist_to_target_km", cost_col], ascending=[True, True])
    elif req.sort_by == "cheapest":
        elig = elig.sort_values([cost_col, "dist_to_target_km"], ascending=[True, True])
    else:
        elig = elig.sort_values(["valuation_diff_pct", cost_col], ascending=[True, True])

    items: list[ListingRecommendation] = []
    for _, r in elig.head(req.limit).iterrows():
        items.append(
            ListingRecommendation(
                source=str(r["source"]),
                external_id=str(r["external_id"]),
                url=str(r["url"]),
                city=str(r["city"]),
                district=str(r["district"]),
                title=str(r["title"]),
                address_clean=str(r["address_clean"]),
                rooms=int(r["rooms"]),
                area_m2=float(r["area_m2"]),
                price_kzt=float(r["price_kzt"]),
                price_per_m2=float(r["price_per_m2"]),
                your_rent_kzt=float(r["your_rent_kzt"]),
                your_total_winter_kzt=_clean_opt_float(r["your_total_winter_kzt"]),
                est_utilities_winter_kzt=_clean_opt_float(r["est_utilities_winter_kzt"]),
                lat=float(r["lat"]),
                lon=float(r["lon"]),
                coord_precision=str(r["coord_precision"]),
                dist_to_target_km=float(r["dist_to_target_km"]),
                nearest_uni_short=str(r["nearest_uni_short"]),
                osrm_drive_nearest_uni_min=_clean_opt_float(r["osrm_drive_uni_min"]),
                nearest_metro=_clean_opt_str(r["nearest_metro"]),
                dist_metro_km=_clean_opt_float(r["dist_metro_km"]),
                is_furnished=bool(r["is_furnished"]),
                renovation_tier=str(r["renovation_tier"]),
                ml_fair_rent_kzt=float(r["ml_fair_rent_kzt"]),
                ml_q25_kzt=float(r["ml_q25_kzt"]),
                ml_q75_kzt=float(r["ml_q75_kzt"]),
                valuation_diff_pct=float(r["valuation_diff_pct"]),
                valuation_label=r["valuation_label"],
                listing_status=str(r.get("listing_status") or "unchecked"),
            )
        )

    return RecommendResponse(
        target_university=target_uni,
        roommates=req.roommates,
        budget_per_person_kzt=req.budget_per_person_kzt,
        include_winter_total=req.include_winter_total,
        total_nearby_count=total_nearby,
        eligible_count=eligible_count,
        affordable_share_pct=affordable_share,
        median_your_cost_kzt=median_your_cost,
        items=items,
    )


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if req.floor > req.total_floors:
        raise HTTPException(status_code=400, detail="floor cannot exceed total_floors.")

    is_almaty = req.city == "Алматы"
    city_grp = req.city if req.city in STATE.major_cities else "Other_KZ"
    district_grp = req.district if is_almaty else f"{city_grp}_Core"
    floor_ratio = float(req.floor) / float(req.total_floors)

    row_df = pd.DataFrame(
        [
            {
                "area_m2": float(req.area_m2),
                "rooms": int(req.rooms),
                "dist_nearest_uni_km": float(req.dist_nearest_uni_km),
                "floor_ratio": floor_ratio,
                "is_furnished": int(req.is_furnished),
                "has_internet": int(req.has_internet),
                "has_ac": int(req.has_ac),
                "city_grp": city_grp,
                "district_grp": district_grp,
                "source": "nedvizhka.kz",
            }
        ]
    )

    fair = float(np.clip(np.expm1(STATE.artifact["primary_hgb"].predict(row_df))[0], 40_000.0, None))
    q25_raw = float(np.clip(np.expm1(STATE.artifact["q25_pipe"].predict(row_df))[0], 40_000.0, None))
    q75_raw = float(np.clip(np.expm1(STATE.artifact["q75_pipe"].predict(row_df))[0], 40_000.0, None))
    q25 = round(min(q25_raw, fair), 0)
    q75 = round(max(q75_raw, fair), 0)
    fair = round(fair, 0)
    rent_pp = round(fair / float(req.roommates), 0)

    if is_almaty:
        util_w = round(ASSUMED_FIXED_UTILITIES_KZT + ALTS_DEC2026_HEATING_KZT_M2 * float(req.area_m2), 0)
        onay = ALMATY_ONAY_STUDENT_PASS_KZT
        total_w_pp = round((fair + util_w) / float(req.roommates) + onay, 0)
        tariff_note = (
            "Almaty winter estimate = AlTS Dec 2026 non-metered heating (338.19 KZT/m² ex-VAT, Order No. 108-OD) "
            "+ assumed 9,000 KZT fixed base (water/elec/OSI) + verified ONAY! student pass (4,200 KZT/mo, onay.kz)."
        )
    else:
        util_w = None
        onay = None
        total_w_pp = None
        tariff_note = (
            f"Winter utility & transit tariffs are verified for Almaty only; "
            f"showing base ML fair rent prediction for {req.city} (district-specific effects pooled under {city_grp}_Core)."
        )

    return PredictResponse(
        predicted_fair_rent_kzt=fair,
        q25_rent_kzt=q25,
        q75_rent_kzt=q75,
        rent_per_person_kzt=rent_pp,
        is_almaty=is_almaty,
        est_utilities_winter_kzt=util_w,
        student_onay_pass_kzt=onay,
        total_winter_per_person_kzt=total_w_pp,
        tariff_note=tariff_note,
    )
