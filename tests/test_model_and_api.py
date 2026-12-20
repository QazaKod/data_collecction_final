"""Automated tests for serialized joblib model bundle and FastAPI endpoints."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
MODEL_PATH = BASE_DIR / "models" / "rent_predictor.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

client = TestClient(app)


def test_model_artifacts_and_oof_coverage() -> None:
    assert MODEL_PATH.exists(), "models/rent_predictor.joblib missing"
    assert META_PATH.exists(), "models/model_metadata.json missing"

    artifact = joblib.load(MODEL_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert metadata["dataset_rows"] >= 1000
    assert metadata["oof_mae_kzt"] < 140_000

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT source, external_id FROM clean_listings", conn)

    oof = artifact["oof_valuations"]
    assert len(oof) == len(df)
    for _, r in df.iterrows():
        key = f"{r['source']}::{r['external_id']}"
        assert key in oof
        v = oof[key]
        assert not math.isnan(v["oof_pred_kzt"])
        assert v["oof_q25_kzt"] <= v["oof_pred_kzt"] <= v["oof_q75_kzt"]


def test_static_pages_and_assets_200() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "/static/styles.css" in r.text
    assert "/static/app.js" in r.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_health_and_meta_endpoints() -> None:
    rh = client.get("/api/health")
    assert rh.status_code == 200
    h = rh.json()
    assert h["status"] == "ok"
    assert h["clean_listings_count"] >= 1000
    assert "listing_snapshots" in h["sqlite_tables"]

    rm = client.get("/api/meta")
    assert rm.status_code == 200
    m = rm.json()
    assert len(m["universities"]) == 36
    uni_codes = {u["short_name"] for u in m["universities"]}
    assert {"SDU", "QyzPU", "KazNU", "NU"}.issubset(uni_codes)
    assert len(m["almaty_metro"]) == 12
    assert m["almaty_metro"][0]["station_en"] == "Raiymbek batyr"
    assert m["almaty_metro"][-1]["station_en"] == "Kalkaman"
    # Verify Line 1 stations are strictly ordered along the real route (no diagonal jump > 4 km)
    for a, b in zip(m["almaty_metro"], m["almaty_metro"][1:]):
        dlat = (b["lat"] - a["lat"]) * 111.0
        dlon = (b["lon"] - a["lon"]) * 81.0
        assert math.hypot(dlat, dlon) < 4.0, f"Metro line jump between {a['station_en']} and {b['station_en']}"


def test_recommend_happy_empty_and_error_states() -> None:
    # Happy path: KazNU, 2 roommates, 120k/person, base rent
    r1 = client.post(
        "/api/recommend",
        json={"university_short": "KazNU", "budget_per_person_kzt": 120000, "roommates": 2, "max_dist_km": 5.0},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["eligible_count"] > 0
    assert d1["items"][0]["ml_q25_kzt"] <= d1["items"][0]["ml_fair_rent_kzt"] <= d1["items"][0]["ml_q75_kzt"]
    assert "listing_status" in d1["items"][0]

    # active_only filter must return strictly listing_status == "active"
    r_act = client.post(
        "/api/recommend",
        json={"university_short": "KazNU", "budget_per_person_kzt": 150000, "roommates": 2, "max_dist_km": 6.0, "active_only": True},
    )
    assert r_act.status_code == 200
    assert all(it["listing_status"] == "active" for it in r_act.json()["items"])

    # Happy path: KazNU with Almaty winter total
    r2 = client.post(
        "/api/recommend",
        json={
            "university_short": "KazNU",
            "budget_per_person_kzt": 159000,
            "roommates": 2,
            "max_dist_km": 5.0,
            "include_winter_total": True,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["items"][0]["your_total_winter_kzt"] is not None

    # Empty state: solo on 52,372 KZT general bachelor stipend
    r_empty = client.post(
        "/api/recommend",
        json={"university_short": "KazNU", "budget_per_person_kzt": 52372, "roommates": 1, "max_dist_km": 5.0},
    )
    assert r_empty.status_code == 200
    assert r_empty.json()["eligible_count"] == 0
    assert r_empty.json()["items"] == []

    # Regional city (NU, Astana) base rent OK, winter total -> 400
    r_nu_ok = client.post(
        "/api/recommend",
        json={"university_short": "NU", "budget_per_person_kzt": 150000, "roommates": 2, "max_dist_km": 6.0},
    )
    assert r_nu_ok.status_code == 200

    r_nu_err = client.post(
        "/api/recommend",
        json={
            "university_short": "NU",
            "budget_per_person_kzt": 150000,
            "roommates": 2,
            "max_dist_km": 6.0,
            "include_winter_total": True,
        },
    )
    assert r_nu_err.status_code == 400
    assert "Almaty" in r_nu_err.json()["detail"]

    # Unknown university -> 404; invalid roommates -> 422
    assert client.post("/api/recommend", json={"university_short": "FAKE_UNI"}).status_code == 404
    assert client.post("/api/recommend", json={"roommates": 0}).status_code == 422


def test_predict_endpoint_almaty_and_regional() -> None:
    small = client.post(
        "/api/predict",
        json={"city": "Алматы", "district": "Бостандыкский", "rooms": 1, "area_m2": 35, "dist_nearest_uni_km": 1.5, "roommates": 1},
    )
    large = client.post(
        "/api/predict",
        json={"city": "Алматы", "district": "Бостандыкский", "rooms": 2, "area_m2": 80, "dist_nearest_uni_km": 1.5, "roommates": 2},
    )
    assert small.status_code == 200 and large.status_code == 200
    ds, dl = small.json(), large.json()
    assert ds["q25_rent_kzt"] <= ds["predicted_fair_rent_kzt"] <= ds["q75_rent_kzt"]
    assert ds["student_onay_pass_kzt"] == 4200.0
    assert dl["predicted_fair_rent_kzt"] > ds["predicted_fair_rent_kzt"]

    astana = client.post(
        "/api/predict",
        json={"city": "Астана", "rooms": 2, "area_m2": 55, "dist_nearest_uni_km": 2.0, "roommates": 2},
    )
    assert astana.status_code == 200
    assert astana.json()["est_utilities_winter_kzt"] is None
    assert astana.json()["student_onay_pass_kzt"] is None

    # floor > total_floors -> 400
    bad_floor = client.post("/api/predict", json={"floor": 12, "total_floors": 9})
    assert bad_floor.status_code == 400
