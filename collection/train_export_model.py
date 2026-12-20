"""Train, serialize, and document the locked production rent prediction pipeline.

Exports:
  - models/rent_predictor.joblib : primary HGB (log1p target), Q25/Q75 quantile models,
                                   feature schema, city medians, and 5-fold OOF valuations
                                   for every listing in SQLite `clean_listings`.
  - models/model_metadata.json   : dataset hash, row counts, OOF metrics, and locked
                                   80/20 held-out test metrics from summary_metrics.json.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
CLEAN_CSV = BASE_DIR / "data" / "clean" / "listings_clean.csv"
SUMMARY_JSON = BASE_DIR / "data" / "clean" / "summary_metrics.json"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "rent_predictor.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"

FEATURE_COLS = [
    "area_m2",
    "rooms",
    "dist_nearest_uni_km",
    "floor_ratio",
    "is_furnished",
    "has_internet",
    "has_ac",
    "city_grp",
    "district_grp",
    "source",
]
NUM_COLS = ["area_m2", "rooms", "dist_nearest_uni_km", "floor_ratio", "is_furnished", "has_internet", "has_ac"]
CAT_COLS = ["city_grp", "district_grp", "source"]


def make_preproc() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )


def make_hgb() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preproc()),
            (
                "reg",
                HistGradientBoostingRegressor(
                    max_depth=5,
                    learning_rate=0.06,
                    max_iter=250,
                    min_samples_leaf=15,
                    random_state=42,
                ),
            ),
        ]
    )


def make_quantile(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_preproc()),
            (
                "reg",
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=alpha,
                    max_depth=4,
                    learning_rate=0.05,
                    n_estimators=180,
                    min_samples_leaf=14,
                    random_state=42,
                ),
            ),
        ]
    )


def prepare_features(df: pd.DataFrame, major_cities: set[str] | None = None) -> tuple[pd.DataFrame, set[str]]:
    work = df.copy()
    work["is_almaty"] = work["is_almaty"].astype(bool)
    if major_cities is None:
        counts = work["city"].value_counts()
        major_cities = set(counts[counts >= 20].index)
    work["city_grp"] = np.where(work["city"].isin(major_cities), work["city"], "Other_KZ")
    work["district_grp"] = np.where(
        work["is_almaty"],
        work["district"].fillna("Алматы (район не указан)"),
        work["city_grp"] + "_Core",
    )
    work["floor_ratio"] = np.where(
        pd.to_numeric(work["total_floors"], errors="coerce") > 0,
        pd.to_numeric(work["floor"], errors="coerce") / pd.to_numeric(work["total_floors"], errors="coerce"),
        np.nan,
    )
    for bcol in ["is_furnished", "has_internet", "has_ac"]:
        work[bcol] = work[bcol].astype(bool).astype(int)
    return work[FEATURE_COLS].copy(), major_cities


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM clean_listings", conn)

    X, major_cities = prepare_features(df)
    y = df["price_kzt"].to_numpy(float)
    y_log = np.log1p(y)

    # 1. Compute 5-fold Out-of-Fold (OOF) fair rent & [Q25, Q75] bands for zero memorization bias
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(df), dtype=float)
    oof_q25 = np.zeros(len(df), dtype=float)
    oof_q75 = np.zeros(len(df), dtype=float)

    for ti, vi in kf.split(X):
        m_hgb = make_hgb().fit(X.iloc[ti], y_log[ti])
        m_q25 = make_quantile(0.25).fit(X.iloc[ti], y_log[ti])
        m_q75 = make_quantile(0.75).fit(X.iloc[ti], y_log[ti])

        p_fair = np.clip(np.expm1(m_hgb.predict(X.iloc[vi])), 40_000.0, None)
        p_lo = np.clip(np.expm1(m_q25.predict(X.iloc[vi])), 40_000.0, None)
        p_hi = np.clip(np.expm1(m_q75.predict(X.iloc[vi])), 40_000.0, None)

        oof_pred[vi] = p_fair
        oof_q25[vi] = np.minimum(p_lo, p_fair)
        oof_q75[vi] = np.maximum(p_hi, p_fair)

    oof_valuations: dict[str, dict[str, float]] = {}
    for idx, row in df.iterrows():
        key = f"{row['source']}::{row['external_id']}"
        oof_valuations[key] = {
            "oof_pred_kzt": round(float(oof_pred[idx]), 0),
            "oof_q25_kzt": round(float(oof_q25[idx]), 0),
            "oof_q75_kzt": round(float(oof_q75[idx]), 0),
        }

    oof_mae = float(mean_absolute_error(y, oof_pred))
    oof_mape = float(np.mean(np.abs((y - oof_pred) / y)) * 100.0)
    oof_r2 = float(r2_score(y, oof_pred))
    oof_iqr_cov = float(np.mean((y >= oof_q25) & (y <= oof_q75)) * 100.0)

    # 2. Fit full-dataset models for serving unseen /api/predict requests
    primary_hgb = make_hgb().fit(X, y_log)
    q25_pipe = make_quantile(0.25).fit(X, y_log)
    q75_pipe = make_quantile(0.75).fit(X, y_log)

    almaty_districts = sorted(df.loc[df["city"] == "Алматы", "district"].dropna().unique().tolist())
    city_medians = {k: round(float(v), 0) for k, v in df.groupby("city")["price_kzt"].median().items()}

    artifact = {
        "model_version": "c1-hgb-v1",
        "feature_cols": FEATURE_COLS,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "major_cities": sorted(major_cities),
        "almaty_districts": almaty_districts,
        "city_medians": city_medians,
        "primary_hgb": primary_hgb,
        "q25_pipe": q25_pipe,
        "q75_pipe": q75_pipe,
        "oof_valuations": oof_valuations,
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)

    # Read locked 80/20 held-out test metrics from summary_metrics.json
    test_mae = None
    test_mape = None
    test_r2 = None
    if SUMMARY_JSON.exists():
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        hgb_row = next((r for r in summary.get("model_results", []) if "HistGradient" in r["Model"]), None)
        if hgb_row:
            test_mae = float(hgb_row["MAE (KZT)"])
            test_mape = float(hgb_row["MAPE (%)"])
            test_r2 = float(hgb_row["R2"])

    csv_sha256 = hashlib.sha256(CLEAN_CSV.read_bytes()).hexdigest()
    metadata = {
        "model_version": "c1-hgb-v1",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(df)),
        "almaty_rows": int((df["city"] == "Алматы").sum()),
        "dataset_sha256": csv_sha256,
        "feature_cols": FEATURE_COLS,
        "major_cities": sorted(major_cities),
        "oof_mae_kzt": round(oof_mae, 0),
        "oof_mape_pct": round(oof_mape, 1),
        "oof_r2": round(oof_r2, 3),
        "oof_iqr_coverage_pct": round(oof_iqr_cov, 1),
        "heldout_test_mae_kzt": test_mae,
        "heldout_test_mape_pct": test_mape,
        "heldout_test_r2": test_r2,
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved model bundle ({MODEL_PATH.stat().st_size:,} bytes) -> {MODEL_PATH}")
    print(f"Saved metadata -> {META_PATH}")
    print(
        f"5-Fold OOF metrics (n={len(df):,}): MAE={oof_mae:,.0f} KZT | MAPE={oof_mape:.1f}% | "
        f"R2={oof_r2:.3f} | [Q25, Q75] coverage={oof_iqr_cov:.1f}%"
    )
    print(f"Locked 80/20 Test metrics: MAE={test_mae} KZT | MAPE={test_mape}% | R2={test_r2}")


if __name__ == "__main__":
    main()
