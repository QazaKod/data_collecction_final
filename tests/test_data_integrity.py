"""Automated data-contract, integrity, and Law No. 94-V PII tests."""

from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from app.schemas import CleanListingRecord

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"

PHONE_PAT = re.compile(r"(?:\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{2,3}[\s\-]*\d{0,2}[\s\-]*\.{0,6}")
SKIP_ID_COLS = {"external_id", "url", "scraped_at", "price_raw"}


def _none_if_nan(val):
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    return val


@pytest.fixture(scope="module")
def clean_df() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM clean_listings", conn)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM raw_listings", conn)


def test_sqlite_all_8_tables_non_empty() -> None:
    expected = {
        "raw_listings",
        "clean_listings",
        "universities",
        "almaty_metro",
        "student_budgets",
        "cleaning_audit",
        "data_dictionary",
        "listing_snapshots",
    }
    with sqlite3.connect(DB_PATH) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert expected.issubset(tables)
        for tbl in expected:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert cnt > 0, f"Table {tbl} is empty"


def test_every_row_matches_pydantic_data_contract(clean_df: pd.DataFrame) -> None:
    assert len(clean_df) >= 1000
    bool_cols = {"is_almaty", "is_furnished", "is_generated"}
    for row in clean_df.to_dict(orient="records"):
        cleaned = {k: _none_if_nan(v) for k, v in row.items()}
        for bc in bool_cols:
            cleaned[bc] = bool(cleaned[bc])
        CleanListingRecord.model_validate(cleaned)


def test_no_duplicates_and_zero_synthetic(clean_df: pd.DataFrame) -> None:
    assert clean_df.duplicated(subset=["source", "external_id"]).sum() == 0
    assert int(clean_df["is_generated"].sum()) == 0
    assert int((clean_df["price_per_m2"] < 1500.0).sum()) == 0


def test_pii_law_94v_zero_leaks_clean_and_raw(clean_df: pd.DataFrame, raw_df: pd.DataFrame) -> None:
    for name, frame in [("clean_listings", clean_df), ("raw_listings", raw_df)]:
        for col in frame.select_dtypes(include="object").columns:
            if col in SKIP_ID_COLS:
                continue
            hits = int(frame[col].fillna("").astype(str).str.contains(PHONE_PAT).sum())
            assert hits == 0, f"Phone regex leak in {name}.{col}: {hits}"

    realtor_hits = int(clean_df["nlp_text_clean"].fillna("").str.contains(r"риэлтор|агентств", case=False, regex=True).sum())
    assert realtor_hits == 0
    digit_leaks = int(clean_df["nlp_text_clean"].fillna("").str.contains(r"\d").sum())
    assert digit_leaks == 0


def test_feature_integrity_guards(clean_df: pd.DataFrame) -> None:
    bad_districts = int(clean_df["district"].fillna("").str.contains(r"\d+\s*фото|комнатн|ул\.", case=False, regex=True).sum())
    assert bad_districts == 0
    assert int(clean_df.loc[clean_df["source"] == "nedvizhka.kz", "is_furnished"].sum()) > 200
    assert int(clean_df.loc[clean_df["coord_precision"] == "district_centroid", "osrm_drive_uni_min"].notna().sum()) == 0
    assert int(clean_df.loc[clean_df["city"] != "Алматы", "student_transit_pass_kzt"].notna().sum()) == 0
    assert int(clean_df.loc[clean_df["city"] != "Алматы", "est_utilities_winter_kzt"].notna().sum()) == 0
