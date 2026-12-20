"""
INF 304 Final Project — Topic C1 (Student Housing)
Longitudinal Panel & Time-on-Market Tracker.

Supports capturing daily market snapshots into data/snapshots/snapshot_YYYY-MM-DD.csv,
syncing them to SQLite table `listing_snapshots`, and computing Time-on-Market (ToM),
price-drop share, and listing survival metrics once >= 2 snapshot dates are collected.
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "clean" / "listings_clean.csv"
SNAP_DIR = BASE_DIR / "data" / "snapshots"
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"

SNAP_COLS = [
    "snapshot_date",
    "source",
    "external_id",
    "city",
    "district",
    "price_kzt",
    "rooms",
    "area_m2",
    "nearest_uni_short",
]


def save_snapshot(snapshot_date: str | None = None) -> Path:
    """Persist today's clean listings as a timestamped longitudinal snapshot CSV."""
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    if snapshot_date is None:
        # Default to actual scrape date from clean dataset (or UTC today if missing)
        dates = df["scraped_at"].dropna().astype(str).str.slice(0, 10)
        snapshot_date = dates.mode().iloc[0] if len(dates) else datetime.now(timezone.utc).strftime("%Y-%m-%d")

    snap = df[["source", "external_id", "city", "district", "price_kzt", "rooms", "area_m2", "nearest_uni_short"]].copy()
    snap["snapshot_date"] = snapshot_date
    snap = snap[SNAP_COLS].drop_duplicates(subset=["snapshot_date", "source", "external_id"])

    out_path = SNAP_DIR / f"snapshot_{snapshot_date}.csv"
    snap.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved longitudinal snapshot ({len(snap):,} rows) -> {out_path}")
    return out_path


def compute_panel_metrics(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Compute Time-on-Market and price-revision metrics from SQLite listing_snapshots."""
    with sqlite3.connect(db_path) as conn:
        snaps = pd.read_sql_query("SELECT * FROM listing_snapshots", conn)

    if snaps.empty:
        return {"status": "empty", "n_snapshot_days": 0, "total_snapshot_rows": 0}

    snaps["dt"] = pd.to_datetime(snaps["snapshot_date"], errors="coerce")
    dates = sorted(snaps["dt"].dropna().unique())
    n_days = len(dates)
    snaps["listing_key"] = snaps["source"].astype(str) + "::" + snaps["external_id"].astype(str)

    g = snaps.sort_values("dt").groupby("listing_key").agg(
        first_seen=("dt", "min"),
        last_seen=("dt", "max"),
        n_obs=("dt", "count"),
        first_price=("price_kzt", "first"),
        last_price=("price_kzt", "last"),
    )
    g["days_observed"] = (g["last_seen"] - g["first_seen"]).dt.days + 1
    g["price_change_kzt"] = g["last_price"] - g["first_price"]
    latest_date = dates[-1]
    g["is_withdrawn"] = g["last_seen"] < latest_date

    metrics: dict[str, Any] = {
        "status": "panel_active" if n_days >= 2 else "baseline_initialized",
        "n_snapshot_days": int(n_days),
        "first_snapshot_date": str(pd.Timestamp(dates[0]).date()),
        "latest_snapshot_date": str(pd.Timestamp(dates[-1]).date()),
        "total_snapshot_rows": int(len(snaps)),
        "unique_listings": int(len(g)),
        "repeat_listings": int((g["n_obs"] >= 2).sum()),
        "withdrawn_listings": int(g["is_withdrawn"].sum()) if n_days >= 2 else 0,
        "median_days_on_market": float(g.loc[g["is_withdrawn"], "days_observed"].median())
        if (n_days >= 2 and g["is_withdrawn"].any())
        else None,
        "price_drop_count": int((g["price_change_kzt"] < 0).sum()) if n_days >= 2 else 0,
        "price_increase_count": int((g["price_change_kzt"] > 0).sum()) if n_days >= 2 else 0,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Longitudinal snapshot & Time-on-Market tracker")
    parser.add_argument("--save", action="store_true", help="Save current clean listings as a dated snapshot CSV")
    parser.add_argument("--date", type=str, default=None, help="Override snapshot date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.save:
        save_snapshot(args.date)
    metrics = compute_panel_metrics()
    print("Panel metrics:", metrics)


if __name__ == "__main__":
    main()
