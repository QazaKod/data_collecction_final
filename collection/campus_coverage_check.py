"""Report listing coverage within a 10 km radius of each of the 36 universities in SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"


def haversine_km_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1_r, lon1_r = np.radians(lat1)[:, None], np.radians(lon1)[:, None]
    lat2_r, lon2_r = np.radians(lat2)[None, :], np.radians(lon2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def main(radius_km: float = 10.0) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT city, lat, lon, price_kzt FROM clean_listings", conn)
        unis = pd.read_sql_query("SELECT short_name, city, lat, lon FROM universities", conn)

    D = haversine_km_matrix(
        df["lat"].to_numpy(float),
        df["lon"].to_numpy(float),
        unis["lat"].to_numpy(float),
        unis["lon"].to_numpy(float),
    )
    rows = []
    for j, u in unis.iterrows():
        mask = D[:, j] <= radius_km
        cnt = int(mask.sum())
        med = round(float(df.loc[mask, "price_kzt"].median()), 0) if cnt > 0 else None
        rows.append(
            {
                "uni": u["short_name"],
                "city": u["city"],
                f"within_{int(radius_km)}km": cnt,
                "median_rent_kzt": med,
            }
        )
    out = pd.DataFrame(rows).sort_values(f"within_{int(radius_km)}km", ascending=False)
    zero_n = int((out[f"within_{int(radius_km)}km"] == 0).sum())
    print(f"Universities total: {len(out)} | With >=1 listing <= {radius_km:.0f} km: {len(out) - zero_n} | With 0 listings: {zero_n}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
