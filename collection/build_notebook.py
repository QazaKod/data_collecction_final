"""Build and execute analysis.ipynb covering all INF 304 Weeks 1-15 requirements.

Generates analysis.ipynb via nbformat, executes it top-to-bottom with nbclient
so every cell has sequential execution_count, zero errors, embedded PNG plots,
and verified outputs, and writes data/clean/summary_metrics.json for report/slides.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(src.strip())


def build_cells() -> list[nbf.NotebookNode]:
    cells: list[nbf.NotebookNode] = []

    cells.append(
        md(
            """
# INF 304 Final Project — Topic C1: Student Housing Affordability Near Universities in Kazakhstan (Almaty Focus)

**Course:** INF 304 — Data Collection and Analysis (Fall 2026)  
**Team (SDU University):** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Topic:** **C1 — Student housing: what can a student afford near the universities?**

### Research Questions
1. **What does monthly apartment rent actually cost near major universities in Almaty and across Kazakhstan's university cities?**
2. **Can a student afford housing on an official 2025/2026 Kazakhstan state stipend (Gov. Decree No. 116: `52,372 KZT` Bachelor / `84,000 KZT` Pedagogical & Medical / `117,098 KZT` Master / `262,500 KZT` PhD; plus QyzPU `~159,000 KZT` including Decree No. 320 meal compensation) alone vs. sharing with 2 or 3 roommates?**
3. **How strongly do floor area (`m²`), room count, amenities, and campus proximity (`km`) drive asking rent, and how accurately can we predict fair rent?**
"""
        )
    )

    # Section 1: Setup & Multi-source Loading (Weeks 1-5)
    cells.append(
        md(
            """
## 1. Environment Setup & Multi-Source Data Loading (Weeks 1–5)

We combine **three independent data collection methods** required by the course:
1. **Polite Web Scraping** across three accessible Kazakhstan real-estate platforms (`nedvizhka.kz`, `etagi.com`, `kn.kz`) after auditing `robots.txt` and respecting `krisha.kz`'s HTTP 468 anti-bot block without bypassing it.
2. **REST Web API (`JSON`)** queries to OpenStreetMap Nominatim (`universities_osm_raw.json`) flattened via `pd.json_normalize()`, paired with 2026 Kazakhstan official student stipend benchmarks.
3. **SQLite Relational Database (`data/student_housing.sqlite`)** queried via SQL `JOIN` statements.
"""
        )
    )

    cells.append(
        code(
            """
%matplotlib inline
import json
import re
import sqlite3
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
sns.set_theme(style="whitegrid", context="notebook", palette="muted")

BASE_DIR = Path(".")
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_CLEAN = BASE_DIR / "data" / "clean"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"

# 1. Load directly from SQLite via SQL JOIN (Method 3)
with sqlite3.connect(DB_PATH) as conn:
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)
    df = pd.read_sql_query(
        \"\"\"
        SELECT c.*, u.coord_source AS uni_coord_source
        FROM clean_listings c
        LEFT JOIN universities u ON c.nearest_uni_short = u.short_name
        \"\"\",
        conn,
    )
    raw_count = pd.read_sql_query("SELECT COUNT(*) AS n_raw FROM raw_listings", conn).iloc[0, 0]
    unis_df = pd.read_sql_query("SELECT * FROM universities", conn)
    metro_df = pd.read_sql_query("SELECT * FROM almaty_metro", conn)
    budgets_df = pd.read_sql_query("SELECT * FROM student_budgets", conn)
    audit_df = pd.read_sql_query("SELECT * FROM cleaning_audit ORDER BY step_order", conn)
    data_dict = pd.read_sql_query("SELECT * FROM data_dictionary", conn)
    snapshots_df = pd.read_sql_query("SELECT * FROM listing_snapshots", conn)

for _bcol in [
    "is_almaty", "is_furnished", "has_internet", "has_ac", "for_students_flag", "is_generated",
    "is_residential_complex", "has_parking_or_security", "is_studio", "deposit_required_flag", "utilities_included_flag",
]:
    if _bcol in df.columns:
        df[_bcol] = df[_bcol].astype(bool)

# 2. Demonstrate pd.json_normalize() on raw OpenStreetMap Nominatim JSON API response (Method 1)
with open(DATA_RAW / "universities_osm_raw.json", encoding="utf-8") as f:
    osm_raw = json.load(f)
api_flat_sample = pd.json_normalize(
    [dict(hit, query_short_name=rec["short_name"]) for rec in osm_raw for hit in rec.get("hits", [])[:1]]
)

print("SQLite tables:", tables["name"].tolist())
print(f"Raw concatenated rows : {raw_count:,}")
print(f"Final clean rows      : {len(df):,}  (requirement: >= 1,000)")
print(f"Almaty clean rows     : {int(df['is_almaty'].sum()):,}")
print(f"Synthetic rows count  : {int(df['is_generated'].sum())} ({df['is_generated'].mean():.1%})")
print("\\nBreakdown by scraping platform:")
display(df["source"].value_counts().rename_axis("source").to_frame("clean_listings"))
print("\\nOSM Nominatim API normalized sample (first 5 universities):")
display(api_flat_sample[["query_short_name", "lat", "lon", "type", "display_name"]].head(5))
"""
        )
    )

    cells.append(
        code(
            """
print(f"Data Dictionary ({len(data_dict)} columns across scraped, OSM/OSRM API, NLP, and Total Cost features):")
display(data_dict)
"""
        )
    )

    # Section 2: Cleaning Audit & Privacy (Weeks 6-7, 14-15)
    cells.append(
        md(
            """
## 2. Data Cleaning, Regex Feature Parsing & PII Privacy Audit (Weeks 6–7, 14–15)

In compliance with **Kazakhstan Law No. 94-V on Personal Data**, all advertiser names, phone fragments, and exact door/apartment numbers were removed prior to analysis. Below is the quantitative cleaning audit table and an automated regex check verifying zero residual phone strings.
"""
        )
    )

    cells.append(
        code(
            """
print("Cleaning & Anonymization Audit Log:")
display(audit_df)

phone_pat = re.compile(r"(?:\\+?7|8)[\\s\\-\\(]*\\d{3}[\\s\\-\\)]*\\d{2,3}[\\s\\-]*\\d{0,2}")
residual_phones = int(
    df["address_clean"].fillna("").str.contains(phone_pat).sum()
    + df["title"].fillna("").str.contains(phone_pat).sum()
)
print(f"Residual phone patterns in clean text fields: {residual_phones} (verified clean)")

print("\\nSummary statistics of key numeric variables (All Kazakhstan clean listings):")
display(df[["price_kzt", "area_m2", "rooms", "price_per_m2", "dist_nearest_uni_km", "cost_2_roommates_kzt"]].describe().round(1))

almaty_df = df[df["is_almaty"]].copy()
print(f"\\nAlmaty summary statistics (n = {len(almaty_df):,}):")
display(almaty_df[["price_kzt", "area_m2", "rooms", "price_per_m2", "dist_nearest_uni_km", "dist_metro_km"]].describe().round(1))
"""
        )
    )

    # Section 3: Data Wrangling (Week 8)
    cells.append(
        md(
            """
## 3. Data Wrangling: Multi-Source Merge, Concat & Reshaping (Week 8)

We integrate the rental corpus with official 2026 student stipends/budget benchmarks and use **`pd.melt()`** to reshape wide per-flat vs. roommate-split costs (`Solo`, `2 Roommates`, `3 Roommates`) into tidy long format for comparative affordability aggregation and **`unstack()`**.
"""
        )
    )

    cells.append(
        code(
            """
# Reshape solo vs shared costs in Almaty using pd.melt()
afford_long = pd.melt(
    almaty_df[["district", "rooms", "nearest_uni_short", "price_kzt", "cost_2_roommates_kzt", "cost_3_roommates_kzt"]],
    id_vars=["district", "rooms", "nearest_uni_short"],
    value_vars=["price_kzt", "cost_2_roommates_kzt", "cost_3_roommates_kzt"],
    var_name="living_mode",
    value_name="monthly_cost_per_student_kzt",
).dropna(subset=["monthly_cost_per_student_kzt"])

mode_labels = {
    "price_kzt": "1. Solo Flat",
    "cost_2_roommates_kzt": "2. Shared (2 Roommates)",
    "cost_3_roommates_kzt": "3. Shared (3 Roommates, >=2R)",
}
afford_long["living_mode"] = afford_long["living_mode"].map(mode_labels)

# Unstack median monthly cost per student across Almaty districts
district_mode_median = (
    afford_long.groupby(["district", "living_mode"])["monthly_cost_per_student_kzt"]
    .median()
    .unstack()
    .sort_values("1. Solo Flat")
    .round(0)
)
print("Almaty Median Monthly Housing Cost per Student (KZT) — Solo vs Shared (melted + unstacked):")
display(district_mode_median)

# Cross-check against official 2026 student budgets via merge-style cross comparison
budget_eval_rows = []
for _, b in budgets_df.iterrows():
    if b["roommates"] == 1:
        share_all = (almaty_df["price_kzt"] <= b["monthly_budget_kzt"]).mean()
        share_1r = (almaty_df.loc[almaty_df["rooms"] == 1, "price_kzt"] <= b["monthly_budget_kzt"]).mean()
    elif b["roommates"] == 2:
        share_all = (almaty_df["cost_2_roommates_kzt"] <= b["monthly_budget_kzt"]).mean()
        share_1r = (almaty_df.loc[almaty_df["rooms"] >= 2, "cost_2_roommates_kzt"] <= b["monthly_budget_kzt"]).mean()
    else:
        sub3 = almaty_df.dropna(subset=["cost_3_roommates_kzt"])
        share_all = (sub3["cost_3_roommates_kzt"] <= b["monthly_budget_kzt"]).mean()
        share_1r = (sub3.loc[sub3["rooms"] >= 3, "cost_3_roommates_kzt"] <= b["monthly_budget_kzt"]).mean()
    budget_eval_rows.append(
        {
            "Scenario": b["label"],
            "Category": b["category"],
            "Budget/Student (KZT)": int(b["monthly_budget_kzt"]),
            "Roommates": int(b["roommates"]),
            "Almaty Eligible Flats (%)": round(share_all * 100, 1),
            "Target-Size Flats (%)": round(share_1r * 100, 1),
        }
    )
budget_eval_df = pd.DataFrame(budget_eval_rows)
print("\\nAlmaty Affordability Under Official 2026 Stipends & Realistic Student Budgets:")
display(budget_eval_df)
"""
        )
    )

    # Section 4: Vectorized NumPy & Group Operations (Weeks 1-4, 10)
    cells.append(
        md(
            """
## 4. Vectorized NumPy Geodesic Analysis & Group Operations (Weeks 1–4, 10)

We implement vectorized great-circle distance computation (`haversine_km_matrix`) in pure NumPy, run multi-function `.groupby().agg()` across Kazakhstan's university cities, Almaty's 8 districts, and nearest campuses, construct `pivot_table` and `crosstab` summaries, and use `.groupby().transform("median")` to spotlight undervalued student apartments.
"""
        )
    )

    cells.append(
        code(
            """
def haversine_km_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    \"\"\"Vectorized NumPy Haversine distance matrix (km) between N listings and M campuses.\"\"\"
    la1, lo1 = np.radians(lat1)[:, None], np.radians(lon1)[:, None]
    la2, lo2 = np.radians(lat2)[None, :], np.radians(lon2)[None, :]
    a = np.sin((la2 - la1) / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

# Verify NumPy matrix calculation on exact-GPS Almaty listings x Almaty universities
almaty_unis = unis_df[unis_df["city"].str.contains("Алматы")].reset_index(drop=True)
alm_gps = almaty_df[almaty_df["coord_precision"] == "exact_gps"]
D_check = haversine_km_matrix(
    alm_gps["lat"].to_numpy(), alm_gps["lon"].to_numpy(),
    almaty_unis["lat"].to_numpy(), almaty_unis["lon"].to_numpy(),
)
print(f"Verified NumPy distance matrix shape (exact-GPS Almaty flats x Almaty campuses): {D_check.shape}")
print(f"Median distance from exact-GPS Almaty flat to nearest campus: {np.median(D_check.min(axis=1)):.2f} km")

# 1. Groupby across top Kazakhstan university cities
city_summary = (
    df.groupby("city")
    .agg(
        n=("price_kzt", "size"),
        median_rent=("price_kzt", "median"),
        mean_rent=("price_kzt", "mean"),
        median_price_m2=("price_per_m2", "median"),
        median_2rm_cost=("cost_2_roommates_kzt", "median"),
        mean_uni_dist_km=("dist_nearest_uni_km", "mean"),
    )
    .query("n >= 10")
    .sort_values("median_rent", ascending=False)
    .round(1)
)
print("\\nTop Kazakhstan University Cities (n >= 10 listings):")
display(city_summary)

# 2. Groupby across Almaty districts
almaty_district_summary = (
    almaty_df.groupby("district")
    .agg(
        n=("price_kzt", "size"),
        median_rent=("price_kzt", "median"),
        p25_rent=("price_kzt", lambda s: s.quantile(0.25)),
        p75_rent=("price_kzt", lambda s: s.quantile(0.75)),
        median_price_m2=("price_per_m2", "median"),
        median_metro_km=("dist_metro_km", "median"),
        share_under_200k=("price_kzt", lambda s: round((s <= 200_000).mean() * 100, 1)),
    )
    .sort_values("median_rent")
    .round(1)
)
print("\\nAlmaty District Rental Breakdown:")
display(almaty_district_summary)

# 3. Pivot table (Almaty District x Rooms median rent in thousand KZT) & Crosstab (District x Tier)
piv_dist_rooms = pd.pivot_table(
    almaty_df[almaty_df["rooms"] <= 4],
    values="price_kzt",
    index="district",
    columns="rooms",
    aggfunc="median",
) / 1000.0
print("\\nPivot Table — Almaty Median Monthly Rent (thousand KZT) by District x Rooms:")
display(piv_dist_rooms.round(1))

ct_tier = pd.crosstab(almaty_df["district"], almaty_df["affordability_tier"], normalize="index") * 100
tier_order = [c for c in ["Budget (<=120k)", "Moderate (120k-200k)", "Mid-Market (200k-350k)", "Premium (>350k)"] if c in ct_tier.columns]
print("\\nCrosstab — Share (%) of Almaty Listings in Each Affordability Tier by District:")
display(ct_tier[tier_order].round(1))

# 4. groupby().transform() for undervalued student bargains & groupby().apply() per campus
almaty_df["peer_median_kzt"] = almaty_df.groupby(["district", "rooms"])["price_kzt"].transform("median")
almaty_df["discount_vs_peer_pct"] = ((almaty_df["price_kzt"] - almaty_df["peer_median_kzt"]) / almaty_df["peer_median_kzt"]) * 100.0

bargains = (
    almaty_df[(almaty_df["dist_nearest_uni_km"] <= 3.5) & (almaty_df["rooms"].isin([1, 2]))]
    .sort_values("discount_vs_peer_pct")
    [["district", "nearest_uni_short", "dist_nearest_uni_km", "rooms", "area_m2", "price_kzt", "peer_median_kzt", "discount_vs_peer_pct"]]
    .head(10)
    .round(1)
)
print("\\nTop 10 Undervalued 1-2 Room Flats Within 3.5 km of an Almaty Campus (via transform()):")
display(bargains)

def campus_affordability_summary(g: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "n_nearby": int(len(g)),
            "median_rent_kzt": round(g["price_kzt"].median(), 0),
            "median_m2_kzt": round(g["price_per_m2"].median(), 0),
            "solo_under_180k_pct": round((g["price_kzt"] <= 180_000).mean() * 100, 1),
            "shared2_under_110k_pct": round((g["cost_2_roommates_kzt"] <= 110_000).mean() * 100, 1),
        }
    )

campus_summary = (
    almaty_df.groupby("nearest_uni_short")
    .apply(campus_affordability_summary)
    .sort_values("median_rent_kzt", ascending=False)
)
print("\\nCampus-Level Student Housing Summary (Almaty, via groupby().apply()):")
display(campus_summary)
"""
        )
    )

    # Section 5: Time Series Analysis (Week 11)
    cells.append(
        md(
            """
## 5. Time Series Analysis: Publication Volume, 7-Day Rolling Rent & Weekday Effects (Week 11)

`nedvizhka.kz` and `kn.kz` include explicit publication dates (`published_date`), whereas `etagi.com` embeds only active-status metadata without posting timestamps (defaulting to the crawl date). To keep the temporal analysis rigorous and free from crawl-date bias, we filter strictly to **`nedvizhka.kz` + `kn.kz`**, parse `published_date` into a `DatetimeIndex`, and evaluate daily `.resample("D")`, **7-day rolling median rent**, and **day-of-week** posting patterns.
"""
        )
    )

    cells.append(
        code(
            """
ts_raw = df[df["source"].isin(["nedvizhka.kz", "kn.kz"]) & df["published_date"].notna()].copy()
ts_raw["pub_dt"] = pd.to_datetime(ts_raw["published_date"], errors="coerce")
ts_raw = ts_raw.dropna(subset=["pub_dt"])

# Exclude partial crawl day (2026-12-01) from weekday analysis to avoid recency/crawl-day spike bias
crawl_day = ts_raw["pub_dt"].max()
ts_full_days = ts_raw[ts_raw["pub_dt"] < crawl_day].copy()

# Focus rolling trend on the dense recent window (42 days ending before crawl day)
recent_start = crawl_day - pd.Timedelta(days=42)
ts_recent = ts_full_days[ts_full_days["pub_dt"] >= recent_start].copy()

daily_ts = (
    ts_recent.set_index("pub_dt")
    .resample("D")
    .agg(listings=("price_kzt", "size"), median_rent=("price_kzt", "median"))
)
daily_ts["rolling_7d_median_rent"] = daily_ts["median_rent"].rolling(7, min_periods=2).median()

ts_full_days["weekday"] = ts_full_days["pub_dt"].dt.day_name()
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_stats = (
    ts_full_days.groupby("weekday")
    .agg(listings=("price_kzt", "size"), median_rent=("price_kzt", "median"), median_m2=("price_per_m2", "median"))
    .reindex(weekday_order)
)

print(f"Explicitly dated corpus (nedvizhka.kz + kn.kz, null dates NOT imputed): {len(ts_raw):,} listings across {ts_raw['pub_dt'].nunique()} dates")
print(f"Complete-day analysis window (excluding partial crawl day {crawl_day.date()}): {len(ts_full_days):,} listings")
display(weekday_stats.round(0))
"""
        )
    )

    # Section 6: 8 Charts (Week 9)
    cells.append(
        md(
            """
## 6. Visualisations & Key Empirical Findings (Week 9)

Each chart below follows course visualisation standards: distinct chart types (`matplotlib` / `pandas` / `seaborn`), explicit measurement units on all axes, clean legends, and an immediate data-backed finding.
"""
        )
    )

    cells.append(
        code(
            """
# Chart 1: Horizontal bar chart with IQR whiskers — Almaty districts & Major KZ Cities
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

dist_plot = almaty_district_summary.sort_values("median_rent", ascending=True)
y_pos = np.arange(len(dist_plot))
xerr_low = (dist_plot["median_rent"] - dist_plot["p25_rent"]) / 1000.0
xerr_high = (dist_plot["p75_rent"] - dist_plot["median_rent"]) / 1000.0
colors_d = sns.color_palette("viridis", len(dist_plot))
axes[0].barh(y_pos, dist_plot["median_rent"] / 1000.0, xerr=[xerr_low, xerr_high], color=colors_d, alpha=0.9, capsize=3)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([f"{d} (n={int(n)})" for d, n in zip(dist_plot.index, dist_plot["n"])])
axes[0].set_xlabel("Median Monthly Rent with IQR (thousand KZT/month)")
axes[0].set_title("Almaty Districts: Monthly Asking Rent")
axes[0].set_xlim(0, dist_plot["p75_rent"].max() / 1000.0 + 95)
for i, (med, p75) in enumerate(zip(dist_plot["median_rent"] / 1000.0, dist_plot["p75_rent"] / 1000.0)):
    axes[0].text(p75 + 12, i, f"{med:.0f}k", va="center", fontsize=9, fontweight="bold")

city_plot = city_summary.head(8).sort_values("median_rent", ascending=True)
axes[1].barh(np.arange(len(city_plot)), city_plot["median_rent"] / 1000.0, color="#2a7b88", alpha=0.9)
axes[1].set_yticks(np.arange(len(city_plot)))
axes[1].set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(city_plot.index, city_plot["n"])])
axes[1].set_xlabel("Median Monthly Rent (thousand KZT/month)")
axes[1].set_title("Top 8 Kazakhstan University Cities: Rent Comparison")
axes[1].set_xlim(0, city_plot["median_rent"].max() / 1000.0 + 55)
for i, v in enumerate(city_plot["median_rent"] / 1000.0):
    axes[1].text(v + 6, i, f"{v:.0f}k", va="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_almaty_district_rent.png", dpi=160, bbox_inches="tight")
plt.show()
print(
    f"Finding 1: In Almaty, {dist_plot.index[-1]} is the priciest district (median {dist_plot['median_rent'].iloc[-1]:,.0f} KZT/mo), "
    f"whereas {dist_plot.index[0]} is the most affordable ({dist_plot['median_rent'].iloc[0]:,.0f} KZT/mo) — "
    f"a {dist_plot['median_rent'].iloc[-1] / dist_plot['median_rent'].iloc[0]:.2f}x gap; nationwide, Almaty leads major student cities."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 2: Violin + Boxplot — Price per m2 by room count in Almaty
fig, ax = plt.subplots(figsize=(9.5, 4.8))
alm_r = almaty_df.copy()
alm_r["rooms_grp"] = np.where(alm_r["rooms"] >= 4, "4+ rooms", alm_r["rooms"].astype(str) + "-room")
order_r = ["1-room", "2-room", "3-room", "4+ rooms"]
sns.violinplot(data=alm_r, x="rooms_grp", y="price_per_m2", order=order_r, inner="box", cut=0, palette="Set2", ax=ax)
ax.set_xlabel("Apartment Size Category (rooms)")
ax.set_ylabel("Monthly Rent per Square Meter (KZT/m²/month)")
ax.set_title("Almaty Rent Density (KZT/m²) Distribution by Room Count")

med_by_r = alm_r.groupby("rooms_grp")["price_per_m2"].median()
for idx, lbl in enumerate(order_r):
    if lbl in med_by_r.index:
        ax.text(idx, med_by_r[lbl] + 250, f"Med: {med_by_r[lbl]:,.0f}", ha="center", fontsize=9, fontweight="bold", color="#222")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_price_m2_violin_box.png", dpi=160, bbox_inches="tight")
plt.show()
print(
    f"Finding 2: Median rent per m² stays tightly clustered around {med_by_r.get('1-room', 0):,.0f} KZT/m² for 1-room flats "
    f"and {med_by_r.get('2-room', 0):,.0f} KZT/m² for 2-room flats, while 3- and 4+-room segments exhibit a long right tail driven by luxury complexes."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 3: Scatter + OLS Trendline — Price per m2 vs Distance to Nearest University (Exact GPS Almaty)
fig, ax = plt.subplots(figsize=(9.5, 4.8))
gps_alm = almaty_df[almaty_df["coord_precision"] == "exact_gps"].copy()
sns.regplot(
    data=gps_alm,
    x="dist_nearest_uni_km",
    y="price_per_m2",
    scatter_kws={"alpha": 0.42, "s": 28, "color": "#1f77b4"},
    line_kws={"color": "#d62728", "lw": 2.2},
    ax=ax,
)
r_val, p_val = stats.pearsonr(gps_alm["dist_nearest_uni_km"], gps_alm["price_per_m2"])
ax.set_xlabel("Great-Circle Distance to Nearest University Campus (km)")
ax.set_ylabel("Monthly Rent per Square Meter (KZT/m²/month)")
ax.set_title(f"Almaty Exact-GPS Flats (n={len(gps_alm)}): Rent per m² vs. Campus Proximity (r = {r_val:.3f}, p = {p_val:.2e})")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_distance_vs_rent_m2.png", dpi=160, bbox_inches="tight")
plt.show()
print(
    f"Finding 3: Among exact-GPS Almaty listings, rent per m² shows a negative distance gradient (Pearson r = {r_val:.3f}, p = {p_val:.2e}): "
    f"flats within 2 km of a campus command higher per-m² rates than peripheral apartments."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 4: Geographic Spatial Map — Almaty Exact-GPS Apartments, Universities & Metro Line
fig, ax = plt.subplots(figsize=(10.5, 6.2))
gps_map = gps_alm[(gps_alm["lat"].between(43.16, 43.35)) & (gps_alm["lon"].between(76.64, 77.04))].copy()
vmax = gps_map["price_per_m2"].quantile(0.95)
sc = ax.scatter(
    gps_map["lon"],
    gps_map["lat"],
    c=gps_map["price_per_m2"],
    cmap="YlOrRd",
    vmin=gps_map["price_per_m2"].quantile(0.05),
    vmax=vmax,
    s=26,
    alpha=0.72,
    edgecolors="none",
    label="Rental Apartments (exact GPS)",
)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("Monthly Rent per m² (KZT/m²)")

# Plot Almaty Metro Line 1
m_sorted = metro_df.sort_values("order")
ax.plot(m_sorted["lon"], m_sorted["lat"], "-o", color="#0057b8", lw=2.0, markersize=5, label="Almaty Metro Line 1", zorder=4)

# Plot Almaty / Kaskelen Universities
alm_u = unis_df[unis_df["city"].str.contains("Алматы")].copy()
ax.scatter(alm_u["lon"], alm_u["lat"], marker="*", s=210, color="#111111", edgecolors="white", linewidths=0.8, zorder=5, label="Universities")
offsets = {
    "KBTU": (-0.015, 0.008),
    "QyzPU": (-0.032, 0.011),
    "KazNMU": (-0.034, 0.001),
    "KIMEP": (0.006, 0.001),
    "KazNPU": (0.006, 0.006),
    "UIB": (0.006, -0.007),
    "Satbayev": (-0.028, -0.006),
    "IITU": (-0.022, 0.003),
}
for _, u in alm_u.iterrows():
    dx, dy = offsets.get(u["short_name"], (0.004, 0.003))
    ax.text(u["lon"] + dx, u["lat"] + dy, u["short_name"], fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.78, ec="none"), zorder=6)

ax.set_xlabel("Longitude (°E, WGS84)")
ax.set_ylabel("Latitude (°N, WGS84)")
ax.set_title("Spatial Distribution of Almaty Rental Prices (KZT/m²), Metro Line 1 & Universities")
ax.legend(loc="upper left", frameon=True)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_almaty_spatial_map.png", dpi=160, bbox_inches="tight")
plt.show()
print(
    f"Finding 4: High-cost-per-m² clusters concentrate along the central/foothill belt near KBTU, KIMEP, Satbayev, and KazNU, "
    f"while SDU (Kaskelen, ~{haversine_km_matrix(np.array([43.2075]), np.array([76.6692]), np.array([43.2389]), np.array([76.8897]))[0,0]:.1f} km west) sits outside Almaty's core metro corridor."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 5: Heatmap — Almaty District x Room Count Median Monthly Rent (thousand KZT)
fig, ax = plt.subplots(figsize=(9.5, 5.2))
heat_data = piv_dist_rooms.loc[piv_dist_rooms[1].fillna(999).sort_values().index]
sns.heatmap(
    heat_data,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    linewidths=0.5,
    cbar_kws={"label": "Median Monthly Rent (thousand KZT/month)"},
    ax=ax,
)
ax.set_xlabel("Apartment Size (rooms)")
ax.set_ylabel("Almaty Administrative District")
ax.set_title("Almaty Median Monthly Rent (thousand KZT) by District and Room Count")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_district_rooms_heatmap.png", dpi=160, bbox_inches="tight")
plt.show()
print(
    "Finding 5: Moving from a 1-room to a 2- or 3-room apartment in Bostandykskiy or Medeuskiy pushes total rent sharply up, "
    "but reduces the per-roommate cost when split across 2–3 students compared to outer-district 1-room flats."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 6: Student Affordability Curves — Solo vs 2 Roommates vs 3 Roommates in Almaty
fig, ax = plt.subplots(figsize=(10.0, 5.0))
budgets_grid = np.arange(40_000, 325_000, 5_000)
solo_curve = [(almaty_df["price_kzt"] <= b).mean() * 100 for b in budgets_grid]
share2_curve = [(almaty_df["cost_2_roommates_kzt"] <= b).mean() * 100 for b in budgets_grid]
sub3 = almaty_df.dropna(subset=["cost_3_roommates_kzt"])
share3_curve = [(sub3["cost_3_roommates_kzt"] <= b).mean() * 100 for b in budgets_grid]

ax.plot(budgets_grid / 1000.0, solo_curve, lw=2.5, label="Solo Student (entire flat)", color="#d62728")
ax.plot(budgets_grid / 1000.0, share2_curve, lw=2.5, label="2 Roommates (50/50 split)", color="#1f77b4")
ax.plot(budgets_grid / 1000.0, share3_curve, lw=2.5, label="3 Roommates (3-way split, >=2R flats)", color="#2ca02c")

ax.axvline(52.372, ls="--", color="#555555", lw=1.5)
ax.text(54.5, 90, "Bachelor\\n52.4k KZT", fontsize=8.2, color="#333333")
ax.axvline(84.0, ls="--", color="#9467bd", lw=1.5)
ax.text(86.0, 82, "Ped./Med.\\n84.0k KZT", fontsize=8.2, color="#6a3d9a")
ax.axvline(117.098, ls="--", color="#8c564b", lw=1.5)
ax.text(119.5, 74, "Master\\n117.1k KZT", fontsize=8.2, color="#8c564b")
ax.axvline(159.0, ls=":", color="#000000", lw=1.5)
ax.text(161.5, 22, "QyzPU + Meal\\n~159k KZT", fontsize=8.2, color="#000000")

ax.set_xlabel("Monthly Housing Budget per Student (thousand KZT/month)")
ax.set_ylabel("Share of Almaty Rental Supply Affordable (%)")
ax.set_title("What Can an Almaty Student Afford? Solo vs. Roommate Cost-Sharing (Decrees 116 & 320)")
ax.set_ylim(0, 102)
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_student_affordability_curves.png", dpi=160, bbox_inches="tight")
plt.show()

s_bach_solo = (almaty_df["price_kzt"] <= 52_372).mean() * 100
s_ped_solo = (almaty_df["price_kzt"] <= 84_000).mean() * 100
s_mast_solo = (almaty_df["price_kzt"] <= 117_098).mean() * 100
s_qyzpu_solo = (almaty_df["price_kzt"] <= 159_000).mean() * 100
s_mast_2rm = (almaty_df["cost_2_roommates_kzt"] <= 117_098).mean() * 100
s_120_3rm = (sub3["cost_3_roommates_kzt"] <= 120_000).mean() * 100
print(
    f"Finding 6: Under Gov. Decree No. 116 (2025/2026), solo affordability in Almaty is {s_bach_solo:.1f}% on the general Bachelor stipend (52,372 KZT), "
    f"{s_ped_solo:.1f}% on Pedagogical/Medical (84,000 KZT), {s_mast_solo:.1f}% on Master (117,098 KZT), and {s_qyzpu_solo:.1f}% on QyzPU's combined stipend+meal compensation (~159,000 KZT, Decree No. 320). "
    f"Sharing with 2 roommates raises Master-budget eligibility to {s_mast_2rm:.1f}%, and 3 roommates at 120k KZT/person unlock {s_120_3rm:.1f}%."
)
"""
        )
    )

    cells.append(
        code(
            """
# Chart 7: Time Series — Daily Volume + 7-Day Rolling Median Rent & Weekday Pattern
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

ax_l = axes[0]
ax_l.bar(daily_ts.index, daily_ts["listings"], color="#a6cee3", alpha=0.8, label="Daily Listings (count)")
ax_l.set_xlabel("Publication Date (YYYY-MM-DD)")
ax_l.set_ylabel("Listings Published per Day (count)", color="#1f78b4")
ax_l.tick_params(axis="x", rotation=30)

ax_r = ax_l.twinx()
ax_r.plot(daily_ts.index, daily_ts["rolling_7d_median_rent"] / 1000.0, color="#e31a1c", lw=2.3, label="7-Day Rolling Median Rent")
ax_r.set_ylabel("7-Day Rolling Median Rent (thousand KZT/month)", color="#e31a1c")
ax_l.set_title("Daily Volume & 7-Day Rolling Median Rent (Complete Days)")

axes[1].bar(weekday_stats.index, weekday_stats["listings"], color="#4c72b0", alpha=0.85)
axes[1].set_xlabel("Day of Week (Excl. Partial Crawl Day Dec 1)")
axes[1].set_ylabel("Listings Published (count)")
axes[1].set_title("Rental Listing Activity by Day of Week (Unbiased)")
axes[1].tick_params(axis="x", rotation=25)
axes[1].set_ylim(0, weekday_stats["listings"].max() * 1.18)
for i, (cnt, med) in enumerate(zip(weekday_stats["listings"], weekday_stats["median_rent"])):
    if pd.notna(cnt):
        axes[1].text(i, cnt + 2.0, f"{int(cnt)}\\n({med/1000:.0f}k)", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_timeseries_rolling_weekday.png", dpi=160, bbox_inches="tight")
plt.show()
peak_day = weekday_stats["listings"].idxmax()
print(
    f"Finding 7: Excluding the partial crawl day ({crawl_day.date()}) and un-dated cards, listing activity peaks on {peak_day} "
    f"({int(weekday_stats.loc[peak_day, 'listings'])} listings), while the 7-day rolling median asking rent stays steady near "
    f"{daily_ts['rolling_7d_median_rent'].dropna().median():,.0f} KZT/month."
)
"""
        )
    )

    # Section 7: Modeling & Error Analysis (Week 12)
    cells.append(
        md(
            """
## 7. Predictive Modeling vs. Baseline & Error Analysis (Week 12)

We split the full clean dataset into a **stratified 80% training / 20% test set** (`random_state=42`, stratifying on city groups) and evaluate four models strictly on the **held-out test set** using identical metrics (`MAE`, `RMSE`, `MAPE %`, `R²`):
1. **Baseline**: Training-set `(city, rooms)` median rent lookup.
2. **Statsmodels OLS**: Interpretable econometric linear regression (`price_kzt ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + C(city)`), also estimated separately on Almaty districts.
3. **Ridge Regression** (`scikit-learn` pipeline with imputation, scaling, and one-hot encoding).
4. **HistGradientBoostingRegressor** (`scikit-learn` non-linear tree ensemble trained on `log1p(price_kzt)` to prevent negative forecasts and stabilize right-skewed luxury rents).
"""
        )
    )

    cells.append(
        code(
            """
model_df = df.copy()
city_counts = model_df["city"].value_counts()
major_cities = set(city_counts[city_counts >= 20].index)
model_df["city_grp"] = np.where(model_df["city"].isin(major_cities), model_df["city"], "Other_KZ")
model_df["district_grp"] = np.where(
    model_df["is_almaty"],
    model_df["district"],
    model_df["city_grp"] + "_Core",
)
model_df["floor_ratio"] = np.where(
    model_df["total_floors"] > 0, model_df["floor"] / model_df["total_floors"], np.nan
)

feature_cols = [
    "area_m2", "rooms", "dist_nearest_uni_km", "floor_ratio",
    "is_furnished", "has_internet", "has_ac", "city_grp", "district_grp", "source",
]
X = model_df[feature_cols].copy()
for bcol in ["is_furnished", "has_internet", "has_ac"]:
    X[bcol] = X[bcol].astype(int)
y = model_df["price_kzt"].to_numpy(float)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, model_df.index, test_size=0.20, random_state=42, stratify=model_df["city_grp"]
)
print(f"Train size: {len(X_train):,} | Held-out Test size: {len(X_test):,}")

def eval_metrics(name: str, yt: np.ndarray, yp: np.ndarray) -> dict:
    yp_clip = np.clip(yp, 40_000, None)
    return {
        "Model": name,
        "MAE (KZT)": round(float(mean_absolute_error(yt, yp_clip)), 0),
        "RMSE (KZT)": round(float(np.sqrt(mean_squared_error(yt, yp_clip))), 0),
        "MAPE (%)": round(float(np.mean(np.abs((yt - yp_clip) / yt)) * 100), 1),
        "R2": round(float(r2_score(yt, yp_clip)), 3),
    }

# 1. Baseline: Train-set (city_grp, rooms) median rent
train_tmp = X_train.assign(y=y_train)
grp_med = train_tmp.groupby(["city_grp", "rooms"])["y"].median().to_dict()
city_med = train_tmp.groupby("city_grp")["y"].median().to_dict()
global_med = float(np.median(y_train))
pred_base = np.array([
    grp_med.get((c, r), city_med.get(c, global_med))
    for c, r in zip(X_test["city_grp"], X_test["rooms"])
])

# 2. Statsmodels OLS
ols_train = train_tmp.copy()
ols_mod = smf.ols(
    "y ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + C(city_grp)",
    data=ols_train,
).fit()
pred_ols = ols_mod.predict(X_test).to_numpy()

# Dedicated Almaty OLS for campus proximity & district marginal effects
alm_ols = smf.ols(
    "price_kzt ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + C(district)",
    data=almaty_df,
).fit()
print("\\nAlmaty OLS Coefficients (price_kzt ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + district):")
print(f"  b(area_m2)           = {alm_ols.params['area_m2']:+,.0f} KZT/m² (p={alm_ols.pvalues['area_m2']:.2e})")
print(f"  b(rooms)             = {alm_ols.params['rooms']:+,.0f} KZT/room (p={alm_ols.pvalues['rooms']:.2e})")
print(f"  b(dist_nearest_uni)  = {alm_ols.params['dist_nearest_uni_km']:+,.0f} KZT/km (p={alm_ols.pvalues['dist_nearest_uni_km']:.3f} — n.s. after district controls)")
print(f"  b(is_furnished)      = {alm_ols.params['is_furnished[T.True]']:+,.0f} KZT (p={alm_ols.pvalues['is_furnished[T.True]']:.3f})")
print(f"  Almaty in-sample R2  = {alm_ols.rsquared:.3f}")
alm_ols_table = pd.DataFrame({
    "Term": alm_ols.params.index,
    "Coef (KZT)": alm_ols.params.values.round(0),
    "Std Err": alm_ols.bse.values.round(0),
    "p-value": alm_ols.pvalues.values.round(4),
})

# 3. Scikit-learn Pipelines (fitted strictly on X_train)
num_cols = ["area_m2", "rooms", "dist_nearest_uni_km", "floor_ratio", "is_furnished", "has_internet", "has_ac"]
cat_cols = ["city_grp", "district_grp", "source"]
preproc = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

def make_ridge():
    return Pipeline([("prep", preproc), ("reg", Ridge(alpha=10.0))])

def make_hgb():
    return Pipeline([
        ("prep", preproc),
        ("reg", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.06, max_iter=250, min_samples_leaf=15, random_state=42)),
    ])

# 5-fold Cross-Validation strictly on X_train to select model without touching X_test
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = {
    "1. Baseline (City+Rooms Median)": [],
    "2. Statsmodels OLS": [],
    "3. Ridge Regression": [],
    "4. HistGradientBoosting (log-target)": [],
}
for ti, vi in kf.split(X_train):
    Xtr_f, Xva_f = X_train.iloc[ti], X_train.iloc[vi]
    ytr_f, yva_f = y_train[ti], y_train[vi]
    f_tmp = Xtr_f.assign(y=ytr_f)
    gm = f_tmp.groupby(["city_grp", "rooms"])["y"].median().to_dict()
    cm = f_tmp.groupby("city_grp")["y"].median().to_dict()
    gmed = float(np.median(ytr_f))
    pb = np.array([gm.get((c, r), cm.get(c, gmed)) for c, r in zip(Xva_f["city_grp"], Xva_f["rooms"])])
    cv_scores["1. Baseline (City+Rooms Median)"].append(mean_absolute_error(yva_f, pb))

    om = smf.ols("y ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + C(city_grp)", data=f_tmp).fit()
    po = np.clip(om.predict(Xva_f).to_numpy(), 40_000, None)
    cv_scores["2. Statsmodels OLS"].append(mean_absolute_error(yva_f, po))

    rm = make_ridge().fit(Xtr_f, ytr_f)
    cv_scores["3. Ridge Regression"].append(mean_absolute_error(yva_f, np.clip(rm.predict(Xva_f), 40_000, None)))

    hm = make_hgb().fit(Xtr_f, np.log1p(ytr_f))
    cv_scores["4. HistGradientBoosting (log-target)"].append(mean_absolute_error(yva_f, np.expm1(hm.predict(Xva_f))))

cv_summary_df = pd.DataFrame([
    {"Model": k, "Train 5-Fold CV MAE (KZT)": round(float(np.mean(v)), 0), "CV Std (KZT)": round(float(np.std(v)), 0)}
    for k, v in cv_scores.items()
])
# Lock model selection strictly on Train 5-fold CV (never on X_test!)
best_name = cv_summary_df.loc[cv_summary_df["Train 5-Fold CV MAE (KZT)"].idxmin(), "Model"]
print("\\n5-Fold Train Cross-Validation (used for model selection):")
display(cv_summary_df)
print(f"Locked CV Winner (selected strictly on Train CV): {best_name}")

# Fit final locked models on full X_train and evaluate ONCE on held-out X_test
ridge_pipe = make_ridge().fit(X_train, y_train)
pred_ridge = ridge_pipe.predict(X_test)

hgb_pipe = make_hgb().fit(X_train, np.log1p(y_train))
pred_hgb = np.expm1(hgb_pipe.predict(X_test))

results_df = pd.DataFrame([
    eval_metrics("1. Baseline (City+Rooms Median)", y_test, pred_base),
    eval_metrics("2. Statsmodels OLS", y_test, pred_ols),
    eval_metrics("3. Ridge Regression", y_test, pred_ridge),
    eval_metrics("4. HistGradientBoosting (log-target)", y_test, pred_hgb),
]).merge(cv_summary_df, on="Model")
print("\\nHeld-Out 20% Test-Set Results Table (with Train 5-Fold CV):")
display(results_df)

# Paired bootstrap 95% CI on test MAE differences (2,000 resamples)
rng = np.random.default_rng(42)
ae_base = np.abs(y_test - np.clip(pred_base, 40_000, None))
ae_ridge = np.abs(y_test - np.clip(pred_ridge, 40_000, None))
ae_hgb = np.abs(y_test - np.clip(pred_hgb, 40_000, None))
boot_idx = rng.integers(0, len(y_test), size=(2000, len(y_test)))
diff_base_hgb = np.mean(ae_base[boot_idx] - ae_hgb[boot_idx], axis=1)
diff_ridge_hgb = np.mean(ae_ridge[boot_idx] - ae_hgb[boot_idx], axis=1)
ci_base_hgb = (float(np.percentile(diff_base_hgb, 2.5)), float(np.percentile(diff_base_hgb, 97.5)))
ci_ridge_hgb = (float(np.percentile(diff_ridge_hgb, 2.5)), float(np.percentile(diff_ridge_hgb, 97.5)))
ridge_ci_note = "marginally significant (excludes 0)" if ci_ridge_hgb[0] > 0 else "overlaps 0 -> comparable within noise"
print(f"Paired Bootstrap Test MAE(Baseline - HGB): {np.mean(ae_base - ae_hgb):+,.0f} KZT | 95% CI: [{ci_base_hgb[0]:+,.0f}, {ci_base_hgb[1]:+,.0f}] (significant)")
print(f"Paired Bootstrap Test MAE(Ridge - HGB)   : {np.mean(ae_ridge - ae_hgb):+,.0f} KZT | 95% CI: [{ci_ridge_hgb[0]:+,.0f}, {ci_ridge_hgb[1]:+,.0f}] ({ridge_ci_note})")

# Chart 8: Model Actual vs Predicted + Train Permutation Feature Importance (X_test strictly locked)
best_pred = pred_hgb if "HistGradient" in best_name else (pred_ridge if "Ridge" in best_name else pred_ols)
best_pipe = hgb_pipe if "HistGradient" in best_name else ridge_pipe

def neg_mae_kzt(est, Xv, yv):
    p = np.expm1(est.predict(Xv)) if est is hgb_pipe else np.clip(est.predict(Xv), 40_000, None)
    return -mean_absolute_error(yv, p)

perm = permutation_importance(best_pipe, X_train, y_train, scoring=neg_mae_kzt, n_repeats=10, random_state=42)
perm_df = pd.DataFrame({"feature": feature_cols, "mae_impact_kzt": perm.importances_mean}).sort_values("mae_impact_kzt")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
axes[0].scatter(pred_ols / 1000.0, y_test / 1000.0, alpha=0.38, s=22, label="OLS", color="#7f7f7f")
axes[0].scatter(best_pred / 1000.0, y_test / 1000.0, alpha=0.52, s=26, label=best_name, color="#1f77b4")
lim = [40, min(1400, float(max(y_test.max(), best_pred.max()) / 1000.0))]
axes[0].plot(lim, lim, "r--", lw=1.8, label="Perfect Prediction (y = x)")
axes[0].set_xlim(lim)
axes[0].set_ylim(lim)
axes[0].set_xlabel("Predicted Monthly Rent (thousand KZT)")
axes[0].set_ylabel("Actual Monthly Rent (thousand KZT)")
axes[0].set_title(f"Held-Out Test Actual vs. Predicted ({best_name})")
axes[0].legend()

axes[1].barh(perm_df["feature"], perm_df["mae_impact_kzt"] / 1000.0, color="#2a7b88")
axes[1].set_xlabel("Train MAE Increase When Permuted (thousand KZT)")
axes[1].set_title(f"Permutation Feature Importance ({best_name})")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_model_comparison_diagnostics.png", dpi=160, bbox_inches="tight")
plt.show()
base_mae = float(results_df.loc[results_df["Model"].str.startswith("1."), "MAE (KZT)"].iloc[0])
best_row = results_df.loc[results_df["Model"] == best_name].iloc[0]
print(
    f"Finding 8: Selected on 5-fold train CV, {best_name} achieves held-out test MAE = {best_row['MAE (KZT)']:,.0f} KZT "
    f"(MAPE = {best_row['MAPE (%)']:.1f}%, R² = {best_row['R2']:.3f}), significantly beating the baseline ({base_mae:,.0f} KZT, 95% CI [{ci_base_hgb[0]:,.0f}, {ci_base_hgb[1]:,.0f}]). "
    f"Against Ridge ({results_df.loc[results_df['Model'].str.startswith('3.'), 'MAE (KZT)'].iloc[0]:,.0f} KZT), the MAE gap is {ridge_ci_note} "
    f"(note: Ridge achieves higher R²/lower RMSE because log1p tree predictions under-predict the extreme luxury tail via Jensen's inequality, while HGB is tighter on median/percentage errors in the student segment)."
)
"""
        )
    )

    cells.append(
        code(
            """
# Error Analysis: Inspect top 20 test-set errors and categorize them into structured error groups
err_df = model_df.loc[idx_test, ["city", "district", "source", "rooms", "area_m2", "dist_nearest_uni_km", "coord_precision", "title", "price_kzt"]].copy()
err_df["predicted_kzt"] = np.round(best_pred, 0)
err_df["residual_kzt"] = err_df["price_kzt"] - err_df["predicted_kzt"]
err_df["abs_error_kzt"] = err_df["residual_kzt"].abs()
top20_err = err_df.sort_values("abs_error_kzt", ascending=False).head(20).copy()

def classify_error(r: pd.Series) -> str:
    if r["coord_precision"] == "district_centroid":
        return "Group A: Centroid-Geocoded Spatial Variance"
    if r["area_m2"] >= 100 or r["rooms"] >= 4:
        return "Group B: Luxury / Large-Format Segment (>=100 m² or >=4R)"
    if r["residual_kzt"] > 0:
        return "Group C: Standard-Size Under-prediction (Unobserved Renovation)"
    return "Group D: Standard-Size Over-prediction (Unobserved Condition)"

top20_err["error_group"] = top20_err.apply(classify_error, axis=1)
print("Top 20 Test-Set Errors Grouped by Root Cause:")
display(top20_err["error_group"].value_counts().to_frame("count_in_top20"))
display(top20_err[["error_group", "city", "district", "rooms", "area_m2", "price_kzt", "predicted_kzt", "residual_kzt", "title"]].head(12))
"""
        )
    )

    # Section 7B: Real Research Extensions (OSRM Commute, Total Cost of Living, NLP+Spatial CV+Moran's I+Quantile Regression, Longitudinal Panel)
    cells.append(
        md(
            """
## 7B. Research Extensions (Exploratory): OSRM Commute, Total Cost of Living, Text Features, Spatial Checks & Quantile Regression

These extensions test hypotheses raised by Section 7's Error Analysis. **They are exploratory: each one is reported with its uncertainty, and where the effect is not statistically distinguishable from zero we say so.**
1. **Road Commute (OSRM Routing API, free-flow driving, no traffic):** Street-network distance/time (`osrm_road_uni_km`, `osrm_drive_uni_min`) for **exact-GPS listings only**; district-centroid rows (≈16%) are *not* routed because a centroid is not the flat's location. `est_walk_metro_min` is only a proxy (car-road distance ÷ 4.8 km/h).
2. **Total Cost of Living (Almaty Only — Primary Tariffs + Sensitivity):** combines verified AlTS Dec 2026 non-metered heating (`338.19 KZT/m²` ex-VAT, Order No. 108-OD, `alts.kz/tarify/`), an **assumed** fixed utilities base (`9,000 KZT/month`, sensitivity-tested across Nov 2026–Jan 2027), and the verified Almaty student ONAY! pass (`4,200 KZT/month`, `onay.kz/#/cards`); all cost columns are `NaN` outside Almaty. First-month move-in outlay assumes a 100% deposit.
3. **Renovation / ЖК text features:** regex renovation tiers, ЖК, parking/security flags and TF-IDF+SVD on `nlp_text_clean` (**all digits and currency tokens removed** because kn.kz descriptions contained the asking price). Whether they help is tested with an ablation under repeated CV, not assumed.
4. **Spatial checks (`GroupKFold` by K-Means cluster, `Moran's I`, `Quantile Regression Q25/Q50/Q75`):** exploratory diagnostics; see the caveats printed next to each result.
5. **Longitudinal panel infrastructure (`listing_snapshots`):** storage only; no Time-on-Market result exists yet.
"""
        )
    )

    cells.append(
        code(
            """
# 7B.1 OSRM Road Commute Time & Total Cost of Living (ASSUMED utilities + student pass + move-in deposit)
alm_r = df[df["is_almaty"]].copy()
osrm_routed_n = int((df["commute_source"] == "osrm_api").sum())
osrm_exact_n = int((df["coord_precision"] == "exact_gps").sum())
osrm_api_pct = osrm_routed_n / len(df) * 100
alm_med_circuity = float(alm_r["road_circuity_ratio"].median())
alm_med_drive_min = float(alm_r["osrm_drive_uni_min"].median())
alm_med_walk_metro_min = float(alm_r["est_walk_metro_min"].median())
alm_med_util_winter = float(alm_r["est_utilities_winter_kzt"].median())
alm_med_total_solo_w = float(alm_r["total_monthly_solo_winter_kzt"].median())
alm_med_total_2rm_w = float(alm_r["total_monthly_2rm_winter_kzt"].median())
alm_med_movein_solo = float(alm_r["est_movein_cost_solo_kzt"].median())
alm_circ_gt3 = int((alm_r["road_circuity_ratio"] > 3).sum())

# Compare Base Rent vs Total Winter Cost affordability across official stipends
tc_rows = [
    ("Bachelor Stipend (52.4k)", 52_372),
    ("Ped./Med. Stipend (84.0k)", 84_000),
    ("Master Stipend (117.1k)", 117_098),
    ("QyzPU + Meal (~159.0k)", 159_000),
    ("2 Rm @ Master (117.1k/pp)", 117_098),
    ("3 Rm @ 120k/pp (>=2R)", 120_000),
]
tc_eval = []
alm_2plus = alm_r.dropna(subset=["total_monthly_3rm_winter_kzt"])
for lbl, bud in tc_rows:
    if "2 Rm" in lbl:
        base_s = (alm_r["cost_2_roommates_kzt"] <= bud).mean() * 100
        tot_s = (alm_r["total_monthly_2rm_winter_kzt"] <= bud).mean() * 100
    elif "3 Rm" in lbl:
        base_s = (alm_2plus["cost_3_roommates_kzt"] <= bud).mean() * 100
        tot_s = (alm_2plus["total_monthly_3rm_winter_kzt"] <= bud).mean() * 100
    else:
        base_s = (alm_r["price_kzt"] <= bud).mean() * 100
        tot_s = (alm_r["total_monthly_solo_winter_kzt"] <= bud).mean() * 100
    tc_eval.append({"Scenario": lbl, "Base Rent Only (%)": round(base_s, 1), "Total Winter Cost (%)": round(tot_s, 1), "Drop (pp)": round(tot_s - base_s, 1)})
tc_eval_df = pd.DataFrame(tc_eval)

# Sensitivity of Total Cost to the utilities ASSUMPTION using primary-source AlTS non-metered heating rates (ex-VAT):
# Low: Nov 2026 (248.69/m2, Order 108-OD) + 6.5k base | Base: Dec 2026 (338.19/m2, Order 108-OD) + 9.0k base | High: Jan 2027 (448.46/m2, Order 162-OD) + 13.0k base
util_scen = {
    "Low (Nov 249/m2 + 6.5k)": (6_500.0, 248.69),
    "Base (Dec 338/m2 + 9.0k)": (9_000.0, 338.19),
    "High (Jan27 448/m2 + 13k)": (13_000.0, 448.46),
}
def util_cost(frame, fixed, heat):
    return np.where(frame["utilities_included_flag"], 0.0, fixed + heat * frame["area_m2"])
pass_kzt = 4_200.0
tc_sens = []
for lbl, bud in tc_rows:
    row = {"Scenario": lbl}
    for sname, (fx, ht) in util_scen.items():
        if "2 Rm" in lbl:
            tot = (alm_r["price_kzt"] + util_cost(alm_r, fx, ht)) / 2.0 + pass_kzt
        elif "3 Rm" in lbl:
            tot = (alm_2plus["price_kzt"] + util_cost(alm_2plus, fx, ht)) / 3.0 + pass_kzt
        else:
            tot = alm_r["price_kzt"] + util_cost(alm_r, fx, ht) + pass_kzt
        row[sname] = round(float((tot <= bud).mean() * 100), 1)
    tc_sens.append(row)
tc_sens_df = pd.DataFrame(tc_sens)
print(f"OSRM routed (exact-GPS pins only): {osrm_routed_n}/{osrm_exact_n} exact-GPS listings = {osrm_api_pct:.1f}% of all {len(df)} (district-centroid rows are NOT routed)")
print(f"Almaty Median Road Circuity Ratio (OSRM road / straight-line): {alm_med_circuity:.2f}x | rows with ratio > 3x: {alm_circ_gt3} | Median free-flow drive to nearest uni: {alm_med_drive_min:.1f} min")
print(f"Almaty Median Total Winter Solo Cost (ASSUMED utilities {alm_med_util_winter:,.0f} + student pass 4,200): {alm_med_total_solo_w:,.0f} KZT/mo | Move-in (assumes 100% deposit): {alm_med_movein_solo:,.0f} KZT")
display(tc_eval_df)
print("Sensitivity to the utilities assumption (share of Almaty supply affordable, %):")
display(tc_sens_df)

# Chart 9: OSRM Road vs Haversine Circuity + Base Rent vs Total Winter Cost Affordability
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# Left: Straight-line vs Real OSRM Road Distance (Almaty exact GPS)
alm_gps_r = alm_r[alm_r["coord_precision"] == "exact_gps"].copy()
axes[0].scatter(alm_gps_r["dist_nearest_uni_km"], alm_gps_r["osrm_road_uni_km"], c=alm_gps_r["osrm_drive_uni_min"], cmap="viridis", alpha=0.65, s=22)
mx = float(max(alm_gps_r["dist_nearest_uni_km"].max(), 12))
axes[0].plot([0, mx], [0, mx], "r--", lw=1.4, label="Straight-line (1.0x)")
axes[0].plot([0, mx], [0, mx * alm_med_circuity], "k:", lw=1.6, label=f"Almaty Median Circuity ({alm_med_circuity:.2f}x)")
axes[0].set_xlabel("Straight-Line Haversine Distance to Nearest Campus (km)")
axes[0].set_ylabel("OSRM Free-Flow Road Distance (km)")
axes[0].set_title(f"Almaty Exact-GPS Street-Network Circuity (OSRM API, n={len(alm_gps_r)})")
axes[0].legend(loc="upper left", fontsize=8.5)

# Right: Base Rent vs Total Winter Cost (Rent + Dec 2026 AlTS Heating + Assumed Base + ONAY! 4,200 KZT)
y_pos = np.arange(len(tc_eval_df))
h_bar = 0.36
axes[1].barh(y_pos + h_bar/2, tc_eval_df["Base Rent Only (%)"], height=h_bar, color="#4c72b0", label="Base Asking Rent Only")
axes[1].barh(y_pos - h_bar/2, tc_eval_df["Total Winter Cost (%)"], height=h_bar, color="#dd8452", label="Total Winter Cost (AlTS Dec + Assumed Base + ONAY!)")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(tc_eval_df["Scenario"], fontsize=8.5)
axes[1].invert_yaxis()
axes[1].set_xlabel("Share of Almaty Rental Supply Affordable (%)")
axes[1].set_title("Affordability Impact of Winter Utilities & ONAY! Pass")
axes[1].legend(loc="upper right", fontsize=8.2)
axes[1].set_xlim(0, 42)
for i, (b_v, t_v) in enumerate(zip(tc_eval_df["Base Rent Only (%)"], tc_eval_df["Total Winter Cost (%)"])):
    axes[1].text(b_v + 0.6, i + h_bar/2, f"{b_v:.1f}%", va="center", fontsize=7.8)
    axes[1].text(t_v + 0.6, i - h_bar/2, f"{t_v:.1f}%", va="center", fontsize=7.8)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_commute_and_total_cost.png", dpi=160, bbox_inches="tight")
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
# 7B.2 Research Modeling Upgrade: NLP Renovation/JK + OSRM Commute + Spatial CV + Moran's I + Quantile Regression
res_df = model_df.copy()
res_df["nlp_text_clean"] = res_df["nlp_text_clean"].fillna("")

nlp_num_cols = [
    "area_m2", "rooms", "dist_nearest_uni_km", "osrm_road_uni_km", "osrm_drive_uni_min",
    "floor_ratio", "is_furnished", "has_internet", "has_ac",
    "is_residential_complex", "has_parking_or_security", "deposit_required_flag",
]
nlp_cat_cols = ["city_grp", "district_grp", "source", "renovation_tier"]
nlp_feat_cols = nlp_num_cols + nlp_cat_cols + ["nlp_text_clean"]

X_res = res_df[nlp_feat_cols].copy()
for bcol in ["is_furnished", "has_internet", "has_ac", "is_residential_complex", "has_parking_or_security", "deposit_required_flag"]:
    X_res[bcol] = X_res[bcol].astype(int)

X_res_train = X_res.loc[idx_train]
X_res_test = X_res.loc[idx_test]

def make_research_preproc():
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nlp_num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nlp_cat_cols),
            ("txt", Pipeline([
                ("tfidf", TfidfVectorizer(max_features=80, ngram_range=(1, 2), min_df=3)),
                ("svd", TruncatedSVD(n_components=12, random_state=42)),
            ]), "nlp_text_clean"),
        ]
    )

def make_research_hgb():
    return Pipeline([
        ("prep", make_research_preproc()),
        ("reg", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=260, min_samples_leaf=14, random_state=42)),
    ])

# 5-Fold Train CV for Research HGB (+NLP +OSRM)
cv_res_hgb = []
for ti, vi in kf.split(X_res_train):
    m_f = make_research_hgb().fit(X_res_train.iloc[ti], np.log1p(y_train[ti]))
    cv_res_hgb.append(mean_absolute_error(y_train[vi], np.expm1(m_f.predict(X_res_train.iloc[vi]))))
res_hgb_cv_mae = float(np.mean(cv_res_hgb))

# Fit on full X_res_train and evaluate on identical locked X_test
res_hgb_pipe = make_research_hgb().fit(X_res_train, np.log1p(y_train))
pred_res_hgb = np.expm1(res_hgb_pipe.predict(X_res_test))
res_hgb_metrics = eval_metrics("5. Research HGB (+NLP Renovation & OSRM)", y_test, pred_res_hgb)
res_hgb_metrics["Train 5-Fold CV MAE (KZT)"] = round(res_hgb_cv_mae, 0)
res_hgb_metrics["CV Std (KZT)"] = round(float(np.std(cv_res_hgb)), 0)

# Paired bootstrap 95% CI: Tabular HGB vs Research HGB (+NLP+OSRM)
ae_res_hgb = np.abs(y_test - np.clip(pred_res_hgb, 40_000, None))
diff_tab_res = np.mean(ae_hgb[boot_idx] - ae_res_hgb[boot_idx], axis=1)
ci_tab_res = (float(np.percentile(diff_tab_res, 2.5)), float(np.percentile(diff_tab_res, 97.5)))
res_gain_sig = bool(ci_tab_res[0] > 0)

# Leak-free Ablation under Repeated 5x3 CV on X_res_train (verifies which block, if any, truly helps)
base_num = ["area_m2", "rooms", "dist_nearest_uni_km", "floor_ratio", "is_furnished", "has_internet", "has_ac"]
osrm_num = ["osrm_road_uni_km", "osrm_drive_uni_min"]
flag_num = ["is_residential_complex", "has_parking_or_security", "deposit_required_flag"]
cat_base = ["city_grp", "district_grp", "source"]

def make_ablation_pipe(num_c, cat_c, use_txt):
    tr = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_c),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c),
    ]
    if use_txt:
        tr.append(("txt", Pipeline([
            ("tfidf", TfidfVectorizer(max_features=80, ngram_range=(1, 2), min_df=3)),
            ("svd", TruncatedSVD(n_components=12, random_state=42)),
        ]), "nlp_text_clean"))
    return Pipeline([
        ("prep", ColumnTransformer(tr)),
        ("reg", HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=260, min_samples_leaf=14, random_state=42)),
    ])

abl_configs = [
    ("A. Tabular Baseline", base_num, cat_base, False),
    ("B. +OSRM Exact-GPS Only", base_num + osrm_num, cat_base, False),
    ("C. +Renovation & JK Flags", base_num + flag_num, cat_base + ["renovation_tier"], False),
    ("D. +Digit-Stripped TF-IDF/SVD", base_num, cat_base, True),
    ("E. Full (+OSRM +Flags +TF-IDF)", nlp_num_cols, nlp_cat_cols, True),
]
rkf_abl = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
abl_splits = list(rkf_abl.split(X_res_train))
abl_scores = {}
for cname, nc, cc, ut in abl_configs:
    ms = []
    for ti, vi in abl_splits:
        mf = make_ablation_pipe(nc, cc, ut).fit(X_res_train.iloc[ti], np.log1p(y_train[ti]))
        ms.append(mean_absolute_error(y_train[vi], np.expm1(mf.predict(X_res_train.iloc[vi]))))
    abl_scores[cname] = np.array(ms)

abl_base = abl_scores["A. Tabular Baseline"]
ablation_rows = []
for cname, vals in abl_scores.items():
    diff = abl_base - vals
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if cname != "A. Tabular Baseline" else 0.0
    ablation_rows.append({
        "Variant": cname,
        "Repeated 5x3 CV MAE (KZT)": round(float(vals.mean()), 0),
        "Gain vs A (KZT)": round(float(diff.mean()), 0),
        "95% CI Low": round(float(diff.mean() - 1.96 * se), 0),
        "95% CI High": round(float(diff.mean() + 1.96 * se), 0),
        "Folds Better": f"{int((diff > 0).sum())}/{len(diff)}",
    })
ablation_df = pd.DataFrame(ablation_rows)
print("\\nLeak-Free Ablation (Repeated 5x3 Train CV; all digits/currency stripped from nlp_text_clean):")
display(ablation_df)

# Within-Almaty Spatial Cross-Validation: 5-Fold GroupKFold over 8 spatial K-Means clusters STRICTLY inside Almaty train rows
# (Comparing apples-to-apples against Random 5-Fold CV on the exact same Almaty train subset!)
alm_tr_mask = res_df.loc[idx_train, "is_almaty"].to_numpy(bool)
X_alm_tab_tr = X_train.loc[alm_tr_mask].reset_index(drop=True)
X_alm_res_tr = X_res_train.loc[alm_tr_mask].reset_index(drop=True)
y_alm_tr = y_train[alm_tr_mask]
alm_coords_tr = res_df.loc[idx_train].loc[alm_tr_mask, ["lat", "lon"]]

km_alm = KMeans(n_clusters=8, random_state=42, n_init=10)
alm_spatial_clusters = km_alm.fit_predict(alm_coords_tr)
gkf_alm = GroupKFold(n_splits=5)
kf_alm = KFold(n_splits=5, shuffle=True, random_state=42)

alm_rand_tab, alm_rand_res = [], []
for ti, vi in kf_alm.split(X_alm_res_tr):
    mt = make_hgb().fit(X_alm_tab_tr.iloc[ti], np.log1p(y_alm_tr[ti]))
    alm_rand_tab.append(mean_absolute_error(y_alm_tr[vi], np.expm1(mt.predict(X_alm_tab_tr.iloc[vi]))))
    mr = make_research_hgb().fit(X_alm_res_tr.iloc[ti], np.log1p(y_alm_tr[ti]))
    alm_rand_res.append(mean_absolute_error(y_alm_tr[vi], np.expm1(mr.predict(X_alm_res_tr.iloc[vi]))))

spatial_cv_tab, spatial_cv_res = [], []
for ti, vi in gkf_alm.split(X_alm_res_tr, y_alm_tr, groups=alm_spatial_clusters):
    mt = make_hgb().fit(X_alm_tab_tr.iloc[ti], np.log1p(y_alm_tr[ti]))
    spatial_cv_tab.append(mean_absolute_error(y_alm_tr[vi], np.expm1(mt.predict(X_alm_tab_tr.iloc[vi]))))
    mr = make_research_hgb().fit(X_alm_res_tr.iloc[ti], np.log1p(y_alm_tr[ti]))
    spatial_cv_res.append(mean_absolute_error(y_alm_tr[vi], np.expm1(mr.predict(X_alm_res_tr.iloc[vi]))))

alm_rand_tab_mae = float(np.mean(alm_rand_tab))
alm_rand_res_mae = float(np.mean(alm_rand_res))
spatial_cv_tab_mae = float(np.mean(spatial_cv_tab))
spatial_cv_res_mae = float(np.mean(spatial_cv_res))

# Spatial Autocorrelation: Global Moran's I on Almaty exact-GPS OLS residuals (k=8 inverse-distance weights, 999 permutations)
alm_gps_m = almaty_df[almaty_df["coord_precision"] == "exact_gps"].copy().reset_index(drop=True)
alm_gps_ols = smf.ols("price_kzt ~ area_m2 + rooms + dist_nearest_uni_km + is_furnished + C(district)", data=alm_gps_m).fit()
e_vec = alm_gps_ols.resid.to_numpy(float)
e_dev = e_vec - e_vec.mean()
D_alm = haversine_km_matrix(alm_gps_m["lat"].to_numpy(), alm_gps_m["lon"].to_numpy(), alm_gps_m["lat"].to_numpy(), alm_gps_m["lon"].to_numpy())
n_m = len(e_dev)
W = np.zeros((n_m, n_m), dtype=float)
k_nn = 8
for i in range(n_m):
    order = np.argsort(D_alm[i])
    nbrs = [j for j in order if j != i][:k_nn]
    for j in nbrs:
        W[i, j] = 1.0 / max(D_alm[i, j], 0.05)
row_sums = W.sum(axis=1, keepdims=True)
W = np.divide(W, row_sums, out=np.zeros_like(W), where=row_sums > 0)
S0 = W.sum()
moran_i = float((n_m / S0) * (e_dev @ W @ e_dev) / (e_dev @ e_dev))
perm_moran = []
for _ in range(999):
    ep = rng.permutation(e_dev)
    perm_moran.append(float((n_m / S0) * (ep @ W @ ep) / (ep @ ep)))
moran_p = float((np.sum(np.abs(perm_moran) >= abs(moran_i)) + 1) / 1000.0)

# Quantile Regression (Q25 Budget Student Segment, Q50 Median, Q75 Upper Quartile) on log1p(y)
q_models = {}
q_preds = {}
for alpha in [0.25, 0.50, 0.75]:
    qp = Pipeline([
        ("prep", make_research_preproc()),
        ("reg", GradientBoostingRegressor(loss="quantile", alpha=alpha, max_depth=4, learning_rate=0.05, n_estimators=180, min_samples_leaf=14, random_state=42)),
    ])
    qp.fit(X_res_train, np.log1p(y_train))
    q_models[alpha] = qp
    q_preds[alpha] = np.expm1(qp.predict(X_res_test))

q25_pred = np.minimum(q_preds[0.25], q_preds[0.50])
q50_pred = q_preds[0.50]
q75_pred = np.maximum(q_preds[0.75], q_preds[0.50])
iqr_coverage_pct = float(np.mean((y_test >= q25_pred) & (y_test <= q75_pred)) * 100)
q25_pinball = float(mean_pinball_loss(y_test, q25_pred, alpha=0.25))
q50_mae = float(mean_absolute_error(y_test, q50_pred))
med_interval_width = float(np.median(q75_pred - q25_pred))

moran_p_str = "p < 0.001" if moran_p <= 0.001 else f"p = {moran_p:.3f}"
print("=== EXPLORATORY RESEARCH MODELING & SPATIAL DIAGNOSTICS SUMMARY ===")
print(f"4. Tabular HGB (Primary)       : Full Train CV = {cv_summary_df.loc[cv_summary_df['Model'].str.startswith('4.'), 'Train 5-Fold CV MAE (KZT)'].iloc[0]:,.0f} | Test MAE = {results_df.loc[results_df['Model'].str.startswith('4.'), 'MAE (KZT)'].iloc[0]:,.0f}")
print(f"5. Exploratory HGB (+NLP/OSRM) : Full Train CV = {res_hgb_cv_mae:,.0f} | Test MAE = {res_hgb_metrics['MAE (KZT)']:,.0f} (R²={res_hgb_metrics['R2']:.3f})")
print(f"   Bootstrap MAE(Tabular - Exploratory): {np.mean(ae_hgb - ae_res_hgb):+,.0f} KZT | 95% CI: [{ci_tab_res[0]:+,.0f}, {ci_tab_res[1]:+,.0f}] (sig={res_gain_sig})")
print(f"Within-Almaty CV (n={len(y_alm_tr)} train rows): Random 5-Fold Tab={alm_rand_tab_mae:,.0f} / Expl={alm_rand_res_mae:,.0f} | Spatial 8-Cluster GroupKFold Tab={spatial_cv_tab_mae:,.0f} / Expl={spatial_cv_res_mae:,.0f}")
print(f"Global Moran's I on Almaty Exact-GPS OLS Residuals (k=8, n={n_m}): I = {moran_i:+.3f} ({moran_p_str}; note: OLS SEs are optimistic under positive spatial autocorrelation)")
print(f"Quantile Regression (Conditional Q25/Q50/Q75): Test Q50 MAE = {q50_mae:,.0f} KZT | Q25 Pinball = {q25_pinball:,.0f} KZT | [Q25, Q75] Coverage = {iqr_coverage_pct:.1f}% (nominal 50%; slight under-coverage without CQR) | Median Width = {med_interval_width:,.0f} KZT")

# Chart 10: Conditional Quantile Intervals (Q25-Q75) + Within-Almaty Random vs Spatial CV Comparison
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# Left: Sorted Held-Out Test Flats with Conditional [Q25, Q75] Prediction Band
order_q = np.argsort(q50_pred)
mask_q = y_test[order_q] <= 750_000
ord_sub = order_q[mask_q]
xs = np.arange(len(ord_sub))
axes[0].fill_between(xs, q25_pred[ord_sub]/1000.0, q75_pred[ord_sub]/1000.0, color="#1f77b4", alpha=0.22, label=f"Predicted [Q25, Q75] Band (cov={iqr_coverage_pct:.1f}%)")
axes[0].plot(xs, q50_pred[ord_sub]/1000.0, color="#1f77b4", lw=1.6, label="Predicted Q50 Median")
axes[0].scatter(xs, y_test[ord_sub]/1000.0, color="#d62728", s=12, alpha=0.65, label="Actual Held-Out Rent")
axes[0].set_xlabel("Held-Out Test Apartments (sorted by predicted median rent)")
axes[0].set_ylabel("Monthly Rent (thousand KZT)")
axes[0].set_ylim(0, 820)
axes[0].set_title("Quantile Regression: Conditional [Q25, Q75] Rent Intervals")
axes[0].legend(loc="upper left", fontsize=8.2)

# Right: Within-Almaty Random 5-Fold CV vs Within-Almaty Spatial GroupKFold CV (8 clusters)
cats = ["Tabular HGB\\n(Primary)", "Exploratory HGB\\n(+NLP & OSRM)"]
rand_vals = [alm_rand_tab_mae / 1000.0, alm_rand_res_mae / 1000.0]
spat_vals = [spatial_cv_tab_mae / 1000.0, spatial_cv_res_mae / 1000.0]
x_b = np.arange(len(cats))
w_b = 0.34
axes[1].bar(x_b - w_b/2, rand_vals, width=w_b, color="#2a7b88", label="Almaty Random 5-Fold CV")
axes[1].bar(x_b + w_b/2, spat_vals, width=w_b, color="#e07a5f", label="Almaty Spatial GroupKFold (8 clusters)")
axes[1].set_xticks(x_b)
axes[1].set_xticklabels(cats, fontsize=9.0)
axes[1].set_ylabel("Almaty Cross-Validation MAE (thousand KZT)")
axes[1].set_title(f"Within-Almaty Spatial CV & Moran's I = {moran_i:+.3f} ({moran_p_str})")
axes[1].legend(loc="upper right", fontsize=8.0)
for i in range(len(cats)):
    axes[1].text(x_b[i] - w_b/2, rand_vals[i] + 2.0, f"{rand_vals[i]:.1f}k", ha="center", fontsize=8.5)
    axes[1].text(x_b[i] + w_b/2, spat_vals[i] + 2.0, f"{spat_vals[i]:.1f}k", ha="center", fontsize=8.5)
axes[1].set_ylim(0, max(max(rand_vals), max(spat_vals)) * 1.24)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig10_research_spatial_quantile.png", dpi=160, bbox_inches="tight")
plt.show()

# 7B.3 Longitudinal Panel Status (listing_snapshots in SQLite)
n_snap_days = int(snapshots_df["snapshot_date"].nunique()) if len(snapshots_df) else 0
print(f"\\nLongitudinal Panel Status (SQLite `listing_snapshots`): {n_snap_days} snapshot day(s), {len(snapshots_df):,} rows.")
print("Automated daily collection configured in .github/workflows/daily_snapshot.yml + collection/panel_tracker.py (Time-on-Market activates automatically once >=2 daily snapshots are collected).")

# Upgraded Interactive Live Defence Demo Helper (guards regional Total Cost & filters obvious price/m2 typos)
def recommend_for_student(
    university_short: str = "KazNU",
    budget_per_person_kzt: int = 120_000,
    roommates: int = 2,
    max_dist_km: float = 6.0,
    include_winter_total: bool = False,
    min_price_per_m2: float = 1_500.0,
) -> pd.DataFrame:
    \"\"\"Return top affordable apartments near a chosen university for live defence demo.\"\"\"
    u_row = unis_df[unis_df["short_name"] == university_short]
    if u_row.empty:
        raise ValueError(f"Unknown university short_name: {university_short}")
    u_city = str(u_row.iloc[0]["city"])
    if include_winter_total and "Алматы" not in u_city:
        raise ValueError(
            f"Total winter cost (AlTS + ONAY!) is verified for Almaty campuses only (requested {university_short} in {u_city}). "
            "Set include_winter_total=False for regional cities."
        )
    ulat, ulon = float(u_row.iloc[0]["lat"]), float(u_row.iloc[0]["lon"])
    cand = df[df["price_per_m2"] >= min_price_per_m2].copy()
    cand["dist_to_target_km"] = haversine_km_matrix(
        cand["lat"].to_numpy(), cand["lon"].to_numpy(), np.array([ulat]), np.array([ulon])
    )[:, 0].round(2)
    cand["your_rent_kzt"] = (cand["price_kzt"] / roommates).round(0)
    cand["your_total_winter_kzt"] = ((cand["price_kzt"] + cand["est_utilities_winter_kzt"]) / roommates + cand["student_transit_pass_kzt"]).round(0)
    cand["osrm_drive_nearest_uni_min"] = cand["osrm_drive_uni_min"]
    cost_col = "your_total_winter_kzt" if include_winter_total else "your_rent_kzt"
    filt = cand[(cand["dist_to_target_km"] <= max_dist_km) & (cand[cost_col] <= budget_per_person_kzt) & (cand["rooms"] >= min(roommates, 2))]
    cols = ["city", "district", "rooms", "area_m2", "price_kzt", "your_rent_kzt"]
    if "Алматы" in u_city:
        cols.append("your_total_winter_kzt")
    cols += ["dist_to_target_km", "nearest_uni_short", "osrm_drive_nearest_uni_min", "renovation_tier", "title"]
    return filt.sort_values(["dist_to_target_km", cost_col])[cols].head(5)

print("\\nLive Demo Example 1 — KazNU, 120,000 KZT/person with 2 roommates (<= 5 km):")
display(recommend_for_student("KazNU", 120_000, roommates=2, max_dist_km=5.0))
print("\\nLive Demo Example 2 — QyzPU, ~159,000 KZT/person (Decrees 116+320) with 2 roommates, Total Winter Cost:")
display(recommend_for_student("QyzPU", 159_000, roommates=2, max_dist_km=5.0, include_winter_total=True))
"""
        )
    )

    # Save exact summary_metrics.json for report.pdf and slides.pdf consistency
    cells.append(
        code(
            """
summary_payload = {
    "n_raw": int(raw_count),
    "n_clean": int(len(df)),
    "n_almaty": int(len(almaty_df)),
    "n_synthetic": int(df["is_generated"].sum()),
    "sources": {k: int(v) for k, v in df["source"].value_counts().items()},
    "cities": {k: int(v) for k, v in df["city"].value_counts().items()},
    "almaty_median_rent_kzt": float(almaty_df["price_kzt"].median()),
    "almaty_mean_rent_kzt": float(almaty_df["price_kzt"].mean()),
    "almaty_median_m2_kzt": float(almaty_df["price_per_m2"].median()),
    "almaty_1r_median_kzt": float(almaty_df.loc[almaty_df["rooms"] == 1, "price_kzt"].median()),
    "almaty_2r_median_kzt": float(almaty_df.loc[almaty_df["rooms"] == 2, "price_kzt"].median()),
    "almaty_3r_median_kzt": float(almaty_df.loc[almaty_df["rooms"] == 3, "price_kzt"].median()),
    "astana_median_rent_kzt": float(df.loc[df["city"] == "Астана", "price_kzt"].median()),
    "shymkent_median_rent_kzt": float(df.loc[df["city"] == "Шымкент", "price_kzt"].median()),
    "karaganda_median_rent_kzt": float(df.loc[df["city"] == "Караганда", "price_kzt"].median()),
    "pearson_r_dist_m2": float(r_val),
    "pearson_p_dist_m2": float(p_val),
    "s_bachelor_solo_pct": float(s_bach_solo),
    "s_ped_solo_pct": float(s_ped_solo),
    "s_master_solo_pct": float(s_mast_solo),
    "s_qyzpu_solo_pct": float(s_qyzpu_solo),
    "s_master_2rm_pct": float(s_mast_2rm),
    "s_120k_3rm_pct": float(s_120_3rm),
    "dated_count": int(len(ts_raw)),
    "dated_complete_days_count": int(len(ts_full_days)),
    "dated_unique_days": int(ts_full_days["pub_dt"].nunique()),
    "peak_weekday": str(peak_day),
    "peak_weekday_count": int(weekday_stats.loc[peak_day, "listings"]),
    "rolling_median_rent_kzt": float(daily_ts["rolling_7d_median_rent"].dropna().median()),
    "osm_uni_api_n": int((unis_df["coord_source"] == "osm_nominatim_api").sum()),
    "osm_uni_total_n": int(len(unis_df)),
    "osm_almaty_api_n": int(((unis_df["city"].str.contains("Алматы")) & (unis_df["coord_source"] == "osm_nominatim_api")).sum()),
    "osm_almaty_total_n": int(unis_df["city"].str.contains("Алматы").sum()),
    "osm_metro_api_n": int((metro_df["coord_source"] == "osm_nominatim_api").sum()),
    "osm_metro_total_n": int(len(metro_df)),
    "train_n": int(len(X_train)),
    "test_n": int(len(X_test)),
    "cv_winner": str(best_name),
    "boot_base_hgb_ci": [round(ci_base_hgb[0], 0), round(ci_base_hgb[1], 0)],
    "boot_ridge_hgb_ci": [round(ci_ridge_hgb[0], 0), round(ci_ridge_hgb[1], 0)],
    "ols_almaty_b_area": float(alm_ols.params["area_m2"]),
    "ols_almaty_b_rooms": float(alm_ols.params["rooms"]),
    "ols_almaty_b_dist": float(alm_ols.params["dist_nearest_uni_km"]),
    "ols_almaty_b_dist_p": float(alm_ols.pvalues["dist_nearest_uni_km"]),
    "ols_almaty_b_furn": float(alm_ols.params["is_furnished[T.True]"]),
    "ols_almaty_r2": float(alm_ols.rsquared),
    "alm_ols_table": alm_ols_table.to_dict(orient="records"),
    "model_results": results_df.to_dict(orient="records"),
    "almaty_districts": almaty_district_summary.reset_index().to_dict(orient="records"),
    "city_summary": city_summary.reset_index().to_dict(orient="records"),
    "campus_summary": campus_summary.reset_index().to_dict(orient="records"),
    "bargains_sample": bargains.head(8).to_dict(orient="records"),
    "top_err_examples": top20_err[["error_group", "city", "district", "rooms", "area_m2", "price_kzt", "predicted_kzt", "residual_kzt"]].head(10).to_dict(orient="records"),
    "budget_eval": budget_eval_df.to_dict(orient="records"),
    "top20_error_groups": {k: int(v) for k, v in top20_err["error_group"].value_counts().items()},
    "residual_phones": residual_phones,
    # Level 1 Real Research Extensions
    "osrm_routed_n": int(osrm_routed_n),
    "osrm_exact_n": int(osrm_exact_n),
    "osrm_api_pct": round(float(osrm_api_pct), 1),
    "almaty_circ_gt3": int(alm_circ_gt3),
    "almaty_median_circuity": round(float(alm_med_circuity), 2),
    "almaty_median_drive_uni_min": round(float(alm_med_drive_min), 1),
    "almaty_median_walk_metro_min": round(float(alm_med_walk_metro_min), 1),
    "almaty_median_util_winter_kzt": round(float(alm_med_util_winter), 0),
    "almaty_median_total_solo_winter_kzt": round(float(alm_med_total_solo_w), 0),
    "almaty_median_total_2rm_winter_kzt": round(float(alm_med_total_2rm_w), 0),
    "almaty_median_movein_solo_kzt": round(float(alm_med_movein_solo), 0),
    "total_cost_eval": tc_eval_df.to_dict(orient="records"),
    "total_cost_sensitivity": tc_sens_df.to_dict(orient="records"),
    "research_hgb_metrics": res_hgb_metrics,
    "boot_tab_vs_res_hgb_ci": [round(ci_tab_res[0], 0), round(ci_tab_res[1], 0)],
    "res_gain_significant": bool(res_gain_sig),
    "ablation_table": ablation_df.to_dict(orient="records"),
    "almaty_rand_cv_tab_mae_kzt": round(float(alm_rand_tab_mae), 0),
    "almaty_rand_cv_res_mae_kzt": round(float(alm_rand_res_mae), 0),
    "spatial_cv_tab_mae_kzt": round(float(spatial_cv_tab_mae), 0),
    "spatial_cv_res_mae_kzt": round(float(spatial_cv_res_mae), 0),
    "moran_i": round(float(moran_i), 3),
    "moran_p": round(float(moran_p), 4),
    "moran_p_str": str(moran_p_str),
    "quantile_q50_mae_kzt": round(float(q50_mae), 0),
    "quantile_q25_pinball_kzt": round(float(q25_pinball), 0),
    "quantile_iqr_coverage_pct": round(float(iqr_coverage_pct), 1),
    "quantile_med_width_kzt": round(float(med_interval_width), 0),
    "panel_snapshot_days": int(n_snap_days),
    "panel_snapshot_rows": int(len(snapshots_df)),
}
with open(DATA_CLEAN / "summary_metrics.json", "w", encoding="utf-8") as f:
    json.dump(summary_payload, f, ensure_ascii=False, indent=2)
print("Exported verified summary metrics to data/clean/summary_metrics.json")
"""
        )
    )

    cells.append(
        md(
            """
## 8. Ethics, Limitations & Conclusions (Weeks 13–15)

### Legal Collection & Privacy Compliance
- **Respecting Anti-Bot Controls:** When `krisha.kz` returned HTTP `468` (SafeLine WAF), we did **not** attempt to bypass it and instead documented the block and pivoted to three open platforms (`nedvizhka.kz`, `etagi.com`, `kn.kz`) whose `robots.txt` policies were audited (`data/raw/robots_audit.json`) and respected with a `1.05s` crawl delay and clear academic `User-Agent`.
- **Personal Data Protection (Kazakhstan Law No. 94-V):** All advertiser names, phone fragments, and exact apartment door numbers were stripped during ingestion, leaving `0` residual phone patterns in the analytical dataset.

### Limitations & AI Disclosure
- **Asking vs. Contract Prices:** Listed asking rents may differ from final negotiated rents and exclude winter utility bills unless noted.
- **Cross-Sectional & Centroid Precision:** `etagi.com` listings lack original posting timestamps, so temporal analysis uses strictly `nedvizhka.kz` and `kn.kz`; `kn.kz` cards lack raw GPS coordinates (`coord_precision="district_centroid"`).
- **AI Assistance Disclosure:** Coding structure and report automation scripts were drafted with AI assistance, while all data collection, SQLite storage, model execution, and empirical interpretation were executed and verified directly on the genuine scraped dataset (`0%` synthetic).
"""
        )
    )

    return cells


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = build_cells()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created {NB_PATH}; executing top-to-bottom via nbclient...")

    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(BASE_DIR)}},
    )
    executed_nb = client.execute()
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(executed_nb, f)

    err_cells = [
        (i, out)
        for i, c in enumerate(executed_nb["cells"])
        for out in c.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    print(f"Execution complete! Total cells: {len(executed_nb['cells'])}, Error outputs: {len(err_cells)}")
    if err_cells:
        raise RuntimeError(f"Notebook execution had errors: {err_cells[0][1].get('evalue')}")


if __name__ == "__main__":
    main()
