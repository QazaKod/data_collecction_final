# INF 304 Final Project — Topic C1: Student Housing Affordability Near Universities (Kazakhstan / Almaty)

[![CI — Data Integrity, Model & API Tests](https://github.com/QazaKod/data_collecction_final/actions/workflows/ci.yml/badge.svg)](https://github.com/QazaKod/data_collecction_final/actions/workflows/ci.yml)

**Course:** INF 304 — Data Collection and Analysis (Fall 2026, SDU University)  
**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Topic:** **C1 — Student housing: what can a student afford near the universities?**

---

## Project Structure

```text
Final_Project_C1_Student_Housing/
├── analysis.ipynb                   # Full executed notebook (Weeks 1–15, 0 errors, inline plots)
├── report.pdf                       # Structured academic & production report (dynamic JSON/CSV-driven)
├── report.md                        # Markdown summary of key empirical & production metrics
├── slides.pdf                       # 12-slide 16:9 widescreen PM-ready defence presentation
├── requirements.txt                 # Python dependencies
├── .github/workflows/
│   ├── ci.yml                       # Automated pytest + data-integrity CI on push/PR to main
│   └── daily_snapshot.yml           # Scheduled 5-hour crawler + listing liveness workflow
├── app/
│   ├── schemas.py                   # Pydantic v2 data contracts & API request/response schemas
│   ├── main.py                      # FastAPI server (/api/health, /api/meta, /api/recommend, /api/predict)
│   └── static/                      # Interactive Campus Explorer, Leaflet map & ML calculator (5-state UI)
├── models/
│   ├── rent_predictor.joblib        # Serialized HGB + Q25/Q75 quantile models & 5-fold OOF valuations
│   └── model_metadata.json          # Dataset hash, OOF metrics & locked 80/20 test metrics
├── tests/
│   ├── test_data_integrity.py       # Row-by-row Pydantic contract & Law No. 94-V PII tests
│   └── test_model_and_api.py        # Model artifact, OOF & FastAPI endpoint tests
├── docs/
│   ├── team_guide.md                # 10-min presentation split + Top 11 examiner Q&A
│   └── demo_script.md               # 2-min live defence demo playbook (+ offline Plan B)
├── collection/
│   ├── collect_universities_api.py  # Method 1: OSM Nominatim REST JSON API + verified WGS84 fallback
│   ├── collect_osrm_commute.py      # Method 1b: OSRM free-flow driving routing API (exact-GPS only, 1.05s delay)
│   ├── collect_rentals.py           # Method 2: Polite web scraper (nedvizhka.kz, etagi.com, kn.kz) + --demo flag
│   ├── clean_and_build_db.py        # ETL, KZ Law No. 94-V PII removal, NumPy Haversine, OSRM merge, SQLite builder
│   ├── panel_tracker.py             # Longitudinal snapshot saver & Time-on-Market calculator
│   ├── build_notebook.py            # Reproducible notebook generator & headless nbclient executor
│   ├── generate_docs.py             # Dynamic report.pdf & slides.pdf generator (JSON-driven)
│   └── run_all.py                   # End-to-end pipeline orchestrator & verification suite
├── data/
│   ├── raw/                         # Raw scraped CSVs, OSM JSON responses, OSRM cache, robots_audit.json, 2026 stipends
│   ├── snapshots/                   # Daily longitudinal snapshots (snapshot_YYYY-MM-DD.csv)
│   ├── clean/                       # listings_clean.csv (1,526 rows, 58 cols, 0% synthetic), listing_status.csv, audit log
│   └── student_housing.sqlite       # Method 3: SQLite relational database (9 tables incl. listing_snapshots & listing_status)
└── figures/                         # 10 high-DPI charts (fig1..fig10)
```

---

## Key Empirical Highlights (Official-Source Fact-Checked)
- **Dataset & Live Market Liveness:** `2,244` raw listings → **`1,526` clean listings** (`753` in Almaty, **`0%` synthetic**, `0` residual phone/realtor PII leaks across both `clean_listings` and `raw_listings`). All **`36/36` universities covered within 10 km**. Live availability audit (`collection/check_listing_status.py`): **`1,225` active (`80.3%`)**, **`265` removed (`17.4%`)**, **`36` unverified/rate-limited (`2.4%`)**.
- **Geocoding & Metro Transparency:** `17/36` universities (`9/12` in Almaty, including **QyzPU**) and `1/12` Almaty Metro stations (**12 stations including Kalkaman opened Dec 1, 2026**, per `gov.kz`) returned directly by OSM Nominatim API; remaining coordinates verified via WGS84 reference tables (`coord_source` tracked explicitly).
- **Almaty Median Asking Rent:** **`350,000 KZT/month`** (`6,364 KZT/m²`).
- **Official 2025/2026 Stipend Affordability (Gov. Decrees No. 116 & No. 320, `adilet.zan.kz`):**
  - General Bachelor Stipend (`52,372 KZT`): **`0.0%`** solo.
  - Pedagogical / Medical Bachelor Stipend (`84,000 KZT`): **`0.1%`** solo.
  - State Master Stipend (`117,098 KZT`): **`0.7%`** solo → **`19.7%`** with 2 roommates.
  - QyzPU Grant + Meal Compensation (`84,000 + ~75,000 = ~159,000 KZT`, Decree No. 320): **`3.7%`** solo.
  - State Doctoral Stipend (`262,500 KZT`): see `analysis.ipynb` / `report.pdf`.
- **Unbiased Time Series:** Complete-day dated listings (excluding partial crawl day Dec 1) — see `analysis.ipynb`.
- **Predictive Modeling (5-Fold Train CV Selection → Locked 20% Test Set):**
  - Baseline (`City + Rooms` Median): `MAE = 108,556 KZT`, `RMSE = 224,998 KZT`, `MAPE = 29.4%`, `R² = 0.443`
  - Statsmodels OLS: `MAE = 97,455 KZT`, `RMSE = 174,669 KZT`, `MAPE = 30.4%`, `R² = 0.664`
  - Ridge Regression: `MAE = 92,604 KZT`, `RMSE = 171,793 KZT`, `MAPE = 27.6%`, `R² = 0.675`
  - HistGradientBoosting (`log1p` target, locked CV winner): **`MAE = 89,006 KZT`**, `RMSE = 176,972 KZT`, **`MAPE = 23.5%`**, `R² = 0.656` (`95% CI` vs Ridge: `[-5,055; +12,517] KZT`).
  - Exploratory HGB (`+NLP Renovation & OSRM`, digits stripped): `MAE = 82,634 KZT`, `MAPE = 21.6%`, `R² = 0.678` (`95% CI` vs Tabular HGB: `[+1,610; +11,550] KZT`).
- **Exploratory Research Extensions (`Section 7B` / `Section 5.3`):**
  - **OSRM Road Commute (Exact-GPS Only):** `976 / 1,243` exact-GPS listings routed (`64.0%` of dataset; district-centroid rows left `NaN`); Almaty median street circuity = **`1.47×`** straight-line distance.
  - **Total Cost of Living (Verified Primary Sources + Sensitivity):** Almaty student **ONAY! = `4,200 KZT/month`** (verified directly at `onay.kz/#/cards`; `NaN` outside Almaty) + **AlTS Dec 2026** non-metered heating `338.19 KZT/m²` ex-VAT (Order No. 108-ОД, `alts.kz/tarify/`) + **assumed** `9,000 KZT` fixed base (water/elec/OSI), sensitivity-tested across Nov 2026–Jan 2027 (`3`-roommate eligibility at `120k/pp` drops from `40.1%` → `27.8%–30.4%`, base `29.1%`).
  - **Leak-Free NLP+OSRM & Spatial Diagnostics:** All digits/currency stripped from `nlp_text_clean` (`0` digit leaks). Global Moran's `I = +0.318 (p < 0.001)` confirms micro-neighborhood residual clustering in Almaty, paired with within-Almaty 8-cluster Spatial GroupKFold CV and conditional Quantile `[Q25, Q75]` intervals.

---

## Reproducing & Live Defence Demo

```bash
pip install -r requirements.txt

# Launch interactive FastAPI + Leaflet web dashboard (http://127.0.0.1:8000)
uvicorn app.main:app --reload

# Run automated data-contract, PII, model & API test suite
pytest -v

# Live defence scraper demo (fetches 1 Almaty page per platform without overwriting raw files)
python collection/collect_rentals.py --demo

# Re-run full ETL, execute analysis.ipynb, export joblib model, regenerate PDFs, and run pytest
python collection/run_all.py
```

See [docs/team_guide.md](docs/team_guide.md) and [docs/demo_script.md](docs/demo_script.md) for the defence playbook.
