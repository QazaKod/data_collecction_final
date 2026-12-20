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
├── report.pdf                       # Structured academic report (13 pages: 11 body + 2 appendix)
├── report.md                        # Markdown summary of key empirical metrics
├── slides.pdf                       # 11-slide 16:9 widescreen defence presentation
├── requirements.txt                 # Python dependencies
├── .github/workflows/
│   ├── ci.yml                       # Automated pytest + data-integrity CI on push/PR to main
│   └── daily_snapshot.yml           # Scheduled daily snapshot workflow for Time-on-Market panel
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
│   ├── clean/                       # listings_clean.csv (1,152 rows, 58 cols, 0% synthetic), data_dictionary.csv, audit log
│   └── student_housing.sqlite       # Method 3: SQLite relational database (8 tables incl. listing_snapshots)
└── figures/                         # 10 high-DPI charts (fig1..fig10)
```

---

## Key Empirical Highlights (Official-Source Fact-Checked)
- **Dataset:** `1,655` raw listings → **`1,152` clean listings** (`603` in Almaty, **`0%` synthetic**, `0` residual phone/realtor PII leaks across both `clean_listings` and `raw_listings`).
- **Geocoding & Metro Transparency:** `17/36` universities (`9/12` in Almaty, including **QyzPU**) and `1/12` Almaty Metro stations (**12 stations including Kalkaman opened Dec 1, 2026**, per `gov.kz`) returned directly by OSM Nominatim API; remaining coordinates verified via WGS84 reference tables (`coord_source` tracked explicitly).
- **Almaty Median Asking Rent:** **`380,000 KZT/month`** (`6,566 KZT/m²`).
- **Official 2025/2026 Stipend Affordability (Gov. Decrees No. 116 & No. 320, `adilet.zan.kz`):**
  - General Bachelor Stipend (`52,372 KZT`): **`0.0%`** solo.
  - Pedagogical / Medical Bachelor Stipend (`84,000 KZT`): **`0.0%`** solo.
  - State Master Stipend (`117,098 KZT`): **`0.7%`** solo → **`17.4%`** with 2 roommates.
  - QyzPU Grant + Meal Compensation (`84,000 + ~75,000 = ~159,000 KZT`, Decree No. 320): **`4.0%`** solo.
  - State Doctoral Stipend (`262,500 KZT`): see `analysis.ipynb` / `report.pdf`.
- **Unbiased Time Series (`695` complete-day dated listings, excluding partial crawl day Dec 1):** Activity peaks on **Sunday**.
- **Predictive Modeling (5-Fold Train CV Selection → Locked 20% Test Set):**
  - Baseline (`City + Rooms` Median): `MAE = 121,981 KZT`, `RMSE = 222,038 KZT`, `MAPE = 31.4%`, `R² = 0.472`
  - Statsmodels OLS: `MAE = 100,155 KZT`, `RMSE = 162,527 KZT`, `MAPE = 30.0%`, `R² = 0.717`
  - Ridge Regression: `MAE = 98,305 KZT`, `RMSE = 155,482 KZT`, `MAPE = 28.9%`, `R² = 0.741`
  - HistGradientBoosting (`log1p` target, locked CV winner): **`MAE = 86,737 KZT`**, `RMSE = 171,105 KZT`, **`MAPE = 21.7%`**, `R² = 0.686` (`95% CI` vs Ridge: `[+1,353; +22,174] KZT`).
- **Exploratory Research Extensions (`Section 7B` / `Section 5.3`):**
  - **OSRM Road Commute (Exact-GPS Only):** `981 / 981` exact-GPS listings (`84.0%` of dataset; district-centroid rows left `NaN`); Almaty median street circuity = **`1.47×`** straight-line distance.
  - **Total Cost of Living (Verified Primary Sources + Sensitivity):** Almaty student **ONAY! = `4,200 KZT/month`** (verified directly at `onay.kz/#/cards`; `NaN` outside Almaty) + **AlTS Dec 2026** non-metered heating `338.19 KZT/m²` ex-VAT (Order No. 108-ОД, `alts.kz/tarify/`) + **assumed** `9,000 KZT` fixed base (water/elec/OSI), sensitivity-tested across Nov 2026–Jan 2027 (`3`-roommate eligibility at `120k/pp` drops from `35.4%` → `23.8%–26.2%`, base `24.9%`).
  - **Leak-Free NLP+OSRM Ablation & Spatial Diagnostics:** All digits/currency stripped from `nlp_text_clean` (`0` digit leaks); repeated 5×3 CV ablation & test bootstrap CI (`[-2,123; +7,229] KZT`) show the NLP+OSRM gain is **not statistically distinguishable from zero** (primary model stays Tabular HGB). Global Moran's `I = +0.308 (p < 0.001)` confirms micro-neighborhood residual clustering in Almaty, paired with within-Almaty 8-cluster Spatial GroupKFold CV and conditional Quantile `[Q25, Q75]` intervals.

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
