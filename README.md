# INF 304 Final Project — Topic C1: Student Housing Affordability Near Universities (Kazakhstan / Almaty)

**Course:** INF 304 — Data Collection and Analysis (Fall 2026, SDU University)  
**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Topic:** **C1 — Student housing: what can a student afford near the universities?**

---

## Project Structure

```text
Final_Project_C1_Student_Housing/
├── analysis.ipynb                   # Full executed notebook (Weeks 1–15, 0 errors, inline plots)
├── report.pdf                       # Structured academic report (12 pages: 10 body + 2 appendix)
├── report.md                        # Markdown summary of key empirical metrics
├── slides.pdf                       # 10-slide 16:9 widescreen defence presentation
├── requirements.txt                 # Python dependencies
├── docs/
│   ├── team_guide.md                # 10-min presentation split + Top 10 examiner Q&A
│   └── demo_script.md               # 2-min live defence demo playbook (+ offline Plan B)
├── collection/
│   ├── collect_universities_api.py  # Method 1: OSM Nominatim REST JSON API + verified WGS84 fallback
│   ├── collect_rentals.py           # Method 2: Polite web scraper (nedvizhka.kz, etagi.com, kn.kz) + --demo flag
│   ├── clean_and_build_db.py        # ETL, KZ Law No. 94-V PII anonymization, NumPy Haversine, SQLite builder
│   ├── build_notebook.py            # Reproducible notebook generator & headless nbclient executor
│   ├── generate_docs.py             # Dynamic report.pdf & slides.pdf generator
│   └── run_all.py                   # End-to-end pipeline orchestrator & verification suite
├── data/
│   ├── raw/                         # Raw scraped CSVs, OSM JSON responses, robots_audit.json, 2026 stipends
│   ├── clean/                       # listings_clean.csv (1,168 rows, 0% synthetic), data_dictionary.csv, audit log
│   └── student_housing.sqlite       # Method 3: SQLite relational database (7 tables)
└── figures/                         # 8 high-DPI charts (fig1..fig8)
```

---

## Key Empirical Highlights (Official-Source Fact-Checked)
- **Dataset:** `1,655` raw listings → **`1,168` clean listings** (`604` in Almaty, **`0%` synthetic**, `0` residual phone leaks).
- **Geocoding & Metro Transparency:** `17/36` universities (`9/12` in Almaty, including **QyzPU**) and `1/12` Almaty Metro stations (**12 stations including Kalkaman opened Dec 1, 2026**, per `gov.kz`) returned directly by OSM Nominatim API; remaining coordinates verified via WGS84 reference tables (`coord_source` tracked explicitly).
- **Almaty Median Asking Rent:** **`380,000 KZT/month`** (`6,566 KZT/m²`).
- **Official 2025/2026 Stipend Affordability (Gov. Decrees No. 116 & No. 320, `adilet.zan.kz`):**
  - General Bachelor Stipend (`52,372 KZT`): **`0.2%`** solo.
  - Pedagogical / Medical Bachelor Stipend (`84,000 KZT`): **`0.2%`** solo.
  - State Master Stipend (`117,098 KZT`): **`0.8%`** solo → **`17.5%`** with 2 roommates.
  - QyzPU Grant + Meal Compensation (`84,000 + ~75,000 = ~159,000 KZT`, Decree No. 320): **`4.1%`** solo.
  - State Doctoral Stipend (`262,500 KZT`): see `analysis.ipynb` / `report.pdf`.
- **Unbiased Time Series (`695` complete-day dated listings, excluding partial crawl day Dec 1):** Activity peaks on **Sunday** (`115` listings).
- **Predictive Modeling (5-Fold Train CV Selection → Locked 20% Test Set, `n = 234`):**
  - Baseline (`City + Rooms` Median): `MAE = 117,115 KZT`, `RMSE = 214,721 KZT`, `MAPE = 34.7%`, `R² = 0.473`
  - Statsmodels OLS: `MAE = 97,959 KZT`, `RMSE = 157,309 KZT`, `MAPE = 32.8%`, `R² = 0.717`
  - Ridge Regression: `MAE = 97,065 KZT`, `RMSE = 153,661 KZT`, `MAPE = 32.5%`, `R² = 0.730`
  - HistGradientBoosting (`log1p` target, CV winner): **`MAE = 86,324 KZT`**, `RMSE = 169,543 KZT`, **`MAPE = 26.0%`**, `R² = 0.671`.

---

## Reproducing & Live Defence Demo

```bash
pip install -r requirements.txt

# Live defence scraper demo (fetches 1 Almaty page per platform without overwriting raw files)
python collection/collect_rentals.py --demo

# Re-run full ETL, execute analysis.ipynb, regenerate PDFs, and run verification checks
python collection/run_all.py
```

See [docs/team_guide.md](docs/team_guide.md) and [docs/demo_script.md](docs/demo_script.md) for the defence playbook.
