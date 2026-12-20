# INF 304 Final Project — Topic C1: Student Housing Affordability Near Universities (Kazakhstan / Almaty)

**Course:** INF 304 — Data Collection and Analysis (Fall 2026, SDU University)  
**Student ID:** `240103057`  
**Topic:** **C1 — Student housing: what can a student afford near the universities?**

---

## Project Structure

```text
Final_Project_C1_Student_Housing/
├── analysis.ipynb                   # Full executed notebook (Weeks 1–15, 0 errors, inline plots)
├── report.pdf                       # Structured academic report (11 pages + Data Dictionary appendix)
├── report.md                        # Markdown summary of key empirical metrics
├── slides.pdf                       # 10-slide 16:9 widescreen defence presentation
├── requirements.txt                 # Python dependencies
├── collection/
│   ├── collect_universities_api.py  # Method 1: OSM Nominatim REST JSON API (35 universities + 11 metro stations)
│   ├── collect_rentals.py           # Method 2: Polite web scraper (nedvizhka.kz, etagi.com, kn.kz) + --demo flag
│   ├── clean_and_build_db.py        # ETL, KZ Law No. 94-V PII anonymization, NumPy Haversine, SQLite builder
│   ├── build_notebook.py            # Reproducible notebook generator & headless nbclient executor
│   ├── generate_docs.py             # Dynamic report.pdf & slides.pdf generator
│   └── run_all.py                   # End-to-end pipeline orchestrator & verification suite
├── data/
│   ├── raw/                         # Raw scraped CSVs, OSM JSON responses, robots_audit.json, 2026 stipends
│   ├── clean/                       # listings_clean.csv (1,177 rows, 0% synthetic), data_dictionary.csv, audit log
│   └── student_housing.sqlite       # Method 3: SQLite relational database (7 tables)
└── figures/                         # 8 high-DPI charts (fig1..fig8)
```

---

## Key Empirical Highlights
- **Dataset:** `1,655` raw listings → **`1,177` clean listings** (`612` in Almaty, **`0%` synthetic**, `0` residual phone leaks).
- **Almaty Median Asking Rent:** **`380,000 KZT/month`** (`6,588 KZT/m²`).
- **Stipend Affordability (Almaty):**
  - 2026 State Bachelor Stipend (`47,135 KZT`): **`0.0%`** solo.
  - 2026 State Master Stipend (`107,061 KZT`): **`0.5%`** solo → **`13.7%`** with 2 roommates.
  - 3 Roommates at `120,000 KZT/person`: **`35.0%`** of `>=2`-room Almaty flats.
- **Predictive Modeling (Held-Out 20% Test Set, `n = 236`):**
  - Baseline (`City + Rooms` Median): `MAE = 123,814 KZT`, `R² = 0.407`
  - Statsmodels OLS: `MAE = 99,721 KZT`, `R² = 0.652`
  - Ridge Regression: `MAE = 95,788 KZT`, `R² = 0.667`
  - HistGradientBoosting (`log1p` target): **`MAE = 88,674 KZT`**, **`R² = 0.696`** (`-28.4%` MAE vs. baseline)

---

## Reproducing & Live Defence Demo

```bash
pip install -r requirements.txt

# Live defence scraper demo (fetches 1 Almaty page per platform without overwriting raw files)
python collection/collect_rentals.py --demo

# Re-run full ETL, execute analysis.ipynb, regenerate PDFs, and run verification checks
python collection/run_all.py
```
