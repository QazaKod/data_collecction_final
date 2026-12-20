# INF 304 Final Project Report — Topic C1

**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Clean Dataset Size:** `1,526` rows (`0%` generated) | **Almaty Rows:** `753` | **Campus Coverage:** `36/36` universities within `10 km`

## Key Findings
- **Almaty Median Asking Rent:** `350,000 KZT/month` (`6,364 KZT/m²`)
- **State Bachelor Stipend (`52,372 KZT`, Gov. Decree No. 116):** `0.0%` solo
- **Pedagogical / Medical Stipend (`84,000 KZT`, Decree No. 116):** `0.1%` solo
- **State Master Stipend (`117,098 KZT`, Decree No. 116):** `0.7%` solo -> `19.7%` with 2 roommates
- **QyzPU Grant + Meal Compensation (`~159,000 KZT`, Decrees No. 116 & 320):** `3.7%` solo
- **3 Roommates at `120,000 KZT/person`:** `40.1%` base rent -> `29.1%` including AlTS Dec 2026 heating + assumed 9k base + verified `4,200 KZT` ONAY! pass (sensitivity: `27.8%–30.4%`)
- **OSRM Road Commute (Exact-GPS Only):** `976/1,243` exact-GPS pins (`64.0%` of dataset); Almaty median circuity = `1.47x`; median free-flow drive = `4.2 min`
- **Primary Locked Model (`4. HistGradientBoosting (log-target)`):** `MAE = 89,006 KZT`, `R² = 0.656` (beats baseline `MAE = 108,556 KZT`). Exploratory NLP+OSRM variant (`MAE = 82,634 KZT`, `R² = 0.678`) is **statistically significant on the expanded 1,526-row sample (`95% CI [+1,610, +11,550] KZT`)**. Global Moran's `I = +0.318 (p < 0.001)`.
- **Production Delivery & Market Liveness:** FastAPI + Leaflet web app (`app/main.py`) serving `rent_predictor.joblib` (5-fold OOF `MAE = 89,250 KZT`, `MAPE = 22.4%`, `R² = 0.645`), live availability audit (`1,225` active / `265` removed / `36` unverified), `10/10` pytest + GitHub Actions CI, and 5-hour scheduled crawler.

See [report.pdf](report.pdf), [analysis.ipynb](analysis.ipynb), and [slides.pdf](slides.pdf).
