# INF 304 Final Project Report — Topic C1

**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Clean Dataset Size:** `1,152` rows (`0%` generated) | **Almaty Rows:** `603`

## Key Findings
- **Almaty Median Asking Rent:** `380,000 KZT/month` (`6,567 KZT/m²`)
- **State Bachelor Stipend (`52,372 KZT`, Gov. Decree No. 116):** `0.0%` solo
- **Pedagogical / Medical Stipend (`84,000 KZT`, Decree No. 116):** `0.0%` solo
- **State Master Stipend (`117,098 KZT`, Decree No. 116):** `0.7%` solo -> `17.4%` with 2 roommates
- **QyzPU Grant + Meal Compensation (`~159,000 KZT`, Decrees No. 116 & 320):** `4.0%` solo
- **3 Roommates at `120,000 KZT/person`:** `35.3%` base rent -> `24.7%` including AlTS Dec 2026 heating + assumed 9k base + verified `4,200 KZT` ONAY! pass (sensitivity: `23.6%–26.1%`)
- **OSRM Road Commute (Exact-GPS Only):** `978/978` exact-GPS pins (`84.9%` of dataset); Almaty median circuity = `1.47x`; median free-flow drive = `4.1 min`
- **Primary Locked Model (`4. HistGradientBoosting (log-target)`):** `MAE = 86,737 KZT`, `R² = 0.686` (beats baseline `MAE = 121,981 KZT`). Exploratory NLP+OSRM variant (`MAE = 84,567 KZT`, `R² = 0.692`) is **not statistically distinguishable from Tabular HGB** (`95% CI [-3,585, +7,649] KZT`). Global Moran's `I = +0.312 (p < 0.001)`.

See [report.pdf](report.pdf), [analysis.ipynb](analysis.ipynb), and [slides.pdf](slides.pdf).
