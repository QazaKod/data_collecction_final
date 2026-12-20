# INF 304 Final Project Report — Topic C1

**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Clean Dataset Size:** `1,168` rows (`0%` generated) | **Almaty Rows:** `604`

## Key Findings
- **Almaty Median Asking Rent:** `380,000 KZT/month` (`6,566 KZT/m²`)
- **State Bachelor Stipend (`52,372 KZT`, Gov. Decree No. 116):** `0.2%` solo
- **Pedagogical / Medical Stipend (`84,000 KZT`, Decree No. 116):** `0.2%` solo
- **State Master Stipend (`117,098 KZT`, Decree No. 116):** `0.8%` solo -> `17.5%` with 2 roommates
- **QyzPU Grant + Meal Compensation (`~159,000 KZT`, Decrees No. 116 & 320):** `4.1%` solo
- **3 Roommates at `120,000 KZT/person`:** `35.4%` base rent -> `24.9%` including AlTS Dec 2026 heating + assumed 9k base + verified `4,200 KZT` ONAY! pass (sensitivity: `23.8%–26.2%`)
- **OSRM Road Commute (Exact-GPS Only):** `981/981` exact-GPS pins (`84.0%` of dataset); Almaty median circuity = `1.47x`; median free-flow drive = `4.1 min`
- **Primary Locked Model (`4. HistGradientBoosting (log-target)`):** `MAE = 86,324 KZT`, `R² = 0.671` (beats baseline `MAE = 117,115 KZT`). Exploratory NLP+OSRM variant (`MAE = 83,674 KZT`, `R² = 0.681`) is **not statistically distinguishable from Tabular HGB** (`95% CI [-2,123, +7,229] KZT`). Global Moran's `I = +0.308 (p < 0.001)`.

See [report.pdf](report.pdf), [analysis.ipynb](analysis.ipynb), and [slides.pdf](slides.pdf).
