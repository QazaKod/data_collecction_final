# INF 304 Final Project Report — Topic C1

**Team:** Niyaz Armanzhan (`240103057`), Sansyzbay Yergen (`240103075`), Myrzabaev Nurtileu (`240103059`)  
**Clean Dataset Size:** `1,168` rows (`0%` generated) | **Almaty Rows:** `604`

## Key Findings
- **Almaty Median Asking Rent:** `380,000 KZT/month` (`6,566 KZT/m²`)
- **State Bachelor Stipend (`52,372 KZT`, Gov. Decree No. 116):** `0.2%` solo
- **Pedagogical / Medical Stipend (`84,000 KZT`, Decree No. 116):** `0.2%` solo
- **State Master Stipend (`117,098 KZT`, Decree No. 116):** `0.8%` solo -> `17.5%` with 2 roommates
- **QyzPU Grant + Meal Compensation (`~159,000 KZT`, Decrees No. 116 & 320):** `4.1%` solo
- **3 Roommates at `120,000 KZT/person`:** `35.4%` base rent -> `25.3%` including winter utilities (Alseko/AlTS) + official `4,200 KZT` ONAY! pass
- **OSRM Real Commute (`100%` coverage):** Almaty road circuity = `1.46x` straight-line; median drive to nearest campus = `4.2 min`
- **Best Test-Set Model (`5. Research HGB (+NLP Renovation & OSRM)`):** `MAE = 84,426 KZT`, `MAPE = 24.6%`, `R² = 0.680` | Spatial GroupKFold CV `MAE = 100,839 KZT` | Global Moran's `I = +0.308 (p=0.001)` | Quantile `[Q25, Q75]` coverage = `45.3%`

See [report.pdf](report.pdf), [analysis.ipynb](analysis.ipynb), and [slides.pdf](slides.pdf).
