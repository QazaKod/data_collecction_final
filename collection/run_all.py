"""End-to-end orchestrator and automated verification suite for INF 304 Project C1."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import nbformat
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
COLLECTION_DIR = BASE_DIR / "collection"
CLEAN_DIR = BASE_DIR / "data" / "clean"
FIG_DIR = BASE_DIR / "figures"
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
NB_PATH = BASE_DIR / "analysis.ipynb"


def count_pdf_pages(pdf_path: Path) -> int:
    """Count PDF pages robustly from /Type /Page object markers."""
    raw = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))


def run_step(script_name: str, args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(COLLECTION_DIR / script_name)] + (args or [])
    print(f"\n>>> Running {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(BASE_DIR))


def verify_all() -> None:
    print("\n=== END-TO-END VERIFICATION ===")
    df = pd.read_csv(CLEAN_DIR / "listings_clean.csv")
    assert len(df) >= 1000, f"Expected >= 1,000 clean rows, got {len(df)}"
    assert int(df["is_generated"].sum()) == 0, "Expected 0% generated rows"
    assert df.duplicated(subset=["source", "external_id"]).sum() == 0, "Found duplicate (source, external_id)"

    # Strict Law No. 94-V PII check across all human text columns (incl. truncated kn.kz phone strings '+7 777 238 6....')
    phone_pat = re.compile(r"(?:\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{2,3}[\s\-]*\d{0,2}[\s\-]*\.{0,6}")
    skip_id_cols = {"external_id", "url", "scraped_at", "price_raw"}
    rem_phones_clean = sum(
        int(df[c].fillna("").astype(str).str.contains(phone_pat).sum())
        for c in df.select_dtypes(include="object").columns
        if c not in skip_id_cols
    )
    assert rem_phones_clean == 0, f"Residual phone strings found in clean_listings: {rem_phones_clean}"
    realtor_leaks = int(df["nlp_text_clean"].fillna("").str.contains(r"риэлтор|агентств", case=False, regex=True).sum())
    assert realtor_leaks == 0, f"Realtor PII strings found in nlp_text_clean: {realtor_leaks}"
    bad_districts = int(df["district"].fillna("").str.contains(r"\d+\s*фото|комнатн|ул\.", case=False, regex=True).sum())
    assert bad_districts == 0, f"Dirty district strings found: {bad_districts}"
    assert int(df.loc[df["source"] == "nedvizhka.kz", "is_furnished"].sum()) > 200, "is_furnished regex broken for nedvizhka.kz!"
    assert int((df["price_per_m2"] < 1500).sum()) == 0, "Found obvious price/m2 typo (< 1,500 KZT/m2)!"
    digit_leaks = int(df["nlp_text_clean"].fillna("").str.contains(r"\d").sum())
    assert digit_leaks == 0, f"Digit leakage in nlp_text_clean: {digit_leaks}"
    assert int(df.loc[df["coord_precision"] == "district_centroid", "osrm_drive_uni_min"].notna().sum()) == 0, "Centroid rows must not have OSRM values"
    assert int(df.loc[df["city"] != "Алматы", "student_transit_pass_kzt"].notna().sum()) == 0, "Non-Almaty transit pass must be NaN"
    assert int(df.loc[df["city"] != "Алматы", "est_utilities_winter_kzt"].notna().sum()) == 0, "Non-Almaty AlTS utilities must be NaN"

    with sqlite3.connect(DB_PATH) as conn:
        raw_df = pd.read_sql_query("SELECT * FROM raw_listings", conn)
        rem_phones_raw = sum(
            int(raw_df[c].fillna("").astype(str).str.contains(phone_pat).sum())
            for c in raw_df.select_dtypes(include="object").columns
            if c not in skip_id_cols
        )
        assert rem_phones_raw == 0, f"Residual phone strings found in SQLite raw_listings: {rem_phones_raw}"
        for tbl in [
            "raw_listings",
            "clean_listings",
            "universities",
            "almaty_metro",
            "student_budgets",
            "cleaning_audit",
            "data_dictionary",
            "listing_snapshots",
            "listing_status",
        ]:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert cnt > 0, f"SQLite table {tbl} is empty!"
            print(f"  [OK] SQLite {tbl:18s}: {cnt:,} rows")

    nb = nbformat.read(NB_PATH, as_version=4)
    err_outputs = [
        out
        for c in nb.cells
        for out in c.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    assert len(err_outputs) == 0, f"Notebook has {len(err_outputs)} error outputs!"
    code_execs = [c["execution_count"] for c in nb.cells if c.cell_type == "code"]
    assert code_execs == list(range(1, len(code_execs) + 1)), f"Non-sequential execution counts: {code_execs}"
    print(f"  [OK] analysis.ipynb: {len(code_execs)} code cells executed sequentially with 0 errors")

    pngs = sorted(FIG_DIR.glob("fig*.png"))
    assert len(pngs) == 10, f"Expected 10 PNG figures, found {len(pngs)}"
    print(f"  [OK] figures/: {len(pngs)} charts verified")

    rep_pages = count_pdf_pages(BASE_DIR / "report.pdf")
    sld_pages = count_pdf_pages(BASE_DIR / "slides.pdf")
    print(f"  [OK] report.pdf: {rep_pages} pages ({(BASE_DIR / 'report.pdf').stat().st_size:,} bytes)")
    print(f"  [OK] slides.pdf: {sld_pages} pages ({(BASE_DIR / 'slides.pdf').stat().st_size:,} bytes)")
    assert 10 <= rep_pages <= 16, f"Expected report.pdf 10-16 pages, got {rep_pages}"
    assert sld_pages == 12, f"Expected slides.pdf 12 pages, got {sld_pages}"
    assert (BASE_DIR / "models" / "rent_predictor.joblib").exists(), "Missing models/rent_predictor.joblib"
    assert (BASE_DIR / "models" / "model_metadata.json").exists(), "Missing models/model_metadata.json"
    print("  [OK] models/: rent_predictor.joblib & model_metadata.json verified")

    with open(CLEAN_DIR / "summary_metrics.json", encoding="utf-8") as f:
        m = json.load(f)
    print("\n=== VERIFIED KEY METRICS ===")
    print(f"  Clean rows: {m['n_clean']:,} (Almaty: {m['n_almaty']:,}) | Raw: {m['n_raw']:,} | Synthetic: {m['n_synthetic']}")
    print(f"  Almaty median rent: {m['almaty_median_rent_kzt']:,.0f} KZT ({m['almaty_median_m2_kzt']:,.0f} KZT/m²)")
    print(f"  Bachelor stipend solo: {m['s_bachelor_solo_pct']:.1f}% | Master solo: {m['s_master_solo_pct']:.1f}% | Master 2-rm: {m['s_master_2rm_pct']:.1f}%")
    print("  Model results:")
    for mr in m["model_results"]:
        print(f"    {mr['Model']:36s} MAE={mr['MAE (KZT)']:,.0f} RMSE={mr['RMSE (KZT)']:,.0f} MAPE={mr['MAPE (%)']:.1f}% R2={mr['R2']:.3f}")


if __name__ == "__main__":
    # Uses cached osrm_commute_cache.csv offline when present; queries OSRM only if missing
    run_step("clean_and_build_db.py")
    run_step("panel_tracker.py", ["--save"])
    run_step("clean_and_build_db.py")
    run_step("build_notebook.py")
    run_step("train_export_model.py")
    run_step("generate_docs.py")
    run_step("collect_rentals.py", ["--demo"])
    verify_all()
    print("\n>>> Running pytest -q")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True, cwd=str(BASE_DIR))
    print("\nALL PIPELINE STEPS & VERIFICATIONS PASSED!")
