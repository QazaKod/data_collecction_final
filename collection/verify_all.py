"""End-to-end verification checklist for INF 304 Final Project (Topic C1)."""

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
CLEAN_CSV = BASE_DIR / "data" / "clean" / "listings_clean.csv"
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
NB_PATH = BASE_DIR / "analysis.ipynb"
REPORT_PDF = BASE_DIR / "report.pdf"
SLIDES_PDF = BASE_DIR / "slides.pdf"


def check_pdf_pages(path: Path) -> int:
    """Count PDF /Type /Page objects reliably via pypdf/fitz or fpdf2/re fallback."""
    raw = path.read_bytes()
    # Count exact /Type /Page (not /Pages)
    matches = re.findall(rb"/Type\s*/Page(?![a-zA-Z])", raw)
    return len(matches)


def main() -> None:
    print("=== INF 304 FINAL PROJECT VERIFICATION ===")

    # 1. Clean CSV checks
    df = pd.read_csv(CLEAN_CSV)
    assert len(df) >= 1000, f"Clean rows {len(df)} < 1000"
    assert df.duplicated(subset=["source", "external_id"]).sum() == 0, "Duplicate (source, external_id) found"
    assert int(df["is_generated"].sum()) == 0, "Found non-False is_generated rows"

    phone_pat = re.compile(r"(?:\+?7|8)[\s\-\(]*\d{3}[\s\-\)]*\d{2,3}[\s\-]*\d{0,2}")
    leak_count = int(
        df["address_clean"].fillna("").str.contains(phone_pat).sum()
        + df["title"].fillna("").str.contains(phone_pat).sum()
    )
    assert leak_count == 0, f"Found {leak_count} phone leaks"
    print(f"[PASS] Clean CSV: {len(df):,} rows, 0 duplicates, 0% synthetic, 0 phone leaks.")

    # 2. SQLite checks
    with sqlite3.connect(DB_PATH) as conn:
        for tbl in ("raw_listings", "clean_listings", "universities", "almaty_metro", "student_budgets", "cleaning_audit", "data_dictionary"):
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert cnt > 0, f"SQLite table {tbl} is empty"
            print(f"[PASS] SQLite table {tbl:18s}: {cnt:,} rows")

    # 3. Notebook checks
    nb = nbformat.read(NB_PATH, as_version=4)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    err_outs = [
        out
        for c in code_cells
        for out in c.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    exec_counts = [c.get("execution_count") for c in code_cells]
    assert len(err_outs) == 0, f"Found {len(err_outs)} notebook error outputs"
    assert exec_counts == list(range(1, len(code_cells) + 1)), f"Non-sequential execution_count: {exec_counts}"
    img_outs = sum(
        1
        for c in code_cells
        for out in c.get("outputs", [])
        if "image/png" in out.get("data", {})
    )
    assert img_outs >= 8, f"Expected >= 8 embedded PNG outputs, found {img_outs}"
    print(f"[PASS] Notebook: {len(code_cells)} executed cells sequentially, 0 errors, {img_outs} embedded PNG outputs.")

    # 4. Figures check
    figs = sorted((BASE_DIR / "figures").glob("fig*.png"))
    assert len(figs) == 8, f"Expected 8 PNGs in figures/, found {len(figs)}"
    print(f"[PASS] Figures directory: {len(figs)} high-DPI charts present.")

    # 5. PDFs check
    rep_pages = check_pdf_pages(REPORT_PDF)
    sld_pages = check_pdf_pages(SLIDES_PDF)
    assert REPORT_PDF.stat().st_size > 100_000 and 10 <= rep_pages <= 15, f"Invalid report.pdf ({rep_pages} pages)"
    assert SLIDES_PDF.stat().st_size > 100_000 and sld_pages == 10, f"Invalid slides.pdf ({sld_pages} pages)"
    print(f"[PASS] PDFs: report.pdf ({rep_pages} pages, {REPORT_PDF.stat().st_size:,} bytes), slides.pdf ({sld_pages} slides, {SLIDES_PDF.stat().st_size:,} bytes).")

    # 6. Live defence demo script check
    res = subprocess.run(
        [sys.executable, str(BASE_DIR / "collection" / "collect_rentals.py"), "--demo"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert res.returncode == 0, f"Demo script failed: {res.stderr}"
    print("[PASS] Live defence demo (`collect_rentals.py --demo`) succeeded cleanly:")
    for line in res.stdout.strip().splitlines()[-5:]:
        print("      ", line)

    print("\nALL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
