"""Polite listing liveness checker (active / removed / archived / check_failed).

Combines two complementary mechanisms:
  1. --from-feed: Zero-extra-request reconciliation against the latest scrape
     (data/raw/latest_feed_ids.json). Listings seen in a responding platform's
     fresh feed are marked `active`; listings from a responding platform that
     dropped off the feed are marked `not_in_feed` (candidates for URL check).
     Platforms that timed out (0 fetched rows) are NEVER marked removed.
  2. --verify-urls --limit N: Polite direct HTTP verification on up to N
     priority listings (prioritizing `not_in_feed` and oldest `unchecked` rows),
     respecting >=2.05s delay on kn.kz and >=1.05s on nedvizhka.kz/etagi.com.
     Detects HTTP 404/410, redirects to index pages, and Russian archive/removal
     banners ('объявление снято', 'не найдено', 'в архиве', 'удалено').

Persists cumulative status history to data/clean/listing_status.csv and
SQLite table `listing_status`.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "student_housing.sqlite"
STATUS_CSV = CLEAN_DIR / "listing_status.csv"
LATEST_FEED_JSON = RAW_DIR / "latest_feed_ids.json"

USER_AGENT = "SDU-INF304-StudentHousingResearch/1.0 (academic project; liveness-check)"
REMOVED_PATTERNS = re.compile(
    r"объявление\s+снято|объявление\s+не\s+найдено|объявление\s+удалено|"
    r"объявление\s+в\s+архиве|страница\s+не\s+найдена|объект\s+продан|объект\s+сдан|"
    r"к\s+сожалению,\s+объявление|снято\s+с\s+публикации",
    re.IGNORECASE,
)

STATUS_COLS = [
    "source",
    "external_id",
    "url",
    "status",
    "http_code",
    "first_seen_at",
    "last_seen_at",
    "last_checked_at",
    "removed_detected_at",
    "price_kzt_initial",
    "price_kzt_latest",
]


def load_status_table() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        clean = pd.read_sql_query(
            "SELECT source, external_id, url, price_kzt, scraped_at FROM clean_listings",
            conn,
        )
    clean["source"] = clean["source"].astype(str)
    clean["external_id"] = clean["external_id"].astype(str)

    if STATUS_CSV.exists():
        prev = pd.read_csv(STATUS_CSV)
        prev["source"] = prev["source"].astype(str)
        prev["external_id"] = prev["external_id"].astype(str)
    else:
        prev = pd.DataFrame(columns=STATUS_COLS)

    merged = clean.merge(
        prev,
        on=["source", "external_id"],
        how="left",
        suffixes=("_cur", ""),
    )
    merged["url"] = merged["url"].fillna(merged["url_cur"])
    merged["status"] = merged["status"].fillna("unchecked")
    merged["first_seen_at"] = merged["first_seen_at"].fillna(merged["scraped_at"])
    merged["last_seen_at"] = merged["last_seen_at"].fillna(merged["scraped_at"])
    merged["price_kzt_initial"] = merged["price_kzt_initial"].fillna(merged["price_kzt"])
    merged["price_kzt_latest"] = merged["price_kzt"]
    return merged[STATUS_COLS].drop_duplicates(subset=["source", "external_id"]).reset_index(drop=True)


def reconcile_from_feed(df: pd.DataFrame) -> pd.DataFrame:
    if not LATEST_FEED_JSON.exists():
        print("No latest_feed_ids.json found; skipping --from-feed reconciliation.")
        return df

    payload = json.loads(LATEST_FEED_JSON.read_text(encoding="utf-8"))
    checked_at = payload.get("checked_at") or datetime.now(timezone.utc).isoformat()
    feeds: dict[str, list[str]] = payload.get("platforms", {})

    for platform, ids_list in feeds.items():
        if not ids_list:
            # Platform timed out or returned 0 rows -> DO NOT mark its listings removed
            print(f"  [feed-diff] {platform}: 0 fetched rows (timeout/unreachable) -> status left unchanged.")
            continue
        live_set = set(str(x) for x in ids_list)
        p_mask = df["source"] == platform
        seen_mask = p_mask & df["external_id"].isin(live_set)
        miss_mask = p_mask & ~df["external_id"].isin(live_set) & (df["status"] != "removed")

        df.loc[seen_mask, "status"] = "active"
        df.loc[seen_mask, "last_seen_at"] = checked_at
        df.loc[seen_mask, "last_checked_at"] = checked_at
        df.loc[seen_mask, "removed_detected_at"] = None

        df.loc[miss_mask, "status"] = "not_in_feed"
        print(
            f"  [feed-diff] {platform}: active_in_feed={int(seen_mask.sum()):,}, "
            f"not_in_feed={int(miss_mask.sum()):,}"
        )
    return df


def check_single_url(session: requests.Session, source: str, url: str) -> tuple[str, int | None]:
    """Politely check whether a single listing URL is still active or removed."""
    try:
        resp = session.get(url, timeout=10, allow_redirects=True)
        code = resp.status_code
        if code in (404, 410):
            return "removed", code
        if code == 200:
            final_url = resp.url.rstrip("/")
            # Redirected back to generic listing catalog instead of specific card
            if source == "kn.kz" and "/card/" not in final_url:
                return "removed", code
            if source == "nedvizhka.kz" and "/posts/" not in final_url and "/post/" not in final_url:
                return "removed", code
            if source == "etagi.com" and "/realty_rent/" not in final_url:
                return "removed", code
            if REMOVED_PATTERNS.search(resp.text[:25000]):
                return "removed", code
            return "active", code
        return "check_failed", code
    except requests.RequestException:
        return "check_failed", None


def verify_urls(df: pd.DataFrame, limit: int = 30, sources: list[str] | None = None) -> pd.DataFrame:
    # Prioritize listings that disappeared from feed, then unchecked, then oldest checked
    prio_map = {"not_in_feed": 0, "unchecked": 1, "check_failed": 2, "active": 3, "removed": 4}
    work = df.copy()
    work["_prio"] = work["status"].map(lambda s: prio_map.get(str(s), 5))
    work["_last"] = work["last_checked_at"].fillna("")

    cand = work[work["status"] != "removed"].copy()
    if sources:
        cand = cand[cand["source"].isin(sources)]
    cand = cand.sort_values(["_prio", "_last"]).head(limit)

    if cand.empty:
        print("No candidate URLs to verify.")
        return df

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "ru-RU,ru;q=0.9"})
    now_iso = datetime.now(timezone.utc).isoformat()
    counts = {"active": 0, "removed": 0, "check_failed": 0}

    print(f"Politely verifying up to {len(cand)} listing URLs...")
    for idx, row in cand.iterrows():
        src = str(row["source"])
        url = str(row["url"])
        status, code = check_single_url(session, src, url)
        counts[status] = counts.get(status, 0) + 1

        df.loc[idx, "status"] = status
        df.loc[idx, "http_code"] = code
        df.loc[idx, "last_checked_at"] = now_iso
        if status == "active":
            df.loc[idx, "last_seen_at"] = now_iso
            df.loc[idx, "removed_detected_at"] = None
        elif status == "removed" and pd.isna(df.loc[idx, "removed_detected_at"]):
            df.loc[idx, "removed_detected_at"] = now_iso

        # Respect audited crawl delays (kn.kz Crawl-delay: 2s; others >= 1.05s)
        time.sleep(2.05 if src == "kn.kz" else 1.05)

    print(f"URL verification complete: {counts}")
    return df


def save_status(df: pd.DataFrame) -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(STATUS_CSV, index=False, encoding="utf-8-sig")
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("listing_status", conn, index=False, if_exists="replace")
    print(f"Saved {len(df):,} listing statuses -> {STATUS_CSV.name} & SQLite `listing_status`")
    print("Status breakdown:", df["status"].value_counts(dropna=False).to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Check existing listings for active/removed status.")
    parser.add_argument("--from-feed", action="store_true", help="Reconcile against data/raw/latest_feed_ids.json")
    parser.add_argument("--verify-urls", action="store_true", help="Politely verify candidate listing URLs via HTTP")
    parser.add_argument("--limit", type=int, default=30, help="Max URLs to verify directly per run")
    parser.add_argument("--sources", nargs="*", default=None, help="Optional list of sources to check")
    args = parser.parse_args()

    df = load_status_table()
    if args.from_feed:
        df = reconcile_from_feed(df)
    if args.verify_urls:
        df = verify_urls(df, limit=args.limit, sources=args.sources)
    save_status(df)


if __name__ == "__main__":
    main()
